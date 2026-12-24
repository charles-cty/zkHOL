//! Symbolic lookup descriptions shared by lowering, packed AIR and scalar OOD.
pub mod circuit;
pub mod fri;
pub mod hash;
mod logic;
mod public;
pub(crate) mod spine;
mod vm;
#[cfg(feature = "lowering")]
mod witness;
#[cfg(feature = "lowering")]
use crate::IrSegment;
#[cfg(feature = "lowering")]
use crate::tables::{byte_cols as byte, sort_cols as s, term_cols as t};
use crate::{BusId as B, ChipKind as K, SlotEval, rlc_tuple};
#[cfg(feature = "lowering")]
use hashbrown::HashMap;
pub use public::PublicSemantics;
#[cfg(feature = "lowering")]
pub(crate) use witness::Lowering;
use zkhol_field::{AirField, BabyBear as F, Ext4};

macro_rules! columns {
    ($mod:ident: $($field:ident),+ $(,)?) => {
        pub mod $mod {
            #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
            #[repr(usize)]
            enum Col { $($field),+ }
            $(pub const $field: usize = Col::$field as usize;)+
            pub const NAMES: &[&str] = &[$(stringify!($field)),+];
            pub const WIDTH: usize = NAMES.len();
        }
    }
}
columns!(rom: ACTIVE, TAG, A,B,C,D,E,G,H,I,J, MULT);
columns!(bind: ACTIVE, ADDR, KIND, LEFT, KEY, VALUE, END, TERM, TYPE, TY, LO, HI, WID, DST_FV, MULT, START, START_MULT, HAS_NEXT, D0,D1,D2,D3);
columns!(scan: ACTIVE, ADDR, KIND, LEFT, SRC, DST, KEY, VALUE, END, HIT, MORE, INV, MULT);
columns!(ty: ACTIVE, ADDR, LEFT, SRC, DST, TV, SORT, LO, HI, CON, HAS0, HAS1, A, B, X, Y, MULT);
columns!(image: ACTIVE, ADDR, KIND, LEFT, SRC, DST, EMPTY, HEAD, TAIL, RESULT, SINGLE, SUB);
columns!(part: ACTIVE, WID, TY, SORT, POS, SINGLE, SUB_WID, LAST);
columns!(nat: ACTIVE, A,B,C,D,CARRY, A0,A1,A2,A3,B0,B1,B2,B3,C0,C1,C2,C3,D0,D1,D2,D3,K0,K1);
columns!(exec: ACTIVE, TRACE, STEP, FRAME, FN, OP, TOP, RA,RB,RC, RD, MULT, FIX, IMM, COPY, CHECK, EVENT, A,B,C, OUT, INV);

pub(crate) fn names(k: K) -> &'static [&'static str] {
    match k {
        K::Rom => rom::NAMES,
        K::Binding => bind::NAMES,
        K::Resolve => scan::NAMES,
        K::TypeImage => ty::NAMES,
        K::HypImage => image::NAMES,
        K::SortPart => part::NAMES,
        K::Execution => exec::NAMES,
        K::NatEquation => nat::NAMES,
        _ => unreachable!(),
    }
}

pub trait Check<E: AirField> {
    fn zero(&mut self, x: E);
    fn first(&mut self, x: E);
    fn last(&mut self, x: E);
    fn transition(&mut self, x: E);
    fn bit(&mut self, x: E) {
        self.zero(x * (x - E::from_u32(1)));
    }
}

pub fn constrain<E: AirField>(k: K, r: &[E], n: &[E], f: &mut impl Check<E>) {
    match k {
        K::VerifierCode => return,
        K::VerifierGate => return circuit::arithmetic(r, f),
        K::VerifierHash => return circuit::hash(r, n, f),
        _ => {}
    }
    if k == K::FriVerifier {
        fri::constrain(r, n, f);
        return;
    }
    if k == K::Permutation {
        hash::constrain(r, n, f);
        return;
    }
    if k as u8 >= K::Rom as u8 {
        f.bit(r[0]);
        let inactive = E::from_u32(1) - r[0];
        f.transition(inactive * n[0]);
        for &v in &r[1..] {
            f.zero(inactive * v);
        }
    }
    logic::constraints(k, r, n, f);
    vm::constraints(k, r, f);
}

#[derive(Copy, Clone)]
enum Flow {
    Read,
    Write(usize),
    Once,
}
type Emit<'a, E> = dyn FnMut(B, E, &[E], Flow) + 'a;
fn links<E: zkhol_field::packed::LookupValue>(k: K, r: &[E], emit: &mut Emit<E>) {
    match k {
        K::VerifierCode => return emit(B::VerifierCode, r[0], r, Flow::Once),
        K::VerifierGate => return circuit::arithmetic_links(r, emit),
        K::VerifierHash => return circuit::hash_links(r, emit),
        _ => {}
    }
    if k == K::FriVerifier {
        fri::links(r, emit);
        return;
    }
    if k == K::Permutation {
        hash::links(r, emit);
        return;
    }
    if k == K::Rom {
        emit(B::PublicRom, r[0], &r[rom::TAG..rom::MULT], Flow::Read);
        emit(
            B::Rom,
            r[0],
            &r[rom::TAG..rom::MULT],
            Flow::Write(rom::MULT),
        );
    }
    logic::links(k, r, emit);
    vm::links(k, r, emit);
}

pub(crate) fn slot_count(k: K) -> usize {
    static COUNTS: std::sync::OnceLock<[usize; K::ALL.len()]> = std::sync::OnceLock::new();
    COUNTS.get_or_init(|| {
        K::ALL.map(|kind| {
            let mut count = 0;
            links(
                kind,
                &vec![Ext4::ZERO; kind.num_cols()],
                &mut |_, _, _, _| count += 1,
            );
            count
        })
    })[k as usize]
}

pub(crate) fn append<E: AirField>(
    k: K,
    r: &[E],
    digs: &[E],
    alpha: E,
    beta: E,
    out: &mut Vec<SlotEval<E>>,
) {
    links(k, r, &mut |bus, gate, fields, flow| {
        let mult = match flow {
            Flow::Read => -gate,
            Flow::Write(col) => r[col],
            Flow::Once => gate,
        };
        let denom = if bus == B::PublicCompute {
            rlc_tuple(bus, &[fields[0], fields[1], digs[1]], alpha, beta)
        } else {
            rlc_tuple(bus, fields, alpha, beta)
        };
        out.push(SlotEval {
            bus,
            gate,
            mult,
            denom,
        });
    });
}

// All planned tuples fit in a ROM row or a ten-field type shape. Keep
// every field, including internal zeros, and pad short keys on the right.
#[cfg(feature = "lowering")]
type Key = (B, [F; 10]);

#[cfg(feature = "lowering")]
fn key(bus: B, values: &[F]) -> Key {
    let mut fields = [F::ZERO; 10];
    fields[..values.len()].copy_from_slice(values);
    (bus, fields)
}

#[cfg(feature = "lowering")]
pub(crate) struct Reads {
    tuples: HashMap<Key, u32>,
    bytes: [u32; 256],
    variables: Vec<[F; 3]>,
    symbols: Vec<[F; 3]>,
    starts: Vec<[F; 3]>,
}

#[cfg(feature = "lowering")]
impl Reads {
    pub fn new() -> Self {
        Self {
            tuples: HashMap::new(),
            bytes: [0; 256],
            variables: Vec::new(),
            symbols: Vec::new(),
            starts: Vec::new(),
        }
    }

    fn add(&mut self, bus: B, fields: &[F]) {
        match bus {
            B::Range8 => {
                if let Some(n) = self.bytes.get_mut(fields[0].as_u32() as usize) {
                    *n += 1;
                }
            }
            B::Variable => self.variables.push(fields.try_into().unwrap()),
            B::TermSymbol => self.symbols.push(fields.try_into().unwrap()),
            B::MapStart => self.starts.push(fields.try_into().unwrap()),
            B::Rom | B::TypeImage | B::TypeShape | B::SortCheck => {
                *self.tuples.entry(key(bus, fields)).or_default() += 1;
            }
            // Recursive resolution and hypothesis edges are counted when
            // their witnesses are built. Other buses have fixed multiplicity.
            _ => {}
        }
    }

    /// Count before transposition. All segments contribute to the same
    /// provider counts, including segments spilled immediately after build.
    pub fn row(&mut self, kind: K, row: &[F]) {
        links(kind, row, &mut |bus, gate, fields, flow| {
            if matches!(flow, Flow::Read) && !gate.is_zero() {
                self.add(bus, fields);
            }
        });
    }
}

/// IDs locate candidates only. Compare all fields and the provider gate
/// before updating the multiplicity. Unmatched reads stay unbalanced.
#[cfg(feature = "lowering")]
fn indexed(
    table: &mut zkhol_store::SoaTable,
    requests: &[[F; 3]],
    columns: [usize; 3],
    mult: usize,
    enabled: impl Fn(&zkhol_store::SoaTable, usize) -> bool,
) {
    for &fields in requests {
        let Some(i) = (fields[0].as_u32() as usize).checked_sub(1) else {
            continue;
        };
        if i < table.num_rows()
            && enabled(table, i)
            && columns.map(|col| table.col_slice(col).unwrap()[i]) == fields
        {
            table.col_slice_mut(mult).unwrap()[i] += F::ONE;
        }
    }
}

#[cfg(feature = "lowering")]
pub(crate) fn plan(first: &mut IrSegment, mut reads: Reads) {
    for (k, table) in &mut first.tables {
        match k {
            K::TermTable => {
                indexed(
                    table,
                    &reads.variables,
                    [t::TERM_ID, t::IS_FVAR, t::TY_ID],
                    t::VARIABLE_MULT,
                    |t, i| !t.col_slice(0).unwrap()[i].is_zero(),
                );
                indexed(
                    table,
                    &reads.symbols,
                    [t::TERM_ID, t::SYM_LO, t::SYM_HI],
                    t::SYMBOL_MULT,
                    |t, i| {
                        !(t.col_slice(t::IS_FVAR).unwrap()[i]
                            + t.col_slice(t::IS_CONST).unwrap()[i])
                            .is_zero()
                    },
                );
            }
            K::Binding => {
                indexed(
                    table,
                    &reads.starts,
                    [bind::ADDR, bind::KIND, bind::LEFT],
                    bind::START_MULT,
                    |t, i| !t.col_slice(bind::START).unwrap()[i].is_zero(),
                );
            }
            K::ByteTable => {
                for (i, n) in reads
                    .bytes
                    .iter()
                    .copied()
                    .enumerate()
                    .take(table.num_rows())
                {
                    if !table.col_slice(0).unwrap()[i].is_zero()
                        && table.col_slice(byte::VAL).unwrap()[i] == F::from(i)
                    {
                        table.col_slice_mut(byte::MULT).unwrap()[i] += F::new(n);
                    }
                }
            }
            K::TypeTable | K::SortClassTable | K::Rom | K::TypeImage => {
                let mut r = vec![F::ZERO; table.num_cols()];
                for i in 0..table.num_rows() {
                    if table.col_slice(0).unwrap()[i].is_zero() {
                        break;
                    }
                    for (j, value) in r.iter_mut().enumerate() {
                        *value = table.col_slice(j).unwrap()[i];
                    }
                    let mut put = |bus, g: F, v: &[F], flow| {
                        if let Flow::Write(col) = flow
                            && !g.is_zero()
                            && let Some(m) = reads.tuples.remove(&key(bus, v))
                        {
                            table.col_slice_mut(col).unwrap()[i] += F::new(m);
                        }
                    };
                    links(*k, &r, &mut put);
                    if *k == K::SortClassTable {
                        put(
                            B::SortCheck,
                            r[0],
                            &r[s::WITNESS_ID..=s::SORT_ID],
                            Flow::Write(s::BUS_MULT),
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(all(test, feature = "lowering"))]
#[test]
fn base_field_lookup_planning_matches_extension_expressions() {
    for k in K::ALL {
        let row: Vec<_> = (0..k.num_cols())
            .map(|i| F::new(3 * i as u32 + 1))
            .collect();
        let ext: Vec<_> = row.iter().copied().map(Ext4::from_base).collect();
        let mut expected = Vec::new();
        links(k, &ext, &mut |bus, g, v, _| {
            expected.push((bus, g, v.to_vec()));
        });
        let mut expected = expected.into_iter();
        links(k, &row, &mut |bus, g, v, _| {
            let (tag, gate, fields) = expected.next().unwrap();
            assert_eq!(bus, tag);
            assert_eq!(Ext4::from_base(g), gate);
            assert_eq!(
                v.iter().copied().map(Ext4::from_base).collect::<Vec<_>>(),
                fields
            );
        });
        assert!(expected.next().is_none());
    }
    assert_eq!(key(B::Rom, &[F::ONE]), key(B::Rom, &[F::ONE, F::ZERO]));
    assert_ne!(key(B::Rom, &[F::ONE]), key(B::Rom, &[F::ZERO, F::ONE]));
}

#[cfg(all(test, feature = "lowering"))]
#[test]
fn lookup_indexes_preserve_full_keys_and_counts() {
    use zkhol_store::{MemoryBudget, SoaTable};
    let mut reads = Reads::new();
    for _ in 0..3 {
        reads.add(B::Range8, &[F::new(255)]);
        reads.add(B::Variable, &[F::ONE, F::ONE, F::TWO]);
    }
    reads.add(B::Range8, &[F::new(511)]);
    assert_eq!(reads.bytes[255], 3);
    for id in [0, 1, 2, 3] {
        reads.add(B::Variable, &[F::new(id), F::ONE, F::ONE]);
    }
    let mut table = SoaTable::try_from_rows(
        "terms",
        vec![String::new(); 4],
        2,
        MemoryBudget::new(4096, 0),
        [
            [F::ONE, F::ONE, F::TWO, F::ZERO],
            [F::TWO, F::ONE, F::ONE, F::ZERO],
        ]
        .into_iter(),
    )
    .unwrap();
    indexed(&mut table, &reads.variables, [0, 1, 2], 3, |_, i| i == 0);
    assert_eq!(table.col_slice(3).unwrap(), &[F::new(3), F::ZERO]);
}

#[cfg(all(test, feature = "lowering"))]
#[test]
fn recursive_lookup_counts_match_reads_across_segments() {
    use zkhol_hol::{HolKernel, execute_holp_script};
    use zkhol_store::MemoryBudget;
    let mut k = HolKernel::new();
    let script = r#"
        (assume p (var p bool))
        (inst a ((p bool (var x bool)) (q bool (var y bool))) p)
        (inst b ((q bool (var y bool)) (p bool (var x bool))) p)
        (class monoid)
        (arity num monoid ())
        (refl v (var x 'A::monoid))
        (inst_type n ((A monoid num)) v)
        (export a) (export b) (export n)
    "#;
    let result = execute_holp_script(&mut k, script).unwrap();
    // An unused root reads no Resolve provider, but its MORE edge still
    // consumes the continuation, which reads the terminating binding.
    let ty = k.types.ty_bool;
    let x = k.terms.mk_fvar("unused", ty);
    let name = k.terms.intern_var_name("other");
    let map = HashMap::from([((name, ty), x)]);
    assert_eq!(k.terms.subst_term(x, &map), x);
    let ir = crate::RelationalIrProgram::lower(
        &k,
        &[],
        &result.exported_theorems,
        1,
        MemoryBudget::default_cpu(),
    );
    assert!(ir.verify_bus_conservation());

    // Reconstruct the full tuple counts from the final columns. This path
    // does not use the planner's dense indexes or construction order.
    let mut reads = HashMap::<Key, F>::new();
    let mut providers = Vec::new();
    let mut unused = false;
    for seg in &ir.segments {
        for (kind, table) in &seg.tables {
            for index in 0..table.num_rows() {
                let row = table.get_row(index);
                if row[0].is_zero() {
                    continue;
                }
                if *kind == K::Resolve {
                    let diff = row[scan::SRC] - row[scan::KEY];
                    assert_eq!(diff * row[scan::INV], row[scan::MORE]);
                    if row[scan::MORE].is_zero() {
                        assert_eq!(row[scan::INV], F::ZERO);
                    } else {
                        unused |= row[scan::MULT].is_zero();
                    }
                }
                links(*kind, &row, &mut |bus, gate, fields, flow| {
                    if gate.is_zero()
                        || !matches!(
                            bus,
                            B::Resolve
                                | B::Binding
                                | B::MapStart
                                | B::Variable
                                | B::TermSymbol
                                | B::TypeImage
                                | B::TypeShape
                                | B::Rom
                        )
                    {
                        return;
                    }
                    let tuple = key(bus, fields);
                    match flow {
                        Flow::Read => *reads.entry(tuple).or_default() += gate,
                        Flow::Write(col) => providers.push((tuple, row[col])),
                        Flow::Once => unreachable!(),
                    }
                });
            }
        }
    }
    assert!(unused);
    assert!(
        providers
            .iter()
            .any(|((bus, _), mult)| *bus == B::MapStart && *mult == F::TWO)
    );
    for (tuple, mult) in providers {
        assert_eq!(mult, reads.remove(&tuple).unwrap_or_default(), "{tuple:?}");
    }
    assert!(reads.is_empty());

    // With little free space the later segments leave RAM before the
    // planner fills the base segment's provider columns.
    let budget = MemoryBudget::new(16 << 20, 0);
    let _pressure = budget.try_reserve(12 << 20, "other tables").unwrap();
    let ssd = zkhol_store::SsdStreamStore::new_temp(budget.clone()).unwrap();
    let spilled = crate::RelationalIrProgram::try_lower(
        &k,
        &[],
        &result.exported_theorems,
        1,
        budget,
        Some(&ssd),
    )
    .unwrap();
    assert!(spilled.segments[1].tables[0].1.is_spilled());
    assert!(spilled.check_bus_conservation(Some(&ssd)).unwrap());
    for ((kind, a), (other, b)) in ir.segments[0]
        .tables
        .iter()
        .zip(&spilled.segments[0].tables)
    {
        assert_eq!(kind, other);
        assert_eq!(a.all_col_slices().unwrap(), b.all_col_slices().unwrap());
    }
}
