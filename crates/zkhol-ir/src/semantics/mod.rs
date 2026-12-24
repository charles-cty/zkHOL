//! Symbolic lookup descriptions shared by lowering, packed AIR and scalar OOD.
mod logic;
mod public;
pub(crate) mod spine;
mod vm;
#[cfg(feature = "lowering")]
mod witness;
#[cfg(feature = "lowering")]
use crate::IrSegment;
#[cfg(feature = "lowering")]
use crate::tables::{byte_cols as byte, hyp_cols as h, sort_cols as s};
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
    term_rows: Vec<u32>,
}

#[cfg(feature = "lowering")]
impl Reads {
    pub fn new() -> Self {
        Self {
            tuples: HashMap::new(),
            bytes: [0; 256],
            term_rows: Vec::new(),
        }
    }

    fn add(&mut self, bus: B, fields: &[F]) {
        if let (B::Range8, [value]) = (bus, fields)
            && let Some(n) = self.bytes.get_mut(value.as_u32() as usize)
        {
            *n += 1;
            return;
        }
        let n = self.tuples.entry(key(bus, fields)).or_default();
        if *n == 0 && matches!(bus, B::Variable | B::TermSymbol) {
            self.term_rows.push(fields[0].as_u32());
        }
        *n += 1;
    }

    fn take(&mut self, bus: B, fields: &[F]) -> Option<u32> {
        if let (B::Range8, [value]) = (bus, fields)
            && let Some(n) = self.bytes.get_mut(value.as_u32() as usize)
        {
            return Some(std::mem::take(n));
        }
        self.tuples.remove(&key(bus, fields))
    }
}

#[cfg(feature = "lowering")]
pub(crate) fn count(segment: &IrSegment, reads: &mut Reads) {
    for (k, t) in &segment.tables {
        // Term rows only supply Variable and TermSymbol lookups.
        if *k == K::TermTable || slot_count(*k) == 0 {
            continue;
        }
        let columns = t.all_col_slices().unwrap();
        let mut r = vec![F::ZERO; columns.len()];
        for i in 0..t.num_rows() {
            if columns[0][i].is_zero() {
                break;
            }
            // Only type instantiation and free-variable term substitution
            // can enable the semantic read gates on this chip.
            if *k == K::SubstTable
                && (columns[crate::subst_cols::K_TSUB][i].is_zero()
                    || columns[crate::subst_cols::SRC_FVAR][i].is_zero())
                && columns[crate::subst_cols::K_TINST][i].is_zero()
            {
                continue;
            }
            for (value, col) in r.iter_mut().zip(&columns) {
                *value = col[i];
            }
            links(*k, &r, &mut |bus, g, v, flow| {
                if matches!(flow, Flow::Read)
                    && !g.is_zero()
                    && matches!(
                        bus,
                        B::Rom
                            | B::MapStart
                            | B::TermSymbol
                            | B::Binding
                            | B::Resolve
                            | B::TypeImage
                            | B::TypeShape
                            | B::Variable
                            | B::HypOp
                            | B::HypStruct
                            | B::SortCheck
                            | B::Range8
                    )
                {
                    reads.add(bus, v);
                }
            });
        }
    }
}

#[cfg(feature = "lowering")]
pub(crate) fn plan(first: &mut IrSegment, mut reads: Reads) {
    count(first, &mut reads);
    for (k, t) in &mut first.tables {
        if !matches!(
            k,
            K::TypeTable
                | K::TermTable
                | K::HypSetTable
                | K::SortClassTable
                | K::ByteTable
                | K::Rom
                | K::Binding
                | K::Resolve
                | K::TypeImage
        ) {
            continue;
        }
        let mut r = vec![F::ZERO; t.num_cols()];
        // Term IDs are one-based and dense. Use the ID only to locate
        // a candidate. The gate and full tuple must still match below.
        let terms = *k == K::TermTable;
        let rows = if terms {
            reads.term_rows.len()
        } else {
            t.num_rows()
        };
        for index in 0..rows {
            let i = if terms {
                let id = reads.term_rows[index] as usize;
                if id == 0 || id > t.num_rows() {
                    continue;
                }
                id - 1
            } else {
                index
            };
            if t.col_slice(0).unwrap()[i].is_zero() {
                if terms {
                    continue;
                }
                break;
            }
            for (j, value) in r.iter_mut().enumerate() {
                *value = t.col_slice(j).unwrap()[i];
            }
            let mut put = |bus, g: F, v: &[F], flow| {
                if let Flow::Write(col) = flow
                    && !g.is_zero()
                    && let Some(m) = reads.take(bus, v)
                {
                    t.col_slice_mut(col).unwrap()[i] += F::new(m);
                }
            };
            links(*k, &r, &mut put);
            match k {
                K::SortClassTable => put(
                    B::SortCheck,
                    r[0],
                    &r[s::WITNESS_ID..=s::SORT_ID],
                    Flow::Write(s::BUS_MULT),
                ),
                K::HypSetTable => {
                    put(
                        B::HypStruct,
                        r[h::IS_CONS],
                        &r[h::SET_ID..=h::TAIL_SET],
                        Flow::Write(h::STRUCT_MULT),
                    );
                    put(
                        B::HypOp,
                        r[h::IS_OP],
                        &[
                            r[h::OP_TAG],
                            r[h::LHS_ID],
                            r[h::RHS_ID],
                            r[h::RES_ID],
                            r[h::VAR_TY],
                        ],
                        Flow::Write(h::OP_MULT),
                    );
                }
                K::ByteTable => put(B::Range8, r[0], &[r[byte::VAL]], Flow::Write(byte::MULT)),
                _ => {}
            }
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
    let mut reads = Reads::new();
    for _ in 0..3 {
        reads.add(B::Range8, &[F::new(255)]);
        reads.add(B::Variable, &[F::ONE, F::ONE, F::TWO]);
    }
    reads.add(B::Range8, &[F::new(511)]);
    assert_eq!(reads.term_rows, [1]);
    assert_eq!(reads.take(B::Range8, &[F::new(255)]), Some(3));
    assert_eq!(reads.take(B::Range8, &[F::new(511)]), Some(1));
    assert_eq!(reads.take(B::Variable, &[F::ONE, F::ONE, F::ONE]), None);
    assert_eq!(reads.take(B::Variable, &[F::ONE, F::ONE, F::TWO]), Some(3));
    assert_eq!(reads.take(B::Variable, &[F::ONE, F::ONE, F::TWO]), None);
}
