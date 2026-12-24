use super::{F, K, bind as m, image as i, part as p, scan as q, ty as u, vm};
use crate::{sort_cols as s, symbol_fingerprint};
use hashbrown::{HashMap, HashSet};
use std::sync::Arc;
use zkhol_compute::ComputeTrace;
use zkhol_hol::{
    HolKernel, HypOpKind, HypSetKey, RuleTag, SortWitnessKind, SubstKind as S, TermKey, TypeKey,
};
use zkhol_store::SsdError;
use zkhol_store::{MemoryBudget, NodeId as Id, SoaTable};

pub(crate) struct Lowering {
    pub tables: Vec<(K, SoaTable)>,
    bindings: Vec<(F, F)>,
    pub subst_reads: Vec<u32>,
    rules: Vec<super::spine::Rule>,
    checks: HashMap<(Id, Id), u32>,
    seen_types: HashSet<(u32, Id, Id)>,
    roots: HashMap<[F; 5], usize>,
    pub reads: super::Reads,
}
impl Lowering {
    pub fn new(
        k: &HolKernel,
        sharing: &zkhol_hol::terms::InstSharing<'_>,
        statement: &crate::PublicStatement,
        traces: &[ComputeTrace],
        budget: Arc<MemoryBudget>,
        consumers: &mut crate::witness::Consumers,
    ) -> Result<Self, SsdError> {
        let public = &statement.semantics;
        let tables = K::PROGRAM
            .iter()
            .copied()
            .skip(K::Rom as usize)
            .map(|kind| {
                Ok((
                    kind,
                    SoaTable::try_new(kind.name(), kind.col_names(), 8, budget.clone())?,
                ))
            })
            .collect::<Result<_, SsdError>>()?;
        let checks = k
            .sorts
            .witnesses()
            .iter()
            .map(|w| ((w.type_id, w.sort_id), w.id))
            .collect();
        let mut this = Self {
            rules: public.rules(),
            tables,
            bindings: vec![(F::ZERO, F::ZERO); k.terms.inst_maps().len() + 1],
            checks,
            subst_reads: vec![0; k.terms.subst_witnesses().len()],
            seen_types: HashSet::new(),
            roots: HashMap::new(),
            reads: super::Reads::new(),
        };
        for r in public.facts(&statement.theory).unwrap_or_default() {
            this.push(K::Rom, &r)?;
        }
        for (call, trace) in public.calls.iter().zip(traces) {
            for r in vm::fill(call, trace) {
                this.push(K::Execution, &r)?;
            }
        }
        for map in k.terms.inst_maps() {
            if sharing.binding_id(map.id) != map.id {
                continue;
            }
            let (sid, kind, entries) = (&map.id, &map.kind, &map.entries);
            let a = this.table(K::Binding).num_rows() as u32 + 1;
            for pos in 0..=entries.len() {
                let mut r = [F::ZERO; m::WIDTH];
                r[0] = F::ONE;
                r[m::ADDR] = F::new(a + pos as u32);
                r[m::KIND] = F::new(*kind as u32);
                r[m::LEFT] = F::from(entries.len() - pos);
                r[m::START] = F::from(pos == 0);
                if let Some(&(src, dst)) = entries.get(pos) {
                    if let Some(&(next, _)) = entries.get(pos + 1) {
                        let gap = next.raw() - src.raw() - 1;
                        r[m::HAS_NEXT] = F::ONE;
                        r[m::D0..=m::D3]
                            .copy_from_slice(&gap.to_le_bytes().map(|x| F::new(x as u32)));
                    }
                    r[m::KEY] = F::new(src.raw());
                    r[m::VALUE] = F::new(dst.raw());
                    if *kind == S::TermSubst {
                        r[m::TERM] = F::ONE;
                        r[m::TY] = F::new(k.terms.type_of(src).raw());
                        r[m::DST_FV] = F::from(matches!(k.terms.get(dst), TermKey::FVar { .. }));
                    } else if let TypeKey::TVar { name_id, sort_id } = *k.types.get(src) {
                        r[m::TYPE] = F::ONE;
                        r[m::TY] = F::new(sort_id.raw());
                        (r[m::LO], r[m::HI]) = symbol_fingerprint(k.types.tvar_name(name_id));
                        r[m::WID] = F::new(this.checks[&(dst, sort_id)]);
                    }
                } else {
                    r[m::END] = F::ONE;
                }
                this.push(K::Binding, &r)?;
            }
            this.bindings[*sid as usize] = (F::new(a), F::from(entries.len()));
        }
        // A matching pair may appear after its singleton in source order.
        for map in k.terms.inst_maps() {
            this.bindings[map.id as usize] = this.binding(sharing.binding_id(map.id));
        }
        // A hypothesis and the conclusion can share the same substitution
        // node. Look up each root by the exact map and source term.
        let mut chain = Vec::new();
        for step in k
            .steps()
            .iter()
            .filter(|st| matches!(st.rule, RuleTag::Inst | RuleTag::InstType))
        {
            let premise = k.get_thm(step.prem1);
            let index = k.terms.inst_root(step.aux1, premise.concl);
            this.subst_reads[index] += 1;
            let root = &k.terms.subst_witnesses()[index];
            let mut src = premise.hyps;
            while let HypSetKey::Cons { head, tail } = *k.hyps.dag.get(src) {
                chain.push((src, head, tail));
                src = tail;
            }
            let mut row = [F::ZERO; i::WIDTH];
            row[0] = F::ONE;
            (row[i::ADDR], row[i::LEFT]) = this.binding(step.aux1);
            row[i::KIND] = F::new(root.kind as u32);
            row[i::EMPTY] = F::ONE;
            row[i::SRC] = F::ONE;
            row[i::DST] = F::ONE;
            this.push(K::HypImage, &row)?;
            row[i::EMPTY] = F::ZERO;
            let mut acc = k.hyps.empty;
            for (set, head, tail) in chain.drain(..).rev() {
                let index = k.terms.inst_root(step.aux1, head);
                this.subst_reads[index] += 1;
                let dst = k.terms.subst_witnesses()[index].dst_term;
                let single = k
                    .hyps
                    .dag
                    .lookup(&HypSetKey::Cons {
                        head: dst,
                        tail: k.hyps.empty,
                    })
                    .unwrap();
                let sub = acc;
                row[i::SUB] = F::new(sub.raw());
                acc = k.hyps.union_result(single, sub).expect("witnessed union");
                row[i::SRC] = F::new(set.raw());
                row[i::DST] = F::new(acc.raw());
                row[i::SINGLE] = F::new(single.raw());
                row[i::HEAD] = F::new(head.raw());
                row[i::TAIL] = F::new(tail.raw());
                row[i::RESULT] = F::new(dst.raw());
                // The set, head and tail come from the same immutable Cons
                // node. Count both exact operations used by the image fold.
                consumers.structures[set.raw() as usize] += 1;
                *consumers
                    .ops
                    .entry((
                        HypOpKind::Singleton as u32,
                        k.hyps.empty.raw(),
                        dst.raw(),
                        single.raw(),
                        0,
                    ))
                    .or_default() += 1;
                *consumers
                    .ops
                    .entry((
                        HypOpKind::Union as u32,
                        single.raw(),
                        sub.raw(),
                        acc.raw(),
                        0,
                    ))
                    .or_default() += 1;
                this.push(K::HypImage, &row)?;
            }
        }
        Ok(this)
    }
    // Preserve provider order, including unused roots. Only a live
    // substitution row consumes a resolution, once per row.
    pub fn substitutions(&mut self, k: &HolKernel) -> Result<(), SsdError> {
        for (index, w) in k.terms.subst_witnesses().iter().enumerate() {
            if !matches!(w.kind, S::TermSubst | S::TypeInst) {
                continue;
            }
            let addr = self.binding(w.subst_id).0.as_u32();
            if w.kind == S::TypeInst {
                self.type_image(
                    k,
                    addr,
                    w.aux_param,
                    k.terms.type_of(w.src_term),
                    k.terms.type_of(w.dst_term),
                )?;
                if let (TermKey::Abs { binder_ty: x, .. }, TermKey::Abs { binder_ty: y, .. }) =
                    (k.terms.get(w.src_term), k.terms.get(w.dst_term))
                {
                    self.type_image(k, addr, w.aux_param, *x, *y)?;
                }
            } else if matches!(k.terms.get(w.src_term), TermKey::FVar { .. }) {
                self.resolve(
                    addr,
                    3,
                    w.src_term,
                    w.dst_term,
                    self.subst_reads[index] != 0,
                )?;
            }
        }
        // Zero denotes a hit or the end of the map. Batch inversion
        // preserves these zeros and bounds scratch space per tile.
        for tile in self
            .table(K::Resolve)
            .col_slice_mut(q::INV)
            .unwrap()
            .chunks_mut(4096)
        {
            let inverse = F::batch_inverse(tile);
            tile.copy_from_slice(&inverse);
        }
        self.roots = HashMap::new();
        self.seen_types = HashSet::new();
        Ok(())
    }

    // All consumers use the address and length of the same proof map.
    pub fn binding(&self, id: u32) -> (F, F) {
        self.bindings[id as usize]
    }

    fn table(&mut self, k: K) -> &mut SoaTable {
        &mut self.tables[k as usize - K::Rom as usize].1
    }
    fn push(&mut self, k: K, r: &[F]) -> Result<(), SsdError> {
        if matches!(k, K::Binding | K::TypeImage | K::SortPart | K::NatEquation) {
            self.reads.row(k, r);
        }
        self.table(k).try_push_row(r)?;
        Ok(())
    }
    pub fn arithmetic(&mut self, r: &[F]) -> Result<(), SsdError> {
        for n in vm::naturals(r) {
            self.push(K::NatEquation, &n)?;
        }
        Ok(())
    }
    pub fn needs_bytes(&mut self) -> bool {
        self.table(K::NatEquation).num_rows() > 0
            || self
                .table(K::Binding)
                .col_slice(m::HAS_NEXT)
                .unwrap()
                .contains(&F::ONE)
    }
    fn resolve(
        &mut self,
        addr: u32,
        kind: u32,
        src: Id,
        dst: Id,
        live: bool,
    ) -> Result<(), SsdError> {
        let start = addr as usize - 1;
        let left = self.table(K::Binding).col_slice(m::LEFT).unwrap()[start];
        let key = [
            F::new(addr),
            F::new(kind),
            left,
            F::new(src.raw()),
            F::new(dst.raw()),
        ];
        let root = self.table(K::Resolve).num_rows();
        match self.roots.entry(key) {
            hashbrown::hash_map::Entry::Occupied(entry) => {
                let index = *entry.get();
                if live {
                    self.table(K::Resolve).col_slice_mut(q::MULT).unwrap()[index] += F::ONE;
                }
                return Ok(());
            }
            hashbrown::hash_map::Entry::Vacant(entry) => {
                entry.insert(root);
            }
        }
        let mut pos = start;
        loop {
            // Copy the exact binding tuple and charge that provider once.
            // Every continuation has one incoming MORE edge. Distinct
            // maps occupy disjoint address intervals.
            let b = self.table(K::Binding);
            let mut r = [F::ZERO; q::WIDTH];
            r[0] = F::ONE;
            r[q::SRC] = F::new(src.raw());
            r[q::DST] = F::new(dst.raw());
            for col in m::ADDR..=m::LEFT {
                r[q::ADDR + col - m::ADDR] = b.col_slice(col).unwrap()[pos];
            }
            for col in m::KEY..=m::END {
                r[q::KEY + col - m::KEY] = b.col_slice(col).unwrap()[pos];
            }
            b.col_slice_mut(m::MULT).unwrap()[pos] += F::ONE;
            r[q::MULT] = F::from(pos != start || live);
            let diff = r[q::SRC] - r[q::KEY];
            if r[q::END].is_zero() {
                if diff.is_zero() {
                    r[q::HIT] = F::ONE;
                } else {
                    r[q::MORE] = F::ONE;
                    r[q::INV] = diff;
                }
            }
            self.push(K::Resolve, &r)?;
            if r[q::MORE].is_zero() {
                break;
            }
            pos += 1;
        }
        Ok(())
    }
    fn type_image(
        &mut self,
        k: &HolKernel,
        addr: u32,
        len: u32,
        src: Id,
        dst: Id,
    ) -> Result<(), SsdError> {
        if !self.seen_types.insert((addr, src, dst)) {
            return Ok(());
        }
        let mut r = [F::ZERO; u::WIDTH];
        r[0] = F::ONE;
        r[u::ADDR] = F::new(addr);
        r[u::LEFT] = F::new(len);
        r[u::SRC] = F::new(src.raw());
        r[u::DST] = F::new(dst.raw());
        match k.types.get(src) {
            TypeKey::TVar { name_id, sort_id } => {
                r[u::TV] = F::ONE;
                r[u::SORT] = F::new(sort_id.raw());
                (r[u::LO], r[u::HI]) = symbol_fingerprint(k.types.tvar_name(*name_id));
                self.resolve(addr, 4, src, dst, true)?;
            }
            TypeKey::TCon { con_id, args } => {
                let info = k.types.tcon_info(*con_id);
                r[u::CON] = F::new(con_id.0);
                (r[u::LO], r[u::HI]) =
                    symbol_fingerprint(&super::spine::symbol(&info.name, info.arity));
                if let TypeKey::TCon { args: out, .. } = k.types.get(dst) {
                    for (j, (&x, &y)) in args.iter().zip(out).take(2).enumerate() {
                        r[u::HAS0 + j] = F::ONE;
                        r[u::A + j] = F::new(x.raw());
                        r[u::X + j] = F::new(y.raw());
                        self.type_image(k, addr, len, x, y)?;
                    }
                }
            }
        }
        self.push(K::TypeImage, &r)?;
        Ok(())
    }
    pub fn sort(
        &mut self,
        k: &HolKernel,
        w: &zkhol_hol::SortWitness,
        r: &mut [F],
    ) -> Result<(), SsdError> {
        match &w.kind {
            SortWitnessKind::TopSort => {}
            SortWitnessKind::TVarSubsort { .. } => {
                if let TypeKey::TVar { name_id, .. } = *k.types.get(w.type_id) {
                    (r[s::LO], r[s::HI]) = symbol_fingerprint(k.types.tvar_name(name_id));
                }
            }
            SortWitnessKind::TConArity {
                tcon,
                class,
                arity_idx,
            } => {
                let decl = &self.rules[*arity_idx as usize];
                r[s::CLASS] = F::new(class.0);
                r[s::ARITY_ID] = F::new(*arity_idx);
                r[s::ARG1] = F::new(class.0) * F::new(65536) + F::new(*arity_idx);
                debug_assert_eq!(decl.con, tcon.0);
                (r[s::LO], r[s::HI]) = symbol_fingerprint(&decl.name);
                if let TypeKey::TCon { args, .. } = k.types.get(w.type_id) {
                    for (j, (&x, &raw_sort)) in args.iter().zip(&decl.args).take(2).enumerate() {
                        let sort = Id::new(raw_sort);
                        r[s::HAS0 + j] = F::ONE;
                        r[s::TY0 + j] = F::new(x.raw());
                        r[s::REQ0 + j] = F::new(sort.raw());
                        r[s::W0 + j] = F::new(self.checks[&(x, sort)]);
                    }
                }
            }
            SortWitnessKind::SortConj { sub_witnesses } => {
                for (j, &sub) in sub_witnesses.iter().enumerate() {
                    let mut part = [F::ZERO; p::WIDTH];
                    part[0] = F::ONE;
                    part[p::WID] = F::new(w.id);
                    part[p::TY] = F::new(w.type_id.raw());
                    part[p::SORT] = F::new(w.sort_id.raw());
                    part[p::POS] = F::from(j + 1);
                    part[p::SINGLE] = F::new(k.sorts.witnesses()[sub as usize - 1].sort_id.raw());
                    part[p::SUB_WID] = F::new(sub);
                    part[p::LAST] = F::from(j == 0);
                    self.push(K::SortPart, &part)?;
                }
            }
        }
        Ok(())
    }
}
