use super::{F, K, bind as m, image as i, part as p, scan as q, ty as u, vm};
use crate::{sort_cols as s, symbol_fingerprint};
use hashbrown::{HashMap, HashSet};
use std::sync::Arc;
use zkhol_compute::ComputeTrace;
use zkhol_hol::{HolKernel, HypSetKey, RuleTag, SortWitnessKind, SubstKind as S, TermKey, TypeKey};
use zkhol_store::SsdError;
use zkhol_store::{MemoryBudget, NodeId as Id, SoaTable};

pub(crate) struct Lowering {
    pub tables: Vec<(K, SoaTable)>,
    pub addr: HashMap<u32, u32>,
    pub hyp_roots: HashSet<u32>,
    rules: Vec<super::spine::Rule>,
    checks: HashMap<(Id, Id), u32>,
    seen: HashSet<(u32, u32, Id, Id)>,
}
impl Lowering {
    pub fn new(
        k: &HolKernel,
        statement: &crate::PublicStatement,
        traces: &[ComputeTrace],
        budget: Arc<MemoryBudget>,
    ) -> Result<Self, SsdError> {
        let public = &statement.semantics;
        let tables = K::ALL
            .into_iter()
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
            addr: HashMap::new(),
            checks,
            hyp_roots: HashSet::new(),
            seen: HashSet::new(),
        };
        for r in public.facts(&statement.theory).unwrap_or_default() {
            this.push(K::Rom, &r)?;
        }
        for (call, trace) in public.calls.iter().zip(traces) {
            for r in vm::fill(call, trace) {
                this.push(K::Execution, &r)?;
            }
        }
        let mut maps = HashMap::new();
        for map in k.terms.inst_maps() {
            let (sid, kind, entries) = (&map.id, &map.kind, &map.entries);
            let key = (*kind, entries);
            let addr = if let Some(&a) = maps.get(&key) {
                a
            } else {
                let a = this.table(K::Binding).num_rows() as u32 + 1;
                maps.insert(key, a);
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
                            r[m::DST_FV] =
                                F::from(matches!(k.terms.get(dst), TermKey::FVar { .. }));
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
                a
            };
            this.addr.insert(*sid, addr);
        }
        let mut roots = HashMap::with_capacity(k.terms.inst_maps().len());
        for group in k
            .terms
            .subst_witnesses()
            .chunk_by(|a, b| a.subst_id == b.subst_id)
        {
            let root = group.last().unwrap();
            let Some(&addr) = this.addr.get(&root.subst_id) else {
                continue;
            };
            roots.insert(root.subst_id, root);
            for w in group {
                if w.kind == S::TypeInst {
                    this.type_image(
                        k,
                        addr,
                        w.aux_param,
                        k.terms.type_of(w.src_term),
                        k.terms.type_of(w.dst_term),
                    )?;
                    if let (TermKey::Abs { binder_ty: x, .. }, TermKey::Abs { binder_ty: y, .. }) =
                        (k.terms.get(w.src_term), k.terms.get(w.dst_term))
                    {
                        this.type_image(k, addr, w.aux_param, *x, *y)?;
                    }
                } else if matches!(k.terms.get(w.src_term), TermKey::FVar { .. }) {
                    this.resolve(addr, 3, w.src_term, w.dst_term)?;
                }
            }
        }
        drop(maps);
        // Index each distinct union once. An image can have many hypotheses.
        let unions = std::cell::LazyCell::new(|| {
            let mut unions = HashMap::new();
            for op in &k.hyps.ops {
                if op.kind == zkhol_hol::HypOpKind::Union {
                    unions.entry((op.lhs, op.rhs)).or_insert(op.result);
                }
            }
            unions
        });
        // Kernel traversals are postorder: one per premise hypothesis,
        // immediately followed by the conclusion, all using the same map.
        for step in k
            .steps()
            .iter()
            .filter(|st| matches!(st.rule, RuleTag::Inst | RuleTag::InstType))
        {
            let root = roots[&step.aux1];
            let mut src = k.get_thm(step.prem1).hyps;
            let mut chain = vec![];
            while let HypSetKey::Cons { head, tail } = *k.hyps.dag.get(src) {
                chain.push((src, head, tail));
                src = tail;
            }
            let mut row = [F::ZERO; i::WIDTH];
            row[0] = F::ONE;
            row[i::ADDR] = F::new(this.addr[&step.aux1]);
            row[i::KIND] = F::new(root.kind as u32);
            row[i::LEFT] = F::new(root.aux_param);
            row[i::EMPTY] = F::ONE;
            row[i::SRC] = F::ONE;
            row[i::DST] = F::ONE;
            this.push(K::HypImage, &row)?;
            row[i::EMPTY] = F::ZERO;
            let mut acc = k.hyps.empty;
            for (j, (set, head, tail)) in chain.into_iter().rev().enumerate() {
                let sid = step.aux1 - j as u32 - 1;
                this.hyp_roots.insert(sid);
                let dst = roots[&sid].dst_term;
                let single = k
                    .hyps
                    .dag
                    .lookup(&HypSetKey::Cons {
                        head: dst,
                        tail: k.hyps.empty,
                    })
                    .unwrap();
                row[i::SUB] = F::new(acc.raw());
                acc = unions[&(single, acc.raw())];
                row[i::SRC] = F::new(set.raw());
                row[i::DST] = F::new(acc.raw());
                row[i::SINGLE] = F::new(single.raw());
                row[i::HEAD] = F::new(head.raw());
                row[i::TAIL] = F::new(tail.raw());
                row[i::RESULT] = F::new(dst.raw());
                this.push(K::HypImage, &row)?;
            }
        }
        Ok(this)
    }
    // The first binding row stores the full length of the shared map.
    pub fn binding(&self, id: u32) -> (F, F) {
        let address = self.addr[&id];
        let table = &self.tables[K::Binding as usize - K::Rom as usize].1;
        let lengths = table.col_slice(m::LEFT).unwrap();
        (F::new(address), lengths[address as usize - 1])
    }

    fn table(&mut self, k: K) -> &mut SoaTable {
        &mut self.tables[k as usize - K::Rom as usize].1
    }
    fn push(&mut self, k: K, r: &[F]) -> Result<(), SsdError> {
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
    fn resolve(&mut self, addr: u32, kind: u32, src: Id, dst: Id) -> Result<(), SsdError> {
        if !self.seen.insert((addr, kind, src, dst)) {
            return Ok(());
        }
        let mut pos = addr;
        loop {
            let b = self.table(K::Binding).get_row(pos as usize - 1);
            let mut r = [F::ZERO; q::WIDTH];
            r[0] = F::ONE;
            r[q::ADDR..=q::LEFT].copy_from_slice(&b[m::ADDR..=m::LEFT]);
            r[q::SRC] = F::new(src.raw());
            r[q::DST] = F::new(dst.raw());
            r[q::KEY..=q::END].copy_from_slice(&b[m::KEY..=m::END]);
            let diff = r[q::SRC] - r[q::KEY];
            if r[q::END].is_zero() {
                if diff.is_zero() {
                    r[q::HIT] = F::ONE;
                } else {
                    r[q::MORE] = F::ONE;
                    r[q::INV] = diff.inv();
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
        if !self.seen.insert((addr, 0, src, dst)) {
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
                self.resolve(addr, 4, src, dst)?;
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
