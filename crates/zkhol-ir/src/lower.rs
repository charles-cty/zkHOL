use crate::bus::{BusId, BusInteraction, ExportedTheorem, PublicStatement};
use crate::tables::ChipKind;
use hashbrown::HashMap;
use std::sync::Arc;
use zkhol_compute::{ComputeTrace, CvOp};
use zkhol_field::BabyBear;
use zkhol_hol::{
    HolKernel, HypSetKey, RuleTag, SortWitnessKind, TermKey, ThmId, TypeKey,
};
use zkhol_store::{MemoryBudget, SoaTable};

/// A single self-contained Relational SSA IR segment bounded in row count for memory-adaptive proving.
#[derive(Debug)]
pub struct IrSegment {
    pub segment_id: usize,
    pub tables: Vec<(ChipKind, SoaTable)>,
    /// Per-chip lookup bus interactions emitted by active rows of each table.
    pub chip_interactions: Vec<(ChipKind, Vec<BusInteraction>)>,
    /// Segment-level public/boundary interactions needed to balance cross-segment references.
    /// For a single-segment proof, this equals `PublicStatement::public_bus_interactions()`.
    /// Across multi-segment proofs, summing all `boundary_interactions` across all segments equals
    /// `PublicStatement::public_bus_interactions()` (internal cross-segment edges cancel to 0!).
    pub boundary_interactions: Vec<BusInteraction>,
    pub proof_step_range: (usize, usize),
}

/// Complete lowered Typed Relational SSA Proof IR program.
#[derive(Debug)]
pub struct RelationalIrProgram {
    pub segments: Vec<IrSegment>,
    pub statement: PublicStatement,
}

impl RelationalIrProgram {
    /// Lower a verified `HolKernel` and optional coprocessor traces into a single-segment or
    /// multi-segment Typed Relational SSA Proof IR, bounded by `max_segment_rows`.
    pub fn lower(
        kernel: &HolKernel,
        compute_traces: &[ComputeTrace],
        exported: &[(String, ThmId)],
        max_segment_rows: usize,
        budget: Arc<MemoryBudget>,
    ) -> Self {
        let exported_set: HashMap<u32, String> = exported
            .iter()
            .map(|(name, tid)| (tid.raw(), name.clone()))
            .collect();

        let exported_theorems: Vec<ExportedTheorem> = exported
            .iter()
            .map(|(name, tid)| {
                let step = kernel.get_thm(*tid);
                ExportedTheorem {
                    name: name.clone(),
                    thm_id: step.id.raw(),
                    hyps_id: step.hyps.raw(),
                    concl_id: step.concl.raw(),
                    pretty: kernel.format_thm(*tid),
                }
            })
            .collect();

        let total_compute_steps: usize = compute_traces.iter().map(|t| t.rows.len()).sum();
        let statement = PublicStatement {
            exported_theorems,
            axioms_used: kernel
                .axioms_used()
                .iter()
                .map(|(label, _)| label.clone())
                .collect(),
            total_proof_steps: kernel.steps().len(),
            total_compute_steps,
        };

        // Count global multiplicities across all buses so every provide matches its exact consumers.
        let mut thm_consumers: HashMap<u32, u32> = HashMap::new();
        let mut term_consumers: HashMap<u32, u32> = HashMap::new();
        let mut type_consumers: HashMap<u32, u32> = HashMap::new();
        let mut compute_consumers: HashMap<(u32, u32), u32> = HashMap::new();

        for step in kernel.steps() {
            if !step.prem1.is_null() {
                *thm_consumers.entry(step.prem1.raw()).or_insert(0) += 1;
            }
            if !step.prem2.is_null() {
                *thm_consumers.entry(step.prem2.raw()).or_insert(0) += 1;
            }
            *term_consumers.entry(step.concl.raw()).or_insert(0) += 1;
            if step.rule == RuleTag::ComputeEval {
                *compute_consumers.entry((step.aux1, step.aux2)).or_insert(0) += 1;
            }
        }

        for (_, key, _) in kernel.terms.dag.iter() {
            *type_consumers.entry(key.ty().raw()).or_insert(0) += 1;
            match *key {
                TermKey::Comb { func, arg, .. } => {
                    *term_consumers.entry(func.raw()).or_insert(0) += 1;
                    *term_consumers.entry(arg.raw()).or_insert(0) += 1;
                }
                TermKey::Abs {
                    binder_ty, body, ..
                } => {
                    *type_consumers.entry(binder_ty.raw()).or_insert(0) += 1;
                    *term_consumers.entry(body.raw()).or_insert(0) += 1;
                }
                _ => {}
            }
        }

        for (_, key, _) in kernel.types.dag.iter() {
            if let TypeKey::TCon { args, .. } = key {
                for &a in args.iter().take(2) {
                    *type_consumers.entry(a.raw()).or_insert(0) += 1;
                }
            }
        }

        for w in kernel.sorts.witnesses() {
            *type_consumers.entry(w.type_id.raw()).or_insert(0) += 1;
        }

        for sw in kernel.terms.subst_witnesses() {
            *term_consumers.entry(sw.src_term.raw()).or_insert(0) += 1;
            *term_consumers.entry(sw.dst_term.raw()).or_insert(0) += 1;
        }

        // Partition proof steps into topological segments of size <= max_segment_rows
        let total_steps = kernel.steps().len();
        let seg_cap = max_segment_rows.max(1);
        let num_segments = if total_steps == 0 {
            1
        } else {
            total_steps.div_ceil(seg_cap)
        };

        let mut segments = Vec::with_capacity(num_segments);

        for seg_idx in 0..num_segments {
            let step_start = seg_idx * seg_cap;
            let step_end = ((seg_idx + 1) * seg_cap).min(total_steps);

            // Segment 0 hosts the shared Type/Term/HypSet/Sort/Subst/Compute tables (or partitioned if large);
            // each segment hosts its topological slice of ProofRuleTable and emits exact boundary deltas
            // so recursive aggregation cancels cross-segment Theorem/Term/Compute buses to 0!
            let include_base_tables = seg_idx == 0;

            let mut tables: Vec<(ChipKind, SoaTable)> = Vec::new();
            let mut chip_interactions: Vec<(ChipKind, Vec<BusInteraction>)> = Vec::new();

            // 1. TypeTable
            let mut type_tbl = SoaTable::new(
                format!("seg{seg_idx}_TypeTable"),
                ChipKind::TypeTable.col_names(),
                64,
                budget.clone(),
            );
            let mut type_bus = Vec::new();
            if include_base_tables {
                for (id, key, _) in kernel.types.dag.iter() {
                    let mult = *type_consumers.get(&id.raw()).unwrap_or(&0);
                    let (is_tvar, is_tcon, con_or_name, a0, a1, sort_id) = match key {
                        TypeKey::TVar { name_id, sort_id } => {
                            (1u32, 0u32, *name_id, 0u32, 0u32, sort_id.raw())
                        }
                        TypeKey::TCon { con_id, args } => {
                            let arg0 = args.first().map(|x| x.raw()).unwrap_or(0);
                            let arg1 = args.get(1).map(|x| x.raw()).unwrap_or(0);
                            (0u32, 1u32, con_id.0, arg0, arg1, 0u32)
                        }
                    };
                    type_tbl.push_row(&[
                        BabyBear::ONE,
                        BabyBear::from_u64(id.raw() as u64),
                        BabyBear::new(is_tvar),
                        BabyBear::new(is_tcon),
                        BabyBear::from_u64(con_or_name as u64),
                        BabyBear::from_u64(a0 as u64),
                        BabyBear::from_u64(a1 as u64),
                        BabyBear::from_u64(sort_id as u64),
                        BabyBear::from_u64(mult as u64),
                    ]);
                    if mult > 0 {
                        type_bus.push(BusInteraction::provide(
                            BusId::TypeNode,
                            [
                                BabyBear::from_u64(id.raw() as u64),
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                            ],
                            mult,
                        ));
                    }
                    if is_tcon == 1 {
                        if a0 != 0 {
                            type_bus.push(BusInteraction::consume(
                                BusId::TypeNode,
                                [
                                    BabyBear::from_u64(a0 as u64),
                                    BabyBear::ZERO,
                                    BabyBear::ZERO,
                                    BabyBear::ZERO,
                                ],
                            ));
                        }
                        if a1 != 0 {
                            type_bus.push(BusInteraction::consume(
                                BusId::TypeNode,
                                [
                                    BabyBear::from_u64(a1 as u64),
                                    BabyBear::ZERO,
                                    BabyBear::ZERO,
                                    BabyBear::ZERO,
                                ],
                            ));
                        }
                    }
                }
            }
            type_tbl.pad_to_power_of_two(8);
            tables.push((ChipKind::TypeTable, type_tbl));
            chip_interactions.push((ChipKind::TypeTable, type_bus));

            // 2. TermTable
            let mut term_tbl = SoaTable::new(
                format!("seg{seg_idx}_TermTable"),
                ChipKind::TermTable.col_names(),
                64,
                budget.clone(),
            );
            let mut term_bus = Vec::new();
            if include_base_tables {
                for (id, key, meta) in kernel.terms.dag.iter() {
                    let mult = *term_consumers.get(&id.raw()).unwrap_or(&0);
                    let (b, f, c, cb, ab, ty, a0, a1) = match *key {
                        TermKey::BVar { index, ty } => (1, 0, 0, 0, 0, ty.raw(), index, 0),
                        TermKey::FVar { name_id, ty } => (0, 1, 0, 0, 0, ty.raw(), name_id, 0),
                        TermKey::Const { const_id, ty } => (0, 0, 1, 0, 0, ty.raw(), const_id.0, 0),
                        TermKey::Comb { func, arg, ty } => {
                            (0, 0, 0, 1, 0, ty.raw(), func.raw(), arg.raw())
                        }
                        TermKey::Abs {
                            binder_ty,
                            body,
                            ty,
                        } => (0, 0, 0, 0, 1, ty.raw(), binder_ty.raw(), body.raw()),
                    };
                    term_tbl.push_row(&[
                        BabyBear::ONE,
                        BabyBear::from_u64(id.raw() as u64),
                        BabyBear::new(b),
                        BabyBear::new(f),
                        BabyBear::new(c),
                        BabyBear::new(cb),
                        BabyBear::new(ab),
                        BabyBear::from_u64(ty as u64),
                        BabyBear::from_u64(a0 as u64),
                        BabyBear::from_u64(a1 as u64),
                        meta.fv_fingerprint,
                        BabyBear::from_u64(mult as u64),
                    ]);
                    if mult > 0 {
                        term_bus.push(BusInteraction::provide(
                            BusId::TermNode,
                            [
                                BabyBear::from_u64(id.raw() as u64),
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                            ],
                            mult,
                        ));
                    }
                    term_bus.push(BusInteraction::consume(
                        BusId::TypeNode,
                        [
                            BabyBear::from_u64(ty as u64),
                            BabyBear::ZERO,
                            BabyBear::ZERO,
                            BabyBear::ZERO,
                        ],
                    ));
                    if cb == 1 {
                        term_bus.push(BusInteraction::consume(
                            BusId::TermNode,
                            [
                                BabyBear::from_u64(a0 as u64),
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                            ],
                        ));
                        term_bus.push(BusInteraction::consume(
                            BusId::TermNode,
                            [
                                BabyBear::from_u64(a1 as u64),
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                            ],
                        ));
                    } else if ab == 1 {
                        term_bus.push(BusInteraction::consume(
                            BusId::TypeNode,
                            [
                                BabyBear::from_u64(a0 as u64),
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                            ],
                        ));
                        term_bus.push(BusInteraction::consume(
                            BusId::TermNode,
                            [
                                BabyBear::from_u64(a1 as u64),
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                                BabyBear::ZERO,
                            ],
                        ));
                    }
                }
            }
            term_tbl.pad_to_power_of_two(8);
            tables.push((ChipKind::TermTable, term_tbl));
            chip_interactions.push((ChipKind::TermTable, term_bus));

            // 3. HypSetTable
            let mut hyp_tbl = SoaTable::new(
                format!("seg{seg_idx}_HypSetTable"),
                ChipKind::HypSetTable.col_names(),
                32,
                budget.clone(),
            );
            if include_base_tables {
                for (id, key, _) in kernel.hyps.dag.iter() {
                    let (head, tail) = match *key {
                        HypSetKey::Empty => (0u32, 0u32),
                        HypSetKey::Cons { head, tail } => (head.raw(), tail.raw()),
                    };
                    hyp_tbl.push_row(&[
                        BabyBear::ONE,
                        BabyBear::ZERO,
                        BabyBear::from_u64(id.raw() as u64),
                        BabyBear::ZERO,
                        BabyBear::ZERO,
                        BabyBear::from_u64(id.raw() as u64),
                        BabyBear::from_u64(head as u64),
                        BabyBear::from_u64(tail as u64),
                    ]);
                }
                for op in &kernel.hyps.ops {
                    hyp_tbl.push_row(&[
                        BabyBear::ONE,
                        BabyBear::new(op.kind as u32),
                        BabyBear::from_u64(op.result.raw() as u64),
                        BabyBear::from_u64(op.lhs.raw() as u64),
                        BabyBear::from_u64(op.rhs as u64),
                        BabyBear::from_u64(op.result.raw() as u64),
                        BabyBear::ZERO,
                        BabyBear::ZERO,
                    ]);
                }
            }
            hyp_tbl.pad_to_power_of_two(8);
            tables.push((ChipKind::HypSetTable, hyp_tbl));
            chip_interactions.push((ChipKind::HypSetTable, Vec::new()));

            // 4. SortClassTable
            let mut sort_tbl = SoaTable::new(
                format!("seg{seg_idx}_SortClassTable"),
                ChipKind::SortClassTable.col_names(),
                16,
                budget.clone(),
            );
            let mut sort_bus = Vec::new();
            if include_base_tables {
                for w in kernel.sorts.witnesses() {
                    let (ktag, a0, a1) = match &w.kind {
                        SortWitnessKind::TopSort => (1u32, 0u32, 0u32),
                        SortWitnessKind::TVarSubsort { var_sort } => (2, var_sort.raw(), 0),
                        SortWitnessKind::TConArity {
                            tcon,
                            class,
                            arity_idx,
                        } => (3, tcon.0, (class.0 << 16) | (*arity_idx & 0xffff)),
                        SortWitnessKind::SortConj { sub_witnesses } => {
                            (4, sub_witnesses.len() as u32, 0)
                        }
                    };
                    sort_tbl.push_row(&[
                        BabyBear::ONE,
                        BabyBear::from_u64(w.id as u64),
                        BabyBear::from_u64(w.type_id.raw() as u64),
                        BabyBear::from_u64(w.sort_id.raw() as u64),
                        BabyBear::new(ktag),
                        BabyBear::from_u64(a0 as u64),
                        BabyBear::from_u64(a1 as u64),
                        BabyBear::ZERO,
                    ]);
                    sort_bus.push(BusInteraction::consume(
                        BusId::TypeNode,
                        [
                            BabyBear::from_u64(w.type_id.raw() as u64),
                            BabyBear::ZERO,
                            BabyBear::ZERO,
                            BabyBear::ZERO,
                        ],
                    ));
                }
            }
            sort_tbl.pad_to_power_of_two(8);
            tables.push((ChipKind::SortClassTable, sort_tbl));
            chip_interactions.push((ChipKind::SortClassTable, sort_bus));

            // 5. SubstTable
            let mut subst_tbl = SoaTable::new(
                format!("seg{seg_idx}_SubstTable"),
                ChipKind::SubstTable.col_names(),
                16,
                budget.clone(),
            );
            let mut subst_bus = Vec::new();
            if include_base_tables {
                for sw in kernel.terms.subst_witnesses() {
                    subst_tbl.push_row(&[
                        BabyBear::ONE,
                        BabyBear::from_u64(sw.subst_id as u64),
                        BabyBear::new(sw.kind as u32),
                        BabyBear::from_u64(sw.src_term.raw() as u64),
                        BabyBear::from_u64(sw.dst_term.raw() as u64),
                        BabyBear::from_u64(sw.aux_param as u64),
                        BabyBear::ZERO,
                    ]);
                    subst_bus.push(BusInteraction::consume(
                        BusId::TermNode,
                        [
                            BabyBear::from_u64(sw.src_term.raw() as u64),
                            BabyBear::ZERO,
                            BabyBear::ZERO,
                            BabyBear::ZERO,
                        ],
                    ));
                    subst_bus.push(BusInteraction::consume(
                        BusId::TermNode,
                        [
                            BabyBear::from_u64(sw.dst_term.raw() as u64),
                            BabyBear::ZERO,
                            BabyBear::ZERO,
                            BabyBear::ZERO,
                        ],
                    ));
                }
            }
            subst_tbl.pad_to_power_of_two(8);
            tables.push((ChipKind::SubstTable, subst_tbl));
            chip_interactions.push((ChipKind::SubstTable, subst_bus));

            // 6. ProofRuleTable (topological slice `[step_start .. step_end)`)
            let mut proof_tbl = SoaTable::new(
                format!("seg{seg_idx}_ProofRuleTable"),
                ChipKind::ProofRuleTable.col_names(),
                (step_end - step_start).max(16),
                budget.clone(),
            );
            let mut proof_bus = Vec::new();
            for step in &kernel.steps()[step_start..step_end] {
                let (p1h, p1c) = if !step.prem1.is_null() {
                    let s = kernel.get_thm(step.prem1);
                    (s.hyps.raw(), s.concl.raw())
                } else {
                    (0, 0)
                };
                let (p2h, p2c) = if !step.prem2.is_null() {
                    let s = kernel.get_thm(step.prem2);
                    (s.hyps.raw(), s.concl.raw())
                } else {
                    (0, 0)
                };
                let (eq_lhs, eq_rhs) = kernel
                    .terms
                    .dest_eq(step.concl)
                    .map(|(l, r)| (l.raw(), r.raw()))
                    .unwrap_or((0, 0));
                let mult = *thm_consumers.get(&step.id.raw()).unwrap_or(&0);
                let is_exp = u32::from(exported_set.contains_key(&step.id.raw()));
                let is_refl = u32::from(step.rule == RuleTag::Refl);
                let is_eqmp = u32::from(step.rule == RuleTag::EqMp);

                proof_tbl.push_row(&[
                    BabyBear::ONE,
                    BabyBear::from_u64(step.id.raw() as u64),
                    BabyBear::new(step.rule as u32),
                    BabyBear::from_u64(step.hyps.raw() as u64),
                    BabyBear::from_u64(step.concl.raw() as u64),
                    BabyBear::from_u64(step.prem1.raw() as u64),
                    BabyBear::from_u64(step.prem2.raw() as u64),
                    BabyBear::from_u64(p1h as u64),
                    BabyBear::from_u64(p1c as u64),
                    BabyBear::from_u64(p2h as u64),
                    BabyBear::from_u64(p2c as u64),
                    BabyBear::from_u64(eq_lhs as u64),
                    BabyBear::from_u64(eq_rhs as u64),
                    BabyBear::from_u64(step.aux1 as u64),
                    BabyBear::from_u64(step.aux2 as u64),
                    BabyBear::from_u64(mult as u64),
                    BabyBear::new(is_exp),
                    BabyBear::new(is_refl),
                    BabyBear::new(is_eqmp),
                ]);

                if mult > 0 {
                    proof_bus.push(BusInteraction::provide(
                        BusId::Theorem,
                        [
                            BabyBear::from_u64(step.id.raw() as u64),
                            BabyBear::from_u64(step.hyps.raw() as u64),
                            BabyBear::from_u64(step.concl.raw() as u64),
                            BabyBear::ZERO,
                        ],
                        mult,
                    ));
                }
                if !step.prem1.is_null() {
                    proof_bus.push(BusInteraction::consume(
                        BusId::Theorem,
                        [
                            BabyBear::from_u64(step.prem1.raw() as u64),
                            BabyBear::from_u64(p1h as u64),
                            BabyBear::from_u64(p1c as u64),
                            BabyBear::ZERO,
                        ],
                    ));
                }
                if !step.prem2.is_null() {
                    proof_bus.push(BusInteraction::consume(
                        BusId::Theorem,
                        [
                            BabyBear::from_u64(step.prem2.raw() as u64),
                            BabyBear::from_u64(p2h as u64),
                            BabyBear::from_u64(p2c as u64),
                            BabyBear::ZERO,
                        ],
                    ));
                }
                proof_bus.push(BusInteraction::consume(
                    BusId::TermNode,
                    [
                        BabyBear::from_u64(step.concl.raw() as u64),
                        BabyBear::ZERO,
                        BabyBear::ZERO,
                        BabyBear::ZERO,
                    ],
                ));
                if step.rule == RuleTag::ComputeEval {
                    proof_bus.push(BusInteraction::consume(
                        BusId::ComputeBridge,
                        [
                            BabyBear::from_u64(step.aux1 as u64),
                            BabyBear::from_u64(step.aux2 as u64),
                            BabyBear::ZERO,
                            BabyBear::ZERO,
                        ],
                    ));
                }
                if is_exp == 1 {
                    proof_bus.push(BusInteraction::provide(
                        BusId::PublicExport,
                        [
                            BabyBear::from_u64(step.id.raw() as u64),
                            BabyBear::from_u64(step.hyps.raw() as u64),
                            BabyBear::from_u64(step.concl.raw() as u64),
                            BabyBear::ZERO,
                        ],
                        1,
                    ));
                }
            }
            proof_tbl.pad_to_power_of_two(8);
            tables.push((ChipKind::ProofRuleTable, proof_tbl));
            chip_interactions.push((ChipKind::ProofRuleTable, proof_bus));

            // 7. ComputeTable
            let mut comp_tbl = SoaTable::new(
                format!("seg{seg_idx}_ComputeTable"),
                ChipKind::ComputeTable.col_names(),
                32,
                budget.clone(),
            );
            let mut comp_bus = Vec::new();
            if include_base_tables {
                for trace in compute_traces {
                    for row in &trace.rows {
                        let is_cr = u32::from(row.op == CvOp::CallRet);
                        let bmult = if is_cr == 1 {
                            *compute_consumers
                                .get(&(row.trace_id, row.fn_id))
                                .unwrap_or(&0)
                        } else {
                            0
                        };
                        let is_add = u32::from(row.op == CvOp::Add);
                        let is_sub = u32::from(row.op == CvOp::Sub);
                        let is_mul = u32::from(row.op == CvOp::Mul);
                        let is_divmod = u32::from(row.op == CvOp::Div || row.op == CvOp::Mod);
                        let is_eq = u32::from(row.op == CvOp::Eq);
                        comp_tbl.push_row(&[
                            BabyBear::ONE,
                            BabyBear::from_u64(row.trace_id as u64),
                            BabyBear::from_u64(row.step as u64),
                            BabyBear::from_u64(row.fn_id as u64),
                            BabyBear::new(row.op as u32),
                            BabyBear::from_u64(row.arg0 as u64),
                            BabyBear::from_u64(row.arg1 as u64),
                            BabyBear::from_u64(row.out as u64),
                            BabyBear::from_u64(row.aux0 as u64),
                            BabyBear::from_u64(row.aux1 as u64),
                            BabyBear::new(is_cr),
                            BabyBear::from_u64(bmult as u64),
                            BabyBear::new(is_add),
                            BabyBear::new(is_sub),
                            BabyBear::new(is_mul),
                            BabyBear::new(is_divmod),
                            BabyBear::new(is_eq),
                        ]);
                        if is_cr == 1 && bmult > 0 {
                            comp_bus.push(BusInteraction::provide(
                                BusId::ComputeBridge,
                                [
                                    BabyBear::from_u64(row.trace_id as u64),
                                    BabyBear::from_u64(row.fn_id as u64),
                                    BabyBear::ZERO,
                                    BabyBear::ZERO,
                                ],
                                bmult,
                            ));
                        }
                    }
                }
            }
            comp_tbl.pad_to_power_of_two(8);
            tables.push((ChipKind::ComputeTable, comp_tbl));
            chip_interactions.push((ChipKind::ComputeTable, comp_bus));

            // Compute exact boundary interactions for this segment = negation of net unbalanced bus items!
            // Summing `boundary_interactions` across all segments equals `statement.public_bus_interactions()`.
            let mut net: HashMap<(BusId, [BabyBear; 4]), i64> = HashMap::new();
            for (_, inters) in &chip_interactions {
                for inter in inters {
                    *net.entry((inter.bus, inter.values)).or_insert(0) += inter.multiplicity as i64;
                }
            }
            let mut boundary_interactions = Vec::new();
            for ((bus, values), bal) in net {
                if bal != 0 {
                    boundary_interactions.push(BusInteraction {
                        bus,
                        values,
                        multiplicity: (-bal) as i32,
                    });
                }
            }

            segments.push(IrSegment {
                segment_id: seg_idx,
                tables,
                chip_interactions,
                boundary_interactions,
                proof_step_range: (step_start, step_end),
            });
        }

        Self {
            segments,
            statement,
        }
    }

    /// Sanity-check global LogUp bus conservation across ALL segments + public statement.
    /// Returns true iff every bus tuple balances to exact 0!
    pub fn verify_bus_conservation(&self) -> bool {
        let mut net: HashMap<(BusId, [BabyBear; 4]), i64> = HashMap::new();
        for seg in &self.segments {
            for (_, inters) in &seg.chip_interactions {
                for inter in inters {
                    *net.entry((inter.bus, inter.values)).or_insert(0) += inter.multiplicity as i64;
                }
            }
        }
        for pub_inter in self.statement.public_bus_interactions() {
            *net.entry((pub_inter.bus, pub_inter.values)).or_insert(0) +=
                pub_inter.multiplicity as i64;
        }
        net.values().all(|&v| v == 0)
    }
}
