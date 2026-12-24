mod dag;
use crate::ast_hash::{
    PublicHypSetAst, PublicTermAst, TAG_ABS, TAG_BVAR, TAG_COMB, TAG_CONST, TAG_FVAR,
    canonical_sort_key, symbol_fingerprint,
};
use crate::bus::{ExportedTheorem, PublicAxiom, PublicStatement};
use crate::slot_specs::{CONST_EQ_ID, EMPTY_HYPS_ID, eval_chip_logup_slots};
use crate::tables::{
    ChipKind, eq_cols, hyp_cols, proof_cols, sort_cols, subst_cols, term_cols, type_cols,
};
use crate::witness::Consumers;
use hashbrown::{HashMap, HashSet};
use std::sync::Arc;
use zkhol_compute::ComputeTrace;
use zkhol_field::{BabyBear, Ext4};
use zkhol_hol::{
    HolKernel, HypOpKind, HypSetKey, RuleTag, SortWitnessKind, SubstKind, TCON_FUN, TermId,
    TermKey, ThmId, TypeKey,
};
use zkhol_store::{MemoryBudget, SoaTable, SsdError, SsdStreamStore};

/// Split the last partial IR table once if this saves at least 8192 padded rows.
pub fn proof_segment_count(steps: usize, cap: usize) -> usize {
    let cap = cap.max(1);
    let count = steps.div_ceil(cap).max(1);
    let tail = steps % cap;
    if tail <= 16384 || !cap.is_power_of_two() {
        return count;
    }
    let domain = tail.next_power_of_two();
    count + usize::from(tail <= domain / 2 + domain / 4)
}

/// Self-contained Relational SSA IR segment bounded in proof-rule row count.
#[derive(Debug)]
pub struct IrSegment {
    pub segment_id: usize,
    pub tables: Vec<(ChipKind, SoaTable)>,
    pub proof_step_range: (usize, usize),
}

/// Complete lowered Typed Relational SSA Proof IR program with full canonical AST public statement.
#[derive(Debug)]
pub struct RelationalIrProgram {
    pub segments: Vec<IrSegment>,
    pub statement: PublicStatement,
    dag: dag::Dag,
}

/// Extracted `EqTable` row for a term `eq_term_id == ((= lhs_id) rhs_id)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct EqRow {
    eq_term_id: u32,
    eq_app_id: u32,
    eq_const_id: u32,
    lhs_id: u32,
    rhs_id: u32,
}

fn extract_eq_row(kernel: &HolKernel, term: TermId) -> Option<EqRow> {
    if let TermKey::Comb {
        func: app_id,
        arg: rhs_id,
        ..
    } = *kernel.terms.get(term)
    {
        if let TermKey::Comb {
            func: eq_const_id,
            arg: lhs_id,
            ..
        } = *kernel.terms.get(app_id)
        {
            if let TermKey::Const { const_id, .. } = *kernel.terms.get(eq_const_id) {
                if const_id.0 == CONST_EQ_ID {
                    return Some(EqRow {
                        eq_term_id: term.raw(),
                        eq_app_id: app_id.raw(),
                        eq_const_id: eq_const_id.raw(),
                        lhs_id: lhs_id.raw(),
                        rhs_id: rhs_id.raw(),
                    });
                }
            }
        }
    }
    None
}

/// Transpose set and operation rows directly into their final columns.
/// Recursive operations can read earlier providers, so fill both counts last.
fn build_hyp_table(
    kernel: &HolKernel,
    consumers: &mut Consumers,
    dag: &mut dag::Dag,
    digests: &[u32],
    budget: Arc<MemoryBudget>,
) -> Result<SoaTable, SsdError> {
    use hyp_cols as h;
    let hyps = &kernel.hyps;
    let sets = hyps.dag.iter().map(|(id, key, _)| {
        let mut row = [BabyBear::ZERO; h::WIDTH];
        row[h::ACTIVE] = BabyBear::ONE;
        row[h::SET_ID] = BabyBear::new(id.raw());
        row[h::DIG_MULT] = BabyBear::new(digests[id.raw() as usize]);
        match *key {
            HypSetKey::Empty => row[h::IS_EMPTY] = BabyBear::ONE,
            HypSetKey::Cons { head, tail } => {
                row[h::IS_CONS] = BabyBear::ONE;
                row[h::HEAD_TERM] = BabyBear::new(head.raw());
                row[h::TAIL_SET] = BabyBear::new(tail.raw());
            }
        }
        dag.push_hyp(&row);
        row
    });
    let ops = hyps.ops.iter().map(|op| consumers.hyp_row(kernel, op));
    let mut table = SoaTable::try_from_rows(
        "seg0_HypSetTable",
        ChipKind::HypSetTable.col_names(),
        hyps.dag.len() + hyps.ops.len(),
        budget,
        sets.chain(ops),
    )?;
    let counts = std::mem::take(&mut consumers.structures);
    for (mult, &count) in table
        .col_slice_mut(h::STRUCT_MULT)
        .unwrap()
        .iter_mut()
        .zip(&counts[1..])
    {
        *mult = BabyBear::new(count);
    }
    let counts = std::mem::take(&mut consumers.ops);
    let mult = &mut table.col_slice_mut(h::OP_MULT).unwrap()[hyps.dag.len()..];
    for (dst, op) in mult.iter_mut().zip(&hyps.ops) {
        let key = (
            op.kind as u32,
            op.lhs.raw(),
            op.rhs,
            op.result.raw(),
            op.var_ty.raw(),
        );
        *dst = BabyBear::new(counts.get(&key).copied().unwrap_or(0));
    }
    Ok(table)
}

impl PublicStatement {
    /// Derive the public statement and the logical table dimensions.
    /// Use `try_lower` for a custom budget and fallible allocation.
    pub fn from_kernel(
        kernel: &HolKernel,
        compute_traces: &[ComputeTrace],
        exported: &[(String, ThmId)],
    ) -> Self {
        RelationalIrProgram::lower(
            kernel,
            compute_traces,
            exported,
            Self::MAX_TABLE_ROWS,
            MemoryBudget::default_cpu(),
        )
        .statement
    }

    fn declarations(
        kernel: &HolKernel,
        compute_traces: &[ComputeTrace],
        exported: &[(String, ThmId)],
    ) -> Self {
        let exported_theorems = exported
            .iter()
            .map(|(name, tid)| {
                let step = kernel.get_thm(*tid);
                ExportedTheorem {
                    name: name.clone(),
                    hyps_ast: PublicHypSetAst::from_kernel(kernel, step.hyps),
                    concl_ast: PublicTermAst::from_kernel(kernel, step.concl),
                    pretty: kernel.format_thm(*tid),
                }
            })
            .collect();
        let axioms_used = kernel
            .axioms_used()
            .iter()
            .map(|(label, tid)| PublicAxiom {
                label: label.clone(),
                prop_ast: PublicTermAst::from_kernel(kernel, kernel.get_thm(*tid).concl),
                pretty: kernel.format_thm(*tid),
            })
            .collect();
        Self {
            table_domains: [0; ChipKind::ALL.len()],
            theory: crate::theory::Theory::from_kernel(kernel),
            semantics: crate::semantics::PublicSemantics::new(kernel, compute_traces),
            exported_theorems,
            axioms_used,
            total_proof_steps: kernel.steps().len(),
            total_compute_steps: compute_traces.iter().map(|t| t.rows.len()).sum(),
        }
    }
}

impl RelationalIrProgram {
    /// Lower a verified `HolKernel` (+ optional CV compute traces) into the multi-table
    /// cryptographically hardened Relational SSA IR, partitioned into segments of `max_segment_rows`.
    pub fn lower(
        kernel: &HolKernel,
        compute_traces: &[ComputeTrace],
        exported: &[(String, ThmId)],
        max_segment_rows: usize,
        budget: Arc<MemoryBudget>,
    ) -> Self {
        Self::try_lower(
            kernel,
            compute_traces,
            exported,
            max_segment_rows,
            budget,
            None,
        )
        .expect("IR lowering failed. Use try_lower for fallible allocation")
    }

    pub fn try_lower(
        kernel: &HolKernel,
        compute_traces: &[ComputeTrace],
        exported: &[(String, ThmId)],
        max_segment_rows: usize,
        budget: Arc<MemoryBudget>,
        ssd: Option<&SsdStreamStore>,
    ) -> Result<Self, SsdError> {
        let base_nodes = kernel.types.dag.len() + kernel.terms.dag.len() + kernel.hyps.dag.len();
        let scratch = (kernel.steps().len() as u64)
            .saturating_mul(96)
            .saturating_add((base_nodes as u64).saturating_mul(256))
            .saturating_add(
                (compute_traces
                    .iter()
                    .map(|t| t.rows.len() as u64)
                    .sum::<u64>())
                .saturating_mul(512),
            );
        let _scratch = budget.try_reserve(scratch, "IR lookup planning")?;
        let _public = budget.try_reserve(
            dag::public_bytes(kernel, exported),
            "expanded public statement",
        )?;
        let exported_set: HashSet<u32> = exported.iter().map(|(_, tid)| tid.raw()).collect();

        let mut dag = dag::Dag::default();
        let mut statement = PublicStatement::declarations(kernel, compute_traces, exported);
        let normalized = statement.semantics.binary_kernel(kernel);
        let kernel = normalized.as_ref().unwrap_or(kernel);
        let sharing = kernel.terms.inst_sharing();
        let mut consumers = Consumers::new(kernel.hyps.dag.len());
        let mut extra = crate::semantics::Lowering::new(
            kernel,
            &sharing,
            &statement,
            compute_traces,
            budget.clone(),
            &mut consumers,
        )?;

        // ---------------------------------------------------------------------
        // Pass 1: Collect ALL cross-table consumers so every provider table gets
        // exact multiplicities. Semantic lookups are routed by `semantics::plan`.
        // ---------------------------------------------------------------------
        // DAG and proof IDs are dense and one-based. Keep slot zero for NULL.
        let mut type_dig_consumers = vec![0u32; kernel.types.dag.len() + 1];
        let mut fun_type_consumers = vec![0u32; kernel.types.dag.len() + 1];
        let mut term_dig_consumers = vec![0u32; kernel.terms.dag.len() + 1];
        let mut term_struct_consumers = vec![0u32; kernel.terms.dag.len() + 1];
        let mut eq_consumers = vec![0u32; kernel.terms.dag.len() + 1];
        let mut hyp_dig_consumers = vec![0u32; kernel.hyps.dag.len() + 1];
        let hyp_op_consumers = &mut consumers.ops;
        let mut thm_consumers = vec![0u32; kernel.steps().len() + 1];
        let mut compute_consumers: HashMap<(u32, u32, u32, u32), u32> = HashMap::new();

        // 1a. TypeTable self-consumers (TCon args)
        for (_, key, _) in kernel.types.dag.iter() {
            if let TypeKey::TCon { args, .. } = key {
                for &a in args.iter().take(2) {
                    type_dig_consumers[a.raw() as usize] += 1;
                }
            }
        }

        // 1b. TermTable consumers (ty_id, child terms, binder_ty, FunType)
        for (_, key, _) in kernel.terms.dag.iter() {
            type_dig_consumers[key.ty().raw() as usize] += 1;
            match *key {
                TermKey::Comb { func, arg, .. } => {
                    term_dig_consumers[func.raw() as usize] += 1;
                    term_dig_consumers[arg.raw() as usize] += 1;
                    let func_ty = kernel.terms.type_of(func);
                    fun_type_consumers[func_ty.raw() as usize] += 1;
                }
                TermKey::Abs {
                    binder_ty,
                    body,
                    ty,
                } => {
                    type_dig_consumers[binder_ty.raw() as usize] += 1;
                    term_dig_consumers[body.raw() as usize] += 1;
                    fun_type_consumers[ty.raw() as usize] += 1;
                }
                _ => {}
            }
        }

        // 1c. HypSetTable Cons consumers (head term, tail set)
        for (_, key, _) in kernel.hyps.dag.iter() {
            if let HypSetKey::Cons { head, tail } = *key {
                term_dig_consumers[head.raw() as usize] += 1;
                hyp_dig_consumers[tail.raw() as usize] += 1;
            }
        }

        // 1d. SortClassTable consumers (type_id)
        for w in kernel.sorts.witnesses() {
            type_dig_consumers[w.type_id.raw() as usize] += 1;
        }

        // Helper to register an EqTerm consumption
        let mut register_eq = |tid: TermId| {
            eq_consumers[tid.raw() as usize] += 1;
        };

        // 1f. ProofRuleTable consumers across ALL steps
        for step in kernel.steps() {
            term_dig_consumers[step.concl.raw() as usize] += 1;
            hyp_dig_consumers[step.hyps.raw() as usize] += 1;
            if !step.prem1.is_null() {
                thm_consumers[step.prem1.raw() as usize] += 1;
            }
            if !step.prem2.is_null() {
                thm_consumers[step.prem2.raw() as usize] += 1;
            }

            let p1 = if !step.prem1.is_null() {
                Some(kernel.get_thm(step.prem1))
            } else {
                None
            };
            let p2 = if !step.prem2.is_null() {
                Some(kernel.get_thm(step.prem2))
            } else {
                None
            };

            match step.rule {
                RuleTag::Refl => {
                    register_eq(step.concl);
                }
                RuleTag::Trans => {
                    let s1 = p1.unwrap();
                    let s2 = p2.unwrap();
                    register_eq(step.concl);
                    register_eq(s1.concl);
                    register_eq(s2.concl);
                    *hyp_op_consumers
                        .entry((
                            HypOpKind::Union as u32,
                            s1.hyps.raw(),
                            s2.hyps.raw(),
                            step.hyps.raw(),
                            0,
                        ))
                        .or_insert(0) += 1;
                }
                RuleTag::MkComb => {
                    let s1 = p1.unwrap();
                    let s2 = p2.unwrap();
                    register_eq(step.concl);
                    register_eq(s1.concl);
                    register_eq(s2.concl);
                    let (eq_lhs, eq_rhs) = kernel.terms.dest_eq(step.concl).unwrap();
                    term_struct_consumers[eq_lhs.raw() as usize] += 1;
                    term_struct_consumers[eq_rhs.raw() as usize] += 1;
                    *hyp_op_consumers
                        .entry((
                            HypOpKind::Union as u32,
                            s1.hyps.raw(),
                            s2.hyps.raw(),
                            step.hyps.raw(),
                            0,
                        ))
                        .or_insert(0) += 1;
                }
                RuleTag::Abs => {
                    let s1 = p1.unwrap();
                    register_eq(step.concl);
                    register_eq(s1.concl);
                    let (eq_lhs, eq_rhs) = kernel.terms.dest_eq(step.concl).unwrap();
                    term_struct_consumers[eq_lhs.raw() as usize] += 1;
                    term_struct_consumers[eq_rhs.raw() as usize] += 1;
                    *hyp_op_consumers
                        .entry((
                            HypOpKind::NotFv as u32,
                            s1.hyps.raw(),
                            step.aux1,
                            EMPTY_HYPS_ID,
                            step.aux2,
                        ))
                        .or_insert(0) += 1;
                    let (left, right) = kernel.terms.dest_eq(s1.concl).unwrap();
                    for (src, abs) in [(left, eq_lhs), (right, eq_rhs)] {
                        let TermKey::Abs { body, .. } = *kernel.terms.get(abs) else {
                            unreachable!()
                        };
                        *consumers
                            .closes
                            .entry((step.aux2, step.aux1, src.raw(), body.raw()))
                            .or_default() += 1;
                    }
                }
                RuleTag::Beta => {
                    register_eq(step.concl);
                    let (redex, _rhs) = kernel.terms.dest_eq(step.concl).unwrap();
                    let lam = match *kernel.terms.get(redex) {
                        TermKey::Comb { func, .. } => func,
                        _ => unreachable!(),
                    };
                    term_struct_consumers[redex.raw() as usize] += 1;
                    term_struct_consumers[lam.raw() as usize] += 1;
                    let TermKey::Abs { body, .. } = *kernel.terms.get(lam) else {
                        unreachable!()
                    };
                    extra.subst_reads[kernel.terms.open_root(TermId::new(step.aux2), body)] += 1;
                }
                RuleTag::Assume => {
                    *hyp_op_consumers
                        .entry((
                            HypOpKind::Singleton as u32,
                            EMPTY_HYPS_ID,
                            step.concl.raw(),
                            step.hyps.raw(),
                            0,
                        ))
                        .or_insert(0) += 1;
                }
                RuleTag::EqMp => {
                    let s1 = p1.unwrap();
                    let s2 = p2.unwrap();
                    register_eq(s1.concl);
                    *hyp_op_consumers
                        .entry((
                            HypOpKind::Union as u32,
                            s1.hyps.raw(),
                            s2.hyps.raw(),
                            step.hyps.raw(),
                            0,
                        ))
                        .or_insert(0) += 1;
                }
                RuleTag::DeductAntisym => {
                    let s1 = p1.unwrap();
                    let s2 = p2.unwrap();
                    register_eq(step.concl);
                    // aux1 = h1 \ {q}, aux2 = h2 \ {p}, hyps = union(aux1, aux2)
                    *hyp_op_consumers
                        .entry((
                            HypOpKind::Union as u32,
                            step.aux1,
                            step.aux2,
                            step.hyps.raw(),
                            0,
                        ))
                        .or_insert(0) += 1;
                    *hyp_op_consumers
                        .entry((
                            HypOpKind::Remove as u32,
                            s1.hyps.raw(),
                            s2.concl.raw(),
                            step.aux1,
                            0,
                        ))
                        .or_insert(0) += 1;
                    *hyp_op_consumers
                        .entry((
                            HypOpKind::Remove as u32,
                            s2.hyps.raw(),
                            s1.concl.raw(),
                            step.aux2,
                            0,
                        ))
                        .or_insert(0) += 1;
                }
                RuleTag::InstType | RuleTag::Inst => {} // Counted with the hypothesis images.
                RuleTag::DefineConst | RuleTag::DefineType => {
                    if step.rule == RuleTag::DefineType {
                        term_dig_consumers[p1.unwrap().concl.raw() as usize] += 1;
                    }
                    register_eq(step.concl);
                }
                RuleTag::Axiom => {}
                RuleTag::ComputeEval => {
                    register_eq(step.concl);
                    let (lhs, rhs) = kernel.terms.dest_eq(step.concl).unwrap();
                    *compute_consumers
                        .entry((step.aux1, step.aux2, lhs.raw(), rhs.raw()))
                        .or_insert(0) += 1;
                }
            }
        }

        // 1g. EqTable itself consumes 3 TermStruct lookups per EqRow
        // Dense iteration preserves the canonical order of distinct equalities.
        let mut eq_rows = Vec::new();
        for (id, &count) in eq_consumers.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let r = extract_eq_row(kernel, TermId::new(id as u32))
                .expect("valid equality term in HOL+ kernel");
            eq_rows.push(r);
            term_struct_consumers[r.eq_term_id as usize] += 1;
            term_struct_consumers[r.eq_app_id as usize] += 1;
            term_struct_consumers[r.eq_const_id as usize] += 1;
        }

        // NotFv operations add close roots before we propagate substitution reads.
        let mut hyp_table = Some(build_hyp_table(
            kernel,
            &mut consumers,
            &mut dag,
            &hyp_dig_consumers,
            budget.clone(),
        )?);
        drop(hyp_dig_consumers);

        // ---------------------------------------------------------------------
        // Include NotFv and ABS roots. Only live providers read term
        // digests and structures, regardless of their incoming multiplicity.
        let witnesses = kernel.terms.subst_witnesses();
        for (w, count) in witnesses.iter().zip(&mut extra.subst_reads) {
            if w.kind == SubstKind::CloseFVar && w.depth == 0 {
                let key = (
                    w.close_ty.raw(),
                    w.aux_param,
                    w.src_term.raw(),
                    w.dst_term.raw(),
                );
                *count += consumers.closes.remove(&key).unwrap_or(0);
            }
        }
        sharing.propagate_subst_reads(&mut extra.subst_reads);
        drop(sharing);
        extra.substitutions(kernel)?;
        let mut subst_rows = 0;
        for (w, &count) in witnesses.iter().zip(&extra.subst_reads) {
            if count == 0 {
                continue;
            }
            subst_rows += 1;
            for id in [w.src_term.raw(), w.dst_term.raw()] {
                term_dig_consumers[id as usize] += 1;
                term_struct_consumers[id as usize] += 1;
            }
        }

        // Pass 2: Materialize the 9 SoA tables across topological segments.
        // ---------------------------------------------------------------------
        let total_steps = kernel.steps().len();
        let seg_cap = max_segment_rows.clamp(1, PublicStatement::MAX_TABLE_ROWS);
        let num_segments = proof_segment_count(total_steps, seg_cap);

        let _metadata = budget.try_reserve(
            (num_segments as u64).saturating_mul(8192),
            "segment metadata",
        )?;
        let mut segments = Vec::with_capacity(num_segments);
        let mut spilling = false;

        let mut cursor = 0;
        for seg_idx in 0..num_segments {
            let step_start = cursor;
            let remaining = total_steps - cursor;
            let length = if remaining < seg_cap && seg_idx + 1 < num_segments {
                remaining.next_power_of_two() / 2
            } else {
                remaining.min(seg_cap)
            };
            cursor += length;
            let step_end = cursor;
            let include_base = seg_idx == 0;

            let mut tables: Vec<(ChipKind, SoaTable)> = Vec::new();

            if include_base {
                // 1. TypeTable
                let mut type_tbl = SoaTable::try_new(
                    format!("seg{seg_idx}_TypeTable"),
                    ChipKind::TypeTable.col_names(),
                    kernel.types.dag.len(),
                    budget.clone(),
                )?;
                for (id, key, _) in kernel.types.dag.iter() {
                    let bmult = type_dig_consumers[id.raw() as usize];
                    let fmult = fun_type_consumers[id.raw() as usize];
                    let mut row = [BabyBear::ZERO; 19];
                    row[type_cols::ACTIVE] = BabyBear::ONE;
                    row[type_cols::TYPE_ID] = BabyBear::from_u64(id.raw() as u64);
                    row[type_cols::BUS_MULT] = BabyBear::from_u64(bmult as u64);
                    row[type_cols::FUN_MULT] = BabyBear::from_u64(fmult as u64);

                    match key {
                        TypeKey::TVar { name_id, sort_id } => {
                            let (slo, shi) = symbol_fingerprint(kernel.types.tvar_name(*name_id));
                            let skey = canonical_sort_key(kernel, *sort_id);
                            let (klo, khi) = symbol_fingerprint(&skey);
                            row[type_cols::SORT_ID] = BabyBear::new(sort_id.raw());
                            row[type_cols::IS_TVAR] = BabyBear::ONE;
                            row[type_cols::SYM_LO] = slo;
                            row[type_cols::SYM_HI] = shi;
                            row[type_cols::SORT_LO] = klo;
                            row[type_cols::SORT_HI] = khi;
                        }
                        TypeKey::TCon { con_id, args } => {
                            let info = kernel.types.tcon_info(*con_id);
                            let (slo, shi) = symbol_fingerprint(&crate::semantics::spine::symbol(
                                &info.name, info.arity,
                            ));
                            let a0 = args.first().map(|x| x.raw()).unwrap_or(0);
                            let a1 = args.get(1).map(|x| x.raw()).unwrap_or(0);
                            row[type_cols::CON_ID] = BabyBear::new(con_id.0);
                            row[type_cols::IS_TCON] = BabyBear::ONE;
                            row[type_cols::IS_FUN] = BabyBear::from_bool(*con_id == TCON_FUN);
                            row[type_cols::SYM_LO] = slo;
                            row[type_cols::SYM_HI] = shi;
                            row[type_cols::ARITY] = BabyBear::from_u64(args.len() as u64);
                            row[type_cols::ARG0] = BabyBear::from_u64(a0 as u64);
                            row[type_cols::ARG1] = BabyBear::from_u64(a1 as u64);
                            row[type_cols::HAS_ARG0] = BabyBear::from_bool(!args.is_empty());
                            row[type_cols::HAS_ARG1] = BabyBear::from_bool(args.len() >= 2);
                        }
                    }
                    extra.reads.row(ChipKind::TypeTable, &row);
                    dag.push_type(&row);
                    type_tbl.try_push_row(&row)?;
                }
                type_tbl.try_pad(8)?;
                tables.push((ChipKind::TypeTable, type_tbl));

                // 2. TermTable
                let rows = kernel.terms.dag.iter().map(|(id, key, meta)| {
                    let bmult = term_dig_consumers[id.raw() as usize];
                    let smult = term_struct_consumers[id.raw() as usize];
                    let mut row = [BabyBear::ZERO; 20];
                    row[term_cols::ACTIVE] = BabyBear::ONE;
                    row[term_cols::TERM_ID] = BabyBear::from_u64(id.raw() as u64);
                    row[term_cols::TY_ID] = BabyBear::from_u64(key.ty().raw() as u64);
                    row[term_cols::FV_FP] = meta.fv_fingerprint;
                    row[term_cols::BUS_MULT] = BabyBear::from_u64(bmult as u64);
                    row[term_cols::STRUCT_MULT] = BabyBear::from_u64(smult as u64);

                    match *key {
                        TermKey::BVar { index, .. } => {
                            row[term_cols::IS_BVAR] = BabyBear::ONE;
                            row[term_cols::TAG_NUM] = BabyBear::new(TAG_BVAR);
                            row[term_cols::ARG0] = BabyBear::from_u64(index as u64);
                        }
                        TermKey::FVar { name_id, .. } => {
                            let (slo, shi) = symbol_fingerprint(kernel.terms.var_name(name_id));
                            row[term_cols::IS_FVAR] = BabyBear::ONE;
                            row[term_cols::TAG_NUM] = BabyBear::new(TAG_FVAR);
                            row[term_cols::SYM_LO] = slo;
                            row[term_cols::SYM_HI] = shi;
                            row[term_cols::ARG0] = BabyBear::from_u64(name_id as u64);
                        }
                        TermKey::Const { const_id, .. } => {
                            let (slo, shi) =
                                symbol_fingerprint(&kernel.terms.const_info(const_id).name);
                            row[term_cols::IS_CONST] = BabyBear::ONE;
                            row[term_cols::TAG_NUM] = BabyBear::new(TAG_CONST);
                            row[term_cols::SYM_LO] = slo;
                            row[term_cols::SYM_HI] = shi;
                            row[term_cols::ARG0] = BabyBear::from_u64(const_id.0 as u64);
                        }
                        TermKey::Comb { func, arg, .. } => {
                            let fty = kernel.terms.type_of(func);
                            let aty = kernel.terms.type_of(arg);
                            row[term_cols::IS_COMB] = BabyBear::ONE;
                            row[term_cols::TAG_NUM] = BabyBear::new(TAG_COMB);
                            row[term_cols::ARG0] = BabyBear::from_u64(func.raw() as u64);
                            row[term_cols::ARG1] = BabyBear::from_u64(arg.raw() as u64);
                            row[term_cols::FUNC_OR_BODY_TY] = BabyBear::from_u64(fty.raw() as u64);
                            row[term_cols::ARG_TY] = BabyBear::from_u64(aty.raw() as u64);
                        }
                        TermKey::Abs {
                            binder_ty, body, ..
                        } => {
                            let bty = kernel.terms.type_of(body);
                            row[term_cols::IS_ABS] = BabyBear::ONE;
                            row[term_cols::TAG_NUM] = BabyBear::new(TAG_ABS);
                            row[term_cols::ARG0] = BabyBear::from_u64(binder_ty.raw() as u64);
                            row[term_cols::ARG1] = BabyBear::from_u64(body.raw() as u64);
                            row[term_cols::FUNC_OR_BODY_TY] = BabyBear::from_u64(bty.raw() as u64);
                            row[term_cols::ARG_TY] = BabyBear::from_u64(bty.raw() as u64);
                        }
                    }
                    dag.push_term(&row);
                    row
                });
                let mut term_tbl = SoaTable::try_from_rows(
                    format!("seg{seg_idx}_TermTable"),
                    ChipKind::TermTable.col_names(),
                    kernel.terms.dag.len(),
                    budget.clone(),
                    rows,
                )?;
                term_tbl.try_pad(8)?;
                tables.push((ChipKind::TermTable, term_tbl));

                // 3. EqTable (7 cols)
                let rows = eq_rows.iter().map(|r| {
                    let mult = eq_consumers[r.eq_term_id as usize];
                    let mut row = [BabyBear::ZERO; 7];
                    row[eq_cols::ACTIVE] = BabyBear::ONE;
                    row[eq_cols::EQ_TERM_ID] = BabyBear::from_u64(r.eq_term_id as u64);
                    row[eq_cols::EQ_APP_ID] = BabyBear::from_u64(r.eq_app_id as u64);
                    row[eq_cols::EQ_CONST_ID] = BabyBear::from_u64(r.eq_const_id as u64);
                    row[eq_cols::LHS_ID] = BabyBear::from_u64(r.lhs_id as u64);
                    row[eq_cols::RHS_ID] = BabyBear::from_u64(r.rhs_id as u64);
                    row[eq_cols::EQ_MULT] = BabyBear::from_u64(mult as u64);
                    row
                });
                let mut eq_tbl = SoaTable::try_from_rows(
                    format!("seg{seg_idx}_EqTable"),
                    ChipKind::EqTable.col_names(),
                    eq_rows.len(),
                    budget.clone(),
                    rows,
                )?;
                eq_tbl.try_pad(8)?;
                tables.push((ChipKind::EqTable, eq_tbl));

                // 4. HypSetTable
                let mut hyp_tbl = hyp_table.take().unwrap();
                hyp_tbl.try_pad(8)?;
                tables.push((ChipKind::HypSetTable, hyp_tbl));

                // 5. SortClassTable
                let mut sort_tbl = SoaTable::try_new(
                    format!("seg{seg_idx}_SortClassTable"),
                    ChipKind::SortClassTable.col_names(),
                    kernel.sorts.witnesses().len(),
                    budget.clone(),
                )?;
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
                    let mut row = [BabyBear::ZERO; 24];
                    row[sort_cols::K_TOP + ktag as usize - 1] = BabyBear::ONE;
                    row[sort_cols::ACTIVE] = BabyBear::ONE;
                    row[sort_cols::WITNESS_ID] = BabyBear::from_u64(w.id as u64);
                    row[sort_cols::TYPE_ID] = BabyBear::from_u64(w.type_id.raw() as u64);
                    row[sort_cols::SORT_ID] = BabyBear::from_u64(w.sort_id.raw() as u64);
                    row[sort_cols::KIND_TAG] = BabyBear::new(ktag);
                    row[sort_cols::ARG0] = BabyBear::from_u64(a0 as u64);
                    row[sort_cols::ARG1] = BabyBear::from_u64(a1 as u64);
                    row[sort_cols::BUS_MULT] = BabyBear::ZERO;
                    extra.sort(kernel, w, &mut row)?;
                    extra.reads.row(ChipKind::SortClassTable, &row);
                    sort_tbl.try_push_row(&row)?;
                }
                sort_tbl.try_pad(8)?;
                tables.push((ChipKind::SortClassTable, sort_tbl));

                // 6. SubstTable
                let subst_reads = std::mem::take(&mut extra.subst_reads);
                let rows = witnesses.iter().zip(subst_reads).filter_map(|(w, count)| {
                    if count == 0 {
                        return None;
                    }
                    let mut row = consumers.subst_row(kernel, w, count);
                    if matches!(w.kind, SubstKind::TermSubst | SubstKind::TypeInst) {
                        (row[subst_cols::SUBST_ID], row[subst_cols::AUX_PARAM]) =
                            extra.binding(w.subst_id);
                    }
                    if w.kind == SubstKind::TypeInst {
                        extra.reads.row(ChipKind::SubstTable, &row);
                    }
                    Some(row)
                });
                let mut subst_tbl = SoaTable::try_from_rows(
                    format!("seg{seg_idx}_SubstTable"),
                    ChipKind::SubstTable.col_names(),
                    subst_rows,
                    budget.clone(),
                    rows,
                )?;
                subst_tbl.try_pad(8)?;
                tables.push((ChipKind::SubstTable, subst_tbl));

                // 7. ProofRuleTable
            }
            let rows = kernel.steps()[step_start..step_end].iter().map(|step| {
                let mut row = [BabyBear::ZERO; proof_cols::WIDTH];
                for (prem, start) in [
                    (step.prem1, proof_cols::GAP1),
                    (step.prem2, proof_cols::GAP2),
                ] {
                    if !prem.is_null() {
                        let gap = step.id.raw() - prem.raw() - 1;
                        row[start..start + 4]
                            .copy_from_slice(&gap.to_le_bytes().map(|b| BabyBear::new(b as u32)));
                    }
                }
                row[proof_cols::ACTIVE] = BabyBear::ONE;
                row[proof_cols::THM_ID] = BabyBear::from_u64(step.id.raw() as u64);
                row[proof_cols::HYPS_ID] = BabyBear::from_u64(step.hyps.raw() as u64);
                row[proof_cols::CONCL_ID] = BabyBear::from_u64(step.concl.raw() as u64);
                row[proof_cols::CONCL_TY] =
                    BabyBear::from_u64(kernel.terms.type_of(step.concl).raw() as u64);

                let mult = thm_consumers[step.id.raw() as usize];
                row[proof_cols::THM_MULT] = BabyBear::from_u64(mult as u64);
                row[proof_cols::IS_EXPORTED] =
                    BabyBear::from_bool(exported_set.contains(&step.id.raw()));

                let p1 = if !step.prem1.is_null() {
                    let s = kernel.get_thm(step.prem1);
                    row[proof_cols::PREM1_ID] = BabyBear::from_u64(s.id.raw() as u64);
                    row[proof_cols::PREM1_H] = BabyBear::from_u64(s.hyps.raw() as u64);
                    row[proof_cols::PREM1_C] = BabyBear::from_u64(s.concl.raw() as u64);
                    row[proof_cols::HAS_PREM1] = BabyBear::ONE;
                    Some(s)
                } else {
                    None
                };
                let p2 = if !step.prem2.is_null() {
                    let s = kernel.get_thm(step.prem2);
                    row[proof_cols::PREM2_ID] = BabyBear::from_u64(s.id.raw() as u64);
                    row[proof_cols::PREM2_H] = BabyBear::from_u64(s.hyps.raw() as u64);
                    row[proof_cols::PREM2_C] = BabyBear::from_u64(s.concl.raw() as u64);
                    row[proof_cols::HAS_PREM2] = BabyBear::ONE;
                    Some(s)
                } else {
                    None
                };

                let set_concl_eq = |row: &mut [BabyBear; proof_cols::WIDTH]| {
                    let (l, r) = kernel.terms.dest_eq(step.concl).unwrap();
                    row[proof_cols::EQ_LHS] = BabyBear::from_u64(l.raw() as u64);
                    row[proof_cols::EQ_RHS] = BabyBear::from_u64(r.raw() as u64);
                    row[proof_cols::HAS_CONCL_EQ] = BabyBear::ONE;
                    (l, r)
                };
                let set_p1_eq = |row: &mut [BabyBear; proof_cols::WIDTH], s1_concl: TermId| {
                    let (l, r) = kernel.terms.dest_eq(s1_concl).unwrap();
                    row[proof_cols::P1_LHS] = BabyBear::from_u64(l.raw() as u64);
                    row[proof_cols::P1_RHS] = BabyBear::from_u64(r.raw() as u64);
                    row[proof_cols::HAS_P1_EQ] = BabyBear::ONE;
                    (l, r)
                };
                let set_p2_eq = |row: &mut [BabyBear; proof_cols::WIDTH], s2_concl: TermId| {
                    let (l, r) = kernel.terms.dest_eq(s2_concl).unwrap();
                    row[proof_cols::P2_LHS] = BabyBear::from_u64(l.raw() as u64);
                    row[proof_cols::P2_RHS] = BabyBear::from_u64(r.raw() as u64);
                    row[proof_cols::HAS_P2_EQ] = BabyBear::ONE;
                    (l, r)
                };

                match step.rule {
                    RuleTag::Refl => {
                        row[proof_cols::R_REFL] = BabyBear::ONE;
                        set_concl_eq(&mut row);
                        row[proof_cols::AUX1] = BabyBear::from_u64(step.aux1 as u64);
                    }
                    RuleTag::Trans => {
                        let s1 = p1.unwrap();
                        let s2 = p2.unwrap();
                        row[proof_cols::R_TRANS] = BabyBear::ONE;
                        set_concl_eq(&mut row);
                        set_p1_eq(&mut row, s1.concl);
                        set_p2_eq(&mut row, s2.concl);
                        row[proof_cols::HYP_OP_TAG] = BabyBear::new(HypOpKind::Union as u32);
                        row[proof_cols::HYP_OP_LHS] = BabyBear::from_u64(s1.hyps.raw() as u64);
                        row[proof_cols::HYP_OP_RHS] = BabyBear::from_u64(s2.hyps.raw() as u64);
                        row[proof_cols::HYP_OP_RES] = BabyBear::from_u64(step.hyps.raw() as u64);
                        row[proof_cols::HAS_HYP_OP1] = BabyBear::ONE;
                    }
                    RuleTag::MkComb => {
                        let s1 = p1.unwrap();
                        let s2 = p2.unwrap();
                        row[proof_cols::R_MK_COMB] = BabyBear::ONE;
                        set_concl_eq(&mut row);
                        set_p1_eq(&mut row, s1.concl);
                        set_p2_eq(&mut row, s2.concl);
                        row[proof_cols::HAS_TS1] = BabyBear::ONE;
                        row[proof_cols::HAS_TS2] = BabyBear::ONE;
                        row[proof_cols::HYP_OP_TAG] = BabyBear::new(HypOpKind::Union as u32);
                        row[proof_cols::HYP_OP_LHS] = BabyBear::from_u64(s1.hyps.raw() as u64);
                        row[proof_cols::HYP_OP_RHS] = BabyBear::from_u64(s2.hyps.raw() as u64);
                        row[proof_cols::HYP_OP_RES] = BabyBear::from_u64(step.hyps.raw() as u64);
                        row[proof_cols::HAS_HYP_OP1] = BabyBear::ONE;
                    }
                    RuleTag::Abs => {
                        let s1 = p1.unwrap();
                        row[proof_cols::R_ABS] = BabyBear::ONE;
                        let (abs_l, abs_r) = set_concl_eq(&mut row);
                        set_p1_eq(&mut row, s1.concl);
                        let (bty_l, closed_l) = match *kernel.terms.get(abs_l) {
                            TermKey::Abs {
                                binder_ty, body, ..
                            } => (binder_ty, body),
                            _ => unreachable!(),
                        };
                        let closed_r = match *kernel.terms.get(abs_r) {
                            TermKey::Abs { body, .. } => body,
                            _ => unreachable!(),
                        };
                        row[proof_cols::AUX1] = BabyBear::from_u64(step.aux1 as u64); // var_name_id
                        row[proof_cols::AUX2] = BabyBear::from_u64(bty_l.raw() as u64); // binder_ty
                        row[proof_cols::AUX3] = BabyBear::from_u64(closed_l.raw() as u64);
                        row[proof_cols::AUX4] = BabyBear::from_u64(closed_r.raw() as u64);
                        row[proof_cols::HAS_TS1] = BabyBear::ONE;
                        row[proof_cols::HAS_TS2] = BabyBear::ONE;
                        row[proof_cols::HYP_OP_TAG] = BabyBear::new(HypOpKind::NotFv as u32);
                        row[proof_cols::HYP_OP_LHS] = BabyBear::from_u64(s1.hyps.raw() as u64);
                        row[proof_cols::HYP_OP_RHS] = BabyBear::from_u64(step.aux1 as u64);
                        row[proof_cols::HYP_OP_RES] = BabyBear::from_u64(EMPTY_HYPS_ID as u64);
                        row[proof_cols::HAS_HYP_OP1] = BabyBear::ONE;
                    }
                    RuleTag::Beta => {
                        row[proof_cols::R_BETA] = BabyBear::ONE;
                        let (redex, _reduced) = set_concl_eq(&mut row);
                        let (lam, arg) = match *kernel.terms.get(redex) {
                            TermKey::Comb { func, arg, .. } => (func, arg),
                            _ => unreachable!(),
                        };
                        let (binder_ty, body) = match *kernel.terms.get(lam) {
                            TermKey::Abs {
                                binder_ty, body, ..
                            } => (binder_ty, body),
                            _ => unreachable!(),
                        };
                        row[proof_cols::P1_LHS] = BabyBear::from_u64(body.raw() as u64);
                        row[proof_cols::AUX1] = BabyBear::from_u64(binder_ty.raw() as u64);
                        row[proof_cols::AUX2] = BabyBear::from_u64(step.aux2 as u64); // subst_id
                        row[proof_cols::AUX3] = BabyBear::from_u64(lam.raw() as u64);
                        row[proof_cols::AUX4] = BabyBear::from_u64(arg.raw() as u64);
                        row[proof_cols::HAS_TS1] = BabyBear::ONE;
                        row[proof_cols::HAS_TS2] = BabyBear::ONE;
                        row[proof_cols::HAS_SUBST] = BabyBear::ONE;
                    }
                    RuleTag::Assume => {
                        row[proof_cols::R_ASSUME] = BabyBear::ONE;
                        row[proof_cols::HYP_OP_TAG] = BabyBear::new(HypOpKind::Singleton as u32);
                        row[proof_cols::HYP_OP_LHS] = BabyBear::from_u64(EMPTY_HYPS_ID as u64);
                        row[proof_cols::HYP_OP_RHS] = BabyBear::from_u64(step.concl.raw() as u64);
                        row[proof_cols::HYP_OP_RES] = BabyBear::from_u64(step.hyps.raw() as u64);
                        row[proof_cols::HAS_HYP_OP1] = BabyBear::ONE;
                    }
                    RuleTag::EqMp => {
                        let s1 = p1.unwrap();
                        let s2 = p2.unwrap();
                        row[proof_cols::R_EQMP] = BabyBear::ONE;
                        set_p1_eq(&mut row, s1.concl);
                        row[proof_cols::HYP_OP_TAG] = BabyBear::new(HypOpKind::Union as u32);
                        row[proof_cols::HYP_OP_LHS] = BabyBear::from_u64(s1.hyps.raw() as u64);
                        row[proof_cols::HYP_OP_RHS] = BabyBear::from_u64(s2.hyps.raw() as u64);
                        row[proof_cols::HYP_OP_RES] = BabyBear::from_u64(step.hyps.raw() as u64);
                        row[proof_cols::HAS_HYP_OP1] = BabyBear::ONE;
                    }
                    RuleTag::DeductAntisym => {
                        row[proof_cols::R_DEDUCT] = BabyBear::ONE;
                        set_concl_eq(&mut row);
                        row[proof_cols::AUX1] = BabyBear::from_u64(step.aux1 as u64); // h1 \ {q}
                        row[proof_cols::AUX2] = BabyBear::from_u64(step.aux2 as u64); // h2 \ {p}
                        row[proof_cols::HYP_OP_TAG] = BabyBear::new(HypOpKind::Union as u32);
                        row[proof_cols::HYP_OP_LHS] = BabyBear::from_u64(step.aux1 as u64);
                        row[proof_cols::HYP_OP_RHS] = BabyBear::from_u64(step.aux2 as u64);
                        row[proof_cols::HYP_OP_RES] = BabyBear::from_u64(step.hyps.raw() as u64);
                        row[proof_cols::HAS_HYP_OP1] = BabyBear::ONE;
                        row[proof_cols::HAS_HYP_OP2] = BabyBear::ONE;
                    }
                    RuleTag::InstType | RuleTag::Inst => {
                        if step.rule == RuleTag::InstType {
                            row[proof_cols::R_INST_TYPE] = BabyBear::ONE;
                            row[proof_cols::AUX2] = BabyBear::new(step.aux2);
                        } else {
                            row[proof_cols::R_INST] = BabyBear::ONE;
                        }
                        let (address, length) = extra.binding(step.aux1);
                        row[proof_cols::AUX1] = address;
                        row[proof_cols::AUX3] = length;
                        row[proof_cols::HAS_SUBST] = BabyBear::ONE;
                    }
                    RuleTag::DefineConst => {
                        row[proof_cols::R_DEF_CONST] = BabyBear::ONE;
                        set_concl_eq(&mut row);
                        row[proof_cols::AUX1] = BabyBear::from_u64(step.aux1 as u64);
                        row[proof_cols::AUX2] = BabyBear::from_u64(step.aux2 as u64);
                    }
                    RuleTag::DefineType => {
                        row[proof_cols::R_DEF_TYPE] = BabyBear::ONE;
                        set_concl_eq(&mut row);
                        row[proof_cols::AUX1] = BabyBear::from_u64(step.aux1 as u64);
                        row[proof_cols::AUX2] = BabyBear::from_u64(step.aux2 as u64);
                    }
                    RuleTag::Axiom => {
                        row[proof_cols::R_AXIOM] = BabyBear::ONE;
                        row[proof_cols::AUX1] = BabyBear::from_u64(step.aux1 as u64);
                    }
                    RuleTag::ComputeEval => {
                        row[proof_cols::R_COMPUTE] = BabyBear::ONE;
                        set_concl_eq(&mut row);
                        row[proof_cols::AUX1] = BabyBear::from_u64(step.aux1 as u64); // trace_id
                        row[proof_cols::AUX2] = BabyBear::from_u64(step.aux2 as u64); // fn_id
                    }
                }
                extra.reads.row(ChipKind::ProofRuleTable, &row);
                row
            });
            let mut proof_tbl = SoaTable::try_from_rows(
                format!("seg{seg_idx}_ProofRuleTable"),
                ChipKind::ProofRuleTable.col_names(),
                step_end - step_start,
                budget.clone(),
                rows,
            )?;
            proof_tbl.try_pad(8)?;
            tables.push((ChipKind::ProofRuleTable, proof_tbl));

            if include_base {
                // 8. ComputeTable
                let mut comp_tbl = SoaTable::try_new(
                    format!("seg{seg_idx}_ComputeTable"),
                    ChipKind::ComputeTable.col_names(),
                    32,
                    budget.clone(),
                )?;
                for trace in compute_traces {
                    for row in &trace.rows {
                        let mult = if row.is_top_bridge {
                            compute_consumers
                                .remove(&(row.trace_id, row.fn_id, row.aux0, row.aux1))
                                .unwrap_or(0)
                        } else {
                            0
                        };
                        let r = consumers.compute_row(row, mult);
                        extra.arithmetic(&r)?;
                        comp_tbl.try_push_row(&r)?;
                    }
                }
                comp_tbl.try_pad(8)?;
                tables.push((ChipKind::ComputeTable, comp_tbl));

                // 9. The global byte histogram belongs to the base segment only.
                let mut bytes = SoaTable::try_new(
                    format!("seg{seg_idx}_ByteTable"),
                    ChipKind::ByteTable.col_names(),
                    256,
                    budget.clone(),
                )?;
                if !thm_consumers.is_empty()
                    || extra.needs_bytes()
                    || consumers.bytes.iter().any(|&n| n != 0)
                {
                    for (value, &mult) in consumers.bytes.iter().enumerate() {
                        bytes.try_push_row(&[
                            BabyBear::ONE,
                            BabyBear::from(value),
                            BabyBear::new(mult),
                        ])?;
                    }
                }
                bytes.try_pad(8)?;
                tables.push((ChipKind::ByteTable, bytes));
            }
            let mut segment = IrSegment {
                segment_id: seg_idx,
                tables,
                proof_step_range: (step_start, step_end),
            };
            if !include_base {
                if let Some(store) = ssd {
                    let free = budget.available();
                    if free < budget.max_ram_bytes() / 3 {
                        spilling = true;
                    }
                    if free > budget.max_ram_bytes() / 2 {
                        spilling = false;
                    }
                    if spilling {
                        for (_, table) in &mut segment.tables {
                            table.spill_to_ssd(store)?;
                        }
                    }
                }
            }
            segments.push(segment);
        }

        for (kind, mut table) in extra.tables {
            table.try_pad(8)?;
            segments[0].tables.push((kind, table));
        }
        crate::semantics::plan(&mut segments[0], extra.reads);
        for (chip, table) in &segments[0].tables {
            if *chip == ChipKind::ProofRuleTable {
                statement.table_domains[*chip as usize] = statement.rule_domain();
            } else if table.col_slice(0).unwrap().iter().any(|v| !v.is_zero()) {
                statement.table_domains[*chip as usize] = table.num_rows();
            }
        }
        Ok(Self {
            segments,
            statement,
            dag,
        })
    }

    /// Compute the canonical AST digests `H_zeta(node)` for all interned types, terms, and hyp sets.
    pub fn compute_ast_digests(&self, zeta: Ext4) -> AstDigestLookup {
        self.dag.evaluate(zeta)
    }

    /// The prover can borrow tables for scheduling while it evaluates the immutable DAG.
    pub fn proving_inputs(
        &mut self,
    ) -> (&PublicStatement, &mut [IrSegment], impl FnOnce(Ext4) -> AstDigestLookup + '_) {
        (&self.statement, &mut self.segments, |zeta| self.dag.evaluate(zeta))
    }

    pub fn digest_bytes(&self) -> u64 {
        self.dag.digest_bytes()
    }

    /// Sanity-check exact global LogUp bus conservation across all tables and segments +
    /// PublicStatement (using the exact `eval_chip_logup_slots` formulas enforced by the STARK AIR!).
    pub fn verify_bus_conservation(&self) -> bool {
        self.check_bus_conservation(None).unwrap_or(false)
    }

    pub fn check_bus_conservation(&self, ssd: Option<&SsdStreamStore>) -> Result<bool, SsdError> {
        let zeta = Ext4::new(
            BabyBear::new(101),
            BabyBear::new(202),
            BabyBear::new(303),
            BabyBear::new(404),
        );
        let alpha = Ext4::new(
            BabyBear::new(111),
            BabyBear::new(222),
            BabyBear::new(333),
            BabyBear::new(444),
        );
        let beta = Ext4::new(
            BabyBear::new(555),
            BabyBear::new(666),
            BabyBear::new(777),
            BabyBear::new(888),
        );
        let digs = self.compute_ast_digests(zeta);
        if !self.statement.validate() {
            return Ok(false);
        }
        let mut total = self.statement.public_logup_sum(zeta, alpha, beta);

        for seg in &self.segments {
            for (chip, tbl) in &seg.tables {
                let mut row = vec![BabyBear::ZERO; tbl.num_cols()];
                let mut main_ext = vec![Ext4::ZERO; tbl.num_cols()];
                let mut denom = Vec::with_capacity(1024);
                let mut mult = Vec::with_capacity(1024);
                let mut batch = |denom: &mut Vec<Ext4>, mult: &mut Vec<Ext4>| {
                    let inv = Ext4::batch_inverse(denom);
                    for (i, m) in inv.into_iter().zip(mult.drain(..)) {
                        total += m * i;
                    }
                    denom.clear();
                };
                let mut invalid = false;
                tbl.stream_row_tiles(ssd, 4096, |_, cols| {
                    for r in 0..cols[0].len() {
                        for (dst, col) in row.iter_mut().zip(cols) {
                            *dst = col[r];
                        }
                        if row[0].is_zero() {
                            continue;
                        }
                        for (dst, &v) in main_ext.iter_mut().zip(&row) {
                            *dst = v.into();
                        }
                        let row_digs = digs.row_digests(*chip, &row);
                        let slots = eval_chip_logup_slots(*chip, &main_ext, &row_digs, alpha, beta);
                        for s in slots {
                            if !s.gate.is_zero() && !s.mult.is_zero() {
                                invalid |= s.denom.is_zero();
                                denom.push(s.denom);
                                mult.push(s.mult);
                                if denom.len() >= 1024 {
                                    batch(&mut denom, &mut mult);
                                }
                            }
                        }
                    }
                })?;
                if invalid {
                    return Ok(false);
                }
                batch(&mut denom, &mut mult);
            }
        }
        Ok(total.is_zero())
    }
}

/// Precomputed per-ID canonical AST hashes `H_zeta` for building auxiliary trace digest columns.
#[derive(Clone, Debug)]
pub struct AstDigestLookup {
    pub type_digests: Vec<Ext4>,
    pub term_digests: Vec<Ext4>,
    pub hyp_digests: Vec<Ext4>,
}

impl AstDigestLookup {
    #[inline]
    pub fn type_d(&self, id: u32) -> Ext4 {
        if id == 0 {
            Ext4::ZERO
        } else {
            self.type_digests[(id - 1) as usize]
        }
    }

    #[inline]
    pub fn term_d(&self, id: u32) -> Ext4 {
        if id == 0 {
            Ext4::ZERO
        } else {
            self.term_digests[(id - 1) as usize]
        }
    }

    #[inline]
    pub fn hyp_d(&self, id: u32) -> Ext4 {
        if id == 0 {
            Ext4::ZERO
        } else {
            self.hyp_digests[(id - 1) as usize]
        }
    }

    /// Extract the exact auxiliary AST digest vector `digs` for a single main-trace row of `chip`.
    pub fn row_digests(&self, chip: ChipKind, row: &[BabyBear]) -> Vec<Ext4> {
        let mut out = vec![Ext4::ZERO; chip.num_aux_digests()];
        self.fill_digests(chip, |j| row[j], &mut out);
        out
    }

    /// Read only columns used by the digest lookups. The caller reuses the
    /// output buffer for all rows of a chip.
    pub fn fill_digests(&self, chip: ChipKind, col: impl Fn(usize) -> BabyBear, out: &mut [Ext4]) {
        assert_eq!(out.len(), chip.num_aux_digests());
        if col(0).is_zero() {
            out.fill(Ext4::ZERO);
            return;
        }
        match chip {
            ChipKind::TypeTable => {
                let tid = col(type_cols::TYPE_ID).as_u32();
                let a0 = col(type_cols::ARG0).as_u32();
                let a1 = col(type_cols::ARG1).as_u32();
                out.copy_from_slice(&[self.type_d(tid), self.type_d(a0), self.type_d(a1)])
            }
            ChipKind::TermTable => {
                let tid = col(term_cols::TERM_ID).as_u32();
                let ty = col(term_cols::TY_ID).as_u32();
                let is_comb = !col(term_cols::IS_COMB).is_zero();
                let is_abs = !col(term_cols::IS_ABS).is_zero();
                let a0 = col(term_cols::ARG0).as_u32();
                let a1 = col(term_cols::ARG1).as_u32();
                let d0 = if is_comb {
                    self.term_d(a0)
                } else if is_abs {
                    self.type_d(a0)
                } else {
                    Ext4::ZERO
                };
                let d1 = if is_comb || is_abs {
                    self.term_d(a1)
                } else {
                    Ext4::ZERO
                };
                out.copy_from_slice(&[self.term_d(tid), self.type_d(ty), d0, d1])
            }
            ChipKind::EqTable => (),
            ChipKind::HypSetTable => {
                let is_node =
                    !col(hyp_cols::IS_EMPTY).is_zero() || !col(hyp_cols::IS_CONS).is_zero();
                if !is_node {
                    out.fill(Ext4::ZERO)
                } else {
                    let sid = col(hyp_cols::SET_ID).as_u32();
                    let head = col(hyp_cols::HEAD_TERM).as_u32();
                    let tail = col(hyp_cols::TAIL_SET).as_u32();
                    out.copy_from_slice(&[self.hyp_d(sid), self.term_d(head), self.hyp_d(tail)])
                }
            }
            ChipKind::SortClassTable => {
                let ty = col(sort_cols::TYPE_ID).as_u32();
                out.copy_from_slice(&[self.type_d(ty)])
            }
            ChipKind::SubstTable => {
                let src = col(subst_cols::SRC_TERM).as_u32();
                let dst = col(subst_cols::DST_TERM).as_u32();
                out.copy_from_slice(&[self.term_d(src), self.term_d(dst)])
            }
            ChipKind::ProofRuleTable => {
                let hid = col(proof_cols::HYPS_ID).as_u32();
                let cid = col(proof_cols::CONCL_ID).as_u32();
                let premise = if col(proof_cols::R_DEF_TYPE) == BabyBear::ONE {
                    self.term_d(col(proof_cols::PREM1_C).as_u32())
                } else {
                    Ext4::ZERO
                };
                out.copy_from_slice(&[self.hyp_d(hid), self.term_d(cid), premise])
            }
            _ => (),
        }
    }
}
