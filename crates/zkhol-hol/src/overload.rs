use crate::error::HolError;
use crate::sorts::{SortAlgebra, TConId};
use crate::terms::{ConstId, TermDag, TermId};
use crate::types::{TypeDag, TypeId, TypeKey};
use hashbrown::HashSet;
use serde::{Deserialize, Serialize};

/// Dependency item in the Isabelle/HOL overloading & typedef dependency graph (arXiv:2002.10212).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DepNode {
    Const(ConstId, TypeId),
    TCon(TConId),
}

/// Recorded constant definition `const_id[ty] == rhs`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstDefRecord {
    pub const_id: ConstId,
    pub ty: TypeId,
    pub rhs: TermId,
    pub deps: Vec<DepNode>,
}

/// Recorded type definition `tcon` depending on constants/types in its defining predicate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TypeDefRecord {
    pub tcon: TConId,
    pub deps: Vec<DepNode>,
}

/// Consistency checker for ad-hoc overloading and type definitions following Kunčar & Popescu
/// (arXiv:2002.10212, "Consistency of Isabelle/HOL with Ad-Hoc Overloading and Type Classes").
///
/// Enforces:
/// 1. **Orthogonality**: No two definitions of the same constant have unifiable type instances.
/// 2. **Substitutive Dependency Acyclicity**: The type-instantiation closure of the constant/type
///    dependency relation contains no non-descending cycle.
#[derive(Clone, Debug, Default)]
pub struct OverloadingChecker {
    const_defs: Vec<ConstDefRecord>,
    type_defs: Vec<TypeDefRecord>,
    fresh_counter: u64,
}

impl OverloadingChecker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn const_defs(&self) -> &[ConstDefRecord] {
        &self.const_defs
    }

    pub fn type_defs(&self) -> &[TypeDefRecord] {
        &self.type_defs
    }

    /// Validate and register a constant definition `c[ty] == rhs`.
    pub fn check_and_register_const_def(
        &mut self,
        const_id: ConstId,
        ty: TypeId,
        rhs: TermId,
        types: &mut TypeDag,
        terms: &TermDag,
        sorts: &SortAlgebra,
    ) -> Result<(), HolError> {
        // 1. Orthogonality check against existing definitions of the same constant
        for i in 0..self.const_defs.len() {
            if self.const_defs[i].const_id == const_id {
                let existing_ty = self.const_defs[i].ty;
                let s1 = self.next_suffix();
                let s2 = self.next_suffix();
                let t1 = types.freshen_tvars(ty, &s1);
                let t2 = types.freshen_tvars(existing_ty, &s2);
                if types.unify_types(t1, t2).is_some() {
                    return Err(HolError::OverloadingNotOrthogonal {
                        const_name: terms.const_info(const_id).name.clone(),
                        ty1: types.format_type(ty, sorts),
                        ty2: types.format_type(existing_ty, sorts),
                    });
                }
            }
        }

        // Collect all constant instances and defined type constructors appearing in RHS
        let mut const_deps = HashSet::new();
        terms.collect_consts(rhs, &mut const_deps);
        let mut tcon_deps = HashSet::new();
        for &(_, cty) in &const_deps {
            types.collect_defined_tcons(cty, &mut tcon_deps);
        }
        types.collect_defined_tcons(terms.type_of(rhs), &mut tcon_deps);

        let mut deps = Vec::with_capacity(const_deps.len() + tcon_deps.len());
        for (cid, cty) in const_deps {
            deps.push(DepNode::Const(cid, cty));
        }
        for tc in tcon_deps {
            deps.push(DepNode::TCon(tc));
        }

        // Tentatively add and run substitutive acyclicity check
        self.const_defs.push(ConstDefRecord {
            const_id,
            ty,
            rhs,
            deps,
        });

        if !self.dependencies().any(|d| matches!(d, DepNode::Const(c, _) if c == const_id)) {
            return Ok(());
        }
        if let Err(e) = self.check_acyclicity(types, terms, sorts) {
            self.const_defs.pop();
            return Err(e);
        }
        Ok(())
    }

    /// Validate and register a type definition `tcon` with predicate term `pred`.
    pub fn check_and_register_type_def(
        &mut self,
        tcon: TConId,
        pred: TermId,
        types: &mut TypeDag,
        terms: &TermDag,
        sorts: &SortAlgebra,
    ) -> Result<(), HolError> {
        let mut const_deps = HashSet::new();
        terms.collect_consts(pred, &mut const_deps);
        let mut tcon_deps = HashSet::new();
        for &(_, cty) in &const_deps {
            types.collect_defined_tcons(cty, &mut tcon_deps);
        }
        types.collect_defined_tcons(terms.type_of(pred), &mut tcon_deps);

        let mut deps = Vec::with_capacity(const_deps.len() + tcon_deps.len());
        for (cid, cty) in const_deps {
            deps.push(DepNode::Const(cid, cty));
        }
        for tc in tcon_deps {
            deps.push(DepNode::TCon(tc));
        }

        self.type_defs.push(TypeDefRecord { tcon, deps });
        if !self.dependencies().any(|d| d == DepNode::TCon(tcon)) {
            return Ok(());
        }
        if let Err(e) = self.check_acyclicity(types, terms, sorts) {
            self.type_defs.pop();
            return Err(e);
        }
        Ok(())
    }

    // Each new cycle must enter the symbol just defined. Check all edges,
    // including its own, before skipping the full search. Type substitution
    // preserves the head symbol of each dependency in this graph.
    fn dependencies(&self) -> impl Iterator<Item = DepNode> + '_ {
        self.const_defs
            .iter()
            .flat_map(|d| &d.deps)
            .chain(self.type_defs.iter().flat_map(|d| &d.deps))
            .copied()
    }

    /// Check the full dependency graph for non-descending substitutive cycles.
    fn check_acyclicity(
        &mut self,
        types: &mut TypeDag,
        terms: &TermDag,
        sorts: &SortAlgebra,
    ) -> Result<(), HolError> {
        let num_cdefs = self.const_defs.len();
        for idx in 0..num_cdefs {
            let start = DepNode::Const(self.const_defs[idx].const_id, self.const_defs[idx].ty);
            let mut stack = vec![start];
            self.dfs_check(start, &mut stack, types, terms, sorts, 0)?;
        }
        let num_tdefs = self.type_defs.len();
        for idx in 0..num_tdefs {
            let start = DepNode::TCon(self.type_defs[idx].tcon);
            let mut stack = vec![start];
            self.dfs_check(start, &mut stack, types, terms, sorts, 0)?;
        }
        Ok(())
    }

    fn dfs_check(
        &mut self,
        current: DepNode,
        stack: &mut Vec<DepNode>,
        types: &mut TypeDag,
        terms: &TermDag,
        sorts: &SortAlgebra,
        depth: usize,
    ) -> Result<(), HolError> {
        if depth > 64 {
            return Err(HolError::OverloadingCycle {
                cycle: "dependency chain exceeded termination depth limit (64)".to_string(),
            });
        }

        match current {
            DepNode::Const(cid, cur_ty) => {
                // Find all definitions of `cid` whose LHS unifies with `cur_ty`
                let matching_indices: Vec<usize> = self
                    .const_defs
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| d.const_id == cid)
                    .map(|(i, _)| i)
                    .collect();

                for def_idx in matching_indices {
                    let def_ty = self.const_defs[def_idx].ty;
                    let deps = self.const_defs[def_idx].deps.clone();

                    let s_cur = self.next_suffix();
                    let s_def = self.next_suffix();
                    let cur_fresh = types.freshen_tvars(cur_ty, &s_cur);
                    let def_fresh = types.freshen_tvars(def_ty, &s_def);

                    let Some(mgu) = types.unify_types(cur_fresh, def_fresh) else {
                        continue;
                    };

                    // Instantiate the entire stack & current dependencies under `mgu`
                    let mut next_stack: Vec<DepNode> = stack
                        .iter()
                        .map(|&n| match n {
                            DepNode::Const(c, t) => {
                                let tf = types.freshen_tvars(t, &s_cur);
                                DepNode::Const(c, types.inst_type_unchecked(tf, &mgu))
                            }
                            DepNode::TCon(tc) => DepNode::TCon(tc),
                        })
                        .collect();

                    for dep in deps {
                        let dep_inst = match dep {
                            DepNode::Const(dc, dt) => {
                                let dtf = types.freshen_tvars(dt, &s_def);
                                DepNode::Const(dc, types.inst_type_unchecked(dtf, &mgu))
                            }
                            DepNode::TCon(tc) => DepNode::TCon(tc),
                        };

                        // Check against ancestors on `next_stack`
                        let mut strictly_descending = false;
                        for &anc in &next_stack {
                            match (anc, dep_inst) {
                                (DepNode::TCon(a_tc), DepNode::TCon(d_tc)) if a_tc == d_tc => {
                                    return Err(HolError::OverloadingCycle {
                                        cycle: format!(
                                            "type constructor '{}' depends cyclically on itself",
                                            types.tcon_info(a_tc).name
                                        ),
                                    });
                                }
                                (DepNode::Const(a_c, a_ty), DepNode::Const(d_c, d_ty))
                                    if a_c == d_c =>
                                {
                                    let sa = self.next_suffix();
                                    let sd = self.next_suffix();
                                    let af = types.freshen_tvars(a_ty, &sa);
                                    let df = types.freshen_tvars(d_ty, &sd);
                                    if let Some(cycle_mgu) = types.unify_types(af, df) {
                                        let a_post = types.inst_type_unchecked(af, &cycle_mgu);
                                        let d_post = types.inst_type_unchecked(df, &cycle_mgu);
                                        // Check if the dependency strictly shrinks type size
                                        // relative to the SAME unified root (valid structural type recursion,
                                        // e.g. `eq['a list] -> eq['a]`).
                                        let orig_a_sz = type_size(types, a_ty);
                                        let orig_d_sz = type_size(types, d_ty);
                                        if orig_d_sz < orig_a_sz
                                            && types.match_type(d_ty, a_ty).is_some()
                                        {
                                            strictly_descending = true;
                                            break;
                                        }
                                        return Err(HolError::OverloadingCycle {
                                            cycle: format!(
                                                "constant '{}[{}]' depends cyclically on '{}[{}]' (unified: {})",
                                                terms.const_info(a_c).name,
                                                types.format_type(a_ty, sorts),
                                                terms.const_info(d_c).name,
                                                types.format_type(d_ty, sorts),
                                                types.format_type(a_post.min(d_post), sorts),
                                            ),
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                        if strictly_descending {
                            continue;
                        }

                        next_stack.push(dep_inst);
                        self.dfs_check(dep_inst, &mut next_stack, types, terms, sorts, depth + 1)?;
                        next_stack.pop();
                    }
                }
            }
            DepNode::TCon(tc) => {
                let matching_deps: Vec<Vec<DepNode>> = self
                    .type_defs
                    .iter()
                    .filter(|d| d.tcon == tc)
                    .map(|d| d.deps.clone())
                    .collect();
                for deps in matching_deps {
                    for dep in deps {
                        if stack.contains(&dep) {
                            return Err(HolError::OverloadingCycle {
                                cycle: format!(
                                    "cyclic dependency involving type constructor '{}'",
                                    types.tcon_info(tc).name
                                ),
                            });
                        }
                        stack.push(dep);
                        self.dfs_check(dep, stack, types, terms, sorts, depth + 1)?;
                        stack.pop();
                    }
                }
            }
        }
        Ok(())
    }

    fn next_suffix(&mut self) -> String {
        self.fresh_counter += 1;
        format!("f{}", self.fresh_counter)
    }
}

fn type_size(types: &TypeDag, ty: TypeId) -> usize {
    match types.get(ty) {
        TypeKey::TVar { .. } => 1,
        TypeKey::TCon { args, .. } => {
            1 + args.iter().map(|&a| type_size(types, a)).sum::<usize>()
        }
    }
}
