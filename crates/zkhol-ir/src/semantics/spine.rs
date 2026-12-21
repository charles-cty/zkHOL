//! Represent n-ary TCon arguments as a right spine for the binary AIR.
//! The original public AST and all user-visible IDs stay unchanged. Each
//! suffix has a fresh sort (outside the declared sort namespace) whose only
//! introduction rule is the next pair in the declaration.
use super::PublicSemantics;
#[cfg(feature = "lowering")]
use crate::PublicTypeAst;
use zkhol_hol::TCON_PAIR;
#[cfg(feature = "lowering")]
use zkhol_hol::{ClassId, HolKernel, SortId, SortWitnessKind, TypeKey};
#[cfg(feature = "lowering")]
use zkhol_store::HashConsDag;

pub(crate) fn symbol(name: &str, arity: usize) -> String {
    if arity <= 2 {
        name.to_owned()
    } else {
        format!("\0arity:{arity}:{name}")
    }
}

pub(super) struct Rule {
    pub con: u32,
    pub name: String,
    pub class: u32,
    pub sort: u32,
    pub args: Vec<u32>,
}
impl PublicSemantics {
    pub(super) fn rules(&self) -> Vec<Rule> {
        let mut heads = Vec::new();
        let mut tails = Vec::new();
        let first = self.sorts.len() as u32 + 1;
        for (con, name, class, args) in &self.arities {
            let sort = self
                .sorts
                .iter()
                .position(|s| s.as_slice() == [*class])
                .map_or(0, |s| s as u32 + 1);
            let mut req = args.clone();
            while req.len() > 2 {
                let last = req.pop().unwrap();
                let prev = req.pop().unwrap();
                let synthetic = first + tails.len() as u32;
                tails.push(Rule {
                    con: TCON_PAIR.0,
                    name: "pair".into(),
                    class: *class,
                    sort: synthetic,
                    args: vec![prev, last],
                });
                req.push(synthetic);
            }
            heads.push(Rule {
                con: *con,
                name: symbol(name, args.len()),
                class: *class,
                sort,
                args: req,
            });
        }
        heads.extend(tails);
        heads
    }

    #[cfg(feature = "lowering")]
    pub(crate) fn binary_kernel(
        &self,
        k: &HolKernel,
        asts: &mut Vec<PublicTypeAst>,
    ) -> Option<HolKernel> {
        if !k
            .types
            .dag
            .iter()
            .any(|(_, key, _)| matches!(key,TypeKey::TCon{args,..} if args.len()>2))
        {
            return None;
        }
        let mut out = k.clone();
        let mut dag = HashConsDag::new();
        for (id, key, _) in k.types.dag.iter() {
            let mut key = key.clone();
            if let TypeKey::TCon { args, .. } = &mut key {
                while args.len() > 2 {
                    let b = args.pop().unwrap();
                    let a = args.pop().unwrap();
                    args.push(out.types.mk_pair_ty(a, b));
                }
            }
            assert_eq!(dag.intern(key), id);
        }
        for (id, key, _) in out.types.dag.iter().skip(k.types.dag.len()) {
            assert_eq!(dag.intern(key.clone()), id);
            asts.push(PublicTypeAst::from_kernel(&out, id));
        }
        out.types.dag = dag;
        let rules = self.rules();
        for w in k.sorts.witnesses() {
            let SortWitnessKind::TConArity { arity_idx, .. } = w.kind else {
                continue;
            };
            let mut index = arity_idx as usize;
            let mut tid = w.type_id;
            while let Some(&suffix) = rules[index].args.get(1) {
                if suffix as usize <= self.sorts.len() {
                    break;
                }
                let TypeKey::TCon { args, .. } = out.types.get(tid) else {
                    break;
                };
                tid = args[1];
                index = self.arities.len() + suffix as usize - self.sorts.len() - 1;
                out.sorts.record_witness(
                    tid,
                    SortId::new(suffix),
                    SortWitnessKind::TConArity {
                        tcon: TCON_PAIR,
                        class: ClassId(rules[index].class),
                        arity_idx: index as u32,
                    },
                );
            }
        }
        Some(out)
    }
}
