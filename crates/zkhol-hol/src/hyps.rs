use crate::terms::{TermDag, TermId};
use crate::types::TypeId;
use hashbrown::HashMap;
use serde::{Deserialize, Serialize};
use zkhol_store::{HashConsDag, NodeId};

pub type HypSetId = NodeId;

/// Hash-consed canonical sorted list of hypothesis `TermId`s (strictly ascending).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HypSetKey {
    Empty,
    Cons { head: TermId, tail: HypSetId },
}

/// Relational set operation witness emitted for the zkVM `HypSetChip`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HypOpKind {
    Singleton = 1,
    Union = 2,
    Remove = 3,
    NotFv = 4,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HypOpWitness {
    pub kind: HypOpKind,
    pub lhs: HypSetId,
    pub rhs: u32, // HypSetId for Union, TermId for Remove/Singleton, var_name_id for NotFv
    pub result: HypSetId,
    /// Type of the tested free variable (null outside NotFv).
    pub var_ty: TypeId,
}

/// Hash-consed Hypothesis Set DAG.
#[derive(Clone, Debug)]
pub struct HypSetDag {
    pub dag: HashConsDag<HypSetKey>,
    pub empty: HypSetId,
    pub ops: Vec<HypOpWitness>,
    results: HashMap<(HypOpKind, HypSetId, u32, TypeId), HypSetId>,
}

impl Default for HypSetDag {
    fn default() -> Self {
        Self::new()
    }
}

impl HypSetDag {
    pub fn new() -> Self {
        let mut dag = HashConsDag::new();
        let empty = dag.intern(HypSetKey::Empty);
        Self {
            dag,
            empty,
            ops: Vec::new(),
            results: HashMap::new(),
        }
    }

    fn record(&mut self, op: HypOpWitness) {
        let key = (op.kind, op.lhs, op.rhs, op.var_ty);
        if self.results.insert(key, op.result).is_none() {
            self.ops.push(op);
        }
    }

    pub fn union_result(&self, a: HypSetId, b: HypSetId) -> Option<HypSetId> {
        self.results
            .get(&(HypOpKind::Union, a, b.raw(), TypeId::NULL))
            .copied()
    }

    pub fn singleton(&mut self, term: TermId) -> HypSetId {
        if let Some(&result) =
            self.results
                .get(&(HypOpKind::Singleton, self.empty, term.raw(), TypeId::NULL))
        {
            return result;
        }
        let res = self.dag.intern(HypSetKey::Cons {
            head: term,
            tail: self.empty,
        });
        self.record(HypOpWitness {
            kind: HypOpKind::Singleton,
            lhs: self.empty,
            rhs: term.raw(),
            result: res,
            var_ty: TypeId::NULL,
        });
        res
    }

    /// Fold substitution images through witnessed operations (including duplicates).
    pub fn image(&mut self, terms: &[TermId]) -> HypSetId {
        let mut acc = self.empty;
        for &t in terms.iter().rev() {
            let single = self.singleton(t);
            acc = self.union(single, acc);
        }
        acc
    }

    pub fn from_terms(&mut self, mut terms: Vec<TermId>) -> HypSetId {
        terms.sort_unstable();
        terms.dedup();
        let mut acc = self.empty;
        for &t in terms.iter().rev() {
            acc = self.dag.intern(HypSetKey::Cons { head: t, tail: acc });
        }
        acc
    }

    pub fn to_vec(&self, set: HypSetId) -> Vec<TermId> {
        self.iter(set).collect()
    }

    pub fn iter(&self, mut set: HypSetId) -> impl Iterator<Item = TermId> + '_ {
        std::iter::from_fn(move || match *self.dag.get(set) {
            HypSetKey::Empty => None,
            HypSetKey::Cons { head, tail } => {
                set = tail;
                Some(head)
            }
        })
    }

    pub fn union(&mut self, a: HypSetId, b: HypSetId) -> HypSetId {
        self.union_rec(a, b)
    }

    fn union_rec(&mut self, a: HypSetId, b: HypSetId) -> HypSetId {
        if let Some(result) = self.union_result(a, b) {
            return result;
        }
        let res = if a == self.empty {
            b
        } else if b == self.empty || a == b {
            a
        } else {
            let (ha, ta) = match *self.dag.get(a) {
                HypSetKey::Cons { head, tail } => (head, tail),
                HypSetKey::Empty => unreachable!(),
            };
            let (hb, tb) = match *self.dag.get(b) {
                HypSetKey::Cons { head, tail } => (head, tail),
                HypSetKey::Empty => unreachable!(),
            };
            if ha == hb {
                let t = self.union_rec(ta, tb);
                self.dag.intern(HypSetKey::Cons { head: ha, tail: t })
            } else if ha < hb {
                let t = self.union_rec(ta, b);
                self.dag.intern(HypSetKey::Cons { head: ha, tail: t })
            } else {
                let t = self.union_rec(a, tb);
                self.dag.intern(HypSetKey::Cons { head: hb, tail: t })
            }
        };
        self.record(HypOpWitness {
            kind: HypOpKind::Union,
            lhs: a,
            rhs: b.raw(),
            result: res,
            var_ty: TypeId::NULL,
        });
        res
    }

    pub fn remove(&mut self, set: HypSetId, target: TermId) -> HypSetId {
        self.remove_rec(set, target)
    }

    fn remove_rec(&mut self, set: HypSetId, target: TermId) -> HypSetId {
        if let Some(&result) =
            self.results
                .get(&(HypOpKind::Remove, set, target.raw(), TypeId::NULL))
        {
            return result;
        }
        let res = match *self.dag.get(set) {
            HypSetKey::Empty => self.empty,
            HypSetKey::Cons { head, tail } => {
                if head == target {
                    tail
                } else if head > target {
                    set
                } else {
                    let nt = self.remove_rec(tail, target);
                    if nt == tail {
                        set
                    } else {
                        self.dag.intern(HypSetKey::Cons { head, tail: nt })
                    }
                }
            }
        };
        self.record(HypOpWitness {
            kind: HypOpKind::Remove,
            lhs: set,
            rhs: target.raw(),
            result: res,
            var_ty: TypeId::NULL,
        });
        res
    }

    /// Check that `(var_name_id, var_ty)` does not occur free in any hypothesis of `set`,
    /// recording every inductive step from `set` down to `Empty`.
    pub fn check_not_fv(
        &mut self,
        set: HypSetId,
        var_name_id: u32,
        var_ty: TypeId,
        terms: &TermDag,
    ) -> bool {
        let mut chain = Vec::new();
        let mut cur = set;
        while let HypSetKey::Cons { head, tail } = *self.dag.get(cur) {
            if terms.has_free_var(head, var_name_id, var_ty) {
                return false;
            }
            chain.push(cur);
            cur = tail;
        }
        chain.push(self.empty);
        for s in chain.into_iter().rev() {
            self.record(HypOpWitness {
                kind: HypOpKind::NotFv,
                lhs: s,
                rhs: var_name_id,
                result: self.empty,
                var_ty,
            });
        }
        true
    }
}
