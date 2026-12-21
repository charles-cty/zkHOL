use hashbrown::{HashMap, HashSet};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use zkhol_store::{HashConsDag, NodeId};

/// Typeclass identifier (e.g., `HOL.type`, `Groups.plus`, `Groups.monoid`).
#[derive(
    Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize,
)]
pub struct ClassId(pub u32);

/// Canonical minimized sort identifier (hash-consed set of typeclasses).
/// `SortId(1)` is always the universal empty/top sort `{HOL.type}`.
pub type SortId = NodeId;

/// Type constructor identifier (e.g., `bool`, `fun`, `num`, `list`).
#[derive(
    Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize,
)]
pub struct TConId(pub u32);

/// Arity declaration: `tcon :: (arg_sorts[0], ..., arg_sorts[n-1]) class`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ArityDecl {
    pub tcon: TConId,
    pub class: ClassId,
    pub arg_sorts: SmallVec<[SortId; 2]>,
}

/// Relational witness row emitted whenever a sort check `has_sort(type_id, sort_id)` succeeds.
/// Consumed by `SortClassChip` in the zkVM.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SortWitnessKind {
    /// Trivial top sort: every type inhabits `HOL.type` (empty sort).
    TopSort,
    /// TVar sort entailment: `alpha :: S1` and `S1 <= S2` (subclass closure).
    TVarSubsort { var_sort: SortId },
    /// TCon arity application: `tcon :: (s_1, ..., s_k) c` applied to `(arg_0, ..., arg_k)`.
    TConArity {
        tcon: TConId,
        class: ClassId,
        arity_idx: u32,
    },
    /// Sort conjunction: `ty :: {c_1, ..., c_m}` from `ty :: {c_i}` for each `i`.
    SortConj { sub_witnesses: SmallVec<[u32; 4]> },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SortWitness {
    pub id: u32,
    pub type_id: NodeId,
    pub sort_id: SortId,
    pub kind: SortWitnessKind,
}

/// Isabelle/HOL-style sort & typeclass algebra (arXiv:2002.10212).
#[derive(Clone, Debug)]
pub struct SortAlgebra {
    class_names: Vec<String>,
    class_by_name: HashMap<String, ClassId>,
    /// Direct + transitive superclasses of each class (including itself).
    superclasses: Vec<HashSet<ClassId>>,
    /// Hash-consed canonical minimized sorts (sorted Vec<ClassId>).
    sorts: HashConsDag<SmallVec<[ClassId; 4]>>,
    /// Top sort (empty class set = `HOL.type`).
    pub top_sort: SortId,
    /// Arity declarations: `(tcon, class) -> ArityDecl`.
    arities: HashMap<(TConId, ClassId), (u32, ArityDecl)>,
    arity_list: Vec<ArityDecl>,
    /// Recorded sort-checking witnesses for zkVM IR lowering.
    witnesses: Vec<SortWitness>,
    witness_cache: HashMap<(NodeId, SortId), u32>,
}

impl Default for SortAlgebra {
    fn default() -> Self {
        Self::new()
    }
}

impl SortAlgebra {
    pub fn new() -> Self {
        let mut sorts = HashConsDag::new();
        let top_sort = sorts.intern(SmallVec::new());
        let mut alg = Self {
            class_names: Vec::new(),
            class_by_name: HashMap::new(),
            superclasses: Vec::new(),
            sorts,
            top_sort,
            arities: HashMap::new(),
            arity_list: Vec::new(),
            witnesses: Vec::new(),
            witness_cache: HashMap::new(),
        };
        // Register built-in universal class `type`
        alg.declare_class("type", &[]);
        alg
    }

    /// Declare a typeclass with optional direct superclasses.
    pub fn declare_class(&mut self, name: &str, supers: &[ClassId]) -> ClassId {
        if let Some(&id) = self.class_by_name.get(name) {
            return id;
        }
        let id = ClassId(self.class_names.len() as u32);
        self.class_names.push(name.to_string());
        self.class_by_name.insert(name.to_string(), id);

        let mut sup_set = HashSet::new();
        sup_set.insert(id);
        for &s in supers {
            sup_set.insert(s);
            if let Some(trans) = self.superclasses.get(s.0 as usize) {
                for &t in trans {
                    sup_set.insert(t);
                }
            }
        }
        self.superclasses.push(sup_set);
        id
    }

    /// Add a subclass relation `sub <= sup` and recompute transitive closure.
    pub fn add_subclass(&mut self, sub: ClassId, sup: ClassId) {
        let sup_closure: Vec<ClassId> = self.superclasses[sup.0 as usize].iter().copied().collect();
        for c in 0..self.superclasses.len() {
            if self.superclasses[c].contains(&sub) {
                for &t in &sup_closure {
                    self.superclasses[c].insert(t);
                }
            }
        }
    }

    pub fn lookup_class(&self, name: &str) -> Option<ClassId> {
        self.class_by_name.get(name).copied()
    }

    pub fn class_name(&self, id: ClassId) -> &str {
        &self.class_names[id.0 as usize]
    }

    /// Returns true if `c1` is a subclass of `c2` (i.e. `c2` is in `superclasses(c1)`).
    #[inline]
    pub fn is_subclass(&self, c1: ClassId, c2: ClassId) -> bool {
        self.superclasses
            .get(c1.0 as usize)
            .is_some_and(|s| s.contains(&c2))
    }

    /// Canonicalize and intern a sort (removing redundant superclasses and universal `type`).
    pub fn intern_sort(&mut self, classes: &[ClassId]) -> SortId {
        let univ = self.lookup_class("type");
        let mut filtered: SmallVec<[ClassId; 4]> = SmallVec::new();
        for &c in classes {
            if Some(c) == univ {
                continue;
            }
            if !filtered.contains(&c) {
                filtered.push(c);
            }
        }
        // Remove any class `c2` that is already implied as a superclass of another `c1` in the set
        let mut minimal: SmallVec<[ClassId; 4]> = SmallVec::new();
        for &c2 in &filtered {
            let redundant = filtered
                .iter()
                .any(|&c1| c1 != c2 && self.is_subclass(c1, c2));
            if !redundant {
                minimal.push(c2);
            }
        }
        minimal.sort_unstable();
        self.sorts.intern(minimal)
    }

    pub fn sort_classes(&self, sort: SortId) -> &[ClassId] {
        self.sorts.get(sort).as_slice()
    }

    /// Returns true if `s1 <= s2` (every class in `s2` is implied by some class in `s1`).
    pub fn is_subsort(&self, s1: SortId, s2: SortId) -> bool {
        if s2 == self.top_sort || s1 == s2 {
            return true;
        }
        let c1s = self.sort_classes(s1);
        let c2s = self.sort_classes(s2);
        c2s.iter()
            .all(|&c2| c1s.iter().any(|&c1| self.is_subclass(c1, c2)))
    }

    /// Register a type constructor arity `tcon :: (arg_sorts...) class` and also propagate to superclasses.
    pub fn declare_arity(
        &mut self,
        tcon: TConId,
        class: ClassId,
        arg_sorts: SmallVec<[SortId; 2]>,
    ) {
        // The arity index is committed in SortClassTable. Do not let the
        // randomized HashSet order change proofs between identical runs.
        let mut supers: Vec<ClassId> = self.superclasses[class.0 as usize]
            .iter()
            .copied()
            .collect();
        supers.sort_unstable();
        for sup_c in supers {
            if !self.arities.contains_key(&(tcon, sup_c)) {
                let idx = self.arity_list.len() as u32;
                let decl = ArityDecl {
                    tcon,
                    class: sup_c,
                    arg_sorts: arg_sorts.clone(),
                };
                self.arity_list.push(decl.clone());
                self.arities.insert((tcon, sup_c), (idx, decl));
            }
        }
    }

    pub fn lookup_arity(&self, tcon: TConId, class: ClassId) -> Option<(u32, &ArityDecl)> {
        self.arities.get(&(tcon, class)).map(|(i, d)| (*i, d))
    }

    pub fn record_witness(
        &mut self,
        type_id: NodeId,
        sort_id: SortId,
        kind: SortWitnessKind,
    ) -> u32 {
        if let Some(&id) = self.witness_cache.get(&(type_id, sort_id)) {
            return id;
        }
        let id = (self.witnesses.len() + 1) as u32;
        self.witnesses.push(SortWitness {
            id,
            type_id,
            sort_id,
            kind,
        });
        self.witness_cache.insert((type_id, sort_id), id);
        id
    }

    pub fn class_names(&self) -> &[String] {
        &self.class_names
    }
    pub fn sort_count(&self) -> usize {
        self.sorts.len()
    }
    pub fn arity_declarations(&self) -> &[ArityDecl] {
        &self.arity_list
    }

    pub fn witnesses(&self) -> &[SortWitness] {
        &self.witnesses
    }

    pub fn format_sort(&self, sort: SortId) -> String {
        let cs = self.sort_classes(sort);
        if cs.is_empty() {
            return "type".to_string();
        }
        let names: Vec<&str> = cs.iter().map(|&c| self.class_name(c)).collect();
        if names.len() == 1 {
            names[0].to_string()
        } else {
            format!("{{{}}}", names.join(", "))
        }
    }
}
