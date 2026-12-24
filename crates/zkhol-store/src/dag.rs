use ahash::RandomState;
use hashbrown::{HashMap, hash_map::Entry};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::hash::Hash;

/// Dense immutable SSA node identifier inside a hash-consed DAG arena.
/// `NodeId(0)` is reserved as the null / absent sentinel.
#[derive(Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct NodeId(pub u32);

impl NodeId {
    pub const NULL: Self = Self(0);

    #[inline(always)]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    #[inline(always)]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn raw(self) -> u32 {
        self.0
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        debug_assert!(self.0 > 0);
        (self.0 - 1) as usize
    }
}

impl fmt::Debug for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DagStats {
    pub unique_nodes: usize,
    pub total_interns: u64,
    pub cache_hits: u64,
}

impl DagStats {
    pub fn dedup_ratio(&self) -> f64 {
        if self.total_interns == 0 {
            1.0
        } else {
            self.total_interns as f64 / (self.unique_nodes.max(1) as f64)
        }
    }
}

/// Content-addressed Hash-Consing DAG arena.
/// Guarantees structural sharing: equal `K` keys always receive the exact same `NodeId`.
/// Nodes are stored densely in AoS order for O(1) indexed access, and can be transposed
/// into cache-aligned SoA columnar buffers for SIMD/ZK trace generation.
#[derive(Clone, Debug)]
pub struct HashConsDag<K, M = ()> {
    nodes: Vec<K>,
    meta: Vec<M>,
    table: HashMap<K, NodeId, RandomState>,
    total_interns: u64,
    cache_hits: u64,
}

impl<K: Eq + Hash + Clone, M> Default for HashConsDag<K, M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash + Clone, M> HashConsDag<K, M> {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            meta: Vec::new(),
            table: HashMap::with_hasher(RandomState::new()),
            total_interns: 0,
            cache_hits: 0,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
            meta: Vec::with_capacity(cap),
            table: HashMap::with_capacity_and_hasher(cap, RandomState::new()),
            total_interns: 0,
            cache_hits: 0,
        }
    }

    /// Intern a node key; if new, computes its metadata with `make_meta`.
    #[inline]
    pub fn intern_with<F>(&mut self, key: K, make_meta: F) -> NodeId
    where
        F: FnOnce(NodeId, &K) -> M,
    {
        self.intern_with_meta(key, |id, k, _| make_meta(id, k))
    }

    /// Use one table entry for lookup and insertion. Only a new node
    /// needs access to the metadata of its already interned children.
    #[inline]
    pub fn intern_with_meta(
        &mut self,
        key: K,
        make_meta: impl FnOnce(NodeId, &K, &[M]) -> M,
    ) -> NodeId {
        self.total_interns += 1;
        match self.table.entry(key) {
            Entry::Occupied(entry) => {
                self.cache_hits += 1;
                *entry.get()
            }
            Entry::Vacant(entry) => {
                let id = NodeId(u32::try_from(self.nodes.len() + 1).expect("DAG ID overflow"));
                let meta = make_meta(id, entry.key(), &self.meta);
                self.nodes.push(entry.key().clone());
                self.meta.push(meta);
                entry.insert(id);
                id
            }
        }
    }

    #[inline]
    pub fn lookup(&self, key: &K) -> Option<NodeId> {
        self.table.get(key).copied()
    }

    #[inline]
    pub fn get(&self, id: NodeId) -> &K {
        &self.nodes[id.index()]
    }

    #[inline]
    pub fn get_meta(&self, id: NodeId) -> &M {
        &self.meta[id.index()]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Iterate over all `(NodeId, &K, &M)` in topological insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &K, &M)> {
        self.nodes
            .iter()
            .zip(self.meta.iter())
            .enumerate()
            .map(|(i, (k, m))| (NodeId((i + 1) as u32), k, m))
    }

    pub fn stats(&self) -> DagStats {
        DagStats {
            unique_nodes: self.nodes.len(),
            total_interns: self.total_interns,
            cache_hits: self.cache_hits,
        }
    }
}

impl<K: Eq + Hash + Clone> HashConsDag<K, ()> {
    #[inline]
    pub fn intern(&mut self, key: K) -> NodeId {
        self.intern_with(key, |_, _| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_new_nodes_compute_metadata() {
        let mut dag = HashConsDag::new();
        let left = dag.intern_with(7, |_, _| 10u32);
        let right = dag.intern_with(8, |_, _| 20);
        let id = dag.intern_with_meta(9, |_, _, m| m[left.index()] + m[right.index()]);
        assert_eq!(dag.intern_with_meta(9, |_, _, _| panic!()), id);
        assert_eq!(*dag.get_meta(id), 30);
        assert_eq!(dag.stats().total_interns, 4);
        assert_eq!(dag.stats().cache_hits, 1);
    }
}
