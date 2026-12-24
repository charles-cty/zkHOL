use serde::{Deserialize, Serialize};
#[cfg(feature = "prover")]
use zkhol_backend::ComputeBackend;
use zkhol_field::{
    BabyBear, Digest,
    poseidon2::{Observer, compress_observed, hash_observed},
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProof {
    pub siblings: Vec<Digest>,
}

/// Complete binary Poseidon2 Merkle tree (`nodes[1]` is root, `nodes[n..2n]` are leaves).
#[derive(Clone, Debug)]
pub struct MerkleTree {
    pub num_leaves: usize,
    pub nodes: Vec<Digest>,
}

impl MerkleTree {
    #[cfg(feature = "prover")]
    pub fn build(leaves: &[Digest], backend: &dyn ComputeBackend) -> Self {
        let num_leaves = leaves.len();
        assert!(num_leaves.is_power_of_two() && num_leaves >= 1);
        let nodes = backend.build_merkle_tree(leaves);
        Self { num_leaves, nodes }
    }

    #[inline]
    pub fn root(&self) -> Digest {
        self.nodes[1]
    }

    #[cfg(feature = "prover")]
    pub(crate) fn open_many(&self, indices: &[usize]) -> MerkleProof {
        MerkleProof::collect(self.num_leaves, indices, |slot, level| {
            self.nodes[((self.num_leaves + indices[slot]) >> level) ^ 1]
        })
    }
}

pub(crate) enum Node<T> {
    Leaf(usize),
    Sibling(usize, usize),
    Parent(T, T),
}

// Descend through the requested leaves in order. A missing child consumes
// one digest. A pair of present children needs no authentication data.
pub(crate) fn visit<T>(
    height: usize,
    indices: &[usize],
    start: usize,
    apply: &mut impl FnMut(Node<T>) -> Option<T>,
) -> Option<T> {
    if height == 0 {
        return apply(Node::Leaf(start));
    }
    let level = height - 1;
    let split = indices.partition_point(|i| i & (1 << level) == 0);
    let left = if split == 0 {
        apply(Node::Sibling(start, level))?
    } else {
        visit(level, &indices[..split], start, apply)?
    };
    let right = if split == indices.len() {
        apply(Node::Sibling(start, level))?
    } else {
        visit(level, &indices[split..], start + split, apply)?
    };
    apply(Node::Parent(left, right))
}

impl MerkleProof {
    // The same traversal reads from a host tree or from CUDA paths.
    #[cfg(feature = "prover")]
    pub(crate) fn collect(
        n: usize,
        indices: &[usize],
        mut get: impl FnMut(usize, usize) -> Digest,
    ) -> Self {
        assert!(n.is_power_of_two() && !indices.is_empty() && indices[indices.len() - 1] < n);
        assert!(indices.windows(2).all(|w| w[0] < w[1]));
        let mut siblings = Vec::new();
        visit(n.ilog2() as usize, indices, 0, &mut |node| {
            if let Node::Sibling(i, level) = node {
                siblings.push(get(i, level));
            }
            Some(())
        })
        .unwrap();
        Self { siblings }
    }

    pub(crate) fn verify<'a>(
        &self,
        root: &Digest,
        n: usize,
        indices: &[usize],
        observer: &mut impl Observer,
        leaf: impl Fn(usize) -> &'a [BabyBear],
    ) -> bool {
        if !n.is_power_of_two()
            || indices.is_empty()
            || indices[indices.len() - 1] >= n
            || indices.windows(2).any(|w| w[0] >= w[1])
        {
            return false;
        }
        let mut path = self.siblings.iter().copied();
        let computed = visit(n.ilog2() as usize, indices, 0, &mut |node| match node {
            Node::Leaf(i) => Some(hash_observed(leaf(i), observer)),
            Node::Sibling(slot, level) => {
                debug_assert!(slot < indices.len() && level < n.ilog2() as usize);
                path.next()
            }
            Node::Parent(left, right) => Some(compress_observed(&left, &right, observer)),
        });
        computed.as_ref() == Some(root) && path.next().is_none()
    }
}

#[cfg(all(test, feature = "prover"))]
#[test]
fn shared_paths_cover_every_nonempty_subset() {
    use zkhol_backend::CpuSimdBackend;
    use zkhol_field::BabyBear;
    let leaves: Vec<_> = (0..8).map(|i| [BabyBear::new(i); 8]).collect();
    let hashes: Vec<_> = leaves
        .iter()
        .map(|v| zkhol_field::poseidon2_hash(v))
        .collect();
    let tree = MerkleTree::build(&hashes, &CpuSimdBackend);
    for mask in 1..256 {
        let indices: Vec<_> = (0..8).filter(|&i| mask & (1 << i) != 0).collect();
        let mut proof = tree.open_many(&indices);
        let check =
            |p: &MerkleProof| p.verify(&tree.root(), 8, &indices, &mut (), |i| &leaves[indices[i]]);
        assert!(check(&proof));
        proof.siblings.push(leaves[0]);
        assert!(!check(&proof));
        proof.siblings.pop();
        if proof.siblings.pop().is_some() {
            assert!(!check(&proof));
        }
    }
}
