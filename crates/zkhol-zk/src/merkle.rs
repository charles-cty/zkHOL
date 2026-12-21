use serde::{Deserialize, Serialize};
#[cfg(feature = "prover")]
use zkhol_backend::ComputeBackend;
use zkhol_field::{Digest, poseidon2_compress};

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

    pub fn open(&self, leaf_idx: usize) -> MerkleProof {
        assert!(leaf_idx < self.num_leaves);
        let depth = self.num_leaves.trailing_zeros() as usize;
        let mut siblings = Vec::with_capacity(depth);
        let mut idx = self.num_leaves + leaf_idx;
        for _ in 0..depth {
            siblings.push(self.nodes[idx ^ 1]);
            idx >>= 1;
        }
        MerkleProof { siblings }
    }

    pub fn verify(root: &Digest, leaf_idx: usize, leaf: &Digest, proof: &MerkleProof) -> bool {
        let mut cur = *leaf;
        let mut idx = leaf_idx;
        for sib in &proof.siblings {
            if idx & 1 == 0 {
                cur = poseidon2_compress(&cur, sib);
            } else {
                cur = poseidon2_compress(sib, &cur);
            }
            idx >>= 1;
        }
        &cur == root
    }
}
