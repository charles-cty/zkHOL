//! Public endpoints of a Merkle multiproof. Sibling digests are prover inputs.
use crate::StarkError;
#[cfg(feature = "prover")]
use crate::{
    MerkleProof,
    merkle::{Node, visit},
};
#[cfg(feature = "prover")]
use zkhol_field::{BabyBear as F, Digest, Ext4, Transcript, poseidon2::RATE};
#[cfg(feature = "prover")]
use zkhol_ir::semantics::hash;
#[cfg(feature = "prover")]
use zkhol_ir::{BusId, rlc_tuple};
#[cfg(feature = "prover")]
use zkhol_store::SoaTable;

#[cfg(feature = "prover")]
#[derive(Clone, Copy)]
pub struct Tree<'a> {
    pub root: Digest,
    pub size: usize,
    pub indices: &'a [usize],
    pub leaves: &'a [Digest],
}

fn invalid() -> StarkError {
    StarkError::VerificationFailed("invalid Merkle opening batch".into())
}

#[cfg(feature = "prover")]
struct Child {
    depth: usize,
    position: usize,
    digest: Digest,
    selected: bool,
}

// The first path adds every parent. Each later path adds only the
// ancestors below its first common parent with the previous path.
pub(super) fn parent_count(size: usize, indices: &[usize]) -> Result<usize, StarkError> {
    if !size.is_power_of_two()
        || !(2..=1 << 27).contains(&size)
        || indices.last().is_none_or(|&i| i >= size)
        || indices.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(invalid());
    }
    let depth = size.ilog2() as usize;
    Ok(depth
        + indices
            .windows(2)
            .map(|w| (w[0] ^ w[1]).ilog2() as usize)
            .sum::<usize>())
}

#[cfg(feature = "prover")]
impl Tree<'_> {
    pub(super) fn parents(&self) -> Result<usize, StarkError> {
        if self.indices.len() != self.leaves.len() {
            return Err(invalid());
        }
        parent_count(self.size, self.indices)
    }

    pub(super) fn absorb(&self, t: &mut Transcript) {
        t.absorb_digest(&self.root);
        t.absorb_u64(self.size as u64);
        t.absorb_u64(self.indices.len() as u64);
        for (&i, digest) in self.indices.iter().zip(self.leaves) {
            t.absorb_u64(i as u64);
            t.absorb_digest(digest);
        }
    }

    pub(super) fn append(
        &self,
        id: usize,
        proof: &MerkleProof,
        table: &mut SoaTable,
    ) -> Result<(), StarkError> {
        let depth = self.size.ilog2() as usize;
        let mut siblings = proof.siblings.iter();
        let root = visit(depth, self.indices, 0, &mut |node| match node {
            Node::Leaf(i) => Some(Child {
                position: self.indices[i],
                depth,
                digest: self.leaves[i],
                selected: true,
            }),
            Node::Sibling(i, level) => Some(Child {
                position: (self.indices[i] >> level) ^ 1,
                depth: depth - level,
                digest: *siblings.next()?,
                selected: false,
            }),
            Node::Parent(left, right) => {
                let position = left.position / 2;
                let depth = left.depth - 1;
                let (row, digest) = hash::parent(
                    id,
                    depth,
                    position,
                    [left.selected, right.selected],
                    [left.digest, right.digest],
                );
                table.push_row(&row);
                Some(Child {
                    position,
                    depth,
                    digest,
                    selected: true,
                })
            }
        });
        if root.is_none_or(|r| r.digest != self.root) || siblings.next().is_some() {
            return Err(invalid());
        }
        Ok(())
    }

    pub(super) fn sum(&self, id: usize, alpha: Ext4, beta: Ext4) -> Result<Ext4, StarkError> {
        let term = |depth: usize, position: usize, digest: &Digest| {
            let mut node = [Ext4::ZERO; 3 + RATE];
            node[0] = Ext4::from_base(F::from(id));
            node[1] = Ext4::from_base(F::from(depth));
            node[2] = Ext4::from_base(F::from(position));
            node[3..].copy_from_slice(&digest.map(Ext4::from_base));
            rlc_tuple(BusId::MerkleNode, &node, alpha, beta)
                .try_inv()
                .ok_or_else(invalid)
        };
        let mut sum = term(0, 0, &self.root)?;
        let depth = self.size.ilog2() as usize;
        for (&i, digest) in self.indices.iter().zip(self.leaves) {
            sum -= term(depth, i, digest)?;
        }
        Ok(sum)
    }
}

#[cfg(all(test, feature = "prover"))]
mod tests {
    use super::*;
    use crate::{FriConfig, MerkleTree, recursion::hash_trace::Batch};
    use zkhol_backend::{CpuSimdBackend, HeterogeneousRuntime};
    use zkhol_field::poseidon2_hash;

    #[test]
    fn one_proof_covers_two_trees_and_keeps_siblings_private() {
        let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
        let leaves = (0..32)
            .map(|i| poseidon2_hash(&[F::new(i)]))
            .collect::<Vec<_>>();
        let a = MerkleTree::build(&leaves, &CpuSimdBackend);
        let b = MerkleTree::build(&leaves[..8], &CpuSimdBackend);
        let first = [1, 2, 3, 12, 27];
        let second = [0, 5, 6];
        let left = a.open_many(&first);
        let right = b.open_many(&second);
        let endpoints = [
            Tree {
                root: a.root(),
                size: 32,
                indices: &first,
                leaves: &first.map(|i| leaves[i]),
            },
            Tree {
                root: b.root(),
                size: 8,
                indices: &second,
                leaves: &second.map(|i| leaves[i]),
            },
        ];
        let cfg = FriConfig {
            num_queries: 4,
            zero_knowledge: true,
            ..Default::default()
        };
        let batch = Batch::new(&cfg, None, &endpoints).unwrap();
        assert!(batch.prove(&[&left], &rt).is_err());
        assert!(batch.prove(&[&right, &left], &rt).is_err());
        let mut changed = left.clone();
        changed.siblings.push(leaves[0]);
        assert!(batch.prove(&[&changed, &right], &rt).is_err());
        changed.siblings.pop();
        changed.siblings[0][0] += F::ONE;
        assert!(batch.prove(&[&changed, &right], &rt).is_err());
        let proof = batch.prove(&[&left, &right], &rt).unwrap();
        drop((left, right, changed, a, b));
        batch.verify(&proof).unwrap();
        let mut other = endpoints;
        other[0].root[0] += F::ONE;
        assert!(
            Batch::new(&cfg, None, &other)
                .unwrap()
                .verify(&proof)
                .is_err()
        );
        other = endpoints;
        other.swap(0, 1);
        assert!(
            Batch::new(&cfg, None, &other)
                .unwrap()
                .verify(&proof)
                .is_err()
        );
        other = endpoints;
        other[1].indices = &[1, 5, 6];
        assert!(
            Batch::new(&cfg, None, &other)
                .unwrap()
                .verify(&proof)
                .is_err()
        );
        other[1].indices = &[5, 5, 6];
        assert!(Batch::new(&cfg, None, &other).is_err());
        other[1].indices = &[1, 5, 8];
        assert!(Batch::new(&cfg, None, &other).is_err());
        other = endpoints;
        let mut altered = second.map(|i| leaves[i]);
        altered[0][0] += F::ONE;
        other[1].leaves = &altered;
        assert!(
            Batch::new(&cfg, None, &other)
                .unwrap()
                .verify(&proof)
                .is_err()
        );
        assert_eq!(rt.budget.stats().reserved_bytes, 0);
        assert_eq!(rt.budget.live_ram_bytes(), 0);
    }

    #[test]
    fn shared_path_counts_match_every_nonempty_subset() {
        let leaves = [[F::ONE; RATE]; 8];
        let tree = MerkleTree::build(&leaves, &CpuSimdBackend);
        for mask in 1..256 {
            let indices = (0..8).filter(|&i| mask & (1 << i) != 0).collect::<Vec<_>>();
            let path = tree.open_many(&indices);
            let claim = Tree {
                root: tree.root(),
                size: 8,
                indices: &indices,
                leaves: &leaves[..indices.len()],
            };
            assert_eq!(
                claim.parents().unwrap(),
                indices.len() + path.siblings.len() - 1
            );
        }
    }
}
