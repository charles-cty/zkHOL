//! Size the hash part of a binary recursive verifier. Keep the projection
//! separate from the program verifier's allowed table types.
use crate::{FriConfig, StarkError, air::NUM_QUOTIENT_CHUNKS, schedule::Cost};
use zkhol_field::poseidon2::RATE;
use zkhol_ir::{ChipKind, PublicStatement};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub transcript: usize,
    pub leaves: usize,
    pub parents: usize,
}

impl Counts {
    pub fn total(self) -> usize {
        self.transcript + self.leaves + self.parents
    }

    pub fn for_chip(chip: ChipKind, rows: usize, cfg: &FriConfig) -> Result<Self, StarkError> {
        count(rows, chip.num_cols(), chip.num_aux_cols(), cfg)
    }
}

fn parents(depth: u32, queries: usize) -> usize {
    (0..depth).map(|d| queries.min(1 << d)).sum()
}

fn count(rows: usize, main: usize, aux: usize, cfg: &FriConfig) -> Result<Counts, StarkError> {
    if !cfg.supported()
        || !rows.is_power_of_two()
        || !(cfg.trace_rows(0)..=PublicStatement::MAX_TABLE_ROWS).contains(&rows)
    {
        return Err(StarkError::VerificationFailed(
            "invalid child proof shape".into(),
        ));
    }
    let q = cfg.num_queries;
    let n = rows * cfg.blowup;
    let depth = n.ilog2();
    let (tail, coeffs) = cfg.tail();
    let layers = depth - tail.ilog2();
    let quotient = 4 * NUM_QUOTIENT_CHUNKS;
    let hiding = usize::from(cfg.zero_knowledge);
    // Domain digest, five encoded integers, three global challenges,
    // main, optional mask and auxiliary digests, and the lookup claim.
    let prefix = RATE + 5 * 3 + 3 * 4 + (2 + hiding) * RATE + 4;
    let ood = 4 * (2 * (main + aux) + quotient + 8 * hiding);
    // Each complete absorbed block permutes. The first subsequent
    // squeeze also permutes, even when the block ended exactly at RATE.
    let mut result = Counts {
        transcript: prefix / RATE + 1
            + 2 // quotient root and local point
            + ood / RATE + (4 + 8 * hiding).div_ceil(RATE)
            + 2 * layers as usize
            + 4 * coeffs / RATE + q.div_ceil(RATE),
        ..Counts::default()
    };
    for width in [main, aux, quotient, 16 * hiding] {
        if width != 0 {
            result.leaves += q.min(n) * width.div_ceil(RATE);
            result.parents += parents(depth, q);
        }
    }
    // Every distinct position in the first half also opens its partner
    // in the second half. The root compression is common to both paths.
    for d in tail.ilog2() + 1..=depth {
        result.leaves += 2 * q.min(1 << (d - 1));
        result.parents += 1 + 2 * parents(d - 1, q);
    }
    Ok(result)
}

#[derive(Clone, Debug)]
pub struct Parent {
    pub height: usize,
    pub calls: usize,
    pub child_verification: Counts,
    pub resident_bytes: u64,
    pub streamed_bytes: u64,
}

impl Parent {
    /// Include the input table, one plan, the retained proof and the
    /// STARK workspace. Exclude the other tables in the recursive AIR.
    pub fn binary(child: Counts, cfg: &FriConfig) -> Result<Self, StarkError> {
        let calls = child
            .transcript
            .checked_add(child.leaves)
            .and_then(|n| n.checked_add(child.parents))
            .and_then(|n| n.checked_mul(2))
            .filter(|&n| cfg.supported() && n > 0 && n <= PublicStatement::MAX_TABLE_ROWS)
            .ok_or_else(|| {
                StarkError::VerificationFailed("unsupported parent hash domain".into())
            })?;
        let height = cfg.trace_rows(calls.next_power_of_two());
        let cost = Cost::new(ChipKind::Permutation, height, cfg)?;
        let fixed =
            (height.max(16) * ChipKind::Permutation.num_cols() * 4) as u64 + cost.plan + cost.proof;
        Ok(Self {
            height,
            calls,
            child_verification: Counts::for_chip(ChipKind::Permutation, height, cfg)?,
            resident_bytes: fixed + cost.workspace,
            streamed_bytes: fixed + cost.minimum_workspace(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_parents_count_once() {
        assert_eq!(parents(4, 1), 4);
        assert_eq!(parents(4, 3), 1 + 2 + 3 + 3);
        assert_eq!(parents(4, 16), 15);
    }

    #[test]
    fn one_query_opens_both_fri_halves() {
        let cfg = FriConfig {
            num_queries: 1,
            zero_knowledge: true,
            ..FriConfig::default()
        };
        let rule = ChipKind::ProofRuleTable;
        let calls = Counts::for_chip(rule, 256, &cfg).unwrap();
        let leaves = rule.num_cols().div_ceil(RATE)
            + rule.num_aux_cols().div_ceil(RATE)
            + (4 * NUM_QUOTIENT_CHUNKS).div_ceil(RATE)
            + 16_usize.div_ceil(RATE);
        let layers: usize = (5..=10).map(|depth| 2 * depth + 1).sum();
        assert_eq!(calls.leaves + calls.parents, leaves + 4 * 10 + layers);
    }

    #[test]
    fn hash_table_fits_its_own_next_level() {
        let cfg = FriConfig {
            zero_knowledge: true,
            ..FriConfig::default()
        };
        let mut child = Counts::for_chip(ChipKind::ProofRuleTable, 16384, &cfg).unwrap();
        assert_eq!(
            (child.transcript, child.leaves + child.parents),
            (270, 5872)
        );
        for _ in 0..6 {
            let parent = Parent::binary(child, &cfg).unwrap();
            assert_eq!(parent.height, 16384);
            assert_eq!(parent.calls, 2 * child.total());
            assert!(parent.streamed_bytes <= parent.resident_bytes);
            child = parent.child_verification;
        }
    }

    #[test]
    fn projections_stop_at_the_field_limit() {
        let cfg = FriConfig::default();
        for n in [0, 3, 9, 1 << 26, usize::MAX] {
            assert!(Counts::for_chip(ChipKind::ProofRuleTable, n, &cfg).is_err());
            if n > PublicStatement::MAX_TABLE_ROWS || n == 0 {
                assert!(
                    Parent::binary(
                        Counts {
                            transcript: n,
                            ..Counts::default()
                        },
                        &cfg
                    )
                    .is_err()
                );
            }
        }
    }
}
