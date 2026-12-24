//! Count operations from the current proof layout. No traces or timers.
use zkhol_field::{
    Ext4,
    poseidon2::{RATE, ROUNDS_F, ROUNDS_P, WIDTH},
};
use zkhol_ir::{ChipKind, PublicStatement};
use zkhol_zk::{FriConfig, air::NUM_QUOTIENT_CHUNKS};

const RULE: ChipKind = ChipKind::ProofRuleTable;

// At depth d at most min(2^d, queries) parents need a compression.
fn parents(depth: u32, queries: u64) -> u64 {
    (0..depth).map(|d| queries.min(1 << d)).sum()
}

fn hashes_per_child(rows: usize, cfg: &FriConfig) -> u64 {
    let depth = (rows * cfg.blowup).ilog2();
    let q = cfg.num_queries as u64;
    let widths = [
        RULE.num_cols(),
        RULE.num_aux_cols(),
        4 * NUM_QUOTIENT_CHUNKS,
        16,
    ];
    let mut hashes = widths
        .into_iter()
        .map(|w| q * w.div_ceil(RATE) as u64 + parents(depth, q))
        .sum::<u64>();
    // A query opens the same position in both halves. Share the top node.
    let mut d = depth;
    while (1 << d) > cfg.tail().0 {
        let pairs = q.min(1 << (d - 1));
        hashes += 2 * pairs + 1 + 2 * parents(d - 1, q);
        d -= 1;
    }
    hashes
}

fn report(steps: usize, cap: usize, cfg: &FriConfig) {
    let h = cfg.trace_rows(cap);
    let segments = steps.div_ceil(cap);
    let s = segments.next_power_of_two() as u64;
    let n = h as u64 * s;
    // The segment index is folded first. Each round uses a grid of five
    // points for the degree-four equality-weighted residual polynomial.
    let pairs = n - h as u64;
    let columns = RULE.num_cols() + RULE.num_aux_cols() / 4 + 2;
    let folded_bytes = pairs * columns as u64 * size_of::<Ext4>() as u64;
    let per_child = hashes_per_child(h, cfg);
    let hashes = per_child * segments as u64;
    // One round per row, two children, excluding dispatch and all non-hash checks.
    let parent_rows = (2 * per_child * (ROUNDS_F + ROUNDS_P) as u64).next_power_of_two();
    let sboxes = hashes * (WIDTH * ROUNDS_F + ROUNDS_P) as u64;
    println!(
        "{cap},{h},{segments},{},{},{},{per_child},{},{hashes},{sboxes},{parent_rows}",
        s.ilog2(),
        5 * pairs,
        folded_bytes,
        segments as u64 * h as u64 * cfg.blowup as u64
    );
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let parse = |i: usize, default: usize| {
        args.get(i).map_or(Ok(default), |v| {
            v.parse::<usize>()
                .map_err(|_| format!("invalid number {v}"))
        })
    };
    let steps = parse(0, 1_000_000)?;
    let cfg = FriConfig {
        zero_knowledge: true,
        num_queries: parse(1, 24)?,
        ..Default::default()
    };
    if !(1..1 << 26).contains(&steps) || !cfg.supported() {
        return Err("expected 1..2^26 steps and 1..=256 queries".into());
    }
    let caps = if args.len() <= 2 {
        vec![1024, 4096, 16384, 65536]
    } else {
        (2..args.len())
            .map(|i| parse(i, 0))
            .collect::<Result<_, _>>()?
    };
    println!(
        "cap,height,segments,segment_rounds,fold_air_evals,fold_output_bytes,per_child_hash_bound,leaf_air_evals,leaf_verify_hash_bound,leaf_verify_sbox_bound,two_child_hash_height"
    );
    for cap in caps {
        if !cap.is_power_of_two() || cap > PublicStatement::MAX_TABLE_ROWS {
            return Err("each cap must be a power of two in 1..=2^25".into());
        }
        report(steps, cap, &cfg);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_counts_include_shared_parents_once() {
        assert_eq!(parents(4, 1), 4);
        assert_eq!(parents(4, 3), 1 + 2 + 3 + 3);
        assert_eq!(parents(4, 16), 15);
    }

    #[test]
    fn one_query_opens_two_paths_in_each_fri_layer() {
        let cfg = FriConfig {
            num_queries: 1,
            zero_knowledge: true,
            ..FriConfig::default()
        };
        let rows = 256;
        let leaves = (RULE.num_cols().div_ceil(RATE)
            + RULE.num_aux_cols().div_ceil(RATE)
            + (4 * NUM_QUOTIENT_CHUNKS).div_ceil(RATE)
            + 16_usize.div_ceil(RATE)) as u64;
        // Four full-height trees. FRI goes from 1024 leaves down to 32.
        let layers: u64 = (5..=10).map(|depth| 2 * depth + 1).sum();
        assert_eq!(hashes_per_child(rows, &cfg), leaves + 4 * 10 + layers);
    }
}
