//! Count operations from the current proof layout. No traces or timers.
use zkhol_field::{Ext4, poseidon2::air::SBOXES};
use zkhol_ir::{ChipKind, PublicStatement};
use zkhol_zk::{
    FriConfig,
    recursion::hash_trace::cost::{Counts, Parent},
};

const RULE: ChipKind = ChipKind::ProofRuleTable;

fn report(steps: usize, cap: usize, cfg: &FriConfig) -> Result<(), String> {
    let h = cfg.trace_rows(cap);
    let segments = steps.div_ceil(cap);
    let s = segments.next_power_of_two() as u64;
    let n = h as u64 * s;
    // The segment index is folded first. Each round uses a grid of five
    // points for the degree-four equality-weighted residual polynomial.
    let pairs = n - h as u64;
    let columns = RULE.num_cols() + RULE.num_aux_cols() / 4 + 2;
    let folded_bytes = pairs * columns as u64 * size_of::<Ext4>() as u64;
    let leaf = Counts::for_chip(RULE, h, cfg).map_err(|e| e.to_string())?;
    let paths = (leaf.leaves + leaf.parents) as u64 * segments as u64;
    let mut child = leaf;
    let mut heights = Vec::new();
    let mut active_rows = Vec::new();
    let mut peak_resident = 0;
    let mut peak_streamed = 0;
    for _ in 0..s.ilog2() {
        let parent = Parent::binary(child, cfg).map_err(|e| e.to_string())?;
        heights.push(parent.height.to_string());
        active_rows.push(parent.calls.to_string());
        peak_resident = peak_resident.max(parent.resident_bytes);
        peak_streamed = peak_streamed.max(parent.streamed_bytes);
        child = parent.child_verification;
    }
    println!(
        "{cap},{h},{segments},{},{},{},{},{},{paths},{},{},{},{},{peak_resident},{peak_streamed}",
        s.ilog2(),
        5 * pairs,
        folded_bytes,
        leaf.leaves + leaf.parents,
        segments as u64 * h as u64 * cfg.blowup as u64,
        paths * SBOXES as u64,
        leaf.transcript,
        active_rows.join("/"),
        heights.join("/"),
    );
    Ok(())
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
        "cap,height,segments,segment_rounds,fold_air_evals,fold_output_bytes,per_child_hash_bound,leaf_air_evals,leaf_verify_hash_bound,leaf_verify_sbox_bound,per_leaf_transcript_permutations,parent_hash_row_bounds,parent_hash_heights,peak_hash_resident_bytes,peak_hash_min_bytes"
    );
    for cap in caps {
        if !cap.is_power_of_two() || cap > PublicStatement::MAX_TABLE_ROWS {
            return Err("each cap must be a power of two in 1..=2^25".into());
        }
        report(steps, cap, &cfg)?;
    }
    Ok(())
}
