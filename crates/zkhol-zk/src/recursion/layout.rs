//! Lowering tiles are local to the prover. A fourfold BabyBear extension
//! supports 2^25 trace rows. The step limit permits at most two rule domains.
use super::*;
use zkhol_ir::IrSegment;
use zkhol_store::SoaTable;

pub(super) fn prove(
    ir: &mut RelationalIrProgram,
    cfg: &FriConfig,
    rt: &HeterogeneousRuntime,
) -> Result<Vec<AggregationTree>, StarkError> {
    let total = ir.statement.total_proof_steps;
    let mut cursor = 0;
    let mut rules = Vec::new();
    for (id, seg) in ir.segments.iter().enumerate() {
        let (start, end) = seg.proof_step_range;
        if id != seg.segment_id
            || start != cursor
            || end < start
            || end > total
            || (end == start && (total != 0 || id != 0))
            || (id > 0 && seg.tables.len() != 1)
            || seg
                .tables
                .windows(2)
                .any(|w| w[0].0 as usize >= w[1].0 as usize)
        {
            return Err(invalid_layout());
        }
        let mut tables = seg
            .tables
            .iter()
            .enumerate()
            .filter(|(_, (k, _))| *k == ChipKind::ProofRuleTable);
        let (slot, (_, table)) = tables.next().ok_or_else(invalid_layout)?;
        if tables.next().is_some()
            || table.num_rows() != (end - start).max(8).next_power_of_two()
            || table.num_cols() != ChipKind::ProofRuleTable.num_cols()
        {
            return Err(invalid_layout());
        }
        rules.push(slot);
        cursor = end;
    }
    if cursor != total || rules.is_empty() {
        return Err(invalid_layout());
    }
    if ir.segments.iter().all(|seg| {
        seg.proof_step_range
            == (
                seg.segment_id * MAX_RULE_ROWS,
                ((seg.segment_id + 1) * MAX_RULE_ROWS).min(total),
            )
    }) {
        return cpu::prove(ir, cfg, rt);
    }
    let kind = ChipKind::ProofRuleTable;
    let mut groups = Vec::new();
    for start in (0..total).step_by(MAX_RULE_ROWS) {
        let end = (start + MAX_RULE_ROWS).min(total);
        let table = SoaTable::try_new(
            kind.name(),
            kind.col_names(),
            end - start,
            rt.budget.clone(),
        )?;
        groups.push(IrSegment {
            segment_id: groups.len(),
            proof_step_range: (start, end),
            tables: vec![(kind, table)],
        });
    }

    // Copy only the active prefix. A spilled input is read in bounded tiles.
    let mut row = vec![BabyBear::ZERO; kind.num_cols()];
    let tile = 1024.min(
        ir.segments
            .iter()
            .map(|s| s.proof_step_range.1 - s.proof_step_range.0)
            .max()
            .unwrap()
            .max(8)
            .next_power_of_two(),
    );
    let _scratch = rt
        .budget
        .try_reserve((tile * kind.num_cols() * 4) as u64, "rule input tiles")?;
    for (seg, &slot) in ir.segments.iter().zip(&rules) {
        let (start, end) = seg.proof_step_range;
        let mut invalid = false;
        seg.tables[slot]
            .1
            .stream_row_tiles(Some(&rt.ssd), tile, |offset, cols| {
                for i in 0..cols[0].len() {
                    let index = start + offset + i;
                    if index >= end {
                        invalid |= cols.iter().any(|col| !col[i].is_zero());
                        continue;
                    }
                    for (out, col) in row.iter_mut().zip(cols) {
                        *out = col[i];
                    }
                    groups[index / MAX_RULE_ROWS].tables[0].1.push_row(&row);
                }
            })?;
        if invalid {
            return Err(invalid_layout());
        }
    }
    drop(_scratch);
    for group in &mut groups {
        group.tables[0].1.try_pad(8)?;
    }
    // Borrow the global tables without duplicating them. Restore the original
    // IR layout even if proving or a budget reservation fails.
    let slot = rules[0];
    let joined = groups[0].tables.pop().unwrap();
    groups[0].tables = std::mem::take(&mut ir.segments[0].tables);
    let original = std::mem::replace(&mut groups[0].tables[slot], joined);
    std::mem::swap(&mut ir.segments, &mut groups);
    let result = cpu::prove(ir, cfg, rt);
    std::mem::swap(&mut ir.segments, &mut groups);
    groups[0].tables[slot] = original;
    ir.segments[0].tables = std::mem::take(&mut groups[0].tables);
    result
}
