//! Logical STARK domains borrow physical IR segments. Only the column being
//! transformed or the LogUp block being scanned needs contiguous storage.
use super::*;
use zkhol_ir::IrSegment;
use zkhol_store::ssd::BLOCK as TILE;
use zkhol_store::{SoaTable, SsdError, SsdStreamStore};

pub(super) struct Domain<'a> {
    pub segment_id: usize,
    pub proof_step_range: (usize, usize),
    pub tables: Vec<(ChipKind, Table<'a>)>,
}

pub(super) enum Table<'a> {
    Single(&'a mut SoaTable),
    Split(RuleRows<'a>),
}

pub(crate) enum MainTrace<'a> {
    Columns(Vec<&'a [BabyBear]>),
    Split(&'a RuleRows<'a>),
}

impl MainTrace<'_> {
    pub fn width(&self) -> usize {
        match self {
            Self::Columns(cols) => cols.len(),
            Self::Split(rows) => rows.parts[0].table.num_cols(),
        }
    }
}

impl Table<'_> {
    pub fn num_rows(&self) -> usize {
        match self {
            Self::Single(t) => t.num_rows(),
            Self::Split(rows) => rows.height,
        }
    }

    pub fn reload_bytes(&self) -> u64 {
        match self {
            Self::Single(t) => t.reload_bytes(),
            Self::Split(_) => 0,
        }
    }

    pub fn input(&self) -> Result<MainTrace<'_>, StarkError> {
        match self {
            Self::Single(t) => t
                .all_col_slices()
                .map(MainTrace::Columns)
                .ok_or_else(invalid_layout),
            Self::Split(rows) => Ok(MainTrace::Split(rows)),
        }
    }
}

pub(crate) struct RuleRows<'a> {
    height: usize,
    tile: usize,
    window_count: usize,
    rt: &'a HeterogeneousRuntime,
    parts: Vec<Part<'a>>,
}

struct Part<'a> {
    table: &'a SoaTable,
    source: usize,
    start: usize,
    end: usize,
}

impl RuleRows<'_> {
    pub fn tile(&self) -> usize {
        self.tile
    }

    pub fn workers(&self) -> (usize, Option<zkhol_store::Reservation>) {
        crate::schedule::rule_workers(&self.rt.budget, self.tile, self.window_count)
    }

    pub fn windows(&self) -> impl Iterator<Item = RuleWindow<'_>> {
        self.parts.iter().flat_map(move |p| {
            (p.start..p.end).step_by(TILE).map(move |start| RuleWindow {
                table: p.table,
                ssd: &self.rt.ssd,
                offset: p.source + start - p.start,
                start,
                count: (p.end - start).min(TILE),
            })
        })
    }

    /// Read one logical column directly into the interpolation buffer.
    pub fn read_column(&self, col: usize, dst: &mut [BabyBear]) -> Result<(), SsdError> {
        for part in &self.parts {
            part.table.read_col_into(
                &self.rt.ssd,
                col,
                part.source,
                &mut dst[part.start..part.end],
            )?;
        }
        dst[self.parts.last().unwrap().end..].fill(BabyBear::ZERO);
        Ok(())
    }
}

pub(crate) struct RuleWindow<'a> {
    table: &'a SoaTable,
    ssd: &'a SsdStreamStore,
    offset: usize,
    pub start: usize,
    pub count: usize,
}

impl RuleWindow<'_> {
    /// Borrow resident columns. Allocate scratch only for spilled columns.
    pub fn with_columns<T>(&self, scan: impl FnOnce(&[&[BabyBear]]) -> T) -> Result<T, SsdError> {
        let mut scratch = Vec::new();
        if self.table.is_spilled() {
            for j in 0..self.table.num_cols() {
                let mut values = vec![BabyBear::ZERO; self.count];
                self.table
                    .read_col_into(self.ssd, j, self.offset, &mut values)?;
                scratch.push(values);
            }
        }
        let cols = if scratch.is_empty() {
            let end = self.offset + self.count;
            (0..self.table.num_cols())
                .map(|j| &self.table.col_slice(j).unwrap()[self.offset..end])
                .collect::<Vec<_>>()
        } else {
            scratch.iter().map(Vec::as_slice).collect()
        };
        Ok(scan(&cols))
    }
}

fn validate_padding(
    table: &SoaTable,
    active: usize,
    ssd: &SsdStreamStore,
) -> Result<(), StarkError> {
    if active == table.num_rows() {
        return Ok(());
    }
    let mut buffer = [BabyBear::ZERO; TILE];
    for col in 0..table.num_cols() {
        if let Some(values) = table.col_slice(col) {
            if values[active..].iter().any(|v| !v.is_zero()) {
                return Err(invalid_layout());
            }
        } else {
            for start in (active..table.num_rows()).step_by(buffer.len()) {
                let count = buffer.len().min(table.num_rows() - start);
                table.read_col_into(ssd, col, start, &mut buffer[..count])?;
                if buffer[..count].iter().any(|v| !v.is_zero()) {
                    return Err(invalid_layout());
                }
            }
        }
    }
    Ok(())
}

pub(super) fn domains<'a, const LIMIT: usize>(
    source: &'a mut [IrSegment],
    total: usize,
    rt: &'a HeterogeneousRuntime,
    prepare_split: impl FnOnce(&mut [IrSegment]) -> Result<(), StarkError>,
) -> Result<Vec<Domain<'a>>, StarkError> {
    let kind = ChipKind::ProofRuleTable;
    let width = kind.num_cols();
    let mut cursor = 0;
    let mut aligned = true;
    for (id, seg) in source.iter().enumerate() {
        let (start, end) = seg.proof_step_range;
        if id != seg.segment_id
            || start != cursor
            || end < start
            || end > total
            || (end == start && (total != 0 || id != 0))
            || (id > 0 && seg.tables.len() != 1)
            || seg
                .tables
                .iter()
                .any(|(k, _)| !ChipKind::PROGRAM.contains(k))
            || seg
                .tables
                .windows(2)
                .any(|w| w[0].0 as usize >= w[1].0 as usize)
        {
            return Err(invalid_layout());
        }
        let (_, table) = seg
            .tables
            .iter()
            .find(|(k, _)| *k == kind)
            .ok_or_else(invalid_layout)?;
        if table.num_rows() != (end - start).max(8).next_power_of_two() || table.num_cols() != width
        {
            return Err(invalid_layout());
        }
        aligned &= end == (start + LIMIT).min(total);
        cursor = end;
    }
    if cursor != total || source.is_empty() {
        return Err(invalid_layout());
    }
    if aligned {
        return Ok(source
            .iter_mut()
            .map(|seg| Domain {
                segment_id: seg.segment_id,
                proof_step_range: seg.proof_step_range,
                tables: seg
                    .tables
                    .iter_mut()
                    .map(|(chip, t)| (*chip, Table::Single(t)))
                    .collect(),
            })
            .collect());
    }

    prepare_split(source)?;
    let mut global = Vec::new();
    let mut groups: Vec<_> = (0..total)
        .step_by(LIMIT)
        .map(|start| {
            let end = (start + LIMIT).min(total);
            RuleRows {
                rt,
                window_count: 0,
                height: (end - start).max(8).next_power_of_two(),
                tile: 0,
                parts: Vec::new(),
            }
        })
        .collect();
    let mut slot = 0;
    for seg in source {
        for (chip, table) in &mut seg.tables {
            if *chip != kind {
                global.push((*chip, Table::Single(table)));
                continue;
            }
            if seg.segment_id == 0 {
                slot = global.len();
            }
            let (start, end) = seg.proof_step_range;
            validate_padding(table, end - start, &rt.ssd)?;
            let mut row = start;
            while row < end {
                let id = row / LIMIT;
                let base = id * LIMIT;
                let stop = end.min(base + LIMIT);
                let group = &mut groups[id];
                group.window_count += (stop - row).div_ceil(TILE);
                group.tile = group.tile.max((stop - row).min(TILE));
                group.parts.push(Part {
                    table,
                    source: row - start,
                    start: row - base,
                    end: stop - base,
                });
                row = stop;
            }
        }
    }
    Ok(groups
        .into_iter()
        .enumerate()
        .map(|(id, rows)| {
            let mut tables = std::mem::take(&mut global);
            tables.insert(if id == 0 { slot } else { 0 }, (kind, Table::Split(rows)));
            let start = id * LIMIT;
            Domain {
                segment_id: id,
                proof_step_range: (start, (start + LIMIT).min(total)),
                tables,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests;
