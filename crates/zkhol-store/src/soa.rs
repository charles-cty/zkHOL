use crate::budget::{MemoryBudget, MemoryPressure};
use crate::ssd::{DiskHandle, SsdError, SsdStreamStore};
use std::sync::Arc;
use zkhol_field::BabyBear;

/// 64-byte cache-line aligned block of 16 BabyBear elements (optimal for AVX2/AVX-512 SIMD).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug)]
struct AlignedBlock([BabyBear; 16]);

/// 64-byte aligned columnar vector of BabyBear field elements.
#[derive(Clone, Debug)]
pub struct AlignedColumn {
    blocks: Vec<AlignedBlock>,
    len: usize,
}

impl Default for AlignedColumn {
    fn default() -> Self {
        Self::new()
    }
}

impl AlignedColumn {
    pub fn new() -> Self {
        Self {
            blocks: Vec::new(),
            len: 0,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            blocks: Vec::with_capacity(cap.div_ceil(16)),
            len: 0,
        }
    }

    pub fn zeros(len: usize) -> Self {
        let num_blocks = len.div_ceil(16);
        Self {
            blocks: vec![AlignedBlock([BabyBear::ZERO; 16]); num_blocks],
            len,
        }
    }

    pub fn from_slice(data: &[BabyBear]) -> Self {
        let mut col = Self::zeros(data.len());
        col.as_mut_slice().copy_from_slice(data);
        col
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn byte_len(&self) -> u64 {
        (self.blocks.capacity() * std::mem::size_of::<AlignedBlock>()) as u64
    }

    #[inline]
    pub fn push(&mut self, val: BabyBear) {
        let block_idx = self.len >> 4;
        let lane = self.len & 15;
        if block_idx == self.blocks.len() {
            self.blocks.push(AlignedBlock([BabyBear::ZERO; 16]));
        }
        self.blocks[block_idx].0[lane] = val;
        self.len += 1;
    }

    pub fn resize(&mut self, new_len: usize, fill: BabyBear) {
        let old_len = self.len;
        let initialized = self.blocks.len() * 16;
        let new_blocks = new_len.div_ceil(16);
        if new_blocks > self.blocks.len() {
            self.blocks.resize(new_blocks, AlignedBlock([fill; 16]));
        } else {
            self.blocks.truncate(new_blocks);
        }
        self.len = new_len;
        // resize already filled new blocks. Only the previous tail can be stale.
        if new_len > old_len {
            self.as_mut_slice()[old_len..new_len.min(initialized)].fill(fill);
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[BabyBear] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: AlignedBlock is #[repr(C, align(64))] containing [BabyBear; 16] with no padding,
        // and blocks.len() * 16 >= self.len.
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr() as *const BabyBear, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [BabyBear] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: AlignedBlock is #[repr(C, align(64))] containing [BabyBear; 16] with no padding,
        // and blocks.len() * 16 >= self.len.
        unsafe {
            std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr() as *mut BabyBear, self.len)
        }
    }

    #[inline]
    pub fn is_64byte_aligned(&self) -> bool {
        self.blocks.is_empty() || (self.blocks.as_ptr() as usize).is_multiple_of(64)
    }
}

/// Storage residency for a single SoA column (Tier-1 CPU RAM vs Tier-2 SSD Streaming).
#[derive(Clone, Debug)]
pub enum ColumnResidency {
    InRam(AlignedColumn),
    Spilled(DiskHandle),
}

/// Hybrid AoS/SoA Structure-of-Arrays relational trace table with adaptive RAM<->SSD spilling.
#[derive(Debug)]
pub struct SoaTable {
    pub name: String,
    pub col_names: Vec<String>,
    columns: Vec<ColumnResidency>,
    num_rows: usize,
    budget: Arc<MemoryBudget>,
    tracked_ram_bytes: u64,
}

impl SoaTable {
    pub fn try_new(
        name: impl Into<String>,
        col_names: Vec<String>,
        capacity: usize,
        budget: Arc<MemoryBudget>,
    ) -> Result<Self, SsdError> {
        let mut table = Self::new(name, col_names, 0, budget);
        table.ensure_capacity(capacity)?;
        Ok(table)
    }

    fn ensure_capacity(&mut self, rows: usize) -> Result<(), SsdError> {
        let Some(ColumnResidency::InRam(first)) = self.columns.first() else {
            return Err(SsdError::InvalidColumn);
        };
        let needed = rows.div_ceil(16);
        if first.blocks.capacity() >= needed {
            return Ok(());
        }
        let target = needed
            .checked_next_power_of_two()
            .ok_or(SsdError::InvalidColumn)?;
        let total = (target as u64)
            .checked_mul(64)
            .and_then(|v| v.checked_mul(self.columns.len() as u64))
            .ok_or(SsdError::InvalidColumn)?;
        let mut permit = self
            .budget
            .try_reserve(total.saturating_sub(self.tracked_ram_bytes), &self.name)?;
        for col in &mut self.columns {
            let ColumnResidency::InRam(c) = col else {
                return Err(SsdError::InvalidColumn);
            };
            let before = c.byte_len();
            c.blocks
                .try_reserve_exact(target - c.blocks.len())
                .map_err(std::io::Error::other)?;
            let added = c.byte_len() - before;
            self.tracked_ram_bytes += added;
            permit.charge_table(added);
        }
        Ok(())
    }

    pub fn try_push_row(&mut self, row: &[BabyBear]) -> Result<(), SsdError> {
        self.ensure_capacity(self.num_rows + 1)?;
        self.push_row(row);
        Ok(())
    }

    /// Fill a new resident table in cache-line blocks. Check the row count
    /// before publishing the table. The last block can be partially active.
    pub fn try_from_rows<const N: usize>(
        name: impl Into<String>,
        col_names: Vec<String>,
        count: usize,
        budget: Arc<MemoryBudget>,
        mut rows: impl Iterator<Item = [BabyBear; N]>,
    ) -> Result<Self, SsdError> {
        if col_names.len() != N {
            return Err(SsdError::InvalidColumn);
        }
        let mut table = Self::try_new(name, col_names, count, budget)?;
        let mut tile = [[BabyBear::ZERO; N]; 16];
        while table.num_rows < count {
            let len = (count - table.num_rows).min(16);
            for row in &mut tile[..len] {
                *row = rows.next().ok_or(SsdError::InvalidColumn)?;
            }
            for (j, column) in table.columns.iter_mut().enumerate() {
                let ColumnResidency::InRam(c) = column else {
                    unreachable!()
                };
                c.blocks
                    .push(AlignedBlock(std::array::from_fn(|i| tile[i][j])));
                c.len += len;
            }
            table.num_rows += len;
        }
        if rows.next().is_some() {
            return Err(SsdError::InvalidColumn);
        }
        Ok(table)
    }

    pub fn try_pad(&mut self, min_rows: usize) -> Result<(), SsdError> {
        self.ensure_capacity(
            self.num_rows
                .max(min_rows)
                .checked_next_power_of_two()
                .ok_or(SsdError::InvalidColumn)?,
        )?;
        let active = self.num_rows;
        self.pad_to_power_of_two(min_rows);
        if std::env::var_os("ZKHOL_PROFILE").is_some() {
            eprintln!(
                "[table] {} active={} padded={} cols={} bytes={}",
                self.name,
                active,
                self.num_rows,
                self.num_cols(),
                self.num_rows * self.num_cols() * 4
            );
        }
        Ok(())
    }

    pub fn new(
        name: impl Into<String>,
        col_names: Vec<String>,
        capacity: usize,
        budget: Arc<MemoryBudget>,
    ) -> Self {
        let cols: Vec<ColumnResidency> = col_names
            .iter()
            .map(|_| ColumnResidency::InRam(AlignedColumn::with_capacity(capacity)))
            .collect();
        let bytes = cols.len() as u64 * capacity.div_ceil(16) as u64 * 64;
        budget.record_ram_alloc(bytes);
        Self {
            name: name.into(),
            col_names,
            columns: cols,
            num_rows: 0,
            budget,
            tracked_ram_bytes: bytes,
        }
    }

    pub fn from_columns(
        name: impl Into<String>,
        col_names: Vec<String>,
        cols: Vec<AlignedColumn>,
        budget: Arc<MemoryBudget>,
    ) -> Self {
        assert_eq!(col_names.len(), cols.len());
        let num_rows = cols.first().map(|c| c.len()).unwrap_or(0);
        for c in &cols {
            assert_eq!(c.len(), num_rows);
        }
        let bytes: u64 = cols.iter().map(|c| c.byte_len()).sum();
        budget.record_ram_alloc(bytes);
        Self {
            name: name.into(),
            col_names,
            columns: cols.into_iter().map(ColumnResidency::InRam).collect(),
            num_rows,
            budget,
            tracked_ram_bytes: bytes,
        }
    }

    #[inline]
    pub fn num_cols(&self) -> usize {
        self.columns.len()
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub fn is_spilled(&self) -> bool {
        self.columns
            .iter()
            .any(|c| matches!(c, ColumnResidency::Spilled(_)))
    }

    /// Push a single AoS row into the SoA columns (all columns must be resident in RAM).
    pub fn push_row(&mut self, row: &[BabyBear]) {
        assert_eq!(row.len(), self.columns.len());
        let mut delta_bytes = 0i64;
        for (col, &val) in self.columns.iter_mut().zip(row.iter()) {
            match col {
                ColumnResidency::InRam(c) => {
                    let before = c.byte_len() as i64;
                    c.push(val);
                    let after = c.byte_len() as i64;
                    delta_bytes += after - before;
                }
                ColumnResidency::Spilled(_) => {
                    panic!("cannot push_row to spilled SoaTable '{}'", self.name);
                }
            }
        }
        self.num_rows += 1;
        if delta_bytes > 0 {
            self.tracked_ram_bytes += delta_bytes as u64;
            self.budget.record_ram_alloc(delta_bytes as u64);
        }
    }

    /// Pad table rows up to the next power of two (minimum `min_rows`) using zero/padding rows.
    pub fn pad_to_power_of_two(&mut self, min_rows: usize) {
        let target = self.num_rows.max(min_rows).next_power_of_two();
        if target == self.num_rows {
            return;
        }
        let mut delta = 0u64;
        for col in &mut self.columns {
            if let ColumnResidency::InRam(c) = col {
                let before = c.byte_len();
                c.resize(target, BabyBear::ZERO);
                delta += c.byte_len().saturating_sub(before);
            } else {
                panic!("cannot pad spilled SoaTable '{}'", self.name);
            }
        }
        self.num_rows = target;
        self.tracked_ram_bytes += delta;
        self.budget.record_ram_alloc(delta);
    }

    /// Borrow a resident column as a slice.
    pub fn col_slice(&self, col_idx: usize) -> Option<&[BabyBear]> {
        match &self.columns[col_idx] {
            ColumnResidency::InRam(c) => Some(c.as_slice()),
            ColumnResidency::Spilled(_) => None,
        }
    }

    /// Read a column range into the caller's buffer without reloading a table.
    pub fn read_col_into(
        &self,
        ssd: &SsdStreamStore,
        col: usize,
        start: usize,
        dst: &mut [BabyBear],
    ) -> Result<(), SsdError> {
        let end = start
            .checked_add(dst.len())
            .filter(|&v| v <= self.num_rows)
            .ok_or(SsdError::InvalidColumn)?;
        match self.columns.get(col).ok_or(SsdError::InvalidColumn)? {
            ColumnResidency::InRam(src) => {
                dst.copy_from_slice(&src.as_slice()[start..end]);
                Ok(())
            }
            ColumnResidency::Spilled(handle) => ssd.read_into(handle, start, dst),
        }
    }

    /// Fill lookup multiplicities prior to committing or spilling a table.
    pub fn col_slice_mut(&mut self, col_idx: usize) -> Option<&mut [BabyBear]> {
        match &mut self.columns[col_idx] {
            ColumnResidency::InRam(c) => Some(c.as_mut_slice()),
            ColumnResidency::Spilled(_) => None,
        }
    }

    /// Borrow all resident columns as slices (returns None if any column is spilled).
    pub fn all_col_slices(&self) -> Option<Vec<&[BabyBear]>> {
        self.columns
            .iter()
            .map(|c| match c {
                ColumnResidency::InRam(col) => Some(col.as_slice()),
                ColumnResidency::Spilled(_) => None,
            })
            .collect()
    }

    /// Read a single row as an AoS vector (requires table in RAM).
    pub fn get_row(&self, row_idx: usize) -> Vec<BabyBear> {
        assert!(row_idx < self.num_rows);
        self.columns
            .iter()
            .map(|c| match c {
                ColumnResidency::InRam(col) => col.as_slice()[row_idx],
                ColumnResidency::Spilled(_) => {
                    panic!(
                        "get_row on spilled table '{}'; reload or stream first",
                        self.name
                    )
                }
            })
            .collect()
    }

    /// Spill all resident columns to Tier-2 SSD Streaming store and free their RAM.
    pub fn spill_to_ssd(&mut self, ssd: &SsdStreamStore) -> Result<u64, SsdError> {
        let mut freed = 0u64;
        for (idx, col) in self.columns.iter_mut().enumerate() {
            if let ColumnResidency::InRam(c) = col {
                let tag = format!("{}_{}", self.name, self.col_names[idx]);
                let handle = ssd.write_column(&tag, c.as_slice())?;
                let bytes = c.byte_len();
                freed += bytes;
                *col = ColumnResidency::Spilled(handle);
                self.tracked_ram_bytes -= bytes;
                self.budget.record_ram_free(bytes);
            }
        }
        Ok(freed)
    }

    /// Spill only if the adaptive MemoryBudget reports SoftSpill or HardSpill pressure.
    pub fn spill_if_under_pressure(&mut self, ssd: &SsdStreamStore) -> Result<bool, SsdError> {
        match self.budget.pressure() {
            MemoryPressure::Normal | MemoryPressure::LimitCache => Ok(false),
            MemoryPressure::SoftSpill | MemoryPressure::HardSpill | MemoryPressure::Critical => {
                self.spill_to_ssd(ssd)?;
                Ok(true)
            }
        }
    }

    /// Reload all spilled columns back into aligned RAM buffers.
    pub fn reload_from_ssd(&mut self, ssd: &SsdStreamStore) -> Result<(), SsdError> {
        let mut permit = self.budget.try_reserve(self.reload_bytes(), &self.name)?;
        for col in &mut self.columns {
            if let ColumnResidency::Spilled(handle) = col {
                let mut aligned = AlignedColumn::new();
                aligned
                    .blocks
                    .try_reserve_exact(handle.num_elems.div_ceil(16))
                    .map_err(std::io::Error::other)?;
                aligned.resize(handle.num_elems, BabyBear::ZERO);
                ssd.read_into(handle, 0, aligned.as_mut_slice())?;
                ssd.delete_column(handle)?;
                let bytes = aligned.byte_len();
                *col = ColumnResidency::InRam(aligned);
                self.tracked_ram_bytes += bytes;
                permit.charge_table(bytes);
            }
        }
        drop(permit);
        Ok(())
    }

    pub fn reload_bytes(&self) -> u64 {
        self.columns
            .iter()
            .map(|col| match col {
                ColumnResidency::InRam(_) => 0,
                ColumnResidency::Spilled(h) => h.num_elems.div_ceil(16) as u64 * 64,
            })
            .sum()
    }

    pub fn resident_bytes(&self) -> u64 {
        self.tracked_ram_bytes
    }

    /// Stream rows in bounded tiles (works transparently whether resident in RAM or spilled on SSD!).
    pub fn stream_row_tiles<F>(
        &self,
        ssd: Option<&SsdStreamStore>,
        tile_rows: usize,
        mut on_tile: F,
    ) -> Result<(), SsdError>
    where
        F: FnMut(usize, &[Vec<BabyBear>]),
    {
        let tile = tile_rows.max(1);
        let mut start = 0usize;
        while start < self.num_rows {
            let count = (self.num_rows - start).min(tile);
            let mut col_tiles = Vec::with_capacity(self.columns.len());
            for col in &self.columns {
                match col {
                    ColumnResidency::InRam(c) => {
                        col_tiles.push(c.as_slice()[start..start + count].to_vec());
                    }
                    ColumnResidency::Spilled(handle) => {
                        let store = ssd.ok_or(SsdError::InvalidColumn)?;
                        col_tiles.push(store.read_column_range(handle, start, count)?);
                    }
                }
            }
            on_tile(start, &col_tiles);
            start += count;
        }
        Ok(())
    }
}

impl Drop for SoaTable {
    fn drop(&mut self) {
        if self.tracked_ram_bytes > 0 {
            self.budget.record_ram_free(self.tracked_ram_bytes);
            self.tracked_ram_bytes = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_rows_preserve_order_padding_and_budget() {
        let budget = MemoryBudget::new(8192, 0);
        let names = || vec!["x".into(), "y".into()];
        let row = |i: usize| [BabyBear::from(i + 1), BabyBear::from(i + 7)];
        for len in [0, 1, 15, 16, 17, 31, 32, 33, 63] {
            let mut t =
                SoaTable::try_from_rows("t", names(), len, budget.clone(), (0..len).map(row))
                    .unwrap();
            assert_eq!(t.num_rows(), len);
            t.try_pad(8).unwrap();
            for i in 0..t.num_rows() {
                let expected = if i < len { row(i) } else { [BabyBear::ZERO; 2] };
                assert_eq!(t.get_row(i), expected);
            }
            assert_eq!(t.resident_bytes(), budget.live_ram_bytes());
        }
        for (expected, actual) in [(17, 16), (16, 17), (2048, 2048)] {
            assert!(
                SoaTable::try_from_rows(
                    "t",
                    names(),
                    expected,
                    budget.clone(),
                    (0..actual).map(row)
                )
                .is_err()
            );
            assert_eq!(budget.live_ram_bytes(), 0);
        }
    }
}
