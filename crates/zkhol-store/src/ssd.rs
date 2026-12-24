use crate::budget::MemoryBudget;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tempfile::TempDir;
use thiserror::Error;
use zkhol_field::BabyBear;

/// Number of field elements covered by one checksum.
pub const BLOCK: usize = 4096;

fn memory_backed(path: &Path) -> bool {
    let Ok(mounts) = std::fs::read_to_string("/proc/self/mountinfo") else {
        return false;
    };
    let path = path.canonicalize().unwrap_or_else(|_| path.to_owned());
    mounts
        .lines()
        .filter_map(|line| {
            let (left, right) = line.split_once(" - ")?;
            let mount = left.split_whitespace().nth(4)?.replace(r"\040", " ");
            path.starts_with(&mount)
                .then_some((mount.len(), right.split_whitespace().next()?))
        })
        .max_by_key(|(len, _)| *len)
        .is_some_and(|(_, fs)| matches!(fs, "tmpfs" | "ramfs"))
}

#[derive(Error, Debug)]
pub enum SsdError {
    #[error(transparent)]
    Budget(#[from] crate::BudgetError),
    #[error("invalid column data or range")]
    InvalidColumn,
    #[error("SSD I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error(
        "SSD chunk checksum mismatch for handle {handle_id}: expected {expected:#010x}, got {actual:#010x}"
    )]
    ChecksumMismatch {
        handle_id: u64,
        expected: u32,
        actual: u32,
    },
}

/// Handle to a column chunk spilled to Tier-2 SSD storage.
#[derive(Clone, Debug)]
pub struct DiskHandle {
    pub id: u64,
    pub path: PathBuf,
    pub num_elems: usize,
    pub byte_len: u64,
    pub crc32: u32,
    blocks: Vec<u32>,
}

/// Tier-2 non-compute SSD streaming store.
/// Cold SoA columns and finalized segment traces can be spilled here under RAM pressure
/// and streamed back in fixed-size tiles without exceeding the RAM budget.
pub struct SsdStreamStore {
    root_dir: PathBuf,
    _temp_guard: Option<TempDir>,
    next_id: AtomicU64,
    memory_backed: bool,
    budget: Arc<MemoryBudget>,
}

impl SsdStreamStore {
    /// Create an SSD spill store backed by an OS-managed temporary directory (cleaned up on drop).
    pub fn new_temp(budget: Arc<MemoryBudget>) -> Result<Self, SsdError> {
        let mut base = std::env::var_os("ZKHOL_SPILL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        if std::env::var_os("ZKHOL_SPILL_DIR").is_none()
            && memory_backed(&base)
            && Path::new("/var/tmp").is_dir()
            && !memory_backed(Path::new("/var/tmp"))
        {
            base = PathBuf::from("/var/tmp");
        }
        let dir = tempfile::Builder::new()
            .prefix("zkhol_ssd_")
            .tempdir_in(base)?;
        let root_dir = dir.path().to_path_buf();
        Ok(Self {
            memory_backed: memory_backed(&root_dir),
            root_dir,
            _temp_guard: Some(dir),
            next_id: AtomicU64::new(1),
            budget,
        })
    }

    /// Create an SSD spill store at an explicit directory (e.g. fast NVMe mount).
    pub fn new_at_dir(dir: impl AsRef<Path>, budget: Arc<MemoryBudget>) -> Result<Self, SsdError> {
        std::fs::create_dir_all(dir.as_ref())?;
        Ok(Self {
            memory_backed: memory_backed(dir.as_ref()),
            root_dir: dir.as_ref().to_path_buf(),
            _temp_guard: None,
            next_id: AtomicU64::new(1),
            budget,
        })
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Spill a slice of BabyBear field elements to SSD with CRC32 checksum.
    pub fn write_column(&self, tag: &str, data: &[BabyBear]) -> Result<DiskHandle, SsdError> {
        if self.memory_backed {
            return Err(std::io::Error::other(
                "RAM-backed spill directory. Set ZKHOL_SPILL_DIR to a disk-backed directory",
            )
            .into());
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let safe_tag: String = tag
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let path = self.root_dir.join(format!("col_{id:06}_{safe_tag}.zkcol"));

        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)?;
        let mut blocks = Vec::with_capacity(data.len().div_ceil(BLOCK));
        let mut crc = crc32fast::Hasher::new();
        let mut buf = Vec::with_capacity(BLOCK * 4);
        let result = (|| {
            for part in data.chunks(BLOCK) {
                buf.clear();
                for value in part {
                    buf.extend_from_slice(&value.as_u32().to_le_bytes());
                }
                crc.update(&buf);
                blocks.push(crc32fast::hash(&buf));
                file.write_all(&buf)?;
            }
            file.flush()
        })();
        if let Err(e) = result {
            drop(file);
            let _ = std::fs::remove_file(&path);
            return Err(e.into());
        }
        let byte_len = std::mem::size_of_val(data) as u64;
        self.budget.record_ssd_spill(byte_len);
        Ok(DiskHandle {
            id,
            path,
            num_elems: data.len(),
            byte_len,
            crc32: crc.finalize(),
            blocks,
        })
    }

    /// Validate each complete block before exposing any of its elements.
    pub fn read_into(
        &self,
        handle: &DiskHandle,
        start: usize,
        out: &mut [BabyBear],
    ) -> Result<(), SsdError> {
        let end = start
            .checked_add(out.len())
            .filter(|&x| x <= handle.num_elems)
            .ok_or(SsdError::InvalidColumn)?;
        if out.is_empty() {
            return Ok(());
        }
        let first = start / BLOCK;
        let mut file = File::open(&handle.path)?;
        file.seek(SeekFrom::Start((first * BLOCK * 4) as u64))?;
        let mut buf = [0u8; BLOCK * 4];
        for block in first..end.div_ceil(BLOCK) {
            let offset = block * BLOCK;
            let count = BLOCK.min(handle.num_elems - offset);
            let bytes = &mut buf[..4 * count];
            file.read_exact(bytes)?;
            self.budget.record_ssd_read(bytes.len() as u64);
            let actual = crc32fast::hash(bytes);
            let expected = handle.blocks[block];
            if actual != expected {
                return Err(SsdError::ChecksumMismatch {
                    handle_id: handle.id,
                    expected,
                    actual,
                });
            }
            for i in start.max(offset)..end.min(offset + count) {
                let j = 4 * (i - offset);
                let word = u32::from_le_bytes(bytes[j..j + 4].try_into().unwrap());
                if word >= zkhol_field::P {
                    return Err(SsdError::InvalidColumn);
                }
                out[i - start] = BabyBear::new_checked(word);
            }
        }
        Ok(())
    }

    pub fn read_column(&self, handle: &DiskHandle) -> Result<Vec<BabyBear>, SsdError> {
        self.read_column_range(handle, 0, handle.num_elems)
    }

    pub fn stream_column_tiles<F: FnMut(usize, &[BabyBear])>(
        &self,
        handle: &DiskHandle,
        tile_elems: usize,
        mut on_tile: F,
    ) -> Result<(), SsdError> {
        let mut buf = vec![BabyBear::ZERO; tile_elems.max(1).min(handle.num_elems)];
        for start in (0..handle.num_elems).step_by(tile_elems.max(1)) {
            let len = buf.len().min(handle.num_elems - start);
            self.read_into(handle, start, &mut buf[..len])?;
            on_tile(start, &buf[..len]);
        }
        Ok(())
    }

    pub fn read_column_range(
        &self,
        handle: &DiskHandle,
        start: usize,
        len: usize,
    ) -> Result<Vec<BabyBear>, SsdError> {
        let count = len.min(handle.num_elems.saturating_sub(start));
        let mut out = vec![BabyBear::ZERO; count];
        self.read_into(handle, start, &mut out)?;
        Ok(out)
    }

    pub fn delete_column(&self, handle: &DiskHandle) -> Result<(), SsdError> {
        std::fs::remove_file(&handle.path)?;
        self.budget.record_ssd_release(handle.byte_len);
        Ok(())
    }

    /// Begin writing a multi-column spilled matrix into a single backing file
    /// with per-block CRC32 verification and reused file descriptor for `pread`.
    pub fn create_matrix(
        self: &Arc<Self>,
        tag: &str,
        num_cols: usize,
        num_rows: usize,
    ) -> Result<MatrixWriter, SsdError> {
        if self.memory_backed {
            return Err(std::io::Error::other(
                "RAM-backed spill directory. Set ZKHOL_SPILL_DIR to a disk-backed directory",
            )
            .into());
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let safe_tag: String = tag
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let path = self.root_dir.join(format!("mat_{id:06}_{safe_tag}.zkmat"));
        let file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)?;
        let blocks_per_col = num_rows.div_ceil(BLOCK);
        Ok(MatrixWriter {
            store: self.clone(),
            id,
            path,
            file: Some(file),
            num_cols,
            written_cols: 0,
            num_rows,
            blocks_per_col,
            blocks: Vec::with_capacity(num_cols * blocks_per_col),
            byte_len: 0,
            buf: Vec::with_capacity(BLOCK * 4),
        })
    }
}

/// Incremental writer for a single-file column-major spilled matrix.
pub struct MatrixWriter {
    store: Arc<SsdStreamStore>,
    id: u64,
    path: PathBuf,
    file: Option<File>,
    num_cols: usize,
    written_cols: usize,
    num_rows: usize,
    blocks_per_col: usize,
    blocks: Vec<u32>,
    byte_len: u64,
    buf: Vec<u8>,
}

impl MatrixWriter {
    pub fn push_column(&mut self, data: &[BabyBear]) -> Result<(), SsdError> {
        if data.len() != self.num_rows || self.written_cols >= self.num_cols {
            return Err(SsdError::InvalidColumn);
        }
        let file = self.file.as_mut().ok_or(SsdError::InvalidColumn)?;
        for part in data.chunks(BLOCK) {
            self.buf.clear();
            for value in part {
                self.buf.extend_from_slice(&value.as_u32().to_le_bytes());
            }
            self.blocks.push(crc32fast::hash(&self.buf));
            file.write_all(&self.buf)?;
        }
        let bytes = std::mem::size_of_val(data) as u64;
        self.byte_len += bytes;
        self.written_cols += 1;
        self.store.budget.record_ssd_spill(bytes);
        Ok(())
    }

    pub fn finish(mut self) -> Result<SpilledMatrix, SsdError> {
        if self.written_cols != self.num_cols {
            return Err(SsdError::InvalidColumn);
        }
        let mut file = self.file.take().ok_or(SsdError::InvalidColumn)?;
        file.flush()?;
        Ok(SpilledMatrix {
            store: self.store.clone(),
            id: self.id,
            path: std::mem::take(&mut self.path),
            file,
            num_cols: self.num_cols,
            num_rows: self.num_rows,
            blocks_per_col: self.blocks_per_col,
            blocks: std::mem::take(&mut self.blocks),
            byte_len: self.byte_len,
        })
    }
}

impl Drop for MatrixWriter {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(&self.path);
            if self.byte_len > 0 {
                self.store.budget.record_ssd_release(self.byte_len);
            }
        }
    }
}

/// Single-file multi-column spilled matrix supporting concurrent lock-free `pread`
/// tiles and deduplicated batch row openings with per-block CRC32 verification.
pub struct SpilledMatrix {
    store: Arc<SsdStreamStore>,
    id: u64,
    path: PathBuf,
    file: File,
    num_cols: usize,
    num_rows: usize,
    blocks_per_col: usize,
    blocks: Vec<u32>,
    byte_len: u64,
}

impl SpilledMatrix {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), SsdError> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(buf, offset)?;
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let mut f = File::open(&self.path)?;
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(buf)?;
            Ok(())
        }
    }

    fn read_verified_block(
        &self,
        col: usize,
        block: usize,
        buf: &mut [u8; BLOCK * 4],
    ) -> Result<usize, SsdError> {
        let row_offset = block * BLOCK;
        let count = BLOCK.min(self.num_rows - row_offset);
        let file_offset = ((col * self.num_rows + row_offset) * 4) as u64;
        let bytes = &mut buf[..count * 4];
        self.read_exact_at(file_offset, bytes)?;
        self.store.budget.record_ssd_read(bytes.len() as u64);
        let actual = crc32fast::hash(bytes);
        let expected = self.blocks[col * self.blocks_per_col + block];
        if actual != expected {
            return Err(SsdError::ChecksumMismatch {
                handle_id: self.id,
                expected,
                actual,
            });
        }
        Ok(count)
    }

    fn read_col_range(
        &self,
        col: usize,
        start: usize,
        out: &mut [BabyBear],
        buf: &mut [u8; BLOCK * 4],
    ) -> Result<(), SsdError> {
        let end = start
            .checked_add(out.len())
            .filter(|&x| x <= self.num_rows)
            .ok_or(SsdError::InvalidColumn)?;
        if out.is_empty() {
            return Ok(());
        }
        let first = start / BLOCK;
        for block in first..end.div_ceil(BLOCK) {
            let offset = block * BLOCK;
            let count = self.read_verified_block(col, block, buf)?;
            let bytes = &buf[..count * 4];
            for i in start.max(offset)..end.min(offset + count) {
                let j = 4 * (i - offset);
                let word = u32::from_le_bytes(bytes[j..j + 4].try_into().unwrap());
                if word >= zkhol_field::P {
                    return Err(SsdError::InvalidColumn);
                }
                out[i - start] = BabyBear::new_checked(word);
            }
        }
        Ok(())
    }

    pub fn num_cols(&self) -> usize {
        self.num_cols
    }

    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Read a single column's window `[start .. start + len + halo)` with wrap-around.
    pub fn read_col_window(
        &self,
        col: usize,
        start: usize,
        len: usize,
        halo: usize,
    ) -> Result<Vec<BabyBear>, SsdError> {
        let total = len + halo;
        let first = (self.num_rows - start).min(total);
        let mut out = vec![BabyBear::ZERO; total];
        let mut buf = [0u8; BLOCK * 4];
        self.read_col_range(col, start, &mut out[..first], &mut buf)?;
        if first < total {
            self.read_col_range(col, 0, &mut out[first..], &mut buf)?;
        }
        Ok(out)
    }

    /// Read a window `[start .. start + len + halo)` (wrapping around `num_rows`
    /// for the halo) across all columns using lock-free `pread`.
    pub fn read_window(
        &self,
        start: usize,
        len: usize,
        halo: usize,
    ) -> Result<Vec<Vec<BabyBear>>, SsdError> {
        (0..self.num_cols)
            .map(|col| self.read_col_window(col, start, len, halo))
            .collect()
    }

    /// Read a sorted `(block, row_idx, query_pos)` plan for a single column,
    /// reading and CRC-verifying each touched block at most once.
    pub fn read_col_batched(
        &self,
        col: usize,
        by_block: &[(usize, usize, usize)],
        num_queries: usize,
    ) -> Result<Vec<BabyBear>, SsdError> {
        let mut col_vals = vec![BabyBear::ZERO; num_queries];
        let mut buf = [0u8; BLOCK * 4];
        let mut cur_block = usize::MAX;
        for &(block, idx, q) in by_block {
            if block != cur_block {
                self.read_verified_block(col, block, &mut buf)?;
                cur_block = block;
            }
            let j = 4 * (idx - block * BLOCK);
            let word = u32::from_le_bytes(buf[j..j + 4].try_into().unwrap());
            if word >= zkhol_field::P {
                return Err(SsdError::InvalidColumn);
            }
            col_vals[q] = BabyBear::new_checked(word);
        }
        Ok(col_vals)
    }

    /// Group query row indices by block for deduplicated `read_col_batched` calls.
    pub fn plan_row_batch(&self, indices: &[usize]) -> Result<Vec<(usize, usize, usize)>, SsdError> {
        if indices.iter().any(|&idx| idx >= self.num_rows) {
            return Err(SsdError::InvalidColumn);
        }
        let mut by_block: Vec<(usize, usize, usize)> = indices
            .iter()
            .enumerate()
            .map(|(q, &idx)| (idx / BLOCK, idx, q))
            .collect();
        by_block.sort_unstable_by_key(|&(b, idx, _)| (b, idx));
        Ok(by_block)
    }

    /// Read a batch of rows by index, deduplicating block reads and CRC checks
    /// across all requested indices.
    pub fn read_rows(&self, indices: &[usize]) -> Result<Vec<Vec<BabyBear>>, SsdError> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        let by_block = self.plan_row_batch(indices)?;
        let mut rows = vec![vec![BabyBear::ZERO; self.num_cols]; indices.len()];
        for c in 0..self.num_cols {
            let col_vals = self.read_col_batched(c, &by_block, indices.len())?;
            for (row, val) in rows.iter_mut().zip(col_vals) {
                row[c] = val;
            }
        }
        Ok(rows)
    }
}

impl Drop for SpilledMatrix {
    fn drop(&mut self) {
        if !self.path.as_os_str().is_empty() {
            let _ = std::fs::remove_file(&self.path);
            self.store.budget.record_ssd_release(self.byte_len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verify_ranges_before_use() {
        let store = SsdStreamStore::new_temp(MemoryBudget::default_cpu()).unwrap();
        let data = vec![BabyBear::ONE; BLOCK + 37];
        let handle = store.write_column("test", &data).unwrap();
        assert_eq!(
            store.read_column_range(&handle, BLOCK - 1, 4).unwrap(),
            data[BLOCK - 1..BLOCK + 3]
        );
        let mut f = OpenOptions::new().write(true).open(&handle.path).unwrap();
        f.seek(SeekFrom::Start((BLOCK * 4) as u64)).unwrap();
        f.write_all(&[0]).unwrap();
        assert!(matches!(
            store.read_column_range(&handle, BLOCK, 1),
            Err(SsdError::ChecksumMismatch { .. })
        ));
        assert!(store.stream_column_tiles(&handle, 128, |_, _| {}).is_err());
    }

    #[test]
    fn spilled_matrix_window_wrap_batch_rows_and_crc() {
        let store = Arc::new(SsdStreamStore::new_temp(MemoryBudget::default_cpu()).unwrap());
        let rows = BLOCK + 32;
        let cols: Vec<Vec<BabyBear>> = (0..3)
            .map(|c| {
                (0..rows)
                    .map(|r| BabyBear::new((c * 10000 + r) as u32))
                    .collect()
            })
            .collect();
        let mut writer = store.create_matrix("test", cols.len(), rows).unwrap();
        for col in &cols {
            writer.push_column(col).unwrap();
        }
        let mat = writer.finish().unwrap();
        let win = mat.read_window(BLOCK, 32, 4).unwrap();
        for c in 0..3 {
            assert_eq!(&win[c][..32], &cols[c][BLOCK..rows]);
            assert_eq!(&win[c][32..36], &cols[c][..4]);
        }
        let idxs = [BLOCK + 5, 3, BLOCK + 1, 3, 17];
        let got = mat.read_rows(&idxs).unwrap();
        for (q, &idx) in idxs.iter().enumerate() {
            let expected: Vec<_> = cols.iter().map(|col| col[idx]).collect();
            assert_eq!(got[q], expected);
        }
        // Corrupt the second block of column 1 and verify CRC mismatch.
        let mut f = OpenOptions::new().write(true).open(&mat.path).unwrap();
        f.seek(SeekFrom::Start(((rows + BLOCK) * 4) as u64)).unwrap();
        f.write_all(&[0xff]).unwrap();
        assert!(matches!(
            mat.read_rows(&[BLOCK + 1]),
            Err(SsdError::ChecksumMismatch { .. })
        ));
    }
}
