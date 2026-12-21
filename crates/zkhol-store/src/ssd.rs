use crate::budget::MemoryBudget;
use parking_lot::Mutex;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tempfile::TempDir;
use thiserror::Error;
use zkhol_field::BabyBear;

#[derive(Error, Debug)]
pub enum SsdError {
    #[error("SSD I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("SSD chunk checksum mismatch for handle {handle_id}: expected {expected:#010x}, got {actual:#010x}")]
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
}

/// Tier-2 non-compute SSD streaming store.
/// Cold SoA columns and finalized segment traces can be spilled here under RAM pressure
/// and streamed back in fixed-size tiles without exceeding the RAM budget.
pub struct SsdStreamStore {
    root_dir: PathBuf,
    _temp_guard: Option<TempDir>,
    next_id: AtomicU64,
    budget: Arc<MemoryBudget>,
    io_lock: Mutex<()>,
}

impl SsdStreamStore {
    /// Create an SSD spill store backed by an OS-managed temporary directory (cleaned up on drop).
    pub fn new_temp(budget: Arc<MemoryBudget>) -> Result<Self, SsdError> {
        let dir = tempfile::Builder::new().prefix("zkhol_ssd_").tempdir()?;
        let root_dir = dir.path().to_path_buf();
        Ok(Self {
            root_dir,
            _temp_guard: Some(dir),
            next_id: AtomicU64::new(1),
            budget,
            io_lock: Mutex::new(()),
        })
    }

    /// Create an SSD spill store at an explicit directory (e.g. fast NVMe mount).
    pub fn new_at_dir(dir: impl AsRef<Path>, budget: Arc<MemoryBudget>) -> Result<Self, SsdError> {
        std::fs::create_dir_all(dir.as_ref())?;
        Ok(Self {
            root_dir: dir.as_ref().to_path_buf(),
            _temp_guard: None,
            next_id: AtomicU64::new(1),
            budget,
            io_lock: Mutex::new(()),
        })
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Spill a slice of BabyBear field elements to SSD with CRC32 checksum.
    pub fn write_column(&self, tag: &str, data: &[BabyBear]) -> Result<DiskHandle, SsdError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let safe_tag: String = tag
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        let path = self.root_dir.join(format!("col_{id:06}_{safe_tag}.zkcol"));

        // Serialize as little-endian u32 stream
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &fe in data {
            bytes.extend_from_slice(&fe.as_u32().to_le_bytes());
        }
        let crc = crc32fast::hash(&bytes);
        let byte_len = bytes.len() as u64;

        {
            let _g = self.io_lock.lock();
            let mut file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&path)?;
            file.write_all(&bytes)?;
            file.flush()?;
        }

        self.budget.record_ssd_spill(byte_len);
        Ok(DiskHandle {
            id,
            path,
            num_elems: data.len(),
            byte_len,
            crc32: crc,
        })
    }

    /// Load an entire spilled column back into RAM and verify CRC32 integrity.
    pub fn read_column(&self, handle: &DiskHandle) -> Result<Vec<BabyBear>, SsdError> {
        let mut bytes = vec![0u8; handle.byte_len as usize];
        {
            let _g = self.io_lock.lock();
            let mut file = File::open(&handle.path)?;
            file.read_exact(&mut bytes)?;
        }
        let actual_crc = crc32fast::hash(&bytes);
        if actual_crc != handle.crc32 {
            return Err(SsdError::ChecksumMismatch {
                handle_id: handle.id,
                expected: handle.crc32,
                actual: actual_crc,
            });
        }
        self.budget.record_ssd_read(handle.byte_len);

        let mut out = Vec::with_capacity(handle.num_elems);
        for chunk in bytes.chunks_exact(4) {
            let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            out.push(BabyBear::new_checked(v));
        }
        Ok(out)
    }

    /// Stream a spilled column in bounded tiles of `tile_elems` without materializing the full column in RAM.
    pub fn stream_column_tiles<F>(
        &self,
        handle: &DiskHandle,
        tile_elems: usize,
        mut on_tile: F,
    ) -> Result<(), SsdError>
    where
        F: FnMut(usize, &[BabyBear]),
    {
        let tile = tile_elems.max(1);
        let mut file = File::open(&handle.path)?;
        let mut buf = vec![0u8; tile * 4];
        let mut tile_vec = Vec::with_capacity(tile);
        let mut offset = 0usize;

        while offset < handle.num_elems {
            let count = (handle.num_elems - offset).min(tile);
            let nbytes = count * 4;
            file.read_exact(&mut buf[..nbytes])?;
            self.budget.record_ssd_read(nbytes as u64);

            tile_vec.clear();
            for chunk in buf[..nbytes].chunks_exact(4) {
                let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                tile_vec.push(BabyBear::new_checked(v));
            }
            on_tile(offset, &tile_vec);
            offset += count;
        }
        Ok(())
    }

    /// Read a contiguous range `[start .. start + len)` directly from SSD using seek.
    pub fn read_column_range(
        &self,
        handle: &DiskHandle,
        start: usize,
        len: usize,
    ) -> Result<Vec<BabyBear>, SsdError> {
        let end = (start + len).min(handle.num_elems);
        let count = end.saturating_sub(start);
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut buf = vec![0u8; count * 4];
        {
            let _g = self.io_lock.lock();
            let mut file = File::open(&handle.path)?;
            file.seek(SeekFrom::Start((start * 4) as u64))?;
            file.read_exact(&mut buf)?;
        }
        self.budget.record_ssd_read((count * 4) as u64);
        let mut out = Vec::with_capacity(count);
        for chunk in buf.chunks_exact(4) {
            out.push(BabyBear::new_checked(u32::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
            ])));
        }
        Ok(out)
    }

    /// Delete a spilled column file and release SSD budget accounting.
    pub fn delete_column(&self, handle: &DiskHandle) {
        let _ = std::fs::remove_file(&handle.path);
        self.budget.record_ssd_release(handle.byte_len);
    }
}
