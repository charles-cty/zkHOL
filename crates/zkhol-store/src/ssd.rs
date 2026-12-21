use crate::budget::MemoryBudget;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tempfile::TempDir;
use thiserror::Error;
use zkhol_field::BabyBear;

const BLOCK: usize = 4096;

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
}
