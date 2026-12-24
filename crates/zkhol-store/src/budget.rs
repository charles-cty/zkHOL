use crate::MemorySnapshot;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryPressure {
    Normal,
    LimitCache,
    SoftSpill,
    HardSpill,
    Critical,
}

#[derive(thiserror::Error, Debug)]
#[error("insufficient memory for {phase}: need {required} bytes, available {available} bytes")]
pub struct BudgetError {
    pub phase: String,
    pub required: u64,
    pub available: u64,
}

/// A phase owns the reservation until its last buffer is released.
#[derive(Debug)]
pub struct Reservation {
    budget: Arc<MemoryBudget>,
    bytes: u64,
    resident: bool,
}
impl Reservation {
    /// Transfer part of a pending reservation to the resident table account.
    pub(crate) fn charge_table(&mut self, bytes: u64) {
        assert!(!self.resident && self.bytes >= bytes);
        let _lock = self.budget.gate.lock();
        self.bytes -= bytes;
        self.budget.reserved.fetch_sub(bytes, Ordering::AcqRel);
        self.budget.record_ram_alloc(bytes);
    }

    /// The bytes now exist and are visible in the next RSS sample.
    pub fn mark_resident(&mut self) {
        if !self.resident {
            let _lock = self.budget.gate.lock();
            self.budget.resident.fetch_add(self.bytes, Ordering::AcqRel);
            self.budget.reserved.fetch_sub(self.bytes, Ordering::AcqRel);
            self.resident = true;
            *self.budget.sample.lock() = None;
        }
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        let counter = if self.resident {
            &self.budget.resident
        } else {
            &self.budget.reserved
        };
        counter.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Adaptive memory/VRAM controller governing Tier-0 (VRAM), Tier-1 (CPU RAM), and Tier-2 (SSD Streaming).
#[derive(Debug)]
pub struct MemoryBudget {
    max_ram_bytes: u64,
    process_target: bool,
    reserved: AtomicU64,
    resident: AtomicU64,
    peak_committed: AtomicU64,
    gate: Mutex<()>,
    sample: Mutex<Option<(std::time::Instant, MemorySnapshot)>>,
    max_vram_bytes: std::sync::OnceLock<u64>,
    live_ram_bytes: AtomicU64,
    peak_ram_bytes: AtomicU64,
    live_vram_bytes: AtomicU64,
    spilled_ssd_bytes: AtomicU64,
    total_ssd_writes: AtomicU64,
    total_ssd_reads: AtomicU64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryStats {
    pub max_ram_bytes: u64,
    pub live_ram_bytes: u64,
    pub peak_ram_bytes: u64,
    pub max_vram_bytes: u64,
    pub live_vram_bytes: u64,
    pub spilled_ssd_bytes: u64,
    pub total_ssd_writes: u64,
    pub total_ssd_reads: u64,
    pub pressure: MemoryPressure,
    pub reserved_bytes: u64,
    pub peak_committed_bytes: u64,
    pub peak_rss_bytes: u64,
}

impl MemoryBudget {
    /// Create a new memory budget. `max_vram_bytes` should be 0 when no eligible GPU is used.
    pub fn new(max_ram_bytes: u64, max_vram_bytes: u64) -> Arc<Self> {
        Self::create(max_ram_bytes, max_vram_bytes, false)
    }

    pub fn process_target(max_ram_bytes: u64) -> Arc<Self> {
        Self::create(max_ram_bytes, 0, true)
    }

    pub fn process_target_with_vram(max_ram_bytes: u64, max_vram_bytes: u64) -> Arc<Self> {
        Self::create(max_ram_bytes, max_vram_bytes, true)
    }

    /// The runtime owns a single reusable device pool.
    pub fn set_live_vram(&self, bytes: u64) {
        assert!(bytes <= self.max_vram_bytes());
        self.live_vram_bytes.store(bytes, Ordering::Relaxed);
    }

    fn create(max_ram_bytes: u64, max_vram_bytes: u64, process_target: bool) -> Arc<Self> {
        Arc::new(Self {
            max_ram_bytes,
            process_target,
            reserved: AtomicU64::default(),
            resident: AtomicU64::default(),
            peak_committed: AtomicU64::default(),
            gate: Mutex::new(()),
            sample: Mutex::new(None),
            max_vram_bytes: if max_vram_bytes == 0 {
                Default::default()
            } else {
                max_vram_bytes.into()
            },
            live_ram_bytes: AtomicU64::new(0),
            peak_ram_bytes: AtomicU64::new(0),
            live_vram_bytes: AtomicU64::new(0),
            spilled_ssd_bytes: AtomicU64::new(0),
            total_ssd_writes: AtomicU64::new(0),
            total_ssd_reads: AtomicU64::new(0),
        })
    }

    /// Sensible default: 256 MiB RAM budget (adaptive), 0 VRAM.
    pub fn default_cpu() -> Arc<Self> {
        Self::new(256 * 1024 * 1024, 0)
    }

    pub fn max_ram_bytes(&self) -> u64 {
        self.max_ram_bytes
    }

    pub fn max_vram_bytes(&self) -> u64 {
        self.max_vram_bytes.get().copied().unwrap_or(0)
    }

    /// Attach the device limit once, after the driver reports free memory.
    /// Existing host reservations stay on the same account.
    pub fn attach_device(&self, limit: u64) {
        self.max_vram_bytes
            .set(limit)
            .expect("device already attached");
    }

    pub fn live_ram_bytes(&self) -> u64 {
        self.live_ram_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_ram_bytes(&self) -> u64 {
        self.peak_ram_bytes.load(Ordering::Relaxed)
    }

    fn remaining(&self, os: MemorySnapshot) -> u64 {
        let live = self
            .live_ram_bytes()
            .saturating_add(self.resident.load(Ordering::Acquire));
        let rss = if self.process_target { os.rss } else { 0 };
        // RSS includes resident tables. A reservation may still be entirely
        // pending, so charge it in full until the owning phase completes.
        self.max_ram_bytes
            .saturating_sub(live.max(rss))
            .min(os.safe_headroom())
            .saturating_sub(self.reserved.load(Ordering::Acquire))
    }

    pub fn available(&self) -> u64 {
        let mut sample = self.sample.lock();
        let (when, os) =
            sample.get_or_insert_with(|| (std::time::Instant::now(), MemorySnapshot::read()));
        if when.elapsed() >= std::time::Duration::from_millis(2) {
            *os = MemorySnapshot::read();
            *when = std::time::Instant::now();
        }
        self.remaining(*os)
    }

    pub fn try_reserve(
        self: &Arc<Self>,
        bytes: u64,
        phase: &str,
    ) -> Result<Reservation, BudgetError> {
        let _guard = self.gate.lock();
        let mut available = self.available();
        if bytes > available && self.process_target {
            // Freed Rayon buffers may still occupy pages in glibc arenas.
            // Reclaim only on failed admission, outside worker loops.
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            {
                unsafe extern "C" {
                    fn malloc_trim(pad: usize) -> std::ffi::c_int;
                }
                // SAFETY: glibc documents malloc_trim as MT-safe. No heap
                // pointers cross this boundary and the pad argument is zero.
                unsafe {
                    malloc_trim(0);
                }
            }
            *self.sample.lock() = None;
            available = self.available();
        }
        if bytes > available {
            return Err(BudgetError {
                phase: phase.to_owned(),
                required: bytes,
                available,
            });
        }
        let used = self.reserved.fetch_add(bytes, Ordering::AcqRel) + bytes;
        self.peak_committed.fetch_max(
            used.saturating_add(self.live_ram_bytes())
                .saturating_add(self.resident.load(Ordering::Acquire)),
            Ordering::Relaxed,
        );
        Ok(Reservation {
            budget: self.clone(),
            bytes,
            resident: false,
        })
    }

    pub fn pressure(&self) -> MemoryPressure {
        let free = self.available() as u128 * 100;
        let budget = self.max_ram_bytes as u128;
        if free <= budget * 5 {
            MemoryPressure::Critical
        } else if free <= budget * 15 {
            MemoryPressure::HardSpill
        } else if free <= budget * 25 {
            MemoryPressure::SoftSpill
        } else if free <= budget * 40 {
            MemoryPressure::LimitCache
        } else {
            MemoryPressure::Normal
        }
    }

    pub fn record_ram_alloc(&self, bytes: u64) {
        let new_live = self.live_ram_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak_committed.fetch_max(
            new_live
                .saturating_add(self.reserved.load(Ordering::Acquire))
                .saturating_add(self.resident.load(Ordering::Acquire)),
            Ordering::Relaxed,
        );
        let mut cur_peak = self.peak_ram_bytes.load(Ordering::Relaxed);
        while new_live > cur_peak {
            match self.peak_ram_bytes.compare_exchange_weak(
                cur_peak,
                new_live,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur_peak = actual,
            }
        }
    }

    pub fn record_ram_free(&self, bytes: u64) {
        self.live_ram_bytes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(bytes))
            })
            .ok();
    }

    pub fn record_ssd_spill(&self, bytes: u64) {
        self.spilled_ssd_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.total_ssd_writes.fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn record_ssd_read(&self, bytes: u64) {
        self.total_ssd_reads.fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn record_ssd_release(&self, bytes: u64) {
        self.spilled_ssd_bytes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(bytes))
            })
            .ok();
    }

    pub fn stats(&self) -> MemoryStats {
        MemoryStats {
            max_ram_bytes: self.max_ram_bytes,
            live_ram_bytes: self.live_ram_bytes(),
            peak_ram_bytes: self.peak_ram_bytes(),
            max_vram_bytes: self.max_vram_bytes(),
            live_vram_bytes: self.live_vram_bytes.load(Ordering::Relaxed),
            spilled_ssd_bytes: self.spilled_ssd_bytes.load(Ordering::Relaxed),
            total_ssd_writes: self.total_ssd_writes.load(Ordering::Relaxed),
            total_ssd_reads: self.total_ssd_reads.load(Ordering::Relaxed),
            pressure: self.pressure(),
            peak_rss_bytes: MemorySnapshot::read().peak_rss,
            reserved_bytes: self
                .reserved
                .load(Ordering::Acquire)
                .saturating_add(self.resident.load(Ordering::Acquire)),
            peak_committed_bytes: self.peak_committed.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reservations_share_the_cap_and_release_on_drop() {
        let budget = MemoryBudget::new(1000, 0);
        budget.record_ram_alloc(100);
        let held = budget.try_reserve(800, "first").unwrap();
        assert_eq!(budget.pressure(), MemoryPressure::HardSpill);
        std::thread::scope(|scope| {
            scope
                .spawn(|| assert_eq!(budget.try_reserve(101, "other").unwrap_err().available, 100));
        });
        drop(held);
        assert_eq!(budget.available(), 900);
        assert!(budget.try_reserve(u64::MAX, "overflow").is_err());
        assert!(MemoryBudget::new(0, 0).try_reserve(1, "zero").is_err());
    }
}
