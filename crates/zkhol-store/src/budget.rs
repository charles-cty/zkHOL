use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Current RAM/VRAM utilization tier reported by the adaptive memory governor.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryPressure {
    /// Below soft watermark: keep hot SoA tables in RAM.
    Normal,
    /// Between soft watermark (75%) and hard limit: spill cold tables/segments to SSD.
    SoftSpill,
    /// At or above hard limit: aggressive streaming & tile eviction required.
    HardSpill,
}

/// Adaptive memory/VRAM controller governing Tier-0 (VRAM), Tier-1 (CPU RAM), and Tier-2 (SSD Streaming).
#[derive(Debug)]
pub struct MemoryBudget {
    max_ram_bytes: u64,
    soft_ram_bytes: u64,
    max_vram_bytes: u64,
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
}

impl MemoryBudget {
    /// Create a new memory budget. `max_vram_bytes` should be 0 when no eligible GPU is used.
    pub fn new(max_ram_bytes: u64, max_vram_bytes: u64) -> Arc<Self> {
        let clamped = max_ram_bytes.max(4 * 1024 * 1024); // minimum 4 MiB working floor
        let soft = (clamped * 3) / 4;
        Arc::new(Self {
            max_ram_bytes: clamped,
            soft_ram_bytes: soft,
            max_vram_bytes,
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
        self.max_vram_bytes
    }

    pub fn live_ram_bytes(&self) -> u64 {
        self.live_ram_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_ram_bytes(&self) -> u64 {
        self.peak_ram_bytes.load(Ordering::Relaxed)
    }

    pub fn pressure(&self) -> MemoryPressure {
        let live = self.live_ram_bytes();
        if live >= self.max_ram_bytes {
            MemoryPressure::HardSpill
        } else if live >= self.soft_ram_bytes {
            MemoryPressure::SoftSpill
        } else {
            MemoryPressure::Normal
        }
    }

    pub fn record_ram_alloc(&self, bytes: u64) {
        let new_live = self.live_ram_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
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

    /// Compute the maximum power-of-two segment row count that fits safely inside the active
    /// RAM budget considering `num_cols` base columns, `blowup` LDE factor, and ~3x working headroom
    /// (trace + LDE + Merkle + quotient + LogUp aux).
    pub fn recommended_segment_rows(&self, num_cols: usize, blowup: usize) -> usize {
        let cols = num_cols.max(1) as u64;
        let blow = blowup.max(2) as u64;
        // Per row cost in bytes: 4 bytes * cols * (1 trace + blow LDE + 2 working)
        let bytes_per_row = 4 * cols * (blow + 3);
        // Reserve half of max_ram for active prover segment, leaving headroom for DAG & OS
        let usable = (self.max_ram_bytes / 2).max(1024 * 1024);
        let raw_rows = (usable / bytes_per_row).clamp(64, 1 << 20);
        // Floor to power of two
        let pow2 = (1usize << (63 - raw_rows.leading_zeros())).clamp(64, 1 << 20);
        pow2
    }

    pub fn stats(&self) -> MemoryStats {
        MemoryStats {
            max_ram_bytes: self.max_ram_bytes,
            live_ram_bytes: self.live_ram_bytes(),
            peak_ram_bytes: self.peak_ram_bytes(),
            max_vram_bytes: self.max_vram_bytes,
            live_vram_bytes: self.live_vram_bytes.load(Ordering::Relaxed),
            spilled_ssd_bytes: self.spilled_ssd_bytes.load(Ordering::Relaxed),
            total_ssd_writes: self.total_ssd_writes.load(Ordering::Relaxed),
            total_ssd_reads: self.total_ssd_reads.load(Ordering::Relaxed),
            pressure: self.pressure(),
        }
    }
}
