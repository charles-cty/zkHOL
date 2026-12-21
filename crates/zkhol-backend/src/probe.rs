use serde::{Deserialize, Serialize};
use std::process::Command;

/// Minimum consumer NVIDIA GPU policy for Tier-0 CUDA acceleration.
/// Intentionally excludes low-end/legacy GPUs like GT 1030 (Pascal sm_61, 2 GiB VRAM).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuEligibilityPolicy {
    pub min_compute_cap_major: u32,
    pub min_compute_cap_minor: u32,
    pub min_vram_mib: u64,
    pub allow_gpu: bool,
}

impl Default for GpuEligibilityPolicy {
    fn default() -> Self {
        Self {
            min_compute_cap_major: 7,
            min_compute_cap_minor: 5,
            min_vram_mib: 6144, // >= 6 GiB VRAM (e.g., RTX 2060/3060/4060/5060+)
            allow_gpu: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub compute_cap_major: u32,
    pub compute_cap_minor: u32,
    pub vram_mib: u64,
    pub eligible: bool,
    pub rejection_reason: Option<String>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeTier {
    /// Tier-0: High-performance NVIDIA GPU + VRAM (CUDA kernels).
    Tier0GpuCuda,
    /// Tier-1: CPU + RAM with AVX2/SIMD & Rayon multi-threading.
    Tier1CpuSimd,
}

/// Complete detected hardware profile and selected 3-tier execution plan.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwarePlan {
    pub cpu_logical_cores: usize,
    pub has_avx2: bool,
    pub has_avx512: bool,
    pub total_ram_mib: u64,
    pub available_ram_mib: u64,
    pub detected_gpus: Vec<GpuDeviceInfo>,
    pub selected_compute_tier: ComputeTier,
    pub ssd_streaming_enabled: bool,
    pub recommended_ram_budget_mib: u64,
}

impl HardwarePlan {
    /// Probe local CPU, RAM, and NVIDIA GPU (non-intrusively via `nvidia-smi` without creating
    /// a CUDA context) and choose the optimal heterogeneous tier.
    pub fn detect(policy: &GpuEligibilityPolicy) -> Self {
        let cpu_logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let has_avx2 = zkhol_field::simd::has_avx2();
        let has_avx512 = detect_avx512();
        let (total_ram_mib, available_ram_mib) = detect_system_ram_mib();
        let detected_gpus = probe_nvidia_gpus(policy);

        // Even if a GPU were eligible, local binary runs CPU backend unless CUDA feature is linked
        // AND an eligible high-performance GPU exists.
        let has_eligible_gpu = policy.allow_gpu && detected_gpus.iter().any(|g| g.eligible);
        let selected_compute_tier = if has_eligible_gpu && cfg!(feature = "cuda") {
            ComputeTier::Tier0GpuCuda
        } else {
            ComputeTier::Tier1CpuSimd
        };

        // Adaptive default RAM budget: 25% of available RAM clamped to [64 MiB, 4096 MiB]
        let recommended_ram_budget_mib = (available_ram_mib / 4).clamp(64, 4096);

        Self {
            cpu_logical_cores,
            has_avx2,
            has_avx512,
            total_ram_mib,
            available_ram_mib,
            detected_gpus,
            selected_compute_tier,
            ssd_streaming_enabled: true,
            recommended_ram_budget_mib,
        }
    }

    pub fn summary(&self) -> String {
        let simd = if self.has_avx512 {
            "AVX-512 + AVX2"
        } else if self.has_avx2 {
            "AVX2 (8-wide BabyBear)"
        } else {
            "Scalar"
        };
        let gpu_desc = if self.detected_gpus.is_empty() {
            "None detected".to_string()
        } else {
            self.detected_gpus
                .iter()
                .map(|g| {
                    if g.eligible {
                        format!(
                            "{} (cc {}.{}, {} MiB VRAM) [ELIGIBLE]",
                            g.name, g.compute_cap_major, g.compute_cap_minor, g.vram_mib
                        )
                    } else {
                        format!(
                            "{} (cc {}.{}, {} MiB VRAM) [SKIPPED: {}]",
                            g.name,
                            g.compute_cap_major,
                            g.compute_cap_minor,
                            g.vram_mib,
                            g.rejection_reason.as_deref().unwrap_or("policy")
                        )
                    }
                })
                .collect::<Vec<_>>()
                .join("; ")
        };
        format!(
            "Compute Tier: {:?} | CPU: {} threads ({}) | RAM: {} / {} MiB (budget {} MiB) | SSD Streaming: {} | GPU: {}",
            self.selected_compute_tier,
            self.cpu_logical_cores,
            simd,
            self.available_ram_mib,
            self.total_ram_mib,
            self.recommended_ram_budget_mib,
            if self.ssd_streaming_enabled { "ON" } else { "OFF" },
            gpu_desc
        )
    }
}

fn detect_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn detect_system_ram_mib() -> (u64, u64) {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        let mut total_kib = 0u64;
        let mut avail_kib = 0u64;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kib = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kib = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            }
        }
        if total_kib > 0 {
            return (total_kib / 1024, (avail_kib.max(total_kib / 4)) / 1024);
        }
    }
    (4096, 2048)
}

/// Evaluate a GPU against the eligibility policy (pure function, easy to unit-test).
pub fn evaluate_gpu_eligibility(
    name: &str,
    cc_major: u32,
    cc_minor: u32,
    vram_mib: u64,
    policy: &GpuEligibilityPolicy,
) -> GpuDeviceInfo {
    let lower = name.to_ascii_lowercase();
    let denylisted = lower.contains("gt 1030")
        || lower.contains("gt 710")
        || lower.contains("gt 730")
        || lower.contains("mx1")
        || lower.contains("mx2")
        || lower.contains("mx3");

    let cc_ok = (cc_major > policy.min_compute_cap_major)
        || (cc_major == policy.min_compute_cap_major && cc_minor >= policy.min_compute_cap_minor);
    let vram_ok = vram_mib >= policy.min_vram_mib;

    let (eligible, reason) = if !policy.allow_gpu {
        (false, Some("GPU disabled by user policy".to_string()))
    } else if denylisted {
        (
            false,
            Some("low-bandwidth entry-level GPU denylisted (use CPU+SIMD)".to_string()),
        )
    } else if !cc_ok || !vram_ok {
        (
            false,
            Some(format!(
                "below threshold (need cc >= {}.{} & VRAM >= {} MiB)",
                policy.min_compute_cap_major, policy.min_compute_cap_minor, policy.min_vram_mib
            )),
        )
    } else {
        (true, None)
    };

    GpuDeviceInfo {
        name: name.to_string(),
        compute_cap_major: cc_major,
        compute_cap_minor: cc_minor,
        vram_mib,
        eligible,
        rejection_reason: reason,
    }
}

fn probe_nvidia_gpus(policy: &GpuEligibilityPolicy) -> Vec<GpuDeviceInfo> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,compute_cap,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output();

    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 3 {
            continue;
        }
        let name = parts[0];
        let (maj, min) = parts[1]
            .split_once('.')
            .map(|(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(0)))
            .unwrap_or((0, 0));
        let vram_mib: u64 = parts[2].parse().unwrap_or(0);
        gpus.push(evaluate_gpu_eligibility(name, maj, min, vram_mib, policy));
    }
    gpus
}
