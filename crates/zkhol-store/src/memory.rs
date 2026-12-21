//! OS memory signals. All sizes are bytes. An absent limit is unbounded.
use std::{fs, path::Path};

#[derive(Debug, Clone, Copy, Default)]
pub struct MemorySnapshot {
    pub total: u64,
    pub available: Option<u64>,
    pub rss: u64,
    pub peak_rss: u64,
    pub group_remaining: Option<u64>,
    pub address_remaining: Option<u64>,
}

fn field(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        line.strip_prefix(key)?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?
            .checked_mul(1024)
    })
}

fn number(path: &Path, name: &str) -> Option<u64> {
    fs::read_to_string(path.join(name))
        .ok()?
        .trim()
        .parse()
        .ok()
}

fn group_remaining(root: &Path, relative: &Path) -> Option<u64> {
    let mut remaining = None;
    let path = root.join(relative.strip_prefix("/").unwrap_or(relative));
    for dir in path.ancestors().take_while(|p| p.starts_with(root)) {
        let usage = number(dir, "memory.current").or_else(|| number(dir, "memory.usage_in_bytes"));
        if let Some(used) = usage {
            for file in ["memory.high", "memory.max", "memory.limit_in_bytes"] {
                if let Some(limit) = number(dir, file) {
                    remaining = Some(
                        remaining
                            .unwrap_or(u64::MAX)
                            .min(limit.saturating_sub(used)),
                    );
                }
            }
        }
    }
    remaining
}

impl MemorySnapshot {
    pub fn read() -> Self {
        let info = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
        let limits = fs::read_to_string("/proc/self/limits").unwrap_or_default();
        let address_remaining = limits.lines().find_map(|line| {
            let cap = line
                .strip_prefix("Max address space")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?;
            Some(cap.saturating_sub(field(&status, "VmSize:")?))
        });
        let groups = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        let group_remaining = groups
            .lines()
            .filter_map(|line| {
                let mut fields = line.splitn(3, ':');
                fields.next()?;
                let controllers = fields.next()?;
                let relative = Path::new(fields.next()?);
                let root = if controllers.is_empty() {
                    Path::new("/sys/fs/cgroup")
                } else if controllers.split(',').any(|x| x == "memory") {
                    Path::new("/sys/fs/cgroup/memory")
                } else {
                    return None;
                };
                group_remaining(root, relative)
            })
            .min();
        Self {
            total: field(&info, "MemTotal:").unwrap_or_default(),
            available: field(&info, "MemAvailable:").or_else(|| field(&info, "MemFree:")),
            rss: field(&status, "VmRSS:").unwrap_or_default(),
            peak_rss: field(&status, "VmHWM:").unwrap_or_default(),
            group_remaining,
            address_remaining,
        }
    }

    pub fn headroom(&self) -> u64 {
        [self.available, self.group_remaining, self.address_remaining]
            .into_iter()
            .flatten()
            .min()
            .unwrap_or(256 << 20)
    }

    pub fn safe_headroom(&self) -> u64 {
        let free = self.headroom();
        free.saturating_sub((free / 8).clamp(2 << 20, 512 << 20))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_limits_and_pressure() {
        let tmp = tempfile::tempdir().unwrap();
        let parent = tmp.path();
        let leaf = parent.join("leaf");
        fs::create_dir(&leaf).unwrap();
        for (dir, used, high, max) in [(parent, "90", "max", "100"), (&leaf, "10", "50", "max")] {
            for (name, value) in [
                ("memory.current", used),
                ("memory.high", high),
                ("memory.max", max),
            ] {
                fs::write(dir.join(name), value).unwrap();
            }
        }
        assert_eq!(group_remaining(parent, Path::new("/leaf")), Some(10));
        fs::write(leaf.join("memory.high"), "5").unwrap();
        assert_eq!(group_remaining(parent, Path::new("leaf")), Some(0));
        let sample = MemorySnapshot {
            available: Some(0),
            total: 64 << 30,
            ..Default::default()
        };
        assert_eq!(sample.safe_headroom(), 0);
    }
}
