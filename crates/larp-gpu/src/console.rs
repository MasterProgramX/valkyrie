//! Which console the title runs on. Titles pick settings (resolution,
//! memory budgets) by it, so the user chooses; Series X unless told.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const GIB: usize = 1 << 30;
const MIB: usize = 1 << 20;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Console {
    #[default]
    SeriesX,
    SeriesS,
}

impl Console {
    /// Title memory in bytes: (GPU-optimal, standard). Series X in the
    /// advanced configuration; Series S has one range, counted as standard
    /// (7,776 MiB, the published console-mode figure).
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX => (10 * GIB, 7 * GIB / 2),
            Console::SeriesS => (0, 7_776 * MIB),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
        }
    }

    /// Registry `ConsoleMode` value read by the title's device-type query.
    pub const fn console_mode(self) -> u32 {
        match self {
            Console::SeriesX => 0x64,
            Console::SeriesS => 0x60,
        }
    }

    /// Parses `LARP_DEVICE_TYPE` (`series_x` / `series-x` / `anaconda` or
    /// `series_s` / `series-s` / `lockhart`).
    pub fn parse_env_value(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "series_x" | "series-x" | "anaconda" | "xsx" => Some(Console::SeriesX),
            "series_s" | "series-s" | "lockhart" | "xss" => Some(Console::SeriesS),
            _ => None,
        }
    }
}

static SERIES_S: AtomicBool = AtomicBool::new(false);
/// Optional explicit total title memory budget in MiB (`LARP_TITLE_MEM_MB`);
/// `0` means use the active console's default (`title_memory()`).
static TITLE_MEM_MB: AtomicU64 = AtomicU64::new(0);

/// Set before the title starts.
pub fn set(console: Console) {
    SERIES_S.store(console == Console::SeriesS, Ordering::Relaxed);
}

/// Resolves `LARP_DEVICE_TYPE` if set (`series_x` | `series_s`).
pub fn from_env() -> Option<Console> {
    std::env::var("LARP_DEVICE_TYPE")
        .ok()
        .and_then(|v| Console::parse_env_value(&v))
}

pub fn current() -> Console {
    if SERIES_S.load(Ordering::Relaxed) {
        Console::SeriesS
    } else {
        Console::SeriesX
    }
}

/// Sets an explicit total title memory cap in MiB (`0` = console default).
pub fn set_title_mem_mb(mb: u64) {
    TITLE_MEM_MB.store(mb, Ordering::Relaxed);
}

/// Returns the active `LARP_TITLE_MEM_MB` override in MiB (`0` if unset).
pub fn title_mem_mb_override() -> u64 {
    TITLE_MEM_MB.load(Ordering::Relaxed)
}

/// Reads `LARP_TITLE_MEM_MB` (`0` or unset = console default; values >= 1024 apply).
pub fn init_title_mem_from_env() -> Option<u64> {
    let raw = std::env::var("LARP_TITLE_MEM_MB").ok()?;
    let mb = raw.trim().parse::<u64>().ok()?;
    if mb >= 1024 {
        set_title_mem_mb(mb);
        Some(mb)
    } else {
        set_title_mem_mb(0);
        None
    }
}

/// Effective `(gpu_optimal, standard)` title memory in bytes, applying
/// `LARP_TITLE_MEM_MB` when configured.
pub fn title_memory_effective() -> (usize, usize) {
    let c = current();
    let custom_mb = TITLE_MEM_MB.load(Ordering::Relaxed);
    if custom_mb < 1024 {
        return c.title_memory();
    }
    let total = (custom_mb as usize).saturating_mul(MIB);
    match c {
        Console::SeriesS => (0, total),
        Console::SeriesX => {
            // Preserve the ~74% GPU-optimal / ~26% standard split of Series X (10 GiB / 3.5 GiB),
            // aligned to 2 MiB pages.
            let gpu_opt = ((total * 20) / 27) & !((2 * MIB) - 1);
            let standard = total.saturating_sub(gpu_opt);
            (gpu_opt, standard)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_type_env_parsing_covers_series_x_and_series_s() {
        assert_eq!(Console::parse_env_value("series_x"), Some(Console::SeriesX));
        assert_eq!(Console::parse_env_value("Series-S"), Some(Console::SeriesS));
        assert_eq!(Console::parse_env_value("lockhart"), Some(Console::SeriesS));
        assert_eq!(Console::parse_env_value("anaconda"), Some(Console::SeriesX));
        assert_eq!(Console::parse_env_value("invalid"), None);
    }

    #[test]
    fn title_memory_override_scales_cleanly_for_both_consoles() {
        set(Console::SeriesS);
        set_title_mem_mb(0);
        assert_eq!(title_memory_effective(), (0, 7_776 * MIB));
        set_title_mem_mb(6144);
        assert_eq!(title_memory_effective(), (0, 6144 * MIB));

        set(Console::SeriesX);
        set_title_mem_mb(8192);
        let (gpu, std_mem) = title_memory_effective();
        assert_eq!(gpu + std_mem, 8192 * MIB);
        assert!(gpu > std_mem);
        set_title_mem_mb(0);
    }
}
