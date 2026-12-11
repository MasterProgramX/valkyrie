//! Safe, bounded post-PSO working-set trimmer for NVIDIA DXCache / driver
//! compiler temporaries (`LARP_DXCACHE_TRIM`).
//!
//! During `frame_render_phases_create` (`0x1D87EF0`), compiling ~6,519 PSOs
//! maps large NVIDIA DXCache views and temporary DXIL compiler allocations into
//! the process working set. On 16 GB RAM PCs, leaving those cold pages pinned
//! in the working set increases OS paging pressure once the world starts.
//!
//! Calling `SetProcessWorkingSetSizeEx(GetCurrentProcess(), usize::MAX, usize::MAX, 0)`
//! performs a **soft trim**: Windows moves cold/unreferenced pages to the
//! standby list in RAM (zero disk deletion, zero touching of `E:\GTA VI\Cache`,
//! zero touching of DLLs, and any still-hot page is reclaimed via a fast soft
//! page fault without disk I/O).
//!
//! Controlled by `LARP_DXCACHE_TRIM=1` (default ON; disable with `=0`/`false`/`off`/`no`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// Minimum working-set size (1 GiB) before a soft trim is worth running.
const MIN_WORKING_SET_BYTES: usize = 1024 * 1024 * 1024;

/// Parses `LARP_DXCACHE_TRIM` (default ON; `0`/`false`/`off`/`no` disables).
pub fn parse_dxcache_trim(env: Option<&str>) -> bool {
    !matches!(
        env.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_dxcache_trim(std::env::var("LARP_DXCACHE_TRIM").ok().as_deref());
        tracing::info!(
            enabled = on,
            min_ws_mb = MIN_WORKING_SET_BYTES / (1024 * 1024),
            "LARP_DXCACHE_TRIM: post-PSO soft working-set trim"
        );
        on
    })
}

/// Pure decision helper: returns whether a soft working-set trim should run
/// given the switch state and current working set in bytes.
pub(crate) fn should_trim(trim_enabled: bool, working_set_bytes: usize) -> bool {
    trim_enabled && working_set_bytes >= MIN_WORKING_SET_BYTES
}

/// Computes reclaimed MiB safely (never underflows if working set grew).
pub(crate) fn reclaimed_mb(before_bytes: usize, after_bytes: usize) -> f64 {
    before_bytes.saturating_sub(after_bytes) as f64 / (1024.0 * 1024.0)
}

/// Performs a single bounded soft working-set trim after
/// `frame_render_phases_create` finishes compiling host PSOs.
pub fn trim_post_pso_compile() {
    static RAN: AtomicBool = AtomicBool::new(false);
    if !enabled() {
        return;
    }
    if RAN.swap(true, Ordering::AcqRel) {
        return;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::SetProcessWorkingSetSizeEx;
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::SystemInformation::{
            GlobalMemoryStatusEx, MEMORYSTATUSEX,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let proc = unsafe { GetCurrentProcess() };
        let read_ws = || -> Option<usize> {
            let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
            counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            let ok = unsafe {
                K32GetProcessMemoryInfo(proc, &mut counters, counters.cb)
            };
            (ok != 0).then_some(counters.WorkingSetSize)
        };

        let Some(before) = read_ws() else {
            return;
        };
        if !should_trim(true, before) {
            tracing::debug!(
                working_set_mb = format_args!("{:.1}", before as f64 / (1024.0 * 1024.0)),
                "LARP_DXCACHE_TRIM: working set below threshold, skipping soft trim"
            );
            return;
        }

        // Soft trim: (usize::MAX, usize::MAX, flags = 0) moves cold pages
        // (NVIDIA DXCache views / DXIL compiler temporaries) to standby RAM
        // without imposing hard limits or deleting any cache files.
        let ok = unsafe { SetProcessWorkingSetSizeEx(proc, usize::MAX, usize::MAX, 0) };
        if ok == 0 {
            tracing::debug!("LARP_DXCACHE_TRIM: SetProcessWorkingSetSizeEx returned 0 (skipped)");
            return;
        }

        let after = read_ws().unwrap_or(before);
        let mut mem: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        mem.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        let avail_mb = if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 {
            mem.ullAvailPhys as f64 / (1024.0 * 1024.0)
        } else {
            0.0
        };

        tracing::info!(
            before_mb = format_args!("{:.1}", before as f64 / (1024.0 * 1024.0)),
            after_mb = format_args!("{:.1}", after as f64 / (1024.0 * 1024.0)),
            reclaimed_mb = format_args!("{:.1}", reclaimed_mb(before, after)),
            avail_ram_mb = format_args!("{:.0}", avail_mb),
            "LARP_DXCACHE_TRIM: post-PSO soft working-set trim complete"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_switch_defaults_and_rollback() {
        assert!(parse_dxcache_trim(None));
        assert!(parse_dxcache_trim(Some("1")));
        assert!(parse_dxcache_trim(Some("true")));
        assert!(!parse_dxcache_trim(Some("0")));
        assert!(!parse_dxcache_trim(Some("false")));
        assert!(!parse_dxcache_trim(Some("off")));
        assert!(!parse_dxcache_trim(Some("no")));
    }

    #[test]
    fn trim_decision_respects_floor_and_disabled_flag() {
        assert!(!should_trim(false, 4 * 1024 * 1024 * 1024));
        assert!(!should_trim(true, 512 * 1024 * 1024));
        assert!(should_trim(true, MIN_WORKING_SET_BYTES));
        assert!(should_trim(true, 3 * 1024 * 1024 * 1024));
    }

    #[test]
    fn reclaimed_mb_calculation_handles_growth_safely() {
        let mb = 1024 * 1024;
        assert!((reclaimed_mb(2048 * mb, 1400 * mb) - 648.0).abs() < 1e-6);
        assert_eq!(reclaimed_mb(1000 * mb, 1200 * mb), 0.0);
    }
}
