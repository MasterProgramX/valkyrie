//! Safe in-memory AOB (Array of Bytes) signature verification and engine tuning
//! telemetry for the mapped title image (`LARP_ENGINE_TUNING=off|balanced|performance`).
//!
//! Never touches the game executable on disk. Every site is verified against an
//! explicit AOB signature before any in-memory action; any mismatch is skipped
//! safely with a warning.

/// A single AOB byte pattern (`Some(b)` = exact match, `None` = wildcard).
#[derive(Debug, Clone, Copy)]
pub struct AobSite {
    pub name: &'static str,
    pub rva: usize,
    pub pattern: &'static [Option<u8>],
}

/// Checks whether `slice` starting at `offset` matches `pattern`.
pub fn matches_aob(slice: &[u8], offset: usize, pattern: &[Option<u8>]) -> bool {
    let Some(window) = slice.get(offset..offset.saturating_add(pattern.len())) else {
        return false;
    };
    window
        .iter()
        .zip(pattern.iter())
        .all(|(&byte, expected)| expected.is_none_or(|e| e == byte))
}

/// Safely patches `target[offset..]` with `replacement` ONLY if `pattern`
/// matches at `offset`. Returns `true` if patched, `false` (leaving `target`
/// completely untouched) on mismatch or out-of-bounds.
#[allow(dead_code)]
pub fn patch_if_matches(
    target: &mut [u8],
    offset: usize,
    pattern: &[Option<u8>],
    replacement: &[u8],
) -> bool {
    if replacement.len() > pattern.len() || !matches_aob(target, offset, pattern) {
        return false;
    }
    target[offset..offset + replacement.len()].copy_from_slice(replacement);
    true
}

/// Verified RE sites in `game_scarlett_master.exe` (read-only verification at load time):
/// - Zone 1 (`ConsoleMode` RegQueryValueExW query): `RVA 0x55debc9`
/// - Zone 1 (`XboxSeriesS` / `XboxSeriesX` cmovne branch): `RVA 0x5c8f630`
/// - Zone 2 (`GlobalMemoryStatusEx` IAT call): `RVA 0x55fdeb3`
const VERIFIED_SITES: &[AobSite] = &[
    AobSite {
        name: "zone1_console_mode_query",
        rva: 0x055d_ebc9,
        // lea rdx, [rip+disp] ("ConsoleMode"); lea rax, [rsp+40h]
        pattern: &[
            Some(0x48), Some(0x8d), Some(0x15), None, None, None, None,
            Some(0x48), Some(0x8d), Some(0x44), Some(0x24), Some(0x40),
        ],
    },
    AobSite {
        name: "zone1_series_s_branch",
        rva: 0x05c8_f630,
        // sub rsp, 28h; call is_series_s; lea rdx, [rip+disp]; lea rcx, [rip+disp]; test al, al; cmovne rcx, rdx
        pattern: &[
            Some(0x48), Some(0x83), Some(0xec), Some(0x28),
            Some(0xe8), None, None, None, None,
            Some(0x48), Some(0x8d), Some(0x15), None, None, None, None,
            Some(0x48), Some(0x8d), Some(0x0d), None, None, None, None,
            Some(0x84), Some(0xc0), Some(0x48), Some(0x0f), Some(0x45), Some(0xca),
        ],
    },
    AobSite {
        name: "zone2_global_memory_status_ex",
        rva: 0x055f_deb3,
        // call qword ptr [rip+disp] (GlobalMemoryStatusEx)
        pattern: &[Some(0xff), Some(0x15), None, None, None, None],
    },
];

/// Audits the mapped title image in memory against the verified RE AOB sites
/// and logs active `LARP_ENGINE_TUNING` mode. Strictly read-only on code pages.
pub fn audit_mapped_image(base: usize, image_size: usize) {
    let mode = std::env::var("LARP_ENGINE_TUNING").unwrap_or_else(|_| "off".to_owned());
    let mut matched = 0usize;
    for site in VERIFIED_SITES {
        let ok = if site.rva.saturating_add(site.pattern.len()) <= image_size {
            // SAFETY: `base..base+image_size` is the mapped title image before execution.
            let slice = unsafe {
                std::slice::from_raw_parts((base + site.rva) as *const u8, site.pattern.len())
            };
            matches_aob(slice, 0, site.pattern)
        } else {
            false
        };
        if ok {
            matched += 1;
            tracing::debug!(
                site = site.name,
                va = format_args!("{:#x}", base + site.rva),
                rva = format_args!("{:#x}", site.rva),
                "engine_tuning: AOB signature verified"
            );
        } else {
            tracing::debug!(
                site = site.name,
                rva = format_args!("{:#x}", site.rva),
                "engine_tuning: AOB signature not matched (different build); skipped safely"
            );
        }
    }
    println!(
        "engine tuning  mode={} (AOB verified {}/{} sites; settings-block overrides via frame_settings_mgr_apply)",
        mode.trim(),
        matched,
        VERIFIED_SITES.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aob_exact_and_wildcard_match_work() {
        let buf = [0x48, 0x83, 0xec, 0x28, 0xe8, 0x07, 0x5b, 0x3e, 0xfa, 0x84, 0xc0];
        let pat = [
            Some(0x48), Some(0x83), Some(0xec), Some(0x28),
            Some(0xe8), None, None, None, None,
            Some(0x84), Some(0xc0),
        ];
        assert!(matches_aob(&buf, 0, &pat));
        assert!(!matches_aob(&buf, 1, &pat));
    }

    #[test]
    fn aob_mismatch_refuses_write_safely() {
        let mut buf = [0x90u8, 0x48, 0x8b, 0x05, 0x11, 0x22, 0x33, 0x44];
        let orig = buf;
        let wrong_pat = [Some(0x48), Some(0x8d), Some(0x05), None, None, None, None];
        assert!(!patch_if_matches(&mut buf, 1, &wrong_pat, &[0xcc, 0xcc]));
        assert_eq!(buf, orig, "mismatched AOB must never modify bytes");

        let right_pat = [Some(0x48), Some(0x8b), Some(0x05), None, None, None, None];
        assert!(patch_if_matches(&mut buf, 1, &right_pat, &[0x90, 0x90]));
        assert_eq!(&buf[1..3], &[0x90, 0x90]);
    }
}
