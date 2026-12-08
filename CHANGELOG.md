# Changelog

All notable changes to **Valkyrie / CNF Build** are documented in this file.

## [Final Core Upgrade & GitHub Release]

### Core Engine (`larp.exe` / `larp-gpu` / `larp-shader`)
- **PR #1064 (`LARP_DESCRIPTOR_STRIPES=0|1|2`):** Replaced global `RwLock<Vec<u64>>` in `HostHeap::made` with lock-free `Acquire`/`Release` fast-path reads + cache-line-aligned striped locks (`64` / `1024` / `16384` stripes), eliminating cross-thread recording stalls while remaining 100% compatible with `LARP_HEAPFEED_COALESCE`.
- **PR #1230 (`LARP_OPT_SKIP_UNTOUCHED_LISTS`):** Skips GPU submission of untouched title command lists that carry no deferred work, barriers, pending barriers, or occlusion queries.
- **PR #1774:** Fixed readback seqlock memory ordering (`Acquire`/`Release`) and stale-hash race in `copyback/readbacks.rs`.
- **PR #1858:** Added deterministic NVIDIA static sampler registration (`pipeline/samplers.rs`) and included static sampler slot places in the PSO blob cache key to prevent restart-induced blocky shadows/dark patches.
- **PR #2378:** Ordered sparse unmaps after copy queue writes in `host.rs`.
- **PR #2389:** Normalized invalid enhanced barrier scopes (`SYNC_ALL` / `SYNC_NONE`) in `barriers.rs`.
- **PR #2537:** Fixed `Counting::realloc` big-block tracking race in `copystat.rs` (with unit tests).
- **PR #2988 + `nvprofile.rs`:** Added native NVAPI `larp.exe nv-profile [--mb 1024|2048] [--remove] [--exe ...]` subcommand and startup shader heap logging (`512 MiB` default warning vs. configured driver profile) to prevent `0x887A0005` Device Lost crashes.
- **Hot-path & Release Build Optimizations:**
  - Added lock-free `RETIRED_QUEUED` fast-path and in-place `swap_remove` drain in `host.rs::bury()` (eliminates global mutex lock and double `Vec` allocation on idle submissions).
  - Enabled `opt-level = 3`, `codegen-units = 1`, `lto = "thin"` in `[profile.release]` without `target-cpu=native` (100% portable across x86-64 CPUs).
  - *Note on PR #1448:* Full lock-free `IdleRetireGateGuard` / `SUBMIT_WINDOW` depends on upstream's `RETIRED_RELEASE` + `larp-reaper` background reaper architecture (not present in CNF Build), so only the compatible lock-free `RETIRED_QUEUED` fast-path was ported cleanly.

### Shaders
- Added upstream `1aa247ed3653b616.compute.hlsl` (`water_shading:CS_TransmissionVolumetrics_GenerateTiles`) + `view_heap_layout.hlsli` (`86` base replacement shaders total).
- Permanently excluded foliage-flickering Pair B (`d9fcb8a4425fc59b.pixel.hlsl` & `43fc2af1f70920f1.pixel.hlsl`) from `shaders/replace-fast/` and `dist/shader-replace-fast/` (archived safely in `shaders/_wip_pair_b/`). `13` verified fast overrides remain active.

### Plug & Play Launcher & Multi-GPU Tooling
- Added `scripts/setup-deps.ps1` to download official `D3D12Core.dll` (NuGet Agility SDK), `nvngx_dlss.dll` (`NVIDIA/DLSS`), and `nvngx_dlssg.dll` (`NVIDIAGameWorks/Streamline`) without redistributing proprietary DLLs in Git (never overwrites existing local DLLs unless `-Force` is passed).
- Upgraded `scripts/play-larp.ps1` and `INICIAR-VALKYRIE.bat`:
  - Removed obsolete `-Profile stable`; kept clean `native`, `ultra`, `balanced`, `performance` profiles.
  - Added automatic pre-flight DLL check with one-click `setup-deps.ps1` invocation.
  - Added NVIDIA Shader Heap check (`larp.exe nv-profile`) with auto-recommendation (`1024 MiB` for ≤ 8 GB VRAM, `2048 MiB` for ≥ 12 GB VRAM).
  - Added VRAM-aware auto-scaling for `-VramTrimPct` (`82%` on 8 GB, `86%` on 10 GB, `90%` on 12 GB+) while respecting manual overrides.
  - Added Ampere (`RTX 30` series) protection that avoids aggressive `-RtQuality fast` (`0x887A0006` TDR) unless explicitly requested.
  - Removed all hardcoded personal paths (`E:\GTA VI\...`, `C:\Users\...`).
- Upgraded `scripts/check-gpu-tuning.ps1` to audit ReBAR (`BAR1`), NVIDIA Shader Heap, all 3 required DLLs, HAGS, Shader Cache guidance, Power Plan, Pagefile, free space, PSO cache, and PIX.
