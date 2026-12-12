# Changelog

All notable changes to **Valkyrie / CNF Build** are documented in this file.

## [RE Vertical Slices #1–#12.1: Zero-Visual-Loss Pipeline, FP32-Clean Shader Layer, Fat LTO + PGO]

### Zero visual loss contract
- Every optimization in this release is either bit-exact in FP32 or independent of image content, and each one can be switched off by an environment variable without recompiling (README, "Optimizations and Their Rollback Switches"). No fast math, no FP16 promotion, no reduced sample counts, LOD, draw distance, crowd or traffic density.

### Build
- `[profile.release]` now uses `lto = "fat"`. Release binaries are built for `x86-64-v3` (`-C target-cpu=x86-64-v3`) with profile-guided optimization through the new `scripts/build_pgo.ps1` (`-Phase Generate`, a gameplay run, then `-Phase Use`).
- The diagnostics binary is built separately (`--features diagnostics --target-dir target-diag`) and deployed as `dist\larp-diag.exe`, so `-Diag` / `-GpuTop` never replace the PGO `larp.exe`.
- `LARP_DXCACHE_TRIM` (`apps/larp/src/dxcache_trim.rs`): one soft working-set trim (`SetProcessWorkingSetSizeEx`) after `frame_render_phases_create` has made every pipeline. On the reference PC it moved about 7.4 GB to the standby list.

### Shader translator (`crates/larp-shader`)
- **Slice #1:** `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` on triangle-only DXR ray queries (`emit/rayquery.rs`) and bit-exact removal of redundant `v_mul_legacy_f32` zero-guards (`simplify_exact_legacy_mul_const`). Switches: `LARP_RE_SLICE1`, `LARP_RT_SKIP_PROCEDURAL`, `LARP_SHADER_LEGACY_MUL_EXACT`.
- **Slice #6:** bit-exact collapse of `v_med3_f32`/saturate chains into `dx.op.unary.f32(Saturate)` or min/max, preserving `NaN`, `±Inf` and `-0.0` (`simplify_exact_med3_saturate`). Switches: `LARP_RE_SLICE6`, `LARP_SHADER_MED3_EXACT`.
- **Slice #10:** exact Wave32 lane/ballot identities and saturate/bitmask absorption laws (`simplify_slice10_dxil`). Switch: `LARP_RE_SLICE10_DXIL`.
- **`discard`/`select` folding:** `simplify_discard_dead_selects` now also folds `select(alive, live, dead)` that feeds `discard(xor(alive, true))`, and removes duplicate `discard` calls in one block. Covered by `LARP_SHADER_OPT_EXT=0`.
- `LARP_RE_SLICE1`, `LARP_RE_SLICE6` and `LARP_RE_SLICE10_DXIL` are registered in `larp_shader::SWITCHES`, so each one is part of the shader cache key.

### FP32-clean replacement shaders (`shaders/replace-clean/`)
- New layer of 13 shaders compiled by `apps/larp/build.rs` with DXC `-O3 -Gis` (IEEE-strict, no 16-bit types), with no `QuadReadLaneAt` and no deferred `discard`: pixel `456f02b52910aabc`, `b4cd8ffc694ed96e`, `3084ebdc38f9b9ec`, `a1f23b1756077215`, `6539386abadf88c7`, `64ea0f3428db6a24`; compute `f22a76fcb967ee59`, `3592426e3e9142d8`, `b58eb3ca6ee46427`, `6d7fe7745ab9c6d8`, `6871d6e4b3ac9a10`, `926c46bab3b86bd6`, `a10179ab7eda0dc3`.
- Loaded from `dist\shader-replace-clean\` by default (`LARP_RE_SLICE3`, `LARP_SHADER_REPLACE_CLEAN`), with precedence over `shader-replace-fast\` for the same hash.
- The foliage G-buffer pair (`d9fcb8a4425fc59b`, `43fc2af1f70920f1`) stays excluded: every replacement written for it discarded different pixels than the depth pre-pass (grass rendered as opaque green cards with z-fighting). The test in `shader_replace.rs` now audits every shader in the folder and asserts that the pair is absent.

### GPU layer (`crates/larp-gpu`)
- **Slice #4** (`coalesce.rs`; `LARP_RE_SLICE4`, `LARP_SUBMIT_COALESCE`): joins consecutive command lists of the same queue into one `ExecuteCommandLists`, with a mandatory flush on every fence signal or wait, present, queue change, readback, GPU query or write, and sync barrier.
- **Slice #8:** two `fed graphics heap` uploads separated by up to `LARP_HEAPFEED_GAP_BYTES` (default 64) are joined into one copy.
- **Slice #11:** continuous GPU→CPU readbacks no longer force a queue flush (`LARP_RE_ASYNC_READBACK`); unchanged `fed graphics heap` ranges up to 4 KiB are skipped by a 128-bit content hash and invalidated on frame-heap flips and overlapping writes (`LARP_RE_HEAPFEED_DEDUP`).
- **Slice #12 / #12.1:**
  - `LARP_UMA_STRIDE_SLABS`: small buffer copies share 512 KiB slabs.
  - `LARP_UMA_LRU_DEMOTE`: dedicated copies of 64 KiB or more that no list has bound for `LARP_UMA_LRU_FRAMES` (600) frames are released, at most `LARP_UMA_LRU_BUDGET_PER_FRAME` (8) or 2 MiB per frame, and made again on demand.
  - `LARP_UMA_SPARSE_ALIAS`: large transient alias-pool buffers are kept out of the static alias heap.
  - `LARP_UMA_GPU_UPLOAD`: the fed heap is written directly to VRAM when `D3D12_OPTIONS16::GPUUploadHeapSupported` is true.
  - `LARP_UMA_FEED_RING_TRIM`: the staging ring is trimmed to 3 frames in flight.
- `LARP_BUFOBJ_SUBALLOC` and `LARP_DESC_ADDR_CACHE` remain available as opt-in experiments (default off).
- Fixed a device hang (`0x887A0006`) in the slab allocator: a freed slot is not reused before a later submission has finished, an empty slab is released only when nothing references its resource, and every SRV slab slot is aligned to `lcm(256, 48)`.

### HLE (`crates/larp-hle`, `crates/larp-formats`)
- **Pilar 4 audio** (`LARP_RE_AUDIO_OPT`): Opus packets are decoded on a dedicated thread (MMCSS `Pro Audio`, above-normal priority, FTZ/DAZ) with a reusable PCM buffer and FIFO results; the XMA frame reader extracts 64 bits at a time and decodes VLC codes through a 9-bit prefix table.
- **Pilar 4 storage** (`LARP_RE_DSTORAGE_OPT`): at most 6 DirectStorage workers at below-normal priority; `LARP_DSTORAGE_WORKERS=N` overrides the count.
- **Slice #11** (`LARP_RE_JOB_BALANCE`): the title's recording threads (identified from its console-processor masks) and the layer's frame threads run at above-normal priority.

### Tests
- 123 unit tests in five suites: `larp-formats` (4), `larp-shader` (28), `larp-hle` (7), `larp-gpu` with `diagnostics` (76) and `larp` (8).

### Launcher and documentation
- `LAUNCH-VALKYRIE.bat`: new `CONSOLE` variable (`series_s` / `series_x`) with each console's own resolution, zero-loss defaults (`ultra`, `RtQuality full`), separate `UPSCALE`, `FG`, `RT_QUALITY` and `EXTRA_ARGS` variables, and a clear error when `dist\larp.exe` has not been built.
- `README.md` rewritten around the zero-visual-loss contract, the Series S and Series X profiles, the rollback switches, diagnostics and the PGO build.
- `scripts/build_pgo.ps1`: the profile folder and the destination now default to `%TEMP%\larp-pgo` and the repository's `dist\larp.exe` instead of absolute maintainer paths.
- New `docs/re_native/rage9_arch_re.md`.

## [Streamline DLSS-G + NVIDIA Reflex (`slfg.rs`) & Texture Stability Polish]

### NVIDIA Streamline + Reflex Integration (Dynamic Load & Clean NGX Fallback)
- **Dynamic Streamline Backend (`crates/larp-gpu/src/slfg.rs` + `slfg/abi.rs`):** Loads `sl.interposer.dll` + plugins (`sl.common.dll`, `sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`) dynamically at runtime (zero static link dependency) with Authenticode verification (`WinVerifyTrust`, bypassable via `LARP_STREAMLINE_VERIFY=0`).
- **Backend Selection (`LARP_FG_BACKEND=auto|streamline|ngx`, `-FgBackend`):** Defaults to `auto` (uses Streamline when DLLs are present and supported; otherwise falls back cleanly to NGX `dlssfg.rs` with clear console reporting `fg backend     streamline (...)` or `fg backend     ngx (fallback: ...)`).
- **NVIDIA Reflex + PCL Markers (`crates/larp-gpu/src/reflex.rs`):** Routes `slReflexSetOptions`, `slReflexSleep`, and `slPCLSetMarker` (`SimulationStart/End`, `SubmitStart/End`, `PresentStart/End`) through Streamline when available (with NVAPI fallback when Streamline is absent), supports `LARP_REFLEX=off|on|boost` even with `-Fg off` on RTX 20/30/40/50, and automatically enforces minimum `Reflex=on` while Streamline DLSS-G is active.
- **Ghosting Reduction (`crates/larp-gpu/src/dlssfg.rs`):** Feeds Streamline `sl::Constants` with identity clip-to-clip transforms (letting the title's motion vectors drive optical flow without edge ghosting) and `resizing()` cleanup on swap chain resize.
- **Launcher (`scripts/play-larp.ps1`):** Added `-FgBackend auto|streamline|ngx`, non-blocking Streamline DLL pre-flight check, and Turing/Ampere (RTX 20/30) protection that disables unsupported DLSS-G while keeping NVIDIA Reflex active.

### Texture Streaming Stability
- Raised `max_tex_upgrades_per_frame` from `5.0` to `12.0` in `LARP_ENGINE_TUNING=performance_hq` and `performance` (`crates/larp-hle/src/settings.rs`) for faster high-res mip convergence.
- Raised `LARP_TEX_POOL_MB` kept-mip trim ceiling from `65%` to `82%` in `crates/larp-gpu/src/mips.rs` to reduce redundant mip eviction while still preventing shared-RAM bloat.

## [Texture Streaming Pool Ceiling (`LARP_TEX_POOL_MB`) & High-IQ `0x6F8` Preset]

### Texture Streaming & Shared-RAM Elimination
- **`LARP_TEX_POOL_MB=<MB>` (`-TexPoolMb`):** Lowers the engine's internal streaming pool budget (`g_mem_stream_pool_budget` + all 10 `g_mem_stream_category_budgets` in `pager.rs`) AND enforces a 65% kept-mip ceiling in `mips::Store::trim()`, preventing `streamed textures` from expanding into freed RT/geometry VRAM and draining `shared` RAM spillover on 8 GB GPUs.
- Lowered auto `-VramTrimPct` on `<= 8 GB` GPUs from `82%` to `76%` in `play-larp.ps1` (keeping `86%` on 10 GB and `90%` on 12 GB+).

### Expanded `0x6F8` Engine Tuning (`performance_hq` + `performance`)
- Added **`LARP_ENGINE_TUNING=performance_hq`** (and upgraded `performance` / `balanced`): preserves nearby sharpness, primary sun shadows, core lighting, and hero/NPC/vehicle textures while cutting distant/invisible GPU work (`motion_blur=0`, `global_illumination_quality=1`, `reflection_quality=1`, `mirror_quality=0`, `local_shadow_quality=1`, `shadow_soft_shadows=1`, `directional_screen_space_shadow_quality=1`, `world_height_shadow_quality=1`, `water_reflection_res=512x256`, `water_*_quality=1`, `hair/fur/pom/deepsurface/particle/decal/alpha_transmission/sss=1`, `lens_flares_screen_res_div_exponent=2`).

## [HLE Console/Memory Overrides & Engine-Level Performance Tuning]

### HLE (`larp-hle` / `larp-gpu::console`)
- **`LARP_DEVICE_TYPE=series_x|series_s`:** Controls the reported console SKU (`ConsoleMode=0x64` vs `0x60` via `RegQueryValueExW`, confirmed at `RVA 0x55debc9` / `XboxSeriesS` branch `RVA 0x5c8f630`).
- **`LARP_TITLE_MEM_MB=<MB>`:** Caps total title memory reported to both `XMemGetWorkingSetStatistics`/`XMemTransferMemory` (`xmem.rs`) and `GlobalMemoryStatusEx` (newly intercepted in `kernel.rs`, confirmed at `RVA 0x55fdeb3`).

### Engine-Level Settings Tuning (`LARP_ENGINE_TUNING=off|balanced|performance`)
- Added `LARP_ENGINE_TUNING` (`off` default) applied safely through the verified `frame_settings_mgr_apply` `0x6F8`-byte settings block hook (`settings.rs`), tuning draw-call cull threshold (`small_cull_threshold`), `lod_scale`, `grass_lod`, `shadow_grass_shadows`, `tree_tessellation_enabled`, `volumetrics_quality`, `vrs_enabled`, `bvh_quality`, RT shadow tiers, `ssro_sample_count`, and `max_tex_upgrades_per_frame` with full before/after logging.
- Added `apps/larp/src/engine_tuning.rs` with strict AOB signature verification (`matches_aob` / `patch_if_matches` + unit tests) and load-time read-only audit of the mapped image.
- Exposed `-ConsoleProfile`, `-TitleMemMb`, and `-EngineTuning` in `scripts/play-larp.ps1`.

## [GPU Core Optimization Pass — VRAM, Wave Occupancy & Barriers]

### VRAM & Shared-RAM Spillover Reduction (`LARP_VRAM_OPT`)
- **3-tier buffer heap segregation (`heaps.rs`):** Added `HeapClass::Medium` (`32 MiB` for `512 KiB < len <= 4 MiB`) and tightened `HeapClass::Large` card heaps from `128 MiB` to `64 MiB` under `LARP_VRAM_OPT=1`, cutting trapped `heaps' free space` slack in half while preserving `#2537` and `#2378` fence safety.
- **Tighter D3D12MA texture pools (`d3d12ma/shim.cpp` & `texheap.rs`):** Reduced default texture pool block size from `64 MiB` to `32 MiB` under `LARP_VRAM_OPT=1` (configurable via `LARP_TEXHEAP_BLOCK_MB` / `-TexHeapBlockMb`), capped the 4 KiB small-texture pool at `16 MiB` blocks, and enabled `D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY` when over VRAM target to pack textures tightly into existing holes.
- **Shared-RAM spillover detection & constrained reserve (`cardmem.rs`):** Tracked DXGI `shared_used` in `Figures` so `is_under_vram_pressure()` triggers early heap trimming and placeable-buffer steering when `shared_used >= 512 MiB` with local VRAM `>= 75%`; lowered constrained (`<= 8.5 GiB`) texture heap `reserve()` minimum from `256 MiB` to `128 MiB`.

### Wave Occupancy & Register Pressure (`opt_ext.rs`)
- **Zero-cost `FpExt(half)` inputs in `promote_native_fp16`:** External `f32` inputs originating from `FpExt(half -> f32)` no longer penalize component profitability and reuse their native `half` source directly (eliminating redundant `FpTrunc(FpExt(h))`), while keeping depth, world matrices, bilateral/halo filters, shadows, LDS, and `rayQuery` strictly FP32.
- **Expanded `vgpr_opt_pass`:** Added bit-exact IEEE-754 `FpTrunc(FpExt(x)) -> x` folding, 2's-complement integer `Add`/`Sub` constant reassociation, and 1-cycle integer `Add`/`Sub` rematerialization across long live ranges (`>= 24` ops) to cut VGPR pressure on Ada/Ampere SMs.

### GPU Bubble Reduction (`barriers.rs`) & Async Compute Audit (`queues.rs`)
- **Tighter `dedup_globals` (`LARP_BARRIER_OPT`):** Drops hazard-free read-after-read global barriers, checks bitmask sync-scope subsumption (`SYNC_ALL` / stage supersets), and merges compatible sync scopes sharing identical access flags while strictly preserving `#2389` sync-scope rules.
- **Async Compute (`LARP_ASYNC_COMPUTE=0|1`):** Verified dual-queue fence-synchronized compute dispatch in `queues.rs` (`-AsyncCompute` / `-NoAsyncCompute`); confirmed `COMPUTE_TYPE` must remain `D3D12_COMMAND_LIST_TYPE_DIRECT` because title compute lists perform graphics-only layout transitions (`RT`/`DSV`/`PS`), avoiding `0x887A0006` TDRs.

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
  - Removed all hardcoded local personal paths from scripts and documentation.
- Upgraded `scripts/check-gpu-tuning.ps1` to audit ReBAR (`BAR1`), NVIDIA Shader Heap, all 3 required DLLs, HAGS, Shader Cache guidance, Power Plan, Pagefile, free space, PSO cache, and PIX.
