# Valkyrie / CNF Build (`larp`)

[![License: GPL v3+](https://img.shields.io/badge/License-GPLv3%2B-blue.svg)](LICENSE)
[![Platform: Windows x64](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6.svg)](#system-requirements)
[![Maintainer: MasterProgramX](https://img.shields.io/badge/Maintainer-MasterProgramX-181717.svg)](https://github.com/MasterProgramX)

**Valkyrie / CNF Build** is a performance-focused Windows D3D12 compatibility layer fork of [`larpcity/larp`](https://github.com/larpcity/larp), maintained by **[MasterProgramX](https://github.com/MasterProgramX)**. It removes the structural cost of running an Xbox Series title on a PC D3D12 GPU (translated-shader overhead, UMA-style memory copies, submission and synchronization cost) **without lowering image quality or scene content**. It also includes stability fixes ported from upstream `larpcity/larp`, Darner and ReVIctory, and a launcher with two console profiles: **Series S (8 GB VRAM, 16 GB RAM)** and **Series X (12–16+ GB VRAM, 32 GB RAM recommended)**.

> [!IMPORTANT]
> **Legal Notice & Clean-Room Policy:**
> - **This repository contains ZERO game assets, ZERO copyrighted binaries, ZERO game executables, and ZERO proprietary Microsoft or NVIDIA DLLs.**
> - You must supply your own legally obtained game files.
> - Official runtime DLLs (`D3D12Core.dll`, `nvngx_dlss.dll`, `nvngx_dlssg.dll`, and optional NVIDIA Streamline DLLs) are **never redistributed** here; use `.\scripts\setup-deps.ps1` to download the base dependencies directly from their official publishers (Microsoft NuGet & NVIDIA GitHub).

---

## Table of Contents
1. [Zero Visual Loss Contract](#zero-visual-loss-contract)
2. [What This Fork Adds](#what-this-fork-adds)
3. [System Requirements](#system-requirements)
4. [Quick Start (3 Steps)](#quick-start-3-steps)
5. [Profiles by Console and GPU](#profiles-by-console-and-gpu)
6. [Known Incompatibilities & Hardware Protections](#known-incompatibilities--hardware-protections)
7. [Launcher Flags & Environment Variables Reference](#launcher-flags--environment-variables-reference)
8. [Optimizations and Their Rollback Switches](#optimizations-and-their-rollback-switches)
9. [Diagnostics and Profiling](#diagnostics-and-profiling)
10. [Verified Official Runtime Dependencies (Reference SHA-256)](#verified-official-runtime-dependencies-reference-sha-256)
11. [Building, PGO and Tests](#building-pgo-and-tests)
12. [Credits, Upstream Forks & License](#credits-upstream-forks--license)

---

## Zero Visual Loss Contract

Every optimization added in this fork follows four rules:

- **No fast math, no FP16 promotion, no fewer samples, no shorter draw distance, no thinner crowds or traffic, and no deferred `discard`** in anything the layer does by default. Upscaling and frame generation are choices you make in the launcher; they are never forced.
- **Shader work is exact.** Translator passes are bit-exact in FP32, and every hand-written replacement is compiled with DXC `-O3 -Gis` (IEEE-strict, no 16-bit types).
- **Every optimization can be switched off.** Setting its environment variable to `0` restores the previous behavior on the next launch, without recompiling (§8).
- **Every change ships with unit tests** that run before deployment (§11).

The zero-loss defaults are `-Profile ultra` or `-Profile native`, with `-RtQuality full` and `-EngineTuning off`. The `balanced` and `performance` presets, `-RtQuality balanced|fast`, `-EngineTuning`, and any manual texture, LOD or streaming override are opt-in and can change the image; §5 and §8 say which ones do. Upscaling and frame generation are never forced by the layer: the `.bat` defaults to DLSS Quality and FG 2x, and both can be changed or disabled.

---

## What This Fork Adds

### 1. Reverse-engineering vertical slices (`docs/re_native/`)

| Slice | Area | What it does | Switches |
|---|---|---|---|
| **#1** | DXR + DXIL | Adds `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` to triangle-only ray queries; removes redundant `v_mul_legacy_f32` zero-guards where a finite non-zero constant makes the removal bit-exact | `LARP_RE_SLICE1`, `LARP_RT_SKIP_PROCEDURAL`, `LARP_SHADER_LEGACY_MUL_EXACT` (on) |
| **#2** | VRAM | Couples the title's streaming budget to the DXGI budget with hysteresis; promotes write-once buffers out of write-watch tracking | `LARP_RE_SLICE2`, `LARP_DXGI_STREAM_FEEDBACK`, `LARP_GBUF_WRITEONCE` (on) |
| **#3, #5, #7** | Shaders | FP32 IEEE-strict replacement layer in `shaders/replace-clean/` (see 2 below) | `LARP_RE_SLICE3`, `LARP_SHADER_REPLACE_CLEAN` (on) |
| **#4** | Submissions | Joins consecutive command lists of the same queue into one `ExecuteCommandLists`; flushes on every fence signal or wait, present, queue change, readback and sync barrier | `LARP_RE_SLICE4`, `LARP_SUBMIT_COALESCE` (on) |
| **#6** | DXIL | Collapses `v_med3_f32`/saturate chains into `Saturate` or min/max only where IEEE semantics are preserved (`NaN`, `±Inf`, `-0.0`) | `LARP_RE_SLICE6`, `LARP_SHADER_MED3_EXACT` (on) |
| **#8** | Uploads | Joins consecutive `fed graphics heap` copies separated by up to `LARP_HEAPFEED_GAP_BYTES` (64 B by default; `0` disables gap bridging) | `LARP_HEAPFEED_COALESCE`, `LARP_HEAPFEED_GAP_BYTES` (on) |
| **#9** | VRAM | Opt-in 32-entry per-thread descriptor-address cache; off by default | `LARP_DESC_ADDR_CACHE=1` (off) |
| **#10** | DXIL | Exact Wave32 lane/ballot identities and saturate/bitmask absorption laws | `LARP_RE_SLICE10_DXIL` (on) |
| **#11** | CPU / copy queue | Readback coalescing (unblocks #4), content-hash deduplication of unchanged `fed graphics heap` uploads, three-tier thread priority for 6-core / 12-thread CPUs | `LARP_RE_ASYNC_READBACK`, `LARP_RE_HEAPFEED_DEDUP`, `LARP_RE_JOB_BALANCE` (on) |
| **#12 / #12.1** | VRAM | Stride-aligned slabs for small buffer copies, budgeted demotion of cold buffer copies, sparse tile backing for the alias pool, 3-frame staging ring trim, optional `GPU_UPLOAD` heap path; fixes a slab-reuse device hang (`0x887A0006`) | `LARP_UMA_STRIDE_SLABS`, `LARP_UMA_LRU_DEMOTE`, `LARP_UMA_SPARSE_ALIAS`, `LARP_UMA_FEED_RING_TRIM`, `LARP_UMA_GPU_UPLOAD` (on) |
| **Pilar 4** | Audio / streaming | Decoupled Opus decode thread (MMCSS `Pro Audio`, FTZ/DAZ), 64-bit XMA bit reader, DirectStorage worker cap and priority | `LARP_RE_AUDIO_OPT`, `LARP_RE_DSTORAGE_OPT` (on) |
| **Support** | Build / RAM | Fat LTO + PGO for `x86-64-v3`; working-set trim after pipeline compilation | `LARP_DXCACHE_TRIM` (on) |

Design notes, title RVAs and the safety analysis of each slice are in `docs/re_native/` (`MASTER_PLAN_RE.md`, `SHADER_PIPELINE_RE.md`, `RVAS_AND_ALLOCATORS.md`, `rage9_arch_re.md`).

> [!NOTE]
> **Validation status.** The reference PC is an RTX 4060 8 GB with a Ryzen 5 5500 and 16 GB RAM. The 7.7-minute open-world run quoted here used `-Profile balanced` (fast shaders + fast math), `-ConsoleProfile series_s`, 1920x1080, DLSS Quality and FG 2x: 19.3–20.6 fps natively (about 39 fps presented with FG), median frame time 49 ms, 99th percentile 59–73 ms. The zero-loss `ultra` command in §5 is slower and has not been benchmarked in that run. On this PC `GPUUploadHeapSupported` is `false`, so the `GPU_UPLOAD` path is inactive and its fallback applies. VRAM savings of slices #12 and #12.1 have not been re-measured after their final tuning. The Series X profile has not been run on this hardware. All 123 unit tests pass.

### 2. FP32-clean replacement shaders (`shaders/replace-clean/`)

Thirteen shaders (23 files including their `.interface`/`.views` companions) compiled with DXC `-O3 -Gis` (IEEE-strict, `enable_16bit = false`), with no `QuadReadLaneAt` and no deferred `discard`:

| Hash | Stage | Role |
|---|---|---|
| `456f02b52910aabc` | pixel | Depth-of-field bicubic gather |
| `b4cd8ffc694ed96e` | pixel | 156-tap single-channel blur |
| `3084ebdc38f9b9ec` | pixel | Alpha-tested depth pre-pass |
| `a1f23b1756077215` | pixel | Blue-noise dithered UI composite |
| `6539386abadf88c7`, `64ea0f3428db6a24` | pixel | G-buffer pair, decompiled from the translated DXIL |
| `f22a76fcb967ee59` | compute | Screen-space probe ray tracing (DXR) |
| `3592426e3e9142d8`, `b58eb3ca6ee46427`, `6d7fe7745ab9c6d8` | compute | Primary and irradiance-cache V-buffers, ray binning (DXR) |
| `6871d6e4b3ac9a10`, `926c46bab3b86bd6`, `a10179ab7eda0dc3` | compute | Water volumetrics |

- The clean folder is loaded from `dist\shader-replace-clean\` beside `shader-replace\` and is on by default. It overlays the base folder; when a fast preset enables `shader-replace-fast\`, that folder overlays both for the same hash.
- A unit test in `crates/larp-gpu/src/shader_replace.rs` audits every shader in the folder: zero 16-bit ops, zero `quadReadLaneAt`, an exact `.interface`/`.views` match, zero refused, and a working rollback.
- Texture sampling keeps `Sample()` and the sampler's mip bias; the two alpha-tested pairs that broke this rule in the past are the reason for the rule.
- **Excluded:** the foliage G-buffer pair `d9fcb8a4425fc59b` and `43fc2af1f70920f1`. Every replacement written for them made grass render as opaque green cards with z-fighting, so the translated shaders are used and a test keeps the pair out of the folder.

### 3. Upstream and launcher features

| Subsystem | Valkyrie / CNF Build | Upstream `larpcity/larp` & Community Ports |
|---|---|---|
| **Streamline DLSS-G + NVIDIA Reflex (`slfg.rs`, `reflex.rs`)** | Dynamic `LoadLibraryExW` + `WinVerifyTrust` loading of NVIDIA Streamline with zero static link dependency and automatic fallback to NGX (`dlssfg.rs`); `LARP_FG_BACKEND=auto\|streamline\|ngx`; `LARP_REFLEX=off\|on\|boost` + `LARP_REFLEX_SLEEP=0\|1`; swap chain clamped to `LARP_RESOLUTION` | `slfg.rs` / `slfg/abi.rs` (SDK `v2.14.16`), PR `#590`, `LARP_REFLEX_SLEEP` |
| **VRAM (`LARP_VRAM_OPT`, `pager.rs`, `mips.rs`)** | 3-tier buffer heap segregation; 32 MiB D3D12MA texture pools (`LARP_TEXHEAP_BLOCK_MB`) with `STRATEGY_MIN_MEMORY` under pressure; DXGI `shared_used` detection in `cardmem.rs`; `LARP_TEX_POOL_MB` streaming pool cap; auto VRAM-scaled `-VramTrimPct` | **#2378**, **#2537** |
| **Console SKU & engine tuning (`larp-hle`)** | `LARP_DEVICE_TYPE=series_x\|series_s`; `LARP_TITLE_MEM_MB`; `LARP_ENGINE_TUNING` applied through the AOB-verified `0x6F8` settings block (read-only on disk) | — |
| **Shader compiler (`larp-shader`)** | Extended DXIL pipeline with exact passes (`VgprOpt`, `legacy_mul_exact`, `med3_exact`, Wave32 identities, `discard`/`select` folding); opt-in `FastMath`, `ShaderFp16`, `NativeFp16` (off by default) | — |
| **Native SM 6.6 shaders (`shaders/`)** | 86 base replacements (`shaders/replace/`), 13 FP32-clean ones (`shaders/replace-clean/`) and 13 fast ones (`shaders/replace-fast/`, used only by the fast presets) | `1aa247ed3653b616.compute.hlsl` + `view_heap_layout.hlsli` |
| **GPU engine (`larp-gpu`)** | `LARP_RT_QUALITY`, `LARP_PSO_CONTENT_CACHE`, `LARP_PRECOMPILE_MODE=hot\|all\|lazy`, `LARP_SHADOW_POOL`, `LARP_HEAPFEED_COALESCE`, `LARP_BARRIER_OPT`, `LARP_ASYNC_COMPUTE`; command-list coalescing and heapfeed deduplication | **#1064** (`LARP_DESCRIPTOR_STRIPES`), **#1230**, **#1774**, **#1858**, **#2389** |
| **Build** | Fat LTO (`lto = "fat"`), PGO and `x86-64-v3` through `scripts/build_pgo.ps1`; diagnostics binary built separately | — |
| **NVIDIA driver & multi-GPU safety** | Pre-flight DLL checker, RTX 20/30 DLSS-G guard, RTX 30xx RT TDR protection, `check-gpu-tuning.ps1` audit | **#2988** + `nvprofile.rs` |

---

## System Requirements

- **OS:** Windows 10 (build `19041+`) or Windows 11 x64.
- **CPU:** 6 cores / 12 threads or more. The PGO release build targets `x86-64-v3` (AVX2 and FMA: Haswell, Ryzen and newer).
- **RAM:** 16 GB minimum; **32 GB recommended**, especially for the Series X profile.
- **GPU:** DirectX 12 Ultimate GPU with **Enhanced Barriers** and **Shader Model 6.6** (NVIDIA RTX 20/30/40/50, AMD RX 6000/7000/9000, Intel Arc). Reference and validation hardware: NVIDIA RTX 4060 8 GB.
  - **Series S profile:** 8 GB VRAM and 16 GB RAM. Output 1920x1080.
  - **Series X profile:** 12 GB VRAM minimum; 16 GB+ recommended for 4K output. Output 2560x1440 by default, 3840x2160 on 16 GB+.
- **Game:** your own legally obtained Xbox Series build, with `game_scarlett_master.exe` in its folder. Point `GAME_DIR` (or `LARP_GAME_DIR`) at that folder.
- **BIOS / Windows Settings (Strongly Recommended):**
  - Enable **Above 4G Decoding** and **Resizable BAR (ReBAR)** in BIOS.
  - Enable **Hardware-Accelerated GPU Scheduling (HAGS)** in Windows Settings → *System → Display → Graphics → Default graphics settings* (required for DLSS Frame Generation).
  - In **NVIDIA Control Panel → Manage 3D Settings**, set **Shader Cache Size** to **10 GB** or **Unlimited**.

---

## Quick Start (3 Steps)

### 1. Download Official Runtime DLLs
From the repository root in PowerShell:
```powershell
.\scripts\setup-deps.ps1
```
This downloads `D3D12Core.dll` (Microsoft NuGet), `nvngx_dlss.dll` (`NVIDIA/DLSS`), and `nvngx_dlssg.dll` (`NVIDIAGameWorks/Streamline`) into `dist\`. Existing files are never overwritten unless `-Force` is passed.

*(Optional — for NVIDIA Streamline DLSS-G + Reflex backend)*: Download the official x64 DLLs (`sl.interposer.dll`, `sl.common.dll`, `sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`) from [NVIDIAGameWorks/Streamline Releases](https://github.com/NVIDIAGameWorks/Streamline/releases) and place them in `dist\streamline\`. If omitted, `larp` automatically falls back to the built-in NGX backend (`dlssfg.rs`) with zero errors.

### 2. Run the One-Time GPU & NVIDIA Shader Heap Check
```powershell
.\scripts\check-gpu-tuning.ps1
```
To prevent `0x887A0005` (`DXGI_ERROR_DEVICE_REMOVED`) caused by NVIDIA's 512 MiB default shader heap, open PowerShell **as Administrator** once and run:
- **≤ 8 GB VRAM** (e.g., RTX 4060 / 3070):
  ```powershell
  .\dist\larp.exe nv-profile --mb 1024 --exe larp-diag.exe
  ```
- **≥ 12 GB VRAM** (e.g., RTX 3080 12 GB / 4070 / 4080 / 4090 / 5070 / 5080 / 5090):
  ```powershell
  .\dist\larp.exe nv-profile --mb 2048 --exe larp-diag.exe
  ```

### 3. Build, Deploy and Launch
The repository contains sources only. Build `larp.exe` and the shaders (§11) and place them in `dist\`:
```
dist\
  larp.exe               release build (PGO)
  larp-diag.exe          diagnostics build
  D3D12\D3D12Core.dll    from setup-deps.ps1
  ngx\nvngx_dlss.dll, nvngx_dlssg.dll
  streamline\sl.*.dll    optional
  shader-replace\        from target\shader-replace
  shader-replace-clean\  from target\shader-replace-clean
  shader-replace-fast\   from target\shader-replace-fast (fast presets only)
```
Then either edit the variables at the top of `LAUNCH-VALKYRIE.bat` and double-click it, or launch from PowerShell with the profile for your GPU (§5). Set `GAME_DIR` to the folder that holds `game_scarlett_master.exe`, or leave it empty for auto-detection in `..\Juego` / `..\Game`:
```powershell
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile ultra -ConsoleProfile series_s -Resolution 1920x1080 -UpscaleMode quality -RtQuality full -Fg 2x
```

---

## Profiles by Console and GPU

**Always pass `-ConsoleProfile` together with its matching `-Resolution`.** The script's own defaults are `series_x` + `1920x1080` when neither is passed, which is a mismatch; the `.bat` and every command below pair them explicitly.

| Console profile | Title memory | Output | Aimed at | Status |
|---|---|---|---|---|
| `series_s` | 7776 MiB | `1920x1080` | 8 GB GPUs, 16 GB RAM | Validated on the reference PC |
| `series_x` | 13824 MiB | `2560x1440` (12–16 GB) or `3840x2160` (16 GB+) | 12–16+ GB GPUs, 32 GB RAM recommended | Not validated on the reference PC |

The Series X budget reports 13.5 GB of title memory, more than a 12 GB card's VRAM, so Windows may spill the difference to shared memory. Start at 1440p on 12–16 GB and use 4K only on 16 GB+ cards.

### Series S — 8 GB VRAM (validated)
No shader-side cuts: `-Profile ultra` (no fast math, no FP16), every BVH refit; DLSS Quality and FG 2x are chosen explicitly:
```powershell
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile ultra -ConsoleProfile series_s -Resolution 1920x1080 -UpscaleMode quality -RtQuality full -Fg 2x
```

### Series X — 12–16+ GB VRAM
For high-end PCs. Same shader-side settings at 1440p (12–16 GB) or 4K (16 GB+):
```powershell
# 12–16 GB VRAM: 1440p output
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile ultra -ConsoleProfile series_x -Resolution 2560x1440 -UpscaleMode quality -RtQuality full -Fg 2x

# 16 GB+ VRAM / 4K display: 4K output
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile ultra -ConsoleProfile series_x -Resolution 3840x2160 -UpscaleMode quality -RtQuality full -Fg 2x
```
For the strictest image on a 16 GB+ card, use `-UpscaleMode dlaa -Fg off`; both are image-changing features and are never forced by the layer. The Series X profile has not been run on the reference PC.

### `LAUNCH-VALKYRIE.bat`
The `.bat` passes its variables to `play-larp.ps1` and defaults to the zero-loss shader settings: `CONSOLE=series_s`, `PROFILE=ultra`, `ENGINE_TUNING=off`, `UPSCALE=quality`, `FG=2x`, `RT_QUALITY=full`. Set `CONSOLE=series_x` for a 12–16+ GB PC; `RESOLUTION` then defaults to `2560x1440` (set `3840x2160` on 16 GB+). `UPSCALE` and `FG` override the preset's own values; set `UPSCALE=dlaa` and `FG=off` for the strictest image. `GAME_DIR` and `EXTRA_ARGS` hold the game path and any other switch. Ready-made variants are in `presets\` (below).

### Ready-made presets (`presets\`)
Six double-click launchers set the variables above and `call` `LAUNCH-VALKYRIE.bat`, so the DLL pre-flight and launch logic live in one file. All six use `-Profile ultra` or `native`, keep `ENGINE_TUNING=off`, and never enable the fast shaders, fast math or FP16:

| Preset | Console | Output | Upscaler / FG | BVH | Target GPU |
|---|---|---|---|---|---|
| `SeriesS-1080p-8GB-FG.bat` | `series_s` | 1920x1080 | Quality / 2x | `balanced` | 8 GB: RTX 4060 / 3070, RX 6600 / 7600, Arc A750 / A770; 16 GB RAM |
| `SeriesS-1080p-8GB-NoFG.bat` | `series_s` | 1920x1080 | Quality / off | `balanced` | Same 8 GB cards, or RTX 20/30 where FG is unavailable |
| `SeriesS-1080p-Native.bat` | `series_s` | 1920x1080 | none / off | `full` | Same 8 GB cards; no DLSS, strictest image and cadence |
| `SeriesX-1440p-FG.bat` | `series_x` | 2560x1440 | Quality / 2x | `full` | 12–16 GB: RTX 4070 / 4070 Super / 5070, RX 7800 XT / 9070; 32 GB RAM recommended |
| `SeriesX-1440p-NoFG.bat` | `series_x` | 2560x1440 | Quality / off | `full` | Same 12–16 GB cards, or RTX 20/30 where FG is unavailable |
| `SeriesX-4K-Ultra-FG.bat` | `series_x` | 3840x2160 | Quality / 2x | `full` | 16 GB+: RTX 4080 / 4090 / 5080 / 5090, RX 7900 XTX / 9070 XT; 32 GB RAM |

The two 8 GB presets add `-TitleMemMb 6144 -TexPoolMb 2400 -VramTrimPct 84` to keep the title and streaming budgets inside an 8 GB card. Their `RT_QUALITY=balanced` staggers only small dynamic BLAS refits (one frame late); the Native and Series X presets use every-refit `full`. Set `GAME_DIR` in `LAUNCH-VALKYRIE.bat`, export `LARP_GAME_DIR`, or let `play-larp.ps1` auto-detect `..\Juego` / `..\Game`.

### Ray-tracing BVH maintenance (`-RtQuality`)
| Value | Behavior |
|---|---|
| `full` | Every per-frame BLAS refit, as on the console. The default. |
| `balanced` | Small dynamic BLAS refits (≤ 256 KiB) every 2nd frame, 64 per frame at most. |
| `fast` | Small and medium dynamic refits (≤ 512 KiB) every 3rd frame, 32 per frame at most. |

`balanced` and `fast` update some acceleration structures one or two frames late, so they are not part of the zero-loss settings. The reference run in §2 used `balanced`; the zero-loss commands above use `full`.

### Optional presets that trade image quality
The `balanced` and `performance` presets enable `shader-replace-fast\` (13 tuned shaders), fast math and a reduced BVH cadence. `-EngineTuning performance_hq` or `performance` lowers title settings such as motion blur, global illumination, reflections and water quality. Use them only if you accept the image change:
```powershell
# 8 GB GPUs: maximum frame rate
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile performance -ConsoleProfile series_s -Resolution 1920x1080 -UpscaleMode balanced -Fg 2x -EngineTuning performance_hq -TitleMemMb 6144 -TexPoolMb 2600

# 12–16 GB GPUs
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile balanced -ConsoleProfile series_x -Resolution 2560x1440 -UpscaleMode quality -Fg 2x

# 16 GB+ GPUs / 4K
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile balanced -ConsoleProfile series_x -Resolution 3840x2160 -UpscaleMode quality -Fg 2x
```

### RTX 20 / 30 and AMD / Intel
- `play-larp.ps1` disables DLSS Frame Generation automatically on RTX 20/30 (it needs RTX 40/50) while keeping NVIDIA Reflex, and overrides `-RtQuality fast` with `full` on RTX 30 to avoid `0x887A0006` TDRs.
- DLSS, Streamline and Reflex are NVIDIA-only and are skipped on other vendors:
  ```powershell
  .\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile native -ConsoleProfile series_s -Resolution 1920x1080 -UpscaleMode native -Fg off -Reflex off
  ```

---

## Known Incompatibilities & Hardware Protections

| Issue / Hardware | Cause | How Valkyrie / CNF Build Handles It |
|---|---|---|
| **Grass rendered as opaque green cards, flickering with z-fighting** | Hand-written replacements for the foliage G-buffer pair (`d9fcb8a4425fc59b`, `43fc2af1f70920f1`) discarded different pixels than the depth pre-pass, and moved mip selection away from the sampler. | The pair is permanently excluded from `shaders/replace-clean/`; the translated shaders are used and a unit test keeps it out. |
| **Console-profile / output mismatch** | A `series_x` run at `1920x1080` stopped once at startup with `0x80000003` (title `+0x247af2d`) on the maintainer's build. The launcher does not enforce the pairing. | §5 and the `.bat` always pair a console profile with its own resolution. The `series_x` pairing has not been validated on the reference PC. |
| **RTX 20 / 30 Series + DLSS Frame Generation** | Hardware optical-flow acceleration for DLSS-G requires **RTX 40 (Ada)** or **RTX 50** plus HAGS. | `play-larp.ps1` disables `-Fg 2x` on RTX 20/30 while preserving **NVIDIA Reflex**. |
| **RTX 30 Series + `-RtQuality fast` (`0x887A0006` TDR)** | Aggressive BVH stagger on Ampere can trigger a GPU hang. | `play-larp.ps1` overrides `fast` with `full` on RTX 30xx unless `-RtQuality fast` is passed explicitly. |
| **NVIDIA `0x887A0005` Device Lost** | NVIDIA's default 512 MiB driver shader heap overflows under heavy D3D12.X workloads. | Built-in `larp.exe nv-profile --mb 1024\|2048` + automatic startup check in `play-larp.ps1`. |
| **Black / flickering objects on smooth props** | Promoting PBR pixel shaders to FP16 (`-ShaderFp16 -NativeFp16`) can underflow small roughness values to `NaN`. | `ShaderFp16` and `NativeFp16` are **OFF by default** in every profile. |
| **4K UI plane forcing 4× DLSS-G cost at 1080p** | The title presents a 4K UI overlay plane even when 3D rendering is 1080p. | `host.rs` + `dxgi.rs` cap the swap chain to `LARP_RESOLUTION`. |
| **Missing Streamline DLLs** | `dist\streamline\sl.*.dll` not installed. | Zero static link dependency; `slfg.rs` logs a warning and falls back to NGX. |
| **DualShock 4 / DualSense controllers** | Require optional `SDL3.dll` next to `larp.exe` (or `LARP_SDL_PATH`). | Falls back cleanly to XInput when `SDL3.dll` is not present. |
| **Diagnostic build (`-Diag` / `-GpuTop`)** | `larp-diag.exe` adds heavy per-draw CPU recording and GPU timestamp queries. | Use `larp.exe` (default) for real gameplay and FPS; reserve `-Diag` / `-GpuTop` for profiling. |

---

## Launcher Flags & Environment Variables Reference

| PowerShell Flag (`play-larp.ps1`) | Environment Variable | Values / Default | Purpose |
|---|---|---|---|
| `-Profile` | — | `native` (script default) \| `ultra` \| `balanced` \| `performance`; `.bat` default `ultra` | Shader preset. `ultra` and `native` make no visual cuts; `balanced` and `performance` trade image quality for frame rate. |
| `-ConsoleProfile` | `LARP_DEVICE_TYPE` | `series_x` (script default) \| `series_s` | Console the title is told it runs on. Always set it with `-Resolution` (§5). |
| `-Resolution` | `LARP_RESOLUTION` | `1280x720` \| `1664x936` \| `1920x1080` (default) \| `2560x1440` \| `3840x2160` | Output and swap chain resolution |
| `-UpscaleMode` | `LARP_UPSCALER` / `_SCALE` | `native` \| `dlaa` \| `quality` \| `balanced` \| `performance` \| `off`; profile default | DLSS upscaling mode. Overrides the preset. |
| `-RtQuality` | `LARP_RT_QUALITY` | `full` \| `balanced` \| `fast`; profile default (`full` in `ultra`/`native`) | BVH maintenance cadence (§5). `full` is zero-loss. |
| `-Fg` | `LARP_FRAME_GENERATION` | `off` \| `2x`; profile default (`off` in `ultra`/`native`, `2x` in `balanced`/`performance`) | DLSS Frame Generation. Requires DLSS/DLAA, RTX 40/50 and HAGS. Overrides the preset. |
| `-FgBackend` | `LARP_FG_BACKEND` | `auto` (default) \| `streamline` \| `ngx` | Streamline DLSS-G vs direct NGX backend |
| `-Reflex` | `LARP_REFLEX` | `on` (default) \| `boost` \| `off` | NVIDIA Reflex low latency |
| `-NoReflexSleep` | `LARP_REFLEX_SLEEP=0` | switch (sleep on by default) | Reflex markers without the pre-tick CPU sleep |
| `-TitleMemMb` | `LARP_TITLE_MEM_MB` | `0` (console default) or MB | Caps the title memory reported to the game |
| `-TexPoolMb` | `LARP_TEX_POOL_MB` | `0` (auto) or MB | Caps the engine streaming pool; a low cap can reduce texture detail |
| `-EngineTuning` | `LARP_ENGINE_TUNING` | `off` (default) \| `balanced` \| `performance_hq` \| `performance` | In-memory `0x6F8` settings overrides (trades image quality) |
| `-VramTrimPct` | `LARP_VRAM_TRIM_PCT` | `50`–`95` (auto by VRAM: 76 / 86 / 90) | Early kept-mip trim threshold; lowering it can trim texture detail |
| `-PrecompileMode` | `LARP_PRECOMPILE_MODE` | `hot` (default) \| `all` \| `lazy` | Startup PSO preload strategy |
| `-AsyncCompute` / `-NoAsyncCompute` | `LARP_ASYNC_COMPUTE=1` / `0` | on by default | Second host queue for the title's compute lists |
| `-DescriptorStripes` | `LARP_DESCRIPTOR_STRIPES` | `0` \| `1` (default) \| `2` | Striped descriptor heap locks (PR `#1064`) |
| `-ShaderFp16` / `-NativeFp16` | `LARP_SHADER_FP16` / `_NATIVE_FP16` | opt-in (default OFF) | Experimental FP16 promotion (may cause black objects) |
| `-NoShaderOptExt` | `LARP_SHADER_OPT_EXT=0` | switch | Disables the whole extended DXIL optimizer |
| `-GpuTop`, `-Diag` | `LARP_GPU_SHADER_TOP=1` | switch | Runs `dist\larp-diag.exe` instead of `larp.exe` (§9) |

Any flag overrides the preset it names: `-UpscaleMode`, `-Fg` and `-RtQuality` are applied after the profile table at the top of `scripts\play-larp.ps1`.

### Advanced flags
| Flag | Values / default | Purpose |
|---|---|---|
| `-TexDetail` | `''` (title default), `full`, `1 level down`, `2 levels down`, `0`, `1`, `2` | Texture-detail override; a quality trade |
| `-TexStageMb` | `0` (auto) or 16–1024 | Staging budget |
| `-TexHeapBlockMb` | `0` (auto; 32 MiB stable) or 16–64 | Texture heap block size |
| `-SubrenderThreads` | `0` (auto) or 1–8 | Subrender worker count |
| `-RtProfile` | `''`/default, `balanced`, `light`, `minimal` | Title ray-tracing settings profile; a quality trade |
| `-ShaderQuality` | `default` \| `fast` | `fast` enables the fast replacement shaders and fast math (quality trade) |
| `-CardBudget` / `-StreamBudget` | `0` (auto) or MB | VRAM and streaming budgets |
| `-CacheDir` / `-Exe` | path | Pipeline-cache folder / game executable |
| `-ShaderOptMask` | e.g. `0xbf` | Extended DXIL pass mask |
| `-NoVramOpt`, `-NoOptBarriers`/`-NoBarrierOpt`, `-NoAsyncCompute`, `-NoPsoPreload`, `-NoBlasCompact`, `-NoShadowPool`, `-NoHeapFeedCoalesce`, `-NoPsoContentCache`, `-NoSkipUntouchedLists`, `-NoWatchCache`, `-NoFastShaderMath`, `-NoShaderQuadOp`, `-NoLowLatency`, `-NoCopyQueueOpt` | switch | Roll back the named optimization for this launch |
| `-AutoSetupDeps`, `-AutoNvProfile`, `-SkipNvProfileCheck` | switch | Unattended dependency / NVIDIA shader-heap setup |

The launcher clears and rewrites its own `LARP_*` tuning variables at every start. Use these flags (or the variables the launcher does not own, in §8) rather than setting a cleared variable in the shell.

---

## Optimizations and Their Rollback Switches

Set a variable before launching to roll that optimization back; remove it afterwards. These variables are read directly by `larp.exe` and the launcher does not clear them, so a value set in the shell applies to the next launch. The one exception is `LARP_SHADER_OPT_EXT`, which the launcher owns and rewrites at every start: use `-NoShaderOptExt` for it.

```powershell
$env:LARP_RE_SLICE4 = '0'
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile ultra -ConsoleProfile series_s -Resolution 1920x1080 -UpscaleMode quality -Fg 2x
Remove-Item Env:LARP_RE_SLICE4
```

| Variable | On (default) | Off (`0`) |
|---|---|---|
| `LARP_RE_SLICE1` | Slice #1 as a whole | Slice #1 off |
| `LARP_RT_SKIP_PROCEDURAL`, `LARP_SHADER_LEGACY_MUL_EXACT` | The two Slice #1 parts separately | That part off |
| `LARP_RE_SLICE2`, `LARP_DXGI_STREAM_FEEDBACK`, `LARP_GBUF_WRITEONCE` | DXGI-driven streaming pressure and write-once promotion | Fixed streaming budget; all buffers write-watched |
| `LARP_RE_SLICE3`, `LARP_SHADER_REPLACE_CLEAN` | `shader-replace-clean\` is loaded | `shader-replace-clean\` is not loaded (the fast layer is unaffected) |
| `LARP_RE_SLICE4`, `LARP_SUBMIT_COALESCE` | Command lists are joined | One `ExecuteCommandLists` per submission |
| `LARP_RE_SLICE6`, `LARP_SHADER_MED3_EXACT` | Exact `med3`/saturate collapse | Original chains |
| `LARP_RE_SLICE10_DXIL` | Exact Wave32 and bitmask identities | Off |
| `LARP_RE_ASYNC_READBACK` | Continuous readbacks no longer force a flush | Every readback flushes the queue |
| `LARP_RE_HEAPFEED_DEDUP` | Unchanged heap uploads are skipped | Every announced range is uploaded |
| `LARP_RE_JOB_BALANCE` | Recording and frame threads above normal | Recording and frame threads at normal priority |
| `LARP_HEAPFEED_GAP_BYTES` | `64`: two uploads separated by up to 64 bytes are joined (values are clamped to `0..=4096`) | `0`: only touching ranges are joined |
| `LARP_RE_AUDIO_OPT` | Decoupled Opus thread and 64-bit XMA reader | Decoding on the calling thread |
| `LARP_RE_DSTORAGE_OPT` | 6 workers at most, below normal priority (`LARP_DSTORAGE_WORKERS=N` overrides) | One worker per logical processor, normal priority |
| `LARP_DXCACHE_TRIM` | Working-set trim after pipeline compilation | No trim |
| `LARP_UMA_STRIDE_SLABS` | Small VB/IB/CBV/SRV copies (≤ 32 KiB) share 512 KiB slabs | Each buffer copy gets its own dedicated resource |
| `LARP_UMA_LRU_DEMOTE` | Cold copies (idle for `LARP_UMA_LRU_FRAMES=600` frames) are released, at most `LARP_UMA_LRU_BUDGET_PER_FRAME=8` per frame | Cold copies are kept |
| `LARP_UMA_SPARSE_ALIAS` | Large transient alias-pool buffers leave the static alias heap (tiles unmapped after `LARP_UMA_SPARSE_IDLE_FRAMES=120` idle frames) | Static alias heap as before |
| `LARP_UMA_GPU_UPLOAD` | Fed heap written straight to VRAM when `GPUUploadHeapSupported` is `true` | Always staged through the copy queue |
| `LARP_UMA_FEED_RING_TRIM` | Staging ring trimmed to 3 frames in flight | Retired staging arenas are kept |
| `LARP_SHADER_OPT_EXT` | Extended DXIL optimizer, including the exact `discard`/`select` folding | Whole extended optimizer off (`-NoShaderOptExt`; the launcher owns this variable) |
| `LARP_BUFOBJ_SUBALLOC`, `LARP_DESC_ADDR_CACHE` | Off | Set `1` to try the earlier slab and address-cache experiments |

`LARP_RE_SLICE1`, `LARP_RE_SLICE6` and `LARP_RE_SLICE10_DXIL` are part of the shader cache key: after changing one, the first launch re-translates the affected shaders.

---

## Diagnostics and Profiling

- `dist\larp-diag.exe` is the diagnostics build of the same sources. `-Diag` or `-GpuTop` makes the launcher run it. It costs frame rate, so use it only to measure.
- **`-GpuTop`** prints `GPU Top 20 Shaders (LARP_GPU_SHADER_TOP, ...)` once a second: hash, stage, draws or dispatches per frame and `ms/frame` of the twenty most expensive shaders.
- The log is `log_larp.txt` in the folder that holds `scripts\` and `dist\`. Lines worth searching for: `GPU Top 20 Shaders`, `host queues per frame`, `submit coalescing`, `the fed graphics heap per frame`, `fed graphics heap dedup`, `the layer's memory on the host device`, `the card:` and `LARP_DXGI_STREAM_FEEDBACK`.
- **`LARP_SHADER_SAVE=<folder>`** saves every shader the game uses, as the title gave it (`.cdxil`) and as translated (`.dxil`). This is the first step to analyze or replace a shader.
- **`larp.exe translate <file.cdxil> [--pipelines]`** runs the translator offline on saved shaders and reports, with `--pipelines`, whether each replacement is used (`shader replaced`) or refused.

---

## Verified Official Runtime Dependencies (Reference SHA-256)

These files are **not included in Git** and are downloaded from official publishers:

| File (under `dist\`) | Version | Official Publisher | Reference SHA-256 |
|---|---|---|---|
| `D3D12\D3D12Core.dll` | `1.620.2.0.20261106.5` | NuGet [`Microsoft.Direct3D.D3D12`](https://www.nuget.org/packages/Microsoft.Direct3D.D3D12) | `70A6D47D335B4A15180544C01A35B84474522A369DC582D85FE057313A3AEAA0` |
| `ngx\nvngx_dlss.dll` | `310.9.16.0` | GitHub [`NVIDIA/DLSS`](https://github.com/NVIDIA/DLSS) | `D00B5B0AB29C3CA101B70C3A5ECB3A01B7EF33766A3383A28A18623083E6123E` |
| `ngx\nvngx_dlssg.dll` | `310.9.16.0` | GitHub [`NVIDIAGameWorks/Streamline`](https://github.com/NVIDIAGameWorks/Streamline) | `8D59D49B36410DD6B62FEF2503A5871D347415BD85D943FA0848563A95DD50C7` |
| `streamline\sl.*.dll` *(optional)* | `2.14.16.0` | GitHub [`NVIDIAGameWorks/Streamline`](https://github.com/NVIDIAGameWorks/Streamline/releases) | NVIDIA Authenticode Signed (`CN=NVIDIA Corporation`) |

---

## Building, PGO and Tests

Requires **Rust `1.98.1`** (pinned in `rust-toolchain.toml`), **MSVC Build Tools**, the **Windows 10/11 SDK** (`dxc.exe` / `dxil.dll` compile the replacement shaders) and an `x86-64-v3` CPU.

### Release build with PGO
```powershell
rustup component add llvm-tools-preview      # once; provides llvm-profdata

.\scripts\build_pgo.ps1 -Phase Generate     # builds an instrumented larp.exe into dist\
# play for one or two minutes, then close the game
.\scripts\build_pgo.ps1 -Phase Use           # merges the profiles and builds larp.exe into dist\
```
The script builds with `-C target-cpu=x86-64-v3` and `lto = "fat"`, keeps the profiles in `%TEMP%\larp-pgo` (`-PgoDir` to change), installs `dist\larp.exe` and copies `target\shader-replace-clean\` next to it. Profiles describe the workload they were taken from: regenerate them after big changes.

### Other builds
```powershell
# Plain release build without PGO
$env:RUSTFLAGS="-C target-cpu=x86-64-v3"; cargo build --release -p larp --bin larp

# Diagnostics build, kept in its own folder so it never replaces dist\larp.exe
$env:RUSTFLAGS="-C target-cpu=x86-64-v3"; cargo build --release -p larp --bin larp --features diagnostics --target-dir target-diag
```
Deploy `target-diag\release\larp.exe` as `dist\larp-diag.exe`, and copy `target\shader-replace\`, `target\shader-replace-clean\` and `target\shader-replace-fast\` into `dist\`.

### Tests (123 unit tests in five suites)
```powershell
cargo test -p larp-formats                        # 4
cargo test -p larp-shader                         # 28
cargo test -p larp-hle                            # 7
cargo test -p larp-gpu --features diagnostics    # 76
cargo test -p larp --bin larp                     # 8
```
`cargo test -p larp` also recompiles `shaders/replace-clean/` through `apps/larp/build.rs`.

---

## Credits, Upstream Forks & License

This project is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full legal details.

- **Maintainer (Valkyrie / CNF Build):** **[MasterProgramX](https://github.com/MasterProgramX)**
- **Original Upstream Project:** [`larpcity/larp`](https://github.com/larpcity/larp) and all its contributors.
- **Community Forks & Integrated PRs:**
  - **`larpcity/larp`:** Streamline `slfg.rs` / `slfg/abi.rs` (v2.14.16), PR `#590` (identity clip-to-clip ghosting fix), `#1064`, `#1230`, `#1774`, `#1858`, `#2378`, `#2389`, `#2537`, `#2988`, `1aa247ed3653b616.compute.hlsl`.
  - **Darner & ReVIctory:** Designs adapted for `nvprofile.rs` (NVAPI DRS shader heap management) and `descriptor/host/stripes.rs` (striped descriptor heap locking).
  - **GPUOpen `D3D12MemoryAllocator`:** MIT-licensed D3D12 texture heap allocator (`crates/larp-gpu/d3d12ma/`).
