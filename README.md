# Valkyrie / CNF Build (`larp`)

[![License: GPL v3+](https://img.shields.io/badge/License-GPLv3%2B-blue.svg)](LICENSE)
[![Platform: Windows x64](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6.svg)](#system-requirements)
[![Maintainer: MasterProgramX](https://img.shields.io/badge/Maintainer-MasterProgramX-181717.svg)](https://github.com/MasterProgramX)

**Valkyrie / CNF Build** is a performance-focused Windows D3D12 compatibility layer fork of [`larpcity/larp`](https://github.com/larpcity/larp), maintained by **[MasterProgramX](https://github.com/MasterProgramX)**. It combines custom GPU, shader, VRAM, and engine-level optimizations with stability fixes ported from upstream `larpcity/larp`, Darner, and ReVIctory, plus a multi-GPU plug-and-play launcher covering GPUs from **RTX 20/30 series (8 GB)** up to **RTX 40/50 series (12–32 GB)** and **AMD / Intel** cards.

> [!IMPORTANT]
> **Legal Notice & Clean-Room Policy:**
> - **This repository contains ZERO game assets, ZERO copyrighted binaries, ZERO game executables, and ZERO proprietary Microsoft or NVIDIA DLLs.**
> - You must supply your own legally obtained game files.
> - Official runtime DLLs (`D3D12Core.dll`, `nvngx_dlss.dll`, `nvngx_dlssg.dll`, and optional NVIDIA Streamline DLLs) are **never redistributed** here; use `.\scripts\setup-deps.ps1` to download the base dependencies directly from their official publishers (Microsoft NuGet & NVIDIA GitHub).

---

## Table of Contents
1. [What This Fork Adds (Feature & PR Matrix)](#what-this-fork-adds-feature--pr-matrix)
2. [System Requirements](#system-requirements)
3. [Quick Start (3 Steps)](#quick-start-3-steps)
4. [Recommended Profiles by GPU Tier (RTX 50 / 40 / 30 / 20 / AMD / Intel)](#recommended-profiles-by-gpu-tier)
5. [Known Incompatibilities & Hardware Protections](#known-incompatibilities--hardware-protections)
6. [Launcher Flags & Environment Variables Reference](#launcher-flags--environment-variables-reference)
7. [Verified Official Runtime Dependencies (Reference SHA-256)](#verified-official-runtime-dependencies-reference-sha-256)
8. [Building from Source & Running Tests](#building-from-source--running-tests)
9. [Credits, Upstream Forks & License](#credits-upstream-forks--license)

---

## What This Fork Adds (Feature & PR Matrix)

| Subsystem | Valkyrie / CNF Build Custom Improvements | Upstream `larpcity/larp` & Community Ports |
|---|---|---|
| **Streamline DLSS-G + NVIDIA Reflex (`slfg.rs`, `reflex.rs`)** | Dynamic `LoadLibraryExW` + `WinVerifyTrust` loading of NVIDIA Streamline (`sl.interposer.dll` + plugins) with **zero static link dependency** and automatic fallback to NGX (`dlssfg.rs`); `LARP_FG_BACKEND=auto\|streamline\|ngx`; `LARP_REFLEX=off\|on\|boost` + `LARP_REFLEX_SLEEP=0\|1`; true target-resolution swap chain clamp (prevents 4K UI planes from forcing 4× DLSS-G cost on 1080p/1440p runs); Streamline overlay FPS counter `XX (YY) fps` | Upstream `slfg.rs` / `slfg/abi.rs` (SDK `v2.14.16`), PR `#590` identity `clip-to-clip` `sl::Constants` fix (eliminates optical-flow edge ghosting), `LARP_REFLEX_SLEEP` |
| **VRAM & Shared-RAM Spillover (`LARP_VRAM_OPT`, `pager.rs`, `mips.rs`)** | 3-tier buffer heap segregation (`Small` / `Medium 32 MiB` / `Large 64 MiB` in `heaps.rs`); tighter 32 MiB D3D12MA texture pools + `STRATEGY_MIN_MEMORY` under pressure; DXGI `shared_used` spillover detection in `cardmem.rs`; `LARP_TEX_POOL_MB` engine streaming pool + 10-category budget cap with 82% kept-mip ceiling; auto VRAM-scaled `-VramTrimPct` (`76%` ≤ 8 GB, `86%` 10 GB, `90%` ≥ 12 GB) | **#2378** (order sparse unmaps after copy queue writes), **#2537** (`Counting::realloc` race fix) |
| **Console SKU, Title Memory & Engine Tuning (`larp-hle`, `engine_tuning.rs`)** | `LARP_DEVICE_TYPE=series_x\|series_s` (Xbox Series X `0x64` vs Series S `0x60` SKU override); `LARP_TITLE_MEM_MB` (`XMem` + `GlobalMemoryStatusEx` budget cap); `LARP_ENGINE_TUNING=off\|balanced\|performance_hq\|performance` applied safely via `frame_settings_mgr_apply` `0x6F8` settings block with load-time AOB verification (strictly read-only on disk — never modifies game files) | — |
| **Shader Compiler (`larp-shader::opt_ext`)** | Extended DXIL optimization pipeline: `VgprOpt` (exact `FpTrunc(FpExt)` folding, 2's-complement reassociation, long-range rematerialization), `FastMath`, `QuadOp`, `quad_translated()` for partial `QuadSampleMask` draws, opt-in `ShaderFp16` / `NativeFp16` (disabled by default to prevent FP16 NaN black-object flicker) | — |
| **Native SM 6.6 Shaders (`shaders/`)** | 86 base replacement shaders (`shaders/replace/`) + 13 verified fast overrides (`shaders/replace-fast/`); foliage-flickering Pair B (`d9fcb8a4425fc59b.pixel.hlsl` & `43fc2af1f70920f1.pixel.hlsl`) permanently excluded | `1aa247ed3653b616.compute.hlsl` (`water_shading:CS_TransmissionVolumetrics_GenerateTiles`) + `view_heap_layout.hlsli` |
| **GPU Engine, Barriers & CPU Overhead (`larp-gpu`)** | `LARP_RT_QUALITY=full\|balanced\|fast`, `LARP_PSO_CONTENT_CACHE`, `LARP_PRECOMPILE_MODE=hot\|all\|lazy`, `LARP_SHADOW_POOL`, `LARP_HEAPFEED_COALESCE`, `LARP_BARRIER_OPT` (drops hazard-free read-after-read global barriers & merges sync scopes), lock-free `RETIRED_QUEUED` fast-path in `bury()`, portable Release build (`opt-level=3`, `lto="thin"`, `codegen-units=1`, no `target-cpu=native`) | **#1064** (`LARP_DESCRIPTOR_STRIPES=0\|1\|2`, adapted from Darner / ReVIctory), **#1230** (`LARP_OPT_SKIP_UNTOUCHED_LISTS`), **#1774** (readback seqlock ordering), **#1858** (deterministic NVIDIA static sampler order), **#2389** (enhanced barrier sync-scope normalization) |
| **NVIDIA Driver & Multi-GPU Safety** | Pre-flight DLL checker, automatic RTX 20/30 DLSS-G guard (keeps Reflex active), automatic RTX 30xx RT TDR protection (`RtQuality=full`), GPU/BIOS/ReBAR/HAGS audit script (`check-gpu-tuning.ps1`) | **#2988** + `nvprofile.rs` (`larp.exe nv-profile` via NVAPI DRS, originally from Darner — raises NVIDIA's 512 MiB default shader heap to 1024/2048 MiB to prevent `0x887A0005`) |

---

## System Requirements

- **OS:** Windows 10 (build `19041+`) or Windows 11 x64.
- **GPU:** DirectX 12 Ultimate capable GPU with **Enhanced Barriers** and **Shader Model 6.6** support (NVIDIA RTX 20/30/40/50, AMD RX 6000/7000/9000, Intel Arc).
  - **Minimum VRAM:** 8 GB (use the 8 GB Series S + `TexPoolMb` profile below).
  - **Recommended VRAM:** 12 GB–24+ GB for 1440p/4K and Series X budgets without shared-RAM spillover.
- **System RAM:** 16 GB minimum, **32 GB recommended** (especially on 8 GB GPUs).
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

### 3. Launch
Either edit `GAME_DIR` and `PROFILE` in `LAUNCH-VALKYRIE.bat` and double-click it, or launch via PowerShell using the profile matching your GPU below:
```powershell
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile balanced
```

---

## Recommended Profiles by GPU Tier

### Base Preset Table (`-Profile`)
| Profile | Upscaling | Frame Gen | Fast Shaders | FastMath | FP16 / NativeFP16 | RT Quality | Best For |
|---|---|---|---|---|---|---|---|
| `ultra` | DLAA (100%) | Off | Off | Off | Off / Off | Full | RTX 5090 / 5080 / 4090 — maximum visual fidelity |
| `native` | Native (100%) | Off | Off | Off | Off / Off | Full | Reference rendering & AMD/Intel baseline |
| `balanced` | DLSS Quality | 2x *(auto off on RTX 20/30)* | On (13 safe) | On | Off / Off | Balanced | RTX 5070+ / 4070+ / 3080+ — crisp IQ + high FPS |
| `performance` | DLSS Balanced | 2x *(auto off on RTX 20/30)* | On (13 safe) | On | Off / Off *(opt-in via `-ShaderFp16`)* | Fast *(auto `full` on RTX 30)* | 8 GB GPUs (RTX 4060) & maximum FPS |

### Ready-to-Run Commands by GPU Class

#### 1. High-End / Flagship — **RTX 5090 / 5080 / 5070 Ti / RTX 4090 / 4080 (16–32 GB VRAM)**
Full Series X budgets, 1440p or 4K output, Streamline DLSS-G 2x + Reflex `boost`, zero texture pool throttling:
```powershell
# 1440p High-FPS (DLSS Quality + Streamline FG 2x + Reflex Boost)
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile balanced -ConsoleProfile series_x -Resolution 2560x1440 -Fg 2x -FgBackend auto -Reflex boost

# 4K Ultra / DLAA (maximum fidelity)
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile ultra -ConsoleProfile series_x -Resolution 3840x2160 -Fg 2x -FgBackend auto -Reflex on
```

#### 2. Upper Mid-Range — **RTX 5070 / RTX 4070 / 4070 Super / 4070 Ti (12 GB VRAM)**
Series X profile, 1440p or 1080p, Streamline DLSS-G 2x + Reflex `on`, `90%` auto VRAM trim:
```powershell
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile balanced -ConsoleProfile series_x -Resolution 2560x1440 -EngineTuning balanced -Fg 2x -FgBackend auto -Reflex on
```

#### 3. Mid-Range 8 GB — **RTX 4060 / 4060 Ti (8 GB VRAM)**
Uses Series S SKU budgets + `TexPoolMb 2600` + `performance_hq` engine tuning + true 1080p swap chain so VRAM stays under budget and Streamline DLSS-G runs at 1080p:
```powershell
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile performance -ConsoleProfile series_s -TitleMemMb 6144 -TexPoolMb 2600 -VramTrimPct 84 -EngineTuning performance_hq -Resolution 1920x1080 -Fg 2x -FgBackend auto -Reflex on
```
> [!TIP]
> If your 8 GB GPU is at 99–100% utilization and you see pacing spikes with Streamline, add `-NoReflexSleep` (keeps Streamline Reflex + PCL markers active for DLSS-G without CPU pre-tick sleep) or switch to `-FgBackend ngx` to compare VRAM footprint (`~400 MB` lighter on `named by no pool`).

#### 4. **RTX 30 Series (Ampere: RTX 3060 / 3070 / 3080 / 3090)** & **RTX 20 Series (Turing)**
`play-larp.ps1` **automatically protects** RTX 20/30 GPUs:
- Disables unsupported DLSS Frame Generation (`-Fg off`) while **keeping NVIDIA Reflex (`on`/`boost`) active**.
- Overrides default `-RtQuality fast` → `full` on RTX 30 series to prevent `0x887A0006` TDRs.
```powershell
# RTX 3080 12 GB / 3090 (12–24 GB VRAM)
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile balanced -ConsoleProfile series_x -Resolution 1920x1080 -Fg off -Reflex boost

# RTX 3060 / 3070 / 2080 (8 GB VRAM)
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile performance -ConsoleProfile series_s -TitleMemMb 6144 -TexPoolMb 2600 -EngineTuning performance_hq -Resolution 1920x1080 -Fg off -Reflex on
```

#### 5. **AMD Radeon (RX 6000 / 7000 / 9000) & Intel Arc**
DLSS, Streamline, and NVIDIA Reflex are NVIDIA-only and are safely skipped on non-NVIDIA hardware:
```powershell
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile native -ConsoleProfile series_s -EngineTuning performance_hq -Resolution 1920x1080 -UpscaleMode native -Fg off -Reflex off
```

---

## Known Incompatibilities & Hardware Protections

| Issue / Hardware | Cause | How Valkyrie / CNF Build Handles It |
|---|---|---|
| **RTX 20 / 30 Series + DLSS Frame Generation** | Hardware Optical Flow Accelerator for DLSS-G requires **RTX 40 (Ada)** or **RTX 50 (Blackwell)** + Windows HAGS. | `play-larp.ps1` automatically disables `-Fg 2x` on RTX 20/30 while preserving **NVIDIA Reflex** (`on`/`boost`). |
| **RTX 30 Series + `-RtQuality fast` (`0x887A0006` TDR)** | Aggressive BVH stagger on Ampere can trigger a GPU hang/TDR. | `play-larp.ps1` automatically overrides default `RtQuality=fast` → `full` on RTX 30xx (pass `-RtQuality fast` explicitly to override). |
| **NVIDIA `0x887A0005` Device Lost on 12 GB+ or 8 GB GPUs** | NVIDIA's default 512 MiB driver shader heap overflows under heavy D3D12.X workloads. | Built-in `larp.exe nv-profile --mb 1024\|2048` + automatic startup check in `play-larp.ps1`. |
| **Black / Flickering Objects on Smooth Props** | Promoting PBR material pixel shaders to FP16 (`-ShaderFp16 -NativeFp16`) can underflow small roughness/BRDF denominators (`< 6.1e-5`) to `NaN` → pitch black. | `ShaderFp16` and `NativeFp16` are **OFF by default** in all profiles (including `performance`). Still available as opt-in switches for testing. |
| **Flickering Foliage / Grass** | Pair B fast pixel shaders (`d9fcb8a4425fc59b.pixel.hlsl` & `43fc2af1f70920f1.pixel.hlsl`). | Permanently excluded from `shaders/replace-fast/` and `dist/shader-replace-fast/`. |
| **4K UI Plane Forcing 4× Streamline DLSS-G Cost at 1080p** | The console title presents a 4K UI overlay plane even when 3D rendering is 1080p, which previously created a 4K swap chain. | `host.rs` + `dxgi.rs` now cap the swap chain to `LARP_RESOLUTION`, keeping Streamline DLSS-G and backbuffers at true `1920×1080` or `2560×1440`. |
| **Missing Streamline DLLs** | User did not install `dist\streamline\sl.*.dll`. | Zero static link dependency; `slfg.rs` logs a clear warning and falls back cleanly to NGX (`dlssfg.rs`). |
| **DualShock 4 / DualSense Controllers** | Requires optional `SDL3.dll` next to `larp.exe` (or via `LARP_SDL_PATH`). | Falls back cleanly to XInput when `SDL3.dll` is not present. |
| **Diagnostic Build (`-Diag` / `-GpuTop`)** | `larp-diag.exe` enables heavy per-draw CPU recording and GPU timestamp queries. | Use `larp.exe` (default) for real gameplay and FPS; reserve `-Diag` / `-GpuTop` for profiling. |

---

## Launcher Flags & Environment Variables Reference

| PowerShell Flag (`play-larp.ps1`) | Environment Variable | Values / Default | Purpose |
|---|---|---|---|
| `-Profile` | — | `native` \| `ultra` \| `balanced` \| `performance` | High-level graphics/shader preset |
| `-ConsoleProfile` | `LARP_DEVICE_TYPE` | `series_x` (default) \| `series_s` | Reported console SKU (`0x64` vs `0x60`) |
| `-TitleMemMb` | `LARP_TITLE_MEM_MB` | `0` (auto) or MB (e.g. `6144`) | Caps `XMem` & `GlobalMemoryStatusEx` title memory |
| `-TexPoolMb` | `LARP_TEX_POOL_MB` | `0` (auto) or MB (e.g. `2600`) | Caps engine streaming pool + 10 category budgets & 82% mip ceiling |
| `-EngineTuning` | `LARP_ENGINE_TUNING` | `off` \| `balanced` \| `performance_hq` \| `performance` | Safe in-memory `0x6F8` settings-block overrides (AOB-verified) |
| `-Resolution` | `LARP_RESOLUTION` | `1280x720` .. `3840x2160` (`1920x1080`) | Output & swap chain resolution cap |
| `-UpscaleMode` | `LARP_UPSCALER` / `_SCALE` | `native` \| `dlaa` \| `quality` \| `balanced` \| `performance` \| `off` | Layer DLSS upscaling mode |
| `-Fg` | `LARP_FRAME_GENERATION` | `off` \| `2x` | DLSS Frame Generation (RTX 40/50 + HAGS) |
| `-FgBackend` | `LARP_FG_BACKEND` | `auto` (default) \| `streamline` \| `ngx` | Streamline DLSS-G vs direct NGX backend |
| `-Reflex` | `LARP_REFLEX` | `on` (default) \| `boost` \| `off` | NVIDIA Reflex low latency (RTX 20/30/40/50) |
| `-NoReflexSleep` | `LARP_REFLEX_SLEEP=0` | switch (default sleep ON) | Keeps Reflex + PCL markers active for DLSS-G without pre-tick CPU sleep |
| `-VramTrimPct` | `LARP_VRAM_TRIM_PCT` | `50`–`95` (auto by VRAM) | Early LRU mip trim threshold |
| `-RtQuality` | `LARP_RT_QUALITY` | `full` \| `balanced` \| `fast` | Ray-tracing BVH update cadence |
| `-PrecompileMode` | `LARP_PRECOMPILE_MODE` | `hot` (default) \| `all` \| `lazy` | Startup graphics PSO preload strategy |
| `-DescriptorStripes` | `LARP_DESCRIPTOR_STRIPES` | `0` \| `1` (default) \| `2` | Lock-free fast-read + striped descriptor heap locks (PR `#1064`) |
| `-ShaderFp16` / `-NativeFp16` | `LARP_SHADER_FP16` / `_NATIVE_FP16` | opt-in switches (default OFF) | Experimental FP16 shader promotion (may cause black-object NaNs) |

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

## Building from Source & Running Tests

Requires **Rust `1.88+`** (see `rust-toolchain.toml`), **MSVC Build Tools**, and **Windows 10/11 SDK** (`dxc.exe` / `dxil.dll` for shader compilation):

```powershell
# Portable Release binary (opt-level=3, thin LTO, no target-cpu=native)
cargo build --release -p larp --bin larp

# Diagnostics / profiling binary
cargo build --release -p larp --bin larp --features diagnostics

# Run all 4 unit test suites (78 tests)
cargo test -p larp-shader
cargo test -p larp-gpu --features diagnostics
cargo test -p larp-hle
cargo test -p larp --bin larp
```

---

## Credits, Upstream Forks & License

This project is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full legal details.

- **Maintainer (Valkyrie / CNF Build):** **[MasterProgramX](https://github.com/MasterProgramX)**
- **Original Upstream Project:** [`larpcity/larp`](https://github.com/larpcity/larp) and all its contributors.
- **Community Forks & Integrated PRs:**
  - **`larpcity/larp`:** Streamline `slfg.rs` / `slfg/abi.rs` (v2.14.16), PR `#590` (identity clip-to-clip ghosting fix), `#1064`, `#1230`, `#1774`, `#1858`, `#2378`, `#2389`, `#2537`, `#2988`, `1aa247ed3653b616.compute.hlsl`.
  - **Darner & ReVIctory:** Designs adapted for `nvprofile.rs` (NVAPI DRS shader heap management) and `descriptor/host/stripes.rs` (striped descriptor heap locking).
  - **GPUOpen `D3D12MemoryAllocator`:** MIT-licensed D3D12 texture heap allocator (`crates/larp-gpu/d3d12ma/`).
