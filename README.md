# Valkyrie / CNF Build (`larp`)

High-performance Windows D3D12 compatibility layer fork of [`larpcity/larp`](https://github.com/larpcity/larp), combining custom GPU/shader/memory optimizations with stability fixes from upstream `v1.2.2`–`v1.2.5` and a plug-and-play launcher for multi-GPU NVIDIA PCs (8 GB to 24 GB VRAM).

> **No proprietary DLLs or game assets are distributed in this repository.** Run `.\scripts\setup-deps.ps1` to fetch the official Microsoft Agility SDK (`D3D12Core.dll`) and NVIDIA NGX (`nvngx_dlss.dll`, `nvngx_dlssg.dll`) binaries directly from their official upstream sources.

---

## Feature & Optimization Summary

| Area | CNF Build / Valkyrie Custom Optimizations | Upstream `larpcity/larp` PRs Integrated |
|---|---|---|
| **Shader Compiler (`larp-shader`)** | Extended DXIL optimizer (`opt_ext.rs`): safe `NativeFP16` promotion (with shadow/depth/trig/bilateral protections), `VgprOpt`, `FastMath`, `QuadOp`, `quad_translated()` for partial `QuadSampleMask` draws | — |
| **Native SM 6.6 Shaders** | 86 base replacement shaders (`shaders/replace/`) + 13 verified fast overrides (`shaders/replace-fast/`, with foliage-flickering Pair B permanently excluded) | `1aa247ed3653b616.compute.hlsl` (`water_shading:CS_TransmissionVolumetrics_GenerateTiles`) + `view_heap_layout.hlsli` |
| **GPU & Descriptor Engine (`larp-gpu`)** | `LARP_RT_QUALITY`, `LARP_PSO_CONTENT_CACHE`, `LARP_PRECOMPILE_MODE`, `LARP_SHADOW_POOL`, `LARP_HEAPFEED_COALESCE`, `LARP_VRAM_OPT`, `LARP_BARRIER_OPT`, lock-free `RETIRED_QUEUED` fast-path in `bury()` | **#1064** (`LARP_DESCRIPTOR_STRIPES=0\|1\|2` lock-free fast-read + striped descriptor locks), **#1230** (`LARP_OPT_SKIP_UNTOUCHED_LISTS` skip empty command lists), **#1774** (readback seqlock ordering), **#1858** (deterministic NVIDIA static sampler registration), **#2378** (sparse unmaps after copy queue), **#2389** (normalized enhanced barrier scopes), **#2537** (allocator `realloc` race fix) |
| **NVIDIA Stability & Multi-GPU UX** | Auto VRAM-scaled `-VramTrimPct` (82% on 8 GB, 86% on 10 GB, 90% on 12 GB+), Ampere (RTX 30 series) `-RtQuality` TDR protection, pre-flight DLL checker, portable Release build (`opt-level=3`, `lto="thin"`, `codegen-units=1`, no `target-cpu=native`) | **#2988** + `nvprofile.rs` (`larp.exe nv-profile` via NVAPI to raise NVIDIA's 512 MiB default shader heap to 1024/2048 MiB and prevent `0x887A0005`) |

---

## Quick Start (3 Steps)

### 1. Download Official Runtime DLLs
From the repository root (PowerShell):
```powershell
.\scripts\setup-deps.ps1
```
This downloads `D3D12Core.dll` (NuGet `Microsoft.Direct3D.D3D12`), `nvngx_dlss.dll` (`NVIDIA/DLSS`), and `nvngx_dlssg.dll` (`NVIDIAGameWorks/Streamline`) into `dist\`. Existing local DLLs are **never overwritten** unless you pass `-Force`.

### 2. Audit GPU, BIOS & NVIDIA Driver Settings
```powershell
.\scripts\check-gpu-tuning.ps1
```
Recommended one-time setup for crash-free gameplay on NVIDIA GPUs:
- **NVIDIA Shader Heap (fixes `0x887A0005` Device Lost):** Open PowerShell **as Administrator** and run:
  - For **≤ 8 GB VRAM** (e.g., RTX 4060 8 GB): `.\dist\larp.exe nv-profile --mb 1024 --exe larp-diag.exe`
  - For **≥ 12 GB VRAM** (e.g., RTX 3080 12 GB / 4070+): `.\dist\larp.exe nv-profile --mb 2048 --exe larp-diag.exe`
- **NVIDIA Control Panel:** Set **Shader Cache Size** to **10 GB** or **Unlimited**.
- **BIOS:** Enable **Above 4G Decoding** and **Resizable BAR (ReBAR)** (verify BAR1 ≥ 1024 MiB).
- **Windows Graphics Settings:** Enable **Hardware-Accelerated GPU Scheduling (HAGS)** for DLSS Frame Generation.

### 3. Launch
Edit `GAME_DIR` and `PROFILE` in `INICIAR-VALKYRIE.bat` and double-click it, or launch via PowerShell:
```powershell
.\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile performance
```

#### Available Profiles
| Profile | Upscaling | Frame Gen | Fast Shaders | FastMath / FP16 / NativeFP16 | RT Quality | Best For |
|---|---|---|---|---|---|---|
| `performance` | DLSS Balanced | 2x | On (13 safe) | On / On / On | Fast *(auto `full` on RTX 30)* | 8 GB GPUs (RTX 4060) & max FPS |
| `balanced` | DLSS Quality | 2x | On (13 safe) | On / Off / Off | Balanced | 12 GB+ GPUs, crisp IQ + high FPS |
| `native` | Native (100%) | Off | Off | Off / Off / Off | Full | Pure reference rendering |
| `ultra` | DLAA (100%) | Off | Off | Off / Off / Off | Full | Maximum visual fidelity |

---

## Inicio Rápido (Resumen en Español)

1. **Descarga las DLLs oficiales** (no se incluyen en Git): ejecuta `.\scripts\setup-deps.ps1` en PowerShell.
2. **Verifica tu GPU y driver NVIDIA:** ejecuta `.\scripts\check-gpu-tuning.ps1`. Para evitar crashes `0x887A0005`, abre PowerShell como **Administrador** una sola vez y ejecuta `.\dist\larp.exe nv-profile --mb 1024` (GPUs de 8 GB) o `--mb 2048` (GPUs de 12 GB+). Activa **Shader Cache = 10 GB / Unlimited**, **Resizable BAR** en BIOS y **HAGS** en Windows.
3. **Lanza el juego:** edita `GAME_DIR` en `INICIAR-VALKYRIE.bat` o ejecuta `.\scripts\play-larp.ps1 -GameDir "C:\Ruta\Al\Juego" -Profile performance`.

---

## Verified Runtime Dependencies (Reference SHA-256)

| File (under `dist\`) | Version | Official Source | Verified SHA-256 (Local Baseline) |
|---|---|---|---|
| `D3D12\D3D12Core.dll` | `1.620.2.0.20261106.5` | NuGet [`Microsoft.Direct3D.D3D12`](https://www.nuget.org/packages/Microsoft.Direct3D.D3D12) | `70A6D47D335B4A15180544C01A35B84474522A369DC582D85FE057313A3AEAA0` |
| `ngx\nvngx_dlss.dll` | `310.9.16.0` | GitHub [`NVIDIA/DLSS`](https://github.com/NVIDIA/DLSS) | `D00B5B0AB29C3CA101B70C3A5ECB3A01B7EF33766A3383A28A18623083E6123E` |
| `ngx\nvngx_dlssg.dll` | `310.9.16.0` | GitHub [`NVIDIAGameWorks/Streamline`](https://github.com/NVIDIAGameWorks/Streamline) | `8D59D49B36410DD6B62FEF2503A5871D347415BD85D943FA0848563A95DD50C7` |

---

## Building from Source

Requires Rust `1.88+` (see `rust-toolchain.toml`) and Windows 10/11 SDK (`dxc.exe` / `dxil.dll`):
```powershell
cargo build --release -p larp
cargo build --profile diag -p larp --features diagnostics
```
Run unit tests:
```powershell
cargo test -p larp-shader
cargo test -p larp-gpu
cargo test -p larp --bin larp
```

---

## Credits, Forks & Attribution

This repository is a derivative work licensed under **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

- **Original Upstream Project:** [`larpcity/larp`](https://github.com/larpcity/larp) and all upstream contributors.
- **Integrated Upstream PRs & Contributors:**
  - `#1064` (`LARP_DESCRIPTOR_STRIPES`, adapted from Darner / ReVIctory)
  - `#1230` (`LARP_OPT_SKIP_UNTOUCHED_LISTS` empty command list skipping)
  - `#1774` (readback seqlock memory ordering & stale-hash fix)
  - `#1858` (deterministic NVIDIA static sampler registration order)
  - `#2378` (order sparse unmaps after copy queue writes)
  - `#2389` (normalize invalid enhanced barrier scopes)
  - `#2537` (`Counting` allocator `realloc` race fix)
  - `#2988` & `nvprofile.rs` (NVIDIA Shader Heap detection & `larp nv-profile`, originally ported from Darner)
  - `1aa247ed3653b616.compute.hlsl` (`water_shading:CS_TransmissionVolumetrics_GenerateTiles`)
- **CNF Build / Valkyrie Base & Custom Optimizations:** Original CNF Build base, `opt_ext.rs` DXIL optimization passes, `RtQuality`, `PsoContentCache`, `ShadowPool`, `HeapFeedCoalesce`, `VramOpt`, `BarrierOpt`, `quad_translated()`, and Plug & Play multi-GPU tooling.
