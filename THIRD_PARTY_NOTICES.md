# Third-Party Notices & Attribution

This project (**Valkyrie / CNF Build**, maintained by [MasterProgramX](https://github.com/MasterProgramX)) is distributed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**, in full compliance with the upstream `larp` license. See [`LICENSE`](LICENSE) for the complete license text.

## Upstream & Community Projects

- **`larp` (`https://github.com/larpcity/larp`)**
  - License: `GPL-3.0-or-later`
  - Core Xbox Series → Windows D3D12 translation layer, shader replacement framework, Streamline `slfg.rs` / `slfg/abi.rs` integration, and integrated PRs (`#590`, `#1064`, `#1230`, `#1774`, `#1858`, `#2378`, `#2389`, `#2537`, `#2988`, `nvprofile.rs`, `1aa247ed3653b616.compute.hlsl`).
- **Darner & ReVIctory**
  - Inspirations and adapted designs for `nvprofile.rs` (NVAPI DRS shader heap configuration) and `descriptor/host/stripes.rs` (descriptor heap lock striping), `GPL-3.0-or-later`.
- **GPUOpen `D3D12MemoryAllocator` (`crates/larp-gpu/d3d12ma/`)**
  - License: `MIT` — Copyright © Advanced Micro Devices, Inc.

## Rust Crate Dependencies

All third-party Rust crates listed in `Cargo.toml` / `Cargo.lock` are used under their respective open-source licenses (MIT / Apache-2.0 / Zlib / BSD-3-Clause), including:
- `windows`, `windows-sys`, `windows-core` (MIT / Apache-2.0)
- `iced-x86` (MIT)
- `zlib-rs` (Zlib)
- `opus-pure` (BSD-3-Clause)
- `blake3`, `clap`, `anyhow`, `thiserror`, `tracing`, `tracing-subscriber`, `object`, `memchr`, `walkdir` (MIT / Apache-2.0 / CC0)

## Proprietary Runtime Binaries & Game Assets (Never Redistributed)

**No game assets, game executables, or proprietary runtime DLLs are included in this repository.** The following third-party binaries must be obtained directly from their official publishers (automated for base DLLs via `scripts/setup-deps.ps1`):
- **Microsoft DirectX 12 Agility SDK (`D3D12Core.dll`)** — Copyright © Microsoft Corporation, downloaded from official NuGet package `Microsoft.Direct3D.D3D12`.
- **NVIDIA DLSS (`nvngx_dlss.dll`)** — Copyright © NVIDIA Corporation, downloaded from official GitHub repository `NVIDIA/DLSS`.
- **NVIDIA DLSS Frame Generation (`nvngx_dlssg.dll`)** — Copyright © NVIDIA Corporation, downloaded from official GitHub repository `NVIDIAGameWorks/Streamline`.
- **NVIDIA Streamline SDK (`sl.interposer.dll`, `sl.common.dll`, `sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`, optional)** — Copyright © NVIDIA Corporation, downloaded from official GitHub Releases of `NVIDIAGameWorks/Streamline`.
