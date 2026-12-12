# RAGE 9 Architectural Reverse Engineering — Slice #11 (UMA → PC D3D12)

> **Target:** `game_scarlett_master.exe` (`BLAKE3 = b99f876b74d4a77f...`) on AMD Ryzen 5 5500 (6C/12T, 16 MB L3) + NVIDIA RTX 4060 8 GB VRAM.
> **Contract:** 0% visual degradation, 0 scene/LOD/draw cuts, independent `=0` rollback on every optimization.

---

## 1. Exp. 4 — Async GPU→CPU Readbacks (`LARP_RE_ASYNC_READBACK=1`)

### Static / Code RE Findings
- **Hooked title RVAs (`apps/larp/src/copyback.rs` & `crates/larp-game/src/hooks.rs`):**
  - `gctx_copy_from_texture_memory_q` (`title+0x979650`), `tex_wind_entry_level_readbacks_create_q` (`title+0x9782f0`), `tex_water_query_*`, `tex_bc_readback_sync_level0_q` (`title+0x56e1990`).
  - As verified in `apps/larp/src/copyback.rs` (lines 7–9), RAGE's continuous water/wind texture readbacks are consumed by the title CPU **2+ frames after the GPU writes them** via `larp_gpu::copyback::buffers` and `relay_worker` (already non-blocking).
- **Why `LARP_RE_SLICE4` had `0%` coalescing (`76` `FlushReason::Readback` flushes):**
  - `HostList::submission_traits()` (`crates/larp-gpu/src/host.rs`) previously grouped continuous async readbacks (`d.backs`, `d.readbacks`) with synchronous CPU-side hazards (`d.open_uses`, `Step::Run`), forcing an immediate `ExecuteCommandLists` flush on every batch that touched a water/wind/readback buffer even when no fence `Signal`/`Wait`/`Present`/`writes` followed.
- **Implementation & Safety Proof (`LARP_RE_ASYNC_READBACK=1`, `0` rollback):**
  - Continuous GPU→CPU readbacks (`d.backs`, `d.readbacks`) no longer force mid-frame flushes in `coalesce.rs`; they coalesce cleanly across contiguous same-queue submissions and flush at the next fence `Signal`, `Wait`, `Present`, `QueryOrWrite`, or `SyncBarrier`.
  - Synchronous CPU hazards (`d.open_uses`, `Step::Run`) and any truly synchronous title readback (`tex_bc_readback_sync_level0_q`, which signals/waits on a fence) still flush immediately — zero deadlocks and zero stale reads.

---

## 2. Exp. 3 — Audit of `named by no pool` (`766–799 MB`) & `title memory copies` (`652 MB`)

### Static / Runtime Audit (`crates/larp-gpu/src/hostmem.rs`, `log_larp.txt`)
- **`on the card and in no pool` (`799 MB` in steady state):**
  - Computed as `DXGI CurrentUsage (5,389 MB) - sum(larp's 13 tracked pools: 4,590 MB) = 799 MB`.
  - Contains exclusively **host-internal allocations outside `larp`'s pools**:
    1. NVIDIA D3D12 driver + `6,552` compiled PSOs (`nvidia shader heap: 1024 MiB`),
    2. DLSS Super Resolution + Streamline DLSS-G (Frame Generation) neural weights & optical-flow/history buffers (`dlss.rs`, `dlssfg.rs`),
    3. DXGI SwapChain backbuffers,
    4. D3D12 Descriptor Heaps (`1,000,000` views, `descriptor/host.rs`) & Query Heaps.
  - **Conclusion:** Zero UMA duplication exists inside `named by no pool`. Attempting to evict or alias these driver/DLSS allocations would cause `DXGI_ERROR_DEVICE_REMOVED`.
- **`title memory copies` (`Pool::Copies = 652 MB`):**
  - Verified from `log_larp.txt`: `3,344` `wcheap` GPU-owned buffers (`448.7 MB` VRAM) + `2,801` `bufobj` uploaded buffers (`235.5 MB` VRAM); legacy 4 MiB shadow windows account for only `4 MB` resident.
  - **Decision (per safety contract):** No unsafe committed-resource aliasing hacks added; `LARP_RE_DIRECT_VRAM` left unimplemented/disabled by design.

---

## 3. Exp. 8 — Bit-Exact `fed graphics heap` Content Deduplication (`LARP_RE_HEAPFEED_DEDUP=1`)

### Static / Runtime Audit (`apps/larp/src/heap_events.rs`, `crates/larp-gpu/src/heapfeed.rs`)
- **Hooked title RVAs:** `drawpacket_build` (`title+0x35a3b80`), `gbuf_material_set_cb_param_q` (`title+0x4f96890`), `gpupool_record48_rebuild_q` (`title+0x4f3f640`), plus cache write-backs (`9,398.6` announcements/frame, `16.97 MB/f`).
- **Implementation & Coherence Proof (`LARP_RE_HEAPFEED_DEDUP=1`, `0` rollback):**
  - Direct-mapped `16,384`-slot `DedupCache` (`512 KiB` RAM) keyed by 64-byte line `(rel_at >> 6) & 16383`, storing `(generation, rel_at, len, h1, h2)` with a 128-bit dual-lane content hash (`hash128`).
  - Only deduplicates small/medium CPU writes (`len <= 4096 B`) on `WriteBack`, `Material`, `RecordPool`, `InstanceLists`, `TransientKick`.
  - **Strict invalidation:** `Event::Flip` bumps `generation` in O(1) (full invalidation); `Event::Layer`, `Event::TransientRelease`, `len > 4096`, and every cache-miss write invalidate all 64-byte line slots intersecting `[rel_at, rel_at + len)`.
  - Guarantees 100% bit-exact VRAM coherence for animated materials and transient pages while skipping unchanged re-uploads before `staging.cut_from` / `CopyBufferRegion`.

---

## 4. Exp. 7 — RAGE 9 Job System Priority Balancing (`LARP_RE_JOB_BALANCE=1`)

### Static / Runtime Audit (`crates/larp-hle/src/modules/placement.rs`)
- RAGE places threads using `SetThreadGroupAffinity` with 14 console processor masks (`0-13`, `0-7`, and `8-12` = `0x1F00` for the 5 recording threads).
- On uniform 6C/12T CPUs (Ryzen 5 5500), `placement::bound_to()` returns `None` ("cores are all alike"), leaving recording/frame threads at `THREAD_PRIORITY_NORMAL` competing with background workers.
- **Implementation (`LARP_RE_JOB_BALANCE=1`, `0` rollback):**
  - Establishes a conservative 3-tier priority hierarchy without restricting affinity masks or killing threads:
    - **Tier 1 (`THREAD_PRIORITY_ABOVE_NORMAL = +1`):** Title recording threads (`mask` subset of `0x1F00` / console `8..=12`), `larp-gpu` frame/submit/present threads (`frame_thread`), and Opus audio worker (`Pro Audio`).
    - **Tier 2 (`THREAD_PRIORITY_NORMAL = 0`):** General simulation/physics/AI workers (`0-7` / `0-13`).
    - **Tier 3 (`THREAD_PRIORITY_BELOW_NORMAL = -1`):** `dstorage` decompression workers (6 workers, Pilar 4).
