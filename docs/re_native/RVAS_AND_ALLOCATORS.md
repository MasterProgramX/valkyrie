# Inventario Verificado de RVAs, AOBs, Asignadores y Contextos (`game_scarlett_master.exe`)

> **Verificado en solo lectura mediante `pefile` + `capstone` sobre `E:\GTA VI\Juego\game_scarlett_master.exe`.**

---

## 1. Metadatos PE y Secciones Verificadas

| Campo | Valor verificado |
|---|---|
| Archivo | `game_scarlett_master.exe` (`120,181,760` bytes) |
| `TimeDateStamp` | `0x6af783d4` |
| `SizeOfImage` | `0x0b06d000` |
| `ImageBase` | `0x140000000` |
| `BLAKE3` (`hooks.rs`) | `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93` |

| Sección | VirtualAddress | VirtualSize | RawOffset | RawSize |
|---|---:|---:|---:|---:|
| `.text` | `0x00001000` | `0x05f3f966` | `0x00000400` | `0x05f3fa00` |
| `.rdata` | `0x05f41000` | `0x008a0c0c` | `0x05f3fe00` | `0x008a0e00` |
| `.data` | `0x067e2000` | `0x043ec398` | `0x067e0c00` | `0x00622e00` |
| `.pdata` | `0x0abcf000` | `0x0036cbac` | `0x06e03a00` | `0x0036cc00` |
| `.tls` | `0x0af3d000` | `0x00001481` | `0x07170800` | `0x00001600` |
| `.reloc` | `0x0af41000` | `0x0012a350` | `0x07172e00` | `0x0012a400` |

### Imports de Hardware / Consola Verificados
- `d3d12_xs.dll` (3): `D3D12ConfigureVirtualMemoryX`, `D3D12SerializeVersionedRootSignature`, `D3D12XboxCreateDevice`
- `xmem.dll` (12): `XMemAlloc`, `XMemAllocDefault`, `XMemAllocatePhysicalPages`, `XMemFree`, `XMemFreePhysicalPages`, `XMemGetWorkingSetStatistics`, ...
- `XboxBvhBuilder.dll` (7): `BuildRaytracingAccelerationStructureBatched2X`, `RehydrateRaytracingAccelerationStructureBatched2X`, `CopyRaytracingAccelerationStructure`, `GetRaytracingAccelerationStructurePrebuildInfo`, `Set64BitMortonCodes`
- `xg_xs.dll` (2): `XGCreateTextureComputer`, `XGSuggestSwizzleMode`
- `XCRDAPI.dll` (1): `DStorageGetFactory`
- `xapu.dll` (5): `XApuConnect`, `XApuEnqueueCommand`, `XApuDequeueResult`, `XApuGetResultCount`, `XApuDisconnect`
- `AcpHal.dll` (9): `AcpHalCreate`, `AcpHalAllocateShapeContexts`, `AcpHalReleaseShapeContexts`, `ApuCreateHeap`, `ApuAlloc`, `ApuFree`, `ApuMapApuAddress`, ...
- `chad.dll` (5): `XDspConnectWithMaximumStreamLimit`, `XDspActivate`, `XDspDeactivate`, `XDspSubmitCommand`, `XDspDisconnect`
- `amd_fidelityfx_loader_xbox.dll` (4): `ffxCreateContext`, `ffxDestroyContext`, `ffxDispatch`, `ffxQuery`

---

## 2. Inventario de Hooks y AOBs Existentes en `CNF Build`

### A. AOBs verificados en `apps/larp/src/engine_tuning.rs`
| Sitio | RVA | Propósito |
|---|---:|---|
| `zone1_console_mode_query` | `0x055debc9` | `lea rdx, "ConsoleMode"` para `RegQueryValueExW` |
| `zone1_series_s_branch` | `0x05c8f630` | Rama `XboxSeriesS` / `XboxSeriesX` (`cmovne rcx, rdx`) |
| `zone2_global_memory_status_ex` | `0x055fdeb3` | Llamada IAT a `GlobalMemoryStatusEx` |

### B. Hooks de Memoria, Streaming y UMA (`crates/larp-game/src/hooks.rs`)
| Función / Global RAGE | RVA | Rol actual en `CNF Build` |
|---|---:|---|
| `gbuf_create_resource` | `0x0006dc20` *(thunk `0x04ec54f0`)* | Crea `rage_gpu_buffer` (+0x18 CPU, +0x38 GPU); enganchado por `pieces.rs`, `wcheap.rs`, `bufobj.rs` |
| `gbuf_new_rw` | `0x006ebaa0` | **268 callers** en `.text`; crea buffers RW (principal puerta de entrada a buffers `GpuWrite`) |
| `xmem_alloc_gpu_memory` | `0x02474690` | **3 callers** (`0x0006dce2`, `0x0193df37`, `0x0193e243`); despacha a WC o Coherent heap |
| `xmem_free_gpu_memory` | `0x001086b0` | Libera memoria GPU según `cpu_kind` |
| `wc_heap_alloc` / `wc_heap_free` | `0x0221a620` / `0x053ea000` | Asignador de write-combined heap (`g_wc_heap_allocator` @ `0x071c2808`) |
| `gbuf_release` / `gbuf_release_parts` | `0x04fafdb0` / `0x04fafe10` | Destrucción de buffers y liberación de `pieces`/`bufobj`/`wcheap` |
| `tex_lock` / `tex_unlock` | `0x05121690` / `0x04e8abe0` | Ventanas de escritura CPU sobre buffers/texturas |
| `gbuf_ring_fill` / `gbuf_ring_lock_write` | `0x024959d0` / `0x05121550` | Construcción y bloqueo de ring buffers |
| `taken_rings` (4 funciones) | `0x05d158a0`, `0x0022c990`, `0x015e1170`, `0x00cbc970` | Rings promovidos a GPU-owned (`wcheap.rs`) |
| `object_rings` (1 función) | `0x00cbbfe0` | `gbuf_rec64_ring_create` promovido a `bufobj` |
| `xmem_pager_init` / `alloc_map` / `free_map` | `0x01e6c110` / `0x0014c640` / `0x04f8ed40` | Reemplazados completos por `larp_gpu::pager` |
| `xmem_pager_writeback_ranges_if_unaliased_q` | `0x050f75c0` | Marca chunks físicos de streaming como finales |
| `g_mem_stream_pool_used` / `budget` / `starved` | `0x098d26d8` / `0x09c3e060` / `0x098d26d0` | Contadores de presupuesto de streaming de RAGE |
| `g_mem_stream_category_budgets` | `0x098d26e0` | 10 presupuestos de categoría (8 bytes c/u); XREFs en `0x05097552`, `0x02479706` |
| `mip_counts.pressure` / `reserve` / `limits` | `0x098cc2a6` / `0x098cc298` / `0x09c3e1c0` | Estado de presión del gestor de mips |
| `xmem_alloc_wc_256_or_break` / `xmem_free_bvh` | `0x056abf90` / `0x00bfafb0` | Asignación/liberación de bloques BVH (`rt.rs`) |
| `alias_pages` / `alias_page_table` | `0x01d488ac` / `0x075eaee0` | Tabla de páginas físicas del *alias pool* |

---

## 3. Nuevos Hallazgos de Desensamblado (Fase 0 — Verificados en `.text`)

### A. Árbol real de asignadores GPU (Pilar 1)
Desensamblado de `xmem_alloc_gpu_memory` (`0x02474690`):
```asm
0x02474690: test r8, r8               ; size == 0 -> return null
0x02474695: test cl, 1                ; gpu_kind bit 0 -> alinea size/align a 128 B
0x024746b5: cmp  dl, 1                ; cpu_kind <= 1 (0 o 1 = Write-Combined)
0x024746b8: ja   0x1424746c5          ; cpu_kind >= 2 (Coherent / Cached)
0x024746bd: jmp  0x14221ad20          ; -> xmem_alloc_from_wc_heap_wrap
0x024746c8: jmp  0x1424746d0          ; -> xmem_alloc_from_coherent_heap
```
Ambos wrappers convergen al **mismo despachador central de asignadores de RAGE**:
- `0x0221AD20` (WC Heap): llama `0x144FC99C0(0, heap_id=2)` y salta a `0x144FAC3C0(allocator, size, align)`.
- `0x024746D0` (Coherent Heap): llama `0x144FC99C0(0, heap_id=0)` y salta a `0x144FAC3C0(allocator, size, align)`.

Los **3 únicos callers directos** de `xmem_alloc_gpu_memory` (`0x02474690`) son:
1. `0x0006DCE2`: dentro de `gbuf_create_resource` (`0x0006DC20`, accesible vía thunk `0x04EC54F0`, con callers `0x006EBB30` = `gbuf_new_rw`, `0x00AD0B57`, `0x00B694CA`, `0x0131A2A6`, `0x02478058`, ...).
2. `0x0193DF37` y `0x0193E243`: creación de objetos de textura/recursos con `[rsi+0x10]` (`mem_flags`: `cpu_kind = bits 0..1`, `gpu_kind = bits 3..4`, y marca `or byte ptr [rsi+0x10], 4` = "memoria propia").

#### Desglose real del impuesto UMA (`1.32 GB` observados en RTX 4060)
| Pool en HUD | Tamaño medido | Fuente real en `CNF Build` | ¿Erradicable por RE? | Recuperable estimado |
|---|---:|---|---|---:|
| `title memory copies` | `639 MB` | `Shadow` espejado (`Pool::Copies`): buffers RW/rings fuera de `taken_rings`/`bufobj` + ventanas `Shadow::window` de 4 MiB | **Parcial-Alto:** promover buffers write-once (`init != null`, sin `GpuWrite`/`Readback`) y ampliar `taken_rings`/`object_rings` | **`180–350 MB`** |
| `alias pool, shared` | `506 MB` | `poolheap.rs` (`Pool::AliasPool`): RTs, DSVs y buffers transitorios de pases del frame ya empaquetados con aliasing físico | **No erradicable:** son los propios render targets del frame | **`0 MB`** (ya aliased) |
| `fed graphics heap` | `174 MB` | `heapfeed.rs` (`Pool::FedHeap`): frame heaps 1–5, matcb pool, record pool, transient pages en 1 buffer GPU | **No erradicable:** memoria viva por frame de materiales/drawpackets | **`0–30 MB`** |
| `shared` (desborde RAM) | `1,024 MB` | Desborde DXGI cuando uso local > ~6.8 GB porque `g_mem_stream_pool_budget` (`0x09C3E060`) no reacciona a DXGI | **Sí (Pilar 1 + Infra):** acoplar `cardmem` DXGI a presupuesto/presión de streaming + reducir `Pool::Copies` | **`700–1,024 MB`** (vuelve a local) |

---

### B. Fronteras de `grcDevice` / `grcContext` y Envío de Listas (Pilar 2)

| Función RAGE | RVA | Callers directos (`E8`) | Hallazgo verificado |
|---|---:|---:|---|
| `sub_140033CC0` | `0x00033cc0` | 2 (`0x04e34041`, `0x04e96b47`) | Lee TLS `gs:[0x58]` y despacha geometría con 2 cargas de `+0x18` parcheadas a `+0x38` (`0x0033ef9`, `0x003433e`) |
| `descriptor_table_fill` | `0x04d9efd0` | vía thunk `E9` en `0x04d9efc7` | Calcula contexto en `r14 = [rcx - 0x12780]` y rellena entradas según layout `[rdx+0x18]`; acoplado a `SLOT_TABLES` |
| `cctx_descriptor_table_fill_impl` | `0x04eec8e0` | vía thunk `E9` en `0x04eec8d7` | Equivalente async compute de `descriptor_table_fill` |
| `graphics_root_view` | `0x04f80240` | 12 (`0x00033f1d`, `0x00034363`, `0x009d39ba`, ...) | Suelta página transitoria en `[rcx+0x47a00]` y compara dirección contra `window_a` (`0x09e1dac0`) |
| `compute_root_view` | `0x0248ff90` | 1 (`0x0325a359`) | Equivalente compute |
| `cmdlist_begin` | `0x00188430` | 51 | Inicio de grabación de lista D3D12.X |
| `gctx_kick_q` | `0x00057300` | 2 (`0x00056fe8`, `0x0005709d`) | Incrementa contador `[rcx-0x5e0]`, llama `0x1400575f0`, cierra y llama `enqueue_lists` (`0x002a42d0`) en `0x000573e5` |
| `gctx_end_phase_submit` | `0x00060780` | 1 (`0x043c3fc3`) | Si `[rcx+0xc] == 1`, llama `gctx_close_list` (`0x04da9e70`) y luego `enqueue_lists` (`0x002a42d0`) en `0x0006079e` |
| `gctx_close_list` | `0x04da9e70` | desde `0x00060796` | Cierra lista vía `0x144da9ec0`, `0x144da9fc0`, `0x140007210` y limpia `[rsi+0x12770]` |
| `enqueue_lists` | `0x002a42d0` | **3** (`0x000573e5`, `0x0006079e`, `0x0248480b`) | Único embudo de envío de listas gráficas del motor |
| `enqueue_batch` | `0x00607530` | **1** (`0x05335cdd`) | Único embudo de envío de colas compute |
| `g_rdev_device` / `g_rdev_device_main` | `0x075df048` / `0x08759d00` | 8+ refs RIP-relative c/u | Punteros globales al `ID3D12Device` y contexto principal de dispositivo |

### C. Presupuesto de Streaming (Soporte Infra)
- `g_mem_stream_pool_budget` (`0x09C3E060`): referenciado por RIP-relative en `0x0067e510`, `0x00c17f40`, `0x019f519d`, `0x0221c0dc`.
- `g_mem_stream_category_budgets` (`0x098D26E0`): referenciado en `0x05097552` y `0x02479706`.
- `mip_counts.pressure` (`0x098CC2A6`) y `mip_counts.budget` (`0x09C3E060`): ya expuestos en `hooks::MipCounts` y accesibles en tiempo de ejecución desde `apps/larp` sin nuevos parches binarios arriesgados.
