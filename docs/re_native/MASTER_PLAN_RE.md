# Master Plan: Reverse Engineering Real (RAGE / Scarlett D3D12.X → PC Nativo)

> **Fase 0 — Solo lectura / Arquitectura verificada.**
> Target binario: `game_scarlett_master.exe` (`TimeDateStamp = 0x6af783d4`, `SizeOfImage = 0x0b06d000`, `ImageBase = 0x140000000`, `BLAKE3 = b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`).
> Target hardware: **AMD Ryzen 5 5500 (6c/12t) + NVIDIA RTX 4060 8 GB VRAM + 16 GB DDR4-3600**.
> Línea base medida: **54.3 ms/frame (18 FPS base, GPU 99%)**, `1.0 GB` desbordado a `shared`, `title memory copies = 639 MB`, `alias pool, shared = 506 MB`, `fed graphics heap = 174 MB`.

---

## 1. Contrato de Cero Degradación Visual (Diferenciador frente a forks HLE)

Otros forks HLE (como VODKA v0.4.0) han exprimido la capa externa mediante pases agresivos (`FastMath`, `f16native`/`interphigh`, recortes de LOD o trucos de `QuadReadLaneAt` + `discard` diferido). Este plan **prohíbe explícitamente**:
- `FastMath` (`LARP_SHADER_FAST_MATH`) o relajación IEEE-754 en álgebra de shaders.
- `f16native` / `interphigh` sobre normales, profundidad, vectores de movimiento o iluminación crítica.
- Reordenamiento no equivalente de `discard` + derivadas (`QuadReadLaneAt`), causa verificada del parpadeo en `_wip_pair_b` (`d9fcb8a4425fc59b` / `43fc2af1f70920f1`).
- Recortes de LOD, distancias de dibujado o densidad de geometría/vegetación.

**Toda ganancia en este plan proviene de eliminar impuesto estructural real:**
1. Copias sombra UMA innecesarias y desborde a `shared` (PCIe).
2. Sobrecarga de instrucciones RDNA2 emuladas y flags DXR faltantes en los `6,519` pipelines.
3. Reducción de envíos/sincronizaciones redundantes en el renderer (`grcContext`).
4. Descompresión/audio y acoplamiento dinámico del presupuesto de memoria a DXGI.

---

## 2. Arquitectura de los 4 Pilares de RE Real

### Pilar 1 — Erradicar el Puente UMA en el Origen (`-1.32 GB` objetivo bruto; `-250 a -450 MB` recuperables reales en VRAM local)

#### Qué YA tiene `CNF Build` (no reinventar)
La auditoría de `crates/larp-gpu` y `crates/larp-game/src/hooks.rs` demuestra que `larp` ya eliminó una gran parte del puente UMA mediante RE:
- **Geometría en streaming (`pieces.rs` + `hooks::Pieces`):** `gbuf_create_resource` (`0x0006DC20`) ya redirige buffers del arena de streaming a `Pool::Geometry` (subida única por `Copy Queue`, sin `watch`).
- **Graphics Heap (`heapfeed.rs` + `hooks::HeapEvents`):** el heap gráfico (`174 MB`, `Pool::FedHeap`) ya NO usa `watch` ni readback; sube rangos anunciados por hooks (`writeback`, `flip`, `enqueue_lists`, `material_*`, `drawpacket_build`, `view_finish`).
- **Alias Pool (`poolheap.rs`):** los `506 MB` de `alias pool, shared` son los *render targets*, buffers transitorios y texturas de pases del propio frame de RAGE **ya empaquetados con aliasing real** sobre un heap D3D12 Tier 2 (reduciendo ~1.7 GB virtuales a ~506 MB físicos). **No es basura UMA eliminable**: el juego necesita esos RTs en VRAM para renderizar el frame.
- **Buffers GPU-only y CPU-write-only (`wcheap.rs` + `bufobj.rs`):** ya interceptan parte de `gbuf_create_resource` y `tex_unlock`.

#### Qué sigue inflando `title memory copies` (`639 MB`) y `shared` (`1.0 GB`)
1. **Ventanas sin clasificar (`Shadow::window`, 4 MiB fijos cada una):** cualquier acceso a memoria del título fuera de un `rage_gpu_buffer` registrado o de un `bufobj` crea ventanas de 4 MiB vigiladas por `watch` (`GetWriteWatch`/guards) y copiadas a VRAM o `shared`.
2. **Ring buffers y buffers de `wc_heap` / `coherent` excluidos de `bufobj` (`Out::GpuWrite`, `Out::Api`, `Out::Over`):** `wcheap.rs` solo promueve a GPU-owned (`taken_rings`) **4** funciones creadoras de rings (`0x5D158A0`, `0x22C990`, `0x15E1170`, `0xCBC970`) y **1** `object_ring` (`0xCBBFE0`). Todos los demás buffers creados vía `gbuf_new_rw` (`0x006EBAA0`, **268 callers** en el binario) o `xmem_alloc_gpu_memory` (`0x02474690`, 3 callers: `0x0006DCE2`, `0x0193DF37`, `0x0193E243`) con `bind` mixto o `mem_flags` no clasificados siguen cayendo en `Shadow` espejado + `watch` + readback/snapshot.
3. **Presupuesto de streaming de RAGE desacoplado de DXGI:** `g_mem_stream_pool_budget` (`0x09C3E060`) es una constante de consola; cuando `VRAM` local supera `~6.8 GB`, Windows mueve `~1.0 GB` a `shared` (PCIe Gen4 x8 en RTX 4060 = penalización severa de ancho de banda y `1% low`).

#### Frontera viable de RE en Pilar 1
- **100 % viable (corto plazo):**
  1. Clasificar vía hooks en `gbuf_create_resource` (`0x0006DC20` / thunk `0x04EC54F0`) + `gbuf_new_rw` (`0x006EBAA0`) los buffers **write-once / inmutables** (creados con `init != null`, sin `tex_lock` de escritura posterior ni `readback`) para subirlos una vez por `Copy Queue` a `D3D12_HEAP_TYPE_DEFAULT` (liberando staging tras fence y excluyéndolos de `watch` y de `before` snapshots). **Ganancia estimada:** `-180 a -350 MB` en `title memory copies` y eliminación de `shared` al combinarse con el presupuesto DXGI.
  2. Expandir `taken_rings` / `object_rings` auditando con `diagnostics` (`askwhy` + `bufobj::seen`) los mayores consumidores de `title memory copies`.
- **Inviable / falso ahorro:**
  - `alias pool, shared` (`506 MB`) y `fed graphics heap` (`174 MB`) son memoria de trabajo viva del frame en GPU; no pueden "erradicarse" sin reescribir el render graph de RAGE. Solo pueden optimizarse marginalmente (aliasing más fino o menor resolución interna, que violaría el contrato visual).

---

### Pilar 2 — Bypass Directo de `grcDevice` / `grcContext` (D3D12.X → D3D12 Nativo)

#### Por qué supera a HLE
Un fork HLE solo ve llamadas D3D12.X individuales tras la capa de RAGE. Con RE sobre `grcContext`, conocemos exactamente dónde RAGE abre, llena tablas, hace *kick* y cierra cada fase de render.

#### Frontera real verificada en `game_scarlett_master.exe`
- **Rutas de envío (`enqueue_lists` `0x002A42D0`):** solo tiene **3 llamadores directos** en todo el binario (`0x000573E5` dentro de `gctx_kick_q`, `0x0006079E` dentro de `gctx_end_phase_submit`, y `0x0248480B`).
- **Rutas que SÍ admiten bypass/coalescing sin romper shaders actuales:**
  - **Fusión de *kicks* inter-fase (`gctx_end_phase_submit` `0x00060780` y `gctx_kick_q` `0x00057300`):** hoy RAGE parte el frame en decenas/cientos de command lists por las limitaciones de tamaño de ring buffer de Xbox (`cmdbuf` / páginas transitorias de `0x12780`). Interceptando `gctx_end_phase_submit` / `enqueue_lists` se pueden agrupar listas consecutivas de la misma cola gráfica antes de `ExecuteCommandLists` sin tocar el contrato de descriptores.
  - **Fast-path de `graphics_root_view` (`0x04F80240`, 12 callers) y `sub_140033CC0` (`0x00033CC0`, 2 callers):** ya tienen hooks/parches en `Pieces`; pueden omitir re-búsquedas redundantes cuando el `rage_gpu_buffer` ya es un `Piece` inmutable.
- **Rutas que DEPENDEN estrictamente del Pilar 3 (y NO deben bypassearse antes):**
  - **Bypass completo de `descriptor_table_fill` (`0x04D9EFD0` via `0x04D9EFC7`) y `cctx_descriptor_table_fill_impl` (`0x04EEC8E0` via `0x04EEC8D7`):** los shaders traducidos por `larp-shader` esperan el layout de `SLOT_TABLES` (`t252, space1`) + `SLOT_SHIFTS` (`t253, space1`) + `ResourceDescriptorHeap[]` en orden de consola. Reescribir `grcDevice` completo a root signatures nativas de PC exigiría recompilar todos los `6,519` pipelines (meses de trabajo manual) y **solo ahorraría CPU**, cuando nuestro cuello medido en `larp_cpu_v3.etl` es **GPU 99 %** (`54.3 ms`), no CPU.

---

### Pilar 3 — Shaders Nativos FP32 Limpios para Ada Lovelace (**PRIORIDAD #1 contra `54.3 ms`**)

#### Por qué es el mayor multiplicador real
En una RTX 4060 al `99 %` con `54.3 ms/frame`, el tiempo de GPU está dominado por:
1. **Sobrecarga estructural del DXIL traducido de RDNA2** en los `6,519` pipelines (guardias `fcmp oeq` de `v_mul_legacy_f32`, emulación `med3`/saturate de 32 ops, `IsHelperLane`/`WaveReadLaneFirst` innecesarios, presión de VGPR por vidas largas y `bitcast i32 <-> f32`, y emulación Wave64→2×Wave32).
2. **Traversals de Ray Tracing (`rayquery.rs` + `sites/table.rs`):** **ninguno** de los sitios de `sites/table.rs` inyecta `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`), pese a que `rt.rs` rechaza el 100 % de primitivas procedurales (`Refusal::Procedural`) y todo el TLAS contiene exclusivamente triángulos.
3. **Top 10–15 shaders más pesados en GPU (`-GpuTop`):** reemplazar esos ~10–15 shaders (~35–45 % del frame GPU) con **HLSL SM 6.6 FP32 limpio** compilado por DXC nativo (sin `FastMath` ni `FP16` destructivo) elimina de golpe el 60–80 % del bloat de instrucciones/VGPR en los pases más caros (incluyendo la versión FP32 limpia de `_wip_pair_b` sin el bug de `discard` diferido).

Ver arquitectura completa en [`SHADER_PIPELINE_RE.md`](./SHADER_PIPELINE_RE.md).

---

### Pilar 4 — Descarga de Hardware Dedicado de Xbox (DirectStorage GPU + Audio XMA)

#### Auditoría honesta (cero humo)
1. **DirectStorage (`XCRDAPI.dll` → `crates/larp-hle/src/modules/dstorage.rs`):**
   - `game_scarlett_master.exe` importa únicamente `XCRDAPI.dll!DStorageGetFactory`.
   - Los codecs de compresión de los paquetes de consola son **RFC 1950 `zlib` (`ZLIB = 1`)** y **Xbox propietario `BCPack` (`BCPACK = 0xf << 1`)**.
   - **Realidad técnica:** Windows DirectStorage 1.2 GPU decompression soporta **GDeflate** de fábrica — **NO soporta `zlib` ni `BCPack` nativamente**. Enrutarlo a GPU requeriría escribir un descompresor `BCPack` + `zlib` en Compute Shaders (que además competiría por los mismos SMs de la RTX 4060 que ya está al `99 %`, empeorando los `54.3 ms` durante streaming).
   - **Qué SÍ es viable y útil:** `dstorage.rs` ya tiene un caché en disco de `BCPack` decodificado (`dstorage/store.rs`) y un pool de workers (`available_parallelism()`, 12 hilos en Ryzen 5 5500). Lo único útil aquí es limitar workers de `dstorage` a `4–6` hilos de baja prioridad (`THREAD_PRIORITY_BELOW_NORMAL`) para no robar caché L3 ni causar *stutter* al hilo de render durante streaming.
2. **Audio XMA2 / Opus (`AcpHal.dll` / `xapu.dll` / `chad.dll`):**
   - `game_scarlett_master.exe` usa `AcpHal.dll` (XMA2, decodificado en `larp-formats/src/xma.rs` sobre un hilo dedicado en `audio.rs`), `xapu.dll` (Opus vía `opus_pure` en `apu.rs`, decodificado **síncronamente dentro de `XApuEnqueueCommand`** bajo `Mutex`) y `chad.dll` (`dsp.rs`).
   - **Oportunidad viable:** mover la decodificación de `apu.rs` (Opus) fuera del hilo llamador del juego (o usar un ring asíncrono sin bloquear el lock de audio) + optimizar `xma.rs::Cursor::bit()` (hoy lee bit a bit con división/módulo por bit) a un lector de palabra de 64 bits con tabla de prefijos. Ganancia: menor latencia/cero chasquidos y menos picos de CPU en el hilo de audio (impacto directo en `ms` de GPU = `0 ms`).

---

## 3. Infraestructura de Soporte (Sin Sacrificar Calidad)

| Mejora | Estado actual en `CNF Build` | Impacto real en Ryzen 5 5500 + RTX 4060 8 GB + 16 GB RAM |
|---|---|---|
| **Acoplar presupuesto de streaming de RAGE a DXGI (`QueryVideoMemoryInfo`)** | `cardmem.rs` ya consulta DXGI una vez por frame, pero `g_mem_stream_pool_budget` (`0x09C3E060`) solo se fija estáticamente al inicio (`LARP_TEX_POOL_MB`). | **Alto impacto en `shared` y `1% low`:** ajustar `g_mem_stream_pool_budget` (y/o el recorte de `mips.rs` + presión en `0x098CC2A6`) dinámicamente con histéresis cuando `shared_used > 128 MB` evita que Windows expulse RTs calientes a RAM sin tocar calidad cercana. |
| **Fat LTO + PGO (`x86-64-v3`)** | `[profile.release]` usa `lto = "thin"`, `codegen-units = 1`, `opt-level = 3`. | `+3–6 %` en CPU de `larp.exe` (`-0.5 a -1.0 ms` CPU); útil, pero en `GPU 99 %` no moverá los `54.3 ms` de GPU por sí solo. Riesgo en 16 GB RAM al enlazar `fat` LTO: vigilar pico de memoria de `lld`/MSVC. |
| **Recorte seguro de working set / DXCache** | Sin límite de *working set* tras compilación de PSOs. | Llamar `SetProcessWorkingSetSizeEx` (soft trim, sin forzar paginación de arenas activas) o liberar buffers temporales de compilación DXIL tras `render_phases_create` (`0x1D87EF0`) protege los `16 GB` de RAM frente a paginación del SO. |

---

## 4. Hoja de Ruta Priorizada (Vertical Slices Reversibles)

1. **Vertical Slice #1 (Pilar 3 — DXR + DXIL Bit-Exact):** Inyectar `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`) en todos los sitios verificados de `sites/table.rs` + pase bit-exact en `opt_ext.rs` para eliminar guardias `legacy_mul` y `IsHelperLane`/`UMin` demostrablemente redundantes en FP32. (`LARP_RE_SLICE1=0|1`).
2. **Vertical Slice #2 (Pilar 1 + Infra — Presupuesto DXGI dinámico + Inmutables `gbuf` sin `watch`):** Conectar `cardmem::figures()` (DXGI `shared_used`/`budget`) con histéresis a los límites de presión/streaming y promover buffers write-once (`init != null`, sin `GpuWrite`/`Readback`) en `gbuf_create_resource` fuera de `watch`/`before`. (`LARP_RE_SLICE2=0|1`).
3. **Vertical Slice #3 (Pilar 3 — Reemplazo HLSL FP32 limpio de Top Shaders + PoC `_wip_pair_b`):** Pipeline reproducible de perfilado `-GpuTop` + reescritura **100 % FP32 limpia** (sin `FP16`, sin `FastMath`, sin `discard` diferido) de `d9fcb8a4425fc59b` / `43fc2af1f70920f1` y los Top 3–5 shaders más pesados restantes. (`LARP_RE_SLICE3=0|1`).
