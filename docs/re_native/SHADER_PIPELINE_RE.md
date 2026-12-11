# Auditoría del Pipeline de Shaders y Plan FP32 Limpio para Ada Lovelace

> **Objetivo:** Recortar el máximo número de milisegundos reales de GPU (desde `54.3 ms` en RTX 4060 8 GB) respetando estrictamente el **Contrato de Cero Degradación Visual**: cero `FastMath`, cero `f16native`/`interphigh` en normales/profundidad/MVs y cero trucos de `discard` diferido.

---

## 1. Auditoría del Traductor DXIL Actual (`crates/larp-shader`)

El traductor de `CNF Build` (`lower.rs` → `emit/bitcode/opt.rs` → `emit/bitcode/opt_ext.rs`) convierte GCN/RDNA2 ISA a DXIL SM 6.6 instrucción por instrucción:

### A. Qué optimizaciones exactas YA existen
1. **`emit/bitcode/opt.rs` (siempre bit-exact):**
   - `DEAD` (DCE), `FOLD` (plegado entero e identidades exactas, sin tocar floats), `REUSE` (GVN por dominadores), `FACTS` (propagación de condiciones de rama sobre guardias de carril), `LOADS` (CSE de lecturas intra-bloque) y `FIXED` (CSE de lecturas de tablas inmutables `SLOT_TABLES`/`SLOT_SHIFTS`/`SLOT_STRIDES` entre bloques).
2. **`emit/bitcode/opt_ext.rs` (gated por `LARP_SHADER_OPT_EXT=1`):**
   - **Pases 100 % bit-exact:** `dedup_const_operands`, `dedup_barriers`, `simplify_ext` (identidades algebraicas enteras y `wave32`), `simplify_discard_dead_selects`, `cse_dom_handles`, `coalesce_raw_buffer_loads(false)`, `cse_local`, `dce_ext`, `vgpr_opt_pass`, `sink_cross_block`, `schedule_reduce_live`.
   - **Pases relajados (EXCLUIDOS de nuestro contrato sin pérdida visual):** `relax_legacy_mul` (requiere `fast_math=true`), `relax_fp16_roundtrips` (`fp16=true`), `promote_native_fp16` (`native_fp16=true`).

### B. Impuesto estructural de RDNA2 que todavía penaliza a NVIDIA Ada Lovelace (y es eliminable bit-exact)

| Patrón de consola en el DXIL traducido | Causa en `larp-shader` | Coste en Ada Lovelace (RTX 4060) | Eliminación 100 % FP32 / bit-exact |
|---|---|---|---|
| **1. Falta `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`) en Ray Queries** | `emit/rayquery.rs` (`L124`, `L230`) emite `site.flags` literal desde `emit/sites/table.rs`. Ninguno de los sitios incluye `0x200`, aunque `larp-gpu/src/rt.rs` rechaza 100 % de primitivas procedurales (`Refusal::Procedural`). | El hardware RT Core / shader mantiene ruta de candidatos AABB/procedurales innecesaria en cada `TraceRayInline` / `Proceed`. | **Bit-exact 100 %:** OR con `0x200` (`RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`) en `rayquery.rs` (`ray_query` y `ray_trace`), detrás de flag de escape. **0 diferencia visual** porque el TLAS solo tiene triángulos. |
| **2. Guardias `v_mul_legacy_f32` (`fcmp oeq 0.0` + `select`) sobre constantes finitas no-cero** | RDNA2 `v_mul_legacy_f32(a, b)` devuelve `+0.0` si `b == 0` aunque `a` sea `Inf/NaN`. `lower.rs` emite un `fcmp` + `select` en **cada** multiplicación legacy (ej. `88 fcmp oeq` en un solo shader DoF `456f02b52910aabc`). | Duplica instrucciones ALU y mantiene operandos vivos más tiempo (sube VGPRs y baja ocupación de warps en Ada). | **Bit-exact 100 %:** Cuando uno de los operandos es una constante finita **no cero** (ej. `0.5`, `2.0`, pesos de filtro, constantes de matriz), `legacy_mul(x, K)` **es idéntico bit a bit** a `fmul(x, K)` si `x` no es `0` con `K = Inf/NaN` — y si `K` es finito y `K != 0`, `0 * K = 0` y `NaN/Inf * K = NaN/Inf` en ambos! Eliminar el `fcmp+select` cuando cualquiera de los operandos es constante finita `!= 0` es **matemáticamente bit-exact** (sin `FastMath`). |
| **3. Emulación `v_med3_f32` / `saturate` y `GetDimensions` bit-pack/unpack** | `lower.rs` baja `v_med3_f32(x, 0.0, 1.0)` a una cascada de comparaciones/selects NaN-guarded (~10–32 ops DXIL) en lugar de `dx.op.unary.f32(Saturate)` cuando los operandos son `0.0` y `1.0`. | Bloat de instrucciones en todos los pixel shaders de materiales y post-process. | **Verificable bit-exact:** Plegar patrones canónicos de `clamp(x, 0.0, 1.0)` con manejo NaN equivalente a `dx.op.unary(Saturate)` (DXIL `saturate` en D3D12 define `NaN -> 0.0`, igual que el `min(max(x, 0), 1)` de GCN cuando `0.0` es el segundo argumento). |
| **4. Presión de registros por `bitcast i32 <-> f32` y `UMin` clamps en `SLOT_TABLES`** | `lower.rs` representa todo registro como `i32` y emite `UMin(idx, view_title_limit)` repetidos y `rawBufferLoad` escalares consecutivos sobre `SLOT_TABLES` (`t252`) y CBVs. | Sube la presión de registros en `nvcompiler` (ptxas/SASS) y reduce warps activos por SM (de 48→24 o 16). | Extender `coalesce_raw_buffer_loads` (modo `fast_math=false`) y CSE de `UMin` sobre índices ya acotados en dominadores; mejora directa en los `6,519` pipelines. |
| **5. Emulación Wave64 → 2×Wave32 en compute shaders** | `emit/wave.rs` y `emit/by_hash/half_wave_lds.rs` ya traducen reducciones/prefijos, pero varios compute shaders Wave64 siguen usando `LDS` auxiliar para cruzar mitades de wave en Ada (Wave32 nativo). | Barreras de grupo extra y ocupación limitada por uso de memoria compartida (LDS). | Recompilación nativa HLSL SM 6.6 con `[WaveSize(32)]` en los Top compute shaders de `-GpuTop`. |

---

## 2. Auditoría de `shaders/replace-fast/` y `shaders/_wip_pair_b/`

### A. Los 13 shaders activos en `shaders/replace-fast/`
| Shader | Tipo | Origen / Técnica actual | ¿Cumple Contrato Cero Pérdida Visual? |
|---|---|---|---|
| `1250dc0656b3c091.compute.hlsl` | Compute (`RTShadowTrace32TemporalHQ_Tiled`) | Decompilado + parches puntuales marcados | **Sí** (revisar que no use `FastMath`) |
| `ffd9788ba9fec033.compute.hlsl` | Compute (`RTShadowTrace32TemporalHQ_OneOver2RPP_Tiled`) | Decompilado + parches puntuales | **Sí** |
| `3592426e3e9142d8.compute.hlsl` | Compute (`Primary_GatherVBuffer_WithFar`) | Ray queries nativos DXR (`sites/table.rs`) | **Sí** (candidato a `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`) |
| `6d7fe7745ab9c6d8.compute.hlsl` | Compute (`RaytraceVBuffer_RayBinning_...`) | Decompilado + optimización de binning | **Sí** |
| `b58eb3ca6ee46427.compute.hlsl` | Compute (`IrradianceCache_GatherVBuffer_WithFar`) | Ray queries nativos DXR | **Sí** |
| `f22a76fcb967ee59.compute.hlsl` | Compute (`ScreenProbes_TraceRays_...`) | Ray queries nativos DXR | **Sí** |
| `6871d6e4b3ac9a10.compute.hlsl` | Compute (`CS_TransmissionVolumetrics`) | Nativo Wave64→8×8 limpio | **Sí** |
| `926c46bab3b86bd6.compute.hlsl` | Compute (`CS_TransmissionVolumetricsSubmerged`) | Nativo limpio | **Sí** |
| `a10179ab7eda0dc3.compute.hlsl` | Compute (`CS_TransmissionVolumetrics_VolumePortalsOnly`) | Nativo limpio | **Sí** |
| `3084ebdc38f9b9ec.pixel.hlsl` | Pixel (Depth prepass alpha-test, `0.592 ms/f`) | **SM 6.6 FP32 nativo limpio** (sin FP16) | **Sí — Modelo ideal de referencia** |
| `456f02b52910aabc.pixel.hlsl` | Pixel (DoF bicubic gather, `2.344 ms/f`) | SM 6.6 + **native FP16** | **Revisar:** versión FP32 pura recomendada si aparece banding en DoF |
| `a1f23b1756077215.pixel.hlsl` | Pixel (UI/composite blue-noise dither, `0.233 ms/f`) | SM 6.6 + **native FP16** | **Revisar:** auditar versión FP32 limpia |
| `b4cd8ffc694ed96e.pixel.hlsl` | Pixel (156-tap single-channel blur, `1.296 ms/f`) | SM 6.6 + **native FP16** | **Revisar:** versión FP32 pura (la ganancia viene de eliminar las 156 cadenas de bloat, no de FP16) |

### B. Diagnóstico de `_wip_pair_b/` (`d9fcb8a4425fc59b` & `43fc2af1f70920f1`, `1.343 ms/f` combinados)
Los dos pixel shaders gemelos de G-Buffer de follaje fallaron (parpadeo en vegetación) por combinar **dos riesgos simultáneos**:
1. **Promoción a `half` (`native FP16`)** en el cálculo de normales/TBN/albedo/alpha de follaje.
2. **Diferimiento manual de `discard` + `QuadReadLaneAt` Specular AA**, que altera el flujo de ejecución de píxeles descartados en bordes de hojas bajo alpha-test.

**Prueba de Concepto (PoC) para Vertical Slice #3:** Reconstruir `d9fcb8a4425fc59b` y `43fc2af1f70920f1` en **100 % FP32 limpio** (`-enable-16bit-types` desactivado, sin `FastMath`, preservando el punto exacto de `clip()`/`discard` del shader original y eliminando únicamente las guardias `legacy_mul` y decodificaciones redundantes de GCN). Si el PoC elimina el parpadeo y ahorra `~0.5–0.8 ms/f`, valida la plantilla para los Top 10–15 shaders restantes.

---

## 3. Flujo Automatizado de Perfilado y Recompilación Nativa (Top 10–15 GPU Shaders)

1. **Captura objetiva de `ms` por shader:** lanzar con `-GpuTop` (en perfil `diag` o `LARP_GPU_TIMING=1`) en la escena de calle densa de `54.3 ms` y exportar la tabla ordenada por `ms/frame` (excluyendo shaders ya cubiertos en `replace-fast/`).
2. **Extracción y desensamblado DXIL/IR:** para cada shader del Top 10–15, volcar su DXIL traducido (`larp.exe` / `larp-diag.exe`) e inspeccionar:
   - Conteo de instrucciones DXIL, `fcmp oeq` (legacy mul), `rawBufferLoad`, `Sample*`, `RayQuery` y tamaño de registros estimados.
   - Semántica de entrada/salida exacta (`PSIn`/`PSOut` o `numthreads`/`UAVs`).
3. **Generación de reemplazo HLSL SM 6.6 FP32 limpio:**
   - Compilar con **DXC** (`-T ps_6_6` / `-T cs_6_6`, **`-Gis` IEEE strictness**, **sin `-enable-16bit-types`**, **sin fast-math**).
   - Preservar exactamente el contrato de descriptores (`t_tables : register(t252, space1)`, `t_shifts : register(t253, space1)`, `UserData : register(b0, space0)`).
4. **Compuerta de verificación visual y numérica:**
   - Validar con `cargo test -p larp-shader` y validación del corpus (`refused=0`).
   - Captura A/B de frame en la misma posición de cámara (`LARP_CAPTURE`) comprobando PSNR / diff visual = 0 artefactos antes de promover a `dist/shader-replace-fast/`.
