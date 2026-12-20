# Design: Chunked oneDNN `gemm_gqa` Flash Attention for SYCL (Inkling 2)

Target branch: `faster-q4-prefill` (base `94de01247`).
Related audit: `docs/development/inkling2-sycl-q4-prefill-audit.md` (Item #2).

## 1. Goals and Motivation

After `94de01247` (split-K start-at-1, hash/LRU DNNL cache, native `q4_0` TILE), Inkling 2 Mini (`Inkling-2-Mini-UD-IQ1_S.gguf`, `H=24`, `Hkv=8`, `rep=3`, `D=128`) on Intel Iris Xe 80 EU measures:

- `pp1024`: `-fa on -ctk q4_0 -ctv q4_0` **48.4 t/s** vs `-fa off` (F16) **58.7 t/s** (-17.5%)
- `pp2048` (`-ub 1024`): **42.2 t/s** vs **57.2 t/s** (-26.2%)
- `pp2048 -ub 2048`: **46.8 t/s** vs **62.3 t/s** (-24.9%)
- `pp4096` (`-ub 1024`): **~37.8 t/s** (`-fa off` memory-bound / OOM-prone at longer contexts)

Why `-fa on` lags `-fa off` despite attention being only 6.4% of `pp1024` FLOPs:
1. Inkling 2 has **per-token attention sinks** (`dst->src[4]`) and **per-head relative-position bias** (`dst->src[6..9]`), so both oneDNN Graph SDPA (`fattn-onednn.cpp:102-108`) and MKL FA (`fattn.cpp:173-176`) reject it.
2. It falls back to scalar SIMT `flash_attn_tile` (`WARP_32_SIZE=32`, `cols_per_block=6`, `cpw=1`, ~100 GFLOPS). Wider tiles (`cols=12`) and inner-loop micro-edits regressed due to Gen12 Xe-LP GRF spilling under SIMD32.
3. `-fa off` runs `DnnlGemmWrapper::gemm_gqa` (`gemm.hpp:105-185`) for all 8 KV heads x 3 Q heads in a single async 4D primitive, which is why it reaches 58.7-62.3 t/s, but it materializes the full `n_q x n_kv` score matrix and per-head relbias mask (OOMing at long contexts) and cannot run quantized V.

**Goal**: Build a chunked Flash Attention path using `DnnlGemmWrapper::gemm_gqa` + a fused SYCL relbias/sink/online-softmax kernel + per-chunk `q4_0`/F16 KV staging. This gives:
- oneDNN GEMM throughput on attention (matching or slightly beating `-fa off` at `pp512`-`pp2048`, and 2x-3x+ faster than TILE at `16K-64K`),
- bounded scratch memory independent of `n_kv` (`O(n_q * D + Q_TILE * KV_CHUNK)`, preserving the 65K `SYCL0 compute` footprint),
- native support for `q4_0` (and `q8_0`/F16) KV caches, folded Inkling 2 relbias, and per-token sinks,
- zero host syncs in the steady-state per-layer loop.

## 2. Prerequisite Correctness Fix: Per-Token `sinks` in `FLASH_ATTN_EXT`

Inkling 2 is the only model in `llama.cpp` that projects attention sinks per token (`src/models/inkling2.cpp:409`):
- `sinks = build_lora_mm(layer.attn_sink_proj, inputs[0])` -> shape **`[n_head, n_tokens]`** (`[24, n_q]`), F32.
- `-fa off` (`ggml/src/ggml-sycl/softmax.cpp:48-58,523-530`) handles 2D sinks via `sink_mode = 1`: `sinks[head * snb0 + token * snb1]`.
- `-fa on` (`ggml/src/ggml-sycl/fattn-tile.hpp:1153-1158`) currently reads `((const float *) sinks)[head0 + jc % ncols2]`, giving every token `j > 0` token 0's sink value. This explains the F16 `-fa on` PPL regression (`3.6593` vs `-fa off` `3.4485`).

**Fix (Phase 0, independent of chunked FA)**:
- Pass `sink_s1 = (sinks && sinks->ne[1] > 1) ? sinks->nb[1] / sizeof(float) : 0` (and `sink_s2` for multi-stream if `ne[2] > 1`) into `flash_attn_tile` (and into the new chunked FA kernel).
- Index `sinks[head + token * sink_s1]` so both 1D `[n_head]` and 2D `[n_head, n_tokens]` sinks work identically to `softmax.cpp`.
- Note: check `fattn-vec.hpp` too if multi-token (`ne[1] == 2`) ever uses VEC with sinks.

## 3. Architecture of Chunked oneDNN `gemm_gqa` FA

### 3.1 Eligibility and Dispatch (`fattn.cpp`)

Add `BEST_FATTN_KERNEL_ONEDNN_CHUNKED` (or dispatch directly inside `ggml_sycl_flash_attn_ext_impl`) in `ggml/src/ggml-sycl/fattn.cpp` when:
- `GGML_SYCL_DNNL` is enabled and `ggml_sycl_dnnl_has_optimized_gemm(device)` is true,
- env kill-switch `GGML_SYCL_FA_ONEDNN_CHUNKED != 0` (default enabled),
- `Q->ne[1] >= 32` (prefill; decode `ne[1] < 32` stays on VEC/TILE),
- `Q->ne[3] == 1` (single stream; multi-batch can loop `ib` later),
- `K->ne[0] == V->ne[0]` and `K->ne[0] % 32 == 0` (`D = 128` for Inkling 2),
- `Q->ne[2] % K->ne[2] == 0` with `gqa_ratio >= 1` (`rep = 3` for Inkling 2),
- `dst->src[5] == nullptr` (no sparse `kv_rows`),
- `K->type` and `V->type` in `{F16, Q4_0, Q8_0}` (start with `F16` and `Q4_0`, matching Inkling 2),
- `max_bias == 0.0f` and `logit_softcap == 0.0f` (can add softcap trivially in softmax if needed),
- triggered whenever either `dst->src[6] != nullptr` (folded Inkling 2 relbias) OR `sinks != nullptr` OR `(mask && mask->ne[2] > 1)` (cases that oneDNN Graph SDPA rejects).

Memory reservation (`ggml_sycl_fattn_get_extra` in `fattn.cpp:512-565`):
- Include `ggml_sycl_fattn_onednn_chunked_supported(dst)` in the no-full-KV-staging predicate so `SYCL0 compute` does NOT reserve full-context F16 K/V buffers.
- Allocate the small fixed-size chunk buffers from `ctx.pool()`, reused across all 48 layers.

### 3.2 Tiling Parameters and Memory Footprint

Default tile sizes (overridable via `GGML_SYCL_FA_CHUNK_KV` and `GGML_SYCL_FA_CHUNK_Q`):
- `KV_CHUNK = 512` (or `min(n_kv, 512)`; also benchmark `1024` for `pp1024` single-chunk comparison)
- `Q_TILE = 256` (also benchmark `128` for L3 residency of `KQ_f32`)

Scratch pool footprint for Inkling 2 (`H=24`, `Hkv=8`, `rep=3`, `D=128`, `n_q=1024`):

| Buffer | Shape / Type | `Q_TILE=256, KV_CHUNK=512` | `Q_TILE=128, KV_CHUNK=512` |
| :--- | :--- | ---: | ---: |
| `Q_f16` | `[H, n_q, D]` F16 | 6.0 MiB | 6.0 MiB |
| `K_chunk_f16` | `[Hkv, KV_CHUNK, D]` F16 | 1.0 MiB | 1.0 MiB |
| `V_chunk_f16` | `[Hkv, KV_CHUNK, D]` F16 | 1.0 MiB | 1.0 MiB |
| `KQ_f32` | `[H, Q_TILE, KV_CHUNK]` F32 | 12.0 MiB | 6.0 MiB |
| `S_f16` | `[H, Q_TILE, KV_CHUNK]` F16 | 6.0 MiB | 3.0 MiB |
| `O_chunk_f32` | `[H, Q_TILE, D]` F32 | 3.0 MiB | 1.5 MiB |
| `O_accum_f32` | `[H, n_q, D]` F32 (only if multi-chunk) | 12.0 MiB | 12.0 MiB |
| `row_max`, `row_sum`, `rescale` | `[H, n_q]` + `[H, Q_TILE]` F32 | 0.2 MiB | 0.2 MiB |
| **Total peak pool** | **Independent of `n_kv` (1K..64K)** | **~41 MiB** (~29 MiB 1-chunk) | **~31 MiB** (~19 MiB 1-chunk) |

Note: If we use **outer `q0`, inner `kv0`** when `n_kv <= 2048` (or always keep `O_accum_f32` sized `[H, Q_TILE, D]` = **1.5-3.0 MiB** instead of `[H, n_q, D]`), total peak drops to **~21-32 MiB**; see section 3.4 for the loop-order trade-off.

### 3.3 Exact Tensor Layouts and `DnnlGemmWrapper::gemm_gqa` Strides

`DnnlGemmWrapper::gemm_gqa` (`gemm.hpp:118-131`) executes:
- `A`: `{Hkv, 1, m, k}` with strides `{stra2, 0, stra1, stra0}`
- `B`: `{Hkv, rep, k, n}` with strides `{rep * strb2, strb2, strb0, strb1}`
- `C`: `{Hkv, rep, m, n}` with strides `{rep * m * n, m * n, 1, m}`

#### Step 1: Pack `Q` once per layer (`pack_q_f16_kernel`)
- Input: `Q` (`[D, n_q, H]`, F32, strided `nb01 = H*D*4`, `nb02 = D*4`).
- Output: `Q_f16` (`[Hkv, rep, n_q, D]`, F16, contiguous).
- Vectorized `float4` loads -> `* kq_scale` -> `half4` stores.
- Slice for tile `[q0, q0 + q_rows)` is simply `Q_f16 + q0 * D` with `strb2 = n_q * D` (zero re-packing per tile).

#### Step 2: Per-chunk `K` and `V` staging (`stage_kv_chunk_kernel`)
- Input: `K`, `V` (`[D, n_kv, Hkv]`, `Q4_0` or `F16`, interleaved `nb11 = Hkv * row_bytes`, `nb12 = row_bytes`).
- Output:
  - `K_chunk_f16`: head-major contiguous `[Hkv, this_chunk, D]` F16 (`elem(hkv, kv, d) = (hkv * this_chunk + kv) * D + d`).
  - `V_chunk_f16`: head-major contiguous `[Hkv, this_chunk, D]` F16 (or transposed `[Hkv, D, this_chunk]` if oneDNN benchmarks faster with unit-stride K on GEMM 2; A/B test both!).
- For `Q4_0`: reuse the vectorized 8-element-per-thread nibble decode (`half2` / `half8` SLM/global store) directly into head-major F16 so consecutive tokens within a head are contiguous (`256B` stride instead of `2048B`).

#### Step 3: GEMM 1 (`KQ = K_chunk^T @ Q_tile`)
Call `DnnlGemmWrapper::gemm_gqa`:
- `m = this_chunk`, `n = q_rows`, `k = D`
- `a = K_chunk_f16`: `stra0 = 1`, `stra1 = D`, `stra2 = this_chunk * D`
- `b = Q_f16 + q0 * D`: `strb0 = 1`, `strb1 = D`, `strb2 = n_q * D`
- `c = KQ_f32`: output element `(h, t, kv)` is at `((h * q_rows + t) * this_chunk) + kv` -> **every `(head, token)` score row is contiguous along `kv`!**

#### Step 4: Fused Folded-Relbias + Mask + Per-Token Sink + Online Softmax (`chunk_softmax_kernel`)
Operates on `KQ_f32[H, q_rows, this_chunk]` -> writes `S_f16[H, q_rows, this_chunk]` + updates `row_max[H, n_q]`, `row_sum[H, n_q]`, `rescale[H, q_rows]`.

Work-group mapping (reusing the head-sharing idea from `inkling2_relbias_heads_kernel`):
- **One work-group per `(token t in 0..q_rows, gqa_group g in 0..Hkv)`** (or `WG = 128` / `256` processing `rep = 3` heads together; can also test 6 heads = 2 GQA groups per WG):
  1. **Load `raw_mask` and `pos` once** for `(q0 + t, kv0..kv0 + this_chunk)` across the WG (`512 * 2B + 512 * 4B = 3 KiB` in SLM or registers).
  2. **Early exit for all-`-inf` row**: if every `raw_mask[kv]` in this chunk is `-inf`, write zeros to `S_f16` (if not skipped at chunk level) and set `rescale = 1.0f`.
  3. **Cache `Rcur` for the 3 heads** (`3 * 16 = 48` floats in registers or SLM = 192B).
  4. **Load `bias.tab[off, 0..15]` once per valid `kv` position** (skipping `-inf` positions!) and dot against all 3 heads' `Rcur` -> add `KQ_f32[h, t, kv] + raw_mask[kv]` (matching the F16 rounding of `sum + raw` if desired for numerical parity with `fattn-tile.hpp`, or exact F32 matching `-fa off` - test PPL both ways!).
  5. **Keep per-head chunk scores in SLM** (`3 * 512 * 4B = 6 KiB`, well within 64 KiB SLM) so pass 2 (`exp` and store `S_f16`) does zero global re-reads of `KQ_f32`, `pos`, `raw_mask`, or `tab`!
  6. **Online softmax + per-token sink update** (per head `h` in the group):
     - Reduce `chunk_max` across WG (`warp_reduce_max` + SLM).
     - On the tile's **first active chunk** (`is_first_chunk`):
       - If `sinks`: `old_max = sinks[h + (q0 + t) * sink_s1]`, `old_sum = 1.0f`.
       - Else: `old_max = -INFINITY`, `old_sum = 0.0f`.
     - Else: load `old_max = row_max[h, q0 + t]`, `old_sum = row_sum[h, q0 + t]`.
     - `new_max = fmax(old_max, chunk_max)`.
     - `rscale = (old_sum == 0.0f) ? 0.0f : native::exp(old_max - new_max)`.
     - Pass 2 over SLM scores: `p = isinf(s) ? 0.0f : native::exp(s - new_max)`, accumulate `chunk_sum`.
     - `new_sum = old_sum * rscale + chunk_sum`.
     - **Single-chunk fast path** (`is_first_chunk && is_last_chunk`): multiply `p` by `1.0f / new_sum` inline before vectorized `half4` store to `S_f16`!
     - **Multi-chunk path**: store unnormalized `p` to `S_f16`, write `row_max = new_max`, `row_sum = new_sum`, `rescale[h, t] = rscale`.
- Also support non-folded per-head or broadcast F16 `mask` (`dst->src[3]`) cleanly in the same kernel via `if constexpr (has_folded_bias)` so `-fa on` with `GGML_SYCL_INKLING2_FA_BIAS=0` works too.

#### Step 5: GEMM 2 (`O_chunk = V_chunk @ S_f16`)
Call `DnnlGemmWrapper::gemm_gqa`:
- `m = D`, `n = q_rows`, `k = this_chunk`
- `a = V_chunk_f16`:
  - if stored `[Hkv, this_chunk, D]`: `stra0 = D`, `stra1 = 1`, `stra2 = this_chunk * D`
  - if transposed during staging to `[Hkv, D, this_chunk]`: `stra0 = 1`, `stra1 = this_chunk`, `stra2 = D * this_chunk`
- `b = S_f16`: `strb0 = 1`, `strb1 = this_chunk`, `strb2 = q_rows * this_chunk`
- `c = O_chunk_f32`: output element `(h, t, d)` is at `((h * q_rows + t) * D) + d` -> contiguous along `D = 128`.

#### Step 6: Accumulate, Normalize, and Scatter to `dst` (`accum_out_kernel`)
- **Single-chunk tile**: `O_chunk_f32` is already normalized! One vectorized `float4` transpose kernel writes `dst[((q0 + t) * H + h) * D + d] = O_chunk_f32[(h * q_rows + t) * D + d]`.
- **Multi-chunk tile**:
  - First active chunk: `O_accum[h, q0 + t, d] = O_chunk[h, t, d]`.
  - Middle active chunks: `O_accum[h, q0 + t, d] = O_accum[h, q0 + t, d] * rescale[h, t] + O_chunk[h, t, d]`.
  - Last active chunk: fuse `val = (O_accum * rescale + O_chunk) * (1.0f / row_sum[h, q0 + t])` and write directly to `dst[((q0 + t) * H + h) * D + d]` (eliminating a separate finalize kernel).

### 3.4 Loop Order and Zero-Sync Causal/SWA Chunk Skipping

**Loop order**:
- **Outer `kv0`, inner `q0`** guarantees every `q4_0` K/V chunk is read and dequantized **exactly once** per layer (critical at 16K-64K where K/V reads are large).
- Each `q0` tile tracks its own `first_chunk` and `last_chunk` index from the chunk activity table.

**Chunk activity table (`chunk_active[n_q_tiles][n_kv_chunks]`)**:
- Never hardcode `kv_max = q0 + Q_TILE` (breaks multi-sequence PPL batches, SWA windows, and shifted KV continuations).
- Instead, scan `raw_mask` (`[n_kv, n_q]` F16) with a tiny GPU kernel that outputs `uint8_t active[n_q_tiles * n_kv_chunks]` (1 byte per `(q0, kv0)` tile pair: `0` if every element in the sub-rectangle is `-inf`, else `1`; at 64K/ub1024 that is only `4 * 128 = 512 bytes`).
- **Amortize the readback to 2 tiny syncs per ubatch (not 48)**:
  - All 48 Inkling 2 layers share only **two** `raw_mask` input tensors per ubatch (`self_attn_mask.raw` for full attention, `self_attn_mask_swa.raw` for SWA).
  - Cache the host `active` table inside `ggml_backend_sycl_context` keyed by the mask pointer/data/buffer/shape/tile config and a per-compute generation counter incremented and cleared at the start of `ggml_backend_sycl_graph_compute_impl`.
  - Result: layers 1..47 do **zero** host syncs and skip every masked causal upper-triangle chunk (~35-40% fewer GEMM FLOPs at `pp1024`) AND every out-of-window SWA chunk (98% fewer chunks at 64K for SWA layers!).

## 4. Phased Implementation Plan

1. **Phase 0 - Per-token `sinks` fix in `fattn-tile.hpp` (~25 LOC)**
   - Fix `sinks` indexing in `fattn-tile.hpp` (`sinks[head + j * sink_s1]`).
   - Verify `-fa on` F16 and `q4_0` PPL drop to match `-fa off` (~3.45 F16, closer `q4_0`), and greedy completion matches `-fa off`.
2. **Phase 1 - Core `fattn-onednn-chunked.cpp` without mask skipping (~350-450 LOC)**
   - Implement `pack_q_f16`, `stage_kv_chunk` (F16 + `q4_0`), `gemm_gqa` KQ/VKQ, fused relbias + per-token sink + online softmax, and `accum_out` with single-chunk fast path.
   - Wire into `fattn.cpp` behind `GGML_SYCL_FA_ONEDNN_CHUNKED` (default on) + `ggml_sycl_fattn_get_extra` no-full-staging.
   - Benchmark `KV_CHUNK = 512` vs `1024`, `Q_TILE = 128` vs `256`, and transposed vs non-transposed `V_chunk_f16`.
3. **Phase 2 - Cached `raw_mask` chunk-skipping table (~80-120 LOC)**
   - Add GPU `scan_mask_chunks_kernel` + per-compute cache in `ggml_backend_sycl_context`.
   - Verify multi-sequence batches (`llama-perplexity` with multiple seqs), causal prefill (`pp128..pp4096`), and SWA long-context (`16K-64K`) skip cleanly with exact outputs.
4. **Phase 3 - Optional polish**
   - Test if oneDNN `gemm_gqa` accepts strided interleaved `C` (`{rep*D, D, 1, H*D}`) to eliminate the final single-chunk transpose copy into `dst`.
   - Extend `stage_kv_chunk` to `Q8_0` KV cache (`-ctk q8_0 -ctv q8_0`).

## 5. Files Touched

- **New**:
  - `ggml/src/ggml-sycl/fattn-onednn-chunked.hpp`
  - `ggml/src/ggml-sycl/fattn-onednn-chunked.cpp`
- **Modified**:
  - `ggml/src/ggml-sycl/fattn.cpp` + `fattn.hpp` (dispatch, sync/oneDNN flags, extra scratch)
  - `ggml/src/ggml-sycl/fattn-common.hpp` + `fattn-tile.hpp` + `fattn-vec.hpp` (Phase 0 per-token `sinks` fix)
  - `ggml/src/ggml-cpu/ops.cpp` (CPU `flash_attn_ext` 2-D sink reference fix)
  - `ggml/src/ggml-sycl/common.hpp` (Phase 2 cached chunk-active table + compute generation counter)
  - `ggml/src/ggml-sycl/ggml-sycl.cpp` (env knobs + generation bump in graph compute)
  - `tests/test-backend-ops.cpp` (`sinks_2d=1` cases)

## 6. Validation Criteria

- **Correctness**:
  - `test-backend-ops test -o FLASH_ATTN_EXT` passes (covers F16, Q4_0, broadcast/per-head masks, sinks, non-causal and causal shapes).
  - Paired logits / max-abs-diff check on Inkling 2 (`pp128`, `pp512`, `pp1024`) comparing `GGML_SYCL_FA_ONEDNN_CHUNKED=1` vs `-fa off` (F16) and vs `GGML_SYCL_FA_ONEDNN_CHUNKED=0` (`q4_0` TILE with Phase 0 sink fix).
  - One-chunk PPL (`docs/development/ppl.txt`, `-c 256 --chunks 1`) matches `-fa off` (~3.45 for F16) and improves over pre-fix `q4_0` (`3.74-3.82`).
  - Multi-turn `llama-cli --jinja` (prefill -> CPU decode -> second prefill) and greedy completion check (`What is the capital of France?`).
- **Performance & Memory** (paired `-r 3` runs on `Inkling-2-Mini-UD-IQ1_S.gguf`, hybrid enabled):
  - `pp1024` `q4_0` `-fa on`: target **~58-61 t/s** (vs 48.4 t/s baseline).
  - `pp2048` / `pp2048 -ub 2048`: target **~56-59 / ~61-65 t/s** (vs 42.2 / 46.8 t/s baseline).
  - `pp4096`: target **~52-56 t/s** (vs ~37.8 t/s baseline).
  - `65K` memory check (`-p 65536 -ub 1024`): `SYCL0 compute` remains near **~660 MiB** (no regression back to 841 MiB).

## 7. Implementation Status (2026-12-19)

Implemented and committed as `c88c42717` (base `94de01247`):

- **Phase 0**: `fattn-common.hpp` now carries sink shapes/strides and a shared `fattn_sink_value` helper; `fattn-tile.hpp` uses the real token index and `fattn-vec.hpp` uses `ic0 + j` with an out-of-range guard. The CPU `flash_attn_ext` reference had the same 1D-only sink indexing, so `ggml/src/ggml-cpu/ops.cpp` received the same helper. Sink indexing uses independent head/token/stream strides (broadcast dims use stride 0), including flat `[H, n_q * n_stream]` stream-major sinks; the softmax op used by `-fa off` handles the same flat layout. `ggml_flash_attn_ext_add_sinks` and SYCL dispatch reject malformed sink shapes, and DPAS accepts only 1-D sinks. New `sinks_2d=1` backend tests cover F16, q4_0, q8_0, multi-token TILE, VEC (`Q=2`), 1024-token Q, single-head multi-stream, 2-D sinks broadcast across streams, and flat stream-major sinks.
- **Phase 1**: added `ggml/src/ggml-sycl/fattn-onednn-chunked.hpp/.cpp`. It packs Q once, stages F16/q4_0/q8_0 KV per chunk into head-major contiguous `[Hkv, chunk, D]` F16 (accepting interleaved or head-major input strides; matching K/V types use a fused pair kernel and q4_0/q8_0 decode one full block per work-item), runs `gemm_gqa` for KQ and PV, fuses folded relbias + per-token sinks + online softmax, accumulates partial output directly into `dst`, and zeroes inactive Q tiles. There is no separate `O_accum_f32` buffer. The folded Inkling path (`rep == 3`, `n_rel == 16`) has a vectorized SLM/float4 dot path. Scratch is reserved in `ggml_sycl_fattn_extra`: at the defaults and `n_q = 1024` it is about 29.2 MiB (`Q_f16` 6, K/V staging 2, `KQ` 12, `S` 6, `O_chunk` 3, state/rescale 0.2), and the chunked path reserves only that chunk scratch (no full-context TILE/oneDNN K/V staging), so the 65K `SYCL0 compute` peak stays at 660.16 MiB. Env knobs: `GGML_SYCL_FA_ONEDNN_CHUNKED` (default 1), `GGML_SYCL_FA_CHUNK_KV` (default 512, clamped and rounded to 32), `GGML_SYCL_FA_CHUNK_Q` (default 256, clamped 1..1024).
- **Actual dispatch gate**: oneDNN optimized GEMM available on the target device and `GGML_SYCL_FA_ONEDNN_CHUNKED` on; `dst->src[5] == nullptr`; Q F32 with `D == 128`, `n_q >= 32`, single stream; K/V `D == 128`, equal `n_kv` and `Hkv`, single stream, type F16/q4_0/q8_0 with aligned block strides; GQA `rep = 1..8`; total softmax SLM (`scores` + `cur_slm` + `cur4_slm` + reduction) `<= 32 KiB`; `max_bias == 0` and `logit_softcap == 0`; one of folded relbias (`src[6]`), sinks (`src[4]`), or per-head F16 mask (`mask->ne[2] > 1`). Folded tensors and non-folded masks must be contiguous with matching shapes; sinks must be F32 with `ne[0] == H`, `ne[1] == 1 || ne[1] == n_q`, `ne[2] == 1`, `ne[3] == 1`, and float-aligned strides. Ineligible nodes fall through to the existing dispatch. The gathered `kv_rows` path disables chunked dispatch because its allocation sees the original `src[5]`.
- **Phase 2**: `scan_mask_chunks_kernel` computes a per-tile active table on device; the host table (up to 32 entries) is cached per mask tensor/data/buffer/shape/tile config. `ggml_backend_sycl_graph_compute_impl` increments the generation and clears the cache at the start of every split graph compute, so reused and rebuilt graphs cannot reuse stale mask activity entries. Within one split graph the layers share the scan. Per-head (`mask->ne[2] > 1`) masks skip the table and stay on the full path; `get_chunk_active` also returns null for non-broadcast masks.
- **Phase 3**: q8_0 KV staging is implemented and exercised by the `sinks_2d=1` backend test. Model-level PPL was run for F16 and q4_0 only, not q8_0. The optional strided interleaved C output experiment was not run or adopted: multi-chunk accumulation still needs the `O_chunk`/rescale pass, and the single-chunk `accum_out` cost is small (`0.4 ms` per tile in the debug profile).

Validation:

- `test-backend-ops test -o FLASH_ATTN_EXT -b SYCL0 -p 'sinks_2d=1'`: 10/10 passed, also with `GGML_SYCL_FA_CHUNK_KV=96` (tail chunks); the earlier 6-case run with `CHUNK_Q=128, CHUNK_KV=128` covered multi-Q/multi-KV tiles.
- Folded chunked vs TILE `pp1024` r1 first-64-float diagnostics: relative RMS `0.00015` to `0.001` (max abs `0.003`); non-folded (`GGML_SYCL_INKLING2_FA_BIAS=0`) chunked vs TILE: relative RMS `0.00015` to `0.0013`.
- One-chunk PPL after the sink fix (chunked enabled vs TILE with `GGML_SYCL_FA_ONEDNN_CHUNKED=0`): F16 `-fa on` chunked `3.4375` vs TILE `3.4403`; q4_0 chunked `3.4775` vs TILE `3.4633` (pre-fix historical F16/q4_0: `3.6593`/`3.8178`). These PPL logs do not include the dispatch line; separate `GGML_SYCL_MKL_FA_DEBUG=1 -lv 5` q4_0 PPL at `-c 64 --chunks 1 -b 64` logged `ONEDNN_CHUNKED` for all 48 layer calls (`/tmp/opencode/ppl64_lv5.err`), and the pp1024 diagnostics logged `ONEDNN_CHUNKED`/`TILE`. Multi-chunk PPL (`--chunks 2 -c 256`, F16, default batch `n_seq=2`): `-fa on` `[1]3.4334,[2]6.5369` vs `-fa off` `[1]3.4694,[2]6.5805` after the cache and sink fixes.
- Hybrid `llama-bench` refresh at build `94de01247 (12834)`: q4_0 `-fa on -ctk q4_0 -ctv q4_0` `-r 3` prefill was `pp512` `47.32`, `pp1024` `57.66`, `pp2048` `56.21`, `pp2048 -ub 2048` `63.28` t/s (`pp4096` r1 `54.36`); F16 `-fa on` `-r 3` was `pp512` `46.00`, `pp1024` `55.77`, `pp2048` `56.88`, `pp2048 -ub 2048` `64.61` t/s. Baseline tables were q4_0 `41.6`/`48.4`/`42.2`/`46.8` and F16 `41.0`/`47.6`/`41.1`/`44.8`, against F16 `-fa off` `48.6`/`58.7`/`57.2`/`62.3`.
- 65K q4_0 `-fa on` stopped-before-timing memory unchanged: `SYCL0 compute` `660.16` MiB, `SYCL_Host compute` `414.04` MiB, total `10362.49` MiB. 65K q8_0 `-fa on` stopped-before-timing now also reports `SYCL0 compute` `660.16` MiB (`SYCL0_shared context` `2487.11` MiB, total `10954.49` MiB), with no full-context F16 K/V staging reservation.
- Multi-ubatch PPL on `docs/development/inkling2-streaming.md` (`-c 2048 --chunks 1 -b 2048 -ub 1024`, F16): `-fa on` `6.2784` vs `-fa off` `6.2774`.
- Multi-turn `llama-cli --jinja -fa on --temp 0` completed two user turns and `/exit` with coherent reasoning/output (`/tmp/opencode/verify_mt_faon.out`).

Validation gaps not covered by this pass: no full paired logits/max-abs comparison at pp128/pp512/pp1024 against `-fa off` or TILE (only the first-64-output diagnostics), no deterministic greedy A/B against `-fa off`, no other-text PPL, and no q8_0 model PPL. Remaining optional scope: F16 KV direct-binding instead of chunk staging, strided C output, and scanning per-head masks instead of disabling skipping for them.

## 8. Latent Sparse FA Interaction (audit)

See `docs/development/inkling2-sycl-fattn-sparse-report.md`. `fattn-sparse` re-dispatches `dst_g` through `ggml_sycl_flash_attn_ext` with chunked FA still allowed. This cannot combine with chunked FA today on any model: `GGML_SYCL_SPARSE_FA` defaults to 0, `sparse_fa_applicable` requires `Q->ne[1] == 1`, and chunked FA requires `Q->ne[1] >= 32`. Inkling 2 does not set `n_kv_max`, so it never enters the sparse path; the other models that set `n_kv_max` (DeepSeek 4 / 4.1, Kimi K3.1, GLM5-next, Qwen4exp) do not use the folded `src[6]` relbias. If sparse FA is extended to multi-token `Q->ne[1] >= 32`, the gathered `dst_g` can flip `chunked_supported` relative to allocation, causing a scratch OOB write and mask-cache aliasing, unless the sparse re-dispatch passes `allow_chunked = false` (for example `ggml_sycl_flash_attn_ext_impl(ctx, &dst_g, false)`). Rejecting `op_params[4] != 0` alone is not enough because `fattn-sparse.cpp` clears it on `dst_g`. Other sparse audit items (folded relbias guard and mask/K/V stride alignment guards) are defensive today: mask contiguity is asserted at graph build and standard KV-cache strides stay aligned.
