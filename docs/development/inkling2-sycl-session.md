# Inkling 2 SYCL session, 2026-12-11/19

This note records the session and follow-up passes: it started with the
350 GFLOPS audit and covers the SIMT fused expert GEMM, the vectorized B stage,
the N-based dispatch, the down fused path, the vectorized dot/glue/pack/SiTU
kernels, the env-gated half2 A decode, the elementwise/softmax vectorization,
the attention-bias and L2-clip folds, the fusion audit (the GLU is already
fused, the CTRL_NORM matcher is dead, the down + weighted sum is fused), and
the later attention/glue pass. The code details are in `inkling2-sycl.md`; the historical GEMM audit
is in `inkling2-sycl-gemm-audit.md`. This file is the session state, the
measurements, and the remaining work. Updated 2026-12-16 for the phase/cache
cleanups (`f471b5924`, `182b8b6ec`), README hybrid benchmark refresh
(`070a90b73`), the OpenMP main-thread affinity restore (`718c96ecf`), the docs
audits (`26c335580`, `3f6b0b0fd`), the hybrid decode CPU default-on change
(`9f225d657`), the CPU Inkling2 fusion overlap fix (`6caa0b1c9`), and the
multi-turn/quantized-PPL docs (`8b1c53eb0`, `2f74b3593`). Updated
2026-12-17 for the SYCL relbias no-alloc pass (`0d4dfd9f0`), FA bias fold
(`4136ae894`), TILE bias throughput fix (`fa1803724`), and README benchmark
refresh (`eb38046ad`, build `fa1803724 (12830)`). Updated
2026-12-19 for the chunked oneDNN FA pass (`c88c42717`, build stamp
`94de01247 (12834)`). Updated 2026-12-15 for the hybrid pass and the
short-prefill/header fix. Updated 2026-12-14: the MoE down
projection is the default fused route. Later commits add the Q8_0 MMID staging
fix (`7a2fed4f3`), the opt-in gate_up K-slice (`3194e287a`), its check
(`f339f9823`), and the audit follow-up (`49549bdd2`). The post-head trial pass
after `881f5e3eb` (`722a43d4c`) adds the gate_up F16 activation cache and the
compact SITU and MoE epilogue folds (including the gate_up per-expert scale
MUL), and records the rejected 64-row tile, K-split and float B pack below.
The later gate_up cache-locality pass (`4969c2a5a`) makes K-slice default with
F32/F16 src1 and records the 128x64/256 fused-tile trial below. The
attention/glue pass (`794a8fdd8`) adds wide-row shared-memory softmax, fused
softmax-to-KQV F16, tiled Inkling glue, and oneDNN exec caching. The
attention/glue/tiny-MoE pass (`eede54100`) adds plain `SOFT_MAX -> MUL_MAT`
F16, F16 relative-bias masks, RELBIAS `KV_TILE=16` with mask skipping and
vector stores, vec4 wide-row softmax sizing, one-shot MMID routed-row
pre-gather, fused tiny/mid expert routes, and the grouped tiny-expert launch.
The benchmark/docs refresh is `43cb3300c`; the docs audit pass is `3482f8f54`;
the second audit plus the measured Build (SYCL) README section is `ad01329df`;
`6c69fc8ab` is the docs update with the SYCL prompt example and third audit;
the S/M follow-up pass is `38229340d`.

## Start state

- Host: i5-1235U, Iris Xe 80 EU, 7.5 GiB RAM, 8 GB DDR4, no XMX.
- Model: `Inkling-2-Mini-UD-IQ1_S.gguf`, 7.22 GiB, 26.07 B, 24 layers,
  loop over 6..17 x3, 128 experts, top-8.
- Ring: 3 slots, depth 2, 1221.70 MiB `SYCL0_shared`, direct fill.
- Start-of-session branch `chasing-gigaflops`, base `ba8a6f5b3` (later
  passes ran on `longer-contexts`; current branch `faster-q4-prefill`; see the
  commit list).
- Commits: `49c9286c2`, `7812c380b`, `71b443476`, `f7e2fcbda`,
  `dec301eba`, `f60000c50`, `f62e40cab`, `5669e96fc`, `40934b1cf`; the docs
  `c3de699e2`, `730ce1c9a`, `e11ae151d`, `4437e788a`; later `7a2fed4f3`,
  `3194e287a`, `f339f9823`, and docs `39f3577ba`, `06110a15f`, `78e62bb20`;
  the audit follow-up and its docs are `49549bdd2`; the post-head trial pass
  and its docs are `722a43d4c`; the gate_up cache-locality pass is `4969c2a5a`,
  with docs follow-ups `d88491746` and `fd2adb6e9`; the attention/glue pass
  is `794a8fdd8`, with docs `be38497b7` and benchmark refresh docs `4d8c9b781`;
  the attention/glue/tiny-MoE pass is `eede54100`, with benchmark refresh
  docs `43cb3300c`, docs audit `3482f8f54`, second audit plus SYCL build
  section `ad01329df`, docs update `6c69fc8ab`, S/M follow-up pass `38229340d`,
  docs audit `f58161f53`, hybrid GPU prefill / CPU decode pass `569bcbee4`,
  SYCL short-prefill / Inkling header fix `3ab9625fa`, phase/cache cleanups
  `f471b5924` and `182b8b6ec`, README hybrid benchmark refresh `070a90b73`,
  the OpenMP main-thread affinity restore `718c96ecf`, docs audits
  `26c335580` and `3f6b0b0fd`, the hybrid decode CPU default-on change
  `9f225d657`, the SYCL relbias no-alloc/fold/fix commits
  `0d4dfd9f0`/`4136ae894`/`fa1803724`, and the README refresh `eb38046ad`
  on branch `longer-contexts`, then `94de01247`/`c88c42717` on
  `faster-q4-prefill` (earlier docs refresh `5c067cbf7`).
- Build `build-sycl`, oneDNN 2026.1, `GGML_SYCL_F16=ON`, `GGML_SYCL_DNNL=on`;
  at `794a8fdd8` the benchmark binary reported build stamp `be38497b7 (12791)`;
  after the `eede54100` rebuild it reported `eede54100 (12794)`; the
  `38229340d` working-tree build reported `6c69fc8ab (12798)` because the
  binary was linked before the commit; the `569bcbee4` hybrid build reported
  `f58161f53 (12800)`; at `182b8b6ec` the README benchmark binary reported
  `182b8b6ec (12808)`; after the `718c96ecf` rebuild the benchmark binary
  reported `718c96ecf (12811)`; the `9f225d657` rebuild reported
  `9f225d657 (12814)`, and the later quantized-KV benchmark rebuild reported
  `03f428f6d (12825)`. The current build after the q4_0 prefill and chunked
  oneDNN FA passes reports `94de01247 (12834)` for `llama-bench`, `llama-cli`,
  and `llama-perplexity`; current library hashes are in the handoff.

## The 350 GFLOPS audit

The pass is 9.64 TFLOP / 26.8 s = 360 GFLOPS. The GEMMs themselves are
faster than that; the rest of the gap is the expert path.

oneDNN `jit:gemm` microbenchmark, warm buffers, the backend layouts:

| shape (M x K x N) | ms/GEMM | GFLOPS |
|---|---:|---:|
| 2304 x 2304 x 64 | 0.863 | 787 |
| 2304 x 1152 x 64 | 0.337 | 1009 |
| 2304 x 2304 x 1024 | 9.506 | 1144 |

Also measured: oneDNN PD creation is 9-15 us in steady state, but the first
PD for a new N is 25 ms (JIT). Device-to-device memcpy is 42 GB/s, a write
fill 12 GB/s, shared-to-device 75 GB/s (warm, upper bounds).

The causes, in order:

1. Every expert GEMM materializes the weight as F16 first. The temp is 15.9
   MB per expert pair; over 6144 pairs per ubatch that is 200.8 GB write+read
   (gate_up 130.5, down 65.2, dense 5.2; see `inkling2-traffic.md`). The down is
   fused by default now, so the current temp is 135.6 GB. The full F16 temp
   halves the expert GEMM intensity from ~64 to ~31 FLOP/byte, so the expert
   roofline drops from ~1.9 to ~0.9 TFLOPS. The default down fusion removes
   65 GB of it under the old uniform-width assumption; the later routing-skew
   finding makes that saving partial because big experts above 128 rows still
   use the library F16 route. The gate_up carries most of the remaining
   135.6 GB.
2. The MoE is 128 narrow GEMMs per MMID, N~64, launched serially. At a 64x64
   oneDNN tile that is 36 work-groups for 80 EUs; the device is underfilled.
3. The backend uses a single in-order queue. Dequant, GEMM, dequant, GEMM
   never overlap, and neither do different experts.
4. The host reads the router ids back per layer (`ev.wait()`), sorts, and
   launches 256 expert GEMMs. The measured expert path at pp1024 was 15.3 s,
   of which 13.3 s was the host waiting and 2.0 s the host launch.
5. The MMID src1/dst staging copies add roughly 20-30 GB per pp1024 pass
   (the 72 MiB buffers and their read/write/scatter paths), not ~11 GB/ubatch;
   this is part of the ~31.3 GB packs term in `inkling2-traffic.md`. The
   post-head compact folds remove the dst scatter copies; see the Audit trial
   pass below. The glue (relbias, short conv, mix, control, clip/norm) is
   39 GB with almost no FLOPs.
6. oneDNN `jit:gemm` is 1.14 TFLOPS at N=1024, ~40% of the 3 TFLOPS peak; the
   expert width is ~30%. That is the library ceiling on this iGPU.
7. The ring fill (14.6 GB/ubatch at 2.4-2.9 GB/s) shares DDR and CPU with the
   GPU. It is overlapped, not the wall.
8. The per-expert N is the exact routed count, so oneDNN JITs a new PD per
   distinct N. `llama-bench` hides this in its warmup; a first completion run
   pays it.

The improvement table from the audit, with the session status:

| lever | potential | status |
|---|---:|---|
| F16 temp per expert (fused dequant / K-slice) | +0-20% | down default for 1-128 rows (f32 acc; tiny grouped BN=16); tiny gate_up fused default (f32, grouped); wider gate_up opt-in (`FG_SIMT=1` half2); K-slice is default for wider gate_up with F32/F16 src1 and works with the post-head F16 cache (+1.2-1.3% pair) |
| 128 narrow GEMMs (one grouped launch) | +5-15% | done (`MMID_SIMT`), small-N win, large-N loss |
| In-order queue overlap | +5-10% | open |
| Host ids readback / device schedule | +5-10% | grouped uses it; per-expert still reads |
| src1/dst contiguous copies | +2-4% | per-expert src1 gather done; compact SITU/epilogue folds skip the dst scatter copies post-head; direct dst writes rejected (40.94 vs 41.80 t/s) |
| oneDNN `jit:gemm` ceiling | +4-8% | open; batched oneDNN failed |
| Glue traffic | +2-5% | open |
| N bucketing / PD cache | first-run only | N bucketing open; PD cache done |
| oneDNN PD cache | <1% | done |
| Ring fill | ~0 | not a lever |

## What was implemented

`ggml/src/ggml-sycl/fused-gemm.cpp`:

- `fg_simt_tile<block_q_t, reordered, BN, WG, ACC_F32>`: 128 rows x 32 columns
  with 256 threads, A decoded in the tile, B from the packed activation, dot in
  `half2` for the gate_up and `float2` for the down. The dot loads one `half8`
  of A per 8 K and two `half8` of B per K, and sums 16 K before the f32 widen.
  The A tile is padded to 40 halves (`FG_SIMT_A_STRIDE`) so the loads stay
  16-byte aligned and the 16
  rows of a warp spread over 8 SLM banks instead of 2. The B stage loads one
  `half8` per packed column instead of one half per column. `fg_simt_launch`
  (grouped, row map) and `fg_simt_launch_plain` (per-matmul, `dst[n*ldd+m]`).
- `fg_simt_pack_b<BN>`, `fg_simt_pack_b_plain`, `fg_fused_run_simt`.
- The glue kernels use float4: RELBIAS's 16-value dot, MIX's two `i` loops,
  CTRL_TAIL's four hidden elements, and the short CONV's four channels
  (`f60000c50`). The expert pack reads two float4 and writes one half8, the
  MMID dst row copy is float4, the src1 copy uses type-sized raw row bytes,
  and the SiTU flat kernel is float4
  (`f62e40cab`). The softmax is float4 with a per-row sink read (the same
  shape branches as the CPU) and the ADD+SOFT_MAX and MUL+L2_CLIP folds; the
  binbcast, L2 clip, concat and unary-mul kernels are also float4. The CPU
  one-element sink branch was fixed (`ne[0] == 1 && ne[2] > 1`).
- The IQ A decode has a half2 path behind `GGML_SYCL_FG_HALF_DECODE=1`; the
  default is f32. It computes the dequant scale product and FMA in half2 and
  rounds twice: PPL 5.9432 against 5.8986. The latest same-session pair shows
  the speed gain inside noise (pp512 35.93 vs 35.55, grouped pp256 29.07 vs
  29.02); the backend test is 206/207 for both.
- `FG_SIMT_BN=32`, `FG_SIMT_WG=256`, `FG_SIMT_GROUPED_MAX_AVG=16`.
- `ggml_sycl_build_mmid_schedule` takes the tile width `bn`.
- `fg_stage_a` for NVFP4 now uses the int8 branch pair order.
- The type gate allows Q2_0/NVFP4 when `K % 64 == 0`; the gather mask gates
  only the XMX path, and the per-matmul down is default.

Dispatch:

- `GGML_SYCL_FG_SIMT=1`: per-matmul fused for wider experts, N > 16 and
  N <= 128 (tiny gate_up is now fused by default since `eede54100`).
- `GGML_SYCL_MMID_SIMT=1`: opt-in grouped prototype, only while the average
  routed width is <= 16, and never for Q2_0; the default tiny-expert grouped
  launch is separate and does not use this env.
- `GGML_SYCL_XMX_GATHER_TYPES=131071`: enables the XMX/grouped Q2_0/NVFP4
  paths. The per-matmul down is default and does not need it. NVFP4 is correct
  in both paths; Q2_0 is correct in the per-matmul path but wrong in the
  grouped path, so the grouped path declines it.
- With both envs, small N uses the grouped route, large N the per-expert
  per-matmul route. The batched oneDNN env was removed.

## Measurements

README `-r 3`, `-fa off,on`, build `49c9286c2` (the first SIMT commit):

| test | FA off | FA on |
|---|---:|---:|
| pp128 | 16.09 | 16.20 |
| pp256 | 24.97 | 23.93 |
| pp512 | 33.30 | 30.13 |
| pp1024 | 35.66 | 32.02 |
| pp2048 | 31.03 | 27.01 |
| pp2048 `-ub 2048` | 29.01 | 27.08 |

Vectorized B, `-r 1`, `-fa off` (before the N gate):

| test | library | `FG_SIMT=1` | `MMID_SIMT=1` |
|---|---:|---:|---:|
| pp256 | 25.64 | 26.72 | 27.67 |
| pp512 | 33.77 | 34.42 | 34.22 |
| pp1024 | 37.48 | 37.65 | 34.83 |

N dispatch, `-r 1`, `-fa off` (after `71b443476`):

| test | library | `FG_SIMT=1` | `MMID_SIMT=1`+`FG_SIMT=1` |
|---|---:|---:|---:|
| pp256 | 26.21 | 25.07 | 26.43 |
| pp512 | 32.77 | 32.91 | 33.09 |
| pp1024 | 35.97 | 35.89 | 35.96 |

The grouped route alone is the best pp256 (26.81). The combined config is
26.43 there and 33.09/35.96 at pp512/1024. Without the width gate the
grouped route lost about 7% at pp1024 (34.83), which is why the gate exists.

SIMT dot update (vectorized loads, 16-K half2 block), `-r 1`, `-fa off`.
The machine load varies between sessions; compare against the same-session
base, not the earlier tables:

| test | base | `FG_SIMT=1` | `MMID_SIMT=1` |
|---|---:|---:|---:|
| pp256 | 24.46 | 25.26 | 27.21 |
| pp512 | 32.52 | 32.58 | 32.52 |
| pp1024 | 35.16 | 35.71 | (same as base) |

The grouped pp256 route remains the only clear win. Above pp256 the width
gate declines it, so `MMID_SIMT=1` alone is the library route. PPL with both
envs is 5.8810, the same as before the dot update.

Down fused, `FG_SIMT=1` + mask 131071: pp512 34.33 vs 34.23, pp1024 37.41
vs 37.37; neutral. (Historical; the current default down route is in the
down-only section below.)

PPL: baseline 5.8692; grouped 5.8628; per-matmul 7.7410 against 7.7726 on
the longer text; the earlier down fused 5.8749 (historical; the current
default down is 5.8998, the half2 down 6562); NVFP4 grouped 5.8724; Q2_0
grouped 200058 (wrong, so it is declined).

`test-backend-ops -o MUL_MAT_ID -b SYCL0`: 206/207 with the grouped/per-matmul
paths (the `q1_0` pre-existing failure), then the pre-existing `f8_e4m3`
abort. With the batched oneDNN path the same test was 207/207 before the
abort. `-o MUL_MAT` was 149 OK with the pre-existing `q1_0` failures.

### Vectorization pass

The glue and copy kernels are float4 (`f60000c50`, `f62e40cab`). Same-session
`-r 1`, `-fa off`:

| test | base | `FG_SIMT=1` | `MMID_SIMT=1` |
|---|---:|---:|---:|
| pp256 | 24.92 | 25.48 | 28.30 |
| pp512 | 34.20 | 34.74 | (base) |

The glue pair (RELBIAS/MIX/CTRL_TAIL/CONV) moved the base pp512 from 32.70 to
34.25/34.68. The pack/MMID/SiTU made the fused route 34.74 and the grouped
pp256 28.30, with PPL 5.8948. The conv itself was neutral (34.25 vs 34.68).

The half2 A decode (`5669e96fc`, `GGML_SYCL_FG_HALF_DECODE=1`) is off by
default: PPL 5.9432 against 5.8986, and the same-session speed is inside noise
(`FG_SIMT` pp512 35.93 vs 35.55; grouped pp256 29.07 vs 29.02). The backend
test is 206/207 for both.

The second vectorization pass (binbcast, L2 clip, concat, unary-mul,
softmax) was validated with `test-backend-ops` and re-benchmarked at
`730ce1c9a` (`-r 3`, `-fa off,on`, full ring): pp128/256/512/1024/2048 off
16.0/25.4/34.5/38.4/32.4, on 15.3/23.5/31.5/34.2/29.8; pp2048 `-ub 2048`
30.6/29.6. The pp512-1024 are within or above the old table; the `-fa off`
pp2048/ub rows are lower than the `93865cad3` table (32.4/30.6 against
36.2/36.3) with the same memory footprint, while the `-fa on` pp2048 is
slightly higher (29.8 against 29.1). This is consistent with the session
thermal/power state, not a footprint change: the iGPU starts near 1.2 GHz /
12-13 W and settles around 1.0 GHz / 8 W under PL1, and the longer rows are
the most sustained. The
softmax float4 uses four columns per work item, scalar mask
loads and a float4 dst store; the sink is read once per row. `SOFT_MAX` is
214/214. The scalar baseline had 44 `sinks=1` failures (the CPU's
one-element sink branch reading out of bounds; it is now
`ne[0] == 1 && ne[2] > 1`); the earlier float4 had 79, the rest its own
sink/sum handling. The SYCL sink
reads `[n_head, n_tokens]` per (head, token), matching the CPU; a standalone
2-D sink case matches to 2.2e-8 (5.9e-3 before). The sub-tests:
`MUL` 143/143, `SUB` 142/142, `DIV` 142/142, `REPEAT` 18/18, `L2_CLIP` 4/4,
`CONCAT` 236/236, `ADD` 155 OK then the pre-existing `f8_e4m3` abort.

PPL with `prompt2.txt`, `-c 256`, `-b 2048`, `-ngl 99`, `--stream-weights`,
`-t 10`, the same 3 chunks: `fd9ff08b5` 5.8844, `40934b1cf` 5.8874
(+0.0030). The sink fix is small in practice. The model answers
`What is the capital of France?` with `The capital of France is Paris.` when
given the raw template prompt via `llama-completion -no-cnv`:

```text
<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>What is the capital of France?<|end_message|><|message_model|><|content_text|>
```

`llama-cli`'s chat path previously rendered the prompt without
`<|message_model|>` and the model ended the turn immediately. This was fixed
later: the parser adds the assistant header when the GGUF template omits
`add_generation_prompt`. `llama-cli` does show reasoning when the model emits
it (`[Start thinking]` / `[End thinking]`, `reasoning_content`); these runs
emitted none.

The CPU0 400 MHz cap affected the earlier runs: `cpu0` had
`scaling_max_freq=400000` while `cpu1-3` were 4.4 GHz and the E-cores 3.3 GHz.
`intel_pstate` `max_perf_pct=100`, `platform_profile=performance`. With
`cpu0` restored to 4.4 GHz, the pp512 numbers returned to the 32-35 range
(depth 3 33.20 vs depth 2 32.70). The 22-23.5 t/s readings were the cap, not
the code.

## pp1024 launch inventory and timeline

One `--no-warmup -r 1 -fa off` pass, 48 layers, one ubatch. The graph
dispatches 2,346 SYCL nodes; the device sees about 23,152 kernel scopes
(logged `[SYCL][OP]` device calls, 22.6 per prompt token, 482 per layer).

| device call | count | share |
|---|---:|---:|
| F16 conversion (`to_fp16_sycl`, activation + weight) | 12,066 | 52% |
| chunked `mul_mat` (plain MUL_MAT + per-expert chunks) | 8,084 | 35% |
| Q8_1 activation quantize | 1,391 | 6% |
| other (norm, elementwise, copies, attention glue) | 1,611 | 7% |

The amplification is the expert MMID path: 96 MMID nodes (48 gate_up + 48
down) loop over up to 128 experts and launch one GEMM per non-empty expert,
7,204 in total. Of the 8,084 `mul_mat` calls, 5,965 log two `to_fp16`
conversions (src1 activation and src0 weight) and 136 log one. The gate_up
wide chunks take the library GEMM, which dequantizes the full expert weight
to F16 per call: that is the src0 part of the 12,066 conversions and the
200.8 GB temp round trip (135.6 GB under the old uniform-width down-fusion
assumption; the later routing-skew logs show big down experts above 128 rows
still materialize F16).

CPU/GPU split, same pass shape (36.3 t/s, 28.2 s wall). GPU render busy from
`/proc/<pid>/fdinfo` (`drm-engine-render`), oneDNN GEMM from
`ONEDNN_VERBOSE=1` with `sycl::property::queue::enable_profiling()`, host
phases from `GGML_SYCL_MMID_TIMING=1`:

- GPU busy 23.2 s (82%), idle 5.0 s (18%).
- oneDNN GEMMs 11.93 s: expert gate_up 5.20, expert down 2.71, and 4.02 for
  dense/attention/mix/router. The rest of the busy time is the dequant,
  MMVQ/DMMV, the attention core and glue.
- Host: 9.72 s in the per-layer router ids readback (48 layers, 202 ms
  each), 0.85 s launching the experts (96 MMIDs, 8.9 ms each), 0.003 s
  sorting. On this Level Zero runtime `event::wait()` and `queue::wait()`
  poll at 100% of a core, so the "wait" was host CPU, not sleep: the main
  thread sat at 77-88% and the process at 97-99% of a core for the whole
  pass. `ggml_sycl_wait_event()` (poll the event status, sleep 100 us) cuts
  the main thread to 6-9% and the process to about 30% of a core, with PPL
  unchanged (5.8858). The rest of the host time is the fill copy and about
  7% of submission.

Per layer (587 ms average, before the default down fusion): 202 ms host sleep
while the GPU runs attention/dense/router, 18 ms host sort+launch, 282 ms GPU
expert phase (165 ms GEMM + 117 ms dequant), 104 ms GPU idle/bubble. The down's
dequant is gone now; the total is neutral.

```sh
GGML_SYCL_MMID_TIMING=1 build-sycl/bin/llama-bench -m ... -p 1024 -n 0 -ngl 99 -r 1 --no-warmup -fa off -v
# GPU busy: sample /proc/<pid>/fdinfo/* for drm-engine-render while it runs
# oneDNN: ONEDNN_VERBOSE=1 with sycl::property::queue::enable_profiling() on the queue
```

## MMID device routes at pp1024 (negative)

The device-scheduled MMID is enabled by default (`GGML_SYCL_MMID_SCHED=1`) and is
eligible for this shape (`src1->ne[2] != 1`), but it declines: the XMX route needs
XMX, which TGL does not have, and the SIMT grouped fallback requires at most 16
routed rows per expert on average (`FG_SIMT_GROUPED_MAX_AVG`). pp1024 has about 64
on average (8192 routed rows over 128 experts), but the distribution is highly
skewed: most experts get 1-16 rows while a handful of big experts (>128 rows)
carry most of the rows (later routing logs; see the eede54100 pass below).

Forcing it (`GGML_SYCL_MMID_SIMT=1` plus a raised width gate) takes only the gate_up
MMID: the down's src1 is Q8_0 and the grouped route takes F32 only, so the down
stays on the host. The earlier K=1152 note is wrong: the type gate accepts Q2_0 at
K % 64 == 0 and 1152 passes. See the down-only section below.
pp1024 was 19.48 t/s against 35-37.5 with the host path, and the down's schedule
wait doubled behind the slower grouped gate_up. Widening the grouped tile from BN=32
to BN=64 with the same gate gave 20.33 t/s: the wider tile halves the A restaging,
but the grouped SIMT tile at 64 rows is still about 1.8x behind the oneDNN F16 GEMM.
Tuning the current tile cannot close that, so the host path stays.

Same pass, three related negatives:

- Ring depth: `LLAMA_STREAM_CACHE_DEPTH=3` (4 slots, 1628.94 MiB bank) is 81.4% GPU
  busy against 81.8% at depth 2 (3 slots, 1221.70 MiB), so the ticket fill join is
  not the idle.
- Submission cost: with the first graph execution skipped (SYCL JIT), the host time
  is 13 us per dequant call (12,066 calls, 0.16 s per pass), 460 us per `MUL_MAT`
  (875 calls, 0.4 s), and 111 ms per MMID (the ids wait plus the launches). The node
  dispatch outside the MMID is about 1 s per pass, so batching the dequant launches
  would save about 0.16 s, not the 3 s a naive per-call estimate suggested. Without the JIT skip
  the per-call numbers are 10-30x too high.
- Split input copy: implementing the 4-arg `cpy_tensor_async` (host -> SYCL)
  gave 34.51 t/s and 80.5% GPU busy (5.61 s idle) against 81.8% and 4.86 s
  idle. No gain:
  `ggml_backend_sched_copy_input` still waits on the single input buffer
  (`n_copies = 1`) before reuse, so the host stays at most one split ahead.
  Reverted.

The ~5 s that `GGML_SCHED_TIMING` reports above the per-op total is the first-pass
SYCL JIT, not a per-split cost: with the first graph execution skipped, the split
prologue is 0.0 ms, the per-node loop 7 ms, and the split total (11.2 s per pass)
equals the node dispatch (MMID 10.5 s, 9.6 s of it the overlapped ids readback wait;
`MUL_MAT` 0.45 s; the rest 0.2 s). The same applies to the `--no-warmup -r 1` pp1024
numbers earlier in this file: pp1024 is 39.57 t/s with a warmup against 33-37
without, so those tables carry the JIT. The README table is `-r 3` and warm.
The build only AOT-compiles the joint_matrix combinations; the other kernels
JIT on first use. A warmup pass or a full AOT build removes it.

The CUDA backend has no such round trip: `ggml_cuda_mul_mat_id` takes an
MMQ/MMVQ/MMF kernel with the ids as an argument (one launch for all experts, ids
compacted on the device by `mmid.cu`), and the host-sort path is only the fallback
that cannot be graph-captured. SYCL has the fused MMVQ for decode, the host
path for the gate_up prefill, and the fused per-matmul down, but no
MMQ-with-ids prefill path. The SYCL MMQ kernel implements Q4_0..Q6_K only and
`ggml_sycl_supports_mmq()` is false; the IQ1_S/IQ2/Q2_0 DP4A variants are
CUDA-only. A port needs those decode paths too, so it is XL, not L; the grouped
SIMT result above is the risk signal.

## Down-only fused decode (default, bandwidth win)

The down MMID is the smaller part of the F16 temp: 65.2 GB of the 200.8 GB
write+read (gate_up 130.5, dense 5.2). It is the default route for the MoE down;
the gate_up stays on oneDNN (tiny gate_up is now fused by default since
`eede54100`; wider gate_up stays on oneDNN/K-slice). The earlier K=1152 note
was wrong: the type gate
accepts Q2_0 at K % 64 == 0, and 1152 passes. The blockers were the activation
type (the GLU writes Q8_0 and the fused B pack took F32/F16/BF16 only) and the
gather mask (the default `GGML_SYCL_XMX_GATHER_TYPES` 0x7FFF has no Q2_0/NVFP4
bits).

The default is confined to `dst->op == MUL_MAT_ID`, src1 Q8_0 and src0 Q2_0 or
NVFP4. Other Q8_0 activations need `GGML_SYCL_FG_SIMT_Q8=1`, and the F32/F16/BF16
gate_up needs `GGML_SYCL_FG_SIMT=1`. The XMX gather mask is no longer checked
before the SIMT fallback, only on the XMX combo path.

Correctness:

- The SIMT tile used to accumulate 16 K products in half2 before widening to F32.
  That is acceptable for the gate_up (PPL 5.9336 with `GGML_SYCL_FG_SIMT=1`) but
  the down derailed the loop model: `[1]7.06, [2]1188, [3]6562`, PPL 6562. The
  first chunk was normal; the recurrent state amplified the error from chunk 2.
- A fused-vs-eager check on the same pass (`GGML_SYCL_FG_SIMT_CHECK=1`, Q2_0
  experts; the NVFP4 experts are covered by the PPL run) showed the kernel was
  close: RMS relative error 3e-4, mean absolute 0.3-0.8 on values
  around 3000, max 1.5%. That is half precision, not a layout bug. The check must
  copy the pooled device buffers to the host before the compare; reading the
  pool pointer on the host faults.
- The down now takes the float2 accumulator (template `ACC_F32`); the wider
  gate_up keeps half2 (tiny gate_up became default f32 with `eede54100`). The
  default pass gives PPL 5.8998 (`[1]7.12, [2]5.85, [3]5.90`) against 5.8943
  eager on the same build, inside the run-to-run spread. A 456-token prefill
  answers the capital-of-France prompt with `The capital of France is Paris.`

Traffic effect: the default F16 temp was estimated to drop from 200.8 GB to
135.6 GB (gate_up 130.5 + dense 5.2), so the GPU-visible total falls from
~337.5 GB to ~272.3 GB (19% less). That estimate assumed every expert fit the
fused down width; the later routing-skew discovery makes the down saving
partial because big experts above 128 rows still use the library F16 route.
The down dequant was 65 GB, about 1.9 s of the pass, but the F32-accumulating
tile is slower than the oneDNN F16 GEMM: one warm pp1024 gives 40.33 t/s
against 40.10 +- 0.21 for the eager down. The win is the traffic, not the
clock, and it is inside the run noise.

The hard result stays: any future fused expert route for this model must
accumulate in F32, or widen more often than every 16 K, including the gate_up's
130 GB if that route is made default.

```sh
# default: the down MMID is fused, no env
build-sycl/bin/llama-bench -m ... -p 1024 -n 0 -ngl 99 -r 1 -fa off

# opt-in: the f32/f16/bf16 gate_up, or non-MMID Q8_0 activations
GGML_SYCL_FG_SIMT=1 build-sycl/bin/llama-bench ...
GGML_SYCL_FG_SIMT_Q8=1 build-sycl/bin/llama-bench ...
```

SIMD: the hot GEMM uses packed fp16 (oneDNN `attr-fpmath:f16`), the glue
uses `float4`/`half8` and 32-wide sub-groups, so the vector width is used.
The 12% of the ~3 TFLOPS FP16 peak comes from occupancy and latency: one
expert GEMM at N=64 is 36 work-groups on 80 EUs. A second queue cannot fix
that on this driver (see the negative results below).

### GPU frequency and PL1

`/sys/class/drm/card0/gt/gt0/` exposes the governor state. During a pp1024
pass `punit_req_freq_mhz` and `rps_cur_freq_mhz` stay at 1200 (RP0), while
`rps_act_freq_mhz` drops from 1200 to about 900-950 after roughly 6 s. At the
drop `throttle_reason_pl1` and `throttle_reason_status` become 1; pl2,
thermal, ratl and prochot stay 0. The package long-term limit
(`intel-rapl:0:0` `constraint_0`) is 20 W, the short-term limit 55 W.

A GPU-only workload holds 1200 MHz with no sustained PL1: a 56 GB/s memory
stream (644 GiB at 56.2 GB/s) runs 19 s at 1200 (180/186 samples PL1=0, six
brief spikes), and the compute probe holds 1200 for 42 s. So the firmware
does not lower the clock because a kernel waits on RAM; the prefill's
950 MHz is the 20 W package budget shared with the CPU ring fill (14.6 GB per
pass) and, before the wait fix, the event spin. `slpc_ignore_eff_freq` is 0
and `slpc_power_profile` is `[base] power_saving`, but the request stays at
1200, so the cap is the PL1 throttle, not an efficient-frequency decision.
After the wait fix the process uses about 30% of a core; one pp1024 run held
1015 MHz at 57% PL1, so the remaining budget is the GPU, the fill and the
uncore, not the host spin.

The clock headroom is 950 -> 1200 MHz (up to +26%). The oneDNN GEMMs are
11.9 s of the 28.2 s pass, so a perfect clock scale is at most about 2.5 s
(9%), less in practice because the pass is partly memory-latency bound.

## Negative results

- 128x64 tile with 512 threads: 22.33/29.31/31.55 at pp256/512/1024, against
  26.89/33.34/33.88 for the 32-wide tile. The wider tile is not used.
- SIMT A split (two threads per row decode 16 of the 32 values): exact, the
  PPL did not move, but slower. Grouped pp256 is 26.05 against 27.21 without
  it: the half-row decode is latency-bound and the B stage loses its overlap.
  The split was reverted.
- Batched oneDNN: implemented, wiring correct (207/207, PPL 5.8758), the
  standalone batched GEMM faster than 16 row calls (N=16 10.10 vs 21.56 ms,
  N=32 7.53 vs 8.53, N=64 11.16 vs 13.05), but the full path 2-3x slower
  (batch 16: 9.37/11.94/12.46; batch 8: 11.53/14.56/17.00; library
  26.21/32.77/35.97). The A temp (170 MB at batch 16), the `Npad` padding and
  the pack/copy ate the GEMM win. The code was reverted; the env is gone.
- Wide-N in-GEMM dequant: extending the per-matmul SIMT `FG_SIMT` cap past
  N=128 for MUL_MAT_ID measured pp512/1024 34.7/36.85 against 36.4/40.84
  (`-r 3`, `-fa off`); restricting the wide cap to IQ1_S measured
  35.4/38.8-39.1 against 35.4/39.3. The per-32-column A decode costs more than
  the F16 temp for wide chunks, so the N <= 128 cap stays. Reverted.
- Second-queue expert dequant/GEMM pipeline: implemented with an aux in-order
  queue, two 10.6 MB F16 slots owned by the context, and per-expert events.
  It ran end to end with plausible pp numbers, but the host launch went from
  1.38 s to 13.69 s per pp1024 pass: 4 `ext_oneapi_submit_barrier` calls per
  expert at about 0.5 ms each on this Level Zero driver (28.8k events).
  pp512/1024 was 32.1/37.8 against 35.6/39.6 without it. Reverted.
- Direct O_DIRECT into the ring bank: implemented the per-tensor slot layout
  (slot offset congruent to the file offset mod the file alignment, plus tail
  slack), `llama_file::read_at_direct` and a startup self-test that compares
  a direct read with the bounce read. `pread` into the `SYCL0_shared` bank
  fails with EFAULT (Bad address): the USM pages are not pinnable by the
  block layer, so O_DIRECT cannot land there. The self-test disabled the path
  and the bounce copy stayed. Reverted.
- Fill-thread E-core pin: a per-fill affinity (the 3 prefetch threads and
  their 2 workers, via a local `sched_setaffinity` build) does not relieve
  PL1: pp1024 33.4/33.6 t/s at 933-938 MHz and 91-94% PL1 against
  33.8-34.8 t/s at 957-1024 MHz and 58-93% PL1 for the default placement.
  Pinning the whole process to the E-cores is worse (25.0 vs 30.8 t/s at
  pp512) because it also pins the host submission and compute threads. The
  package budget is the GPU plus the uncore/DDR, not the P-core boost, so
  core placement is not a lever. Reverted.
- Cross-queue concurrency probe (standalone SYCL): one context, two
  in-order queues, one out-of-order queue, a heavy kernel with 1 to 80
  work-groups, and a 1 GiB copy. Two independent kernels take exactly 2x one
  kernel on two queues (305.3 vs 152.3 ms) and on an out-of-order queue
  (302.8 ms); copy plus kernel on another queue is 190.5 vs 189.9 ms serial.
  The i915/Level Zero stack serializes submissions, so the second-stream item
  cannot be built at the SYCL level. A static two-queue split would not help.

## Fusion audit

- The GLU is fused: `build_moe_ffn` uses `ggml_situ_split_q8_0`
  (`GGML_SITU_Q8_0=1`) when the down weight is Q2_0 or NVFP4; all 48 layer
  executions of this model use those down types, so all use the Q8_0 split.
  F32 `ggml_situ_split` is the fallback for other down types/configs; the
  compact SITU fold handles both. The remaining GLU-into-down
  would read the gate/up F32 in the down B pack and save about 2 GB. The
  `ggml_situ_split_q8_0` op used to write a full F32 `tmp` and read it back
  before the quantize (about 1 GB per pp1024 pass). The SYCL kernel now
  computes a whole Q8_0 block per work item and writes it directly, so the F32
  pass is gone. `test-backend-ops -o SITU` is 6/6, and a standalone CPU-vs-SYCL
  check of the contiguous and the merged gate/up view layouts is bit-exact. A
  same-session A/B (`-p 512,1024 -n 0 -ngl 99 -r 3 -fa off`) is neutral: old
  35.25/39.64, new 35.37/39.75 t/s, with a 0.3 t/s run-to-run spread. PPL
  (`prompt2.txt`, `-c 256`, 3 chunks) old 5.8901 against new 5.8844/5.8859;
  repeated new runs scatter by 0.0015 and the earlier `40934b1cf` run measured
  5.8874, so this is neutral too. The post-head compact SITU fold reads the
  gate_up compact output through the row map, applies the per-expert scale MUL
  inline and skips the scatter copy; see the Audit trial pass below.
- The down + weighted sum is fused (`ggml_sycl_fuse_moe_epilogue`). The chain
  is `MUL_MAT_ID down -> MUL(scale) -> MUL(weights) -> VIEW_2D x K -> ADD`,
  not `SUM_ROWS`. One kernel writes `[n_embd, n_tokens]` directly: one
  work-group per token, serial over the K experts in the graph's mul-then-add
  order. The matcher requires the exact shape chain (`[n_embd, K, n_tokens]`
  down output, `[1, K, n_tokens]` F32 contiguous scale and weights, `K` views
  at `v*nb[1]`, the linear add chain) and runs `ggml_can_fuse_subgraph` plus
  `ggml_sycl_check_fusion_memory_ranges`; the views are graph nodes, so they
  are in the op list. This drops 2 mul and K-1 add launches per layer, about
  415 MB of traffic per layer at pp1024 (10 GB per pass). The post-head
  compact epilogue reads the compact expert-major output through the row map,
  so `mmid_host_run::finish` no longer scatters it; the compact buffer write
  remains.
  - `GGML_SYCL_DEBUG=1` reports 24 fusions per pass (one per layer),
    `n_embd = 2304, K = 8`, with and without the per-expert scale.
  - pp512 is neutral within the 1.5 t/s run-to-run spread: 26.59/28.44 fused
    against 27.88/28.33 eager.
  - PPL (`prompt2.txt`, `-c 256`, 3 chunks) is fused 5.8956 against eager
    5.8880; four earlier fused runs were 5.8947/5.8953/5.8978/5.9000 against
    5.8845/5.8861/5.8874 eager. The gap is small but consistent. Comparing
    the eager chain with the same formula on the same tensors, the element
    differences are at the last bit of the summed terms (the muls and adds
    round to memory one by one, the fused kernel keeps them in registers), so
    the shift comes from the router's discrete top-k reacting to last-bit
    changes; the CPU backend lands at 5.9171 on the same chunks, so
    backend-level spread is larger than this. The temp-0 answer is unchanged
    (`The capital of France is Paris.`).
  - ggml-alloc aliases the two MUL outputs with the MMID output in place. The
    fusion reads the raw MMID output before the skipped muls would write it,
    and nothing reads that buffer afterwards.
- The `CTRL_NORM` matcher is dead: `control()` splits the down projection
  (`build_lora_mm(down_cur, cur_norm)` + `build_lora_mm(down_msg,
  rms_norm(message))` + add), so the `RMS_NORM RMS_NORM CONCAT` chain does
  not exist. The split avoids the concat copy on purpose.
- Other unfused chains: relbias+softmax and QK+relbias+softmax (the `-fa on`
  path is the full fusion; it was slower here before the chunked oneDNN FA
  pass in `c88c42717`), norm+add, norm+matmul,
  `get_rows`+embedding, and `CONT`+softmax. The attention bias add is folded
  into the softmax (`ADD + SOFT_MAX`) and the clip scale mul into the L2 clip
  (`MUL + L2_CLIP`); the attention gate is vectorized, not fused. The SYCL
  topk-moe fusion now fires for the router, including the `exp_probs_b`
  routing bias: the graph order already matches the matcher once the
  `RESHAPE`/`VIEW` ops are counted. The weight normalization stays eager
  because the graph uses `scale_bias` (`SCALE`), not the `CLAMP` the norm
  matcher expects, so the fused call gets `clamp = nullptr`. PPL was 5.8864
  fused against 5.8851 eager; the temp-0 answer is identical and the pp
  difference is inside the noise.

## Cache residency audit and gate_up K-slice (2026-12-14, pre-cache)

The K-slice check and PPL numbers in this section are pre-cache measurements.
The post-head gate_up F16 cache initially bypassed the F32-only K-slice branch;
the later F16 K-slice change made it active and default (see the section before
Remaining work below).

`clinfo` reports a 480 KiB global memory cache (L2), 64 KiB local memory and
a 512 max work-group; `lscpu` reports 12 MiB L3 shared with the CPU. The main
working sets are:

- gate_up F16 temp: 10.1 MiB per expert (130.5 GB write+read per pass), 21x
  the 480 KiB L2 and about 85% of the 12 MiB L3;
- MMID staging buffers: full staging was 72 MiB for gate_up `src1` and 72 MiB
  for `dst`, 6x the 12 MiB L3; the Q8_0 down `src1` buffer was 9.6 MiB after
  `7a2fed4f3` (below the L3; the fourth pass later used a small reused `src1`
  buffer in the per-expert path, and `eede54100` pre-gathers all valid routed
  rows once per MMID into `src1_expert`);
- packed B for the fused tile: 144 KiB for the down, 288 KiB for the gate_up;
- down weights: 0.71 MiB for a Q2_0 expert, 1.42 MiB (1.49 MB) for an NVFP4
  expert.

The Q8_0 host MMID src1 copy was the first fix (`7a2fed4f3`): the staging
buffer and row stride now use `ggml_row_size(src1->type, ne10)`, the copy
reads raw row bytes with aligned 16/8-byte paths and a byte tail, the buffer
falls from 36 MiB to 9.6 MiB, the out-of-bounds read is gone, and the extra
non-contiguous copy inside `ggml_sycl_op_mul_mat` is skipped. One pp1024 run
gave 40.58 t/s against the then-README head of 40.7 t/s, inside the noise.

The gate_up K-slice prototype (`3194e287a`, `GGML_SYCL_GATEUP_KSLICE=1`) cuts
the gate_up temp to a 3.5 MiB slab of 3 superblocks (768 values) and runs
three oneDNN GEMMs with a sum post-op. The standalone probe was neutral
isolated and faster under continuous CPU fill, while K=128/256 slabs were
slower; details are in `inkling2-sycl.md`. `GGML_SYCL_GATEUP_KSLICE_CHECK=1`
(`f339f9823`) matched the full path to 7e-7 RMS relative error on all four
gate_up types. One-chunk PPL was baseline 6.7998/6.8094 against K-slice
6.7479/6.7524; the capital-of-France prompt answers `The capital of France is
Paris.`. The full-model pp1024 result was reported acceptable.

Still open at the cache-audit point (several items are resolved or rejected
in the fourth pass below): the 72 MiB MMID staging buffers (direct dst
row-map writes for the down, per-expert activation gather for the gate_up),
a 64x64 fused tile with 256 threads (halves weight decode for N <= 64, 9 KiB
SLM), partial half2 accumulation (widen every 4 or 8 K), oneDNN PD caching
(more relevant with three K-slice calls per expert), fill pacing and cache
hints, and the RELBIAS head reuse.

### Second audit pass

Findings recorded at the time; the fourth pass records which are now done or
rejected.

- K-slice has no `src1_ncols` gate. `mmid_run_host_decode()` passes a dst whose
  op is still `MUL_MAT_ID`, so with `GGML_SYCL_GATEUP_KSLICE=1` it also runs
  three GEMMs per expert on decode (N=1) and small-N prefill (N~8-16). Add a
  width gate, for example `src1_ncols > 16` or `> 32`, and guard
  `ne10 >= 3 * QK_K`.
- The K-slice probe showed two slices (K=1152 synthetic) faster than 3 x 768
  both isolated and under fill. K=2304 is 9 superblocks, so a valid 4+5 split
  (K=1024 and K=1280) is worth testing before keeping 3 x 768.
- `DnnlGemmWrapper::gemm()` creates a primitive descriptor on every call.
  K-slice triples that per expert (18432 calls per pass instead of 6144);
  a small PD/primitive cache keyed by shape, strides and accumulate flag is
  needed.
- The relative-bias cache diagnosis was corrected: the source table is 64 KiB
  (fits L2), Rcur is 1.5 MiB (fits L3), and the ~100 MB gathered `kq_b` output
  is the streaming object. Processing heads inside a work item would mainly
  reduce L2/instruction traffic, not DRAM traffic.
- The down expert-major output is 2304 x 8 x 1024 F32 = 75.5 MB per layer,
  about 3.6 GB write plus 3.6 GB read per pass, not 1.8 GB. Direct row-map
  writes or folding the epilogue into `finish()` save about 7 GB/pass.
- Latent outside the Inkling 2 MMID path: `ggml_sycl_op_mul_mat` offsets
  `src1_ddf_i` with `ne10 * ggml_type_size(src1->type)` instead of
  `ggml_row_size(src1->type, ne10)`. It is 32x too large for Q8_0 and only
  works here because the per-expert MMID offset is zero.
- Smaller candidates at the time: the Q8_0 down pack still staged 9.6 MiB
  into `src1_contiguous` and loaded each 34-byte block four times per row
  (both fixed in the fourth pass); gate_up activation conversion is not cached
  across experts; dense oneDNN tuning remains.

### Third audit pass

- The scalar IQ dequant helpers use `il = tid/8, ib = tid%8` and write
  `32*ib + 8*il`; on the 16-wide subgroup this leaves 16-byte stores
  scattered. Swapping to `ib = tid/4, il = tid%4` makes the output `8*tid`
  contiguous and makes the `qs` reads contiguous; it applies to full and
  K-slice dequant and the IQ3 attention types. The analogous swap applies to
  q4_0/q4_1. This mapping is applied in the fourth pass.

### Fourth pass, keep/revert results (2026-12-14)

Baseline `-r 3 -fa off` pp1024 was `40.00 +/- 0.40` t/s (source at
`78e62bb20`; the binary's build stamp reported `e9d60ee9f`). Screening below
uses `-r 1` unless marked; the `-r 1` spread is about 1-2%.

Kept:

- IQ/q4 dequant coalescing mapping applied to the full and K-slice helpers,
  the IQ3 attention types and mxfp4 (`dequantize.hpp`). The K-slice check
  passes and the 380-token greedy completion is coherent; the K-slice
  continuation differs from the default (`Oct 30` vs `Oct 8`), consistent with
  accumulation order, and no separate pre-change binary A/B was run.
- oneDNN matmul PD/primitive cache in the backend context, keyed by shape,
  strides, types, accumulate and engine (cap 256 entries).
- Q8_0 B pack: one work item per 32-value block instead of four 8-value items,
  so each 34-byte block is loaded once per row.
- K-slice width gate (`src1_ncols > 16`) and `ne10 >= 3*QK_K` guard. With
  K-slice enabled, the 9-block K=2304 gate_up uses a 4+5 superblock split
  (K=1024 + K=1280, two GEMMs) instead of 3 x 768. Check RMS relative errors
  are `7.56e-7`, `7.50e-7`, `7.21e-7`, `7.18e-7` for IQ1_S, IQ2_XXS, IQ2_XS,
  IQ2_S; a 380-token greedy completion is coherent but differs from the
  default continuation (`Oct 30` vs `Oct 8`) with the accumulation order.
- Per-expert `src1` gather: the per-expert MMID path gathers each expert's
  rows into one small buffer (at most the largest expert count) instead of
  staging the whole 72 MiB gate_up / 9.6 MiB down `src1` buffer. Grouped and
  debug check paths still stage the full buffer via `stage_src1_all()`.
- Latent quantized `src1` offset/allocation fix in `ggml_sycl_op_mul_mat`,
  using `ggml_row_size(src1->type, ne10)` per row instead of
  `ne10 * ggml_type_size(src1->type)`.

Kept result: `-r 3 -fa off` pp1024 `41.41 +/- 0.31` t/s, +3.5% over the
40.00 baseline; committed as `49549bdd2` (the binary's build stamp was
`78e62bb20`). K-slice 4+5 with
`GGML_SYCL_GATEUP_KSLICE=1` measured `41.72` against `40.69` for the old
3 x 768 split (`-r 1`) on the build that still had direct row-map dst writes
enabled; a final-build `-r 1` with the direct writes reverted gave `40.79`,
inside the single-run spread, so the K-slice stayed opt-in (initially bypassed
by the post-head gate F16 cache; later enabled by default with F16 src1, see
below).

Tried and reverted:

- 64x64 fused tile with 256 threads: `39.38` against `41.44` (`-r 1`) for
  the 128x32 tile; the doubled B staging and thread split lose more than the
  halved weight decode saves.
- Partial half2 accumulation in the f32 down tile (widen every 4 K):
  `40.89` against `40.78` (`-r 1`); neutral, so removed rather than carrying
  the accuracy risk.
- Direct row-map dst writes from the fused tile: `40.94` with direct writes
  against `41.80` through `dst_contiguous` (`-r 1`); the per-element map
  load/modulo and scattered token-row stores cost more than the copied
  traffic saves.

Not attempted in the fourth pass: MMQ-with-ids (XL), dense wide-N/oneDNN
tuning (L), attention/glue fusion (M-L), B-only prefetch/double buffer, fill
pacing/cache hints. The post-head audit trial pass below tried the gate_up F16
activation cache, compact dst folds, 64-row tile, K-split and float B pack.

## Audit trial pass (2026-12-14, after `881f5e3eb`)

Tried the audit items on the current head; `-r 1 -fa off` pp1024 pairs unless
noted. The host drifted down by about 1 t/s late in the session, so compare
pairs, not absolute numbers.

Kept:

- Gate_up F16 activation cache in the per-expert MMID path: the F32 activation
  (one row per token, shared by its top-k expert slots) is converted to F16
  once per split and the per-expert gather copies F16 rows instead of
  gathering and converting each duplicate row. Pair: 41.65 vs 40.81 t/s
  (+2.1%). Backend ops and the model completion pass.
- Compact MMID output for the SITU node, both Q8_0 and F32, including the
  per-expert scale MUL that `build_lora_mm_id` inserts: the graph pre-scan
  matches SITU whose gate/up views (directly or through that scale MUL) are the
  only readers of the MMID output; the MMID skips the scatter copy, the scale
  MUL node is skipped, and SITU reads the compact expert-major buffer with the
  row map and applies the scale per row. This covers all 48 layer executions
  (the earlier Q8-only matcher covered 4 per pass; the other 44 per pass were
  wrapped in the per-expert scale MUL and were rejected before that fold was
  added); remove about 7 GB/pass of scatter copy plus the scale MUL traffic.
  Scale-fold pair: 41.96 vs 41.53 t/s
  (+1.0%); the Q8-only compact pair was 43.15 vs 41.11 then 42.72 vs 42.78
  (neutral within drift). Completion still answers Paris.
- Compact MMID output for the down MoE epilogue: the epilogue reads the
  compact buffer through the row map, keeping the mul-then-add order and
  skipping the finish scatter. Pair: 43.07 vs 42.79 t/s (+0.65%).

Tried and reverted or left opt-in:

- 64-row fused tile with 128 threads: 42.26 vs 43.14 t/s (slower; B load
  doubled).
- K-split 2 and 3 of the per-matmul SIMT tile with a partial buffer and
  reduction kernel: 43.21/43.32 vs 43.32 t/s (neutral; reduction overhead).
- Float B pack for the Q8_0 down tile (no half->float casts): 42.11 vs
  43.09 t/s (slower; larger B pack and SLM).
- Fused gate_up with the F16 activation cache: 42.41 vs 43.14 t/s (slower,
  stays `GGML_SYCL_FG_SIMT=1`). The `GGML_SYCL_GATEUP_KSLICE=1` run measured
  42.29 vs 43.14 t/s, but at that point the branch required F32 src1 while
  the cache supplied F16, so K-slice did not engage; the later F16 K-slice
  change below makes it default and active.

Not attempted: XL device-side MMID/MMQ-with-ids prefill, L dense oneDNN tuning
and FA kernel rewrite, B-only prefetch, oneDNN wrapper caching, N bucketing
(first-run only), and fill pacing/cache hints. Cross-queue overlap remains
blocked by the driver. Earlier rejected experiments (64x64/128x64 tiles,
partial half2, direct row-map dst writes, batched oneDNN, grouped SIMT at
N=64) remain in the sections above and are consolidated in
`inkling2-sycl.md`.

Final `-r 3 -fa off` at the cleaned build: pp512 36.96 +/- 0.05 t/s, pp1024
41.74 +/- 0.12 t/s; an earlier build before the last scale fold and more
thermal load measured 38.22/42.97 t/s. The relative pair results above are the
reliable A/B evidence.

## Gate_up cache-locality pass (2026-12-14)

The gate_up temp is 10.1 MiB per expert, 21x the 480 KiB L2 and about 85% of
the shared 12 MiB L3. Two cache-locality changes were tried on `-r 1 -fa off`;
the K-slice rows are alternating pairs at both pp512 and pp1024, while the N64
pp512 row is single runs and pp1024 is pairs.

Kept:

- Enable the existing K-slice slab path with F16 src1: the slab is 3.5-5.6
  MiB and is consumed by oneDNN immediately. Check RMS relative errors:
  IQ1_S `7.65e-7`, IQ2_XXS `7.35e-7`, IQ2_XS `7.39e-7`, IQ2_S `7.24e-7`;
  the width/type gates and 4+5 split are unchanged. Pair averages: pp512
  `38.01` vs `37.52` t/s (`+1.3%`) and pp1024 `42.78` vs `42.27` t/s
  (`+1.2%`). It is now default; unset or `GGML_SYCL_GATEUP_KSLICE=1` enables
  it, and `GGML_SYCL_GATEUP_KSLICE=0` disables it.

Tried and left out:

- 128x64/256-thread fused tile with 32 N columns per thread: one decoded A
  tile feeds 64 N columns, halving the per-expert weight decode at pp1024
  without the 512-thread occupancy loss. pp512 `37.21` vs `37.07` t/s; pp1024
  pairs averaged `42.53` vs `42.13` t/s. It keeps the half2 accumulator
  accuracy cost, and the K-slice win is similar or better without that cost,
  so the experiment was reverted.

## Code audit follow-ups (2026-12-14; addressed in 794a8fdd8 unless noted)

A read-only audit of the prefill path noted these candidates:

- SIMT down tile re-decodes A per 32-column N tile (2x at pp1024, 4x at
  pp2048) and uses the scalar f32 inner loop. Still open; the 128x64 f32 tile
  with 32 N columns per thread was tried and reverted (slower).
- RELBIAS launched one work item per (kv, token, head) and repeated the
  16-float dot with no tiling. Fixed: four kv columns per item and shared Rcur
  loads.
- CONV used scalar strided history loads, a separate state-copy kernel, and
  a full memcpy fallback when `conv_direct` is false and `dst != res`. Fixed:
  16-token sequential window, fused state store, and a small halo buffer for
  the in-place alias case.
- SITU Q8_0 compact kernel did a runtime 64-bit division per block and a
  32-element transcendental body per work item. Division fixed via a 2D grid;
  the transcendental body stays full precision.
- Manual attention used F32 score matrices and per-head oneDNN calls; FA is
  slower despite lower traffic. Mitigated: wide-row shared-memory softmax and
  fused SOFT_MAX/KQV F16 write; FA is still slower.
- `DnnlGemmWrapper::gemm` rebuilt memory wrappers, scratchpad allocation,
  and an argument map on every call even on a primitive-cache hit. Fixed:
  cached memory objects, direct exec args, 512-entry PD cache.

These were code-level observations; the original ease and FLOP-gain estimates
were estimates, not measurements.

## Audit fix pass (2026-12-15, committed as `794a8fdd8`)

Kept:

- Softmax for ncols wider than one work-group (attention ncols=1024) now keeps
  the activation values in shared memory instead of making repeated global
  passes over `dst`; the shared-memory size includes the reduction scratch.
  This is the largest win.
- `ADD + SOFT_MAX` feeding the batched KQV matmul is fused: softmax writes F16
  directly and the KQV matmul consumes it without the F32 score tensor
  conversion.
- Inkling glue: RELBIAS processes four kv columns per work item and reuses the
  Rcur dot column; CONV processes 16 tokens sequentially per work item, reuses
  the sliding input window, writes the recurrent state in the same launch, and
  uses a small per-block halo buffer for the in-place alias case instead of
  copying the whole output; MIX dispatches the actual state-count bucket and
  uses warp reductions; SITU Q8_0 compact uses a 2D grid without the 64-bit
  division; the compact MoE epilogue caches row/scale/weight in shared memory.
- `DnnlGemmWrapper` reuses its cached memory objects and passes exec args
  directly to `dnnl_primitive_execute`; the PD cache limit is 512 entries.

Measured on `-r 1 -fa off` (same session, after the fixes): pp512 `39.48` t/s,
pp1024 `49.78` t/s (`-fa on` pp1024 `41.99`). One-chunk PPL on a 4 KB text
file (`-c 256 --chunks 1 -fa off`) was `3.4561` against CPU `3.4505`, and
`test-backend-ops -o SOFT_MAX` passes 214/214.

Tried and reverted:

- 128x64 SIMT down tile with 32 N columns per thread and f32 accumulation:
  pp512 `27.29` vs `39.58` t/s with the old 128x32 tile; much slower, so the
  down tile stays 128x32. The gate_up K-slice and down f32 accuracy cost stay
  as before.

## Working-tree optimization pass (2026-12-15, committed as `eede54100`)

After `b3ed093d9`, the pass kept (committed as `eede54100`): plain
`SOFT_MAX -> MUL_MAT` F16 fusion for the Inkling `-fa off` overlap (RELBIAS
consumes the `ADD`, so the old `ADD + SOFT_MAX` hook never fired); F16
relative-bias masks for
`-fa off`; vectorized F16 mask loads and stores; RELBIAS `KV_TILE=16` with
all-dropped mask tiles skipped and vector output stores; `vec4`-based softmax
block sizing for wide rows; one routed-row pre-gather per host MMID instead
of one gather launch per expert; and routing-skew handling in the fused SIMT
down/gate_up paths. The routing skew is large: roughly 80-105 tiny experts
(1-16 rows), 10-80 mid experts (17-128 rows), and 10-17 big experts
(129-1024 rows) per layer. Fused down now accepts `N > 0`; tiny gate_up
(`N <= 16`, IQ1_S/IQ2_*) is fused by default with f32 accumulation; tiny
tiles use 128 threads; max fused N stays 128. The earlier 135.6 GB F16 temp
estimate assumed every expert fit the fused width; under this skew big down
experts above 128 rows still materialize F16, so the 65 GB down-temp saving is
only partial.

The checkpoint binary (build stamp `b3ed093d9`, before the `eede54100`
rebuild) measured `-fa off -r 3`: pp512 `41.21 +/- 0.80` t/s, pp1024
`53.03 +/- 0.19` t/s;
one-chunk PPL `3.4652` (prior `3.4561`, CPU `3.4505`); `SOFT_MAX` backend
tests `214/214`. Reverted: SITU/CTRL_TAIL native-exp/tanh fast math (PPL
`3.4827`), exact MIX state buckets (neutral), fused max-N 256/1024
(`53.91`/`49.53` vs `54.32` t/s), and the direct down epilogue experiment
(never active under the routing skew). Full details, log paths, snapshots,
and next steps are in `docs/development/inkling2-sycl-handoff.md`.

## Tiny-expert grouped launch (2026-12-15, committed as `eede54100`)

The host per-expert loop was still issuing one fused launch per tiny expert
(roughly 80-105 experts with 1-16 rows per layer, each launch underfilling
the 80 EUs). Kept: `mmid_host_run::prepare` builds a persistent
`ctx.mmid.tiny_tile_schedule` once per ids schedule; one
`ggml_sycl_fused_dequant_gemm_tiny_grouped` launch runs all tiny experts with
`BN=16`, `WG=128`, f32 accumulation. Gate_up packs from gathered F16 rows and
down from gathered Q8_0 rows. `fg_simt_tile` stages B from all threads when
`ROWS == WG` (the BN=16/WG=128 shape has no spare threads). The host tile list
must live in the persistent MMID schedule because the tile-list host-to-device
copy is asynchronous.

The tinygroup snapshot (`~/.cache/llama-bins/tinygroup`, `libggml-sycl` hash
`c7766ef6781e3a8c79e3bcdbf56c807555899a61ed6ed8e3d8c8d144cf05a7f6`) measured
`-r 3 -fa off`: pp512 `46.50 +/- 0.23` t/s, pp1024 `57.68 +/- 0.18` t/s;
`-fa on` `-r 3`: pp512 `39.75 +/- 0.52`, pp1024 `46.91 +/- 0.28` t/s.
The follow-up README refresh on the relinked `eede54100` build reran the full
pp128-2048/`-ub 2048` table (`45.7`/`56.7` and `54.5`/`58.0` off; `39.5`/
`46.4` and `41.3`/`44.6` on). One-chunk PPL `3.4664 +/- 0.62357`; completion answered
`The capital of France is Paris.`; `GGML_SYCL_FG_SIMT_CHECK=1` p32 down check
`rms_rel=4.6e-7`. Alternating `-r 1` pp1024 pair against the previous
checkpoint: `56.89`/`57.00` vs `54.52`/`54.38` t/s (+4.5%). Reverted neutral
experiments: grouping mid down experts (17-128 rows) and skipping packed-B
zero padding. Full details and logs are in
`docs/development/inkling2-sycl-handoff.md`.

## S/M follow-up pass (committed as `38229340d`)

Kept (committed as `38229340d`):
- `src/llama-stream.cpp`: fill now chunks tensors into 4 MiB byte ranges and
  balances them by bytes across fill threads. The old tensor-count split gave
  worker 0 ~21.8 MiB and worker 1 ~221.3 MiB on a typical layer.
- `fused-gemm.cpp`: the BN=16 tiny grouped launch dispatches to 2/4/8/16
  column buckets per expert width instead of computing all 16 padded columns.
- `ggml-sycl.cpp`: gate_up K-slice width gate is now
  `GGML_SYCL_GATEUP_KSLICE_MIN_N` with default 256 (previously >16); experts
  up to 256 rows use the single full F16 GEMM.
- `gemm.hpp` / `ggml-sycl.cpp`: GQA QK and AV use one 4D broadcast oneDNN
  matmul (`gemm_gqa`) instead of eight per-KV-head primitives.
- `inkling2.cpp`: RELBIAS uses one warp per (token, kv tile) with the 16 table
  rows shared in local memory across all 24 heads; the old kernel remains for
  `n_rel % 4 != 0`.
- `softmax.cpp`: masked `-inf` entries skip the native exp call.

Measured on the working tree before the commit (binary build stamp
`6c69fc8ab (12798)`):
- one-chunk PPL: `3.4464 +/- 0.61640` (prior `3.4664`, CPU `3.4505`).
- `test-backend-ops test -o SOFT_MAX`: `214/214`.
- `-r 3 -fa off`: pp512 `46.67 +/- 0.13`, pp1024 `58.38 +/- 0.58` t/s
  (`eede54100` README table: `45.7`/`56.7`).
- Alternating `-r 1` pp1024 pairs against `baseline_sm` (old head) ranged from
  `+1.9%` to `+5.1%` across sessions; pooled runs were ~`55.9` old against
  ~`57.8-58.0` new t/s.

Tried and not kept:
- Dense weight F16 cache trial (1400 MiB budget, trial env
  `GGML_SYCL_DENSE_WCACHE_MIB`, removed with the revert): pp1024 `54.52`
  vs `56.92` t/s (-5.7%), reverted (memory pressure).
- Compact gate_up F16 was assessed as net traffic worse without an F16 GEMM
  destination (F32 GEMM output + conversion adds a pass); left unchanged.

## Hybrid GPU prefill / CPU decode pass (committed as `569bcbee4`)

Goal: use the fast GPU ring for prompt processing and the CPU for token
decode, using one shared KV/recurrent cache instead of copying state between
devices.

Committed as `569bcbee4` on branch `hybrid-prefill-decode`. The binary was
linked before the commit, so it reports build stamp `f58161f53 (12800)`.

Implemented in `569bcbee4`:

- `include/llama.h` / `src/llama-cparams.h`: `llama_context_params.hybrid_decode_cpu`;
  `common/arg.cpp` adds `--hybrid-decode-cpu` / `--no-hybrid-decode-cpu`
  (`LLAMA_ARG_HYBRID_DECODE_CPU`), and common tools enable stream weights and
  disable op offload when it is set (later cleanup validates the final config
  and rejects conflicting flags at parse time); `tools/llama-bench` adds
  `--hybrid-decode-cpu <0|1>`.
- `src/llama-graph.h` / `src/llama-graph.cpp`: explicit `llm_graph_phase` on
  `llm_graph_params` / `llm_graph_context` (named `prefill` in the initial
  commit); graph reuse checks it; the stream
  ring is skipped when `!prefill` (phase is `n_tokens > n_seqs_unq`).
- `src/llama-context.h` / `src/llama-context.cpp`: `graph_force_cpu()` (later
  unified as `apply_phase_backend()`) assigns every decode graph node and leaf
  to the CPU backend; phase switch synchronizes and drains stream prefetch;
  `resolve_fused_ops` probes the prefill phase with at least 2 tokens when
  hybrid is enabled; `sched_reserve` reserves prefill and token-generation
  schedules.
- `src/llama-impl.h` / `src/llama-impl.cpp`: the initial commit added
  `llama_backend_dev_shared_buft()` to resolve the SYCL shared buffer and
  reused it in `src/llama-stream.cpp`; `f471b5924` replaced this with the
  generic `ggml_backend_dev_shared_buffer_type()` proc-address contract in
  `ggml-backend`, `llama_memory_opts` / `llama_kv_cache_opts`, and the
  `stream_ring` / `stream_tickets` split in `src/llama-stream.cpp` (`182b8b6ec`).
- `ggml/src/ggml-sycl/ggml-sycl.cpp`: `SYCL0_shared` uses a buffer interface
  with `is_host = true`, so the CPU backend accepts the shared USM buffer.
- `src/llama-kv-cache.*`, `src/llama-memory-recurrent.*`,
  `src/llama-memory-hybrid*`, `src/llama-model.cpp`: optional `shared` cache
  allocation path; Inkling's `llama_memory_hybrid_iswa` allocates both the
  attention KV cache and recurrent state in `SYCL0_shared` when hybrid is
  enabled.
- Context creation validates hybrid mode: host weights, a shared GPU buffer,
  and host-accessible context memory are required; otherwise it warns and
  disables hybrid. It forces KV offload on when hybrid is enabled.

Build:
- Incremental build with `cmake --build build-sycl --target llama-cli llama-bench -j 12`
  initially failed because `llama-context.cpp` needed `ggml-impl.h` for
  `ggml_cgraph`; fixed and rebuilt successfully. `llama-completion` already
  exists in `build-sycl/bin`.
- Build hashes at `569bcbee4`: `libggml-sycl.so.1.0.0`
  `afc4ab74ea6b6359fa70d5d62cc845d2f2dc504d36d50b2d7089dc439a2a002f`;
  `libllama.so.1.0.0`
  `0edb006b487db31c766316a4f51c6eb979bb1892a2806f8c59b32257602d39a4`;
  `libllama-bench-impl.so`
  `2dcaf59a8edf538a98bf5a280e94976e18cc51375807c8aef847895d9975470b`.
  Current build hashes are in `inkling2-sycl-handoff.md` (the build directory
  has mixed rebuild stamps).

Validation for `569bcbee4` (`-fa off`, `-t 10`):

- pp512 hybrid (`-r 1`): `46.23 t/s`, same range as the existing prefill
  table (`45.7`/`46.67`).
- tg128 hybrid (`-r 1`, n_ctx=128): `3.68 t/s`; the shared context still had
  the `1221.70 MiB` ring allocated (`1273.36 MiB` total shared context).
- one-chunk PPL (`docs/development/ppl.txt`, `-c 256 --chunks 1`): `3.4515 +/- 0.61841`
  (earlier GPU `3.4464`, CPU `3.4505`).
- completion with the manual Inkling template prompt and
  `--no-conversation`: `The capital of France is Paris. ...`.
  `-c 512` reported `1321.36 MiB` shared context (`1221.70` ring + `96.00`
  KV + `3.66` RS).
- `llama-bench -p 24 -n 0`: `0.35 t/s`, wall ~70 s; the completion prompt
  eval was `64.5 s` for 24 tokens and decode `14.0 s` for 23 tokens. Short
  prompts are dominated by the fixed ring fill; the prompt-eval phase prints
  nothing, so it looks hung, then CPU decode saturates the CPU with low disk
  use.
- `-fa on`/`-fa auto`, quantized KV, multi-turn decode -> prefill, and a full
  test-backend-ops run were not done for this pass (FA and quantized-KV
  wiring was checked later; see the caveats below).

Observed caveats:

- `llama-cli --jinja` now works: the parser adds the assistant
  `<|message_model|>` header for Inkling 2 templates that omit
  `add_generation_prompt`. The SYCL shared-buffer ring reorder fix in
  `3ab9625fa` also stops short prefills (including the server 2-token probe)
  from corrupting the ring layout. `llama-completion --no-conversation` with
  the full template prompt works too.
- The phase test is `n_tokens > n_seqs_unq`: parallel multi-sequence decode
  with one token per sequence maps to CPU decode; no server or parallel-client
  regression test covers it yet.
- No `-n` limit on `llama-cli` can make the model appear to wander forever;
  use an explicit `-n` for tests.
- The fit simulation at context creation uses `no_alloc` and logs
  `hybrid decode CPU needs host weights and a CPU-writable GPU cache buffer,
  disabling`; the real context enables hybrid and uses `SYCL0_shared`.
- `SYCL0_shared` is now `is_host = true`; this was tested for the hybrid path
  and ring prefill, but not with the full backend test suite.

## CPU affinity fix (2026-12-16, committed as `718c96ecf`)

`llama-bench` with `-p ... -n ...` in one invocation, or `-n 32,128`, ran the
first test normally and then stalled on one core at 100% for the second test.
Root cause: `ggml_graph_compute` applied the OpenMP per-worker affinity to the
calling main thread (worker 0); `clear_numa_thread_affinity()` is a no-op
unless NUMA is enabled, so the main thread stayed pinned to CPU 0. The next
`ggml_threadpool_new_impl` built its default mask from `sched_getaffinity(0)`,
saw only CPU 0, and pinned every OpenMP worker to CPU 0.

Kept: `ggml/src/ggml-cpu/ggml-cpu.c` saves the main thread affinity before the
OpenMP parallel region and restores it after `clear_numa_thread_affinity()`.

Validation (`-fa off`, hybrid enabled, build stamp `718c96ecf (12811)`):

- `-n 8,16 --no-warmup`: `tg8` `1.28`, `tg16` `2.75` t/s (before: `1.32`,
  `0.31`; all workers moved to CPU 0); main/worker affinity stays `0-11`
  across tests.
- `-n 16,32`: `tg16` `2.50`, `tg32` `3.37` t/s, both complete.
- `-p 16 -n 4`: `pp16` `3.35`, `tg4` `0.77` t/s (before `tg4` `0.26`).

Logs: `/tmp/opencode/repro_pn.*`, `repro_nn.*`, `aff.*`, `fix_pn.*`,
`fix_nn.*`, `fix_nn2.*`.

## Hybrid decode CPU default (2026-12-16, committed as `9f225d657`)

Kept: `common_params::hybrid_decode_cpu` and `llama-bench`'s
`--hybrid-decode-cpu <0|1>` default to true. Common tools use
`--no-hybrid-decode-cpu` and `llama-bench` uses `--hybrid-decode-cpu 0` to
disable it. Hybrid still requires streamed host weights and disabled op
offload, so conflicting `--no-stream-weights`/`--op-offload` (or
`--stream-weights 0`/`-opo 1`) flags fail unless hybrid is disabled; the
parse error messages mention the opt-out. `llama_context_default_params()`
remains false for direct API callers.

Validation: `test-arg-parser` passes (default-on, explicit flag, conflicts,
opt-out order independence); `llama-bench --help` reports default 1; a
minimal `llama-bench -p 8 -n 1 -r 1 -fa off --no-warmup` run without the flag
used hybrid (`SYCL0_shared context = 1273.36 MiB`); conflict error paths exit
1 with the opt-out hint. Logs: `/tmp/opencode/default_hybrid.*`,
`lb_conflict*`, `test_arg_hybrid_default.out`, `build_hybrid_default.log`,
`build_after_default_commit.log`.

## CPU Inkling2 fusion overlap fix (2026-12-16, committed as `6caa0b1c9`)

The two cleanup commits `d9fca5f08` and `6c407ac59` were reverted by
`457e6144a` and `a101581db`, restoring the `db3b41e5e` code tree before this
fix. Hybrid `-fa off` decode corrupted output because the CPU Inkling2
relbias matcher took the non-mask branch for the F32 mask graph (the mask
branch requires the F16-to-F32 cast node) and that branch did not reject an
output overlapping a read input. The hybrid decode compute-buffer layout
triggered the alias. `6caa0b1c9` adds overlap guards to the CPU relbias,
conv (static and dynamic), mix, ctrl-tail, and mmid-scale matchers, plus the
missing ctrl-tail layout checks. CPU prefill keeps the fusion when no overlap
occurs and falls back to unfused ops when it does.

## SYCL relbias fusion allocation, FA bias folding, and throughput fix (0d4dfd9f0, 4136ae894, fa1803724)

`0d4dfd9f0` (`sycl : skip alloc for fused Inkling2 relbias intermediates`):
the SYCL Inkling2 relbias fusion ran after `ggml-alloc` reserved the graph, so
the skipped F32 `GET_ROWS`/`CONT`/`ADD` intermediates and the F16 mask cast
stayed in `SYCL0 compute`. At `n_ctx=16384`, `n_ubatch=1024` this was about
3 GiB of the 3549.34 MiB buffer. `ggml_backend_sycl_graph_optimize()` now
matches the chain before allocation, marks its non-view intermediates with
`GGML_TENSOR_FLAG_NO_ALLOC`, and uses `add_alloc_dep` to keep the external
relbias sources alive until the fused node. `ggml-alloc` skips the flagged
tensors.

`4136ae894` (`sycl : fold Inkling2 relbias into flash attention`): when the
relbias chain feeds `FLASH_ATTN_EXT`, the final per-head F16 mask is also
no-alloc and its bias is computed on the fly in the TILE kernel from
`tab`/`Rcur`/`pos`/raw mask attached at FA `src[6..9]`. The compute loop skips
the relbias chain when its destination is no-alloc, and FA forces TILE when
`src[6]` is set. Fusion is restricted to prefill (`Q->ne[1] >= 32`), head dim
128, F16 raw mask, single stream, no `kv_rows`/sub, and `n_rel % 4 == 0`.
`GGML_SYCL_INKLING2_FA_BIAS=0` restores the materialized-mask path.

Memory (`SYCL0 compute`, hybrid q4_0 `-fa on`): pp1024 dropped from 408.34 to
267.16 MiB after no-alloc (the fold is absorbed by another peak there);
pp2048 dropped from 601.34 to 333.16 to 280.16 MiB after no-alloc and the FA
fold. At 16K the fold should cut the remaining ~1.2 GiB to roughly
0.4-0.5 GiB; the 16K run was not done here.

Validation: `0d4dfd9f0` rechecked hybrid `-fa off` one-chunk PPL `3.4485` and
q4_0 `-fa on` `3.7383` (`build ac9772de2 (12826)`). For `4136ae894` on this
busy host (`build 0d4dfd9f0 (12827)`), q4 PPL ranged `3.78-3.80` with the fold
and `3.73-3.76` with `GGML_SYCL_INKLING2_FA_BIAS=0` (ranges overlap; GPU logits
are not bit-reproducible), pp256 completed at `31.99 t/s`, and a greedy
completion A/B diverged after several tokens, so logits-level equivalence and
other-text PPL remain open.

Throughput indications (single `-r 1` runs while the PC was in use; not a clean
A/B): hybrid q4_0 `-fa on` pp256 `33.4` baseline (`-r 3`) / `31.66` no-alloc /
`32.0` fold; pp1024 `46.3` / `44.23` / `40.63`; pp2048 `41.1` / `38.29` /
`33.12` t/s. The fold appeared to cost ~8-13% versus no-alloc only in those
runs.

`fa1803724` (`sycl : optimize Inkling2 folded relbias in flash attention`):
`flash_attn_tile_iter` now caches per-column `Rcur` in registers for
`n_rel == 16`, prefetches table rows and caches raw mask offsets before KQ
compute, and has a dedicated `cpw == 1` path for both KV positions.
`launch_fattn_tile_switch_ncols2` groups 3 GQA heads (`ncols=6`, 2 tokens x
3 heads) for fused head-dim-128 `gqa_ratio % 3 == 0` calls so the heads share
the folded bias inputs. Paired `-r 3` hybrid q4_0 `-fa on` pp1024 runs
measured 46.2-47.5 t/s with the fold versus 44.5-46.4 t/s with
`GGML_SYCL_INKLING2_FA_BIAS=0`; `SYCL0 compute` stayed 267.16 MiB. Paired
one-chunk q4 PPL measured `3.7708` vs `3.7403`. Other sizes were not
A/B-tested against `GGML_SYCL_INKLING2_FA_BIAS=0`; the README tables at that
pass were refreshed at `fa1803724` in `eb38046ad` (logs
`/tmp/opencode/readme_refresh_*`). Logs:
`/tmp/opencode/ab_pp1024_*`, `ppl_final_*`, `ppl_ncols6_*`,
`ppl_relbias_noalloc_faoff2.*`, `ppl_relbias_fix2_q4.*`,
`bench_faoff_fix2.*`, `bench_relbias_fix2_pp1024.*`,
`bench_fa_bias_pp*.{out,err}`, `ppl_fa_bias_*.{out,err}`,
`comp_bias_*.{out,err}`.

64K context memory footprint (q4_0, dropped-run memory print; stopped before
timing row): at build `fa1803724 (12830)` with `-p 65536 -n 0 -ub 1024
--stream-weights 1 --hybrid-decode-cpu 1 -fa on -ctk q4_0 -ctv q4_0`,
`SYCL0_shared context = 1895.11 MiB` (`1221.70` ring + `673.41` q4_0
KV/RS), `SYCL0 compute = 841.16 MiB`, `SYCL_Host compute = 414.04 MiB`,
non-reclaimable `3150.31 MiB`, `CPU_Mapped = 7393.18 MiB`, total
`10543.49 MiB`. Long-context peaks are the q4_0 K/V F16 staging and the
host mask/position inputs; no throughput was measured.

Working-tree q4_0 prefill pass (2026-12-19): native q4_0 TILE removes the
F16 K/V staging for the folded Inkling 2 path; the same 65K run prints
`SYCL0 compute = 660.16 MiB`, non-reclaimable `2969.31 MiB`, total
`10362.49 MiB`. Paired r1 pp1024/2048/4096 native vs staged was
`49.06` vs `48.05`, `42.20` vs `40.73`, `37.83` vs `36.69` t/s; paired r3
pp1024 after the split-K/cache changes was `48.74`/`48.50` vs
`46.32`/`46.25` t/s. One-chunk q4_0 PPL is `3.8178 +/- 0.77092`. Rejected:
item 4 easy TILE edits (-7.5% r1 pp1024), folded `cols=12` at 192/384
threads (-2.5%/-7% r1 pp1024). The combined r3 run with browser activity
(`49.45` vs `43.29`) is biased and not used.

## Hybrid quantized KV perplexity (2026-12-16)

One-chunk PPL on the frozen 4000-byte excerpt `docs/development/ppl.txt`,
`-c 256 --chunks 1 -ngl 99 --stream-weights --hybrid-decode-cpu -t 10`, model
`Inkling-2-Mini-UD-IQ1_S.gguf`:

| KV type | extra flags | PPL |
|---|---|---:|
| F16 | `-fa off` | `3.4485 +/- 0.61709` |
| F16 | `-fa on` | `3.6593 +/- 0.71963` |
| q4_0 | `-fa on -ctk q4_0 -ctv q4_0` | `3.7401 +/- 0.77308` |
| q8_0 | `-fa on -ctk q8_0 -ctv q8_0` | `3.7664 +/- 0.77029` |

These values are only comparable on this exact text and command; quantized V
requires `-fa on`. The table predates the per-token sink fix; the chunked FA
pass measured F16 `3.4375` and q4_0 `3.4775` in the same one-chunk shape. The
q4_0 and q8_0 difference is inside the one-chunk uncertainty, and `-fa on`
changes the attention path relative to `-fa off`.
Earlier one-chunk PPL values from other builds differ by about 0.01-0.02
because of kernel rounding and one-chunk noise.

## Remaining work

| item | potential | effort |
|---|---:|---|
| Device-side MMID / MMQ-with-ids prefill | +5-10% | XL |
| Out-of-order queue / second stream (blocked: the driver serializes submissions, probe 1.00x) | 0 | - |
| Cache hints / fill pacing (`annotated_ptr`, `large_data`, fill threads) | +? | S-M (byte-balanced chunk fill done in `38229340d`) |
| B-only prefetch / double buffer | +1-3% | M |
| Gate/up pack dedup (8x) or the down GLU into the B pack | +1-2% | M |
| Dense wide-N tile / oneDNN tuning | +2-4% | L |
| Remaining glue fusion: norm+add, norm+matmul, `get_rows`/strided `cpy`/`set_rows` | +1-2% | M-L |
| N bucketing | first-run only | S |
| oneDNN memory/args caching (PD cache is done) | done in `794a8fdd8`: memory objects cached, direct exec args, 512-entry PD cache | - |
| Wide-row shared-memory softmax + SOFT_MAX/KQV F16 fusion | done in `794a8fdd8`: pp1024 49.5 vs 43.0 t/s (`-r 3`, README), softmax tests 214/214 | - |
| Inkling glue tiling: RELBIAS/CONV/MIX/SITU/MoE epilogue | done in `794a8fdd8`: see Audit fix pass section | - |
| K-split the per-matmul tile | rejected post-head: 2/3 split neutral (43.21/43.32 vs 43.32) | - |
| Down MMID weighted sum / dst staging | done post-head: compact epilogue reads the expert-major buffer through the row map; finish scatter skipped | - |
| Gate_up compact SITU + scale MUL fold (Q8_0 and F32) | done post-head: supports Q8_0 and F32; all 48 model layer executions use Q8_0; scatter plus scale MUL traffic skipped | - |
| Gate_up F16 activation cache (4.5 MiB / 4.7 MB for 1024 tokens) | done post-head: +2.1% pair (41.65 vs 40.81) | - |
| 64-row fused tile with 128 threads | rejected post-head: 42.26 vs 43.14 (slower) | - |
| Float B pack for Q8_0 down | rejected post-head: 42.11 vs 43.09 (slower) | - |
| Fused wider gate_up with F16 activation cache | left opt-in: 42.41 vs 43.14 (slower); tiny gate_up fused default grouped in `eede54100` | - |
| Post-scheduler SYCL relbias no-alloc pass | done in `0d4dfd9f0`: pp1024 `SYCL0 compute` 408.34 -> 267.16 MiB; pp2048 601.34 -> 333.16 MiB; PPL rechecked | - |
| SYCL relbias FA bias fold | done in `4136ae894`: final F16 mask no-alloc; pp2048 `SYCL0 compute` 333.16 -> 280.16 MiB; `fa1803724` TILE prefetch/cache + 3-head GQA grouping made pp1024 A/B faster than disabled with unchanged memory; README refreshed in `eb38046ad`; other sizes A/B and logits checks still open | - |
| Chunked oneDNN FA with per-token sinks and folded relbias | done in `c88c42717`: q4_0 pp1024 `57.66`, F16 pp1024 `55.77`, pp2048 `-ub 2048` `63.28`/`64.61` t/s (`-r 3`); 65K `SYCL0 compute` unchanged `660.16` MiB; backend `sinks_2d=1` 6/6; full logits/greedy/multi-turn checks, q8_0 model PPL, and optional F16 bind/per-head mask scan/strided C remain open | - |
| Gate_up per-expert src1 gather (small buffer instead of 72 MiB staging) | done; buffer residency win, clock neutral | - |
| 64x64 fused tile with 256 threads | rejected: 39.38 vs 41.44 off (slower) | - |
| Partial half2 accumulation (widen every 4 or 8 K) for the fused tile | rejected: neutral (40.89 vs 40.78), accuracy risk | - |
| Direct row-map dst writes from the fused tile | rejected: 40.94 vs 41.80 off (slower) | - |
| Batched oneDNN | rejected: 9.37/11.94/12.46 vs 26.21/32.77/35.97 at pp256/512/1024 | - |
| K-slice width gate (skip decode and N <= 16/32 prefill) | done; F16 src1 now supported and default; default K-slice threshold is >256 rows in `38229340d` | - |
| K-slice 4+5 superblock split (two GEMMs instead of three) | done; 41.72 vs 40.69 for 3-slice (`-r 1`, direct-dst build); default with F16 src1 (+1.2-1.3% pair) | - |
| 128x64/256-thread fused tile (32 N cols per thread) | rejected: pp512 +0.4%, pp1024 +0.9%, keeps half2 accuracy cost | - |
| 128x64 f32 SIMT down tile (32 N cols per thread) | rejected in `794a8fdd8`: 27.29 vs 39.58 t/s at pp512 (slower) | - |
| Fix quantized src1 row offset in `ggml_sycl_op_mul_mat` (latent outside Inkling) | done (correctness) | - |
| Q8_0 B pack: one work item per 32-value block (load block once) | done | - |
| OneDNN PD/primitive cache | done | - |
| Byte-balanced chunked stream fill | done in `38229340d` | - |
| Tiny-expert narrow 2/4/8/16 column buckets | done in `38229340d` | - |
| GQA QK/AV one 4D broadcast oneDNN matmul | done in `38229340d` | - |
| RELBIAS head-shared table loads + masked softmax exp skip | done in `38229340d` | - |
| Dense weight F16 cache trial | rejected: 54.52 vs 56.92 t/s, memory pressure; reverted | - |
| Compact gate_up F16 | assessed: worse net traffic without F16 GEMM dst; not implemented | - |
| Hybrid GPU prefill / CPU decode with shared KV/recurrent cache | committed as `569bcbee4`; fixes `3ab9625fa`; cleanups `f471b5924` / `182b8b6ec`; OpenMP main-thread affinity restore `718c96ecf` (combined `-p ... -n ...` and multi-size decode runs now complete); hybrid decode CPU default on in `9f225d657` (conflicting stream/op-offload flags need the explicit opt-out); current README hybrid `-r 3` tables from `c88c42717` (FA on/q4_0) and the `d41ffe56a` refresh (FA off), including tg32/tg128; CPU fusion overlap fix `6caa0b1c9`; one-chunk quantized-KV PPL on `docs/development/ppl.txt` and llama-cli multi-turn work; quantized-KV logits/other texts, `kv_unified` fallback, and server/parallel decode remain open | - |

The audit leaves these scalar on purpose: the plain unary ops
(sigmoid/log/clamp), `scale_f32`, and `k_sum_rows_f32`; `CTRL_NORM` is dead.
`get_rows` copies one element per thread for F32/BF16/F16 (a `float4` row copy
would help) and two values per thread for the quantized types; the Inkling
embedding and output volumes are small.

K-split is now rejected; the remaining double-digit structural candidates are
device-side MMID/MMQ-with-ids prefill (XL) and cross-queue overlap (blocked by
the driver). The previous README head table at `722a43d4c` (before the
`4969c2a5a` K-slice default and `794a8fdd8`; the K-slice pair adds +1.2-1.3%
at pp512/pp1024) was 43.0 t/s at pp1024 (42.4 at `49549bdd2`); the
`794a8fdd8` table was `-fa off` pp512/1024/2048/`-ub 2048`
`39.1`/`49.5`/`45.9`/`48.0` and `-fa on` `34.6`/`42.5`/`37.3`/`40.7` t/s.
The `eede54100` README table (`-r 3`) was `-fa off` pp128/256/512/1024/
2048/`-ub 2048` `22.4`/`34.8`/`45.7`/`56.7`/`54.5`/`58.0` and `-fa on`
`21.3`/`32.3`/`39.5`/`46.4`/`41.3`/`44.6` t/s. The `-r 1` reference after
`794a8fdd8` is pp512/pp1024 `39.48`/`49.78` t/s `-fa off` and pp1024 `41.99`
t/s `-fa on`. The post-head compact/caching folds are worth
roughly 1-4% in same-session pairs (individual kept pairs: gate cache +2.1%,
scale fold +1.0%, epilogue +0.65%; not additive). The 3 TFLOPS peak is not
reachable without XMX or a better GEMM kernel.

## Caveats

- `-r 1` numbers are noisy on the shared machine. The previous README head
  table at `722a43d4c` was the `-r 3` reference (`-fa off` pp1024 `42.96 +/- 0.17`
  t/s); the previous `49549bdd2` table gave `42.4 +/- 0.34` t/s, and an
  earlier `-r 3` run at that code gave `41.41 +/- 0.31` t/s. Commits through
  `f339f9823` did not change the default path (`7a2fed4f3` gave one pp1024 at
  40.58 t/s). The K-slice is now default with F32/F16 src1 for experts above
  `GGML_SYCL_GATEUP_KSLICE_MIN_N` (default 256 in `38229340d`;
  `GGML_SYCL_GATEUP_KSLICE=0` disables it); the current README hybrid tables
  are from `c88c42717` (FA on/q4_0 at build `94de01247 (12834)`) and the
  `d41ffe56a` refresh (FA off at build `d41ffe56a (12833)`): `-fa off`
  pp128/256/512/1024/2048/`-ub 2048` `24.4`/`36.9`/`48.6`/`58.7`/`57.2`/`62.3`,
  `-fa on` `23.9`/`35.4`/`46.0`/`55.8`/`56.9`/`64.6`, and q4_0 `-fa on`
  `23.6`/`35.9`/`47.3`/`57.7`/`56.2`/`63.3` t/s, plus `tg32`/`tg128`. The
  earlier `fa1803724` table was `-fa off` `24.5`/`37.8`/`49.1`/`59.8`/`58.2`/
  `63.2`, `-fa on` `23.8`/`34.0`/`40.6`/`46.8`/`40.8`/`44.5` t/s; the earlier
  `182b8b6ec` table was
  `21.8`/`35.3`/`46.6`/`57.7`/`55.6`/`59.1` and
  `19.7`/`30.1`/`39.1`/`46.9`/`41.6`/`45.9`; the earlier `eede54100` table
  was `22.4`/`34.8`/`45.7`/`56.7`/`54.5`/`58.0` and
  `21.3`/`32.3`/`39.5`/`46.4`/`41.3`/`44.6`; the previous `794a8fdd8` table
  was `39.1`/`49.5`/`45.9`/`48.0` and `34.6`/`42.5`/`37.3`/`40.7`. The
  K-slice pair adds +1.2-1.3% at pp512/pp1024. The follow-up
  `38229340d` measured `-r 3 -fa off` pp512/pp1024 `46.67`/`58.38` t/s
  before the hybrid table refresh. The `794a8fdd8` `-r 1`
  reference is pp512/pp1024 `39.48`/`49.78` t/s `-fa off` and pp1024 `41.99`
  t/s `-fa on`.
- The post-head trial pass after `881f5e3eb` (gate_up F16 activation cache,
  compact SITU/epilogue, scale MUL fold) is committed as `722a43d4c`. Its
  same-session pair results are in the Audit trial pass section; its full
  README head run at that commit measured `42.96 +/- 0.17` t/s at pp1024 (`-r 3 -fa off`)
  and `38.08 +/- 0.17` t/s at pp512. An earlier cleaned-build run during host
  drift measured `41.74 +/- 0.12` t/s at pp1024.
- Same pp512 FA off has ranged 31.4-49.1 t/s across sessions. The pp1024
  numbers drift by 1-2 t/s between sessions.
- The GPU starts near 1.2 GHz / 12-13 W and settles around 1.0 GHz / 8 W at
  the package PL1. The first rep is a boost sample, the longer pp2048 rows
  sit at the sustained state, and airflow/fan and the power profile change
  the sustained clock. Use `-r 3` and compare back to back.
- The 22-23.5 t/s readings were a CPU0 cap, not the code. `cpu0` had
  `scaling_max_freq=400000`; `cpu1-3` were 4.4 GHz and the E-cores 3.3 GHz.
  `intel_pstate` `max_perf_pct=100` and `platform_profile=performance` were
  fine. Restoring `policy0/scaling_max_freq` to 4400000 returned pp512 to the
  32-35 range. Check `cpu0` before trusting a slow run.
- The PPL is model-sensitive. The earlier 5.8-5.9 values (default 5.8692;
  glue 5.8948; f32 fused 5.8986; half2 decode 5.9432; current default down
  5.8998 against 5.8943 eager; half2 down 6562, separate from half2 decode)
  are from the multi-chunk `prompt2.txt` runs. The K-slice values are
  pre-cache one-chunk runs: baseline 6.7998/6.8094 against 6.7479/6.7524, with
  the direct check at ~7e-7 RMS relative error. The F16-src1 check is also
  ~7.2-7.6e-7 RMS relative error. After `794a8fdd8`, one-chunk PPL on a 4 KB
  text file (`-c 256 --chunks 1 -fa off`) was `3.4561` against CPU `3.4505`;
  `test-backend-ops -o SOFT_MAX` is 214/214; the `38229340d` working tree
  measured one-chunk PPL `3.4464 +/- 0.61640` and `SOFT_MAX` `214/214`; no
  multi-chunk PPL rerun was done. The controlled pair for the sink
  fix + float4 + folds is 5.8844 -> 5.8874 on `prompt2.txt` (`-c 256`); the
  sink fix is a small correction in practice. The differences are sum-order
  or dequant rounding, not kernel bugs. The half2 decode stays opt-in.
- The GLU is fused through `ggml_situ_split_q8_0` on the Q2_0/NVFP4 down
  layers; all 48 layer executions in this model use that path, while F32
  `ggml_situ_split` is the fallback for other down types/configs. The compact
  SITU fold handles both, including the per-expert scale MUL. The `CTRL_NORM` matcher is
  dead: `control()` splits the down projection instead of the
  `RMS_NORM RMS_NORM CONCAT`. The down + weighted sum is fused through the
  compact epilogue; the chain is
  `MUL_MAT_ID -> MUL(weights) -> VIEW_2D x K -> ADD`, not `SUM_ROWS`.
- Depth 3 (4 slots, 1628.94 MiB) measured 33.20 against 32.70 for depth 2 in
  one pair; the ring cost is +407 MiB. The +1.5% is inside noise.
- The batched oneDNN run and the earlier PPL work triggered an OOM in
  `llama-perplexity -c 64` (n_seq=32 on the 7.5 GiB host). The `-c 256` runs
  completed.
- In the optimization pass, `--no-stream-weights` was never used; the ring
  and direct fill were active in every run. The later CPU check used
  `--no-stream-weights -ngl 0`.
- Hybrid CPU decode is the default since `9f225d657` and still pins the full
  ring; on this 7.5 GiB host the CPU decode speed is below the CPU-only
  warm-cache range because the pinned ring and model compete for RAM
  (the current `tg32`/`tg128` README rows were measured in combined
  `-p 0 -n 32,128` runs in `c88c42717` for FA on/q4_0 and the `d41ffe56a`
  refresh for FA off; before the `718c96ecf` affinity fix they had been
  measured in separate invocations). Passing
  `--no-stream-weights` or `--op-offload` (or
  `--stream-weights 0`/`-opo 1`) requires `--no-hybrid-decode-cpu` in common
  tools or `--hybrid-decode-cpu 0` in `llama-bench`. Short prompts
  pay the full ring fill (`pp24` 0.35 t/s in the initial pass);
  hybrid `-fa off` decode was fixed and verified at `6caa0b1c9`; `-fa on`/
  `-fa auto` and quantized-KV wiring was checked later at the throughput
  level; quantized-KV PPL was measured on `docs/development/ppl.txt`, but
  logits comparisons and other texts, `kv_unified` fallback, and
  server/parallel cases remain open; llama-cli multi-turn (including
  quantized KV) works.

## Chunked oneDNN FA pass (2026-12-19, committed as `c88c42717`; base `94de01247`)

- Phase 0 sink fix: shared `fattn_sink_value` in `fattn-common.hpp`; TILE/VEC token indexing fixed; CPU `flash_attn_ext` reference fixed; per-token 2D sink tests added.
- Phase 1/2/3: new `fattn-onednn-chunked.{hpp,cpp}` with folded Inkling relbias, per-token sinks, F16/q4_0/q8_0 staging, online softmax, cached GPU mask chunk scanning, and destination-tile zeroing/skipping. Scratch in `ggml_sycl_fattn_extra`.
- Phase 0 tests: backend `sinks_2d=1` covers F16, q4_0, q8_0, multi-token TILE, VEC, and 1024-token Q; the CPU `flash_attn_ext` 2-D sink reference was fixed.
- Validation: `sinks_2d=1` 6/6 default and KV=96; `CHUNK_Q=128` + `CHUNK_KV=128` 1024-token case passed; folded/non-folded pp1024 first-64-float diagnostics relative RMS `0.00015-0.0013` (max abs `0.003`, logs show `ONEDNN_CHUNKED`/`TILE`); one-chunk PPL (chunked vs TILE) F16 `3.4375` vs `3.4403`, q4_0 `3.4775` vs `3.4633`; separate `-lv 5` q4_0 PPL logged `ONEDNN_CHUNKED` for 48 calls (`/tmp/opencode/ppl64_lv5.err`); `-r 3` q4_0 pp512/1024/2048 and pp2048 `-ub 2048` `47.32`/`57.66`/`56.21`/`63.28` t/s (pp4096 r1 `54.36`); F16 `46.00`/`55.77`/`56.88`/`64.61` t/s; 65K memory unchanged `660.16` MiB `SYCL0 compute` / `10362.49` total.
- Not validated: full logits/greedy/multi-turn equivalence, other-text PPL, q8_0 model PPL, or a multi-chunk PPL reference; `--chunks 2` completed only. Optional F16 KV direct-binding, per-head mask scanning, and strided C output remain open.
- README benchmarks were refreshed in the same pass (recorded in `c88c42717`; measurement build `94de01247 (12834)`); nothing pushed.
