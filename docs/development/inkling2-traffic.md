# Inkling 2 pp1024 GPU traffic

This note estimates the GPU read+write traffic of one pp1024 prefill of the
full model, after the relative-bias and short-conv fusions. It is an
analytical model, not hardware counters: each tensor is counted once per op
that reads or writes it, with the fusions that actually fire. It is a snapshot
of the build after `72f33fe5b`.

## Method

- The graph has 48 layer executions: the 24 physical layers, with the loop core
  (layers 6-17) run three times.
- The Inkling2 glue chains that fire on SYCL in this snapshot are `MIX`,
  `RELBIAS`, `CONV` (static and dynamic) and `CTRL_TAIL`. The `CTRL_NORM`
  matcher is unused. A fused kernel reads its external sources and writes the
  final destination; the elided intermediates are not counted. Later fusions
  (`ADD + SOFT_MAX`, `MUL + L2_CLIP`, the MoE epilogue, topk-moe, the
  post-head compact SITU/epilogue folds, and the `794a8fdd8` wide-row softmax
  and fused SOFT_MAX/KQV path) are listed in Fusion audit / Changes since and
  are not re-tabulated here.
- The shapes: `E=2304`, `H=24`, `KV=8`, `D=128`, `FF=1152`, `TOPK=8`,
  `T=1024`, `n_rel=16`, `n_conv=4`.
- A temporary graph walk (`GGML_SCHED_STATS`) summed the scheduler's per-op
  bytes to check the big terms at the time: `GET_ROWS` 9.6 GB, `CONT` 27 GB,
  `SOFT_MAX` 13.8 GB, `MUL_MAT_ID` 20.6 GB, `GLU` 7.4 GB. The instrumentation
  was removed.

## Traffic

| category | `-fa off` GB | `-fa on` GB | FLOP/byte |
|---|---:|---:|---:|
| MoE expert weights | 13.3 | 13.3 | 214 (with the activations) |
| MoE activations | 15.9 | 15.9 | 214 (with the weights) |
| attention projections | 6.9 | 6.9 | 383 |
| attention core | 26.2 | 4.4 | 24 (141 with FA) |
| relative bias | 5.1 | 2.7 | 8 |
| short convolutions | 6.7 | 6.7 | 0.4 |
| loop control | 11.5 | 11.5 | 8 |
| mix (depth attention) | 5.6 | 5.6 | 0.5 |
| clip / norm | 3.9 | 3.9 | ~0 |
| attention gate | 3.0 | 3.0 | ~0 |
| norms | 3.2 | 3.2 | ~0 |
| router | 0.8 | 0.8 | 37 |
| **total** | **102.1** | **77.9** | **94 / 124** |

The attention-core row (`26.2` GB for `-fa off`) is a pre-`794a8fdd8` upper
bound and is not re-tabulated; see Changes since.

The weights are 14.6 GB of the total, about 14%. The MoE is 29.2 GB (13.3
weights + 15.9 activations) and carries 6.26 TFLOP; the glue (relative bias,
short conv, loop control, mix, clip/norm, gate, norms) is 39.0 GB and carries
almost no FLOPs.

## FLOPs inventory

A temporary node dump of one pp1024 pass (48 splits, 10,533 nodes, 1,166
`MUL_MAT` and 96 `MUL_MAT_ID`) gives the exact GEMM arithmetic:

| group | TFLOP |
|---|---:|
| MoE expert GEMMs (96 MMIDs) | 6.262 |
| attention projections | 2.646 |
| attention core (QK^T + AV) | 0.618 |
| loop controllers | 0.116 |
| relative-bias table | 0.039 |
| router | 0.029 |
| mix | 0.006 |
| **GEMM total** | **9.716** |

The non-GEMM arithmetic is about 30 Gop: softmax 8.5, GLU (SiTU + Q8_0) 4.5,
MUL 3.8, RMS_NORM 3.2, UNARY 3.1, ADD 2.8, SSM_CONV 2.6, and the rest 1.5.

The dequant is 50.21 G weight elements per pass, about 170.6 Gop at 2-5
integer ops per element: iq2_xxs 16.99 G, q2_0 15.29, iq2_xs 7.47, iq1_s
5.44, iq2_s 2.72, nvfp4 1.02, q8_0 0.86, q6_K 0.25, q5_K 0.09, q4_K 0.07,
iq3_xxs 0.02. The F16 temp is 200.8 GB write+read (135.6 GB with the down
fusion; this snapshot predates the gate_up K-slice default).

The executed arithmetic is therefore about 9.92 TFLOP-equivalent (9.716 GEMM +
0.030 elementwise + 0.171 dequant), or 9.49 GFLOP per token. The dequant
arithmetic is only 1.7% of the GEMM; its cost is the 200.8 GB of traffic, not
the ops.

## Arithmetic intensity

The pass is 9.64 TFLOP by the model below (the exact dump above is 9.716,
within 1%): MoE 6.26, attention projections 2.64, attention core 0.62, loop
control 0.09, router 0.03, the rest negligible.

- `-fa off`: 9.64 / 102.1 = **94 FLOP/byte** for the base table
- `-fa on`: 9.64 / 77.9 = **124 FLOP/byte** for the base table

These ratios exclude the F16 temp and the MMID packs. In this pre-K-slice
snapshot, with the down fusion, the GPU-visible total is about 272 GB (102.1
base + 135.6 temp + 31.3 packs + 3.3 src1), so the modeled intensity is about
35 FLOP/byte; with the unfused down it is 9.64 / 337.5 = 28.6. Both are well
below the nominal ~100 FLOP/byte machine balance at 3 TFLOPS and 30 GB/s, so
the roofline says the pass is memory-bound in theory. Effective traffic is only
47% of the older 24.5 GB/s prefill baseline used here: at the previous README head
(`722a43d4c`, pp1024 43.0 t/s, 23.8 s) that is about 11.4 GB/s (47% of
24.5 GB/s) and 404 GFLOPS (13% of the FP16 peak); the previous `49549bdd2`
reference (42.4 t/s, 24.1 s) was 11.3 GB/s and 399 GFLOPS, and the earlier
`e9d60ee9f` reference (40.7 t/s, 25.2 s) was 10.8 GB/s and 383 GFLOPS. The
GPU-only memory-stream probe in `inkling2-sycl-session.md` reached 56.2 GB/s
under different conditions, so the measured baselines range from 24.5 to
56.2 GB/s depending on workload and the 47% share is not a hardware-limit claim.
Since `4969c2a5a` the gate_up K-slice is default with F32/F16 src1 and consumes
3.5-5.6 MiB L3-resident slabs; the 130.5 GB temp and the 272 GB total are
therefore an upper bound and are not re-tabulated hardware traffic. The pass
is not saturated on either roofline; it is latency/occupancy/fill bound, which
is why the earlier glue byte reductions were speed-neutral within noise. The
`794a8fdd8` attention traffic reduction was not speed-neutral (it raised pp1024
throughput); its bytes are not re-tabulated.

## What is not counted

- The library GEMM's per-call F16 dequant temp. The quantized weights are
  dequantized to F16 and read back: 50.21 G elements per pass, 200.8 GB
  write+read (gate_up 130.5, down 65.2, dense 5.2). The table counts only the
  quantized weight read. In this snapshot the down is fused, so the temp is
  135.6 GB (gate_up + dense, before the gate_up K-slice default); 200.8 GB is
  the unfused down.
- The CPU ring fill: about 15 GB from disk plus the ring write, on the CPU,
  sharing the same DDR.
- Cache hits: the small tensors are L2/L3 resident. The relative-bias source
  table is 16 x 1024 F32 = 64 KiB and fits L2; Rcur is 16 x 24 x 1024 F32 =
  1.5 MiB and fits L3. The gathered `kq_b` output (about 100 MB F32) and the
  score matrix are not resident.

## Cache residency

`clinfo` reports a 480 KiB global memory cache (L2), 64 KiB local memory and
a 512 max work-group; `lscpu` reports 12 MiB L3 shared with the CPU. The
relevant working sets are:

- gate_up F16 temp: 10.1 MiB per expert (130.5 GB write+read per pass), 21x
  the L2 and about 85% of the L3 for the full temp; the default K-slice uses
  the 3.5-5.6 MiB slabs below;
- MMID buffers: full staging is 72 MiB for gate_up `src1` and 72 MiB for
  `dst`, 6x the 12 MiB L3; the Q8_0 down `src1` buffer is 9.6 MiB after
  `7a2fed4f3` (below the L3). The follow-up (`49549bdd2`) used a small reused
  `src1` buffer (largest expert rows) in the per-expert path; `eede54100`
  pre-gathers all valid routed rows once per MMID into `src1_expert`; full
  `src1` staging remains for grouped and debug paths. The post-head compact folds
  still write one 75.5 MB (72 MiB) expert-major buffer per MMID for the
  epilogue/SITU consumers, but skip the extra 72 MiB scatter copy into the
  original dst layout. The gate_up F16 activation cache adds one 4.5 MiB
  (4.7 MB) buffer per split (fits the 12 MiB L3);
- packed B for the fused tile: 144 KiB for the down, 288 KiB for the gate_up;
- down weights: 0.71 MiB for a Q2_0 expert, 1.42 MiB (1.49 MB) for an NVFP4
  expert.

The gate_up K-slice (`3194e287a`, now default with F16/F32 src1) keeps the
same 130.5 GB temp traffic but uses a 3.5 MiB slab per expert (`49549bdd2`
uses up to 5.6 MiB with the 4+5 split), so the slab fits the 12 MiB L3 and is
consumed by the oneDNN GEMM immediately. The access pattern is more cache
friendly than the full 10.1 MiB temp; the bytes are not re-tabulated.

The 75.5 MB (72 MiB) compact MMID buffers and the full gate_up temp account for
most of the traffic that cannot be cache resident; the default K-slice slabs
are L3-resident. Full 72 MiB `src1` staging remains only for grouped and debug
paths. The small packed B buffers fit L2 when not
evicted. The relative-bias source table is 64 KiB and fits L2, Rcur is 1.5 MiB
and fits L3, and the streaming object is the ~100 MB gathered `kq_b` output.

## Changes since

- The relative-bias fusion removed 44.0 -> 5.1 GB (`-fa off`) and 51.5 -> 2.7
  (`-fa on`).
- The short-conv fusion removed 16.5 -> 6.7 GB. The first estimate was 25.1 GB
  because it counted the concat as `n_conv * ch * T`; the concat is
  `(T + n_conv - 1) * ch`.
- The NVFP4 F16 route and the shared F16 activation cache remove a few more GB
  (not re-tabulated); the measured speed was neutral within the session noise.
- The old float4 softmax was instruction-only (no traffic change). The
  `ADD + SOFT_MAX` fold removes the `kq + kq_b` pass over the score tensor and
  the `MUL + L2_CLIP` fold removes the clip's separate mul pass; the attention
  core (26.2 GB) and clip/norm (3.9 GB) figures above are not re-tabulated.
  `794a8fdd8` adds shared-memory values for wide softmax rows (`ncols=1024`)
  instead of repeated global passes over `dst`, and fuses `ADD + SOFT_MAX`
  into the batched KQV matmul by writing F16 scores directly, skipping the
  F32 score materialisation and conversion. The 26.2 GB attention-core figure
  is now an upper bound; the bytes are not re-tabulated.
- The host MMID src1 staging now uses the src1 type row size (`7a2fed4f3`):
  the Q8_0 down buffer falls from 36 MiB to 9.6 MiB per MMID and the extra
  non-contiguous copy is gone. Not re-tabulated.
- The gate_up K-slice (`3194e287a`) keeps the same temp bytes but in 3.5 MiB
  slabs; the follow-up uses 4+5 superblocks (up to 5.6 MiB) when K is 9
  superblocks. It now accepts F16 src1, so it works with the post-head F16
  cache and is default; pair measurements are +1.2-1.3% at pp512/pp1024. Not
  re-tabulated.
- The follow-up per-expert MMID gathered each expert's src1 rows into one small
  reused buffer instead of the full 72 MiB gate_up / 9.6 MiB down src1
  staging buffer; the copy bytes were unchanged, only the buffer residency.
  `eede54100` now pre-gathers all valid routed rows once per MMID into
  `src1_expert` (same bytes, one gather launch) and launches tiny experts in
  one grouped BN=16 SIMT kernel. Direct row-map dst writes were tried and
  reverted (slower).
- Routing logs later showed strong skew: most experts get 1-16 rows while a
  handful of big experts (>128 rows) carry most of the 8192 routed rows. The
  135.6 GB temp and the 65.2 GB down saving above assume every expert fits the
  fused down width; big down experts above 128 rows still fall back to the
  library F16 temp, so the actual savings are smaller. The compact
  folds skip the 72 MiB dst scatter copy for the down epilogue and for the
  SITU node (gate_up, Q8_0 and F32, including the per-expert scale MUL when it
  is only consumed by SITU), and cache the gate_up F16 activation once per
  split. About 7 GB/pass of gate_up scatter and 7 GB/pass of down scatter are
  removed, plus the gate_up scale MUL read/write when present; the compact
  75.5 MB (72 MiB) expert-major buffer is still written. Not re-tabulated.
- `38229340d` adds byte-balanced chunked fill (no modeled GPU traffic change),
  one 4D GQA matmul, masked softmax `-inf` exp skipping, and narrow tiny-expert
  column buckets (less padded arithmetic). RELBIAS now shares its 16 table rows
  across all heads per warp, reducing its L2 table reads, though the HBM table
  traffic was already small. The gate_up K-slice width default is now 256 rows,
  so experts with 17-256 rows materialize the full F16 temp instead of slabs;
  the slab/L3 claim applies only above 256 rows. These changes are not
  re-tabulated.
- `c88c42717` adds chunked oneDNN FA for eligible Inkling 2 prefill: Q is
  packed once per layer, each active K/V chunk is staged to F16 (from F16,
  q4_0, or q8_0), KQ and PV run as oneDNN `gemm_gqa`, and online softmax
  writes per-chunk F16 scores; the full score matrix and full per-head bias
  mask are not materialized. The `-fa on` attention-core bytes in the snapshot
  table are not re-tabulated; the 65K measured memory stays at `SYCL0 compute`
  660.16 MiB.

## Fusion audit

The GLU is already fused. `build_moe_ffn` uses `ggml_situ_split_q8_0` (SiTU
and Q8_0 in one op) when the down weight is Q2_0 or NVFP4; all 48 layer
executions of this model use those down types, so all use the Q8_0 split and
the down consumes Q8_0 there. F32 `ggml_situ_split` is the fallback for other
down types/configs; the compact SITU fold handles both. It reads the gate_up
MMID output through the row map and applies the per-expert scale MUL inline;
the 72 MiB scatter copy and the scale MUL pass where present are gone (not
re-tabulated). The remaining GLU-into-down would read the gate/up F32 in the
down B pack and apply SiTU there, saving about 2 GB.
The SiTU+Q8_0 op itself used to write a full F32 `tmp` and read it back before
the quantize; the audit estimated about 1 GB per pp1024 pass. The SYCL kernel
now computes a whole Q8_0 block per work item and writes it directly, so the
F32 temp pass is gone (not re-tabulated).

The down + weighted sum is fused. The chain is
`MUL_MAT_ID down -> MUL(scale) -> MUL(weights) -> VIEW_2D x K -> ADD x K-1`,
not `SUM_ROWS`. One kernel now reads the expert-major output once and writes
`[n_embd, n_tokens]`: the two muls (2 x 75.5 MB read and write at pp1024) and
the adds (7 x 18.9 MB read and 9.4 MB write) are gone, about 415 MB per
layer, 10 GB per pass. The compact expert-major output is still written by the
MMID and read by the epilogue; `mmid_host_run::finish` no longer scatters it.
Applying the weights inside finish/GEMM and accumulating into the final tensor
(atomics or a temp) could drop that compact buffer write too.

The `CTRL_NORM` matcher is dead. `control()` in the model splits the down
projection (`build_lora_mm(down_cur, cur_norm)` + `build_lora_mm(down_msg,
rms_norm(msg))` + `add`), so the `RMS_NORM RMS_NORM CONCAT` chain does not
exist. The split avoids the concat copy; the matcher cannot fire.

The softmax is float4 now: four columns per work item, scalar mask loads and
a float4 dst store, with the sink read once per row. Wide rows (`ncols=1024`)
use shared memory for the values and the `ADD + SOFT_MAX` result is written
as F16 directly for the batched KQV matmul, skipping repeated global score
passes and the F32-to-F16 conversion. The attention bias add is folded into
softmax (`ADD + SOFT_MAX`), which removes the `kq + kq_b` pass over the score
tensor; the clip scale mul is folded into the L2 clip (`MUL + L2_CLIP`),
which removes the separate mul pass. The SYCL sink reads
`[n_head, n_tokens]` per (head, token), matching the CPU; the CPU one-element
sink branch was fixed.

Other unfused chains: relbias+softmax and QK+relbias+softmax (the `-fa on`
path is the full fusion; chunked oneDNN FA now handles eligible Inkling 2
prefill, see README), norm+add, norm+matmul,
`get_rows`+embedding, and `CONT`+softmax. The existing fusions are MIX,
RELBIAS, CONV, CTRL_TAIL, the dense GLU, `add_unary_mul`, ADD+SOFT_MAX,
MUL+L2_CLIP, the RMS scale/mul variants, the MMID GEMM, the FA path and the
topk-moe router (routing bias included; the `scale_bias` weight norm stays
eager).
