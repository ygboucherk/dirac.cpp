# Inkling 2 pp1024 GPU traffic

This note estimates the GPU read+write traffic of one pp1024 prefill of the
full model, after the relative-bias and short-conv fusions. It is an
analytical model, not hardware counters: each tensor is counted once per op
that reads or writes it, with the fusions that actually fire. It is a snapshot
of the build after `72f33fe5b`.

## Method

- The graph has 48 layer executions: the 24 physical layers, with the loop core
  (layers 6-17) run three times.
- The fusions that fire on SYCL are `MIX`, `RELBIAS`, `CONV` (static and
  dynamic) and `CTRL_TAIL`. The `CTRL_NORM` matcher is unused. A fused kernel
  reads its external sources and writes the final destination; the elided
  intermediates are not counted.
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

The weights are 14.6 GB of the total, about 14%. The MoE is 29.2 GB (13.3
weights + 15.9 activations) and carries 6.26 TFLOP; the glue (relative bias,
short conv, loop control, mix, clip/norm, gate, norms) is 39.0 GB and carries
almost no FLOPs.

## Arithmetic intensity

The pass is 9.64 TFLOP: MoE 6.26, attention projections 2.64, attention core
0.62, loop control 0.09, router 0.03, the rest negligible.

- `-fa off`: 9.64 / 102.1 = **94 FLOP/byte**
- `-fa on`: 9.64 / 77.9 = **124 FLOP/byte**

The machine balance at 3 TFLOPS FP16 and about 30 GB/s is ~100 FLOP/byte, so
the pass sits near the balance on paper. The achieved rates are far below both
rooflines: 9.64 TFLOP / 26.8 s = 360 GFLOPS (12% of the FP16 peak) and
102 GB / 26.8 s = 3.8 GB/s (13% of the DDR bandwidth). The pass is
latency/occupancy/fill bound, not bandwidth bound. That is why the byte
reductions in the fusions were speed-neutral.

## What is not counted

- The library GEMM's per-call F16 dequant temp. The quantized weights are
  dequantized to F16 and read back: 50.21 G elements per pass, 200.8 GB
  write+read (gate_up 130.5, down 65.2, dense 5.2). The table counts only the
  quantized weight read. The down is fused by default now, so the current temp
  is 135.6 GB (gate_up + dense); 200.8 GB is the unfused down.
- The CPU ring fill: about 15 GB from disk plus the ring write, on the CPU,
  sharing the same DDR.
- Cache hits: the small tensors are L2/L3 resident; the 100 MB bias table and
  the 96 MB score matrix are not.

## Changes since

- The relative-bias fusion removed 44.0 -> 5.1 GB (`-fa off`) and 51.5 -> 2.7
  (`-fa on`).
- The short-conv fusion removed 16.5 -> 6.7 GB. The first estimate was 25.1 GB
  because it counted the concat as `n_conv * ch * T`; the concat is
  `(T + n_conv - 1) * ch`.
- The NVFP4 F16 route and the shared F16 activation cache remove a few more GB
  (not re-tabulated); the measured speed was neutral within the session noise.
- The float4 softmax is instruction-only (no traffic change). The
  `ADD + SOFT_MAX` fold removes the `kq + kq_b` pass over the score tensor and
  the `MUL + L2_CLIP` fold removes the clip's separate mul pass; the attention
  core (26.2 GB) and clip/norm (3.9 GB) figures above are not re-tabulated.

## Fusion audit

The GLU is already fused. `build_moe_ffn` uses `ggml_situ_split_q8_0` (SiTU
and Q8_0 in one op) by default, and the down consumes Q8_0, so the F32 GLU
pass is gone. The remaining GLU-into-down would read the gate/up F32 in the
down B pack and apply SiTU there, saving about 2 GB. The SiTU+Q8_0 op itself
used to write a full F32 `tmp` and read it back before the quantize; the audit
estimated about 1 GB per pp1024 pass. The SYCL kernel now computes a whole
Q8_0 block per work item and writes it directly, so the F32 temp pass is gone
(not re-tabulated).

The down + weighted sum is fused. The chain is
`MUL_MAT_ID down -> MUL(scale) -> MUL(weights) -> VIEW_2D x K -> ADD x K-1`,
not `SUM_ROWS`. One kernel now reads the expert-major output once and writes
`[n_embd, n_tokens]`: the two muls (2 x 75.5 MB read and write at pp1024) and
the adds (7 x 18.9 MB read and 9.4 MB write) are gone, about 415 MB per
layer, 10 GB per pass. The expert-major output itself is still written by the
MMID; `mmid_host_run::finish` could apply the weights and accumulate into the
final tensor (atomics or a temp) to drop it too.

The `CTRL_NORM` matcher is dead. `control()` in the model splits the down
projection (`build_lora_mm(down_cur, cur_norm)` + `build_lora_mm(down_msg,
rms_norm(msg))` + `add`), so the `RMS_NORM RMS_NORM CONCAT` chain does not
exist. The split avoids the concat copy; the matcher cannot fire.

The softmax is float4 now: four columns per work item, scalar mask loads and
a float4 dst store, with the sink read once per row. The attention bias add
is folded into it (`ADD + SOFT_MAX`), which removes the `kq + kq_b` pass over
the score tensor; the clip scale mul is folded into the L2 clip
(`MUL + L2_CLIP`), which removes the separate mul pass. The SYCL sink reads
`[n_head, n_tokens]` per (head, token), matching the CPU; the CPU one-element
sink branch was fixed.

Other unfused chains: relbias+softmax and QK+relbias+softmax (the `-fa on`
path is the full fusion, but slower here), norm+add, norm+matmul,
`get_rows`+embedding, and `CONT`+softmax. The existing fusions are MIX,
RELBIAS, CONV, CTRL_TAIL, the dense GLU, `add_unary_mul`, ADD+SOFT_MAX,
MUL+L2_CLIP, the RMS scale/mul variants, the MMID GEMM, the FA path and the
topk-moe router (routing bias included; the `scale_bias` weight norm stays
eager).
