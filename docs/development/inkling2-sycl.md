# Inkling 2 on the SYCL backend

This note records the SYCL work for Inkling 2 on the Alder Lake GT2 iGPU
(Iris Xe, 80 EU). The fused chains and the SIMT grouped and per-matmul
prototypes are current; the earlier per-group MoE cache and the pre-ring
measurements are historical.

> Historical sections. "Failed expert MMID experiments" and "Streaming the
> experts from disk" predate the whole-layer ring. The per-group MoE cache and
> its controls (`--moe-cache-mib`, `LLAMA_MOE_CACHE_*`) were removed; the
> current streaming path is `inkling2-streaming.md`. The fused chains and the
> SIMT section are current.

## Fused Inkling 2 chains

`ggml/src/ggml-sycl/inkling2.cpp` implements the GPU side of the glue chains
that the CPU backend fuses in `ggml-cpu/inkling2.cpp` and the CUDA backend
fuses in `ggml-cuda/inkling2.cu`.

Fusions:

- `MIX`: `RMS_NORM CONCAT TRANSPOSE CONT REPEAT MUL_MAT SOFT_MAX MUL_MAT`
- `RELBIAS`: `MUL_MAT [SUB] PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT [ADD] [CPY]`; the padded bias table is projected and gathered in the kernel, only the gathered bias is written
- `CONV`: `CONCAT [VIEW] CPY SSM_CONV RESHAPE [dynamic taps] ADD SCALE [ADD]`; the history concat is elided, the residual and scale run in the conv, and the conv state is written directly
- `CTRL_TAIL`: `TANH MUL SUB TANH MUL ADD`

The `CTRL_NORM` matcher (`RMS_NORM RMS_NORM CONCAT`) is present but unused: the
controller does two separate down matmuls and the model does not emit this chain.

### Measured effect

The session-to-session spread on this host is about 5-7%, so the speed column
is the weak one; the traffic and PPL columns are the meaningful ones.

| change | traffic | correctness | speed |
|---|---:|---|---|
| relative bias | 44.0 -> 5.1 GB (`-fa off`), 51.5 -> 2.7 (`-fa on`) | PPL `6.0395/6.0406` vs `6.0447/6.0441`; 16-token prefix matches, the 48-token text flips at ~40 | neutral (`31.81` vs `31.96` t/s) |
| short conv, static + dynamic | 16.5 -> 6.7 GB | PPL `4.503` vs `4.519`; 16-token prefix matches, the 48-token text flips at ~40 | dynamic `+2.6%/+2.3%`; static neutral |
| NVFP4 F16 route | ~4 GB | PPL `4.5033` vs `4.5027` | neutral |
| shared F16 activation | ~1-2 GB | same | neutral |

The traffic model behind the numbers is in `inkling2-traffic.md`.

## F16 activation cache and NVFP4 route

The dense projections of a layer read the same activation: `wq`, `attn_rel` and
`wqkv_gate` all read `inputs[0]`, and on a SWA layer `wk`/`wv` read it too. The
SYCL backend keeps a small `ggml_sycl_f16_cache` in the context (4 entries,
LRU), keyed by the tensor and the activation data pointer (the exact `src1`
slice). The first matmul converts the F32 activation to F16 once per split; the
later matmuls with the same slice reuse the buffer. The data pointer is in the
key because one tensor is converted per batch slice and column chunk, and each
slice starts at a different address; the tensor is in the key so a recycled pool
address cannot match a different activation. It is cleared at the start of each
split. A buffer that is too small for a later slice is retired and freed in the
context destructor, after the queue drains, because a queued command may still
read it. It is limited to `dst->op == GGML_OP_MUL_MAT` and `src1->type == F32`,
so the dense cache does not cover the per-expert `MUL_MAT_ID` loop; the host
per-expert gate_up path has a separate F32-to-F16 activation cache per split
(below).

The NVFP4 expert downs ask for BF16 accumulation (`ggml_prec_set_acc`). The
fused down accumulates in F32, which is more precise, and the NVFP4 -> half
decode is exact, so the request is met. When the fused route declines, the
library F16 route is the fallback; it also accumulates in F32 and its NVFP4 ->
F16 conversion is exact.

Both changes are correct (the 16-token prefix matches; PPL `4.5033` vs
`4.5027`) and speed-neutral within the session noise.

## SIMT grouped GEMM prototype (kept, env-gated)

`ggml/src/ggml-sycl/fused-gemm.cpp` now has a non-XMX grouped GEMM: a 128x32
SIMT tile that reuses the device schedule, the packed F16 B, the `fg_stage_a`
A-stage and the dst row map. It is enabled with `GGML_SYCL_MMID_SIMT=1` and is
off by default.

The dot uses `half2` FMA (two columns per instruction). It loads one `half8`
of A per 8 K and two `half8` of B per K, and sums 16 K in half2 before the
f32 widen. The A tile is padded to 40 halves so the `half8` loads stay
16-byte aligned and the 16 rows of a warp spread over 8 SLM banks instead of
2. It is correct: the 16-token France prefix matches, and PPL is `4.5126`
versus `4.5033` for the per-expert library GEMM.

It is now close to the library GEMM, measured back to back:

| pp512, `-r 1` | SIMT | library GEMM |
|---|---:|---:|
| `-fa off` | 31.5 t/s | 32.0 |
| `-fa on` | 27.5 t/s | 29.6 |

The 128x32 tile was the step that mattered. The evolution:

| variant | `-fa off` |
|---|---:|
| 32x32, F32 dot | 19.5 |
| 32x32, half2 dot | 21.2 |
| 128x32, half2 dot | 31.5 |

The half2 dot alone bought ~8% because the 32x32 tile spent most of each K step
staging A and B and waiting at two work-group barriers. The 128x32 tile
quadruples the compute per barrier and amortizes the staging, which is where
the rest came from.

Double buffering was tried next: stage the next K step into a second local
buffer and remove one barrier. It regressed (pp512 30.4 vs 31.5 t/s on FA off).
The extra local buffer halves the work-groups resident per EU, and the staging
is still serial in the same threads, so the saved barrier does not pay for the
lost occupancy.

One remaining lever in the fused tile is B-only prefetch / double buffering
(issue the next B load into registers or a small staging area without doubling
the A buffer);
the vectorized B load is already in place. The FA-on gap (~7%) is larger than
the FA-off gap (~1.5%) and needs a separate look. The prototype is kept as the
reference for those, not as a default path.

### Per-matmul SIMT fused GEMM

`GGML_SYCL_FG_SIMT=1` takes the same 128x32 tile for a single matmul: the A
stage decodes the weight in place, B is packed to F16 once, and the F16
weight temp of the library route is gone. It accepts N up to 128, so it
covers the routed expert width; wide dense projections still decline and
keep the library GEMM. The B stage loads one half8 per packed column instead
of one half per column, which is worth about 1-3%.

The MoE down (Q8_0 activation, Q2_0/NVFP4 weight) is the default fused route
for 1-128 rows on a device without XMX (the SIMT fallback): no env, the Q8_0 B
pack and the f32 accumulator. It avoids the down's F16 temp for those experts;
the old uniform-width estimate credited this route with all 65 GB of down temp,
which does not hold under routing skew because big experts above 128 rows still
use the library F16 route. Tiny gate_up (IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S with `N <= 16`) is
also fused by default with f32 accumulation, and two or more tiny experts of
an MMID run together in one grouped BN=16 SIMT launch. Wider gate_up (F32/F16/BF16 activation)
stays opt-in through `GGML_SYCL_FG_SIMT=1`, with the half2 accumulator. The
down needs f32 accumulation: half2 over 16 K values derails the loop model's
recurrent state (PPL 6562), while f32 gives PPL 5.8998 against 5.8943 eager.

The gather mask (`GGML_SYCL_XMX_GATHER_TYPES`) no longer gates the down: it is
checked only on the XMX combo path, and the SIMT fallback has its own type and
shape gate. The masked Q2_0/NVFP4 grouped tile still declines (the looped model
PPL 200058), so the per-expert per-matmul call is what runs.

The A decode has an opt-in half2 path, `GGML_SYCL_FG_HALF_DECODE=1`. It does
the IQ scale product and the dequant FMA in half2; the default is the f32
decode. The half2 path is faster in some sessions but rounds the dequant
twice: PPL 5.9432 against 5.8986 for f32, so it stays off by default. The
backend test is 206/207 for both.

Same host, `-fa off`, `-r 1` (single runs on a shared machine):

| test | library | `FG_SIMT=1` | `MMID_SIMT=1`+`FG_SIMT=1` |
|---|---:|---:|---:|
| pp256 | 26.21 | 25.07 | 26.43 |
| pp512 | 32.77 | 32.91 | 33.09 |
| pp1024 | 35.97 | 35.89 | 35.96 |

The grouped route is used only while the average routed width is at most 16
(pp256); above that the per-expert per-matmul route is used. The per-matmul
tile also requires more than 16 columns, so the 16-wide down experts take the
tiled MMVQ path (N <= 32) at pp256. The grouped route alone is the best pp256
(26.81);
the combined config is 26.43 there and 33.09/35.96 at pp512/1024. Without the
width gate the grouped route lost about 7% at pp1024 (34.83), which is why
the gate exists. The original grouped prototype stays behind its env; the
default routes are now the fused down plus the grouped tiny-expert gate_up and
down launch.

The table predates the default down route; on the current build the base
column already contains the fused down. The previous README head at `722a43d4c` (before
the `4969c2a5a` K-slice default; the K-slice pair adds +1.2-1.3% at
pp512/pp1024) is 43.0 t/s at pp1024 (42.4 at `49549bdd2`; 40.7 at the earlier
`e9d60ee9f` reference). An earlier same-session pair measured 40.33 against
40.10 +- 0.21 for the eager down, so the time was neutral; the win was the
down F16 temp traffic, but the old 65 GB figure assumed every expert fit the
fused width. Under the routing skew, big experts above 128 rows still
materialize F16, so the saved down traffic is smaller.

A 128x64 tile with 512 threads was measured and is slower
(22.3/29.3/31.6 t/s), so the tile stays 128x32 with 256 threads.

A batched oneDNN prototype was tried and reverted. The wiring was correct
(MMID test 207/207, PPL 5.8758 against 5.8692) and the standalone batched
GEMM was faster: for 16 experts, N=16 10.10 vs 21.56 ms, N=32 7.53 vs
8.53 ms, N=64 11.16 vs 13.05 ms. The full path was still 2-3x slower:
batch 16 gave 9.37/11.94/12.46 and batch 8 11.53/14.56/17.00 at
pp256/512/1024, against 26.21/32.77/35.97 for the library route. The A temp,
the Npad padding and the pack/copy ate the GEMM win. Do not revive it
without a fused A.

PPL: grouped 5.8628, per-matmul 7.7410 against 7.7726, and an earlier
down-fused per-matmul 5.8749 against 5.8692. That 5.8749 predates the current
default down: the f32 default is 5.8998 against 5.8943 eager, and the half2
accumulator is wrong (PPL 6562). The NVFP4 `fg_stage_a` pair order was
corrected to match the int8 branch.

## Glue and MMID vectorization

The glue kernels use `float4`: RELBIAS's 16-value dot, MIX's two `i` loops,
CTRL_TAIL's four hidden elements, and the short CONV's four channels. The
expert pack reads two `float4` and writes one `half8`; the MMID dst row
copy is `float4`, while the src1 copy uses type-sized raw row bytes with
aligned 16/8-byte and byte-tail paths; the SiTU flat kernel is `float4`. In
one session the base pp512 moved from 32.70 to 34.2-34.7 and the grouped pp256
from 27.2 to 28.3;
PPL stayed 5.8948. The conv was neutral (34.25 vs 34.68).

The softmax `float4` is in. Four columns per work item, `float4` loads for
`x`/`bias` and a `float4` store for `dst`; the mask stays scalar, so an F16
mask needs no alignment. The sink is read once per row with the same shape
branches as the CPU (`[1, n_head, n_tokens]`, `[n_head, n_tokens]`,
`[n_head]`) and added to the sum once after the block reduction. The earlier
float4 had 79 `sinks=1` failures: 44 were the same one-element-sink CPU bug
that failed the scalar, and the rest were that kernel's own sink/sum
handling. The new kernel reads the sink once per row and adds it once after
the block reduction; the CPU condition is now `ne[0] == 1 && ne[2] > 1` and
the SYCL sink matches it. `test-backend-ops -o SOFT_MAX` is 214/214.

Wide softmax rows (`ncols > max work-group`, e.g. attention `ncols=1024`) now
keep the values in shared memory instead of making repeated global passes
over `dst`; the shared-memory allocation includes the reduction scratch. The
`ADD + SOFT_MAX` result feeding the batched KQV matmul is fused: softmax
writes F16 directly and KQV consumes it, avoiding the F32 score tensor and
its conversion pass. The pass measured `-r 1 -fa off` pp512 `39.48` / pp1024
`49.78` t/s and `-fa on` pp1024 `41.99` t/s; one-chunk PPL was `3.4561`
against CPU `3.4505`.

The `binbcast` add/mul/sub/div run `float4` when the innermost dim is
contiguous and src1 is either a contiguous vector or one scalar. The L2 clip
reads the per-head scale during the norm, and the separate mul is folded into
it. The concat dim1 copy is `float4`; the unary-mul gate is `float4`. The
`ADD + SOFT_MAX` attention-bias and `MUL + L2_CLIP` chains are fused. The
previous README head table at `722a43d4c` (pp1024 43.0 t/s; 42.4 at
`49549bdd2`; earlier `e9d60ee9f` reference 40.7 t/s) predated the `4969c2a5a`
K-slice default (+1.2-1.3% in pp512/pp1024 pairs). The README head table was
refreshed at `eede54100` (`-r 3`, `-fa off` pp128/256/512/1024/2048/
`-ub 2048` `22.4`/`34.8`/`45.7`/`56.7`/`54.5`/`58.0` t/s; `-fa on`
`21.3`/`32.3`/`39.5`/`46.4`/`41.3`/`44.6` t/s; the `fa1803724` hybrid
rerun at that pass had `-fa off` pp128/256/512/1024/2048/`-ub 2048`
`24.5`/`37.8`/`49.1`/`59.8`/`58.2`/`63.2` and `-fa on`
`23.8`/`34.0`/`40.6`/`46.8`/`40.8`/`44.5` t/s; the current tables are from
`c88c42717`/FA on+q4_0 and `d41ffe56a`/FA off in the README). The previous
`794a8fdd8`
table was `-fa off` pp512/1024/2048/`-ub 2048` `39.1`/`49.5`/`45.9`/`48.0`
t/s and `-fa on` `34.6`/`42.5`/`37.3`/`40.7` t/s. The `-r 1` reference
after `794a8fdd8` is pp512/pp1024 `39.48`/`49.78` t/s `-fa off`, pp1024
`41.99` `-fa on`.

`794a8fdd8` also changes the Inkling glue: RELBIAS tiles four kv columns per
work item and reuses the Rcur dot column; CONV processes 16 tokens per work
item with a sliding input window, writes the recurrent state in the same
launch, and uses a small per-block halo buffer for the in-place alias case
instead of copying the whole output; MIX dispatches the actual state-count
bucket and uses warp reductions; SITU Q8_0 compact uses a 2D grid without the
64-bit division; the compact MoE epilogue caches row map, scale and weights in
shared memory. `DnnlGemmWrapper` caches memory objects and passes exec args
directly to `dnnl_primitive_execute`; the PD cache holds 512 entries. The
128x64 f32 SIMT down tile with 32 N columns per thread measured `27.29` vs
`39.58` t/s at pp512 and was reverted.

`eede54100` adds plain `SOFT_MAX -> MUL_MAT` F16 fusion for `-fa off` (the
RELBIAS path consumed the `ADD` that the old hook matched), F16 relative-bias
masks, RELBIAS `KV_TILE=16` with all-dropped mask tiles skipped and vector
stores, vec4 wide-row softmax sizing, one routed-row pre-gather per MMID,
fused tiny/mid down and tiny gate_up routes with f32 accumulation and
128-thread tiny tiles, and one grouped BN=16 SIMT launch for all tiny experts.
Its `-r 3` table was in the README before the hybrid refresh (current table:
`fa1803724`); one-chunk PPL is `3.4664` against `3.4652` at `794a8fdd8`
(CPU `3.4505`), and the p32 down check has `rms_rel=4.6e-7`.
Fast SITU math (`3.4827` PPL), exact MIX state buckets, fused max-N 256/1024,
the direct down epilogue, grouped mid experts, and packed-B padding skip were
neutral or regressed and were reverted.

The fusion audit: the GLU is fused through `ggml_situ_split_q8_0` when the
down weight is Q2_0 or NVFP4; all 48 layer executions of this model use those
down types, so all use the Q8_0 split in the default graph. F32
`ggml_situ_split` is the fallback for other down types/configs; the compact
SITU fold handles both and skips the gate_up scatter copy and the per-expert
scale MUL. The remaining GLU-into-down would read the
gate/up F32 in the down B pack and save about 2 GB. The SiTU+Q8_0 op used to
write a full F32 `tmp` and read it back before the quantize (about 1 GB per
pp1024 pass). The SYCL kernel now computes a whole Q8_0 block per work item:
the SiTU values stay in a 32-element local array and go straight to the
quantizer, so the F32 pass is gone. `test-backend-ops -o SITU` is 6/6, and a
standalone CPU-vs-SYCL check of the contiguous and the merged gate/up view
layouts is bit-exact. The model-level pp is neutral within noise (35.25/39.64
old against 35.37/39.75 new at pp512/1024, `-r 3 -fa off`). The down +
weighted sum is fused: the chain is
`MUL_MAT_ID -> MUL(scale) -> MUL(weights) -> VIEW_2D x K -> ADD x K-1`, and
`ggml_sycl_fuse_moe_epilogue` matches it. The views are graph nodes (the
scheduler skips them as no-ops), so the op list contains them. One kernel
writes `[n_embd, n_tokens]` directly: one work-group per token, serial over
the K experts, so the mul-then-add order per element is the graph's. Skipping
the tail saves 2 mul and K-1 add launches per layer and reads the compact
expert-major output once through the row map; the post-head compact epilogue
also skips the `mmid_host_run::finish` scatter copy. ggml-alloc aliases the
MUL outputs with the MMID output in place, which is harmless: the fused
kernel reads the raw MMID output before anything writes it, and nothing reads
the buffer after. The `CTRL_NORM` matcher is dead because `control()` splits
the down projection
(no `RMS_NORM RMS_NORM CONCAT`). The attention bias add is folded into the
softmax (`ADD + SOFT_MAX`), and the clip's scale mul into the L2 clip
(`MUL + L2_CLIP`). The relative-bias output feeds the `-fa on` flash-attention
path; since `c88c42717` eligible single-stream prefill uses the chunked oneDNN
FA path, which reads the folded relbias directly (TILE/VEC handle decode and
fallback). It is not a single fused kernel for the whole chain. The SYCL relbias
chain is matched in `ggml_backend_sycl_graph_optimize()` before allocation:
its non-view intermediates are marked `GGML_TENSOR_FLAG_NO_ALLOC` so
`ggml-alloc` does not reserve the skipped F32 gather/transpose/add buffers,
while `add_alloc_dep` keeps the external relbias sources alive until the fused
node. When the chain feeds `FLASH_ATTN_EXT`, the final per-head F16 mask is
also no-alloc and its bias is computed on the fly in the TILE and chunked
oneDNN FA paths from `tab`/`Rcur`/`pos`/raw mask attached at FA `src[6..9]`;
`GGML_SYCL_INKLING2_FA_BIAS=0` restores the materialized-mask path. TILE
caches per-column `Rcur` in
registers, prefetches table rows and caches raw mask offsets before KQ
compute, and for fused `gqa_ratio % 3 == 0` head-dim-128 calls groups 3 Q
heads (`ncols=6`) to share the folded bias inputs (`fa1803724`). This saves
the 768 MiB mask at 16K/ub1024; paired pp1024 `-r 3` runs put the fold at
46.2-47.5 t/s versus 44.5-46.4 t/s with `GGML_SYCL_INKLING2_FA_BIAS=0` and
unchanged 267.16 MiB `SYCL0 compute`; other sizes were not A/B-tested against
the disabled path. The README tables at that pass were refreshed at
`fa1803724` in `eb38046ad`; the current tables also include the chunked oneDNN
FA pass (`c88c42717`). See the no-alloc/FA-fold section in
`inkling2-sycl-handoff.md`. The
SYCL topk-moe fusion now fires for the Inkling
router, including the `exp_probs_b` routing bias: `SIGMOID -> RESHAPE ->
ADD(bias) -> ARGSORT -> VIEW -> GET_ROWS` runs as one kernel that stores the
unbiased weights and the selected ids. The weight normalization stays eager
because the graph uses `scale_bias` (`SCALE`) instead of `CLAMP`, so the
matcher reports no norm and the fused call gets `clamp = nullptr`. norm+add,
norm+matmul, `get_rows` and the strided `cpy` are the other unfused chains.

The MMID routes are the fused MMVQ for decode, the device-scheduled grouped GEMM
while the total routed width fits the small-group gate, and the host path for
the rest. Routing at pp1024 is heavily skewed per layer: roughly 30-110 experts
get 1-16 rows (about 56-380 rows total), 3-82 experts get 17-128 rows, and
8-21 big experts get more than 128 rows and carry most of the 8192 routed rows.
The host path reads ids back, counting-sorts rows once per layer pair, and
pre-gathers all valid src1 rows into an expert-major buffer once per MMID.
Gate_up: experts with `N <= 16` (IQ1_S/IQ2_*) use the fused f32 route and two
or more tiny experts of the MMID run together in one grouped BN=16 SIMT launch; wider experts
use the library/K-slice route, with one GEMM per expert for the big experts, and
send a compact output to SITU (skipping the 72 MiB scatter copy and the
per-expert scale MUL). Down: Q2_0/NVFP4 with Q8_0 src1 is fused for `N <= 128`;
1-16 also uses the grouped BN=16 launch, 17-128 the per-expert f32 SIMT tile,
and big experts above 128 rows still use the library F16 route. The fused down
keeps its compact output for the fused MoE epilogue. The CUDA backend instead
takes an MMQ/MMVQ kernel with the ids as an argument (one launch, ids compacted
on the device); SYCL has no MMQ-with-ids prefill path.

Tiny grouped experts use narrow column buckets (2/4/8/16) inside the BN=16
kernel, so 1-4 row experts do not execute all 16 padded columns.
Batched attention GQA uses one 4D broadcast oneDNN matmul instead of eight
per-KV-head primitives. RELBIAS uses one warp per (token, kv tile) sharing the
16 table rows across all heads when `n_rel % 4 == 0` (the old kernel remains
for other `n_rel`). The softmax skips the native exp for entries masked to
`-inf`.
The MoE down projection is fused by default up to 128 rows: src1 is Q8_0 and
the weight is Q2_0/NVFP4, so it uses the Q8_0 B pack and the f32 accumulator.
It removes the down's F16 temp for those experts; big experts above 128 rows
still fall back to the library F16 route. The f32 accumulator is slower than
the oneDNN F16 GEMM, so the time for the fused rows alone was neutral when
enabled. The half2 accumulator is not usable there: it derails the loop
model's recurrent state (PPL 6562). The down epilogue reads the compact
expert-major output through the routed row map, so the finish scatter copy is
gone. Tiny gate_up (`N <= 16`) is also fused by default with f32 accumulation
and the grouped tiny launch; wider gate_up stays on oneDNN, and
`GGML_SYCL_FG_SIMT=1` makes the wider route opt-in with half2. The gate_up
K-slice slab path is default with F32
or F16 src1 (unset or `GGML_SYCL_GATEUP_KSLICE=1` enables it,
`GGML_SYCL_GATEUP_KSLICE=0` disables it) for experts wider than
`GGML_SYCL_GATEUP_KSLICE_MIN_N` (default 256), so it engages with the post-head
F16 activation cache below. The post-head audit pass also converts
the F32 gate_up activation to F16 once per split (4.5 MiB / 4.7 MB for 1024
tokens) and gathers F16 rows per expert.

### Host MMID src1 staging

`mmid_host_run` sizes its rows with `ggml_row_size(src1->type, ne10)` instead
of `sizeof(float) * ne10`. `k_copy_src1_to_contiguous` copies raw row bytes
with aligned 16-byte and 8-byte paths plus a byte tail, and the launch size
follows the row bytes. For the full staging path, the Q8_0 down MMID stages
9.6 MiB per MMID instead of 36 MiB, does not read past the last source row,
and leaves `src1_row` contiguous at the Q8_0 row size, so
`ggml_sycl_op_mul_mat` skips its extra non-contiguous copy. Commit
`7a2fed4f3`. One warm pp1024 run gave 40.58 t/s against the then-README head
of 40.7 t/s, inside the noise.

The follow-up (`49549bdd2`) kept full `src1_contiguous` staging only for
grouped and debug check paths via `stage_src1_all()`. Since `eede54100`,
`run_per_expert` allocates `src1_expert` for all `n_valid_rows` once per MMID,
copies every routed row in one gather kernel (from the F16 activation cache
for gate_up, or raw Q8_0 for down), and slices the expert-major buffer at
`expert_row_offset * gather_row_size` in the expert loop.

The post-head audit pass converts the contiguous F32 gate_up activation to
F16 once per split and gathers F16 rows, and folds the MMID dst scatter copy
for the MoE epilogue and the SITU node (Q8_0 and F32, including the per-expert
scale MUL). The SITU and epilogue consumers read the compact buffer through
the routed row map. The compact buffer is still one 75.5 MB (72 MiB)
expert-major allocation per MMID; only the extra scatter copy into the
original dst layout is removed. Details and pair measurements are in
`inkling2-sycl-session.md`.

### Gate_up K-slice

The host gate_up MMID dequantizes the weight in K slices instead of one full
F16 temp; this is default (unset or `GGML_SYCL_GATEUP_KSLICE=1` enables it,
`GGML_SYCL_GATEUP_KSLICE=0` disables it). It applies
to `MUL_MAT_ID` with F32 or F16 src1, non-reordered weights, and the gate_up
types IQ1_S, IQ2_XXS, IQ2_XS and IQ2_S when K is a multiple of 3 superblocks
(768 values) and the routed width is above `GGML_SYCL_GATEUP_KSLICE_MIN_N`
(default 256; smaller mid experts keep the single full GEMM). For the 9-superblock K=2304
gate_up the follow-up uses a 4+5 superblock split (K=1024 + K=1280, two
GEMMs); other multiples use 3-superblock slabs. A slab is 3.5 MiB (3
superblocks) or up to 5.6 MiB (5 superblocks) for the 2304 x 2304 gate_up
shape, so it fits the 12 MiB L3 and is consumed immediately; oneDNN GEMMs
accumulate into the output with a sum post-op
(`DnnlGemmWrapper::row_gemm_kslice`, `append_sum`). The original default path
was unchanged at commit `3194e287a`.

The F16 src1 path was enabled after the post-head cache: check RMS relative
errors are `7.65e-7` (IQ1_S), `7.35e-7` (IQ2_XXS), `7.39e-7` (IQ2_XS) and
`7.24e-7` (IQ2_S). Same-session `-r 1 -fa off` pairs give pp512 `38.01`
against `37.52` t/s (`+1.3%`) and pp1024 `42.78` against `42.27` t/s
(`+1.2%`).

Pre-cache measurements:

The standalone probe, full temp write+GEMM per gate_up expert, was ~0.87-0.90
ms isolated and ~0.90-0.92 ms with a K=768 slab; with continuous CPU fill into
shared USM it was ~1.14 ms full against ~0.90 ms for K=768. K=128 and K=256
slabs were slower because the extra oneDNN calls and sum post-ops cost more
than the cache gain. The full-model pp1024 result was reported acceptable at
commit `3194e287a`; the follow-up numbers are below.

The pre-cache `GGML_SYCL_GATEUP_KSLICE_CHECK=1` comparison measured the first
K-sliced expert of each type against full dequant plus oneDNN. RMS relative
errors were `7.57e-7` (IQ1_S), `7.56e-7` (IQ2_XXS), `7.28e-7` (IQ2_XS) and
`6.98e-7` (IQ2_S); the differences are F32 accumulation order. One-chunk PPL
(`prompt2.txt`, `-c 256`, `--chunks 1`, `-fa off`) gave baseline `6.7998/6.8094` against K-slice
`6.7479/6.7524`; the small shift is consistent with routing sensitivity to
the accumulation order. The capital-of-France prompt answers
`The capital of France is Paris.`. Commit `f339f9823`.

The audit follow-up added the `src1_ncols > 16` width gate (now default 256
through `GGML_SYCL_GATEUP_KSLICE_MIN_N`) and the 4+5
superblock split (K=1024 + 1280 when K is 9 superblocks); pre-cache check RMS
relative errors stay around `7.2-7.6e-7`. The oneDNN matmul PD/primitive is now cached
in the context, and the Q8_0 B pack loads each 32-value block once. The IQ/q4
dequant helpers use the coalesced `il = tid % 4, ib = tid / 4` mapping.
The `49549bdd2` follow-up replaced full staging with a small reused per-expert
`src1` buffer; since `eede54100` the per-expert path pre-gathers all valid rows
once per MMID into `src1_expert` and slices it by expert offset. Grouped and
check paths still stage the full `src1_contiguous` buffer.

Rejected experiments (do not retry; full measurements are in
`inkling2-sycl-session.md`):

- 64x64 fused tile with 256 threads: 39.38 vs 41.44 t/s (`-r 1`).
- 128x64 tile with 512 threads: 22.3/29.3/31.6 vs 26.9/33.3/33.9 t/s at
  pp256/512/1024.
- 64-row tile with 128 threads: 42.26 vs 43.14 t/s; the doubled B load wins
  back less than the lost work per barrier.
- K-split 2/3 of the per-matmul SIMT tile with a partial buffer and reduction
  kernel: 43.21/43.32 vs 43.32 t/s; the extra reduction traffic and launch
  cancel the occupancy gain.
- Float B pack for the Q8_0 down tile (remove the half->float casts): 42.11 vs
  43.09 t/s; the larger B pack and SLM cost more than the casts.
- Partial half2 down accumulation (widen every 4 K): 40.89 vs 40.78 t/s,
  neutral and an accuracy risk; full half2 over 16 K derails the loop model
  (PPL 6562).
- Direct row-map dst writes from the fused tile: 40.94 vs 41.80 t/s; the
  per-element map load/modulo and scattered stores cost more than the copied
  traffic saves.
- Batched oneDNN: 9.37/11.94/12.46 t/s at pp256/512/1024 against
  26.21/32.77/35.97; the A temp, Npad padding and pack/copy eat the GEMM win.
- Grouped SIMT at N=64: about 1.8x behind the oneDNN F16 GEMM; the width gate
  stays at average 16.
- Fused gate_up even with the new F16 activation cache was 42.41 vs 43.14 t/s
  as a whole-width route, so wider gate_up stays `GGML_SYCL_FG_SIMT=1`; tiny
  gate_up (`N <= 16`) is now fused by default with f32 accumulation. The
  128x64/256-thread tile with 32 N columns per thread (halves the per-expert
  weight decode) measured pp512 37.21 vs 37.07 t/s and pp1024 pairs averaging
  42.53 vs 42.13 t/s; it keeps the half2 accumulator accuracy cost and stays
  out. The K-slice F16 path gives a similar or better win without that cost
  and is default.
- Second queue / cross-queue overlap: the driver serializes submissions
  (probe 1.00x); a second-queue per-expert pipeline regressed. Fill-thread
  pinning and depth 3 were neutral; direct O_DIRECT into the shared bank fails
  with EFAULT because the USM pages are not pinnable.

The audit deliberately leaves these scalar: the plain unary ops
(sigmoid/log/clamp), `scale_f32`, and `k_sum_rows_f32`. `CTRL_NORM` is dead.
The post-head audit pass resolved the dst staging removal and gate_up F16
activation cache; `794a8fdd8` resolved the wide softmax and attention fusion,
the Inkling glue tiling, SITU division, and oneDNN exec caching. The remaining
open items (B-only prefetch, cache hints/fill pacing, dense tuning, remaining
norm+add/norm+matmul/get_rows fusion, device-side MMID) are in
`inkling2-sycl-session.md`.

## Why the F16 build was slower pre-ring

Historical: this was measured with the experts on the GPU (`-ncmoe 99`),
before the whole-layer ring. The current build is `GGML_SYCL_F16=ON`. The
library F16/K-slice route is the default for wider gate_up and the dense
projections; the Q2_0/NVFP4 down is fused by default for up to 128 rows, with
the library F16 route as its fallback for big experts, and tiny gate_up is
fused by default.

The Alder Lake GT2 iGPU has no XMX matrix engines. In
`ggml-sycl/fused-gemm.hpp` the ADL target is assigned `FG_AOT_SG 0`. As a
result `fg_device_combos()` returns 0 and the XMX dequant-GEMM path is never
used for the quantized expert weights.

Building with `GGML_SYCL_F16=ON` changes the default dynamic precision to F16,
but without XMX the fallback library GEMM only adds conversion work. Measured
at the time:

| build | `pp1024`, `-ngl 99 -ncmoe 99` |
|---|---:|
| `GGML_SYCL_F16=OFF` | 26.44 t/s |
| `GGML_SYCL_F16=ON` | 19.34 t/s |

For that configuration the F16 build was kept off.

`ggml_sycl_supports_mmq()` is also hard-coded to false because of accuracy
issues. The MoE MMVQ kernels that support IQ1_S/IQ2_XXS/Q2_0 are decode paths
only (`ne12 == 1`), so they do not cover prefill. The MMQ kernel itself
implements Q4_0..Q6_K only; the IQ1_S/IQ2/Q2_0 DP4A variants exist in CUDA's
`mmq.cuh`, so an MMQ-with-ids prefill port needs those too (XL).

## Historical pp1024 measurements (per-group cache)

Historical: these numbers are from the earlier per-group MoE cache, not the
current whole-layer ring.

The MMID activation copy fix belongs here too: the contiguous buffer row stride
is `sizeof(float)*ne10`, not the original tensor stride `nb11`. Without that
fix, current-source SYCL aborted on `GGML_ASSERT(nb11 == sizeof(float)*ne10)`.
This was later superseded by the type-sized row stride in `7a2fed4f3`; see the
host MMID src1 staging section above.

Measured on `pp1024`, `-fa on`, warmed page cache:

| configuration | t/s |
|---|---:|
| SYCL CPU only, `-ngl 0` | 30.77 |
| GPU attention + CPU MoE, before fusions | 14.80 |
| GPU attention + CPU MoE, with fusions | 26.44 |
| CPU build | ~31.5 |

At the time the GPU path was still slower than the CPU build, but it was usable
when the CPU was busy.

## Failed expert MMID experiments

At `pp1024`, about 8192 routed rows are spread over 128 experts, about 64 rows
per expert on average. That average is misleading: later routing logs show
strong skew, with most experts getting 1-16 rows and a handful of big experts
(>128 rows) carrying most of the rows. The previous per-expert loop ran one
small GEMM per expert (`N` about 64), which is a poor shape for the library
GEMM, especially without XMX.

Two opt-in dp4a paths were tried behind `GGML_SYCL_MMID_DP4A`. The env and the
2D path were removed; this section is historical.

### 1. Multi-column MMVQ, 8 routed rows per launch

`ggml_sycl_mul_mat_vec_q_ncols_id()` launches the MMVQ kernel for chunks of 8
routed rows. Each launch reads the weight block again.

Measured: 5.37 t/s.

The path is slower because it behaves like repeated decode GEMV. It reads the
weights once per 8-column chunk and launches many short kernels.

### 2. Tiled weight-row kernel

`ggml_sycl_mul_mat_vec_q_ncols_tiled_id()` copies all K blocks of one weight
row into local memory once, then sweeps all routed rows for that row. This
removes the repeated weight reads.

Measured: 3.37 t/s.

This is still slower because it tiles only the weight side. Each work-group
handles one output row and reads the activation rows for that row. With about
2304 output rows per expert and 128 experts, that is roughly 295k work-groups
per MMID. Activation reads and work-group scheduling dominate.

### 3. 2D tiled kernel (removed)

`ggml_sycl_mul_mat_vec_q_2d_tiled_id()` stages 8 weight rows and 8 routed
activation rows in local memory, computes an 8x8 tile with dp4a, and writes
the result directly to the routed dst rows through the row map. This removes
the `dst_contiguous` scatter and the per-row activation re-read of the
weight-only kernel.

This path was removed. It was never benchmarked and was numerically wrong.
The `src1_contiguous` gather and q8_1 quantization were part of the host
fallback; the fallback now always uses the per-expert library GEMM.

### Measurements after the 2D kernel (historical)

At `pp1024`, `-ngl 8`, the library GEMM path reached 19.44 t/s and the 2D
per-slab dp4a path reached 7.07 t/s. The 2D kernel was not competitive.
The per-slab 16x8 tile cut the local footprint to about 3.4 KiB, but the
activation rows are still re-read for every output-row tile and the work-group
count remains high. A 16x16 column tile was also tried and hung the GPU queue
on this part, likely from register and local-memory pressure; keep the column
tile at 8.

### Best GPU configuration on ADL (historical)

The fastest hybrid found at the time of this note was:

```sh
GGML_SYCL_ENABLE_MKL_FA=0 \
  llama-bench -p 1024 -n 0 -t 10 -fa on -ngl 99 -ncmoe 99
```

Single runs reached 35.21 t/s. A two-repeat run gave 32.39 +/- 3.12 t/s, so
the page-cache spread is large.

These numbers predate the per-head FA work and the MMID cleanups; the README
has the current FA off/on tables.

Disabling MKL FA matters on this part. MKL FA is described as an XMX path and
needs a host sync; on ADL it measured 30.36 t/s versus 35.21 t/s with it off.
Disabling oneDNN FA as well was slower at 28.17 t/s. Enabling SYCL graphs was
slower at 29.64 t/s. The internal threadpool build was slower at 29.87 t/s.

Before the output reserve cap, `pp2048 -ub 2048` was OOM-killed on the 7.5 GiB
host. With the cap it fits; see the README.

### Conclusion

The dp4a MMID paths were removed. The 8-column, weight-only tiled, and 2D
per-slab versions were all slower than the library GEMM on the ADL iGPU.

At the time the 40 t/s target was not reached. The hybrid is then limited by the CPU MoE
experts, while putting the experts on the GPU is slower because the iGPU has
no XMX and the library fallback dequantizes each expert before the GEMM.

## Next steps at the time (historical)

The device-side expert schedule this section asked for now exists
(`ggml_sycl_build_mmid_schedule`) and the SIMT grouped prototype uses it. The
remaining GPU expert work is the fused A-stage / dot, not the schedule. The 2D
dp4a path was removed.

## Streaming the experts from disk

The model is 7.22 GiB and the host has 7.5 GiB of RAM, so the experts have to be
streamed from the NVMe drive. The earlier MoE cache (`--moe-cache-mib`, now
removed) was meant for this: the CPU reads the missing experts from the mmap and
uploads them into a device buffer that the GPU computes from. The numbers below
show that this path is much slower than keeping the experts on the CPU.

Model: 24 blocks used twice, 128 experts, 8 used per token, 1.70 MiB per expert
(gate_up + down), 259.5 MiB of experts per layer, 12.4 GiB of host experts.
One decode token reads about 653 MiB of expert weights.

Drive: 2.6 GB/s sequential, about 2.1 GB/s for random 1 MiB mmap reads on one
thread, about 10 GB/s on four threads.

### Do not fault in the whole mapping

`llama_mmap` used `MAP_POPULATE` whenever prefetching was enabled, so loading
the 7.4 GiB file faulted in all of it. On a 7.5 GiB host that leaves no room
for the device buffers, and it is why `pp1024 -ub 1024` was OOM-killed. The
mapping is now populated only when it fits in `MemAvailable`:

| configuration | load peak RSS | pp1024 -ub 1024 |
|---|---:|---:|
| `MAP_POPULATE` | 5.4 GiB | OOM |
| skip when larger than RAM | 1.5 GiB | 31.5 t/s (CPU), 32.3 t/s (SYCL) |

### Decode

| configuration | t/s |
|---|---:|
| CPU only, cold page cache | 3.3 - 4.7 |
| CPU only, warm page cache | 7.5 - 8.7 |
| SYCL, experts on the CPU (`-ngl 99 -ncmoe 99`) | 1.12 |
| SYCL, MoE cache 512 MiB | 0.64 |
| SYCL, MoE cache 2048 MiB (46% hit rate) | 0.64 |

The MoE cache path spends its time in the upload, not in the GPU:

| part | time per token, 2 GiB cache |
|---|---:|
| wait for the ids and synchronize | 9 ms |
| LRU plan | 0.5 ms |
| upload the missing experts | 890 ms |
| graph compute (attention, router, MMID) | 670 ms |

The upload moves 2138 MiB in 5.8 s, about 0.37 GB/s, because a single thread
does `memcpy` from the mmap pages into the pinned staging buffer. The same
random reads reach 10 GB/s on four threads, so a parallel prefetch could make
the upload about 4x faster. Even then the token would take about 0.9 s, still
slower than the CPU path.

`ggml_backend_sycl_set_tensor_async()` used to pass the mmap pointer straight
to `queue.memcpy()`, bypassing the pinned staging ring. Routing it through the
staging ring improved the cache path from 0.45 to 0.64 t/s.

### Prefill

The SYCL backend has no prefill kernel for the quantized experts: the MMVQ
kernels are decode only (`ne12 == 1`) and `ggml_sycl_supports_mmq()` returns
false, so the library GEMM dequantizes to F32.

On the full model, the MoE stays on the CPU and only attention runs on the GPU:

| configuration | pp512 | pp1024 |
|---|---:|---:|
| CPU only | 29.9 | 31.5 |
| SYCL, experts on the CPU | 28.7 | 32.3 |
| SYCL, 4 blocks of experts forced to the GPU | 29.3 | - |

Moving 4 of 24 blocks to the GPU changes the result by about 2%, so the GPU
GEMM is not faster than the CPU for this quantization.

A slice makes the GPU MoE measurable without the memory pressure: 8 experts,
`loop.count` 2, 1.6 GiB, built with the GGUF slicer in `/tmp/slice_gguf.py`
(fewer experts and fewer passes, all blocks kept). With all weights resident on
the GPU, so no streaming and no copies:

| configuration | ub 64, 88 tokens | ub 256, 176 tokens |
|---|---:|---:|
| CPU only | 54.7 t/s | 67.5 t/s |
| SYCL, all weights on the GPU | 14.7 t/s | 30.3 t/s |
| SYCL, experts on the CPU | 11.7 t/s | 21.1 t/s |

The GPU MoE is 2.2x to 4.7x slower than the CPU even when the weights are
already resident. Streaming them to the GPU can only add time. The prefill
bottleneck is the GPU GEMM, not the weight transfer.

When the scheduler does offload a host expert tensor during prefill, the copy
is small: a 26-token ubatch copied 90 MiB through the staging ring in 124 ms,
about 3% of the 3.6 s prompt eval. A second in-order queue for the uploads,
with a barrier before the compute, was implemented and measured: it gave no
improvement (167 ms/token with it, 137-168 ms/token without), because the copy
and the compute share the same memory bandwidth on the iGPU. It was reverted.

### Prefill through the MoE cache

`LLAMA_MOE_CACHE_PREFILL=1` lets the MoE cache serve large batches as a
streaming buffer instead of bypassing them:

- each layer gets an identity slot map in host memory, expert `e` -> slot `e`,
  so the graph reads the bank without the host looking at the router ids;
- the copy callback uploads the whole layer (`n_expert` experts) into the bank
  with `set_tensor_async`, and copies the identity map;
- there is no `ggml_backend_synchronize` in the callback for this path, so the
  CPU never reads the selected experts back;
- the bank is bounded by `--moe-cache-mib` and the layer must fit in it,
  otherwise the layer falls back to the CPU.

On the slice at ub=64, 88 tokens:

| configuration | t/s | PPL (ub 64) |
|---|---:|---:|
| CPU only | 54.7 | 1.4032 |
| SYCL, all weights on the GPU | 14.7 | - |
| SYCL, experts on the CPU (no cache) | 11.7 | - |
| SYCL, prefill cache | 15.8 | 1.3962 |

The cache uploads 546 MiB for the 88 tokens (68 layer uploads) into a 233 MiB
bank. The perplexity matches the CPU path to 0.5%, which is the usual GPU vs
CPU numeric difference, so the streamed weights are correct.

The scheduler still orders the copy after the previous split with an event
wait, which is required because the bank is single buffered: the upload for
layer N+1 writes the slots layer N is reading. Double buffering the bank would
remove that dependency, but the overlap measured no gain on this iGPU.

### Prefetch

The callback for layer N starts a thread that reads layer N+1 from the mmap
into a host buffer. It runs while layer N computes, and the callback for layer
N+1 joins it and uploads from the buffer. The upload itself is still ordered
after layer N's compute, but the mmap read, which is the slow part, is hidden.

On the slice the mmap is page cached, so the gain is small (13.9-16.2 t/s,
within noise). It matters when the mmap pages come from the SSD, which is the
full model case.

### Direct write into a shared bank

On an iGPU the bank does not have to be device memory. The SYCL backend now
exposes `ggml_backend_sycl_shared_buffer_type`, which allocates with
`sycl::malloc_shared`: the CPU writes it and the device reads it in place. With
`LLAMA_MOE_CACHE_PREFILL=1` the cache uses it for the bank and the prefetch
thread writes the conditioned layer straight into the bank, with no staging
buffer and no `queue.memcpy`.

The bank is double buffered when the budget allows `2*n_expert` slots. Layer N
reads one half while the prefetch thread fills the other with layer N+1. The
slot map is the identity map offset by the half, so the host never reads the
router ids. The two halves plus the scheduler's existing split event give the
ordering: a half is only rewritten after the layer that read it finished.

On the 2-expert slice at ub 256 (88 tokens):

| configuration | ms/token | t/s |
|---|---:|---:|
| CPU only | 8.0 | 124.5 |
| device bank + upload | 29.7 | 33.7 |
| shared bank + direct write | 22.0 | 45.5 |
| shared bank + Q8_0 conditioning | 56.2 | 17.8 |
| shared bank + Q8_0, SIMD quantize | 21.8 | 45.8 |

The direct write is 26% faster than the staging upload. PPL at ub 64: CPU
1.5856, raw shared bank 1.5439, Q8_0 1.5660, so both paths are correct.

`LLAMA_MOE_CACHE_NO_SHARED=1` forces the device bank and the upload path, for
comparison.

The budget is allocated in two passes: a group that cannot hold even one layer
never uses its share, so its share goes to the groups that can. On the full
model only the 25-layer group qualifies, so it gets the whole budget and
reaches `2*n_expert = 256` slots, which enables the double-buffered direct
write. The staged upload then disappears entirely:

| full model, pp64, 2.5 GiB cache | cond | upload | pp64 |
|---|---:|---:|---:|
| one pass, 159 slots, staged upload | 25.6 s | 4.3 s | 1.30 t/s |
| two passes, 256 slots, direct write | 27.5 s | 0.0 s | 1.55-1.63 t/s |

The conditioning is now the only CPU stage, and it is multithreaded (8 workers,
about 4-6 cores busy, memory bound). Before, the single-threaded staging copy
was the thread at 100% that starved the GPU.

On the slice the same change is a slight regression, because the redistributed
budget lets more groups reach the GPU and the GPU path is still slower than the
CPU there. It does not matter for the full model, where only one group
qualifies.

### Fast CPU conditioning

The reference `quantize_row_q8_0_ref` costs about 270 M weights/s, the dequant
about 2700 M/s: the quantize, not the dequant, dominates the conditioning. The
CPU backend exports `ggml_get_type_traits_cpu` as a proc address, and the cache
uses its SIMD `from_float` for Q8_0. That takes the Q8_0 path from 56 to 21
ms/token, so conditioning is now as cheap as the raw copy.

| 2-expert slice, ub 256 | ms/token |
|---|---:|
| raw weights, shared bank | 22.0 |
| Q8_0, reference quantize | 56.2 |
| Q8_0, SIMD quantize | 21.3 |
| F32, no GPU dequant | 22.0 |

`LLAMA_MOE_CACHE_PREFILL_F32=1` conditions to F32 and needs no GPU dequant at
all. It is not faster than Q8_0 or the raw path, so on this slice the GPU
dequant is not the wall: the remaining ~13 ms/token over the CPU (8.0) is the
GPU compute and graph overhead (attention, the per-expert loop, the SiTU round
trip), not the weights. A custom int8 GEMM would save bank memory, but these
measurements do not justify it on time.

PPL at ub 64: CPU 1.5856, raw 1.5439, Q8_0 1.4914, F32 1.5060.

### CPU side Q8_0 conditioning

By default (`LLAMA_MOE_CACHE_PREFILL=1`) each layer is dequantized to Q8_0 on
the CPU before the prefetch and the banks are allocated as Q8_0. This is the
second bullet of the design: the CPU conditions, the GPU only runs the F32 GEMM.
`LLAMA_MOE_CACHE_PREFILL_RAW=1` copies the host bytes unchanged, and
`LLAMA_MOE_CACHE_PREFILL_F32=1` conditions to F32 (no GPU dequant, 4x the
bytes, same speed, so Q8_0 is the default).

It is numerically correct (PPL 1.3963 vs 1.4032 on the CPU at the same ubatch)
and it uses 1 byte per weight: for the full model one layer is about 1.08 GiB
of Q8_0 instead of about 4.1 GiB of F32, so the bank fits the budget.

It is also 3.3x slower: 234 ms/token vs 72 ms/token on the slice. The reference
`to_float` dequant of Q2_0/IQ1_S/IQ2 and `quantize_row_q8_0_ref` are scalar,
and conditioning a layer costs more CPU time than the GPU dequant it removes.
For the full model that is about 37G weights to convert per ubatch, far more
than the 32 s prefill budget at the measured rate.

So the idea is sound but needs a fast CPU dequant+quantize (or a GPU int8 GEMM
that consumes Q8_0 directly) before it can pay off.

### Conclusion

The streaming design works as intended but does not pay off on this part. The
upload is 4x slower than it needs to be because it is single-threaded, and even
a perfect upload leaves the GPU path about 3x slower than the CPU. The limit is
the GPU side: no XMX, no MMQ, and a decode path that is not limited by the
weight bandwidth. The page cache already acts as an expert cache for the CPU
path and does it without a copy.

The next useful steps are a parallel upload and a prefill kernel for Q2_0 and
NVFP4. Until then, `-ngl 99 -ncmoe 99` with the experts on the CPU is the
fastest configuration for both prefill and decode.

## Later update

The current defaults differ from this historical measurement:

- the ring stores raw host bytes only; the Q8_0 bank mode is gone
- the tiled MMVQ kernels were fixed to count each dot once
- Q2_0/NVFP4 fused-GEMM A-stages exist; Q8_0 B is dequantized to F32 before
  the grouped GEMM, gated on grouped support. On this Iris Xe (no XMX combo)
  the default down is the per-matmul fused SIMT route up to 128 rows (tiny
  rows use the grouped BN=16 launch with narrow 2/4/8/16 column buckets); big
  experts above 128 rows still fall back to the library F16 route. Tiny gate_up
  is fused by default and grouped across tiny experts; wider gate_up uses the
  library/K-slice route with the width gate default 256 rows.
- Inkling 2 single-stream prefill with per-token sinks, folded relbias, or a
  per-head mask routes to the chunked oneDNN `gemm_gqa` FA path when its
  shape/type gate matches (`Q >= 32`, `D == 128`, `rep <= 8`, F16/q4_0/q8_0
  KV, no softcap/ALiBi; `GGML_SYCL_FA_ONEDNN_CHUNKED=0` falls back to TILE).
  It reached q4_0 pp1024 `57.66`, F16 pp1024 `55.77`, and pp2048 `-ub 2048`
  `63.28`/`64.61` t/s (`-r 3`), within about 1-5% of `-fa off` at pp512-pp2048
  and faster than `-fa off` at pp2048 `-ub 2048`. Short queries and decode
  stay on TILE/VEC; `-fa off` keeps a small pp512/pp1024 F16 prefill edge.
  See `README.md` and `inkling2-sycl-chunked-fa-design.md`.
- FA row lists (`ggml_flash_attn_ext_rows`) are used only when `kv_unified`
  enables `fused_kv_rows`; the SYCL row-list path requires F16 K/V
  (`ggml_sycl_flash_attn_ext` / `ggml_sycl_flash_attn_ext_supported` in
  `ggml/src/ggml-sycl/fattn.cpp`), so quantized KV falls back to dense-mask
  attention (including the chunked path for eligible prefill).
- `--hybrid-decode-cpu` (enabled by default in the common tools and
  `llama-bench`; common tools disable with `--no-hybrid-decode-cpu`,
  `llama-bench` disables with `--hybrid-decode-cpu 0`; the direct API field
  `llama_context_params.hybrid_decode_cpu` defaults to `false`) puts the
  attention KV and recurrent caches in `SYCL0_shared` and runs prefill on the
  GPU ring and decode on the CPU with the same cache buffers; see
  `inkling2-streaming.md` for the measurements and caveats.
- `--dense-buffering <0|1>` (common tools and `llama-bench`, default `0`;
  `--no-dense-buffering` in common tools; direct API field
  `llama_context_params.dense_buffering`; requires hybrid decode CPU) keeps the
  dense layer weights and output head in an explicit host buffer during decode,
  allocates it on decode entry, and frees it on switching to prefill or context
  destruction; experts and the token embedding stay in the mmap and the prefill
  ring is unchanged. See `inkling2-streaming.md`.
- Shared buffers skip persistent reorder extras (`3ab9625fa`), so shared ring
  slots and shared KV/recurrent buffers stay in raw layout; short prefills
  were the observed corruption case; see `inkling2-streaming.md`.

See `inkling2-streaming.md` for the current controls.
