# Inkling 2 weight streaming

This note covers the CPU-prefetch / GPU-compute path for Inkling 2 on the
Alder Lake GT2 iGPU (Iris Xe, 80 EU). It describes the current defaults, the
ring behavior, page-cache handling, the Vulkan q8_0 fix, and the measured
results.

## Recommended setup

For this fork on this host (7.22 GiB model, about 7.5 GiB RAM), the recommended
configuration is:

- `-ngl 99` with `--stream-weights` (the default): the model stays in the
  reclaimable mmap and the ring streams whole layers to the GPU for prefill;
- op offload disabled (the default): the token embedding, the output norm, the
  output res query and the output head stay on the CPU instead of being copied
  to the device per graph;
- `--hybrid-decode-cpu` enabled by default (common tools disable with
  `--no-hybrid-decode-cpu`; `llama-bench` disables with `--hybrid-decode-cpu 0`):
  prefill uses the GPU ring and decode runs on the CPU with shared
  KV/recurrent caches;
- the default ring depth 2, which is 3 slots and about 1.22 GiB.

That is a memory-first setup: it makes the 7.22 GiB model usable on this host.
It is not the fastest setup for a machine that can hold the whole model in
VRAM. There, load the weights normally (`--no-stream-weights` or
`--stream-weights 0`), disable hybrid (`--no-hybrid-decode-cpu` in common
tools; `--hybrid-decode-cpu 0` in `llama-bench`), and enable op offload
(`--op-offload` or `-opo 1`).

## Backend choice

SYCL is the preferred backend for the CPU-prefetch / GPU-compute path:

- it has a CPU-writable shared USM bank (`sycl::malloc_shared`),
- it reports mmap support, so the model can stay mmap-backed,
- it has type-specific q8_0 dequant and expert GEMM paths.

Vulkan works for op offload now, but it has no CPU-writable bank and it is
slower on this iGPU. With op offload disabled, the Vulkan CPU-expert
configuration remains the fastest Vulkan option.

## Defaults

`llama-bench` and the common tools use these defaults:

| Setting | llama-bench | common tools |
|---|---|---|
| `-lm, --load-mode` | `mmap` | `mmap` |
| `--no-host` | enabled | enabled |
| `--stream-weights` | enabled | enabled |
| `--hybrid-decode-cpu` | enabled (default) | enabled (default) |
| op offload | disabled (default) | disabled |

For `llama-bench`, op offload is controlled by `--op-offload`:

```text
-opo,  --op-offload <0|1>       (default: 0)
-nopo, --no-op-offload <0|1>    (default: 1)  # alias
```

Use `-opo 1` to enable it. `-nopo` is kept as a compatibility alias. For
`llama-cli` and `llama-server`, use `--op-offload` to enable it. The default is
disabled.

The values can still be overridden per run, for example with `-lm auto`,
`-lm none`, or `--op-offload` (which needs `--no-hybrid-decode-cpu` in the
common tools or `--hybrid-decode-cpu 0` in `llama-bench`). `--no-host` is
one-way: there is no CLI flag to re-enable backend host buffers once the
default is enabled.

### Budget

`LLAMA_PINNED_BUDGET_MIB` clamps the whole-layer ring. It subtracts the model's
non-host buffers and a fixed 256 MiB reserve, then limits the ring to what is
left.

It does not account for the KV cache, scheduler compute buffers, the per-thread
fill bounce buffers, host-pinned buffers, or `--mlock` pages. The budget is
therefore advisory, not a hard cap. Use `llama_get_memory_breakdown()` and the
process RSS to check the actual footprint.

## Why mmap and no host buffers

On the Vulkan iGPU, `AUTO` resolves to no mmap when `-ngl > 0` because the
device reports `mmap_support = false` unless `GGML_VK_HOST_IMPORT=1`. Without
mmap, the model is read into normal buffers and the 7.22 GiB model does not fit
on an 8 GiB machine.

CPU tensor overrides (`-ncmoe`, `-ot ...=CPU`) now always use
`ggml_backend_cpu_buffer_type()`. They no longer select a backend host buffer
such as `Vulkan_Host` or `SYCL_Host`. Host buffers pin the weights and can
exhaust RAM even when mmap is enabled. With the plain CPU buffer, the weights
stay in the mmap and can be evicted.

## How the ring works

The stream cache is one whole-layer ring for the first GPU device; layers on
other devices are left alone. A slot holds one layer's host-resident weights
used by GPU ops: the dense tensors (attention, norms, short convolutions, clip
scales) and the expert tensors (`gate_up`, `down`).

For each layer the cache:

1. reads the layer's tensors from the model file (a direct read, or the mmap
   when direct I/O is not available),
2. writes them into a ring slot,
3. runs the layer from that slot.

The expert matmuls use the real expert ids, because the slot holds all
`n_expert` experts. There is no slot map and no CPU miss part.

Matmul weights and the small per-layer tensors (norm weights, short-conv
kernels, clip scales, res queries, router bias) all read the bank, so those ops
stay on the GPU with the rest of the layer. The SYCL backend implements SiTU and
L2_CLIP for the same reason: without them the MoE activation and the clip chain
forced a CPU segment and a copy of the gate/up tensors per layer.

The ring is used for prefill ubatches (more than one token per unique sequence). Decode reads the host weights. The ring
is filled by the layer's first streamed op and prefetched `depth` layers ahead.
The ticket pool holds `8 * (n_layer + 1)` streamed layer uses; beyond that the
cache keeps the host weights and logs a warning once per graph.

## Hybrid GPU prefill / CPU decode

Hybrid decode CPU is enabled by default in the common tools and `llama-bench`
(common tools: `--hybrid-decode-cpu` / `--no-hybrid-decode-cpu`; `llama-bench`:
`--hybrid-decode-cpu <0|1>`). The direct API field
`llama_context_params.hybrid_decode_cpu` defaults to `false`. It splits the
phase work:

- prefill (more than 8 tokens per unique sequence, `n_tokens > 8 * n_seqs_unq`):
  the existing stream ring runs the layer weights on the GPU;
- decode (up to 8 tokens per unique sequence): the ring is skipped, the whole
  graph is forced to the CPU backend, and the host weights are read directly.
  This keeps short prompts and DSpark speculative verification batches on the
  CPU decode path.

The attention KV cache and recurrent short-conv state are allocated in the
CPU-writable device buffer (`SYCL0_shared` on SYCL) when hybrid mode is
enabled. The SYCL shared buffer type is now marked host-accessible so the CPU
backend accepts it; both backends use the same buffer in place. The graph
carries an explicit `llm_graph_phase` through `llm_graph_params.phase`. The
phase backend policy (`apply_phase_backend`) forces every tensor of a decode
graph to the CPU backend, overriding the generic `graph_get_cb` placement.
The context synchronizes at the prefill/decode transition and joins stream
prefetch before switching.

Dense buffering (`--dense-buffering <0|1>` in common tools and `llama-bench`,
plus `--no-dense-buffering` in common tools; default `0`; direct API field
`llama_context_params.dense_buffering`) keeps the dense layer weights and the
output head (655 tensors, 931.63 MiB) in an explicit host buffer while decoding.
It requires hybrid decode CPU. The buffer is allocated on entry to a decode
phase, filled from the model file with direct I/O when available, and kept
across all decode ubatches and consecutive decode calls. It is freed when
switching back to prefill or when the context is destroyed; the token embedding
and experts stay in the mmap. The prefill ring is unchanged and is not freed.
The logs report the enabled size, allocation, fill mode, and release; the
ordinary host buffer is not part of `llama_get_memory_breakdown()`.

CPU `MUL_MAT_ID` prefetch (`GGML_CPU_MMID_PREFETCH`, default on; `0` disables)
queues readahead with `madvise(MADV_WILLNEED)` for the selected expert slices
of the tensor being computed as soon as the op starts with the router IDs ready.
The op prefetches only its own weight slices; `gate_up` starts right after the
router, and `down` is prefetched when its own matmul starts. It only affects
mapped host expert weights and returns immediately without waiting for the pages.

With dense buffering and prefetch, decode is close to I/O-bound: each token
requests roughly 0.65-0.8 GiB of experts when misses dominate (the looped-layer
sum is closer to ~0.8 GiB; older estimate ~653 MiB). At ~4 t/s that is about
2.5-3.2 GiB/s, near the measured 2.4-2.9 GB/s direct-read rate and the ~3.5 GB/s
Gen3 NVMe ceiling. Remaining pure-decode levers are modest: expert page-cache
retention or a hot-expert cache (including reusing the idle ring as a decode
cache), prefetching `down` during `gate_up`, deeper I/O queueing, and sharing
experts across batched sequences.

MTP/speculative decoding uses the CPU decode path for verification up to 8
tokens per sequence. `ubatch_phase()` now classifies a batch as PREFILL only
when `n_tokens > 8 * n_seqs_unq`; the DSpark draft with block size 8 fits on the
CPU path, reading the union of selected experts across verification tokens and
using the dense buffer. Larger verification batches (more than 8 tokens per
sequence) still go through the GPU ring, which streams whole layers with all 128
experts (~12.4 GiB of expert bytes per pass with the loop).

Inkling 2 DSpark notes for the hybrid setup: keep the drafter on CPU with
`--spec-draft-ngl 0`. The draft model inherits `stream_weights`, so GPU layer
offload leaves its weights `CPU_Mapped` and adds host/device copy overhead; the
default took 598 ms per draft call and gave 0.86 t/s generation in a short test,
while `--spec-draft-ngl 0` took 281 ms and gave 2.08 t/s (acceptance 3/9). With
hybrid CPU decode also set `LLAMA_DFLASH_DEV=0` so target features use host
copies; the device feature buffer crashed in CPU `ggml_compute_forward_set_rows`
when a small batch used the CPU decode path. The user service uses both flags
and `--dense-buffering 0` with `--spec-type draft-dspark --spec-draft-n-max 3
--spec-draft-p-min 0`.

Server prompt checkpoints deliberately split prompt batches to leave
`4 + n_ubatch` and the final 4 tokens for checkpoint creation, and also split at
user-message boundaries. Small tail ubatches (including 1-token prompt tails)
therefore run on the CPU decode path; the log `n_tokens` is cumulative processed
prompt tokens, and `progress` is rounded to 2 decimals, so a tail logs as 1.00
before the prompt ends.

The option requires streamed host weights and disabled op offload, which are
the defaults in both common tools and `llama-bench`. Passing
`--no-stream-weights` or `--op-offload` (common tools), or `--stream-weights 0`
or `-opo 1` (`llama-bench`, where hybrid is `--hybrid-decode-cpu <0|1>`), is
rejected at parse time unless hybrid is also disabled (`--no-hybrid-decode-cpu`
in common tools; `--hybrid-decode-cpu 0` in `llama-bench`). The
context also checks for a backend with a CPU-writable device buffer and host
weights; otherwise it logs a warning and disables it. It enables KV offload
if it was disabled. The initial fit
simulation uses a `no_alloc` model and may print
`hybrid decode CPU needs host weights and a CPU-writable GPU cache buffer,
disabling`; that probe is not the real context and the real context follows
the normal validation. `sched_reserve()` reserves the prefill graph with
`LLM_GRAPH_PHASE_PREFILL` and the token-generation graph with
`LLM_GRAPH_PHASE_DECODE` (`graph_reserve()` infers the phase from
`n_tokens > 8 * n_seqs_unq` when no explicit phase is passed), so both GPU and
CPU compute buffers are sized up front. Crossing a phase still rebuilds the
graph topology; repeated ubatches within a phase reuse the active graph. The
phase test is `n_tokens > 8 * n_seqs_unq`: a ubatch with up to 8 tokens per
unique sequence is decode, so parallel multi-sequence decode and small
speculative verification batches stay on the CPU path.
Shared buffers stay in raw layout: `ggml_backend_sycl_buffer_init_tensor`
skips persistent reorder extras for all shared buffers (`3ab9625fa`), since
ring slots are refilled and reused and shared KV/recurrent buffers are
written directly by both backends. Short prefills (`n_tokens <= 8`),
including the server 2-token `common_context_can_seq_rm` probe, were the
observed failure case and no longer reorder ring slots in place.

The CPU Inkling2 glue fusions reject a chain when its output overlaps an input
that the fused kernel reads. `6caa0b1c9` added the missing guards after hybrid
`-fa off` decode corrupted the attention mask: the F32 mask path skipped the
mask-fused relbias branch and used the unguarded non-mask fusion, whose output
aliased a dead input in the hybrid decode compute buffer. CPU prefill keeps the
fusion when no overlap occurs and falls back to unfused ops when it does.

The SYCL Inkling2 relbias chain is matched before allocation, and when it
feeds a flash-attention node the final per-head F16 mask is folded into the
TILE and chunked oneDNN FA paths. `ggml_backend_sycl_graph_optimize()` marks
the relbias intermediates (and the final mask node) with
`GGML_TENSOR_FLAG_NO_ALLOC`, `ggml-alloc` skips those tensors, and
`add_alloc_dep` keeps the external relbias sources alive until the fused node.
FA reads `tab`/`Rcur`/`pos`/raw mask from `src[6..9]` and computes the bias on
the fly; the raw causal mask is still used for the `KV_max` scan and chunk
activity table. The final mask is no longer allocated or written.

Measured with hybrid q4_0 `-fa on`: `SYCL0 compute` dropped from 408.34 to
267.16 MiB at pp1024 (the mask removal is absorbed by another peak there) and
from 601.34 to 333.16 to 280.16 MiB at pp2048 after no-alloc and the FA fold.
At 16K the fold should cut the remaining ~1.2 GiB to roughly 0.4-0.5 GiB.
The no-alloc pass rechecked hybrid `-fa off` one-chunk PPL at `3.4485` and
q4_0 `-fa on` at `3.7383`; the FA fold's q4 PPL ranges overlapped with the
disabled path (`3.78-3.80` vs `3.73-3.76` while the host was busy), and a
greedy completion A/B diverged after several tokens, so logits-level
equivalence and other-text PPL remain open. Single `-r 1` runs first indicated
a possible ~8-13% prefill-throughput cost versus no-alloc only. The TILE bias
path (`fa1803724`) caches per-column `Rcur` in registers, prefetches table
rows and caches raw mask offsets before KQ compute, and for fused head-dim-128
`gqa_ratio % 3 == 0` calls groups 3 Q heads (`ncols=6`) to share the table/raw
mask inputs. Paired `-r 3` hybrid q4_0 `-fa on` pp1024 runs measured 46.2-47.5
t/s with the fold versus 44.5-46.4 t/s with `GGML_SYCL_INKLING2_FA_BIAS=0`,
with `SYCL0 compute` unchanged at 267.16 MiB. The README tables at that pass
were refreshed at `fa1803724` in `eb38046ad`; other sizes were not A/B-tested
against the disabled path. The fold is retained because it removes the 768 MiB
mask and
its attention traffic.

One-chunk PPL on the frozen 4000-byte excerpt `docs/development/ppl.txt`
(`-c 256 --chunks 1 -ngl 99 --stream-weights --hybrid-decode-cpu -t 10`,
model `Inkling-2-Mini-UD-IQ1_S.gguf`):

| KV type | extra flags | PPL |
|---|---|---:|
| F16 | `-fa off` | `3.4485 +/- 0.61709` |
| F16 | `-fa on` | `3.6593 +/- 0.71963` |
| q4_0 | `-fa on -ctk q4_0 -ctv q4_0` | `3.7401 +/- 0.77308` |
| q8_0 | `-fa on -ctk q8_0 -ctv q8_0` | `3.7664 +/- 0.77029` |

These values are only comparable on this exact text and command; quantized V
requires `-fa on`. The table predates the per-token sink fix and the relbias
no-alloc/fold passes; the later checks are below. The chunked FA pass measured
F16 `3.4375` and q4_0 `3.4775` in the same one-chunk shape. The q4_0 and q8_0
difference is inside the one-chunk uncertainty, and `-fa on` changes the
attention path relative to `-fa off`.
Earlier one-chunk PPL values in this file or the handoff from other builds
differ by about 0.01-0.02 because of kernel rounding and one-chunk noise.
The SYCL relbias no-alloc pass rechecked `-fa off` at `3.4485` and q4_0
`-fa on` at `3.7383` (within the same variance). The FA-fold q4 runs ranged
`3.78-3.80` with the fold and `3.73-3.76` with `GGML_SYCL_INKLING2_FA_BIAS=0`
on a busy host; the throughput-fix build measured `3.7708` vs `3.7403` in a
paired run. Both ranges overlap and GPU logits are not bit-reproducible.
Greedy and logits-level equivalence checks remain open.

The current `-r 3` hybrid tables (including `tg32` and `tg128`, refreshed in
`c88c42717` at build stamp `94de01247 (12834)`; FA off unchanged from the
`d41ffe56a` refresh) are in the
[README](../../README.md); they supersede the initial single-run numbers
below. The initial hybrid pass at commit `569bcbee4` (`-fa off`, `-t 10`; the
binary was linked before the commit and reports build stamp
`f58161f53 (12800)`) measured:

| test | result |
|---|---:|
| pp512, hybrid, `-r 1` | `46.23 t/s` |
| tg128, hybrid, `-r 1`, n_ctx=128 | `3.68 t/s` |
| one-chunk PPL (`docs/development/ppl.txt`, `-c 256 --chunks 1`) | `3.4515 +/- 0.61841` |
| completion (`llama-completion --no-conversation`) | `The capital of France is Paris.` |
| shared context, `-c 512` | `1321.36 MiB` (`1221.70` ring + `96.00` KV + `3.66` RS) |

At that first pass, the pp512 result was within the existing prefill range
(`45.7`/`46.67` t/s), and the PPL matched the earlier GPU/CPU references
(`3.4464`/`3.4505`). The tg128 run still had the pinned `1221.70 MiB` ring
allocated even when no prefill happened; CPU decode at `3.68 t/s` was
therefore below the CPU-only decode range because the host only has 7.5 GiB
RAM. Short prompts pay the full ring fill: `llama-bench -p 24 -n 0` measured
`0.35 t/s` and the completion prompt eval was `64.5 s` for 24 tokens, while
`llama-bench -p 512` hides the fill behind compute. These short-prompt
timings are from the initial pass.

Usage notes:

- `llama-cli --jinja` works; for Inkling 2 the parser adds the assistant
  `<|message_model|>` header when the GGUF template omits
  `add_generation_prompt`;
- `llama-completion` also works with `--no-conversation`, the full Inkling
  template prompt, and an explicit `-n`;
- `llama-completion` prints the prompt first and has no output during prompt
  eval, so a short prompt can look hung for about a minute (initial-pass
  timing; see the table above);
- high CPU and low disk activity mean CPU decode, not the GPU ring fill;
- hybrid `-fa off` decode was fixed and verified at `6caa0b1c9`; `-fa on`/
  `-fa auto` and quantized KV (`q4_0`/`q8_0`) have been run at the
  wiring/throughput level, and quantized-KV PPL was measured on
  `docs/development/ppl.txt` (table above), but logits comparisons and other
  texts remain open; `kv_unified` with quantized KV (the
  `ggml_flash_attn_ext_rows` fallback) is untested;
- llama-cli multi-turn decode -> prefill transitions work, including
  quantized KV (`q4_0`, `-fa on`);
- multi-sequence decode uses the decode phase, but no server or parallel-client
  regression test covers it yet.

The bank is a CPU-writable buffer:

- SYCL shared USM: the CPU writes it directly and the GPU reads it in place;
- a host buffer, when the backend has no shared type.

A device-only bank is not supported: the cache disables itself with a warning.

Relevant controls:

```text
--stream-weights             keep the weights in the CPU buffer and stream them for prefill (default)
--no-stream-weights          load the weights normally
--hybrid-decode-cpu          prefill on the GPU ring and decode on the CPU using shared caches (default: on)
--no-hybrid-decode-cpu       disable hybrid decode CPU
--dense-buffering <0|1>      keep dense layers and the output head in a host buffer during decode (default: 0)
--no-dense-buffering         disable dense decode buffering
LLAMA_ARG_HYBRID_DECODE_CPU=0|1  environment control for common tools
LLAMA_ARG_DENSE_BUFFERING=0|1    environment control for common tools
GGML_CPU_MMID_PREFETCH=0|1   wake selected expert pages with MADV_WILLNEED at CPU MUL_MAT_ID start (default 1)
GGML_SYCL_INKLING2_FA_BIAS=0  disable the SYCL Inkling2 FA-fold bias path (A/B escape hatch)
LLAMA_STREAM_CACHE_MIB=<n>   cap on the whole-layer ring, unset = depth only, 0 disables
LLAMA_STREAM_CACHE_DEPTH=<n> layers prefetched ahead, default 2
LLAMA_STREAM_FILL_THREADS=<n> split one layer fill across n threads, default 2
LLAMA_STREAM_O_DIRECT=0      fill from the mmap instead of a direct file read
LLAMA_PINNED_BUDGET_MIB=<n>  total pinned budget, caps the ring
GGML_SYCL_MMVQ_IQ_TILED=1    tiled IQ1_S/Q2_0 dense prefill
GGML_SYCL_MMVQ_IQ_TILED_MAX_N=16  tiled path only up to this many columns
GGML_SYCL_XMX_GATHER_TYPES=<mask>  XMX gather type mask (bits 15/16 off; the SIMT down does not use it)
GGML_SYCL_MMID_SCHED=1       device-scheduled MMID route (default 1, bitmask)
GGML_SYCL_MMID_TIMING=1      log MMID host wait/sort/launch timings
GGML_SYCL_MMID_CHECK=1       compare grouped and per-expert MMID outputs
GGML_SYCL_MMID_SIMT=1        SIMT grouped expert GEMM prototype (small-N win, see inkling2-sycl.md)
GGML_SYCL_FG_SIMT=1          SIMT per-matmul fused GEMM for wider gate_up (tiny gate_up and down up to 128 rows are default, see inkling2-sycl.md)
GGML_SYCL_FG_SIMT_Q8=1       fused Q8_0-src1 matmuls outside the MoE down (down up to 128 rows is default)
GGML_SYCL_FG_SIMT_CHECK=1    compare the fused Q2_0 down with the eager path
GGML_SYCL_FG_HALF_DECODE=1   half2 A decode in the fused tile (off by default, accuracy cost)
GGML_SYCL_GATEUP_KSLICE=0    disable the default K-sliced gate_up dequant for F32/F16-src1 MMID (unset/1 enables)
GGML_SYCL_GATEUP_KSLICE_MIN_N=<n>  only K-slice gate_up experts wider than n rows (default 256)
GGML_SYCL_GATEUP_KSLICE_CHECK=1  compare the K-sliced gate_up with the full path
GGML_SYCL_FA_ONEDNN_CHUNKED=0 fall back from chunked oneDNN FA to TILE (default 1)
GGML_SYCL_FA_CHUNK_KV=<n>    chunked FA KV chunk, default 512 (clamped/rounded to 32)
GGML_SYCL_FA_CHUNK_Q=<n>     chunked FA Q tile, default 256 (clamped 1..1024)
-fa on                       force flash attention (dense FLASH_ATTN_EXT; chunked oneDNN for eligible prefill; row-list only with kv_unified + F16 K/V)
```

`LLAMA_STREAM_FILL_THREADS` splits one layer fill across threads, default 2.
With the mmap fill, the source layer is also read ahead before the copy, which
pulls it into page cache without changing the pinned ring. The direct fill does
not read ahead, because its whole point is to stay out of the page cache.
The gate_up K-slice is enabled by default (unset or `GGML_SYCL_GATEUP_KSLICE=1`
enables it, `GGML_SYCL_GATEUP_KSLICE=0` disables it): for K=2304 it uses the
4+5 superblock split (K=1024 + 1280),
otherwise 3-superblock slabs, accumulated with oneDNN sum post-ops. The gate
requires `src1_ncols > GGML_SYCL_GATEUP_KSLICE_MIN_N` (default 256),
`ne10 >= 3*QK_K` and `ne10 % (3*QK_K) == 0`, on the gate_up types IQ1_S,
IQ2_XXS, IQ2_XS and IQ2_S, with F32 or F16 src1;
`GGML_SYCL_GATEUP_KSLICE_CHECK=1` compares the first
expert of each type with the full path. It engages with the post-head F16
activation cache. See `inkling2-sycl-session.md`.

The ring stores raw host bytes. There is no CPU conditioning and no Q8_0 or F32
bank mode.

The Q2_0/NVFP4 grouped GEMM is F32-activation only. Q8_0 expert activations
(`GGML_PREC_Q8`) are dequantized to F32 first, and the dequant is gated on the
grouped support. On an XMX device the down experts can use the grouped path; on
the Iris Xe the XMX combos are 0x0. The MoE down is the fused per-matmul route
by default for 1-128 rows on the no-XMX path (Q8_0 B pack, f32 accumulator);
1-16 rows also run in the grouped BN=16 tiny-expert launch when there are at
least two such experts (using narrow 2/4/8/16 column buckets per expert width),
and big experts above 128 rows still fall back to the library F16 route. The Q2_0/NVFP4 gather
bits (15/16) stay off by default; the other gather bits only select the
grouped/XMX path, and the Q2_0 grouped path is wrong on the loop model, so it
declines. Tiny gate_up is fused by default; wider gate_up uses oneDNN/K-slice.

## 64K context memory footprint (q4_0)

Measured with `llama-bench` at build `fa1803724 (12830)` using
`-p 65536 -n 0 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -fa on
-ctk q4_0 -ctv q4_0 -ub 1024 -r 1 --no-warmup`; the run was stopped after the
memory report and before a timing row:

| component | MiB | notes |
|---|---:|---|
| `SYCL0_shared` context | 1895.11 | `1221.70` ring + `673.41` q4_0 KV/recurrent state |
| `SYCL0` compute | 841.16 | ub1024 device workspace; q4_0 FA TILE K/V F16 staging is about 256 MiB at 65K (4x the ~64 MiB at 16K) |
| `SYCL_Host` compute | 414.04 | host workspace; includes dense `self_rel_pos`/raw-mask inputs scaling with `n_kv * n_tokens` |
| non-reclaimable subtotal | 3150.31 | sum of the three rows above |
| `CPU_Mapped` model | 7393.18 | reclaimable mmap model |
| reported total | 10543.49 | non-reclaimable + mapped model |

The remaining device-side long-context peak was the q4_0 K/V F16 staging and
workspace; the host-side peak is dominated by the dense mask/position inputs.
The native q4_0 TILE path is done (`94de01247`), and device-side/generated
mask and position inputs are the main remaining reduction.

The native q4_0 TILE path removes the F16 K/V staging for the folded Inkling 2
q4_0 path. A stopped-before-timing `llama-bench` run of the same setup
reports:

| component | MiB | notes |
|---|---:|---|
| `SYCL0_shared` context | 1895.11 | `1221.70` ring + `673.41` q4_0 KV/recurrent state |
| `SYCL0` compute | 660.16 | down from `841.16`; F16 K/V staging no longer allocated |
| `SYCL_Host` compute | 414.04 | unchanged |
| non-reclaimable subtotal | 2969.31 | down from `3150.31` |
| `CPU_Mapped` model | 7393.18 | reclaimable mmap model |
| reported total | 10362.49 | down from `10543.49` |

The native path also reads q4_0 directly in the TILE loops for the folded path;
the non-folded q4_0 path still stages F16.

The subsequent chunked oneDNN FA pass in `c88c42717` keeps the same 65K
footprint: a stopped-before-timing run still reports `SYCL0_shared`
`1895.11 MiB`, `SYCL0 compute` `660.16 MiB`, `SYCL_Host compute` `414.04 MiB`,
non-reclaimable `2969.31 MiB`, and total `10362.49 MiB`. The chunk scratch is
reserved in the FA output allocation and overlaps the existing graph peak; the
mask activity table is a per-ubatch cached scan of the raw mask.

## Prefetch depth

`LLAMA_STREAM_CACHE_DEPTH` is the number of layers prepared ahead of the one the
GPU computes. With the default depth 2, layer `n+2` is copied while the GPU
computes `n`, and layer `n+1` is still in flight from the previous step.

The ring has `depth + 1` slots. `n_slots = min(depth + 1, budget / slot_bytes)`,
where `slot_bytes` is the largest layer's dense + expert bytes. At depth 2 that
is 3 slots. The bank is `n_slots * slot_bytes`, so the meaningful knob is the
depth; `LLAMA_STREAM_CACHE_MIB` and `LLAMA_PINNED_BUDGET_MIB` only cap the slot
count. The cache logs the slot size, the slot count and the bank size.
The fill splits tensor bytes into 4 MiB chunks and balances them by bytes across
the fill threads, so the large expert tensors do not all land on one worker.

## Flash attention

The row-list path (`ggml_flash_attn_ext_rows`) is gated by `fused_kv_rows`,
which is enabled only when `kv_unified` is set and the probe succeeds; the
default CLI/bench runs use dense `ggml_flash_attn_ext`. On SYCL the row-list
path gathers K/V rows into contiguous F16 buffers and requires F16 K/V
(`ggml_sycl_flash_attn_ext` / `ggml_sycl_flash_attn_ext_supported` in
`ggml/src/ggml-sycl/fattn.cpp`), so quantized KV with unified cache must fall
back to dense-mask attention. The per-head mask patch makes `-fa auto` enable
FA for this model. Before the chunked FA pass, the TILE path was slower than
the manual oneDNN attention path at pp1024 (`fa1803724`: `59.8` vs `46.8` t/s,
about -22%). Since `c88c42717`, single-stream prefill uses the chunked oneDNN
GEMM FA path and is within about 1-5% of `-fa off` (`-r 3`: q4_0 pp1024 `57.7`
vs `58.7`, F16 `55.8` vs `58.7`; both pp2048 `-ub 2048` rows are faster than
`-fa off`). `-fa off` remains slightly faster for pp512/pp1024 F16 prefill; otherwise
`-fa on` is near parity and saves memory.

## Parallel prefetch

The prefill prefetch threads read the layers ahead while the current layer
computes. With depth 2, two layers are in flight: `n+1` from the previous step
and `n+2`, started while the GPU computes `n`. Each thread fills its ring slot
from the layer's host tensors.

## Direct fill

The fill reads the model file directly (`O_DIRECT`) when the model is a
single-shard GGUF loaded from a path, and falls back to `memcpy` from the mmap
otherwise.

The mmap fill goes through the page cache. On this host the model does not fit
in RAM, so every page that enters the cache evicts something else, and the
evicted page is often a dirty anonymous page that must be written to the
swapfile on the same SSD. The fill becomes a read stream mixed with swap
writes. Measured on this host, cold 256 MiB reads:

```text
O_DIRECT                2.4 - 2.9 GB/s
buffered read()         ~1 - 2.5 GB/s
mmap + memcpy           0.4 - 1.3 GB/s
```

The SSD is not the limit. The direct fill is implemented as:

- one `llama_file` opened with direct I/O; the alignment comes from
  `st_blksize` (4096 bytes here),
- each fill thread reads its tensors with `pread` in 4 MiB chunks through an
  aligned bounce buffer, so the unaligned tensor edges are handled by the
  buffer and not by the read,
- the fallback is per tensor: an unknown file offset, a failed allocation, a
  short read, or a read error copies that tensor from the mmap instead.

The fd is shared; `pread` does not use the file offset, so the fill threads do
not race. `MADV_WILLNEED` is skipped in direct mode so the layer is not pulled
back into page cache. Models with more than one shard, and models loaded from a
`FILE *` or a gguf context, keep the mmap fill because their file offset cannot
be resolved.

The startup log reports the mode:

```text
impl: SYCL0_shared, 24 layers, 700 tensors, 3 slots, 2 fill threads, 1221.70 MiB bank, direct fill
```

Direct fill, `-r 3` with `platform_profile=performance` and the 8-row
llama-bench output cap, measured at build `63356604f`: pp128 15.9, pp256 23.1,
pp512 32.3, pp1024 37.7, pp2048 34.8 t/s. Alternating runs with the same cap
measured the mmap fill at pp512 22.1 and pp1024 29.1 t/s, so the direct fill is
+46% and +30% there. The earlier balanced-profile mmap table was pp128 8.28,
pp256 13.29, pp512 20.33, pp1024 26.35. pp128 has the widest spread (+/-2.0 t/s
in this set); pp256 spreads by about +/-1.2 t/s. pp2048 is processed as two
ubatches of 1024 by default, so its per-expert width matches pp1024 and the
larger KV and attention explain the lower rate. With `-ub 2048` it reaches
36.0 t/s at 3594 MiB non-reclaimable, only +3% over the default because the
pass is fill-bound. On build `0ef509447` the two are within noise (35.7 vs
35.7 t/s), so the +3% does not reproduce. The short completion test still
produced coherent text.

These are pre-FA numbers. The previous README head table at `722a43d4c` gives
`-fa off` pp512/1024/2048/`-ub 2048` 38.1/43.0/35.5/32.0 and `-fa on`
34.1/37.7/32.2/32.9 t/s. The previous `49549bdd2` table was
37.4/42.4/36.5/32.7 off and 33.3/36.5/31.5/32.7 on; the earlier `e9d60ee9f`
table was 36.0/40.7/33.8/30.8 off and 32.4/35.8/30.7/30.9 on. The `+3%` for
`-ub 2048` does not reproduce; the longer row is the most sensitive to the
GPU boost/PL1 state (near 1.2 GHz / 12-13 W at the start, ~1.0 GHz / 8 W
sustained). An earlier `-r 3` run at `49549bdd2` gave 41.41 +/- 0.31 t/s at
pp1024; the gate_up K-slice is now default with F16 src1 (see
`inkling2-sycl-session.md`). After `794a8fdd8`, the `-r 3` README tables were
`-fa off` pp512/1024/2048/`-ub 2048` `39.1`/`49.5`/`45.9`/`48.0` t/s and
`-fa on` `34.6`/`42.5`/`37.3`/`40.7` t/s. At `eede54100`, they are `-fa off`
`45.7`/`56.7`/`54.5`/`58.0` t/s and `-fa on` `39.5`/`46.4`/`41.3`/`44.6` t/s;
`-ub 2048` is faster than the default with both FA modes (58.0 vs 54.5 off,
44.6 vs 41.3 on). The `-r 1` reference after `794a8fdd8` is pp512/pp1024
`39.48`/`49.78` t/s `-fa off` and pp1024 `41.99` t/s `-fa on`.

## Output reserve (`n_outputs_max`)

`llama_context_params.n_outputs_max` is the maximum number of output rows a
ubatch may request. 0 means `n_batch`. The context reserves a worst-case graph
at creation, and the output tensor is `[n_vocab, min(n_tokens, n_outputs_max)]`
F32. For this model `n_vocab` is 200058 (the GGUF padded `vocab_size` is
201024), so one row is about 782 KiB. The pp graph is reserved twice (before
and after the tg graph), so the host compute holds about two matrices:

| tokens | one matrix | two matrices |
|---|---:|---:|
| 128 | 98 MiB | 195 MiB |
| 256 | 195 MiB | 391 MiB |
| 512 | 391 MiB | 781 MiB |
| 1024 | 781 MiB | 1563 MiB |

These rows are reserved, not written. A chat prefill flags only the last token
(`common_batch_get_one`), so the actual graph writes one row and the rest is a
high-water allocation the scheduler keeps for the context lifetime.

`llama-bench` and `llama-completion` set `n_outputs_max = 8`. Effects:

- memory: the reserve drops by almost two matrices; the pp set at
  `platform_profile=performance`, `-r 3` went from 1512/1742/2294/3496 to
  1330/1376/1568/2030 MiB non-reclaimable, and from 8905/9136/9687/10889 to
  8723/8769/8961/9423 MiB total. The small residual is the 8-row reserve
  (about 6 MiB per matrix) plus allocator overhead;
- throughput: no work is removed. The measured pp numbers moved by a few
  percent, which is within the host spread, so treat it as memory relief, not
  a compute speedup;
- capability: 8 rows per ubatch is one output per sequence plus margin. It is
  not enough for logits-all, perplexity or per-token embeddings (n_tokens),
  n_parallel > 8, block speculative (n_parallel * (n_max + 1)), or the
  LFM3-D1 decision set (16). The value is a contract: a batch that requests
  more trips the assert in `output_reserve()`;
- generation length: unaffected. `n_predict` and EOS decide it; a 64-token run
  with the cap at 8 generated 63 tokens;
- KV cache: unaffected; it scales with `n_ctx`, not with the output reserve;
- attention: unaffected. Flash attention changes the attention workspace, not
  the output head or its logits matrix;
- precision: unaffected. The logits stay F32 because the sampler consumes
  `float`; the cap only changes the row count;
- scope: tool-local, not an API default. The library default stays 0 =
  `n_batch` for callers that need many outputs. A server should use
  `n_parallel`, and `n_parallel * (n_max + 1)` for block speculative.

`output_reserve()` also sizes its host logits/embedding buffer from the same
value, and, when backend samplers are configured, the sampler logits, probs and
candidate buffers. At 8 those are a few MiB; at `n_batch` they add another
matrix-sized allocation.

8 rather than 1 leaves a small margin for a single sequence with a
multi-output step, at about 6 MiB per matrix.

## MMID host schedule

The gate/up and down expert matmuls of one layer use the same router ids, so the
SYCL backend reads the ids back and counts the routed rows once per layer use,
not twice. The schedule (ids copy, expert counts and offsets, routed rows and a
skipped flag, grouped tile schedule) lives in `ggml_sycl_mmid_schedule`.
This is the default host path for both MMID projections: gate_up uses fused
tiny experts plus library/K-slice wide experts, and down uses fused routes up
to 128 rows with library F16 for big experts. `GGML_SYCL_MMID_SIMT=1` uses the
device-side schedule instead (see `inkling2-sycl.md`).

The schedule is valid only for the split it was built in: a later split can
reuse the same tensor address, so `matches()` requires the same split uid, ids
tensor and dims. `begin_split()` records the current split at the top of the
graph compute.

The host schedule can be refilled only after the previous MMID's device work is
done, because the grouped GEMM enqueues a copy out of the tile schedule. The
backend waits once per call, before the first host write (the counting sort or
the grouped tile schedule), and records the end of the call with a SYCL barrier
event. Waiting on that event instead of draining the queue keeps the nodes
between two MMIDs running.

## Vulkan q8_0 fix

With op offload enabled, Vulkan previously aborted in the large-batch MMID
path:

```text
Missing CPY op for types: q8_0 f16
ggml_vk_get_cpy_pipeline()
ggml_vk_mul_mat_id_q_f16()
```

The non-contiguous q8_0 source was sent to the generic q8_0 -> f16 copy path,
which did not exist.

The fix adds:

- `pipeline_cpy_quant_f16` to the Vulkan device pipelines,
- generated `cpy_<type>_f16` shaders for q1_0, q2_0, q4_0, q4_1, q5_0, q5_1,
  q8_0, and iq4_nl,
- the q8_0 and related quantized -> f16 dispatch in
  `ggml_vk_get_cpy_pipeline()`,
- an explicit `D_TYPE` cast in `copy_from_quant.comp` so it compiles for
  `float16_t`.

Vulkan op offload now completes. It does not make the experts faster than the
CPU on this iGPU.

There is no dedicated `test-backend-ops` case yet for non-contiguous q8_0
`MUL_MAT_ID` on Vulkan.

## Benchmarks

All numbers below are single-repeat `llama-bench` runs unless noted. The model
is `Inkling-2-Mini-UD-IQ1_S.gguf`, 7.22 GiB, 26.07 B parameters, IQ1_S
1.5625 bpw.

| Configuration | Test | t/s |
|---|---:|---:|
| Vulkan, experts on CPU, op offload disabled | pp512 | 21.69 |
| Vulkan, experts on CPU, op offload disabled | pp1024 | 22.87 |
| Vulkan, op offload enabled | pp512 | 10.73 |
| SYCL, op offload enabled | pp512 | 25.35 |

The Vulkan CPU-expert runs used `-ngl 99 -ncmoe 99`. The SYCL run used the same
flags with `--no-op-offload 0`.

Earlier measurements on the same class of machine, from
`docs/development/inkling2-sycl.md`:

- SYCL cache path prefill: about 1.55-1.63 t/s,
- SYCL cache path decode: about 0.64 t/s,
- CPU-only prefill: about 30 t/s,
- CPU-only decode, warm page cache: about 7.5-8.7 t/s.

The GPU expert path is the limiting factor, not the transfer. Even with all
expert weights resident, the GPU path was 2.2x to 4.7x slower than the CPU on
this iGPU.

The numbers above are from the earlier expert-on-CPU configuration and are
historical. The unified whole-layer ring and its current prefill/decode
benchmarks are in the [README](../../README.md); see the hybrid section in
this file for the design details.

## Usage

For prefill on this host, the whole-layer ring is the fastest configuration.
For interactive chat, the CPU path is faster: the ring is prefill-only, the
non-hybrid streamed context decodes slowly, and hybrid CPU decode still pins
the ring. `--hybrid-decode-cpu` uses the GPU ring for prefill and the CPU for
decode with one shared KV/recurrent cache; see the hybrid section above and
the README for the current measurements.

The Vulkan CPU-expert configuration (experts on CPU, attention on GPU):

```sh
build/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 -ncmoe 99 -r 1
```

SYCL whole-layer ring test:

```sh
source /opt/intel/oneapi/setvars.sh

build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 -r 1
```

The whole-layer ring is the default. It holds `depth+1` slots, one layer each
(dense + experts), and prefetches `depth` layers ahead. `LLAMA_STREAM_CACHE_MIB`
caps the ring, `LLAMA_STREAM_CACHE_DEPTH` sets the depth (default 2), and
`LLAMA_PINNED_BUDGET_MIB` caps the total.

Whole-layer ring, prefill only:

```sh
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 128 -n 0 -ngl 99 -r 1
```

`--stream-weights` is a load-time mode and is enabled by default. The ring is
used for prefill ubatches (more than one token per unique sequence); decode
reads the host weights. `llama-bench` takes
`<0|1>`; `llama-cli` and `llama-server` use the bare flag. Use
`--no-stream-weights --no-hybrid-decode-cpu` in the common tools or
`--stream-weights 0 --hybrid-decode-cpu 0` in `llama-bench` to load the weights
normally.

For a chat prompt, the Inkling 2 template uses its own message tokens. The
GGUF template omits `add_generation_prompt`; the parser adds the assistant
`<|message_model|>` header, so `llama-cli --jinja` works. You can also use
`llama-completion --no-conversation` with the full template prompt:

```sh
build-sycl/bin/llama-completion --no-conversation \
  -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf -c 512 -ngl 99 \
  --stream-weights --hybrid-decode-cpu -t 10 -n 24 --temp 0 -fa off \
  --no-warmup \
  --prompt "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>What is the capital of France?<|end_message|><|message_model|><|content_text|>"
```

This runs the GPU ring and the CPU decode path; a short prompt still pays the
ring fill and can look hung for about a minute before printing (initial-pass
timing). For a fast interactive run without the ring, use the CPU path:
`-ngl 0 --no-stream-weights --no-hybrid-decode-cpu -t 10`.

Vulkan op offload test:

```sh
build/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 -ncmoe 99 -r 1
```

Op offload is disabled by default, which keeps the CPU experts and the faster
configuration on Vulkan. Use `--op-offload --no-hybrid-decode-cpu` (or
`-opo 1 --hybrid-decode-cpu 0` in `llama-bench`) only for the GPU expert path.

## Reproducibility

The CPU path is deterministic: two CPU-only runs with the same seed and
settings produced identical tokens. The SYCL path is not bit-reproducible: the
logits differ by small amounts between runs, consistent with floating-point
reductions running in a different order. At `temp > 0` the sampler's inverse-CDF
can then pick a different token even with the same seed. After that the context
differs and the continuations diverge.

Measured on this host: two GPU runs with the same seed diverged with the ring
on and with the ring off. Two CPU-only runs with the same seed matched exactly.
The ring is not the cause.

Consequences:

- greedy (`--temp 0`) is stable while the top token has a margin;
- `temp 1.0` is a sample, not a correctness check; the same seed is not enough
  on the GPU;
- use `--jinja` or `--temp 0` for answer tests, and the CPU path for strict
  token-level reproducibility.

## Remaining work

- Use the ring for GPU decode as well; it is prefill-only today (hybrid CPU
  decode intentionally skips it).
- Hybrid CPU decode still keeps the full ring pinned; test depth 1, a smaller
  ring cap, or releasing the ring during decode to recover CPU page cache.
- Enforce a full memory budget across the bank, KV cache, compute buffers,
  and the fill bounce buffers.
- The direct fill uses one synchronous `pread` stream per fill thread; the drive
  still has headroom, so a deeper queue (io_uring) may help. Fill work is now
  balanced by byte chunks across threads.
- Improve the GPU expert GEMM: the default down is fused for 1-128 rows (two
  or more tiny experts 1-16 share one grouped BN=16 launch with narrow column
  buckets); tiny gate_up is fused and grouped the same way, while wider gate_up
  uses oneDNN with the default K-slice for experts above 256 rows (F32/F16
  src1; `GGML_SYCL_GATEUP_KSLICE=0` disables it). Big down
  experts (>128 rows) and wider gate_up are the remaining library fallbacks.
  The post-head pass removes the MMID dst scatter copies for the SITU and MoE
  epilogue consumers (and the gate_up per-expert scale MUL when present), and
  caches the gate_up F32 activation as F16 once per split; `eede54100` adds
  the plain `SOFT_MAX -> MUL_MAT` F16 path, F16 relative-bias masks, RELBIAS
  `KV_TILE=16` mask skipping/vector stores, vec4 wide-row softmax sizing, the
  one-shot routed-row pre-gather, and the grouped tiny-expert launch.
  `38229340d` adds byte-balanced chunked fill, narrow tiny-expert column
  buckets, one 4D broadcast GQA matmul, shared RELBIAS table loads, masked
  softmax `-inf` exp skipping, and the K-slice width default of 256 rows.
  Remaining work is cache hints/fill pacing, dense tuning, attention/glue
  fusion, B-only prefetch and device-side MMID; K-split, 64-row/64x64/128x64
  tiles, float B pack, partial half2, direct dst writes, the 128x64/256 fused
  tile, grouped mid experts, packed-B padding skip, and the dense F16 weight
  cache trial were rejected or neutral (measurements in `inkling2-sycl-session.md`). Coalesced IQ dequant,
  the PD cache and the gate_up activation cache are done.
- Add a `test-backend-ops` case for non-contiguous q8_0 `MUL_MAT_ID` on Vulkan.

## Related documentation

- `docs/development/inkling2-stream-design.md`: historical design plan for
  host-weight streaming, the ticket and ring design, and the measurement plan.
- `docs/development/inkling2-sycl.md`: SYCL kernels, fusions, and earlier
  streaming experiments.
- `docs/development/inkling2-traffic.md`: pp1024 GPU traffic and arithmetic
  intensity.
- `docs/backend/SYCL.md`: SYCL build and environment variables.
