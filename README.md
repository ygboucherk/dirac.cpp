# llama.cpp

## SYCL streaming benchmarks

Full model (`Inkling-2-Mini-UD-IQ1_S.gguf`, 7.22 GiB, 26.07 B), one
whole-layer ring (dense + experts), depth 2 (3 slots, 1221.70 MiB
`SYCL0_shared`), measured on the pass recorded in `c88c42717` (FA on/q4_0
tables at build stamp `94de01247 (12834)`, FA off table at build stamp
`d41ffe56a (12833)`) with hybrid enabled (`--stream-weights 1
--hybrid-decode-cpu 1`; hybrid is default-on since `9f225d657`), the per-head
flash-attention and chunked FA patches, the 8-row llama-bench output cap, and
direct fill:

```sh
source /opt/intel/oneapi/setvars.sh
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p <N> -n 0 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -r 3 -fa off
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p <N> -n 0 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -r 3 -fa on
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 0 -n 32,128 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -r 3 -fa off
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 0 -n 32,128 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -r 3 -fa on
```

The default route is fused down for routed widths up to 128 rows (when an MMID
has two or more 1-16 row experts, they run together in one grouped SIMT
launch), fused gate_up for `N <= 16` on the IQ1_S/IQ2 expert types (also
grouped the same way), and the library/K-slice gate_up for wider experts; big
down experts above 128 rows use the library F16 route. The host gate_up MMID uses the K-slice slab path by
default when the width and type gates pass (`GGML_SYCL_GATEUP_KSLICE=0`
disables it; unset or `=1` enables it; `GGML_SYCL_GATEUP_KSLICE_MIN_N`
defaults to 256 rows); it supports F32 and F16 src1, so it
engages with the F16 activation cache. The `-fa off` table is unchanged from
the `d41ffe56a` refresh; the `-fa on` table was measured on the pass recorded
in `c88c42717` at build stamp `94de01247 (12834)` (`-r 3`, hybrid enabled)
after the chunked oneDNN FA pass. The q4_0 table was refreshed on the
`9253c21f9` pass (`-r 3`, hybrid enabled, binary build stamp `8289f78df
(12839)`). They include the K-slice
default (`4969c2a5a`), the
attention/glue pass (`794a8fdd8`), the post-head gate_up F16 activation cache
and compact MMID output folds (`722a43d4c`), the `eede54100` pass (plain
`SOFT_MAX -> MUL_MAT` F16 fusion for `-fa off`, F16 relative-bias masks,
RELBIAS `KV_TILE=16` with mask-tile skipping and vector stores, vec4 wide-row
softmax sizing, one routed-row pre-gather per MMID, fused tiny/mid expert
routes, and the grouped BN=16 tiny-expert launch), the SYCL relbias no-alloc
pass (`0d4dfd9f0`), FA bias fold (`4136ae894`), TILE bias prefetch/cache and
3-head GQA grouping fix (`fa1803724`), the q4_0 prefill pass (split-K start
at 1, widened non-folded TILE gates, oneDNN hash/LRU cache, vectorized q4_0
dequant, and native q4_0 TILE for the folded path), and the chunked oneDNN FA
pass (per-token sink fix in TILE/VEC, chunked `gemm_gqa` prefill with fused
folded relbias and online softmax, F16/q4_0/q8_0 chunk staging, and cached
mask chunk skipping). Rejected experiments
(64x64/128x64/64-row tiles, K-split partial-buffer tile, float B pack, partial
half2, direct row-map dst writes, batched oneDNN, 128x64/256 fused tile,
128x64 f32 down tile, fast SITU math, exact MIX buckets, fused max-N 256/1024,
direct down epilogue, grouped mid experts, packed-B padding skip, the easy
item-4 TILE edits (float FMA, half2 VKQ, masked-bias dot skip), and folded
`cols=12` TILE) are recorded in `docs/development/inkling2-sycl-session.md`.

Flash attention off (`-fa off`):

| test | t/s | non-reclaimable | total memory |
|---|---:|---:|---:|
| pp128 | 24.4 | 1333 MiB | 8726 MiB |
| pp256 | 36.9 | 1379 MiB | 8772 MiB |
| pp512 | 48.6 | 1532 MiB | 8925 MiB |
| pp1024 | 58.7 | 1918 MiB | 9311 MiB |
| pp2048 | 57.2 | 2250 MiB | 9643 MiB |
| pp2048 -ub 2048 | 62.3 | 2890 MiB | 10283 MiB |
| tg32 | 3.8 | 1304 MiB | 8697 MiB |
| tg128 | 5.0 | 1333 MiB | 8726 MiB |

Flash attention on (`-fa on`):

| test | t/s | non-reclaimable | total memory |
|---|---:|---:|---:|
| pp128 | 23.9 | 1329 MiB | 8723 MiB |
| pp256 | 35.4 | 1375 MiB | 8769 MiB |
| pp512 | 46.0 | 1518 MiB | 8911 MiB |
| pp1024 | 55.8 | 1796 MiB | 9189 MiB |
| pp2048 | 56.9 | 2010 MiB | 9403 MiB |
| pp2048 -ub 2048 | 64.6 | 2410 MiB | 9803 MiB |
| tg32 | 4.2 | 1303 MiB | 8696 MiB |
| tg128 | 5.0 | 1329 MiB | 8723 MiB |

Compared with the earlier `eede54100` table (non-hybrid), the refreshed
hybrid prefill rows remain in the same range: `-fa off` pp512/1024 are
48.6/58.7 t/s (pp2048/`-ub 2048` 57.2/62.3), and `-fa on` pp512/1024 are
46.0/55.8 t/s (pp2048/`-ub 2048` 56.9/64.6). The remaining spread is
consistent with the session thermal/power state, not a footprint change: the
iGPU starts near 1.2 GHz / 12-13 W and settles around 1.0 GHz / 8 W once the
package reaches PL1. A
first run is a boost sample, a `-r 3` run mixes boost and sustained, and the
longer pp2048 rows are the most sustained.

Flash attention on with q4_0 KV (`-fa on -ctk q4_0 -ctv q4_0`, refreshed in
full on `9253c21f9` with the same hybrid setup and `-r 3`):

| test | t/s | non-reclaimable | total memory |
|---|---:|---:|---:|
| pp128 | 24.5 | 1300 MiB | 8693 MiB |
| pp256 | 36.7 | 1345 MiB | 8738 MiB |
| pp512 | 47.5 | 1462 MiB | 8855 MiB |
| pp1024 | 58.3 | 1664 MiB | 9057 MiB |
| pp2048 | 57.0 | 1740 MiB | 9133 MiB |
| pp2048 -ub 2048 | 63.5 | 2143 MiB | 9537 MiB |
| tg32 | 3.5 | 1273 MiB | 8666 MiB |
| tg128 | 4.9 | 1300 MiB | 8693 MiB |

Quantized V requires `-fa on`; the table adds `-ctk q4_0 -ctv q4_0` to the
hybrid commands above.

The `-fa on` table was measured on the pass recorded in `c88c42717` at build
stamp `94de01247 (12834)` after the chunked oneDNN FA pass; the q4_0 table was
refreshed in full on `9253c21f9` (`-r 3`, memory unchanged). The previous
refresh at `d41ffe56a (12833)` covered the q4_0 prefill
pass, and `fa1803724` covered the SYCL relbias no-alloc and folded-bias
passes. The no-alloc pass removes the skipped F32 relbias
gather/transpose/add intermediates from `SYCL0 compute`; the FA fold also
removes the final per-head F16 mask. Hybrid q4_0 `-fa on` `SYCL0 compute` went
from 408.34 to 267.16 MiB at pp1024 (the fold is absorbed by another peak
there) and from 601.34 to 333.16 to 277.16 MiB at pp2048; the chunked chunk
scratch overlaps that peak and reports `270.16`/`280.16` MiB at pp1024/pp2048.
The TILE bias prefetch/cache and 3-head GQA grouping fix keep that memory while
the chunked prefill path is selected for single-stream prefill with per-token
sinks, folded relbias, or per-head masks when its shape/type gate matches
(Inkling 2: `Q >= 32`, `D = 128`, `rep = 3`, F16/q4_0/q8_0 KV, no
softcap/ALiBi): `GGML_SYCL_FA_ONEDNN_CHUNKED=0` falls back to TILE,
`GGML_SYCL_FA_CHUNK_KV` defaults to `512`, and `GGML_SYCL_FA_CHUNK_Q` defaults
to `256`. See `docs/development/inkling2-sycl-chunked-fa-design.md` and
`docs/development/inkling2-sycl-handoff.md` for details.

At `n_ctx=65536` with hybrid q4_0 KV (`-fa on`) and `-ub 1024` (build `fa1803724 (12830)`),
`llama-bench` reports `SYCL0_shared context = 1895.11 MiB` (`1221.70` ring +
`673.41` q4_0 KV/recurrent state), `SYCL0 compute = 841.16 MiB`, `SYCL_Host
compute = 414.04 MiB`, non-reclaimable `3150.31 MiB`, and `10543.49 MiB` total
including the `7393.18 MiB` mapped model. The run was stopped after the memory
report before a timing row; see `docs/development/inkling2-streaming.md` for
the breakdown and remaining reductions.

The q4_0 TILE pass reads q4_0 K/V directly for the folded Inkling 2 path, so
the F16 K/V staging is gone there. A stopped-before-timing run of the same
65K setup reports `SYCL0 compute = 660.16 MiB`, non-reclaimable `2969.31 MiB`,
and `10362.49 MiB` total, and the chunked oneDNN FA pass in `c88c42717` keeps
those numbers unchanged. Paired r1 hybrid q4_0 `-fa on` runs at pp1024/pp2048/pp4096 were
`49.06` vs `48.05`, `42.20` vs `40.73`, and `37.83` vs `36.69` t/s with
native q4_0 TILE on. Paired `-r 3` pp1024 runs after the split-K start-at-1
fix and DNNL cache change were `48.74`/`48.50` vs `46.32`/`46.25` t/s. The
new chunked path reports `57.66` t/s at pp1024 (`-r 3`) and `54.36` t/s at
pp4096 (`-r 1`). See `docs/development/inkling2-sycl-handoff.md` for the
pass details.

The `38229340d` pass adds byte-balanced chunked ring fill, narrow tiny-expert
tile buckets, gate_up K-slice default `> 256` rows, one 4D GQA matmul, shared
RELBIAS table loads, and masked softmax-exp skipping. The earlier per-change
history is recorded in `docs/development/inkling2-sycl-session.md`.

`-fa auto` is the default and now enables FA for this model. The model folds
its relative-position bias into a per-head F16 mask, which the SYCL TILE and
VEC kernels support; eligible single-stream prefill uses the chunked oneDNN
GEMM FA path with folded relbias, per-token sinks, and bounded KV chunks,
while short queries and decode stay on TILE/VEC. FA drops the materialized
score matrix, so
it saves memory. Chunked prefill is now within about 1-5% of `-fa off` at
pp512-pp2048 and is faster at pp2048 `-ub 2048` for F16 (`64.6` vs `62.3` t/s)
and q4_0 (`63.3` vs `62.3`). Use `-fa on` when memory is tight; `-fa off`
remains slightly faster for pp512/pp1024 F16 prefill. The percentages compare
on/off within this session.

Measured on a Debian 13 laptop with an Intel Core i5-1235U (Iris Xe, 80 EU) and
8 GB of DDR4, with `platform_profile=performance` (`powerprofilesctl get` =
performance). Earlier sessions used a different output reserve; see the
Output reserve section in `docs/development/inkling2-streaming.md` for what
the cap changes.

The `pp2048 -ub 2048` row processes the prompt as one ubatch instead of two; it
fits only with the output cap. On this build it is faster than the default
with both FA off (62.3 vs 57.2 t/s), FA on F16 (64.6 vs 56.9 t/s), and FA on
q4_0 (63.3 vs 56.2 t/s); the larger compute buffer makes it the most
memory-sensitive row.

The ring is 1221.70 MiB in every run; the total grows with the compute
buffers. Non-reclaimable is the ring plus the pinned host and device compute and
context buffers, excluding the mmap model (`CPU_Mapped`). The host has 7.5 GiB
of RAM, so the model stays mmap-backed and the runs remain sensitive to memory
pressure. Repeat runs spread by up to about +/-1.0 t/s for prefill in this
refreshed set; hybrid CPU decode is more variable (tg32 reached +/-1.3 t/s).
Across sessions the same pp512 FA off test has ranged 31.4-49.1 t/s, so
compare configurations back to back. The first rep of a run is a boost sample;
airflow/fan and the package power limit set the sustained clock, so prefer
`-r 3` and compare at the same thermal state.

The fill now reads the model file with `O_DIRECT` instead of copying from the
mmap, which keeps the ring out of the page cache and avoids the reclaim and
swap writes that made these runs swap-bound. At build `63356604f`, alternating
runs with the same output cap, `-r 3`: pp512 32.3 (direct) vs 22.1 (mmap),
pp1024 37.7 vs 29.1.
`LLAMA_STREAM_O_DIRECT=0` restores the mmap fill. See
`docs/development/inkling2-streaming.md` for the details.

This is the recommended setup for this host: `--stream-weights`,
`--hybrid-decode-cpu`, and disabled op offload are enabled by default.
`--hybrid-decode-cpu` splits the phases: prefill uses the GPU ring, and token
decode runs on the CPU with the same KV and recurrent caches in
`SYCL0_shared`. The tables above are measured with hybrid enabled; disable it
with `--no-hybrid-decode-cpu` in the common tools or `--hybrid-decode-cpu 0` in
`llama-bench`. Those defaults satisfy the requirement for streamed host
weights (`--stream-weights`) and disabled op offload (`--no-op-offload`);
conflicting `--no-stream-weights` or `--op-offload` flags are rejected while
hybrid is enabled (also by `llama-bench`, e.g. `--stream-weights 0` or
`-opo 1`). The initial hybrid pass at `569bcbee4` measured pp512 `46.23` t/s
(`-r 1 -fa off`), tg128 `3.68` t/s (`-r 1 -fa off`), and
one-chunk PPL `3.4515 +/- 0.61841`; the completion check answered
`The capital of France is Paris.`. The `3ab9625fa` fix keeps shared ring slots
in raw layout, so short prefills and the server probe no longer corrupt them.
Optional dense decode buffering is off by default: pass `--dense-buffering 1`
(common tools and `llama-bench`; `--no-dense-buffering` disables it in common
tools). It requires hybrid decode CPU and keeps the dense layer weights and
output head (~932 MiB) in an explicit host buffer during decode, freeing it
when switching back to prefill; the token embedding and experts stay in the
mmap and the prefill ring is unchanged. See `docs/development/inkling2-streaming.md`.
For `llama-bench`, pass `--stream-weights 0 --hybrid-decode-cpu 0` to load the
weights normally and `-opo 1 --hybrid-decode-cpu 0` to enable op offload. The
SYCL logits are not bit-reproducible; `--temp 0` is stable only while the top
token has a margin, so use the CPU path for strict reproducibility.

### SIMT fused expert GEMM

The MoE down projection is the default SIMT fused route for 1-128 routed rows.
It decodes the Q2_0/NVFP4 weight inside the 128x32 tile with an f32
accumulator and a Q8_0 B pack, so the down's F16 weight temp and dequant kernel
are gone for those experts; it was neutral in time when first enabled. The
earlier uniform-width estimate credited this route with all 65 GB of down F16
temp, which does not hold under routing skew: big down experts above 128 rows
still use the library F16 route. Tiny gate/up experts (IQ1_S, IQ2_XXS, IQ2_XS,
IQ2_S with `N <= 16`) are also fused by default with f32 accumulation, and two
or more tiny gate/up experts of an MMID run together in one grouped BN=16
SIMT launch; inside it each expert uses a 2/4/8/16-column bucket for its width.
Wider gate/up experts stay on the library/K-slice route unless
`GGML_SYCL_FG_SIMT=1`, which uses the half2 accumulator.
`GGML_SYCL_FG_HALF_DECODE=1` selects the half2 A-decode arithmetic; it is off
by default because it moves the PPL to 5.9432 against 5.8986 for f32.

The glue kernels (relbias, mix, ctrl_tail, short conv), the expert pack, the
MMID row copies, the softmax, the elementwise add/mul, the L2 clip, the
concat and the unary-mul gate are vectorized. `794a8fdd8` adds tiled
RELBIAS/CONV, fused conv state with a halo in-place alias path, MIX state
buckets and warp reductions, SITU 2D indexing, a shared-memory compact MoE
epilogue cache, and oneDNN exec caching. `eede54100` adds fused
`SOFT_MAX -> MUL_MAT` F16 for `-fa off`, F16 relative-bias masks, RELBIAS
`KV_TILE=16` with mask-tile skipping and vector stores, vec4 wide-row softmax
sizing, one routed-row pre-gather per MMID, fused tiny/mid expert routes, and
the grouped tiny-expert launch. `38229340d` adds the byte-balanced chunked
fill, narrow tiny-expert tile buckets, one 4D GQA matmul, shared RELBIAS table
loads, masked softmax `-inf` exp skip, and the K-slice width default of 256
rows. In one earlier session/build the opt-in
gate_up `FG_SIMT` route was ahead of the library at pp512 (34.7 vs 34.2) and
the grouped pp256 was 28.3; the head table above is the default route (fused
down, grouped fused tiny gate_up, library/K-slice wide gate_up).
The softmax float4 passes `test-backend-ops -o SOFT_MAX` (214/214) with the
per-token sink fix; the CPU one-element sink branch was fixed so the backend
test passes too. Wide rows now use shared-memory softmax values and the
`ADD + SOFT_MAX` result is written as F16 for the batched KQV matmul; for
`-fa off` the plain `SOFT_MAX -> MUL_MAT` path also writes F16 directly. The
attention-bias fold and `MUL + L2_CLIP` are also in.

Historical measurement at `ba8a6f5b3` plus the opt-in gate_up SIMT changes, `-r 3 -fa off,on`,
same host and ring as the head table above:

Flash attention off (`-fa off`):

| test | t/s | non-reclaimable | total memory |
|---|---:|---:|---:|
| pp128 | 16.09 | 1333 MiB | 8726 MiB |
| pp256 | 24.97 | 1382 MiB | 8775 MiB |
| pp512 | 33.30 | 1568 MiB | 8961 MiB |
| pp1024 | 35.66 | 2062 MiB | 9455 MiB |
| pp2048 | 31.03 | 2598 MiB | 9991 MiB |
| pp2048 -ub 2048 | 29.01 | 3586 MiB | 10979 MiB |

Flash attention on (`-fa on`):

| test | t/s | non-reclaimable | total memory |
|---|---:|---:|---:|
| pp128 | 16.20 | 1328 MiB | 8721 MiB |
| pp256 | 23.93 | 1374 MiB | 8767 MiB |
| pp512 | 30.13 | 1534 MiB | 8927 MiB |
| pp1024 | 32.02 | 1925 MiB | 9318 MiB |
| pp2048 | 27.01 | 2331 MiB | 9724 MiB |
| pp2048 -ub 2048 | 27.08 | 3052 MiB | 10445 MiB |

The grouped `MMID_SIMT=1` route is used only while the average expert width is
at most 16; above that the per-expert per-matmul route is used. The grouped
numbers are in the session doc, not in the table above.

In earlier sessions the opt-in gate_up route was neutral against the library,
not a speed win; one same-session `-r 1` A/B was a wash (pp256 25.81 vs 26.31,
pp512 33.80 vs 34.07, pp1024 37.06 vs 37.05). With the post-head gate_up F16
activation cache (`722a43d4c`) the whole-width route measured slower (42.41 vs
43.14 t/s), so wider gate_up stays opt-in and off by default; tiny gate_up
(`N <= 16`) is now fused by default. The `-r 3` rows here are from an older
session and lower than the current head table at pp1024 and pp2048 (35.66/
31.03 against 59.8/58.2); the session is slower, and an earlier full-table
session measured the default path at 36.32/30.85, also below the head table.
The down projection is the default fused route for 1-128 rows now: the head
table above includes it, it avoids the F16 weight temp for those experts (the
old uniform-width 65 GB figure does not hold because big experts above 128 rows
still use the library F16 route), and it was neutral in time when enabled. The
grouped variant and the per-type details are in
`docs/development/inkling2-sycl.md`.

## Build (SYCL)

This is the build used for the SYCL runs in this repo on the Iris Xe iGPU:
Intel oneAPI `icpx`/`icx`, FP16 SYCL path, oneDNN, Release, with the default
SYCL graph, XMX code paths, and host-memory fallback enabled. Measured with
oneAPI 2026.2 and oneDNN 2026.1.

```sh
# once per shell: puts icx/icpx, oneDNN and the oneAPI runtime on PATH and LD_LIBRARY_PATH
source /opt/intel/oneapi/setvars.sh

cmake -B build-sycl \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=icx \
    -DCMAKE_CXX_COMPILER=icpx \
    -DGGML_NATIVE=ON \
    -DGGML_SYCL=ON \
    -DGGML_SYCL_F16=ON \
    -DGGML_SYCL_DNN=ON \
    -DGGML_SYCL_GRAPH=ON \
    -DGGML_SYCL_HOST_MEM_FALLBACK=ON \
    -DGGML_SYCL_SUPPORT_XMX=ON
cmake --build build-sycl --target llama-cli llama-bench llama-completion llama-server -j 2
```

`-DGGML_SYCL_F16=ON` is the measured path; the default is FP32. oneDNN is
required for the measured path and is enabled by default (`GGML_SYCL_DNN=ON`):
when `setvars.sh` is sourced, CMake auto-detects the oneAPI-bundled GPU oneDNN
build, or pass `-DDNNL_DIR=<dnnl-prefix>/lib/cmake/dnnl`; CMake fails if oneDNN
is missing or CPU-only. On this 7.5 GiB host use `-j 2` for the build to keep
memory pressure down (use `-j4` only when the machine is otherwise quiet).
`GGML_SYCL_GRAPH=ON` only compiles graph support in; the measured runs use the
runtime default `GGML_SYCL_ENABLE_GRAPH=0`. The benchmark log reports
`GGML_SYCL_DNNL: yes`, `GGML_SYCL_F16: yes`, `GGML_SYCL_SUPPORT_XMX: yes`, and
`GGML_SYCL_SUPPORT_LEVEL_ZERO_API: no` on this host (the Level Zero loader or
development headers were not found at configure time, so the runtime uses the
SYCL API).

Run a prompt:

```sh
build-sycl/bin/llama-cli -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf -p "What is the capital of France?" --jinja --stream-weights -t 10 -ngl 99 -c 1024 -st
```

For Inkling 2, the GGUF template omits `add_generation_prompt`; the chat parser
adds the assistant `<|message_model|>` header for the Inkling chat path
(`llama-cli --jinja` and `llama-server`). `llama-completion --no-conversation`
also works with the full template prompt:
```sh
build-sycl/bin/llama-completion --no-conversation \
  -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf -c 512 -ngl 99 \
  --stream-weights --hybrid-decode-cpu -t 10 -n 24 --temp 0 -fa off --no-warmup \
  --prompt "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>What is the capital of France?<|end_message|><|message_model|><|content_text|>"
```
`llama-completion` prints the prompt first; the answer appears only after the
prompt-eval phase. In the initial hybrid pass on this host, a 24-token prompt
took about `64.5 s` to prefill and about `14 s` to generate 23 tokens, so it can
look hung. During CPU decode the CPU is saturated and disk use is low; during
GPU ring prefill the disk is busy. Use an explicit `-n`; without it generation
is unbounded.

Run the SYCL hybrid benchmark (matches the tables above; hybrid is the
default):

```sh
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 --stream-weights 1 -r 3 -fa off
```

Quick hybrid checks (`-fa off`; separate prefill and decode invocations):

```sh
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 --stream-weights 1 -r 1 -fa off
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 0 -n 128 -ngl 99 --stream-weights 1 -r 1 -fa off
```

## Build (CPU, icx/icpx)

This is the build used for the CPU runs in this repo: Intel oneAPI `icpx`, native ISA, OpenMP on.

```sh
# once per shell: puts icx/icpx and the oneAPI runtime libs on PATH and LD_LIBRARY_PATH
source /opt/intel/oneapi/setvars.sh

cmake -B build-cpu-icx \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=icx \
    -DCMAKE_CXX_COMPILER=icpx \
    -DGGML_NATIVE=ON \
    -DGGML_OPENMP=ON
cmake --build build-cpu-icx --target llama-cli llama-bench -j "$(nproc)"
```

`-DGGML_NATIVE=ON` targets the host CPU. On Alder Lake this enables AVX2, FMA, BMI2 and AVX-VNNI, and no AVX-512, so P-cores and E-cores run the same code.

If you build outside the oneAPI shell, the link and run steps need the compiler runtime directory, otherwise you get `libsvml.so: cannot open shared object file`:

```sh
export LIBRARY_PATH=/opt/intel/oneapi/compiler/<version>/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/<version>/lib:$LD_LIBRARY_PATH
```

Run a prompt:

```sh
./build-cpu-icx/bin/llama-cli -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf -p "What is the capital of France?" --jinja --no-stream-weights --no-hybrid-decode-cpu -n 48 -t 10 -ngl 0 -c 1024 -st
```

Run the CPU prefill benchmark:

```sh
./build-cpu-icx/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf -p 512 -n 0 -t 10 -r 1 -ngl 0 --stream-weights 0 --hybrid-decode-cpu 0
```

Notes:

- `--jinja` is required for chat prompts: the model's template uses its own message tokens, which the built-in template parser does not support.
- For Inkling 2, the chat parser adds the `<|message_model|>` assistant header when the GGUF template omits `add_generation_prompt`; `llama-cli --jinja` works with it.
- The default thread count is the number of physical cores, not the logical CPU count: 10 on this 2 P + 8 E CPU, not 12. An SMT sibling adds little to these quantized GEMM kernels (both threads share the same vector units) and slows its sibling down. Measured pp512 with the IQ1_S model: `-t 10` about 27 t/s, `-t 12` about 22 t/s. Pass `-t 12` to override.
- The default ubatch size is 1024. A larger ubatch gives each MoE expert more activation rows, which amortizes the weight unpack over more tokens: pp1024 measured about 27 t/s at `-ub 1024` vs about 22 t/s at `-ub 512`. Pass `-ub 512` to override.
- `-DGGML_OPENMP=OFF` switches from the OpenMP runtime to the internal threadpool (`--poll` applies only there). Explicit CPU-mask affinity is applied per thread by both builds; the automatic one-thread-per-physical-core placement for an unset mask is OpenMP-only.
- The IQ1_S model is 7.22 GiB. On a 7.5 GiB machine, mmap page reclaim dominates the run-to-run spread, so use `-r 3` or more when comparing configurations.

> [!NOTE]
> **This fork: faster Inkling 2 on CUDA.** Branch `inkling2-speed` is upstream master plus four commits that make
> Inkling 2 Mini run faster on NVIDIA GPUs: the depth states are normalized once per block, and the model's small glue
> op chains run as fused CUDA kernels (`ggml/src/ggml-cuda/inkling2.cu`). Build it the usual way (`-DGGML_CUDA=ON`);
> nothing needs to be enabled at runtime, and other models are unaffected.
>
> ![Inkling 2 Mini, upstream vs fork, RTX 5060 Ti](media/inkling2-speed-5060ti.png)
>
> RTX 5060 Ti 16 GB, Inkling-2-Mini-UD-IQ1_S, `llama-bench -fa on -ngl 99`, f16 KV, tokens/s:
>
> | context depth | prefill (pp512) upstream | prefill fork | decode (tg128) upstream | decode fork |
> |---:|---:|---:|---:|---:|
> | 0 | 1097 | 2193 (2.0x) | 64.5 | 88.8 (+38%) |
> | 4K | 725 | 1903 (2.6x) | 60.6 | 84.2 (+39%) |
> | 8K | 626 | 1783 (2.8x) | 59.5 | 81.8 (+38%) |
> | 16K | 494 | 1595 (3.2x) | 56.0 | 77.4 (+38%) |
> | 32K | 349 | 1320 (3.8x) | 50.6 | 69.5 (+37%) |
> | 48K | 270 | 1108 (4.1x) | 46.4 | 63.6 (+37%) |
> | 64K (`-ub 256`) | 222 | 902 (4.1x) | 42.9 | 58.8 (+37%) |
>
> ![Inkling 2 Mini, upstream vs fork, Tesla V100](media/inkling2-speed-v100.png)
>
> Tesla V100 32 GB, Inkling-2-Mini-UD-Q4_K_XL, `llama-bench -fa on -ngl 99`, f16 KV, tokens/s:
>
> | context depth | prefill (pp512) upstream | prefill fork | decode (tg128) upstream | decode fork |
> |---:|---:|---:|---:|---:|
> | 0 | 725 | 1185 (1.6x) | 32.0 | 50.7 (+59%) |
> | 4K | 500 | 1093 (2.2x) | 31.2 | 49.6 (+59%) |
> | 8K | 436 | 1044 (2.4x) | 30.8 | 49.0 (+59%) |
> | 16K | 349 | 943 (2.7x) | 30.0 | 47.9 (+60%) |
> | 32K | 250 | 825 (3.3x) | 28.5 | 45.7 (+60%) |
> | 48K | 194 | 725 (3.7x) | 27.2 | 43.8 (+61%) |
> | 64K | 158 | 651 (4.1x) | 25.6 | 41.4 (+62%) |
> | 96K | 116 | 533 (4.6x) | 23.1 | 38.5 (+67%) |
> | 128K (`-ub 256`) | 94 | 467 (4.9x) | 21.1 | 35.4 (+68%) |
>
> At the largest depth on each card, the default `-ub 512` runs out of memory for both builds, so that row uses `-ub 256`.
>
> Output quality matches upstream. On the RTX 5060 Ti most fused kernels reproduce the unfused results bit for bit; on
> the V100 they differ in the last bits. Perplexity KLD against upstream, next to the KLD between two upstream runs at
> different batch sizes: 5060 Ti decode 0.0018 vs 0.0027, prefill 0.0022 vs 0.0031; V100 decode 0.0025 vs 0.0022 (within
> the measurement error), prefill 0.0016 vs 0.0017. `test-backend-ops -o INKLING2_*` covers each fused chain.
>
> **AMD (user report from [@m_check1B](https://x.com/m_check1B/status/2124237027847938484), not run by us).** The fused
> kernels also build for AMD GPUs: the HIP backend
> (`-DGGML_HIP=ON`) compiles the same CUDA sources, so no changes were needed. Radeon AI PRO R9700, Inkling-2-Mini
> Q8_0, upstream and fork run back to back with identical settings, tokens/s:
>
> | context depth | prefill upstream | prefill fork | decode upstream | decode fork |
> |---:|---:|---:|---:|---:|
> | 0 | 1567 | 2378 (+52%) | 32.2 | 48.9 (+52%) |
> | 8K | 685 | 1769 (2.6x) | - | - |
> | 32K | 344 | 1190 (3.5x) | 30.2 | 47.4 (+57%) |
>
> They report that all 20,882 `test-backend-ops` cases pass, including the `INKLING2_*` ones, and that spot-check
> prompts came back correct.

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
