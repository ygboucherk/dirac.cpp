# Inkling 2 SYCL handoff and checkpoint (2026-12-19)

This is the checkpoint handoff for the optimization passes after `b3ed093d9`
through `38229340d`: `eede54100` and its follow-up benchmark/docs refresh
`43cb3300c`, docs audits `3482f8f54` and `ad01329df`, docs update `6c69fc8ab`,
and the S/M follow-up pass `38229340d`. It also records the hybrid
GPU-prefill / CPU-decode pass committed as `569bcbee4`, its docs audit
`6f370dccc`, the SYCL short-prefill / Inkling header fix `3ab9625fa`, the
phase/cache/stream cleanups `f471b5924` and `182b8b6ec`, the README hybrid
benchmark refresh `070a90b73`, the docs reconciliation `cca40d516`, the
OpenMP main-thread affinity fix `718c96ecf`, the affinity docs audits
`26c335580` and `3f6b0b0fd`, the hybrid default-on change `9f225d657`, the
reverts `457e6144a` and `a101581db`, the CPU Inkling2 fusion overlap fix
`6caa0b1c9`, the SYCL relbias no-alloc pass `0d4dfd9f0`, the SYCL relbias FA
fold `4136ae894`, the TILE bias throughput fix `fa1803724`, the README
benchmark refresh `eb38046ad`, and the later `94de01247`/`c88c42717` passes
(native q4_0 TILE and chunked oneDNN FA) on `faster-q4-prefill`. The kept and
reverted changes, current cleanup details, FA/quantized-KV validation,
affinity-fix validation, default-on validation, measurements, logs,
snapshots, build commands, and next steps are below. The session history is in
`docs/development/inkling2-sycl-session.md`; the kernel notes are in
`docs/development/inkling2-sycl.md`; the streaming notes are in
`docs/development/inkling2-streaming.md`; README carries the refreshed hybrid
`-r 3` tables (FA off/on and q4_0 KV, including `tg32`/`tg128`) measured in
`c88c42717` (FA on/q4_0) and `d41ffe56a` (FA off), while the kernel notes and
session history retain the earlier measurements; the tool
READMEs list the current CLI/bench options. Nothing has been pushed.

## Restart checklist

1. `cd /home/yanis/git-repos/llama.cpp`
2. Read this file, especially `Hybrid GPU prefill / CPU decode pass`,
   `Follow-up fixes`, `Phase, cache, and stream cleanup`,
   `Flash attention and quantized KV validation`,
   `Hybrid benchmark refresh`, `CPU affinity fix`,
   `Hybrid decode CPU default`, `CPU Inkling2 fusion overlap fix`,
   `SYCL relbias fusion allocation, FA bias folding, and throughput fix (0d4dfd9f0, 4136ae894, fa1803724)`,
   `README benchmark refresh (fa1803724, eb38046ad)`,
   `64K context memory footprint (q4_0)`,
   `q4_0 prefill pass`,
   `Chunked oneDNN FA pass`,
   `Hybrid quantized KV perplexity`, and `Next steps after restart`. Also
   read `docs/development/inkling2-sycl-session.md` sections
   `Working-tree optimization pass (2026-12-15, committed as eede54100)`,
   `Tiny-expert grouped launch (2026-12-15, committed as eede54100)`,
   `S/M follow-up pass (committed as 38229340d)`,
   `Hybrid GPU prefill / CPU decode pass (committed as 569bcbee4)`,
   `CPU affinity fix (2026-12-16, committed as 718c96ecf)`,
   `Hybrid decode CPU default (2026-12-16, committed as 9f225d657)`,
   `CPU Inkling2 fusion overlap fix (2026-12-16, committed as 6caa0b1c9)`,
   `SYCL relbias fusion allocation, FA bias folding, and throughput fix (0d4dfd9f0, 4136ae894, fa1803724)`,
   and `Hybrid quantized KV perplexity (2026-12-16)`.
3. Check `git status --short` and `git diff --check`. Latest code commit is
   `c88c42717` (`sycl : add chunked oneDNN flash attention`); the prior code
   commit is `94de01247` (`sycl : add native q4_0 TILE and prefill cleanups`),
   then `fa1803724` (`sycl : optimize Inkling2 folded relbias in flash
   attention`), `4136ae894` (`sycl : fold Inkling2 relbias into flash
   attention`), `0d4dfd9f0` (`sycl : skip alloc for fused Inkling2 relbias
   intermediates`) and `6caa0b1c9` (`ggml-cpu : reject overlapping Inkling2
   fusions`). The README benchmark refresh is recorded in `c88c42717` (FA
   on/q4_0; FA off unchanged from the `d41ffe56a` refresh). Check
   `git log -1` for the current HEAD. Earlier code
   commits include `457e6144a`/`a101581db` reverts, `9f225d657` hybrid decode
   CPU default-on, `718c96ecf` (`ggml-cpu : restore main thread affinity
   after OpenMP compute`) and `182b8b6ec` (phase backend policy and stream
   ring split), with cleanup `f471b5924`, README refresh `070a90b73`, docs
   reconciliation `cca40d516`, and docs audits `26c335580` and `3f6b0b0fd`.
   At `c88c42717` the code tree was clean; check `git status` for later
   uncommitted docs edits. Earlier commits include `3ab9625fa` (SYCL
   short-prefill / Inkling header fix),
   `6f370dccc`
   (hybrid docs audit),
   `569bcbee4` (hybrid pass), `eede54100`
   (code and checkpoint docs), `43cb3300c` (README and active docs refresh),
   `3482f8f54` and `ad01329df` (docs audits; the latter adds the measured
   Build (SYCL) README section), `6c69fc8ab` (SYCL prompt example),
   `38229340d` (S/M follow-up), and `f58161f53` (docs audit for
   `38229340d`). The original pass base was `b3ed093d9`.
4. Source the oneAPI environment before running or rebuilding:
   `source /opt/intel/oneapi/setvars.sh`.
5. Rebuild if needed with
   `cmake --build build-sycl --target llama-cli llama-bench llama-completion llama-server`
   (keep one model process at a time).
6. The `build-sycl` validated at `9f225d657` (build stamp
   `9f225d657 (12814)`) had:
   - `libggml-sycl.so.1.0.0`:
     `bd7341fd4cad3cc2e67b58dab4429b7cba5e30f538db8b7df567b7940a2debf6`
   - `libggml-cpu.so`:
     `0dc2369071e6643cb1b14d2557700e353f92f2a00265d14253f157cfddb3004f`
   - `llama-bench`:
     `dda9c676a39a3aed9d2725b24aae01ebde6eecce718f4ab23531d92047b19a8c`
     (`libllama-bench-impl.so`:
     `9df0fb40b2a0a5801a6a8f7c5607edbd4e858469b3c04c12224cc02539280aa2`)
   - `libllama.so.1.0.0`:
     `324510b1ca2bc5b6d34a6fa8dffc7791e2e94448670c5c8a67c3a17bd3bb8ad4`
   - `llama-completion`:
     `4b2f9bc3f2f6d83ded348b7237bd10e5f59ee66ef95c3c4468346d2b50118d7b`
     (`libllama-completion-impl.so`:
     `ab9671ad85698af05c92d4976b53eb43a31d9fc36865b5150e10830510ac47ca`)
   The fix build (linked before `6caa0b1c9` was committed and reporting
   `457e6144a`) changed `libggml-cpu.so` to
   `9c654278a044ec7515ddfd0e4ae02888832b43bcb0c7fdce0abd3c0383a8c4c3` and
   rebuilt `llama-debug` (`10b88a9620e7e5024aa253df3a004d3e215ee3475ff688fb9f262c90ea7dea17`)
   and `llama-cli`
   (`4f4a203abfd12fac7de268b6e8041741345833c2cf639f1dc29b570133956111`);
   `libggml-sycl.so.1.0.0` and `libllama.so.1.0.0` are unchanged, and
   `llama-bench`/`llama-completion` were not relinked. A later
   `llama-perplexity` rebuild changed `llama-perplexity` to
   `72a2ba973fd57f763bb9022318e60666c8c5da0a382006be8375690770f11a19`;
   a subsequent `llama-bench` rebuild for the quantized-KV table relinked the
   shared libraries at `03f428f6d (12825)`, and `llama-cli --version`,
   `llama-perplexity --version`, and `llama-bench` now report that build.
   The relbias no-alloc rebuild (`ac9772de2 (12826)`) changed
   `libggml-sycl.so.1.0.0` to
   `58068b82c5ca0c0885d850e4b567e94507186823e0b207b4ccd98e71e99219cf`.
   The relbias FA-fold build (linked before `4136ae894`, reporting
   `0d4dfd9f0 (12827)`) changed `libggml-sycl.so.1.0.0` to
   `cba402652731576e7339660e4b66214640985f507d70fbf31307e7f0bd8ae4d2`.
   The build after `fa1803724` and the README refresh reported `fa1803724
   (12830)`; `libggml-sycl.so.1.0.0` was
   `8bc0408c8529613c50cd95d17ec5cd65678a9452772e3fb84d1e936d6fe21700`.
   The current build after `94de01247` and the chunked oneDNN FA pass reports
   `94de01247 (12834)` for `llama-bench`, `llama-cli`, and
   `llama-perplexity`; `libggml-sycl.so.1.0.0` is
   `773051dbf62cc55b0864adb1cd287bd867e5e094efa150caa95cfae25e39f694`,
   `libggml-cpu.so.1.0.0` is
   `90f5dbd2ff2eb3f02bf69e7fd74b2ad1e1fd969cba8b2f46bc214cc2f5ea53f8`,
   and `libllama.so.1.0.0` remains
   `324510b1ca2bc5b6d34a6fa8dffc7791e2e94448670c5c8a67c3a17bd3bb8ad4`.
   The `llama-bench`, `llama-cli`, and `llama-perplexity` executable hashes
   are unchanged from the entries above; they link the shared libraries.
   The pre-hybrid `38229340d` hashes were `libggml-sycl.so.1.0.0`
   `f5d5c41473e8a4985869acc05639cd6df9833c74ea035c432bad790c32937909` and
   `libllama.so.1.0.0`
   `2dda748c9bedd129d5fa95b012cb1b149a0f6843e5c6784a29bc117a9a258b6d`.
   `~/.cache/llama-bins/tinygroup` is the older `eede54100`-era snapshot
   (`libggml-sycl.so.1.0.0`
   `c7766ef6781e3a8c79e3bcdbf56c807555899a61ed6ed8e3d8c8d144cf05a7f6`,
   `llama-bench`
   `dda9c676a39a3aed9d2725b24aae01ebde6eecce718f4ab23531d92047b19a8c`);
   the earlier `checkpoint/` snapshot has
   `libggml-sycl.so.1.0.0` hash
   `570a979c550325dc67784b12d1b7bca0b1f04f16de044b841ce9746c87263dc6`.
7. `~/.cache/llama-bins/checkpoint_uncommitted.patch` is the historical diff
   of the `eede54100` working tree before commit. Do not apply it on top of
   the committed tree.
8. Do not apply `~/.cache/llama-bins/pre_direct.patch`; it is a stale
   pre-direct-epilogue experiment snapshot and was left in the cache only
   for history.

## Repository and build state

- Repo: `/home/yanis/git-repos/llama.cpp`, current branch `faster-q4-prefill`
  (the earlier passes ran on `longer-contexts`).
- Original base before the first pass: `b3ed093d9` (`docs : fix Inkling SYCL audit wording`).
- Latest code commit: `c88c42717` (`sycl : add chunked oneDNN flash
  attention`), then `94de01247` (`sycl : add native q4_0 TILE and prefill
  cleanups`), then earlier `fa1803724` (`sycl : optimize Inkling2 folded
  relbias in flash attention`), `4136ae894` (`sycl : fold Inkling2 relbias
  into flash attention`), `0d4dfd9f0` (`sycl : skip alloc for fused Inkling2
  relbias intermediates`), and `6caa0b1c9` (`ggml-cpu : reject overlapping
  Inkling2 fusions`). Earlier code commits include `457e6144a`/`a101581db`
  reverts, `9f225d657` (`common : enable hybrid decode CPU by default`), `718c96ecf`
  (`ggml-cpu : restore main thread affinity after OpenMP compute`) and
  `182b8b6ec` (`llama : split stream ring state and phase backend policy`).
  Current README benchmark refresh is in `c88c42717`; earlier refreshes
  include `eb38046ad`, `7b95b3c02`, and `070a90b73`; docs reconciliation is
  `cca40d516`; check `git log -1` for the current HEAD.
- Recent code/docs commits: `eb38046ad` README benchmark refresh,
  `fa1803724` SYCL TILE bias throughput fix, `4136ae894` SYCL relbias FA fold,
  `0d4dfd9f0` SYCL relbias no-alloc, `6caa0b1c9` CPU Inkling2 fusion overlap fix,
  `457e6144a`/`a101581db` reverts, `9f225d657` hybrid decode CPU default-on,
  `3f6b0b0fd` docs head/session reconciliation, `26c335580` docs audit,
  `718c96ecf` OpenMP main-thread affinity restore, `cca40d516` docs
  reconciliation, `070a90b73` README hybrid benchmark refresh, `182b8b6ec`
  stream ring / phase backend cleanup, `f471b5924` hybrid phase and cache
  cleanup,
  `3ab9625fa` SYCL short-prefill and Inkling header fix,
  `6f370dccc` hybrid docs audit, `569bcbee4` hybrid GPU
  prefill / CPU decode pass, `f58161f53` docs audit for `38229340d`,
  `38229340d` S/M follow-up pass, `6c69fc8ab` docs update
  (third audit + SYCL prompt example), `ad01329df` second docs audit + Build
  (SYCL) section, `3482f8f54` first docs audit, `43cb3300c` docs/benchmark
  refresh, `eede54100` optimization pass (code + checkpoint docs), `4d8c9b781`
  README head refresh, `be38497b7` attention/glue docs, `794a8fdd8`
  attention/glue code, `fd2adb6e9` docs audit follow-up.
- Code files in `eede54100`:
  - `ggml/src/ggml-sycl/ggml-sycl.cpp` (+106 / -27 lines in diff)
  - `ggml/src/ggml-sycl/fused-gemm.cpp` (+156 / -11)
  - `ggml/src/ggml-sycl/fused-gemm.hpp` (+8)
  - `ggml/src/ggml-sycl/common.hpp` (+1)
  - `ggml/src/ggml-sycl/inkling2.cpp` (+58 / -38)
  - `ggml/src/ggml-sycl/softmax.cpp` (+55 / -16)
  - `ggml/src/ggml-sycl/softmax.hpp` (+1)
  - `src/llama-graph.cpp` (+1 / -3)
- Checkpoint docs in `eede54100`:
  - `docs/development/inkling2-sycl-session.md` (+49)
  - `docs/development/inkling2-sycl-handoff.md` (new)
- Follow-up docs in `43cb3300c`: `README.md`,
  `docs/development/inkling2-sycl.md`, `inkling2-streaming.md`,
  `inkling2-sycl-session.md`, `inkling2-sycl-handoff.md`.
- First docs audit in `3482f8f54`: the same files plus `inkling2-traffic.md`.
- Second docs audit in `ad01329df`: `README.md` (including the Build (SYCL)
  section), `inkling2-sycl.md`, `inkling2-streaming.md`,
  `inkling2-sycl-session.md`, and `inkling2-sycl-handoff.md`.
- Third docs update in `6c69fc8ab`: `README.md` (SYCL prompt example) and the
  active Inkling docs.
- S/M follow-up code in `38229340d`: `ggml/src/ggml-sycl/common.hpp`,
  `fused-gemm.cpp`, `gemm.hpp`, `ggml-sycl.cpp`, `inkling2.cpp`,
  `softmax.cpp`, and `src/llama-stream.cpp`; docs in the same commit:
  `README.md`, `inkling2-sycl.md`, `inkling2-streaming.md`,
  `inkling2-sycl-session.md`.
- Hybrid pass code in `569bcbee4`: `include/llama.h`, `common/common.h`,
  `common/common.cpp`, `common/arg.cpp`, `tools/llama-bench/llama-bench.cpp`,
  `ggml/src/ggml-sycl/ggml-sycl.cpp`, `src/llama-cparams.h`,
  `src/llama-graph.h`, `src/llama-graph.cpp`, `src/llama-context.h`,
  `src/llama-context.cpp`, `src/llama-impl.h`, `src/llama-impl.cpp`,
  `src/llama-stream.cpp`, `src/llama-model.cpp`, `src/llama-kv-cache.*`,
  `src/llama-kv-cache-iswa.*`, `src/llama-memory-recurrent.*`,
  `src/llama-memory-hybrid.*`, `src/llama-memory-hybrid-iswa.*`; docs in the
  same commit: `README.md`, `docs/development/inkling2-streaming.md`,
  `inkling2-sycl-session.md`, `inkling2-sycl.md`, and this file.
- Hybrid docs audit in `6f370dccc`: `README.md`,
  `docs/development/inkling2-streaming.md`,
  `docs/development/inkling2-sycl-handoff.md`,
  `docs/development/inkling2-sycl-session.md`, `tools/cli/README.md`,
  `tools/completion/README.md`, `tools/llama-bench/README.md`, and
  `tools/server/README.md`.
- Affinity docs audit in `26c335580`: `README.md`,
  `docs/development/inkling2-streaming.md`,
  `docs/development/inkling2-sycl-handoff.md`, and
  `docs/development/inkling2-sycl-session.md`.
- Follow-up docs reconciliation in `3f6b0b0fd`: `README.md`,
  `docs/development/inkling2-sycl-handoff.md`, and
  `docs/development/inkling2-sycl-session.md`.
- Hybrid decode CPU default in `9f225d657`: `common/common.h`,
  `common/arg.cpp`, `tools/llama-bench/llama-bench.cpp`,
  `tests/test-arg-parser.cpp`, `README.md`,
  `docs/development/inkling2-streaming.md`,
  `docs/development/inkling2-sycl-handoff.md`, `tools/cli/README.md`,
  `tools/completion/README.md`, `tools/llama-bench/README.md`, and
  `tools/server/README.md`.
- No push for this pass.
- Build: `build-sycl`, oneDNN 2026.1, SYCL compiler 2026.2, Release.
  Build macros in the benchmark log:
  `GGML_SYCL_DNNL: yes`, `GGML_SYCL_F16: yes`,
  `GGML_SYCL_SUPPORT_XMX: yes` (runtime has no XMX combos),
  `GGML_SYCL_GRAPH: yes` but `GGML_SYCL_ENABLE_GRAPH: 0` at runtime,
  `GGML_SYCL_SUPPORT_LEVEL_ZERO_API: no`, `GGML_SYCL_SUPPORT_VMM: yes`.
- Device: Intel Iris Xe Graphics, 80 EU, max work-group 512, sub-group 32,
  7051M global, driver `1.15.38646+4`; host i5-1235U, 7.5 GiB RAM, 12 MiB
  shared L3, no XMX.
- Model: `/home/yanis/models/Inkling-2-Mini-UD-IQ1_S.gguf`, 7.22 GiB,
  26.07 B params, IQ1_S, 24 physical layers, loop over 6..17 x3, 128 experts,
  top-8.
- Ring: 3 slots, depth 2, 1221.70 MiB `SYCL0_shared`, direct fill.
- The quantized-KV benchmark build reported `03f428f6d (12825)`;
  the subsequent relbias no-alloc build reported `ac9772de2 (12826)`, and
  the relbias FA-fold build reported `0d4dfd9f0 (12827)`, the TILE bias fix
  reported `fa1803724 (12830)`, the q4_0 prefill pass reported `d41ffe56a
  (12833)` on its working tree, and the chunked oneDNN FA build reports
  `94de01247 (12834)` for `llama-bench`, `llama-cli`, and
  `llama-perplexity`.
  The current README hybrid tables were measured on the pass recorded in
  `c88c42717`: the `-fa off` table is unchanged from the `d41ffe56a` refresh
  (build stamp `d41ffe56a (12833)`), and the `-fa on` and q4_0 tables are from
  the chunked oneDNN FA build `94de01247 (12834)`; the previous refresh was at
  `fa1803724` (build stamp `fa1803724 (12830)`, committed `eb38046ad`). The
  older README hybrid tables
  were measured at `182b8b6ec` (build stamp `182b8b6ec (12808)`) and the older
  quantized-KV table at `03f428f6d (12825)`. Earlier validation builds reported
  `f58161f53 (12800)` for `569bcbee4`, `6c69fc8ab (12798)` for
  `38229340d`, `eede54100 (12794)` for the `eede54100` relinked build, and
  `b3ed093d9 (12793)` for the `tinygroup` snapshot.

## Kept changes in `eede54100`

1. Plain `SOFT_MAX -> MUL_MAT` F16 fusion for the Inkling manual attention
   KQV path.
   - `ggml_sycl_try_soft_max_mul_mat_fused` in `ggml-sycl.cpp` catches a
     `SOFT_MAX` node immediately followed by `MUL_MAT`, checks single use and
     the batched KQV layout, writes F16 probabilities into a pool buffer, and
     calls `ggml_sycl_mul_mat_batched_sycl` with an F16 src1 view.
   - `ggml_sycl_op_soft_max_to_f16` in `softmax.cpp` and its declaration in
     `softmax.hpp` bypass the F32 softmax output for this path; the existing
     `ggml_sycl_op_soft_max_add_to_f16` shares the validation helper.
   - Why: Inkling folds the relative bias into `kq_mask` before
     `build_attn_mha`, and the RELBIAS fusion consumes the `ADD`; the old
     `ADD + SOFT_MAX` fusion never fired for Inkling `-fa off`.
2. F16 relative-bias/mask tensor for `-fa off`.
   - `src/llama-graph.cpp` always casts `kq_mask` to F16 after the combined
     relative-bias add, not only under `cparams.flash_attn`.
   - RELBIAS already supports an F16 destination; softmax already supports an
     F16 mask. This halves mask traffic for `-fa off` and removes the F32
     mask path.
   - `softmax.cpp` vector-loads F16 masks (`mask_vec4_f16`) and vector-stores
     F16 outputs when aligned.
3. Inkling RELBIAS kernel in `inkling2.cpp`.
   - `KV_TILE` raised from 4 to 16.
   - Mask values are loaded once into `mask_v[KV_TILE]`; tiles where every
     valid column has a negative-infinite mask skip row/table loads and the
     dot entirely and emit the mask value.
   - Output uses a vector store for aligned full tiles for both F16 and F32
     destinations.
4. Wide-row softmax block sizing in `softmax.cpp`.
   - When `vec4` is usable and `ncols > max_block_size`, `nth` is sized from
     `ncols / 4` instead of `ncols`; `ncols=1024` now launches 256 active
     `vec4` threads instead of 512 threads with half idle.
5. Host MMID activation pre-gather in `ggml-sycl.cpp`
   (`mmid_host_run::run_per_expert`).
   - `src1_expert` is sized for all `n_valid_rows`; one gather kernel copies
     all routed rows into the expert-major contiguous buffer, and the expert
     loop slices it at `expert_row_offset * gather_row_size`.
   - Removes one gather launch per active expert (hundreds to thousands of
     launches per pass) while preserving the F16 activation cache for gate_up
     and the compact output path.
6. Expert-routing-skew handling in `fused-gemm.cpp`.
   - `fg_simt_shape_ok` now accepts `N > 0` instead of `N > 16`.
   - Down Q2_0/NVFP4 with Q8_0 activation uses fused f32-accumulating SIMT
     for `N` 1..128 instead of falling back to a full F16 weight temp plus
     oneDNN for `N <= 16`.
   - Small gate_up experts (`N <= 16`, IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S, F16 src1)
     use the fused f32 route by default.
   - `fg_fused_run_simt` uses `acc_f32 = src1_type == GGML_TYPE_Q8_0 || tiny`
     where `tiny = N <= 16`. Tiny tiles launch 128 threads (64 rows) instead
     of 256 threads (128 rows); `N > 16` keeps 256 threads and max fused-N is
     still 128.
7. Grouped tiny-expert SIMT launch (`fused-gemm.cpp`, `ggml-sycl.cpp`).
   - `mmid_host_run::prepare` builds `ctx.mmid.tiny_tile_schedule` once per
     ids schedule: every expert with 1-16 routed rows gets one tile. The list
     lives in the persistent MMID schedule because `queue::memcpy` of the tile
     list from host memory is asynchronous; a local vector was freed too early
     and produced garbage outputs.
   - `ggml_sycl_fused_dequant_gemm_tiny_grouped` runs the selected tiny
     experts (the host requires at least two) in one `fg_simt_launch` with
     `BN=16`, `WG=128`, f32 accumulation, instead of one underfilled launch
     per expert. Gate_up packs from the gathered F16 rows
     (`fg_simt_pack_b_tiny_f16`); down packs from the gathered Q8_0 rows
     (`fg_simt_pack_b_tiny_q8_0`). Tiny experts are skipped in the host
     per-expert loop only when the grouped launch succeeds.
   - `fg_simt_tile` now stages B from all threads when `ROWS == WG` (the
     BN=16/WG=128 shape has no spare threads for B staging). Other shapes
     keep the original split staging.
   - Checked on p32 with `GGML_SYCL_FG_SIMT_CHECK=1`: down `rms_rel`
     `4.6e-7`; PPL unchanged (`3.4664`).

## S/M follow-up pass changes in `38229340d`

- `src/llama-stream.cpp`: fill splits tensors into 4 MiB byte chunks and
  assigns them by bytes across fill threads. The old tensor-count split gave
  worker 0 ~21.8 MiB and worker 1 ~221.3 MiB on a typical Inkling layer.
- `ggml-sycl/fused-gemm.cpp`: the tiny grouped BN=16 launch dispatches to
  2/4/8/16-column buckets per expert width; the 16-column path keeps its
  original half8 loads.
- `ggml-sycl/ggml-sycl.cpp`: gate_up K-slice width gate is
  `GGML_SYCL_GATEUP_KSLICE_MIN_N`; default is 256 rows (previously >16).
- `ggml-sycl/gemm.hpp` + `common.hpp` + `ggml-sycl.cpp`: GQA QK/AV use one 4D
  broadcast oneDNN matmul (`gemm_gqa`) instead of eight per-KV-head primitives.
- `ggml-sycl/inkling2.cpp`: RELBIAS uses one warp per (token, kv tile), sharing
  the 16 table rows in local memory across heads for `n_rel % 4 == 0`; the old
  kernel is kept for other `n_rel`.
- `ggml-sycl/softmax.cpp`: entries masked to `-inf` skip the native exp call.

Validation: one-chunk PPL `3.4464 +/- 0.61640`; `SOFT_MAX` `214/214`;
`-r 3 -fa off` pp512 `46.67 +/- 0.13`, pp1024 `58.38 +/- 0.58` t/s. Paired
`-r 1` pp1024 checks against `baseline_sm` gave +1.9% to +5.1% across sessions
(pooled ~55.9 old vs ~57.8-58.0 new t/s).

Rejected/left out: dense weight F16 cache trial (1400 MiB budget) measured
`54.52` vs `56.92` t/s and was reverted; compact gate_up F16 was assessed as
worse net traffic without an F16 GEMM destination and left unchanged.

## Hybrid GPU prefill / CPU decode pass (committed as `569bcbee4`)

- `include/llama.h`, `src/llama-cparams.h`, `common/arg.cpp`,
  `common/common.cpp`, `tools/llama-bench`: add `hybrid_decode_cpu` and
  `--hybrid-decode-cpu` / `--no-hybrid-decode-cpu`
  (`LLAMA_ARG_HYBRID_DECODE_CPU`). Common tools and `llama-bench` require
  stream weights and disabled op offload when hybrid is enabled; conflicting
  flags are rejected at parse time (`llama-bench` takes
  `--hybrid-decode-cpu <0|1>`). The initial commit auto-set those flags in the
  option callback; the later CLI cleanup removed that side effect.
- `src/llama-graph.h`, `src/llama-graph.cpp`: add `llm_graph_phase` to
  `llm_graph_params` / `llm_graph_context` (named `prefill` in the initial
  commit); graph reuse checks it; stream ring use requires prefill (more than
  one token per unique sequence).
- `src/llama-context.cpp`: apply the phase backend policy (`apply_phase_backend`)
  to force decode graphs to the CPU backend; synchronize and drain stream
  prefetch at phase switches; probe the prefill graph with at least 2 tokens in
  `resolve_fused_ops`; reserve prefill and token-generation schedules with
  explicit `llm_graph_phase` values.
- `ggml/src/ggml-sycl/ggml-sycl.cpp`: `SYCL0_shared` uses a buffer interface
  with `is_host = true`; CPU backend accepts the shared USM buffer. The initial
  commit added `llama_backend_dev_shared_buft()` in `src/llama-impl.*` and
  reused it in `src/llama-stream.cpp`; `f471b5924` replaced it with the
  generic `ggml_backend_dev_shared_buffer_type()` proc-address contract in
  `ggml-backend` plus `llama_memory_opts` / `llama_kv_cache_opts`. `182b8b6ec`
  split the stream state into `stream_ring` and `stream_tickets`.
- `src/llama-kv-cache.*`, `src/llama-memory-recurrent.*`,
  `src/llama-memory-hybrid*`, `src/llama-model.cpp`: optional shared cache
  allocation; Inkling allocates attention KV and recurrent short-conv state in
  `SYCL0_shared` when hybrid is enabled.
- Context validation requires host weights, a CPU-writable GPU buffer, and
  host-accessible context memory; otherwise hybrid is disabled with a warning.
  It forces KV offload on when enabling hybrid. The `no_alloc` fit simulation
  still logs the disabling warning; the real context enables hybrid.
- Build: first `-j 12` build failed because `llama-context.cpp` needed
  `ggml-impl.h` for `ggml_cgraph`; fixed and rebuilt `llama-cli`/`llama-bench`
  successfully (and `llama-completion` was already present).

Measured on the working tree (`-fa off`, `-t 10`):

| test | result |
|---|---:|
| pp512, hybrid, `-r 1` | `46.23 t/s` |
| tg128, hybrid, `-r 1`, n_ctx=128 | `3.68 t/s` |
| one-chunk PPL (`docs/development/ppl.txt`, `-c 256 --chunks 1`) | `3.4515 +/- 0.61841` |
| completion (`llama-completion --no-conversation`, manual template) | `The capital of France is Paris.` |
| shared context, `-c 512` | `1321.36 MiB` (`1221.70` ring + `96.00` KV + `3.66` RS) |
| pp24, hybrid, `-r 1` | `0.35 t/s` (~70 s wall) |

Completion run: `The capital of France is Paris. ...`; total `81.7 s`,
prompt eval `64.5 s / 24 tokens` (`0.37 t/s`), decode `14.0 s / 23 tokens`
(`1.65 t/s`). The prompt-eval wait prints nothing and looks hung; high CPU
with low disk means CPU decode, not ring prefill. The pinned ring remains
allocated during CPU decode and lowers `tg128` below the CPU-only warm-cache
range on this 7.5 GiB host.

Known gaps for the hybrid pass:

- `-fa on` / `-fa auto` and quantized KV (`-ctk`/`-ctv q4_0`/`q8_0`) were
  exercised at the wiring/throughput level, and quantized-KV PPL on the
  one-chunk `docs/development/ppl.txt` text is recorded below; logits
  comparisons, `kv_unified` with quantized KV (the
  `ggml_flash_attn_ext_rows` fallback), and multi-sequence server/parallel
  decode tests remain open. llama-cli multi-turn decode -> prefill works,
  including quantized KV.
- No full `test-backend-ops` run after marking `SYCL0_shared` host-accessible;
  the prior `SOFT_MAX` pass was not rerun for this change.
- The current `-r 3` README tables are from `c88c42717` (FA on and q4_0 KV)
  and the `d41ffe56a` refresh (FA off), including `tg32` and `tg128`; there is
  still no same-session CPU-only decode baseline, and the short decode rows
  are noisy.
- `llama-bench` output columns do not include `hybrid_decode_cpu` (nor the
  pre-existing `stream_weights`), so CSV/JSON/MD rows do not record the flag;
  use the command line and logs for provenance.
- Ring memory tuning during decode (`LLAMA_STREAM_CACHE_DEPTH=1`, smaller
  `LLAMA_STREAM_CACHE_MIB`, or freeing the ring) is not measured.
- The fit `no_alloc` simulation still logs the disabling warning; it is not a
  failure of the real context.
- Historical docs (`inkling2-stream-design.md`, `inkling2-sycl-gemm-audit.md`)
  were intentionally not rewritten for the hybrid pass; active docs and this
  handoff carry the current state.

## Follow-up fixes (committed as `3ab9625fa`)

Two bugs behind the `llama-cli --jinja` failure were found and fixed on top of
`6f370dccc`; no hybrid benchmarks were rerun.

- SYCL shared ring reorder: `ggml_backend_sycl_buffer_init_tensor` allocated
  persistent reorder extras for shared-buffer tensors. Stream ring views are
  shared USM slots refilled in raw layout for each layer use and reused across
  layers, so a prefill with `n_tokens <= 8` triggered in-place `reorder_qw`
  and left `optimized_feature.reorder` set. Later raw refills were decoded as
  reordered data and produced zero logits. The server's
  `common_context_can_seq_rm` probe runs a 2-token prefill before the request,
  so it poisoned the following prefill; `llama-completion` ran only one
  prefill and worked. Fix: skip reorder extras for `ctx->is_shared` in
  `ggml/src/ggml-sycl/ggml-sycl.cpp`. Short prompts and repeated prefill now
  work.
- Inkling 2 chat template: the GGUF template omits `add_generation_prompt`.
  `common_chat_params_init_inkling` now supplies `<|message_model|>` when the
  template returns an empty generation prompt, matching Inkling 1.
- Validation: `build-sycl/bin/test-chat` passed all tests after rebuilding
  `test-chat`; `build-sycl/bin/llama-cli --jinja` works on CPU
  (`--no-stream-weights -ngl 0`) and on SYCL hybrid
  (`--stream-weights --hybrid-decode-cpu -n 16 -st -fa off --no-warmup`);
  both print reasoning (`[Start thinking]`) and coherent text. Clean rebuild
  covered `llama-cli`, `llama-completion`, `llama-server`, `llama-bench`, and
  `test-chat`.
- Changed files in `3ab9625fa`: `common/parsers/inkling.cpp`,
  `ggml/src/ggml-sycl/ggml-sycl.cpp`, `tests/test-chat.cpp`, `README.md`,
  `docs/development/inkling2-streaming.md`,
  `docs/development/inkling2-sycl-session.md`, and this handoff. Docs commit
  `5c067cbf7` refreshed those notes for the fix.

## Phase, cache, and stream cleanup (2026-12-16; `f471b5924`, `182b8b6ec`)

### Phase handling and CLI validation

- `f471b5924` fixed phase classification per ubatch: `ubatch_phase()` returns
  `LLM_GRAPH_PHASE_PREFILL` when `n_tokens > n_seqs_unq`, else decode. It
  replaced the batch-wide `n_tokens_all > 1` in `decode()` and removed the
  `bool prefill` argument from `process_ubatch()`. `encode()` and
  `opt_epoch_iter()` use the same helper.
- `llm_graph_phase` enum in `src/llama-graph.h`; `llm_graph_params.phase` and
  `llm_graph_context.phase`; `graph_reserve()` takes
  `std::optional<llm_graph_phase>` and infers from the reserve ubatch when
  empty; `phase_last` is `std::optional<llm_graph_phase>`.
- `llama_context::build_graph()` resets the graph result, builds via
  `graph_params()` and applies the phase backend policy; `182b8b6ec` named it
  `apply_phase_backend()` (was `graph_force_cpu()`). `graph_get_cb()` no
  longer has a hybrid phase branch; its generic `norm`/`l_last` placement is
  overridden on decode by the phase policy. `graph_compute()`'s threadpool
  flag was renamed `use_batch_threads` and is independent of graph phase.
- `resolve_fused_ops()` still special-cases hybrid: probe graph uses prefill
  phase and at least 2 tokens so the stream ring is active.
- CLI validation: removed the auto-mutation of `stream_weights` and
  `no_op_offload` from option callbacks. `common_params_hybrid_decode_valid()`
  in `common/common.h/.cpp` is shared by `common/arg.cpp` and `llama-bench`.
  Hybrid requires streamed host weights and disabled op offload, which are
  the defaults (`common`: `--stream-weights` and `--no-op-offload`;
  `llama-bench`: `--stream-weights 1` and `--no-op-offload 1`); conflicts
  fail at parse time while hybrid is enabled:
  - common tools: `error: --hybrid-decode-cpu requires --stream-weights and --no-op-offload (use --no-hybrid-decode-cpu to disable hybrid)`
  - `llama-bench`: `error: --hybrid-decode-cpu requires --stream-weights 1 and --no-op-offload 1 (use --hybrid-decode-cpu 0 to disable)`
  - Default-on change (`9f225d657`): `hybrid_decode_cpu` defaults to true
    in `common_params` and `llama-bench`, so conflicting stream/op-offload
    flags require the explicit opt-out (common tools: `--no-hybrid-decode-cpu`;
    `llama-bench`: `--hybrid-decode-cpu 0`).
- Context capability validation still disables hybrid with a warning if host
  weights / CPU-writable device buffer are unavailable, and enables
  `offload_kqv` when valid.
- `tests/test-arg-parser.cpp` covers the default-on hybrid configuration,
  explicit hybrid flag, conflicting `--no-stream-weights`/`--op-offload`,
  and opt-out order independence.

### Shared cache and backend API

- `f471b5924`: added `llama_memory_opts`, `llama_memory_params::opts`,
  `llama_kv_cache_opts`, and `llama_memory_buft()`; replaced trailing `shared`
  bools on kv-cache/recurrent/hybrid/iswa constructors; `llama-model.cpp`
  passes `params.opts`.
- Generic backend API: `ggml_backend_dev_shared_buffer_type()` and the
  proc-address contract `"ggml_backend_dev_shared_buffer_type"` in
  `ggml-backend.h/.cpp`; SYCL advertises both that name and legacy
  `"ggml_backend_sycl_shared_buffer_type"`. Removed
  `llama_backend_dev_shared_buft()` from `src/llama-impl.*`; stream cache
  and memory allocation use the generic API.
- `SYCL0_shared` is `is_host = true`;
  `ggml_backend_sycl_buffer_init_tensor` skips persistent reorder extras for
  all `ctx->is_shared` buffers (ring slots and shared KV/recurrent state),
  fixing the short-prefill/server-probe corruption (`3ab9625fa`).

### Stream cache split (`182b8b6ec`)

- `src/llama-stream.cpp` now separates:
  - `stream_io`: direct I/O and bounce buffers;
  - `stream_tickets`: ticket pool `8 * (n_layer + 1)`, allocation and lookup;
  - `stream_ring`: backend selection, bank/views, slots, `pf_threads`,
    `slot_layer`, fill, prefetch window, and use preparation;
  - `llama_stream_cache::impl`: owns `stream_tickets tickets; stream_ring ring;`
    and keeps graph-use/ticket/scheduler-callback/memory-breakdown logic.
- Removed the dead `copy_tensor()` duplicate. `impl` destruction destroys
  `ring` before `tickets` so prefetch threads join first.
- `begin_use()`, `commit_use()`, and `copy()` remain in `impl`; `copy()` calls
  `ring.prepare_use()` and `ring.start_window()`.
- Validation after the split: built `llama-cli`, `llama-bench`,
  `llama-completion`, `llama-server`, `test-arg-parser`, `test-chat`;
  `test-arg-parser` and `test-chat` passed; hybrid bench runs completed.

## Flash attention and quantized KV validation

Wiring/throughput checks plus one-chunk quantized-KV PPL below; no logits
comparison yet.

- F16 `-fa on` hybrid (`/tmp/opencode/fa_f16.log`): `flash_attn = enabled`,
  `kv_unified = false`; shared KV `16 + 80 MiB` at n_ctx 512 (`8 + 40 MiB` at
  n_ctx 256), RS `3.66 MiB`; `sched_reserve: graph ... splits = 50 / 1`
  (prefill multi-backend, decode one CPU split); prefill and decode complete.
- `-fa on` with quantized K/V (`/tmp/opencode/fa_quant2.log`, `-pg 128,1
  --no-warmup` for `q8_0/q8_0`, `q8_0/q4_0`, `q4_0/q8_0`, `q4_0/q4_0`):
  all `flash_attn = enabled`, `kv_unified = false`; shared KV sizes at
  n_ctx 256: `4.25 + 21.25 MiB` (`q8_0/q8_0`), `3.25 + 16.25 MiB` (mixed),
  `2.25 + 11.25 MiB` (`q4_0/q4_0`); RS `3.66 MiB`; splits `50 / 1`; no
  unsupported/mismatch warnings; quantized KV adds attention-rotation nodes
  (`10980` vs `10404`).
- `-fa auto -ctk q8_0 -ctv q8_0` (`/tmp/opencode/fa_auto_q8.log`): auto
  resolved `flash_attn = enabled`, shared KV `25.5 MiB`, splits `50 / 1`.
- User tested `llama-cli` with FA, FA + `q8_0`, and FA + `q4_0`; all worked.
- Static limitation: `fused_kv_rows` is only enabled when `kv_unified` is set
  and the probe succeeds. Default CLI/bench (`kv_unified = false`) use dense
  `ggml_flash_attn_ext`. On SYCL the row-list path
  (`ggml_flash_attn_ext_rows`) requires F16 K/V
  (`ggml_sycl_flash_attn_ext` / `ggml_sycl_flash_attn_ext_supported` in
  `ggml/src/ggml-sycl/fattn.cpp`), so quantized KV with unified cache
  must fall back to dense-mask attention; that fallback is untested. The
  server enables `kv_unified = true` when `n_parallel` is auto
  (`tools/server/server.cpp:130-133`), so server quantized-KV FA exercises
  that path.

## Hybrid benchmark refresh (`070a90b73`, historical)

Old README top tables measured at code `182b8b6ec` (`-r 3`, build stamp
`182b8b6ec (12808)`), hybrid enabled (`--stream-weights 1
--hybrid-decode-cpu 1`); superseded by the `fa1803724` refresh on
`eb38046ad` and later by `c88c42717`. Prefill rows were run as separate `-p ... -n 0`
invocations (and `pp2048 -ub 2048` separately); `tg32`/`tg128` were run as
separate `-p 0 -n ...` invocations, with `tg128 -fa on` rerun on its own.
Combined `-p`/`-n` and multi-size decode runs were affected by the OpenMP
main-thread affinity leak fixed later in `718c96ecf`; the separate-invocation
values here are from before that fix and still match the single-test
placement. The prefill invocations used `-fa off,on` together; the README
commands show the equivalent separate `-fa off`/`-fa on` invocations.

- FA off: pp128/256/512/1024/2048 `21.8`/`35.3`/`46.6`/`57.7`/`55.6`,
  pp2048 `-ub 2048` `59.1`, tg32/tg128 `3.9`/`4.9` t/s.
- FA on: pp128/256/512/1024/2048 `19.7`/`30.1`/`39.1`/`46.9`/`41.6`,
  pp2048 `-ub 2048` `45.9`, tg32/tg128 `3.8`/`4.3` t/s.
- FA on/off deltas: `-9%`, `-15%`, `-16%`, `-19%`, `-25%`, `-22%`.
- Memory columns in README: e.g. pp512 `1568` non-reclaimable / `8961` total;
  pp2048 `-ub 2048` `3586`/`10979` (FA off) and `3052`/`10445` (FA on);
  tg32 `1304`/`8697` (FA off) and `1303`/`8696` (FA on); tg128
  `1333`/`8726` (FA off) and `1328`/`8721` (FA on) MiB.
- Logs: `/tmp/opencode/bench_pp_hybrid.*`, `bench_ub_hybrid.*`,
  `bench_tg_hybrid.out` (`tg32 -fa off 3.85 +/- 1.43`),
  `bench_tg128_hybrid.out` (`tg128 -fa off 4.94 +/- 0.66`),
  `bench_tg32_fa_on.*` (`3.78 +/- 0.77`), `bench_tg32_fa_off.*`
  (`3.59 +/- 0.67`; README keeps the 3.85 file value),
  `bench_tg128_fa_on.*` (`4.26 +/- 0.28`). Earlier combined/incomplete
  `/tmp/opencode/bench_hybrid_*` logs were killed and are not valid.
- The earlier deferred OpenMP CPU0 observation (`Cpus_allowed_list: 0` on
  `llama-bench` and its workers while the parent shell allowed CPUs 0-11) was
  the main-thread affinity leak fixed in `718c96ecf`; see the next section.

## README benchmark refresh (fa1803724, eb38046ad; superseded by c88c42717)

The README top tables at this pass (FA off, FA on, and q4_0 KV) were refreshed
at `fa1803724` (build stamp `fa1803724 (12830)`) in `eb38046ad`; the current
tables are from `c88c42717` (FA on/q4_0) and `d41ffe56a` (FA off). They were
measured using the hybrid
commands below with `-r 3`; prefill rows use one combined `-p 128,256,512,1024,2048`
invocation per KV/FA mode, `pp2048 -ub 2048` is separate, and `tg32`/`tg128`
use one combined `-p 0 -n 32,128` invocation. Logs:
`/tmp/opencode/readme_refresh_*.{out,err}`.

- FA off: pp128/256/512/1024/2048 `24.5`/`37.8`/`49.1`/`59.8`/`58.2`,
  pp2048 `-ub 2048` `63.2`, tg32/tg128 `3.8`/`5.0` t/s.
- FA on: pp128/256/512/1024/2048 `23.8`/`34.0`/`40.6`/`46.8`/`40.8`,
  pp2048 `-ub 2048` `44.5`, tg32/tg128 `4.1`/`5.5` t/s.
- q4_0 KV, FA on: pp128/256/512/1024/2048 `23.8`/`34.2`/`40.5`/`46.7`/`40.6`,
  pp2048 `-ub 2048` `44.2`, tg32/tg128 `4.2`/`5.6` t/s.
- Memory columns use non-reclaimable = `SYCL_Host compute + SYCL0 compute +
  SYCL0_shared context` and total = `llama-bench` `memory: total`; the tables
  now include the relbias no-alloc and folded-bias memory reductions.
- Logs: `/tmp/opencode/readme_refresh_faoff_*`,
  `readme_refresh_faon_*`, `readme_refresh_q4_*`.

## 64K context memory footprint (q4_0)

Measured at build `fa1803724 (12830)` with `llama-bench -p 65536 -n 0 -ngl 99
--stream-weights 1 --hybrid-decode-cpu 1 -fa on -ctk q4_0 -ctv q4_0 -ub 1024
-r 1 --no-warmup`; the run was stopped after the memory lines before a timing
row:

| component | MiB | notes |
|---|---:|---|
| `SYCL0_shared` context | 1895.11 | `1221.70` ring + `673.41` q4_0 KV/recurrent state |
| `SYCL0` compute | 841.16 | ub1024 device workspace; q4_0 FA TILE K/V F16 staging about 256 MiB at 65K |
| `SYCL_Host` compute | 414.04 | host workspace; dense `self_rel_pos`/raw-mask inputs scaling with `n_kv * n_tokens` |
| non-reclaimable subtotal | 3150.31 | sum of the three rows above |
| `CPU_Mapped` model | 7393.18 | reclaimable mmap model |
| reported total | 10543.49 | non-reclaimable + mapped model |

This means long-context memory is dominated by the ring/KV floor plus the
host mask/position copies and the q4_0 K/V F16 staging; no timing row was
recorded because the prefill was stopped.

## q4_0 prefill pass (2026-12-19, committed as `94de01247`; base `d41ffe56a`)

Implemented from the prefill audit sequence:

- `launch_fattn` now starts `parallel_blocks` at 1 and only adds split-K when
  whole tiles do not fill the wave (item 1).
- `launch_fattn_tile_switch_ncols1` no longer wraps the 32/16/8-column tiles
  in the inverted `Q->ne[1] < 32` gate (item 3). Tested `cols=12` folded tiles
  at 192 and 384 threads; both regressed (about -2.5% and -7% r1 pp1024) and
  were reverted, so the folded path remains `cols=6`.
- Easy item 4 TILE edits (float FMA `ggml_sycl_mad`, half2 VKQ, masked-bias
  dot skip) were tried and regressed about 7.5% r1 pp1024, then reverted.
- The oneDNN matmul primitive cache is now an unordered_map plus LRU (4096
  entries) instead of a linear scan that cleared at 512 entries (item 6).
- q4_0 KV dequant now uses the wide vectorized q4_0 kernel for F16 output too;
  `dequantize_block_nc_sycl` uses an adaptive work-group size instead of
  launching 256 threads per row for `ne00=128` (75% idle). The contiguous
  q4_0->F16 path and non-contiguous path are both covered (item 5 quick).
- Native q4_0 TILE reads q4_0 K/V directly for the folded Inkling 2 path
  (`ggml_sycl_fattn_tile_native_q4_0`), removing the F16 staging allocation
  and the `2048B` token stride read for that path. The q4_0 loader unpacks
  8 outputs per work item using half2 math and 16-bit quant-byte loads.

Measured (host shared with desktop activity; paired same-session runs):

- Item 1/3/6 before the q4_0 native pass: paired `-r 3` hybrid q4_0 `-fa on`
  pp1024 `48.74`/`48.50` vs `46.32`/`46.25` t/s.
- Native q4_0 vs staged F16, paired r1 `-fa on -ctk q4_0 -ctv q4_0`: pp1024
  `49.06` vs `48.05`, pp2048 `42.20` vs `40.73`, pp4096 `37.83` vs `36.69`
  t/s. The later combined r3 run (`49.45` vs `43.29`) was biased by browser
  tabs and is not used.
- One-chunk q4_0 PPL `3.8178 +/- 0.77092` (historical spread on this text
  `3.74-3.82`); final1 PPL pair before the q4_0 pass was `3.7925` vs `3.7938`.
- Stopped-before-timing 65K q4_0 memory: `SYCL0 compute` `660.16` MiB,
  `SYCL_Host compute` `414.04` MiB, `SYCL0_shared context` `1895.11` MiB,
  non-reclaimable `2969.31` MiB, `CPU_Mapped` `7393.18` MiB, total
  `10362.49` MiB (down from `841.16`/`3150.31`/`10543.49`).
- README tables refreshed at build `d41ffe56a (12833)` on the working tree
  (before `94de01247` was committed; later superseded by the chunked FA
  refresh): FA off pp512/1024 `48.6`/`58.7`, FA on `41.0`/`47.6`, q4_0 FA on
  `41.6`/`48.4` t/s; q4_0 pp2048/`-ub 2048` `42.2`/`46.8` t/s. Logs:
  `/tmp/opencode/readme2_*`.

## CPU affinity fix (2026-12-16; `718c96ecf`)

- Symptom: `llama-bench` with `-p ... -n ...` in one invocation, or
  `-n 32,128`, ran the first test normally and then stalled on one core at
  100% for the second test (effectively stuck for larger decode sizes).
- Root cause: the OpenMP CPU path applied each worker's affinity inside the
  parallel region, including worker 0 on the calling main thread.
  `clear_numa_thread_affinity()` is a no-op unless `ggml_is_numa()` is true,
  so the main thread stayed pinned to CPU 0. The next
  `ggml_threadpool_new_impl()` built its default mask from
  `sched_getaffinity(0)`, saw only CPU 0, and pinned every OpenMP worker to
  CPU 0.
- Fix (`ggml/src/ggml-cpu/ggml-cpu.c`): save the main thread affinity before
  the OpenMP parallel region and restore it after
  `clear_numa_thread_affinity()` on gnu/Linux, so the placement does not leak
  into later threadpool creation.
- Validation (`-fa off`, hybrid enabled, rebuilt binary build stamp
  `718c96ecf (12811)`):
  - `-n 8,16 --no-warmup`: `tg8` `1.28` and `tg16` `2.75` t/s (before fix:
    `tg8` `1.32`, `tg16` `0.31` with all workers on CPU 0); monitored
    main/worker affinity stayed `0-11` across both tests.
  - `-n 16,32`: `tg16` `2.50`, `tg32` `3.37` t/s, both complete.
  - `-p 16 -n 4`: `pp16` `3.35`, `tg4` `0.77` t/s (before fix `tg4` `0.26`).
- Logs: `/tmp/opencode/repro_pn.*`, `repro_nn.*`, `aff.*`, `fix_pn.*`,
  `fix_nn.*`, `fix_nn2.*`, `build_fix.log`, `build_stamp.log`.

## Hybrid decode CPU default (2026-12-16; `9f225d657`)

- `hybrid_decode_cpu` defaults to true in `common_params` and in
  `llama-bench` (`--hybrid-decode-cpu <0|1>` default 1). Common tools default
  to `--hybrid-decode-cpu` enabled (`--no-hybrid-decode-cpu` disables).
- Hybrid still requires streamed host weights and disabled op offload; a
  conflicting `--no-stream-weights`/`--op-offload` (or `--stream-weights 0` /
  `-opo 1` in `llama-bench`) now fails unless hybrid is explicitly disabled
  (common tools: `--no-hybrid-decode-cpu`; `llama-bench`:
  `--hybrid-decode-cpu 0`). The parse error messages include that opt-out
  hint.
- `llama_context_default_params()` remains `hybrid_decode_cpu = false`; the
  default-on change targets the common CLI tools and `llama-bench`.
- Validation: `test-arg-parser` passes (default-on, explicit flag, conflicts,
  opt-out order independence); `llama-bench --help` reports default 1;
  `llama-bench -p 8 -n 1 -r 1 -fa off --no-warmup` completed with hybrid on
  (`SYCL0_shared context = 1273.36 MiB`); `--stream-weights 0` and
  `--op-offload 1` exit 1 with the opt-out hint in the error. Logs:
  `/tmp/opencode/default_hybrid.out`, `default_hybrid.err`, `lb_conflict*`,
  `test_arg_hybrid_default.out`, `build_hybrid_default.log`,
  `build_after_default_commit.log`.

## CPU Inkling2 fusion overlap fix (2026-12-16; `6caa0b1c9`)

- The two cleanup commits `d9fca5f08` and `6c407ac59` were reverted by
  `457e6144a` and `a101581db`, restoring the `db3b41e5e` code tree.
- Hybrid `-fa off` decode corrupted output because the CPU Inkling2 relbias
  matcher took the non-mask branch for the F32 mask graph (the mask branch
  requires the F16-to-F32 cast node) and that branch did not reject an output
  overlapping a read input. The hybrid decode compute-buffer layout triggered
  the alias.
- `6caa0b1c9` adds overlap guards to the CPU relbias, conv (static and
  dynamic), mix, ctrl-tail, and mmid-scale matchers, plus the missing
  ctrl-tail layout checks. CPU prefill keeps the fusion when no overlap
  occurs and falls back to unfused ops when it does.
- Validation: the hybrid `-fa off` failure case works after the fix;
  `GGML_CPU_DISABLE_FUSION=1` and `GGML_CPU_INKLING2_FUSION=0` isolated the
  CPU Inkling2 fusions during diagnosis. llama-cli multi-turn conversations
  also work, including quantized KV (`-fa on -ctk q4_0 -ctv q4_0`).

## SYCL relbias fusion allocation, FA bias folding, and throughput fix (0d4dfd9f0, 4136ae894, fa1803724)

`0d4dfd9f0` (`sycl : skip alloc for fused Inkling2 relbias intermediates`):

- The SYCL Inkling2 relbias fusion ran after `ggml-alloc` reserved the graph,
  so the unused F32 `GET_ROWS`/`CONT`/`ADD` intermediates and the F16 mask
  cast remained in `SYCL0 compute`. At `n_ctx=16384`, `n_ubatch=1024` this
  was about 3 GiB of the 3549.34 MiB buffer.
- `ggml_backend_sycl_graph_optimize()` now matches the relbias chain before
  allocation and marks its non-view intermediates with
  `GGML_TENSOR_FLAG_NO_ALLOC`; `ggml-alloc` skips those tensors. External
  sources are kept alive until the fused node with `add_alloc_dep`.
  Changed files: `ggml/src/ggml-alloc.c`, `ggml/src/ggml-impl.h`,
  `ggml/src/ggml-sycl/ggml-sycl.cpp`, `ggml/src/ggml-sycl/inkling2.cpp`,
  and `ggml/src/ggml-sycl/inkling2.hpp`.
- Measured hybrid q4_0 `-fa on` `SYCL0 compute`: pp1024 dropped from 408.34
  to 267.16 MiB; pp2048 dropped from 601.34 to 333.16 MiB.
- Validation (`build ac9772de2 (12826)`): hybrid `-fa off` one-chunk PPL
  `3.4485 +/- 0.61692` and hybrid q4_0 `-fa on` PPL `3.7383 +/- 0.77326`;
  hybrid `-fa off` pp256 and hybrid q4_0 `-fa on` pp1024 completed.
- The active docs (`README.md`, `inkling2-streaming.md`,
  `inkling2-sycl.md`, `inkling2-sycl-session.md`, and the old handoff section)
  were updated for this pass in `0d4dfd9f0`.

`4136ae894` (`sycl : fold Inkling2 relbias into flash attention`):

- The final per-head F16 relative-bias mask (`[n_kv, T, H=24]`, 768 MiB at
  16K/ub1024) is no longer allocated or written. `ggml_sycl_inkling2_graph_optimize()`
  detects a relbias chain feeding a `FLASH_ATTN_EXT` node directly, marks the
  final mask tensor and relbias intermediates no-alloc, and attaches
  `tab`/`Rcur`/`pos`/raw mask to FA `src[6..9]`; `add_alloc_dep` keeps those
  sources alive until FA. The compute loop skips the relbias chain when its
  destination is no-alloc, and FA forces the TILE path when `src[6]` is set.
- `ggml_sycl_fattn_bias` carries the sources into the TILE kernel, which
  computes `sum_r table[off, r] * Rcur[r, head, token] + raw_mask`, rounds to
  F16 like the old mask path, and applies it to the score. The raw causal mask
  is still used for the `KV_max` scan. VEC accepts the argument and ignores
  it; fusion is restricted to `Q->ne[1] >= 32`, head dim 128, single stream,
  no `kv_rows`/sub, F16 mask, and `n_rel % 4 == 0`.
- `GGML_SYCL_INKLING2_FA_BIAS=0` keeps the old materialized-mask path for A/B
  testing.
- Changed files: `ggml/src/ggml-sycl/inkling2.cpp`, `ggml-sycl.cpp`,
  `fattn-common.hpp`, `fattn-tile.hpp`, `fattn-vec.hpp`, and `fattn.cpp`.
- Memory: hybrid q4_0 `-fa on` `SYCL0 compute` pp2048 moved from 333.16 to
  280.16 MiB (`llama-bench -p 2048 -n 0 ... -r 1`, build `0d4dfd9f0 (12827)`).
  pp1024 stayed 267.16 MiB because a non-attention peak dominates there.
  At 16K the mask removal should cut the remaining ~1.2 GiB to roughly
  0.4-0.5 GiB; the 16K run was not done on this host.
- Validation on this busy host: hybrid q4_0 `-fa on` pp256 completed
  (`31.99 t/s`); one-chunk q4 PPL ranged 3.78-3.80 with fusion and 3.73-3.76
  with `GGML_SYCL_INKLING2_FA_BIAS=0` across runs (ranges overlap; GPU logits
  are not bit-reproducible here). A greedy completion A/B diverged after
  several tokens, so logits-level equivalence and other-text PPL remain open.
- Throughput indication (single `-r 1` runs while the PC was in use; not a
  clean A/B):

  | test (hybrid q4_0 -fa on) | committed baseline `03f428f6d` `-r 3` | no-alloc `0d4dfd9f0` `-r 1` | FA fold `4136ae894` `-r 1` |
  |---|---:|---:|---:|
  | pp256 | 33.4 | 31.66 | 32.0 |
  | pp1024 | 46.3 | 44.23 | 40.63 |
  | pp2048 | 41.1 | 38.29 | 33.12 |

  The fold appeared to cost roughly 8-13% versus no-alloc-only in those noisy
  single runs, likely from doing the 16-term table/Rcur dot per attention
  score inside TILE instead of reading one F16 mask value.
- Throughput fix `fa1803724` (`sycl : optimize Inkling2 folded relbias in
  flash attention`, `ggml/src/ggml-sycl/fattn-tile.hpp`):
  the first paired `-r 3` pp1024 check still showed ~4% slower than
  `GGML_SYCL_INKLING2_FA_BIAS=0` (`40.98/41.70` vs `43.16/43.06` t/s).
  TILE now caches per-column `Rcur` in registers when `n_rel == 16`,
  prefetches table rows and caches raw mask offsets before KQ compute, and
  uses a dedicated `cpw == 1` path for both KV positions.
  `launch_fattn_tile_switch_ncols2` groups the 3 GQA heads of Inkling2
  (`ncols=6`, 2 tokens x 3 heads) for fused head-dim-128
  `gqa_ratio % 3 == 0` calls so they share the folded bias inputs.
  Final paired `-r 3` pp1024 runs: `46.73` t/s fold vs `44.45` t/s disabled;
  earlier fix pairs `47.06/47.52` vs `46.16/46.39` t/s (host load varied).
  `SYCL0 compute` stayed `267.16 MiB` at pp1024. Paired one-chunk q4 PPL:
  `3.7708` fold vs `3.7403` disabled (same ~0.03 offset as before). Other
  sizes were not A/B-tested against `GGML_SYCL_INKLING2_FA_BIAS=0`; the README
  tables were refreshed at all sizes in `eb38046ad`.
  Logs: `/tmp/opencode/ab_pp1024_*`, `ppl_final_*`, `ppl_ncols6_*`,
  `build_final_*`.
- Docs updated for `4136ae894`, `fa1803724`, and the README refresh
  `eb38046ad`: README tables and notes, streaming notes, SYCL kernel notes,
  session history/remaining-work table, and this handoff. Logs:
  `/tmp/opencode/bench_fa_bias_pp*.{out,err}`, `ppl_fa_bias_*.{out,err}`,
  `comp_bias_*.{out,err}`, `build_fa_bias_final*.log`,
  `/tmp/opencode/readme_refresh_*.{out,err}`.

### Remaining compute-buffer options after the relbias work

1. Other Inkling fused-chain intermediates (`MIX`, `CONV`, `CTRL_NORM`,
   `CTRL_TAIL`) still allocate skipped buffers; extending the no-alloc hook
   may save ~0.1-0.2 GiB at ub1024 (medium effort).
2. Dense mask/rel_pos input copies (`self_rel_pos` + raw mask) scale with
   `n_kv * n_tokens`; at 65K/ub1024 `SYCL_Host compute` is 414.04 MiB (the
   dense inputs are roughly 64 + 32 MiB, plus SWA, at 16K). Device-side
   generation or shared input handling is the remaining reduction.
3. q4_0 FA TILE K/V F16 staging scratch is removed for the folded Inkling 2
   path by the native q4_0 TILE loader (`94de01247`); other TILE paths still
   stage F16. The chunked oneDNN path stages F16/q4_0/q8_0 chunks in fixed
   scratch (~29.2 MiB at defaults, `n_q=1024`) that overlaps the existing
   graph peak, so the 65K compute figure stays 660.16 MiB.
4. SYCL MoE compact expert-major buffers (~0.1-0.2 GiB estimated).
5. FA-fold TILE bias prefetch/cache and 3-head GQA grouping are done in
   `fa1803724` (pp1024 faster than disabled with unchanged memory); A/B checks
   at other sizes and deterministic logits equivalence remain open.

## Hybrid quantized KV perplexity (2026-12-16)

One-chunk PPL on the frozen 4000-byte excerpt `docs/development/ppl.txt`
(sha256 `8efc8b68eecaba3407a993eb6b77bbb6ea3991e83f54519c830d3081be56812d`),
`-c 256 --chunks 1 -ngl 99 --stream-weights --hybrid-decode-cpu -t 10`,
model `Inkling-2-Mini-UD-IQ1_S.gguf`:

| KV type | extra flags | PPL |
|---|---|---:|
| F16 | `-fa off` | `3.4485 +/- 0.61709` |
| F16 | `-fa on` | `3.6593 +/- 0.71963` |
| q4_0 | `-fa on -ctk q4_0 -ctv q4_0` | `3.7401 +/- 0.77308` |
| q8_0 | `-fa on -ctk q8_0 -ctv q8_0` | `3.7664 +/- 0.77029` |

These values are only comparable on this exact text and command; quantized V
requires `-fa on`. The table predates the per-token sink fix; the chunked FA
pass measured F16 `3.4375` and q4_0 `3.4775` in the same one-chunk shape
(`docs/development/inkling2-sycl-chunked-fa-design.md`). The q4_0 and q8_0
difference is inside the one-chunk uncertainty, and `-fa on` changes the
attention path relative to `-fa off`.
Earlier one-chunk PPL values from other builds differ by about 0.01-0.02
because of kernel rounding and one-chunk noise. Logs:
`/tmp/opencode/ppl_hybrid_f16_faon.*`, `ppl_hybrid_q4_0_faon.*`,
`ppl_hybrid_q8_0_faon.*` (and the earlier `ppl_hybrid_faoff.*`).

## Routing-skew discovery

A temporary debug log from the host MMID prepare step showed strong skew in
`expert_row_counts` on every layer. Typical numbers per layer at pp1024:

- small experts with 1-16 rows: 80-105 experts, 56-354 rows total;
- mid experts with 17-128 rows: 8-82 experts, 327-4431 rows total;
- big experts with >128 rows: 8-18 experts, 3425-7783 rows total;
- min 1-2 rows, max 466-1024 rows.

This means the old width gate (`N > 16` for the fused down route) excluded
nearly all tiny experts, and the max-N 128 gate excluded the big experts that
hold most rows. Tiny experts previously fell back to a full F16 weight temp
plus oneDNN for a handful of rows; tiny down and tiny gate_up are now fused.
The log is `~/.cache/llama-bins/logs/dist_dbg.log` and the debug run log is
`direct_dbg.log`; the debug print was removed from the checkpoint code.

## Measurements

The tinygroup snapshot (`~/.cache/llama-bins/tinygroup`), same host and ring,
`-fa off` (logs `logs/tinygroup_bench_r3.log`,
`logs/tinygroup_ppl.log`):

| test | result |
|---|---:|
| pp512, `-r 3` | `46.50 +/- 0.23` t/s |
| pp1024, `-r 3` | `57.68 +/- 0.18` t/s |
| pp512, `-r 3`, `-fa on` | `39.75 +/- 0.52` t/s |
| pp1024, `-r 3`, `-fa on` | `46.91 +/- 0.28` t/s |
| one-chunk PPL (`docs/development/ppl.txt`, `-c 256 --chunks 1`) | `3.4664 +/- 0.62357` |
| completion check (`tinygroup_completion.log`) | `The capital of France is Paris.` |
| `test-backend-ops test -o SOFT_MAX` | `214/214`, SYCL0 OK |

The tiny-expert grouped launch adds +4.5% against the previous checkpoint in
an alternating `-r 1` pp1024 pair: `56.89`/`57.00` t/s vs
`54.52`/`54.38` t/s (`logs/ab_tinygroup.txt`). The follow-up full README
refresh (`43cb3300c`) reran the complete `-r 3` table on the relinked
`eede54100` build (`logs/readme_off.log`, `readme_off_ub2048.log`,
`readme_on.log`, `readme_on_ub2048.log`): `-fa off` pp128/256/512/1024/2048/
`-ub 2048` `22.4`/`34.8`/`45.7`/`56.7`/`54.5`/`58.0` t/s and `-fa on`
`21.3`/`32.3`/`39.5`/`46.4`/`41.3`/`44.6` t/s. README carried those values
until the hybrid refresh (`070a90b73`). Against the previous README head at
`794a8fdd8` (`-r 3 -fa off` `39.1`/`49.5`, `-fa on` `34.6`/`42.5`), the
`eede54100` table was about +16.9% / +14.5% at pp512/pp1024 with `-fa off`
and +14.2% / +9.2% with `-fa on`. For completeness, the previous checkpoint binary
(`~/.cache/llama-bins/checkpoint`) measured pp512 `41.21 +/- 0.80`, pp1024
`53.03 +/- 0.19` (`-fa off -r 3`), PPL `3.4652`, and `SOFT_MAX` `214/214`
(`logs/checkpoint_bench_r3.log`).

Follow-up `38229340d` (built from the working tree before the commit, build
stamp `6c69fc8ab (12798)`; terminal runs, no new log files saved):

| test | result |
|---|---:|
| `-r 3 -fa off` pp512 | `46.67 +/- 0.13` t/s |
| `-r 3 -fa off` pp1024 | `58.38 +/- 0.58` t/s |
| one-chunk PPL (`docs/development/ppl.txt`, `-c 256 --chunks 1`) | `3.4464 +/- 0.61640` |
| `test-backend-ops test -o SOFT_MAX` | `214/214` |
| paired `-r 1` pp1024 vs old head | `+1.9%` to `+5.1%` across sessions |

The README full table was then refreshed at `070a90b73` (measurements at
`182b8b6ec`) with the hybrid `-r 3` rows including `tg32` and `tg128`; it was
refreshed again at `fa1803724` in `eb38046ad`. The `38229340d` measurements
above remain the historical pre-hybrid reference.

Useful earlier A/B in the same session before routing-skew fixes:
`row2` snapshot pp1024 `-r 1` `50.14` t/s against `quickwins` snapshot
`52.03` t/s (`ab_row2.log`, `ab_quickwins.log`). `-r 1` drifts 1-2 t/s
between sessions and single runs can drift more; compare alternating pairs
and report `-r 3`.

Intermediate measurements kept in the logs:

- `row2_pp1024_r3.log`: row 2 alone before later quick wins, `49.25 +/- 0.71`
  t/s (no clear win at that point, kept for traffic/architecture correctness).
- `row2b_pp1024_r1.log`: after F16 softmax store/mask vectorization, `49.68`.
- `row14_pp1024_r1.log`: `49.97`; `row16_pp1024_r1.log`: `50.60`;
  `row13_pp1024_r1.log`: `51.36`; `row13b_pp1024_r1.log`: `51.97`;
  `row13c_pp1024_r1.log`: `52.27` (RELBIAS tile/skip progression).
- `downsmall_pp1024_r1.log`: `53.83` (allow fused down N 1-16).
- `gateupsmall_pp1024_r1.log`: `54.32` (fuse tiny gate_up f32).
- `tinywg128_pp1024_r1.log`: `54.77` (128-thread tile for tiny).
- `row2` / `quickwins` snapshots and their logs are in the cache for paired
  A/B; logs are noisy, so re-run alternating pairs for decisions.

## Tried, reverted, or left out

- Native-exp/tanh fast math in SITU and CTRL_TAIL (`row15`): paired quick check
  was `52.25` vs `51.87`, but one-chunk PPL rose to `3.4827`; reverted to
  full-precision `sycl::tanh`/`sycl::exp`. Logs: `row15_pp1024_r1.log`,
  `ppl_candidate.log`.
- Exact MIX state-count template buckets 1..8: `52.11` vs `52.25` t/s,
  neutral and added many template instances; reverted (`row9_pp1024_r1.log`).
- Down fused max-N 256: `53.91` vs `54.32` t/s; max-N 1024: `49.53` t/s.
  Reverted; max-N stays 128 (`downbig_pp1024_r1.log`).
- Tiny tile with 64 threads: `54.26` t/s; 128 threads `54.77` t/s; using 128
  threads for all N `53.43` t/s. Only tiny `N <= 16` keeps 128 threads.
- Grouped mid-expert launch (17-128 rows, BN=32/WG=256 tiles) for down: paired
  pp1024 `-r 1` `57.48`/`57.93` vs tiny-only `57.38`/`57.91` t/s, neutral;
  reverted (`logs/ab_midgroup.txt`, `logs/midgroup_check.log`).
- Skip zero-padding packed-B stores and loads in the tiny grouped path: paired
  pp1024 `-r 3` `57.50`/`57.35` vs tiny-only `57.47`/`57.56` t/s, neutral;
  reverted (`logs/ab_bpad_r3.txt`).
- Direct down epilogue prototype (weighted accumulate into the final output
  from the fused tile, skipping the compact down buffer and epilogue):
  implemented and compiled, but never active because it required every active
  expert to have 17-128 rows. The routing skew has tiny and big experts in
  every layer. The prototype was removed from the checkpoint tree; a future
  hybrid would need to handle tiny and big experts separately.
- Dense K-slice (`ggml_sycl_dequantize_row_k_slice`) currently supports only
  IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S, not the dense Q8_0/K-quant/IQ3 types; not
  attempted.
- Dense weight F16 cache trial in `38229340d`: 1400 MiB persistent cache
  regressed pp1024 from `56.92` to `54.52` t/s (memory pressure); reverted.
- Compact gate_up F16 was assessed in `38229340d`: without an F16 GEMM
  destination the extra conversion pass makes traffic worse; left unchanged.
- GQA batched-call reduction and masked softmax exp skip are now done in
  `38229340d`; control norm+matmul fusion, FA oneDNN/SDPA rework,
  device-side MMID/MMQ-with-ids, compact gate_up SITU fusion, and compact down
  epilogue hybrid remain open.

## Audit item status

From the audit table given to the user:

| item | status in this checkpoint |
|---:|---|
| 1 host gate_up MMID per-expert loop | not attempted; XL, next big item |
| 2 plain SOFT_MAX -> KQV F16 | kept and active for Inkling `-fa off` |
| 3 F16 RELBIAS mask | kept; mask is F16 for `-fa off`; not fused into softmax |
| 4 gate_up F16 temp | tiny experts now fused f32; big/mid still oneDNN K-slice |
| 5 down SIMT re-decode | not attempted; max fused-N stays 128 |
| 6 down compact buffer/epilogue | direct prototype removed; compact buffer still used |
| 7 gate_up compact -> SITU | not attempted |
| 8 `-fa on` SDPA/TILE path | not attempted |
| 9 MIX exact state buckets | tried, neutral, reverted |
| 10 dense K-slice/tuning | dense weight F16 cache trial rejected in `38229340d`; dense K-slice types still unsupported |
| 11 GQA batched calls | kept in `38229340d`: one 4D broadcast oneDNN matmul for QK/AV |
| 12 control norm+matmul | not attempted |
| 13 RELBIAS tiling/mask skip | kept: KV_TILE 16, all-dropped skip, vector store, plus head-shared table loads in `38229340d` |
| 14 softmax width block size | kept: `ncols/4` sizing for wide `vec4` rows, plus masked `-inf` exp skip in `38229340d` |
| 15 SITU/CTRL fast math | tried, reverted because PPL rose |
| 16 per-expert gather launches | kept: one pre-gather per MMID |
| 17 router weight norm | not attempted |

Additional beyond-table fixes: tiny-N down/gate_up fused f32 route, 128-thread
tiny tile, and one grouped launch for all tiny experts of an MMID, driven by
the routing-skew finding.

S/M follow-up audit items in `38229340d`:

| S/M item | status in `38229340d` |
|---|---|
| byte-balanced chunked stream fill | kept |
| narrow 2/4/8/16 tiny-expert column buckets | kept |
| gate_up K-slice width gate | kept; default raised to >256 rows |
| dense K-slice/tuning | dense weight cache trial rejected; dense K-slice still open |
| GQA batched calls | kept; one 4D broadcast matmul for QK/AV |
| compact gate_up F16 | assessed net traffic worse; left unchanged |
| QK F32/softmax masked fast path | masked `-inf` exp skip kept; F16 QK not tried |
| RELBIAS table reload / work-item tiling | kept; one warp per (token, kv tile), shared table loads |

## Logs and artifacts

Cache root: `~/.cache/llama-bins/`.

- `baseline_sm/`: full `build-sycl/bin` snapshot of the old `6c69fc8ab` head,
  used for the `38229340d` paired A/B runs (`libggml-sycl.so.1.0.0`
  `c7766ef6781e3a8c79e3bcdbf56c807555899a61ed6ed8e3d8c8d144cf05a7f6`).
- `tinygroup/`: full `eede54100`-era `build-sycl/bin` copy, historical evidence
  (`libggml-sycl.so.1.0.0`
  `c7766ef6781e3a8c79e3bcdbf56c807555899a61ed6ed8e3d8c8d144cf05a7f6`,
  `llama-bench`
  `dda9c676a39a3aed9d2725b24aae01ebde6eecce718f4ab23531d92047b19a8c`).
- `checkpoint/`: previous working-tree snapshot before tiny-expert grouping.
- `row2/`: snapshot after only row 2 changes.
- `quickwins/`: snapshot after rows 2, 3, 13, 14, 16 before routing-skew
  changes and before fast-math revert.
- `checkpoint_uncommitted.patch`: historical diff of the `eede54100` working
  tree before commit; do not apply to the committed tree.
- `pre_direct.patch`: stale backup before the direct-epilogue experiment;
  do not apply.
- `logs/tinygroup_bench_r3.log`, `logs/tinygroup_bench_faon_r3.log`,
  `logs/tinygroup_ppl.log`, `logs/tinygroup_completion.log`,
  `logs/tinygroup_check_down.log`, `logs/ab_tinygroup.txt`: `eede54100`-era
  evidence. The `38229340d` screening runs were terminal-only; no new log files
  were saved.
- `/tmp/opencode/hybrid_*.log`: `569bcbee4` hybrid validation logs
  (`hybrid_pp512.log`, `hybrid_pp24.log`, `hybrid_tg128.log`,
  `hybrid_ppl.log`, `hybrid_completion3.log`).
- `/tmp/opencode/fa_f16.log`, `fa_quant2.log`, `fa_auto_q8.log`: hybrid FA
  and quantized-KV wiring/throughput logs. `kvu_q8.log` is a failed CLI flag
  attempt; `kvu_q8_server.log` is server startup only (no request/context
  logs, since context creation is lazy).
- `/tmp/opencode/bench_pp_hybrid.*`, `bench_ub_hybrid.*`,
  `bench_tg_hybrid.*`, `bench_tg128_hybrid.*`, `bench_tg32_fa_on.*`,
  `bench_tg32_fa_off.*`, `bench_tg128_fa_on.*`: old README hybrid benchmark
  logs (stdout table plus stderr memory blocks and wall times).
- `/tmp/opencode/readme_refresh_*.{out,err}`: README table refresh logs at
  `fa1803724`; `/tmp/opencode/readme2_*` at the q4_0 pass; and
  `/tmp/opencode/readme3_*` for the current `c88c42717` refresh.
- `/tmp/opencode/repro_pn.*`, `repro_nn.*`, `aff.*`, `fix_pn.*`, `fix_nn.*`,
  `fix_nn2.*`, `build_fix.log`, `build_stamp.log`: affinity-bug reproduction,
  fix validation, and rebuild logs.
- `/tmp/opencode/default_hybrid.*`, `lb_conflict*`,
  `test_arg_hybrid_default.out`, `build_hybrid_default.log`,
  `build_after_default_commit.log`: hybrid default-on validation and rebuild
  logs.
- `logs/ab_midgroup.txt`, `logs/ab_bpad_r3.txt`, `logs/midgroup_check.log`,
  `logs/bpad_check.log`: neutral experiments, reverted.
- `logs/checkpoint_bench_r3.log`, `logs/checkpoint_ppl.log`,
  `logs/checkpoint_softmax_tests.log`: previous checkpoint evidence.
- `logs/quick_completion.log`: completion check during the earlier pass.
- `logs/ab_row2.log`, `logs/ab_quickwins.log`: snapshot A/B evidence.
- `logs/dist_dbg.log`, `logs/direct_dbg.log`: routing-skew debug evidence.
- `logs/ppl_row2.log`, `logs/ppl_quickwins.log`,
  `logs/ppl_check_quickwins.log`, `logs/ppl_candidate.log`: PPL evidence.
- `logs/row2_pp1024_r3.log`, `row2b`, `row13`, `row13b`, `row13c`,
  `row14`, `row15`, `row16`, `row9`, `downsmall`, `gateupsmall`,
  `tinywg128`, `wg128all`, `downbig`, `direct_pp1024_r1.log`: experiment
  screens.
- `docs/development/ppl.txt`: frozen 4000-byte excerpt of
  `docs/development/inkling2-sycl.md` used for one-chunk PPL (previously kept
  at `~/.cache/llama-bins/ppl.txt` and `/tmp/opencode/ppl.txt`); keep it fixed
  so PPL stays comparable. The older `~/.cache/llama-bins/verify_prompt.txt`
  is the other prompt helper.

To run a snapshot binary, point `LD_LIBRARY_PATH` at the snapshot directory
because the binary RUNPATH points at the active build directory:

```sh
source /opt/intel/oneapi/setvars.sh
d=$HOME/.cache/llama-bins/quickwins
LD_LIBRARY_PATH=$d:$LD_LIBRARY_PATH "$d/llama-bench" \
  -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 1024 -n 0 -ngl 99 -r 1 -fa off
```

## Reproduction commands

```sh
source /opt/intel/oneapi/setvars.sh
cmake --build build-sycl -j2 --target llama-bench
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512,1024 -n 0 -ngl 99 -r 3 -fa off
build-sycl/bin/llama-perplexity -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -f docs/development/ppl.txt -c 256 --chunks 1 -ngl 99 -t 10 -fa off
build-sycl/bin/test-backend-ops test -o SOFT_MAX
```

Completion check (use `--no-conversation` to avoid chat-template errors):

```sh
build-sycl/bin/llama-completion --no-conversation \
  -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf -c 512 -ngl 99 -t 10 \
  -n 24 --temp 0 \
  --prompt "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>What is the capital of France?<|end_message|><|message_model|><|content_text|>"
```

Hybrid checks (all `-fa off`, one process at a time; hybrid is on by default
after `9f225d657`, so `--hybrid-decode-cpu` is optional in these commands):

```sh
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 \
  -t 10 -r 1 -fa off
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 0 -n 128 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 \
  -t 10 -r 1 -fa off
build-sycl/bin/llama-perplexity -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -f docs/development/ppl.txt -c 256 --chunks 1 -ngl 99 --stream-weights \
  --hybrid-decode-cpu -fa off -t 10
build-sycl/bin/llama-completion --no-conversation \
  -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf -c 512 -ngl 99 \
  --stream-weights --hybrid-decode-cpu -t 10 -n 24 --temp 0 -fa off \
  --no-warmup \
  --prompt "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>What is the capital of France?<|end_message|><|message_model|><|content_text|>"
```

Hybrid logs from the validation runs are in `/tmp/opencode/hybrid_*.log`
(`hybrid_pp512.log`, `hybrid_pp24.log`, `hybrid_tg128.log`, `hybrid_ppl.log`,
`hybrid_completion3.log`).

Hybrid README benchmark commands (separate prefill/decode and separate FA
settings; run one process at a time):

```sh
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 128,256,512,1024,2048 -n 0 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -r 3 -fa off
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 128,256,512,1024,2048 -n 0 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -r 3 -fa on
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 2048 -n 0 -ub 2048 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -r 3 -fa off
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 2048 -n 0 -ub 2048 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -r 3 -fa on
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 0 -n 32,128 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -r 3 -fa off
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 0 -n 32,128 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 -r 3 -fa on
```

Hybrid FA/quantized wiring smoke checks:

```sh
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 0 -n 0 -pg 128,1 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 \
  -r 1 -fa on -ctk q8_0,q4_0 -ctv q8_0,q4_0 --no-warmup
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 0 -n 0 -pg 64,1 -ngl 99 --stream-weights 1 --hybrid-decode-cpu 1 \
  -r 1 -fa auto -ctk q8_0 -ctv q8_0 --no-warmup
build-sycl/bin/test-arg-parser
build-sycl/bin/test-chat
```

Note: `-fa auto` is the default; `-fa on` was forced in the README tables.
Server requests default to `kv_unified=true` when `n_parallel` is auto; test
that quantized-KV/FA fallback path explicitly before relying on it.

Runtime precautions:

- Run only one model process at a time; concurrent/heavy runs have OOMed on
  this 7.5 GiB host.
- Check `cpu0` scaling max before trusting a slow run; a 400 MHz CPU0 cap
  earlier produced 22-23.5 t/s. `intel_pstate` max_perf_pct 100 and
  performance profile are expected. OpenMP placement restores the main
  thread affinity after each graph compute as of `718c96ecf`.
- GPU starts near 1.2 GHz / 12-13 W and settles near 1.0 GHz / 8 W at PL1;
  longer pp2048 runs are the most sustained. Use `-r 3` and alternating pairs.
- Do not run `git push` or open a PR. Commit only when the user explicitly asks;
  nothing was pushed for this checkpoint.

## Next steps after restart

1. The earlier committed passes have their validation below: completion
   answered `The capital of France is Paris.` (`tinygroup_completion.log`),
   `SOFT_MAX` tests are `214/214`, the p32 down check has `rms_rel=4.6e-7`,
   the follow-up README refresh reran pp128-2048 plus `-ub 2048` with both FA
   modes at `eede54100` (logs `readme_*.log`), and `38229340d` measured
   one-chunk PPL `3.4464 +/- 0.61640` plus `-r 3 -fa off` pp512/pp1024
   `46.67`/`58.38` t/s. The hybrid pass (`569bcbee4`, binary linked before the
   commit with build stamp `f58161f53 (12800)`) passed pp512 `46.23`,
   tg128 `3.68`, one-chunk PPL `3.4515 +/- 0.61841`, and the completion check
   with the manual Inkling template prompt. The chunked FA pass validation is
   below; its remaining checks are in item 7.
2. README carries the refreshed hybrid `-r 3` tables from `c88c42717`
   (FA on/q4_0 at build stamp `94de01247 (12834)`, FA off unchanged from the
   `d41ffe56a` refresh, including `tg32`/`tg128`); the older `fa1803724`,
   `182b8b6ec`, `070a90b73`, `eede54100`, and `38229340d` measurements are
   retained as history in the session doc and the old refresh sections above.
3. The optimization pass is committed as `eede54100` and the S/M follow-up as
   `38229340d`. If continuing, the best next targets are:
   - big down experts (>128 rows) still use oneDNN F16 temp;
   - big/mid gate_up experts use K-slice above 256 rows and compact gate_up/down
     buffers are still F32 and unfused;
   - host gate_up MMID / device-side MMID or MMQ-with-ids (XL);
   - generic `-fa on` paths outside the chunked Inkling 2 gate (oneDNN SDPA
     still rejects sinks and per-head masks; decode/short queries stay TILE/VEC);
   - remaining dense K-slice/control/attention/compact-buffer items.
4. If a future experiment regresses, revert only that experiment; use
   `c88c42717` (latest code commit; prior code commits `94de01247`,
   `fa1803724`, `4136ae894`, `0d4dfd9f0`, `6caa0b1c9`, `9f225d657`,
   `718c96ecf`, and `182b8b6ec`, with docs `eb38046ad`, `d41ffe56a`,
   `5be73d458`, `3f6b0b0fd`, `26c335580`, `cca40d516`, and `070a90b73`
   below; earlier `3ab9625fa`) rather than applying the historical
   `checkpoint_uncommitted.patch`.
5. Hybrid pass next targets:
   - the current README `tg32`/`tg128` rows are from combined `-p 0 -n 32,128`
     runs in `c88c42717` (FA on/q4_0) and the `d41ffe56a` refresh (FA off); no
     separate CPU-only decode baseline was added;
   - add logits comparisons and other-text PPL for quantized KV
     (`q4_0`/`q8_0`), and test `kv_unified` + quantized KV fallback (server
     default); llama-cli multi-turn decode -> prefill works, including
     quantized KV;
   - recover CPU decode speed by shrinking or releasing the pinned ring during
     decode (`LLAMA_STREAM_CACHE_DEPTH=1`, smaller `LLAMA_STREAM_CACHE_MIB`, or
     a free/recreate path);
   - test multi-sequence decode with the server or a parallel client; it now
     maps to the decode phase (`n_tokens > n_seqs_unq` is prefill);
   - run a full `test-backend-ops` after marking `SYCL0_shared` host-accessible;
   - consider caching the graph topology across phase switches if the rebuild
     becomes measurable;
   - fix the noisy fit `no_alloc` warning if desired;
   - the existing next optimization targets after `38229340d` remain open:
     big down experts, big/mid gate_up, compact buffers, device-side MMID,
     generic `-fa on`, dense K-slice/control/attention.
6. Relbias FA-fold (`4136ae894`, throughput fix `fa1803724`) next steps:
   - pp1024 is fixed and committed as `fa1803724`; its README tables were
     recorded in `eb38046ad`, later superseded by the chunked FA tables;
   - run pp256/512/2048 A/B against `GGML_SYCL_INKLING2_FA_BIAS=0` next;
   - run deterministic logits-level comparison / other-text PPL; one greedy
     completion A/B diverged after several tokens while PPL ranges overlapped.
7. Chunked oneDNN FA (`c88c42717`) next steps:
   - run full paired logits/max-abs checks and deterministic greedy completion
     or multi-turn `llama-cli --jinja` against `-fa off` and TILE; the pass has
     only first-64-output diagnostics, aggregate PPL, and a debug dispatch
     trace (`/tmp/opencode/ppl64_lv5.err` logged `ONEDNN_CHUNKED` for 48 calls);
   - compare a multi-chunk PPL against a reference; `--chunks 2` only completed;
   - run model-level q8_0 PPL/quality (backend `sinks_2d=1` covers q8_0);
   - optional scope left: F16 KV direct-binding, per-head mask chunk scanning,
     and the strided interleaved C output test.

## Chunked oneDNN FA pass (2026-12-19, committed as `c88c42717`; base `94de01247`)

Implemented the item 2 design in `docs/development/inkling2-sycl-chunked-fa-design.md`:

- Phase 0 per-token sinks: `fattn_sink_value` + sink strides in `fattn-common.hpp`; fixed `fattn-tile.hpp` and `fattn-vec.hpp` token/stream indexing, the CPU `flash_attn_ext` reference, and the softmax op for flat stream-major sinks. Added `sinks_2d=1` backend tests (including H=1 multi-stream, broadcast-stream, and flat stream-major cases); sink shapes are validated in `add_sinks`/SYCL dispatch and DPAS rejects non-1-D sinks.
- Phase 1 `fattn-onednn-chunked.{hpp,cpp}`: pack Q, stage F16/q4_0/q8_0 KV chunks into head-major contiguous F16 (accepting interleaved or head-major input strides), `gemm_gqa` KQ/PV, fused folded relbias / per-token sinks / online softmax, accumulate partial output directly into `dst` (no `O_accum_f32`) and divide on the last active chunk. Env knobs: `GGML_SYCL_FA_ONEDNN_CHUNKED` (default 1), `GGML_SYCL_FA_CHUNK_KV` (default 512, clamped/rounded to 32), `GGML_SYCL_FA_CHUNK_Q` (default 256, clamped 1..1024). `ggml_sycl_fattn_get_extra` reserves ~29.2 MiB of scratch at defaults and `n_q=1024` and skips full-context TILE/oneDNN K/V staging when chunked dispatch applies; `needs_sync`/`uses_onednn` disable SYCL graph capture for the chunked path. Actual dispatch gate is listed in the design doc: `Q >= 32`, `D == 128`, single stream, `rep <= 8`, F16/q4_0/q8_0 KV, no softcap/ALiBi, one of folded relbias/sinks/per-head F16 mask.
- Phase 2 `scan_mask_chunks_kernel` + host active-table cache (up to 32 entries) in `ggml_backend_sycl_context`; generation increments and the cache clears at the start of every split graph compute in `ggml_backend_sycl_graph_compute_impl`. Non-broadcast per-head masks skip table usage.
- Phase 3 q8_0 staging included (exercised by the backend test; model PPL covers F16/q4_0 only); strided interleaved C output experiment was not run or adopted.
- Latent sparse FA interaction (see `docs/development/inkling2-sycl-fattn-sparse-report.md`): `fattn-sparse` re-dispatches `dst_g` with chunked FA still allowed. It cannot combine with chunked FA today on any model (`GGML_SYCL_SPARSE_FA` defaults to 0, sparse requires `Q->ne[1] == 1`, chunked requires `Q->ne[1] >= 32`, and no model both sets `n_kv_max` and uses folded `src[6]` relbias). If sparse FA gains multi-token `Q->ne[1] >= 32` support, pass `allow_chunked = false` on the sparse re-dispatch to avoid alloc-vs-compute scratch mismatch and mask-cache aliasing; rejecting `op_params[4] != 0` alone does not close it because `dst_g` clears `op_params[4]`.

Validation (sequential runs on the `c88c42717` pass; measurement build reported `94de01247 (12834)`):

- `test-backend-ops test -o FLASH_ATTN_EXT -b SYCL0 -p 'sinks_2d=1'`: 10/10, also with `GGML_SYCL_FA_CHUNK_KV=96`; `CHUNK_Q=128 + CHUNK_KV=128` 1024-token test passed. The `sinks_2d=1` cases cover F16 (including `nb=1024` multi-Q-tile), q4_0 (including `kv=768` multi-KV-chunk), q8_0, non-chunked TILE/VEC shapes, H=1 multi-stream, broadcast-stream 2-D sinks, and flat stream-major sinks.
- Folded / non-folded chunked vs TILE `pp1024` first-64-float diagnostics: relative RMS `0.00015-0.0013` (max abs `0.003`); logs show `ONEDNN_CHUNKED` and `TILE` dispatch.
- One-chunk PPL (chunked enabled vs TILE with `GGML_SYCL_FA_ONEDNN_CHUNKED=0`): F16 `-fa on` chunked `3.4375` vs TILE `3.4403`; q4_0 chunked `3.4775` vs TILE `3.4633` (pre-fix `3.6593`/`3.8178`). The PPL logs do not capture the dispatch line; a separate `GGML_SYCL_MKL_FA_DEBUG=1 -lv 5` q4_0 PPL at `-c 64 --chunks 1 -b 64` logged `ONEDNN_CHUNKED` for all 48 calls (`/tmp/opencode/ppl64_lv5.err`). Multi-chunk PPL (`--chunks 2 -c 256`, F16, default batch `n_seq=2`): `-fa on` `[1]3.4334,[2]6.5369` vs `-fa off` `[1]3.4694,[2]6.5805`.
- Hybrid `-r 3` refresh at build `94de01247 (12834)`: q4_0 `-fa on` pp512/1024/2048 and pp2048 `-ub 2048` `47.32`/`57.66`/`56.21`/`63.28` t/s (pp4096 r1 `54.36`); F16 `-fa on` `46.00`/`55.77`/`56.88`/`64.61` t/s. Old q4_0 baseline `41.6/48.4/42.2/46.8`; F16 baseline `41.0/47.6/41.1/44.8`; F16 `-fa off` `48.6/58.7/57.2/62.3`.
- 65K q4_0 memory: `SYCL0 compute` `660.16` MiB, `SYCL_Host compute` `414.04` MiB, total `10362.49` MiB (unchanged). 65K q8_0 memory: `SYCL0 compute` `660.16` MiB, `SYCL0_shared context` `2487.11` MiB, total `10954.49` MiB (no full K/V staging scratch).
- Multi-ubatch PPL on `docs/development/inkling2-streaming.md` (`-c 2048 --chunks 1 -b 2048 -ub 1024`, F16): `-fa on` `6.2784` vs `-fa off` `6.2774`.
- Multi-turn `llama-cli --jinja -fa on --temp 0` completed two user turns and `/exit` with coherent reasoning/output (`/tmp/opencode/verify_mt_faon.out`).
- Not validated in this pass: full paired logits/max-abs comparison or deterministic greedy A/B against `-fa off`, other-text PPL, or q8_0 model PPL. These, plus F16 KV direct-binding, strided C output, and per-head mask chunk scanning, remain open.
- Logs: `/tmp/opencode/chunk_ppl_*`, `/tmp/opencode/ppl64_lv5.err`, `/tmp/opencode/chunk_pp1024_*`, `/tmp/opencode/chunk_pp2048_*`, `/tmp/opencode/chunk_pp4096_*`, `/tmp/opencode/mem65_chunk.err`, `/tmp/opencode/mem65_q8_after.err`, `/tmp/opencode/diag_*`, `/tmp/opencode/test_s2d_all*`, `/tmp/opencode/readme3_*`, `/tmp/opencode/build_final1.log`, `/tmp/opencode/verify_mc_*`, `/tmp/opencode/verify_ub_*`, `/tmp/opencode/verify_mt_*`.

## Prefill opts #3/#4/#5 (2026-12-20)

Implemented from `docs/development/inkling2-sycl-prefill-opts-3-4-5.md`:

- #4 `fattn-onednn-chunked.cpp`: matching K/V types use a fused pair staging kernel; q4_0/q8_0 decode one full 32-element block per work-item and F16 copies both tensors in one launch. Mixed KV types keep separate launches.
- #3 `common.hpp` and `ggml-sycl.cpp`: `f16_cache` normalizes reshape/view keys to the base tensor and exposes `find()` for a non-inserting lookup. Host prefill `gate_up` pre-converts F32 `src1` to F16 in `prepare()` before the CPU counting sort, after the compact buffers are allocated so the VMM pool stays LIFO; a cache hit skips the conversion.
- #5 `ggml-sycl.cpp` and `docs/backend/SYCL.md`: host MMID per-expert `N` padding behind `GGML_SYCL_MMID_PAD_N` (default 16; 0 disables, 32 allowed). Non-tiny experts run in increasing offset order, padded writes may overlap later experts, tiny experts run last, and `src1_expert`/`dst_contiguous` reserve a 32-row tail with zeroed source rows. Runs only with oneDNN optimized GEMM, and K-slice threshold flips are avoided.

Validation:

- `test-backend-ops test -o FLASH_ATTN_EXT -b SYCL0 -p 'sinks_2d=1'`: 10/10 at default and `GGML_SYCL_FA_CHUNK_KV=96`; covers the fused pair staging for F16/q4_0/q8_0 and `kv=768`.
- `test-backend-ops test -o MUL_MAT_ID -b SYCL0 -p 'type_a=q4_0,type_b=f32,n_mats=4,n_used=2,b=0,m=512,n=129'`: 1/1. The full `MUL_MAT_ID` suite aborts at the pre-existing F8_E4M3 test (`convert.cpp:877 unsupported data type=f8_e4m3`); it also aborts with `GGML_SYCL_MMID_PAD_N=0`, and all cases before it passed.
- One-chunk PPL (`ppl.txt`, `-c 256 --chunks 1`, `-fa on -ctk q4_0 -ctv q4_0`): `PAD_N=0` `3.4848`, `16` `3.4873`, `32` `3.4917`.
- Paired `llama-bench -r 2` (q4_0 `-fa on`, hybrid): `PAD_N=0` pp512/1024 `47.39/56.62`, `16` `47.49/57.21`, `32` `46.93/57.83` t/s.
- 65K q4_0 memory unchanged: `SYCL0 compute` `660.16` MiB, total `10362.49` MiB.
- Logs: `/tmp/opencode/opts345_*`.

## Dense decode buffering (2026-12-20)

Added `llama_context_params.dense_buffering` (`--dense-buffering <0|1>` in common tools and `llama-bench`, `--no-dense-buffering` in common tools; default 0). It requires `hybrid_decode_cpu` and is disabled with a warning if hybrid is disabled. During decode, the dense layer weights and the output head (655 tensors, 931.63 MiB; token embedding and experts excluded) live in an explicit CPU buffer filled from the model file with direct I/O when available. The buffer is allocated on decode-phase entry and kept across all decode ubatches and consecutive decode calls; on switching to prefill, the tensors are restored to their mmap pointers and the explicit buffer is freed; the prefill ring is unchanged and not freed. The ordinary host buffer is not part of `llama_get_memory_breakdown()`. `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-cparams.h`, `include/llama.h`, common params/args, `llama-bench`, and `test-arg-parser` were updated; `docs/development/inkling2-streaming.md`, `docs/development/inkling2-sycl.md`, and `README.md` document the flag.

Validation:

- `test-arg-parser`: all tests OK (default 0, parse 1, `--no-dense-buffering`, invalid value 2, requires hybrid).
- One-chunk `llama-perplexity` with `-c 16 --chunks 1 -b 16 -ub 1` (single-token ubatches force the decode phase): `DENSE=0` `[1]9.1431`, `DENSE=1` `[1]9.1431`; logs show allocate 931.63 MiB direct fill and release.
- `llama-bench` quick decode runs (`-fa on -ctk q4_0 -ctv q4_0`, hybrid, `-r 1`): `tg8` `2.04` vs dense buffering `2.48` t/s, `tg16` `2.31` vs `2.85` t/s, `tg32` dense buffering `3.56` t/s. Host was noisy; one early `tg32` run at `0.04` was discarded.
- Logs: `/tmp/opencode/dense_*`.

## Decode expert prefetch (2026-12-20)

`GGML_CPU_MMID_PREFETCH` (default 1; 0 disables) adds a small `MADV_WILLNEED` readahead pass in the CPU `MUL_MAT_ID` op. When the op starts, thread 0 reads the router IDs, deduplicates them when `n_expert <= 256`, and queues page-aligned readahead over the selected expert slices of `src0` (`src0->data + id*nb[2]`). It only handles mapped host weights and ignores `madvise` failures; non-POSIX platforms skip it. The op prefetches its own tensor only, so `gate_up` wakes right after the router and `down` wakes at its own matmul; the call returns without waiting for the pages. Implemented in `ggml/src/ggml-cpu/ggml-cpu.c`; documented in `docs/development/inkling2-streaming.md`.

Validation:

- One-chunk `llama-perplexity` with `-c 16 --chunks 1 -b 16 -ub 1` (decode-phase ubatches): `[1]9.1431`, unchanged.
- Quick `llama-bench` `tg8` checks (`-fa on -ctk q4_0 -ctv q4_0`, hybrid, `-r 2`): prefetch off `2.49`/`2.79` t/s, on `3.95`/`4.13` t/s in both run orders (host noisy: stddev `0.3-1.2`).
- Logs: `/tmp/opencode/prefetch_*`.

### Decode I/O ceiling and speculative decoding note

Documented in `docs/development/inkling2-streaming.md`: decode requests roughly
0.65-0.8 GiB of expert bytes per token, so ~4 t/s is already ~2.5-3.2 GiB/s and
close to the measured NVMe direct-read rate and the ~3.5 GB/s Gen3 ceiling.
Remaining pure-decode gains are incremental (cache/hot-expert retention, reused
ring cache, prefetching `down` during `gate_up`, deeper I/O queueing, shared
experts across batched sequences). Small MTP/speculative verification batches
(up to 8 tokens per sequence) now use the CPU decode path; batches above 8
tokens per sequence are still classified PREFILL and stream whole layers with
all 128 experts (~12.4 GiB per pass with the loop). See the threshold section
below.

## Hybrid prefill threshold and Inkling 2 DSpark backport (2026-12-20)

`ubatch_phase()` now classifies prefill only when `n_tokens > 8 * n_seqs_unq`
(was `n_tokens > n_seqs_unq`). Batches with up to 8 tokens per unique
sequence stay on the CPU decode path; this covers parallel decode, short
prompts, and the Inkling 2 DSpark verification block (block size 8).

Also cherry-picked from upstream `master` onto `decode-optimizations`:

- `d190a2518` `feat: Inkling 2 DSpark support (#32218)`
- `bcf6acb72` `spec : drop the draft sampler for Markov-context DSpark drafts and the draw chain for greedy ones (#34340)`
- `090407de5` `llama : check draft devices for DFlash feature buffer access (#35226)`

Validation:

- `llama-bench -p 8 -n 0 --dense-buffering 1 -v`: dense buffer acquired, proving 8 tokens/seq uses the decode phase.
- `llama-bench -p 16 -n 0 --dense-buffering 1 -v`: no dense buffer acquire, prefill phase; pp16 completed at `3.33` t/s (load was slow on the busy host).
- Draft model load with the backported code reaches `DFlash extract_layers = [5, 23, 41, 48]` and `DFlash with DSpark markov head (rank = 256)`; standalone context creation still requires `ctx_other` as expected.
- DSpark service/hybrid notes: target verification with `--spec-draft-n-max 3` is 4 tokens/seq (sampled + 3 drafts), so it uses CPU decode. With hybrid decode CPU set `LLAMA_DFLASH_DEV=0`; the device feature buffer crashed in CPU `ggml_compute_forward_set_rows` on small batches. The drafter model inherits `stream_weights` (242 MiB `CPU_Mapped`), so default GPU offload added host/device copy overhead: draft call 598 ms, generation 0.86 t/s. `--spec-draft-ngl 0` kept the drafter on CPU: 281 ms draft call, 2.08 t/s in the short prompt test (acceptance 3/9). The user service was updated to use `-md .../dspark-Paretrix-Balanced.gguf --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-p-min 0 --spec-draft-ngl 0 --dense-buffering 0` plus `Environment=LLAMA_DFLASH_DEV=0`; it remains disabled/inactive.
- Server checkpoint splitting: prompt fill leaves `4 + n_ubatch` and the final 4 tokens for checkpoints and splits at user-message starts, producing small tail ubatches (e.g. 1 token and 4 tokens for a 1606-token prompt); log `n_tokens` is cumulative processed prompt tokens and `progress` rounds to 2 decimals, so 1601 logs as 1.00 before the last 4 tokens. The 1-token tail runs the CPU decode phase; the threshold 8 keeps the following 4-token tail on CPU too.
- Logs: `/tmp/opencode/thresh_*`, `/tmp/opencode/draft_load_fork.*`, `/tmp/opencode/spec_server2.*`, `/tmp/opencode/spec_server3.*`.
