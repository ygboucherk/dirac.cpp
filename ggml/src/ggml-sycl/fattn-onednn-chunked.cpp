#include "fattn-onednn-chunked.hpp"

#if GGML_SYCL_DNNL

#include "fattn-common.hpp"
#include "gemm.hpp"

#include <algorithm>
#include <cstring>

namespace {

constexpr int FA_CHUNK_WG = 128;
constexpr int FA_CHUNK_SUBGROUP = 32;
constexpr int FA_CHUNK_MAX_REP = 8;
constexpr int FA_CHUNK_MAX_N_REL = 64;

struct fa_chunk_args {
    int Hkv;
    int rep;
    int n_q;
    int q_rows;
    int q0;
    int kv0;
    int this_chunk;
    int mask_heads;
    int folded;
    int folded16;
    int has_mask;
    int is_first;
    int64_t mask_s1;
    int64_t mask_s2;
    const float * KQ;
    sycl::half * S;
    float * row_max;
    float * row_sum;
    float * rescale;
    const float * sinks;
    const sycl::half * mask;
    ggml_sycl_fattn_bias bias;
};

static __dpct_inline__ float fa_chunk_dot4(const sycl::float4 & a, const sycl::float4 & b) {
    return a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w();
}

static __dpct_inline__ float fa_chunk_warp_max(float v) {
    return warp_reduce_max<FA_CHUNK_SUBGROUP>(v);
}

static __dpct_inline__ float fa_chunk_warp_sum(float v) {
    return warp_reduce_sum<FA_CHUNK_SUBGROUP>(v);
}

static __dpct_inline__ float fa_chunk_block_max(float v, float * red, int tid, const sycl::nd_item<1> & item) {
    v = fa_chunk_warp_max(v);
    if ((tid & (FA_CHUNK_SUBGROUP - 1)) == 0) {
        red[tid / FA_CHUNK_SUBGROUP] = v;
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (tid < FA_CHUNK_SUBGROUP) {
        float x = -INFINITY;
        if (tid < FA_CHUNK_WG / FA_CHUNK_SUBGROUP) {
            x = red[tid];
        }
        x = fa_chunk_warp_max(x);
        if (tid == 0) {
            red[0] = x;
        }
    }
    item.barrier(sycl::access::fence_space::local_space);
    return red[0];
}

static __dpct_inline__ float fa_chunk_block_sum(float v, float * red, int tid, const sycl::nd_item<1> & item) {
    v = fa_chunk_warp_sum(v);
    if ((tid & (FA_CHUNK_SUBGROUP - 1)) == 0) {
        red[tid / FA_CHUNK_SUBGROUP] = v;
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (tid < FA_CHUNK_SUBGROUP) {
        float x = 0.0f;
        if (tid < FA_CHUNK_WG / FA_CHUNK_SUBGROUP) {
            x = red[tid];
        }
        x = fa_chunk_warp_sum(x);
        if (tid == 0) {
            red[0] = x;
        }
    }
    item.barrier(sycl::access::fence_space::local_space);
    return red[0];
}

static void pack_q_kernel(sycl::queue * stream, const char * Q, int64_t nb1, int64_t nb2,
                          int H, int n_q, int D, float scale, sycl::half * out) {
    const int nvec = D / 4;
    const size_t total = (size_t) H * n_q * nvec;
    stream->parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const size_t idx = id[0];
        const int v = (int) (idx % nvec);
        const size_t rem = idx / nvec;
        const int t = (int) (rem % n_q);
        const int h = (int) (rem / n_q);
        const float * src = (const float *) (Q + (int64_t) t * nb1 + (int64_t) h * nb2) + v * 4;
        sycl::half * dst = out + ((int64_t) h * n_q + t) * D + v * 4;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            dst[l] = sycl::half(src[l] * scale);
        }
    });
}

static __dpct_inline__ void stage_decode_q4_0_block(const block_q4_0 * blk, sycl::half * out) {
    const uint16_t * q = reinterpret_cast<const uint16_t *>(blk->qs);
#ifdef GGML_SYCL_F16
    const sycl::half d = blk->d;
    const sycl::half2 d2(d, d);
    const sycl::half2 h8(sycl::half(8.0f), sycl::half(8.0f));
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const uint16_t qq = q[l];
        const uint8_t lo0 = qq & 0xF;
        const uint8_t lo1 = (qq >> 8) & 0xF;
        const uint8_t hi0 = (qq >> 4) & 0xF;
        const uint8_t hi1 = (qq >> 12) & 0xF;
        reinterpret_cast<sycl::half2 *>(out)[l] =
            (sycl::half2(sycl::half((float) lo0), sycl::half((float) lo1)) - h8) * d2;
        reinterpret_cast<sycl::half2 *>(out + 16)[l] =
            (sycl::half2(sycl::half((float) hi0), sycl::half((float) hi1)) - h8) * d2;
    }
#else
    const float d = sycl::vec<sycl::half, 1>(blk->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0];
    const float dm = -8.0f * d;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const uint16_t qq = q[l];
        out[2 * l + 0]      = sycl::half(d * (float) (qq & 0xF) + dm);
        out[2 * l + 1]      = sycl::half(d * (float) ((qq >> 8) & 0xF) + dm);
        out[16 + 2 * l + 0] = sycl::half(d * (float) ((qq >> 4) & 0xF) + dm);
        out[16 + 2 * l + 1] = sycl::half(d * (float) ((qq >> 12) & 0xF) + dm);
    }
#endif
}

static __dpct_inline__ void stage_decode_q8_0_block(const block_q8_0 * blk, sycl::half * out) {
    const float d = sycl::vec<sycl::half, 1>(blk->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0];
    const int8_t * q = (const int8_t *) blk->qs;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        out[l] = sycl::half(d * (float) q[l]);
    }
}

template <int TYPE> // 0 = F16, 1 = Q4_0, 2 = Q8_0
static void stage_kv_kernel(sycl::queue * stream, const char * src, int64_t nb1, int64_t nb2,
                            int Hkv, int D, int kv0, int this_chunk, sycl::half * dst) {
    if constexpr (TYPE == 0) {
        const int chunks = D / 8;
        const size_t total = (size_t) Hkv * this_chunk * chunks;
        stream->parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t idx = id[0];
            const int j = (int) (idx % chunks) * 8;
            const size_t rem = idx / chunks;
            const int kv = (int) (rem % this_chunk);
            const int h = (int) (rem / this_chunk);
            const char * row = src + (int64_t) h * nb2 + (int64_t) (kv0 + kv) * nb1;
            const sycl::half * s = (const sycl::half *) row;
            sycl::half * out = dst + ((int64_t) h * this_chunk + kv) * D + j;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                out[l] = s[j + l];
            }
        });
    } else {
        constexpr int QK = TYPE == 1 ? QK4_0 : QK8_0;
        const int n_blk = D / QK;
        const size_t total = (size_t) Hkv * this_chunk * n_blk;
        stream->parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t idx = id[0];
            const int blk_in_row = (int) (idx % n_blk);
            const size_t rem = idx / n_blk;
            const int kv = (int) (rem % this_chunk);
            const int h = (int) (rem / this_chunk);
            const char * row = src + (int64_t) h * nb2 + (int64_t) (kv0 + kv) * nb1;
            sycl::half * out = dst + ((int64_t) h * this_chunk + kv) * D + blk_in_row * QK;
            if constexpr (TYPE == 1) {
                const block_q4_0 * blk = reinterpret_cast<const block_q4_0 *>(row) + blk_in_row;
                stage_decode_q4_0_block(blk, out);
            } else {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(row) + blk_in_row;
                stage_decode_q8_0_block(blk, out);
            }
        });
    }
}

template <int TYPE> // 0 = F16, 1 = Q4_0, 2 = Q8_0
static void stage_kv_pair_kernel(sycl::queue * stream,
                                 const char * src_k, int64_t nb1_k, int64_t nb2_k,
                                 const char * src_v, int64_t nb1_v, int64_t nb2_v,
                                 int Hkv, int D, int kv0, int this_chunk,
                                 sycl::half * dst_k, sycl::half * dst_v) {
    if constexpr (TYPE == 0) {
        const int chunks = D / 8;
        const size_t half = (size_t) Hkv * this_chunk * chunks;
        stream->parallel_for(sycl::range<1>(2 * half), [=](sycl::id<1> id) {
            size_t idx = id[0];
            const bool is_v = idx >= half;
            if (is_v) {
                idx -= half;
            }
            const int j = (int) (idx % chunks) * 8;
            const size_t rem = idx / chunks;
            const int kv = (int) (rem % this_chunk);
            const int h = (int) (rem / this_chunk);
            const char * row = is_v
                ? src_v + (int64_t) h * nb2_v + (int64_t) (kv0 + kv) * nb1_v
                : src_k + (int64_t) h * nb2_k + (int64_t) (kv0 + kv) * nb1_k;
            const sycl::half * s = (const sycl::half *) row;
            sycl::half * out = (is_v ? dst_v : dst_k) + ((int64_t) h * this_chunk + kv) * D + j;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                out[l] = s[j + l];
            }
        });
    } else {
        constexpr int QK = TYPE == 1 ? QK4_0 : QK8_0;
        const int n_blk = D / QK;
        const size_t half = (size_t) Hkv * this_chunk * n_blk;
        stream->parallel_for(sycl::range<1>(2 * half), [=](sycl::id<1> id) {
            size_t idx = id[0];
            const bool is_v = idx >= half;
            if (is_v) {
                idx -= half;
            }
            const int blk_in_row = (int) (idx % n_blk);
            const size_t rem = idx / n_blk;
            const int kv = (int) (rem % this_chunk);
            const int h = (int) (rem / this_chunk);
            const char * row = is_v
                ? src_v + (int64_t) h * nb2_v + (int64_t) (kv0 + kv) * nb1_v
                : src_k + (int64_t) h * nb2_k + (int64_t) (kv0 + kv) * nb1_k;
            sycl::half * out = (is_v ? dst_v : dst_k) + ((int64_t) h * this_chunk + kv) * D + blk_in_row * QK;
            if constexpr (TYPE == 1) {
                const block_q4_0 * blk = reinterpret_cast<const block_q4_0 *>(row) + blk_in_row;
                stage_decode_q4_0_block(blk, out);
            } else {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(row) + blk_in_row;
                stage_decode_q8_0_block(blk, out);
            }
        });
    }
}

static void stage_kv(sycl::queue * stream, const ggml_tensor * t, int64_t kv0, int this_chunk, sycl::half * dst) {
    const int Hkv = (int) t->ne[2];
    const int D = (int) t->ne[0];
    const int64_t nb1 = (int64_t) t->nb[1];
    const int64_t nb2 = (int64_t) t->nb[2];
    const char * src = (const char *) t->data;
    switch (t->type) {
        case GGML_TYPE_F16:
            stage_kv_kernel<0>(stream, src, nb1, nb2, Hkv, D, (int) kv0, this_chunk, dst);
            break;
        case GGML_TYPE_Q4_0:
            stage_kv_kernel<1>(stream, src, nb1, nb2, Hkv, D, (int) kv0, this_chunk, dst);
            break;
        case GGML_TYPE_Q8_0:
            stage_kv_kernel<2>(stream, src, nb1, nb2, Hkv, D, (int) kv0, this_chunk, dst);
            break;
        default:
            GGML_ABORT("chunked FA: unsupported KV type");
    }
}

static void stage_kv_pair(sycl::queue * stream, const ggml_tensor * K, const ggml_tensor * V,
                          int64_t kv0, int this_chunk, sycl::half * dst_k, sycl::half * dst_v) {
    if (K->type != V->type || K->ne[0] != V->ne[0] || K->ne[2] != V->ne[2]) {
        stage_kv(stream, K, kv0, this_chunk, dst_k);
        stage_kv(stream, V, kv0, this_chunk, dst_v);
        return;
    }
    const int Hkv = (int) K->ne[2];
    const int D = (int) K->ne[0];
    const char * src_k = (const char *) K->data;
    const char * src_v = (const char *) V->data;
    switch (K->type) {
        case GGML_TYPE_F16:
            stage_kv_pair_kernel<0>(stream, src_k, (int64_t) K->nb[1], (int64_t) K->nb[2],
                                    src_v, (int64_t) V->nb[1], (int64_t) V->nb[2],
                                    Hkv, D, (int) kv0, this_chunk, dst_k, dst_v);
            break;
        case GGML_TYPE_Q4_0:
            stage_kv_pair_kernel<1>(stream, src_k, (int64_t) K->nb[1], (int64_t) K->nb[2],
                                    src_v, (int64_t) V->nb[1], (int64_t) V->nb[2],
                                    Hkv, D, (int) kv0, this_chunk, dst_k, dst_v);
            break;
        case GGML_TYPE_Q8_0:
            stage_kv_pair_kernel<2>(stream, src_k, (int64_t) K->nb[1], (int64_t) K->nb[2],
                                    src_v, (int64_t) V->nb[1], (int64_t) V->nb[2],
                                    Hkv, D, (int) kv0, this_chunk, dst_k, dst_v);
            break;
        default:
            GGML_ABORT("chunked FA: unsupported KV type");
    }
}

static void chunk_softmax_kernel(sycl::queue * stream, const fa_chunk_args & a) {
    const int groups = a.q_rows * a.Hkv;
    const int n_rel = a.bias.n_rel;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> scores(sycl::range<1>(a.rep * a.this_chunk), cgh);
        sycl::local_accessor<float, 1> cur_slm(sycl::range<1>(a.folded && !a.folded16 ? a.rep * n_rel : 1), cgh);
        sycl::local_accessor<sycl::float4, 1> cur4_slm(sycl::range<1>(a.folded16 ? a.rep * 4 : 1), cgh);
        sycl::local_accessor<float, 1> red(sycl::range<1>(FA_CHUNK_WG / FA_CHUNK_SUBGROUP), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) groups * FA_CHUNK_WG), sycl::range<1>(FA_CHUNK_WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(FA_CHUNK_SUBGROUP)]] {
                const int tid = (int) item.get_local_id(0);
                const int gid = (int) item.get_group(0);
                const int hkv = gid % a.Hkv;
                const int t = gid / a.Hkv;
                const int j = a.q0 + t;

                float local_max[FA_CHUNK_MAX_REP];
#pragma unroll
                for (int r = 0; r < FA_CHUNK_MAX_REP; ++r) {
                    local_max[r] = -INFINITY;
                }

                const bool folded16 = a.folded16 != 0;
                if (a.folded && !folded16) {
                    for (int idx = tid; idx < a.rep * n_rel; idx += FA_CHUNK_WG) {
                        const int r = idx / n_rel;
                        const int i = idx % n_rel;
                        const int h = hkv * a.rep + r;
                        cur_slm[idx] = a.bias.cur[(int64_t) h * a.bias.cur_s1 +
                                                  (int64_t) j * a.bias.cur_s2 + i];
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }

                // Inkling 2 has 3 GQA heads and 16 bias terms; cache Rcur in SLM and vectorize the dot
                if (folded16) {
                    for (int idx = tid; idx < 12; idx += FA_CHUNK_WG) {
                        const int r = idx / 4;
                        const int q4 = idx % 4;
                        const int h = hkv * 3 + r;
                        const float * cur = a.bias.cur + (int64_t) h * a.bias.cur_s1 +
                                            (int64_t) j * a.bias.cur_s2 + 4 * q4;
                        cur4_slm[idx] = *reinterpret_cast<const sycl::float4 *>(cur);
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }

                if (folded16) {
                    for (int k = tid; k < a.this_chunk; k += FA_CHUNK_WG) {
                        const int kv = a.kv0 + k;
                        const float raw = (float) a.bias.mask[(int64_t) j * a.bias.mask_s1 + kv];
                        if (raw == -INFINITY) {
#pragma unroll
                            for (int r = 0; r < 3; ++r) {
                                scores[r * a.this_chunk + k] = -INFINITY;
                            }
                            continue;
                        }
                        int pos = a.bias.pos[(int64_t) j * a.bias.pos_s1 + kv];
                        pos = sycl::min(sycl::max(pos, 0), a.bias.n_rows - 1);
                        const float * tab = a.bias.tab + (int64_t) pos * a.bias.tab_s1;
                        const sycl::float4 tab4[4] = {
                            *reinterpret_cast<const sycl::float4 *>(tab + 0),
                            *reinterpret_cast<const sycl::float4 *>(tab + 4),
                            *reinterpret_cast<const sycl::float4 *>(tab + 8),
                            *reinterpret_cast<const sycl::float4 *>(tab + 12),
                        };
#pragma unroll
                        for (int r = 0; r < 3; ++r) {
                            float sum = fa_chunk_dot4(tab4[0], cur4_slm[r * 4 + 0]);
                            sum += fa_chunk_dot4(tab4[1], cur4_slm[r * 4 + 1]);
                            sum += fa_chunk_dot4(tab4[2], cur4_slm[r * 4 + 2]);
                            sum += fa_chunk_dot4(tab4[3], cur4_slm[r * 4 + 3]);
                            const float mv = (float) sycl::half(sum + raw);
                            const int h = hkv * 3 + r;
                            const float s = a.KQ[((int64_t) h * a.q_rows + t) * a.this_chunk + k] + mv;
                            scores[r * a.this_chunk + k] = s;
                            local_max[r] = sycl::fmax(local_max[r], s);
                        }
                    }
                } else for (int k = tid; k < a.this_chunk; k += FA_CHUNK_WG) {
                    const int kv = a.kv0 + k;
                    if (a.folded) {
                        const float raw = (float) a.bias.mask[(int64_t) j * a.bias.mask_s1 + kv];
                        if (raw == -INFINITY) {
                            for (int r = 0; r < a.rep; ++r) {
                                scores[r * a.this_chunk + k] = -INFINITY;
                            }
                            continue;
                        }
                        int pos = a.bias.pos[(int64_t) j * a.bias.pos_s1 + kv];
                        pos = sycl::min(sycl::max(pos, 0), a.bias.n_rows - 1);
                        const float * tab = a.bias.tab + (int64_t) pos * a.bias.tab_s1;
                        for (int r = 0; r < a.rep; ++r) {
                            const int h = hkv * a.rep + r;
                            const float * cur = &cur_slm[r * n_rel];
                            float sum = 0.0f;
                            for (int i = 0; i < n_rel; ++i) {
                                sum += tab[i] * cur[i];
                            }
                            const float mv = (float) sycl::half(sum + raw);
                            const float s = a.KQ[((int64_t) h * a.q_rows + t) * a.this_chunk + k] + mv;
                            scores[r * a.this_chunk + k] = s;
                            local_max[r] = sycl::fmax(local_max[r], s);
                        }
                    } else {
                        for (int r = 0; r < a.rep; ++r) {
                            const int h = hkv * a.rep + r;
                            float s = a.KQ[((int64_t) h * a.q_rows + t) * a.this_chunk + k];
                            if (a.has_mask) {
                                const int mh = h % a.mask_heads;
                                s += (float) a.mask[(int64_t) j * a.mask_s1 +
                                                    (int64_t) mh * a.mask_s2 + kv];
                            }
                            scores[r * a.this_chunk + k] = s;
                            local_max[r] = sycl::fmax(local_max[r], s);
                        }
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);

                for (int r = 0; r < a.rep; ++r) {
                    const int h = hkv * a.rep + r;
                    const int64_t ridx = (int64_t) h * a.n_q + j;
                    const float chunk_max = fa_chunk_block_max(local_max[r], red.get_multi_ptr<sycl::access::decorated::no>().get(), tid, item);
                    float old_max = -INFINITY;
                    float old_sum = 0.0f;
                    if (a.is_first) {
                        if (a.sinks) {
                            old_max = fattn_sink_value(a.sinks, a.bias, h, j, 0);
                            old_sum = 1.0f;
                        }
                    } else {
                        old_max = a.row_max[ridx];
                        old_sum = a.row_sum[ridx];
                    }
                    const float new_max = sycl::fmax(old_max, chunk_max);
                    const float rscale = (old_sum == 0.0f) ? 0.0f : sycl::native::exp(old_max - new_max);
                    float local_sum = 0.0f;
                    for (int k = tid; k < a.this_chunk; k += FA_CHUNK_WG) {
                        const float s = scores[r * a.this_chunk + k];
                        const float p = (s == -INFINITY) ? 0.0f : sycl::native::exp(s - new_max);
                        a.S[((int64_t) h * a.q_rows + t) * a.this_chunk + k] = sycl::half(p);
                        local_sum += p;
                    }
                    const float chunk_sum = fa_chunk_block_sum(local_sum, red.get_multi_ptr<sycl::access::decorated::no>().get(), tid, item);
                    const float new_sum = old_sum * rscale + chunk_sum;
                    if (tid == 0) {
                        a.row_max[ridx] = new_max;
                        a.row_sum[ridx] = new_sum;
                        a.rescale[(int64_t) h * a.q_rows + t] = a.is_first ? 1.0f : rscale;
                    }
                }
            });
    });
}

static void accum_out_kernel(sycl::queue * stream, const float * O, const float * row_sum, const float * rescale,
                             float * dst, int H, int n_q, int q0, int q_rows, int D, int is_first, int is_last) {
    const int nvec = D / 4;
    const size_t total = (size_t) H * q_rows * nvec;
    stream->parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const size_t idx = id[0];
        const int d = (int) (idx % nvec) * 4;
        const size_t rem = idx / nvec;
        const int t = (int) (rem % q_rows);
        const int h = (int) (rem / q_rows);
        const int64_t dstidx = ((int64_t) (q0 + t) * H + h) * D + d;
        const sycl::float4 o = *reinterpret_cast<const sycl::float4 *>(
            O + ((int64_t) h * q_rows + t) * D + d);
        const int64_t ridx = (int64_t) h * n_q + (q0 + t);
        const float sum = row_sum[ridx];
        const float inv = (sum == 0.0f) ? 0.0f : 1.0f / sum;
        sycl::float4 out;
        if (is_first) {
            const float sc = is_last ? inv : 1.0f;
            out = o * sc;
        } else {
            const sycl::float4 prev = *reinterpret_cast<const sycl::float4 *>(dst + dstidx);
            const float r = rescale[(int64_t) h * q_rows + t];
            const sycl::float4 acc = prev * r + o;
            const float sc = is_last ? inv : 1.0f;
            out = acc * sc;
        }
        *reinterpret_cast<sycl::float4 *>(dst + dstidx) = out;
    });
}

static void scan_mask_chunks_kernel(sycl::queue * stream, const sycl::half * mask, int64_t mask_s1,
                                    int n_q, int n_kv, int q_tile, int kv_chunk,
                                    int n_q_tiles, int n_kv_chunks, uint8_t * active) {
    const int pairs = n_q_tiles * n_kv_chunks;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int, 1> flags(sycl::range<1>(FA_CHUNK_WG), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) pairs * FA_CHUNK_WG), sycl::range<1>(FA_CHUNK_WG)),
            [=](sycl::nd_item<1> item) {
                const int pair = (int) item.get_group(0);
                const int qt = pair / n_kv_chunks;
                const int kc = pair - qt * n_kv_chunks;
                const int q0 = qt * q_tile;
                const int q_rows = sycl::min(q_tile, n_q - q0);
                const int kv0 = kc * kv_chunk;
                const int cols = sycl::min(kv_chunk, n_kv - kv0);
                const int tid = (int) item.get_local_id(0);
                const int total = q_rows * cols;
                int found = 0;
                for (int idx = tid; idx < total && !found; idx += FA_CHUNK_WG) {
                    const int r = idx / cols;
                    const int c = idx - r * cols;
                    const float v = (float) mask[(int64_t) (q0 + r) * mask_s1 + kv0 + c];
                    if (v != -INFINITY) {
                        found = 1;
                    }
                }
                flags[tid] = found;
                item.barrier(sycl::access::fence_space::local_space);
                if (tid == 0) {
                    int any = 0;
                    for (int i = 0; i < FA_CHUNK_WG; ++i) {
                        any |= flags[i];
                    }
                    active[pair] = (uint8_t) (any ? 1 : 0);
                }
            });
    });
}

// cached per ubatch: the scan and readback run once for the masks shared by all layers
static const std::vector<uint8_t> * get_chunk_active(ggml_backend_sycl_context & ctx, sycl::queue * stream,
        const ggml_tensor * mask_tensor, const sycl::half * mask_ptr, int64_t mask_s1, int mask_heads,
        int n_q, int n_kv, int q_tile, int kv_chunk, int n_q_tiles, int n_kv_chunks) {
    if (!mask_tensor || !mask_ptr || mask_heads != 1) {
        return nullptr;
    }
    const void * mask_data = mask_tensor->data;
    const void * mask_buffer = mask_tensor->buffer;
    for (const auto & e : ctx.fa_chunk_active_cache) {
        if (e.generation == ctx.fa_chunk_generation &&
            e.mask_tensor == mask_tensor && e.mask_data == mask_data && e.mask_buffer == mask_buffer &&
            e.ne0 == mask_tensor->ne[0] && e.ne1 == mask_tensor->ne[1] && e.mask_s1 == mask_s1 &&
            e.mask_heads == mask_heads && e.kv_chunk == kv_chunk && e.q_tile == q_tile &&
            e.n_q_tiles == n_q_tiles && e.n_kv_chunks == n_kv_chunks) {
            return &e.active;
        }
    }
    const size_t bytes = (size_t) n_q_tiles * n_kv_chunks;
    ggml_sycl_pool_alloc<uint8_t> dev(ctx.pool(), bytes);
    scan_mask_chunks_kernel(stream, mask_ptr, mask_s1, n_q, n_kv, q_tile, kv_chunk, n_q_tiles, n_kv_chunks, dev.get());
    std::vector<uint8_t> host(bytes);
    stream->memcpy(host.data(), dev.get(), bytes).wait();
    auto & cache = ctx.fa_chunk_active_cache;
    cache.erase(std::remove_if(cache.begin(), cache.end(),
        [&](const ggml_sycl_fa_chunk_active_entry & e) { return e.generation != ctx.fa_chunk_generation; }), cache.end());
    if (cache.size() >= 32) {
        cache.erase(cache.begin());
    }
    ggml_sycl_fa_chunk_active_entry e;
    e.generation = ctx.fa_chunk_generation;
    e.mask_tensor = mask_tensor;
    e.mask_data = mask_data;
    e.mask_buffer = mask_buffer;
    e.ne0 = mask_tensor->ne[0];
    e.ne1 = mask_tensor->ne[1];
    e.mask_s1 = mask_s1;
    e.mask_heads = mask_heads;
    e.kv_chunk = kv_chunk;
    e.q_tile = q_tile;
    e.n_q_tiles = n_q_tiles;
    e.n_kv_chunks = n_kv_chunks;
    e.active = std::move(host);
    cache.push_back(std::move(e));
    return &cache.back().active;
}

static void zero_dst_kernel(sycl::queue * stream, float * dst, int H, int q_rows, int D, int q0) {
    const int nvec = D / 4;
    const size_t total = (size_t) H * q_rows * nvec;
    stream->parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const size_t idx = id[0];
        const int d = (int) (idx % nvec) * 4;
        const size_t rem = idx / nvec;
        const int t = (int) (rem % q_rows);
        const int h = (int) (rem / q_rows);
        const int64_t dstidx = ((int64_t) (q0 + t) * H + h) * D + d;
        *reinterpret_cast<sycl::float4 *>(dst + dstidx) = sycl::float4(0.0f);
    });
}

static int64_t chunk_softmax_slm_bytes(const ggml_tensor * dst, int rep, int64_t kv_chunk_max) {
    const ggml_tensor * tab = dst->src[6];
    const ggml_tensor * cur = dst->src[7];
    const bool folded = tab != nullptr;
    const int n_rel = folded ? (int) tab->ne[0] : 0;
    const bool folded16 = folded && cur && rep == 3 && n_rel == 16 &&
        (((uintptr_t) tab->data & 15) == 0) && (((uintptr_t) cur->data & 15) == 0);
    const int64_t cur_slm = (folded && !folded16 ? (int64_t) rep * n_rel : 1) * (int64_t) sizeof(float);
    const int64_t cur4_slm = (folded16 ? (int64_t) rep * 4 : 1) * (int64_t) sizeof(sycl::float4);
    const int64_t red = (FA_CHUNK_WG / FA_CHUNK_SUBGROUP) * (int64_t) sizeof(float);
    return (int64_t) rep * kv_chunk_max * (int64_t) sizeof(float) + cur_slm + cur4_slm + red;
}

static bool kv_type_ok(const ggml_tensor * t) {
    if (t->type == GGML_TYPE_F16) {
        return t->nb[0] == sizeof(sycl::half) &&
               t->nb[1] % sizeof(sycl::half) == 0 &&
               t->nb[2] % sizeof(sycl::half) == 0 &&
               t->nb[3] % sizeof(sycl::half) == 0;
    }
    if (t->type == GGML_TYPE_Q4_0) {
        const size_t blk = sizeof(block_q4_0);
        return t->nb[0] == blk && t->nb[1] % blk == 0 && t->nb[2] % blk == 0 && t->nb[3] % blk == 0;
    }
    if (t->type == GGML_TYPE_Q8_0) {
        const size_t blk = sizeof(block_q8_0);
        return t->nb[0] == blk && t->nb[1] % blk == 0 && t->nb[2] % blk == 0 && t->nb[3] % blk == 0;
    }
    return false;
}

} // namespace

bool ggml_sycl_fattn_onednn_chunked_supported(const ggml_tensor * dst, int device) {
    if (!g_ggml_sycl_fa_onednn_chunked || !g_ggml_sycl_enable_dnn) {
        return false;
    }
    if (g_ggml_sycl_fa_chunk_kv < 1 || g_ggml_sycl_fa_chunk_q < 1) {
        return false;
    }
    if (!ggml_sycl_dnnl_has_optimized_gemm(device)) {
        return false;
    }
    if (dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[5] != nullptr) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * tab = dst->src[6];
    if (!Q || !K || !V) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || Q->ne[0] != 128 || Q->ne[3] != 1 || Q->ne[1] < 32 || Q->ne[2] <= 0) {
        return false;
    }
    if (K->ne[0] != 128 || V->ne[0] != 128 || K->ne[1] != V->ne[1] || K->ne[1] <= 0 ||
        K->ne[2] <= 0 || V->ne[2] != K->ne[2] || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    const int rep = (int) (Q->ne[2] / K->ne[2]);
    if (rep < 1 || rep > FA_CHUNK_MAX_REP) {
        return false;
    }
    const int64_t kv_chunk_max = std::min<int64_t>(g_ggml_sycl_fa_chunk_kv, K->ne[1]);
    if (!kv_type_ok(K) || !kv_type_ok(V)) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || Q->nb[1] % sizeof(float) != 0 || Q->nb[2] % sizeof(float) != 0) {
        return false;
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // only the sink / per-head mask / folded relbias cases that oneDNN SDPA rejects
    if (!tab && !sinks && !(mask && mask->ne[2] > 1)) {
        return false;
    }
    if (tab) {
        const ggml_tensor * cur = dst->src[7];
        const ggml_tensor * pos = dst->src[8];
        const ggml_tensor * raw = dst->src[9];
        if (!cur || !pos || !raw) {
            return false;
        }
        if (tab->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 ||
            pos->type != GGML_TYPE_I32 || raw->type != GGML_TYPE_F16) {
            return false;
        }
        if (!ggml_is_contiguous(tab) || !ggml_is_contiguous(cur) ||
            !ggml_is_contiguous(pos) || !ggml_is_contiguous(raw)) {
            return false;
        }
        if (raw->ne[2] != 1 || raw->ne[3] != 1 || raw->ne[0] != K->ne[1] || raw->ne[1] != Q->ne[1]) {
            return false;
        }
        if (pos->ne[2] != 1 || pos->ne[3] != 1 || pos->ne[0] != K->ne[1] || pos->ne[1] != Q->ne[1]) {
            return false;
        }
        if (tab->ne[0] <= 0 || tab->ne[0] > FA_CHUNK_MAX_N_REL || tab->ne[0] % 4 != 0 || tab->ne[1] < 2) {
            return false;
        }
        if (cur->ne[0] != tab->ne[0] || cur->ne[1] != Q->ne[2] || cur->ne[2] != Q->ne[1] || cur->ne[3] != 1) {
            return false;
        }
        if (tab->nb[1] % sizeof(float) != 0 || cur->nb[1] % sizeof(float) != 0 ||
            cur->nb[2] % sizeof(float) != 0) {
            return false;
        }
    } else if (mask) {
        if (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask)) {
            return false;
        }
        if (mask->ne[0] != K->ne[1] || mask->ne[1] != Q->ne[1] || mask->ne[3] != 1 ||
            mask->ne[2] <= 0 || Q->ne[2] % mask->ne[2] != 0) {
            return false;
        }
    }
    if (sinks) {
        if (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != Q->ne[2] ||
            !(sinks->ne[1] == 1 || sinks->ne[1] == Q->ne[1]) ||
            sinks->ne[2] != 1 || sinks->ne[3] != 1 ||
            sinks->nb[0] % sizeof(float) != 0 || sinks->nb[1] % sizeof(float) != 0 ||
            sinks->nb[2] % sizeof(float) != 0) {
            return false;
        }
    }
    if (chunk_softmax_slm_bytes(dst, rep, kv_chunk_max) > 32 * 1024) {
        return false;
    }
    return true;
}

void ggml_sycl_flash_attn_ext_onednn_chunked(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * tab = dst->src[6];
    const ggml_tensor * cur = dst->src[7];
    const ggml_tensor * pos = dst->src[8];
    const ggml_tensor * raw = dst->src[9];

    const int D = (int) K->ne[0];
    const int H = (int) Q->ne[2];
    const int Hkv = (int) K->ne[2];
    const int rep = H / Hkv;
    const int n_q = (int) Q->ne[1];
    const int n_kv = (int) K->ne[1];
    const int q_tile = std::min(g_ggml_sycl_fa_chunk_q, n_q);
    const int kv_chunk = std::min(g_ggml_sycl_fa_chunk_kv, n_kv);
    const int n_q_tiles = (n_q + q_tile - 1) / q_tile;
    const int n_kv_chunks = (n_kv + kv_chunk - 1) / kv_chunk;

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(dst, ctx.device);
    GGML_ASSERT(extra.chunk_Q_ptr && extra.chunk_K_ptr && extra.chunk_V_ptr &&
                extra.chunk_KQ_ptr && extra.chunk_S_ptr && extra.chunk_O_ptr &&
                extra.chunk_row_max_ptr && extra.chunk_row_sum_ptr && extra.chunk_rescale_ptr);

    sycl::half * Q_f16 = (sycl::half *) extra.chunk_Q_ptr;
    sycl::half * K_chunk = (sycl::half *) extra.chunk_K_ptr;
    sycl::half * V_chunk = (sycl::half *) extra.chunk_V_ptr;
    float * KQ = (float *) extra.chunk_KQ_ptr;
    sycl::half * S = (sycl::half *) extra.chunk_S_ptr;
    float * O_chunk = (float *) extra.chunk_O_ptr;
    float * row_max = (float *) extra.chunk_row_max_ptr;
    float * row_sum = (float *) extra.chunk_row_sum_ptr;
    float * rescale = (float *) extra.chunk_rescale_ptr;

    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_fattn_bias bias = {};
    fattn_init_sinks(sinks, Q, bias);
    const bool folded = tab != nullptr;
    if (folded) {
        bias.tab = (const float *) tab->data;
        bias.cur = (const float *) cur->data;
        bias.pos = (const int32_t *) pos->data;
        bias.mask = (const sycl::half *) raw->data;
        bias.n_rel = (int) tab->ne[0];
        bias.n_rows = (int) tab->ne[1];
        bias.tab_s1 = tab->nb[1] / sizeof(float);
        bias.cur_s1 = cur->nb[1] / sizeof(float);
        bias.cur_s2 = cur->nb[2] / sizeof(float);
        bias.pos_s1 = pos->nb[1] / sizeof(int32_t);
        bias.mask_s1 = raw->nb[1] / sizeof(sycl::half);
    }

    int mask_heads = 1;
    int64_t mask_s1 = 0;
    int64_t mask_s2 = 0;
    const sycl::half * mask_ptr = nullptr;
    if (folded) {
        mask_ptr = bias.mask;
    } else if (mask) {
        mask_heads = (int) mask->ne[2];
        mask_s1 = mask->nb[1] / sizeof(sycl::half);
        mask_s2 = mask->nb[2] / sizeof(sycl::half);
        mask_ptr = (const sycl::half *) mask->data;
    }

    pack_q_kernel(stream, (const char *) Q->data, (int64_t) Q->nb[1], (int64_t) Q->nb[2],
                  H, n_q, D, scale, Q_f16);

    const dnnl::memory::data_type f16_dt = DnnlGemmWrapper::to_dt<sycl::half>();
    const dnnl::memory::data_type f32_dt = DnnlGemmWrapper::to_dt<float>();

    const std::vector<uint8_t> * active_vec = get_chunk_active(ctx, stream,
        folded ? raw : mask, mask_ptr, folded ? bias.mask_s1 : mask_s1, folded ? 1 : mask_heads,
        n_q, n_kv, q_tile, kv_chunk, n_q_tiles, n_kv_chunks);
    const uint8_t * active = active_vec ? active_vec->data() : nullptr;
    std::vector<int> first_chunk(n_q_tiles, 0);
    std::vector<int> last_chunk(n_q_tiles, n_kv_chunks - 1);
    if (active) {
        std::fill(first_chunk.begin(), first_chunk.end(), -1);
        std::fill(last_chunk.begin(), last_chunk.end(), -1);
        for (int qt = 0; qt < n_q_tiles; ++qt) {
            for (int kc = 0; kc < n_kv_chunks; ++kc) {
                if (active[qt * n_kv_chunks + kc]) {
                    if (first_chunk[qt] < 0) {
                        first_chunk[qt] = kc;
                    }
                    last_chunk[qt] = kc;
                }
            }
        }
    }

    for (int kc = 0; kc < n_kv_chunks; ++kc) {
        bool chunk_used = !active;
        if (active) {
            for (int qt = 0; qt < n_q_tiles && !chunk_used; ++qt) {
                chunk_used = active[qt * n_kv_chunks + kc] != 0;
            }
        }
        if (!chunk_used) {
            continue;
        }
        const int kv0 = kc * kv_chunk;
        const int this_chunk = std::min(kv_chunk, n_kv - kv0);
        stage_kv_pair(stream, K, V, kv0, this_chunk, K_chunk, V_chunk);

        for (int qt = 0; qt < n_q_tiles; ++qt) {
            if (active && !active[qt * n_kv_chunks + kc]) {
                continue;
            }
            const int q0 = qt * q_tile;
            const int q_rows = std::min(q_tile, n_q - q0);
            const int is_first = active ? (first_chunk[qt] == kc) : (kc == 0);
            const int is_last = active ? (last_chunk[qt] == kc) : (kc == n_kv_chunks - 1);

            DnnlGemmWrapper::gemm_gqa(ctx, this_chunk, q_rows, D,
                K_chunk, f16_dt, 1, D, (dnnl_dim_t) this_chunk * D,
                Q_f16 + (size_t) q0 * D, f16_dt, 1, D, (dnnl_dim_t) n_q * D,
                KQ, f32_dt, stream, Hkv, rep);

            fa_chunk_args a = {};
            a.Hkv = Hkv;
            a.rep = rep;
            a.n_q = n_q;
            a.q_rows = q_rows;
            a.q0 = q0;
            a.kv0 = kv0;
            a.this_chunk = this_chunk;
            a.mask_heads = mask_heads;
            a.folded = folded ? 1 : 0;
            const bool folded16_ok = folded && tab && cur &&
                (((uintptr_t) tab->data & 15) == 0) && (((uintptr_t) cur->data & 15) == 0);
            a.folded16 = folded16_ok && rep == 3 && bias.n_rel == 16 ? 1 : 0;
            a.has_mask = mask_ptr != nullptr && !folded ? 1 : 0;
            a.is_first = is_first;
            a.mask_s1 = mask_s1;
            a.mask_s2 = mask_s2;
            a.KQ = KQ;
            a.S = S;
            a.row_max = row_max;
            a.row_sum = row_sum;
            a.rescale = rescale;
            a.sinks = sinks ? (const float *) sinks->data : nullptr;
            a.mask = mask_ptr;
            a.bias = bias;

            chunk_softmax_kernel(stream, a);
            DnnlGemmWrapper::gemm_gqa(ctx, D, q_rows, this_chunk,
                V_chunk, f16_dt, D, 1, (dnnl_dim_t) this_chunk * D,
                S, f16_dt, 1, this_chunk, (dnnl_dim_t) q_rows * this_chunk,
                O_chunk, f32_dt, stream, Hkv, rep);
            accum_out_kernel(stream, O_chunk, row_sum, rescale,
                             (float *) dst->data, H, n_q, q0, q_rows, D, is_first, is_last);
        }
    }

    if (active) {
        for (int qt = 0; qt < n_q_tiles; ++qt) {
            if (first_chunk[qt] < 0) {
                const int q0 = qt * q_tile;
                const int q_rows = std::min(q_tile, n_q - q0);
                zero_dst_kernel(stream, (float *) dst->data, H, q_rows, D, q0);
            }
        }
    }
}

#else

bool ggml_sycl_fattn_onednn_chunked_supported(const ggml_tensor * dst, int device) {
    GGML_UNUSED(dst);
    GGML_UNUSED(device);
    return false;
}

void ggml_sycl_flash_attn_ext_onednn_chunked(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("chunked FA requires oneDNN");
}

#endif // GGML_SYCL_DNNL
