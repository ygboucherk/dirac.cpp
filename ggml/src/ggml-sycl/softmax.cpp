#include "softmax.hpp"
#include <cstdint>
#include <utility>
#include <cmath>
#include <type_traits>


template <typename T> static __dpct_inline__ float t2f32(T val) {
    return (float) val;
}

template <> float __dpct_inline__ t2f32<sycl::half>(sycl::half val) {
  return sycl::vec<sycl::half, 1>(val)
      .convert<float, sycl::rounding_mode::automatic>()[0];
}

struct soft_max_params {

    int64_t nheads;
    uint32_t n_head_log2;
    int64_t ncols;
    int64_t nrows_x;
    int64_t nrows_y;
    int64_t ne00;
    int64_t ne01;
    int64_t ne02;
    int64_t ne03;
    int64_t nb11;
    int64_t nb12;
    int64_t nb13;

    int64_t ne12;
    int64_t ne13;
    float scale;
    float max_bias;
    float m0;
    float m1;

    // sink strides in elements and the shape form, same branches as the CPU
    int64_t snb0;
    int64_t snb1;
    int64_t snb2;
    int64_t snb3;
    int sink_mode;
};

// sink value for one row: [1, n_head, n_tokens], [n_head, n_tokens], or [n_head]
static __dpct_inline__ float soft_max_sink(const float * sinks, const soft_max_params & p,
                                           int64_t i01, int64_t i02, int64_t i03) {
    if (!sinks) {
        return 0.0f;
    }
    switch (p.sink_mode) {
        case 0: return sinks[i02*p.snb1 + i01*p.snb2 + i03*p.snb3];
        case 1: return sinks[i02*p.snb0 + i01*p.snb1 + i03*p.snb2];
        default: return sinks[i02*p.snb0];
    }
}

// When ncols_template == 0 the bounds for the loops in this function are not known and can't be unrolled.
// As we want to keep pragma unroll for all other cases we suppress the clang transformation warning here.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif // __clang__
template <bool use_shared, int ncols_template, int block_size_template, typename T, typename T_dst>
static void soft_max_f32(const float *         x,
                         const T *             mask,
                         const float *         bias,
                         const float *         sinks,
                         T_dst *               dst,
                         const soft_max_params p,
                         const bool            vec4,
                         uint8_t *             dpct_local) {
    auto      item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int ncols    = ncols_template == 0 ? p.ncols : ncols_template;
    const int block_size = block_size_template == 0
                               ? item_ct1.get_local_range(2)
                               : block_size_template;
    const int nthreads = block_size;
    const int nwarps = nthreads / WARP_SIZE;
    const size_t nreduce = nwarps / WARP_SIZE;

    const int tid = item_ct1.get_local_id(2);

    const int64_t i03 = item_ct1.get_group(0);
    const int64_t i02 = item_ct1.get_group(1);
    const int64_t i01 = item_ct1.get_group(2);

    //TODO: noncontigous inputs/outputs
    const int rowx = item_ct1.get_group(2) +
                     item_ct1.get_group(1) * item_ct1.get_group_range(2) +
                     item_ct1.get_group(0) * item_ct1.get_group_range(2) *
                         item_ct1.get_group_range(1);

    const int64_t i11 = i01;
    const int64_t i12 = i02 % p.ne12;
    const int64_t i13 = i03 % p.ne13;

    x    += int64_t(rowx)*ncols;
    mask += (i11*p.nb11 + i12*p.nb12 + i13*p.nb13) / sizeof(T) * (mask != nullptr);
    bias += int64_t(rowx)*ncols * (bias != nullptr);
    dst  += int64_t(rowx)*ncols;

    const int warp_id = item_ct1.get_local_id(2) / WARP_SIZE;
    const int lane_id = item_ct1.get_local_id(2) % WARP_SIZE;

    const float slope = get_alibi_slope(p.max_bias, i02, p.n_head_log2, p.m0, p.m1);

    float * buf_iw = (float *) dpct_local;

    // shared memory buffer to cache values between iterations:
    float *vals = use_shared ? buf_iw + sycl::max(nwarps, WARP_SIZE) : reinterpret_cast<float *>(dst);
    const float sk_val = soft_max_sink(sinks, p, i01, i02, i03);
    float max_val = sinks ? sk_val : -INFINITY;
    if (vec4) {
        const int n4 = ncols / 4;
        const bool mask_vec4_f32 = mask && std::is_same_v<T, float> && (((uintptr_t) mask) % 16 == 0);
        const bool mask_vec4_f16 = mask && std::is_same_v<T, sycl::half> && (((uintptr_t) mask) % 8 == 0);
#pragma unroll
        for (int i = tid; i < n4; i += block_size) {
            const int col = 4*i;
            const sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>(x + col);
            const sycl::float4 bv = bias ? *reinterpret_cast<const sycl::float4 *>(bias + col)
                                         : sycl::float4(0.0f);
            if (mask_vec4_f32) {
                const sycl::float4 mv = *reinterpret_cast<const sycl::float4 *>(mask + col);
                for (int u = 0; u < 4; ++u) {
                    const float val = (xv[u] + bv[u])*p.scale + slope*mv[u];
                    vals[col + u] = val;
                    max_val       = sycl::max(max_val, val);
                }
            } else if (mask_vec4_f16) {
                const sycl::vec<sycl::half, 4> mh = *reinterpret_cast<const sycl::vec<sycl::half, 4> *>(mask + col);
                const sycl::float4 mv = mh.template convert<float, sycl::rounding_mode::automatic>();
                for (int u = 0; u < 4; ++u) {
                    const float val = (xv[u] + bv[u])*p.scale + slope*mv[u];
                    vals[col + u] = val;
                    max_val       = sycl::max(max_val, val);
                }
            } else {
                for (int u = 0; u < 4; ++u) {
                    const float val = (xv[u] + bv[u])*p.scale + (mask ? slope*t2f32(mask[col + u]) : 0.0f);
                    vals[col + u] = val;
                    max_val       = sycl::max(max_val, val);
                }
            }
        }
    } else {
#pragma unroll
    for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;

        if (ncols_template == 0 && col >= ncols) {
            break;
        }

        const float val = (x[col] + (bias ? bias[col] : 0.0f))*p.scale + (mask ? slope*t2f32(mask[col]) : 0.0f);

        vals[col] = val;
        max_val   = sycl::max(max_val, val);
    }
    }
    // find the max value in the block
    max_val = warp_reduce_max<WARP_SIZE>(max_val);

    if (block_size > WARP_SIZE) {
        if (lane_id == 0) {
            buf_iw[warp_id] = max_val;
        }
        item_ct1.barrier();

        max_val = -INFINITY;
        for (int i = lane_id; i < nwarps; i += WARP_SIZE) {
            max_val = sycl::max(max_val, buf_iw[i]);
        }
        max_val = warp_reduce_max<WARP_SIZE>(max_val);
    }
    float tmp = 0.0f; // partial sum

    if (vec4) {
        const int n4 = ncols / 4;
#pragma unroll
        for (int i = tid; i < n4; i += block_size) {
            const int col = 4*i;
            for (int u = 0; u < 4; ++u) {
                const float v = vals[col + u];
                const float val = v == -INFINITY
                    ? 0.0f
                    : sycl::native::exp(sycl::max(v - max_val, -80.0f));
                tmp += val;
                vals[col + u] = val;
            }
        }
    } else {
#pragma unroll
    for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;

        if (ncols_template == 0 && col >= ncols) {
            break;
        }

        const float v = vals[col];
        const float val = v == -INFINITY
            ? 0.0f
            : sycl::native::exp(sycl::max(v - max_val, -80.0f));
        tmp += val;
        vals[col] = val;
    }
    }
    // find the sum of exps in the block
    tmp = warp_reduce_sum<WARP_SIZE>(tmp);
    if (block_size > WARP_SIZE) {
        item_ct1.barrier();
        if (warp_id == 0) {
            buf_iw[lane_id] = 0.0f;
            for (size_t i = 1; i < nreduce; i += 1) {
                buf_iw[lane_id + i * WARP_SIZE] = 0.f;
            }
        }
        item_ct1.barrier();

        if (lane_id == 0) {
            buf_iw[warp_id] = tmp;
        }
        item_ct1.barrier();

        tmp = buf_iw[lane_id];
        for (size_t i = 1; i < nreduce; i += 1) {
            tmp += buf_iw[lane_id + i * WARP_SIZE];
        }
        tmp = warp_reduce_sum<WARP_SIZE>(tmp);
    }
    if (sinks) {
        tmp += sycl::native::exp(sycl::max(sk_val - max_val, -80.0f));
    }
    const float inv_sum = 1.0f / tmp;

    if (vec4) {
        const int n4 = ncols / 4;
#pragma unroll
        for (int i = tid; i < n4; i += block_size) {
            const int col = 4*i;
            if constexpr (std::is_same_v<T_dst, float>) {
                *reinterpret_cast<sycl::float4 *>(dst + col) = sycl::float4(
                    vals[col + 0]*inv_sum, vals[col + 1]*inv_sum, vals[col + 2]*inv_sum, vals[col + 3]*inv_sum);
            } else if ((((uintptr_t) (dst + col)) % (4 * sizeof(T_dst))) == 0) {
                *reinterpret_cast<sycl::vec<T_dst, 4> *>(dst + col) = sycl::vec<T_dst, 4>(
                    static_cast<T_dst>(vals[col + 0] * inv_sum), static_cast<T_dst>(vals[col + 1] * inv_sum),
                    static_cast<T_dst>(vals[col + 2] * inv_sum), static_cast<T_dst>(vals[col + 3] * inv_sum));
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    dst[col + u] = static_cast<T_dst>(vals[col + u] * inv_sum);
                }
            }
        }
        return;
    }
#pragma unroll
    for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;

        if (ncols_template == 0 && col >= ncols) {
            return;
        }

        dst[col] = static_cast<T_dst>(vals[col] * inv_sum);
    }
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif // __clang__

static void soft_max_back_f32(const float *grad, const float *dstf, float *dst,
                              const int ncols, const float scale) {
    auto      item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int tid      = item_ct1.get_local_id(2);
    const int rowx     = item_ct1.get_group(2);

    grad += int64_t(rowx)*ncols;
    dstf += int64_t(rowx)*ncols;
    dst  += int64_t(rowx)*ncols;

    float dgf_dot = 0.0f; // dot product of dst from forward pass and gradients

    for (int col = tid; col < ncols; col += WARP_SIZE) {
        dgf_dot += dstf[col]*grad[col];
    }

    dgf_dot = warp_reduce_sum<WARP_SIZE>(dgf_dot);

    for (int col = tid; col < ncols; col += WARP_SIZE) {
        dst[col] = scale * (grad[col] - dgf_dot) * dstf[col];
    }
}

template <int... Ns, typename T_mask, typename T_dst>
static void launch_soft_max_kernels(const float *           x,
                                    const T_mask *          mask,
                                    const float *           bias,
                                    const float *           sinks,
                                    T_dst *                 dst,
                                    const soft_max_params & p,
                                    const bool              vec4,
                                    dpct::queue_ptr         stream,
                                    dpct::dim3              block_dims,
                                    dpct::dim3              block_nums,
                                    size_t                  nbytes_shared)
{
    auto launch_kernel = [=](auto I) -> bool {
        constexpr int ncols = decltype(I)::value;
        constexpr int block = (ncols > 1024 ? 1024 : ncols);
        if (p.ncols == ncols) {
            stream->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range<1>(nbytes_shared), cgh);

                cgh.parallel_for(
                    sycl::nd_range<3>(block_nums * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        WARP_SIZE)]] {
                        soft_max_f32<true, ncols, block>(
                            x, mask, bias, sinks, dst, p, vec4,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                        GGML_UNUSED(item_ct1);
                    });
            });
            return true;
        }
        return false;
    };

    // unary fold over launch_kernel
    if ((launch_kernel(std::integral_constant<int, Ns>{}) || ...)) {
        return;
    }

    stream->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range<1>(nbytes_shared), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    soft_max_f32<true, 0, 0>(
                        x, mask, bias, sinks, dst, p, vec4,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                    GGML_UNUSED(item_ct1);
                });
    });
}

template <typename T_mask, typename T_dst>
static void soft_max_f32_sycl(const float *x, const T_mask *mask, const float *bias,
                              const float *sinks, T_dst *dst,
                              const soft_max_params &params,
                              dpct::queue_ptr stream, int device) {
    int nth = WARP_SIZE;
    int max_block_size = ggml_sycl_info().max_work_group_sizes[device];
    const int64_t ncols_x = params.ncols;

    const bool vec4 = ncols_x % 4 == 0 &&
                      (uintptr_t) x % 16 == 0 && (uintptr_t) dst % 16 == 0 &&
                      (!bias || (uintptr_t) bias % 16 == 0);

    if (vec4 && ncols_x > max_block_size) {
        while (nth < ncols_x / 4 && nth < max_block_size) nth *= 2;
    } else {
        while (nth < ncols_x && nth < max_block_size) nth *= 2;
    }
    if (nth>max_block_size) nth = max_block_size;

    const dpct::dim3 block_dims(nth, 1, 1);
    const dpct::dim3 block_nums(params.ne01, params.ne02, params.ne03);
    const size_t nwarps_threads = (size_t) nth / WARP_SIZE;
    const size_t pad_floats = nwarps_threads > (size_t) WARP_SIZE ? nwarps_threads : (size_t) WARP_SIZE;
    const size_t nbytes_shared =
        (GGML_PAD(ncols_x, WARP_SIZE) + pad_floats) * sizeof(float);

    const int id       = get_current_device_id();
    const size_t smpbo = ggml_sycl_info().devices[id].smpbo;

    if (nbytes_shared <= smpbo && ncols_x <= max_block_size) {
        launch_soft_max_kernels<32, 64, 128, 256, 512, 1024, 2048, 4096>(
            x, mask, bias, sinks, dst, params, vec4, stream, block_dims, block_nums,
            nbytes_shared);
    } else if (nbytes_shared <= smpbo) {
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range<1>(nbytes_shared), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    soft_max_f32<true, 0, 0>(
                        x, mask, bias, sinks, dst, params, vec4,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                    GGML_UNUSED(item_ct1);
                });
        });
    } else if constexpr (std::is_same_v<T_dst, float>) {
        const size_t nbytes_shared_low = WARP_SIZE * sizeof(float);

        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range<1>(nbytes_shared_low), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    soft_max_f32<false, 0, 0>(
                        x, mask, bias, sinks, dst, params, vec4,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                    GGML_UNUSED(item_ct1);
                });
        });
    } else {
        GGML_ABORT("softmax to half needs shared memory");
    }
}

static void soft_max_back_f32_sycl(const float *   grad,
                                   const float *   dstf,
                                   float *         dst,
                                   const int       ncols,
                                   const int       nrows,
                                   const float     scale,
                                   dpct::queue_ptr stream) {
    const dpct::dim3 block_dims(WARP_SIZE, 1, 1);
    const dpct::dim3 block_nums(nrows, 1, 1);

    stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1) {
                             soft_max_back_f32(grad, dstf, dst, ncols, scale);
                             GGML_UNUSED(item_ct1);
                         });
}

template <typename T_dst>
static void ggml_sycl_op_soft_max_impl_typed(ggml_backend_sycl_context & ctx, const ggml_tensor * dst,
                                             const ggml_tensor * src0, const float * bias, T_dst * dst_d) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);

    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const float * src0_d = (const float *) src0->data;
    const void  * src1_d = src1 ? (const void *) src1->data : nullptr;
    const void  * src2_d = src2 ? (const void *) src2->data : nullptr;

    dpct::queue_ptr stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    // src1 contains mask and it is optional
    GGML_ASSERT(!src1 || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32);

    const int64_t nrows_x = ggml_nrows(src0);
    const int64_t nrows_y = src0->ne[1];

    const int64_t ne00 = src0->ne[0];

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);

    const int64_t nb11 = src1 ? src1->nb[1] : 1;
    const int64_t nb12 = src1 ? src1->nb[2] : 1;
    const int64_t nb13 = src1 ? src1->nb[3] : 1;

    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    const uint32_t n_head      = src0->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);


    soft_max_params params = {};
    params.nheads = src0->ne[2];
    params.n_head_log2 = n_head_log2;
    params.ncols = ne00;
    params.nrows_x = nrows_x;
    params.nrows_y = nrows_y;
    params.ne00 = src0->ne[0];
    params.ne01 = src0->ne[1];
    params.ne02 = src0->ne[2];
    params.ne03 = src0->ne[3];
    params.nb11 = nb11;
    params.nb12 = nb12;
    params.nb13 = nb13;
    params.ne12 = ne12;
    params.ne13 = ne13;
    params.scale = scale;
    params.max_bias = max_bias;
    params.m0 = m0;
    params.m1 = m1;

    params.snb0 = src2 ? src2->nb[0]/sizeof(float) : 0;
    params.snb1 = src2 ? src2->nb[1]/sizeof(float) : 0;
    params.snb2 = src2 ? src2->nb[2]/sizeof(float) : 0;
    params.snb3 = src2 ? src2->nb[3]/sizeof(float) : 0;
    params.sink_mode = 2;
    if (src2) {
        const bool flat_stream = src2->ne[2] == 1 && src0->ne[3] > 1 &&
            src2->ne[1] == src0->ne[1] * src0->ne[3];
        if (src2->ne[0] == 1 && src2->ne[2] > 1) {
            params.sink_mode = 0;
        } else if (flat_stream && src2->ne[1] > 1) {
            params.sink_mode = 1;
            params.snb2 = src0->ne[1] * params.snb1;
        } else if (src2->ne[1] > 1) {
            params.sink_mode = 1;
            if (src2->ne[2] == 1) {
                params.snb2 = 0;
            }
        }
    }

    if (use_f16) {
        soft_max_f32_sycl(src0_d, (const sycl::half *)src1_d, bias,
                          (const float *)src2_d, dst_d, params, stream,
                          ctx.device);
    } else {
        soft_max_f32_sycl(src0_d, (const float *)src1_d, bias, (const float *)src2_d,
                          dst_d, params, stream, ctx.device);
    }
}

static void ggml_sycl_op_soft_max_impl(ggml_backend_sycl_context & ctx, const ggml_tensor * dst,
                                       const ggml_tensor * src0, const float * bias) {
    ggml_sycl_op_soft_max_impl_typed<float>(ctx, dst, src0, bias, (float *) dst->data);
}

static bool soft_max_to_f16_shared_ok(const ggml_tensor * sm) {
    const ggml_tensor * a = sm->src[0];
    if (!a || sm->op != GGML_OP_SOFT_MAX || sm->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, sm) || !ggml_is_contiguous(a) || a->nb[0] != sizeof(float)) {
        return false;
    }
    const int id = get_current_device_id();
    const size_t smpbo = ggml_sycl_info().devices[id].smpbo;
    const size_t nbytes_shared = ((size_t) GGML_PAD(a->ne[0], WARP_SIZE) +
        (size_t) (ggml_sycl_info().max_work_group_sizes[id] / WARP_SIZE)) * sizeof(float);
    return nbytes_shared <= smpbo;
}

bool ggml_sycl_op_soft_max_add_to_f16(ggml_backend_sycl_context & ctx, ggml_tensor * add, ggml_tensor * sm,
                                      sycl::half * dst_f16) {
    if (!ctx.stream()) {
        return false;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    if (!a || !b || sm->src[0] != add || !soft_max_to_f16_shared_ok(sm) ||
        b->type != GGML_TYPE_F32 || !ggml_are_same_shape(b, sm) ||
        !ggml_is_contiguous(b) || b->nb[0] != sizeof(float)) {
        return false;
    }
    ggml_sycl_op_soft_max_impl_typed<sycl::half>(ctx, sm, a, (const float *) b->data, dst_f16);
    return true;
}

bool ggml_sycl_op_soft_max_to_f16(ggml_backend_sycl_context & ctx, ggml_tensor * sm, sycl::half * dst_f16) {
    if (!ctx.stream() || !soft_max_to_f16_shared_ok(sm)) {
        return false;
    }
    ggml_sycl_op_soft_max_impl_typed<sycl::half>(ctx, sm, sm->src[0], nullptr, dst_f16);
    return true;
}

void ggml_sycl_op_soft_max(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_op_soft_max_impl(ctx, dst, dst->src[0], nullptr);
}

// fold the attention bias add into the softmax: dst = softmax(scale*(x + bias) + mask, ...)
bool ggml_sycl_op_soft_max_add_fused(ggml_backend_sycl_context & ctx, ggml_tensor * add, ggml_tensor * sm) {
    GGML_ASSERT(add->op == GGML_OP_ADD && sm->op == GGML_OP_SOFT_MAX);
    if (sm->src[0] != add) {
        return false;
    }

    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];

    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || sm->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, sm) || !ggml_are_same_shape(b, sm) ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
        a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float)) {
        return false;
    }

    ggml_sycl_op_soft_max_impl(ctx, sm, a, (const float *) b->data);
    return true;
}

void ggml_sycl_op_soft_max_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    const ggml_tensor * src0 = dst->src[0]; // grad
    const ggml_tensor * src1 = dst->src[1]; // forward pass output

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    dpct::queue_ptr stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    GGML_ASSERT(max_bias == 0.0f);

    soft_max_back_f32_sycl(src0_d, src1_d, dst_d, ncols, nrows, scale, stream);
}
