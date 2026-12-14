//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_GEMM_HPP
#define GGML_SYCL_GEMM_HPP

#include "ggml-sycl.h"

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"

class DnnlGemmWrapper {
public:
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    template<typename T>
    static constexpr dt to_dt() {
        if constexpr (std::is_same_v<T, float>) return dt::f32;
        else if constexpr (std::is_same_v<T, sycl::half>) return dt::f16;
#ifdef GGML_SYCL_HAS_BF16
        else if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) return dt::bf16;
#endif
        else static_assert(0);
    }

    static void gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t batches_a, dnnl_dim_t batches_b,
        bool accumulate = false) {

        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        dnnl::memory::dims a_dims = {batches_a, m, k };
        dnnl::memory::dims a_strides = {stra2, stra1, stra0};
        const auto a_in_md = dnnl::memory::desc(a_dims, at, a_strides);

        dnnl::memory::dims b_dims = {batches_b, k, n };
        dnnl::memory::dims b_strides = {strb2, strb0, strb1};
        const auto b_in_md = dnnl::memory::desc(b_dims, bt, b_strides);

        dnnl::memory::dims c_dims = { std::max(batches_a, batches_b), m, n};
        dnnl::memory::dims c_strides = {m*n, 1,  m };
        const auto c_md    = dnnl::memory::desc(c_dims, ct, c_strides);
        dnnl::primitive_attr primitive_attr;
        primitive_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

#ifdef GGML_SYCL_F16
        primitive_attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
#endif
        if (accumulate) {
            dnnl::post_ops post_ops;
            post_ops.append_sum(1.0f);
            primitive_attr.set_post_ops(post_ops);
        }

        ggml_backend_sycl_context::dnnl_matmul_key key;
        key.m = m; key.n = n; key.k = k;
        key.at = (int) at; key.bt = (int) bt; key.ct = (int) ct;
        key.stra0 = stra0; key.stra1 = stra1; key.stra2 = stra2;
        key.strb0 = strb0; key.strb1 = strb1; key.strb2 = strb2;
        key.ba = batches_a; key.bb = batches_b;
        key.accumulate = accumulate;
        key.eng = (const void *) eng.get();
        dnnl::matmul::primitive_desc * pd_ptr = nullptr;
        dnnl::matmul * prim_ptr = nullptr;
        for (auto & e : ctx.dnnl_matmul_cache) {
            if (e.key == key) {
                pd_ptr = &e.pd;
                prim_ptr = &e.prim;
                break;
            }
        }
        if (pd_ptr == nullptr) {
            if (ctx.dnnl_matmul_cache.size() >= 256) {
                ctx.dnnl_matmul_cache.clear();
            }
            dnnl::matmul::primitive_desc pd(eng, a_in_md, b_in_md, c_md, primitive_attr);
            dnnl::matmul prim(pd);
            ctx.dnnl_matmul_cache.push_back({ key, pd, prim });
            pd_ptr = &ctx.dnnl_matmul_cache.back().pd;
            prim_ptr = &ctx.dnnl_matmul_cache.back().prim;
        }
        auto & matmul_pd = *pd_ptr;
        auto & matmul_prim = *prim_ptr;

        auto a_mem = dnnl::memory(a_in_md, eng, const_cast<void*>(a));
        auto b_mem = dnnl::memory(b_in_md, eng, const_cast<void*>(b));
        auto c_mem = dnnl::memory(matmul_pd.dst_desc(), eng, c);

        const auto scratchpad_md = matmul_pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = scratchpad_md.get_size() > 0 ? scratchpad.alloc(scratchpad_md.get_size()) : nullptr;
        auto scratchpad_mem = dnnl::memory(scratchpad_md, eng, scratchpad_ptr);

        std::unordered_map<int, dnnl::memory> matmul_args;
        matmul_args.insert({ DNNL_ARG_SRC, a_mem });
        matmul_args.insert({ DNNL_ARG_WEIGHTS, b_mem });

        matmul_args.insert({ DNNL_ARG_DST, c_mem });
        matmul_args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });

        matmul_prim.execute(stream, matmul_args);
    }

    static void row_gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q) {

        gemm(ctx, m, n, k, a, at, 1, k, k * m, b, bt, 1, k, n * k, c, ct, q, 1, 1);
    }

    static void row_gemm_kslice(ggml_backend_sycl_context & ctx, int m, int n, int k_full, int k_slice,
        const void * a, const void * b, void * c, const queue_ptr & q, bool accumulate) {

        gemm(ctx, m, n, k_slice, a, dt::f16, 1, k_slice, k_slice * m,
             b, dt::f16, 1, k_full, n * k_full, c, dt::f32, q, 1, 1, accumulate);
    }
};

#endif

#endif // GGML_SYCL_GEMM_HPP
