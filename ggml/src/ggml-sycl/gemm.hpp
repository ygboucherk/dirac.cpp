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
        ggml_backend_sycl_context::dnnl_matmul_entry * entry_ptr = nullptr;
        for (auto & e : ctx.dnnl_matmul_cache) {
            if (e.key == key) {
                entry_ptr = &e;
                break;
            }
        }
        if (entry_ptr == nullptr) {
            if (ctx.dnnl_matmul_cache.size() >= 512) {
                ctx.dnnl_matmul_cache.clear();
            }
            dnnl::matmul::primitive_desc pd(eng, a_in_md, b_in_md, c_md, primitive_attr);
            dnnl::matmul prim(pd);
            ggml_backend_sycl_context::dnnl_matmul_entry entry;
            entry.key = key;
            entry.pd = pd;
            entry.prim = prim;
            entry.a_mem = dnnl::memory(a_in_md, eng, DNNL_MEMORY_NONE);
            entry.b_mem = dnnl::memory(b_in_md, eng, DNNL_MEMORY_NONE);
            entry.c_mem = dnnl::memory(c_md, eng, DNNL_MEMORY_NONE);
            entry.sp_mem = dnnl::memory(pd.scratchpad_desc(), eng, DNNL_MEMORY_NONE);
            ctx.dnnl_matmul_cache.push_back(std::move(entry));
            entry_ptr = &ctx.dnnl_matmul_cache.back();
        }
        auto & entry = *entry_ptr;
        entry.a_mem.set_data_handle(const_cast<void *>(a));
        entry.b_mem.set_data_handle(const_cast<void *>(b));
        entry.c_mem.set_data_handle(c);

        const auto scratchpad_md = entry.pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        if (scratchpad_md.get_size() > 0) {
            void * scratchpad_ptr = scratchpad.alloc(scratchpad_md.get_size());
            entry.sp_mem.set_data_handle(scratchpad_ptr);
        }
        dnnl_exec_arg_t exec_args[4] = {
            { DNNL_ARG_SRC, entry.a_mem.get() },
            { DNNL_ARG_WEIGHTS, entry.b_mem.get() },
            { DNNL_ARG_DST, entry.c_mem.get() },
            { DNNL_ARG_SCRATCHPAD, entry.sp_mem.get() },
        };
        dnnl::error::wrap_c_api(
            dnnl_primitive_execute(entry.prim.get(), stream.get(), 4, exec_args),
            "could not execute matmul");
    }

    // GQA batched matmul: broadcast one KV head across rep Q heads in a single 4D primitive.
    static void gemm_gqa(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t n_kv, dnnl_dim_t rep) {

        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        dnnl::memory::dims a_dims = {n_kv, 1, m, k};
        dnnl::memory::dims a_strides = {stra2, 0, stra1, stra0};
        const auto a_in_md = dnnl::memory::desc(a_dims, at, a_strides);

        dnnl::memory::dims b_dims = {n_kv, rep, k, n};
        dnnl::memory::dims b_strides = {rep * strb2, strb2, strb0, strb1};
        const auto b_in_md = dnnl::memory::desc(b_dims, bt, b_strides);

        dnnl::memory::dims c_dims = {n_kv, rep, m, n};
        dnnl::memory::dims c_strides = {rep * m * n, m * n, 1, m};
        const auto c_md = dnnl::memory::desc(c_dims, ct, c_strides);

        dnnl::primitive_attr primitive_attr;
        primitive_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
#ifdef GGML_SYCL_F16
        primitive_attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
#endif
        ggml_backend_sycl_context::dnnl_matmul_key key;
        key.m = m; key.n = n; key.k = k;
        key.at = (int) at; key.bt = (int) bt; key.ct = (int) ct;
        key.stra0 = stra0; key.stra1 = stra1; key.stra2 = stra2;
        key.strb0 = strb0; key.strb1 = strb1; key.strb2 = strb2;
        key.gqa_kv = n_kv; key.gqa_rep = rep;
        key.eng = (const void *) eng.get();
        ggml_backend_sycl_context::dnnl_matmul_entry * entry_ptr = nullptr;
        for (auto & e : ctx.dnnl_matmul_cache) {
            if (e.key == key) {
                entry_ptr = &e;
                break;
            }
        }
        if (entry_ptr == nullptr) {
            if (ctx.dnnl_matmul_cache.size() >= 512) {
                ctx.dnnl_matmul_cache.clear();
            }
            dnnl::matmul::primitive_desc pd(eng, a_in_md, b_in_md, c_md, primitive_attr);
            dnnl::matmul prim(pd);
            ggml_backend_sycl_context::dnnl_matmul_entry entry;
            entry.key = key;
            entry.pd = pd;
            entry.prim = prim;
            entry.a_mem = dnnl::memory(a_in_md, eng, DNNL_MEMORY_NONE);
            entry.b_mem = dnnl::memory(b_in_md, eng, DNNL_MEMORY_NONE);
            entry.c_mem = dnnl::memory(c_md, eng, DNNL_MEMORY_NONE);
            entry.sp_mem = dnnl::memory(pd.scratchpad_desc(), eng, DNNL_MEMORY_NONE);
            ctx.dnnl_matmul_cache.push_back(std::move(entry));
            entry_ptr = &ctx.dnnl_matmul_cache.back();
        }
        auto & entry = *entry_ptr;
        entry.a_mem.set_data_handle(const_cast<void *>(a));
        entry.b_mem.set_data_handle(const_cast<void *>(b));
        entry.c_mem.set_data_handle(c);
        const auto scratchpad_md = entry.pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        if (scratchpad_md.get_size() > 0) {
            void * scratchpad_ptr = scratchpad.alloc(scratchpad_md.get_size());
            entry.sp_mem.set_data_handle(scratchpad_ptr);
        }
        dnnl_exec_arg_t exec_args[4] = {
            { DNNL_ARG_SRC, entry.a_mem.get() },
            { DNNL_ARG_WEIGHTS, entry.b_mem.get() },
            { DNNL_ARG_DST, entry.c_mem.get() },
            { DNNL_ARG_SCRATCHPAD, entry.sp_mem.get() },
        };
        dnnl::error::wrap_c_api(
            dnnl_primitive_execute(entry.prim.get(), stream.get(), 4, exec_args),
            "could not execute matmul");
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
