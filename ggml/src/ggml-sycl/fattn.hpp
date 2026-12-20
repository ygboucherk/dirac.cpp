//
// MIT license
// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_FATTN_HPP
#define GGML_SYCL_FATTN_HPP

#include "common.hpp"

void ggml_sycl_flash_attn_ext(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// TILE can read q4_0 K/V directly for the folded Inkling 2 path (head dim 128, 3 GQA heads).
inline bool ggml_sycl_fattn_tile_native_q4_0(const ggml_tensor * dst) {
    if (dst->op != GGML_OP_FLASH_ATTN_EXT || !dst->src[6] || dst->src[5] != nullptr) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (!Q || !K || !V || K->type != GGML_TYPE_Q4_0 || V->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (Q->ne[0] != 128 || K->ne[0] != 128 || V->ne[0] != 128 || Q->ne[3] != 1) {
        return false;
    }
    if (Q->ne[1] < 32 || K->ne[1] <= 0 || V->ne[1] != K->ne[1] || K->ne[2] <= 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    if ((Q->ne[2] / K->ne[2]) % 3 != 0) {
        return false;
    }
    const size_t blk = sizeof(block_q4_0);
    for (const ggml_tensor * t : { K, V }) {
        if (t->ne[0] % QK4_0 != 0 || t->nb[0] != blk) {
            return false;
        }
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % blk != 0) {
                return false;
            }
        }
    }
    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    return logit_softcap == 0.0f;
}

bool ggml_sycl_flash_attn_ext_supported(int device, const ggml_tensor * dst);

// Reports if flash attention waits on the host (oneMKL or the chunked mask scan)
bool ggml_sycl_flash_attn_ext_needs_sync(int device, const ggml_tensor * dst);

// Reports if flash attention runs this node with an oneDNN kernel
bool ggml_sycl_flash_attn_ext_uses_onednn(int device, const ggml_tensor * dst);

// Scratch that flash attention needs beyond the output tensor
struct ggml_sycl_fattn_extra {
    uintptr_t K_buffer_ptr     = 0;   // F16 copy of the K cache
    uintptr_t V_buffer_ptr     = 0;   // F16 copy of the V cache
    uintptr_t Q_buffer_ptr     = 0;   // dense F16 copy of Q, oneDNN only
    uintptr_t scale_buffer_ptr = 0;   // the softmax scale as an F16 scalar, oneDNN only
    uintptr_t out_buffer_ptr   = 0;   // F16 SDPA output before conversion to F32, oneDNN only
    uintptr_t chunk_Q_ptr      = 0;   // F16 Q pack for chunked oneDNN FA
    uintptr_t chunk_K_ptr      = 0;   // F16 K chunk staging
    uintptr_t chunk_V_ptr      = 0;   // F16 V chunk staging
    uintptr_t chunk_KQ_ptr     = 0;   // F32 KQ chunk scores
    uintptr_t chunk_S_ptr      = 0;   // F16 softmax weights
    uintptr_t chunk_O_ptr      = 0;   // F32 VKQ chunk output
    uintptr_t chunk_row_max_ptr = 0;  // F32 per-row max state
    uintptr_t chunk_row_sum_ptr = 0;  // F32 per-row sum state
    uintptr_t chunk_rescale_ptr = 0;  // F32 per-row rescale state
    uintptr_t end              = 0;   // one past the last reserved byte; sizes the allocation
};

// ggml_sycl_fattn_get_extra() is the single source of truth for the layout: it both sizes
// the reservation and hands out the pointers, so the two cannot disagree.
// Each field is the address of one reserved block, or 0 if that block was not reserved,
// in which case the caller allocates from the scratch pool instead.
ggml_sycl_fattn_extra ggml_sycl_fattn_get_extra(const ggml_tensor * dst, int device);

size_t ggml_sycl_flash_attn_ext_get_alloc_size(const ggml_tensor * dst, int device);

void ggml_sycl_flash_attn_ext_mkl(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#endif // GGML_SYCL_FATTN_HPP
