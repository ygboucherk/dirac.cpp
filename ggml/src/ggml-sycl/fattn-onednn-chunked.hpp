#pragma once

#include "common.hpp"

bool ggml_sycl_fattn_onednn_chunked_supported(const ggml_tensor * dst, int device);

void ggml_sycl_flash_attn_ext_onednn_chunked(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
