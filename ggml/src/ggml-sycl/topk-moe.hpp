#ifndef GGML_SYCL_TOPK_MOE_HPP
#define GGML_SYCL_TOPK_MOE_HPP

#include "common.hpp"

// Detect a fusable op subgraph starting at cgraph node `i` and, if found, dispatch the fused
// kernel. Returns the number of *following* nodes consumed (0 = no fusion applies at i).
int ggml_sycl_fuse(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

int ggml_sycl_fuse_topk_moe(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

int ggml_sycl_fuse_moe_epilogue(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

// Collect the MUL_MAT_ID dst tensors consumed by fused MoE epilogues in this graph.
void ggml_sycl_collect_moe_epilogue_experts(const ggml_cgraph * cgraph, std::vector<const ggml_tensor *> & out);

#endif  // GGML_SYCL_TOPK_MOE_HPP
