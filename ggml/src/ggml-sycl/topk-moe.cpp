#include <cfloat>
#include <initializer_list>
#include <vector>

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "topk-moe.hpp"

// SYCL port of ggml-cuda/topk-moe.cu. The kernel is a translation of the CUDA no-PDL path of
// topk_moe_cuda, including the routing bias. The fusion-detection helpers below are ported
// near-verbatim from ggml-cuda.cu (pure graph / pointer inspection, backend-agnostic).

struct ggml_sycl_topk_moe_args {
    bool sigmoid{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool scale{};
};

struct topk_moe_config {
    bool use_sigmoid;
    bool with_norm;
    bool delayed_softmax;
};

// warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path
template <int experts_per_thread, bool use_limit>
static inline void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = sycl::fmax(max_val, vals[i]);
        }
    }
    max_val = warp_reduce_max<WARP_SIZE>(max_val);

    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = sycl::exp(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }
    sum = warp_reduce_sum<WARP_SIZE>(sum);

    const float inv_sum = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = lane + i * WARP_SIZE;
        if (!use_limit || idx < limit) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
static inline void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * WARP_SIZE;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + sycl::exp(-vals[i])) : -INFINITY;
    }
}

/*
    This kernel does the following:
    1. optionally softmax/sigmoid over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as a fusion of the softmax->top-k->get_rows pipeline for MoE models.
    One sub-group handles one row/token, mirroring topk_moe_cuda's one-warp-per-row layout.
*/
template <int n_experts>
static void topk_moe_kernel(const float * __restrict__ logits,
                            float * __restrict__       weights,
                            int32_t * __restrict__     ids,
                            const float * __restrict__ bias,
                            const int                  n_rows,
                            const int                  n_expert_used,
                            const float                clamp_val,
                            const float                scale_val,
                            const topk_moe_config       config) {
    auto      item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    const int row       = item_ct1.get_group(0);
    if (row >= n_rows) {
        return;
    }
    const int lane = item_ct1.get_local_id(0);

    logits  += (size_t) n_experts * row;
    weights += (size_t) n_expert_used * row;
    ids     += (size_t) n_experts * row;  // ids row stride is n_experts (matches the argsort tensor)

    constexpr int experts_per_thread = (n_experts > WARP_SIZE) ? n_experts / WARP_SIZE : 1;

    float wt[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }
#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        const int expert  = i + lane;
        wt[i / WARP_SIZE] = (n_experts % WARP_SIZE == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
            sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        } else {
            softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs. NaN comparisons
    // always return false, which would cause the same expert to be selected repeatedly.
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (sycl::isnan(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection uses wt + bias; the stored weights stay the unbiased wt, like get_rows(probs, ids)
    float selection_wt[experts_per_thread];
    if (bias != nullptr) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += WARP_SIZE) {
            const int expert = i + lane;
            selection_wt[i / WARP_SIZE] =
                (n_experts % WARP_SIZE == 0 || expert < n_experts) ? wt[i / WARP_SIZE] + bias[expert] : -INFINITY;
            if (sycl::isnan(selection_wt[i / WARP_SIZE])) {
                selection_wt[i / WARP_SIZE] = -FLT_MAX;
            }
        }
    }

    // each thread now holds either a portion of the softmax distribution or the raw logits. Do the
    // argmax reduce over n_expert_used, each time marking the selected expert as -inf to exclude it
    // from the next iteration.

    float wt_sum = 0.f;
    float output_weights[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    const sycl::sub_group sg = item_ct1.get_sub_group();

    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = lane;
        if (bias != nullptr) {
            float max_val_s = selection_wt[0];
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = lane + i * WARP_SIZE;
                if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }
#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                const float val    = dpct::permute_sub_group_by_xor(sg, max_val, mask);
                const float val_s  = dpct::permute_sub_group_by_xor(sg, max_val_s, mask);
                const int   expert = dpct::permute_sub_group_by_xor(sg, max_expert, mask);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (WARP_SIZE - 1)) == lane) {
                selection_wt[max_expert / WARP_SIZE] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = lane + i * WARP_SIZE;
                if ((n_experts % WARP_SIZE == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }
#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                const float val    = dpct::permute_sub_group_by_xor(sg, max_val, mask);
                const int   expert = dpct::permute_sub_group_by_xor(sg, max_expert, mask);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            if ((max_expert & (WARP_SIZE - 1)) == lane) {
                wt[max_expert / WARP_SIZE] = -INFINITY;
            }
        }

        if ((k & (WARP_SIZE - 1)) == lane) {
            output_weights[k / WARP_SIZE] = max_val;
        }
        if ((max_expert & (WARP_SIZE - 1)) == lane) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum          = warp_reduce_sum<WARP_SIZE>(wt_sum);
        wt_sum          = sycl::fmax(wt_sum, clamp_val);
        const float inv = 1.0f / wt_sum;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, lane);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * WARP_SIZE + lane;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

template <int n_experts>
static void launch_topk_moe(queue_ptr stream, const float * logits, float * weights, int32_t * ids, const float * bias,
                            int n_rows, int n_expert_used, float clamp_val, float scale_val, const topk_moe_config & config) {
    const sycl::range<1> block_dims(WARP_SIZE);
    const sycl::range<1> block_nums(n_rows);
    stream->parallel_for(sycl::nd_range<1>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             topk_moe_kernel<n_experts>(logits, weights, ids, bias, n_rows, n_expert_used, clamp_val,
                                                        scale_val, config);
                             GGML_UNUSED(item_ct1);
                         });
}

static void ggml_sycl_op_topk_moe(ggml_backend_sycl_context &     ctx,
                                  const ggml_tensor *             logits,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             clamp,
                                  const ggml_tensor *             scale,
                                  const ggml_tensor *             bias,
                                  const ggml_sycl_topk_moe_args & args) {
    GGML_ASSERT(logits->type  == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type     == GGML_TYPE_I32);

    const int n_experts     = logits->ne[0];
    const int n_rows        = logits->ne[1];
    const int n_expert_used = weights->ne[1];

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    const float * bias_d    = bias ? (const float *) bias->data : nullptr;

    const bool  with_norm = clamp != nullptr;
    const float clamp_val = clamp ? ggml_get_op_params_f32(clamp, 0) : -INFINITY;
    const float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    topk_moe_config config;
    config.use_sigmoid     = args.sigmoid;
    config.with_norm       = with_norm;
    config.delayed_softmax = args.delayed_softmax;

    queue_ptr stream = ctx.stream();
    ggml_sycl_set_device(ctx.device);

    switch (n_experts) {
        case 1:
            launch_topk_moe<1>(stream, logits_d, weights_d, ids_d, bias_d, n_rows, n_expert_used, clamp_val,
                               scale_val, config);
            break;
        case 2:
            launch_topk_moe<2>(stream, logits_d, weights_d, ids_d, bias_d, n_rows, n_expert_used, clamp_val,
                               scale_val, config);
            break;
        case 4:
            launch_topk_moe<4>(stream, logits_d, weights_d, ids_d, bias_d, n_rows, n_expert_used, clamp_val,
                               scale_val, config);
            break;
        case 8:
            launch_topk_moe<8>(stream, logits_d, weights_d, ids_d, bias_d, n_rows, n_expert_used, clamp_val,
                               scale_val, config);
            break;
        case 16:
            launch_topk_moe<16>(stream, logits_d, weights_d, ids_d, bias_d, n_rows, n_expert_used, clamp_val,
                                scale_val, config);
            break;
        case 32:
            launch_topk_moe<32>(stream, logits_d, weights_d, ids_d, bias_d, n_rows, n_expert_used, clamp_val,
                                scale_val, config);
            break;
        case 64:
            launch_topk_moe<64>(stream, logits_d, weights_d, ids_d, bias_d, n_rows, n_expert_used, clamp_val,
                                scale_val, config);
            break;
        case 128:
            launch_topk_moe<128>(stream, logits_d, weights_d, ids_d, bias_d, n_rows, n_expert_used, clamp_val,
                                 scale_val, config);
            break;
        case 256:
            launch_topk_moe<256>(stream, logits_d, weights_d, ids_d, bias_d, n_rows, n_expert_used, clamp_val,
                                 scale_val, config);
            break;
        case 512:
            launch_topk_moe<512>(stream, logits_d, weights_d, ids_d, bias_d, n_rows, n_expert_used, clamp_val,
                                 scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

static bool ggml_sycl_should_use_topk_moe(const ggml_tensor * gating_op, const ggml_tensor * weights,
                                          const ggml_tensor * logits, const ggml_tensor * ids) {
    const int n_expert = ids->nb[1] / ids->nb[0];
    if ((n_expert & (n_expert - 1)) != 0 || n_expert > 512) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        float scale    = 1.0f;
        float max_bias = 0.0f;

        memcpy(&scale, (const float *) gating_op->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) gating_op->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(gating_op->src[0])) {
            return false;
        }
        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }
        // don't fuse when masks or sinks are present
        if (gating_op->src[1] || gating_op->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        if (ggml_get_unary_op(gating_op) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
    }

    return true;
}

// ported from ggml_cuda_topk_moe_fusion - pure graph inspection, backend-agnostic
static bool ggml_sycl_topk_moe_fusion(const ggml_cgraph * cgraph, int node_idx, ggml_sycl_topk_moe_args & args) {
    args = ggml_sycl_topk_moe_args{};

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        if (ggml_get_unary_op(nodes[node_idx]) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
        args.sigmoid = true;
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT -> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // at this point we can check for norm + scale; everything is now at least valid up to the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        // check RESHAPE -> SUM_ROWS -> CLAMP -> DIV -> RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// ported from ggml_cuda_check_fusion_memory_ranges - pure pointer/range inspection
static bool ggml_sycl_check_fusion_memory_ranges(const ggml_cgraph * cgraph, const int node_idx,
                                                 const int node_count, const int * out_nodes, const int out_count,
                                                 const bool is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // exception for topk-moe, as each row is read entirely before writing
    if (ggml_nrows(cgraph->nodes[node_idx]) == 1 && is_topk_moe) {
        return true;
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // loop over all srcs of all nodes in the fusion. If the src overlaps the destination and
            // the src is not an intermediate node that's being elided, then disable fusion.
            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// MUL(scale) MUL(weights) VIEW x n_used ADD x (n_used-1): the MoE down-projection epilogue.
// The graph reads the expert-major [n_embd, n_used, n_tokens] output n_used times; one kernel
// writes moe_out, keeping the same mul-then-add order per element.
struct ggml_sycl_moe_epilogue_args {
    const ggml_tensor * experts = nullptr; // [n_embd, n_used, n_tokens]
    const ggml_tensor * scale   = nullptr; // [1, n_used, n_tokens], may be null
    const ggml_tensor * weights = nullptr; // [1, n_used, n_tokens]
    ggml_tensor *       dst     = nullptr; // [n_embd, n_tokens]
    int                 n_nodes = 0;
};

// one work-group per token, serial over the experts
static void moe_epilogue_kernel(const float * experts, const float * scale, const float * weights, float * dst,
                                const int n_embd, const int n_used, const int64_t s_expert, const int64_t s_token,
                                const sycl::nd_item<1> & item_ct1) {
    const int64_t tok = item_ct1.get_group(0);
    const int     tid = item_ct1.get_local_id(0);
    const int     nth = item_ct1.get_local_range(0);

    const float * e = experts + tok*s_token;
    const float * w = weights + tok*n_used;
    const float * s = scale ? scale + tok*n_used : nullptr;
    float       * o = dst + tok*n_embd;

    for (int j = tid; j < n_embd; j += nth) {
        float acc = e[j];
        if (s) {
            acc *= s[0];
        }
        acc *= w[0];
        for (int i = 1; i < n_used; ++i) {
            float v = e[j + i*s_expert];
            if (s) {
                v *= s[i];
            }
            v *= w[i];
            acc += v;
        }
        o[j] = acc;
    }
}

// compact variant: experts is the row-major [valid_rows, n_embd] MMID buffer and row_map maps
// (token, slot) to its compact row, or -1 when the slot was dropped by the router.
static void moe_epilogue_compact_kernel(const float * experts, const int32_t * row_map, const float * scale,
                                        const float * weights, float * dst, const int n_embd, const int n_used,
                                        int32_t * l_rows, float * l_ws, float * l_ss,
                                        const sycl::nd_item<1> & item_ct1) {
    const int64_t tok = item_ct1.get_group(0);
    const int     tid = item_ct1.get_local_id(0);
    const int     nth = item_ct1.get_local_range(0);

    if (tid < n_used) {
        l_rows[tid] = row_map[tok*n_used + tid];
        l_ws[tid]   = weights[tok*n_used + tid];
        l_ss[tid]   = scale ? scale[tok*n_used + tid] : 1.0f;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);

    float * o = dst + tok*n_embd;
    for (int j = tid; j < n_embd; j += nth) {
        float acc = 0.0f;
        for (int i = 0; i < n_used; ++i) {
            const int32_t row = l_rows[i];
            if (row < 0) {
                continue;
            }
            float v = experts[(size_t) row*n_embd + j];
            v *= l_ss[i];
            v *= l_ws[i];
            acc += v;
        }
        o[j] = acc;
    }
}

static void ggml_sycl_op_moe_epilogue(ggml_backend_sycl_context & ctx, const ggml_sycl_moe_epilogue_args & args) {
    GGML_ASSERT(args.experts->type == GGML_TYPE_F32 && args.weights->type == GGML_TYPE_F32);

    const int n_embd = (int) args.experts->ne[0];
    const int n_used = (int) args.experts->ne[1];
    const int n_tok  = (int) args.experts->ne[2];

    const float * scale_d   = args.scale ? (const float *) args.scale->data : nullptr;
    const float * weights_d = (const float *) args.weights->data;
    float       * dst_d     = (float *) args.dst->data;

    queue_ptr stream = ctx.stream();
    ggml_sycl_set_device(ctx.device);

    const sycl::range<1> block_dims(256);
    const sycl::range<1> block_nums(n_tok);

    const bool use_compact = ctx.mmid.compact_valid && ctx.mmid.compact_target == args.experts &&
        ctx.mmid.compact_n_embd == n_embd && ctx.mmid.compact_n_used == n_used &&
        ctx.mmid.compact_n_tok == n_tok && ctx.mmid.compact_ptr != nullptr &&
        ctx.mmid.compact_map_ptr != nullptr;
    if (use_compact) {
        const float   * experts_d = (const float *) ctx.mmid.compact_ptr;
        const int32_t * row_map_d = (const int32_t *) ctx.mmid.compact_map_ptr;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<int32_t, 1> l_rows(n_used, cgh);
            sycl::local_accessor<float, 1>   l_ws(n_used, cgh);
            sycl::local_accessor<float, 1>   l_ss(n_used, cgh);
            cgh.parallel_for(sycl::nd_range<1>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<1> item_ct1) {
                                 moe_epilogue_compact_kernel(experts_d, row_map_d, scale_d, weights_d, dst_d,
                                                             n_embd, n_used,
                                                             l_rows.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                             l_ws.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                             l_ss.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                             item_ct1);
                             });
        });
        ctx.pool().free(ctx.mmid.compact_map_ptr, ctx.mmid.compact_map_size);
        ctx.pool().free(ctx.mmid.compact_ptr, ctx.mmid.compact_size);
        ctx.mmid.compact_valid   = false;
        ctx.mmid.compact_target  = nullptr;
        ctx.mmid.compact_ptr     = nullptr;
        ctx.mmid.compact_map_ptr = nullptr;
        ctx.mmid.compact_size    = 0;
        ctx.mmid.compact_map_size = 0;
        return;
    }

    const float * experts_d = (const float *) args.experts->data;
    const int64_t s_expert  = args.experts->nb[1] / sizeof(float);
    const int64_t s_token   = args.experts->nb[2] / sizeof(float);
    stream->parallel_for(sycl::nd_range<1>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<1> item_ct1) {
                             moe_epilogue_kernel(experts_d, scale_d, weights_d, dst_d, n_embd, n_used, s_expert,
                                                 s_token, item_ct1);
                         });
}

static bool ggml_sycl_moe_epilogue_match(const ggml_cgraph * cgraph, int i, ggml_sycl_moe_epilogue_args & args) {
    const ggml_tensor * mul0 = cgraph->nodes[i];
    if (mul0->op != GGML_OP_MUL || mul0->src[0] == nullptr || mul0->src[1] == nullptr) {
        return false;
    }

    // the per-expert scale of build_lora_mm_id is a MUL of its own, before the router weights
    int                 i_wmul = i;
    const ggml_tensor * scale  = nullptr;
    if (i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
        cgraph->nodes[i + 1]->src[0] == mul0) {
        scale  = mul0->src[1];
        i_wmul = i + 1;
    }

    const ggml_tensor * wmul    = cgraph->nodes[i_wmul];
    const ggml_tensor * experts = mul0->src[0];
    const ggml_tensor * prev    = i_wmul == i ? experts : mul0;
    if (wmul->src[0] != prev && wmul->src[1] != prev) {
        return false;
    }
    const ggml_tensor * weights = wmul->src[0] == prev ? wmul->src[1] : wmul->src[0];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) ||
        experts->ne[3] != 1 || weights->ne[3] != 1) {
        return false;
    }

    const int64_t n_embd = experts->ne[0];
    const int64_t n_used = experts->ne[1];
    const int64_t n_tok  = experts->ne[2];
    // the op list is capped by ggml_can_fuse_subgraph
    if (n_used < 2 || n_used >= 16 || n_embd <= 0 || n_tok <= 0) {
        return false;
    }
    // the per-expert scale and the router weights broadcast over dim 0
    if (weights->ne[0] != 1 || weights->ne[1] != n_used || weights->ne[2] != n_tok) {
        return false;
    }
    if (scale && (scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || scale->ne[0] != 1 ||
                  scale->ne[1] != n_used || scale->ne[2] != n_tok || scale->ne[3] != 1)) {
        return false;
    }

    const int i_view = i_wmul + 1;

    // every expert is a strided view of the weighted down output
    for (int64_t v = 0; v < n_used; ++v) {
        if (i_view + v >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * view = cgraph->nodes[i_view + v];
        if (view->op != GGML_OP_VIEW || view->view_src != wmul || view->view_offs != (size_t) v*wmul->nb[1] ||
            view->type != GGML_TYPE_F32 || view->ne[0] != n_embd || view->ne[1] != n_tok ||
            view->ne[2] != 1 || view->ne[3] != 1) {
            return false;
        }
    }

    // then a linear chain of adds, in expert order
    const int     i_add = i_view + (int) n_used;
    ggml_tensor * dst   = nullptr;
    for (int64_t v = 1; v < n_used; ++v) {
        if (i_add + v - 1 >= cgraph->n_nodes) {
            return false;
        }
        ggml_tensor *       add      = cgraph->nodes[i_add + v - 1];
        const ggml_tensor * prev_add = v == 1 ? cgraph->nodes[i_view] : cgraph->nodes[i_add + v - 2];
        const ggml_tensor * view     = cgraph->nodes[i_view + v];
        if (add->op != GGML_OP_ADD ||
            !((add->src[0] == prev_add && add->src[1] == view) ||
              (add->src[1] == prev_add && add->src[0] == view))) {
            return false;
        }
        dst = add;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != n_embd || dst->ne[1] != n_tok ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    std::vector<ggml_op> ops;
    ops.push_back(GGML_OP_MUL);
    if (scale) {
        ops.push_back(GGML_OP_MUL);
    }
    ops.insert(ops.end(), (size_t) n_used, GGML_OP_VIEW);
    ops.insert(ops.end(), (size_t) n_used - 1, GGML_OP_ADD);

    const int n_nodes      = (int) ops.size();
    const int out_nodes[1] = { i_add + (int) n_used - 2 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n_nodes, ops.data(), out_nodes, 1) ||
        !ggml_sycl_check_fusion_memory_ranges(cgraph, i, n_nodes, out_nodes, 1)) {
        return false;
    }

    args.experts = experts;
    args.scale   = scale;
    args.weights = weights;
    args.dst     = dst;
    args.n_nodes = n_nodes;
    return true;
}

void ggml_sycl_collect_moe_epilogue_experts(const ggml_cgraph * cgraph, std::vector<const ggml_tensor *> & out) {
    out.clear();
    if (!g_ggml_sycl_enable_fusion) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL) {
            continue;
        }
        ggml_sycl_moe_epilogue_args args;
        if (ggml_sycl_moe_epilogue_match(cgraph, i, args) && args.experts->op == GGML_OP_MUL_MAT_ID) {
            out.push_back(args.experts);
        }
    }
}

int ggml_sycl_fuse_moe_epilogue(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_sycl_moe_epilogue_args args;
    if (!ggml_sycl_moe_epilogue_match(cgraph, i, args)) {
        return 0;
    }

    GGML_SYCL_DEBUG("[SYCL] fuse moe_epilogue: node %d, n_embd = %d, n_used = %d, n_tokens = %d, scale = %d\n", i,
                    (int) args.experts->ne[0], (int) args.experts->ne[1], (int) args.experts->ne[2],
                    args.scale != nullptr);

    ggml_sycl_op_moe_epilogue(ctx, args);
    return args.n_nodes - 1;
}

int ggml_sycl_fuse(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion) {
        return 0;
    }

    const int n_topk = ggml_sycl_fuse_topk_moe(ctx, cgraph, i);
    if (n_topk != 0) {
        return n_topk;
    }

    return ggml_sycl_fuse_moe_epilogue(ctx, cgraph, i);
}

int ggml_sycl_fuse_topk_moe(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];

    if (node->op != GGML_OP_UNARY && node->op != GGML_OP_SOFT_MAX && node->op != GGML_OP_ARGSORT) {
        return 0;
    }

    ggml_sycl_topk_moe_args args;
    if (!ggml_sycl_topk_moe_fusion(cgraph, i, args)) {
        return 0;
    }

    const ggml_tensor * logits  = node->src[0];
    ggml_tensor *       weights = nullptr;
    ggml_tensor *       ids     = nullptr;
    const ggml_tensor * bias    = nullptr;
    const ggml_tensor * clamp   = nullptr;
    const ggml_tensor * scale   = nullptr;

    std::vector<ggml_op> ops;
    int                  out_nodes[2];

    if (!args.delayed_softmax) {
        const ggml_op gating_op = args.sigmoid ? GGML_OP_UNARY : GGML_OP_SOFT_MAX;
        ops.insert(ops.end(), { gating_op, GGML_OP_RESHAPE });
        if (args.prob_bias) {
            ops.push_back(GGML_OP_ADD);
            bias = cgraph->nodes[i + (int) ops.size() - 1]->src[1];
            // the kernel reads a flat [n_expert] bias
            if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || ggml_nelements(bias) != logits->ne[0]) {
                return 0;
            }
        }
        ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
        out_nodes[0] = i + (int) ops.size() - 2;
        ids          = cgraph->nodes[out_nodes[0]];

        if (args.norm) {
            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
            clamp = cgraph->nodes[i + (int) ops.size() - 3];
        }
        if (args.scale) {
            ops.insert(ops.end(), { GGML_OP_SCALE });
            scale = cgraph->nodes[i + (int) ops.size() - 1];
        }

        weights      = cgraph->nodes[i + (int) ops.size() - 1];
        out_nodes[1] = i + (int) ops.size() - 1;

        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
            ggml_sycl_should_use_topk_moe(node, weights, logits, ids) &&
            ggml_sycl_check_fusion_memory_ranges(cgraph, i, (int) ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
            GGML_SYCL_DEBUG("[SYCL] fuse topk_moe: node %d, n_expert = %d, n_rows = %d, bias = %d\n", i,
                            (int) logits->ne[0], (int) logits->ne[1], bias != nullptr);
            ggml_sycl_op_topk_moe(ctx, logits, weights, ids, clamp, scale, bias, args);
            return (int) ops.size() - 1;
        }
    } else if (!args.norm && !args.prob_bias) {
        // gpt-oss style: argsort -> view -> get_rows -> reshape -> softmax -> reshape, no norm/bias
        ops.insert(ops.end(),
                   { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_SOFT_MAX,
                     GGML_OP_RESHAPE });
        weights                     = cgraph->nodes[i + 5];
        ids                         = cgraph->nodes[i + 1];
        const ggml_tensor * softmax = cgraph->nodes[i + 4];
        out_nodes[0]                = i + 1;
        out_nodes[1]                = i + 5;

        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
            ggml_sycl_should_use_topk_moe(softmax, weights, logits, ids) &&
            ggml_sycl_check_fusion_memory_ranges(cgraph, i, (int) ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
            ggml_sycl_op_topk_moe(ctx, logits, weights, ids, clamp, scale, bias, args);
            return (int) ops.size() - 1;
        }
    }

    return 0;
}
