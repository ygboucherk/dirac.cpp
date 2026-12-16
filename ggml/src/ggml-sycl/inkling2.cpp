#include "inkling2.hpp"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-inkling2.h"

#include <algorithm>

static bool inkling2_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a->data || !b->data) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * a1 = a0 + ggml_nbytes(a);
    const char * b0 = (const char *) b->data;
    const char * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static bool inkling2_same_or_disjoint(const ggml_tensor * dst, const ggml_tensor * src) {
    if (!inkling2_overlap(dst, src)) {
        return true;
    }
    return dst->data == src->data && ggml_are_same_shape(dst, src) && ggml_are_same_stride(dst, src);
}

static bool inkling2_is_f32_rows(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

static bool inkling2_outside(const ggml_cgraph * cgraph, int i, int n, std::initializer_list<const ggml_tensor *> tensors) {
    for (const ggml_tensor * t : tensors) {
        if (t == nullptr) {
            continue;
        }
        for (int k = i; k < i + n && k < cgraph->n_nodes; ++k) {
            if (cgraph->nodes[k] == t) {
                return false;
            }
        }
    }
    return true;
}

static bool inkling2_permute_axes(const ggml_tensor * t, int a0, int a1, int a2, int a3) {
    return t->op == GGML_OP_PERMUTE && ggml_get_op_params_i32(t, 0) == a0 && ggml_get_op_params_i32(t, 1) == a1 &&
           ggml_get_op_params_i32(t, 2) == a2 && ggml_get_op_params_i32(t, 3) == a3;
}

static bool inkling2_match_mix(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    if (!ggml_inkling2::match_mix_chain(cgraph, i)) {
        return false;
    }

    const ggml_tensor * norm    = cgraph->nodes[i + 0];
    const ggml_tensor * concat  = cgraph->nodes[i + 1];
    const ggml_tensor * repeat  = cgraph->nodes[i + 4];
    const ggml_tensor * softmax = cgraph->nodes[i + 6];
    ggml_tensor       * dst     = cgraph->nodes[i + 7];

    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * p = concat->src[0];
    const ggml_tensor * q = repeat->src[0];

    const int64_t n     = x->ne[0];
    const int64_t n_tok = x->ne[2];
    const int64_t n_st  = concat->ne[1];
    const int64_t n_q   = repeat->ne[1];

    if (ggml_get_op_params_i32(concat, 0) != 1 || softmax->src[1] || softmax->src[2] ||
        ggml_get_op_params_f32(softmax, 1) != 0.0f) {
        return false;
    }
    if (!inkling2_is_f32_rows(x) || x->ne[1] != 1 || x->ne[3] != 1 || !inkling2_is_f32_rows(p) || p->ne[0] != n ||
        p->ne[2] != n_tok || p->ne[3] != 1 || n_st > 8 || !inkling2_is_f32_rows(q) || q->ne[0] != n ||
        q->ne[1] != n_q || q->ne[2] != 1 || q->ne[3] != 1 || n_q > 4 || repeat->ne[2] != n_tok ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != n || dst->ne[1] != n_q ||
        dst->ne[2] != n_tok || n > INT_MAX) {
        return false;
    }
    if (inkling2_overlap(dst, x) || inkling2_overlap(dst, p) || inkling2_overlap(dst, q)) {
        return false;
    }
    if (!inkling2_outside(cgraph, i, 8, { x, p, q })) {
        return false;
    }

    args.type        = GGML_SYCL_INKLING2_MIX;
    args.n_nodes     = 8;
    args.dst         = dst;
    args.mix_p       = p;
    args.mix_x       = x;
    args.mix_q       = q;
    args.mix_norm    = norm;
    args.mix_softmax = softmax;
    args.mix_concat  = concat;
    return true;
}

static bool inkling2_match_relbias(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    // MUL_MAT [SUB] PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT [CPY mask->F32] ADD [CPY -> F16]
    int  kq_b_idx = 0;
    bool has_sub  = false;
    if (!ggml_inkling2::match_relbias_proj_chain(cgraph, i, kq_b_idx, has_sub)) {
        return false;
    }
    const int off = has_sub ? 1 : 0;

    const ggml_tensor * proj  = cgraph->nodes[i + 0];
    const ggml_tensor * perm0 = cgraph->nodes[i + 1 + off];
    const ggml_tensor * cont0 = cgraph->nodes[i + 2 + off];
    const ggml_tensor * rows  = cgraph->nodes[i + 3 + off];
    const ggml_tensor * res   = cgraph->nodes[i + 4 + off];
    const ggml_tensor * perm1 = cgraph->nodes[i + 5 + off];
    const ggml_tensor * kq_b  = cgraph->nodes[kq_b_idx];

    if (!inkling2_permute_axes(perm0, 1, 0, 2, 3) || !inkling2_permute_axes(perm1, 2, 0, 1, 3)) {
        return false;
    }

    const ggml_tensor * tab = proj->src[0];
    const ggml_tensor * cur = proj->src[1];
    const ggml_tensor * pos = rows->src[1];
    const ggml_tensor * s   = has_sub ? cgraph->nodes[i + 1]->src[1] : nullptr;

    if (s && (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || s->ne[0] != 1 ||
              s->ne[1] != cur->ne[1] || s->ne[2] != cur->ne[2] || s->ne[3] != 1)) {
        return false;
    }

    // the padded bias table stays in the kernel, only the gathered bias is written
    if (tab->op != GGML_OP_PAD || tab->type != GGML_TYPE_F32 || tab->ne[3] != 1 ||
        tab->nb[0] != sizeof(float) || !ggml_is_contiguous(tab) || tab->ne[1] < 2) {
        return false;
    }
    if (cur->type != GGML_TYPE_F32 || cur->ne[0] != tab->ne[0] || cur->ne[2] != proj->ne[2] ||
        cur->ne[3] != 1 || cur->nb[0] != sizeof(float) || cur->ne[0] > 4096) {
        return false;
    }
    if (proj->type != GGML_TYPE_F32 || proj->ne[0] != tab->ne[1] || proj->ne[1] != cur->ne[1] ||
        pos->type != GGML_TYPE_I32 || pos->nb[0] != sizeof(int32_t) || pos->ne[2] != 1 || pos->ne[3] != 1 ||
        kq_b->type != GGML_TYPE_F32 || !ggml_is_contiguous(kq_b) || kq_b->ne[3] != 1 ||
        pos->ne[1] != kq_b->ne[1] ||
        cont0->ne[0] != cur->ne[1] || cont0->ne[1] != proj->ne[0] || cont0->ne[2] != proj->ne[2] ||
        rows->ne[0] != cur->ne[1] || rows->ne[1] != pos->ne[0] || rows->ne[2] != pos->ne[1] ||
        res->ne[0] != cur->ne[1] || res->ne[1] != pos->ne[0] || res->ne[2] != pos->ne[1] || res->ne[3] != 1 ||
        perm1->ne[0] != res->ne[1] || perm1->ne[1] != res->ne[2] || perm1->ne[2] != res->ne[0] ||
        perm1->ne[3] != res->ne[3] ||
        kq_b->ne[0] != perm1->ne[0] || kq_b->ne[1] != perm1->ne[1] || kq_b->ne[2] != perm1->ne[2] ||
        kq_b->ne[3] != perm1->ne[3] ||
        kq_b->ne[0] != pos->ne[0] || kq_b->ne[2] != cur->ne[1] ||
        pos->ne[0] > INT_MAX || tab->ne[1] > INT_MAX || cur->ne[2] > 65535 || cur->ne[1] > 65535) {
        return false;
    }

    // the mask is optional: the chain may end at the gathered bias, or continue with the
    // mask add (F32 mask) or a F16->F32 cast, the add, and a F32->F16 cast
    const ggml_tensor * mask = nullptr;
    int out_idx = kq_b_idx;

    const int add_idx0 = kq_b_idx + 1;
    if (add_idx0 < cgraph->n_nodes) {
        const ggml_tensor * n1 = cgraph->nodes[add_idx0];
        const ggml_tensor * mask32 = nullptr;
        const ggml_tensor * add = nullptr;
        int add_idx = -1;

        if (n1->op == GGML_OP_ADD) {
            add = n1;
            add_idx = add_idx0;
            mask32 = add->src[1];
        } else if (n1->op == GGML_OP_CPY && n1->src[1] == n1 && !(n1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                   ggml_node_get_use_count(cgraph, add_idx0) == 2 &&
                   add_idx0 + 1 < cgraph->n_nodes && cgraph->nodes[add_idx0 + 1]->op == GGML_OP_ADD) {
            mask32 = n1;
            add = cgraph->nodes[add_idx0 + 1];
            add_idx = add_idx0 + 1;
        }

        if (add && mask32 && add->src[0] == kq_b && add->src[1] == mask32 &&
            !(kq_b->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, kq_b_idx) == 1) {
            const bool has_cast = add_idx + 1 < cgraph->n_nodes && cgraph->nodes[add_idx + 1]->op == GGML_OP_CPY &&
                                  cgraph->nodes[add_idx + 1]->src[0] == add;
            const ggml_tensor * out = has_cast ? cgraph->nodes[add_idx + 1] : add;
            const ggml_tensor * m   = mask32->op == GGML_OP_CPY ? mask32->src[0] : mask32;

            if (m && (m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_F32) &&
                m->nb[0] == ggml_type_size(m->type) && ggml_is_contiguous(m) &&
                m->ne[0] == kq_b->ne[0] && m->ne[1] == kq_b->ne[1] && m->ne[2] == 1 && m->ne[3] == 1 &&
                mask32->type == GGML_TYPE_F32 && ggml_is_contiguous(mask32) &&
                ggml_are_same_shape(mask32, m) &&
                add->type == GGML_TYPE_F32 && ggml_are_same_shape(add, kq_b) &&
                (out->type == GGML_TYPE_F16 || out->type == GGML_TYPE_F32) && ggml_is_contiguous(out) &&
                ggml_are_same_shape(out, kq_b) &&
                (!has_cast || (!(add->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                               ggml_node_get_use_count(cgraph, add_idx) == 1)) &&
                !inkling2_overlap(out, tab) && !inkling2_overlap(out, cur) &&
                !inkling2_overlap(out, pos) && (!s || !inkling2_overlap(out, s)) &&
                !inkling2_overlap(out, m)) {
                mask    = m;
                out_idx = has_cast ? add_idx + 1 : add_idx;
            }
        }
    }

    args.type     = GGML_SYCL_INKLING2_RELBIAS;
    args.n_nodes  = out_idx - i + 1;
    args.dst      = cgraph->nodes[out_idx];
    args.rel_tab  = tab;
    args.rel_cur  = cur;
    args.rel_pos  = pos;
    args.rel_mask = mask;
    args.rel_sub  = s;
    return true;
}



static size_t inkling2_view_offset(const ggml_tensor * view) {
    size_t off = 0;
    memcpy(&off, view->op_params, sizeof(off));
    return off;
}

// if nodes[idx] is ADD(scale, residual) or ADD(residual, scale), return the residual
static const ggml_tensor * inkling2_add_residual(const ggml_cgraph * cgraph, int idx,
                                                 const ggml_tensor * scale, int & out) {
    if (idx >= cgraph->n_nodes || cgraph->nodes[idx]->op != GGML_OP_ADD) {
        return nullptr;
    }
    const ggml_tensor * add = cgraph->nodes[idx];
    if (add->src[0] == scale) {
        out = idx;
        return add->src[1];
    }
    if (add->src[1] == scale) {
        out = idx;
        return add->src[0];
    }
    return nullptr;
}

static bool inkling2_match_conv(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    // CONCAT [VIEW] CPY SSM_CONV RESHAPE (ADD SCALE | taps... ADD SCALE) [ADD]
    if (i + 5 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_CONCAT) {
        return false;
    }

    int j = i + 1;
    int last_idx = -1;
    while (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_VIEW) {
        if (cgraph->nodes[j]->view_src == cgraph->nodes[i]) {
            last_idx = j;
        }
        ++j;
    }
    if (last_idx < 0 || j + 4 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * concat = cgraph->nodes[i];
    const ggml_tensor * store  = cgraph->nodes[j];
    const ggml_tensor * conv   = cgraph->nodes[j + 1];
    const ggml_tensor * res    = cgraph->nodes[j + 2];

    if (store->op != GGML_OP_CPY || conv->op != GGML_OP_SSM_CONV || res->op != GGML_OP_RESHAPE) {
        return false;
    }

    const ggml_tensor * past = concat->src[0];
    const ggml_tensor * cur  = concat->src[1];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * last = store->src[0];
    const ggml_tensor * cell = store->src[1];

    if (ggml_get_op_params_i32(concat, 0) != 0 || conv->src[0] != concat || res->view_src != conv ||
        last != cgraph->nodes[last_idx] || last->view_src != concat) {
        return false;
    }
    if (past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) ||
        cur->type != GGML_TYPE_F32 || cur->nb[1] != sizeof(float) ||
        w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
        cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) ||
        w->ne[0] != past->ne[0] + 1 || w->ne[0] < 2 || w->ne[0] > 64 ||
        past->ne[1] != res->ne[0] || past->ne[2] != cur->ne[2] ||
        w->ne[1] != res->ne[0] || cur->ne[0] < 1 || cur->ne[1] != res->ne[0] ||
        res->ne[1] != cur->ne[0]*cur->ne[2] || cur->ne[3] != 1 ||
        cell->ne[0] != past->ne[0]*past->ne[1] || cell->ne[1] != past->ne[2]) {
        return false;
    }

    const ggml_tensor * residual = nullptr;
    const ggml_tensor * dyn3     = nullptr;
    int out = -1;
    int scale_idx = -1;
    int64_t concat_uses = 2;

    if (cgraph->nodes[j + 3]->op == GGML_OP_ADD) {
        const ggml_tensor * add   = cgraph->nodes[j + 3];
        const ggml_tensor * scale = cgraph->nodes[j + 4];

        if (scale->op != GGML_OP_SCALE || add->src[1] != res || add->src[0]->data != cur->data ||
            scale->src[0] != add || !ggml_are_same_shape(add->src[0], scale)) {
            return false;
        }
        out = j + 4;
        scale_idx = j + 4;
        residual = inkling2_add_residual(cgraph, j + 5, scale, out);
    } else if (cgraph->nodes[j + 3]->op == GGML_OP_VIEW) {
        const int64_t nc  = w->ne[0];
        const int64_t nch = res->ne[0];
        int idx = j + 3;
        const ggml_tensor * prev = res;

        for (int64_t lag = 0; lag < nc; ++lag) {
            if (idx + (lag == 0 ? 9 : 8) > cgraph->n_nodes) {
                return false;
            }

            const ggml_tensor * win = cgraph->nodes[idx];
            if (win->op != GGML_OP_VIEW || win->view_src != concat ||
                inkling2_view_offset(win) != (size_t) (nc - 1 - lag)*concat->nb[0] ||
                win->ne[0] != cur->ne[0] || win->ne[1] != cur->ne[1] || win->ne[2] != cur->ne[2]) {
                return false;
            }
            ++idx;

            const ggml_tensor * tr = cgraph->nodes[idx];
            if (tr->op != GGML_OP_TRANSPOSE || tr->src[0] != win) {
                return false;
            }
            ++idx;

            const ggml_tensor * cont = cgraph->nodes[idx];
            if (cont->op != GGML_OP_CONT || cont->src[0] != tr) {
                return false;
            }
            ++idx;

            const ggml_tensor * win3 = cgraph->nodes[idx];
            if (win3->op != GGML_OP_RESHAPE || win3->src[0] != cont ||
                win3->ne[0]*win3->ne[1]*win3->ne[2] != cur->ne[0]*cur->ne[1]*cur->ne[2]) {
                return false;
            }
            ++idx;

            if (lag == 0) {
                dyn3 = cgraph->nodes[idx];
                if (dyn3->op != GGML_OP_RESHAPE || dyn3->type != GGML_TYPE_F32 ||
                    dyn3->nb[0] != sizeof(float) || dyn3->ne[0] != nc || dyn3->ne[1] < 1 ||
                    dyn3->ne[2] != cur->ne[0]*cur->ne[2] || nch % dyn3->ne[1] != 0) {
                    return false;
                }
                ++idx;
            }

            const ggml_tensor * tap = cgraph->nodes[idx];
            if (tap->op != GGML_OP_VIEW || tap->view_src != dyn3->view_src ||
                inkling2_view_offset(tap) != dyn3->view_offs + (size_t) lag*dyn3->nb[0] ||
                tap->ne[0] != 1 || tap->ne[1] != dyn3->ne[1] || tap->ne[2] != dyn3->ne[2]) {
                return false;
            }
            ++idx;

            const ggml_tensor * mul = cgraph->nodes[idx];
            if (mul->op != GGML_OP_MUL || mul->src[0] != win3 || mul->src[1] != tap) {
                return false;
            }
            ++idx;

            const ggml_tensor * term = cgraph->nodes[idx];
            if (term->op != GGML_OP_RESHAPE || term->src[0] != mul ||
                term->ne[0] != res->ne[0] || term->ne[1] != res->ne[1]) {
                return false;
            }
            ++idx;

            const ggml_tensor * add = cgraph->nodes[idx];
            if (add->op != GGML_OP_ADD || add->src[0] != prev || add->src[1] != term) {
                return false;
            }
            prev = add;
            ++idx;
        }

        if (idx + 2 > cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * add2 = cgraph->nodes[idx];
        if (add2->op != GGML_OP_ADD || add2->src[0]->data != cur->data || add2->src[1] != prev ||
            !ggml_are_same_shape(add2->src[0], res)) {
            return false;
        }
        ++idx;

        const ggml_tensor * scale = cgraph->nodes[idx];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != add2 || scale->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(scale) || !ggml_are_same_shape(scale, res)) {
            return false;
        }
        scale_idx = idx;
        out = idx;
        ++idx;

        residual = inkling2_add_residual(cgraph, idx, scale, out);
        concat_uses = 2 + nc;
    } else {
        return false;
    }

    ggml_tensor * dst = cgraph->nodes[out];
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || !ggml_are_same_shape(dst, res)) {
        return false;
    }
    if (residual && (residual->type != GGML_TYPE_F32 || !ggml_is_contiguous(residual) ||
                     !ggml_are_same_shape(residual, dst))) {
        return false;
    }

    // the state store CPY is a view of the recurrent state, so ggml_can_fuse_subgraph_ext()
    // rejects it; check the chain uses by hand instead
    if (ggml_node_get_use_count(cgraph, i) != concat_uses ||
        ggml_node_get_use_count(cgraph, last_idx) != 1 ||
        ggml_node_get_use_count(cgraph, j) != 0 ||
        ggml_node_get_use_count(cgraph, j + 1) != 1 ||
        ggml_node_get_use_count(cgraph, j + 2) != 1 ||
        (residual && ggml_node_get_use_count(cgraph, scale_idx) != 1)) {
        return false;
    }
    if ((concat->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (conv->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (res->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (concat->flags & GGML_TENSOR_FLAG_OUTPUT) || (conv->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        (res->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        (out != scale_idx && (cgraph->nodes[scale_idx]->flags & GGML_TENSOR_FLAG_OUTPUT))) {
        return false;
    }
    // dst may reuse the conv input (the scale writes after the residual add), so the dispatch
    // writes to res and copies when dst and cur overlap; res must not alias the conv inputs
    if (inkling2_overlap(dst, past) || inkling2_overlap(dst, w) ||
        (residual && !inkling2_same_or_disjoint(dst, residual)) ||
        inkling2_overlap(cell, cur) || inkling2_overlap(cell, past) || inkling2_overlap(cell, dst) ||
        inkling2_overlap(res, past) || inkling2_overlap(res, cur) || inkling2_overlap(res, w) ||
        (residual && inkling2_overlap(res, residual)) ||
        (dyn3 && (inkling2_overlap(res, dyn3) || inkling2_overlap(past, dyn3) ||
                  inkling2_overlap(cell, dyn3)))) {
        return false;
    }

    args.type          = GGML_SYCL_INKLING2_CONV;
    args.n_nodes       = out - i + 1;
    args.dst           = dst;
    // the matcher already rejected dst vs past/w and a non-disjoint residual, so only
    // the conv input and the dynamic taps remain
    args.conv_direct   = !inkling2_overlap(dst, cur) && (!dyn3 || !inkling2_overlap(dst, dyn3));
    args.conv_past     = past;
    args.conv_cur      = cur;
    args.conv_w        = w;
    args.conv_cell     = cell;
    args.conv_residual = residual;
    args.conv_scale    = cgraph->nodes[scale_idx];
    args.conv_res      = res;
    args.conv_dyn3     = dyn3;
    return true;
}


static bool inkling2_match_ctrl_norm(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    if (!ggml_inkling2::match_ctrl_norm_chain(cgraph, i)) {
        return false;
    }

    const ggml_tensor * a = cgraph->nodes[i + 0]->src[0];
    const ggml_tensor * b = cgraph->nodes[i + 1]->src[0];
    ggml_tensor       * dst = cgraph->nodes[i + 2];
    const int64_t       n = a->ne[0];

    if (ggml_get_op_params_i32(dst, 0) != 0 || !inkling2_is_f32_rows(a) || !inkling2_is_f32_rows(b) ||
        !ggml_are_same_shape(a, b) || a->ne[2] != 1 || a->ne[3] != 1 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(dst) || dst->ne[0] != 2*n || dst->ne[1] != a->ne[1] || a->ne[1] > INT_MAX) {
        return false;
    }
    if (inkling2_overlap(dst, a) || inkling2_overlap(dst, b) || !inkling2_outside(cgraph, i, 3, { a, b })) {
        return false;
    }

    args.type      = GGML_SYCL_INKLING2_CTRL_NORM;
    args.n_nodes   = 3;
    args.dst       = dst;
    args.cn_a      = a;
    args.cn_b      = b;
    args.cn_norm_a = cgraph->nodes[i + 0];
    args.cn_norm_b = cgraph->nodes[i + 1];
    return true;
}

static bool inkling2_match_ctrl_tail(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    if (!ggml_inkling2::match_ctrl_tail_chain(cgraph, i)) {
        return false;
    }

    const ggml_tensor * f = cgraph->nodes[i + 0]->src[0];
    const ggml_tensor * g = cgraph->nodes[i + 3]->src[0];
    const ggml_tensor * x = cgraph->nodes[i + 1]->src[1];
    const ggml_tensor * m = cgraph->nodes[i + 4]->src[1];
    ggml_tensor       * dst = cgraph->nodes[i + 5];

    if (ggml_get_unary_op(cgraph->nodes[i + 0]) != GGML_UNARY_OP_TANH ||
        ggml_get_unary_op(cgraph->nodes[i + 3]) != GGML_UNARY_OP_TANH ||
        cgraph->nodes[i + 2]->src[0] != x || !inkling2_outside(cgraph, i, 6, { f, g, x, m })) {
        return false;
    }
    if (!inkling2_is_f32_rows(f) || !inkling2_is_f32_rows(g) || !inkling2_is_f32_rows(x) || !inkling2_is_f32_rows(m) ||
        !ggml_are_same_shape(f, dst) || !ggml_are_same_shape(g, dst) || !ggml_are_same_shape(x, dst) ||
        !ggml_are_same_shape(m, dst) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!inkling2_same_or_disjoint(dst, f) || !inkling2_same_or_disjoint(dst, g) ||
        !inkling2_same_or_disjoint(dst, x) || !inkling2_same_or_disjoint(dst, m)) {
        return false;
    }

    args.type    = GGML_SYCL_INKLING2_CTRL_TAIL;
    args.n_nodes = 6;
    args.dst     = dst;
    args.ct_f    = f;
    args.ct_g    = g;
    args.ct_x    = x;
    args.ct_m    = m;
    return true;
}

bool ggml_sycl_inkling2_match(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    args = {};

    switch (cgraph->nodes[i]->op) {
        case GGML_OP_RMS_NORM:
            return inkling2_match_mix(cgraph, i, args) || inkling2_match_ctrl_norm(cgraph, i, args);
        case GGML_OP_MUL_MAT:
            return inkling2_match_relbias(cgraph, i, args);
        case GGML_OP_CONCAT:
            return inkling2_match_conv(cgraph, i, args);
        case GGML_OP_UNARY:
            return inkling2_match_ctrl_tail(cgraph, i, args);
        default:
            return false;
    }
}

static bool inkling2_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

static bool inkling2_can_fuse_fa(const ggml_cgraph * cgraph, const ggml_sycl_inkling2_args & args, int fa_idx) {
    const ggml_tensor * fa = cgraph->nodes[fa_idx];
    if (fa->op != GGML_OP_FLASH_ATTN_EXT || fa->src[3] != args.dst ||
        fa->src[5] != nullptr || args.rel_sub != nullptr) {
        return false;
    }
    if (fa->src[6] && (fa->src[6] != args.rel_tab || fa->src[7] != args.rel_cur ||
                       fa->src[8] != args.rel_pos || fa->src[9] != args.rel_mask)) {
        return false;
    }
    const ggml_tensor * raw = args.rel_mask;
    const ggml_tensor * Q   = fa->src[0];
    const ggml_tensor * K   = fa->src[1];
    const ggml_tensor * V   = fa->src[2];
    if (!raw || raw->type != GGML_TYPE_F16 || !ggml_is_contiguous(raw) ||
        !Q || !K || !V || Q->ne[0] != 128 || K->ne[0] != Q->ne[0] || V->ne[0] != Q->ne[0] ||
        Q->ne[1] < 32 || Q->ne[3] != 1 ||
        args.rel_cur->ne[0] % 4 != 0 ||
        Q->ne[2] != args.rel_cur->ne[1] || Q->ne[1] != args.rel_cur->ne[2] ||
        K->ne[1] != args.rel_pos->ne[0] ||
        raw->ne[0] != args.rel_pos->ne[0] || raw->ne[1] != args.rel_pos->ne[1]) {
        return false;
    }
    for (int k = 0; k < cgraph->n_nodes; k++) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (node == fa || node == args.dst) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (node->src[s] == args.dst) {
                return false;
            }
        }
    }
    return true;
}

void ggml_sycl_inkling2_graph_optimize(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    const bool allow_fa_bias = getenv("GGML_SYCL_INKLING2_FA_BIAS") == nullptr ||
                               atoi(getenv("GGML_SYCL_INKLING2_FA_BIAS")) != 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_sycl_inkling2_args args;
        if (!ggml_sycl_inkling2_match(cgraph, i, args) || args.type != GGML_SYCL_INKLING2_RELBIAS) {
            continue;
        }

        int last_idx = i + args.n_nodes - 1;
        int fa_idx = last_idx + 1;
        while (fa_idx < cgraph->n_nodes && inkling2_is_view_or_noop(cgraph->nodes[fa_idx])) {
            ++fa_idx;
        }
        const bool fuse_fa = allow_fa_bias && fa_idx < cgraph->n_nodes && inkling2_can_fuse_fa(cgraph, args, fa_idx);
        ggml_tensor * last = fuse_fa ? cgraph->nodes[fa_idx] : cgraph->nodes[last_idx];

        const int mark_end = fuse_fa ? last_idx + 1 : last_idx;
        for (int k = i; k < mark_end; k++) {
            ggml_tensor * t = cgraph->nodes[k];
            if (!ggml_impl_is_view(t)) {
                t->flags |= GGML_TENSOR_FLAG_NO_ALLOC;
            }
        }

        if (fuse_fa) {
            ggml_tensor * fa = cgraph->nodes[fa_idx];
            fa->src[6] = const_cast<ggml_tensor *>(args.rel_tab);
            fa->src[7] = const_cast<ggml_tensor *>(args.rel_cur);
            fa->src[8] = const_cast<ggml_tensor *>(args.rel_pos);
            fa->src[9] = const_cast<ggml_tensor *>(args.rel_mask);
        }

        // the kernel reads the external sources at the last node, keep them alive until then
        if (params && params->add_alloc_dep) {
            for (const ggml_tensor * src : { args.rel_tab, args.rel_cur, args.rel_pos, args.rel_mask, args.rel_sub }) {
                if (src) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(src), last);
                }
            }
        }
        i = fuse_fa ? fa_idx : last_idx;
    }
}

template <int MAX_STATES, int NQ>
static void inkling2_mix_kernel(sycl::queue * q, const float * p_ptr, const float * x_ptr, const float * q_ptr,
                                float * dst_ptr, int n, int n_states, int64_t p_s1, int64_t p_s2, int64_t x_s2,
                                int64_t q_s1, float eps, float scale, int n_tok) {
    constexpr int NK = 1 + MAX_STATES*NQ;
    constexpr int WG = 256;

    q->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> partial(sycl::range<1>(WG*NK), cgh);
        sycl::local_accessor<float, 1> weights(sycl::range<1>(MAX_STATES*NQ), cgh);

        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_tok*WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int t   = item.get_group(0);
                const int tid = item.get_local_id(0);

                const float * p = p_ptr + t*p_s2;
                const float * x = x_ptr + t*x_s2;
                float       * y = dst_ptr + (int64_t) t*NQ*n;

                const int n_p = n_states - 1;

                float acc[NK];
                for (int k = 0; k < NK; ++k) {
                    acc[k] = 0.0f;
                }

                for (int i = 4 * tid; i < n; i += 4 * WG) {
                    if (i + 3 < n) {
                        sycl::float4 qv[NQ];
                        for (int j = 0; j < NQ; ++j) {
                            qv[j] = *reinterpret_cast<const sycl::float4 *>(q_ptr + j*q_s1 + i);
                        }
                        const sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>(x + i);
                        const sycl::float4 xx = xv*xv;
                        acc[0] += xx.x() + xx.y() + xx.z() + xx.w();
                        for (int l = 0; l < MAX_STATES; ++l) {
                            if (l < n_states) {
                                const sycl::float4 v = l < n_p
                                    ? *reinterpret_cast<const sycl::float4 *>(p + l*p_s1 + i)
                                    : xv;
                                for (int j = 0; j < NQ; ++j) {
                                    const sycl::float4 pr = v*qv[j];
                                    acc[1 + l*NQ + j] += pr.x() + pr.y() + pr.z() + pr.w();
                                }
                            }
                        }
                    } else {
                        for (int ii = i; ii < n; ++ii) {
                            float qv[NQ];
                            for (int j = 0; j < NQ; ++j) {
                                qv[j] = q_ptr[j*q_s1 + ii];
                            }
                            const float xv = x[ii];
                            acc[0] += xv*xv;
                            for (int l = 0; l < MAX_STATES; ++l) {
                                if (l < n_states) {
                                    const float v = l < n_p ? p[l*p_s1 + ii] : xv;
                                    for (int j = 0; j < NQ; ++j) {
                                        acc[1 + l*NQ + j] += v*qv[j];
                                    }
                                }
                            }
                        }
                    }
                }

                for (int k = 0; k < NK; ++k) {
                    partial[k*WG + tid] = acc[k];
                }
                item.barrier(sycl::access::fence_space::local_space);

                const int warp = tid / WARP_SIZE;
                const int lane = tid % WARP_SIZE;
                for (int k = warp; k < NK; k += WG / WARP_SIZE) {
                    float s = 0.0f;
                    for (int w = lane; w < WG; w += WARP_SIZE) {
                        s += partial[k*WG + w];
                    }
                    s = warp_reduce_sum<WARP_SIZE>(s);
                    if (lane == 0) {
                        partial[k*WG] = s;
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);

                if (tid < NQ) {
                    const int j = tid;
                    const float sum_x2 = partial[0];
                    const float x_scale = 1.0f/sycl::sqrt(sum_x2/n + eps);

                    float logit[MAX_STATES];
                    float max_logit = -INFINITY;
                    for (int l = 0; l < MAX_STATES; ++l) {
                        if (l < n_states) {
                            const float d = partial[(1 + l*NQ + j)*WG];
                            logit[l] = scale*(l < n_p ? d : d*x_scale);
                            max_logit = sycl::fmax(max_logit, logit[l]);
                        }
                    }
                    float sum = 0.0f;
                    for (int l = 0; l < MAX_STATES; ++l) {
                        if (l < n_states) {
                            logit[l] = sycl::exp(logit[l] - max_logit);
                            sum += logit[l];
                        }
                    }
                    for (int l = 0; l < MAX_STATES; ++l) {
                        if (l < n_states) {
                            weights[j*MAX_STATES + l] = logit[l]/sum*(l < n_p ? 1.0f : x_scale);
                        }
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);

                for (int i = 4 * tid; i < n; i += 4 * WG) {
                    if (i + 3 < n) {
                        sycl::float4 out[NQ];
                        for (int j = 0; j < NQ; ++j) {
                            out[j] = sycl::float4(0.0f);
                        }
                        for (int l = 0; l < MAX_STATES; ++l) {
                            if (l < n_states) {
                                const sycl::float4 v = l < n_p
                                    ? *reinterpret_cast<const sycl::float4 *>(p + l*p_s1 + i)
                                    : *reinterpret_cast<const sycl::float4 *>(x + i);
                                for (int j = 0; j < NQ; ++j) {
                                    out[j] = out[j] + v*weights[j*MAX_STATES + l];
                                }
                            }
                        }
                        for (int j = 0; j < NQ; ++j) {
                            *reinterpret_cast<sycl::float4 *>(y + j*n + i) = out[j];
                        }
                    } else {
                        for (int ii = i; ii < n; ++ii) {
                            float out[NQ];
                            for (int j = 0; j < NQ; ++j) {
                                out[j] = 0.0f;
                            }
                            for (int l = 0; l < MAX_STATES; ++l) {
                                if (l < n_states) {
                                    const float v = l < n_p ? p[l*p_s1 + ii] : x[ii];
                                    for (int j = 0; j < NQ; ++j) {
                                        out[j] += v*weights[j*MAX_STATES + l];
                                    }
                                }
                            }
                            for (int j = 0; j < NQ; ++j) {
                                y[j*n + ii] = out[j];
                            }
                        }
                    }
                }
            });
    });
}

template <typename T_mask, typename T_dst, bool has_mask, bool has_sink>
static void inkling2_relbias_heads_kernel(sycl::queue * q, const float * tab_ptr, const float * cur_ptr,
                                          const float * sink_ptr, const int32_t * pos_ptr, const T_mask * mask_ptr,
                                          T_dst * dst_ptr, int n_kv, int n_rows, int n_tok, int n_head, int n_rel,
                                          int64_t tab_s1, int64_t cur_s1, int64_t cur_s2, int64_t pos_s1,
                                          int64_t sink_s1, int64_t sink_s2, int64_t mask_s1) {
    constexpr int KV_TILE = 16;
    constexpr int WG = 32;
    const int n_kv_tiles = (n_kv + KV_TILE - 1) / KV_TILE;
    const int n_rel4 = n_rel / 4;
    const size_t n_wg = (size_t) n_tok * n_kv_tiles;
    q->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int, 1> offs_l(KV_TILE, cgh);
        sycl::local_accessor<float, 1> mask_l(KV_TILE, cgh);
        sycl::local_accessor<sycl::float4, 1> tab_l((size_t) KV_TILE * n_rel4, cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_wg * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const size_t g  = item.get_group(0);
                const int    tid = item.get_local_id(0);
                const int    t   = (int) (g / n_kv_tiles);
                const int    ti  = (int) (g - (size_t) t * n_kv_tiles);
                const int    kv0 = ti * KV_TILE;
                const int    nv  = sycl::min(KV_TILE, n_kv - kv0);
                if (tid < KV_TILE) {
                    int   off = 0;
                    float mv  = 0.0f;
                    if (tid < nv) {
                        off = sycl::min(sycl::max(pos_ptr[t * pos_s1 + kv0 + tid], 0), n_rows - 1);
                        if constexpr (has_mask) {
                            mv = static_cast<float>(mask_ptr[t * mask_s1 + kv0 + tid]);
                        }
                    }
                    offs_l[tid] = off;
                    mask_l[tid] = mv;
                }
                item.barrier(sycl::access::fence_space::local_space);
                bool all_drop = has_mask;
                if constexpr (has_mask) {
                    for (int k = 0; k < KV_TILE; ++k) {
                        if (k < nv) {
                            const float mv = mask_l[k];
                            if (!(sycl::isinf(mv) && mv < 0.0f)) {
                                all_drop = false;
                            }
                        }
                    }
                }
                if (!all_drop) {
                    for (int idx = tid; idx < KV_TILE * n_rel4; idx += WG) {
                        const int k = idx / n_rel4;
                        const int r = idx - k * n_rel4;
                        sycl::float4 rv(0.0f);
                        if (k < nv) {
                            rv = *reinterpret_cast<const sycl::float4 *>(
                                tab_ptr + (int64_t) offs_l[k] * tab_s1 + 4 * r);
                        }
                        tab_l[idx] = rv;
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);
                for (int h = tid; h < n_head; h += WG) {
                    const float * col = cur_ptr + (int64_t) h * cur_s1 + (int64_t) t * cur_s2;
                    float b[KV_TILE];
                    if (all_drop) {
                        for (int k = 0; k < KV_TILE; ++k) {
                            b[k] = mask_l[k];
                        }
                    } else {
                        sycl::float4 b4[KV_TILE];
#pragma unroll
                        for (int k = 0; k < KV_TILE; ++k) {
                            b4[k] = sycl::float4(0.0f);
                        }
                        for (int r = 0; r < n_rel4; ++r) {
                            const sycl::float4 cv = *reinterpret_cast<const sycl::float4 *>(col + 4 * r);
#pragma unroll
                            for (int k = 0; k < KV_TILE; ++k) {
                                b4[k] = b4[k] + tab_l[k * n_rel4 + r] * cv;
                            }
                        }
#pragma unroll
                        for (int k = 0; k < KV_TILE; ++k) {
                            b[k] = b4[k].x() + b4[k].y() + b4[k].z() + b4[k].w();
                        }
                        float sink_v = 0.0f;
                        if constexpr (has_sink) {
                            sink_v = sink_ptr[(int64_t) h * sink_s1 + (int64_t) t * sink_s2];
                        }
#pragma unroll
                        for (int k = 0; k < KV_TILE; ++k) {
                            if (k < nv) {
                                if constexpr (has_sink) {
                                    b[k] -= sink_v;
                                }
                                if constexpr (has_mask) {
                                    b[k] += mask_l[k];
                                }
                            }
                        }
                    }
                    T_dst * out = dst_ptr + ((int64_t) h * n_tok + t) * n_kv + kv0;
                    if (nv == KV_TILE && (((uintptr_t) out) % (KV_TILE * sizeof(T_dst))) == 0) {
                        alignas(KV_TILE * sizeof(T_dst)) T_dst o[KV_TILE];
#pragma unroll
                        for (int k = 0; k < KV_TILE; ++k) {
                            o[k] = static_cast<T_dst>(b[k]);
                        }
                        *reinterpret_cast<sycl::vec<T_dst, KV_TILE> *>(out) =
                            *reinterpret_cast<const sycl::vec<T_dst, KV_TILE> *>(o);
                    } else {
#pragma unroll
                        for (int k = 0; k < KV_TILE; ++k) {
                            if (k < nv) {
                                out[k] = static_cast<T_dst>(b[k]);
                            }
                        }
                    }
                }
            });
    });
}

template <typename T_mask, typename T_dst, bool has_mask, bool has_sink>
static void inkling2_relbias_kernel(sycl::queue * q, const float * tab_ptr, const float * cur_ptr,
                                    const float * sink_ptr, const int32_t * pos_ptr, const T_mask * mask_ptr,
                                    T_dst * dst_ptr, int n_kv, int n_rows, int n_tok, int n_head, int n_rel,
                                    int64_t tab_s1, int64_t cur_s1, int64_t cur_s2, int64_t pos_s1,
                                    int64_t sink_s1, int64_t sink_s2, int64_t mask_s1) {
    constexpr int KV_TILE = 16;
    const int n_kv_tiles = (n_kv + KV_TILE - 1) / KV_TILE;
    q->parallel_for(sycl::range<3>(n_kv_tiles, n_tok, n_head), [=](sycl::item<3> item) {
        const int kv0 = item[0] * KV_TILE;
        const int t   = item[1];
        const int h   = item[2];

        const float * col = cur_ptr + (int64_t) h*cur_s1 + (int64_t) t*cur_s2;
        const int     nv  = std::min(KV_TILE, n_kv - kv0);

        float mask_v[KV_TILE];
        bool all_drop = has_mask;
        if constexpr (has_mask) {
#pragma unroll
            for (int k = 0; k < KV_TILE; ++k) {
                const float mv = k < nv ? static_cast<float>(mask_ptr[t*mask_s1 + kv0 + k]) : 0.0f;
                mask_v[k] = mv;
                if (k < nv && !(sycl::isinf(mv) && mv < 0.0f)) {
                    all_drop = false;
                }
            }
        }

        float b[KV_TILE];
        if (all_drop) {
#pragma unroll
            for (int k = 0; k < KV_TILE; ++k) {
                b[k] = mask_v[k];
            }
        } else {
            const float * rows[KV_TILE];
#pragma unroll
            for (int k = 0; k < KV_TILE; ++k) {
                const int kv = std::min(kv0 + k, n_kv - 1);
                const int d  = std::min(std::max(pos_ptr[t*pos_s1 + kv], 0), n_rows - 1);
                rows[k] = tab_ptr + (int64_t) d*tab_s1;
            }

            sycl::float4 b4[KV_TILE];
#pragma unroll
            for (int k = 0; k < KV_TILE; ++k) {
                b[k]  = 0.0f;
                b4[k] = sycl::float4(0.0f);
            }
            int r = 0;
            for (; r + 4 <= n_rel; r += 4) {
                const sycl::float4 cv = *reinterpret_cast<const sycl::float4 *>(col + r);
#pragma unroll
                for (int k = 0; k < KV_TILE; ++k) {
                    const sycl::float4 rv = *reinterpret_cast<const sycl::float4 *>(rows[k] + r);
                    b4[k] = b4[k] + rv * cv;
                }
            }
#pragma unroll
            for (int k = 0; k < KV_TILE; ++k) {
                b[k] = b4[k].x() + b4[k].y() + b4[k].z() + b4[k].w();
            }
            for (; r < n_rel; ++r) {
                const float cv = col[r];
#pragma unroll
                for (int k = 0; k < KV_TILE; ++k) {
                    b[k] += rows[k][r] * cv;
                }
            }
            float sink_v = 0.0f;
            if constexpr (has_sink) {
                sink_v = sink_ptr[(int64_t) h*sink_s1 + (int64_t) t*sink_s2];
            }
#pragma unroll
            for (int k = 0; k < KV_TILE; ++k) {
                if (k < nv) {
                    if constexpr (has_sink) {
                        b[k] -= sink_v;
                    }
                    if constexpr (has_mask) {
                        b[k] += mask_v[k];
                    }
                }
            }
        }
        T_dst * out = dst_ptr + ((int64_t) h*n_tok + t)*n_kv + kv0;
        if (nv == KV_TILE && (((uintptr_t) out) % (KV_TILE * sizeof(T_dst))) == 0) {
            alignas(KV_TILE * sizeof(T_dst)) T_dst o[KV_TILE];
#pragma unroll
            for (int k = 0; k < KV_TILE; ++k) {
                o[k] = static_cast<T_dst>(b[k]);
            }
            *reinterpret_cast<sycl::vec<T_dst, KV_TILE> *>(out) =
                *reinterpret_cast<const sycl::vec<T_dst, KV_TILE> *>(o);
        } else {
#pragma unroll
            for (int k = 0; k < KV_TILE; ++k) {
                if (k < nv) {
                    out[k] = static_cast<T_dst>(b[k]);
                }
            }
        }
    });
}



template <bool has_residual, int NC, bool has_dynamic>
static void inkling2_conv_kernel(sycl::queue * q, const float * past, const float * cur, const float * w,
                                 const float * residual, const float * dynamic, int d_per_head,
                                 int64_t dyn_s1, int64_t dyn_s2, float * dst, float * cell, const float * halo,
                                 int64_t halo_b_stride, int64_t halo_s_stride, int n_col, int nc,
                                 int nch, int n_tok, int n_seq, int64_t past_c, int64_t past_s, int64_t cur_t,
                                 int64_t cur_s, int64_t w_c, int64_t res_t, int64_t dst_t, int64_t cell_s,
                                 float scale) {
    const size_t c4n = (size_t) nch / 4;
    constexpr int BT = 16;
    const size_t tblocks = NC > 0 ? (size_t) ((n_tok + BT - 1) / BT) : (size_t) n_tok;
    const size_t total = c4n * tblocks * n_seq;
    const size_t wg = 256;
    const size_t ng = (total + wg - 1) / wg;

    q->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(ng*wg), sycl::range<1>(wg)), [=](sycl::nd_item<1> item) {
            const size_t idx = item.get_global_id(0);
            if (idx >= total) {
                return;
            }
            const int c4 = idx % c4n;
            const size_t tb = (idx / c4n) % tblocks;
            const int s  = (int) (idx / (c4n * tblocks));
            const int c0 = c4 * 4;

            auto read_past_row = [&](int ti) {
                sycl::float4 x4;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    x4[u] = past[(int64_t) s*past_s + (int64_t) (c0 + u)*past_c + ti];
                }
                return x4;
            };
            auto store_state = [&]() {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int c = c0 + u;
                    for (int k = 0; k < n_col; ++k) {
                        const int ti = n_tok + k;
                        const float x = ti < n_col
                            ? past[(int64_t) s*past_s + (int64_t) c*past_c + ti]
                            : cur[(int64_t) s*cur_s + (int64_t) (ti - n_col)*cur_t + c];
                        cell[(int64_t) (c*n_col + k) + (int64_t) s*cell_s] = x;
                    }
                }
            };

            if constexpr (NC > 0) {
                const int t0 = (int) tb * BT;
                const int t1 = std::min(t0 + BT, n_tok);
                sycl::float4 win[NC];
#pragma unroll
                for (int k = 1; k < NC; ++k) {
                    const int r = t0 - NC + k;
                    if (r < 0) {
                        win[k] = read_past_row(r + n_col);
                    } else if (halo != nullptr) {
                        const float * hp = halo + (int64_t) s*halo_s_stride + (int64_t) (tb - 1)*halo_b_stride +
                                           (int64_t) c4*(NC - 1)*4 + (k - 1)*4;
                        win[k] = *reinterpret_cast<const sycl::float4 *>(hp);
                    } else {
                        win[k] = *reinterpret_cast<const sycl::float4 *>(cur + (int64_t) s*cur_s + (int64_t) r*cur_t + c0);
                    }
                }
                sycl::float4 wv[NC];
#pragma unroll
                for (int i0 = 0; i0 < NC; ++i0) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        wv[i0][u] = w[(int64_t) (c0 + u)*w_c + i0];
                    }
                }
                if (t0 + BT >= n_tok) {
                    store_state();
                }
                const int head = has_dynamic ? (c0 / d_per_head) : 0;
                for (int t = t0; t < t1; ++t) {
                    win[0] = win[1];
#pragma unroll
                    for (int k = 1; k < NC - 1; ++k) {
                        win[k] = win[k + 1];
                    }
                    win[NC - 1] = *reinterpret_cast<const sycl::float4 *>(
                        cur + (int64_t) s*cur_s + (int64_t) t*cur_t + c0);
                    sycl::float4 dv = sycl::float4(0.0f);
                    if constexpr (has_dynamic != 0) {
                        const int tok = s*n_tok + t;
                        const float * dt = dynamic + (int64_t) tok*dyn_s2 + (int64_t) head*dyn_s1;
                        if (NC == 4) {
                            dv = *reinterpret_cast<const sycl::float4 *>(dt);
                        } else {
#pragma unroll
                            for (int k = 0; k < NC; ++k) {
                                dv[k] = dt[k];
                            }
                        }
                    }
                    sycl::float4 sum4 = sycl::float4(0.0f);
#pragma unroll
                    for (int i0 = 0; i0 < NC; ++i0) {
                        sycl::float4 w4 = wv[i0];
                        if constexpr (has_dynamic != 0) {
                            w4 = w4 + sycl::float4(dv[NC - 1 - i0]);
                        }
                        sum4 = sum4 + win[i0] * w4;
                    }
                    const sycl::float4 x0 = win[NC - 1];
                    const sycl::float4 a4 = x0 + sum4;
                    const sycl::float4 b4 = a4 * scale;
                    sycl::float4 y4 = b4;
                    if constexpr (has_residual) {
                        const sycl::float4 r4 = *reinterpret_cast<const sycl::float4 *>(
                            residual + (int64_t) (s*n_tok + t)*res_t + c0);
                        y4 = r4 + b4;
                    }
                    *reinterpret_cast<sycl::float4 *>(dst + (int64_t) (s*n_tok + t)*dst_t + c0) = y4;
                }
            } else {
                const int t = (int) tb;
                const int tok = s*n_tok + t;
                const float * dt = nullptr;
                if constexpr (has_dynamic) {
                    const int head = c0 / d_per_head;
                    dt = dynamic + (int64_t) tok*dyn_s2 + (int64_t) head*dyn_s1;
                }
                sycl::float4 sum4 = sycl::float4(0.0f);
                auto tap = [&](int i0, int n) {
                    const int ti = t + i0;
                    sycl::float4 x4;
                    if (ti < n_col) {
                        x4 = read_past_row(ti);
                    } else {
                        x4 = *reinterpret_cast<const sycl::float4 *>(
                            cur + (int64_t) s*cur_s + (int64_t) (ti - n_col)*cur_t + c0);
                    }
                    sycl::float4 w4;
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        w4[u] = w[(int64_t) (c0 + u)*w_c + i0];
                    }
                    if constexpr (has_dynamic) {
                        w4 = w4 + sycl::float4(dt[n - 1 - i0]);
                    }
                    sum4 = sum4 + x4 * w4;
                };
                for (int i0 = 0; i0 < nc; ++i0) {
                    tap(i0, nc);
                }
                const sycl::float4 x0 = *reinterpret_cast<const sycl::float4 *>(
                    cur + (int64_t) s*cur_s + (int64_t) t*cur_t + c0);
                const sycl::float4 a4 = x0 + sum4;
                const sycl::float4 b4 = a4 * scale;
                sycl::float4 y4 = b4;
                if constexpr (has_residual) {
                    const sycl::float4 r4 = *reinterpret_cast<const sycl::float4 *>(
                        residual + (int64_t) (s*n_tok + t)*res_t + c0);
                    y4 = r4 + b4;
                }
                *reinterpret_cast<sycl::float4 *>(dst + (int64_t) (s*n_tok + t)*dst_t + c0) = y4;
                if (t == n_tok - 1) {
                    store_state();
                }
            }
        });
    });
}

static void inkling2_conv_halo_kernel(sycl::queue * q, const float * cur, float * halo, int c4n, int n_tok,
                                      int n_seq, int n_col, int nc_taps, int64_t cur_t, int64_t cur_s,
                                      int64_t halo_b_stride, int64_t halo_s_stride) {
    constexpr int BT = 16;
    const int nblocks = (n_tok + BT - 1) / BT;
    if (nblocks <= 1) {
        return;
    }
    const int n_halo = nblocks - 1;
    const size_t total = (size_t) c4n * n_halo * n_seq;
    const size_t wg = 256;
    const size_t ng = (total + wg - 1) / wg;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(ng*wg), sycl::range<1>(wg)), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total) {
            return;
        }
        const int c4 = (int) (idx % c4n);
        const int b  = (int) ((idx / c4n) % n_halo) + 1;
        const int s  = (int) (idx / ((size_t) c4n * n_halo));
        const int t0 = b * BT;
        const int c0 = c4 * 4;
        float * hp = halo + (int64_t) s*halo_s_stride + (int64_t) (b - 1)*halo_b_stride +
                     (int64_t) c4*(nc_taps - 1)*4;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k < nc_taps - 1) {
                const int row = t0 - nc_taps + 1 + k;
                for (int u = 0; u < 4; ++u) {
                    hp[k*4 + u] = cur[(int64_t) s*cur_s + (int64_t) row*cur_t + c0 + u];
                }
            }
        }
    });
}

static void inkling2_ctrl_norm_kernel(sycl::queue * q, const float * a, const float * b, float * dst,
                                      int n, int n_tok, int64_t a_s1, int64_t b_s1, int64_t dst_s1,
                                      float eps_a, float eps_b) {
    constexpr int WG = 256;
    q->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> partial(sycl::range<1>(2*WG), cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_tok*WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const int t   = item.get_group(0);
                const int tid = item.get_local_id(0);
                const float * ap = a + t*a_s1;
                const float * bp = b + t*b_s1;
                float * y = dst + t*dst_s1;

                float sa = 0.0f;
                float sb = 0.0f;
                for (int i = tid; i < n; i += WG) {
                    sa += ap[i]*ap[i];
                    sb += bp[i]*bp[i];
                }
                partial[tid] = sa;
                partial[WG + tid] = sb;
                item.barrier(sycl::access::fence_space::local_space);

                if (tid < 2) {
                    float s = 0.0f;
                    for (int w = 0; w < WG; ++w) {
                        s += partial[tid*WG + w];
                    }
                    partial[tid] = s;
                }
                item.barrier(sycl::access::fence_space::local_space);

                const float scale_a = 1.0f/sycl::sqrt(partial[0]/n + eps_a);
                const float scale_b = 1.0f/sycl::sqrt(partial[1]/n + eps_b);
                for (int i = tid; i < n; i += WG) {
                    y[i]     = ap[i]*scale_a;
                    y[n + i] = bp[i]*scale_b;
                }
            });
    });
}

static void inkling2_ctrl_tail_kernel(sycl::queue * q, const float * f, const float * g, const float * x,
                                      const float * m, float * dst, int n, int64_t n_el,
                                      int64_t f_s1, int64_t g_s1, int64_t x_s1, int64_t m_s1) {
    constexpr int WG = 256;
    const int64_t n_chunks = (n_el + 3) / 4;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(((n_chunks + WG - 1)/WG)*WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t i0 = (int64_t) item.get_global_id(0) * 4;
            if (i0 >= n_el) {
                return;
            }
            const int64_t r = i0 % n;
            const int64_t t = i0 / n;
            if (r + 3 < n && i0 + 3 < n_el) {
                const sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>(x + t*x_s1 + r);
                const sycl::float4 mv = *reinterpret_cast<const sycl::float4 *>(m + t*m_s1 + r);
                const sycl::float4 fv = *reinterpret_cast<const sycl::float4 *>(f + t*f_s1 + r);
                const sycl::float4 gv = *reinterpret_cast<const sycl::float4 *>(g + t*g_s1 + r);
                sycl::float4 out;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float kept  = xv[u] - sycl::tanh(fv[u])*xv[u];
                    const float added = sycl::tanh(gv[u])*mv[u];
                    out[u] = kept + added;
                }
                *reinterpret_cast<sycl::float4 *>(dst + i0) = out;
            } else {
                for (int u = 0; u < 4; ++u) {
                    const int64_t i = i0 + u;
                    if (i >= n_el) {
                        return;
                    }
                    const int64_t rr = i % n;
                    const int64_t tt = i / n;
                    const float xv = x[tt*x_s1 + rr];
                    const float mv = m[tt*m_s1 + rr];
                    const float kept  = xv - sycl::tanh(f[tt*f_s1 + rr])*xv;
                    const float added = sycl::tanh(g[tt*g_s1 + rr])*mv;
                    dst[i] = kept + added;
                }
            }
        });
}

void ggml_sycl_inkling2_fused(ggml_backend_sycl_context & ctx, const ggml_sycl_inkling2_args & args) {
    sycl::queue * q = ctx.stream();

    switch (args.type) {
        case GGML_SYCL_INKLING2_MIX: {
            const ggml_tensor * p   = args.mix_p;
            const ggml_tensor * x   = args.mix_x;
            const ggml_tensor * q_t = args.mix_q;

            const int n        = (int) x->ne[0];
            const int n_tok    = (int) x->ne[2];
            const int n_states = (int) args.mix_concat->ne[1];
            const int n_q      = (int) q_t->ne[1];
            const int64_t p_s1 = p->nb[1]/sizeof(float);
            const int64_t p_s2 = p->nb[2]/sizeof(float);
            const int64_t x_s2 = x->nb[2]/sizeof(float);
            const int64_t q_s1 = q_t->nb[1]/sizeof(float);
            const float eps    = ggml_get_op_params_f32(args.mix_norm, 0);
            const float scale  = ggml_get_op_params_f32(args.mix_softmax, 0);

            const float * pd = (const float *) p->data;
            const float * xd = (const float *) x->data;
            const float * qd = (const float *) q_t->data;
            float       * yd = (float *) args.dst->data;

            const int max_states = n_states <= 1 ? 1 : (n_states <= 2 ? 2 : (n_states <= 4 ? 4 : 8));
#define INKLING2_MIX_LAUNCH(MS, NQ) \
            inkling2_mix_kernel<MS, NQ>(q, pd, xd, qd, yd, n, n_states, p_s1, p_s2, x_s2, q_s1, eps, scale, n_tok)
#define INKLING2_MIX_NQ(MS) \
            switch (n_q) { \
                case 1: INKLING2_MIX_LAUNCH(MS, 1); break; \
                case 2: INKLING2_MIX_LAUNCH(MS, 2); break; \
                case 3: INKLING2_MIX_LAUNCH(MS, 3); break; \
                case 4: INKLING2_MIX_LAUNCH(MS, 4); break; \
                default: GGML_ABORT("fatal error"); \
            }
            switch (max_states) {
                case 1: INKLING2_MIX_NQ(1); break;
                case 2: INKLING2_MIX_NQ(2); break;
                case 4: INKLING2_MIX_NQ(4); break;
                case 8: INKLING2_MIX_NQ(8); break;
                default: GGML_ABORT("fatal error");
            }
#undef INKLING2_MIX_NQ
#undef INKLING2_MIX_LAUNCH
        } break;

        case GGML_SYCL_INKLING2_CTRL_NORM: {
            const ggml_tensor * a = args.cn_a;
            const ggml_tensor * b = args.cn_b;
            inkling2_ctrl_norm_kernel(q, (const float *) a->data, (const float *) b->data, (float *) args.dst->data,
                (int) a->ne[0], (int) a->ne[1], a->nb[1]/sizeof(float), b->nb[1]/sizeof(float),
                args.dst->nb[1]/sizeof(float), ggml_get_op_params_f32(args.cn_norm_a, 0),
                ggml_get_op_params_f32(args.cn_norm_b, 0));
        } break;

        case GGML_SYCL_INKLING2_CTRL_TAIL: {
            const ggml_tensor * f = args.ct_f;
            const ggml_tensor * g = args.ct_g;
            const ggml_tensor * x = args.ct_x;
            const ggml_tensor * m = args.ct_m;
            inkling2_ctrl_tail_kernel(q, (const float *) f->data, (const float *) g->data, (const float *) x->data,
                (const float *) m->data, (float *) args.dst->data, (int) args.dst->ne[0], ggml_nelements(args.dst),
                f->nb[1]/sizeof(float), g->nb[1]/sizeof(float), x->nb[1]/sizeof(float), m->nb[1]/sizeof(float));
        } break;

        case GGML_SYCL_INKLING2_RELBIAS: {
            const ggml_tensor * tab  = args.rel_tab;
            const ggml_tensor * cur  = args.rel_cur;
            const ggml_tensor * pos  = args.rel_pos;
            const ggml_tensor * mask = args.rel_mask;
            const ggml_tensor * sink = args.rel_sub;

            const int n_rel  = (int) tab->ne[0];
            const int n_rows = (int) tab->ne[1];
            const int n_head = (int) cur->ne[1];
            const int n_tok  = (int) cur->ne[2];
            const int n_kv   = (int) pos->ne[0];

            const int64_t tab_s1  = tab->nb[1]/sizeof(float);
            const int64_t cur_s1  = cur->nb[1]/sizeof(float);
            const int64_t cur_s2  = cur->nb[2]/sizeof(float);
            const int64_t pos_s1  = pos->nb[1]/sizeof(int32_t);
            const int64_t mask_s1 = mask ? mask->nb[1]/ggml_type_size(mask->type) : 0;
            const int64_t sink_s1 = sink ? sink->nb[1]/sizeof(float) : 0;
            const int64_t sink_s2 = sink ? sink->nb[2]/sizeof(float) : 0;

            const float   * td = (const float *) tab->data;
            const float   * cd = (const float *) cur->data;
            const float   * sd = sink ? (const float *) sink->data : nullptr;
            const int32_t * pd = (const int32_t *) pos->data;
            const void    * md = mask ? mask->data : nullptr;

#define INKLING2_RELBIAS_LAUNCH(TM, TD, HM, HS) \
            do { \
                if (n_rel % 4 == 0) { \
                    inkling2_relbias_heads_kernel<TM, TD, HM, HS>(q, td, cd, sd, pd, (const TM *) md, \
                        (TD *) args.dst->data, n_kv, n_rows, n_tok, n_head, n_rel, tab_s1, cur_s1, cur_s2, \
                        pos_s1, sink_s1, sink_s2, mask_s1); \
                } else { \
                    inkling2_relbias_kernel<TM, TD, HM, HS>(q, td, cd, sd, pd, (const TM *) md, \
                        (TD *) args.dst->data, n_kv, n_rows, n_tok, n_head, n_rel, tab_s1, cur_s1, cur_s2, \
                        pos_s1, sink_s1, sink_s2, mask_s1); \
                } \
            } while (0)

            // mask kind (none/float/half) x dst (float/half) x sink
            const int mask_kind = mask ? (mask->type == GGML_TYPE_F16 ? 2 : 1) : 0;
            const int key = (mask_kind << 2) | ((args.dst->type == GGML_TYPE_F16) << 1) | (sink != nullptr);
            switch (key) {
                case 0:  INKLING2_RELBIAS_LAUNCH(float,       float,       false, false); break;
                case 1:  INKLING2_RELBIAS_LAUNCH(float,       float,       false, true);  break;
                case 2:  INKLING2_RELBIAS_LAUNCH(float,       sycl::half,  false, false); break;
                case 3:  INKLING2_RELBIAS_LAUNCH(float,       sycl::half,  false, true);  break;
                case 4:  INKLING2_RELBIAS_LAUNCH(float,       float,       true,  false); break;
                case 5:  INKLING2_RELBIAS_LAUNCH(float,       float,       true,  true);  break;
                case 6:  INKLING2_RELBIAS_LAUNCH(float,       sycl::half,  true,  false); break;
                case 7:  INKLING2_RELBIAS_LAUNCH(float,       sycl::half,  true,  true);  break;
                case 8:  INKLING2_RELBIAS_LAUNCH(sycl::half,  float,       true,  false); break;
                case 9:  INKLING2_RELBIAS_LAUNCH(sycl::half,  float,       true,  true);  break;
                case 10: INKLING2_RELBIAS_LAUNCH(sycl::half,  sycl::half,  true,  false); break;
                case 11: INKLING2_RELBIAS_LAUNCH(sycl::half,  sycl::half,  true,  true);  break;
                default: GGML_ABORT("fatal error");
            }
#undef INKLING2_RELBIAS_LAUNCH
        } break;

        case GGML_SYCL_INKLING2_CONV: {
            const ggml_tensor * past     = args.conv_past;
            const ggml_tensor * cur      = args.conv_cur;
            const ggml_tensor * w        = args.conv_w;
            const ggml_tensor * cell     = args.conv_cell;
            const ggml_tensor * residual = args.conv_residual;

            const int n_col = (int) past->ne[0];
            const int nc    = (int) w->ne[0];
            const int nch   = (int) w->ne[1];
            const int n_tok = (int) cur->ne[0];
            const int n_seq = (int) cur->ne[2];
            const float scale = ggml_get_op_params_f32(args.conv_scale, 0);

            const int64_t past_c = past->nb[1]/sizeof(float);
            const int64_t past_s = past->nb[2]/sizeof(float);
            const int64_t cur_t  = cur->nb[0]/sizeof(float);
            const int64_t cur_s  = cur->nb[2]/sizeof(float);
            const int64_t w_c    = w->nb[1]/sizeof(float);
            const int64_t res_t  = residual ? residual->nb[1]/sizeof(float) : 0;
            const int64_t dst_t  = args.dst->nb[1]/sizeof(float);
            const int64_t cell_s = cell->nb[1]/sizeof(float);

            const ggml_tensor * res = args.conv_res;
            const ggml_tensor * dyn = args.conv_dyn3;

            const float * pd = (const float *) past->data;
            const float * cd = (const float *) cur->data;
            const float * wd = (const float *) w->data;
            const float * rd = residual ? (const float *) residual->data : nullptr;
            const float * yd = dyn ? (const float *) dyn->data : nullptr;
            float       * ed = (float *) cell->data;

            const int d_per_head = dyn ? nch / (int) dyn->ne[1] : 1;
            GGML_ASSERT(nch % 4 == 0);
            if (dyn) {
                GGML_ASSERT(d_per_head % 4 == 0);
            }
            const int64_t dyn_s1 = dyn ? dyn->nb[1]/sizeof(float) : 0;
            const int64_t dyn_s2 = dyn ? dyn->nb[2]/sizeof(float) : 0;

            const bool alias_cur = inkling2_overlap(args.dst, cur);
            const bool alias_dyn = dyn && inkling2_overlap(args.dst, dyn);
            const bool inplace_alias = alias_cur && !alias_dyn && args.dst->data != res->data && nc == 4;
            float * dd = (float *) ((args.conv_direct || inplace_alias) ? args.dst->data : res->data);

            ggml_sycl_pool_alloc<float> conv_halo(ctx.pool());
            const float * halo_ptr = nullptr;
            int64_t halo_b_stride = 0;
            int64_t halo_s_stride = 0;
            if (inplace_alias && nc == 4) {
                constexpr int BT = 16;
                const int nblocks = (n_tok + BT - 1) / BT;
                const int c4n = nch / 4;
                if (nblocks > 1) {
                    const int64_t n_halo = nblocks - 1;
                    halo_b_stride = (int64_t) (nc - 1) * 4 * c4n;
                    halo_s_stride = n_halo * halo_b_stride;
                    const size_t n_el = (size_t) n_seq * (size_t) halo_s_stride;
                    float * hp = conv_halo.alloc(n_el);
                    halo_ptr = hp;
                    inkling2_conv_halo_kernel(q, cd, hp, c4n, n_tok, n_seq, n_col, nc,
                                              cur_t, cur_s, halo_b_stride, halo_s_stride);
                }
            }

#define INKLING2_CONV_LAUNCH(HR, NC, HD) \
            inkling2_conv_kernel<HR, NC, HD>(q, pd, cd, wd, rd, yd, d_per_head, dyn_s1, dyn_s2, dd, ed, \
                (NC > 0 ? halo_ptr : nullptr), halo_b_stride, halo_s_stride, \
                n_col, nc, nch, n_tok, n_seq, past_c, past_s, cur_t, cur_s, w_c, res_t, dst_t, cell_s, scale)

            // dynamic taps x residual x compile-time tap count
            const int key = (dyn ? 4 : 0) | (residual ? 2 : 0) | (nc == 4 ? 1 : 0);
            switch (key) {
                case 0: INKLING2_CONV_LAUNCH(false, 0, false); break;
                case 1: INKLING2_CONV_LAUNCH(false, 4, false); break;
                case 2: INKLING2_CONV_LAUNCH(true,  0, false); break;
                case 3: INKLING2_CONV_LAUNCH(true,  4, false); break;
                case 4: INKLING2_CONV_LAUNCH(false, 0, true);  break;
                case 5: INKLING2_CONV_LAUNCH(false, 4, true);  break;
                case 6: INKLING2_CONV_LAUNCH(true,  0, true);  break;
                case 7: INKLING2_CONV_LAUNCH(true,  4, true);  break;
                default: GGML_ABORT("fatal error");
            }
#undef INKLING2_CONV_LAUNCH

            if (!args.conv_direct && !inplace_alias && args.dst->data != res->data) {
                q->memcpy(args.dst->data, res->data, ggml_nbytes(args.dst));
            }
        } break;

        default: GGML_ABORT("fatal error");
    }
}
