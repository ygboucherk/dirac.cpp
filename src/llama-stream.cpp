#include "llama-stream.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

// a weight that lives in host memory and can be streamed
static bool stream_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// the bank tensor is recreated from ne and type, so the rows must be contiguous
static bool stream_is_contiguous(const ggml_tensor * t) {
    return t->nb[1] == ggml_row_size(t->type, t->ne[0]) && t->nb[2] == t->nb[1]*t->ne[1];
}

// dense weights are 2D or 1D; experts are 3D over the expert axis
static bool stream_shape_ok(const ggml_tensor * t, bool expert) {
    if (t->ne[3] != 1 || t->ne[0] <= 1) {
        return false;
    }
    return expert ? (t->ne[2] > 1 && t->ne[1] > 1) : (t->ne[2] == 1);
}

// reads the model file directly, bypassing the page cache; the fill falls back to the
// mmap copy when this is not available. the platform split stays in this type.
struct stream_io {
    static constexpr size_t bounce_min = 4u << 20; // per-thread staging buffer

    std::unique_ptr<llama_file> file;
    size_t align = 0;

#ifndef _WIN32
    bool open(const std::string & path) {
        if (path.empty()) {
            return false;
        }
        try {
            file = std::make_unique<llama_file>(path.c_str(), "rb", true);
            if (!file->has_direct_io()) {
                file.reset();
                return false;
            }
            align = file->read_alignment();
        } catch (const std::exception &) {
            file.reset();
        }
        return file != nullptr;
    }
#else
    bool open(const std::string &) {
        return false;
    }
#endif

    // bytes copied; fewer than len at the end of the file
    size_t read(size_t off, void * dst, size_t len, char * bounce, size_t bounce_size) const {
        return file ? file->read_at(off, dst, len, bounce, bounce_size) : 0;
    }

    size_t bounce_size() const {
        if (!file) {
            return 0;
        }
        return (std::max(align, bounce_min) + align - 1) & ~(align - 1);
    }

    char * alloc_bounce(size_t * size) const {
        *size = bounce_size();
#ifndef _WIN32
        if (*size == 0) {
            return nullptr;
        }
        void * p = nullptr;
        if (posix_memalign(&p, align, *size) != 0) {
            return nullptr;
        }
        return (char *) p;
#else
        return nullptr;
#endif
    }

    static void free_bounce(char * p) {
        free(p);
    }
};

struct stream_tickets {
    static constexpr size_t max_uses_per_layer = 8; // headroom for graphs that revisit a layer

    std::vector<ggml_tensor *> list; // host I32 [1], one per layer use
    std::unordered_map<const ggml_tensor *, int32_t> use_of; // ticket -> use index
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    size_t buf_size = 0;

    bool alloc(int32_t n_layer) {
        // if a graph needs more uses, begin_use() keeps the host weight instead
        const size_t max_tickets = max_uses_per_layer*((size_t) n_layer + 1);
        const size_t align_host = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        buf_size = GGML_PAD(max_tickets*sizeof(int32_t), align_host);
        buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), buf_size));
        if (!buf) {
            return false;
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ggml_init_params params_host = {
            /*.mem_size   =*/ max_tickets*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx.reset(ggml_init(params_host));
        if (!ctx) {
            return false;
        }
        list.reserve(max_tickets);
        use_of.reserve(max_tickets);
        for (size_t i = 0; i < max_tickets; ++i) {
            ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
            t->data = (char *) ggml_backend_buffer_get_base(buf.get()) + i*sizeof(int32_t);
            t->buffer = buf.get();
            *(int32_t *) t->data = 0;
            ggml_format_name(t, "stream.ticket.%zu", i);
            list.push_back(t);
            use_of[t] = (int32_t) i;
        }
        return true;
    }

    size_t size() const {
        return list.size();
    }

    ggml_tensor * at(int32_t u) const {
        return list[u];
    }

    int32_t index_of(const ggml_tensor * t) const {
        const auto it = use_of.find(t);
        return it != use_of.end() ? it->second : -1;
    }
};

struct stream_ring {
    struct weight {
        ggml_tensor * src      = nullptr;
        size_t        off      = (size_t) -1; // file offset, -1 if unknown
        size_t        slot_off = 0;           // byte offset inside a slot
    };

    struct layer {
        std::vector<weight>        w;    // one entry per streamed tensor
        std::vector<ggml_tensor *> view; // [n_slots * w.size()]
    };

    struct slot {
        std::thread thread;
        int32_t layer = -1; // layer in this slot, valid after the thread is joined
    };

    int32_t n_slots = 1;
    int32_t n_layer = 0;
    int32_t n_fill_threads = 2; // threads that split one layer fill; env: LLAMA_STREAM_FILL_THREADS

    // the mmap source goes through the page cache, which under memory pressure forces reclaim
    // and swap writes; reading the file directly avoids that. env: LLAMA_STREAM_O_DIRECT=0 disables
    stream_io io;

    ggml_backend_t             backend = nullptr;
    ggml_backend_buffer_type_t buft    = nullptr;
    ggml_backend_buffer_ptr    buf;
    size_t                     buf_size = 0;
    size_t                     n_tensors = 0;       // streamed tensors, for the log
    size_t                     n_layers_streamed = 0;

    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> tensor_of; // w -> {il, ip}

    // the ring is keyed by graph use, not by block: a looped graph revisits blocks
    // the per-graph use list lives in llama_stream_use, owned by the graph result
    std::vector<slot> slots;

    ggml_context_ptr ctx_bank;

    explicit stream_ring(int32_t n_layer_) : n_layer(n_layer_) {
        if (const char * env = getenv("LLAMA_STREAM_FILL_THREADS")) {
            n_fill_threads = std::max(1, std::min(8, atoi(env)));
        }
    }

    bool init(const llama_model & model, const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, int depth) {
        if (!init_backend(backends, bufts)) {
            return false;
        }

        std::map<int32_t, std::vector<ggml_tensor *>> by_layer;
        if (!collect_layers(model, by_layer)) {
            return false;
        }
        if (!alloc_bank(model, size, depth, by_layer)) {
            return false;
        }
        init_direct_io(model);
        return true;
    }

    bool enabled() const {
        return buf != nullptr;
    }

    // one GPU for now; the layers of other devices are left alone
    bool init_backend(const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts) {
        size_t idev = backends.size();
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                idev = i;
                break;
            }
        }
        if (idev == backends.size()) {
            LLAMA_LOG_WARN("%s: stream cache requires a GPU backend\n", __func__);
            return false;
        }
        backend = backends[idev];
        buft    = bufts[idev];

        ggml_backend_buffer_type_t buft_bank = ggml_backend_dev_shared_buffer_type(ggml_backend_get_device(backend));
        if (buft_bank != nullptr) {
            buft = buft_bank;
        } else if (!ggml_backend_buft_is_host(buft)) {
            LLAMA_LOG_WARN("%s: %s has no CPU writable bank, stream cache is disabled\n", __func__,
                    ggml_backend_buft_name(buft));
            return false;
        }
        return true;
    }

    // true if the backend can multiply this streamed weight; 1D vectors are read by
    // elementwise ops, which the scheduler checks per op
    bool stream_supported(ggml_tensor * t, ggml_context * ctx_probe, bool expert) {
        ggml_reset(ctx_probe);
        if (expert) {
            ggml_tensor * act = ggml_new_tensor_3d(ctx_probe, GGML_TYPE_F32, t->ne[0], 1, 1);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx_probe, GGML_TYPE_I32, 1, 1);
            ggml_tensor * probe = ggml_mul_mat_id(ctx_probe, t, act, ids);
            return ggml_backend_supports_op(backend, probe);
        }
        if (t->ne[1] > 1) {
            ggml_tensor * act   = ggml_new_tensor_2d(ctx_probe, GGML_TYPE_F32, t->ne[0], 1);
            ggml_tensor * probe = ggml_mul_mat(ctx_probe, t, act);
            return ggml_backend_supports_op(backend, probe);
        }
        return true;
    }

    // probe the streamable weights and group them by layer
    bool collect_layers(const llama_model & model, std::map<int32_t, std::vector<ggml_tensor *>> & by_layer) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);

        ggml_init_params params_probe = {
            /*.mem_size   =*/ 5*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx_probe = ggml_init(params_probe);
        if (ctx_probe == nullptr) {
            LLAMA_LOG_WARN("%s: failed to create the stream probe context\n", __func__);
            return false;
        }

        const std::vector<ggml_tensor *> all = model.tensors();
        for (ggml_tensor * t : all) {
            // only repeating-block tensors are streamed; the token embedding and the output head are not
            const llama_model::block_tensor * bt = model.block_tensor_of(t);
            if (bt == nullptr) {
                continue;
            }
            const int32_t il = bt->il;
            if (il < 0 || il >= n_layer || model.dev_layer(il) != dev) {
                continue;
            }
            if (!stream_is_host_weight(t) || !stream_is_contiguous(t)) {
                continue;
            }
            const bool expert = llm_tensor_info_for(bt->kind).op == GGML_OP_MUL_MAT_ID;
            if (!stream_shape_ok(t, expert)) {
                continue;
            }
            if (!stream_supported(t, ctx_probe, expert)) {
                continue;
            }
            by_layer[il].push_back(t);
        }
        ggml_free(ctx_probe);
        if (by_layer.empty()) {
            LLAMA_LOG_INFO("%s: no host dense or expert weights on the GPU, stream cache is disabled\n", __func__);
            return false;
        }
        return true;
    }

    // size the ring from the largest layer, then allocate the bank
    bool alloc_bank(const llama_model & model, size_t size, int depth, const std::map<int32_t, std::vector<ggml_tensor *>> & by_layer) {
        const size_t align = ggml_backend_buft_get_alignment(buft);
        size_t max_layer_bytes = 0;
        n_tensors = 0;
        n_layers_streamed = by_layer.size();
        layers.resize(n_layer);
        for (auto & [il, ts] : by_layer) {
            layer & l = layers[il];
            size_t off = 0;
            for (ggml_tensor * t : ts) {
                l.w.push_back({ t, model.mmap_offset(t), off });
                off += GGML_PAD(ggml_nbytes(t), align);
            }
            // one slot is the largest layer (dense + experts); smaller layers leave the rest unused
            max_layer_bytes = std::max(max_layer_bytes, off);
            n_tensors += ts.size();
        }
        if (max_layer_bytes == 0 || size < max_layer_bytes) {
            LLAMA_LOG_WARN("%s: stream cache budget of %.2f MiB is too small for a %.2f MiB layer\n", __func__,
                    size/1024.0/1024.0, max_layer_bytes/1024.0/1024.0);
            return false;
        }

        const int32_t max_depth = std::max(1, depth);
        n_slots = std::min<int32_t>(max_depth + 1, (int32_t) (size / max_layer_bytes));
        if (n_slots < 1) {
            return false;
        }
        buf_size = (size_t) n_slots*max_layer_bytes;
        buf.reset(ggml_backend_buft_alloc_buffer(buft, buf_size));
        if (!buf) {
            LLAMA_LOG_WARN("%s: failed to allocate the %.2f MiB bank\n", __func__, buf_size/1024.0/1024.0);
            return false;
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(buf.get(), 0);

        if (!create_views(by_layer, max_layer_bytes)) {
            return false;
        }

        slots.resize(n_slots);
        return true;
    }

    // index of the bank view of tensor ip in slot s
    static size_t view_index(const layer & l, int32_t slot, size_t ip) {
        return (size_t) slot*l.w.size() + ip;
    }

    // the layer for use u lives in slot u % n_slots
    int32_t slot_of(int32_t u) const {
        return u % n_slots;
    }

    bool find(const ggml_tensor * w, int32_t & il, size_t & ip) const {
        const auto it = tensor_of.find(w);
        if (it == tensor_of.end()) {
            return false;
        }
        il = it->second.first;
        ip = it->second.second;
        return true;
    }

    ggml_tensor * view_for(int32_t il, size_t ip, int32_t u) const {
        const layer & l = layers[il];
        return l.view[view_index(l, slot_of(u), ip)];
    }

    // one view per tensor and slot, all pointing into the bank
    bool create_views(const std::map<int32_t, std::vector<ggml_tensor *>> & by_layer, size_t max_layer_bytes) {
        const size_t n_bank_tensors = n_slots*n_tensors + by_layer.size() + 1;
        ggml_init_params params_bank = {
            /*.mem_size   =*/ n_bank_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_bank.reset(ggml_init(params_bank));
        if (!ctx_bank) {
            LLAMA_LOG_WARN("%s: failed to create the stream bank context\n", __func__);
            return false;
        }

        for (auto & kv : by_layer) {
            const int32_t il = kv.first;
            layer & l = layers[il];
            l.view.resize((size_t) n_slots*l.w.size());
            for (int32_t s = 0; s < n_slots; ++s) {
                for (size_t ip = 0; ip < l.w.size(); ++ip) {
                    const ggml_tensor * t = l.w[ip].src;
                    // dense tensors have ne[2] == 1, experts have ne[2] == n_expert, so one view covers both
                    ggml_tensor * v = ggml_new_tensor_3d(ctx_bank.get(), t->type, t->ne[0], t->ne[1], t->ne[2]);
                    GGML_ASSERT(ggml_nbytes(v) == ggml_nbytes(t));
                    v->data = (char *) ggml_backend_buffer_get_base(buf.get()) + (size_t) s*max_layer_bytes + l.w[ip].slot_off;
                    v->buffer = buf.get();
                    GGML_ASSERT(ggml_backend_buffer_init_tensor(buf.get(), v) == GGML_STATUS_SUCCESS);
                    ggml_format_name(v, "stream.%d.%s.%d", il, t->name, s);
                    l.view[view_index(l, s, ip)] = v;
                }
            }
            for (size_t ip = 0; ip < l.w.size(); ++ip) {
                tensor_of[l.w[ip].src] = { il, (int32_t) ip };
            }
        }
        return true;
    }

    void init_direct_io(const llama_model & model) {
        const char * env_direct = getenv("LLAMA_STREAM_O_DIRECT");
        if (env_direct != nullptr && atoi(env_direct) == 0) {
            return;
        }
        for (const auto & l : layers) {
            for (const weight & wt : l.w) {
                if (wt.off == (size_t) -1) {
                    return;
                }
            }
        }
        io.open(model.fname);
    }

    ~stream_ring() {
        reset_prefetch();
    }

    // start kernel readahead of the layer source before the copy
    void prefetch_layer(int32_t il) const {
        if (io.file) {
            return; // a direct read must not populate the page cache
        }
        const layer & l = layers[il];
        llama_memory_ranges mr;
        mr.reserve(l.w.size());
        for (const weight & wt : l.w) {
            mr.push_back({ wt.src->data, ggml_nbytes(wt.src) });
        }
        llama_prefetch(std::move(mr));
    }

    // fill the whole slot: dense tensors and all experts of the layer
    void fill_layer(int32_t il, int32_t slot) {
        struct task {
            size_t ip;
            size_t off;
            size_t len;
        };
        const layer & l = layers[il];
        const size_t n = l.w.size();
        const size_t chunk_bytes = stream_io::bounce_min;
        std::vector<task> tasks;
        for (size_t ip = 0; ip < n; ++ip) {
            const size_t len = ggml_nbytes(l.w[ip].src);
            for (size_t off = 0; off < len; off += chunk_bytes) {
                tasks.push_back({ ip, off, std::min(chunk_bytes, len - off) });
            }
        }
        const size_t n_workers = std::min<size_t>(n_fill_threads, std::max<size_t>(tasks.size(), 1));
        std::vector<std::vector<task>> plan(n_workers);
        std::vector<size_t> load(n_workers, 0);
        for (const task & t : tasks) {
            size_t w = 0;
            for (size_t i = 1; i < n_workers; ++i) {
                if (load[i] < load[w]) {
                    w = i;
                }
            }
            plan[w].push_back(t);
            load[w] += t.len;
        }
        auto copy_one = [&](const task & t, char * bounce, size_t bounce_size) {
            ggml_tensor * dst = l.view[view_index(l, slot, t.ip)];
            const weight & wt = l.w[t.ip];
            char * dst_data = (char *) dst->data + t.off;
            if (bounce != nullptr && wt.off != (size_t) -1) {
                if (io.read(wt.off + t.off, dst_data, t.len, bounce, bounce_size) == t.len) {
                    return;
                }
            }
            memcpy(dst_data, (const char *) wt.src->data + t.off, t.len);
        };
        auto copy_plan = [&](size_t w) {
            size_t bounce_size = 0;
            char * bounce = io.alloc_bounce(&bounce_size);
            for (const task & t : plan[w]) {
                copy_one(t, bounce, bounce_size);
            }
            stream_io::free_bounce(bounce);
        };
        if (n_workers <= 1) {
            copy_plan(0);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(n_workers - 1);
            for (size_t w = 1; w < n_workers; ++w) {
                workers.emplace_back(copy_plan, w);
            }
            copy_plan(0);
            for (auto & t : workers) {
                t.join();
            }
        }
        slots[slot].layer = il;
    }

    void start_prefetch(const llama_stream_use & use, int32_t u) {
        if (n_slots < 2 || u < 0 || u >= (int32_t) use.layer.size() || !use.committed[u]) {
            return;
        }
        const int32_t il   = use.layer[u];
        const int32_t slot_index = slot_of(u);
        slot & sl = slots[slot_index];
        // check the thread first: it may still be writing the slot
        if (sl.thread.joinable() || sl.layer == il) {
            return;
        }
        prefetch_layer(il);
        sl.thread = std::thread([this, il, slot_index] { fill_layer(il, slot_index); });
    }

    void reset_prefetch() {
        for (auto & sl : slots) {
            if (sl.thread.joinable()) {
                sl.thread.join();
            }
        }
    }

    // wait for the prefetch that owns this slot, if any
    void join_slot(int32_t slot_index) {
        slot & sl = slots[slot_index];
        if (sl.thread.joinable()) {
            sl.thread.join();
        }
    }

    void prepare_use(int32_t u, int32_t il) {
        const int32_t slot_index = slot_of(u);
        join_slot(slot_index);
        if (slots[slot_index].layer != il) {
            prefetch_layer(il);
            fill_layer(il, slot_index);
        }
    }

    // keep the lookahead window full: the first use fills it, later uses add one layer
    void start_window(const llama_stream_use & use, int32_t u) {
        const int32_t lookahead = n_slots - 1;
        if (lookahead <= 0) {
            return;
        }
        if (u == 0) {
            for (int32_t j = 1; j <= lookahead; ++j) {
                start_prefetch(use, u + j);
            }
        } else {
            start_prefetch(use, u + lookahead);
        }
    }
};

}

struct llama_stream_cache::impl {
    stream_tickets tickets;
    stream_ring ring;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, int depth) :
            ring((int32_t) model.layers.size()) {
        if (no_alloc) {
            LLAMA_LOG_WARN("%s: stream cache is disabled with no_alloc\n", __func__);
            return;
        }
        if (!ring.init(model, backends, bufts, size, depth)) {
            return;
        }
        if (!tickets.alloc(ring.n_layer)) {
            LLAMA_LOG_WARN("%s: failed to allocate the stream tickets\n", __func__);
            return;
        }

        LLAMA_LOG_INFO("%s: %s, %zu layers, %zu tensors, %d slots, %d fill threads, %.2f MiB bank, %s fill\n", __func__,
                ggml_backend_buft_name(ring.buft), ring.n_layers_streamed, ring.n_tensors, ring.n_slots, ring.n_fill_threads,
                ring.buf_size/1024.0/1024.0, ring.io.file ? "direct" : "mmap");
    }

    bool enabled() const {
        return ring.enabled();
    }

    ggml_backend_t backend() const {
        return enabled() ? ring.backend : nullptr;
    }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const {
        std::map<ggml_backend_buffer_type_t, size_t> res;
        if (enabled()) {
            res[ggml_backend_buffer_get_type(ring.buf.get())] += ring.buf_size;
        }
        if (tickets.buf) {
            res[ggml_backend_buffer_get_type(tickets.buf.get())] += tickets.buf_size;
        }
        return res;
    }

    ggml_tensor * begin_use(llama_stream_use & use, const ggml_tensor * w, int32_t & u) const {
        int32_t il = -1;
        size_t ip = 0;
        if (!ring.find(w, il, ip)) {
            u = -1;
            return nullptr;
        }
        if (use.committed.size() != tickets.size()) {
            use.committed.resize(tickets.size(), false);
            use.layer.reserve(tickets.size());
        }
        // one use per layer per graph: a shared physical layer (loop expansion) must not refill
        const int32_t n_uses = (int32_t) use.layer.size();
        if (use.last_use < 0 || use.layer[use.last_use] != il) {
            if (n_uses >= (int32_t) tickets.size()) {
                // out of tickets: keep the host weight for the rest of this graph
                if (!use.warned_no_ticket) {
                    LLAMA_LOG_WARN("%s: stream tickets exhausted after %zu layer uses, keeping host weights for the rest of this graph\n",
                            __func__, tickets.size());
                    use.warned_no_ticket = true;
                }
                u = -1;
                return nullptr;
            }
            u = n_uses;
            use.layer.push_back(il);
            use.last_use = u;
        } else {
            u = use.last_use;
        }
        return ring.view_for(il, ip, u);
    }

    void cancel_use(llama_stream_use & use, int32_t u) const {
        if (u < 0 || u >= (int32_t) use.committed.size() || use.last_use != u ||
            u != (int32_t) use.layer.size() - 1 || use.committed[u]) {
            return;
        }
        use.committed[u] = false;
        use.layer.pop_back();
        use.last_use = (int32_t) use.layer.size() - 1;
    }

    void commit_use(const llm_graph_context & g, llama_stream_use & use, int32_t u) const {
        // one ticket per use: the scheduler copies a host tensor once per graph, so a
        // shared ticket would not refill a layer that a later loop pass revisits
        if (u < 0 || u >= (int32_t) use.committed.size() || use.committed[u]) {
            return;
        }
        GGML_ASSERT(u < (int32_t) use.layer.size());
        ggml_tensor * ticket = tickets.at(u);
        use.committed[u] = true;
        // the get_rows forces the scheduler to start a split and call the copy callback for the host ticket
        ggml_tensor * out = ggml_get_rows(g.ctx0, ticket, ticket);
        ggml_backend_sched_set_tensor_backend(g.sched, out, ring.backend);
        ggml_build_forward_expand(g.gf, out);
    }

    // scheduler copy callback: fill the use's slot, then keep the lookahead window full
    bool copy(ggml_backend_t backend_, const ggml_tensor * src, ggml_tensor * dst, llama_stream_use & use) {
        const int32_t u = tickets.index_of(src);
        if (u < 0) {
            return false;
        }
        GGML_ASSERT(backend_ == ring.backend);
        GGML_ASSERT(u >= 0 && u < (int32_t) use.layer.size());
        GGML_ASSERT(use.committed[u]);

        ring.prepare_use(u, use.layer[u]);
        ring.start_window(use, u);

        // the ticket value is irrelevant, but the destination must be defined
        const int32_t zero = 0;
        ggml_backend_tensor_set_async(backend_, dst, &zero, 0, sizeof(zero));
        return true;
    }

    void reset_prefetch() {
        ring.reset_prefetch();
    }
};

llama_stream_cache::llama_stream_cache(const llama_model & model, bool no_alloc,
        const std::vector<ggml_backend_t> & backends,
        const std::vector<ggml_backend_buffer_type_t> & bufts,
        size_t size, int depth) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, depth)) {
}

llama_stream_cache::~llama_stream_cache() = default;

ggml_tensor * llama_stream_cache::begin_use(llama_stream_use & use, const ggml_tensor * w, int32_t & use_idx) const {
    return pimpl->begin_use(use, w, use_idx);
}

void llama_stream_cache::cancel_use(llama_stream_use & use, int32_t use_idx) const {
    pimpl->cancel_use(use, use_idx);
}

ggml_backend_t llama_stream_cache::backend() const {
    return pimpl->backend();
}

void llama_stream_cache::commit_use(const llm_graph_context & g, llama_stream_use & use, int32_t use_idx) const {
    pimpl->commit_use(g, use, use_idx);
}

bool llama_stream_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, llama_stream_use & use) {
    return pimpl->copy(backend, src, dst, use);
}

void llama_stream_cache::reset_prefetch() {
    pimpl->reset_prefetch();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_stream_cache::memory_breakdown() const {
    return pimpl->memory_breakdown();
}
