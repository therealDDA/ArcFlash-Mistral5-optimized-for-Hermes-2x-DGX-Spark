// Fake CUDA runtime: enough of libcudart / libcuda for nvcc host stubs and for this engine to link and run unchanged.
//
// Every asynchronous call becomes an Op in a dependency graph (stream order, event waits, NULL stream rule). The
// EMU_STREAMS mode decides when ops run:
//   eager  run at submission, host waits (default)
//   async  ready ops run concurrently, as on the device
//   lazy   nothing runs before a synchronising call, which then runs only what it depends on
//   rand   like lazy, plus random ready ops at every call (EMU_SEED), and everything that is ready while the host makes no calls
// lazy and rand are legal but hostile schedules: work ordered by luck instead of by an event shows up as wrong data.
#include "emu_cuda.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <thread>

using namespace emu;

struct CUevent_st { std::shared_ptr<Op> op; CUgraph_st* cap = nullptr; std::vector<CUgraphNode_st*> cap_nodes; u32 flags = 0; bool from_capture = false; };
struct Capture { CUgraph_st* g; CUstream_st* origin; std::map<CUstream_st*, std::vector<CUgraphNode_st*>> front; std::thread::id th; int mode; u64 id = 0; std::vector<cudaGraphEdgeData> edges; };
struct CUstream_st { std::shared_ptr<Op> last; int dev = 0; bool nonblocking = false; int prio = 0; int id = 0; Capture* cap = nullptr; int vid = -1; };
struct CUgraphNode_st {
    int type = cudaGraphNodeTypeEmpty; CUgraph_st* g = nullptr; std::vector<CUgraphNode_st*> deps;
    Kernel* k = nullptr; std::vector<u8> params; std::vector<void*> pptr; dim3 gd, bd; u32 dyn = 0; int prio = 0;
    std::function<void()> fn; std::string what;
    CUgraph_st* child = nullptr;                                         // owned
    u64 handle = 0; int ctype = 0; std::vector<CUgraph_st*> bodies;      // conditional, owned
    CUgraph_st** body_arr = nullptr;
};
struct CUgraph_st { std::vector<CUgraphNode_st*> nodes; std::vector<u64> handles; };
struct CUgraphExec_st { CUgraph_st* g; std::shared_ptr<Op> last; int dev = 0; };

namespace {
struct Rt {
    std::mutex mu; std::condition_variable cv;
    std::map<int, CUstream_st> null_streams;                  // per device
    std::set<CUstream_st*> streams;
    std::vector<std::shared_ptr<Op>> pending;                 // submitted, not done (lazy / rand / async)
    std::deque<std::shared_ptr<Op>> fnq; std::condition_variable fnq_cv; int fn_threads = 0, fn_idle = 0;
    u64 schedule = 0;                                         // see gpuemu_schedule()
    u64 calls = 0; bool idle = false;                         // rand: number of runtime calls, the host makes none at the moment
    u64 rng = 1; int next_stream = 1; std::map<void*, const char*> host_allocs;
};
Rt& rt() { static Rt* r = [] { core_init(); auto* x = new Rt(); x->rng = opt.seed * 0x9E3779B97F4A7C15ull | 1; return x; }(); return *r; }
thread_local int tl_dev = 0; thread_local cudaError_t tl_err = cudaSuccess; thread_local Capture* tl_cap = nullptr;
struct CallCfg { dim3 g, b; size_t sh; cudaStream_t s; };
thread_local std::vector<CallCfg> tl_cfg;

cudaError_t fail(cudaError_t e, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
cudaError_t fail(cudaError_t e, const char* fmt, ...) {
    char b[1024]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    report(0, "CUDA call fails with %s: %s", cudaGetErrorString(e), b); tl_err = e; return e;
}
CUstream_st* st(cudaStream_t s) {
    if (s == nullptr || s == cudaStreamLegacy || s == cudaStreamPerThread) { auto& r = rt(); std::lock_guard<std::mutex> l(r.mu); auto& n = r.null_streams[tl_dev]; n.dev = tl_dev; return &n; }
    return s;
}

// ------------------------------------------------------------------------------------------------------------------
// op execution
// ------------------------------------------------------------------------------------------------------------------
void finish(const std::shared_ptr<Op>& op);
void exec_sync(const std::shared_ptr<Op>& op) {              // state is RUNNING
    op->t0 = now_ns();
    if (op->grid) grid_run(op->grid); else if (op->fn) { foot_set_current(foot_of(op->ord)); op->fn(); op->fn = nullptr; foot_set_current(nullptr); }   // its code may be unloaded once the op is done (dlclose of NCCL)
    finish(op);
}
void start_async_locked(const std::shared_ptr<Op>& op);
void finish(const std::shared_ptr<Op>& op) {
    if (op->ord) order_done(op->ord);
    auto& r = rt(); std::vector<std::shared_ptr<Op>> drop;    // destroy closures outside the lock
    std::unique_lock<std::mutex> l(r.mu);
    op->t1 = now_ns(); op->state = Op::DONE; activity++;
    auto it = std::find(r.pending.begin(), r.pending.end(), op); if (it != r.pending.end()) r.pending.erase(it);
    op->deps.clear(); auto fn = std::move(op->fn); op->fn = nullptr; auto g = std::move(op->grid);
    for (auto& w : op->waiters) if (--w->ndep == 0 && (opt.streams == 1 || r.idle) && w->state == Op::WAITING) start_async_locked(w);
    drop.swap(op->waiters); r.cv.notify_all(); l.unlock();
}
void fn_worker() {
    auto& r = rt(); std::unique_lock<std::mutex> l(r.mu);
    for (;;) {
        while (r.fnq.empty()) { r.fn_idle++; r.fnq_cv.wait(l); r.fn_idle--; }
        auto op = r.fnq.front(); r.fnq.pop_front(); l.unlock(); exec_sync(op); op.reset(); l.lock();
    }
}
void start_async_locked(const std::shared_ptr<Op>& op) {
    auto& r = rt(); op->state = Op::RUNNING;
    if (op->grid) { op->t0 = now_ns(); auto o = op; op->grid->on_done = [o] { finish(o); }; grid_submit(op->grid); return; }
    if (!op->fn) { // marker: complete it without a detour, but not recursively under the lock
    }
    r.fnq.push_back(op);
    if (r.fn_idle < (int)r.fnq.size() && r.fn_threads < 64) { r.fn_threads++; std::thread(fn_worker).detach(); }
    r.fnq_cv.notify_one();
}
std::shared_ptr<Op> ready_in_closure(const std::shared_ptr<Op>& t, std::set<Op*>& seen, bool any) {
    if (t->state != Op::WAITING || !seen.insert(t.get()).second) return nullptr;
    bool blocked = false; std::vector<std::shared_ptr<Op>> ds;
    for (auto& d : t->deps) if (d->state != Op::DONE) { blocked = true; ds.push_back(d); }
    if (!blocked) return t;
    if (any && ds.size() > 1) std::rotate(ds.begin(), ds.begin() + rnd(rt().rng) % ds.size(), ds.end());
    for (auto& d : ds) if (auto x = ready_in_closure(d, seen, any)) return x;
    return nullptr;
}
std::shared_ptr<Op> random_ready() {
    auto& r = rt(); std::vector<std::shared_ptr<Op>> v;
    for (auto& p : r.pending) if (p->state == Op::WAITING && p->ndep == 0) v.push_back(p);
    return v.empty() ? nullptr : v[rnd(r.rng) % v.size()];
}
// rand: a GPU goes on when the host does something else, or waits in a kernel for another rank. After 20 ms without a call and without a finished
// operation everything that is ready runs as in async mode, until the next call. Without this two processes can wait for each other for ever.
void idle_main() {
    auto& r = rt(); u64 calls = 0, act = 0; int n = 0;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5)); std::lock_guard<std::mutex> l(r.mu);
        if (r.idle || calls != r.calls || act != activity) { calls = r.calls; act = activity; n = 0; continue; }
        if (++n < 4) continue;
        r.idle = true; std::vector<std::shared_ptr<Op>> v; for (auto& p : r.pending) if (p->state == Op::WAITING && p->ndep == 0) v.push_back(p);
        for (auto& p : v) start_async_locked(p);
    }
}
void host_calls_locked(Rt& r) { r.calls++; r.idle = false; static bool once = [] { if (opt.streams == 3) std::thread(idle_main).detach(); return true; }(); (void)once; }
// A randomly chosen operation can belong to another device. Running it
// synchronously here could pin rank B's host thread in a wait for work that
// only rank B can still submit. Keep the random choice but use the device
// workers for foreign operations, just as the idle scheduler does.
void run_ready_locked(std::unique_lock<std::mutex>& l, const std::shared_ptr<Op>& x) {
    if (opt.streams == 3 && x->dev != tl_dev) { start_async_locked(x); return; }
    x->state = Op::RUNNING; l.unlock(); exec_sync(x); l.lock();
}
void wait_op(std::shared_ptr<Op> op) {
    if (!op) return;
    auto& r = rt(); std::unique_lock<std::mutex> l(r.mu); host_calls_locked(r);
    while (op->state != Op::DONE) {
        if (opt.streams < 2) { r.cv.wait(l); continue; }
        std::set<Op*> seen; std::shared_ptr<Op> x = opt.streams == 3 ? random_ready() : ready_in_closure(op, seen, false);
        if (!x) { r.cv.wait(l); continue; }
        run_ready_locked(l, x);
    }
    if (op->ord) order_host_wait(op->ord);
}
void wait_all(int dev) {
    auto& r = rt();
    if (opt.order) {
        std::vector<std::shared_ptr<Op>> v; { std::lock_guard<std::mutex> l(r.mu); for (auto* s : r.streams) if (s->dev == dev && s->last) v.push_back(s->last); if (r.null_streams[dev].last) v.push_back(r.null_streams[dev].last); }
        for (auto& o : v) wait_op(o);
    }
    for (;;) {
        std::shared_ptr<Op> x;
        { std::lock_guard<std::mutex> l(r.mu); for (auto& p : r.pending) if (dev < 0 || p->dev == dev) { x = p; break; } }
        if (!x) return;
        wait_op(x);
    }
}
std::shared_ptr<Op> submit(CUstream_st* s, std::shared_ptr<Op> op, const std::vector<std::shared_ptr<Op>>& extra = {}) {
    auto& r = rt(); op->dev = s->dev;
    {
        std::unique_lock<std::mutex> l(r.mu); host_calls_locked(r);
        for (const char* c = op->what; *c; c++) r.schedule = (r.schedule ^ (u8)*c) * 1099511628211ull;
        r.schedule = (r.schedule ^ ((u64)s->id << 32 | (op->grid ? op->grid->g.x : 0))) * 1099511628211ull;
        auto dep = [&](const std::shared_ptr<Op>& d) { if (d && d->state != Op::DONE && std::find(op->deps.begin(), op->deps.end(), d) == op->deps.end()) { op->deps.push_back(d); d->waiters.push_back(op); op->ndep++; } };
        CUstream_st* n = &r.null_streams[s->dev]; n->dev = s->dev;
        dep(s->last); for (auto& e : extra) dep(e);
        if (s == n) { for (auto* x : r.streams) if (!x->nonblocking && x->dev == s->dev) dep(x->last); }
        else if (!s->nonblocking) dep(n->last);
        if (opt.order) {
            std::vector<std::shared_ptr<OrderOp>> d{s->last ? s->last->ord : nullptr}; for (auto& e : extra) if (e) d.push_back(e->ord);
            if (s == n) { for (auto* x : r.streams) if (!x->nonblocking && x->dev == s->dev && x->last) d.push_back(x->last->ord); } else if (!s->nonblocking && n->last) d.push_back(n->last->ord);
            std::string what = op->what; if (op->grid) what += " " + std::to_string(op->grid->g.x) + "x" + std::to_string(op->grid->g.y);
            op->ord = order_submit(s->dev, s->id, s->vid, op->grid ? op->what : what, !strcmp(op->what, "event wait"), d);
            if (op->grid) op->grid->foot = foot_of(op->ord);
        }
        s->last = op; r.pending.push_back(op);
        if (opt.streams == 1) { if (op->ndep == 0) start_async_locked(op); return op; }
        if (opt.streams == 0) {
            while (op->ndep) r.cv.wait(l);
            op->state = Op::RUNNING; l.unlock(); exec_sync(op); return op;
        }
        if (opt.streams == 3) while (rnd(r.rng) % 3 == 0) {
            auto x = random_ready(); if (!x) break;
            run_ready_locked(l, x);
        }
    }
    return op;
}
std::shared_ptr<Op> submit_fn(CUstream_st* s, std::function<void()> fn, const char* what) { auto op = std::make_shared<Op>(); op->fn = std::move(fn); op->what = what; return submit(s, op); }

// ------------------------------------------------------------------------------------------------------------------
// graphs
// ------------------------------------------------------------------------------------------------------------------
struct CondVal { std::atomic<u32> v{0}; u32 def = 0; bool assign = false; };
std::mutex& g_cond_mu = *new std::mutex(); std::map<u64, CondVal*>& g_cond = *new std::map<u64, CondVal*>(); u64 g_next_handle = 0x1001;

CUgraphNode_st* add_node(CUgraph_st* g, std::vector<CUgraphNode_st*> deps) {
    auto* n = new CUgraphNode_st(); n->g = g; std::sort(deps.begin(), deps.end()); deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
    for (auto* d : deps) if (d->g != g) die("graph node dependency belongs to a different graph");
    n->deps = std::move(deps); g->nodes.push_back(n); return n;
}
void free_graph(CUgraph_st* g) { for (auto* n : g->nodes) { if (n->child) free_graph(n->child); for (auto* b : n->bodies) free_graph(b); delete[] n->body_arr; delete n; } delete g; }
CUgraph_st* clone_graph(const CUgraph_st* g) {
    auto* c = new CUgraph_st(); c->handles = g->handles; std::map<const CUgraphNode_st*, CUgraphNode_st*> m;
    for (auto* n : g->nodes) {
        auto* x = new CUgraphNode_st(*n); x->g = c; x->pptr.clear(); x->body_arr = nullptr; for (auto*& d : x->deps) d = m.at(d);
        if (n->child) x->child = clone_graph(n->child); for (auto*& b : x->bodies) b = clone_graph(b);
        m[n] = x; c->nodes.push_back(x);
    }
    return c;
}
std::shared_ptr<Grid> make_grid(Kernel* k, const std::vector<u8>& params, dim3 g, dim3 b, u32 dyn, int dev) {
    auto x = std::make_shared<Grid>(); x->k = k; x->params = params; x->g = {g.x, g.y, g.z}; x->b = {b.x, b.y, b.z}; x->dynshared = dyn; x->device = dev; x->foot = foot_current(); return x;
}
void collect_handles(const CUgraph_st* g, std::vector<u64>& h) { h.insert(h.end(), g->handles.begin(), g->handles.end()); for (auto* n : g->nodes) { if (n->child) collect_handles(n->child, h); for (auto* b : n->bodies) collect_handles(b, h); } }
void run_graph(CUgraph_st* g, int dev);
void run_node(CUgraphNode_st* n, int dev) {
    switch (n->type) {
    case cudaGraphNodeTypeKernel: grid_run(make_grid(n->k, n->params, n->gd, n->bd, n->dyn, dev)); break;
    case cudaGraphNodeTypeGraph: run_graph(n->child, dev); break;
    case cudaGraphNodeTypeConditional: {
        CondVal* c; { std::lock_guard<std::mutex> l(g_cond_mu); c = g_cond.at(n->handle); }
        if (n->ctype == cudaGraphCondTypeIf) { u32 v = c->v; if (v) run_graph(n->bodies[0], dev); else if (n->bodies.size() > 1) run_graph(n->bodies[1], dev); }
        else if (n->ctype == cudaGraphCondTypeSwitch) { u32 v = c->v; if (v < n->bodies.size()) run_graph(n->bodies[v], dev); }
        else while (c->v) run_graph(n->bodies[0], dev);
        break;
    }
    default: if (n->fn) n->fn();
    }
}
// Nodes run in dependency order. async: everything that is ready runs concurrently; lazy and rand: random ready node.
void run_graph(CUgraph_st* g, int dev) {
    size_t N = g->nodes.size(); if (!N) return;
    if (opt.streams == 0) { for (auto* n : g->nodes) run_node(n, dev); return; }
    std::map<CUgraphNode_st*, int> idx; for (size_t i = 0; i < N; i++) idx[g->nodes[i]] = (int)i;
    std::vector<int> nd(N); std::vector<std::vector<int>> out(N); std::vector<int> ready;
    for (size_t i = 0; i < N; i++) { nd[i] = (int)g->nodes[i]->deps.size(); for (auto* d : g->nodes[i]->deps) out[idx.at(d)].push_back((int)i); if (!nd[i]) ready.push_back((int)i); }
    if (opt.streams != 1) {
        u64 s; { auto& r = rt(); std::lock_guard<std::mutex> l(r.mu); s = rnd(r.rng) | 1; }
        while (!ready.empty()) { size_t j = opt.streams == 2 ? ready.size() - 1 : rnd(s) % ready.size(); int i = ready[j]; ready.erase(ready.begin() + j); run_node(g->nodes[i], dev); for (int o : out[i]) if (--nd[o] == 0) ready.push_back(o); }
        return;
    }
    std::mutex m; std::condition_variable cv; std::vector<int> fin; size_t done = 0; std::vector<std::thread> th;
    std::unique_lock<std::mutex> l(m);
    auto complete = [&](int i) { std::lock_guard<std::mutex> q(m); fin.push_back(i); cv.notify_all(); };
    while (done < N) {
        std::vector<int> now; now.swap(ready); l.unlock();
        for (int i : now) {
            auto* n = g->nodes[i];
            if (n->type == cudaGraphNodeTypeKernel) { auto x = make_grid(n->k, n->params, n->gd, n->bd, n->dyn, dev); x->on_done = [&complete, i] { complete(i); }; grid_submit(x); }
            else if (now.size() == 1 || n->type == cudaGraphNodeTypeEmpty) { run_node(n, dev); complete(i); }
            else th.emplace_back([&, n, i, f = foot_current()] { foot_set_current(f); run_node(n, dev); complete(i); });
        }
        l.lock(); cv.wait(l, [&] { return !fin.empty(); });
        for (int i : fin) { done++; for (int o : out[i]) if (--nd[o] == 0) ready.push_back(o); } fin.clear();
    }
    l.unlock(); for (auto& t : th) t.join();
}

// Records a node when the stream is being captured. Returns nullptr otherwise.
CUgraphNode_st* capture_node(CUstream_st* s) {
    if (!s->cap) return nullptr;
    auto& f = s->cap->front[s]; auto* n = add_node(s->cap->g, f); f = {n}; return n;
}
bool capture_unsafe(const char* api) {
    if (!tl_cap || tl_cap->mode == cudaStreamCaptureModeRelaxed) return false;
    fail(cudaErrorStreamCaptureUnsupported, "%s while this thread captures a graph", api); return true;
}

// ------------------------------------------------------------------------------------------------------------------
// kernels
// ------------------------------------------------------------------------------------------------------------------
Kernel* any_kernel(const void* p) { if (auto* k = kernel_by_host(p)) return k; return is_kernel(p) ? (Kernel*)p : nullptr; }
cudaError_t check_launch(Kernel* k, dim3 g, dim3 b, size_t sh) {
    k->load(); const auto* ki = k->info; u64 nb = (u64)b.x * b.y * b.z; std::string nm = describe_kernel(k);
    if ((u64)g.x * g.y * g.z == 0 || !nb) return fail(cudaErrorInvalidConfiguration, "%s launched with grid %ux%ux%u block %ux%ux%u", nm.c_str(), g.x, g.y, g.z, b.x, b.y, b.z);
    if (nb > 1024 || b.x > 1024 || b.y > 1024 || b.z > 64 || g.y > 65535 || g.z > 65535) return fail(cudaErrorInvalidConfiguration, "%s launched with grid %ux%ux%u block %ux%ux%u", nm.c_str(), g.x, g.y, g.z, b.x, b.y, b.z);
    if (ki->maxntid && nb > ki->maxntid) return fail(cudaErrorInvalidConfiguration, "%s has __launch_bounds__(%u) and is launched with %llu threads", nm.c_str(), ki->maxntid, (unsigned long long)nb);
    size_t tot = sh ? ki->dyn_shared_off + sh : ki->static_shared, lim = std::max<size_t>(49152, k->max_dyn);
    if (sh && tot > lim) return fail(cudaErrorInvalidValue, "%s needs %zu bytes of shared memory but cudaFuncSetAttribute(MaxDynamicSharedMemorySize) allows %zu", nm.c_str(), tot, lim);
    if (tot > 232448) return fail(cudaErrorInvalidValue, "%s needs %zu bytes of shared memory", nm.c_str(), tot);
    if (ki->has_dyn_shared && !sh) report(0, "%s declares dynamic shared memory and is launched without any", nm.c_str());
    return cudaSuccess;
}
cudaError_t launch(Kernel* k, dim3 g, dim3 b, void** args, size_t sh, cudaStream_t s_) {
    if (cudaError_t e = check_launch(k, g, b, sh)) return e;
    const auto* ki = k->info; std::vector<u8> p(ki->param_bytes + 16);
    for (u32 i = 0; i < ki->nparams; i++) memcpy(&p[ki->param_off[i]], args[i], ki->param_size[i]);
    CUstream_st* s = st(s_);
    if (auto* n = capture_node(s)) { n->type = cudaGraphNodeTypeKernel; n->k = k; n->params = p; n->gd = g; n->bd = b; n->dyn = (u32)sh; n->prio = s->prio; return cudaSuccess; }
    if (tl_cap && s == &rt().null_streams[tl_dev]) return fail(cudaErrorStreamCaptureImplicit, "kernel launch on the NULL stream during capture");
    auto op = std::make_shared<Op>(); op->grid = make_grid(k, p, g, b, (u32)sh, s->dev); op->what = k->short_name.c_str();
    if (opt.verbose) std::fprintf(stderr, "[gpuemu] %s grid %ux%ux%u block %ux%ux%u smem %zu stream %d\n", k->short_name.c_str(), g.x, g.y, g.z, b.x, b.y, b.z, sh, s->id);
    submit(s, op); return cudaSuccess;
}

// ------------------------------------------------------------------------------------------------------------------
// copies
// ------------------------------------------------------------------------------------------------------------------
bool check_mem(const void* p, size_t n, const char* what) {
    if (!n) return true;
    if (in_arena(p)) { if (dev_range_ok(p, n)) return true; report(1, "%s of %zu bytes is out of bounds: %s", what, n, describe_addr((u64)p).c_str()); return false; }
    if ((u64)p < 65536) { report(1, "%s: null pointer", what); return false; }
    return true;
}
bool check_kind(const void* d, const void* s, int kind) {
    bool D = in_arena(d), S = in_arena(s); if (opt.ats) return true;
    if ((kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice) && !D) { report(1, "copy: destination %p is not a device address", d); return false; }
    if ((kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice) && !S) { report(1, "copy: source %p is not a device address", s); return false; }
    return true;
}
size_t span2d(size_t pitch, size_t w, size_t h) { return h ? pitch * (h - 1) + w : 0; }
void copy2d(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h) {
    if (!check_mem(d, span2d(dp, w, h), "copy destination") || !check_mem(s, span2d(sp, w, h), "copy source")) return;
    for (size_t i = 0; i < h; i++) { memcpy((u8*)d + i * dp, (const u8*)s + i * sp, w); if (in_arena(d)) mark_init((u8*)d + i * dp, w); foot_note((const u8*)s + i * sp, w, false); foot_note((u8*)d + i * dp, w, true); }
}
cudaError_t copy_any(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, int kind, cudaStream_t s_, bool async, const char* api) {
    if (!w || !h) return cudaSuccess;
    if (w > dp || w > sp) if (h > 1) return fail(cudaErrorInvalidPitchValue, "%s", api);
    CUstream_st* S = st(s_);
    if (S->cap) {
        check_mem(d, span2d(dp, w, h), "copy destination"); check_mem(s, span2d(sp, w, h), "copy source");
        auto* n = capture_node(S); n->type = cudaGraphNodeTypeMemcpy; n->fn = [=] { copy2d(d, dp, s, sp, w, h); }; return cudaSuccess;
    }
    if (tl_cap && !async && capture_unsafe(api)) return cudaErrorStreamCaptureUnsupported;
    if (!check_kind(d, s, kind) || !check_mem(d, span2d(dp, w, h), "copy destination") || !check_mem(s, span2d(sp, w, h), "copy source")) return tl_err = cudaErrorInvalidValue;
    bool pageable_src = !in_arena(s), pageable_dst = !in_arena(d);
    if (async && pageable_src && !pageable_dst && opt.streams) {      // the driver stages pageable memory at call time
        auto snap = std::make_shared<std::vector<u8>>(w * h); for (size_t i = 0; i < h; i++) memcpy(snap->data() + i * w, (const u8*)s + i * sp, w);
        submit_fn(S, [=] { copy2d(d, dp, snap->data(), w, w, h); }, "memcpy"); return cudaSuccess;
    }
    auto op = submit_fn(S, [=] { copy2d(d, dp, s, sp, w, h); }, "memcpy");
    if (!async || pageable_dst) wait_op(op);
    return cudaSuccess;
}
}  // namespace

namespace emu {
void set_conditional(u64 h, u32 v) { std::lock_guard<std::mutex> l(g_cond_mu); auto it = g_cond.find(h); if (it == g_cond.end()) { report(1, "cudaGraphSetConditional on unknown handle 0x%llx", (unsigned long long)h); return; } it->second->v = v; }
void submit_host_op(cudaStream_t s_, std::function<void()> fn, const char* what) {
    CUstream_st* s = st(s_);
    if (auto* n = capture_node(s)) { n->type = cudaGraphNodeTypeKernel; n->fn = std::move(fn); n->what = what; n->type = cudaGraphNodeTypeHost; return; }
    submit_fn(s, std::move(fn), what);
}
bool check_span(const void* p, size_t n, const char* what) { return check_mem(p, n, what); }
}


// ====================================================================================================================
// registration and launch entry points used by nvcc generated code
// ====================================================================================================================
extern "C" {
void** __cudaRegisterFatBinary(void* fat) { rt(); void** h = new void*[1]; h[0] = module_register(fat); return h; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
char __cudaInitModule(void**) { return 1; }
void __cudaRegisterFunction(void** h, const char* host, char*, const char* name, int, uint3*, uint3*, dim3*, dim3*, int*) { kernel_register(h[0], host, name); }
void __cudaRegisterVar(void** h, char* host, char*, const char* name, int, size_t size, int, int) { ((Module*)h[0])->hostvars[name] = {host, size}; }
unsigned __cudaPushCallConfiguration(dim3 g, dim3 b, size_t sh, CUstream_st* s) { tl_cfg.push_back({g, b, sh, s}); return 0; }
unsigned __cudaPopCallConfiguration(dim3* g, dim3* b, size_t* sh, void* s) { if (tl_cfg.empty()) return cudaErrorMissingConfiguration; auto c = tl_cfg.back(); tl_cfg.pop_back(); *g = c.g; *b = c.b; *sh = c.sh; *(cudaStream_t*)s = c.s; return 0; }
cudaError_t __cudaGetKernel(cudaKernel_t* k, const void* host) { auto* x = kernel_by_host(host); if (!x) die("launch of a kernel that is not registered"); *k = (cudaKernel_t)x; return cudaSuccess; }
cudaError_t __cudaLaunchKernel(cudaKernel_t k, dim3 g, dim3 b, void** args, size_t sh, cudaStream_t s) { return launch((Kernel*)k, g, b, args, sh, s); }
cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t k, dim3 g, dim3 b, void** args, size_t sh, cudaStream_t s) { return launch((Kernel*)k, g, b, args, sh, s); }
}
extern "C" cudaError_t cudaLaunchKernel(const void* f, dim3 g, dim3 b, void** args, size_t sh, cudaStream_t s) { auto* k = any_kernel(f); if (!k) return tl_err = cudaErrorInvalidDeviceFunction; return launch(k, g, b, args, sh, s); }

// Programmatic stream serialization allows early execution, but does not
// require it. Keep the stronger ordinary stream edge, also in captured graphs.
// No other non-default launch attributes are emulated.
extern "C" cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* c, const void* f, void** args) {
    if (!c || (c->numAttrs && !c->attrs)) return tl_err = cudaErrorInvalidValue;
    if (c->numAttrs > 1 || (c->numAttrs && c->attrs[0].id != cudaLaunchAttributeProgrammaticStreamSerialization))
        return tl_err = cudaErrorNotSupported;
    return cudaLaunchKernel(f, c->gridDim, c->blockDim, args, c->dynamicSmemBytes, c->stream);
}

// ====================================================================================================================
// device and errors
// ====================================================================================================================
extern "C" {
const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
    case cudaSuccess: return "no error"; case cudaErrorInvalidValue: return "invalid argument"; case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInvalidConfiguration: return "invalid configuration argument"; case cudaErrorInvalidPitchValue: return "invalid pitch argument";
    case cudaErrorInvalidDeviceFunction: return "invalid device function"; case cudaErrorInvalidDevice: return "invalid device ordinal";
    case cudaErrorStreamCaptureUnsupported: return "operation not permitted when stream is capturing"; case cudaErrorStreamCaptureImplicit: return "operation would make the legacy stream depend on a capturing blocking stream";
    case cudaErrorCapturedEvent: return "operation not permitted on an event last recorded in a capturing stream"; case cudaErrorIllegalState: return "the operation cannot be performed in the present state";
    case cudaErrorNotReady: return "device not ready"; default: return "gpuemu error";
    }
}
const char* cudaGetErrorName(cudaError_t e) { return cudaGetErrorString(e); }
cudaError_t cudaGetLastError(void) { auto e = tl_err; tl_err = cudaSuccess; return e; }
cudaError_t cudaPeekAtLastError(void) { return tl_err; }
cudaError_t cudaGetDevice(int* d) { rt(); *d = tl_dev; return cudaSuccess; }
cudaError_t cudaSetDevice(int d) { rt(); if (d < 0 || d >= opt.devices) return fail(cudaErrorInvalidDevice, "device %d of %d (EMU_DEVICES)", d, opt.devices); tl_dev = d; return cudaSuccess; }
void gpuemu_name(void* p, size_t n, const char* name) { rt(); if (opt.order) order_name_mem(p, n, name); }           // names in EMU_ORDER reports
void gpuemu_name_stream(cudaStream_t s, const char* name) { rt(); if (opt.order) order_name_stream(st(s)->vid, name); }
void gpuemu_mark(const char* text) { rt(); if (opt.order) order_mark(text); }
unsigned long long gpuemu_schedule() { auto& r = rt(); std::lock_guard<std::mutex> l(r.mu); u64 h = r.schedule; r.schedule = 0; return h; }   // hash of the operations since the last call: stream, name, blocks
void gpuemu_set_devices(int n) { rt(); if (n > opt.devices) opt.devices = std::min(n, 16); }
cudaError_t cudaGetDeviceCount(int* n) { rt(); *n = opt.devices; return cudaSuccess; }
cudaError_t cudaDeviceSynchronize(void) { rt(); if (capture_unsafe("cudaDeviceSynchronize")) return cudaErrorStreamCaptureUnsupported; wait_all(tl_dev); return cudaSuccess; }
static size_t total_mem() { static size_t t = (size_t)(getenv("EMU_MEM_GB") ? atof(getenv("EMU_MEM_GB")) : 119.7) * (size_t)(1u << 30); return t; }
#undef cudaGetDeviceProperties
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    rt(); if (d < 0 || d >= opt.devices) return cudaErrorInvalidDevice;
    memset(p, 0, sizeof *p); snprintf(p->name, sizeof p->name, "NVIDIA GB10 (gpuemu)");
    p->major = 12; p->minor = 1; p->multiProcessorCount = 20; p->totalGlobalMem = total_mem(); p->sharedMemPerBlock = 49152; p->sharedMemPerBlockOptin = 232448; p->sharedMemPerMultiprocessor = 232448;
    p->regsPerBlock = 65536; p->regsPerMultiprocessor = 65536; p->warpSize = 32; p->maxThreadsPerBlock = 1024; p->maxThreadsDim[0] = p->maxThreadsDim[1] = 1024; p->maxThreadsDim[2] = 64;
    p->maxGridSize[0] = 0x7fffffff; p->maxGridSize[1] = p->maxGridSize[2] = 65535; p->totalConstMem = 65536; p->textureAlignment = 512; p->l2CacheSize = 24 << 20; p->persistingL2CacheMaxSize = 15 << 20;
    p->maxThreadsPerMultiProcessor = 2048; p->streamPrioritiesSupported = 1; p->unifiedAddressing = 1; p->concurrentKernels = 1; p->integrated = 1; p->canMapHostMemory = 1; p->pageableMemoryAccess = 1; p->managedMemory = 1;
    return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int d) {
    cudaDeviceProp p; if (auto e = cudaGetDeviceProperties(&p, d)) return e;
    switch ((int)a) {
    case cudaDevAttrMultiProcessorCount: *v = p.multiProcessorCount; break; case cudaDevAttrMaxSharedMemoryPerBlock: *v = 49152; break;
    case cudaDevAttrMaxSharedMemoryPerBlockOptin: *v = 232448; break; case cudaDevAttrWarpSize: *v = 32; break; case cudaDevAttrMaxThreadsPerBlock: *v = 1024; break;
    case cudaDevAttrComputeCapabilityMajor: *v = 12; break; case cudaDevAttrComputeCapabilityMinor: *v = 1; break; case cudaDevAttrL2CacheSize: *v = p.l2CacheSize; break;
    case cudaDevAttrMaxPersistingL2CacheSize: *v = p.persistingL2CacheMaxSize; break; case cudaDevAttrIntegrated: *v = 1; break; case cudaDevAttrPageableMemoryAccess: *v = 1; break;
    default: die("cudaDeviceGetAttribute(%d) is not emulated", (int)a);
    }
    return cudaSuccess;
}
static size_t g_persist_limit = 0;
cudaError_t cudaDeviceSetLimit(cudaLimit l, size_t v) { rt(); if (l == cudaLimitPersistingL2CacheSize) g_persist_limit = v; return cudaSuccess; }
cudaError_t cudaDeviceGetLimit(size_t* v, cudaLimit l) { rt(); *v = l == cudaLimitPersistingL2CacheSize ? g_persist_limit : 0; return cudaSuccess; }
cudaError_t cudaDeviceGetStreamPriorityRange(int* lo, int* hi) { *lo = 0; *hi = -7; return cudaSuccess; }
cudaError_t cudaCtxResetPersistingL2Cache(void) { return cudaSuccess; }

// ====================================================================================================================
// memory
// ====================================================================================================================
cudaError_t cudaMalloc(void** p, size_t n) {
    rt(); if (capture_unsafe("cudaMalloc")) return cudaErrorStreamCaptureUnsupported;
    if (!n) { *p = nullptr; return cudaSuccess; }
    if (dev_bytes_live() + n > total_mem()) { *p = nullptr; return tl_err = cudaErrorMemoryAllocation; }
    *p = dev_alloc(n, true, "cudaMalloc buffer"); return cudaSuccess;
}
cudaError_t cudaFree(void* p) { rt(); if (!p) return cudaSuccess; if (capture_unsafe("cudaFree")) return cudaErrorStreamCaptureUnsupported; wait_all(tl_dev); dev_free(p); return cudaSuccess; }
cudaError_t cudaHostAlloc(void** p, size_t n, unsigned int) {
    rt(); if (capture_unsafe("cudaHostAlloc")) return cudaErrorStreamCaptureUnsupported; if (!n) { *p = nullptr; return cudaSuccess; }
    *p = dev_alloc(n, true, "cudaHostAlloc buffer"); mark_init(*p, n); return cudaSuccess;
}
cudaError_t cudaMallocHost(void** p, size_t n) { return cudaHostAlloc(p, n, 0); }
cudaError_t cudaMallocManaged(void** p, size_t n, unsigned int) { return cudaHostAlloc(p, n, 0); }
cudaError_t cudaFreeHost(void* p) { return cudaFree(p); }
cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned int) { *d = h; return in_arena(h) ? cudaSuccess : cudaErrorInvalidValue; }
cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { rt(); *t = total_mem(); *f = total_mem() - std::min(total_mem(), dev_bytes_live()); return cudaSuccess; }
cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) { rt(); return copy_any(d, n, s, n, n, 1, k, nullptr, false, "cudaMemcpy"); }
cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st_) { rt(); return copy_any(d, n, s, n, n, 1, k, st_, true, "cudaMemcpyAsync"); }
cudaError_t cudaMemcpy2D(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind k) { rt(); return copy_any(d, dp, s, sp, w, h, k, nullptr, false, "cudaMemcpy2D"); }
cudaError_t cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind k, cudaStream_t st_) { rt(); return copy_any(d, dp, s, sp, w, h, k, st_, true, "cudaMemcpy2DAsync"); }
static cudaError_t memset_any(void* p, int v, size_t n, cudaStream_t s_, bool async) {
    if (!n) return cudaSuccess; CUstream_st* s = st(s_);
    if (!in_arena(p) && !opt.ats) { report(1, "memset: %p is not a device address", p); return tl_err = cudaErrorInvalidValue; }
    if (!check_mem(p, n, "memset")) return tl_err = cudaErrorInvalidValue;
    auto fn = [=] { if (check_mem(p, n, "memset")) { memset(p, v, n); mark_init(p, n); foot_note(p, n, true); } };
    if (auto* nd = capture_node(s)) { nd->type = cudaGraphNodeTypeMemset; nd->fn = fn; return cudaSuccess; }
    if (!async && capture_unsafe("cudaMemset")) return cudaErrorStreamCaptureUnsupported;
    auto op = submit_fn(s, fn, "memset"); if (!async && opt.streams == 0) wait_op(op); return cudaSuccess;   // cudaMemset is asynchronous on device memory
}
cudaError_t cudaMemset(void* p, int v, size_t n) { rt(); return memset_any(p, v, n, nullptr, false); }
cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t s) { rt(); return memset_any(p, v, n, s, true); }

// ====================================================================================================================
// streams and events
// ====================================================================================================================
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned int f, int prio) {
    auto& r = rt(); auto* x = new CUstream_st(); x->dev = tl_dev; x->nonblocking = f & cudaStreamNonBlocking; x->prio = prio;
    std::lock_guard<std::mutex> l(r.mu); x->id = r.next_stream++; r.streams.insert(x); *s = x; return cudaSuccess;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int f) { return cudaStreamCreateWithPriority(s, f, 0); }
cudaError_t cudaStreamCreate(cudaStream_t* s) { return cudaStreamCreateWithPriority(s, 0, 0); }
cudaError_t cudaStreamDestroy(cudaStream_t s) { auto& r = rt(); if (!s) return cudaErrorInvalidResourceHandle; std::lock_guard<std::mutex> l(r.mu); r.streams.erase(s); delete s; return cudaSuccess; }
cudaError_t cudaStreamGetPriority(cudaStream_t s, int* prio) { rt(); *prio = st(s)->prio; return cudaSuccess; }
cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue*) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t s_) {
    auto& r = rt(); CUstream_st* s = st(s_); if (s->cap || capture_unsafe("cudaStreamSynchronize")) return fail(cudaErrorStreamCaptureUnsupported, "cudaStreamSynchronize");
    std::shared_ptr<Op> o; { std::lock_guard<std::mutex> l(r.mu); o = s->last; } wait_op(o); return cudaSuccess;
}
cudaError_t cudaStreamQuery(cudaStream_t s) { return cudaStreamSynchronize(s); }        // legal: the work happened to be done
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int f) { rt(); *e = new CUevent_st(); (*e)->flags = f; return cudaSuccess; }
cudaError_t cudaEventCreate(cudaEvent_t* e) { return cudaEventCreateWithFlags(e, 0); }
cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s_) {
    rt(); CUstream_st* s = st(s_);
    if (s->cap) { e->cap = s->cap->g; e->cap_nodes = s->cap->front[s]; e->from_capture = true; e->op.reset(); return cudaSuccess; }
    e->from_capture = false; e->cap = nullptr; e->cap_nodes.clear(); e->op = submit_fn(s, nullptr, "event record"); return cudaSuccess;
}
cudaError_t cudaEventRecordWithFlags(cudaEvent_t e, cudaStream_t s, unsigned int) { return cudaEventRecord(e, s); }
cudaError_t cudaEventSynchronize(cudaEvent_t e) { if (e->from_capture) return fail(cudaErrorCapturedEvent, "cudaEventSynchronize"); wait_op(e->op); return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t e) { return cudaEventSynchronize(e); }
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {     // host time spent emulating, not GPU time
    if (a->flags & cudaEventDisableTiming || b->flags & cudaEventDisableTiming || !a->op || !b->op) return fail(cudaErrorInvalidResourceHandle, "cudaEventElapsedTime");
    wait_op(a->op); wait_op(b->op); *ms = (float)(((double)b->op->t1 - (double)a->op->t1) / 1e6); return cudaSuccess;
}
cudaError_t cudaStreamWaitEvent(cudaStream_t s_, cudaEvent_t e, unsigned int) {
    rt(); CUstream_st* s = st(s_);
    if (e->from_capture) {
        Capture* c = tl_cap; if (!c || c->g != e->cap) return fail(cudaErrorCapturedEvent, "cudaStreamWaitEvent on an event recorded in another capture");
        if (!s->cap) s->cap = c; auto& f = c->front[s]; f.insert(f.end(), e->cap_nodes.begin(), e->cap_nodes.end()); return cudaSuccess;
    }
    if (s->cap) return e->op ? fail(cudaErrorStreamCaptureIsolation, "cudaStreamWaitEvent of a capturing stream on an event that was recorded outside the capture") : cudaSuccess;
    if (!e->op) { if (opt.order) order_never_recorded("cudaStreamWaitEvent"); return cudaSuccess; }
    auto op = std::make_shared<Op>(); op->what = "event wait"; submit(s, op, {e->op}); return cudaSuccess;
}
cudaError_t cudaLaunchHostFunc(cudaStream_t s_, cudaHostFn_t fn, void* u) {
    rt(); CUstream_st* s = st(s_); if (auto* n = capture_node(s)) { n->type = cudaGraphNodeTypeHost; n->fn = [=] { fn(u); }; return cudaSuccess; }
    submit_fn(s, [=] { fn(u); }, "host function"); return cudaSuccess;
}

// ====================================================================================================================
// functions
// ====================================================================================================================
cudaError_t cudaFuncSetAttribute(const void* f, cudaFuncAttribute a, int v) {
    rt(); auto* k = any_kernel(f); if (!k) return fail(cudaErrorInvalidDeviceFunction, "cudaFuncSetAttribute");
    if (a == cudaFuncAttributeMaxDynamicSharedMemorySize) { if (v < 0 || v > 232448) return fail(cudaErrorInvalidValue, "MaxDynamicSharedMemorySize %d", v); k->max_dyn = v; }
    return cudaSuccess;
}
cudaError_t cudaFuncGetName(const char** n, const void* f) { auto* k = any_kernel(f); if (!k) return fail(cudaErrorInvalidDeviceFunction, "cudaFuncGetName"); *n = k->name.c_str(); return cudaSuccess; }

// ====================================================================================================================
// graphs
// ====================================================================================================================
cudaError_t cudaGraphCreate(cudaGraph_t* g, unsigned int) { rt(); *g = new CUgraph_st(); return cudaSuccess; }
cudaError_t cudaGraphDestroy(cudaGraph_t g) { free_graph(g); return cudaSuccess; }
cudaError_t cudaStreamBeginCapture(cudaStream_t s_, cudaStreamCaptureMode mode) {
    rt(); CUstream_st* s = st(s_); if (!s_) return fail(cudaErrorInvalidValue, "capture on the NULL stream"); if (s->cap || tl_cap) return fail(cudaErrorIllegalState, "cudaStreamBeginCapture: already capturing");
    static std::atomic<u64> ids{0}; s->cap = tl_cap = new Capture{new CUgraph_st(), s, {}, std::this_thread::get_id(), mode, ++ids, {}}; return cudaSuccess;
}
cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
    Capture* c = s ? s->cap : nullptr; if (!c || c->origin != s) return fail(cudaErrorIllegalState, "cudaStreamEndCapture");
    { auto& r = rt(); std::lock_guard<std::mutex> l(r.mu); for (auto* x : r.streams) if (x->cap == c) x->cap = nullptr; }
    *g = c->g; delete c; tl_cap = nullptr; return cudaSuccess;
}
cudaError_t cudaStreamIsCapturing(cudaStream_t s_, cudaStreamCaptureStatus* v) { rt(); *v = st(s_)->cap ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone; return cudaSuccess; }
cudaError_t cudaStreamGetCaptureInfo(cudaStream_t s_, cudaStreamCaptureStatus* v, unsigned long long* id, cudaGraph_t* g, const cudaGraphNode_t** d, const cudaGraphEdgeData** e, size_t* n) {
    cudaStreamIsCapturing(s_, v); Capture* c = st(s_)->cap; if (id) *id = c ? c->id : 0; if (!c) { if (n) *n = 0; return cudaSuccess; }
    auto& f = c->front[st(s_)]; std::sort(f.begin(), f.end()); f.erase(std::unique(f.begin(), f.end()), f.end());
    c->edges.assign(f.size(), cudaGraphEdgeData{}); if (g) *g = c->g; if (d) *d = f.data(); if (e) *e = c->edges.data(); if (n) *n = f.size(); return cudaSuccess;
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long) { rt(); *e = new CUgraphExec_st{clone_graph(g), nullptr, tl_dev}; return cudaSuccess; }
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) { wait_op(e->last); free_graph(e->g); delete e; return cudaSuccess; }
cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t s_) {
    rt(); CUstream_st* s = st(s_);
    if (auto* n = capture_node(s)) { n->type = cudaGraphNodeTypeGraph; n->child = clone_graph(e->g); return cudaSuccess; }
    std::vector<u64> hs; collect_handles(e->g, hs); int dev = e->dev; CUgraph_st* g = e->g;
    auto op = std::make_shared<Op>(); op->what = "graph";
    op->fn = [=] {
        { std::lock_guard<std::mutex> l(g_cond_mu); for (u64 h : hs) { auto* c = g_cond.at(h); if (c->assign) c->v = c->def; } }
        run_graph(g, dev);
    };
    e->last = submit(s, op, {e->last}); return cudaSuccess;
}
cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* d, size_t nd, cudaGraph_t child) {
    auto* x = add_node(g, std::vector<cudaGraphNode_t>(d, d + nd)); x->type = cudaGraphNodeTypeGraph; x->child = clone_graph(child); *n = x; return cudaSuccess;
}
cudaError_t cudaGraphAddNode(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* d, const cudaGraphEdgeData*, size_t nd, cudaGraphNodeParams* p) {
    std::vector<cudaGraphNode_t> dv(d, d + nd);
    if (p->type == cudaGraphNodeTypeKernel) {
        auto* k = any_kernel(p->kernel.func); if (!k) return fail(cudaErrorInvalidDeviceFunction, "cudaGraphAddNode");
        if (auto e = check_launch(k, p->kernel.gridDim, p->kernel.blockDim, p->kernel.sharedMemBytes)) return e;
        auto* x = add_node(g, dv); x->type = p->type; x->k = k; x->gd = p->kernel.gridDim; x->bd = p->kernel.blockDim; x->dyn = p->kernel.sharedMemBytes;
        const auto* ki = k->info; x->params.resize(ki->param_bytes + 16); for (u32 i = 0; i < ki->nparams; i++) memcpy(&x->params[ki->param_off[i]], p->kernel.kernelParams[i], ki->param_size[i]);
        *n = x; return cudaSuccess;
    }
    if (p->type == cudaGraphNodeTypeConditional) {
        auto* x = add_node(g, dv); x->type = p->type; x->handle = p->conditional.handle; x->ctype = p->conditional.type; u32 nb = p->conditional.size;
        { std::lock_guard<std::mutex> l(g_cond_mu); if (!g_cond.count(x->handle)) return fail(cudaErrorInvalidValue, "unknown conditional handle"); }
        x->body_arr = new CUgraph_st*[nb]; for (u32 i = 0; i < nb; i++) { x->bodies.push_back(new CUgraph_st()); x->body_arr[i] = x->bodies.back(); }
        p->conditional.phGraph_out = x->body_arr; *n = x; return cudaSuccess;
    }
    if (p->type == cudaGraphNodeTypeEmpty) { *n = add_node(g, dv); return cudaSuccess; }
    if (p->type == cudaGraphNodeTypeGraph) return cudaGraphAddChildGraphNode(n, g, d, nd, p->graph.graph);
    if (p->type == cudaGraphNodeTypeHost) { auto fn = p->host.fn; void* u = p->host.userData; auto* x = add_node(g, dv); x->type = p->type; x->fn = [=] { fn(u); }; *n = x; return cudaSuccess; }
    die("cudaGraphAddNode: node type %d is not emulated", (int)p->type);
}
cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle* h, cudaGraph_t g, unsigned int def, unsigned int flags) {
    std::lock_guard<std::mutex> l(g_cond_mu); u64 id = g_next_handle++; auto* c = new CondVal(); c->def = def; c->v = def; c->assign = flags & cudaGraphCondAssignDefault; g_cond[id] = c; g->handles.push_back(id); *h = id; return cudaSuccess;
}
cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t* v, size_t* n) { if (v) for (size_t i = 0; i < *n && i < g->nodes.size(); i++) v[i] = g->nodes[i]; *n = g->nodes.size(); return cudaSuccess; }
cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t x, cudaGraphNode_t* v, cudaGraphEdgeData* e, size_t* n) {
    if (v) for (size_t i = 0; i < *n; i++) { v[i] = i < x->deps.size() ? x->deps[i] : nullptr; if (e) e[i] = {}; }
    *n = v ? std::min(*n, x->deps.size()) : x->deps.size(); return cudaSuccess;
}
cudaError_t cudaGraphNodeGetType(cudaGraphNode_t n, cudaGraphNodeType* t) { *t = (cudaGraphNodeType)n->type; return cudaSuccess; }
cudaError_t cudaGraphKernelNodeGetParams(cudaGraphNode_t n, cudaKernelNodeParams* p) {
    if (n->type != cudaGraphNodeTypeKernel) return fail(cudaErrorInvalidValue, "cudaGraphKernelNodeGetParams");
    memset((void*)p, 0, sizeof *p); p->func = (void*)n->k; p->gridDim = n->gd; p->blockDim = n->bd; p->sharedMemBytes = n->dyn;
    n->pptr.clear(); for (u32 i = 0; i < n->k->info->nparams; i++) n->pptr.push_back(&n->params[n->k->info->param_off[i]]); p->kernelParams = n->pptr.data(); return cudaSuccess;
}
cudaError_t cudaGraphKernelNodeSetAttribute(cudaGraphNode_t n, cudaKernelNodeAttrID a, const cudaKernelNodeAttrValue* v) { if (a == cudaKernelNodeAttributePriority) n->prio = v->priority; return cudaSuccess; }
cudaError_t cudaGraphKernelNodeGetAttribute(cudaGraphNode_t n, cudaKernelNodeAttrID a, cudaKernelNodeAttrValue* v) { if (a == cudaKernelNodeAttributePriority) v->priority = n->prio; return cudaSuccess; }

// ====================================================================================================================
// driver virtual memory calls used by the RDMA slab (HOST_NUMA memory that CPU, GPU and NIC share)
// ====================================================================================================================
CUresult cuMemGetAllocationGranularity(size_t* g, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) { rt(); *g = 2 << 20; return CUDA_SUCCESS; }
CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t n, const CUmemAllocationProp*, unsigned long long) { rt(); *h = n; return CUDA_SUCCESS; }
CUresult cuMemRelease(CUmemGenericAllocationHandle) { return CUDA_SUCCESS; }
CUresult cuMemAddressReserve(CUdeviceptr* p, size_t n, size_t, CUdeviceptr, unsigned long long) { rt(); *p = (CUdeviceptr)dev_alloc(n, true, "cuMem slab"); mark_init((void*)*p, n); return CUDA_SUCCESS; }
CUresult cuMemAddressFree(CUdeviceptr p, size_t) { wait_all(tl_dev); dev_free((void*)p); return CUDA_SUCCESS; }
CUresult cuMemMap(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) { return CUDA_SUCCESS; }
CUresult cuMemUnmap(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) { return CUDA_SUCCESS; }
}
