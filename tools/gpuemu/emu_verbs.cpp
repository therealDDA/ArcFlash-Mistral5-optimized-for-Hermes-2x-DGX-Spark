// Fake libibverbs: two RoCE "rails" whose far end is another MR in this process (or, through process_vm_writev, in
// another emulator process on the same machine). src/rdma_mesh.cpp runs on top of it unmodified, proxy thread included.
//
// Semantics that matter to the collectives are kept: RC ordering per queue pair and none between queue pairs, inline
// payloads captured at post time but everything else read when the "NIC" gets to it, send queue slots that are only
// released by polling a signalled completion, and bounds checks against the registered regions.
//   EMU_WIRE_US=<n>   every work request is delivered after a random delay of up to n microseconds (default 0: at once)
//   EMU_HCAS=<n>      number of rails (default 2)
//   EMU_RETRY_MS=<n>  how long the NIC retries before a write to a dead peer or link fails (default 600; RC on ConnectX
//                     with timeout 14 and 7 retries takes 0.5 to 4 s)
//   EMU_RDMA_FAULT=<fault>[,<fault>...]   faults in what this process sends, see below; gpuemu_rdma_fault() adds more later
//
// Failures behave like the hardware: a write to a process that has ended, to a destroyed queue pair or to one in the error
// state is retried and then completes with IBV_WC_RETRY_EXC_ERR, signaled or not. The queue pair then changes to the error
// state, and everything still in it or posted later completes with IBV_WC_WR_FLUSH_ERR.
// Faults name a collective by its sequence number S, which is the value the arrival flag carries, and act on the flag write:
//   drop@S[/R]       the flag (of rail R only) is acknowledged but never arrives; real hardware does not do this
//   delay@S=MS       the flag and all later writes of that queue pair arrive MS milliseconds late
//   err@S[/R]        the flag completes with IBV_WC_REM_ACCESS_ERR
//   cut@S[=MS]       from this flag on the link is down, for MS milliseconds or for good
//   r<N>:<fault>     only what device N sends, for ranks that are threads of one process
#include "emu_internal.h"

#include <infiniband/verbs.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>

#undef ibv_query_port
#undef ibv_reg_mr
#undef ibv_get_device_list

using namespace emu;

namespace {
struct Cqe { u64 wr_id; ibv_wc_status st; struct FakeQp* qp; u64 idx, due; };
struct FakeDev { ibv_device d; int idx; };
struct FakeCq { ibv_cq cq; int depth; std::mutex mu; std::deque<Cqe> q; };
struct Wr { u64 wr_id, raddr, idx; u32 rkey; bool signaled; std::vector<ibv_sge> sg; std::vector<u8> inl; bool is_inline; u64 due; };
struct FakeQp {
    ibv_qp qp; u32 depth, max_inline, dest = 0; int dev = 0, rail = 0; std::mutex mu; std::condition_variable cv; std::deque<Wr> q; u64 posted = 0, freed = 0; bool stop = false; std::thread th; u64 rng;
    std::atomic<bool> broken{false}; u64 broken_until = 0;                    // broken: a write failed, the rest is flushed
};
struct FakeMr { ibv_mr mr; u64 base; size_t len; };
struct Fault { char kind; u64 seq; int rail, dev; u64 ms; bool used; };
std::mutex& g_mu = *new std::mutex(); std::map<u32, FakeMr*>& g_mrs = *new std::map<u32, FakeMr*>(); std::map<u32, FakeQp*>& g_qps = *new std::map<u32, FakeQp*>(); u32 g_next = 1;
std::vector<Fault>& g_faults = *new std::vector<Fault>(); std::atomic<bool> g_has_faults{false}; std::atomic<u64> g_cut_until[4];
int env_int(const char* n, int d) { const char* e = getenv(n); return e ? atoi(e) : d; }
int wire_us() { static int v = env_int("EMU_WIRE_US", 0); return v; }
u64 retry_ns() { static u64 v = (u64)env_int("EMU_RETRY_MS", 600) * 1000000ull; return v; }

// Which queue pairs exist, for every emulator process on this machine: a sender must see that the far end is gone.
struct QpTab { std::atomic<u32> next; std::atomic<int> ready[1 << 16]; };      // ready: pid of the owner while it can receive
QpTab* qp_tab() {
    static QpTab* t = [] {
        int fd = shm_open("/gpuemu-verbs", O_CREAT | O_RDWR, 0600); if (fd < 0 || ftruncate(fd, sizeof(QpTab))) die("shm_open: %s", strerror(errno));
        void* p = mmap(nullptr, sizeof(QpTab), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); close(fd); if (p == MAP_FAILED) die("mmap: %s", strerror(errno)); return (QpTab*)p;
    }();
    return t;
}
bool alive(int pid) {                                                          // a zombie has no memory any more and does not count
    char p[64], b[256]; snprintf(p, sizeof p, "/proc/%d/stat", pid); FILE* f = fopen(p, "r"); if (!f) return false;
    size_t n = fread(b, 1, sizeof b - 1, f); fclose(f); b[n] = 0; const char* q = strrchr(b, ')'); return q && q[1] && q[2] != 'Z' && q[2] != 'X';
}
bool dest_ready(const FakeQp* q) { int pid = qp_tab()->ready[q->dest & 0xffff]; return pid && (pid == getpid() || alive(pid)); }

void add_faults(const char* s) {
    std::lock_guard<std::mutex> l(g_mu);
    for (const char* p = s; p && *p;) {
        Fault f{0, 0, -1, -1, 0, false}; char k[16] = {}; int n = 0;
        if (*p == 'r' && isdigit((unsigned char)p[1])) { f.dev = atoi(p + 1); p = strchr(p, ':'); if (!p) die("EMU_RDMA_FAULT: %s", s); p++; }
        unsigned long long seq = 0; if (sscanf(p, "%15[a-z]@%llu%n", k, &seq, &n) != 2) die("EMU_RDMA_FAULT: cannot read '%s'", p);
        f.seq = seq; p += n; if (*p == '/') { f.rail = atoi(p + 1); p++; while (isdigit((unsigned char)*p)) p++; } if (*p == '=') { f.ms = atoll(p + 1); p++; while (isdigit((unsigned char)*p)) p++; }
        f.kind = !strcmp(k, "drop") ? 'x' : !strcmp(k, "delay") ? 'd' : !strcmp(k, "err") ? 'e' : !strcmp(k, "cut") ? 'c' : 0; if (!f.kind || (*p && *p != ',')) die("EMU_RDMA_FAULT: cannot read '%s'", s);
        g_faults.push_back(f); if (*p) p++;
    }
    g_has_faults = true;
}
// The fault that hits this write, if any. Only 8 byte inline writes are flags.
char fault_for(FakeQp* q, const Wr& w, u64* ms) {
    if (!g_has_faults.load(std::memory_order_acquire) || !w.is_inline || w.inl.size() != 8) return 0;
    u64 v; memcpy(&v, w.inl.data(), 8); if (v >> 62) return 0;                 // a probe word of the engine, not a flag
    std::lock_guard<std::mutex> l(g_mu);
    for (auto& f : g_faults) if (!f.used && v >= f.seq && (f.rail < 0 || f.rail == q->rail) && (f.dev < 0 || f.dev == q->dev) && (v == f.seq || f.kind == 'c')) { if (f.kind == 'c' || f.rail >= 0) f.used = true; *ms = f.ms; return f.kind; }
    return 0;
}

ibv_wc_status deliver(const FakeQp* q, const Wr& w) {
    size_t off = 0; pid_t pid = (pid_t)(w.rkey >> 8);
    auto put = [&](const void* src, size_t n) -> ibv_wc_status {
        u64 dst = w.raddr + off; off += n;
        if (pid == getpid()) {
            { std::lock_guard<std::mutex> l(g_mu); auto it = g_mrs.find(w.rkey); if (it == g_mrs.end() || dst < it->second->base || dst + n > it->second->base + it->second->len) { report(1, "RDMA write of %zu bytes to 0x%llx is outside the remote memory region", n, (unsigned long long)dst); return IBV_WC_REM_ACCESS_ERR; } }
            race_nic_store((const void*)dst, n, q->qp.qp_num);
            if (n == 8 && !(dst & 7)) { u64 v; memcpy(&v, src, 8); __atomic_store_n((u64*)dst, v, __ATOMIC_RELEASE); }
            else { memcpy((void*)dst, src, n); __atomic_thread_fence(__ATOMIC_RELEASE); }
            return IBV_WC_SUCCESS;
        }
        iovec l{(void*)src, n}, r{(void*)dst, n}; __atomic_thread_fence(__ATOMIC_SEQ_CST);   // keep the order of payload and flag for the reader
        if (process_vm_writev(pid, &l, 1, &r, 1, 0) != (ssize_t)n) { if (errno != ESRCH) { report(1, "process_vm_writev to rank process %d: %s", (int)pid, strerror(errno)); return IBV_WC_REM_ACCESS_ERR; } return IBV_WC_RETRY_EXC_ERR; }
        return IBV_WC_SUCCESS;
    };
    ibv_wc_status s = IBV_WC_SUCCESS;
    if (w.is_inline) s = put(w.inl.data(), w.inl.size());
    else for (auto& g : w.sg) {
        std::unique_lock<std::mutex> l(g_mu); bool ok = false; for (auto& m : g_mrs) if (m.second->mr.lkey == g.lkey && g.addr >= m.second->base && g.addr + g.length <= m.second->base + m.second->len) ok = true; l.unlock();
        if (!ok) { report(1, "RDMA read of the local payload at 0x%llx+%u is outside the registered memory region", (unsigned long long)g.addr, g.length); return IBV_WC_LOC_PROT_ERR; }
        if ((s = put((const void*)g.addr, g.length)) != IBV_WC_SUCCESS) break;
    }
    return s;
}
void complete(FakeQp* q, const Wr& w, ibv_wc_status s, u64 due) {
    auto* c = (FakeCq*)q->qp.send_cq; std::lock_guard<std::mutex> l(c->mu); c->q.push_back({w.wr_id, s, q, w.idx, due});
    if ((int)c->q.size() > c->depth) report(1, "RDMA completion queue overrun (%d entries)", c->depth);
}
void finish_wr(FakeQp* q, const Wr& w) {
    if (q->broken) { complete(q, w, IBV_WC_WR_FLUSH_ERR, q->broken_until); return; }
    u64 ms = 0; char f = fault_for(q, w, &ms); ibv_wc_status s = IBV_WC_SUCCESS; u64 t = now_ns(); bool blocked = false;
    if (f == 'd') std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    if (f == 'c') g_cut_until[q->dev & 3] = ms ? t + ms * 1000000ull : ~0ull;
    // Link down or far end gone: hold everything back for as long as the NIC would retry. A short cut only costs time.
    while (g_cut_until[q->dev & 3].load() > now_ns() || !dest_ready(q)) { if (q->broken || q->stop || now_ns() - t > retry_ns()) { blocked = true; break; } std::this_thread::sleep_for(std::chrono::microseconds(200)); }
    if (blocked) s = IBV_WC_RETRY_EXC_ERR; else if (f == 'e') s = IBV_WC_REM_ACCESS_ERR; else if (f != 'x') s = deliver(q, w);
    activity++;
    if (s != IBV_WC_SUCCESS) { q->broken_until = now_ns(); q->broken = true; qp_tab()->ready[q->qp.qp_num & 0xffff] = 0; }
    else if (!w.signaled) return;
    complete(q, w, s, 0);
}
void wire(FakeQp* q) {
    std::unique_lock<std::mutex> l(q->mu);
    for (;;) {
        q->cv.wait(l, [&] { return q->stop || !q->q.empty(); }); if (q->q.empty()) return;
        Wr w = std::move(q->q.front()); q->q.pop_front(); l.unlock();
        u64 n = now_ns(); if (w.due > n) std::this_thread::sleep_for(std::chrono::nanoseconds(w.due - n));
        finish_wr(q, w); l.lock();
    }
}
int post_send(ibv_qp* qp, ibv_send_wr* wr, ibv_send_wr** bad) {
    auto* q = (FakeQp*)qp;
    for (; wr; wr = wr->next) {
        *bad = wr; if (qp->state != IBV_QPS_RTS && qp->state != IBV_QPS_ERR) return EINVAL;
        if (wr->opcode != IBV_WR_RDMA_WRITE) die("RDMA opcode %d is not emulated", (int)wr->opcode);
        Wr w; w.wr_id = wr->wr_id; w.raddr = wr->wr.rdma.remote_addr; w.rkey = wr->wr.rdma.rkey; w.signaled = wr->send_flags & IBV_SEND_SIGNALED; w.is_inline = wr->send_flags & IBV_SEND_INLINE;
        size_t tot = 0; for (int i = 0; i < wr->num_sge; i++) { tot += wr->sg_list[i].length; if (w.is_inline) w.inl.insert(w.inl.end(), (u8*)wr->sg_list[i].addr, (u8*)wr->sg_list[i].addr + wr->sg_list[i].length); else w.sg.push_back(wr->sg_list[i]); }
        if (w.is_inline && tot > q->max_inline) return EINVAL;
        std::unique_lock<std::mutex> l(q->mu); if (q->posted - q->freed >= q->depth) return ENOMEM; w.idx = q->posted++;
        // Without delays, faults or trouble the write happens right here, which is by far the fastest way to emulate it. The
        // thread takes over as soon as something could block, because a real post never waits for the wire.
        if (!q->th.joinable() && !wire_us() && !q->broken && !g_has_faults && dest_ready(q)) { l.unlock(); finish_wr(q, w); continue; }
        if (!q->th.joinable()) q->th = std::thread(wire, q);
        w.due = wire_us() ? now_ns() + rnd(q->rng) % ((u64)wire_us() * 1000 + 1) : 0; q->q.push_back(std::move(w)); q->cv.notify_one();
    }
    *bad = nullptr; return 0;
}
int poll_cq(ibv_cq* cq, int n, ibv_wc* wc) {
    auto* c = (FakeCq*)cq; std::lock_guard<std::mutex> l(c->mu); int k = 0;
    while (k < n && !c->q.empty() && c->q.front().due <= now_ns()) {
        Cqe e = c->q.front(); c->q.pop_front(); memset(&wc[k], 0, sizeof *wc); wc[k].wr_id = e.wr_id; wc[k].status = e.st; wc[k].opcode = IBV_WC_RDMA_WRITE; wc[k].qp_num = e.qp->qp.qp_num; k++;
        std::lock_guard<std::mutex> l2(e.qp->mu); e.qp->freed = std::max(e.qp->freed, e.idx + 1);
    }
    return k;
}
}  // namespace

extern "C" {
void gpuemu_rdma_fault(const char* spec) { core_init(); add_faults(spec); }
ibv_device** ibv_get_device_list(int* n) {
    core_init(); static bool once = [] { add_faults(getenv("EMU_RDMA_FAULT")); g_has_faults = !g_faults.empty(); return true; }(); (void)once; static FakeDev devs[4]; int k = getenv("EMU_HCAS") ? std::min(4, atoi(getenv("EMU_HCAS"))) : 2; auto** l = new ibv_device*[k + 1];
    for (int i = 0; i < k; i++) { devs[i].idx = i; snprintf(devs[i].d.name, sizeof devs[i].d.name, "emu_rocep%d", i); l[i] = &devs[i].d; }
    l[k] = nullptr; if (n) *n = k; return l;
}
void ibv_free_device_list(ibv_device** l) { delete[] l; }
const char* ibv_get_device_name(ibv_device* d) { return d->name; }
ibv_context* ibv_open_device(ibv_device* d) { auto* c = new ibv_context(); c->device = d; c->ops.post_send = post_send; c->ops.poll_cq = poll_cq; c->num_comp_vectors = 1; return c; }
int ibv_close_device(ibv_context* c) { delete c; return 0; }
int ibv_query_port(ibv_context*, uint8_t, _compat_ibv_port_attr* a_) { auto* a = (ibv_port_attr*)a_; a->state = IBV_PORT_ACTIVE; a->max_mtu = a->active_mtu = IBV_MTU_4096; a->gid_tbl_len = 4; return 0; }
int _ibv_query_gid_ex(ibv_context* c, uint32_t port, uint32_t idx, ibv_gid_entry* e, uint32_t, size_t) {
    memset(e, 0, sizeof *e); e->gid_index = idx; e->port_num = port; e->gid_type = idx == 3 ? IBV_GID_TYPE_ROCE_V2 : IBV_GID_TYPE_ROCE_V1;
    e->gid.raw[10] = e->gid.raw[11] = 0xff; e->gid.raw[12] = 10; e->gid.raw[13] = (uint8_t)((FakeDev*)c->device)->idx; e->gid.raw[15] = 1; return 0;
}
ibv_pd* ibv_alloc_pd(ibv_context* c) { auto* p = new ibv_pd(); p->context = c; return p; }
int ibv_dealloc_pd(ibv_pd* p) { delete p; return 0; }
ibv_mr* ibv_reg_mr(ibv_pd* pd, void* a, size_t n, int) {
    auto* m = new FakeMr(); std::lock_guard<std::mutex> l(g_mu); u32 k = ((u32)getpid() << 8) | (g_next++ & 255); if (g_mrs.count(k)) die("too many RDMA memory regions");
    m->mr.context = pd->context; m->mr.pd = pd; m->mr.addr = a; m->mr.length = n; m->mr.lkey = m->mr.rkey = k; m->base = (u64)a; m->len = n; g_mrs[k] = m; return &m->mr;
}
ibv_mr* ibv_reg_mr_iova2(ibv_pd* pd, void* a, size_t n, uint64_t, unsigned int f) { return ibv_reg_mr(pd, a, n, (int)f); }
int ibv_dereg_mr(ibv_mr* m) { std::lock_guard<std::mutex> l(g_mu); g_mrs.erase(m->rkey); delete (FakeMr*)m; return 0; }
ibv_cq* ibv_create_cq(ibv_context* c, int n, void*, ibv_comp_channel*, int) { auto* q = new FakeCq(); q->cq.context = c; q->cq.cqe = q->depth = n; return &q->cq; }
int ibv_destroy_cq(ibv_cq* c) { delete (FakeCq*)c; return 0; }
ibv_qp* ibv_create_qp(ibv_pd* pd, ibv_qp_init_attr* a) {
    auto* q = new FakeQp(); q->qp.context = pd->context; q->qp.pd = pd; q->qp.send_cq = a->send_cq; q->qp.recv_cq = a->recv_cq; q->qp.qp_type = a->qp_type; q->qp.state = IBV_QPS_RESET;
    cudaGetDevice(&q->dev); q->rail = ((FakeDev*)pd->context->device)->idx;
    q->depth = a->cap.max_send_wr; q->max_inline = a->cap.max_inline_data; std::lock_guard<std::mutex> l(g_mu); q->qp.qp_num = 1 + qp_tab()->next++ % 0xffff; qp_tab()->ready[q->qp.qp_num] = 0; q->rng = q->qp.qp_num * 7919ull + opt.seed * 104729ull; g_qps[q->qp.qp_num] = q;
    return &q->qp;
}
int ibv_modify_qp(ibv_qp* qp, ibv_qp_attr* a, int mask) {
    auto* q = (FakeQp*)qp;
    if (mask & IBV_QP_DEST_QPN) q->dest = a->dest_qp_num;
    if (mask & IBV_QP_STATE) {
        static const ibv_qp_state from[] = {IBV_QPS_RESET, IBV_QPS_RESET, IBV_QPS_INIT, IBV_QPS_RTR};
        if (a->qp_state == IBV_QPS_ERR) { qp_tab()->ready[qp->qp_num] = 0; if (!q->broken) q->broken_until = now_ns(); q->broken = true; }
        else if (a->qp_state > IBV_QPS_RTS || qp->state != from[a->qp_state]) { errno = EINVAL; return EINVAL; }
        else if (a->qp_state == IBV_QPS_RTR) qp_tab()->ready[qp->qp_num] = getpid();
        qp->state = a->qp_state;
    }
    return 0;
}
int ibv_destroy_qp(ibv_qp* qp) {
    auto* q = (FakeQp*)qp; qp_tab()->ready[qp->qp_num] = 0; { std::lock_guard<std::mutex> l(q->mu); q->stop = true; q->cv.notify_all(); } if (q->th.joinable()) q->th.join();
    auto* c = (FakeCq*)qp->send_cq; { std::lock_guard<std::mutex> l(c->mu); for (auto it = c->q.begin(); it != c->q.end();) it = it->qp == q ? c->q.erase(it) : it + 1; }
    std::lock_guard<std::mutex> l(g_mu); g_qps.erase(qp->qp_num); delete q; return 0;
}
const char* ibv_wc_status_str(ibv_wc_status s) {
    switch (s) { case IBV_WC_SUCCESS: return "success"; case IBV_WC_REM_ACCESS_ERR: return "remote access error"; case IBV_WC_RETRY_EXC_ERR: return "transport retry counter exceeded"; case IBV_WC_WR_FLUSH_ERR: return "Work Request Flushed Error"; default: return "local protection error"; }
}
}
