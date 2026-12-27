// Fake libibverbs: two RoCE "rails" whose far end is another MR in this process (or, through process_vm_writev, in
// another emulator process on the same machine). src/rdma_mesh.cpp runs on top of it unmodified, proxy thread included.
//
// Semantics that matter to the collectives are kept: RC ordering per queue pair and none between queue pairs, inline
// payloads captured at post time but everything else read when the "NIC" gets to it, send queue slots that are only
// released by polling a signalled completion, and bounds checks against the registered regions.
//   EMU_WIRE_US=<n>  every work request is delivered after a random delay of up to n microseconds (default 0: at once)
//   EMU_HCAS=<n>     number of rails (default 2)
#include "emu_internal.h"

#include <infiniband/verbs.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>

#undef ibv_query_port
#undef ibv_reg_mr
#undef ibv_get_device_list

using namespace emu;

namespace {
struct Cqe { u64 wr_id; ibv_wc_status st; struct FakeQp* qp; u64 idx; };
struct FakeDev { ibv_device d; int idx; };
struct FakeCq { ibv_cq cq; int depth; std::mutex mu; std::deque<Cqe> q; };
struct Wr { u64 wr_id, raddr, idx; u32 rkey; bool signaled; std::vector<ibv_sge> sg; std::vector<u8> inl; bool is_inline; u64 due; };
struct FakeQp { ibv_qp qp; u32 depth, max_inline, dest = 0; std::mutex mu; std::condition_variable cv; std::deque<Wr> q; u64 posted = 0, freed = 0; bool stop = false; std::thread th; u64 rng; };
struct FakeMr { ibv_mr mr; u64 base; size_t len; };
std::mutex& g_mu = *new std::mutex(); std::map<u32, FakeMr*>& g_mrs = *new std::map<u32, FakeMr*>(); std::map<u32, FakeQp*>& g_qps = *new std::map<u32, FakeQp*>(); u32 g_next = 1;
int wire_us() { static int v = getenv("EMU_WIRE_US") ? atoi(getenv("EMU_WIRE_US")) : 0; return v; }

ibv_wc_status deliver(const Wr& w) {
    size_t off = 0; pid_t pid = (pid_t)(w.rkey >> 8);
    auto put = [&](const void* src, size_t n) -> ibv_wc_status {
        u64 dst = w.raddr + off; off += n;
        if (pid == getpid()) {
            { std::lock_guard<std::mutex> l(g_mu); auto it = g_mrs.find(w.rkey); if (it == g_mrs.end() || dst < it->second->base || dst + n > it->second->base + it->second->len) { report(1, "RDMA write of %zu bytes to 0x%llx is outside the remote memory region", n, (unsigned long long)dst); return IBV_WC_REM_ACCESS_ERR; } }
            if (n == 8 && !(dst & 7)) { u64 v; memcpy(&v, src, 8); __atomic_store_n((u64*)dst, v, __ATOMIC_RELEASE); }
            else { memcpy((void*)dst, src, n); __atomic_thread_fence(__ATOMIC_RELEASE); }
            return IBV_WC_SUCCESS;
        }
        iovec l{(void*)src, n}, r{(void*)dst, n}; __atomic_thread_fence(__ATOMIC_SEQ_CST);   // keep the order of payload and flag for the reader
        if (process_vm_writev(pid, &l, 1, &r, 1, 0) != (ssize_t)n) { std::fprintf(stderr, "[gpuemu] process_vm_writev to rank process %d: %s\n", (int)pid, strerror(errno)); return IBV_WC_REM_ACCESS_ERR; }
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
void finish_wr(FakeQp* q, const Wr& w) {
    ibv_wc_status s = deliver(w); activity++;
    if (!w.signaled && s == IBV_WC_SUCCESS) return;
    auto* c = (FakeCq*)q->qp.send_cq; std::lock_guard<std::mutex> l(c->mu); c->q.push_back({w.wr_id, s, q, w.idx});
    if ((int)c->q.size() > c->depth) report(1, "RDMA completion queue overrun (%d entries)", c->depth);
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
        *bad = wr; if (qp->state != IBV_QPS_RTS) return EINVAL;
        if (wr->opcode != IBV_WR_RDMA_WRITE) die("RDMA opcode %d is not emulated", (int)wr->opcode);
        Wr w; w.wr_id = wr->wr_id; w.raddr = wr->wr.rdma.remote_addr; w.rkey = wr->wr.rdma.rkey; w.signaled = wr->send_flags & IBV_SEND_SIGNALED; w.is_inline = wr->send_flags & IBV_SEND_INLINE;
        size_t tot = 0; for (int i = 0; i < wr->num_sge; i++) { tot += wr->sg_list[i].length; if (w.is_inline) w.inl.insert(w.inl.end(), (u8*)wr->sg_list[i].addr, (u8*)wr->sg_list[i].addr + wr->sg_list[i].length); else w.sg.push_back(wr->sg_list[i]); }
        if (w.is_inline && tot > q->max_inline) return EINVAL;
        { std::lock_guard<std::mutex> l(q->mu); if (q->posted - q->freed >= q->depth) return ENOMEM; w.idx = q->posted++; }
        if (!wire_us()) { finish_wr(q, w); continue; }
        std::lock_guard<std::mutex> l(q->mu); w.due = now_ns() + rnd(q->rng) % ((u64)wire_us() * 1000 + 1); q->q.push_back(std::move(w)); q->cv.notify_one();
    }
    *bad = nullptr; return 0;
}
int poll_cq(ibv_cq* cq, int n, ibv_wc* wc) {
    auto* c = (FakeCq*)cq; std::lock_guard<std::mutex> l(c->mu); int k = 0;
    while (k < n && !c->q.empty()) {
        Cqe e = c->q.front(); c->q.pop_front(); memset(&wc[k], 0, sizeof *wc); wc[k].wr_id = e.wr_id; wc[k].status = e.st; wc[k].opcode = IBV_WC_RDMA_WRITE; wc[k].qp_num = e.qp->qp.qp_num; k++;
        std::lock_guard<std::mutex> l2(e.qp->mu); e.qp->freed = std::max(e.qp->freed, e.idx + 1);
    }
    return k;
}
}  // namespace

extern "C" {
ibv_device** ibv_get_device_list(int* n) {
    core_init(); static FakeDev devs[4]; int k = getenv("EMU_HCAS") ? std::min(4, atoi(getenv("EMU_HCAS"))) : 2; auto** l = new ibv_device*[k + 1];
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
    q->depth = a->cap.max_send_wr; q->max_inline = a->cap.max_inline_data; std::lock_guard<std::mutex> l(g_mu); q->qp.qp_num = 0x100 + g_next++; q->rng = q->qp.qp_num * 7919ull + opt.seed * 104729ull; g_qps[q->qp.qp_num] = q;
    if (wire_us()) q->th = std::thread(wire, q);
    return &q->qp;
}
int ibv_modify_qp(ibv_qp* qp, ibv_qp_attr* a, int mask) {
    if (mask & IBV_QP_STATE) { static const ibv_qp_state from[] = {IBV_QPS_RESET, IBV_QPS_RESET, IBV_QPS_INIT, IBV_QPS_RTR}; if (a->qp_state > IBV_QPS_RTS || qp->state != from[a->qp_state]) { errno = EINVAL; return EINVAL; } qp->state = a->qp_state; }
    if (mask & IBV_QP_DEST_QPN) ((FakeQp*)qp)->dest = a->dest_qp_num; return 0;
}
int ibv_destroy_qp(ibv_qp* qp) {
    auto* q = (FakeQp*)qp; { std::lock_guard<std::mutex> l(q->mu); q->stop = true; q->cv.notify_all(); } if (q->th.joinable()) q->th.join();
    auto* c = (FakeCq*)qp->send_cq; { std::lock_guard<std::mutex> l(c->mu); for (auto it = c->q.begin(); it != c->q.end();) it = it->qp == q ? c->q.erase(it) : it + 1; }
    std::lock_guard<std::mutex> l(g_mu); g_qps.erase(qp->qp_num); delete q; return 0;
}
const char* ibv_wc_status_str(ibv_wc_status s) { return s == IBV_WC_SUCCESS ? "success" : s == IBV_WC_REM_ACCESS_ERR ? "remote access error" : "local protection error"; }
}
