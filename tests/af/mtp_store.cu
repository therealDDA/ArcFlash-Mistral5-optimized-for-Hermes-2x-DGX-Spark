// Split MTP cache-only writes. Real engine entry points, small BF16 weights,
// two emulated ranks, one ordinary paged cache and one split cache per rank.
// EMU_ORDER=1 EMU_RACE=2 tools/gpuemu/run.sh -t tests/af/mtp_store.cu
// Set AF_KV_MTP_WRITES=0 explicitly to reproduce the discarded-row races.
// "graph" drives the capture helper directly. "flash" passes its admission check
// with synthetic MXFP8 projections and compares the graph with eager repair.
#include "kvs_ranks.cuh"
#include "af_catchup.cuh"

namespace {
constexpr int dim = 256;

void setup(Rank& k) {
    auto& w = k.e->weights_;
    auto& m = w.mtp;
    std::mt19937 g(193);
    w.tok_embeddings = norm_vec(w.cfg.vocab_size * dim, 0, .1f, g);
    m.norm_e = norm_vec(dim, 1, .1f, g);
    m.norm_h = norm_vec(dim, 1, .1f, g);
    m.mtp_linear = bf16_weight(dim, 2 * dim, .05f, g);
    m.attn_norm = norm_vec(dim, 1, .1f, g);
    m.smqa.idx_wk_wproj = bf16_weight(w.cfg.dsa_kw_dim(), dim, .06f, g);
    m.smqa.idx_k_norm_w = norm_vec(128, 1, .1f, g);
    m.smqa.idx_k_norm_b = norm_vec(128, 0, .1f, g);
    m.smqa.wqkv = bf16_weight(w.cfg.local_attn_q_dim(2) + 512, dim, .06f, g);
    w.device_allocs.insert(w.device_allocs.end(), {
        w.tok_embeddings, m.norm_e, m.norm_h, m.mtp_linear.data, m.attn_norm,
        m.smqa.idx_wk_wproj.data, m.smqa.idx_k_norm_w, m.smqa.idx_k_norm_b, m.smqa.wqkv.data});
    // The fixture runs the worker calls itself on the other side of the mesh.
    k.e->tp_.worker_fds_.clear();
    auto& free = k.e->kv_pool_.free_list;
    std::mt19937 pages(k.e->kvs_.on ? 9 : 17);
    std::shuffle(free.begin(), free.end(), pages);
}

// Match the Flash projection types and TP2 sharding at small width. The
// synthetic engine skips init(), so set the normal mesh and graph switches.
void flash_setup(Rank& k) {
    auto& e = *k.e;
    auto& w = e.weights_;
    for (LinearWeight* m : {&w.mtp.mtp_linear, &w.mtp.smqa.wqkv}) {
        const size_t elements = size_t(m->N) * m->K;
        auto* q = dev<uint8_t>(elements);
        auto* sc = dev<uint8_t>(elements / 32);
        w.device_allocs.insert(w.device_allocs.end(), {q, sc});
        launch_quantize_bf16_to_mxfp8(static_cast<const __nv_bfloat16*>(m->data), nullptr, q, sc, m->N, m->K, k.s());
        m->mode = WeightQuantMode::MXFP8;
        m->data = q;
        m->scale = sc;
        check(k.rank, "certified MXFP8 projection", !launch_certify_mxfp8_rebase(*m, k.s()));
    }
    e.enable_sharded_mtp_linear_ = true;
    e.tp4_mtp_graph_enabled_ = true;
    check(k.rank, "Flash TP2 graph admitted", !e.af_catchup_enabled());
}

size_t discard(Rank& k, int layer, bool fill) {
    const auto& d = k.e->kvs_.dev;
    auto page = [&](uint8_t* base, size_t n) -> size_t {
        auto* p = base + d.capacity * n;
        if (fill) { CK(cudaMemsetAsync(p, 0xff, n, k.s())); return 0; }
        std::vector<uint8_t> h(n);
        CK(cudaMemcpyAsync(h.data(), p, n, cudaMemcpyDeviceToHost, k.s()));
        CK(cudaStreamSynchronize(k.s()));
        return std::count_if(h.begin(), h.end(), [](uint8_t v) { return v != 0xff; });
    };
    return page(d.kv_layer(layer), KV_PAGE_BYTES) + page(d.idx_layer(layer), INDEXER_PAGE_BYTES);
}

unsigned long long sequence(Rank& k) {
    unsigned long long seq;
    CK(cudaMemcpy(&seq, k.e->tp_.rdma_dev().seq, sizeof(seq), cudaMemcpyDeviceToHost));
    return seq;
}

// In each trial there is one full message per balanced slice at the default
// transport capacity. Compare every posted byte, including the odd final row.
std::vector<uint8_t> wire(Rank& k, int rows) {
    const auto& ch = k.e->tp_.rdma_dev();
    const auto seq = sequence(k);
    const int tail = (rows + 1) / 2;
    const int count = (tail + 2047) / 2048;
    std::vector<uint8_t> data(size_t(tail) * 672);
    int first = 0;
    for (int i = 0; i < count; ++i) {
        const int n = (tail - first + count - i - 1) / (count - i);
        const size_t bytes = size_t(n) * 672;
        const auto posted = seq - (count - 1 - i);
        const int slot = posted % RDMA_SLOTS;
        if (bytes > ch.cap || ch.post[slot]->seq != posted || ch.post[slot]->nbytes != bytes) {
            check(k.rank, "contiguous allgather sequence and size", 1);
            return {};
        }
        CK(cudaMemcpy(data.data() + size_t(first) * 672, ch.src[slot][k.rank], bytes, cudaMemcpyDeviceToHost));
        first += n;
    }
    if (k.rank == 1 && (rows & 1))
        check(k.rank, "zero padded tail", std::count_if(data.end()-672, data.end(), [](uint8_t x) { return x != 0; }));
    return data;
}

void run(int r, RdmaMesh& mesh, const Wires& wires, const std::string& mode) {
    SetUp su;
    const bool flash = mode == "flash";
    const bool graph = flash || mode == "graph";
    su.cfg = small_flash(dim, "M**");
    if (flash) su.cfg.profile = ModelProfile::FLASH_422B;
    su.rt.max_seq_len = 8192; su.rt.max_batch_tokens = mode == "slices" ? 4112 : 2048;
    su.rt.max_slots = 4; su.pages = 80; su.scratchpads = true;
    Rank ref, split;
    if (flash) setenv("AF_CATCHUP_GRAPH", "1", 1);
    knobs({{"AF_KV_SPLIT", "0"}});
    bool ok = ref.start(r, mesh, wires.fd[0], su);
    knobs({{"AF_KV_SPLIT_SCRATCH", "own"}, {"AF_KV_SPLIT_DECODE", flash ? "1" : "0"}});
    ok &= split.start(r, mesh, wires.fd[1], su);
    if (!ok || ref.e->kvs_.on || !split.e->kvs_.on) { check(r, "MTP split setup", 1); std::exit(1); }
    for (auto* k : {&ref, &split}) {
        setup(*k);
        if (flash) flash_setup(*k);
    }
    const int layer = su.cfg.n_smqa_layers();
    const bool owned = af(AF_KV_MTP_WRITES);
    auto trial = [&](std::string name, std::vector<SpecLane> seq, bool local = false) {
        int n = 0;
        for (auto& ln : seq) { ln.row0 = n; n += ln.rows; }
        std::vector<int> tokens(n);
        std::vector<uint8_t> packed;
        for (int i = 0; i < n; ++i) tokens[i] = (17 * i + 1) % su.cfg.vocab_size;
        for (Rank* k : {&ref, &split}) {
            auto& e = *k->e;
            auto& s = e.scratch_;
            const auto before = sequence(*k);
            for (const auto& ln : seq) take_pages(*k, ln.slot_id, ln.start_pos + ln.rows);
            // Different untouched values catch a missing store on both sides.
            auto view = k->pool_view(layer, 0);
            const int pad = k == &ref ? 0xa5 : 0x5a;
            const size_t pages = e.kv_pool_.layer_pages();
            CK(cudaMemsetAsync(const_cast<uint8_t*>(view.kv), pad, pages * KV_PAGE_BYTES, k->s()));
            CK(cudaMemsetAsync(const_cast<uint8_t*>(view.idx), pad, pages * INDEXER_PAGE_BYTES, k->s()));
            if (k == &split) discard(*k, layer, true);
            CK(cudaMemcpyAsync(s.d_tokens, tokens.data(), n * sizeof(int), cudaMemcpyHostToDevice, k->s()));
            gen_rows<<<std::min(n, 128), 64, 0, k->s()>>>(s.final_hidden, dim, reinterpret_cast<const uint32_t*>(s.d_tokens), n, 13);
            if (seq.size() == 1 && !graph) {
                // Rank zero sends the token broadcast inside the entry point. In
                // production the worker receives it just before calling that function.
                if (r) e.tp_.broadcast_i32(s.d_tokens, n, k->s());
                e.forward_mtp_cache_only_layer(s.d_tokens, s.final_hidden, n, seq[0].start_pos,
                                               nullptr, nullptr, seq[0].slot_id);
            } else if (graph && (!flash || k == &split)) {
                // For Flash, the replicated reference uses the exact live rows
                // in eager mode. Only the split engine rounds to a graph bucket.
                afcu::Command cmd{};
                cmd.lanes = cmd.repairs = static_cast<int>(seq.size());
                cmd.rows = n;
                for (int i = 0; i < n; ++i) { cmd.src[i] = i; cmd.token[i] = tokens[i]; }
                for (int l = 0; l < cmd.lanes; ++l) {
                    auto& ln = seq[l];
                    cmd.commit[l] = {ln.slot_id, -1, ln.row0 + ln.rows - 1};
                    cmd.repair[l] = {ln.slot_id, ln.row0, ln.rows, ln.start_pos};
                }
                e.af_catchup_commit(cmd);
            } else {
                e.af_mtp_inputs_local_ = local || flash;
                e.forward_mtp_cache_only_lanes(s.d_tokens, s.final_hidden, seq.data(),
                                               static_cast<int>(seq.size()), n, false);
            }
            CK(cudaStreamSynchronize(k->s()));
            // Sharded Flash has one projection allgather. Ordinary eager
            // catch-up has two broadcasts. Contiguous fills send tokens and,
            // from 1024 rows, one allgather per TP2 slice.
            const int slices = n >= 1024 ? (n + 4095) / 4096 : 0;
            const int expected = flash ? 1 : graph || local ? 0 : seq.size() == 1 ? 1 + slices : 2;
            check(r, name + " collective count", sequence(*k) != before + expected);
            if (n >= 1024) {
                if (k == &ref) packed = wire(*k, n);
                else {
                    auto sent = wire(*k, n);
                    check(r, name + " identical staged bytes including padding", sent.empty() || sent != packed);
                    if (!r) std::fprintf(g_out, "  %zu staged bytes checked per rank\n", sent.size());
                }
            }
        }
        for (const auto& ln : seq)
            split.compare(split.pool_view(layer, ln.slot_id), ref.pool_view(layer, ln.slot_id),
                          ln.start_pos, ln.start_pos + ln.rows, r);
        auto bad = split.take_bad();
        check(r, name + " owned KV bytes", bad.first);
        check(r, name + " owned index bytes and scales", bad.second);
        size_t changed = discard(split, layer, false);
        std::fprintf(g_out, "  rank %d %s discard bytes changed: %zu\n", r, name.c_str(), changed);
        std::fflush(g_out);
        if (owned) check(r, name + " untouched discard pages", changed);
    };
    if (mode == "lanes") {
        trial("catchup broadcast", {{2,0,3,255}, {0,0,4,767}, {1,0,2,1279}});
        trial("catchup local", {{0,0,2,511}, {3,0,3,1023}, {1,0,4,1535}}, true);
    } else if (graph) {
        trial("graph capture", {{2,0,3,255}, {0,0,4,767}, {1,0,2,1279}});
        trial("graph flipped owners", {{0,0,3,511}, {3,0,3,1023}, {2,0,4,1535}});
        check(r, "same padded graph reused", split.e->mtp_cache_only_graphs_.size() != 1);
        check(r, "reference capture count", ref.e->mtp_cache_only_graphs_.size() != (flash ? 0 : 1));
        // Exercise the other four capture buckets and their upper limits.
        trial("graph one row", {{0,0,1,300}});
        trial("graph cap 2", {{2,0,1,3}, {3,0,1,517}});
        trial("graph three rows", {{1,0,2,511}, {0,0,1,1023}});
        trial("graph cap 4", {{2,0,1,257}, {3,0,3,767}});
        trial("graph five rows", {{1,0,3,511}, {0,0,2,1023}});
        trial("graph cap 8", {{2,0,4,255}, {3,0,4,767}});
        trial("graph cap 16", {{0,0,4,511}, {1,0,4,1023}, {2,0,4,1535}, {3,0,4,2047}});
        trial("graph 17 rows", {{1,0,6,255}, {2,0,5,767}, {0,0,6,1279}});
        trial("graph cap 32", {{2,0,8,511}, {0,0,8,1023}, {3,0,8,1535}, {1,0,8,2047}});
        check(r, "one graph per capacity", split.e->mtp_cache_only_graphs_.size() != 5);
        check(r, "reference final capture count", ref.e->mtp_cache_only_graphs_.size() != (flash ? 0 : 5));
    } else if (mode == "dense") {
        trial("one row on rank 0", {{2,0,1,255}});
        trial("one row on rank 1", {{2,0,1,256}});
        trial("contiguous", {{2,0,1023,37}});
    } else if (mode == "slices") {
        trial("two slices odd tail", {{1,0,4097,251}});
    } else {
        trial("allgather threshold", {{1,0,1024,511}});
        trial("allgather", {{1,0,2048,0}});
        trial("allgather odd tail", {{3,0,2047,253}});
    }
    ref.stop(); split.stop();
}
} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> modes(argv + 1, argv + argc);
    if (modes.empty()) modes = {"lanes", "graph", "flash", "dense", "rdma", "slices"};
    g_fail = static_cast<int*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    if (g_fail == MAP_FAILED) return 2;
    std::fflush(stdout); g_out = fdopen(dup(1), "w");
    if (!getenv("EMU_KVS_VERBOSE")) dup2(open("/dev/null", O_WRONLY), 1);
    setenv("AF_KV_INIT_SYNC", "1", 0);
    setenv("AF_KV_MTP_WRITES", "1", 0);
    setenv("NC_MTP_CACHE_ROW_PAR", "1", 1);
    setenv("NC_KV_POOL_PAGES", "80", 1);
    for (const auto& mode : modes) {
        if (mode != "lanes" && mode != "graph" && mode != "flash" && mode != "dense" && mode != "rdma" && mode != "slices") return 2;
        std::fprintf(g_out, "%s\n", mode.c_str()); std::fflush(g_out);
        two_ranks([&](int r, RdmaMesh& m, const Wires& w) { run(r, m, w, mode); });
    }
    std::fprintf(g_out, "\n=== %s (%d failures) ===\n", *g_fail ? "FAILED" : "ALL PASSED", *g_fail);
    std::fflush(g_out);
    return *g_fail ? 1 : 0;
}
