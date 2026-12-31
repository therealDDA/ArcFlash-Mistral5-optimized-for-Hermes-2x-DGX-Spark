// Host tests of the memory plan (src/af/af_mem.cpp) and of the vision work buffer layout (include/af_vision_plan.h).
// Without arguments: self tests. tests/test_af_memplan.py uses the other two modes to compare with tools/memplan.py:
//   test_af_mem --items KEY=VALUE ...          prints "early|late <item> <bytes>"
//   test_af_mem --weights KEY=VALUE ... < list  reads "<tensor> <bytes> <rows> <count>" lines, prints the resident bytes of text and vision
#include "af_mem.h"
#include "af_scratch_arena.h"
#include "af_vision_plan.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>

using namespace nc;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static ModelConfig flash() {
    ModelConfig c;
    c.dim = 5632; c.vocab_size = 262144; c.dense_hidden_dim = 22528;
    c.attn_n_heads = 32; c.dsa_n_heads = 8;
    c.gdp_n_qk_heads = 40; c.gdp_n_v_heads = 40;
    c.moe_latent_dim = 1536; c.moe_expert_hidden_dim = 7168; c.moe_shared_hidden_dim = 7168;
    c.profile = ModelProfile::FLASH_422B;
    c.hybrid_layer_pattern = std::string(40, 'M') + std::string(12, '*') + std::string(36, 'E') + std::string(4, '-');
    return c;
}

static AfMemSetup setup(int argc, char** argv, int first) {
    AfMemSetup s;
    s.cfg = flash();
    std::map<std::string, long long> v;
    for (int i = first; i < argc; ++i) {
        const std::string a = argv[i];
        const size_t eq = a.find('=');
        v[a.substr(0, eq)] = std::atoll(a.c_str() + eq + 1);
    }
    const auto get = [&](const char* k, long long def) { const auto it = v.find(k); return it == v.end() ? def : it->second; };
    s.rank = static_cast<int>(get("rank", 0));
    s.max_batch = static_cast<int>(get("chunk", 16384));
    s.slots = static_cast<int>(get("slots", 4));
    s.max_seq_len = static_cast<int>(get("ctx", 1048576));
    s.prefix_entries = static_cast<int>(get("prefix", 16));
    s.mtp_steps = static_cast<int>(get("mtp", 3));
    s.mtp_mxfp4 = get("mtp_mxfp4", 0) != 0;
    s.pool_pages = get("pages", 6400);
    s.kv_split = get("split", 0);
    s.kv_attic = get("attic", 0) != 0;
    s.kv_own = get("own", 1) != 0;
    s.union_tokens = get("union_tokens", 0);
    s.pca = get("pca", 1) != 0;
    s.arena = static_cast<int>(get("arena", 0));
    s.arena_slim = get("arena_slim", 0) != 0;
    s.arena_seq_slim = get("arena_seq_slim", 0) != 0;
    s.moe_wave_accum = get("moe_wave_accum", 0) != 0;
    s.canary = get("canary", 0) != 0;
    s.moe_early = get("early", 0) != 0;
    s.seq_trunk = get("seq", 0) != 0;
    s.qp_smqa = get("qp", 0) != 0;
    s.owner_ffn = get("owner", 0) != 0;
    s.prefill_yield = get("yield", 0) != 0;
    s.pf_cursor = get("cursor", 0) != 0;
    s.ffn_full = get("ffn_full", 0) != 0;
    s.ws_lazy = get("lazy", 0) != 0;
    s.win3_pipe = get("win3", 0) != 0;
    s.vision = get("vision", 1) != 0;
    s.vision_rank = static_cast<int>(get("vision_rank", 1));
    s.vis_compact = get("compact", 0) != 0;
    s.vis_alias = get("alias", 0) != 0;
    s.vis_streamed = get("streamed", 0) != 0;
    s.session_mib = get("sessions", 0);
    s.debt_mib = get("debt", 0);
    return s;
}

static void test_optc_budget() {
    // The first sample would favor rank 0, the second favors rank 1.
    // Leave the earlier peer adjustment out of the second sample.
    constexpr uint64_t g = 1ULL << 30;
    const auto paired = [](uint64_t free0, uint64_t debt0, uint64_t free1, uint64_t debt1, uint64_t expected) {
        AfOptcBudget a{debt0}, b{debt1};
        CHECK(a.shared == -1 && b.shared == -1);
        int calls = 0;
        CHECK(a.refresh(free0, [&](int64_t left, int64_t& other) {
            ++calls;
            return b.refresh(free1, [&](int64_t right, int64_t& remote) {
                ++calls;
                other = right;
                remote = left;
                return true;
            });
        }));
        CHECK(calls == 2 && a.shared == b.shared && a.shared == static_cast<int64_t>(expected));
    };
    paired(8*g, g, 6*g, 2*g, 4*g);
    paired(6*g, 2*g, 8*g, g, 4*g);
    paired(7*g, g, 6*g, 0, 6*g);
    paired(0, 0, 8*g, 0, 0);
    paired(2*g, 3*g, 8*g, 0, 0);
    paired(UINT64_MAX, 0, 8*g, 0, 0);
    for (int i = 0; i <= 2048; ++i) {
        const uint64_t delta = static_cast<uint64_t>(i) << 20;
        const uint64_t expected = 4*g + std::min(delta, 2*g - delta);
        paired(4*g + delta, 0, 7*g - delta, g, expected);
    }
    AfOptcBudget b;
    CHECK(!b.refresh(6*g, [](int64_t, int64_t&) { return false; }));
    CHECK(!b.refresh(6*g, [](int64_t, int64_t& peer) { peer = -1; return true; }));
    CHECK(b.shared == -1);
}

static void test_vision_layout() {
    for (const bool compact : {false, true}) {
        const uint64_t cap = af_vision_layout(AF_VIS_MAX_SIDE, AF_VIS_MAX_SIDE, compact).total;
        uint64_t worst = 0;
        for (int h = 28; h <= AF_VIS_MAX_SIDE; h += 28) for (int w = 28; w <= AF_VIS_MAX_SIDE; w += 28) {
            const AfVisionLayout l = af_vision_layout(h, w, compact);
            const uint64_t P = static_cast<uint64_t>((h / 14) * (w / 14)), M = P / 4, rgb = 12ULL * static_cast<uint64_t>(h) * static_cast<uint64_t>(w);
            const int split = af_vis_split(static_cast<int>(P));
            const uint64_t rows = compact ? static_cast<uint64_t>(std::max(split, static_cast<int>(P) - split)) : P;
            worst = std::max(worst, l.total);
            // What each stage of step_pixtral_vision_encode() needs at the same time
            using R = std::vector<std::pair<uint64_t, uint64_t>>;
            const std::pair<uint64_t, uint64_t> x{l.x, P * 4096}, norm{l.norm, P * 4096}, ao{l.attn_o, P * 4096}, r{l.r, P * 4096}, ff{l.ff, rows * 12288},
                w13{l.w13, rows * 24576}, qkv{l.qkv, P * 12288}, img{l.rgb, rgb}, pat{l.patches, P * 1176}, mg{l.merged, M * 16384}, p2{l.proj2048, M * 4096},
                pt{l.proj_text, M * 11264};
            for (const R& st : {R{x, img, pat}, R{x, norm, qkv, ao}, R{x, norm, ao, r, w13, ff}, R{x, mg, p2, pt}}) {
                for (size_t i = 0; i < st.size(); ++i) {
                    CHECK(st[i].first + st[i].second <= l.total && st[i].first % 256 == 0);
                    for (size_t k = 0; k < i; ++k) CHECK(st[i].first + st[i].second <= st[k].first || st[k].first + st[k].second <= st[i].first);
                }
            }
            if (fails > 5) return;
        }
        CHECK(worst == cap);  // the block for the largest image holds every other one
    }
    CHECK(af_vis_split(6000) == 6000 && af_vis_split(12100) == 6048 && af_vis_mlp_rows(12100) == 6052 && af_vis_mlp_rows(6004) == 6000);
    CHECK(af_vis_slot_bytes() == AF_VIS_LAYER_BYTES + (4096 - AF_VIS_LAYER_BYTES % 4096) % 4096);
}

static void test_plan() {
    std::string err;
    AfMemSetup s;
    s.cfg = flash();
    const auto item = [](const AfMemItems& it, const char* id) { for (const auto& i : it) if (i.first == id) return i.second; return uint64_t(0); };
    const AfMemItems up = af_mem_early(s, err);
    CHECK(err.empty() && item(up, "kv") == 8192ULL * 13 * 168960 && item(up, "kv_split_aux") == 0);
    s.kv_split = 2; s.pool_pages = 16384;
    const AfMemItems half = af_mem_early(s, err);
    CHECK(item(half, "kv") == 8193ULL * 13 * 168960 && item(half, "kv_split_aux") > 0 && item(half, "kv_tables") == 2 * item(up, "kv_tables"));
    s.arena = 1;
    const AfMemItems arena = af_mem_early(s, err);
    CHECK(err.empty() && item(arena, "kv_split_aux") == 0 && item(arena, "scratch") < item(half, "scratch"));
    s.max_batch = 32768; s.seq_trunk = true; s.ws_lazy = true;
    const AfMemItems full32 = af_mem_early(s, err);
    CHECK(err.empty());
    s.arena_slim = true;
    const AfMemItems slim32 = af_mem_early(s, err);
    CHECK(err.empty() && item(full32, "scratch") > item(slim32, "scratch") + (1100ULL << 20));
    CHECK(item(full32, "fitq_ws") - item(slim32, "fitq_ws") == (70ULL << 20));
    s.qp_smqa = true; s.arena_seq_slim = true;
    const AfMemItems seq_slim32 = af_mem_early(s, err);
    CHECK(err.empty() && item(slim32, "scratch") >= item(seq_slim32, "scratch") + (770ULL << 20));
    s.arena_seq_slim = false; s.moe_wave_accum = true;
    const AfMemItems wacc32 = af_mem_early(s, err);
    CHECK(err.empty() && item(slim32, "scratch") > item(wacc32, "scratch") + (250ULL << 20));
    CHECK(item(wacc32, "fitq_ws") == item(slim32, "fitq_ws"));
    s.kv_attic = true; s.moe_wave_accum = false;
    const AfMemItems slim32_attic = af_mem_early(s, err);
    s.arena_seq_slim = true;
    const AfMemItems seq_slim32_attic = af_mem_early(s, err);
    CHECK(err.empty() && item(slim32_attic, "scratch") >= item(seq_slim32_attic, "scratch") + (1090ULL << 20));
    s.moe_wave_accum = true;
    const AfMemItems both32_attic = af_mem_early(s, err);
    CHECK(err.empty() && item(seq_slim32_attic, "scratch") > item(both32_attic, "scratch") + (170ULL << 20));
    s.kv_attic = false; s.moe_wave_accum = false; s.arena_seq_slim = false; s.qp_smqa = false; s.arena_slim = false; s.seq_trunk = false; s.ws_lazy = false; s.max_batch = 16384;
    s.rank = 1; s.vis_alias = true; s.vis_compact = true; s.vis_streamed = true;
    CHECK(item(af_mem_late(s), "vision_arena") == 0 && item(af_mem_late(s), "vision_stream") == (32ULL << 20) && item(af_mem_late(s), "http") == 0);
    CHECK(item(af_mem_early(s, err), "scratch") >= item(arena, "scratch") && err.empty());
    const uint64_t cublas = item(af_mem_late(s), "cublas");
    s.win3_pipe = true;
    CHECK(cublas == (96ULL << 20) && item(af_mem_late(s), "cublas") == cublas + (64ULL << 20));  // two helper streams
    s.win3_pipe = false;
    s.max_batch = 1000;
    CHECK(af_mem_early(s, err).empty() || err.empty());
}

// The engine drops the arena and widens the FFN scratch when an AF_ASWITCH is off. The plan must do the same
static void test_slow_prefill() {
    RuntimeConfig rt;
    rt.max_batch_tokens = 16384;
    const uint64_t rows = 16384 - 1024, ffn = 16384 - 1024;
    const auto scratch = [&] {
        std::string err;
        uint64_t n = 0;
        af_load_env();
        for (const auto& i : af_mem_early(af_mem_setup(rt, flash()), err)) if (i.first == "scratch") n = i.second;
        CHECK(err.empty());
        return n;
    };
    unsetenv("AF_SCRATCH_ARENA");
    const uint64_t plain = scratch();
    CHECK(af_slow_prefill_switch().empty());
    for (const char* n : {"NC_PREFILL_P2B_PIPE", "NC_PREFILL_RDMA_WIN2"}) {
        setenv(n, "0", 1);
        setenv("AF_SCRATCH_ARENA", "1", 1);
        CHECK(af_slow_prefill_switch() == std::string(n) + "=0");
        CHECK(scratch() == plain + rows * 11264 + ffn * 22528);  // 530,579,456 bytes
        unsetenv(n);
        CHECK(scratch() < plain && af_mem_setup(rt, flash()).arena == 1);
        unsetenv("AF_SCRATCH_ARENA");
    }
    setenv("NC_DENSE_PREFILL_MX8", "16", 1); CHECK(af_slow_prefill_switch().empty());
    setenv("NC_DENSE_PREFILL_MX8", "3", 1);  CHECK(af_mem_setup(rt, flash()).ffn_full);
    unsetenv("NC_DENSE_PREFILL_MX8");
    setenv("AF_PF_CURSOR_TP2", "1", 1);
    CHECK(scratch() == plain + 2048 * (3 * 11264 + 4));          // Scratch::cursor_max_t is 4096
    unsetenv("AF_PF_CURSOR_TP2");
}

static void test_tensors() {
    AfMemSetup s;
    s.cfg = flash();
    CHECK(af_mem_tensor_bytes(s, "vision_encoder.patch_conv.weight", 1000, 2048) == 0);
    s.rank = 1;
    CHECK(af_mem_tensor_bytes(s, "vision_encoder.patch_conv.weight", 1000, 2048) == 1000);
    s.vis_streamed = true;
    CHECK(af_mem_tensor_bytes(s, "vision_encoder.transformer.layers.3.attention.wq.weight", 1000, 2048) == 0);
    CHECK(af_mem_tensor_bytes(s, "vision_encoder.patch_conv.weight", 1000, 2048) == 1000);
    CHECK(af_mem_tensor_bytes(s, "layers.0.attention.wq.weight.streams", 1000, 320) == 500);
    CHECK(af_mem_tensor_bytes(s, "tok_embeddings.weight", 1000, 262144) == 1000);
    for (uint64_t bpw : {5u, 6u}) {
        const uint64_t stream = 8192u * 5632u * bpw / 8;
        const uint64_t gdp_stream = 5120u * 5632u * bpw / 8;
        for (bool qp : {false, true}) {
            s.qp_smqa = qp;
            const uint64_t wq = af_mem_tensor_bytes(s, "layers.5.attention.wq.weight.streams", stream, 5632);
            const uint64_t wo = af_mem_tensor_bytes(s, "layers.5.attention.wo.weight.streams", stream, 8192);
            CHECK(wq == (qp ? stream + 4096 * 4 + (4096 + 5632) / 8 : stream / 2));
            CHECK(wo == (qp ? stream + 5632 * 4 + (4096 + 5632) / 8 : stream / 2));
            // The adjacent GDP layer remains sharded.
            CHECK(af_mem_tensor_bytes(s, "layers.4.attention.wq.weight.streams", gdp_stream, 5632) == gdp_stream / 2);
        }
    }
    s.qp_smqa = false;
    for (uint64_t bpw : {5u, 6u}) {
        const uint64_t stream = 7168u * 5632u * bpw / 8;
        for (bool owner : {false, true}) {
            s.owner_ffn = owner;
            CHECK(af_mem_tensor_bytes(s, "layers.5.shared_experts.w1.weight.streams", stream, 5632) == (owner ? stream + 3584 * 4 + (3584 + 5632) / 8 : stream / 2));
            CHECK(af_mem_tensor_bytes(s, "layers.5.shared_experts.w2.weight.streams", stream, 7168) == (owner ? stream + 5632 * 4 + (3584 + 5632) / 8 : stream / 2));
            CHECK(af_mem_tensor_bytes(s, "layers.5.shared_experts.w1.weight.s_row", 28672, 7168) == 14336);
            CHECK(af_mem_tensor_bytes(s, "layers.0.ffn.ffn.w1.weight.streams", stream, 5632) == stream / 2);
        }
        // The draft layer is not part of the trunk.
        s.owner_ffn = false;
        const uint64_t draft = af_mem_tensor_bytes(s, "mtp_layers.0.shared_experts.w1.weight", 80740352, 7168);
        s.owner_ffn = true;
        CHECK(af_mem_tensor_bytes(s, "mtp_layers.0.shared_experts.w1.weight", 80740352, 7168) == draft);
    }
    s.owner_ffn = false;
    for (const bool seq : {false, true}) {
        s.seq_trunk = seq;
        CHECK(af_mem_tensor_bytes(s, "layers.0.attention.w_decay.weight", 1000, 40) == (seq ? 1000 : 500));
        CHECK(af_mem_tensor_bytes(s, "layers.0.attention.w_beta.weight", 1000, 120) == (seq ? 1000 : 500));
    }
    CHECK(af_mem_tensor_bytes(s, "__fitq_pad_3", 1000, 128) == 0);
    for (int rank : {0, 1}) {
        s.rank = rank;
        const auto delta = [&](const char* name, uint64_t bytes) {
            s.mtp_mxfp4 = false;
            const uint64_t original = af_mem_tensor_bytes(s, name, bytes, 0);
            s.mtp_mxfp4 = true;
            return af_mem_tensor_bytes(s, name, bytes, 0) - original;
        };
        CHECK(delta("mtp_linear.weight", 126877696) == 33701888);
        CHECK(delta("mtp_layers.0.shared_experts.w1.weight", 80740352) == 10723328);
        CHECK(delta("mtp_layers.0.shared_experts.w2.weight", 80740352) == 10723328);
        CHECK(delta("mtp_layers.0.routed_expert_down_proj.weight", 17301504) == 4595712);
        CHECK(delta("mtp_layers.0.routed_expert_up_proj.weight", 17301504) == 4595712);
        CHECK(delta("mtp_layers.0.gate.weight", 5767168) == 0);
        CHECK(delta("mtp_layers.0.attention.wq.weight", 92274688) == 0);
        CHECK(delta("layers.0.shared_experts.w1.weight", 80740352) == 0);
    }
    s.mtp_steps = 0;
    CHECK(af_mem_tensor_bytes(s, "mtp_linear.weight", 126877696, 5632) == 0);
    CHECK(af_mem_tensor_bytes(s, "mtp_layers.0.gate.weight", 1000, 512) == 0);
}

static void test_order() {
    int o[3];
    CHECK(af_shadow_order("bf16,u8,optc", o) && o[0] == 0 && o[1] == 1 && o[2] == 2);
    CHECK(af_shadow_order("optc,bf16,u8", o) && o[0] == 2 && o[1] == 0 && o[2] == 1);
    for (const char* bad : {"", "bf16", "bf16,u8", "bf16,u8,u8", "bf16,u8,optc,", "bf16,u8,optc,u8", "bf16, u8,optc", "BF16,u8,optc"}) CHECK(!af_shadow_order(bad, o));
}

// af_mem_setup() must describe what the engine will do, not what the settings ask for: the engine keeps upstream's buffers for a chunk
// size the arena does not cover, only rank 1 puts the vision work buffer into the arena, and the loader keeps the tower for an unknown mode.
static void test_setup() {
    RuntimeConfig rt;
    rt.max_batch_tokens = 16384; rt.tp_rank = 1;
    const auto with = [&](std::vector<std::pair<const char*, const char*>> env, int batch = 16384) {
        for (const auto& e : env) setenv(e.first, e.second, 1);
        af_load_env();
        rt.max_batch_tokens = batch;
        const AfMemSetup s = af_mem_setup(rt, flash());
        for (const auto& e : env) unsetenv(e.first);
        af_load_env();
        return s;
    };
    const AfMemSetup off = with({});
    CHECK(!off.win3_pipe && with({{"AF_WIN3_PIPE", "12"}}).win3_pipe && !with({{"AF_FFN_PIPE", "16"}}).win3_pipe);
    CHECK(off.arena == 0 && !off.canary && !off.vis_alias && !off.vis_streamed && off.vision_rank == 1);
    CHECK(with({{"AF_VISION_RESIDENCY", "cached"}}).vis_streamed && with({{"AF_VISION_RESIDENCY", "stream"}}).vis_streamed);
    for (const char* bad : {"resident", "Stream", "streamed", "cache", ""}) CHECK(!with({{"AF_VISION_RESIDENCY", bad}}).vis_streamed);
    CHECK(!with({{"AF_VISION_RESIDENCY", "cached"}, {"AF_VISION_STATUS", "0"}}).vis_streamed);
    const std::vector<std::pair<const char*, const char*>> all = {{"AF_SCRATCH_ARENA", "1"}, {"AF_SCRATCH_CANARY", "1"}, {"AF_VISION_ARENA_ALIAS", "1"}};
    for (const int b : {2048, 2304, 8192, 16384, 32768}) { const AfMemSetup s = with(all, b); CHECK(af_arena_rows_ok(b) && s.arena == 1 && s.canary && s.vis_alias); }
    for (const int b : {0, 256, 1024, 1792, 2100, 16385, 33024, 65536}) {
        const AfMemSetup s = with(all, b);
        CHECK(!af_arena_rows_ok(b) && s.arena == 0 && !s.canary && !s.vis_alias);
    }
    CHECK(!with({{"AF_VISION_ARENA_ALIAS", "1"}}).vis_alias);
    auto rank0 = all;
    rank0.emplace_back("NC_FITQ2_TP2_VISION_RANK1", "0");
    const AfMemSetup r0 = with(rank0);
    CHECK(r0.arena == 1 && r0.vision_rank == 0 && !r0.vis_alias);
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--items") {
        const AfMemSetup s = setup(argc, argv, 2);
        std::string err;
        const AfMemItems early = af_mem_early(s, err);
        if (!err.empty()) { std::printf("error %s\n", err.c_str()); return 1; }
        for (const auto& i : early) std::printf("early %s %llu\n", i.first.c_str(), static_cast<unsigned long long>(i.second));
        for (const auto& i : af_mem_late(s)) std::printf("late %s %llu\n", i.first.c_str(), static_cast<unsigned long long>(i.second));
        return 0;
    }
    if (mode == "--weights") {
        const AfMemSetup s = setup(argc, argv, 2);
        uint64_t text = af_mem_draft_head_bytes(s), vision = 0;
        std::string line, name;
        while (std::getline(std::cin, line)) {
            std::istringstream is(line);
            unsigned long long bytes = 0;
            long long rows = 0, count = 0;
            if (!(is >> name >> bytes >> rows >> count)) return 1;
            const uint64_t n = af_mem_tensor_bytes(s, name, bytes, rows) * static_cast<uint64_t>(count);
            (name.rfind("vision_", 0) == 0 || name.rfind("patch_merger", 0) == 0 || name.rfind("pre_mm", 0) == 0 ? vision : text) += n;
        }
        std::printf("weights %llu\nvision %llu\n", static_cast<unsigned long long>(text), static_cast<unsigned long long>(vision));
        return 0;
    }
    test_optc_budget();
    const auto pair = [](int n, int k) { return af_fq3p5_bytes(n, 5632) + af_fq3p5_bytes(5632, k); };
    const auto tier = 40 * pair(15360, 1280) + 36 * pair(3584, 3584) + 4 * pair(11264, 11264);
    CHECK(tier == 2502860800ULL);
    CHECK(tier + 12 * pair(4608, 4096) + 36 * pair(1536, 1536) == 3034243072ULL);
    CHECK(!af_fq3p5_bytes(0, 128) && !af_fq3p5_bytes(128, 120));
    test_vision_layout();
    test_plan();
    test_slow_prefill();
    test_tensors();
    test_order();
    test_setup();
    std::printf("af mem: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
