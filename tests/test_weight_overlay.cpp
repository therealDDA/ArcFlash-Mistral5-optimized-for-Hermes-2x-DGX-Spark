#include "nc_weight_overlay.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unordered_map>
#include <unistd.h>

struct FakeTensorView {
    int shard_idx = 0;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_off = 0;
    uint64_t data_size = 0;
};

int main() {
    int failed = 0;
    auto check = [&](const char* name, bool cond) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", name);
            ++failed;
        }
    };

    // 1. Valid overlay with both .weight and .qscale_weight replaces both cleanly.
    {
        std::unordered_map<std::string, FakeTensorView> base;
        base["layers.14.shared_experts.w2.weight"] = {0, "BF16", {3072, 4096}, 0, 3072ULL * 4096 * 2};
        base["layers.14.shared_experts.w2.qscale_weight"] = {0, "F32", {3072, 128}, 100, 3072ULL * 128 * 4};
        base["layers.14.attention.wo.weight"] = {0, "BF16", {3072, 1536}, 200, 3072ULL * 1536 * 2};

        std::unordered_map<std::string, FakeTensorView> ov;
        ov["layers.14.shared_experts.w2.weight"] = {1, "BF16", {3072, 4096}, 0, 3072ULL * 4096 * 2};
        ov["layers.14.shared_experts.w2.qscale_weight"] = {1, "F32", {3072, 128}, 16, 3072ULL * 128 * 4};

        nc::OverlayApplyStats st{};
        bool ok = nc::validate_and_apply_weight_overlay(base, ov, "test_both", &st);
        check("valid_both_ok", ok);
        check("valid_both_overridden", st.overridden == 2);
        check("valid_both_no_invalidate", st.qscales_invalidated == 0);
        check("weight_shard_updated", base["layers.14.shared_experts.w2.weight"].shard_idx == 1);
        check("qscale_shard_updated", base["layers.14.shared_experts.w2.qscale_weight"].shard_idx == 1);
        check("untouched_kept", base["layers.14.attention.wo.weight"].shard_idx == 0);
    }

    // 2. Weight-only overlay invalidates stale base .qscale_weight so loader recomputes fresh scales.
    {
        std::unordered_map<std::string, FakeTensorView> base;
        base["layers.14.shared_experts.w2.weight"] = {0, "BF16", {3072, 4096}, 0, 3072ULL * 4096 * 2};
        base["layers.14.shared_experts.w2.qscale_weight"] = {0, "F32", {3072, 128}, 100, 3072ULL * 128 * 4};

        std::unordered_map<std::string, FakeTensorView> ov;
        ov["layers.14.shared_experts.w2.weight"] = {1, "BF16", {3072, 4096}, 0, 3072ULL * 4096 * 2};

        nc::OverlayApplyStats st{};
        bool ok = nc::validate_and_apply_weight_overlay(base, ov, "test_weight_only", &st);
        check("weight_only_ok", ok);
        check("weight_only_invalidated_qscale", st.qscales_invalidated == 1);
        check("qscale_removed", base.find("layers.14.shared_experts.w2.qscale_weight") == base.end());
    }

    // 3. Mismatched shape/dtype or missing base tensor fails closed without mutating base.
    {
        std::unordered_map<std::string, FakeTensorView> base;
        base["layers.14.attention.wo.weight"] = {0, "BF16", {3072, 1536}, 0, 3072ULL * 1536 * 2};

        std::unordered_map<std::string, FakeTensorView> bad_shape;
        bad_shape["layers.14.attention.wo.weight"] = {1, "BF16", {5632, 1536}, 0, 5632ULL * 1536 * 2};
        check("reject_shape_mismatch", !nc::validate_and_apply_weight_overlay(base, bad_shape, "bad_shape"));
        check("base_unmodified_after_shape_err", base["layers.14.attention.wo.weight"].shard_idx == 0);

        std::unordered_map<std::string, FakeTensorView> missing;
        missing["layers.99.attention.wo.weight"] = {1, "BF16", {3072, 1536}, 0, 3072ULL * 1536 * 2};
        check("reject_missing_tensor", !nc::validate_and_apply_weight_overlay(base, missing, "missing"));

        std::unordered_map<std::string, FakeTensorView> empty;
        check("reject_empty_overlay", !nc::validate_and_apply_weight_overlay(base, empty, "empty"));
    }

    // 4. Directory path resolves to <dir>/overlay.safetensors; file path passes through.
    {
        char tmpl[] = "/tmp/nc_overlay_test_XXXXXX";
        char* d = mkdtemp(tmpl);
        check("mkdtemp_ok", d != nullptr);
        if (d) {
            std::string dir(d);
            check("dir_resolves", nc::resolve_weight_overlay_path(dir) == dir + "/overlay.safetensors");
            check("dir_trailing_slash", nc::resolve_weight_overlay_path(dir + "/") == dir + "/overlay.safetensors");
            std::string f = dir + "/custom.safetensors";
            { std::ofstream ofs(f); ofs << "x"; }
            check("file_passthrough", nc::resolve_weight_overlay_path(f) == f);
            unlink(f.c_str());
            rmdir(d);
        }
    }

    if (failed == 0) {
        std::printf("test_weight_overlay: ALL PASSED\n");
    }
    return failed == 0 ? 0 : 1;
}
