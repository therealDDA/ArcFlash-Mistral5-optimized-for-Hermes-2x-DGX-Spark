#!/usr/bin/env python3
"""Would the tests of AF_GDP_SCAN_V32, AF_GDP_SCAN_BF16, AF_DSA_KHOIST, AF_DSA_LDSM, AF_PCA_B8_ONEPASS and AF_NODE_PRIO_TP2 notice a mistake? One mistake per
copy of the source. tests/af/gdp_scan.cu, dsa_hoist.cu and node_prio.cu compile the copy instead of the original, trunk.cu and pca_onepass.cu are linked with it.

Runs inside the dev container, from the repository root, after the five tests have been built with tools/gpuemu/run.sh -B -t ...:

  slot.sh build 3 tools/gpuemu/run.sh -x python3 tests/af/kern_mutants.py build [name patterns]
  slot.sh emu 2   tools/gpuemu/run.sh -x python3 tests/af/kern_mutants.py run   [name patterns]

"run" starts with the unchanged programs, which have to pass. A mutant is caught when the test fails or a checker of the emulator reports it.
Results are kept in build/emu/mut, so an interrupted run goes on where it stopped.
"""
import fnmatch, os, re, subprocess, sys, time

B = os.environ.get("EMU_BUILD", "build/emu"); M = f"{B}/mut"; JOBS = int(os.environ.get("EMU_MUT_JOBS", "2"))
G, S, L, P = "src/kernels/gdp_kernels.cu", "src/kernels/sparse_mqa_kernels.cu", "src/kernels/lm_head_mtp.cu", "include/af_node_prio.h"
MACRO = {G: "AF_GDP_SOURCE", S: "AF_SMQA_SOURCE"}
KERNEL, LAUNCH = ("gdp_scan", ["kernel", "quick"], {}), ("gdp_scan", ["all", "quick"], {})       # all, like gpu-tests.sh: one section must not hide a mistake from the other
RACE = ("gdp_scan", ["kernel", "quick"], {"EMU_RACE": "2", "EMU_ON_ERROR": "abort"})
DENSE, PILOT, COMPACT, INDEX, SITES = (("dsa_hoist", [x], {}) for x in ("dense", "pilot", "compact", "launcher", "sites"))
NAMES = ("node_prio", [], {})
BF16, SHORT = ("trunk", ["bf16", "quick"], {}), ("pca_onepass", ["distinct"], {})
LINKED = ("trunk", "pca_onepass")                                 # these call the engine, so the changed kernel file takes the place of the original in the link
V32, HOIST = "void gdp_wy_scan_chunk16_v32_8w_kernel(", "if constexpr (K_HOIST && USE_NATIVE_FP8 && N_TILES == 2) {"
LDSM, S16, ONE = "if constexpr (USE_LDSM && USE_NATIVE_FP8 && N_TILES == 2) {", "void gdp_wy_scan_chunk16_v32_bf16_8w_kernel(", "// [AF:AF_PCA_B8_ONEPASS]"
# name, file, test, old text, new text, text after which the search starts
MUTANTS = [
    ("scan_tile_origin",     G, KERNEL, "const int v_base = v_tile * 32;", "const int v_base = v_tile * 16;", V32),
    ("scan_a_other_half",    G, KERNEL, "a0 = f32_to_tf32(s_S[g + 16][k0 + r    ]);", "a0 = f32_to_tf32(s_S[g][k0 + r    ]);", V32),
    ("scan_a_sum_order",     G, KERNEL, "int k0 = ks * 8;", "int k0 = (15 - ks) * 8;", "// Step A: U_T[32, 48]"),
    ("scan_b1_row",          G, KERNEL, "a3 = f32_to_tf32(s_S[g + 24][k0 + r + 4]);", "a3 = f32_to_tf32(s_S[g + 16][k0 + r + 4]);", "// Step B1: s_O[32, 16]"),
    ("scan_no_barrier",      G, RACE,   "__syncthreads();\n\n        // ── Phase 2 Load", "// ── Phase 2 Load", V32),
    ("scan_c_no_decay",      G, KERNEL, "float d0 = g_end * s_S[g + 16][col0];", "float d0 = s_S[g + 16][col0];", V32),
    ("scan_c_swapped",       G, KERNEL, "s_S[g + 24][col1] = d3;", "s_S[g + 24][col1] = d1;", V32),
    ("scan_out_rounding",    G, KERNEL, "__float2bfloat16(s_O[g + 24][col0 + 1] + p3)", "__float2bfloat16_rz(s_O[g + 24][col0 + 1] + p3)", V32),
    ("scan_tail_row",        G, KERNEL, "if (tau0 < T_macro)", "if (tau0 <= T_macro)", V32),
    ("scan_tail_odd_row",    G, KERNEL, "if (tau1 < T_macro)", "if (tau1 <= T_macro)", V32),
    ("scan_state_rows",      G, KERNEL, "for (int ri = 0; ri < 4; ++ri) {\n        int vr = warp * 4 + ri;\n        float4 sv = make", "for (int ri = 0; ri < 3; ++ri) {\n        int vr = warp * 4 + ri;\n        float4 sv = make", V32),
    ("scan_layout0_row",     G, KERNEL, "u_bar_ptr[(g + 24) * M + col1]", "u_bar_ptr[(g + 16) * M + col1]", V32),
    ("scan_layout2_tile",    G, KERNEL, "(v_tile * 2) * (M * 16)", "v_tile * (M * 16)", V32),
    ("scan_layout2_half",    G, KERNEL, "u_bar_ptr + v_sub * (M * 16) + m * 16 + vl", "u_bar_ptr + m * 16 + vl", V32),
    ("scan_pipe2_bank",      G, LAUNCH, "p_W + sel, p_K + sel, p_U + sel, p_Q + sel, p_M + sel, p_g + sel, ssm_state", "p_W + sel, p_K + sel, p_U, p_Q + sel, p_M + sel, p_g + sel, ssm_state", "if (af_scan_v32) { // AF_GDP_SCAN_V32"),
    ("scan_grid_20",         G, LAUNCH, "<<<dim3(20, 2), 256", "<<<dim3(20, 1), 256", "} else {\n                gdp_wy_prep_chunk16_fused_conv_kernel<20>"),
    ("scan_no_limit",        G, LAUNCH, "if (af_scan_v32) {", "if (false) {", "const bool af_scan_v32 ="),
    ("scan_no_limit_24",     G, LAUNCH, "NC_CUDA_CHECK(cudaFuncSetAttribute(gdp_wy_scan_chunk16_v32_8w_kernel<1, 24>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));", "", "const bool af_scan_v32 ="),
    ("scan_grid_10",         G, LAUNCH, "<<<dim3(10, 2), 256", "<<<dim3(9, 2), 256", "void launch_gdp_fused_conv_wy("),
    ("scan_grid_24",         G, LAUNCH, "<<<dim3(24, 2), 256", "<<<dim3(20, 2), 256", "void launch_gdp_fused_conv_wy("),
    ("scan_knob_ignored",    G, LAUNCH, "const bool af_scan_v32 = !af_scan_bf16 && af(AF_GDP_SCAN_V32) != 0;", "const bool af_scan_v32 = false;", "void launch_gdp_fused_conv_wy("),
    ("hoist_second_tile",    S, DENSE,  "((k_warp_col0 + 8 + g) << 7)", "((k_warp_col0 + g) << 7)", HOIST),
    ("hoist_half_key",       S, DENSE,  "b1_0[ks] = *reinterpret_cast<const uint32_t*>(k0_ptr + off1);", "b1_0[ks] = *reinterpret_cast<const uint32_t*>(k0_ptr + off0);", HOIST),
    ("hoist_swizzle",        S, DENSE,  "int off1 = (ks * 32 + 16 + 4 * r) ^ sw_q;", "int off1 = (ks * 32 + 16 + 4 * r);", HOIST),
    ("hoist_tiles_mixed",    S, PILOT,  "b0_1[ks], b1_1[ks]);", "b0_1[ks], b1_0[ks]);", HOIST),
    ("hoist_weight",         S, PILOT,  "w_reg[6][1] : w_reg[7][1]", "w_reg[7][1] : w_reg[6][1]", HOIST),
    ("hoist_no_relu",        S, COMPACT, "fmaf(w1, fmaxf(0.0f, d1_3), tot[1][3])", "fmaf(w1, d1_3, tot[1][3])", HOIST),
    ("hoist_head_order",     S, DENSE,  "for (int h = 0; h < DSA_H; ++h) {", "for (int h = DSA_H - 1; h >= 0; --h) {", HOIST),
    ("hoist_two_roundings",  S, COMPACT, "tot[0][0] = fmaf(w0, fmaxf(0.0f, d0_0), tot[0][0]);", "tot[0][0] = __fadd_rn(__fmul_rn(w0, fmaxf(0.0f, d0_0)), tot[0][0]);", HOIST),
    ("hoist_dense_start",    S, INDEX,  "dense_scores, dense_stride, tb, sp, topk", "dense_scores, dense_stride, tb, sp - 1, topk", "dsa_prefill_dense_score_kernel<true, 8, true><<<"),
    ("hoist_compact_parts",  S, INDEX,  "tb, sp, topk, k_parts, page_table", "tb, sp, topk, k_parts + 1, page_table", "dsa_prefill_persist_compact_kernel<true, 8, true><<<"),
    ("hoist_compact_table",  S, INDEX,  "k_parts, page_table", "k_parts, nullptr", "dsa_prefill_persist_compact_kernel<true, 8, true><<<"),
    ("hoist_pilot_table",    S, SITES,  "tiles_per_part, page_table", "tiles_per_part, nullptr", "dsa_prefill_pilot_score_kernel<true, 8, true><<<"),
    ("hoist_pilot_start",    S, SITES,  "score_scratch, tb, sp, S_total", "score_scratch, tb, sp / 2, S_total", "dsa_prefill_pilot_score_kernel<true, 8, true><<<"),
    ("hoist_pilot_missing",  S, SITES,  "dsa_prefill_pilot_score_kernel<true, 8, true><<<", "if (false) dsa_prefill_pilot_score_kernel<true, 8, true><<<", "void launch_dsa_indexer_score_topk_prefill("),
    ("hoist_pilot_old",      S, SITES,  "dsa_prefill_pilot_score_kernel<true, 8, true><<<", "dsa_prefill_pilot_score_kernel<true, 8><<<", "void launch_dsa_indexer_score_topk_prefill("),
    ("hoist_dense_old",      S, SITES,  "dsa_prefill_dense_score_kernel<true, 8, true><<<", "dsa_prefill_dense_score_kernel<true, 8><<<", "void launch_dsa_indexer_score_topk_prefill("),
    ("hoist_compact_old",    S, SITES,  "dsa_prefill_persist_compact_kernel<true, 8, true><<<", "dsa_prefill_persist_compact_kernel<true, 8><<<", "void launch_dsa_indexer_score_topk_prefill("),
    ("hoist_no_limit",       S, PILOT,  "set_smem(reinterpret_cast<const void*>(dsa_prefill_pilot_score_kernel<true, 8, true>));", "", "auto set_smem = "),
    ("hoist_knob_ignored",   S, INDEX,  "const bool k_hoist = (af(AF_DSA_KHOIST) != 0);", "const bool k_hoist = false;", "void launch_dsa_indexer_score_topk_prefill("),
    ("ldsm_key_swapped",     S, DENSE,  "(b0_0[ks], b0_1[ks], b1_0[ks], b1_1[ks], k_addr)", "(b0_0[ks], b1_0[ks], b0_1[ks], b1_1[ks], k_addr)", LDSM),
    ("ldsm_query_swapped",   S, PILOT,  "(a0[nxt], a1[nxt], a2[nxt], a3[nxt], q_addr_nxt)", "(a0[nxt], a2[nxt], a1[nxt], a3[nxt], q_addr_nxt)", LDSM),
    ("ldsm_swizzle",         S, COMPACT, "((lane_ld & 7) << 4)", "((lane_ld & 3) << 4)", LDSM),
    ("ldsm_compact_parts",   S, INDEX,  "tb, sp, topk, k_parts, page_table", "tb, sp, topk, k_parts + 1, page_table", "dsa_prefill_persist_compact_kernel<true, 8, true, true><<<"),
    ("ldsm_knob_ignored",    S, INDEX,  "const bool use_ldsm = (af(AF_DSA_LDSM) != 0);", "const bool use_ldsm = false;", "void launch_dsa_indexer_score_topk_prefill("),
    ("pipe_table",           S, INDEX,  "n_qtiles, k_parts, page_table", "n_qtiles, k_parts, nullptr", "if (af_pipe & 1) {"),
    ("bf16_state_halves",    G, BF16,   "mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);", "mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a2, a1, a3, b0, b1);", S16),
    ("bf16_no_decay",        G, BF16,   "float d2 = g_end * s3.x", "float d2 = s3.x", S16),
    ("bf16_tail_row",        G, BF16,   "if (tau1 < T_macro)", "if (tau1 <= T_macro)", S16),
    ("bf16_pipe2_bank",      G, BF16,   "b_W + sel_b, b_K + sel_b, b_U + sel_b, b_Q", "b_W + sel_b, b_K + sel_b, b_U, b_Q", "gdp_wy_scan_chunk16_v32_bf16_8w_kernel<20><<<"),
    ("bf16_slab_too_small",  G, BF16,   "* 64 * 48 * slab_elem", "* 64 * 48 * slab_elem / 2", "const size_t slab_elem = af_scan_bf16"),
    ("bf16_knob_ignored",    G, BF16,   "const bool af_scan_bf16 = af(AF_GDP_SCAN_BF16) != 0 && ", "const bool af_scan_bf16 = false && ", "void launch_gdp_fused_conv_wy("),
    ("pca_project_lanes",    L, SHORT,  "pca_project_h_batched_kernel<6>", "pca_project_h_batched_kernel<5>", ONE),
    ("pca_shortlist_lanes",  L, SHORT,  "pca_fused_shortlist_r256_tile512_kernel<7, 4>", "pca_fused_shortlist_r256_tile512_kernel<6, 4>", ONE),
    ("pca_top_of_a_tile",    L, SHORT,  "pca_fused_shortlist_r256_tile512_kernel<8, 8>", "pca_fused_shortlist_r256_tile512_kernel<8, 4>", ONE),
    ("pca_rerank_lanes",     L, SHORT,  "d_pca_short_ids, d_pca_short_logits, B_d, eff_K, stream", "d_pca_short_ids, d_pca_short_logits, 4, eff_K, stream", ONE),
    ("pca_eighth_lane",      L, SHORT,  "if (warp < B_D) {", "if (warp < B_D && warp < 7) {", "void pca_fused_shortlist_r256_tile512_kernel("),
    ("pca_nine_lanes",       L, SHORT,  "B_d >= 5 && B_d <= 8", "B_d >= 5 && B_d <= 9", ONE),
    ("pca_knob_ignored",     L, SHORT,  "if (af(AF_PCA_B8_ONEPASS) != 0 && ", "if (false && ", ONE),
    ("prio_w1_name",         P, NAMES,  'has("fitq_moe_w1_a8_imma_prefill_m64")', 'has("fitq_moe_w1_a8_imma_prefill64")', "return mode"),
    ("prio_w2_name",         P, NAMES,  'has("af_moe_w2_og10_kernel")', 'has("af_moe_w2_kernel")', "return mode"),
    ("prio_other_kernel",    P, NAMES,  'has("af_moe_w2_og10_kernel"))', 'has("af_moe_w2_og10_kernel") || has("fitq_moe_hist"))', "return mode"),
    ("prio_mode_1_too",      P, NAMES,  "mode >= 2 && rows > 16", "mode >= 1 && rows > 16", "af_node_prio_expert("),
    ("prio_row_edge",        P, NAMES,  "rows > 16", "rows > 17", "af_node_prio_expert("),
]
# Mistakes that no test here can see, with the reason.
BLIND = {}


def make(cmds, log):
    """Runs the commands, JOBS at a time. True if all of them work"""
    live, ok, cmds = [], True, list(cmds)
    while (cmds and ok) or live:
        while cmds and ok and len(live) < JOBS: live.append(subprocess.Popen(cmds.pop(0), stdout=log, stderr=subprocess.STDOUT))
        ok = live.pop(0).wait() == 0 and ok
    return ok


def build(sel):
    os.makedirs(M, exist_ok=True); objects, links = [], []
    dry = subprocess.run(["make", "-n", "-W", "tests/af/gdp_scan.cu", "-f", "tools/gpuemu/emu.mk", f"B={B}", "TEST=tests/af/gdp_scan.cu", f"{B}/t_gdp_scan.o"], stdout=subprocess.PIPE, check=True).stdout.decode()
    flags = next(x for x in dry.splitlines() if "nvcc" in x and "-c tests/af/gdp_scan.cu" in x).split(" -c tests/af/gdp_scan.cu")[0].replace("-MMD", "").replace("-MP", "")
    for name, path, spec, old, new, after in sel:
        src = open(path).read(); at = src.find(old, src.index(after)); d = f"{M}/kern_{name}"; os.makedirs(d, exist_ok=True); dst = f"{d}/{os.path.basename(path)}"
        if at < 0: sys.exit(f"{name}: text not found, the source has changed")
        out = src[:at] + new + src[at + len(old):]
        if not os.path.exists(dst) or open(dst).read() != out: open(dst, "w").write(out)
        obj, exe, test = f"{d}/t.o", f"{d}/{spec[0]}", f"tests/af/{spec[0]}.cu"
        linked = spec[0] in LINKED
        define = f"-D{MACRO[path]}='\"{os.path.abspath(dst)}\"'" if path in MACRO and not linked else ""
        fl = flags if path in MACRO or linked else flags.replace("-Iinclude", f"-I{d} -Iinclude", 1)
        if not os.path.exists(obj) or os.path.getmtime(obj) < max(os.path.getmtime(dst), 0 if linked else os.path.getmtime(test)): objects.append(["bash", "-c", f"{fl} {define} -c {dst if linked else test} -o {obj}"])
        links.append(["g++", "-o", exe, obj, *([f"{B}/t_{spec[0]}.o"] if linked else []), f"{B}/libengine.a", f"-L{B}", "-lgpuemu", "-Wl,-rpath," + os.path.abspath(B), "-pthread", "-lrt", "-ldl"])
    with open(f"{M}/kern_make.log", "w") as log:
        ok = make([["make", f"-j{JOBS}", "-f", "tools/gpuemu/emu.mk", f"B={B}", f"{B}/libengine.a"]], log) and make(objects, log) and make(links, log)
    print(f"{len(sel)} programs built, {len(objects)} compiled" if ok else f"build failed, see {M}/kern_make.log"); return 0 if ok else 1


def run_one(name, exe, spec):
    test, args, extra = spec; log = f"{M}/kern_{name}.log"; key = f"{os.path.getmtime(exe):.0f} {args} {sorted(extra.items())}"
    if os.path.exists(log):
        old = open(log).read(); m = re.search(r"\nEND (-?\d+) (\d+) s \[(.*)\]\n$", old)
        if m and m.group(3) == key: return int(m.group(1)), old, int(m.group(2))
    env = dict(os.environ, EMU_HOME=os.path.abspath("tools/gpuemu"), EMU_JIT_JOBS="2", EMU_HANG_SEC="60", **extra); env.setdefault("EMU_CACHE", os.path.abspath(f"{B}/cache")); env.setdefault("EMU_WORKERS", "4")
    t = time.time()
    try: p = subprocess.run([exe] + args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1500); rc, out = p.returncode, p.stdout.decode(errors="replace")
    except subprocess.TimeoutExpired as e: rc, out = 124, (e.stdout or b"").decode(errors="replace")
    dt = int(time.time() - t)
    if rc not in (-9, 124): open(log, "w").write(f"{out}\nEND {rc} {dt} s [{key}]\n")     # killed by the memory or the time limit counts as not run
    return rc, out, dt


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("list", "build", "run"): sys.exit(__doc__)
    sel = [m for m in MUTANTS if len(sys.argv) == 2 or any(fnmatch.fnmatch(m[0], p) for p in sys.argv[2:])]
    if sys.argv[1] == "list": print("\n".join(f"{m[0]:24s} {m[2][0]} {' '.join(m[2][1])}" for m in sel)); return 0
    if sys.argv[1] == "build": return build(sel)
    for i, spec in enumerate((KERNEL, LAUNCH, RACE, DENSE, PILOT, COMPACT, INDEX, NAMES, SITES, BF16, SHORT)):
        if not any(m[2] is spec for m in sel): continue
        rc, out, dt = run_one(f"unchanged_{i}_{spec[0]}", f"{B}/{spec[0]}", spec); print(f"unchanged {spec[0]} {' '.join(spec[1])} {spec[2] or ''}: exit {rc}, {dt} s", flush=True)
        if rc: print("\n".join(out.splitlines()[-15:])); return 1
    missed = []
    for name, _, spec, *_ in sel:
        rc, out, dt = run_one(name, f"{M}/kern_{name}/{spec[0]}", spec)
        first = re.search(r"^(\[gpuemu\] (?:ERROR|fatal|signal|warning).*|  \[FAIL\].*)$", out, re.M); n = len(re.findall(r"^  \[FAIL\]", out, re.M))
        by = "not run, out of memory or time" if rc in (-9, 124) else "NOT CAUGHT" if rc == 0 else "checker" if first and "gpuemu" in first.group(1) or rc == 97 else f"comparison, {n} checks failed" if first else f"exit {rc}"
        if rc in (0, -9, 124) or (rc == 1 and not first): missed.append(name)
        print(f"{name:24s} {by} ({dt} s)" + (f"\n{'':8s}{first.group(1)[:260].strip()}" if first else "") + (f"\n{'':8s}{BLIND[name]}" if name in BLIND else ""), flush=True)
    print(f"\n{len(sel) - len(missed)} of {len(sel)} mistakes caught" + (f", not: {', '.join(missed)}" if missed else "")); return 1 if set(missed) - set(BLIND) else 0


if __name__ == "__main__": sys.exit(main())
