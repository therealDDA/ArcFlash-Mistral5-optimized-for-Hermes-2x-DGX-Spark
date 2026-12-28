#!/usr/bin/env python3
"""Does test_kv_split_decode.cu notice mistakes in the split KV decode path?

Puts one mistake at a time into a copy of a source file, links it with the rest of the engine and runs the part of the test that should fail.
Runs inside the dev container after the test has been built (run.sh -B -b build/emu-kv -t tests/af/test_kv_split_decode.cu):

  ~/arcflash-m5-work/slot.sh build 3 tools/gpuemu/run.sh -x python3 tests/af/kv_split_mutants.py build [name patterns]
  ~/arcflash-m5-work/slot.sh emu 2   tools/gpuemu/run.sh -x python3 tests/af/kv_split_mutants.py run [name patterns]

A mutant is caught when the test fails, a kernel reports an error, or the emulator does. The unchanged program has to pass every part in every mode.
"""
import fnmatch, glob, os, re, subprocess, sys, time

B = os.environ.get("EMU_BUILD", "build/emu-kv"); M = f"{B}/mut"; TEST = "test_kv_split_decode"
D, G, H, S, E = "src/af/af_kvs_decode.cu", "src/af/af_kv_split.cu", "src/af/af_kvs_rdma.cuh", "src/kernels/sparse_mqa_kernels.cu", "src/engine.cu"
OBJ = {D: "af_af_kvs_decode.cu.o", G: "af_af_kv_split.cu.o", S: "k_sparse_mqa_kernels.o", E: "engine.o"}
MODES = {"plain": "", "race": "EMU_RACE=2", "wire": "EMU_WIRE_US=300 EMU_STREAMS=rand EMU_SEED=5", "slow": "EMU_WIRE_US=20000", "rand": "EMU_CTA_ORDER=rand EMU_THREAD_ORDER=rand EMU_SEED=3"}
# name, part of the test, mode, file, old text, new text. The old text must occur once. H is compiled into a copy of D.
MUTANTS = [
    ("rows_local_length",  "graph", "plain", D, "(long_ctx != 0 && V > KVS_TOPK)", "(long_ctx != 0 && n > KVS_TOPK)"),
    ("rows_one_key_more",  "graph", "plain", D, "= n - 1;", "= n;"),
    ("rows_bank_w",        "graph", "plain", D, "b.page_table[lane] + rd_delta;", "b.page_table[lane];"),
    ("rows_lane_bound",    "graph", "plain", D, "g < b.row0[l] + b.rows[l]) lane = l;", "g <= b.row0[l] + b.rows[l]) lane = l;"),
    ("tie_own_first",      "graph", "plain", D, "kvs_ties_of_rank0(need, s_eq[ch.rank], s_eq[ch.rank ^ 1])", "kvs_ties_of_rank0(need, s_eq[0], s_eq[1])"),
    ("tie_all_places",     "graph", "plain", D, "ch.rank == 0 ? t0 : need - t0;", "need;"),
    ("radix_rank",         "graph", "plain", D, "up >= rem && up - c < rem", "up > rem && up - c < rem"),
    ("radix_mask",         "graph", "plain", D, "~((1u << (shift + 8)) - 1u)", "~((1u << (shift + 7)) - 1u)"),
    ("radix_no_sync",      "graph", "race",  D, "if (lane == 31) s_warp[warp] = up;\n            __syncthreads();", "if (lane == 31) s_warp[warp] = up;"),
    ("select_no_sync",     "graph", "race",  D, "s_run[1][i >> 5] = __popc(eq.mask); }\n        }\n        __syncthreads();", "s_run[1][i >> 5] = __popc(eq.mask); }\n        }"),
    ("select_run_before",  "graph", "plain", D, "for (; r < (i >> 5); ++r)", "for (; r <= (i >> 5); ++r)"),
    ("select_wrong_row",   "graph", "plain", D, "static_cast<size_t>(R) * KVS_QP_Q_ROW + static_cast<size_t>(row) * KVS_QP_O_ROW;", "static_cast<size_t>(row) * KVS_QP_Q_ROW + static_cast<size_t>(row) * KVS_QP_O_ROW;"),
    ("select_not_closed",  "graph", "plain", D, "n_sel[row] = static_cast<int32_t>(above + ties);\n    }\n    kvs_finish_grid(ch, s);", "n_sel[row] = static_cast<int32_t>(above + ties);\n    }"),
    ("attn_tail_dropped",  "graph", "plain", D, "per = (tiles + ns - 1) / ns", "per = max(1, tiles / ns)"),
    ("attn_key_bound",     "graph", "plain", D, "k0 + k < n ?", "k0 + k <= n ?"),
    ("attn_last_wait",     "graph", "race",  D, "cp_wait<0>();", ""),
    ("attn_no_sync",       "graph", "race",  D, "cp_wait<0>();\n        }\n        __syncthreads();", "cp_wait<0>();\n        }"),
    ("attn_own_queries",   "graph", "plain", D, ": q_peer + static_cast<size_t>(row) * (KVS_HEADS * KVS_HEAD_DIM);", ": qkv + static_cast<size_t>(row) * ((KVS_HEADS + 2) * KVS_HEAD_DIM);"),
    ("states_own_heads",   "graph", "plain", D, "(static_cast<size_t>(row) * (2 * NS) + NS) * KVS_HEADS + h;", "(static_cast<size_t>(row) * (2 * NS)) * KVS_HEADS + h;"),
    ("merge_scale",        "graph", "plain", D, "lp > 0.0f ? expf(mp - mg) : 0.0f", "lp > 0.0f ? 1.0f : 0.0f"),
    ("merge_no_peer_max",  "graph", "plain", D, "fmaxf(kvs_max_part<NS>(m_part + part), mp)", "kvs_max_part<NS>(m_part + part)"),
    ("header_ignored",     "differ", "plain", D, "h.x == tag && h.y == static_cast<uint32_t>(rows) && h.z == r->hash", "h.x == tag && h.y == static_cast<uint32_t>(rows)"),
    ("open_exchange",      "graph", "wire",  D, "    kvs_wait_open_collective();\n    {\n        const uint32_t tag = kvs_tag(1, layer, long_ctx);\n        RdmaUse use(ch, \"split KV queries\", st);",
     "    kvs_.open_ev = nullptr;\n    {\n        const uint32_t tag = kvs_tag(1, layer, long_ctx);"),   # both of the things that keep the order
    ("kv_not_written",     "graph", "plain", D, "        launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(\n            scratch_.smqa_qkv, (KVS_HEADS + 2) * KVS_HEAD_DIM, KVS_HEADS * KVS_HEAD_DIM, d_batch, num_lanes, max_rows, layer, st);\n", ""),
    ("short_no_index",     "graph", "plain", D, "if (!long_ctx) launch_dsa_indexer_cache_k_only_lanes_dev", "if (false) launch_dsa_indexer_cache_k_only_lanes_dev"),
    ("one_rail",           "graph", "slow",  H, "if (ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes) while (kvs_ld_acq_sys(&ch.wait[slot][peer][1]->seq) != s) {}", ""),
    ("no_peer_wait",       "graph", "wire",  H, "while (kvs_ld_acq_sys(&ch.wait[slot][peer][0]->seq) != s) {}\n            if", "if"),
    ("bell_too_early",     "graph", "wire",  H, "atomicAdd(ch.arrive, 1u) == gridDim.x - 1u", "atomicAdd(ch.arrive, 1u) == gridDim.x - 2u"),
    ("post_no_fence",      "graph", "race",  H, "    asm volatile(\"fence.acq_rel.sys;\" ::: \"memory\");\n    bool last", "    bool last"),
    ("post_no_sync",       "graph", "race",  H, "uint32_t nbytes, uint32_t op) {\n    __syncthreads();", "uint32_t nbytes, uint32_t op) {"),
    ("strict_lists",       "strict", "plain", S, "    if (af_strict()) af_strict_topk_lanes(scores, d_batch, num_lanes, max_rows, topk_indices, topk, stream);\n", ""),
    ("table_odd_page",     "life",  "plain", G, "kvs_write_entry(r, dump, 2 * i + 1, rank);", "kvs_write_entry(r, dump, 2 * i, rank);"),
    ("cow_page_size",      "life",  "plain", E, "int last_lp = (cur_pos - 1) / kv_pool_.page_tokens();", "int last_lp = (cur_pos - 1) / KV_PAGE_TOKENS;"),
    ("cow_layer_stride",   "life",  "plain", E, "kv_pool_.layer_pages(), // [AF:AF_KV_SPLIT] was page_capacity [/AF]\n                            old_phys, new_phys, stream, kv_pool_.num_layers);\n    if (tp_.active() && tp_.is_master()) {\n        TpCmdHeader hdr{};\n        hdr.op = static_cast<uint32_t>(TpOp::KV_COPY_PAGE);\n        hdr.a  = static_cast<int32_t>(old_phys);\n        hdr.b  = static_cast<int32_t>(new_phys);\n        tp_.send_cmd(hdr);\n    }\n    kv_pool_.dec_ref(old_phys);",
     "kv_pool_.page_capacity,\n                            old_phys, new_phys, stream, kv_pool_.num_layers);\n    kv_pool_.dec_ref(old_phys);"),
]


def build(sel):
    os.makedirs(M, exist_ok=True); rows = []
    for name, _, _, path, old, new in sel:
        text = open(path).read()
        if text.count(old) != 1: sys.exit(f"{name}: the text occurs {text.count(old)} times in {path}: {old!r}")
        text = text.replace(old, new); base = path
        if path == H: base = D; text = open(D).read().replace('#include "af_kvs_rdma.cuh"', text.replace("#pragma once", ""))
        dst = f"{M}/kvs_{name}.cu"
        if not os.path.exists(dst) or open(dst).read() != text: open(dst, "w").write(text)
        rows.append((name, f"{M}/kvs_{name}.o", OBJ[base]))
    rc = subprocess.call(["make", "-k", f"-j{os.environ.get('J', '3')}", "-f", "tools/gpuemu/emu.mk", f"B={B}", "EXTRA=-Isrc/af"] + [r[1] for r in rows], stdout=open(f"{M}/make.log", "w"), stderr=subprocess.STDOUT)
    if rc: print(f"build failed, see {M}/make.log"); return rc
    objs = sorted(glob.glob(f"{B}/k_*.o") + glob.glob(f"{B}/af_*.o")) + [f"{B}/{x}.o" for x in ("weight_loader", "tp_comm", "rdma_mesh", "shm_ring", "engine")]
    for name, obj, gone in rows:
        rc |= subprocess.call(["g++", "-o", f"{B}/kvs_mut_{name}", *[o for o in objs if os.path.basename(o) != gone], obj, f"{B}/t_{TEST}.o", f"-L{B}", "-lgpuemu", "-Wl,-rpath,$ORIGIN", "-pthread", "-lrt", "-ldl"])
        os.unlink(obj)
    print(f"{len(rows)} mutants built"); return rc


def run(exe, part, mode):
    env = dict(os.environ, EMU_HOME=os.path.abspath("tools/gpuemu"), EMU_CACHE=os.path.abspath(f"{B}/cache"), EMU_HANG_SEC="20"); env.setdefault("EMU_WORKERS", "4"); env.setdefault("EMU_JIT_JOBS", "3")
    env.update(kv.split("=") for kv in MODES[mode].split()); t = time.time()
    try: p = subprocess.run(["timeout", "-k", "5", "240", f"{B}/{exe}", part], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT); out, rc = p.stdout.decode(errors="replace"), p.returncode
    except OSError as e: sys.exit(f"{exe}: {e}, run 'build' first")
    why = re.search(r"^\[gpuemu\] (?:ERROR|fatal|signal)[: ]*(.*)$|^ *\[FAIL\] (.*)$|^(\[kv-split\].*)$|^(.*kernel error [1-9].*)$", out, re.M)
    open(f"{M}/kvs_{exe}.{part}.{mode}.log", "w").write(out + f"\nexit {rc}\n")
    return rc, next((g for g in why.groups() if g), "") if why else "", time.time() - t


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("list", "build", "run"): print(__doc__); return 2
    sel = [m for m in MUTANTS if not sys.argv[2:] or any(fnmatch.fnmatch(m[0], p) for p in sys.argv[2:])]
    if sys.argv[1] == "list": print("\n".join(f"{m[0]:20s} {m[1]:7s} {m[2]:6s} {m[3]}" for m in sel)); return 0
    if sys.argv[1] == "build": return build(sel)
    bad = 0; missed = []
    for part, mode in sorted({(m[1], m[2]) for m in sel}):
        rc, why, dt = run(TEST, part, mode); bad += rc != 0
        print(f"unchanged            {part:7s} {mode:6s} {dt:4.0f} s  {'passes' if rc == 0 else f'FAILS: exit {rc}, {why[:200]}'}", flush=True)
    for name, part, mode, *_ in sel:
        rc, why, dt = run(f"kvs_mut_{name}", part, mode)
        if rc == 0: missed.append(name)
        print(f"{name:20s} {part:7s} {mode:6s} {dt:4.0f} s  " + (f"caught (exit {rc}): {why[:180]}" if rc else "NOT CAUGHT"), flush=True)
    print(f"\n{len(sel)} mutants, {len(sel) - len(missed)} caught, not caught: {', '.join(missed) or 'none'}")
    return 1 if bad or missed else 0


if __name__ == "__main__": sys.exit(main())
