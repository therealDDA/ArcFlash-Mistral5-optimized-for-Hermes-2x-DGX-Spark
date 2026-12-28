#!/usr/bin/env python3
"""Mutation test of the emulator: does it notice typical kernel mistakes?

Copies engine sources, puts one mistake into each copy, runs the kernels (mutants.cu) and compares with the unchanged ones.
Runs inside the dev container, from the repository root:

  ~/arcflash-m5-work/slot.sh build 3 ~/arcflash-m5-work/dev.sh . python3 tools/gpuemu/mutate.py build
  ~/arcflash-m5-work/slot.sh emu 2   ~/arcflash-m5-work/dev.sh . python3 tools/gpuemu/mutate.py run [name patterns] [-m modes] [-p 2] [--all]

"translate" instead of "run" compiles the kernels an earlier run has used, without launching anything (build work).

A mutant goes through the modes until a report names the mistake (--all: through every mode). Results that exist from an earlier run are kept
as long as the program and the translator have not changed, so an interrupted run continues where it stopped.

Every mode of the unchanged sources has to be silent. "=" means nothing noticed and the same output. A mutant counts as found by a checker when a
report names it, and as "output only" when nothing but a comparison with a reference would show it.
"""
import argparse, concurrent.futures as cf, fnmatch, os, re, signal, subprocess, sys, time

B = os.environ.get("EMU_BUILD", "build/emu"); E = os.environ.get("EMU_HOME", "tools/gpuemu"); M = f"{B}/mut"; F = "src/kernels/fitq_kernels.cu"; S = "src/kernels/sparse_mqa_kernels.cu"; R = "src/kernels/rdma_collectives.cu"
W1, W2, RED = "fitq_moe_w1_a8_imma_prefill_m64_1x8_ldsm_kernel", "fitq_moe_w2_a8_imma_prefill_m64_og10_1x8_ldsm_kernel", "fitq_moe_reduce_og10_bf16_kernel"
CH, SC, BQ4, TC2 = "fitq_moe_prefix_and_chunks_k128_kernel", "fitq_moe_scatter_group_inv_kernel", "sparse_mqa_fp8_attn_dense_bq4_kernel", "sparse_mqa_fp8_attn_tc_v2_kernel"
DS, DR = "dsa_prefill_dense_score_kernel", "dsa_prefill_dense_radix_reg_kernel"
MODES = {
    "default": "", "race": "EMU_RACE=2", "nolock": "EMU_LOCKSTEP=off", "rand": "EMU_CTA_ORDER=rand EMU_THREAD_ORDER=rand EMU_SEED=3", "init": "EMU_TRACK_INIT=1 EMU_UNINIT=error",
    "order": "EMU_ORDER=1", "streams": "EMU_STREAMS=rand", "wire": "EMU_WIRE_US=200 EMU_STREAMS=async",
}
KERNEL_MODES, RDMA_MODES, EVENT_MODES = ["default", "race", "nolock", "rand", "init"], ["default", "race", "wire", "order"], ["default", "order", "streams"]
# name, case, file, function, old text (or a list of pairs), new text[, which occurrence inside the function]
MUTANTS = [
    ("w1_last_wait",      "moe", F, W1, "else               cp_async_wait<0>();", ""),
    ("w1_wait_one_less",  "moe", F, W1, "cp_async_wait<1>();", "cp_async_wait<2>();"),
    ("w1_no_loop_sync",   "moe", F, W1, "cp_async_wait<0>();\n        __syncthreads();", "cp_async_wait<0>();"),
    ("w1_no_alias_sync",  "moe", F, W1, "writes pipe.raw[0].\n    __syncthreads();", "writes pipe.raw[0]."),
    ("w1_no_zsmem_sync",  "moe", F, W1, "overwrites pipe.\n    __syncthreads();", "overwrites pipe."),
    ("w1_no_acc_sync",    "moe", F, W1, "acc[nm][3] * sr1;\n    }\n    __syncthreads();", "acc[nm][3] * sr1;\n    }"),
    ("w1_row_bound",      "moe", F, W1, "lm < cnt; lm += 8", "lm <= cnt; lm += 8"),
    ("w1_load_bound",     "moe", F, W1, "if (tid < n_a_loads)", "if (tid <= n_a_loads)"),
    ("w1_slot_plus_one",  "moe", F, W1, "int slot_m = start + lm;", "int slot_m = start + lm + 1;"),
    ("w2_last_wait",      "moe", F, W2, "else               cp_async_wait<0>();", ""),
    ("w2_no_loop_sync",   "moe", F, W2, "cp_async_wait<0>();\n        __syncthreads();", "cp_async_wait<0>();"),
    ("w2_kb_bound",       "moe", F, W2, "n_kb          = H >> 7;", "n_kb          = (H >> 7) + 1;"),
    ("w2_wrong_row",      "moe", F, W2, "(start + a_row0)", "(start + a_row0 + 1)"),
    ("w2_no_zero_fill",   "moe", F, W2, "row = cnt + warp_id; row < 64", "row = cnt + warp_id; row < 56"),
    ("w2_issue_early",    "moe", F, W2, "if (kb + 2 < n_kb) issue_k128(kb + 2, nxt2);", "if (kb + 2 < n_kb) issue_k128(kb + 2, st);"),
    ("red_no_sync",       "moe", F, RED, "__syncthreads();", ""),
    ("red_nine_slots",    "moe", F, RED, "if (tid < 10)", "if (tid < 9)"),
    ("chunk_no_sync1",    "moe", F, CH, "__syncthreads();", ""),
    ("chunk_no_sync2",    "moe", F, CH, "__syncthreads();", "", 2),
    ("chunk_round_down",  "moe", F, CH, "(c0 + (1 << CH_SH) - 1) >> CH_SH", "(c0 + (1 << CH_SH) - 2) >> CH_SH"),
    ("chunk_full_count",  "moe", F, CH, "min(1 << CH_SH, c0 - (j << CH_SH))", "(1 << CH_SH)"),
    ("scatter_no_atomic", "moe", F, SC, "int dst = atomicAdd(&exp_cursor[e], 1);", "int dst = exp_cursor[e]; exp_cursor[e] = dst + 1;"),
    ("hist_no_atomic",    "moe", F, "fitq_moe_hist_kernel", "atomicAdd(&exp_counts[e], 1);", "exp_counts[e] += 1;"),
    ("bq4_last_wait",     "smqa", S, BQ4, "cp_async_wait_mqa<0>();", ""),
    ("bq4_wait_one_less", "smqa", S, BQ4, "cp_async_wait_mqa<1>();", "cp_async_wait_mqa<2>();"),
    ("bq4_no_end_sync",   "smqa", S, BQ4, "l0, l1, o_acc);\n        }\n        __syncthreads();", "l0, l1, o_acc);\n        }"),
    ("bq4_no_wait_sync",  "smqa", S, BQ4, "cp_async_wait_mqa<0>();\n        }\n        __syncthreads();", "cp_async_wait_mqa<0>();\n        }"),
    ("bq4_causal_bound",  "smqa", S, BQ4, "int rem = max_valid_w - k_base + 1;", "int rem = max_valid_w - k_base + 2;"),
    ("bq4_key_bound",     "smqa", S, BQ4, "n_keys_blk = block_max_pos + 1;", "n_keys_blk = block_max_pos + 2;"),
    ("bq4_flat_page",     "smqa", S, BQ4, "kv_page_row_ptr(kv_cache, page_table, pos)", "kv_page_row_ptr(kv_cache, nullptr, pos)"),
    ("tc2_alias_sync",    "smqa", S, TC2, "2 * r + 8]);\n        }\n        __syncthreads();", "2 * r + 8]);\n        }"),
    ("tc2_last_wait",     "smqa", S, TC2, "cp_async_wait_mqa<0>();", ""),
    ("tc2_no_p_sync",     "smqa", S, TC2, "__float2half(p * rel1);\n        }\n        __syncthreads();", "__float2half(p * rel1);\n        }"),
    ("tc2_no_end_sync",   "smqa", S, TC2, "o_acc[nt][3] * alpha1);\n            }\n        }\n        __syncthreads();", "o_acc[nt][3] * alpha1);\n            }\n        }"),
    ("kv_wrong_page",     "kv", S, "sparse_mqa_write_fp8_kv_strided_kernel", "kv_page_row_ptr(kv_cache, page_table, start_pos + t)", "kv_page_row_ptr(kv_cache, page_table, start_pos + t + 256)"),
    ("kv_next_row",       "kv", S, "sparse_mqa_write_fp8_kv_strided_kernel", "kv_page_row_ptr(kv_cache, page_table, start_pos + t)", "kv_page_row_ptr(kv_cache, page_table, start_pos + t + 1)"),
    ("kv_flat_page",      "kv", S, "sparse_mqa_write_fp8_kv_strided_kernel", "kv_page_row_ptr(kv_cache, page_table, start_pos + t)", "kv_page_row_ptr(kv_cache, nullptr, start_pos + t)"),
    ("dsa_last_wait",     "dsa", S, DS, "cp_async_wait_mqa<0>();", ""),
    ("dsa_no_wait_sync",  "dsa", S, DS, "cp_async_wait_mqa<0>();\n        }\n        __syncthreads();", "cp_async_wait_mqa<0>();\n        }"),
    ("dsa_no_end_sync",   "dsa", S, DS, "row1[j0] = tot[nt][2] * ks0;\n                }\n            }\n        }\n        __syncthreads();", "row1[j0] = tot[nt][2] * ks0;\n                }\n            }\n        }"),
    ("dsa_causal_bound",  "dsa", S, DS, "(start_pos + q0) : -1", "(start_pos + q0 + 1) : -1"),
    ("dsa_page_shift",    "dsa", S, DS, "resolve_phys_page(page_table, j_base >> 8)", "resolve_phys_page(page_table, j_base >> 7)"),
    ("dsa_flat_page",     "dsa", S, DS, "resolve_phys_page(page_table, j_base >> 8)", "resolve_phys_page(nullptr, j_base >> 8)"),
    ("radix_no_sum_sync", "dsa", S, DR, "warp_sum[warp] = ws;\n        __syncthreads();", "warp_sum[warp] = ws;"),
    ("radix_no_hist_sync", "dsa", S, DR, "hist[i] = 0u;\n    __syncthreads();", "hist[i] = 0u;"),
    ("radix_load_bound",  "dsa", S, DR, "(base + c < valid_len) ? float_to_ord", "(base + c <= valid_len) ? float_to_ord"),
    ("radix_len_bound",   "dsa", S, DR, "bool in_b = (base + c < valid_len);", "bool in_b = (base + c <= valid_len);"),
    ("radix_no_done_sync", "dsa", S, DR, "if (cnt_chosen <= 1u) s_done = 1u;\n            }\n        }\n        __syncthreads();", "if (cnt_chosen <= 1u) s_done = 1u;\n            }\n        }"),
    ("certify_no_sync",   "dsafar", S, "dsa_prefill_certify_topk_kernel", "if (threadIdx.x == 0) write_cnt = 0u;\n    __syncthreads();", "if (threadIdx.x == 0) write_cnt = 0u;"),
    ("post_no_fence",     "rdma", R, "rdma_post_grid", 'asm volatile("fence.acq_rel.sys;" ::: "memory");', ""),
    ("post_no_sync",      "rdma", R, "rdma_post_grid", "__syncthreads();", ""),
    ("post_relaxed",      "rdma", R, "rdma_post_grid", "rdma_st_release_sys(&f->seq, s);", 'asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(&f->seq), "l"(s) : "memory");'),
    ("post_first_cta",    "rdma", R, "rdma_post_grid", "atomicAdd(ch.arrive, 1u) == total - 1u", "atomicAdd(ch.arrive, 1u) == total - 2u"),
    ("wait_one_rail",     "rdma", R, "rdma_wait_all", "if (dual_rail) {", "if (false && dual_rail) {"),
    ("wait_no_peer",      "rdma", R, "rdma_wait_all", "while (rdma_ld_acquire_sys(&f0->seq) != s) {}", ""),
    ("wait_relaxed",      "rdma", R, "rdma_wait_all", "while (rdma_ld_acquire_sys(&f0->seq) != s) {}", "while (*(volatile const unsigned long long*)&f0->seq != s) {}"),
    ("wait_no_acquire",   "rdma", R, "rdma_wait_all", [("while (rdma_ld_acquire_sys(&f0->seq) != s) {}", "while (*(volatile const unsigned long long*)&f0->seq != s) {}"), ('asm volatile("fence.acq_rel.gpu;" ::: "memory");', "")], ""),
    ("wait_no_sync",      "rdma", R, "rdma_wait_all", '__syncthreads();\n        asm volatile("fence.acq_rel.gpu;" ::: "memory");\n    } else', 'asm volatile("fence.acq_rel.gpu;" ::: "memory");\n    } else'),
    ("finish_no_fence",   "rdma", R, "rdma_finish_grid", 'asm volatile("fence.acq_rel.gpu;" ::: "memory");', ""),
    ("finish_no_sync",    "rdma", R, "rdma_finish_grid", "__syncthreads();", ""),
    ("events_no_wait",    "events-nowait", None, None, "", ""),
    ("events_early",      "events-early", None, None, "", ""),
]

# Changes that turned out to be harmless, so nothing can notice them
HARMLESS = {
    "bq4_key_bound": "one more key is loaded, the causal mask of every query hides it",
    "tc2_alias_sync": "there is another barrier before the aliased buffer is written",
    "dsa_causal_bound": "one more score is written, inside the row's own padding, and the selection does not read it",
    "radix_len_bound": "the extra element already has the lowest key",
    "wait_relaxed": "the fence behind the loop gives the same order",
}
# Real mistakes that nothing here can see, with the reason.
BLIND = {
    "post_relaxed": "the length in front of the flag is stored with .relaxed too, and which of the two is the flag only the reader knows",
}


def body(src, func):
    """Range of the definition of func (up to the closing brace in column 0)."""
    for m in re.finditer(re.escape(func) + r"\s*\(", src):
        brace, semi = src.find("{", m.end()), src.find(";", m.end())
        if brace >= 0 and (semi < 0 or brace < semi): return m.start(), src.index("\n}\n", brace) + 3
    sys.exit(f"{func}: no definition found")


def write_sources(sel):
    os.makedirs(M, exist_ok=True)
    for name, _, path, func, old, new, *nth in sel:
        if not path: continue
        src = open(path).read(); a, b = body(src, func); text = src[a:b]; n = nth[0] if nth else 1
        for x, y in old if isinstance(old, list) else [(old, new)]:
            at = -1
            for _ in range(n):
                at = text.find(x, at + 1)
                if at < 0: sys.exit(f"{name}: text not found in {func}, the source has changed: {x!r}")
            text = text[:at] + y + text[at + len(x):]
        out = src[:a] + text + src[b:]; dst = f"{M}/{name}.cu"
        if not os.path.exists(dst) or open(dst).read() != out: open(dst, "w").write(out)


def stamp(exe): return " ".join(str(int(os.path.getmtime(f))) for f in (exe, f"{B}/libgpuemu.so", f"{E}/ptx2cpp.py", f"{E}/emu_rt.h"))


def program(name, mode):
    exe = f"{M}/{name}" if os.path.exists(f"{M}/{name}.cu") else f"{M}/orig"
    env = dict(os.environ, EMU_HOME=os.path.abspath(E), EMU_CACHE=os.path.abspath(f"{B}/cache"), EMU_JIT_JOBS="2", EMU_HANG_SEC="15", EMU_MANIFEST=os.path.abspath(f"{M}/{name}.{mode}.manifest"))
    env.setdefault("EMU_WORKERS", "4"); env.update(kv.split("=") for kv in MODES[mode].split()); return exe, env


def translate(name, case, mode):
    """Compiles the kernels an earlier run of this case has used. Launches nothing, so it is build work."""
    exe, env = program(name, mode); case = case.split("-")[0]; own = env["EMU_MANIFEST"]
    known = [f for f in [own] + [f"{M}/orig-{case}.{m}.manifest" for m in MODES] if os.path.exists(f)]
    if not known: print(f"{name}: no earlier run of case {case}"); return 0
    env.update(EMU_TRANSLATE_ONLY="1", EMU_JIT_JOBS="3", EMU_MANIFEST=known[0]); return subprocess.run([exe, case], env=env).returncode == 0


def run_one(name, case, mode, limit):
    exe, env = program(name, mode)
    t = time.time(); log = f"{M}/{name}.{mode}.log"; key = f"{stamp(exe)} {case} {MODES[mode]}"
    if os.path.exists(log):
        old = open(log).read(); m = re.search(r"\nEND (-?\d+) \[(.*)\]\n$", old)
        if m and m.group(2) == key: h = re.search(r"^RESULT (\w+)", old, re.M); return name, mode, int(m.group(1)), h and h.group(1), old, 0.0
    try: p = subprocess.run([exe, case], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit); out, rc = p.stdout.decode(errors="replace"), p.returncode
    except subprocess.TimeoutExpired as e: out, rc = (e.stdout or b"").decode(errors="replace"), 124
    open(log, "w").write(f"{out}\nEND {rc} [{key}]\n")
    h = re.search(r"^RESULT (\w+)", out, re.M)
    return name, mode, rc, h and h.group(1), out, time.time() - t


def report(out):
    """First report of the emulator, shortened."""
    m = re.search(r"^\[gpuemu\] (ERROR|fatal|signal|warning)[: ]*(.*)$", out, re.M)
    return (m.group(1), m.group(2)) if m else None


def main():
    signal.signal(signal.SIGTERM, lambda *_: os._exit(143))       # the first process of a container ignores it otherwise
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["list", "build", "translate", "run"]); ap.add_argument("names", nargs="*"); ap.add_argument("-m", "--modes", default=""); ap.add_argument("-j", type=int, default=3)
    ap.add_argument("-p", type=int, default=2); ap.add_argument("-T", type=int, default=240); ap.add_argument("--all", action="store_true"); a = ap.parse_intermixed_args()
    sel = [m for m in MUTANTS if not a.names or any(fnmatch.fnmatch(m[0], p) or m[1] == p for p in a.names)]
    if a.cmd == "list": print("\n".join(f"{m[0]:20s} {m[1]:14s} {m[3] or ''}" for m in sel)); return 0
    if a.cmd == "build":
        write_sources(sel)
        return subprocess.call(["make", f"-j{a.j}", "-f", f"{E}/emu.mk", f"EMU={E}", f"B={B}", f"TEST={E}/mutants.cu", f"{M}/orig"] + [f"{M}/{m[0]}" for m in sel if m[2]], stdout=open(f"{M}/make.log", "w"), stderr=subprocess.STDOUT)
    want = a.modes.split(",") if a.modes else None
    modes = lambda case: [m for m in (RDMA_MODES if case == "rdma" else EVENT_MODES if case.startswith("events") else KERNEL_MODES) if not want or m in want]
    cases = sorted({m[1].split("-")[0] for m in sel}); gold, bad = {}, 0
    todo = [(f"orig-{c}", c, m) for c in cases for m in modes(c)]
    if a.cmd == "translate":
        with cf.ThreadPoolExecutor(1) as ex: n = sum(ex.map(lambda j: translate(*j), todo + [(m[0], m[1], x) for m in sel for x in modes(m[1])]))
        print(f"{n} programs translated"); return 0

    def mutant(m):
        res = []
        for mode in modes(m[1]):
            r = run_one(m[0], m[1], mode, a.T); res.append(r)
            if report(r[4]) and not a.all: break
        return m, res

    with cf.ThreadPoolExecutor(a.p) as ex:
        for name, mode, rc, h, out, dt in ex.map(lambda j: run_one(*j, a.T), todo):
            c = name[5:]; gold.setdefault(c, h); r = report(out); ok = rc == 0 and h == gold[c] and h and not r; bad += not ok
            print(f"unchanged {c:8s} {mode:8s} {dt:5.0f} s  {'clean' if ok else f'NOT CLEAN: exit {rc}, hash {h}, {r}'}", flush=True)
        missed = []
        for m, res in ex.map(mutant, sel):
            line, first, wrong = [], None, False
            for _, mode, rc, h, out, dt in res:
                r = report(out); same = h == gold[m[1].split("-")[0]]
                v = "=" if rc == 0 and same and not r else "wrong output" if rc == 0 and not r else "warning" if rc == 0 else {97: "report", 98: "crash", 124: "timeout"}.get(rc, f"exit {rc}")
                if r and first is None: first = (mode, r[1])
                wrong |= v == "wrong output" or v.startswith("exit") or v == "timeout"; line.append(f"{mode}: {v}")
            if first is None: missed.append((m[0], "output only" if wrong else "harmless" if m[0] in HARMLESS else "blind spot" if m[0] in BLIND else "NOT NOTICED"))
            print(f"{m[0]:20s} {', '.join(line)}" + (f"\n{'':20s}   {first[1][:240]}" if first else f"\n{'':20s}   {(HARMLESS | BLIND)[m[0]]}" if m[0] in HARMLESS | BLIND else ""), flush=True)
    print(f"\n{len(sel)} mutants, {len(sel) - len(missed)} named by a checker. Others: " + (", ".join(f"{n} ({w})" for n, w in missed) or "none")); return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
