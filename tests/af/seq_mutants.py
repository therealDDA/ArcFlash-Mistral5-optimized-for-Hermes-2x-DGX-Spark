#!/usr/bin/env python3
"""Would the tests of the sequence trunk notice a mistake? One mistake per copy of the source, then tests/af/seq_trunk.cu or seq_collectives.cu.

Runs inside the dev container, from the repository root, after both tests have been built with tools/gpuemu/run.sh -B -t ...:

  slot.sh build 3 tools/gpuemu/run.sh -x python3 tests/af/seq_mutants.py build [name patterns]
  slot.sh emu 2   tools/gpuemu/run.sh -x python3 tests/af/seq_mutants.py run   [name patterns]

"run" starts with the unchanged program, which has to pass. A mutant is caught when the test fails or a checker of the emulator reports it.
Results are kept in build/emu/mut, so an interrupted run goes on where it stopped. A run that takes longer than SEQ_MUT_SEC (1800) says nothing
about the mutant: it counts as not run and is not kept.
"""
import fnmatch, os, re, signal, subprocess, sys, time

B = os.environ.get("EMU_BUILD", "build/emu"); M = f"{B}/mut"
T, C = "src/af/seq_trunk.cu", "src/kernels/rdma_collectives.cu"
TRUNK = ("seq_trunk", ["--T", "2303", "--B", "2304", "--quick", "--stripes", "1,2"], {"EMU_ORDER": "1", "EMU_ON_ERROR": "abort"})
APART = ("seq_trunk", TRUNK[1] + ["--variants", "2:0"], {**TRUNK[2], "AF_FITQ_WS_LAZY": "1"})   # AF_RDMA_PRIO=2, the projections off the main stream
AHEAD = ("seq_trunk", ["--T", "2303", "--B", "2304", "--quick", "--stripes", "1,1", "--variants", "0:1"], TRUNK[2])      # AF_SEQ_FFN_AHEAD=1, four units
COLL = ("seq_collectives", ["--only", "1290,1291"], {"EMU_ORDER": "1", "EMU_ON_ERROR": "abort"})
RACE = ("seq_collectives", ["--only", "1290,1291"], {"EMU_RACE": "2", "EMU_WIRE_US": "200", "EMU_STREAMS": "async", "EMU_ON_ERROR": "abort"})
A8 = "void launch_rdma_allreduce_bf16_rs_ag_wide_a8("
# name, file, test, old text, new text[, text after which the search starts]
MUTANTS = [
    ("experts_before_routing", T, TRUNK, "wait(st.moe, short_all_);", ""),
    ("experts_during_smqa",    T, TRUNK, "wait(st.moe, mixed_);\n            deferred", "deferred"),
    ("reduce_during_mixer",    T, TRUNK, "wait(st.rdma, mixed_);", ""),
    ("latents_before_experts", T, TRUNK, "wait(st.rdma, experts_);", ""),
    ("ffn_slot_during_mixer",  T, TRUNK, "wait(st.moe, mixed_);\n            const uint4", "const uint4"),
    ("ffn_one_stripe_early",   T, TRUNK, "sp.unit_stripe0(next_ffn) + sp.unit_n_stripes(next_ffn) - 1)]);", "sp.unit_stripe0(next_ffn))]);"),
    ("up_before_latents",      T, TRUNK, "wait(st.moe, latent_);", ";"),
    ("ahead_up_before_latents", T, AHEAD, "wait(st.moe, latent_);", ";"),
    ("ahead_ffn_rows_early",   T, AHEAD, "sp.unit_stripe0(next_ffn) + sp.unit_n_stripes(next_ffn) - 1)]);", "s0 + ns - 1)]);"),
    ("ahead_ffn_late",         T, AHEAD, "next_ffn <= std::max(u, ahead);", "next_ffn <= std::max(u - 1, ahead);"),
    ("ahead_ffn_missing",      T, AHEAD, "next_ffn <= std::max(u, ahead);", "next_ffn <= ahead;"),
    ("ahead_ffn_wrong_unit",   T, AHEAD, "b_.shared_out + f * d, sp.unit_rows(next_ffn)", "y, sp.unit_rows(next_ffn)"),
    ("reduce_during_ffn",      T, TRUNK, "wait(st.rdma, y_[static_cast<size_t>(u)]);", ""),
    ("projection_first_stripe", T, TRUNK, "wait(ps, n_[static_cast<size_t>(s)]);", "wait(ps, n_[0]);"),
    ("smqa_first_stripe",      T, TRUNK, "wait(ps, n_[static_cast<size_t>(s)]);", "wait(ps, n_[0]);", "const SparseMqaLayerWeights& q"),
    ("gather_db_early",        T, TRUNK, "wait(st.rdma, db_);", ""),
    ("mixer_before_db",        T, TRUNK, "wait(st.main, db_all_);", ""),
    ("gather_routing_early",   T, TRUNK, "wait(st.rdma, short_);", ""),
    ("router_first_stripe",    T, TRUNK, "wait(st.moe, n_[static_cast<size_t>(last_stripe)]);", "wait(st.moe, n_[0]);"),
    ("no_join",                T, TRUNK, "wait(st.main, done_);", ""),
    ("other_half_of_up",       T, TRUNK, "ch.rank * (L / SEQ_TRUNK_WORLD), L / SEQ_TRUNK_WORLD, st.moe);", "(1 - ch.rank) * (L / SEQ_TRUNK_WORLD), L / SEQ_TRUNK_WORLD, st.moe);"),
    ("owned_rows_overlap",     T, TRUNK, "own_a_      = b.normed_b + own * D;", "own_a_      = b.normed_b + (own - 128) * D;"),
    ("down_in_ffn_slot",       T, TRUNK, "slot(slots_.down)", "slot(slots_.w2)"),
    ("next_in_down_slot",      T, TRUNK, "slot(slots_.next)", "slot(slots_.down)"),
    ("last_ffn_in_moe_inter",  T, TRUNK, "uint8_t* base = nb == nullptr ? dq :", "uint8_t* base = false ? dq :"),
    ("unit_offset",            T, TRUNK, "o = r / SEQ_TRUNK_WORLD;", "o = r / (2 * SEQ_TRUNK_WORLD);"),
    ("apart_before_expansion", T, APART, "if (apart) wait(ps, expanded_);", ""),
    ("apart_first_stripe",     T, APART, "wait(ps, n_[static_cast<size_t>(s)]);", "wait(ps, n_[0]);"),
    ("apart_smqa_first_stripe", T, APART, "wait(ps, n_[static_cast<size_t>(s)]);", "wait(ps, n_[0]);", "const SparseMqaLayerWeights& q"),
    ("apart_decay_early",      T, APART, "if (apart) wait(st.main, n_[static_cast<size_t>(s)]);", ""),
    ("apart_mixer_early",      T, APART, "wait(st.main, projected_);", ""),
    ("apart_smqa_on_proj",     T, APART, "? st.proj : st.moe;", "? st.proj : st.proj;"),
    ("train_event_early",      C, COLL, "mark_train(r1 + macro, false);", "mark_train(r1 + 3 * macro, false);", A8),
    ("train_event_odd_early",  C, COLL, "row_off   += macro;\n        owned_off += 128;\n        mark_train(row_off, false);", "row_off   += macro;\n        owned_off += 128;\n        mark_train(row_off + macro, false);", A8),
    ("gather_one_rail",        C, RACE, "ch, boff + 2u, dual_rail_ag);", "ch, boff + 2u, 0);", A8),
    ("four_rank_offset",       C, COLL, "const int r0 = p * 2 * macro, r1 = r0 + macro;", "const int r0 = p * 2 * macro, r1 = r0 + (macro == 256 ? 128 : macro);", A8),
]
# Mistakes that no test here can see, with the reason.
BLIND = {}


def build(sel):
    os.makedirs(M, exist_ok=True)
    for name, path, _, old, new, *after in sel:
        src = open(path).read(); at = src.find(old, src.index(after[0]) if after else 0); dst = f"{M}/seq_{name}.cu"
        if at < 0: sys.exit(f"{name}: text not found, the source has changed")
        out = src[:at] + new + src[at + len(old):]
        if not os.path.exists(dst) or open(dst).read() != out: open(dst, "w").write(out)
    with open(f"{M}/seq_make.log", "w") as log:
        call = lambda c: subprocess.call(c, stdout=log, stderr=subprocess.STDOUT)
        rc = call(["make", "-j3", "-f", "tools/gpuemu/emu.mk", f"B={B}", f"{B}/libengine.a"] + [f"{M}/seq_{m[0]}.o" for m in sel])
        for name, _, spec, *_ in sel:   # the changed object comes first, so that the archive does not provide it
            rc = rc or call(["g++", "-o", f"{M}/seq_{name}", f"{B}/t_{spec[0]}.o", f"{M}/seq_{name}.o", f"{B}/libengine.a", f"-L{B}", "-lgpuemu", "-Wl,-rpath,$ORIGIN/..", "-pthread", "-lrt", "-ldl"])
    print(f"{len(sel)} programs built" if rc == 0 else f"build failed, see {M}/seq_make.log"); return rc


def run_one(name, exe, spec):
    test, args, extra = spec; log = f"{M}/seq_{name}.log"; key = f"{os.path.getmtime(exe):.0f} {args} {sorted(extra.items())}"
    if os.path.exists(log):
        old = open(log).read(); m = re.search(r"\nEND (-?\d+) (\d+) s \[(.*)\]\n$", old)
        if m and m.group(3) == key and m.group(1) != "124": return int(m.group(1)), old, int(m.group(2))
    env = dict(os.environ, EMU_HOME=os.path.abspath("tools/gpuemu"), EMU_JIT_JOBS="2", EMU_HANG_SEC="30", **extra); env.setdefault("EMU_CACHE", os.path.abspath(f"{B}/cache")); env.setdefault("EMU_WORKERS", "4")
    t = time.time()
    p = subprocess.Popen([exe] + args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    try: out = p.communicate(timeout=int(os.environ.get("SEQ_MUT_SEC", "1800")))[0]; rc = p.returncode
    except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); out = p.communicate()[0]; rc = 124      # both ranks
    out = out.decode(errors="replace")
    dt = int(time.time() - t)
    if rc not in (-9, 124): open(log, "w").write(f"{out}\nEND {rc} {dt} s [{key}]\n")     # killed by the memory limit counts as not run
    return rc, out, dt


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("list", "build", "run"): sys.exit(__doc__)
    sel = [m for m in MUTANTS if len(sys.argv) == 2 or any(fnmatch.fnmatch(m[0], p) for p in sys.argv[2:])]
    if sys.argv[1] == "list": print("\n".join(f"{m[0]:26s} {m[2][0]}" for m in sel)); return 0
    if sys.argv[1] == "build": return build(sel)
    for i, spec in enumerate(s for s in (TRUNK, APART, AHEAD, COLL, RACE) if any(m[2] is s for m in sel)):
        rc, out, dt = run_one(f"unchanged_{i}_{spec[0]}", f"{B}/{spec[0]}", spec); print(f"unchanged {spec[0]} {spec[2]}: exit {rc}, {dt} s", flush=True)
        if rc: print("\n".join(out.splitlines()[-15:])); return 1
    missed = []
    for name, _, spec, *_ in sel:
        rc, out, dt = run_one(name, f"{M}/seq_{name}", spec)
        first = re.search(r"^(\[gpuemu\] (?:ERROR|fatal|signal|warning).*|  \[FAIL\].*|.*no order between.*)$", out, re.M)
        by = "not run, out of memory" if rc == -9 else "not run, too slow" if rc == 124 else "NOT CAUGHT" if rc == 0 else "checker" if first and "gpuemu" in first.group(1) or rc == 97 else "comparison" if first else f"exit {rc}"
        if rc in (0, -9, 124): missed.append(name)
        print(f"{name:26s} {by} ({dt} s)" + (f"\n{'':8s}{first.group(1)[:260]}" if first else "") + (f"\n{'':8s}{BLIND[name]}" if name in BLIND else ""), flush=True)
    print(f"\n{len(sel) - len(missed)} of {len(sel)} mistakes caught" + (f", not: {', '.join(missed)}" if missed else "")); return 1 if set(missed) - set(BLIND) else 0


if __name__ == "__main__": sys.exit(main())
