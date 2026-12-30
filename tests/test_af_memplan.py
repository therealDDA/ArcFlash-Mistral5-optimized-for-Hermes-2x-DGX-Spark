"""Tests of tools/memplan.py. Run with pytest or directly: python3 -I tests/test_af_memplan.py"""
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "memplan.py")
spec = importlib.util.spec_from_file_location("memplan", TOOL)
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)

GiB, MiB = 1 << 30, 1 << 20
BIG = ["AF_POOL_TOKENS=4194304", "AF_KV_SPLIT=2", "AF_SLOTS=8", "AF_RESERVE_GIB=4"]
MEM = ["AF_MEM_DEBT=1", "AF_SCRATCH_ARENA=1", "AF_FITQ_WS_LAZY=1", "AF_VISION_ARENA_ALIAS=1", "AF_VISION_COMPACT=1", "AF_IMG_EMBED_WINDOW=1"]
STREAM = ["AF_VISION_RESIDENCY=stream"]


def tool(*args, sets=(), env=None):
    cmd = [sys.executable, "-I", TOOL, *args]
    for s in sets:
        cmd += ["--set", s]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)


def plan(*sets, args=()):
    r = tool("--json", *args, sets=sets)
    assert r.returncode in (0, 3), r.stderr
    d = json.loads(r.stdout)
    assert (r.returncode == 0) == d["fits"] == (not d["errors"])
    return d


def test_published_sizes():
    T, _ = mp.load_tensors()
    w = [mp.weights(T, r, mp.DEFAULTS)[0].total() / GiB for r in (0, 1)]
    assert abs(w[0] - 85.278) < 0.001 and abs(w[1] - 88.110) < 0.001
    assert tool("--self-check").returncode == 0


def test_targets_fit_on_both_ranks():
    for chunk in (16384, 24576, 32768):
        d = plan(*BIG, *MEM, *STREAM, f"AF_CHUNK={chunk}")
        assert d["fits"], (chunk, d["errors"])
        assert all(p["steady"] >= 4 * GiB and p["transient"] >= 2 * GiB for p in d["ranks"])
    assert plan(*BIG, *MEM, *STREAM, "AF_CHUNK=32768", "AF_SLOTS=16")["fits"]
    # room for the runtime switches as well
    assert plan(*BIG, *MEM, *STREAM, "AF_CHUNK=32768", "AF_SCRATCH_ARENA=2")["fits"]
    # without the memory work 32K does not fit
    assert not plan(*BIG, "AF_MEM_DEBT=1", "AF_CHUNK=32768")["fits"]


def test_split_presets_keep_headroom():
    tensors, _ = mp.load_tensors()
    for name in ("turbo", "agents", "quality"):
        args = ("--preset", os.path.join(ROOT, "arcflash", "presets", name + ".conf"))
        d = plan("AF_MEMGUARD_GIB=3", args=args)
        assert d["fits"] and len(d["ranks"]) == 2, (name, d["errors"])
        for r in d["ranks"]:
            assert r["transient"] >= 5 * GiB, (name, r["rank"])
            # Even with ample RAM the engine caps Option C at 1200 MiB.
            candidates = mp.weights(tensors, r["rank"], d["config"])[1]
            assert r["shadows"] == mp.admit(100 * GiB, candidates, d["config"]), (name, r["rank"])
        # Stress the admission policy with an extra 2.7 GiB of unmodeled use.
        tight = plan("AF_MEMGUARD_GIB=3", args=(*args, "--residual-gib", "7"))
        assert tight["fits"], (name, tight["errors"])
        a, b = tight["ranks"]
        assert a["shadows"] == b["shadows"] and a["shadows"]["optc"] < d["ranks"][0]["shadows"]["optc"], name


def test_decode_fq3p5():
    T, _ = mp.load_tensors()
    assert "fq3p5" not in mp.weights(T, 0, mp.DEFAULTS)[1]
    for mode, total in ((1, 2502860800), (2, 3034243072)):
        cfg = dict(mp.DEFAULTS, AF_DECODE_FQ3P5_SHADOW=mode, NC_PREFILL_BF16_SHADOW=0,
                   NC_FITQ2_PCA_U8_SHADOW=0, NC_FITQ2_OPTC_SHADOW=0)
        sh = mp.weights(T, 0, cfg)[1]
        reserve = int(cfg["AF_RESERVE_GIB"] * GiB)
        assert sum(sh["fq3p5"]) == total
        assert mp.admit(reserve + total, sh, cfg) == {"fq3p5": total}
        assert mp.admit(reserve + 41084928, sh, cfg) == ({"fq3p5": 41084928} if mode == 1 else {})
        key = f"AF_DECODE_FQ3P5_SHADOW={mode}"
        d = plan(key, args=("--idle-gib", "140,135"))
        assert d["fits"] and all(p["debt"] and p["shadows"]["fq3p5"] == total for p in d["ranks"])
        tight = plan(*BIG, key)
        assert tight["ranks"][0]["shadows"] == tight["ranks"][1]["shadows"]
        if mode == 2:
            assert not tight["fits"] and any("all decode copies" in e for e in tight["errors"])
    assert not plan("AF_DECODE_FQ3P5_SHADOW=3")["fits"]


def test_mtp_mxfp4():
    T, _ = mp.load_tensors()
    for rank in (0, 1):
        for steps in (0, 3):
            cfg = dict(mp.DEFAULTS, AF_MTP=steps)
            old, optional = mp.weights(T, rank, cfg)
            new, new_optional = mp.weights(T, rank, dict(cfg, AF_MTP_MXFP4=1))
            expected = 64339968 if steps else 0
            assert new.by().get("mtp_draft_mxfp4", 0) == new.total() - old.total() == expected
            assert optional == new_optional


def test_qp_smqa_slices():
    T, _ = mp.load_tensors()
    for rank in (0, 1):
        base = dict(mp.DEFAULTS, AF_TP2_SEQ_TRUNK=1)
        old, old_shadows = mp.weights(T, rank, base)
        new, new_shadows = mp.weights(T, rank, dict(base, AF_QP_SMQA=1))
        # Twelve missing WQ / WO pairs, with independent scales and signs.
        assert new.total() - old.total() == 12 * (2 * 4096 * 5632 * 5 // 8 + 4 * (4096 + 5632) + 2 * (4096 + 5632) // 8)
        assert old_shadows == new_shadows


def test_owner_ffn_slices():
    T, _ = mp.load_tensors()
    for rank in (0, 1):
        base = dict(mp.DEFAULTS, AF_TP2_SEQ_TRUNK=1)
        old, old_shadows = mp.weights(T, rank, base)
        new, new_shadows = mp.weights(T, rank, dict(base, AF_OWNER_FFN=1))
        # 36 blocks with experts: the other half of W1 and W2 in 5 bit codes, with row scales and sign vectors. 867.6 MiB.
        extra = 36 * (2 * 3584 * 5632 * 5 // 8 + 4 * (3584 + 5632) + 2 * (3584 + 5632) // 8)
        assert extra == 909739008
        assert new.total() - old.total() == new.by()["owner_ffn_peer"] == extra
        assert old_shadows == new_shadows   # the plan never pays for it with an optional copy


def test_upstream_fits_and_has_no_arena():
    d = plan()
    assert d["fits"] and all(p["arena"] is None for p in d["ranks"])
    assert abs(d["ranks"][0]["steady"] / GiB - 8.89) < 0.02 and abs(d["ranks"][1]["steady"] / GiB - 6.65) < 0.02


def test_refusals():
    cases = {
        "AF_KV_SPLIT=1": "1 is not supported",
        "AF_KV_ATTIC=2": "AF_KV_ATTIC must be 0 or 1",
        "AF_POOL_TOKENS=1638401": "multiple of 256",
        "AF_POOL_TOKENS=2097408": "need AF_KV_SPLIT=2",
        "AF_POOL_TOKENS=524288": "smaller than one full context",
        "AF_CTX=2097152": "1,048,576",
        "AF_CHUNK=16385": "AF_CHUNK",
        "AF_CHUNK=65536": "AF_CHUNK",
        "AF_QP_SMQA=1": "needs AF_TP2_SEQ_TRUNK=1",
        "AF_MTP_MXFP4=2": "AF_MTP_MXFP4 must be 0 or 1",
        "AF_QP_SMQA=2": "AF_QP_SMQA must be 0 or 1",
        "AF_OWNER_FFN=1": "needs AF_TP2_SEQ_TRUNK=1",
        "AF_OWNER_FFN=2": "AF_OWNER_FFN must be 0 or 1",
        "AF_ARENA_QB_SLIM=1": "needs AF_SCRATCH_ARENA=1",
        "AF_ARENA_QB_SLIM=2": "AF_ARENA_QB_SLIM must be 0 or 1",
        "AF_ARENA_SEQ_SLIM=1": "needs AF_SCRATCH_ARENA=1",
        "AF_ARENA_SEQ_SLIM=2": "AF_ARENA_SEQ_SLIM must be 0 or 1",
        "AF_MOE_WAVE_ACCUM=1": "needs AF_ARENA_QB_SLIM=1",
        "AF_MOE_WAVE_ACCUM=2": "AF_MOE_WAVE_ACCUM must be 0 or 1",
        "AF_SLOTS=33": "AF_SLOTS",
        "AF_VISION_ARENA_ALIAS=1": "needs AF_SCRATCH_ARENA",
        "AF_VISION_RESIDENCY=disk": "resident, cached or stream",
        "AF_SHADOW_ORDER=u8,u8,optc": "once each",
        "AF_SHADOW_RECHECK=1": "needs AF_SHADOW_SYMMETRIC=1",
        "AF_RESERVE_GIB=1": "2 to 64",
    }
    for s, text in cases.items():
        r = tool("--json", sets=[s])
        d = json.loads(r.stdout)
        assert r.returncode == 3 and any(text in e for e in d["errors"]), (s, d["errors"])
        r = tool(sets=[s])
        assert r.returncode == 3 and "REFUSED" in r.stdout
    d = plan("AF_KV_SPLIT=2", "AF_SCRATCH_ARENA=1", "AF_KV_SPLIT_SCRATCH=moe")
    assert any("moe" in e for e in d["errors"])
    assert any("AF_VISION_STATUS" in e for e in plan("AF_VISION_RESIDENCY=stream", "AF_VISION_STATUS=0")["errors"])
    d = plan(*BIG, "AF_MEM_DEBT=1", args=("--idle-gib", "118.9,100"))
    assert d["errors"] and all(e.startswith("rank 1") for e in d["errors"])


def test_input_errors():
    for args, sets in ((("--preset", "turbo"), ()), ((), ("AF_SLOTS=x",)), ((), ("slot=4",)), ((), ("AF_SLOTS",)), (("--idle-gib", "a"), ()),
                       (("--idle-gib", "nan"), ()), (("--model-dir", "/nonexistent"), ()), (("--layout",), ()), (("--tensors", TOOL), ())):
        r = tool(*args, sets=sets)
        assert r.returncode == 1 and r.stderr.startswith("memplan: ") and "Traceback" not in r.stderr, (args, sets, r)


def test_admission_order_and_debt():
    T, _ = mp.load_tensors()
    sh = mp.weights(T, 0, mp.DEFAULTS)[1]
    cfg = dict(mp.DEFAULTS)
    room = int(5 * GiB) + 800 * MiB
    assert mp.admit(room, sh, cfg).get("u8") is None and mp.admit(room, sh, cfg)["bf16"] == sum(sh["bf16"])
    cfg["AF_SHADOW_ORDER"] = "u8,bf16,optc"
    assert mp.admit(room, sh, cfg)["u8"] == 704 * MiB
    assert sum(mp.admit(100 * GiB, sh, cfg).values()) <= sum(sh["bf16"]) + sum(sh["u8"]) + 1200 * MiB
    # with the debt charged first, the reserve holds after everything has been allocated
    d = plan(*BIG, "AF_MEM_DEBT=1")
    assert all(p["steady"] >= 4 * GiB for p in d["ranks"])
    d = plan(*BIG)
    assert d["fits"] and d["ranks"][1]["steady"] < 4 * GiB and "AF_MEM_DEBT=1" in d["notes"][0]
    p = plan(*BIG, "AF_MEM_DEBT=1", "AF_SHADOW_SYMMETRIC=1")["ranks"]
    assert p[0]["shadows"] == p[1]["shadows"]
    again = plan(*BIG, "AF_MEM_DEBT=1", "AF_SHADOW_SYMMETRIC=1", "AF_SHADOW_RECHECK=1")["ranks"]
    assert again == p  # A static plan has no intervening change in free memory.


def test_presets_as_arguments():
    with tempfile.TemporaryDirectory() as t:
        open(os.path.join(t, "base.conf"), "w").write("@about x\nAF_POOL_TOKENS=4194304  # comment\nAF_KV_SPLIT=2\nAF_SLOTS=8\n?AF_MEM_DEBT=1\n")
        open(os.path.join(t, "big.conf"), "w").write("@include base\n@forbid DECODE_NUM\nAF_SLOTS=16\nAF_RESERVE_GIB=4\nAF_MOE_M128=2\n")
        open(os.path.join(t, "loop.conf"), "w").write("@include loop\n")
        d = plan(args=("--presets", t, "--preset", "big"))
        c = d["config"]
        assert (c["AF_POOL_TOKENS"], c["AF_SLOTS"], c["AF_MEM_DEBT"], c["AF_RESERVE_GIB"]) == (4194304, 16, 1, 4.0)
        assert plan("AF_MOE_M128=2", "AF_KV_SPLIT=0")["notes"] == ["AF_MOE_M128 has no effect on this plan"]
        assert plan("AF_SLOTS=2", args=("--preset", os.path.join(t, "big.conf")))["config"]["AF_SLOTS"] == 2
        r = tool("--presets", t, "--preset", "loop")
        assert r.returncode == 1 and "includes itself" in r.stderr
        r = tool("--presets", t, "--preset", "../big")
        assert r.returncode == 1
        os.remove(os.path.join(t, "loop.conf"))
        r = tool("--presets", t, "--matrix")
        assert r.returncode in (0, 3) and len(r.stdout.splitlines()) == 3
    env = dict(os.environ, NC_KV_POOL_PAGES="8192", AF_SLOTS="6")
    c = json.loads(tool("--json", "--env", sets=["AF_SLOTS=7"], env=env).stdout)["config"]
    assert c["AF_POOL_TOKENS"] == 2097152 and c["AF_SLOTS"] == 7
    # the names used by the launcher's first version
    assert plan("pool_tokens=4194304", "kv_split=2", "arena=1", "lazy_ws=1", "reserve_gib=4")["config"]["AF_SCRATCH_ARENA"] == 1


def test_headers_from_files():
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "model-1.safetensors")
        hdr = json.dumps({"__metadata__": {"a": "b"}, "x": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
        good = struct.pack("<Q", len(hdr)) + hdr + b"\0" * 8
        open(p, "wb").write(good)
        assert mp.headers_from_model(t) == {"x": ("BF16", (2, 2), 8)}
        for bad in (good[:-1], good[:4], struct.pack("<Q", 1 << 40) + hdr, struct.pack("<Q", 0) + hdr):
            open(p, "wb").write(bad)
            try:
                mp.headers_from_model(t)
                raise AssertionError("damaged file accepted")
            except mp.PlanError:
                pass
        open(p, "wb").write(good)
        r = tool("--model-dir", t)
        assert r.returncode == 1 and "missing" in r.stderr


def test_header_table_round_trip():
    T, _ = mp.load_tensors()
    assert mp.expand_table(mp.compact_table(T)) == T


def test_compare_and_calibration():
    d = plan(*BIG, *MEM)
    with tempfile.TemporaryDirectory() as t:
        log, cal = os.path.join(t, "log"), os.path.join(t, "cal")

        def write(change):
            with open(log, "w") as f:
                f.write("noise\n")
                for p in d["ranks"]:
                    items = {k: v for k, v in p["items"].items() if k not in ("residual", "http")}
                    items["scratch"] += change
                    ready = 118 * GiB - sum(items.values()) - 5 * GiB
                    f.write("[af-mem] " + json.dumps({"rank": p["rank"], "when": "ready", "items": items,
                                                      "avail": {"start": 118 * GiB, "ready": ready}}) + "\n")
        write(0)
        r = tool("--compare", log, "--save-calib", cal, sets=BIG + MEM)
        assert r.returncode == 0, r.stdout + r.stderr
        assert json.load(open(cal))["residual_gib"] == [5.0, 5.0]
        assert plan(*BIG, *MEM, args=("--calib", cal))["residual_gib"] == [5.3, 5.3]
        write(65 * MiB)
        r = tool("--compare", log, sets=BIG + MEM)
        assert r.returncode == 1 and r.stdout.count("drifted") == 2
        open(log, "w").write("[af-mem] {broken\n")
        assert tool("--compare", log, sets=BIG).returncode == 1


def test_more_costs_more():
    def need(*s):
        return [p["need"] for p in plan(*BIG, *MEM, *s)["ranks"]]
    base = need()
    for s in ("AF_CHUNK=24576", "AF_SLOTS=9", "AF_PREFIX_ENTRIES=17", "AF_SCRATCH_ARENA=2", "AF_POOL_TOKENS=4194816"):
        assert all(b > a for a, b in zip(base, need(s))), s
    assert need(*STREAM)[1] < base[1] - 2900 * MiB


def test_same_layouts_as_the_engine():
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        print("no C++ compiler, planner comparison skipped")
        return
    table = mp.read_arena_def()
    with tempfile.TemporaryDirectory() as t:
        exe = os.path.join(t, "dump")
        subprocess.run([cxx, "-std=c++17", "-O2", "-I" + os.path.join(ROOT, "include"), os.path.join(ROOT, "src/af/af_scratch_arena.cpp"),
                        os.path.join(ROOT, "tests/test_af_scratch_arena.cpp"), "-o", exe], check=True)
        lines = subprocess.run([exe, "--dump"], capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(lines) == 3072
    step = 1 if os.environ.get("AF_TEST_FULL") else 59
    ext = {"idx_scores": 32 * 1048576 * 4, "kvs_hist": mp.hist_bytes(1048576), "vision_work": 931649000}
    for line in lines[::step]:
        B, f, guard, total, floor, *off = map(int, line.split())
        a = mp.Arena(table, B, f, ext, guard)
        assert (a.total, a.floor) == (total, floor) and [a.off[n] for n in a.names] == off, (B, f, guard)


def test_same_switches_as_the_engine():
    """The settings that leave the pipelined prefill path: AF_ASWITCH in the arena table, which the engine reads"""
    with open(os.path.join(ROOT, "include", "af_arena.def")) as f:
        assert re.findall(r"^AF_ASWITCH\((\w+)\)", f.read(), re.M) == mp.SWITCHES


def test_same_plan_as_the_engine():
    """src/af/af_mem.cpp has the same arithmetic. Byte for byte, except the weights, which the engine adds up from the headers."""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        print("no C++ compiler, plan comparison skipped")
        return
    names = dict(AF_CHUNK="chunk", AF_SLOTS="slots", AF_CTX="ctx", AF_PREFIX_ENTRIES="prefix", AF_MTP="mtp", AF_MTP_MXFP4="mtp_mxfp4", AF_KV_SPLIT="split", PLAN_PCA="pca",
                 AF_SCRATCH_ARENA="arena", AF_ARENA_QB_SLIM="arena_slim", AF_ARENA_SEQ_SLIM="arena_seq_slim", AF_MOE_WAVE_ACCUM="moe_wave_accum", AF_SCRATCH_CANARY="canary", AF_MOE_EARLY="early", AF_TP2_SEQ_TRUNK="seq", AF_QP_SMQA="qp", AF_OWNER_FFN="owner", AF_PREFILL_YIELD="yield",
                 AF_FITQ_WS_LAZY="lazy", PLAN_VISION="vision", NC_FITQ2_TP2_VISION_RANK1="vision_rank", AF_VISION_COMPACT="compact",
                 AF_VISION_ARENA_ALIAS="alias", AF_MEM_DEBT_MIB="debt", AF_PF_CURSOR_TP2="cursor", PLAN_FFN_FULL="ffn_full",
                 AF_WIN3_PIPE="win3", AF_KV_ATTIC="attic", AF_KV_SPLIT_UNION_TOKENS="union_tokens")
    T, _ = mp.load_tensors()
    table = mp.read_arena_def()
    tensors = "".join(f"{n} {nb} {sh[0] * (16 if n.endswith('.streams') else 1)} {512 if '.experts.0.' in n else 1}\n" for n, (_, sh, nb) in T.items())
    big = ["AF_POOL_TOKENS=4194304", "AF_KV_SPLIT=2", "AF_SLOTS=8", "AF_SCRATCH_ARENA=1", "AF_FITQ_WS_LAZY=1", "AF_VISION_COMPACT=1"]
    cases = [[], ["AF_CHUNK=2048"], ["AF_CHUNK=32768", "AF_MTP=0"], ["AF_CHUNK=24576", "AF_KV_SPLIT=2", "AF_CTX=262144"], ["NC_FITQ2_TP2_VISION_RANK1=0", "PLAN_PCA=0"],
             big, big + ["AF_VISION_ARENA_ALIAS=1", "AF_CHUNK=32768"], big + ["AF_VISION_ARENA_ALIAS=1", "AF_VISION_RESIDENCY=stream", "AF_CHUNK=24576"],
             big + ["AF_VISION_RESIDENCY=cached", "AF_SCRATCH_ARENA=2", "AF_SCRATCH_CANARY=1"], big + ["AF_TP2_SEQ_TRUNK=1", "AF_MOE_EARLY=1", "AF_MEM_DEBT_MIB=300"],
             ["PLAN_VISION=0", "AF_SCRATCH_ARENA=1", "AF_PREFILL_YIELD=1", "AF_SLOTS=16", "AF_PREFIX_ENTRIES=40"], ["AF_PF_CURSOR_TP2=1", "AF_TP2_SEQ_TRUNK=1"],
             big + ["AF_MTP_MXFP4=1"], ["AF_MTP_MXFP4=1", "AF_MTP=0"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_QP_SMQA=1", "AF_CHUNK=32768"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_OWNER_FFN=1"], big + ["AF_TP2_SEQ_TRUNK=1", "AF_QP_SMQA=1", "AF_OWNER_FFN=1", "AF_KV_ATTIC=1", "AF_CHUNK=32768"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_ARENA_QB_SLIM=1", "AF_CHUNK=32768"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_ARENA_QB_SLIM=1", "AF_MOE_WAVE_ACCUM=1", "AF_CHUNK=32768"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_ARENA_QB_SLIM=1", "AF_MOE_WAVE_ACCUM=1", "AF_KV_ATTIC=1", "AF_CHUNK=26624"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_ARENA_QB_SLIM=1", "AF_MOE_WAVE_ACCUM=1", "AF_SCRATCH_ARENA=2", "AF_SCRATCH_CANARY=1", "AF_CHUNK=16384"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_ARENA_QB_SLIM=1", "AF_OWNER_FFN=1", "AF_KV_ATTIC=1", "AF_CHUNK=32768"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_ARENA_QB_SLIM=1", "AF_SCRATCH_ARENA=2", "AF_SCRATCH_CANARY=1", "AF_CHUNK=24576"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_QP_SMQA=1", "AF_ARENA_QB_SLIM=1", "AF_ARENA_SEQ_SLIM=1", "AF_OWNER_FFN=1", "AF_KV_ATTIC=1", "AF_CHUNK=26624"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_QP_SMQA=1", "AF_ARENA_QB_SLIM=1", "AF_ARENA_SEQ_SLIM=1", "AF_MOE_WAVE_ACCUM=1", "AF_OWNER_FFN=1", "AF_KV_ATTIC=1", "AF_CHUNK=26624"],
             big + ["AF_TP2_SEQ_TRUNK=1", "AF_QP_SMQA=1", "AF_ARENA_QB_SLIM=1", "AF_ARENA_SEQ_SLIM=1", "AF_SCRATCH_ARENA=2", "AF_SCRATCH_CANARY=1", "AF_CHUNK=32768"],
             big + ["AF_PF_CURSOR_TP2=1", "NC_PREFILL_P2B_PIPE=0"], big + ["NC_FITQ2_MOE_K128=0", "AF_FFN_ROWS_FIX=0"],
             big + ["AF_SESSION_DISK=1"], ["AF_SESSION_DISK=1", "AF_SESSION_STAGING_MIB=75"], ["AF_SESSION_STAGING_MIB=256"],
             ["AF_WIN3_PIPE=12"], big + ["AF_WIN3_PIPE=16", "AF_TP2_SEQ_TRUNK=1", "AF_MEM_DEBT_MIB=300"]]
    with tempfile.TemporaryDirectory() as t:
        exe = os.path.join(t, "plan")
        subprocess.run([cxx, "-std=c++17", "-O2", "-I" + os.path.join(ROOT, "include")] + [os.path.join(ROOT, "src/af", f) for f in ("af_scratch_arena.cpp", "af_mem.cpp", "af_knobs.cpp")]
                       + [os.path.join(ROOT, "tests/test_af_mem.cpp"), "-o", exe], check=True)
        cases.extend([["AF_KV_ATTIC=1"], big + ["AF_KV_ATTIC=1"],
                      ["AF_KV_ATTIC=1", "AF_KV_SPLIT=2", "AF_KV_SPLIT_UNION_TOKENS=262144"],
                      ["AF_KV_ATTIC=1", "AF_KV_SPLIT=2", "AF_KV_SPLIT_SCRATCH=moe"]])
        for case in cases:
            cfg = mp.settle(mp.make_config([k.split("=") for k in case], []), [])
            args = [f"{v}={cfg[k]}" for k, v in names.items()] + [f"pages={cfg['AF_POOL_TOKENS'] // 256}", f"streamed={int(mp.streamed(cfg))}"]
            args += [f"own={int(cfg['AF_KV_SPLIT_SCRATCH'] == 'own')}"]
            args += [f"sessions={cfg['AF_SESSION_STAGING_MIB'] if cfg['AF_SESSION_DISK'] else 0}"]
            for r in (0, 1):
                early, _, _ = mp.early_items(T, cfg, r, table)
                plan_ = mp.plan_rank(T, dict(cfg, AF_MEM_DEBT=1), r, table, 118.9, 4.3)
                out = subprocess.run([exe, "--items", f"rank={r}"] + args, capture_output=True, text=True, check=True).stdout
                have = {"early": {}, "late": {}}
                for line in out.splitlines():
                    kind, name, nb = line.split()
                    have[kind][name] = int(nb)
                assert have["early"] == {k: v for k, v in early.items() if k not in ("weights", "vision")}, (case, r)
                assert sum(have["late"].values()) == plan_["debt"], (case, r)
                out = subprocess.run([exe, "--weights", f"rank={r}"] + args, input=tensors, capture_output=True, text=True, check=True).stdout.split()
                assert out[0] == "weights" and abs(int(out[1]) - early["weights"]) < 32 * MiB, (case, r, int(out[1]) - early["weights"])
                assert abs(int(out[3]) - early.get("vision", 0)) < MiB, (case, r)


def test_arena_qb_slim():
    for chunk, min_save in ((24576, 870), (26624, 890), (32768, 1200)):
        base = plan(*BIG, *MEM, *STREAM, "AF_TP2_SEQ_TRUNK=1", f"AF_CHUNK={chunk}")
        slim = plan(*BIG, *MEM, *STREAM, "AF_TP2_SEQ_TRUNK=1", "AF_ARENA_QB_SLIM=1", f"AF_CHUNK={chunk}")
        assert slim["fits"]
        for r in (0, 1):
            save_scratch = base["ranks"][r]["items"]["scratch"] - slim["ranks"][r]["items"]["scratch"]
            save_ws = base["ranks"][r]["items"]["fitq_ws"] - slim["ranks"][r]["items"]["fitq_ws"]
            assert save_scratch + save_ws >= min_save * MiB, (chunk, r, save_scratch / MiB, save_ws / MiB)
    # With AF_KV_ATTIC=1 (kvs_hist outside arena), 26624 packs right near its floor (958 MiB saved).
    base_a = plan(*BIG, *MEM, *STREAM, "AF_TP2_SEQ_TRUNK=1", "AF_KV_ATTIC=1", "AF_CHUNK=26624")
    slim_a = plan(*BIG, *MEM, *STREAM, "AF_TP2_SEQ_TRUNK=1", "AF_KV_ATTIC=1", "AF_ARENA_QB_SLIM=1", "AF_CHUNK=26624")
    assert slim_a["fits"]
    for r in (0, 1):
        save = (base_a["ranks"][r]["items"]["scratch"] - slim_a["ranks"][r]["items"]["scratch"]) + (
            base_a["ranks"][r]["items"]["fitq_ws"] - slim_a["ranks"][r]["items"]["fitq_ws"])
        assert save >= 950 * MiB, (r, save / MiB)


def test_arena_seq_slim():
    assert any("AF_TP2_SEQ_TRUNK=1" in e for e in plan("AF_SCRATCH_ARENA=1", "AF_ARENA_SEQ_SLIM=1")["errors"])
    assert any("AF_QP_SMQA=1" in e for e in plan("AF_SCRATCH_ARENA=1", "AF_TP2_SEQ_TRUNK=1", "AF_ARENA_SEQ_SLIM=1")["errors"])
    for chunk, min_save in ((16384, 520), (26624, 830), (32768, 1010)):
        base = plan(*BIG, *MEM, *STREAM, "AF_TP2_SEQ_TRUNK=1", "AF_QP_SMQA=1", "AF_OWNER_FFN=1", "AF_KV_ATTIC=1", "AF_ARENA_QB_SLIM=1", f"AF_CHUNK={chunk}")
        slim = plan(*BIG, *MEM, *STREAM, "AF_TP2_SEQ_TRUNK=1", "AF_QP_SMQA=1", "AF_OWNER_FFN=1", "AF_KV_ATTIC=1", "AF_ARENA_QB_SLIM=1", "AF_ARENA_SEQ_SLIM=1", f"AF_CHUNK={chunk}")
        assert slim["fits"]
        for r in (0, 1):
            save = base["ranks"][r]["items"]["scratch"] - slim["ranks"][r]["items"]["scratch"]
            assert save >= min_save * MiB, (chunk, r, save / MiB)
    # 4.19M KV + 26K + OWNER_FFN + FQ3P5 decode shadow admission improves significantly at both RES=5 and RES=4.
    for res in (5, 4):
        common = [*BIG, *MEM, *STREAM, "AF_TP2_SEQ_TRUNK=1", "AF_QP_SMQA=1", "AF_OWNER_FFN=1", "AF_KV_ATTIC=1",
                  "AF_ARENA_QB_SLIM=1", "AF_DECODE_FQ3P5_SHADOW=1", "AF_SHADOW_SYMMETRIC=1", "AF_CHUNK=26624", f"AF_RESERVE_GIB={res}"]
        b = plan(*common)
        s = plan(*common, "AF_ARENA_SEQ_SLIM=1")
        assert s["fits"]
        assert s["ranks"][0]["shadows"].get("fq3p5", 0) >= b["ranks"][0]["shadows"].get("fq3p5", 0) + 800 * MiB


def test_moe_wave_accum():
    for chunk, min_save_attic in ((16384, 200), (26624, 260), (32768, 285)):
        slim = plan(*BIG, *MEM, *STREAM, "AF_TP2_SEQ_TRUNK=1", "AF_KV_ATTIC=1", "AF_ARENA_QB_SLIM=1", f"AF_CHUNK={chunk}")
        wacc = plan(*BIG, *MEM, *STREAM, "AF_TP2_SEQ_TRUNK=1", "AF_KV_ATTIC=1", "AF_ARENA_QB_SLIM=1", "AF_MOE_WAVE_ACCUM=1", f"AF_CHUNK={chunk}")
        assert wacc["fits"]
        for r in (0, 1):
            save_scratch = slim["ranks"][r]["items"]["scratch"] - wacc["ranks"][r]["items"]["scratch"]
            save_floor = slim["ranks"][r]["arena"]["floor"] - wacc["ranks"][r]["arena"]["floor"]
            assert save_floor == chunk * (19840 - 6144), (chunk, r, save_floor)
            assert save_scratch >= min_save_attic * MiB, (chunk, r, save_scratch / MiB)
    # Combined AF_ARENA_SEQ_SLIM=1 + AF_MOE_WAVE_ACCUM=1 fits 4.19M KV + 26K + OWNER_FFN + full FQ3P5 shadows!
    both = plan(*BIG, *MEM, *STREAM, "AF_TP2_SEQ_TRUNK=1", "AF_QP_SMQA=1", "AF_OWNER_FFN=1", "AF_KV_ATTIC=1",
                "AF_ARENA_QB_SLIM=1", "AF_ARENA_SEQ_SLIM=1", "AF_MOE_WAVE_ACCUM=1", "AF_DECODE_FQ3P5_SHADOW=1",
                "AF_SHADOW_SYMMETRIC=1", "AF_CHUNK=26624", "AF_PREFIX_ENTRIES=8", "AF_RESERVE_GIB=4")
    assert both["fits"]
    assert both["ranks"][0]["shadows"].get("fq3p5", 0) >= 2250 * MiB


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
