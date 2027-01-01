"""lib/af_config.py: precedence, provenance, validation, presets, environment of the ranks."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "lib"))
sys.path.insert(0, HERE)
import af_config as C  # noqa: E402
from lab import KNOBS, WORKER  # noqa: E402

PRESETS = os.path.join(ROOT, "presets")
REG = C.parse_registry(KNOBS)
PAIR = {"AF_WORKER": WORKER, "AF_MODEL_DIR": "/models/flash"}
LINKS = {"master_addr": "192.0.2.1", "ranks": [{"hcas": "a0,a1", "gid": 3, "ifname": "e0"}, {"hcas": "b0,b1", "gid": 2, "ifname": "e9"}]}


def plan(cli=None, env=None, local=None, reg=REG, pair=True, **kw):
    return C.resolve(cli or {}, env or {}, {**(PAIR if pair else {}), **(local or {})}, reg, kw.pop("presets", PRESETS), home="/home/u", root="/repo", **kw)


class Resolve(unittest.TestCase):
    def errors(self, *text, **kw):
        p = plan(**kw)
        for t in text:
            self.assertTrue(any(t in e for e in p["errors"]), f"{t!r} not in {p['errors']}")
        return p

    def clean(self, **kw):
        p = plan(**kw)
        self.assertEqual(p["errors"], [])
        return p

    def test_precedence_and_provenance(self):
        layers = {"cli": {"AF_SLOTS": "1"}, "env": {"AF_SLOTS": "2"}, "local": {"AF_SLOTS": "3"}}
        for drop, want, src in ((), "1", "cli"), (("cli",), "2", "env"), (("cli", "env"), "3", "local"), (("cli", "env", "local"), "8", "preset"):
            p = self.clean(**{k: v for k, v in layers.items() if k not in drop})
            self.assertEqual((p["settings"]["AF_SLOTS"]["value"], p["settings"]["AF_SLOTS"]["source"]), (want, src))
        self.assertEqual(p["settings"]["AF_MTP"]["source"], "default")
        p = self.clean(**layers)
        self.assertIn("AF_SLOTS=3 from local is overridden by 1 (cli)", p["notes"])

    def test_profile_and_neutral_use_the_same_order(self):
        """They are looked up before the preset is loaded, by code of their own."""
        profile = {"cli": {"AF_PROFILE": "sprint"}, "env": {"AF_PROFILE": "agents"}, "local": {"AF_PROFILE": "upstream"}}
        neutral = {"cli": {"AF_NEUTRAL": "0"}, "env": {"AF_NEUTRAL": "1"}, "local": {"AF_NEUTRAL": "0"}}
        for drop, want, on, src in ((), "sprint", 0, "cli"), (("cli",), "agents", 1, "env"), (("cli", "env"), "upstream", 0, "local"), (("cli", "env", "local"), "turbo", 0, "default"):
            p = self.clean(**{k: v for k, v in profile.items() if k not in drop})
            self.assertEqual((p["profile"], p["settings"]["AF_PROFILE"]), (want, {**p["settings"]["AF_PROFILE"], "value": want, "source": src}))
            p = self.clean(**{k: v for k, v in neutral.items() if k not in drop})
            self.assertEqual((p["neutral"], p["neutral_source"]), (on, src))

    def test_lenient(self):
        """For stop and status: the mistake is reported, and there is a value to go on with."""
        bad = {"AF_SLOTS": "many", "AF_STOP_WAIT": "x", "AF_AR_TRAIN": "17", "AF_PORT": "8890"}
        self.assertEqual(plan(local=bad)["settings"]["AF_STOP_WAIT"]["value"], "x")
        p = plan(local=bad, lenient=True)
        self.assertEqual(len(p["errors"]), 3)
        got = {n: str(p["settings"][n]["value"]) for n in ("AF_SLOTS", "AF_STOP_WAIT", "AF_PORT")}
        self.assertEqual(got, {"AF_SLOTS": str(C.LAUNCH["AF_SLOTS"].default), "AF_STOP_WAIT": str(C.LAUNCH["AF_STOP_WAIT"].default), "AF_PORT": "8890"})
        self.assertEqual(str(p["knobs"]["AF_AR_TRAIN"]["value"]), "0")

    def test_knobs_use_the_same_order(self):
        p = self.clean(local={"AF_AR_TRAIN": "1"})
        self.assertEqual((p["knobs"]["AF_AR_TRAIN"]["value"], p["knobs"]["AF_AR_TRAIN"]["source"]), ("1", "local"))
        self.assertEqual(self.clean(local={"AF_AR_TRAIN": "1"}, env={"AF_AR_TRAIN": "0"})["knobs"]["AF_AR_TRAIN"]["value"], "0")

    def test_knobs_that_can_change_tokens_are_named(self):
        """No preset turns one on silently. The launcher prints the note at every start."""
        p = self.clean(cli={"AF_MOE_M128": "2", "AF_AR_TRAIN": "4"})
        self.assertEqual(p["can_change"], ["AF_KV_SPLIT=2 (DECODE_NUM)", "AF_MOE_M128=2 (PREFILL_NUM)"])
        self.assertIn("can change tokens: AF_KV_SPLIT=2 (DECODE_NUM), preset, AF_MOE_M128=2 (PREFILL_NUM), cli", p["notes"])
        for profile in ("sprint", "upstream"):
            p = self.clean(cli={"AF_PROFILE": profile})
            self.assertEqual((p["can_change"], [n for n in p["notes"] if "tokens:" in n]), ([], []), profile)

    def test_unknown_names(self):
        self.errors("unknown setting AF_SLOTZ (local), did you mean AF_SLOTS?", local={"AF_SLOTZ": "1"})
        self.errors("unknown setting AF_AR_TRIAN (env), did you mean AF_AR_TRAIN?", env={"AF_AR_TRIAN": "1"})
        self.errors("cannot be set on the command line", cli={"PATH": "/x"})
        self.clean(env={"PATH": "/bin", "CUDA_HOME": "/usr/local/cuda", "NCCL_VERSION": "2.1"})

    def test_values(self):
        for n, v, text in (("AF_SLOTS", "0", "outside [1, 32]"), ("AF_SLOTS", "eight", "not a whole number"), ("AF_RESERVE_GIB", "x", "not a number"),
                           ("AF_SMOKE", "maybe", "must be one of"), ("AF_WATCHDOG", "yes", "must be 0 or 1"), ("AF_CTX", "2000000", "outside"),
                           ("AF_AR_TRAIN", "17", "outside [0, 16]"), ("AF_AR_TRAIN", "on", "not an integer"), ("AF_KV_SPLIT", "1", "not supported")):
            self.errors(text, local={n: v})

    def test_owned_names(self):
        self.errors("NC_KV_POOL_PAGES (env) is controlled by AF_POOL_TOKENS", env={"NC_KV_POOL_PAGES": "6400"})
        self.errors("NCCL_IB_HCA", local={"NCCL_IB_HCA": "x"})

    def test_pool_rules(self):
        self.errors("multiple of 512", cli={"AF_POOL_TOKENS": str(4194304 + 256)})
        self.errors("smaller than one context", cli={"AF_POOL_TOKENS": "524288"})
        self.errors("needs 33.5 GiB on each rank", cli={"AF_KV_SPLIT": "0"})
        self.clean(cli={"AF_KV_SPLIT": "0", "AF_ALLOW_UNSAFE_POOL": "1"})
        self.clean(cli={"AF_KV_SPLIT": "0", "AF_POOL_TOKENS": "2097152"})

    def test_other_rules(self):
        self.errors("16-entry tables", cli={"AF_CHUNK": "32768"})
        self.clean(cli={"AF_CHUNK": "32768", "AF_ALLOW_BIG_CHUNK": "1"})
        self.errors("must be below AF_MEMGUARD_GIB", cli={"AF_MEMGUARD_HARD_GIB": "2"})
        self.errors("more than 1 GiB above", cli={"AF_RESERVE_GIB": "3"})
        self.errors("AF_MASTER_PORT and AF_NCCL_PORT are both 29591", cli={"AF_NCCL_PORT": "29591"})
        self.errors("too long for a Unix socket", cli={"AF_RUN_DIR": "/" + "x" * 90})
        self.errors("AF_WORKER is not set", "AF_MODEL_DIR is not set", pair=False)
        self.errors("not user@host", local={"AF_WORKER": "a b; rm x"})
        self.errors("not user@host", local={"AF_WORKER": "-oProxyCommand=x"})
        self.errors("points at this machine", local={"AF_WORKER": "me@localhost"})
        self.errors("must be an absolute path", local={"AF_MODEL_DIR": "models"})
        self.assertEqual(plan(pair=False, need_pair=False)["errors"], [])

    def test_combination_rules(self):
        more = KNOBS + "\n".join(f'AF_KNOB({n}, BOOT, SAME_BITS, 0, 0, 0, 1, "x")' for n in
                                 ("AF_SCRATCH_ARENA", "AF_TP2_SEQ_TRUNK", "AF_VISION_ARENA_ALIAS", "AF_SESSION_DISK", "AF_KV_TXN")) + \
            """
AF_SKNOB(AF_SESSION_DIR, BOOT, "", "folder")
AF_RULE("AF_VISION_ARENA_ALIAS!=0 AF_SCRATCH_ARENA=0", "AF_VISION_ARENA_ALIAS=1 needs AF_SCRATCH_ARENA=1")
AF_RULE("AF_SESSION_DISK!=0 AF_KV_TXN=0", "AF_SESSION_DISK=1 needs the fixes")
"""
        reg = C.parse_registry(more)
        p = self.clean(reg=reg, cli={"AF_SCRATCH_ARENA": "1", "AF_TP2_SEQ_TRUNK": "1"})
        self.assertTrue(any("AF_SCRATCH_CANARY=1" in w for w in p["warnings"]))
        self.errors("needs AF_SCRATCH_ARENA=1", reg=reg, cli={"AF_VISION_ARENA_ALIAS": "1", "AF_SCRATCH_ARENA": "0"})
        self.errors("needs the fixes", reg=reg, cli={"AF_SESSION_DISK": "1"})
        p = self.clean(reg=reg, cli={"AF_SESSION_DISK": "1", "AF_KV_TXN": "1"})
        self.assertIn(("AF_SESSION_DIR", "/sessions"), C.rank_env(p, 1, LINKS))
        self.clean(reg=reg, cli={"AF_VISION_ARENA_ALIAS": "1", "AF_SCRATCH_ARENA": "1"})
        self.errors("not part of this build", cli={"AF_MOE_M128": "4"})
        self.clean(cli={"AF_PROFILE": "sprint", "AF_MOE_M128": "4"})
        for line, why in (('AF_RULE("AF_NOPE=1", "x")', "not declared"), ('AF_RULE("AF_KV_SPLIT", "x")', "cannot read the condition"),
                          ('AF_RULE("AF_KV_SPLIT=x", "x")', "cannot read the integer"), ("AF_RULE(AF_KV_SPLIT=1)", "cannot parse")):
            with self.assertRaisesRegex(C.ConfigError, why):
                C.parse_registry(KNOBS + line)

    def test_yield_beside_the_sequence_trunk(self):
        reg = C.parse_registry(KNOBS + "".join(f'\nAF_KNOB({n}, BOOT, PREFILL_NUM, 0, 0, 0, 64, "x")' for n in ("AF_TP2_SEQ_TRUNK", "AF_PREFILL_YIELD")))
        said = lambda **c: any("AF_PREFILL_YIELD has no effect" in w for w in plan(reg=reg, cli=c)["warnings"])
        self.assertEqual((said(AF_PREFILL_YIELD="4"), said(AF_TP2_SEQ_TRUNK="1"), said(AF_PREFILL_YIELD="4", AF_TP2_SEQ_TRUNK="1")), (False, False, True))

    def test_the_trunk_does_not_use_the_pipelines(self):
        reg = C.parse_registry(KNOBS + "".join(f'\nAF_KNOB({n}, RUNTIME, SAME_BITS, 0, 0, 0, 96, "x")' for n in ("AF_TP2_SEQ_TRUNK", "AF_WIN3_PIPE", "AF_FFN_PIPE")))
        said = lambda **c: [w.rpartition(": ")[2] for w in plan(reg=reg, cli=c)["warnings"] if "no such pipeline" in w]
        self.assertEqual((said(AF_WIN3_PIPE="12"), said(AF_TP2_SEQ_TRUNK="1")), ([], []))
        self.assertEqual(said(AF_WIN3_PIPE="12", AF_TP2_SEQ_TRUNK="1"), ["AF_WIN3_PIPE"])
        self.assertEqual(said(AF_WIN3_PIPE="12", AF_FFN_PIPE="16", AF_TP2_SEQ_TRUNK="1"), ["AF_WIN3_PIPE, AF_FFN_PIPE"])

    def test_graph_knobs_without_graphs(self):
        reg = C.parse_registry(KNOBS + 'AF_KNOB(AF_GRAPH_PREWARM, RUNTIME, SAME_BITS, 0, 0, 0, 1, "x")')
        idle = [w for w in plan(reg=reg, cli={"AF_GRAPH_PREWARM": "1", "AF_KV_SPLIT_DECODE": "0"})["warnings"] if "without graphs" in w]
        self.assertEqual(len(idle), 1)
        self.assertTrue(idle[0].endswith("no effect: AF_GRAPH_PREWARM"))
        for more in ({}, {"AF_PROFILE": "sprint"}):
            self.assertFalse(any("without graphs" in w for w in plan(reg=reg, cli={"AF_GRAPH_PREWARM": "1", **more})["warnings"]), more)


class Presets(unittest.TestCase):
    def args(self, p):
        a = C.engine_args(p, "", "192.0.2.1")
        return dict(zip(a[::2], a[1::2]))

    def test_shipped_presets(self):
        want = {"sprint": ("6400", "8", "5", "16", "0"), "turbo": ("16384", "8", "4", "16", "2"),
                "agents": ("16384", "8", "4", "24", "2"), "quality": ("16384", "8", "4", "16", "2"),
                "max": ("16384", "8", "5", "16", "2"), "hermes": ("16384", "8", "5", "24", "2"),
                "hermes_exact": ("16384", "8", "4", "24", "2")}
        self.assertEqual(set(C.preset_names(PRESETS)), set(want))
        all_check = {**want, "upstream": ("6400", "4", "5", "16", None)}
        for name, (pages, slots, reserve, entries, split) in all_check.items():
            with self.subTest(name):
                p = plan(cli={"AF_PROFILE": name})
                self.assertEqual(p["errors"], [])
                env = dict(C.rank_env(p, 0, LINKS))
                self.assertEqual((env["NC_KV_POOL_PAGES"], self.args(p)["--slots"], env["NC_SPARK_MEM_RESERVE_GIB"], env["NC_PREFIX_GLOBAL_LRU"],
                                  env.get("AF_KV_SPLIT")), (pages, slots, reserve, entries, split))
                self.assertEqual((self.args(p)["--max-seq-len"], self.args(p)["--max-batch"]), ("1048576", "16384"))

    def test_hermes_presets(self):
        reg = C.load_registry(os.path.join(ROOT, "..", "include", "af_knobs.def"))
        h = plan(cli={"AF_PROFILE": "hermes"}, reg=reg)
        he = plan(cli={"AF_PROFILE": "hermes_exact"}, reg=reg)
        self.assertEqual(h["errors"], [])
        self.assertEqual(he["errors"], [])
        self.assertEqual(h["knobs"]["AF_SESSION_DISK"]["value"], "0")
        self.assertEqual(he["knobs"]["AF_SESSION_DISK"]["value"], "0")
        self.assertEqual(h["knobs"]["AF_DECODE_FQ3P5_SHADOW"]["value"], "1")
        self.assertEqual(he["knobs"]["AF_DECODE_FQ3P5_SHADOW"]["value"], "0")
        self.assertEqual(he["can_change"], ["AF_KV_SPLIT=2 (DECODE_NUM)", "AF_TURN_CKPT_MIN=257 (PREFILL_NUM)"])

    def test_capacity(self):
        got = {n: C.capacity(plan(cli={"AF_PROFILE": n}))["vs_upstream"] for n in ("upstream", "sprint", "turbo", "agents")}
        gib = {n: round(v / C.GIB, 2) for n, v in got.items()}
        self.assertEqual(gib, {"upstream": 0, "sprint": 0.28, "turbo": 3.95, "agents": 4.17})

    def test_base_presets_add_only_memory_settings(self):
        reg = C.load_registry(os.path.join(ROOT, "..", "include", "af_knobs.def"))
        memory = {"AF_VISION_RESIDENCY": "stream", "AF_SHADOW_ORDER": "u8,bf16,optc",
                  "AF_SCRATCH_ARENA": "1", "AF_VISION_ARENA_ALIAS": "1", "AF_VISION_COMPACT": "1", "AF_FITQ_WS_LAZY": "1",
                  "AF_IMG_EMBED_WINDOW": "1", "AF_MEM_DEBT": "1", "AF_SHADOW_SYMMETRIC": "1", "AF_SHADOW_RECHECK": "1"}
        for n in memory:
            self.assertEqual((reg[n].klass, reg[n].numerics), ("BOOT", "SAME_BITS" if reg[n].is_int else ""), n)
        for name in ("sprint", "turbo", "agents", "quality", "max"):
            with self.subTest(name):
                p = plan(cli={"AF_PROFILE": name}, reg=reg)
                self.assertEqual(p["errors"], [])
                want = {} if name == "sprint" else memory
                for n, v in want.items():
                    self.assertEqual(p["knobs"][n]["value"], v, n)
                if name != "max":
                    knobs = {n for n in C.load_preset(PRESETS, name).values if n not in C.LAUNCH}
                    self.assertLessEqual(knobs - want.keys(), {"AF_KV_SPLIT", "AF_KV_SPLIT_DECODE", "AF_TURN_CKPT_MIN", "AF_TURN_TAIL"})
                    changes = [] if name == "sprint" else ["AF_KV_SPLIT=2 (DECODE_NUM)", "AF_TURN_CKPT_MIN=257 (PREFILL_NUM)"]
                    self.assertEqual(p["can_change"], changes)

    def test_max_is_measured(self):
        """The set has rows in guide/RESULTS.md since December 29, so neither the start nor the preset calls it unmeasured any more."""
        p = plan(cli={"AF_PROFILE": "max"})
        self.assertFalse(p["unmeasured"])
        self.assertFalse(any("no hardware measurement" in w for w in p["warnings"]))
        self.assertNotIn("unmeasured", C.load_preset(PRESETS, "max").about.lower())
        self.assertEqual(p["knobs"]["AF_MOE_M128"]["source"], "preset")

    def test_unmeasured_label(self):
        """@unmeasured in a preset, or in one that it includes, puts a warning into the plan."""
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("base", "@unmeasured\nAF_MOE_M128=1\n"), ("top", "@include base\n"), ("plain", "AF_MOE_M128=1\n")):
                with open(os.path.join(d, name + ".conf"), "w", encoding="utf-8") as f:
                    f.write(text)
            for name, want in (("base", True), ("top", True), ("plain", False)):
                p = plan(cli={"AF_PROFILE": name}, presets=d)
                self.assertEqual(p["unmeasured"], want, name)
                self.assertEqual(any("turns on 1 engine knobs that have no hardware measurement" in w for w in p["warnings"]), want, name)

    def test_quality_refuses_token_changes(self):
        p = plan(cli={"AF_PROFILE": "quality"}, local={"AF_MOE_M128": "2"})
        self.assertTrue(any("quality does not allow AF_MOE_M128=2 (local)" in e for e in p["errors"]))
        self.assertEqual(plan(cli={"AF_PROFILE": "quality", "AF_AR_TRAIN": "1"})["errors"], [])

    def test_missing_knobs(self):
        old = C.parse_registry('AF_KNOB(AF_AR_TRAIN, RUNTIME, SAME_BITS, 0, 0, 0, 16, "x")')
        p = plan(reg=old)
        self.assertEqual(p["errors"], ["preset turbo needs AF_KV_SPLIT, which this engine does not have"])
        self.assertCountEqual(p["skipped"], C.load_preset(PRESETS, "turbo").optional)
        p = plan(reg=old, cli={"AF_PROFILE": "sprint"})
        self.assertEqual((p["errors"], p["skipped"]), ([], ["AF_KV_SPLIT"]))
        self.assertEqual(plan(reg={}, cli={"AF_PROFILE": "upstream"})["errors"], [])

    def test_neutral(self):
        p = plan(cli={"AF_NEUTRAL": "1", "AF_POOL_TOKENS": "1638400"})
        self.assertEqual(p["errors"], [])
        env = dict(C.rank_env(p, 0, LINKS))
        self.assertEqual({k: v for k, v in env.items() if k.startswith("AF_")}, {"AF_NEUTRAL": "1"})
        self.assertEqual(p["knobs"]["AF_ORDERED_UPLOAD"]["value"], "0", "a fix is off in neutral mode")
        env = dict(C.rank_env(plan(cli={"AF_PROFILE": "upstream", "AF_AR_TRAIN": "1"}), 0, LINKS))
        self.assertEqual(env["AF_AR_TRAIN"], "1", "one knob on top of neutral, for single-knob runs")

    def test_row_fix_of_the_baseline(self):
        """Without it the preset for baselines can give wrong text, because this engine survives the damage that crashes upstream's."""
        sent = lambda p: {k: v for k, v in C.rank_env(p, 0, LINKS) if k in REG}
        warned = lambda p: any("AF_MULTI_K4_ROWFIX=0" in w for w in p["warnings"])
        base = {"AF_PROFILE": "upstream"}
        p = plan(cli=base)
        self.assertEqual((p["errors"], sent(p), warned(p)), ([], {"AF_MULTI_K4_ROWFIX": "1"}, False), "the only knob of a neutral start")
        self.assertEqual((p["neutral"], p["can_change"]), (1, []))
        old = plan(reg={}, cli=base)
        self.assertEqual((old["errors"], old["skipped"], warned(old)), ([], ["AF_MULTI_K4_ROWFIX"], False), "an unmodified upstream engine")
        self.assertTrue(warned(plan(cli={**base, "AF_MULTI_K4_ROWFIX": "0"})))
        self.assertTrue(warned(plan(cli={"AF_MULTI_K4_ROWFIX": "0"})), "with any preset")
        self.assertFalse(warned(plan()), "on by default")
        self.assertFalse(warned(plan(cli={**base, "AF_MULTI_K4_ROWFIX": "0", "AF_SLOTS": "1"})), "the step for one slot computes every row")
        neutral = plan(cli={"AF_NEUTRAL": "1"})
        self.assertEqual((sent(neutral), warned(neutral)), ({}, True), "--neutral means every knob, and says what that costs")
        fixed = plan(cli={"AF_NEUTRAL": "1", "AF_MULTI_K4_ROWFIX": "1"})
        self.assertEqual((sent(fixed), warned(fixed)), ({"AF_MULTI_K4_ROWFIX": "1"}, False))

    def test_neutral_works_with_every_preset(self):
        """--neutral is the first thing to try when an answer looks wrong. A 4M pool of the preset only fits as a split one."""
        for name in C.preset_names(PRESETS):
            p = plan(cli={"AF_NEUTRAL": "1", "AF_PROFILE": name})
            self.assertEqual((p["errors"], p["settings"]["AF_POOL_TOKENS"]["value"], dict(C.rank_env(p, 0, LINKS))["NC_KV_POOL_PAGES"]), ([], "1638400", "6400"), name)
        self.assertTrue(any("instead of 4194304 from the preset" in n for n in plan(cli={"AF_NEUTRAL": "1"})["notes"]))
        p = plan(cli={"AF_NEUTRAL": "1", "AF_KV_SPLIT": "2"})
        self.assertEqual((p["errors"], p["settings"]["AF_POOL_TOKENS"]["value"]), ([], "4194304"))
        self.assertTrue(plan(cli={"AF_NEUTRAL": "1"}, local={"AF_POOL_TOKENS": "4194304"})["errors"], "the user's own value is not replaced")

    def test_what_the_http_server_gets(self):
        """Neutral implies upstream's prompts and says so, whoever turned it on. The owner's own value stands, whatever it is"""
        for kw, want in (({}, {}), ({"cli": {"AF_NEUTRAL": "1"}}, {"NC_DROP_OLD_REASONING": "1"}), ({"cli": {"AF_PROFILE": "upstream"}}, {"NC_DROP_OLD_REASONING": "1"}),
                         ({"cli": {"AF_PROFILE": "upstream"}, "local": {"NC_DROP_OLD_REASONING": "0"}}, {}), ({"env": {"NC_DROP_OLD_REASONING": "1"}}, {})):
            p = plan(**kw)
            self.assertEqual((p["errors"], p["http_set"]), ([], want), kw)
            self.assertEqual(sum("sets NC_DROP_OLD_REASONING=1" in n for n in p["notes"]), len(want), kw)
        p = plan(env={"NC_DROP_OLD_REASONING": "true", "NC_ALLOW_FALLBACK_TOKENIZER": "1", "NC_API_KEY": "secret"})
        self.assertEqual(p["http"], dict.fromkeys(("NC_DROP_OLD_REASONING", "NC_ALLOW_FALLBACK_TOKENIZER", "NC_API_KEY"), "env"))
        self.assertIn("NC_DROP_OLD_REASONING='true' does nothing, only 1 turns it on", p["warnings"])
        self.assertFalse([w for w in p["warnings"] if "FALLBACK" in w or "secret" in w])

    def test_preset_files_are_data(self):
        with tempfile.TemporaryDirectory() as d:
            for name, text, why in (("a", "@include a", "includes itself"), ("b", "AF_SLOTS=$(id)", None), ("c", "touch x", "expected NAME=value"),
                                    ("d", "@run x", "unknown directive"), ("e", "AF_PROFILE=x", "cannot set AF_PROFILE")):
                with open(f"{d}/{name}.conf", "w") as f:
                    f.write(text + "\n")
                p = plan(cli={"AF_PROFILE": name}, presets=d)
                self.assertTrue(any((why or "not a whole number") in e for e in p["errors"]), p["errors"])
        self.assertTrue(any("unknown preset" in e for e in plan(cli={"AF_PROFILE": "../turbo"})["errors"]))


class Environment(unittest.TestCase):
    def test_per_rank_values_and_digest(self):
        p = plan(local={"NC_NOTE": "a 'quoted' value", "NCCL_DEBUG": ""})
        e = [dict(C.rank_env(p, r, LINKS)) for r in (0, 1)]
        self.assertEqual({k for k in e[0] if e[0][k] != e[1][k]}, set(C.PER_RANK))
        self.assertEqual((e[1]["NCCL_IB_HCA"], e[1]["NCCL_IB_GID_INDEX"], e[1]["NCCL_SOCKET_IFNAME"]), ("b0,b1", "2", "e9"))
        self.assertEqual((e[0]["NCCL_DEBUG"], e[0]["NC_NOTE"]), ("", "a 'quoted' value"))
        self.assertEqual(e[0]["NCCL_COMM_ID"], "192.0.2.1:29592")
        d = [C.env_digest(C.rank_env(p, r, LINKS)) for r in (0, 1)]
        self.assertEqual(d[0], d[1])
        self.assertNotEqual(d[0], C.env_digest(C.rank_env(plan(), 0, LINKS)))

    def test_defaults_are_not_sent(self):
        env = dict(C.rank_env(plan(), 0, LINKS))
        self.assertNotIn("AF_AR_TRAIN", env)
        self.assertEqual({k for k in env if k.startswith("AF_")} - set(C.SUPPORT_KNOBS), {"AF_KV_SPLIT"})

    def test_support_knobs(self):
        reg = C.parse_registry(KNOBS + 'AF_KNOB(AF_HEALTH, BOOT, SAME_BITS, 0, 0, 0, 1, "x")\n')
        self.assertEqual(dict(C.rank_env(plan(reg=reg), 0, LINKS))["AF_HEALTH"], "1")
        self.assertNotIn("AF_HEALTH", dict(C.rank_env(plan(reg=reg, cli={"AF_PROFILE": "upstream"}), 0, LINKS)))

    def test_secrets_and_http_names(self):
        p = plan(env={"API_KEY": "s3", "NC_API_KEY": "s4", "NC_HF_TOKEN": "s5", "NC_DEFAULT_MAX_TOKENS": "100"})
        self.assertNotIn("s3", json.dumps(p))
        self.assertNotIn("s4", json.dumps(p))
        self.assertNotIn("s5", json.dumps(p))
        self.assertEqual(p["http"], {"API_KEY": "env", "NC_API_KEY": "env", "NC_DEFAULT_MAX_TOKENS": "env"})
        self.assertNotIn("NC_DEFAULT_MAX_TOKENS", dict(C.rank_env(p, 0, LINKS)))
        self.assertTrue(any("NC_HF_TOKEN looks like a secret" in n for n in p["notes"]))

    def test_dead_names(self):
        p = plan(local={"NC_OLD": "1", "NC_USED": "1"}, env_names={"NC_USED", "NC_FITQ2_TP2_VISION_RANK1"})
        self.assertIn("set but never read by this engine: NC_OLD", p["warnings"])


class Shell(unittest.TestCase):
    """config.sh: local.sh runs as shell code, and what it sets counts as local whatever the caller exported."""

    @unittest.skipUnless(sys.platform == "linux", "needs bash 4.4")
    def test_local_sh(self):
        from lab import Lab
        lab = Lab()
        self.addCleanup(lab.close)
        lab.local("base=/srv", 'AF_MODEL_DIR="$base/flash weights"', "export AF_SLOTS=5", "echo noise", 'AF_CTX="${AF_CTX:-524288}"')
        rc = lab.run("arcflash/config.sh", "sprint", "AF_PORT=9000", env={"AF_SLOTS": "7", "AF_CTX": "262144"})
        self.assertEqual(rc, 0, lab.out)
        rows = {f[0]: f for f in (line.split() for line in lab.out.splitlines()) if len(f) > 2 and f[0].startswith(("AF_", "NC_"))}
        self.assertEqual(rows["AF_MODEL_DIR"][1:], ["/srv/flash", "weights", "local"])
        self.assertEqual(rows["AF_SLOTS"][1:], ["7", "env"])
        self.assertEqual(rows["AF_CTX"][1:], ["262144", "env"])
        self.assertEqual(rows["AF_PORT"][1:], ["9000", "cli"])
        self.assertIn("AF_CTX=524288 from local is overridden", lab.out)
        lab.local("AF_SLOTS=(")
        self.assertNotEqual(lab.run("arcflash/config.sh"), 0)
        self.assertIn("local.sh failed", lab.out)
        lab.local("AF_SLOTS=1", "false_command_here")
        self.assertEqual(lab.run("arcflash/config.sh", "sprint"), 0, "a failing last command in local.sh is the user's business")

    def test_example_files(self):
        for name in ("local.sh.example", "local.sh.two-aliases.example", "local.sh.hermes.example"):
            path = os.path.join(ROOT, name)
            out = subprocess.run(["bash", "-c", f"set -a; source '{path}'; env -0"], env={"PATH": os.environ["PATH"], "HOME": "/home/u"},
                                 stdout=subprocess.PIPE, check=True).stdout
            local = {k: v for k, _, v in (r.partition("=") for r in out.decode().split("\0") if r) if k.startswith(("AF_", "NC_"))}
            self.assertEqual(plan(local=local, pair=False)["errors"], [], name)


if __name__ == "__main__":
    unittest.main()
