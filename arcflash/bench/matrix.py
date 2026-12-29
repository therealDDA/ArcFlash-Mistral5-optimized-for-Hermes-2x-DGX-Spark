"""Reads a matrix file and checks it against the engine's knob list and the presets. Pure apart from reading files.

{"name": "decode",
 "about": "one line for the plan",
 "profile": "sprint",                       preset of every arm
 "env": {"AF_X": 1},                        settings of every arm, the control included
 "suites": ["decode", "prefill 32768x2"],   see suites.py
 "arms": {
   "b8": {"env": {"AF_MULTI_B8_TP2": 1},    what this arm changes against the control
          "touches": ["decode/c8"],         cases it can change. The others show how much the machine drifted. "decode/* whole_tok_s" is only
                                            this number of these cases, for a knob that changes how replies start and not how they are written
          "about": "...", "suites": [...],  suites replace those of the matrix for this arm and its controls
          "after": ["m32"],                 on top of the settings of these arms, the control has them too
          "proven_by": "strict"}},          this strict matrix compares the bits of every knob of the arm, so that exact does not have to run here. Without
                                            AF_STRICT_SUMS two controls can write other tokens, and exact would blame the arm
 "groups": {"g": {"base": {"AF_KV_SPLIT": 2}, "suites": [...], "together": true}},      what the arms with "group": "g" have in common.
                                            base: settings that they and their control have on top of the matrix
 "strict": true,                            compares every number bit by bit instead of measuring speed, see strict.json. Arms of a group with
                                            "together" share one start, and are only taken apart if that start gives other bits
 "leaves_out": {"AF_X AF_Y_*": "why"},      strict only: SAME_BITS knobs without an arm. All others need one
 "companions": ["AF_Y"],                    ablation only: knobs that mean nothing without another one
 "covers": "max"}                           ablation only: every engine knob of this preset has to be in an arm or a companion

The control is the arm "base". Arms that differ from it only in RUNTIME knobs share one start of the engine, all others are restarted for
every visit. "allow_memory_change": true accepts arms with other optional copies of matrices in memory than the control. Both visits of an arm still need
the same ones, and the control needs all that its settings leave on, on both ranks, or the engine is started again, twice at most. "any_copies": "why" is
for a control that cannot have them all.
"""
from __future__ import annotations

import difflib
import fnmatch
import json
import os
import sys
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
ARCFLASH = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ARCFLASH, "lib"))
sys.path.insert(0, HERE)
import af_config  # noqa: E402
import suites  # noqa: E402

BASE = "base"
KEYS = {"name", "about", "profile", "env", "suites", "arms", "companions", "covers", "allow_memory_change", "blocks", "groups", "strict", "leaves_out", "any_copies"}
ARM_KEYS = {"env", "touches", "about", "suites", "after", "group", "proven_by"}
GROUP_KEYS = {"base", "suites", "together"}
STRICT_SUITES = ("exact", "score", "crosstalk")
STRICT = "AF_STRICT_SUMS"       # the debug switch behind a strict matrix
# Launch settings that can change a token. The other ones only change speed or memory.
NUMERIC_SETTINGS = {"AF_PROFILE", "AF_CHUNK", "AF_MTP", "AF_GDP_QUANT", "AF_TRUNK_QUANT", "AF_LM_HEAD_QUANT", "AF_MODEL_DIR", "AF_PCA_SIDECAR"}


class MatrixError(Exception):
    pass


@dataclass
class Arm:
    name: str
    env: dict                       # against the control
    touches: list
    about: str = ""
    specs: list = field(default_factory=list)
    base_env: dict = field(default_factory=dict)    # settings of its control on top of the matrix
    runtime: bool = False           # can be switched without a restart
    same_bits: bool = True          # has to give the control's tokens
    missing: list = field(default_factory=list)     # knobs this engine does not have
    changes: list = field(default_factory=list)     # knobs this arm turns on that can change tokens, "AF_X=1 (DECODE_NUM)"
    classes: list = field(default_factory=list)     # numerics classes of all knobs it sets
    start: dict = field(default_factory=dict)       # the part of base_env that needs a start of the engine
    together: str = ""              # strict: arms with the same word share a start
    strict: bool = False
    proven_by: str = ""

    def untested(self) -> list:
        """Suites that a knob of its class needs and this arm does not run. "sampled 4": it runs sampled, but not with a number of clients that shows the knob."""
        cases = suites.expand(self.specs)
        have, clients = {c.suite for c in cases}, {int(c.name.split("/")[1]) for c in cases if c.suite == "sampled"}
        knobs = {c.partition("=")[0]: c for c in self.changes}
        fused = {k: v for k, v in suites.SAMPLED_ONLY.items() if k in knobs and not (k == "AF_MULTI_MIXED" and int(knobs[k].split("=")[1].split()[0], 0) & 4)}
        need = [s for k, v in suites.QUALITY.items() if any(k in c for n, c in knobs.items() if n not in fused) for s in v] + ["exact"] * self.same_bits
        need += [s for k, v in suites.QUALITY_OF.items() if k in knobs for s in v]
        blind = [f"sampled {max(v)}" if clients else "sampled" for v in fused.values() if not clients & set(v)]
        return [s for s in dict.fromkeys(need) if s not in have] + list(dict.fromkeys(blind))

    @property
    def group(self) -> tuple:
        """Arms of one group share their controls. Only speed differs between a start and a switch, so a strict matrix does not separate them."""
        return (not self.runtime and not self.strict, tuple(sorted(self.base_env.items())), tuple(self.specs))


@dataclass
class Matrix:
    name: str
    about: str
    profile: str
    env: dict
    arms: list
    blocks: int = 1
    allow_memory_change: bool = False
    companions: list = field(default_factory=list)
    covers: str = ""
    missing: list = field(default_factory=list)     # knobs of env that this engine does not have
    strict: bool = False
    leaves_out: dict = field(default_factory=dict)
    any_copies: str = ""


def find(name: str) -> str:
    path = name if os.path.isfile(name) else os.path.join(HERE, "matrix", name + ".json")
    if not os.path.isfile(path):
        known = ", ".join(sorted(f[:-5] for f in os.listdir(os.path.join(HERE, "matrix")) if f.endswith(".json")))
        raise MatrixError(f"no matrix {name!r}, known: {known}")
    return path


def text_env(env, where) -> dict:
    if not isinstance(env, dict) or any(not isinstance(v, (str, int, float)) or isinstance(v, bool) for v in env.values()):
        raise MatrixError(f"{where}: env has to be an object of names and numbers or texts")
    return {k: str(v) for k, v in env.items()}


def check_env(env: dict, registry: dict, where: str) -> list:
    """Raises for a value that cannot work, returns the knobs this engine does not have."""
    missing = []
    for n, v in env.items():
        if n in registry:
            k = registry[n]
            if k.is_int:
                try:
                    i = int(v, 0)
                except ValueError:
                    raise MatrixError(f"{where}: {n}={v} is not a whole number") from None
                if not k.lo <= i <= k.hi:
                    raise MatrixError(f"{where}: {n}={v} is outside [{k.lo}, {k.hi}]")
        elif n in af_config.LAUNCH:
            continue
        elif n.startswith("AF_"):
            missing.append(n)
        elif not n.startswith(("NC_", "NCCL_")):
            raise MatrixError(f"{where}: {n} is no setting of the engine or the launcher")
    return missing


def classify(arm: Arm, registry: dict):
    arm.runtime = all(n in registry and registry[n].klass == "RUNTIME" and registry[n].is_int for n in arm.env)
    arm.same_bits = all(af_config.numerics_of(registry[n]) in ("SAME_BITS", "") if n in registry else
                        n in af_config.LAUNCH and n not in NUMERIC_SETTINGS for n in arm.env)
    arm.start = {n: v for n, v in arm.base_env.items() if not (n in registry and registry[n].klass == "RUNTIME" and registry[n].is_int)}
    own = dict(arm.env)
    if "AF_PROFILE" in own and own["AF_PROFILE"] != "upstream":
        own = {**af_config.load_preset(os.path.join(ARCFLASH, "presets"), own["AF_PROFILE"]).values, **own}
    arm.changes = af_config.can_change(own, registry)
    arm.classes = sorted({registry[n].numerics for n in arm.env if n in registry and registry[n].is_int} | {c.split("(")[1][:-1] for c in arm.changes})


def check_suites(m: Matrix, where: str):
    """The commands behind some suites do not exist in upstream's engine, which would take them for a request to generate."""
    for a in m.arms:
        bad = [c.suite for c in suites.expand(a.specs) if c.suite in suites.COMMANDS]
        for env in ({**m.env, **a.base_env}, {**m.env, **a.base_env, **a.env}):
            if bad and (env.get("AF_PROFILE", m.profile) == "upstream" or env.get("AF_NEUTRAL") == "1"):
                raise MatrixError(f"{where}, arm {a.name}: {bad[0]} needs commands that an engine with upstream's behaviour does not have")


def load(name: str, registry: dict) -> Matrix:
    path = find(name)
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except ValueError as e:
        raise MatrixError(f"{path}: {e}") from None
    if bad := set(d) - KEYS:
        raise MatrixError(f"{path}: unknown field {sorted(bad)[0]}")
    label = os.path.basename(path)
    m = Matrix(d.get("name") or label[:-5], d.get("about", ""), d.get("profile", ""), text_env(d.get("env", {}), label), [], int(d.get("blocks", 1)),
               bool(d.get("allow_memory_change")), list(d.get("companions", [])), d.get("covers", ""), strict=bool(d.get("strict")), leaves_out=dict(d.get("leaves_out", {})),
               any_copies=d.get("any_copies", ""))
    try:
        af_config.load_preset(os.path.join(ARCFLASH, "presets"), m.profile)
    except af_config.ConfigError:
        raise MatrixError(f"{label}: profile {m.profile!r} does not exist") from None
    m.missing = check_env(m.env, registry, label)
    raw = d.get("arms") or {}
    if not raw or BASE in raw:
        raise MatrixError(f"{label}: needs arms, and none of them may be called {BASE}")
    groups = d.get("groups", {})
    for n, g in groups.items():
        if bad := set(g) - GROUP_KEYS:
            raise MatrixError(f"{label}, group {n}: unknown field {sorted(bad)[0]}")
    own: dict[str, dict] = {}
    for n, a in raw.items():
        where = f"{label}, arm {n}"
        if bad := set(a) - ARM_KEYS:
            raise MatrixError(f"{where}: unknown field {sorted(bad)[0]}")
        if a.get("group", "") not in ("", *groups):
            raise MatrixError(f"{where}: no group {a['group']!r}")
        g = groups.get(a.get("group"), {})
        arm = Arm(n, text_env(a.get("env", {}), where), list(a.get("touches", ["*"])), a.get("about", ""), list(a.get("suites") or g.get("suites") or d.get("suites") or []),
                  text_env(g.get("base", {}), where), together=a["group"] if g.get("together") else "", strict=m.strict, proven_by=a.get("proven_by", ""))
        for prior in a.get("after", []):
            if prior not in own:
                raise MatrixError(f"{where}: comes after {prior}, which is not an earlier arm")
            arm.base_env.update(own[prior])
        own[n] = {**arm.base_env, **arm.env}
        if not arm.env or all(({**m.env, **arm.base_env}).get(k) == v for k, v in arm.env.items()):
            raise MatrixError(f"{where}: changes nothing")
        arm.missing = check_env({**arm.base_env, **arm.env}, registry, where)
        try:
            cases = suites.expand(arm.specs)
        except ValueError as e:
            raise MatrixError(f"{where}: {e}") from None
        if not cases:
            raise MatrixError(f"{where}: no suites")
        known = [c.name for s in suites.SPEED for c in suites.expand([s])] + [x for c in cases for x in (c.name, *c.parts)]
        known += [f"{c} {k}" for c in known for k, _ in suites.MAIN.get(c.split("/")[0], [])]
        for t in arm.touches:
            if t != "memory" and not any(suites.matches(c, [t], k) for c, _, k in (x.partition(" ") for x in known)):
                near = difflib.get_close_matches(t, known, 1)
                raise MatrixError(f"{where}: touches {t!r}, no case is called so{', did you mean ' + near[0] if near else ''}")
        classify(arm, registry)
        if m.strict:
            check_strict(arm, cases, [x for x in m.arms if x.together and x.together == arm.together], where)
        m.arms.append(arm)
    check_suites(m, label)
    return m


def check_strict(arm: Arm, cases: list, others: list, where: str):
    if not arm.same_bits and not arm.missing:
        raise MatrixError(f"{where}: can change tokens, so there is nothing to prove")
    if bad := [c.suite for c in cases if c.suite not in STRICT_SUITES]:
        raise MatrixError(f"{where}: {bad[0]} has no numbers to compare bit by bit, only {', '.join(STRICT_SUITES)} have")
    if arm.runtime and arm.together:
        raise MatrixError(f"{where}: is switched without a restart, so it has nothing to share")
    for x in others:
        if bad := [k for k, v in arm.env.items() if x.env.get(k, v) != v]:
            raise MatrixError(f"{where}: shares a start with {x.name}, which sets {bad[0]} to {x.env[bad[0]]}")


def not_proven(arm: Arm, registry: dict) -> list:
    """Settings of an arm that the matrix in its proven_by does not compare bit by bit"""
    there = load(arm.proven_by, registry)
    return [f"{k}={v}" for k, v in arm.env.items() if not there.strict or not any(a.env.get(k) == v for a in there.arms)]


def unproven(m: Matrix, registry: dict) -> tuple[list, list]:
    """For a strict matrix: (SAME_BITS knobs without an arm and without a reason, reasons that fit no knob or one that has an arm)"""
    have = {n for a in m.arms for n in a.env}
    same = {n for n, k in registry.items() if af_config.numerics_of(k) in ("SAME_BITS", "")}
    out = {p: [n for n in same if fnmatch.fnmatchcase(n, p)] for reason in m.leaves_out for p in reason.split()}
    return sorted(same - have - {n for v in out.values() for n in v}), sorted(p for p, v in out.items() if not v or set(v) & have)


def uncovered(m: Matrix, registry: dict) -> tuple[list, list]:
    """For an ablation: (engine knobs of the preset that no arm turns off, arms that change something the preset does not set)."""
    p = af_config.load_preset(os.path.join(ARCFLASH, "presets"), m.covers)
    knobs = {n for n in p.values if n.startswith("AF_") and n not in af_config.LAUNCH and n != "AF_NEUTRAL"}
    switched = {n for a in m.arms for n in a.env}
    return sorted(knobs - switched - set(m.companions)), sorted(n for n in switched - knobs if n not in af_config.LAUNCH)
