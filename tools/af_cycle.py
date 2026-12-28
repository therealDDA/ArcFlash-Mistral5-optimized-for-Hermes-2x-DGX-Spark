#!/usr/bin/env python3
"""Read rank 0 AF_CYCLE_TRACE logs offline. No GPU, engine or Python packages required.

  python3 -IB tools/af_cycle.py rank0.txt --min-steps 80 --skip 5
  python3 -IB tools/af_cycle.py rank0.txt --rows --calibration --json
  python3 -IB tools/af_cycle.py rank0.txt --visit visit-001.json --calibration
  python3 -IB tools/af_cycle.py rank0.log --check-only     # useful for emulation

An idle-to-idle interval can include writers arriving or finishing. By default
only steps at its peak concurrency contribute. Batches and partial coverage
are shown explicitly. All durations include diagnostic overhead.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import re
from statistics import fmean, median
import sys


def vector(text, size, sep=",", kind=int):
    values = tuple(map(kind, text.split(sep)))
    if len(values) != size:
        raise ValueError(f"expected {size} numbers in {text!r}")
    return values


def require(cond, why):
    if not cond:
        raise ValueError(why)


def prefix_bytes(x, caps):
    """Reprice the union for a prefix of each lane on the recorded routes.

    The result excludes scales and repeated visits by a multi-chunk expert.
    No extrapolation to a longer draft and no assumption of route independence.
    """
    require(len(caps) == x["b"] and all(0 <= k <= lane["k"] for k, lane in zip(caps, x["lanes"])), "unsupported depth")
    if x["b"] == 1:
        return sum(x["added"][:caps[0]+1])
    require("first" in x, "no lane union data")
    return x["added"][0] + sum(amount for sig, amount in x["first"].items()
                                 if any(d and d <= cap for d, cap in zip(sig, caps)))


def decode(fields, shape):
    x = {k: int(fields[k]) for k in ("i", "b", "r", "graph", "valid", "emit", "catch")}
    host, post, gap = vector(fields["host_us"], 3)
    x.update(sync_ms=host / 1000, post_ms=post / 1000, gap_ms=None if gap < 0 else gap / 1000)
    x["core_ms"] = x["sync_ms"] + x["post_ms"]
    x["lanes"] = []
    for lane in fields["lanes"].split(","):
        kind, rest = lane.split("/", 1)
        pos, k, a, match, stop = vector(rest, 5, "/")
        require(kind in ("m", "g", "c", "h", "z") and 0 <= a <= k and pos >= 0 and stop in (0, 1), "lane")
        x["lanes"].append(dict(kind=kind, pos=pos, k=k, a=a, match=match, stop=stop))
    require(len(x["lanes"]) == x["b"] and sum(l["k"] + 1 for l in x["lanes"]) == x["r"], "row count")
    if "prior" in fields:
        priors = fields["prior"].split(",")
        require(len(priors) == x["b"], "prior count")
        for lane, raw in zip(x["lanes"], priors):
            slot, ema = raw.split("/", 1)
            lane.update(slot=int(slot), ema=vector(ema, 5, "/", float))
            require(lane["slot"] >= 0 and all(0 <= p <= 1 for p in lane["ema"]), "prior value")
        require(len({l["slot"] for l in x["lanes"]}) == x["b"], "duplicate slot")
    if "verify" in fields:
        desc = fields["verify"].split(",")
        require(len(desc) == x["b"], "verify count")
        for lane, raw in zip(x["lanes"], desc):
            tau, temp, minp = raw.split("/")
            lane.update(tau=int(tau), temperature=float(temp), min_p=float(minp))
            require(lane["a"] <= lane["tau"] <= lane["k"], "accepted prefix")
            require(math.isfinite(lane["temperature"]) and math.isfinite(lane["min_p"]), "sampler")
    if not x["valid"]:
        require(x["graph"] == 0, "instrumented graph reported invalid data")
        return x
    require(x["graph"] in (6, 7), "graph")
    x["waves"] = [vector(w, 4, "/") for w in fields["waves"].split(",")]
    draft, trunk, head, verify, end = vector(fields["ns"], 5)
    require(0 <= draft <= trunk <= head <= verify <= end, "stage order")
    prev = mtp = pca = 0
    for width, start, proj, finish in x["waves"]:
        require(0 < width <= x["b"] and prev <= start <= proj <= finish <= (draft or trunk), "wave bounds")
        prev = finish
        mtp += proj - start
        pca += finish - proj
    require(x["waves"][0][0] == x["b"], "missing wave zero")
    require(all(l["k"] <= len(x["waves"]) for l in x["lanes"] if l["kind"] == "m"), "draft beyond last wave")
    x.update(draft_ms=(draft or trunk) / 1e6, split_ms=(trunk - (draft or trunk)) / 1e6,
             trunk_ms=(head - trunk) / 1e6, head_ms=(verify - head) / 1e6, verify_ms=(end - verify) / 1e6,
             mtp_ms=mtp / 1e6, pca_ms=pca / 1e6, decisions_ms=((draft or trunk) - mtp - pca) / 1e6,
             outside_ms=x["sync_ms"] - end / 1e6)
    x["routes"] = [vector(i, 2, "/") for i in fields["routes"].split(",")] if fields["routes"] != "-" else []
    h = [(a, b) for _, a, b in shape if a]
    require(len(x["routes"]) == len(h), "layer count")
    unique, chunks, useful, metadata = vector(fields["bytes"], 4)
    x["added"] = vector(fields["added"], 6)
    require(sum(x["added"]) == unique and 0 <= useful <= unique <= chunks and metadata >= 0, "traffic totals")
    if "first" in fields:
        require(2 <= x["b"] <= 4, "unexpected lane union")
        x["first"] = {}
        caps = [l["k"] for l in x["lanes"]]
        if fields["first"] != "-":
            for entry in fields["first"].split(","):
                code, amount = vector(entry, 2, "/")
                require(0 < code < 5 ** x["b"] and amount > 0, "lane union key")
                sig = tuple(code // (5 ** i) % 5 for i in range(x["b"]))
                require(sig not in x["first"] and all(d <= k for d, k in zip(sig, caps)), "lane union depth")
                x["first"][sig] = amount
        for d in range(1, 6):
            require(prefix_bytes(x, [min(k, d) for k in caps]) == sum(x["added"][:d+1]), "lane union sum")
        require(prefix_bytes(x, [l["a"] for l in x["lanes"]]) == useful, "accepted lane union")
    for idx, expected in enumerate((unique, chunks)):
        require(sum(pair[idx] * a * b * 7 // 8 for pair, (a, b) in zip(x["routes"], h)) == expected, "width-weighted traffic")
    require(all(10 <= u <= c <= x["r"] * 10 for u, c in x["routes"]), "expert counts")
    x.update(u=fmean(u for u, c in x["routes"]) if h else 0, chunks=fmean(c for u, c in x["routes"]) if h else 0,
             streams_mb=unique / 1e6, chunks_mb=chunks / 1e6, rejected_only_mb=(unique - useful) / 1e6, meta_mb=metadata / 1e6)
    if "overlap_ns" in fields:
        require(fields["overlap_ns"].count(",") == 1, "overlap count")
        for typ, raw in zip(("gdp", "smqa"), fields["overlap_ns"].split(",")):
            for name, t in zip(("blocks", "routed", "exposed", "join_tail"), vector(raw, 4, "/")):
                require(t >= 0, "negative interval")
                x[f"{typ}_{name}_ms"] = t / 1e6
    x["stats"] = {}
    x["entropy"] = {}
    if fields["stats"] != "-":
        for st in fields["stats"].split(","):
            b, d, rest = st.split("/", 2)
            b, d = int(b), int(d)
            if rest.count("/") == 4:
                rest, ent = rest.rsplit("/", 1)
                x["entropy"][b, d] = float(ent)
                require(math.isfinite(float(ent)), "non-finite entropy")
            prob = vector(rest, 4, "/", float)
            require(all(map(math.isfinite, prob)), "non-finite draft stats")
            require(0 <= prob[0] <= 1 and 0 <= prob[1] <= 1 and -1 <= prob[3] <= 1, "probability out of range")
            require((b, d) not in x["stats"], "duplicate draft stats")
            x["stats"][b, d] = prob
    require(set(x["stats"]) == {(b, d) for b, l in enumerate(x["lanes"]) if l["kind"] == "m" for d in range(l["k"])}, "missing draft stats")
    x["unused"] = {}
    if "unused" in fields:
        for raw in fields["unused"].split(","):
            b, rest = raw.split("/", 1)
            b = int(b)
            require(x["graph"] == 7 and 0 <= b < x["b"] and b not in x["unused"], "unused proposal index")
            require(x["lanes"][b]["k"] == 0 and x["lanes"][b]["kind"] == "z", "unused proposal lane")
            vals = vector(rest, 4, "/", float)
            require(all(map(math.isfinite, vals)) and 0 < vals[0] <= 1 and 0 <= vals[1] <= 1, "unused proposal stats")
            x["unused"][b] = vals
    return x


def read(lines, name="log"):
    batch = None
    for lineno, line in enumerate(lines, 1):
        where = line.find("[af-cycle")
        if where < 0:
            continue
        try:
            tag, *args = line[where:].split()
            if tag not in ("[af-cycle-batch]", "[af-cycle]"):
                continue
            fields = dict(s.split("=", 1) for s in args)
            if tag == "[af-cycle-batch]":
                require(batch is None, "incomplete previous batch")
                require(fields["v"] == "1", "unknown format")
                shape = [(s[0], *vector(s[1:], 2, "/")) for s in fields["shape"].split(",")]
                batch = dict(file=name, line=lineno, id=int(fields["id"]), mode=int(fields["mode"]), shape=shape,
                             expected=int(fields["steps"]), dropped=int(fields["dropped"]), steps=[])
            else:
                require(batch is not None and int(fields["id"]) == batch["id"], "missing batch header")
                x = decode(fields, batch["shape"])
                require(x["i"] == len(batch["steps"]), "non-contiguous trace")
                if x["valid"]:
                    require((batch["mode"] == 2) == ("overlap_ns" in fields), "overlap level")
                batch["steps"].append(x)
            if len(batch["steps"]) == batch["expected"]:
                yield batch
                batch = None
        except (ValueError, KeyError, IndexError) as e:
            raise ValueError(f"{name}:{lineno}: {e}") from e
    require(batch is None, f"{name}: truncated last batch")


def join_visit(batches, visit):
    """Link short, cold decode cases to busy intervals without prompt text or token ids.

    The prefill emits one token per client. In these cases every slot enters
    once. Match all counters and order, ignoring unrelated warmup and checks.
    A dropped step, truncated request or unreadable shape cannot be guessed.
    """
    runs = []
    for r in visit["runs"]:
        m = re.fullmatch(r"decode/c(\d+)(?:\+program)?", r.get("case", ""))
        if m:
            runs.append(((int(m[1]), r["prompt_tokens"], r["generated_tokens"], r["mtp"]["cycles"]), r))
    require(runs, "visit has no short decode cases")
    wanted = Counter(key for key, r in runs)
    matched = []
    for batch in batches:
        xs = batch["steps"]
        first = {}
        for x in xs:
            for lane in x["lanes"]:
                require("slot" in lane, "visit matching requires a trace with slot numbers")
                first.setdefault(lane["slot"], lane["pos"])
        n = len(first)
        key = (n, sum(first.values()), n + sum(x["emit"] for x in xs), sum(x["b"] for x in xs))
        if key in wanted:
            require(not batch["dropped"], "dropped steps in matched case")
            matched.append((key, batch))
    require(len(matched) == len(runs), f"visit has {len(runs)} decode runs, found {len(matched)} matching intervals")
    for (key, batch), (expected, r) in zip(matched, runs):
        require(key == expected, f"wrong visit order or counters at batch {batch['id']}")
        batch.update(case=r["case"], rep=r["rep"])
    return [batch for key, batch in matched]


def summary(rows, bw):
    good = [x for x in rows if x["valid"]]
    ms = [x["core_ms"] for x in rows]
    lanes = [l for x in rows for l in x["lanes"]]
    out = dict(steps=len(rows), fused=len(good), core_ms=fmean(ms), median_ms=median(ms),
               p95_ms=sorted(ms)[math.ceil(0.95 * len(ms)) - 1], rows=fmean(x["r"] for x in rows),
               emitted=fmean(x["emit"] for x in rows), catchup=fmean(x["catch"] for x in rows),
               k=fmean(l["k"] for l in lanes), a=fmean(l["a"] for l in lanes))
    gaps = [x["gap_ms"] for x in rows if x["gap_ms"] is not None]
    if gaps:
        out["mean_gap_before_ms"] = fmean(gaps)
    for kind in sorted(set(l["kind"] for l in lanes)):
        ls = [l for l in lanes if l["kind"] == kind]
        out[kind] = dict(lanes=len(ls), proposed=sum(l["k"] for l in ls), accepted=sum(l["a"] for l in ls))
    if good:
        out["k0_skipped_verifications"] = sum(len(x["unused"]) for x in good)
        for key in ("u", "chunks", "streams_mb", "chunks_mb", "rejected_only_mb", "meta_mb", "draft_ms", "split_ms", "trunk_ms",
                    "head_ms", "verify_ms", "mtp_ms", "pca_ms", "decisions_ms", "outside_ms", "post_ms", "sync_ms", "core_ms"):
            out["fused_" + key] = fmean(x[key] for x in good)
        out["estimated_routed_ms"] = (out["fused_streams_mb"] + out["fused_meta_mb"]) / bw
        out["fused_added_mb"] = [fmean(xs) / 1e6 for xs in zip(*(x["added"] for x in good))]
        out["fused_waves"] = dict(Counter("/".join(str(w[0]) for w in x["waves"]) for x in good))
        if good[0]["routes"]:
            for i in (0, 1):
                out[("layer_unique", "layer_chunks")[i]] = [fmean(p[i] for p in pairs) for pairs in zip(*(x["routes"] for x in good))]
        for key in sorted({k for x in good for k in x if k.startswith(("gdp_", "smqa_"))}):
            out[key] = fmean(x[key] for x in good if key in x)
    return out


def calibration(rows):
    # Block survival is a verifier diagnostic. Observed prefixes are counted
    # separately since a later block draw can accept a previously weak prefix.
    groups = defaultdict(list)
    for x in rows:
        for (b, d), (pmax, q, log_q, sw) in x.get("stats", {}).items():
            l = x["lanes"][b]
            observed = (pmax, q, sw, int(l.get("tau", l["a"]) > d), int(l["a"] > d), l["stop"])
            keys = [f"q{min(9, int(q * 10))}"]  # descriptive only, never a gate on this draw
            if "slot" in l:
                keys.extend((f"slot{l['slot']}", f"prior{min(9, int(l['ema'][d] * 10))}"))
            if d:
                pm_prev, q_prev, _, _ = x["stats"][b, d-1]
                keys.extend((f"prev_q{min(9, int(q_prev * 10))}", f"prev_pmax{min(9, int(pm_prev * 10))}"))
            for key in keys:
                groups[f"d{d+1}/{key}"].append(observed)
    fields = ("pmax", "q", "sw", "survived", "emitted", "stopped")
    return {key: dict(n=len(values), **dict(zip(fields, map(fmean, zip(*values))))) for key, values in sorted(groups.items())}


def report(batches, args):
    out = {"batches": [], "groups": {}, "reference_gb_s": args.bw}
    groups = defaultdict(list)
    for batch in batches:
        xs = batch["steps"]
        peak = max((x["b"] for x in xs), default=0)
        selected = [x for x in xs if args.tails or x["b"] == peak]
        if len(selected) < args.min_steps:
            selected = []
        selected = selected[args.skip:]
        out["batches"].append({k: batch[k] for k in ("file", "line", "id", "mode", "expected", "dropped", "case", "rep") if k in batch} |
                              dict(peak=peak, selected=len(selected)))
        for x in selected:
            label = f"mode{batch['mode']}/B{x['b']}"
            if "case" in batch:
                label = batch["case"] + "/" + label
            groups[label].append(x)
            if args.rows:
                groups[f"{label}/R{x['r']:02}"].append(x)
    for label, xs in sorted(groups.items()):
        group = out["groups"][label] = summary(xs, args.bw)
        if args.calibration:
            group["calibration"] = calibration(xs)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="+")
    ap.add_argument("--visit", action="append", help="one matching visit JSON per log, in order. Restricts output to short decode runs")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--rows", action="store_true", help="also split by actual trunk row count")
    ap.add_argument("--calibration", action="store_true", help="survival by depth, slot, prior, previous confidence and sampled q")
    ap.add_argument("--min-steps", type=int, default=1, help="minimum selected steps per batch before skipping")
    ap.add_argument("--skip", type=int, default=0, help="discard first N qualifying steps per batch")
    ap.add_argument("--tails", action="store_true", help="include all steps, including ramp and tail")
    ap.add_argument("--bw", type=float, default=239.7, help="GB/s for estimated routed weight time")
    ap.add_argument("--check-only", action="store_true", help="validate only, no timings, require fused coverage and no dropped steps")
    args = ap.parse_args(argv)
    if args.visit and len(args.visit) != len(args.log):
        ap.error("supply one --visit per log")
    if args.min_steps < 1 or args.skip < 0 or not math.isfinite(args.bw) or args.bw <= 0:
        ap.error("invalid threshold")
    try:
        batches = []
        for i, file in enumerate(args.log):
            with open(file, errors="replace") as f:
                found = list(read(f, file))
            require(found, f"{file}: no cycle trace")
            if args.visit:
                with open(args.visit[i]) as f:
                    found = join_visit(found, json.load(f))
            batches.extend(found)
        if args.check_only:
            graphs = Counter(x["graph"] for batch in batches for x in batch["steps"])
            require(not any(b["dropped"] for b in batches), "trace overflow")
            require(graphs[6] + graphs[7] > 0, "no fused coverage")
            print(f"ok, {len(batches)} batches, fused V6 {graphs[6]}, fused V7 {graphs[7]}, fallback {graphs[0]}")
            return 0
        result = report(batches, args)
        require(result["groups"], "no steps passed the filters")
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(e, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    print("group          steps fused  rows  emit  core ms   MTP+PCA  split   trunk    head  verify  other   post   union    est.MoE")
    for label, s in result["groups"].items():
        line = f"{label:<15} {s['steps']:4} {s['fused']:5} {s['rows']:5.2f} {s['emitted']:5.2f} {s['core_ms']:8.3f}"
        if s["fused"]:
            for k in ("draft_ms", "split_ms", "trunk_ms", "head_ms", "verify_ms", "outside_ms", "post_ms", "u"):
                line += f" {s['fused_' + k]:7.3f}"
            line += f" {s['estimated_routed_ms']:8.3f}"
        print(line)
        if args.calibration:
            print(json.dumps(s["calibration"], sort_keys=True))
    print(f"core includes all selected steps. Phase means require fused coverage. Routed time estimated at {args.bw:g} GB/s inside trunk.")
    print("dropped", sum(b["dropped"] for b in batches), "steps in", len(batches), "batches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
