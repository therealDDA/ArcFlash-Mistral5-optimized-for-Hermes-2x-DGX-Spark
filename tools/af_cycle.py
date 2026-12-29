#!/usr/bin/env python3
"""Read paired AF_CYCLE_TRACE logs offline. No GPU, engine or Python packages required.

  python3 -IB tools/af_cycle.py rank0.txt --peer rank1.txt --min-steps 80 --skip 5
  python3 -IB tools/af_cycle.py rank0.txt --peer rank1.txt --rows --calibration --json
  python3 -IB tools/af_cycle.py rank0.txt --peer rank1.txt --visit visit-001.json --calibration
  python3 -IB tools/af_cycle.py rank0.log --peer rank1.log --check-only     # useful for emulation

An idle-to-idle interval can include writers arriving or finishing. By default
only steps at its peak concurrency contribute. Batches and partial coverage
are shown explicitly. All durations include diagnostic overhead.
"""
import argparse
from collections import Counter, defaultdict
from itertools import zip_longest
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


def host_record(fields):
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
    require(1 <= x["b"] <= 8 and x["graph"] in (0, 6, 7) and x["valid"] in (0, 1), "step header")
    require(host >= 0 and post >= 0 and gap >= -1 and x["emit"] >= 0 and x["catch"] >= 0, "host counters")
    x["f"] = int(fields.get("f", 0))
    return x


def timing(x, fields, shape):
    require(x["graph"] in (6, 7), "graph")
    # A copy-only graph starts at the decision node and has no draft timestamps.
    mask = int(fields.get("draft_mask", (1 << x["b"]) - 1))
    if "draft_mask" in fields:
        require(x["graph"] == 7 and 0 <= mask < (1 << x["b"]) - 1, "copy draft mask")
        if "lanes" in x:
            require(any(l["kind"] == "c" for l in x["lanes"]), "copy draft without copies")
            for b, lane in enumerate(x["lanes"]):
                active = bool(mask & (1 << b))
                require(lane["kind"] == "z" or active == (lane["kind"] in ("m", "g")), "copy draft lane")
                require(lane["k"] <= (6 if lane["kind"] == "c" else 4), "copy depth")
    x["draft_mask"] = mask
    width0 = bin(mask).count("1")
    x["waves"] = [] if fields["waves"] == "-" else [vector(w, 4, "/") for w in fields["waves"].split(",")]
    draft, trunk, head, verify, end = vector(fields["ns"], 5)
    require(0 <= draft <= trunk <= head <= verify <= end, "stage order")
    prev = mtp = pca = 0
    for width, start, proj, finish in x["waves"]:
        require(0 < width <= width0 and prev <= start <= proj <= finish <= (draft or trunk), "wave bounds")
        prev = finish
        mtp += proj - start
        pca += finish - proj
    require((x["waves"][0][0] if x["waves"] else 0) == width0, "missing wave zero")
    require(not x["waves"] or (x["waves"][0][1] == 0 and len(x["waves"]) <= 5), "first stamp or wave count")
    x.update(draft_ms=(draft or trunk) / 1e6, split_ms=(trunk - (draft or trunk)) / 1e6,
             trunk_ms=(head - trunk) / 1e6, head_ms=(verify - head) / 1e6, verify_ms=(end - verify) / 1e6,
             mtp_ms=mtp / 1e6, pca_ms=pca / 1e6, decisions_ms=((draft or trunk) - mtp - pca) / 1e6,
             gpu_ms=end / 1e6)
    stamps = [draft, trunk, head, verify, end]
    stamps += [v for wave in x["waves"] for v in wave[1:]]
    if "routed_ns" in fields:
        entries = [] if fields["routed_ns"] == "-" else fields["routed_ns"].split(",")
        require(len(entries) == sum(bool(h) for _, h, _ in shape), "routed stamp count")
        done, split, prev = [], [], 0
        for entry in entries:
            t, flag = vector(entry, 2, "/")
            require(prev <= t <= head - trunk and flag in (0, 1), "routed stamp or split path")
            done.append(t)
            split.append(flag)
            prev = t
        x.update(routed_ns=done, split_flags=split)
        stamps.extend(done)
    x["grid_ns"] = math.gcd(*stamps)


def decode(fields, shape):
    x = host_record(fields)
    if not x["valid"]:
        require(x["graph"] == 0, "instrumented graph reported invalid data")
        return x
    timing(x, fields, shape)
    require(all(l["k"] <= len(x["waves"]) for l in x["lanes"] if l["kind"] == "m"), "draft beyond last wave")
    x["outside_ms"] = x["sync_ms"] - x["gpu_ms"]
    # The sync envelope contains the whole graph. Allow 10 us for the two timer domains.
    require(x["outside_ms"] >= -0.010, "GPU duration exceeds host sync by more than 10 us")
    x["routes"] = [vector(i, 2, "/") for i in fields["routes"].split(",")] if fields["routes"] != "-" else []
    h = [(a, b) for _, a, b in shape if a]
    require(len(x["routes"]) == len(h), "layer count")
    unique, chunks, useful, metadata = vector(fields["bytes"], 4)
    radix = 7 if "draft_mask" in fields else 5
    x["added"] = vector(fields["added"], 7 if radix == 7 else 6)
    require(sum(x["added"]) == unique and 0 <= useful <= unique <= chunks and metadata >= 0, "traffic totals")
    if "first" in fields:
        require(2 <= x["b"] <= 4, "unexpected lane union")
        x["first"] = {}
        caps = [l["k"] for l in x["lanes"]]
        if fields["first"] != "-":
            for entry in fields["first"].split(","):
                code, amount = vector(entry, 2, "/")
                require(0 < code < radix ** x["b"] and amount > 0, "lane union key")
                sig = tuple(code // (radix ** i) % radix for i in range(x["b"]))
                require(sig not in x["first"] and all(d <= k for d, k in zip(sig, caps)), "lane union depth")
                x["first"][sig] = amount
        for d in range(1, len(x["added"])):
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
    if "unsplit_join_ns" in fields:
        for typ, t in zip(("gdp", "smqa"), vector(fields["unsplit_join_ns"], 2)):
            require(t >= 0, "unsplit join")
            x[typ + "_unsplit_join_ms"] = t / 1e6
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
            require(x["draft_mask"] & (1 << b), "unused proposal on skipped lane")
            require(x["lanes"][b]["k"] == 0 and x["lanes"][b]["kind"] == "z", "unused proposal lane")
            vals = vector(rest, 4, "/", float)
            require(all(map(math.isfinite, vals)) and 0 < vals[0] <= 1 and 0 <= vals[1] <= 1, "unused proposal stats")
            x["unused"][b] = vals
    return x


def reject(issues, why, *, fields=None, **info):
    """None requests strict validation. A list receives diagnostics for report mode."""
    if issues is None:
        raise ValueError(f"{info}: {why}")
    if fields:
        raw = fields.get("lanes", "")
        info.update({k: fields[k] for k in ("id", "i", "f", "b", "r") if k in fields})
        if raw:
            info["k"] = [v.split("/")[2] if v.count("/") >= 2 else "?" for v in raw.split(",")]
    issues.append(dict(info, reason=str(why)))


def read(lines, name="log", *, peer=False, issues=None):
    """Keep host counters for a bad GPU sample, so its interval can still be matched to DONE counters.

    A broken header, missing row, wrong ordinal or overflow makes the whole interval unsafe.
    The next busy interval has its own id and restarts the fused command counter.
    """
    header, record = (("[af-cycle-peer-batch]", "[af-cycle-peer]") if peer
                      else ("[af-cycle-batch]", "[af-cycle]"))
    batch = None
    seen = set()

    def complete(b):
        if b.get("broken"):
            return False
        if len(b["steps"]) != b["expected"]:
            reject(issues, "truncated interval", file=name, id=b["id"], peer=peer,
                   seen=len(b["steps"]), expected=b["expected"], lost_steps=b["expected"])
            return False
        if b["v"] == 2 and b["fused"] != b["count"]:
            reject(issues, "fused command count", file=name, id=b["id"], peer=peer,
                   seen=b["count"], expected=b["fused"], lost_steps=b["expected"])
            return False
        return True

    for lineno, line in enumerate(lines, 1):
        where = line.find("[af-cycle")
        if where < 0:
            continue
        tag, *args = line[where:].split()
        if tag not in (header, record):
            continue
        if tag == header:
            if batch is not None and complete(batch):
                yield batch
            batch = None
        elif batch is not None and batch.get("broken"):
            # No row under a bad header can be used. Keep the one original error and resync at the next header.
            continue
        fields = {}
        location = dict(file=name, line=lineno, peer=peer)
        try:
            fields = dict(s.split("=", 1) for s in args)
            require(len(fields) == len(args), "duplicate field")
            if tag == header:
                v = int(fields["v"])
                require(v in ((2,) if peer else (1, 2)), "unknown format")
                shape = [(s[0], *vector(s[1:], 2, "/")) for s in fields["shape"].split(",")]
                require(0 < len(shape) <= 52 and all(m in "gs" and h >= 0 and l >= 0 for m, h, l in shape), "shape")
                bid = int(fields["id"])
                require(bid > 0 and bid not in seen, "duplicate or invalid batch id, use one start per file")
                seen.add(bid)
                b = dict(location, id=bid, mode=int(fields["mode"]), v=v, shape=shape, count=0,
                         expected=int(fields["steps"]), dropped=int(fields["dropped"]), steps=[])
                require(b["mode"] in (1, 2) and 0 <= b["expected"] <= 2048, "trace header")
                require(b["dropped"] == 0, f"trace overflow, dropped={b['dropped']}")
                if v == 2:
                    b.update(fused=int(fields["fused"]), epoch_us=vector(fields["epoch_us"], 2))
                    require(0 <= b["fused"] <= b["expected"] and (not peer or b["fused"] == b["expected"]),
                            "bad fused header")
                batch = b
                continue
            require(batch is not None and int(fields["id"]) == batch["id"], "missing batch header")
            if peer:
                x = {k: int(fields[k]) for k in ("f", "b", "r", "graph", "valid")}
                require(x["graph"] in (6, 7), "non-fused worker command")
            else:
                x = host_record(fields)
                require(x["i"] == len(batch["steps"]), "non-contiguous trace")
                x["previous_catch"] = batch["steps"][-1]["catch"] if batch["steps"] else None
            batch["count"] += int(x["graph"] != 0)
            if batch["v"] == 2:
                require(int(fields["f"]) == (batch["count"] if x["graph"] else 0), "fused command ordinal")
        except (ValueError, KeyError, IndexError, OverflowError) as e:
            # steps is the number stored. dropped counts additional unstored rows (cycle_trace.cpp).
            if batch is not None:
                lost = batch["expected"]
            else:
                try:
                    lost = max(0, int(fields["steps"])) + max(0, int(fields["dropped"]))
                except (KeyError, ValueError):
                    lost = None
            reject(issues, e, fields=fields, lost_steps=lost, **location)
            batch = {"broken": True}
            continue
        try:
            if peer:
                require(x["valid"] == 1 and 1 <= x["b"] <= 8 and x["b"] <= x["r"] <= 32, "worker timing invalid")
                timing(x, fields, batch["shape"])
            else:
                x.update(decode(fields, batch["shape"]))
                if x["valid"]:
                    require((batch["mode"] == 2) == ("overlap_ns" in fields), "overlap level")
            if x["valid"] and batch["v"] == 2:
                require("routed_ns" in x, "missing routed timestamps")
                if not peer:
                    require((batch["mode"] == 2) == ("unsplit_join_ns" in fields), "join level")
        except (ValueError, KeyError, IndexError, OverflowError) as e:
            reject(issues, e, fields=fields, **location)
            x.update(valid=0, rejected=str(e))
        batch["steps"].append(x)
    if batch is not None and complete(batch):
        yield batch


def join_peer(batches, workers, *, issues=None):
    """Busy interval and ordinal match, excluding capture-only commands. Never subtract GPU clock epochs."""
    by_id = {b["id"]: b for b in workers}
    require(len(by_id) == len(workers), "duplicate peer batch")
    matched = []
    for b in batches:
        other = by_id.pop(b["id"], None)
        try:
            require(b["v"] == 2, "rank 1 requires v2")
            require(other is not None, "missing peer interval")
            require(all(b[k] == other[k] for k in ("mode", "fused")), "peer header mismatch")
            # weight_loader.cpp divides H in blocks of 128. Rank 0 gets an odd last block.
            require(len(b["shape"]) == len(other["shape"]) and all(
                m0 == m1 and l0 == l1 and bool(h0) == bool(h1) and h0-h1 in (0, 128) and h0 % 128 == 0
                for (m0, h0, l0), (m1, h1, l1) in zip(b["shape"], other["shape"])), "peer shard layout")
        except ValueError as e:
            reject(issues, e, file=b["file"], id=b["id"], lost_steps=len(b["steps"]))
            continue
        for x in b["steps"]:
            if not x["graph"]:
                continue
            y = other["steps"][x["f"] - 1]
            if x.get("rejected"):
                continue
            try:
                require(not y.get("rejected"), "peer sample rejected: " + y.get("rejected", ""))
                require(all(x[k] == y[k] for k in ("f", "b", "r", "graph", "split_flags")), "peer shape or path")
                require(x["draft_mask"] == y["draft_mask"], "peer draft mask")
                require([w[0] for w in x["waves"]] == [w[0] for w in y["waves"]], "peer wave width")
                pairs = [h*l*7//8 for _, h, l in other["shape"] if h]
                y["estimated_streams_mb"] = sum(u*p for (u, _), p in zip(x["routes"], pairs)) / 1e6
                x["peer"] = y
            except ValueError as e:
                reject(issues, e, file=b["file"], id=b["id"], i=x["i"], f=x["f"], r=x["r"],
                       k=[l["k"] for l in x["lanes"]])
                x.update(valid=0, rejected=str(e))
        matched.append(b)
    for b in by_id.values():
        reject(issues, "unmatched peer interval", file=b["file"], id=b["id"])
    return matched


def join_visit(batches, visit, *, issues=None):
    """Match only complete cold decode intervals by client count, prompt length, output length and lane cycles.

    In report mode a missing repetition cannot steal another run's label. Ambiguous duplicate keys
    and order inversions are skipped. The strict checker treats any mismatch as an error.
    """
    runs = []
    for r in visit["runs"]:
        m = re.fullmatch(r"decode/c(\d+)(?:\+program)?", r.get("case", ""))
        if m:
            runs.append(((int(m[1]), r["prompt_tokens"], r["generated_tokens"], r["mtp"]["cycles"]), r))
    require(runs, "visit has no short decode cases")
    found = defaultdict(list)
    for idx, batch in enumerate(batches):
        xs = batch["steps"]
        first = {}
        try:
            for x in xs:
                for lane in x["lanes"]:
                    require("slot" in lane, "visit matching requires slot numbers")
                    first.setdefault(lane["slot"], lane["pos"])
            n = len(first)
            key = (n, sum(first.values()), n + sum(x["emit"] for x in xs), sum(x["b"] for x in xs))
            require(not batch["dropped"], "dropped steps in case")
            found[key].append((idx, batch))
        except ValueError as e:
            reject(issues, e, id=batch["id"])
    wanted = Counter(key for key, _ in runs)
    used = Counter()
    ordered = []
    for key, r in runs:
        if len(found[key]) != wanted[key]:
            reject(issues, f"expected {wanted[key]} matches, found {len(found[key])}", case=r["case"],
                   rep=r["rep"], counters=key, ids=[b["id"] for _, b in found[key]])
            continue
        idx, batch = found[key][used[key]]
        used[key] += 1
        ordered.append((idx, r, batch))
    result = []
    for i, (idx, r, batch) in enumerate(ordered):
        if any(a > idx for a, *_ in ordered[:i]) or any(a < idx for a, *_ in ordered[i+1:]):
            reject(issues, "wrong visit order", case=r["case"], rep=r["rep"], id=batch["id"])
            continue
        batch.update(case=r["case"], rep=r["rep"])
        result.append(batch)
    return result


def load_file(path, *, peer=None, visit=None, issues=None):
    start = len(issues) if issues is not None else 0
    with open(path, errors="replace") as f:
        batches = list(read(f, str(path), issues=issues))
    require(batches or (issues is not None and len(issues) > start), f"{path}: no complete cycle trace")
    if peer:
        # An interval discarded by rank 0 can also overflow on rank 1. Count scheduler steps once.
        lost = {str(x["id"]) for x in (issues or [])[start:] if "lost_steps" in x and "id" in x}
        peer_issues = None if issues is None else []
        with open(peer, errors="replace") as f:
            workers = list(read(f, str(peer), peer=True, issues=peer_issues))
        workers = [b for b in workers if str(b["id"]) not in lost]
        # Rejected worker steps surface at their rank 0 launch. Preserve the original cause there.
        if issues is not None:
            failed = {str(x["id"]): x for x in peer_issues if "lost_steps" in x and "id" in x}
            for b in batches:
                issue = failed.get(str(b["id"]))
                if issue is not None:
                    issue.update(lost_steps=len(b["steps"]), peer_lost_steps=issue["lost_steps"])
            issues.extend(x for x in peer_issues if str(x.get("id")) not in lost and "lost_steps" in x)
            batches = [b for b in batches if str(b["id"]) not in failed]
        batches = join_peer(batches, workers, issues=issues)
    if visit:
        with open(visit) as f:
            batches = join_visit(batches, json.load(f), issues=issues)
    return batches


GPU_PHASES = ("draft_ms", "split_ms", "trunk_ms", "head_ms", "verify_ms", "mtp_ms", "pca_ms",
              "decisions_ms", "gpu_ms")


def robust(values):
    middle = median(values)
    dev = [abs(v - middle) for v in values]
    mad = median(dev)
    # A one-microsecond floor avoids reporting timer quantization as variation.
    return dict(n=len(values), median_ms=middle, mean_ms=fmean(values), mad_ms=mad,
                outliers=sum(d > max(6*mad, .001) for d in dev) if len(values) >= 5 else 0)


def phases(rows, names):
    return {key: robust([x[key] for x in rows]) for key in names}


def routed_gaps(rows):
    # A gap covers all work between consecutive routed completion stamps.
    # It includes intervening non-MoE layers, mixer, collectives and peer stalls.
    deltas = [[(t - prev) / 1e6 for t, prev in zip(x["routed_ns"], [0] + x["routed_ns"])]
              for x in rows if "routed_ns" in x]
    return [robust(xs) for xs in zip(*deltas)]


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
    out["rows_histogram"] = dict(Counter(str(x["r"]) for x in rows))
    out["depth_histogram"] = dict(Counter(str(l["k"]) for l in lanes))
    if good:
        out["k0_skipped_verifications"] = sum(len(x["unused"]) for x in good)
        for key in ("u", "chunks", "streams_mb", "chunks_mb", "rejected_only_mb", "meta_mb"):
            out["fused_" + key] = fmean(x[key] for x in good)
        out["phases"] = phases(good, (*GPU_PHASES, "outside_ms", "post_ms", "sync_ms", "core_ms"))
        for key, p in out["phases"].items():
            out["fused_" + key] = p["median_ms"]
        out["timer_gcd_ns"] = math.gcd(*(x["grid_ns"] for x in good))
        out["outside_by_previous_catch"] = {}
        for name, test in (("first", lambda n: n is None), ("zero", lambda n: n == 0),
                           ("positive", lambda n: n is not None and n > 0)):
            ms = [x["outside_ms"] for x in good if test(x.get("previous_catch"))]
            if ms:
                out["outside_by_previous_catch"][name] = robust(ms)
        out["routed_gaps"] = routed_gaps(good)
        out["split_rows"] = dict(Counter(str(x["r"]) for x in good if any(x.get("split_flags", []))))
        pairs = [x for x in good if "peer" in x]
        if pairs:
            peer = [x["peer"] for x in pairs]
            out["paired"] = len(pairs)
            out["estimated_peer_streams_mb_from_rank0_routes"] = fmean(x["estimated_streams_mb"] for x in peer)
            out["peer_phases"] = phases(peer, GPU_PHASES)
            out["peer_routed_gaps"] = routed_gaps(peer)
            out["peer_timer_gcd_ns"] = math.gcd(*(x["grid_ns"] for x in peer))
            out["duration_delta_0_minus_1"] = {k: robust([x[k] - x["peer"][k] for x in pairs]) for k in GPU_PHASES}
        out["estimated_routed_ms"] = (out["fused_streams_mb"] + out["fused_meta_mb"]) / bw
        out["fused_added_mb"] = [fmean(xs) / 1e6 for xs in zip_longest(*(x["added"] for x in good), fillvalue=0)]
        out["fused_waves"] = dict(Counter("/".join(str(w[0]) for w in x["waves"]) or "none" for x in good))
        if good[0]["routes"]:
            for i in (0, 1):
                out[("layer_unique", "layer_chunks")[i]] = [fmean(p[i] for p in pairs) for pairs in zip(*(x["routes"] for x in good))]
        for key in sorted({k for x in good for k in x if k.startswith(("gdp_", "smqa_"))}):
            out[key] = median(x[key] for x in good if key in x)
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
    starts = list(dict.fromkeys(b["file"] for b in batches))
    for batch in batches:
        xs = batch["steps"]
        peak = max((x["b"] for x in xs), default=0)
        selected = [x for x in xs if args.tails or x["b"] == peak]
        eligible = len(selected)
        if eligible < args.min_steps:
            selected = []
        selected = [x for x in selected[args.skip:] if not x.get("rejected")]
        item = {k: batch[k] for k in ("file", "line", "id", "mode", "expected", "dropped", "case", "rep", "epoch_us") if k in batch}
        item.update(peak=peak, eligible=eligible, selected=len(selected))
        if eligible < args.min_steps:
            item["removed"] = f"--min-steps {args.min_steps}"
        elif not selected:
            item["removed"] = "skip or rejected samples"
        for k in ("core_ms", "sync_ms", "post_ms"):
            item["median_" + k] = median(x[k] for x in selected) if selected else None
        out["batches"].append(item)
        for x in selected:
            label = f"mode{batch['mode']}/B{x['b']}"
            if "case" in batch:
                label = batch["case"] + "/" + label
            if len(starts) > 1:
                label = f"start{starts.index(batch['file'])+1}/" + label
            groups[label].append(x)
            if args.rows:
                groups[f"{label}/R{x['r']:02}"].append(x)
    for label, xs in sorted(groups.items()):
        group = out["groups"][label] = summary(xs, args.bw)
        if args.calibration:
            group["calibration"] = calibration(xs)
    return out


def table(result):
    print("Per repetition, medians in ms on selected steps")
    for b in result["batches"]:
        name = f"{b['file']} id={b['id']} {b.get('case', 'unlabeled')} rep={b.get('rep', '-')} B={b['peak']}"
        if b.get("removed"):
            print(f"  {name} removed by {b['removed']} ({b['eligible']} eligible)")
        else:
            print(f"  {name} n={b['selected']} core={b['median_core_ms']:.3f}"
                  f" sync={b['median_sync_ms']:.3f} post={b['median_post_ms']:.3f}")
    previous = None
    for label, s in result["groups"].items():
        case = label.split("mode", 1)[0].rstrip("/") or "unlabeled"
        if case != previous:
            print(f"\n{case}  (ms, phase medians on fused samples)")
            print("level/B/R      n fused    R    K emit all_core fused_core  draft  split  trunk   head verify outside   post  union est.MoE")
            previous = case
        short = label.removeprefix(case + "/")
        line = (f"{short:<13} {s['steps']:4} {s['fused']:4} {s['rows']:4.1f} {s['k']:4.2f} {s['emitted']:4.1f}"
                f" {s['median_ms']:8.3f}")
        if s["fused"]:
            line += f" {s['fused_core_ms']:10.3f}"
            for k in ("draft_ms", "split_ms", "trunk_ms", "head_ms", "verify_ms", "outside_ms", "post_ms", "u"):
                line += f" {s['fused_' + k]:6.3f}"
            line += f" {s['estimated_routed_ms']:7.3f}"
        print(line)
        if not s["fused"]:
            continue
        for rank, key in enumerate(("phases", "peer_phases")):
            if key not in s:
                continue
            p = s[key]
            if rank:
                print(f"  rank 1 paired {s['paired']}, " + " ".join(
                    f"{k[:-3]}={p[k]['median_ms']:.3f}" for k in GPU_PHASES))
            counts = " ".join(f"{k[:-3]}={v['outliers']}" for k, v in p.items() if v["outliers"])
            grid = s["peer_timer_gcd_ns" if rank else "timer_gcd_ns"]
            print(f"  rank {rank} timer gcd {grid} ns, phase outliers {counts or 'none'}")
        print("  outside by previous catch", " ".join(
            f"{k}={v['median_ms']:.3f}(n={v['n']})" for k, v in s["outside_by_previous_catch"].items()))
        if "calibration" in s:
            print(json.dumps(s["calibration"], sort_keys=True))
    print("Core and phase medians need not add. The routed estimate is inside trunk. Intervals include waits for the peer.")
    print("Outliers exceed six median absolute deviations and 1 us, with n >= 5. No timing samples are trimmed.")
    print("batches", len(result["batches"]), "issues", len(result["rejected"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="+")
    ap.add_argument("--peer", action="append", help="one rank 1 log per rank 0 log, in order. Supply the same file twice if combined")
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
    if args.peer and len(args.peer) != len(args.log):
        ap.error("supply one --peer per log")
    issues = None if args.check_only else []
    try:
        batches = []
        for i, file in enumerate(args.log):
            found = load_file(file, peer=args.peer[i] if args.peer else None,
                              visit=args.visit[i] if args.visit else None, issues=issues)
            if args.check_only and any(b["v"] == 2 for b in found):
                require(args.peer, "--check-only requires --peer for v2")
            batches.extend(found)
        if args.check_only:
            graphs = Counter(x["graph"] for batch in batches for x in batch["steps"])
            require(graphs[6] + graphs[7] > 0, "no fused coverage")
            print(f"ok, {len(batches)} batches, fused V6 {graphs[6]}, fused V7 {graphs[7]}, fallback {graphs[0]},"
                  f" paired {sum('peer' in x for b in batches for x in b['steps'])}")
            return 0
        result = report(batches, args)
        result["rejected"] = issues
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as e:
        for issue in issues or []:
            print("rejected", json.dumps(issue), file=sys.stderr)
        print(e, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        for issue in issues:
            print("rejected", json.dumps(issue), file=sys.stderr)
        if not args.peer:
            print("rank 0 alone, supply --peer to compare local durations", file=sys.stderr)
        table(result)
    if not result["groups"]:
        print("no steps passed the filters", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
