#!/usr/bin/env python3
"""Small FITQ2 model, two emulated ranks. Invoke inside the isolated GPU emulator as for tools/tinymodel/e2e.py.
Compare a cold serial control to a concurrent pack with exactly the same prompts. The code words of a real-weights
crosstalk test are replaced by distinct target directions from the tiny model's known next-token mapping.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "tinymodel"))
import e2e

SIZES = (39, 31, 32, 33, 18, 34, 27, 41)
CASES = {"pack8": 8, "pack24": 24, "packcut": 8, "packedge": 8, "packarena": 3, "packpeer": 8, "packmove": 8,
         "packpad": 2, "packpad16": 1}
original = e2e.scenario


def scenario(name, prompts, scale):
    if name not in CASES:
        return original(name, prompts, scale)
    if name in ("packpad", "packpad16"):
        # Control on the ordinary serial trunk. Nothing after the fixed prefix is visible to those rows.
        # For the 16-row prefix use NC_GDP_WY_FUSE_CONV=0 so both shapes use the ordinary recurrent GDP.
        pad = [("pack24", 10, 32, 175), ("pack24", 2, 32, 224)] if name == "packpad" else [("packcut", 4, 16, 202)]
        wave = []
        for case, i, rows, length in pad:
            ids = scenario(case, prompts, scale)[0][i]["prompt_ids"][:rows]
            ids.extend(prompts.make(1100 + i, length - rows))
            wave.append(e2e.req(ids, max(2, int(3 * scale))))
        return [wave]
    if name in ("packpeer", "packmove"):
        wave = scenario("packcut", prompts, scale)[0]
        # Keep the 18-row request unchanged. Change every other prompt without changing its length or cut.
        for i, body in enumerate(wave):
            if i != 4:
                ids = prompts.make(870 + i, SIZES[i])
                ids[1], ids[-1] = 1870 + i, 870 + i
                body["prompt_ids"] = ids
        if name == "packmove":
            wave.append(wave.pop(4))
        return [wave]
    count = CASES[name]
    base = 410 + 64 * list(CASES).index(name)
    wave = []
    used = set()
    for i in range(count):
        n = SIZES[i % len(SIZES)]
        if name == "packedge":
            n = (257, 255, 256, 257, 31, 32, 33, 73)[i]
        if name == "packarena":
            # Two short lanes together at the sequence-trunk threshold. The longest also fills MTP in parallel.
            n = (39, 1025, 1023)[i]
        row = prompts.make(base + i, n)
        t = base + i
        while prompts.next[t] in used or prompts.next[t] < 16:
            t += count
        used.add(prompts.next[t])
        row[-1] = t
        # A repeated first token is intentional. Keep each second token distinct for the tap prefix keys.
        row[1] = 1000 + base + i
        wave.append(e2e.req(row, max(2, int(3 * scale)), cache_before_suffix=2 if name == "packcut" else 0))
    return [wave]


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def stop_pair(self):
    # The generic tiny harness sends SIGTERM to both ranks. Signal only the daemon here and require its
    # normal SHUTDOWN command to retire the worker. Retain a bounded timeout in case the test is broken.
    start = time.monotonic()
    if self.p[0].poll() is None:
        self.p[0].terminate()
    while len(self.dead()) < 2 and time.monotonic() - start < 30:
        time.sleep(.05)
    for p in self.p:
        if p.poll() is None:
            p.kill()
            p.wait()
    print(f"  stop after daemon SIGTERM only: {time.monotonic()-start:.3f} s", flush=True)
    return [p.returncode for p in self.p]


def prefixes(ids):
    # Same prefix keys as src/af/af_tap.cpp. The order of slots can change under contention.
    key = 1469598103934665603
    for pos, token in enumerate(ids, 1):
        for byte in token.to_bytes(4, "little"):
            key = ((key ^ byte) * 1099511628211) & ((1 << 64) - 1)
        yield key, pos, token


def verify(folder, enabled):
    doc = json.loads((folder / "result.json").read_text())
    need(not doc["problem"] and not doc["skipped"] and doc["scenarios"], "incomplete run")
    need(doc["exit"] == [0, 0], "rank failure")
    need("[tp] Worker rank 1 received SHUTDOWN." in (folder / "rank1.log").read_text(), "missing worker shutdown")
    need(not any(doc["checker_errors"]) and not any(doc["checker_warnings"]), "emulator checker")
    active = int(doc["knobs"].get("AF_PF_PACK", 0))
    need(bool(active) == enabled, "wrong comparison arm")
    text = (folder / "rank0.log").read_text(errors="replace")
    groups = [(int(n), int(t)) for n, t in re.findall(r"\[PF_PACK\] lanes=(\d+) rows=(\d+)", text)]
    need(bool(groups) == enabled, "the packed path was not exercised or the control used it")
    need(all(2 <= n <= 8 and n <= t <= active for n, t in groups), "bad packed shape")
    if enabled and {"packcut", "packpeer", "packmove"}.intersection(doc["scenarios"]):
        need(any(t == 2*n for n, t in groups), "no grouped two-row suffix")
    if "packarena" in doc["scenarios"]:
        need(not enabled or (2, 2048) in groups, "no full 2048-row pass")
        for rank in range(2):
            log = (folder / f"rank{rank}.log").read_text(errors="replace")
            need(f"[af-arena] rank {rank}:" in log and "canary on" in log, "arena or canaries inactive")
    model = e2e.Prompts(doc["model"])
    outputs = {}
    expected = Counter()
    prompt_rows = 0
    for case, value in doc["scenarios"].items():
        waves = value["waves"]
        need(len(waves) == 1 and len(waves[0]) == CASES[case], "wrong request count")
        inputs = scenario(case, model, 1)[0]
        for i, r in enumerate(waves[0]):
            need("done" in r and not r.get("error") and not r["done"]["cached_tokens"], "error or warm request")
            need(r["prompt_len"] == r["done"]["prompt_tokens"] and len(r["tokens"]) == r["max_tokens"],
                 "wrong prompt length or truncated reply")
            outputs[case,i] = tuple(r["tokens"])
            expected.update(prefixes(inputs[i]["prompt_ids"]))
            prompt_rows += r["prompt_len"]
    tap = e2e.read_tap(folder / "tap.bin")
    seen = Counter((k, r.tokens, r.token) for k, rows in tap.items() for r in rows if not r.decode)
    need(seen == expected and sum(seen.values()) == prompt_rows, "wrong or missing prefill rows")
    need((folder / "tap.bin").stat().st_size == sum(e2e.REC.size + r.raw.nbytes for rows in tap.values() for r in rows),
         "trailing tap data")
    print(folder, "clients", len(outputs), "prefill rows", prompt_rows, "groups (lanes,rows)", groups,
          "distinct replies", len(set(outputs.values())), "exits", doc["exit"])
    return outputs


def isolation(paths):
    """Three cold boots with identical cuts. Change all peers, then move the fixed prompt to the last lane."""
    reference = None
    for path, case, keep in zip(paths, ("packcut", "packpeer", "packmove"), (4, 4, 7), strict=True):
        replies = verify(path, True)
        doc = json.loads((path / "result.json").read_text())
        need(list(doc["scenarios"]) == [case], "use one fresh daemon for each isolation case")
        text = (path / "rank0.log").read_text()
        groups = re.findall(r"\[PF_PACK\] lanes=(\d+) rows=(\d+)", text)
        need(groups == [("7", "202"), ("7", "14")], "isolation requires the same two packed passes")
        wave = scenario(case, e2e.Prompts(doc["model"]), 1)[0]
        inputs = [body["prompt_ids"] for body in wave]
        tap = e2e.read_tap(path / "tap.bin")
        # Position 2 is unique even though all eight BOS tokens are identical. Recover actual admission order.
        order = [r.token for rows in tap.values() for r in rows if not r.decode and r.tokens == 2]
        need(order == [ids[1] for ids in inputs], "unexpected order of admission, retry this cold run")
        ids = inputs[keep]
        slot = next(r.slot for rows in tap.values() for r in rows if not r.decode and r.tokens == 2 and r.token == ids[1])
        fixed = []
        for key, pos, _ in prefixes(ids):
            rows = [r for r in tap[key] if r.slot == slot and not r.decode]
            need(len(rows) == 1, "missing or duplicate committed position")
            r = rows[0]
            need(len(r.raw) == (e2e.D if pos in (16, 18) else 256), "unexpected turn boundary")
            fixed.append((r.hash, r.raw.tobytes()))
        peer_ids = {x[1] for j, x in enumerate(inputs) if j != keep}
        row0 = sum(len(row) - 2 for row in inputs[1:keep])
        reply = replies[case, keep]
        print(case, "slot", slot, "body row", row0, "tail row", 2*(keep-1), "reply", reply)
        if reference is None:
            reference = (ids, peer_ids, fixed, reply, slot, row0, doc["knobs"])
            continue
        orig, peers, recorded, answer, orig_slot, orig_row, knobs = reference
        need(doc["knobs"] == knobs and ids == orig and peers.isdisjoint(peer_ids), "invalid neighbor control")
        need((orig_slot == slot) == (keep == 4) and (orig_row == row0) == (keep == 4), "wrong slot or row")
        changed = [i for i, (x, y) in enumerate(zip(recorded, fixed, strict=True), 1) if x != y]
        need(not changed and reply == answer, f"{case} hidden differences at {changed}, expected {answer}, got {reply}")
    print("All 18 fixed prompt row hashes, captured values and reply tokens match after both changes.")


def main():
    if sys.argv[1:2] == ["isolate"]:
        isolation(list(map(Path, sys.argv[2:])))
        return
    if sys.argv[1:2] == ["verify"]:
        a, b = map(Path, sys.argv[2:])
        control, trial = verify(a, False), verify(b, True)
        need(control == trial, "different replies or missing request")
        for case in {name for name, _ in control}:
            need(len({out[0] for (name, _), out in control.items() if name == case}) == CASES[case],
                 f"{case} control first tokens insufficiently distinct")
        print("All concurrent replies match the isolated controls.")
        return
    e2e.scenario = scenario
    e2e.Ranks.stop = stop_pair
    e2e.main()


if __name__ == "__main__":
    main()
