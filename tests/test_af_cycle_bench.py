"""Check sample retention on a fake visit. No sockets, files or processes."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arcflash" / "bench"))
import ab


class CycleSamples(unittest.TestCase):
    def visit(self, matrix=None, group=None, arm=None):
        samples = [ab.metrics.parse(f"{r} 8388608 61 2400 97 81 0x0 1", 100. + r) for r in (0, 1)]
        obs = NS(hottest=lambda: 61., wait=Mock(), between=Mock(return_value=samples))
        plan = dict(settings={"AF_PROFILE": dict(value="max", source="command")}, knobs={})
        live = dict(id=1, health={}, boot=dict(engine="mock", plan=plan), checked=False, settled=False)
        runner = NS(st=dict(next=1), m=NS(name="fake", env=matrix or {}), key=lambda g: "test",
                    save=Mock(), out=".", ensure=Mock(), live=live, opts={"registry": {"AF_CYCLE_TRACE"}},
                    clear=Mock(), sock=None, sampler=obs, pair=NS(guard_lines=lambda: []),
                    warm=lambda cases: 0, prompts={}, decoder=NS(decode=Mock()), say=Mock(), forget=Mock(),
                    same_hardware=Mock(), split_scores=Mock(), odd_copies=Mock(return_value=[]), cool=Mock())
        with patch.object(ab.ec, "health", return_value={"af_digest": "test"}), patch.object(ab, "write_json") as save:
            result = ab.Runner.visit(runner, NS(base_env=group or {}), NS(name="solo", env=arm or {}), "solo", [])
        obs.between.assert_called_once()
        save.assert_called_once()
        return json.loads(json.dumps(result, allow_nan=False))

    def test_explicit_trace_and_control(self):
        self.assertNotIn("host_samples", self.visit())
        for kw, value in (("matrix", "0"), ("group", "1"), ("arm", "2")):
            rec = self.visit(**{kw: {"AF_CYCLE_TRACE": value}})
            self.assertEqual([s["rank"] for s in rec["host_samples"]], [0, 1])
            self.assertEqual(rec["host_samples"][0]["clock"], 2400)


if __name__ == "__main__":
    unittest.main()
