"""Public code generation workloads of the decode suite, entirely offline."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arcflash" / "bench"))
import prompts
import suites


class Program(unittest.TestCase):
    def test_prompt_set(self):
        a, b, c = suites.expand(["decode c1x2 c1+programx4 c4+programx2"])
        self.assertEqual([a.name, b.name, c.name], ["decode/c1", "decode/c1+program", "decode/c4+program"])
        self.assertEqual([len(x.wants) for x in (a, b, c)], [2, 4, 8])
        self.assertEqual(suites.ASKS["program"][1], suites.ASKS[""][1])
        self.assertTrue(all(w["kind"] == "chat" for w in a.wants.values()))
        self.assertFalse(any("+program" in x.name for x in suites.expand(["decode"])))
        tok, prefixes = prompts.Words(), set()
        for w in [*b.wants.values(), *c.wants.values()]:
            ids = prompts.build(tok, w)
            self.assertEqual(ids, prompts.build(prompts.Words(), w))
            self.assertEqual(ids[-2:], tok.empty_thinking_block())
            self.assertLessEqual(len(ids), w["tokens"])
            self.assertGreater(len(ids), w["tokens"] - 4)
            prefixes.add(tuple(ids[:32]))
            text = tok.decode_ids(ids)
            self.assertIn(("Python", "C++17", "Go", "JavaScript")[w["topic"] % 4], text)
            self.assertIn("Return only source code.", text)
        self.assertEqual(len(prefixes), 12)

    def test_too_small(self):
        with self.assertRaises(ValueError):
            prompts.build(prompts.Words(), {"kind": "program", "tokens": 32, "seed": "short"})


if __name__ == "__main__":
    unittest.main()
