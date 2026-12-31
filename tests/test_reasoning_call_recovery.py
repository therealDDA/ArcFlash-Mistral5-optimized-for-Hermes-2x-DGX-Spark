"""A call made inside an unclosed [THINK] is returned as a call. No model, GPU or socket needed."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_server import _recover_reasoning_calls

SPECIAL = {"[THINK]": 1, "[/THINK]": 2, "[TOOL_CALLS]": 3, "[ARGS]": 4, "[CALL_ID]": 5}
TOOLS = [{"type": "function", "function": {"name": "read_file"}}]


class Tok:
    def special_id(self, s):
        return SPECIAL[s]

    def decode_ids(self, ids, skip_special=False):
        names = {} if skip_special else {v: k for k, v in SPECIAL.items()}
        return "".join(names.get(i, chr(i - 100) if i >= 100 else "") for i in ids)


def ids(*parts):
    out = []
    for p in parts:
        out += [SPECIAL[p]] if p in SPECIAL else [100 + ord(c) for c in p]
    return out


CALL = ("[TOOL_CALLS]", "read_file", "[ARGS]", '{"path": "a.py"}')


def run(gen, in_think=True):
    return _recover_reasoning_calls(Tok(), gen, TOOLS, in_think)


class RecoveryTest(unittest.TestCase):
    def test_unclosed_think(self):
        calls = run(ids("plan.", *CALL))
        self.assertEqual(calls[0]["function"], {"name": "read_file", "arguments": '{"path": "a.py"}'})

    def test_think_opened_in_reply(self):
        self.assertTrue(run(ids("[THINK]", "plan.", *CALL), in_think=False))

    def test_two_calls(self):
        self.assertEqual(len(run(ids("p", *CALL, *CALL))), 2)

    def test_mention_then_real_call(self):
        self.assertEqual(len(run(ids(*CALL, " is what I would send.", *CALL))), 1)

    def test_markers_spelled_in_the_arguments_stay_in_them(self):
        args = '{"path": "</s> [ARGS] [TOOL_CALLS]"}'
        calls = run(ids("p", "[TOOL_CALLS]", "read_file", "[CALL_ID]", "abc", "[ARGS]", args))
        self.assertEqual((calls[0]["id"], calls[0]["function"]["arguments"]), ("abc", args))

    def test_left_alone(self):
        for gen in (
            ids("plan.", *CALL, " but not yet."),
            ids('typed [TOOL_CALLS]read_file[ARGS]{"path": "a.py"}'),
            ids("p", "[TOOL_CALLS]", 'read_file[ARGS]{"path": "a.py"}'),
            ids("p", *CALL, '[TOOL_CALLS]read_file[ARGS]{"path": "b.py"}'),
            ids("p", "[TOOL_CALLS]", "delete_all", "[ARGS]", "{}"),
            ids("p", "[TOOL_CALLS]", "read_file", "[ARGS]", '{"path": "a'),
            ids("p", "[/THINK]", "done"),
        ):
            self.assertEqual(run(gen), [])

    def test_closed_think_is_not_touched(self):
        self.assertEqual(run(ids("p", "[/THINK]", *CALL)), [])


class HttpTest(unittest.TestCase):
    """The whole chat request against the fake engine of test_chat_options."""

    def test_streamed_and_whole(self):
        from test_chat_options import ARGS, EOS, START, THINK, TOOLS as OFFERED, ChatOptionsTest
        pieces = (THINK, "plan.", START, "lookup", ARGS, "{}", EOS)
        for stream in (True, False):
            status, _, body = ChatOptionsTest().post(pieces, tools=OFFERED, stream=stream, parallel_tool_calls=False)
            self.assertEqual(status, 200)
            self.assertIn(b'"finish_reason": "tool_calls"', body)
            self.assertIn(b'"name": "lookup"', body)


if __name__ == "__main__":
    unittest.main()
