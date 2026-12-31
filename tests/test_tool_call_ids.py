"""Tool call ids must be unique across replies, not per-reply counters.

Before: a call the model wrote without [CALL_ID] got call_0, call_1, ... in
every reply (streamed via _ToolCallStreamer, whole via split_reply),
so a conversation's second tool turn reused the first turn's ids and clients
that key results by id (Claude Code does) matched them to the wrong call.
Now: call_ + 24 random hex digits, as forced calls already did.

No model, GPU or socket needed.
"""

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import _ToolCallStreamer
from tekken_tokenizer import TekkenTokenizer

HEX24 = re.compile(r"^call_[0-9a-f]{24}$")
MARKERS = {"[THINK]": 1, "[/THINK]": 2, "[TOOL_CALLS]": 3, "[ARGS]": 4, "[CALL_ID]": 5}
ONE_CALL = ("[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city":"Beijing"}')
TWO_CALLS = (*ONE_CALL, "[TOOL_CALLS]", "get_time", "[ARGS]", '{"tz":"UTC"}')


def tokenizer():
    """The fallback tokenizer over single bytes, with the control tokens a reply is split on."""
    tok = TekkenTokenizer.__new__(TekkenTokenizer)
    tok._mc_tok = None
    tok.special_by_str = MARKERS
    tok.special_by_id = {v: k for k, v in MARKERS.items()}
    tok.id_to_bytes = {1000 + b: bytes([b]) for b in range(256)}
    return tok


def ids(*parts):
    """Reply ids: a marker is its control token, anything else is text."""
    return [t for p in parts for t in ([MARKERS[p]] if p in MARKERS else [1000 + b for b in p.encode()])]


def whole(*parts):
    return tokenizer().split_reply(ids(*parts))[2]


def streamed(*parts):
    """The tool call deltas of a reply, fed token by token as the HTTP handler does."""
    tok = tokenizer()
    s, deltas = _ToolCallStreamer(tok), []
    for t in ids(*parts):
        if t == MARKERS["[TOOL_CALLS]"]:
            s.start_call()
        else:
            deltas += s.feed(tok.decode_ids([t], skip_special=True), t)
    return deltas + s.finish()[0]


class ToolCallIdTest(unittest.TestCase):
    # ---- whole (non-streamed) path -------------------------------------
    def test_whole_reply_id_shape(self):
        calls = whole(*ONE_CALL)
        self.assertEqual(len(calls), 1)
        self.assertRegex(calls[0]["id"], HEX24)

    def test_two_whole_replies_do_not_share_an_id(self):
        a = whole(*ONE_CALL)[0]["id"]
        b = whole(*ONE_CALL)[0]["id"]
        self.assertNotEqual(a, b, "a second tool turn reused the first turn's id")

    def test_calls_in_one_reply_differ(self):
        ids_ = [c["id"] for c in whole(*TWO_CALLS)]
        self.assertEqual(len(ids_), 2)
        self.assertEqual(len(set(ids_)), 2, "two calls in one reply share an id")

    def test_model_supplied_call_id_is_kept(self):
        reply = ("[TOOL_CALLS]", "get_weather", "[CALL_ID]", "call_abc123", "[ARGS]", '{"city":"Beijing"}')
        self.assertEqual(whole(*reply)[0]["id"], "call_abc123")
        self.assertEqual([d["id"] for d in streamed(*reply) if "id" in d], ["call_abc123"])

    # ---- streamed path -------------------------------------------------
    def _stream_one_reply(self):
        return [d["id"] for d in streamed(*ONE_CALL) if "id" in d]

    def test_streamed_id_shape(self):
        ids_ = self._stream_one_reply()
        self.assertTrue(ids_)
        self.assertRegex(ids_[0], HEX24)

    def test_two_streamed_replies_do_not_share_an_id(self):
        self.assertNotEqual(self._stream_one_reply()[0], self._stream_one_reply()[0])

    def test_streamed_delta_index_still_sequential(self):
        # The OpenAI delta "index" field must stay 0-based inside one reply;
        # only the id became random.
        idx = [d["index"] for d in streamed(*TWO_CALLS)]
        self.assertEqual(min(idx), 0)
        self.assertEqual(max(idx), 1)


if __name__ == "__main__":
    unittest.main()
