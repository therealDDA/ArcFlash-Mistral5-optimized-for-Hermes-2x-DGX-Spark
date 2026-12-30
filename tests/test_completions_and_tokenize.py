"""Unit tests for POST /tokenize, full /v1/completions (list[int], stream, ignore_eos, stop),
and prompt logprobs (echo+logprobs and prompt_logprobs) without a model or GPU."""

from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import sys
import unittest
from http.client import HTTPResponse
from unittest.mock import Mock, patch

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.abspath(os.path.join(HERE, "..", "server"))
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)

from http_server import EngineError, make_handler  # noqa: E402
from tekken_tokenizer import TekkenTokenizer  # noqa: E402

BOS, EOS = 1, 2


class FakeEngine:
    def __init__(self, tokens=None, nll=None, score_error=None, max_seq_len=1048576):
        self.tokens = list(tokens if tokens is not None else [500, 501])
        self.nll = nll
        self.score_error = score_error
        self.max_seq_len = max_seq_len
        self.last_req = None
        self.last_score_ids = None

    def health(self):
        return {"max_seq_len": self.max_seq_len, "af_score": 0 if self.score_error else 1}

    def score(self, prompt_ids, with_top=False, with_gap=False):
        self.last_score_ids = list(prompt_ids)
        if self.score_error:
            raise EngineError(self.score_error)
        vals = self.nll if self.nll is not None else [0.25 * (i + 1) for i in range(len(prompt_ids) - 1)]
        return {"ok": True, "scored": len(vals), "mean_nll": sum(vals) / len(vals), "nll": vals}

    def stream_tokens(self, req, keepalive_s=0.0):
        self.last_req = dict(req)
        emitted = 0
        for tok in self.tokens:
            if emitted >= req["max_tokens"]:
                break
            yield {"token": tok}
            emitted += 1
        yield {"done": True, "prompt_tokens": len(req["prompt_ids"]), "generated_tokens": emitted, "cached_tokens": 0}


def make_tokenizer():
    tok = TekkenTokenizer.__new__(TekkenTokenizer)
    tok.bos_id, tok.eos_id, tok._mc_tok = BOS, EOS, None
    tok.special_by_str = {"[THINK]": 34, "[/THINK]": 35, "[TOOL_CALLS]": 36, "[ARGS]": 37, "[CALL_ID]": 38}
    tok.encode_text = lambda s: [100 + i for i in range(max(1, len(s.split())))]
    tok.encode_chat = lambda msgs, **kw: ([BOS, 10, 11], [])
    names = {BOS: "<s>", EOS: "</s>", 42: "x", 100: "hello", 101: " world", 102: "!", 500: "ok", 501: "END"}
    tok.decode_ids = lambda ids, **kw: "".join(names.get(i, f"<{i}>") for i in ids if not (kw.get("skip_special") and i in (BOS, EOS)))
    return tok


def post(engine, path, body):
    raw = json.dumps(body).encode("utf-8")
    req = b"POST %s HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: %d\r\n\r\n" % (path.encode(), len(raw))
    c_sock, s_sock = socket.socketpair()
    sock, reply = Mock(wraps=s_sock), io.BytesIO()
    sock.setsockopt = Mock()
    sock.makefile.return_value = io.BytesIO(req + raw)
    sock.sendall.side_effect = reply.write
    handler = make_handler(engine, make_tokenizer(), "test-model")
    env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "67108864"}
    with c_sock, s_sock, patch.dict(os.environ, env), patch.object(handler, "log_message"), contextlib.redirect_stderr(io.StringIO()):
        handler(sock, ("127.0.0.1", 1), None)
    sock.makefile.return_value = io.BytesIO(reply.getvalue())
    with HTTPResponse(sock) as resp:
        resp.begin()
        return resp.status, resp.getheader("Content-Type", ""), resp.read().decode("utf-8")


class TokenizeAndCompletionsTest(unittest.TestCase):
    def test_tokenize_endpoints(self):
        eng = FakeEngine()
        for path in ("/tokenize", "/v1/tokenize"):
            st, _, raw = post(eng, path, {"model": "test-model", "prompt": "hello world", "add_special_tokens": False})
            self.assertEqual(st, 200)
            data = json.loads(raw)
            self.assertEqual(data["tokens"], [100, 101])
            self.assertEqual(data["count"], 2)
            self.assertEqual(data["max_model_len"], 1048576)

        st, _, raw = post(eng, "/tokenize", {"prompt": "hello world", "add_special_tokens": True})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["tokens"], [BOS, 100, 101])

    def test_completions_token_id_list_and_ignore_eos(self):
        eng = FakeEngine(tokens=[EOS, 500])
        st, _, raw = post(
            eng,
            "/v1/completions",
            {"model": "test-model", "prompt": [42, 42, 42], "add_special_tokens": False, "max_tokens": 2, "ignore_eos": True},
        )
        self.assertEqual(st, 200)
        data = json.loads(raw)
        self.assertEqual(eng.last_req["prompt_ids"], [42, 42, 42])
        self.assertEqual(eng.last_req["stop_ids"], [])
        self.assertEqual(data["usage"]["prompt_tokens"], 3)
        self.assertEqual(data["usage"]["completion_tokens"], 2)

    def test_completions_rejects_bad_prompt_list(self):
        eng = FakeEngine()
        for bad in ([True, 1], [-1, 2], ["a", "b"], []):
            st, _, _ = post(eng, "/v1/completions", {"model": "test-model", "prompt": bad, "max_tokens": 1})
            self.assertEqual(st, 400)

    def test_completions_streaming_sse_and_stop(self):
        eng = FakeEngine(tokens=[500, 501])
        st, ctype, raw = post(
            eng,
            "/v1/completions",
            {"model": "test-model", "prompt": [42, 42], "add_special_tokens": False, "max_tokens": 8, "stream": True, "stop": ["END"]},
        )
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", ctype)
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        text = "".join(e["choices"][0]["text"] for e in events)
        self.assertEqual(text, "ok")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(events[-1]["usage"]["prompt_tokens"], 2)
        self.assertIn("data: [DONE]", raw)

    def test_echo_logprobs_prompt_nll(self):
        eng = FakeEngine(tokens=[500], nll=[0.5, 1.25])
        st, _, raw = post(
            eng,
            "/v1/completions",
            {"model": "test-model", "prompt": "hello world", "max_tokens": 1, "temperature": 0, "echo": True, "logprobs": 1},
        )
        self.assertEqual(st, 200)
        data = json.loads(raw)
        self.assertEqual(eng.last_score_ids, [BOS, 100, 101])
        lp = data["choices"][0]["logprobs"]
        self.assertEqual(lp["token_logprobs"][:3], [None, -0.5, -1.25])
        self.assertEqual(len(lp["token_logprobs"]), 4)
        self.assertEqual(data["usage"]["prompt_tokens"], 3)
        self.assertEqual(data["choices"][0]["text"], "hello worldok")

    def test_prompt_logprobs_vllm_format_and_max_tokens_zero(self):
        eng = FakeEngine(nll=[0.4, 0.8])
        st, _, raw = post(
            eng,
            "/v1/completions",
            {"model": "test-model", "prompt": "hello world", "max_tokens": 0, "prompt_logprobs": 0},
        )
        self.assertEqual(st, 200)
        data = json.loads(raw)
        plp = data["choices"][0]["prompt_logprobs"]
        self.assertEqual(len(plp), 3)
        self.assertIsNone(plp[0])
        self.assertEqual(plp[1]["100"]["logprob"], -0.4)
        self.assertEqual(plp[2]["101"]["logprob"], -0.8)
        self.assertEqual(data["usage"]["completion_tokens"], 0)
        self.assertIsNone(eng.last_req)

    def test_score_disabled_returns_501(self):
        eng = FakeEngine(score_error="needs AF_SCORE=1 at the start")
        st, _, raw = post(
            eng,
            "/v1/completions",
            {"model": "test-model", "prompt": "hello world", "max_tokens": 1, "echo": True, "logprobs": 1},
        )
        self.assertEqual(st, 501)
        self.assertIn("AF_SCORE=1", raw)


if __name__ == "__main__":
    unittest.main()
