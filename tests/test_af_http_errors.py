"""HTTP status of errors that the engine reports, and refused requests, without a model, GPU or listening socket."""

import contextlib
import io
import json
import os
import re
import socket
import tempfile
import threading
import unittest
from http.client import HTTPResponse
from unittest.mock import Mock, patch

import test_limits
from http_server import EngineClient, make_handler
from tekken_tokenizer import TekkenTokenizer

THINK, END, EOS = test_limits.THINK, test_limits.END, test_limits.EOS
PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/messages")
CLOSED = "the engine closed the request before it finished"
# What the engine says (src/main.cpp, src/engine.cu) -> status, type for OpenAI clients, type for Anthropic clients
CASES = {"context_length_exceeded: the prompt is too long": (400, "invalid_request_error", "invalid_request_error"),
         "context_exceeds_pool: the prompt does not fit the KV pool": (400, "invalid_request_error", "invalid_request_error"),
         "kv_pool_exhausted: no KV pages left for this prompt": (503, "server_error", "overloaded_error"),
         "shutting_down: the engine is stopping": (503, "server_error", "overloaded_error"),
         "numeric_fault: the model state of this request was damaged": (500, "server_error", "api_error"),
         "the engine lost its other rank and has to be started again": (500, "server_error", "api_error"),
         "image 0 could not be read": (500, "server_error", "api_error"),
         "no free KV pages": (500, "server_error", "api_error")}


class Engine:
    """Sends the tokens, then `end`: "done", an error message, None for a connection that just closes, or an exception"""

    def __init__(self, tokens, end="done"):
        self.tokens, self.end = tokens, end

    def health(self):
        return {"max_seq_len": 4096}

    def stream_tokens(self, req, keepalive_s=0.0):
        for tok in self.tokens:
            yield {"token": tok}
        if isinstance(self.end, Exception):
            raise self.end
        if self.end == "done":
            yield {"done": True, "prompt_tokens": 3, "generated_tokens": len(self.tokens)}
        elif self.end is not None:
            yield {"error": self.end}


def post(engine, path, eos_id=EOS, **options):
    """(status, body) of one request through the real handler"""
    tokenizer = TekkenTokenizer.__new__(TekkenTokenizer)
    tokenizer.bos_id, tokenizer.eos_id, tokenizer._mc_tok = 1, eos_id, None
    tokenizer.special_by_str = {"[THINK]": THINK, "[/THINK]": END, "[TOOL_CALLS]": 36, "[ARGS]": 37, "[CALL_ID]": 38}
    tokenizer.encode_chat = Mock(return_value=([1, 2, 3], []))
    tokenizer.encode_text = Mock(return_value=[42, 43])
    names = {THINK: "[THINK]", END: "[/THINK]", EOS: "</s>", eos_id: "</s>", 500: "4", 501: "2"}
    tokenizer.decode_ids = lambda ids, **kw: "".join(names[i] for i in ids)
    prompt = {"prompt": "Hi"} if path == "/v1/completions" else {"messages": [{"role": "user", "content": "Hi"}]}
    body = json.dumps({"model": "test", "max_tokens": 50, **prompt, **options}).encode()
    request = b"POST %s HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: %d\r\n\r\n" % (path.encode(), len(body))
    client, server = socket.socketpair()  # the handler asks its connection whether the client has left
    sock, reply = Mock(wraps=server), io.BytesIO()
    sock.setsockopt = Mock()
    sock.makefile.return_value = io.BytesIO(request + body)
    sock.sendall.side_effect = reply.write
    handler = make_handler(engine, tokenizer, "test")
    env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "65536", "NC_THINKING_BUDGET": ""}
    with client, server, patch.dict(os.environ, env), patch.object(handler, "log_message"), contextlib.redirect_stderr(io.StringIO()):
        handler(sock, ("127.0.0.1", 1), None)
    sock.makefile.return_value = io.BytesIO(reply.getvalue())
    with HTTPResponse(sock) as response:
        response.begin()
        return response.status, response.read().decode()


def outcome(path, stream, payload):
    """(finish reason or None, error or None) of a reply"""
    if not stream or path == "/v1/completions":  # which knows no streams and answers with JSON
        d = json.loads(payload)
        return d.get("stop_reason") if path == "/v1/messages" else (d["choices"][0]["finish_reason"] if "choices" in d else None), d.get("error")
    events = [json.loads(line[6:]) for line in payload.splitlines() if line.startswith("data: {")]
    finish = [c["finish_reason"] for e in events for c in e.get("choices", []) if c["finish_reason"]]
    finish += [e["delta"]["stop_reason"] for e in events if e.get("type") == "message_delta"]
    finish += ["message_stop"] if finish == [] and any(e.get("type") == "message_stop" for e in events) else []
    return finish[-1] if finish else None, events[-1].get("error")


class EngineErrors(unittest.TestCase):
    # At once, in the answer, in the reasoning, behind the last token
    WAYS = [(path, stream, tokens) for path in PATHS for stream in (False, True) for tokens in ([], [500, 501], [THINK, 500], [500, EOS])]

    def check(self, way, end, status, kind, message):
        path, stream, tokens = way
        with self.subTest(way=way, end=end):
            got, payload = post(Engine(tokens, end), path, stream=stream)
            finish, err = outcome(path, stream, payload)
            self.assertEqual((got, finish), (200 if stream and path != "/v1/completions" else status, None), payload)
            self.assertEqual(err if isinstance(err, str) else (err["type"], err["message"]), message if isinstance(err, str) else (kind, message))

    def test_an_error_of_the_engine_is_never_an_answer(self):
        for way in self.WAYS:
            for text, (status, openai, anthropic) in CASES.items():
                self.check(way, text, status, anthropic if way[0] == "/v1/messages" else openai, text)

    def test_an_engine_that_disappears_is_never_an_answer(self):
        for way in self.WAYS:
            kind = "api_error" if way[0] == "/v1/messages" else "server_error"
            self.check(way, None, 500, kind, CLOSED)
            for exc in (ConnectionResetError("engine went away"), TimeoutError("timed out"), ValueError("half a line")):
                self.check(way, exc, 500, kind, str(exc))

    def test_an_engine_that_dies_within_its_last_line(self):
        """Through the real client. The done event is cut off, or never comes"""
        done = b'{"done":true,"prompt_tokens":3,"generated_tokens":2}\n'
        for tail, finished in ((done, True), (done[:-1], False), (done[:12], False), (b"", False)):
            for path in PATHS:
                for stream in (False, True):
                    with self.subTest(tail=tail, path=path, stream=stream), tempfile.TemporaryDirectory() as d, \
                            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
                        srv.bind(d + "/e")
                        srv.listen(4)

                        def serve():
                            while True:
                                c, _ = srv.accept()
                                with c:
                                    if b"health" in c.makefile("rb").readline():
                                        c.sendall(b'{"max_seq_len":4096}\n')
                                        continue
                                    c.sendall(b'{"token":500}\n{"token":%d}\n' % EOS + tail)
                                    return

                        t = threading.Thread(target=serve, daemon=True)
                        t.start()
                        status, payload = post(EngineClient(d + "/e"), path, stream=stream)
                        t.join(10)
                        finish, err = outcome(path, stream, payload)
                        if finished:
                            self.assertEqual((status, finish, err), (200, "end_turn" if path == "/v1/messages" else "stop", None))
                        else:
                            self.assertEqual((status, finish, err["message"]), (200 if stream and path != "/v1/completions" else 500, None, CLOSED))

    def test_an_engine_that_is_not_there(self):
        for path in PATHS:
            for stream in (False, True):
                with self.subTest(path=path, stream=stream), tempfile.TemporaryDirectory() as d:
                    status, payload = post(EngineClient(d + "/e"), path, stream=stream)
                    self.assertEqual((status, *outcome(path, False, payload)[:1]), (500, None))
                    self.assertIn("error", json.loads(payload))

    def test_a_forced_call_without_the_end_of_the_engine_is_an_error(self):
        tool = {"name": "f", "parameters": {"type": "object"}}
        for path in ("/v1/chat/completions", "/v1/messages"):
            if path == "/v1/messages":
                options = {"tools": [{"name": "f", "input_schema": {"type": "object"}}], "tool_choice": {"type": "tool", "name": "f"}}
            else:
                options = {"tools": [{"type": "function", "function": tool}], "tool_choice": {"type": "function", "function": {"name": "f"}}}
            for stream in (False, True):
                for end, want in ((None, 502), ("kv_pool_exhausted: no pages", 503), ("numeric_fault: damaged", 500)):
                    with self.subTest(path=path, stream=stream, end=end), \
                            patch.object(TekkenTokenizer, "forced_tool", return_value=Mock(wire_ids=lambda: [36], start_id=36, parse=lambda *a: CALL)):
                        status, payload = post(Engine([500, EOS], end), path, stream=stream, **options)
                        self.assertEqual(status, want, payload)
                        self.assertIn("error", json.loads(payload))


CALL = {"id": "abcdefghi", "type": "function", "function": {"name": "f", "arguments": "{}"}}


class FinishReason(unittest.TestCase):
    def test_only_a_stop_token_says_stop(self):
        """The engine ends a reply early, without an error, when its KV pool is full (af_break_stall)"""
        for path in PATHS:
            stop, length = ("end_turn", "max_tokens") if path == "/v1/messages" else ("stop", "length")
            for stream in (False, True):
                for tokens, want in (([500, 501], length), ([500, EOS], stop), ([], length)):
                    for max_tokens in (2, 50):
                        with self.subTest(path=path, stream=stream, tokens=tokens, max_tokens=max_tokens):
                            status, payload = post(Engine(tokens), path, stream=stream, max_tokens=max_tokens)
                            self.assertEqual((status, *outcome(path, stream, payload)), (200, want, None))

    def test_completions_know_both_stop_tokens_of_the_engine(self):
        for last, want in ((EOS, "stop"), (7, "stop"), (501, "length")):  # the engine always stops at 2, and at the stop ids it is given
            with self.subTest(last=last):
                status, payload = post(Engine([500, last]), "/v1/completions", eos_id=7)
                self.assertEqual((status, json.loads(payload)["choices"][0]["finish_reason"]), (200, want))


class RefusedBody(unittest.TestCase):
    """What is left unread of a refused request must not be taken for the next request: http.server would log it"""

    BODY = b'{"messages": [{"role": "user", "content": "private words"}]}'

    def statuses(self, head, body=BODY, env=None):
        engine = Mock()
        engine.health.return_value = {"max_seq_len": 4096}
        sock, reply = Mock(), io.BytesIO()
        sock.makefile.return_value = io.BytesIO(
            head.replace(b"\n", b"\r\n") + b"\r\n" + body + b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer right\r\n\r\n")
        sock.sendall.side_effect = reply.write
        handler = make_handler(engine, Mock(), "test")
        with patch.dict(os.environ, {"API_KEY": "right", "NC_MAX_BODY_BYTES": "4096", **(env or {})}), patch.object(handler, "log_message") as log:
            handler(sock, ("127.0.0.1", 1), None)
        self.assertNotIn("private words", str(log.call_args_list))
        engine.stream_tokens.assert_not_called()
        replies = re.findall(rb"HTTP/1\.1 (\d{3}) (.*?)\r\n\r\n", reply.getvalue(), re.DOTALL)
        # the second request is answered only on a connection that stays open, and a client can only know from the header
        self.assertEqual([b"\r\nConnection: close" in head for _, head in replies], [False] * 2 if len(replies) == 2 else [True])
        return [int(status) for status, _ in replies]

    def test_a_body_of_unusable_length_ends_the_connection(self):
        chunked = b"%x\r\n%s\r\n0\r\n\r\n" % (len(self.BODY), self.BODY)
        for path in (b"/v1/chat/completions", b"/v1/completions", b"/v1/messages"):
            for key in (b"right", b"wrong"):
                for name, line, body, status in (("not a number", b"Content-Length: many\n", self.BODY, 400),
                                                 ("negative", b"Content-Length: -1\n", self.BODY, 400),
                                                 ("above the limit", b"Content-Length: 5000\n", self.BODY * 100, 413),
                                                 ("chunked", b"Transfer-Encoding: chunked\n", chunked, 400)):
                    with self.subTest(path=path, key=key, name=name):
                        head = b"POST %s HTTP/1.1\nHost: localhost\nAuthorization: Bearer %s\n%s" % (path, key, line)
                        self.assertEqual(self.statuses(head, body), [status if key == b"right" else 401])

    def test_a_body_without_a_length_ends_the_connection(self):
        for key, status in ((b"right", 400), (b"wrong", 401)):
            with self.subTest(key=key):
                self.assertEqual(self.statuses(b"POST /v1/chat/completions HTTP/1.1\nHost: localhost\nAuthorization: Bearer %s\n" % key), [status])

    def test_an_unknown_path_ends_the_connection(self):
        for path in (b"/internal/persist", b"/v1/embeddings"):
            with self.subTest(path=path):
                head = b"POST %s HTTP/1.1\nHost: localhost\nAuthorization: Bearer right\nContent-Length: %d\n" % (path, len(self.BODY))
                self.assertEqual(self.statuses(head), [404])

    def test_the_body_of_a_refused_get_is_read_away(self):
        for path, key, status in ((b"/v1/models", b"wrong", 401), (b"/v1/chat/completions", b"right", 404)):
            with self.subTest(path=path):
                head = b"GET %s HTTP/1.1\nHost: localhost\nAuthorization: Bearer %s\nContent-Length: %d\n" % (path, key, len(self.BODY))
                self.assertEqual(self.statuses(head), [status, 200])

    def test_a_refused_body_that_was_read_keeps_the_connection(self):
        body = self.BODY[:-1]  # no valid JSON
        head = b"POST /v1/chat/completions HTTP/1.1\nHost: localhost\nAuthorization: Bearer right\nContent-Length: %d\n" % len(body)
        self.assertEqual(self.statuses(head, body), [400, 200])


if __name__ == "__main__":
    unittest.main()
