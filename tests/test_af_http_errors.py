"""HTTP status of errors that the engine reports, and refused requests, without a model, GPU or listening socket."""

import io
import json
import os
import re
import unittest
from unittest.mock import Mock, patch

import test_limits
from http_server import make_handler
from test_limits import ScriptedEngine

CASES = {"context_length_exceeded: the prompt is too long": (400, "invalid_request_error"),
         "kv_pool_exhausted: no KV pages left for this prompt": (503, "server_error"),
         "shutting_down: the engine is stopping": (503, "server_error"),
         "numeric_fault: the model state of this request was damaged": (500, "server_error"),
         "image 0 could not be read": (500, "server_error")}


class EngineErrorStatus(unittest.TestCase):
    post = test_limits.LimitsHttpTest.post

    def test_errors_of_the_engine_have_their_own_status(self):
        for text, want in CASES.items():
            with self.subTest(text=text):
                engine = ScriptedEngine(think_len=3)
                engine.stream_tokens = lambda req, keepalive_s=0.0, text=text: (ev for ev in [{"error": text}])
                status, payload = self.post(engine)
                err = json.loads(payload)["error"]
                self.assertEqual((status, err["type"], err["message"]), (*want, text))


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
        return [int(x) for x in re.findall(rb"HTTP/1\.1 (\d{3}) ", reply.getvalue())]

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
