"""HTTP status of errors that the engine reports, without a model, GPU or listening socket."""

import json
import unittest

import test_limits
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


if __name__ == "__main__":
    unittest.main()
