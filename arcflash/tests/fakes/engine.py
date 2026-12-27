#!/usr/bin/python3 -IS
"""Answers health requests on the engine socket like the daemon does. FAKE_STATE/health.json overrides the reply."""
import json
import os
import socket
import sys

path = sys.argv[1]
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.bind(path)
s.listen(8)
s.settimeout(120)
while True:
    try:
        c, _ = s.accept()
    except TimeoutError:
        break
    with c:
        c.recv(65536)
        reply = {"status": "ok", "active_sessions": 0, "max_slots": 8, "max_seq_len": 1048576, "generation_tokens_total": 5}
        try:
            with open(os.path.join(os.environ["FAKE_STATE"], "health.json")) as f:
                reply = json.load(f)
        except OSError:
            pass
        c.sendall((json.dumps(reply) + "\n").encode())
