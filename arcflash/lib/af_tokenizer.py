#!/usr/bin/env python3
"""Can this python run server/http_server.py and write the prompts of this model? Runs with the server's python and PYTHONPATH=server.

  af_tokenizer.py MODEL_DIR [ALLOW]        ALLOW is the value of NC_ALLOW_FALLBACK_TOKENIZER

Loads the packages and the tokenizer once and renders a short chat with a reasoning effort, tools, a tool call and earlier reasoning. The packages
print what they like, so the result is the one line that begins with "af_tokenizer":

  af_tokenizer PASS|WARN|FAIL detail

Without this line the check did not finish.
"""
import contextlib
import importlib
import io
import os
import re
import sys

PACKAGE = "Install 'mistral-common[opencv]>=1.13.1', see guide/INSTALL.md"
CALL = {"id": "call00001", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Rome"}'}}
TOOLS = [{"type": "function", "function": {"name": "weather", "description": "Now", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
CHAT = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "The weather in Rome?"},
        {"role": "assistant", "content": "", "reasoning_content": "The tool knows it.", "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "call00001", "content": "sunny"},
        {"role": "assistant", "content": "Sunny.", "reasoning_content": "Now I know."}, {"role": "user", "content": "And in Oslo?"}]
# What has to stand in the prompt, without spaces. An old package can leave a part out without a word. How the JSON is written is up to the package, so that a
# newer one does not stop a start
PARTS = {"the system prompt": r"\[SYSTEM_PROMPT\]Bebrief\.", "the tools": r"\[AVAILABLE_TOOLS\].*weather.*\[/AVAILABLE_TOOLS\]", "the reasoning effort": r"\[MODEL_SETTINGS\][^\[]*high",
         "the tool call": r"\[TOOL_CALLS\]weather.*Rome", "its result": r"\[TOOL_RESULTS\].*sunny", "the reasoning before a tool call": r"\[THINK\]Thetoolknowsit\.\[/THINK\]\[TOOL_CALLS\]",
         "the reasoning of an earlier turn": r"\[THINK\]NowIknow\.\[/THINK\]Sunny\."}


def words(e) -> str:
    return " ".join(f"{type(e).__name__}: {e}".split())


def check(model: str, allowed: bool) -> tuple[str, str]:
    for name in ("numpy", "PIL", "mistral_common", "tekken_tokenizer"):
        try:
            importlib.import_module(name)
        except Exception as e:                      # also a package that is there and does not load
            if not (allowed and name in ("numpy", "mistral_common")):
                return "FAIL", f"{sys.executable} cannot run the server: {words(e)}. See guide/INSTALL.md"
    from tekken_tokenizer import TekkenTokenizer
    said = io.StringIO()
    with contextlib.redirect_stdout(said):          # it goes on with a replacement and only prints why
        tok = TekkenTokenizer(model)
    if tok._mc_tok is None:
        text = f"mistral-common of {sys.executable} cannot read {model}/tekken.json: {' '.join(said.getvalue().split()).replace('; using pure-Python fallback', '')}"
        if allowed:
            return "WARN", f"{text}. The server uses the replacement and gives worse answers (NC_ALLOW_FALLBACK_TOKENIZER=1)"
        return "FAIL", f"{text}. {PACKAGE}"
    os.environ.pop("NC_DROP_OLD_REASONING", None)   # this is about the package, not about what the owner leaves out
    try:
        ids, _ = tok.encode_chat(CHAT, "high", TOOLS)
        text = "".join(tok.decode_ids(ids, skip_special=False).split())
    except Exception as e:
        return "FAIL", f"mistral-common of {sys.executable} cannot write a chat with tools and reasoning: {words(e)}. {PACKAGE}"
    if lost := [name for name, part in PARTS.items() if not re.search(part, text)]:
        return "FAIL", f"mistral-common of {sys.executable} leaves out {', '.join(lost)} of a chat. {PACKAGE}"
    try:
        importlib.import_module("cv2")
    except Exception as e:
        return "WARN", f"{sys.executable} writes this model's prompts, but every request with a picture will fail: {words(e)}. {PACKAGE}"
    return "PASS", f"{sys.executable} has the server's packages and writes this model's prompts, with tools and reasoning"


if __name__ == "__main__":
    out = os.dup(1)
    os.dup2(2, 1)                                   # what the packages print goes with the errors
    kind, detail = check(sys.argv[1], sys.argv[2:] == ["1"])
    os.write(out, f"af_tokenizer {kind} {detail}\n".encode())
