"""Stands in for mistral-common, so that server/http_server.py and lib/af_tokenizer.py run in the tests without any package. One token per character.
Files in $FAKE_STATE are the faults: no_packages, old_tokenizer (cannot read the model), no_effort (a package that leaves it out), slow_tokenizer (seconds),
other_json (a package that writes the keys in another order and without spaces)."""
import json
import os
import sys
import time

flag = lambda name: os.path.join(os.environ.get("FAKE_STATE", "/nonexistent"), name)
if os.path.exists(flag("no_packages")):
    raise ModuleNotFoundError("No module named 'mistral_common'")
for name in ("protocol", "protocol.instruct", "protocol.instruct.chunk", "protocol.instruct.messages", "protocol.instruct.request", "protocol.instruct.tool_calls",
             "tokens", "tokens.tokenizers", "tokens.tokenizers.base", "tokens.tokenizers.mistral"):
    sys.modules[f"{__name__}.{name}"] = sys.modules[__name__]

dumps = lambda x: json.dumps(x, **({"sort_keys": True, "separators": (",", ":")} if os.path.exists(flag("other_json")) else {}))
SPECIAL = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
           "[ARGS]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]


class Bag:
    def __init__(self, **kw):
        self.__dict__.update(kw)


kind = lambda name: type(name, (Bag,), {})
TextChunk, ThinkChunk, ImageChunk, FunctionCall, ToolCall = map(kind, ("TextChunk", "ThinkChunk", "ImageChunk", "FunctionCall", "ToolCall"))
SystemMessage, UserMessage, AssistantMessage, ToolMessage, ModelSettings = map(kind, ("SystemMessage", "UserMessage", "AssistantMessage", "ToolMessage", "ModelSettings"))
if os.path.exists(flag("no_effort")):
    del ModelSettings


class ChatCompletionRequest(Bag):
    def __init__(self, messages, tools=None, model_settings=None):
        super().__init__(messages=messages, tools=tools, model_settings=model_settings)


class SpecialTokenPolicy:
    KEEP = 1


class MistralTokenizer:
    bos_id, eos_id = 1, 2

    def __init__(self):
        self.instruct_tokenizer = self.tokenizer = self

    @classmethod
    def from_file(cls, path):
        if os.path.exists(flag("slow_tokenizer")):
            with open(flag("slow_tokenizer")) as f:
                time.sleep(float(f.read()))
        if os.path.exists(flag("old_tokenizer")):
            raise ValueError("Unknown version: v15")
        return cls()

    def get_special_token(self, name):
        return SPECIAL.index(name)

    def encode(self, text, bos=False, eos=False):
        return [1000 + ord(c) for c in text]

    def decode(self, ids, special_token_policy=None):
        return "".join(chr(i - 1000) if i >= 1000 else SPECIAL[i] if special_token_policy else "" for i in ids)

    def encode_chat_completion(self, req):
        out = [1]

        def put(*parts):
            for p in parts:
                out.extend([SPECIAL.index(p)] if p in SPECIAL else self.encode(p))

        def content(c):
            for x in c if isinstance(c, list) else [TextChunk(text=c)]:
                put("[THINK]", x.thinking, "[/THINK]") if isinstance(x, ThinkChunk) else put(x.text)
        begun = False
        for m in req.messages:
            if not begun and not isinstance(m, SystemMessage):
                begun = True
                if req.tools:
                    put("[AVAILABLE_TOOLS]", dumps(req.tools), "[/AVAILABLE_TOOLS]")
                if req.model_settings:
                    put("[MODEL_SETTINGS]", dumps({"reasoning_effort": req.model_settings.reasoning_effort}), "[/MODEL_SETTINGS]")
            before, after = {"SystemMessage": ("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"), "UserMessage": ("[INST]", "[/INST]"), "ToolMessage": ("[TOOL_RESULTS]", "[/TOOL_RESULTS]"),
                             "AssistantMessage": ("", "</s>")}[type(m).__name__]
            put(before)
            content(m.content)
            for t in getattr(m, "tool_calls", None) or []:
                put("[TOOL_CALLS]", t.function.name, "[ARGS]", t.function.arguments)
            put(after)
        return Bag(tokens=out, images=[])
