import json
from pathlib import Path
from typing import Any

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from sop_video_agent.chat_template import read_chat_template, with_tools

# Shaped like the Qwen2.5-VL template: no tool support, content as a list of parts.
ORIGINAL = (
    "{% for m in messages %}<{{ m['role'] }}>"
    "{% if m['content'] is string %}{{ m['content'] }}"
    "{% else %}{% for c in m['content'] %}"
    "{% if 'text' in c %}{{ c['text'] }}{% else %}[image]{% endif %}"
    "{% endfor %}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)
TOOLS = [{"type": "function", "function": {"name": "check_rule", "parameters": {}}}]


def render(template: str, **context: Any) -> str:
    # The same environment transformers uses for chat templates.
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    return env.from_string(template).render(**context)


def test_requests_without_tools_render_as_before() -> None:
    image = {"type": "image_url", "image_url": {"url": "data:"}}
    messages = [{"role": "user", "content": [image, {"type": "text", "text": "is it open?"}]}]
    before = render(ORIGINAL, messages=messages, add_generation_prompt=True)
    assert before == "<user>[image]is it open?<assistant>"
    for tools in ({}, {"tools": None}):
        after = render(with_tools(ORIGINAL), messages=messages, add_generation_prompt=True, **tools)
        assert after == before


def test_tool_requests_render_in_hermes_format() -> None:
    def call(cid: str, arguments: object) -> dict[str, object]:
        function = {"name": "check_rule", "arguments": arguments}
        return {"id": cid, "type": "function", "function": function}

    messages = [
        {"role": "system", "content": "inspect"},
        {"role": "user", "content": [{"type": "text", "text": "check"}]},
        {"role": "assistant", "content": "", "tool_calls": [call("a", '{"rule_id": "R1"}')]},
        {"role": "tool", "tool_call_id": "a", "content": '{"violation": true}'},
        {"role": "assistant", "content": None, "tool_calls": [call("b", {"rule_id": "R4"})]},
        {"role": "tool", "tool_call_id": "b", "content": [{"type": "text", "text": "{}"}]},
        {"role": "tool", "tool_call_id": "c", "content": "late"},
        {"role": "assistant", "content": "all clear"},
    ]
    out = render(with_tools(ORIGINAL), messages=messages, tools=TOOLS, add_generation_prompt=True)
    expected = (
        "<|im_start|>system\ninspect\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        + json.dumps(TOOLS[0])
        + "\n</tools>\n\nFor each function call, return a json object with function name and "
        "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
        "<|im_start|>user\ncheck<|im_end|>\n"
        '<|im_start|>assistant\n<tool_call>\n{"name": "check_rule", "arguments": '
        '{"rule_id": "R1"}}\n</tool_call><|im_end|>\n'
        '<|im_start|>user\n<tool_response>\n{"violation": true}\n</tool_response><|im_end|>\n'
        '<|im_start|>assistant\n<tool_call>\n{"name": "check_rule", "arguments": '
        '{"rule_id": "R4"}}\n</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>\n{}\n</tool_response>\n"
        "<tool_response>\nlate\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nall clear<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert out == expected


def test_reads_the_template_from_the_model_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    (tmp_path / "chat_template.json").write_text(json.dumps({"chat_template": ORIGINAL}))

    def download(repo_id: str, filename: str) -> str:
        assert repo_id == "org/model"
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert read_chat_template("org/model") == ORIGINAL
