"""Chat template that adds tool calling to a model whose own template has none.

Qwen2.5-VL's template ignores tools. Requests with tools are rendered here in the
Hermes format of the Qwen2.5 text models, which vLLM's hermes parser reads. Requests
without tools fall through to the model's own template, so vision calls get exactly
the prompt they got before.
"""

import json
from pathlib import Path

TOOLS_BRANCH = r"""{%- macro render_content(content) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content %}
        {%- for part in content %}
            {%- if 'text' in part %}
                {{- part['text'] }}
            {%- else %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- endif %}
        {%- endfor %}
    {%- endif %}
{%- endmacro %}
{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0]['role'] == 'system' %}
        {{- render_content(messages[0]['content']) }}
    {%- else %}
        {{- 'You are a helpful assistant.' }}
    {%- endif %}
    {{- "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
    {%- for message in messages %}
        {%- if message['role'] == 'user' or (message['role'] == 'system' and not loop.first) or (message['role'] == 'assistant' and not message['tool_calls']) %}
            {{- '<|im_start|>' + message['role'] + '\n' }}
            {{- render_content(message['content']) }}
            {{- '<|im_end|>\n' }}
        {%- elif message['role'] == 'assistant' %}
            {{- '<|im_start|>assistant' }}
            {%- if message['content'] %}
                {{- '\n' }}
                {{- render_content(message['content']) }}
            {%- endif %}
            {%- for tool_call in message['tool_calls'] %}
                {%- if tool_call['function'] is defined %}
                    {%- set tool_call = tool_call['function'] %}
                {%- endif %}
                {{- '\n<tool_call>\n{"name": "' }}
                {{- tool_call['name'] }}
                {{- '", "arguments": ' }}
                {%- if tool_call['arguments'] is string %}
                    {{- tool_call['arguments'] }}
                {%- else %}
                    {{- tool_call['arguments'] | tojson }}
                {%- endif %}
                {{- '}\n</tool_call>' }}
            {%- endfor %}
            {{- '<|im_end|>\n' }}
        {%- elif message['role'] == 'tool' %}
            {%- if loop.first or messages[loop.index0 - 1]['role'] != 'tool' %}
                {{- '<|im_start|>user' }}
            {%- endif %}
            {{- '\n<tool_response>\n' }}
            {{- render_content(message['content']) }}
            {{- '\n</tool_response>' }}
            {%- if loop.last or messages[loop.index0 + 1]['role'] != 'tool' %}
                {{- '<|im_end|>\n' }}
            {%- endif %}
        {%- endif %}
    {%- endfor %}
    {%- if add_generation_prompt %}
        {{- '<|im_start|>assistant\n' }}
    {%- endif %}
"""


def with_tools(original: str) -> str:
    return TOOLS_BRANCH + "{%- else %}" + original + "{% endif %}"


def read_chat_template(model: str) -> str:
    import huggingface_hub

    try:
        path = huggingface_hub.hf_hub_download(repo_id=model, filename="chat_template.json")
    except huggingface_hub.errors.EntryNotFoundError:
        path = huggingface_hub.hf_hub_download(repo_id=model, filename="tokenizer_config.json")
    template = json.loads(Path(path).read_text(encoding="utf-8"))["chat_template"]
    if not isinstance(template, str):
        raise ValueError(f"{model} has no single chat template")
    return template
