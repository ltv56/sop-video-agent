import base64
import io
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import numpy as np
import numpy.typing as npt
from PIL import Image

Images = list[npt.NDArray[np.uint8]]


@dataclass(frozen=True)
class VLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class VLMClient(Protocol):
    model: str
    params: dict[str, object]

    def ask(self, images: Images, prompt: str) -> VLMResponse: ...


# OpenAI chat format: plain JSON dicts, sent and cached as they are.
Message = dict[str, Any]
Tool = dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatResponse:
    text: str
    tool_calls: list[ToolCall]
    prompt_tokens: int
    completion_tokens: int
    latency_s: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChatResponse":
        calls = [ToolCall(**c) for c in data["tool_calls"]]
        return cls(**{**data, "tool_calls": calls})


class ChatClient(Protocol):
    model: str
    params: dict[str, object]

    def chat(self, messages: list[Message], tools: list[Tool]) -> ChatResponse: ...


DEFAULT_MAX_SIDE = 640


def fit(image: npt.NDArray[np.uint8], max_side: int = DEFAULT_MAX_SIDE) -> Image.Image:
    """The image as sent to the model: shrunk to fit max_side, never enlarged."""
    img = Image.fromarray(image)
    img.thumbnail((max_side, max_side))
    return img


def to_data_url(
    image: npt.NDArray[np.uint8], quality: int = 85, max_side: int = DEFAULT_MAX_SIDE
) -> str:
    img = fit(image, max_side)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        max_tokens: int = 512,
        temperature: float = 0.0,
        timeout: float = 120.0,
        max_side: int = DEFAULT_MAX_SIDE,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.params: dict[str, object] = {"max_tokens": max_tokens, "temperature": temperature}
        if max_side != DEFAULT_MAX_SIDE:
            self.params["max_side"] = max_side
        self._max_side = max_side
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url, headers=headers, timeout=timeout, transport=transport
        )

    def ask(self, images: Images, prompt: str) -> VLMResponse:
        content: list[dict[str, object]] = [
            {"type": "image_url", "image_url": {"url": to_data_url(img, max_side=self._max_side)}}
            for img in images
        ]
        content.append({"type": "text", "text": prompt})
        data, latency = self._post([{"role": "user", "content": content}])
        usage = data.get("usage", {})
        return VLMResponse(
            text=data["choices"][0]["message"]["content"],
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_s=latency,
        )

    def chat(self, messages: list[Message], tools: list[Tool]) -> ChatResponse:
        data, latency = self._post(messages, tools)
        message = data["choices"][0]["message"]
        calls = [
            ToolCall(c["id"], c["function"]["name"], c["function"]["arguments"])
            for c in message.get("tool_calls") or []
        ]
        usage = data.get("usage", {})
        return ChatResponse(
            text=message.get("content") or "",
            tool_calls=calls,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_s=latency,
        )

    def _post(
        self, messages: list[Message], tools: list[Tool] | None = None
    ) -> tuple[dict[str, Any], float]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.params["max_tokens"],
            "temperature": self.params["temperature"],
        }
        if tools:
            payload["tools"] = tools
        start = time.perf_counter()
        res = self._http.post("/chat/completions", json=payload)
        res.raise_for_status()
        data: dict[str, Any] = res.json()
        return data, time.perf_counter() - start
