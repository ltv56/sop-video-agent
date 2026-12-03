import base64
import io
import time
from dataclasses import dataclass
from typing import Protocol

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


DEFAULT_MAX_SIDE = 640


def to_data_url(
    image: npt.NDArray[np.uint8], quality: int = 85, max_side: int = DEFAULT_MAX_SIDE
) -> str:
    img = Image.fromarray(image)
    img.thumbnail((max_side, max_side))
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
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.params["max_tokens"],
            "temperature": self.params["temperature"],
        }
        start = time.perf_counter()
        res = self._http.post("/chat/completions", json=payload)
        res.raise_for_status()
        latency = time.perf_counter() - start
        data = res.json()
        usage = data.get("usage", {})
        return VLMResponse(
            text=data["choices"][0]["message"]["content"],
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_s=latency,
        )
