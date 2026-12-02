from typing import Protocol

import numpy as np
import numpy.typing as npt

from sop_video_agent.ingest import Frame

Vector = npt.NDArray[np.float32]


class Embedder(Protocol):
    def embed_images(self, images: list[npt.NDArray[np.uint8]]) -> Vector: ...

    def embed_text(self, text: str) -> Vector: ...


def normalize(vec: npt.NDArray[np.floating]) -> Vector:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return np.asarray(vec / np.maximum(norm, 1e-12), dtype=np.float32)


def embed_clip(embedder: Embedder, frames: list[Frame]) -> Vector:
    per_frame = embedder.embed_images([f.image for f in frames])
    return normalize(per_frame.mean(axis=0))


class OpenClipEmbedder:
    def __init__(self, model: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k") -> None:
        import open_clip
        import torch

        self._torch = torch
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            model, pretrained=pretrained
        )
        self._model.eval()
        self._tokenizer = open_clip.get_tokenizer(model)

    def embed_images(self, images: list[npt.NDArray[np.uint8]]) -> Vector:
        from PIL import Image

        batch = self._torch.stack([self._preprocess(Image.fromarray(img)) for img in images])
        with self._torch.no_grad():
            out = self._model.encode_image(batch)
        return normalize(out.numpy())

    def embed_text(self, text: str) -> Vector:
        with self._torch.no_grad():
            out = self._model.encode_text(self._tokenizer([text]))
        return normalize(out.numpy()[0])
