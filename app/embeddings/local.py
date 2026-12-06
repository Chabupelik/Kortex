from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import Any, Protocol


class EmbeddingProviderProtocol(Protocol):
    async def embed_passage(self, text: str) -> list[float]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class LocalEmbeddingService:
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        cache_dir: str = "data/fastembed",
        dim: int = 384,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = str(Path(cache_dir))
        self._dim = dim
        self._model: Any = None
        self._lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    Path(self._cache_dir).mkdir(parents=True, exist_ok=True)
                    os.environ.setdefault("FASTEMBED_CACHE_PATH", self._cache_dir)
                    from fastembed import TextEmbedding
                    from fastembed.common.model_description import (
                        ModelSource,
                        PoolingType,
                    )

                    supported = {
                        item["model"] for item in TextEmbedding.list_supported_models()
                    }
                    if self._model_name not in supported:
                        TextEmbedding.add_custom_model(
                            model=self._model_name,
                            pooling=PoolingType.MEAN,
                            normalization=True,
                            sources=ModelSource(hf=self._model_name),
                            dim=self._dim,
                            model_file="onnx/model.onnx",
                        )

                    self._model = TextEmbedding(
                        model_name=self._model_name,
                        cache_dir=self._cache_dir,
                    )
        return self._model

    def _embed_sync(self, prefixed_text: str) -> list[float]:
        model = self._get_model()
        vector = next(iter(model.embed([prefixed_text])))
        return [float(x) for x in vector.tolist()]

    async def embed_passage(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_sync, f"passage: {text.strip()}")

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_sync, f"query: {text.strip()}")
