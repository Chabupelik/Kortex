from __future__ import annotations

import asyncio
import ctypes
import gc
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

_QUANTIZED_E5_MODELS = frozenset(
    {"intfloat/multilingual-e5-small", "Xenova/multilingual-e5-small"}
)
_QUANTIZED_E5_HF_REPO = "Xenova/multilingual-e5-small"
_QUANTIZED_E5_MODEL_FILE = "onnx/model_quantized.onnx"


def _trim_process_memory() -> None:
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except (OSError, AttributeError):
        pass


class EmbeddingProviderProtocol(Protocol):
    async def embed_passage(self, text: str) -> list[float]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class LocalEmbeddingService:
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        cache_dir: str = "data/fastembed",
        dim: int = 384,
        threads: int = 2,
        idle_unload_seconds: float = 300.0,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = str(Path(cache_dir))
        self._dim = dim
        self._threads = max(1, threads)
        self._idle_unload_seconds = max(0.0, idle_unload_seconds)
        self._model: Any = None
        self._lock = threading.Lock()
        self._last_used: float = 0.0
        self._unload_timer: threading.Timer | None = None

    def _get_model_locked(self) -> Any:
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
                if self._model_name in _QUANTIZED_E5_MODELS:
                    hf_repo = _QUANTIZED_E5_HF_REPO
                    model_file = _QUANTIZED_E5_MODEL_FILE
                else:
                    hf_repo = self._model_name
                    model_file = "onnx/model.onnx"

                TextEmbedding.add_custom_model(
                    model=self._model_name,
                    pooling=PoolingType.MEAN,
                    normalization=True,
                    sources=ModelSource(hf=hf_repo),
                    dim=self._dim,
                    model_file=model_file,
                )

            self._model = TextEmbedding(
                model_name=self._model_name,
                cache_dir=self._cache_dir,
                threads=self._threads,
                enable_cpu_mem_arena=False,
            )
        return self._model

    def _get_model(self) -> Any:
        with self._lock:
            return self._get_model_locked()

    def _arm_unload_timer_locked(self) -> None:
        if self._unload_timer is not None:
            self._unload_timer.cancel()
            self._unload_timer = None
        if self._idle_unload_seconds > 0:
            timer = threading.Timer(self._idle_unload_seconds, self._unload_if_idle)
            timer.daemon = True
            timer.start()
            self._unload_timer = timer

    def _unload_if_idle(self) -> bool:
        with self._lock:
            if (
                self._model is None
                or (time.monotonic() - self._last_used)
                < self._idle_unload_seconds - 0.5
            ):
                return False
            self._model = None
            self._unload_timer = None

        gc.collect()
        _trim_process_memory()
        logger.info("Unloaded idle embedding model '%s' to free RAM", self._model_name)
        return True

    def unload(self) -> bool:
        with self._lock:
            if self._unload_timer is not None:
                self._unload_timer.cancel()
                self._unload_timer = None
            if self._model is None:
                return False
            self._model = None

        gc.collect()
        _trim_process_memory()
        return True

    def close(self) -> None:
        self.unload()

    def _embed_sync(self, prefixed_text: str) -> list[float]:
        with self._lock:
            model = self._get_model_locked()
            vector = next(iter(model.embed([prefixed_text])))
            self._last_used = time.monotonic()
            self._arm_unload_timer_locked()
            return [float(x) for x in vector.tolist()]

    async def embed_passage(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_sync, f"passage: {text.strip()}")

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_sync, f"query: {text.strip()}")
