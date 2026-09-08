import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import asyncio
import threading
import time
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from typing import Any, List, Optional

import httpx
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI

from src.config.index import appConfig
from src.config.logging import get_logger

logger = get_logger(__name__)


class SlidingWindowRateLimiter:
    """Process-local request limiter shared by all synchronous and asynchronous LLM calls."""

    def __init__(self, requests_per_minute: int, max_concurrency: int):
        self.requests_per_minute = max(1, requests_per_minute)
        self._timestamps = deque()
        self._timestamps_lock = threading.Lock()
        self._concurrency = threading.BoundedSemaphore(max(1, max_concurrency))

    def _wait_for_rate_slot(self) -> None:
        while True:
            wait_seconds = 0.0
            now = time.monotonic()
            with self._timestamps_lock:
                while self._timestamps and now - self._timestamps[0] >= 60.0:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.requests_per_minute:
                    self._timestamps.append(now)
                    return
                wait_seconds = max(0.05, 60.0 - (now - self._timestamps[0]))
            logger.info("llm_rate_limiter_waiting", wait_seconds=round(wait_seconds, 2))
            time.sleep(wait_seconds)

    @contextmanager
    def limit(self):
        self._concurrency.acquire()
        try:
            self._wait_for_rate_slot()
            yield
        finally:
            self._concurrency.release()

    @asynccontextmanager
    async def alimit(self):
        await asyncio.to_thread(self._concurrency.acquire)
        try:
            await asyncio.to_thread(self._wait_for_rate_slot)
            yield
        finally:
            self._concurrency.release()


class TookaLocalEmbeddings(Embeddings):
    """Configurable local SentenceTransformer embedding generator.

    The historical class name is retained for API compatibility.  Query and
    document prefixes come from an explicit embedding profile so asymmetric
    retrieval models are not accidentally evaluated or deployed as symmetric.
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        del args, kwargs
        if cls._instance is None:
            cls._instance = super(TookaLocalEmbeddings, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_path: str = None, device: str = None):
        if getattr(self, "_initialized", False):
            return
        import torch
        from sentence_transformers import SentenceTransformer

        model_path = model_path or appConfig["embedding_model_path"]
        requested_device = (device or appConfig["embedding_device"] or "auto").lower()
        if not os.path.isabs(model_path):
            base_dir = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            model_path = os.path.join(base_dir, model_path)

        if requested_device == "auto":
            selected_device = "cuda" if torch.cuda.is_available() else "cpu"
        elif requested_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning(
                "embedding_cuda_unavailable_falling_back_to_cpu",
                requested_device=requested_device,
            )
            selected_device = "cpu"
        elif requested_device == "cpu" or requested_device.startswith("cuda"):
            selected_device = requested_device
        else:
            raise ValueError(
                "EMBEDDING_DEVICE must be 'auto', 'cpu', 'cuda', or a CUDA device such as 'cuda:0'"
            )

        self.model = None
        self.fallback_reason = None
        self._model_path = model_path
        try:
            self.model = SentenceTransformer(model_path, device=selected_device)
        except Exception as exc:
            if selected_device.startswith("cuda"):
                logger.warning(
                    "embedding_cuda_initialization_failed_falling_back_to_cpu",
                    requested_device=selected_device,
                    error=str(exc),
                    exc_info=True,
                )
                # A failed CUDA construction can retain several gigabytes
                # through partially initialized modules and exception frames.
                # Release them before constructing the CPU fallback.
                self.model = None
                import gc

                gc.collect()
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
                self.fallback_reason = (
                    f"CUDA initialization failed: {type(exc).__name__}: {exc}"
                )
                selected_device = "cpu"
                self.model = SentenceTransformer(model_path, device=selected_device)
            else:
                raise

        self.device = selected_device
        self.profile = appConfig.get("embedding_profile", "plain")
        self.query_prefix = appConfig.get("embedding_query_prefix", "")
        self.document_prefix = appConfig.get("embedding_document_prefix", "")
        self.index_signature = appConfig.get(
            "embedding_index_signature",
            appConfig.get("embedding_model_name", "unknown"),
        )
        actual_dimension = self.model.get_sentence_embedding_dimension()
        expected_dimension = appConfig["embedding_dimension"]
        if actual_dimension != expected_dimension:
            raise ValueError(
                f"Embedding dimension mismatch: model produces {actual_dimension}, "
                f"but EMBEDDING_DIMENSION is {expected_dimension}"
            )
        logger.info(
            "embedding_model_initialized",
            model_path=model_path,
            device=self.device,
            dimension=actual_dimension,
            profile=self.profile,
            index_signature=self.index_signature,
        )
        self._encode_lock = threading.Lock()
        self._effective_embedding_batch_size = appConfig["embedding_batch_size"]
        self._initialized = True

    @staticmethod
    def _is_cuda_out_of_memory(exc: Exception) -> bool:
        message = str(exc).casefold()
        return "out of memory" in message and (
            "cuda" in message or "cublas" in message or "gpu" in message
        )

    @staticmethod
    def _clear_cuda_cache() -> None:
        import gc

        import torch

        gc.collect()
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass

    def _switch_to_cpu_after_cuda_failure(self, exc):
        """Release a failed CUDA model and reload a clean CPU instance."""
        import gc

        import torch
        from sentence_transformers import SentenceTransformer

        logger.warning(
            "embedding_cuda_inference_failed_falling_back_to_cpu",
            error=str(exc),
            exc_info=True,
        )
        self.model = None
        gc.collect()
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass
        self.model = SentenceTransformer(self._model_path, device="cpu")
        self.device = "cpu"
        self.fallback_reason = f"CUDA inference failed: {type(exc).__name__}: {exc}"

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        from src.utils.persian_normalizer import normalize_persian_text

        document_prefix = getattr(self, "document_prefix", "")
        normalized_texts = [
            f"{document_prefix}{normalize_persian_text(text)}" for text in texts
        ]
        with self._encode_lock:
            batch_size = max(
                1,
                min(
                    appConfig["embedding_batch_size"],
                    getattr(
                        self,
                        "_effective_embedding_batch_size",
                        appConfig["embedding_batch_size"],
                    ),
                ),
            )
            while True:
                try:
                    embeddings = self.model.encode(
                        normalized_texts,
                        show_progress_bar=False,
                        batch_size=batch_size,
                        convert_to_numpy=True,
                    )
                    self._effective_embedding_batch_size = batch_size
                    break
                except Exception as exc:
                    if not self.device.startswith("cuda"):
                        raise
                    if self._is_cuda_out_of_memory(exc) and batch_size > 1:
                        next_batch_size = max(1, batch_size // 2)
                        logger.warning(
                            "embedding_cuda_oom_reducing_batch_size",
                            previous_batch_size=batch_size,
                            next_batch_size=next_batch_size,
                        )
                        self._clear_cuda_cache()
                        batch_size = next_batch_size
                        continue
                    self._switch_to_cpu_after_cuda_failure(exc)
                    embeddings = self.model.encode(
                        normalized_texts,
                        show_progress_bar=False,
                        batch_size=appConfig["embedding_batch_size"],
                        convert_to_numpy=True,
                    )
                    self._effective_embedding_batch_size = appConfig[
                        "embedding_batch_size"
                    ]
                    break
        return [e.tolist() for e in embeddings]

    def embed_query(self, text: str) -> List[float]:
        from src.utils.persian_normalizer import normalize_persian_text

        normalized_query = (
            f"{getattr(self, 'query_prefix', '')}{normalize_persian_text(text)}"
        )
        with self._encode_lock:
            try:
                embedding = self.model.encode(
                    normalized_query,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            except Exception as exc:
                if not self.device.startswith("cuda"):
                    raise
                self._switch_to_cpu_after_cuda_failure(exc)
                embedding = self.model.encode(
                    normalized_query,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
        return embedding.tolist()


class RateLimitedChatOpenAI(ChatOpenAI):
    """ChatOpenAI with one process-wide limiter and one bounded retry policy."""

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        # When streaming is enabled, _stream owns the limiter so that the
        # semaphore is not acquired twice by the same request.
        if self.streaming:
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )
        max_attempts = appConfig["llm_max_attempts"]
        for attempt in range(1, max_attempts + 1):
            try:
                with llm_rate_limiter.limit():
                    return super()._generate(
                        messages, stop=stop, run_manager=run_manager, **kwargs
                    )
            except Exception as e:
                err_msg = str(e)
                retryable = (
                    "429" in err_msg
                    or "rate limit" in err_msg.lower()
                    or "timeout" in err_msg.lower()
                    or "timed out" in err_msg.lower()
                    or "connection error" in err_msg.lower()
                    or "connecterror" in err_msg.lower()
                    or "temporarily unavailable" in err_msg.lower()
                    or "gateway time-out" in err_msg.lower()
                    or any(code in err_msg for code in ("502", "503", "504"))
                )
                if retryable and attempt < max_attempts:
                    sleep_time = min(10.0, 2.0**attempt)
                    logger.warning(
                        "llm_retry_scheduled",
                        attempt=attempt,
                        max_attempts=max_attempts,
                        sleep_time=sleep_time,
                        error=err_msg,
                    )
                    time.sleep(sleep_time)
                else:
                    logger.error(
                        "llm_invocation_failed",
                        attempt=attempt,
                        max_attempts=max_attempts,
                        retryable=retryable,
                        error=err_msg,
                    )
                    raise
        raise RuntimeError("LLM invocation exhausted without a response")

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.streaming:
            return await super()._agenerate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )
        max_attempts = appConfig["llm_max_attempts"]
        for attempt in range(1, max_attempts + 1):
            try:
                async with llm_rate_limiter.alimit():
                    return await super()._agenerate(
                        messages,
                        stop=stop,
                        run_manager=run_manager,
                        **kwargs,
                    )
            except Exception as e:
                err_msg = str(e)
                retryable = (
                    "429" in err_msg
                    or "rate limit" in err_msg.lower()
                    or "timeout" in err_msg.lower()
                    or "timed out" in err_msg.lower()
                    or "connection error" in err_msg.lower()
                    or "connecterror" in err_msg.lower()
                    or "temporarily unavailable" in err_msg.lower()
                    or "gateway time-out" in err_msg.lower()
                    or any(code in err_msg for code in ("502", "503", "504"))
                )
                if retryable and attempt < max_attempts:
                    sleep_time = min(10.0, 2.0**attempt)
                    logger.warning(
                        "llm_retry_scheduled_async",
                        attempt=attempt,
                        max_attempts=max_attempts,
                        sleep_time=sleep_time,
                        error=err_msg,
                    )
                    await asyncio.sleep(sleep_time)
                else:
                    logger.error(
                        "llm_async_invocation_failed",
                        attempt=attempt,
                        max_attempts=max_attempts,
                        retryable=retryable,
                        error=err_msg,
                    )
                    raise
        raise RuntimeError("Async LLM invocation exhausted without a response")

    def _stream(
        self,
        messages,
        stop=None,
        run_manager=None,
        **kwargs,
    ):
        with llm_rate_limiter.limit():
            yield from super()._stream(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    async def _astream(
        self,
        messages,
        stop=None,
        run_manager=None,
        **kwargs,
    ):
        async with llm_rate_limiter.alimit():
            async for chunk in super()._astream(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            ):
                yield chunk


blueminds_key = appConfig.get("blueminds_api_key")
blueminds_base_url = (
    appConfig.get("blueminds_base_url") or "https://api.bluesminds.com/v1"
)
blueminds_model = appConfig.get("blueminds_chat_model") or "meta/llama-3.3-70b-instruct"

if not blueminds_key:
    raise RuntimeError(
        "BLUEMINDS_API_KEY is required. Configure it in the environment; "
        "no source-code fallback key is provided."
    )

llm_rate_limiter = SlidingWindowRateLimiter(
    requests_per_minute=appConfig["llm_requests_per_minute"],
    max_concurrency=appConfig["llm_max_concurrency"],
)

http_client = httpx.Client(timeout=appConfig["llm_timeout_seconds"])
http_async_client = httpx.AsyncClient(timeout=appConfig["llm_timeout_seconds"])

chat_llm = RateLimitedChatOpenAI(
    api_key=blueminds_key,
    base_url=blueminds_base_url,
    model=blueminds_model,
    temperature=0,
    # Disable the OpenAI SDK retry loop. RateLimitedChatOpenAI owns the single
    # bounded retry policy, so attempts cannot multiply across nested layers.
    max_retries=0,
    http_client=http_client,
    http_async_client=http_async_client,
)


mini_llm = chat_llm

local_embeddings = TookaLocalEmbeddings()

openAI = {
    "embeddings_llm": chat_llm,
    "embeddings": local_embeddings,
    "chat_llm": chat_llm,
    "mini_llm": mini_llm,
}
