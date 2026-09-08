"""Optional, failure-isolated DeepDoc Vision backend."""

from __future__ import annotations

import atexit
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from concurrent.futures.process import BrokenProcessPool
from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger

logger = get_logger(__name__)


class DeepDocVision:
    """Persistent CPU worker with strict availability and failure gates."""

    def __init__(self):
        self._executor: ProcessPoolExecutor | None = None
        self._executor_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._missing_logged: set[str] = set()
        atexit.register(self.close)

    def _model_path(self) -> str:
        return os.path.abspath(
            os.path.join(appConfig["deepdoc_vision_model_dir"], "layout.onnx")
        )

    def available(self, task: str = "layout") -> bool:
        if not appConfig["deepdoc_vision_enabled"]:
            return False
        path = self._model_path()
        exists = os.path.isfile(path)
        if not exists and path not in self._missing_logged:
            self._missing_logged.add(path)
            logger.warning(
                "deepdoc_vision_model_missing_using_existing_pipeline",
                task=task,
                model_path=path,
            )
        return exists

    def _get_executor(self) -> ProcessPoolExecutor:
        with self._executor_lock:
            if self._executor is None:
                self._executor = ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=multiprocessing.get_context("spawn"),
                )
                logger.info(
                    "deepdoc_vision_worker_created",
                    device="cpu",
                    threads=appConfig["deepdoc_vision_threads"],
                )
            return self._executor

    def _discard_executor(self) -> None:
        with self._executor_lock:
            executor = self._executor
            self._executor = None
        if executor is None:
            return
        processes = list(getattr(executor, "_processes", {}).values())
        executor.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            if process.is_alive():
                process.terminate()

    def close(self) -> None:
        self._discard_executor()

    def analyze(
        self,
        image_bytes: bytes,
        task: str = "layout",
    ) -> list[dict[str, Any]]:
        if task != "layout":
            raise ValueError(f"Unsupported DeepDoc Vision task: {task}")
        if not image_bytes or not self.available(task):
            return []

        from src.rag.ingestion.deepdoc_vision_worker import infer_in_worker

        settings = {
            "task": task,
            "model_path": self._model_path(),
            "threads": appConfig["deepdoc_vision_threads"],
            "threshold": appConfig["deepdoc_vision_threshold"],
        }
        with self._request_lock:
            try:
                future = self._get_executor().submit(
                    infer_in_worker,
                    image_bytes,
                    settings,
                )
                regions = future.result(
                    timeout=appConfig["deepdoc_vision_timeout_seconds"]
                )
                logger.info(
                    "deepdoc_vision_inference_completed",
                    task=task,
                    region_count=len(regions),
                )
                return regions
            except TimeoutError:
                logger.error(
                    "deepdoc_vision_timed_out_using_existing_pipeline",
                    task=task,
                    timeout_seconds=appConfig["deepdoc_vision_timeout_seconds"],
                )
            except BrokenProcessPool as exc:
                logger.error(
                    "deepdoc_vision_worker_crashed_using_existing_pipeline",
                    task=task,
                    error=str(exc),
                )
            except Exception as exc:
                logger.warning(
                    "deepdoc_vision_failed_using_existing_pipeline",
                    task=task,
                    error=str(exc),
                    exc_info=True,
                )
            self._discard_executor()
            return []


deepdoc_vision = DeepDocVision()
