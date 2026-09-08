"""Persistent, failure-isolated client for the dedicated PaddleOCR venv."""

from __future__ import annotations

import atexit
import base64
import json
import os
import subprocess
import threading
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger

logger = get_logger(__name__)


class LocalPaddleOCR:
    def __init__(self):
        self._process = None
        self._lock = threading.Lock()
        self._read_executor = None
        self._stderr_tail = deque(maxlen=40)
        self._missing_logged = False
        self._runtime_info: dict[str, Any] = {}
        atexit.register(self.close)

    def available(self) -> bool:
        if not appConfig["paddleocr_local_enabled"]:
            return False
        python_path = appConfig["paddleocr_local_python"]
        model_dirs = (
            appConfig["paddleocr_local_det_model_dir"],
            appConfig["paddleocr_local_rec_model_dir"],
        )
        models_available = all(path and os.path.isdir(path) for path in model_dirs)
        cached_model_dirs = tuple(
            os.path.join(
                appConfig["paddleocr_local_cache_dir"],
                "official_models",
                appConfig[key],
            )
            for key in (
                "paddleocr_local_det_model_name",
                "paddleocr_local_rec_model_name",
            )
        )
        cached_models_available = all(os.path.isdir(path) for path in cached_model_dirs)
        available = os.path.isfile(python_path) and (
            models_available
            or cached_models_available
            or appConfig["paddleocr_local_allow_model_download"]
        )
        if not available and not self._missing_logged:
            self._missing_logged = True
            logger.warning(
                "paddleocr_local_unavailable_using_existing_ocr",
                python=python_path,
                det_model_dir=model_dirs[0] or None,
                rec_model_dir=model_dirs[1] or None,
                cache_dir=appConfig["paddleocr_local_cache_dir"],
                allow_model_download=appConfig["paddleocr_local_allow_model_download"],
            )
        return available

    @staticmethod
    def _settings() -> dict[str, Any]:
        keys = (
            "paddleocr_local_det_model_name",
            "paddleocr_local_rec_model_name",
            "paddleocr_local_ocr_version",
            "paddleocr_local_language",
            "paddleocr_local_det_model_dir",
            "paddleocr_local_rec_model_dir",
            "paddleocr_local_threads",
            "paddleocr_local_device",
            "paddleocr_local_require_gpu",
            "paddleocr_local_recognition_batch_size",
            "paddleocr_local_use_doc_orientation",
            "paddleocr_local_use_doc_unwarping",
            "paddleocr_local_use_textline_orientation",
        )
        return {key.removeprefix("paddleocr_local_"): appConfig[key] for key in keys}

    def _drain_stderr(self, process):
        if process.stderr is None:
            return
        for line in process.stderr:
            clean = line.strip()
            if clean:
                self._stderr_tail.append(clean)

    def _start(self):
        if self._process is not None and self._process.poll() is None:
            return self._process
        worker_path = os.path.join(
            os.path.dirname(__file__),
            "paddleocr_local_worker.py",
        )
        environment = os.environ.copy()
        environment.update(
            {
                "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
                "PADDLE_PDX_MODEL_SOURCE": "BOS",
                "PADDLE_PDX_CACHE_HOME": appConfig["paddleocr_local_cache_dir"],
                "OMP_NUM_THREADS": str(appConfig["paddleocr_local_threads"]),
                "PYTHONIOENCODING": "utf-8",
            }
        )
        self._stderr_tail.clear()
        self._process = subprocess.Popen(
            [appConfig["paddleocr_local_python"], worker_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=environment,
            creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
        )
        threading.Thread(
            target=self._drain_stderr,
            args=(self._process,),
            daemon=True,
        ).start()
        self._read_executor = ThreadPoolExecutor(max_workers=1)
        logger.info(
            "paddleocr_local_worker_started",
            pid=self._process.pid,
            device=appConfig["paddleocr_local_device"],
            threads=appConfig["paddleocr_local_threads"],
        )
        return self._process

    def _discard(self):
        process = self._process
        executor = self._read_executor
        self._process = None
        self._read_executor = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def close(self):
        with self._lock:
            self._discard()

    def _request(self, request: dict[str, Any]) -> dict[str, Any]:
        request_id = uuid.uuid4().hex
        request.update({"id": request_id, "settings": self._settings()})
        with self._lock:
            try:
                process = self._start()
                if process.stdin is None or process.stdout is None:
                    raise RuntimeError("PaddleOCR worker pipes are unavailable")
                process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
                process.stdin.flush()
                if self._read_executor is None:
                    raise RuntimeError("PaddleOCR worker reader is unavailable")
                future = self._read_executor.submit(process.stdout.readline)
                line = future.result(
                    timeout=appConfig["paddleocr_local_timeout_seconds"]
                )
                if not line:
                    raise RuntimeError(
                        f"PaddleOCR worker exited with code {process.poll()}"
                    )
                response = json.loads(line)
                if response.get("id") != request_id:
                    raise RuntimeError("PaddleOCR response ID mismatch")
                if not response.get("ok"):
                    raise RuntimeError(response.get("error", "unknown error"))
                runtime = response.get("runtime")
                if isinstance(runtime, dict):
                    previous = self._runtime_info
                    self._runtime_info = runtime
                    if runtime != previous:
                        logger.info("paddleocr_local_runtime_ready", **runtime)
                return response
            except TimeoutError:
                logger.error(
                    "paddleocr_local_timed_out_using_existing_ocr",
                    timeout_seconds=appConfig["paddleocr_local_timeout_seconds"],
                )
            except Exception as exc:
                logger.warning(
                    "paddleocr_local_failed_using_existing_ocr",
                    error=str(exc),
                    stderr_tail=list(self._stderr_tail)[-8:],
                )
            self._discard()
            return {}

    def health(self) -> dict[str, Any]:
        if not self.available():
            return {"available": False}
        response = self._request({"operation": "health"})
        return {
            "available": bool(response),
            **(response.get("runtime") or {}),
        }

    def recognize(self, image_bytes: bytes) -> list[dict]:
        if not image_bytes or not self.available():
            return []
        response = self._request(
            {
                "operation": "recognize",
                "image_base64": base64.b64encode(image_bytes).decode("ascii"),
            }
        )
        lines = [
            item
            for item in response.get("lines", [])
            if item.get("text", "").strip()
            and float(item.get("score", 0))
            >= appConfig["paddleocr_local_min_confidence"]
        ]
        if response:
            logger.info(
                "paddleocr_local_recognition_completed",
                line_count=len(lines),
                elapsed_ms=response.get("elapsed_ms"),
                actual_device=(response.get("runtime") or {}).get("actual_device"),
            )
        return lines


local_paddleocr = LocalPaddleOCR()
