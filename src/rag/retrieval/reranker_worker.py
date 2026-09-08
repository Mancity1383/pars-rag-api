"""Isolated cross-encoder worker.

This module intentionally has no imports from the API service layer. A spawned
worker loads only the reranker, so a native crash or memory failure cannot
terminate the FastAPI process that owns local embeddings and active SSE
connections.
"""

import json
import os
import sys
import traceback
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

_MODEL = None
_MODEL_KEY = None
_DEVICE = None


def _load_model(settings: dict[str, Any]):
    global _MODEL, _MODEL_KEY, _DEVICE

    max_length = int(settings.get("max_length", 512))
    revision = settings.get("revision")
    dtype = settings.get("dtype", "auto")

    key = (
        settings["model"],
        settings["device"],
        settings["local_files_only"],
        max_length,
        revision,
        dtype,
    )
    if _MODEL is not None and _MODEL_KEY == key:
        return _MODEL

    import torch
    from sentence_transformers import CrossEncoder

    requested_device = settings["device"]
    if requested_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif requested_device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    else:
        device = requested_device

    kwargs = {
        "model_name_or_path": settings["model"],
        "device": device,
        "max_length": max_length,
        "local_files_only": settings["local_files_only"],
    }
    if revision:
        kwargs["revision"] = revision

    if device.startswith("cuda"):
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

    try:
        model = CrossEncoder(**kwargs)
    except Exception:
        if not device.startswith("cuda"):
            raise
        kwargs["device"] = "cpu"
        kwargs.pop("model_kwargs", None)
        model = CrossEncoder(**kwargs)
        device = "cpu"

    _MODEL = model
    _MODEL_KEY = key
    _DEVICE = device
    return model


def score_in_worker(
    query: str,
    texts: list[str],
    settings: dict[str, Any],
) -> tuple[list[float], str]:
    """Load/cache the model and score compact text pairs in the child."""
    model = _load_model(settings)
    pairs = [[query, text] for text in texts]
    scores = model.predict(
        pairs,
        batch_size=settings["batch_size"],
        show_progress_bar=False,
    )
    return [float(score) for score in scores], _DEVICE or settings["device"]


def main() -> None:
    protocol_stdout = sys.stdout
    # Model libraries may print status messages. Keep stdout exclusively for
    # JSON protocol responses so the parent can parse it deterministically.
    sys.stdout = sys.stderr
    for raw_line in sys.stdin:
        request_id = None
        try:
            request = json.loads(raw_line)
            request_id = request.get("id")
            scores, device = score_in_worker(
                request["query"],
                request["texts"],
                request["settings"],
            )
            response = {
                "id": request_id,
                "ok": True,
                "scores": scores,
                "device": device,
            }
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = {
                "id": request_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        protocol_stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        protocol_stdout.flush()


if __name__ == "__main__":
    main()
