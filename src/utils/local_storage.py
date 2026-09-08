"""Safe local-storage path resolution shared by upload and deletion routes."""

from pathlib import Path


def resolve_storage_path(storage_dir: str, storage_key: str) -> Path:
    storage_root = Path(storage_dir).resolve()
    target = (storage_root / Path(storage_key)).resolve()
    try:
        target.relative_to(storage_root)
    except ValueError as exc:
        raise ValueError("Storage key escapes the configured storage root") from exc
    return target
