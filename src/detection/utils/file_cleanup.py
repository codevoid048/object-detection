from __future__ import annotations

import time
from pathlib import Path


def cleanup_old_files(base_dirs: list[Path], max_age_seconds: int = 3600) -> None:
    """Delete files older than max_age_seconds in the provided folders."""
    now = time.time()
    for base_dir in base_dirs:
        if not base_dir.exists():
            continue
        for path in base_dir.rglob("*"):
            if not path.is_file():
                continue
            if now - path.stat().st_mtime > max_age_seconds:
                path.unlink(missing_ok=True)
