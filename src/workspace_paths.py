from __future__ import annotations

import os
import subprocess
from pathlib import Path


_SHARED_STORAGE_ROOTS = {"data", "models"}


def shared_workspace_root(start: str | Path | None = None) -> Path:
    env_root = os.environ.get("MEMLLM_SHARED_WORKSPACE_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    probe_root = Path(start or Path.cwd()).resolve()
    try:
        common_dir = subprocess.check_output(
            ["git", "-C", str(probe_root), "rev-parse", "--git-common-dir"],
            text=True,
        ).strip()
    except Exception:
        return probe_root

    common_path = Path(common_dir)
    if not common_path.is_absolute():
        common_path = (probe_root / common_path).resolve()
    return common_path.parent.resolve()


def resolve_shared_storage_path(path: str | Path, *, start: str | Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if not candidate.parts:
        return candidate
    if candidate.parts[0] not in _SHARED_STORAGE_ROOTS:
        return candidate
    return shared_workspace_root(start) / candidate
