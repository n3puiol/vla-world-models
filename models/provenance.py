"""
Provenance record for every results / aggregate / calibration JSON.

provenance() captures what is needed to tie an output file to its inputs:
git commit and dirty flag of this repo, lerobot version (and commit when the
editable checkout is a git repo), the checkpoint path with the SHA-256 of the
state dict actually loaded, which weights were used (EMA or raw), an optional
hash of an embeddings directory, and the CLI arguments.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import subprocess
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_info(path: Path = _REPO_ROOT) -> dict[str, Any]:
    sha = _git(["rev-parse", "HEAD"], path)
    status = _git(["status", "--porcelain", "--untracked-files=no"], path)
    return {"sha": sha, "dirty": bool(status) if status is not None else None}


def lerobot_info() -> dict[str, Any]:
    info: dict[str, Any] = {"version": None, "sha": None, "path": None}
    try:
        from importlib.metadata import version

        info["version"] = version("lerobot")
    except Exception:  # noqa: BLE001 - optional dependency
        pass
    try:
        import importlib.util

        spec = importlib.util.find_spec("lerobot")
        if spec is not None and spec.origin:
            pkg_dir = Path(spec.origin).resolve().parent
            info["path"] = str(pkg_dir)
            g = git_info(pkg_dir)
            info["sha"], info["dirty"] = g["sha"], g["dirty"]
    except Exception:  # noqa: BLE001
        pass
    return info


def dir_sha256(path: str | Path, pattern: str = "*") -> str | None:
    """SHA-256 over the names and bytes of the files in a directory (non-recursive)."""
    p = Path(path)
    if not p.is_dir():
        return None
    h = hashlib.sha256()
    for f in sorted(p.glob(pattern)):
        if f.is_file():
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, str | int | float | bool) or x is None:
        return x
    return str(x)


def provenance(
    model=None,
    checkpoint_path: str | None = None,
    args: Any = None,
    embeddings_dir: str | Path | None = None,
    extra: dict | None = None,
) -> dict[str, Any]:
    """Build the provenance dict.

    Args:
        model: a Predictor returned by models.checkpoint.load_predictor (its
            `checkpoint_info` supplies path, step, weights and state-dict hash)
        checkpoint_path: used when no model is given
        args: argparse Namespace or dict of the run's arguments
        embeddings_dir: reward embeddings directory to hash (goal, baseline,
            calibration files)
        extra: any additional fields
    """
    rec: dict[str, Any] = {
        "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "git": git_info(),
        "lerobot": lerobot_info(),
    }
    info = getattr(model, "checkpoint_info", None) if model is not None else None
    if info is not None:
        rec["checkpoint"] = {k: v for k, v in info.items() if k not in ("norm_stats", "data_split")}
    elif checkpoint_path is not None:
        rec["checkpoint"] = {"path": str(checkpoint_path)}
    if embeddings_dir is not None:
        rec["embeddings"] = {
            "dir": str(embeddings_dir),
            "pt_sha256": dir_sha256(embeddings_dir, "*.pt"),
        }
    if args is not None:
        rec["args"] = _jsonable(vars(args) if hasattr(args, "__dict__") else dict(args))
    if extra:
        rec.update(_jsonable(extra))
    return rec
