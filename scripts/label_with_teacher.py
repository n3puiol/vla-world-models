"""
Teacher labels from Robometer-4B: per-frame progress and success probability.

Phase 4.4 of review/REWARD_IMPL_PLAN.md. Two sources:

  dataset   LeRobot datasets on the Hub or local (LIBERO-Plus demos, the LIBERO
            failure set, pi0.5 rollouts saved as LeRobot datasets). Runs the
            same code path as `lerobot-score` (lerobot >= 0.7.1:
            make_reward_model -> make_frame_scorer -> score_dataset), which
            writes `<root>/scores/<score_name>.parquet`, then exports it.
  frames    Real branched frames written by the branching harness, as .npz
            files (see load_branch_file). Scored with the same per-frame rule
            as lerobot's RobometerFrameScorer: each frame is predicted from
            `num_subsampled_frames` (4) frames spread over the prefix ending at
            it, and the prediction at the last of them is kept.

Output (one parquet per source), read by the latent head's training code:

    episode_index int64, frame_index int64, progress float32,
    success_probability float32   (+ source-specific id columns)

The parquet's schema metadata (key b"teacher_labels") and a sidecar
`<out>.json` record the dataset id and resolved revision (commit sha), the
checkpoint id and resolved revision, the lerobot version, the image key, the
image flip and the scorer options. Revisions are resolved to commit shas
before loading, so the recorded revision is the one that was used.

Examples (GPU, after the lerobot >= 0.7.1 upgrade):

    python scripts/label_with_teacher.py dataset --repo-id lerobot/libero_plus \
        --out labels/robometer_libero_plus.parquet
    python scripts/label_with_teacher.py dataset --repo-id n3puiol/libero_failures_lerobot \
        --out labels/robometer_libero_failures.parquet
    python scripts/label_with_teacher.py dataset --repo-id local/pi05_rollouts \
        --root data/rollouts/pi05_libero10 --out labels/robometer_pi05.parquet
    python scripts/label_with_teacher.py frames --frames-dir outputs/branching/libero/frames \
        --out labels/robometer_branches.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reward.pixel_judge import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    LerobotRobometerBackend,
    flip_frames,
    require_lerobot_rewards,
)

PROGRESS_SIGNAL = "robometer.progress"
SUCCESS_SIGNAL = "robometer.success_probability"
META_KEY = b"teacher_labels"
LABEL_COLUMNS = ("episode_index", "frame_index", "progress", "success_probability")

# Camera feature of each known dataset (checked in meta/info.json on the Hub).
# The Robometer config default, observation.images.top, matches none of them.
KNOWN_IMAGE_KEYS = {
    "lerobot/libero_plus": "observation.images.front",
    "n3puiol/libero_failures_lerobot": "observation.images.primary",
    "lerobot/libero_10_image": "observation.images.image",
}


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def write_labels(table: pa.Table, out: Path, meta: dict) -> Path:
    """Cast the label columns, attach `meta` to the schema and a sidecar json."""
    missing = [c for c in LABEL_COLUMNS if c not in table.column_names]
    if missing:
        raise ValueError(f"label table misses columns {missing}")
    types = {"episode_index": pa.int64(), "frame_index": pa.int64(),
             "progress": pa.float32(), "success_probability": pa.float32()}
    cols = list(LABEL_COLUMNS) + [c for c in table.column_names if c not in LABEL_COLUMNS]
    table = table.select(cols)
    for name, typ in types.items():
        table = table.set_column(table.schema.get_field_index(name), name, table[name].cast(typ))
    table = table.replace_schema_metadata({META_KEY: json.dumps(meta, sort_keys=True).encode()})
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    return out


def read_label_meta(path: Path) -> dict:
    return json.loads(pq.read_schema(path).metadata[META_KEY])


def export_lerobot_scores(scores_parquet: Path, out: Path, meta: dict) -> Path:
    """Turn a lerobot `scores/<name>.parquet` (columns index, episode_index,
    frame_index, robometer.progress, robometer.success_probability, plus the
    scorer's provenance in its schema metadata) into the label format."""
    src = pq.read_table(scores_parquet)
    for c in ("episode_index", "frame_index", PROGRESS_SIGNAL, SUCCESS_SIGNAL):
        if c not in src.column_names:
            raise ValueError(f"{scores_parquet} has no column {c!r}; is it a Robometer score?")
    src_meta = src.schema.metadata or {}
    info = src_meta.get(b"lerobot.scores.info")
    meta = dict(meta)
    if info is not None:
        meta["lerobot_scores_info"] = json.loads(info)
    table = pa.table({
        "episode_index": src["episode_index"],
        "frame_index": src["frame_index"],
        "progress": src[PROGRESS_SIGNAL],
        "success_probability": src[SUCCESS_SIGNAL],
        "index": src["index"] if "index" in src.column_names else pa.nulls(len(src), pa.int64()),
    })
    return write_labels(table, out, meta)


# ---------------------------------------------------------------------------
# Revisions
# ---------------------------------------------------------------------------


def resolve_revision(repo_id: str, revision: str | None, repo_type: str) -> str | None:
    """Commit sha of `revision` on the Hub (None for local paths or offline)."""
    if Path(repo_id).exists():
        return revision
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        info = (api.dataset_info(repo_id, revision=revision) if repo_type == "dataset"
                else api.model_info(repo_id, revision=revision))
        return info.sha
    except Exception as e:  # local-only datasets (local/...), offline runs
        print(f"[label] could not resolve the {repo_type} revision of {repo_id}: {e}")
        return revision


# ---------------------------------------------------------------------------
# Source 1: LeRobot datasets via lerobot's scoring workflow
# ---------------------------------------------------------------------------


def label_dataset(args) -> Path:
    lerobot_version = require_lerobot_rewards()
    from lerobot.configs import RewardModelConfig
    from lerobot.datasets import SCORES_DIR, LeRobotDataset
    from lerobot.rewards import make_frame_scorer, make_reward_model, score_dataset
    from lerobot.utils.constants import HF_LEROBOT_HOME

    ckpt_rev = resolve_revision(args.checkpoint, args.checkpoint_revision, "model")
    data_rev = resolve_revision(args.repo_id, args.revision, "dataset") if args.root is None else args.revision
    image_key = args.image_key or KNOWN_IMAGE_KEYS.get(args.repo_id)
    if image_key is None:
        raise SystemExit(f"--image-key is required for {args.repo_id} (no known camera key)")

    overrides = [f"--image_key={image_key}",
                 f"--num_subsampled_frames={args.num_subsampled_frames}"]
    cfg = RewardModelConfig.from_pretrained(args.checkpoint, revision=ckpt_rev, cli_overrides=overrides)
    cfg.device = args.device
    model = make_reward_model(cfg)
    scorer = make_frame_scorer(model, batch_size=args.batch_size)

    transforms = None
    if args.image_flip == "180":
        def transforms(img: torch.Tensor) -> torch.Tensor:  # [C, H, W]
            return torch.flip(img, dims=(-2, -1))

    root = Path(args.root) if args.root else HF_LEROBOT_HOME / args.repo_id
    dataset = LeRobotDataset(args.repo_id, root=root, revision=data_rev, episodes=args.episodes,
                             image_transforms=transforms, download_videos=True)
    score_name = args.score_name or f"robometer_{args.image_flip}"
    score_dataset(dataset, scorer, name=score_name, episodes=args.episodes,
                  resume=not args.overwrite, overwrite=args.overwrite)

    meta = {
        "source": "lerobot_dataset",
        "dataset": {"repo_id": args.repo_id, "revision": data_rev, "root": str(root),
                    "episodes": args.episodes},
        "checkpoint": {"id": args.checkpoint, "revision": ckpt_rev},
        "lerobot_version": lerobot_version,
        "image_key": image_key,
        "image_flip": args.image_flip,
        "num_subsampled_frames": args.num_subsampled_frames,
        "score_name": score_name,
    }
    return export_lerobot_scores(Path(dataset.root) / SCORES_DIR / f"{score_name}.parquet",
                                 Path(args.out), meta)


# ---------------------------------------------------------------------------
# Source 2: real branched frames from the branching harness
# ---------------------------------------------------------------------------


def load_branch_file(path: Path) -> dict:
    """One branch: `frames` uint8 [T, H, W, 3] in time order (real prefix from
    the episode start, then the executed branch), `task` str; optional
    `anchor_id`, `candidate_id`, `frame_index` [T] (env step of each frame)."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if "frames" not in d or "task" not in d:
        raise ValueError(f"{path}: needs arrays 'frames' and 'task'")
    frames = d["frames"]
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"{path}: frames must be uint8 [T, H, W, 3], got {frames.dtype} {frames.shape}")
    d["task"] = str(d["task"])
    return d


def subsample_prefix_indices(num_frames: int, k: int) -> list[np.ndarray]:
    """lerobot RobometerFrameScorer rule: for frame i, k indices
    np.linspace(0, i, k) truncated to int (repeats allowed early on)."""
    return [np.linspace(0, i, k, dtype=np.int64) for i in range(num_frames)]


def score_frames_per_prefix(
    frames: torch.Tensor,
    task: str,
    backend: Callable[[torch.Tensor, list[str]], tuple[torch.Tensor, torch.Tensor]],
    num_subsampled_frames: int = 4,
    batch_size: int = 32,
    image_flip: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (progress, success_probability) [T] for one trajectory."""
    frames = flip_frames(frames, image_flip)
    idx = subsample_prefix_indices(frames.shape[0], num_subsampled_frames)
    prog = np.empty(frames.shape[0], dtype=np.float32)
    succ = np.empty(frames.shape[0], dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(idx), batch_size):
            e = min(s + batch_size, len(idx))
            batch = torch.stack([frames[torch.from_numpy(idx[i])] for i in range(s, e)])
            p, q = backend(batch, [task] * (e - s))
            prog[s:e] = p[:, -1].float().cpu().numpy()
            succ[s:e] = q[:, -1].float().cpu().numpy()
    return prog, succ


def label_branch_files(
    files: Sequence[Path],
    backend,
    num_subsampled_frames: int = 4,
    batch_size: int = 32,
    image_flip: str = "none",
) -> pa.Table:
    """Label table for branch files; episode_index is the file's position in
    the sorted list, and the file name, anchor and candidate ids are kept."""
    tables = []
    for ep, path in enumerate(files):
        d = load_branch_file(path)
        frames = torch.from_numpy(d["frames"])
        prog, succ = score_frames_per_prefix(frames, d["task"], backend, num_subsampled_frames,
                                             batch_size, image_flip)
        n = len(prog)
        fidx = d["frame_index"].astype(np.int64) if "frame_index" in d else np.arange(n, dtype=np.int64)
        tables.append(pa.table({
            "episode_index": np.full(n, ep, dtype=np.int64),
            "frame_index": fidx,
            "progress": prog,
            "success_probability": succ,
            "source_file": [path.name] * n,
            "anchor_id": np.full(n, int(d.get("anchor_id", -1)), dtype=np.int64),
            "candidate_id": np.full(n, int(d.get("candidate_id", -1)), dtype=np.int64),
        }))
    if not tables:
        raise ValueError("no branch files to label")
    return pa.concat_tables(tables)


def label_frames(args) -> Path:
    files = sorted(Path(args.frames_dir).glob(args.pattern))
    if not files:
        raise SystemExit(f"no files matching {args.pattern} in {args.frames_dir}")
    ckpt_rev = resolve_revision(args.checkpoint, args.checkpoint_revision, "model")
    backend = LerobotRobometerBackend(args.checkpoint, ckpt_rev, args.device)
    table = label_branch_files(files, backend, args.num_subsampled_frames, args.batch_size,
                               args.image_flip)
    meta = {
        "source": "branch_frames",
        "frames_dir": str(Path(args.frames_dir).resolve()),
        "n_files": len(files),
        "checkpoint": {"id": args.checkpoint, "revision": ckpt_rev},
        "lerobot_version": backend.lerobot_version,
        "image_flip": args.image_flip,
        "num_subsampled_frames": args.num_subsampled_frames,
    }
    return write_labels(table, Path(args.out), meta)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="source", required=True)

    def common(p):
        p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
        p.add_argument("--checkpoint-revision", default=None, help="branch, tag or sha (resolved to a sha)")
        p.add_argument("--device", default="cuda")
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--num-subsampled-frames", type=int, default=4)
        p.add_argument("--image-flip", choices=("none", "180"), default="none",
                       help="rotate frames 180 degrees before scoring (decide with the T0 gate)")
        p.add_argument("--out", required=True, help="output parquet")

    d = sub.add_parser("dataset", help="label a LeRobot dataset with lerobot's scorer")
    common(d)
    d.add_argument("--repo-id", required=True)
    d.add_argument("--root", default=None, help="local dataset root (default $HF_LEROBOT_HOME/<repo-id>)")
    d.add_argument("--revision", default=None, help="dataset revision (resolved to a sha)")
    d.add_argument("--image-key", default=None, help=f"camera feature; known: {KNOWN_IMAGE_KEYS}")
    d.add_argument("--episodes", type=int, nargs="*", default=None)
    d.add_argument("--score-name", default=None)
    d.add_argument("--overwrite", action="store_true")

    f = sub.add_parser("frames", help="label real branched frames (.npz) from the branching harness")
    common(f)
    f.add_argument("--frames-dir", required=True)
    f.add_argument("--pattern", default="*.npz")

    args = ap.parse_args(argv)
    out = label_dataset(args) if args.source == "dataset" else label_frames(args)
    print(f"[label] wrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
