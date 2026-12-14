"""
Teacher labels from Robometer-4B: per-frame progress and success probability.

Phase 4.4 of review/REWARD_IMPL_PLAN.md. Two sources:

  dataset   LeRobot datasets on the Hub or local (LIBERO-Plus demos, the LIBERO
            failure set, pi0.5 rollouts saved as LeRobot datasets). Runs the
            same code path as `lerobot-score` (lerobot >= 0.7.1:
            make_reward_model -> make_frame_scorer -> score_dataset), which
            writes `<root>/scores/<score_name>.parquet`, then exports it.
  branching Real branched frames from the branching harness's generated
            dataset (candidates.parquet + latents/anchor_*.npz; see
            label_branching_dataset). Scored with the same per-frame rule as
            lerobot's RobometerFrameScorer: each frame is predicted from
            `num_subsampled_frames` (4) frames spread over the prefix ending at
            it, and the prediction at the last of them is kept.

Output (one parquet per source), read by the latent head's training code:

    episode_index int64, frame_index int64, progress float32,
    success_probability float32   (+ index for datasets; anchor_id,
    candidate_id, future_index for branched frames)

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
    python scripts/label_with_teacher.py branching --branching-dir outputs/branching/libero10 \
        --out labels/robometer_branches.parquet
"""

from __future__ import annotations

import argparse
import json
import re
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
    if "image_flip" in meta:
        check_flip_provenance(meta, meta["image_flip"])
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

_SHA = re.compile(r"[0-9a-f]{40}")


def dataset_root(repo_id: str, root: str | Path | None, sha: str | None, home: Path) -> Path:
    """Local directory the dataset is read from and the score is written to.

    An explicit --root is used as given (a local dataset, its revision is the
    caller's). Hub runs get a directory scoped to the resolved commit,
    `<home>/robometer_labels/<repo_id>/<sha>`: lerobot 0.7.1 reads the
    metadata already present under an explicit root without syncing it, so a
    shared `<home>/<repo_id>` could hold another revision than the one recorded.
    """
    if root is not None:
        return Path(root)
    if sha is None or not _SHA.fullmatch(sha):
        raise SystemExit(
            f"could not resolve {repo_id} to a commit sha (got {sha!r}); go online, pass a sha with "
            "--revision, or label a local copy with --root"
        )
    return Path(home) / "robometer_labels" / repo_id / sha


class FlipRecordingScorer:
    """Wraps a lerobot FrameScorer and adds the dataset-side image transform to
    its provenance. lerobot stores the provenance in the score's `info` and
    refuses to resume staged parts whose `info` differs, so a run interrupted
    with one --image-flip cannot be resumed with the other (the upstream
    provenance only records reward-model config options, not dataset
    transforms)."""

    def __init__(self, scorer, image_flip: str):
        self._scorer = scorer
        self.image_flip = image_flip
        self.name = scorer.name

    @property
    def descriptors(self):
        return self._scorer.descriptors

    @property
    def provenance(self) -> dict:
        prov = dict(self._scorer.provenance)
        prov["dataset_transforms"] = {"image_flip": self.image_flip}
        return prov

    def score_episode(self, dataset, episode_index: int):
        return self._scorer.score_episode(dataset, episode_index)


def check_flip_provenance(meta: dict, image_flip: str) -> None:
    """Refuse to export a score whose stored provenance disagrees with the flip."""
    info = meta.get("lerobot_scores_info") or {}
    stored = (info.get("provenance") or {}).get("dataset_transforms", {}).get("image_flip")
    if stored != image_flip:
        raise ValueError(f"score was computed with image_flip={stored!r}, not {image_flip!r}")


def label_dataset(args) -> Path:
    lerobot_version = require_lerobot_rewards()
    from lerobot.configs import RewardModelConfig
    from lerobot.datasets import SCORES_DIR, LeRobotDataset
    from lerobot.rewards import make_frame_scorer, make_reward_model, score_dataset
    from lerobot.utils.constants import HF_LEROBOT_HOME

    ckpt_rev = resolve_revision(args.checkpoint, args.checkpoint_revision, "model")
    data_rev = resolve_revision(args.repo_id, args.revision, "dataset") if args.root is None else args.revision
    root = dataset_root(args.repo_id, args.root, data_rev, HF_LEROBOT_HOME)
    image_key = args.image_key or KNOWN_IMAGE_KEYS.get(args.repo_id)
    if image_key is None:
        raise SystemExit(f"--image-key is required for {args.repo_id} (no known camera key)")

    overrides = [f"--image_key={image_key}",
                 f"--num_subsampled_frames={args.num_subsampled_frames}"]
    cfg = RewardModelConfig.from_pretrained(args.checkpoint, revision=ckpt_rev, cli_overrides=overrides)
    cfg.device = args.device
    model = make_reward_model(cfg)
    scorer = FlipRecordingScorer(make_frame_scorer(model, batch_size=args.batch_size), args.image_flip)

    transforms = None
    if args.image_flip == "180":
        def transforms(img: torch.Tensor) -> torch.Tensor:  # [C, H, W]
            return torch.flip(img, dims=(-2, -1))

    dataset = LeRobotDataset(args.repo_id, root=root, revision=data_rev, episodes=args.episodes,
                             image_transforms=transforms, download_videos=True)
    score_name = args.score_name or f"robometer_{args.image_flip}"
    score_dataset(dataset, scorer, name=score_name, episodes=args.episodes,
                  resume=not args.overwrite, overwrite=args.overwrite)

    meta = {
        "source": "lerobot_dataset",
        "dataset": {"repo_id": args.repo_id, "revision": data_rev, "root": str(root),
                    "root_kind": "local" if args.root else "hub_commit", "episodes": args.episodes},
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
    targets: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(progress, success_probability) at each target frame (default: every
    frame) of one trajectory [T, H, W, 3] uint8, each predicted from the
    prefix ending at it."""
    frames = flip_frames(frames, image_flip)
    idx = subsample_prefix_indices(frames.shape[0], num_subsampled_frames)
    targets = list(range(frames.shape[0])) if targets is None else list(targets)
    prog = np.empty(len(targets), dtype=np.float32)
    succ = np.empty(len(targets), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(targets), batch_size):
            e = min(s + batch_size, len(targets))
            batch = torch.stack([frames[torch.from_numpy(idx[targets[i]])] for i in range(s, e)])
            p, q = backend(batch, [task] * (e - s))
            prog[s:e] = p[:, -1].float().cpu().numpy()
            succ[s:e] = q[:, -1].float().cpu().numpy()
    return prog, succ


def label_branching_dataset(
    branching_dir: Path,
    backend,
    num_subsampled_frames: int = 4,
    batch_size: int = 32,
    image_flip: str = "none",
    split: str | None = None,
) -> pa.Table:
    """Teacher labels for the real future frames of every branched candidate.

    Reads the branching harness's output (scripts/branching_validation.py
    generate). Each candidate's trajectory is first_frame + history_frames
    (ending at t) + real_frames[latent_index][1:]; the h future frames (dream
    offsets, offset 0 = t) are the targets. episode_index numbers the
    candidates in table order, frame_index is the position in that trajectory
    and future_index the dream offset index.
    """
    from scripts.robometer_real_frame_gate import _npz_path, read_candidates

    df = read_candidates(branching_dir)
    if split is not None and "split" in df:
        df = df[df["split"] == split]
    df = df.sort_values(["anchor_id", "candidate_id"])
    tables, ep = [], 0
    for _, g in df.groupby("anchor_id", sort=True):
        with np.load(_npz_path(branching_dir, str(g["latent_file"].iloc[0])), allow_pickle=False) as z:
            prefix = np.concatenate([z["first_frame"][None], z["history_frames"]], axis=0)
            real = z["real_frames"]
        for row in g.itertuples(index=False):
            future = real[int(row.latent_index)]
            traj = torch.from_numpy(np.concatenate([prefix, future[1:]], axis=0))
            n_p, h = len(prefix), len(future)
            targets = list(range(n_p - 1, n_p - 1 + h))  # frame t (offset 0), then the future
            prog, succ = score_frames_per_prefix(traj, str(row.task), backend, num_subsampled_frames,
                                                 batch_size, image_flip, targets)
            tables.append(pa.table({
                "episode_index": np.full(h, ep, dtype=np.int64),
                "frame_index": np.asarray(targets, dtype=np.int64),
                "progress": prog,
                "success_probability": succ,
                "anchor_id": np.full(h, int(row.anchor_id), dtype=np.int64),
                "candidate_id": np.full(h, int(row.candidate_id), dtype=np.int64),
                "future_index": np.arange(h, dtype=np.int64),
            }))
            ep += 1
    if not tables:
        raise ValueError(f"no candidates to label in {branching_dir}")
    return pa.concat_tables(tables)


def label_branching(args) -> Path:
    ckpt_rev = resolve_revision(args.checkpoint, args.checkpoint_revision, "model")
    backend = LerobotRobometerBackend(args.checkpoint, ckpt_rev, args.device)
    d = Path(args.branching_dir)
    table = label_branching_dataset(d, backend, args.num_subsampled_frames, args.batch_size,
                                    args.image_flip, None if args.split == "all" else args.split)
    meta_path = d / "meta.json"
    meta = {
        "source": "branching_dataset",
        "branching_dir": str(d.resolve()),
        "branching_meta": json.loads(meta_path.read_text()) if meta_path.exists() else None,
        "split": args.split,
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
    d.add_argument("--root", default=None,
                   help="local dataset root, used as is (default for Hub datasets: "
                        "$HF_LEROBOT_HOME/robometer_labels/<repo-id>/<commit sha>)")
    d.add_argument("--revision", default=None, help="dataset revision (resolved to a sha)")
    d.add_argument("--image-key", default=None, help=f"camera feature; known: {KNOWN_IMAGE_KEYS}")
    d.add_argument("--episodes", type=int, nargs="*", default=None)
    d.add_argument("--score-name", default=None)
    d.add_argument("--overwrite", action="store_true")

    f = sub.add_parser("branching", help="label real branched frames from the branching harness")
    common(f)
    f.add_argument("--branching-dir", required=True,
                   help="output dir of `scripts/branching_validation.py generate`")
    f.add_argument("--split", default="all", help="anchor split to label ('all' for every split)")

    args = ap.parse_args(argv)
    out = label_dataset(args) if args.source == "dataset" else label_branching(args)
    print(f"[label] wrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
