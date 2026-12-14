"""
Training data for the latent value head: the row schema, loading, splits and
anchor-grouped batching.

The schema (ValueRow) is the contract with the branching harness
(scripts/branching_validation.py), the rollout labellers and the teacher
labeller: each writes parquet tables whose rows follow it, and
reward/train_value_head.py reads them. Everything about the format lives in
this module.

See review/VALUE_HEAD.md for the full description.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reward.value_head import frame_roles, gather_inputs, scored_frame_indices

# A latent reference: an array, or a path string "<file>[:<key>][#<index>]".
#   file   .npy, .npz or .pt (a tensor, or a dict of tensors); relative paths
#          are resolved against the table's directory (or `latent_root`)
#   key    entry of an .npz / dict .pt file
#   index  position along axis 0 of the stored array (one file can hold the
#          latents of many rows)
LatentRef = Any


@dataclasses.dataclass
class ValueRow:
    """One row of a value-head training table (one candidate future, or one
    on-policy frame).

    Identity
        anchor_id: the decision state the candidate branches from. Ranking
            pairs are formed only between rows with the same anchor_id. Rows
            that are not branches (rollout frames, probes) get a unique id.
        seed: env seed of the episode the anchor comes from. Train/val/test
            splits are by seed (70/15/15 by default), so all rows of one
            anchor and all anchors of one episode stay in one split.
        candidate_id: index of the candidate within the anchor (0 = the
            policy's own chunk in the harness).
        t: env step of the anchor.
        source: "branch" (harness candidate), "rollout" (on-policy frame) or
            "probe" (gaming-probe state); informational.

    Latents (each a LatentRef; float, the world model's latent space)
        current_latent: [N, C], the real frame at t encoded by the world
            model's image encoder.
        real_latents: [h, N, C] or None, the real future frames at the dream
            offsets (same frame axis as Predictor.dream), encoded the same way.
        dream_latents: [D, h, N, C], [h, N, C] or None, dreamed futures for the
            candidate's actions under the closed-loop settings (EMA/raw weights,
            denoise steps), D noise draws.
        At least one of real_latents and dream_latents is required. Dreamed
        latents share the row's labels (the labels of the real future).

    Labels (NaN = missing; each loss term masks its missing labels)
        G_short: dense truth at the scored frame (PushT: coverage at the end of
            the executed window; LIBERO: goal-predicate fraction if available).
        G_out: Monte Carlo return after the branch (mean over M baseline
            continuations: success, final coverage/progress or normalized
            steps-to-success). Main ranking target.
        success: episode success in {0, 1} (mean over continuations allowed).
        teacher_progress: Robometer progress at the scored frame, in [0, 1].
        task: language instruction (LIBERO), None on PushT.
    """

    anchor_id: str
    seed: int
    current_latent: LatentRef
    real_latents: LatentRef | None = None
    dream_latents: LatentRef | None = None
    candidate_id: int = 0
    t: int = 0
    source: str = "branch"
    G_short: float = math.nan
    G_out: float = math.nan
    success: float = math.nan
    teacher_progress: float = math.nan
    task: str | None = None


REQUIRED_COLUMNS = ("anchor_id", "seed", "current_latent")
LABEL_COLUMNS = ("G_short", "G_out", "success", "teacher_progress")
ALL_COLUMNS = tuple(f.name for f in dataclasses.fields(ValueRow))


LATENT_COLUMNS = ("current_latent", "real_latents", "dream_latents")


def rows_to_frame(rows: Sequence[ValueRow]):
    """pandas DataFrame with the ValueRow columns (in memory; see write_table for parquet)."""
    import pandas as pd

    return pd.DataFrame([dataclasses.asdict(r) for r in rows], columns=list(ALL_COLUMNS))


def write_table(rows: Sequence[ValueRow], path: str | Path) -> None:
    """Write rows to parquet.

    Path latents are stored as strings. Inline arrays are stored as nested
    lists, which parquet supports but which is slow and large: for real data,
    write latents to .npy/.pt files (one file per anchor or per shard, indexed
    with "#i") and store the references.
    """
    df = rows_to_frame(rows)
    for col in LATENT_COLUMNS:
        df[col] = [x.tolist() if isinstance(x, np.ndarray | torch.Tensor) else x for x in df[col]]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


HARNESS_SPLITS = ("train", "val", "test")


def from_harness_table(df, table_dir: str | Path | None = None):
    """Map a branching-harness candidates table onto the ValueRow columns.

    scripts/branching_validation.py stores the latents of every anchor in one
    .npz (`latent_file`, relative to the table) and gives each candidate its
    position in it (`latent_index`): current_latent [N, C], real_latents
    [n_cand, h, N, C] and, unless generated with --no_dreams, dream_latents
    [n_cand, D, h, N, C]. Tables already in the ValueRow layout pass through.
    """
    if "current_latent" in df.columns or not {"latent_file", "latent_index"} <= set(df.columns):
        return df
    df = df.copy()
    files = df["latent_file"].astype(str)
    idx = df["latent_index"].astype(int).astype(str)
    df["current_latent"] = files + ":current_latent"
    df["real_latents"] = files + ":real_latents#" + idx
    root = Path(table_dir) if table_dir is not None else Path(".")
    has_dreams = {f: "dream_latents" in np.load(root / f).files for f in files.unique()}
    df["dream_latents"] = [f"{f}:dream_latents#{i}" if has_dreams[f] else None for f, i in zip(files, idx, strict=True)]
    if "task" in df.columns:
        df["task"] = [t if isinstance(t, str) and t else None for t in df["task"]]
    return df


def table_split(df) -> np.ndarray | None:
    """The table's own split labels when every row has one (harness tables), else None."""
    if "split" not in df.columns:
        return None
    s = df["split"].to_numpy()
    if not all(isinstance(x, str) and x in HARNESS_SPLITS for x in s):
        return None
    return s


def normalize_table(df, table_dir: str | Path | None = None):
    """Check the columns, add missing optional ones, and record the table dir.

    Harness tables are mapped onto the ValueRow columns first (from_harness_table).
    Path latents are made absolute against `table_dir`.
    """
    df = from_harness_table(df, table_dir)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"value table lacks columns {missing}")
    df = df.copy()
    defaults = {f.name: f.default for f in dataclasses.fields(ValueRow) if f.default is not dataclasses.MISSING}
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
    for col in LABEL_COLUMNS:
        df[col] = df[col].astype(float)
    df["anchor_id"] = df["anchor_id"].astype(str)
    df["seed"] = df["seed"].astype(int)
    if table_dir is not None:
        for col in LATENT_COLUMNS:
            df[col] = [_absolute(x, Path(table_dir)) for x in df[col]]
    no_latent = df["real_latents"].isna() & df["dream_latents"].isna()
    if no_latent.any():
        raise ValueError(f"{int(no_latent.sum())} rows have neither real_latents nor dream_latents")
    return df


def load_tables(paths: Sequence[str | Path], latent_root: str | Path | None = None):
    """Concatenate parquet tables; relative latent paths resolve per table."""
    import pandas as pd

    frames = []
    for p in paths:
        p = Path(p)
        frames.append(normalize_table(pd.read_parquet(p), latent_root or p.parent))
    if any("split" in f.columns for f in frames) and not all("split" in f.columns for f in frames):
        # a table without its own split would be split by seed, the others by their labels
        frames = [f.drop(columns="split", errors="ignore") for f in frames]
    if not frames:
        raise ValueError("no value tables given")
    return pd.concat(frames, ignore_index=True)


def _absolute(x, root: Path):
    if isinstance(x, str) and x:
        file = x.split("#")[0].split(":")[0]
        if not Path(file).is_absolute():
            return str(root / x)
    return x


# ---------------------------------------------------------------------------
# Latent loading
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def _load_file(file: str, key: str | None):
    if file.endswith(".npy"):
        arr = np.load(file, mmap_mode="r")
    elif file.endswith(".npz"):
        arr = np.load(file)[key]
    elif file.endswith(".pt"):
        obj = torch.load(file, map_location="cpu", weights_only=True)
        arr = obj[key] if key is not None else obj
    else:
        raise ValueError(f"unsupported latent file {file!r} (.npy, .npz, .pt)")
    return arr


def _to_array(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    arr = np.asarray(x)
    if arr.dtype == object:  # nested lists from parquet
        arr = np.stack([_to_array(v) for v in arr])
    return np.array(arr, dtype=np.float32)  # a writable copy (memory-mapped .npy files are read-only)


def load_latent(ref: LatentRef) -> np.ndarray:
    """Resolve a LatentRef to a float32 array."""
    if isinstance(ref, str):
        path, _, index = ref.partition("#")
        file, _, key = path.partition(":")
        arr = _load_file(file, key or None)
        if index:
            arr = arr[int(index)]
        return _to_array(arr)
    return _to_array(ref)


def _missing(x) -> bool:
    if x is None:
        return True
    return isinstance(x, float) and math.isnan(x)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def _nan_to_tensor(x) -> torch.Tensor:
    return torch.tensor(math.nan if x is None else float(x), dtype=torch.float32)


class ValueDataset(torch.utils.data.Dataset):
    """Preloaded head inputs and labels for a set of rows.

    Each row keeps the current latent plus the scored dream frames (see
    reward.value_head.gather_inputs), for the real future and for every dream
    draw, so the same frame selection is used in training and in the loop.

    Args:
        df: normalized table (normalize_table / load_tables)
        frame_indices, include_last: the frames scored (as in ValueHeadReward)
        mode: "train" mixes real and dreamed latents (dreamed with probability
            p_dream when both exist, a random draw); "real" / "dream" fix the
            source for evaluation (draw 0), falling back to the other one.
        value_target, rank_target: label columns for the value regression and
            the ranking loss
        text_embedder: embeds `task` (None: no task input)
    """

    def __init__(
        self,
        df,
        frame_indices: Sequence[int] | None,
        include_last: bool = True,
        mode: str = "train",
        p_dream: float = 0.5,
        value_target: str = "G_short",
        rank_target: str = "G_out",
        text_embedder=None,
        storage_dtype: torch.dtype = torch.float32,
        seed: int = 0,
    ):
        if mode not in ("train", "real", "dream"):
            raise ValueError(f"mode must be train, real or dream, got {mode!r}")
        self.df = df.reset_index(drop=True)
        self.mode = mode
        self.p_dream = float(p_dream)
        self.rng = np.random.default_rng(seed)
        self.frame_indices = None if frame_indices is None else list(frame_indices)
        self.include_last = include_last

        self.real: list[torch.Tensor | None] = []
        self.dream: list[torch.Tensor | None] = []
        n_scored = None
        for row in self.df.itertuples(index=False):
            cur = torch.from_numpy(load_latent(row.current_latent))
            real = dream = None
            if not _missing(row.real_latents):
                fut = torch.from_numpy(load_latent(row.real_latents))
                real = gather_inputs(fut.unsqueeze(0), cur, self.frame_indices, include_last)[0][0]
                n_scored = n_scored or len(scored_frame_indices(fut.shape[0], self.frame_indices, include_last))
            if not _missing(row.dream_latents):
                fut = torch.from_numpy(load_latent(row.dream_latents))
                if fut.dim() == 3:
                    fut = fut.unsqueeze(0)
                dream = gather_inputs(fut, cur, self.frame_indices, include_last)[0]
                n_scored = n_scored or len(scored_frame_indices(fut.shape[1], self.frame_indices, include_last))
            self.real.append(None if real is None else real.to(storage_dtype))
            self.dream.append(None if dream is None else dream.to(storage_dtype))
        if n_scored is None:
            raise ValueError("empty value dataset")
        self.roles = frame_roles(n_scored)

        self.value_y = torch.tensor(self.df[value_target].to_numpy(dtype=np.float32))
        self.rank_y = torch.tensor(self.df[rank_target].to_numpy(dtype=np.float32))
        self.success = torch.tensor(self.df["success"].to_numpy(dtype=np.float32))
        self.teacher = torch.tensor(self.df["teacher_progress"].to_numpy(dtype=np.float32))
        codes, uniques = _factorize(self.df["anchor_id"].tolist())
        self.anchor = torch.tensor(codes, dtype=torch.long)
        self.anchor_names = uniques
        self._groups: dict[int, np.ndarray] | None = None
        self.seeds = self.df["seed"].to_numpy()

        if text_embedder is not None:
            tasks = ["" if _missing(t) else str(t) for t in self.df["task"]]
            self.task_emb = text_embedder.embed_batch(tasks).float()
        else:
            self.task_emb = torch.zeros(len(self.df), 0)

    def __len__(self) -> int:
        return len(self.df)

    @property
    def frame_shape(self) -> tuple[int, int]:
        x = self.real[0] if self.real[0] is not None else self.dream[0][0]
        return int(x.shape[-2]), int(x.shape[-1])

    def _frames(self, i: int) -> tuple[torch.Tensor, bool]:
        real, dream = self.real[i], self.dream[i]
        if self.mode == "train":
            use_dream = dream is not None and (real is None or self.rng.random() < self.p_dream)
            if use_dream:
                return dream[int(self.rng.integers(dream.shape[0]))], True
            return real, False
        if self.mode == "real":
            return (real, False) if real is not None else (dream[0], True)
        return (dream[0], True) if dream is not None else (real, False)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        frames, is_dream = self._frames(i)
        return {
            "frames": frames.float(),
            "value_y": self.value_y[i],
            "rank_y": self.rank_y[i],
            "success": self.success[i],
            "teacher": self.teacher[i],
            "anchor": self.anchor[i],
            "is_dream": torch.tensor(is_dream),
            "task": self.task_emb[i],
        }

    def batch(self, indices: Sequence[int]) -> dict[str, torch.Tensor]:
        items = [self[int(i)] for i in indices]
        return {k: torch.stack([it[k] for it in items]) for k in items[0]}

    def anchor_groups(self) -> dict[int, np.ndarray]:
        """Anchor code -> row indices (computed once, in O(n log n))."""
        if self._groups is None:
            self._groups = group_rows(self.anchor.numpy())
        return self._groups

    def latent_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-channel mean and std over all stored frames (real and dreamed)."""
        total, total_sq, count = 0.0, 0.0, 0
        for x in [*self.real, *self.dream]:
            if x is None:
                continue
            x = x.float().reshape(-1, x.shape[-1])
            total = total + x.sum(0)
            total_sq = total_sq + (x * x).sum(0)
            count += x.shape[0]
        mean = total / count
        var = (total_sq / count - mean * mean).clamp(min=0)
        return mean, var.sqrt().clamp(min=1e-6)


def group_rows(codes: np.ndarray) -> dict[int, np.ndarray]:
    """Group code -> row indices, in one sort (rows keep their order)."""
    codes = np.asarray(codes)
    if len(codes) == 0:
        return {}
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    starts = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
    return {int(sorted_codes[a]): rows for a, rows in zip(starts, np.split(order, starts[1:]), strict=True)}


def _factorize(values: list[str]) -> tuple[np.ndarray, list[str]]:
    uniques: dict[str, int] = {}
    codes = np.array([uniques.setdefault(v, len(uniques)) for v in values], dtype=np.int64)
    return codes, list(uniques)


# ---------------------------------------------------------------------------
# Splits and sampling
# ---------------------------------------------------------------------------


def split_by_seed(
    seeds: Sequence[int], fractions: Sequence[float] = (0.7, 0.15, 0.15), split_seed: int = 0
) -> dict[str, np.ndarray]:
    """Row indices of train / val / test, splitting the unique seeds.

    Deterministic given split_seed. See split_counts for how many seeds each
    split gets.
    """
    seeds = np.asarray(seeds)
    uniq = np.unique(seeds)
    perm = np.random.default_rng(split_seed).permutation(uniq)
    n_train, n_val, _ = split_counts(len(perm), fractions)
    parts = {
        "train": set(perm[:n_train].tolist()),
        "val": set(perm[n_train:n_train + n_val].tolist()),
        "test": set(perm[n_train + n_val:].tolist()),
    }
    return {k: np.flatnonzero(np.isin(seeds, list(v))) for k, v in parts.items()}


def split_from_labels(labels: Sequence[str]) -> dict[str, np.ndarray]:
    """Row indices of train / val / test from per-row split labels."""
    labels = np.asarray(labels)
    return {k: np.flatnonzero(labels == k) for k in HARNESS_SPLITS}


def harness_frame_indices(tables: Sequence[str | Path]) -> list[int] | None:
    """The reward_frame_indices recorded in meta.json next to harness tables.

    None when no table has a meta.json. Raises if the tables disagree.
    """
    import json

    found = {}
    for t in tables:
        meta = Path(t).parent / "meta.json"
        if meta.exists():
            rfi = json.loads(meta.read_text()).get("reward_frame_indices")
            if rfi is not None:
                found[str(t)] = [int(i) for i in rfi]
    if not found:
        return None
    first = next(iter(found.values()))
    if any(v != first for v in found.values()):
        raise ValueError(f"tables were generated with different reward_frame_indices: {found}")
    return first


def split_counts(n: int, fractions: Sequence[float]) -> tuple[int, int, int]:
    """Seeds per split: nonnegative, summing to n.

    Largest-remainder rounding of fractions * n, then every split with a
    positive fraction gets at least one seed when n allows it (taken from the
    split with the most seeds).
    """
    fr = np.asarray(fractions, dtype=float)
    if fr.shape != (3,) or (fr < 0).any() or abs(fr.sum() - 1.0) > 1e-6:
        raise ValueError(f"fractions must be 3 nonnegative numbers summing to 1, got {tuple(fractions)}")
    raw = fr * n
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts), kind="stable")[: n - counts.sum()]:
        counts[i] += 1
    positive = np.flatnonzero(fr > 0)
    if n >= len(positive):
        for i in positive:
            if counts[i] == 0:
                counts[int(np.argmax(counts))] -= 1
                counts[i] = 1
    assert counts.sum() == n and (counts >= 0).all()
    return int(counts[0]), int(counts[1]), int(counts[2])


def bootstrap_anchors(anchors: Sequence[int], rng: np.random.Generator) -> list[int]:
    """Resample anchors with replacement (one ensemble member's training set)."""
    anchors = list(anchors)
    return [anchors[i] for i in rng.integers(0, len(anchors), size=len(anchors))]


class AnchorBatchSampler:
    """Batches of whole anchors, so ranking pairs share a batch.

    Each epoch shuffles the anchor list (duplicates allowed, for bootstrap
    resampling) and fills batches of about `batch_size` rows, taking at most
    `max_per_anchor` random candidates of each anchor.
    """

    def __init__(
        self,
        groups: dict[int, np.ndarray],
        anchors: Sequence[int],
        batch_size: int = 64,
        max_per_anchor: int = 16,
        seed: int = 0,
        shuffle: bool = True,
    ):
        self.groups = groups
        self.anchors = list(anchors)
        self.batch_size = batch_size
        self.max_per_anchor = max_per_anchor
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[list[int]]:
        order = self.rng.permutation(len(self.anchors)) if self.shuffle else np.arange(len(self.anchors))
        batch: list[int] = []
        for j in order:
            rows = self.groups[self.anchors[j]]
            if len(rows) > self.max_per_anchor:
                rows = self.rng.choice(rows, self.max_per_anchor, replace=False)
            batch.extend(int(r) for r in rows)
            if len(batch) >= self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
