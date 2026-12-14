"""The value-head trainer reads branching-harness output as written.

scripts/branching_validation.py stores one .npz of latents per anchor and
points each candidate at it with latent_file / latent_index; it records the
seed split, the scored dream frame and the world-model provenance in the table
and in meta.json. These tests build a small directory in that layout and check
that reward/value_dataset.py and reward/train_value_head.py pick all of it up.
"""

import json

import numpy as np
import pandas as pd
import pytest

from reward.train_value_head import _resolve_world_model, resolve_frame_indices
from reward.value_dataset import load_latent, load_tables, split_from_labels, table_split

N_TOK, C, H, D = 4, 3, 5, 2
WM = {"state_dict_sha256": "c" * 64, "weights": "ema", "path": "wm.pt", "step": 7}


def _harness_dir(root, dreams=True, rfi=(2,), sidecar=False):
    """Two anchors with three candidates each, in the harness layout."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "latents").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for a, (seed, split) in enumerate([(9400, "train"), (9401, "test")]):
        arrays = {
            "current_latent": rng.normal(size=(N_TOK, C)).astype(np.float32),
            "real_latents": rng.normal(size=(3, H, N_TOK, C)).astype(np.float32),
        }
        if dreams:
            arrays["dream_latents"] = rng.normal(size=(3, D, H, N_TOK, C)).astype(np.float32)
        np.savez(root / "latents" / f"anchor_{a:05d}.npz", **arrays)
        for c in range(3):
            rows.append({"anchor_id": a, "seed": seed, "t": 16, "candidate_id": c, "source": "policy",
                         "G_short": 0.1 * c, "G_out": 0.2 * c, "success": 0.0, "task": "", "split": split,
                         "latent_file": f"latents/anchor_{a:05d}.npz", "latent_index": c})
    pd.DataFrame(rows).to_parquet(root / "candidates.parquet")
    (root / "meta.json").write_text(json.dumps({"reward_frame_indices": list(rfi),
                                                "provenance": {"git": {}, "checkpoint": WM}}))
    if sidecar:
        (root / "provenance.json").write_text(json.dumps({"git": {}, "checkpoint": WM}))
    return root / "candidates.parquet"


def test_harness_latents_resolve(tmp_path):
    table = _harness_dir(tmp_path / "h")
    df = load_tables([table])
    row = df.iloc[4]  # anchor 1, candidate 1
    z = np.load(tmp_path / "h" / "latents" / "anchor_00001.npz")
    np.testing.assert_array_equal(load_latent(row.current_latent), z["current_latent"])
    np.testing.assert_array_equal(load_latent(row.real_latents), z["real_latents"][1])
    np.testing.assert_array_equal(load_latent(row.dream_latents), z["dream_latents"][1])
    assert df["task"].isna().all()  # PushT's empty instruction means no task


def test_harness_without_dreams(tmp_path):
    df = load_tables([_harness_dir(tmp_path / "h", dreams=False)])
    assert df["dream_latents"].isna().all() and df["real_latents"].notna().all()


def test_harness_split_is_reused(tmp_path):
    df = load_tables([_harness_dir(tmp_path / "h")])
    labels = table_split(df)
    assert labels is not None
    splits = split_from_labels(labels)
    assert set(df.iloc[splits["train"]]["seed"]) == {9400}
    assert set(df.iloc[splits["test"]]["seed"]) == {9401}
    assert len(splits["val"]) == 0


def test_mixed_tables_fall_back_to_seed_split(tmp_path):
    harness = _harness_dir(tmp_path / "h")
    other = tmp_path / "o" / "t.parquet"
    other.parent.mkdir()
    pd.read_parquet(harness).drop(columns="split").assign(seed=9500).to_parquet(other)
    (other.parent / "latents").symlink_to(tmp_path / "h" / "latents")
    assert table_split(load_tables([harness, other])) is None


def test_frame_indices_from_meta(tmp_path):
    table = str(_harness_dir(tmp_path / "h", rfi=(2,)))
    assert resolve_frame_indices("auto", [table]) == [2]
    assert resolve_frame_indices([2], [table]) == [2]
    with pytest.raises(SystemExit, match="harness scored"):
        resolve_frame_indices([3], [table])
    with pytest.raises(SystemExit, match="needs meta.json"):
        resolve_frame_indices("auto", [str(tmp_path / "nowhere" / "t.parquet")])


def test_frame_indices_disagreeing_tables(tmp_path):
    a = str(_harness_dir(tmp_path / "a", rfi=(2,)))
    b = str(_harness_dir(tmp_path / "b", rfi=(3,)))
    with pytest.raises(ValueError, match="different reward_frame_indices"):
        resolve_frame_indices("auto", [a, b])


def test_provenance_from_meta(tmp_path):
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"world_model": {"checkpoint": None, "provenance_json": None, "use_ema": None,
                                            "allow_unverified": False}})
    fp, rec = _resolve_world_model(cfg, [str(_harness_dir(tmp_path / "h"))])
    assert fp["state_dict_sha256"] == WM["state_dict_sha256"] and fp["weights"] == "ema"
    assert rec["checkpoint"] == WM
