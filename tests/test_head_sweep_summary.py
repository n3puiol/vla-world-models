"""scripts/summarize_head_sweep.py picks the smallest run within the tolerance
of the best validation score and never looks at test scores."""

import json

from scripts.summarize_head_sweep import load_runs, select


def _run(root, name, n_params, val, test):
    d = root / name
    d.mkdir()
    m = {"n_params": n_params, "shared_trunk": False,
         "val_real": {"spearman_score": val}, "val_dream": {"spearman_score": val},
         "test_real": {"spearman_score": test}, "test_dream": {"spearman_score": test}}
    (d / "metrics.json").write_text(json.dumps(m))


def test_smallest_within_tolerance_wins(tmp_path):
    _run(tmp_path, "big", 2_400_000, 0.50, 0.10)
    _run(tmp_path, "mid", 600_000, 0.495, 0.90)
    _run(tmp_path, "small", 100_000, 0.40, 0.99)
    runs = load_runs(tmp_path)
    assert select(runs, tolerance=0.01)["name"] == "mid"
    assert select(runs, tolerance=0.0)["name"] == "big"
    assert select(runs, tolerance=0.2)["name"] == "small"
