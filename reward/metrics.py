"""
Within-anchor ranking metrics for reward validation (gates T0 to T4).

Every ranking metric is computed inside one anchor (the candidates branched
from the same state) and then summarized over anchors, with a bootstrap CI
that resamples anchors. Pooled correlations across anchors would mostly
measure the shared trend between states (review 2.1), which says nothing
about choosing between chunks from one state.

Conventions: `scores` are reward values (higher is better), `truth` the
ground-truth labels (G_out or G_short), `groups` the anchor id of each
candidate. Undefined per-anchor values (constant scores or truth) are NaN
and are dropped before summarizing; the count of anchors used is reported.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats

DEFAULT_GAP_BINS = (0.0, 0.02, 0.05, 0.1, 0.2, 1.0 + 1e-9)


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------


def _degenerate(x: np.ndarray, y: np.ndarray) -> bool:
    return len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0


def spearman(x, y) -> float:
    """Spearman rho (average ranks for ties); NaN if either side is constant."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if _degenerate(x, y):
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def kendall(x, y) -> float:
    """Kendall tau-b (tie-corrected); NaN if either side is constant."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if _degenerate(x, y):
        return float("nan")
    return float(stats.kendalltau(x, y).statistic)


def pearson(x, y) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if _degenerate(x, y):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def group_indices(groups) -> list[np.ndarray]:
    """Row indices of each group, in order of first appearance."""
    groups = np.asarray(groups)
    _, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    order = np.argsort(first)
    return [np.flatnonzero(inverse == g) for g in order]


def per_anchor(fn: Callable[[np.ndarray, np.ndarray], float], scores, truth, groups) -> np.ndarray:
    """fn(scores_a, truth_a) for each anchor a: [n_anchors]."""
    scores, truth = np.asarray(scores, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    return np.array([fn(scores[i], truth[i]) for i in group_indices(groups)], dtype=np.float64)


def within_anchor_corr(scores, truth, groups, method: str = "spearman") -> np.ndarray:
    fn = {"spearman": spearman, "kendall": kendall, "pearson": pearson}[method]
    return per_anchor(fn, scores, truth, groups)


# ---------------------------------------------------------------------------
# Pairwise ordering and top-1 selection
# ---------------------------------------------------------------------------


def pairwise_counts(scores, truth, bins: Sequence[float] = DEFAULT_GAP_BINS) -> tuple[np.ndarray, np.ndarray]:
    """For one anchor: (correct [n_bins], pairs [n_bins]) over candidate pairs.

    A pair counts in the bin of its true gap |truth_i - truth_j|; pairs with
    a zero true gap have no correct order and are skipped. A pair is correct
    when the score orders it like the truth; a score tie counts 0.5.
    """
    s, g = np.asarray(scores, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    i, j = np.triu_indices(len(s), k=1)
    dg, ds = g[i] - g[j], s[i] - s[j]
    keep = dg != 0
    dg, ds = dg[keep], ds[keep]
    credit = np.where(ds == 0, 0.5, (np.sign(ds) == np.sign(dg)).astype(np.float64))
    b = np.digitize(np.abs(dg), bins[1:-1], right=False)
    n_bins = len(bins) - 1
    correct = np.bincount(b, weights=credit, minlength=n_bins)[:n_bins]
    pairs = np.bincount(b, minlength=n_bins)[:n_bins].astype(np.float64)
    return correct, pairs


def pairwise_accuracy(scores, truth, groups, bins: Sequence[float] = DEFAULT_GAP_BINS):
    """Per-anchor pair counts: (correct [n_anchors, n_bins], pairs [n_anchors, n_bins])."""
    scores, truth = np.asarray(scores, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    res = [pairwise_counts(scores[i], truth[i], bins) for i in group_indices(groups)]
    return np.stack([r[0] for r in res]), np.stack([r[1] for r in res])


def top1(scores, truth, default_index: int = 0) -> dict[str, float]:
    """Top-1 selection inside one anchor.

    regret: truth(best) - truth(argmax score)
    regret_default: truth(best) - truth(default candidate)
    regret_random: truth(best) - mean(truth) (expected regret of a random pick)
    beats_default: 1 if the chosen candidate is truly better than the default,
        0.5 on a tie, 0 if worse
    gain_vs_default: truth(chosen) - truth(default)
    Score ties at the max are a uniform random pick among the tied set: every
    value is the expectation over that pick (for beats_default, the mean of
    the per-candidate win / tie credits, not a comparison of the mean truth).
    """
    s, g = np.asarray(scores, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    best = g.max()
    tied = np.flatnonzero(s == s.max())
    chosen = g[tied]
    d = g[default_index]
    credit = np.where(chosen > d, 1.0, np.where(chosen == d, 0.5, 0.0))
    return {
        "regret": float(best - chosen.mean()),
        "regret_default": float(best - d),
        "regret_random": float(best - g.mean()),
        "beats_default": float(credit.mean()),
        "gain_vs_default": float(chosen.mean() - d),
    }


def top1_per_anchor(scores, truth, groups, default_index: int = 0) -> dict[str, np.ndarray]:
    scores, truth = np.asarray(scores, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    rows = [top1(scores[i], truth[i], default_index) for i in group_indices(groups)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {}


# ---------------------------------------------------------------------------
# Episode-level and noise metrics
# ---------------------------------------------------------------------------


def auroc(scores, labels) -> float:
    """Area under the ROC curve (Mann-Whitney U with average ranks for ties)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def noise_variance_fraction(score_matrix) -> float:
    """Share of the score variance inside one anchor that comes from dream noise.

    score_matrix: [n_candidates, D] scores of each candidate under D noise
    draws. Returns mean_c var_d(score) / var_{c,d}(score) (population
    variances); 0 = the ranking is set by the candidates, 1 = pure noise.
    """
    m = np.asarray(score_matrix, dtype=np.float64)
    total = m.var()
    if m.shape[1] < 2 or total == 0:
        return float("nan")
    return float(m.var(axis=1).mean() / total)


def gain_agreement(predicted, realized) -> dict[str, float]:
    """Predicted versus realized gain over decisions (gate T3).

    slope: least-squares slope of realized on predicted; corr: Pearson;
    sign_agreement: fraction of decisions where both have the same sign
    (decisions with a zero realized gain are skipped).
    """
    p, r = np.asarray(predicted, dtype=np.float64), np.asarray(realized, dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(r)
    p, r = p[ok], r[ok]
    out = {"n": float(len(p)), "slope": float("nan"), "corr": pearson(p, r), "sign_agreement": float("nan")}
    if len(p) >= 2 and np.ptp(p) > 0:
        out["slope"] = float(np.polyfit(p, r, 1)[0])
    nz = r != 0
    if nz.any():
        out["sign_agreement"] = float(np.mean(np.sign(p[nz]) == np.sign(r[nz])))
    return out


# ---------------------------------------------------------------------------
# Bootstrap over anchors
# ---------------------------------------------------------------------------


def bootstrap(
    statistic: Callable[..., float],
    *arrays,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile bootstrap CI of statistic(*arrays), resampling the first axis.

    Every array is indexed by anchor along axis 0 and resampled with the same
    indices, so ratio statistics (pair counts summed over anchors) stay paired.
    Returns {"mean": point estimate, "lo", "hi", "n": number of anchors}.
    """
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    point = float(statistic(*arrays))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.array([statistic(*[a[k] for a in arrays]) for k in idx], dtype=np.float64)
    boots = boots[np.isfinite(boots)]
    if len(boots) == 0:
        return {"mean": point, "lo": float("nan"), "hi": float("nan"), "n": n}
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean": point, "lo": float(lo), "hi": float(hi), "n": n}


def bootstrap_mean(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """Mean over anchors with a bootstrap CI; NaN anchors are dropped first."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return bootstrap(np.mean, v, n_boot=n_boot, alpha=alpha, seed=seed)


def bootstrap_ratio(num, den, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """sum(num) / sum(den) over anchors with a bootstrap CI (pooled pair accuracy)."""

    def ratio(a, b):
        s = b.sum()
        return a.sum() / s if s > 0 else np.nan

    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    out = bootstrap(ratio, num, den, n_boot=n_boot, alpha=alpha, seed=seed)
    out["pairs"] = float(den.sum())
    return out
