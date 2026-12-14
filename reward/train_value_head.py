"""
Train an ensemble of latent value heads (reward/value_head.py).

Reads parquet tables in the ValueRow schema (reward/value_dataset.py), splits
the rows by anchor seed into train / val / test, and trains K heads, each on
a bootstrap resample of the train anchors, with

    L = w_value * MSE(value, value_target) + w_success * BCE(success_logit, success)
        + lambda_rank * L_rank + lambda_teach * MSE(teacher_progress, teacher)

where L_rank is a pairwise logistic loss over candidate pairs of the same
anchor whose rank_target (G_out) gap exceeds rank_margin. Real and dreamed
latents are mixed (p_dream = 0.5). Each member keeps its best epoch by
within-anchor Spearman on the val anchors. The ensemble is saved as one
checkpoint that ValueHeadReward.load() reads, together with the fingerprint of
the world model that produced the latents.

Usage:
    python -m reward.train_value_head data.tables=[runs/branching/pusht/candidates.parquet] \\
        world_model.checkpoint=checkpoints/pusht_cnn/best.pt
    python -m reward.train_value_head --config-name libero_head data.tables=[...]

See review/VALUE_HEAD.md.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from reward.text_embed import make_text_embedder
from reward.value_dataset import (
    AnchorBatchSampler,
    ValueDataset,
    bootstrap_anchors,
    load_tables,
    normalize_table,
    split_by_seed,
)
from reward.value_head import (
    LatentValueHead,
    ValueHeadConfig,
    ValueHeadReward,
    count_parameters,
    world_model_fingerprint,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Losses and metrics
# ---------------------------------------------------------------------------


def pairwise_rank_loss(
    pred: torch.Tensor, target: torch.Tensor, group: torch.Tensor, margin: float = 0.0
) -> torch.Tensor:
    """Logistic loss softplus(-(pred_i - pred_j)) over pairs of one group with
    target_i - target_j > margin. Zero (with grad) when there is no such pair."""
    valid = ~torch.isnan(target)
    gap = target[:, None] - target[None, :]
    mask = (group[:, None] == group[None, :]) & valid[:, None] & valid[None, :] & (gap > margin)
    if not mask.any():
        return pred.sum() * 0.0
    diff = pred[:, None] - pred[None, :]
    return F.softplus(-diff[mask]).mean()


def _masked_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    m = ~torch.isnan(target)
    return F.mse_loss(pred[m], target[m]) if m.any() else pred.sum() * 0.0


def _masked_bce(logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    m = ~torch.isnan(target)
    return F.binary_cross_entropy_with_logits(logit[m], target[m]) if m.any() else logit.sum() * 0.0


def value_head_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], loss_cfg) -> dict[str, torch.Tensor]:
    """The training loss and its terms."""
    terms = {
        "value": _masked_mse(out["value"], batch["value_y"]),
        "success": _masked_bce(out["success_logit"], batch["success"]),
        "rank": pairwise_rank_loss(out["value"], batch["rank_y"], batch["anchor"], float(loss_cfg.rank_margin)),
        "teach": _masked_mse(out["teacher_progress"], batch["teacher"]),
    }
    terms["total"] = (
        float(loss_cfg.w_value) * terms["value"]
        + float(loss_cfg.w_success) * terms["success"]
        + float(loss_cfg.lambda_rank) * terms["rank"]
        + float(loss_cfg.lambda_teach) * terms["teach"]
    )
    return terms


def within_anchor_spearman(pred, target, group) -> tuple[float, int]:
    """Mean Spearman correlation of pred with target inside each group.

    Groups with fewer than 2 valid rows or a constant target are skipped; a
    constant prediction counts as 0. Returns (mean, number of groups used).
    """
    from scipy.stats import spearmanr

    pred, target, group = (np.asarray(x) for x in (pred, target, group))
    rhos = []
    for g in np.unique(group):
        m = (group == g) & ~np.isnan(target)
        if m.sum() < 2 or np.ptp(target[m]) == 0:
            continue
        if np.ptp(pred[m]) == 0:
            rhos.append(0.0)
            continue
        rhos.append(float(spearmanr(pred[m], target[m]).statistic))
    return (float(np.mean(rhos)) if rhos else math.nan), len(rhos)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def predict(heads, ds: ValueDataset, device, batch_size: int = 256) -> dict[str, np.ndarray]:
    """{output: [K, n]} of every head on every row of ds (in ds.mode)."""
    roles = ds.roles.to(device)
    outs: dict[str, list] = {}
    for h in heads:
        h.eval()
    for start in range(0, len(ds), batch_size):
        b = ds.batch(range(start, min(start + batch_size, len(ds))))
        task = b["task"].to(device) if b["task"].shape[-1] else None
        res = [h(b["frames"].to(device), roles, task) for h in heads]
        for name in res[0]:
            outs.setdefault(name, []).append(torch.stack([r[name] for r in res]).cpu())
    return {k: torch.cat(v, dim=1).numpy() for k, v in outs.items()}


def evaluate(heads, ds: ValueDataset | None, device, k: float = 1.0, signal: str = "value") -> dict[str, float]:
    """Within-anchor Spearman (members, ensemble mean, pessimistic score) and value MSE."""
    if ds is None or len(ds) == 0:
        return {}
    pred = predict(heads, ds, device)[signal]
    target = ds.rank_y.numpy()
    group = ds.anchor.numpy()
    mean = pred.mean(0)
    std = pred.std(0, ddof=1) if pred.shape[0] > 1 else np.zeros_like(mean)
    res: dict[str, float] = {}
    res["spearman_mean"], res["n_anchors"] = within_anchor_spearman(mean, target, group)
    res["spearman_score"], _ = within_anchor_spearman(mean - k * std, target, group)
    res["spearman_members"] = float(np.nanmean([within_anchor_spearman(p, target, group)[0] for p in pred]))
    y = ds.value_y.numpy()
    m = ~np.isnan(y)
    res["value_mse"] = float(np.mean((mean[m] - y[m]) ** 2)) if m.any() else math.nan
    res["ensemble_std"] = float(std.mean())
    return res


def _selection_metric(heads, val_sets: dict[str, ValueDataset], device) -> float:
    vals = [evaluate(heads, ds, device).get("spearman_mean", math.nan) for ds in val_sets.values()]
    vals = [v for v in vals if not math.isnan(v)]
    return float(np.mean(vals)) if vals else math.nan


def train_member(
    head_cfg: ValueHeadConfig,
    train_ds: ValueDataset,
    val_sets: dict[str, ValueDataset],
    anchors: list[int],
    cfg,
    member_seed: int,
    device: torch.device,
    stats: tuple[torch.Tensor, torch.Tensor],
) -> tuple[LatentValueHead, list[dict[str, float]]]:
    """Train one ensemble member; returns the head at its best val epoch."""
    torch.manual_seed(member_seed)
    head = LatentValueHead(head_cfg)
    head.set_normalization(*stats)
    head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=float(cfg.optim.lr), weight_decay=float(cfg.optim.weight_decay))
    sampler = AnchorBatchSampler(
        train_ds.anchor_groups(), anchors, int(cfg.optim.batch_size), int(cfg.optim.max_per_anchor),
        seed=member_seed,
    )
    roles = train_ds.roles.to(device)
    history: list[dict[str, float]] = []
    best, best_state = -math.inf, copy.deepcopy(head.state_dict())
    for epoch in range(int(cfg.optim.epochs)):
        head.train()
        sums: dict[str, float] = {}
        n = 0
        for idx in sampler:
            b = {k: v.to(device) for k, v in train_ds.batch(idx).items()}
            task = b["task"] if b["task"].shape[-1] else None
            terms = value_head_loss(head(b["frames"], roles, task), b, cfg.loss)
            opt.zero_grad(set_to_none=True)
            terms["total"].backward()
            if cfg.optim.grad_clip:
                torch.nn.utils.clip_grad_norm_(head.parameters(), float(cfg.optim.grad_clip))
            opt.step()
            for name, v in terms.items():
                sums[name] = sums.get(name, 0.0) + float(v.detach())
            n += 1
        rec = {f"loss_{k}": v / max(n, 1) for k, v in sums.items()}
        rec["epoch"] = epoch
        if val_sets:
            rec["val_spearman"] = _selection_metric([head], val_sets, device)
            metric = rec["val_spearman"]
            if math.isnan(metric):
                metric = -rec["loss_total"]
        else:
            metric = -rec["loss_total"]
        if metric > best:
            best, best_state = metric, copy.deepcopy(head.state_dict())
            rec["best"] = True
        history.append(rec)
        log.info("[value_head] seed=%d epoch=%d %s", member_seed, epoch,
                 " ".join(f"{k}={v:.4f}" for k, v in rec.items() if isinstance(v, float)))
    head.load_state_dict(best_state)
    head.eval()
    return head, history


def _resolve_world_model(cfg, tables: list[str]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """(fingerprint, provenance record) of the world model that produced the latents."""
    wm = cfg.world_model
    if wm.get("checkpoint"):
        from models.checkpoint import load_predictor
        from models.provenance import provenance

        predictor = load_predictor(wm.checkpoint, device="cpu", use_ema=wm.get("use_ema"))
        record = provenance(model=predictor)
        return world_model_fingerprint(predictor), record
    candidates = [wm.get("provenance_json")] if wm.get("provenance_json") else [
        str(Path(t).parent / "provenance.json") for t in tables
    ]
    prints, record = [], None
    for c in candidates:
        if c and Path(c).exists():
            with open(c) as f:
                record = json.load(f)
            prints.append(world_model_fingerprint(record))
    hashes = {p.get("state_dict_sha256") for p in prints if p.get("state_dict_sha256")}
    if len(hashes) > 1:
        raise ValueError(f"value tables come from different world models: {sorted(hashes)}")
    if prints and hashes:
        return prints[0], record
    if wm.get("fingerprint"):
        return dict(wm.fingerprint), None
    if wm.get("allow_unverified"):
        log.warning("[value_head] no world-model provenance; the checkpoint will need allow_unverified=True")
        return {}, None
    raise ValueError(
        "set world_model.checkpoint or world_model.provenance_json (or put provenance.json next to "
        "the tables); world_model.allow_unverified=true skips this"
    )


def train(cfg, df=None) -> dict[str, Any]:
    """Train the ensemble described by `cfg` (an OmegaConf config).

    `df` overrides cfg.data.tables with an in-memory table (tests).
    Returns {"checkpoint", "metrics", "reward"}.
    """
    from omegaconf import OmegaConf

    device = _device(cfg.get("device", "auto"))
    tables = list(cfg.data.get("tables") or [])
    if df is None:
        df = load_tables(tables, cfg.data.get("latent_root"))
    else:
        df = normalize_table(df, cfg.data.get("latent_root"))

    fingerprint, wm_record = _resolve_world_model(cfg, tables)
    text_spec = OmegaConf.to_container(cfg.text, resolve=True) if cfg.get("text") else None
    if text_spec and text_spec.get("kind") == "task_id" and not text_spec.get("tasks"):
        # task-ID ablation: the task list is every instruction in the tables
        text_spec["tasks"] = sorted({str(t) for t in df["task"].dropna()})
    text_embedder = make_text_embedder(text_spec, device=device)

    d = cfg.data
    splits = split_by_seed(df["seed"].to_numpy(), tuple(d.split_fractions), int(d.split_seed))
    common = {
        "frame_indices": None if d.frame_indices is None else list(d.frame_indices),
        "include_last": bool(d.include_last),
        "value_target": d.value_target,
        "rank_target": d.rank_target,
        "text_embedder": text_embedder,
        "storage_dtype": getattr(torch, d.get("storage_dtype", "float32")),
    }
    train_ds = ValueDataset(df.iloc[splits["train"]], mode="train", p_dream=float(d.p_dream),
                            seed=int(cfg.seed), **common)
    eval_sets: dict[str, dict[str, ValueDataset]] = {}
    for split in ("val", "test"):
        if len(splits[split]):
            eval_sets[split] = {m: ValueDataset(df.iloc[splits[split]], mode=m, **common) for m in ("real", "dream")}
    log.info("[value_head] rows train=%d val=%d test=%d", *(len(splits[s]) for s in ("train", "val", "test")))

    n_tokens, channels = train_ds.frame_shape
    m = cfg.model
    head_cfg = ValueHeadConfig(
        latent_channels=channels, num_tokens=n_tokens, d_model=int(m.d_model), n_layers=int(m.n_layers),
        n_heads=int(m.n_heads), ff_mult=int(m.ff_mult), dropout=float(m.dropout),
        token_patch=int(m.token_patch), task_dim=text_embedder.dim if text_embedder is not None else None,
    )
    stats = train_ds.latent_stats()
    groups = train_ds.anchor_groups()
    train_anchors = sorted(groups)
    rng = np.random.default_rng(int(cfg.seed))

    ens = cfg.ensemble
    heads, histories = [], []
    for member in range(int(ens.size)):
        anchors = bootstrap_anchors(train_anchors, rng) if ens.bootstrap else train_anchors
        head, hist = train_member(head_cfg, train_ds, eval_sets.get("val", {}), anchors, cfg,
                                  member_seed=int(cfg.seed) * 1000 + member, device=device, stats=stats)
        heads.append(head)
        histories.append(hist)
    log.info("[value_head] %d heads x %d params", len(heads), count_parameters(heads[0]))

    metrics: dict[str, Any] = {"n_params_per_head": count_parameters(heads[0]), "history": histories}
    for split, sets in eval_sets.items():
        for mode, ds in sets.items():
            res = evaluate(heads, ds, device, k=float(ens.k), signal=ens.signal)
            metrics[f"{split}_{mode}"] = res
            log.info("[value_head] %s/%s %s", split, mode, res)

    from models.provenance import provenance

    reward = ValueHeadReward(
        heads, k=float(ens.k), signal=ens.signal, frame_indices=common["frame_indices"],
        text_embedder=text_embedder, world_model=fingerprint, include_last=common["include_last"],
        meta={
            "train_config": OmegaConf.to_container(cfg, resolve=True),
            "provenance": provenance(extra={"world_model": wm_record} if wm_record else None),
            "splits": {k: sorted({int(s) for s in df["seed"].to_numpy()[v]}) for k, v in splits.items()},
            "metrics": {k: v for k, v in metrics.items() if k != "history"},
        },
    )
    out_dir = Path(cfg.output_dir)
    ckpt = out_dir / "value_head.pt"
    reward.save(ckpt)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    log.info("[value_head] saved %s", ckpt)
    return {"checkpoint": str(ckpt), "metrics": metrics, "reward": reward}


def main() -> None:
    import hydra

    @hydra.main(version_base=None, config_path="../configs/reward", config_name="pusht_head")
    def _run(cfg) -> None:
        train(cfg)

    _run()


if __name__ == "__main__":
    main()
