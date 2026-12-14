"""
Train an ensemble of latent value heads (reward/value_head.py).

Reads parquet tables in the ValueRow schema (reward/value_dataset.py), splits
the rows by anchor seed into train / val / test, and trains an ensemble of K
members, each on a bootstrap resample of the train anchors: K full heads, or
(ensemble.shared_trunk=true) one trunk with K output MLPs whose losses weight
each anchor by its bootstrap count. The loss is

    L = w_value * MSE(value, value_target) + w_success * BCE(success_logit, success)
        + lambda_rank * L_rank + lambda_teach * MSE(teacher_progress, teacher)

where L_rank is a pairwise logistic loss over candidate pairs of the same
anchor whose rank_target (G_out) gap exceeds rank_margin. Real and dreamed
latents are mixed (p_dream = 0.5). Each trained model keeps its best epoch by
a val score of the configured signal (see selection_score). The ensemble is
saved as one
checkpoint that ValueHeadReward.load() reads, together with the fingerprint of
the world model that produced the latents.

Usage:
    python -m reward.train_value_head 'data.tables=[runs/branching/pusht/candidates.parquet]' \\
        world_model.checkpoint=checkpoints/pusht_cnn/best.pt
    python -m reward.train_value_head --config-name libero_head 'data.tables=[...]'
    # size sweep: model.d_model=64 model.n_layers=1 model.token_patch=2 ensemble.shared_trunk=true

See review/VALUE_HEAD.md.
"""

from __future__ import annotations

import copy
import dataclasses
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
    split_from_labels,
    table_split,
)
from reward.value_head import (
    LatentValueHead,
    ProvenanceMismatch,
    ValueHeadConfig,
    ValueHeadReward,
    check_world_model,
    count_parameters,
    member_outputs,
    world_model_fingerprint,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Losses and metrics
# ---------------------------------------------------------------------------


def _weighted_mean(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
    if w is None:
        return x.mean()
    return (x * w).sum() / w.sum()


def pairwise_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    group: torch.Tensor,
    margin: float = 0.0,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Logistic loss softplus(-(pred_i - pred_j)) over pairs of one group with
    target_i - target_j > margin. Zero (with grad) when there is no such pair.

    weight [B] (optional): per-row weight; a pair counts with the weight of its
    first row (both rows share an anchor, hence a bootstrap count).
    """
    valid = ~torch.isnan(target)
    if weight is not None:
        valid = valid & (weight > 0)
    gap = target[:, None] - target[None, :]
    mask = (group[:, None] == group[None, :]) & valid[:, None] & valid[None, :] & (gap > margin)
    if not mask.any():
        return pred.sum() * 0.0
    diff = pred[:, None] - pred[None, :]
    w = None if weight is None else weight[:, None].expand_as(diff)[mask]
    return _weighted_mean(F.softplus(-diff[mask]), w)


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    m = ~torch.isnan(target)
    if weight is not None:
        m = m & (weight > 0)
    if not m.any():
        return pred.sum() * 0.0
    return _weighted_mean((pred[m] - target[m]) ** 2, None if weight is None else weight[m])


def _masked_bce(logit: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    m = ~torch.isnan(target)
    if weight is not None:
        m = m & (weight > 0)
    if not m.any():
        return logit.sum() * 0.0
    loss = F.binary_cross_entropy_with_logits(logit[m], target[m], reduction="none")
    return _weighted_mean(loss, None if weight is None else weight[m])


def value_head_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    loss_cfg,
    weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """The training loss and its terms for one member (outputs [B]).

    weight [B] (optional) weights the rows, e.g. by bootstrap count.
    """
    terms = {
        "value": _masked_mse(out["value"], batch["value_y"], weight),
        "success": _masked_bce(out["success_logit"], batch["success"], weight),
        "rank": pairwise_rank_loss(out["value"], batch["rank_y"], batch["anchor"], float(loss_cfg.rank_margin),
                                   weight),
        "teach": _masked_mse(out["teacher_progress"], batch["teacher"], weight),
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
    """{output: [K, n]} of every ensemble member on every row of ds (in ds.mode)."""
    roles = ds.roles.to(device)
    outs: dict[str, list] = {}
    for h in heads:
        h.eval()
    for start in range(0, len(ds), batch_size):
        b = ds.batch(range(start, min(start + batch_size, len(ds))))
        task = b["task"].to(device) if b["task"].shape[-1] else None
        res = [member_outputs(h, b["frames"].to(device), roles, task) for h in heads]
        for name in res[0]:
            outs.setdefault(name, []).append(torch.cat([r[name] for r in res]).cpu())
    return {k: torch.cat(v, dim=1).numpy() for k, v in outs.items()}


# Held-out targets that select epochs for each signal: (ranking target, regression target)
SELECTION_TARGETS = {"value": ("rank_y", "value_y"), "teacher_progress": ("teacher", "teacher")}


def _selection_from_pred(pred: np.ndarray, ds: ValueDataset, signal: str) -> float:
    rank_attr, reg_attr = SELECTION_TARGETS[signal]
    rho, _ = within_anchor_spearman(pred, getattr(ds, rank_attr).numpy(), ds.anchor.numpy())
    if not math.isnan(rho):
        return rho
    y = getattr(ds, reg_attr).numpy()
    m = ~np.isnan(y)
    return -float(np.mean((pred[m] - y[m]) ** 2)) if m.any() else math.nan


def selection_score(heads, val_sets: dict[str, ValueDataset], device, signal: str = "value") -> float:
    """Val score of the ensemble mean of `signal`, averaged over the val sets.

    Within-anchor Spearman against the signal's own held-out labels: rank_target
    (G_out) for "value", teacher_progress labels for "teacher_progress" (the
    teacher-only ablation never sees simulator labels, not even for selection).
    Without anchors that have varying labels, minus the MSE against the
    regression target (value_target or teacher_progress).
    """
    vals = []
    for ds in val_sets.values():
        if ds is None or len(ds) == 0:
            continue
        v = _selection_from_pred(predict(heads, ds, device)[signal].mean(0), ds, signal)
        if not math.isnan(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else math.nan


def evaluate(heads, ds: ValueDataset | None, device, k: float = 1.0, signal: str = "value") -> dict[str, float]:
    """Within-anchor Spearman with rank_target (members, ensemble mean,
    pessimistic score), value MSE, ensemble std and the selection score."""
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
    res["n_members"] = int(pred.shape[0])
    res["selection"] = _selection_from_pred(mean, ds, signal)
    return res


def train_model(
    head_cfg: ValueHeadConfig,
    train_ds: ValueDataset,
    val_sets: dict[str, ValueDataset],
    anchors: list[int],
    cfg,
    seed: int,
    device: torch.device,
    stats: tuple[torch.Tensor, torch.Tensor],
    member_weights: torch.Tensor | None = None,
) -> tuple[LatentValueHead, list[dict[str, float]]]:
    """Train one LatentValueHead; returns it at its best val epoch.

    anchors: train anchor codes, one entry per draw (duplicates = bootstrap).
    member_weights [M, n_anchor_codes] (shared trunk, M = head_cfg.n_members):
        member m weights each row by its anchor's bootstrap count, and the
        loss is the mean over members.
    """
    torch.manual_seed(seed)
    head = LatentValueHead(head_cfg)
    head.set_normalization(*stats)
    head.to(device)
    if member_weights is not None:
        member_weights = member_weights.to(device=device, dtype=torch.float32)
        if member_weights.shape[0] != head_cfg.n_members:
            raise ValueError(f"member_weights has {member_weights.shape[0]} rows for {head_cfg.n_members} members")
    signal = cfg.ensemble.get("signal", "value")
    opt = torch.optim.AdamW(head.parameters(), lr=float(cfg.optim.lr), weight_decay=float(cfg.optim.weight_decay))
    sampler = AnchorBatchSampler(
        train_ds.anchor_groups(), anchors, int(cfg.optim.batch_size), int(cfg.optim.max_per_anchor), seed=seed,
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
            out = member_outputs(head, b["frames"], roles, task)  # {name: [M, B]}
            weights = None if member_weights is None else member_weights[:, b["anchor"]]
            per_member = [
                value_head_loss({k: v[i] for k, v in out.items()}, b, cfg.loss,
                                None if weights is None else weights[i])
                for i in range(out["value"].shape[0])
            ]
            terms = {k: torch.stack([t[k] for t in per_member]).mean() for k in per_member[0]}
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
        metric = math.nan
        if val_sets:
            rec["val_selection"] = metric = selection_score([head], val_sets, device, signal)
        if math.isnan(metric):
            metric = -rec["loss_total"]
        if metric > best:
            best, best_state = metric, copy.deepcopy(head.state_dict())
            rec["best"] = True
        history.append(rec)
        log.info("[value_head] seed=%d epoch=%d %s", seed, epoch,
                 " ".join(f"{k}={v:.4f}" for k, v in rec.items() if isinstance(v, float)))
    head.load_state_dict(best_state)
    head.eval()
    return head, history


def _load_json(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def _resolve_world_model(cfg, tables: list[str]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """(fingerprint, provenance record) of the world model the head is trained for.

    Sources:
        world_model.checkpoint: the Predictor the head will run with (loaded
            and hashed here)
        world_model.provenance_json / world_model.fingerprint: one explicit
            record that covers every table
        <table dir>/provenance.json: one sidecar per table (or the "provenance"
            entry of a branching-harness meta.json)

    Every record present must name the same world model (state-dict hash and
    EMA/raw weights), and the checkpoint, when given, must match each of them;
    otherwise ProvenanceMismatch. A table without a sidecar is accepted only
    with an explicit shared record or world_model.allow_unverified=true.
    """
    wm = cfg.world_model
    allow_unverified = bool(wm.get("allow_unverified"))
    shared: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = []
    if wm.get("provenance_json"):
        rec = _load_json(wm.provenance_json)
        shared.append((f"world_model.provenance_json ({wm.provenance_json})", world_model_fingerprint(rec), rec))
    if wm.get("fingerprint"):
        shared.append(("world_model.fingerprint", {k: wm.fingerprint.get(k) for k in wm.fingerprint}, None))

    per_table, missing = [], []
    for t in tables:
        side = Path(t).parent / "provenance.json"
        meta = Path(t).parent / "meta.json"
        if side.exists():
            rec = _load_json(side)
            per_table.append((f"table {t} ({side})", world_model_fingerprint(rec), rec))
        elif meta.exists() and isinstance(_load_json(meta).get("provenance"), dict):
            # branching-harness tables record their provenance in meta.json
            rec = _load_json(meta)["provenance"]
            per_table.append((f"table {t} ({meta})", world_model_fingerprint(rec), rec))
        else:
            missing.append(str(t))
    if missing and not shared:
        if not allow_unverified:
            raise ValueError(
                f"no provenance.json next to {missing}; add the sidecars, set world_model.provenance_json "
                "for all tables, or world_model.allow_unverified=true"
            )
        log.warning("[value_head] tables without world-model provenance: %s", missing)

    ckpt = None
    if wm.get("checkpoint"):
        from models.checkpoint import load_predictor
        from models.provenance import provenance

        predictor = load_predictor(wm.checkpoint, device="cpu", use_ema=wm.get("use_ema"))
        ckpt = (f"world_model.checkpoint ({wm.checkpoint})", world_model_fingerprint(predictor),
                provenance(model=predictor))

    records = shared + per_table
    ref = ckpt or (records[0] if records else None)
    if ref is None:
        if allow_unverified:
            log.warning("[value_head] no world-model provenance; the checkpoint will need allow_unverified=True")
            return {}, None
        raise ValueError(
            "set world_model.checkpoint or world_model.provenance_json (or put provenance.json next to "
            "the tables); world_model.allow_unverified=true skips this"
        )
    for label, fp, _ in records:
        if label == ref[0]:
            continue
        try:
            check_world_model(fp, ref[1])
        except ProvenanceMismatch as e:
            raise ProvenanceMismatch(f"{label} does not match {ref[0]}: {e}") from None
    return ref[1], ref[2]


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
    split_source = d.get("split_source", "auto")
    labels = table_split(df) if split_source in ("auto", "table") else None
    if split_source == "table" and labels is None:
        raise SystemExit("data.split_source=table but the tables have no complete split column")
    if labels is not None:
        # harness tables carry their own seed split: reuse it, so the harness's
        # test anchors never reach training
        splits = split_from_labels(labels)
        log.info("[value_head] splits from the tables' split column")
    else:
        splits = split_by_seed(df["seed"].to_numpy(), tuple(d.split_fractions), int(d.split_seed))
    frame_indices = resolve_frame_indices(d.frame_indices, tables)
    log.info("[value_head] scored dream frames %s (+ last: %s)", frame_indices, bool(d.include_last))
    common = {
        "frame_indices": frame_indices,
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
    log.info("[value_head] d_model=%d n_layers=%d token_patch=%d: %d params per head", head_cfg.d_model,
             head_cfg.n_layers, head_cfg.token_patch, count_parameters(LatentValueHead(head_cfg)))
    stats = train_ds.latent_stats()
    groups = train_ds.anchor_groups()
    train_anchors = sorted(groups)
    rng = np.random.default_rng(int(cfg.seed))

    ens = cfg.ensemble
    k_members = int(ens.size)
    val_sets = eval_sets.get("val", {})
    heads, histories = [], []
    if ens.get("shared_trunk"):
        # one trunk, K output MLPs; member m's loss weights anchors by its bootstrap count
        counts = np.ones((k_members, len(train_ds.anchor_names)))
        if ens.bootstrap:
            counts = np.stack([np.bincount(bootstrap_anchors(train_anchors, rng), minlength=counts.shape[1])
                               for _ in range(k_members)])
        head, hist = train_model(dataclasses.replace(head_cfg, n_members=k_members), train_ds, val_sets,
                                 train_anchors, cfg, seed=int(cfg.seed) * 1000, device=device, stats=stats,
                                 member_weights=torch.as_tensor(counts, dtype=torch.float32))
        heads.append(head)
        histories.append(hist)
    else:
        for member in range(k_members):
            anchors = bootstrap_anchors(train_anchors, rng) if ens.bootstrap else train_anchors
            head, hist = train_model(head_cfg, train_ds, val_sets, anchors, cfg,
                                     seed=int(cfg.seed) * 1000 + member, device=device, stats=stats)
            heads.append(head)
            histories.append(hist)
    n_params = sum(count_parameters(h) for h in heads)
    log.info("[value_head] %d members, %d params in total", k_members, n_params)

    metrics: dict[str, Any] = {"n_params": n_params, "n_members": k_members,
                               "shared_trunk": bool(ens.get("shared_trunk")), "history": histories}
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


def resolve_frame_indices(spec, tables) -> list[int] | None:
    """data.frame_indices: "auto" reads the harness meta.json next to the tables
    (the closed loop's reward_frame_indices for that world model); an explicit
    list must agree with it when it is known."""
    from reward.value_dataset import harness_frame_indices

    recorded = harness_frame_indices(tables) if tables else None
    if spec == "auto":
        if recorded is None:
            raise SystemExit("data.frame_indices=auto needs meta.json next to the tables (a harness run); "
                             "set data.frame_indices explicitly")
        return recorded
    explicit = None if spec is None else [int(i) for i in spec]
    if recorded is not None and explicit != recorded:
        raise SystemExit(f"data.frame_indices={explicit} but the harness scored {recorded} "
                         "(its meta.json); use data.frame_indices=auto")
    return explicit


def main() -> None:
    import hydra

    @hydra.main(version_base=None, config_path="../configs/reward", config_name="pusht_head")
    def _run(cfg) -> None:
        train(cfg)

    _run()


if __name__ == "__main__":
    main()
