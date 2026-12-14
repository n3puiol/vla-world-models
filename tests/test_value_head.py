"""Latent value head (reward/value_head.py), its data pipeline and training
(reward/value_dataset.py, reward/train_value_head.py) and the frozen text
embedders (reward/text_embed.py). CPU only, synthetic data, no downloads."""

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from reward.base import RewardContext, RewardModel, score_with_uncertainty
from reward.text_embed import SentenceEmbedder, TaskIdEmbedder, make_text_embedder
from reward.train_value_head import (
    _resolve_world_model,
    _selection_from_pred,
    pairwise_rank_loss,
    train,
    value_head_loss,
    within_anchor_spearman,
)
from reward.value_dataset import (
    AnchorBatchSampler,
    ValueDataset,
    ValueRow,
    bootstrap_anchors,
    group_rows,
    load_latent,
    load_tables,
    normalize_table,
    rows_to_frame,
    split_by_seed,
    split_counts,
    write_table,
)
from reward.value_head import (
    ROLE_CURRENT,
    ROLE_LAST,
    ROLE_WINDOW,
    LatentValueHead,
    ProvenanceMismatch,
    ValueHeadConfig,
    ValueHeadReward,
    count_parameters,
    gather_inputs,
    member_outputs,
    scored_frame_indices,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs" / "reward"
WM = {"state_dict_sha256": "a" * 64, "weights": "ema", "path": "wm.pt", "step": 10}


def _heads(n_tokens, channels, k=3, seed=0, **kw):
    kw = {"d_model": 32, "n_layers": 1, "n_heads": 2, **kw}
    cfg = ValueHeadConfig(latent_channels=channels, num_tokens=n_tokens, **kw)
    heads = []
    for i in range(k):
        torch.manual_seed(seed + i)
        heads.append(LatentValueHead(cfg))
    return heads


def _fake_encode(texts):
    """Deterministic 8-d 'sentence embedding' (no model)."""
    out = []
    for t in texts:
        g = torch.Generator().manual_seed(sum(map(ord, t)) % 10_000)
        out.append(torch.randn(8, generator=g))
    return torch.stack(out)


# ---------------------------------------------------------------- frame selection


def test_scored_frame_indices_and_roles():
    assert scored_frame_indices(5, [3]) == [3, 4]
    assert scored_frame_indices(5, None) == [4]
    assert scored_frame_indices(5, [-2, 1]) == [1, 3, 4]
    assert scored_frame_indices(5, [1], include_last=False) == [1]
    assert scored_frame_indices(1, [0]) == [0]
    with pytest.raises(IndexError):
        scored_frame_indices(5, [5])
    dream = torch.randn(2, 5, 4, 3)
    cur = torch.randn(4, 3)
    frames, roles = gather_inputs(dream, cur, [1, 3])
    assert frames.shape == (2, 4, 4, 3)
    assert roles.tolist() == [ROLE_CURRENT, ROLE_WINDOW, ROLE_WINDOW, ROLE_LAST]
    assert torch.equal(frames[:, 0], cur.expand(2, -1, -1))
    assert torch.equal(frames[:, 1:], dream[:, [1, 3, 4]])
    # no current latent: dream frame 0 stands in
    frames, _ = gather_inputs(dream, None, [3])
    assert torch.equal(frames[:, 0], dream[:, 0])


# ---------------------------------------------------------------- head and reward


@pytest.mark.parametrize(
    "n_tokens,channels,patch",
    # CNN 14x14x8 (7x7 tokens with the merge); SD-VAE 28x28x4 (with/without the merge)
    [(196, 8, 1), (196, 8, 2), (784, 4, 1), (784, 4, 2)],
)
def test_shapes_both_grids(n_tokens, channels, patch):
    heads = _heads(n_tokens, channels, k=2, token_patch=patch)
    reward = ValueHeadReward(heads, frame_indices=[2])
    dream = torch.randn(2, 5, n_tokens, channels)
    ctx = RewardContext(current_latent=torch.randn(n_tokens, channels))
    out = reward.ensemble_outputs(dream, ctx)
    assert set(out) == {"value", "success_logit", "teacher_progress"}
    assert all(v.shape == (2, 2) for v in out.values())
    assert reward.score(dream, ctx).shape == (2,)
    # the loop's current-state query: a one-frame dream scored at frame 0
    assert reward.score(dream[:, :1], ctx.with_frames([0])).shape == (2,)
    with pytest.raises(ValueError):
        reward.score(torch.randn(2, 5, n_tokens, channels + 1), ctx)


def test_default_size_in_budget():
    cnn = LatentValueHead(ValueHeadConfig(latent_channels=8, num_tokens=196))
    sd = LatentValueHead(ValueHeadConfig(latent_channels=4, num_tokens=784, token_patch=2, task_dim=384))
    for head in (cnn, sd):
        assert 3e5 < count_parameters(head) < 3e6


def test_gradients_flow_to_dream_latents():
    heads = _heads(16, 4, k=3)
    reward = ValueHeadReward(heads, k=1.0)
    dream = torch.randn(3, 5, 16, 4, requires_grad=True)
    ctx = RewardContext(current_latent=torch.randn(16, 4), frame_indices=[2])
    reward.score(dream, ctx).sum().backward()
    g = dream.grad
    assert g is not None and torch.isfinite(g).all()
    assert g[:, [2, 4]].abs().sum() > 0  # scored frames
    assert g[:, [0, 1, 3]].abs().sum() == 0  # frames the head does not read
    # the heads themselves stay frozen
    assert all(p.grad is None for p in reward.heads.parameters())


def test_ensemble_std_positive_and_pessimistic_score():
    reward = ValueHeadReward(_heads(16, 4, k=4), k=1.0)
    assert isinstance(reward, RewardModel)
    assert reward.differentiable and not reward.needs_pixels
    dream = torch.randn(5, 3, 16, 4)
    ctx = RewardContext()
    mean, std = score_with_uncertainty(reward, dream, ctx)
    assert std is not None and (std > 0).all()
    assert torch.allclose(reward.score(dream, ctx), mean - std)
    reward.k = 0.0
    assert torch.allclose(reward.score(dream, ctx), mean)
    one = ValueHeadReward(_heads(16, 4, k=1))
    assert torch.equal(one.score_with_uncertainty(dream, ctx)[1], torch.zeros(5))


def test_signal_option():
    heads = _heads(16, 4, k=2)
    dream = torch.randn(2, 3, 16, 4)
    out = ValueHeadReward(heads).ensemble_outputs(dream, RewardContext())
    teacher = ValueHeadReward(heads, k=0.0, signal="teacher_progress")
    assert torch.allclose(teacher.score(dream, RewardContext()), out["teacher_progress"].mean(0))
    with pytest.raises(ValueError):
        ValueHeadReward(heads, signal="success")


def test_task_conditioned_head_uses_text_embedding():
    emb = SentenceEmbedder(encode_fn=_fake_encode, dim=8)
    heads = _heads(16, 4, k=2, task_dim=8)
    for h in heads:  # FiLM is zero-initialized; give it a nonzero effect
        torch.nn.init.normal_(h.film.weight, std=0.5)
    reward = ValueHeadReward(heads, text_embedder=emb)
    dream = torch.randn(2, 3, 16, 4)
    a = reward.score(dream, RewardContext(task="put the bowl on the plate"))
    b = reward.score(dream, RewardContext(task="open the drawer"))
    assert not torch.allclose(a, b)
    # an explicit embedding takes precedence over the instruction
    c = reward.score(dream, RewardContext(task="open the drawer",
                                          task_embedding=emb.embed("put the bowl on the plate")))
    assert torch.allclose(a, c)
    with pytest.raises(ValueError):
        ValueHeadReward(heads).score(dream, RewardContext(task="open the drawer"))


# ---------------------------------------------------------------- provenance


def test_provenance_check_on_load(tmp_path):
    reward = ValueHeadReward(_heads(16, 4, k=2), world_model=WM, frame_indices=[1])
    path = tmp_path / "head.pt"
    reward.save(path)

    loaded = ValueHeadReward.load(path, world_model=dict(WM))
    dream = torch.randn(2, 3, 16, 4)
    assert torch.allclose(loaded.score(dream, RewardContext()), reward.score(dream, RewardContext()))
    assert loaded.frame_indices == [1]

    # a Predictor carries checkpoint_info; a models.provenance record has "checkpoint"
    predictor = types.SimpleNamespace(checkpoint_info=dict(WM, norm_stats=None))
    ValueHeadReward.load(path, predictor=predictor)
    ValueHeadReward.load(path, world_model={"checkpoint": dict(WM), "git": {}})

    with pytest.raises(ProvenanceMismatch):
        ValueHeadReward.load(path, world_model=dict(WM, state_dict_sha256="b" * 64))
    with pytest.raises(ProvenanceMismatch):
        ValueHeadReward.load(path, world_model=dict(WM, weights="raw"))
    with pytest.raises(ProvenanceMismatch):
        ValueHeadReward.load(path)  # nothing to check against
    ValueHeadReward.load(path, allow_unverified=True)


# ---------------------------------------------------------------- losses and metrics


def test_pairwise_rank_loss_masks():
    pred = torch.tensor([0.0, 1.0, 0.0, 5.0], requires_grad=True)
    target = torch.tensor([1.0, 0.0, 0.02, float("nan")])
    group = torch.tensor([0, 0, 1, 0])
    # only the pair (0, 1) of group 0 counts: target gap 1 > margin, row 3 has no label
    loss = pairwise_rank_loss(pred, target, group, margin=0.05)
    assert torch.isclose(loss, torch.nn.functional.softplus(torch.tensor(1.0)))
    zero = pairwise_rank_loss(pred, target, torch.arange(4), margin=0.05)
    assert zero.item() == 0.0 and zero.requires_grad


def test_rank_loss_orders_a_pair():
    torch.manual_seed(0)
    head = _heads(16, 4, k=1)[0]
    x = torch.randn(2, 2, 16, 4)
    roles = torch.tensor([ROLE_CURRENT, ROLE_LAST])
    with torch.no_grad():
        v0 = head(x, roles)["value"]
    # label the currently lower-valued candidate as the better one
    better = int(v0.argmin())
    target = torch.zeros(2)
    target[better] = 1.0
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for _ in range(30):
        loss = pairwise_rank_loss(head(x, roles)["value"], target, torch.zeros(2, dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        v = head(x, roles)["value"]
    assert v[better] > v[1 - better]


def test_within_anchor_spearman():
    group = np.array([0, 0, 0, 1, 1, 1, 2])
    target = np.array([1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 5.0])
    rho, n = within_anchor_spearman(target, target, group)
    assert rho == pytest.approx(1.0) and n == 2  # group 2 has one row
    rho, _ = within_anchor_spearman(-target, target, group)
    assert rho == pytest.approx(-1.0)


# ---------------------------------------------------------------- data


def _synthetic_rows(n_seeds=24, per_anchor=6, h=3, n_tokens=16, channels=4, seed=0, task=None):
    """Candidates whose G_out is written into the last frame along a fixed pattern."""
    rng = np.random.default_rng(seed)
    pattern = rng.standard_normal((n_tokens, channels)).astype(np.float32)
    rows = []
    for s in range(n_seeds):
        cur = rng.standard_normal((n_tokens, channels)).astype(np.float32)
        for c in range(per_anchor):
            q = float(rng.uniform())
            real = 0.5 * rng.standard_normal((h, n_tokens, channels)).astype(np.float32)
            real[-1] += 2.0 * q * pattern
            dream = real[None] + 0.1 * rng.standard_normal((2, h, n_tokens, channels)).astype(np.float32)
            rows.append(ValueRow(
                anchor_id=f"a{s}", seed=1000 + s, candidate_id=c, current_latent=cur,
                real_latents=real, dream_latents=dream,
                G_short=q + 0.05 * float(rng.standard_normal()), G_out=q, success=float(q > 0.5),
                teacher_progress=q, task=task,
            ))
    return rows


def test_split_by_seed_disjoint_and_deterministic():
    seeds = np.repeat(np.arange(40), 3)
    a = split_by_seed(seeds, (0.7, 0.15, 0.15), split_seed=1)
    b = split_by_seed(seeds, (0.7, 0.15, 0.15), split_seed=1)
    c = split_by_seed(seeds, (0.7, 0.15, 0.15), split_seed=2)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["val"], c["val"])
    sets = {k: set(seeds[v]) for k, v in a.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    assert sum(len(v) for v in a.values()) == len(seeds)
    assert len(sets["train"]) == 28 and len(sets["val"]) == 6 and len(sets["test"]) == 6


def test_latent_refs_and_parquet_roundtrip(tmp_path):
    pytest.importorskip("pyarrow")
    stack = np.arange(2 * 3 * 16 * 4, dtype=np.float32).reshape(2, 3, 16, 4)
    np.save(tmp_path / "real.npy", stack)
    torch.save({"cur": torch.ones(2, 16, 4)}, tmp_path / "cur.pt")
    assert np.array_equal(load_latent(str(tmp_path / "real.npy") + "#1"), stack[1])
    assert load_latent(str(tmp_path / "cur.pt") + ":cur#0").shape == (16, 4)

    rows = [
        ValueRow(anchor_id="x", seed=1, candidate_id=i, current_latent=f"cur.pt:cur#{i}",
                 real_latents=f"real.npy#{i}", G_out=float(i), G_short=float(i))
        for i in range(2)
    ]
    write_table(rows, tmp_path / "table.parquet")
    df = load_tables([tmp_path / "table.parquet"])
    ds = ValueDataset(df, frame_indices=[1], mode="real")
    item = ds[1]
    assert item["frames"].shape == (3, 16, 4)  # current + frames 1 and 2
    assert torch.equal(item["frames"][1:], torch.from_numpy(stack[1][[1, 2]]))
    assert not item["is_dream"] and math.isnan(float(item["success"]))

    # inline arrays survive the parquet round trip as nested lists
    inline = _synthetic_rows(n_seeds=2, per_anchor=2)
    write_table(inline, tmp_path / "inline.parquet")
    ds = ValueDataset(load_tables([tmp_path / "inline.parquet"]), frame_indices=[1], mode="dream")
    ref = ValueDataset(rows_to_frame(inline).pipe(normalize_table), frame_indices=[1], mode="dream")
    assert torch.allclose(ds[3]["frames"], ref[3]["frames"])


def test_dataset_mixes_real_and_dream_and_batches_by_anchor():
    df = rows_to_frame(_synthetic_rows(n_seeds=4, per_anchor=5))
    ds = ValueDataset(normalize_table(df), frame_indices=None, mode="train", p_dream=0.5, seed=0)
    flags = [bool(ds[i]["is_dream"]) for i in range(len(ds)) for _ in range(5)]
    assert 0.3 < np.mean(flags) < 0.7
    assert ValueDataset(normalize_table(df), None, mode="dream")[0]["is_dream"]
    groups = ds.anchor_groups()
    sampler = AnchorBatchSampler(groups, sorted(groups), batch_size=8, max_per_anchor=3)
    seen = []
    for batch in sampler:
        anchors = ds.anchor[batch].tolist()
        assert all(anchors.count(a) <= 3 for a in set(anchors))
        seen += anchors
    assert sorted(set(seen)) == sorted(groups)
    boot = bootstrap_anchors(sorted(groups), np.random.default_rng(0))
    assert len(boot) == len(groups) and set(boot) <= set(groups)


# ---------------------------------------------------------------- text embedders


def test_sentence_embedder_caches_per_instruction():
    calls = []

    def encode(texts):
        calls.append(list(texts))
        return _fake_encode(texts)

    emb = SentenceEmbedder(encode_fn=encode, dim=8)
    a = emb.embed_batch(["pick", "place", "pick"])
    emb.embed("pick")
    assert a.shape == (3, 8) and torch.allclose(a[0], a[2])
    assert sorted(t for c in calls for t in c) == ["pick", "place"] and emb.cache_size == 2
    assert torch.allclose(a.norm(dim=-1), torch.ones(3))
    assert emb.spec()["kind"] == "sentence"


def test_sentence_embedder_loads_lazily(monkeypatch):
    pytest.importorskip("sentence_transformers")

    class FakeST:
        def __init__(self, name, device="cpu"):
            self.name = name

        def eval(self):
            return self

        def get_sentence_embedding_dimension(self):
            return 8

        def encode(self, texts, **kw):
            return _fake_encode(texts)

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    emb = make_text_embedder({"kind": "sentence", "model_name": "fake/model"})
    assert emb._model is None  # nothing loaded until used
    assert emb.embed("open the drawer").shape == (8,) and emb.dim == 8


def test_task_id_embedder():
    emb = TaskIdEmbedder(["a", "b"], aliases={"A!": "a"})
    assert emb.embed("b").tolist() == [0.0, 1.0]
    assert emb.embed("A!").tolist() == [1.0, 0.0]
    assert emb.embed("unseen").tolist() == [0.0, 0.0]
    with pytest.raises(KeyError):
        TaskIdEmbedder(["a"], unknown="error").embed("c")
    assert make_text_embedder(emb.spec()).tasks == ["a", "b"]
    assert make_text_embedder({"kind": "none"}) is None


# ---------------------------------------------------------------- end to end


def _train_cfg(tmp_path, **over):
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(CONFIG_DIR / "pusht_head.yaml")
    cfg = OmegaConf.merge(cfg, {
        "device": "cpu",
        "output_dir": str(tmp_path / "out"),
        "data": {"frame_indices": [1]},
        "model": {"d_model": 32, "n_layers": 1, "n_heads": 2, "dropout": 0.0},
        "ensemble": {"size": 2},
        "optim": {"epochs": 12, "batch_size": 24, "lr": 2e-3},
        "world_model": {"fingerprint": WM},
    }, over)
    return cfg


def test_end_to_end_training_improves_spearman(tmp_path):
    from reward.train_value_head import evaluate

    df = rows_to_frame(_synthetic_rows())
    cfg = _train_cfg(tmp_path)
    res = train(cfg, df=df)

    # untrained heads of the same architecture on the same val data, as reference
    ndf = normalize_table(df)
    splits = split_by_seed(ndf["seed"].to_numpy(), (0.7, 0.15, 0.15), 0)
    val = ValueDataset(ndf.iloc[splits["val"]], frame_indices=[1], mode="dream")
    before = evaluate(_heads(16, 4, k=2, seed=123), val, torch.device("cpu"))["spearman_mean"]
    after = res["metrics"]["val_dream"]["spearman_mean"]
    assert after > 0.6 and after > before + 0.2, (before, after)
    assert res["metrics"]["val_dream"]["ensemble_std"] > 0

    # the checkpoint reloads against the same world model and scores like the trained ensemble
    reward = ValueHeadReward.load(res["checkpoint"], world_model=dict(WM))
    assert isinstance(reward, RewardModel) and len(reward.heads) == 2
    item = val.batch(range(4))
    dream = item["frames"][:, 1:]  # [B, 2, N, C]: frame 1 and the last frame
    ctx = RewardContext(current_latent=None, frame_indices=[0])
    assert reward.score(dream, ctx).shape == (4,)
    assert (Path(cfg.output_dir) / "metrics.json").exists()


def test_training_with_task_and_teacher(tmp_path, monkeypatch):
    import reward.train_value_head as tvh

    rows = _synthetic_rows(n_seeds=8, per_anchor=4, task="put the bowl on the plate")
    rows += _synthetic_rows(n_seeds=8, per_anchor=4, seed=1, task="open the drawer")
    for i, r in enumerate(rows[len(rows) // 2:]):
        r.seed += 100
        r.anchor_id = f"b{i // 4}"
    real_make = tvh.make_text_embedder
    monkeypatch.setattr(tvh, "make_text_embedder",
                        lambda spec, device="cpu": real_make(spec, device, encode_fn=_fake_encode, dim=8)
                        if spec and spec.get("kind") == "sentence" else real_make(spec, device))
    cfg = _train_cfg(tmp_path, text={"kind": "sentence", "model_name": "fake"},
                     loss={"lambda_teach": 0.5}, optim={"epochs": 2})
    res = train(cfg, df=rows_to_frame(rows))
    reward = res["reward"]
    assert reward.config.task_dim == 8
    dream = torch.randn(2, 3, 16, 4)
    assert reward.score(dream, RewardContext(task="open the drawer")).shape == (2,)

    cfg = _train_cfg(tmp_path, text={"kind": "task_id"}, optim={"epochs": 1}, ensemble={"size": 1})
    res = train(cfg, df=rows_to_frame(rows))
    assert res["reward"].text_embedder.tasks == ["open the drawer", "put the bowl on the plate"]


def test_libero_config_composes():
    pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="libero_head")
    assert cfg.text.kind == "sentence" and cfg.model.token_patch == 2
    assert cfg.loss.lambda_teach > 0 and cfg.ensemble.size == 5 and cfg.data.value_target == "G_out"


# ---------------------------------------------------------------- closed loop


def test_drives_gradient_refinement_in_the_loop(tiny_predictor):
    """The head plugs into Dreamer/refine as a differentiable reward."""
    from scripts.refinement import Dreamer, RefineConfig, refine
    from tests.test_reward_interface import LAYOUT, _chunk, _hist, _mapper

    probe = tiny_predictor.encode_history(torch.zeros(1, 1, 224, 224, 3))
    n_tokens, channels = probe.shape[2], probe.shape[3]
    reward = ValueHeadReward(_heads(n_tokens, channels, k=2), predictor=tiny_predictor)
    dreamer = Dreamer(tiny_predictor, reward, denoise_steps=2, autocast_dtype=None,
                      reward_frame_indices=[2])
    frame = torch.rand(224, 224, 3) * 2 - 1
    cur = dreamer.current_latent(frame)
    assert cur.shape == (n_tokens, channels)
    cfg = RefineConfig(trigger="absolute", theta=1e9, K=2)  # always triggers
    for condition in ("refine", "best_of_n"):
        refined, stats = refine(condition, _chunk(), dreamer, _mapper(), _hist(tiny_predictor),
                                torch.tensor([256.0, 256.0]), LAYOUT, cfg, current_latent=cur)
        assert stats.triggered and refined.shape == _chunk().shape and torch.isfinite(refined).all()
        if condition == "refine":
            assert stats.n_iters > 0


# ---------------------------------------------------------------- review fixes


def _wm_cfg(**wm):
    from omegaconf import OmegaConf

    base = {"checkpoint": None, "provenance_json": None, "use_ema": None, "allow_unverified": False}
    return OmegaConf.create({"world_model": {**base, **wm}})


def _table_with_sidecar(root, name, fingerprint):
    import json

    d = root / name
    d.mkdir()
    if fingerprint is not None:
        (d / "provenance.json").write_text(json.dumps({"git": {}, "checkpoint": fingerprint}))
    return str(d / "candidates.parquet")


def test_world_model_resolution_checks_every_table(tmp_path, monkeypatch):
    import models.checkpoint

    wm_b = dict(WM, state_dict_sha256="b" * 64, path="b.pt")
    a1 = _table_with_sidecar(tmp_path, "a1", WM)
    a2 = _table_with_sidecar(tmp_path, "a2", WM)
    b = _table_with_sidecar(tmp_path, "b", wm_b)
    bare = _table_with_sidecar(tmp_path, "bare", None)

    fp, rec = _resolve_world_model(_wm_cfg(), [a1, a2])
    assert fp["state_dict_sha256"] == WM["state_dict_sha256"] and rec["checkpoint"] == WM
    with pytest.raises(ProvenanceMismatch):
        _resolve_world_model(_wm_cfg(), [a1, b])
    with pytest.raises(ProvenanceMismatch):  # same hash, EMA vs raw
        _resolve_world_model(_wm_cfg(), [a1, _table_with_sidecar(tmp_path, "raw", dict(WM, weights="raw"))])

    # item 2: a table without a sidecar is not attributed to the other table's model
    with pytest.raises(ValueError, match="no provenance.json"):
        _resolve_world_model(_wm_cfg(), [a1, bare])
    assert _resolve_world_model(_wm_cfg(allow_unverified=True), [a1, bare])[0]["state_dict_sha256"] == "a" * 64
    shared = tmp_path / "shared.json"
    shared.write_text('{"checkpoint": {"state_dict_sha256": "%s", "weights": "ema"}}' % ("a" * 64))
    assert _resolve_world_model(_wm_cfg(provenance_json=str(shared)), [a1, bare])[0]["weights"] == "ema"
    with pytest.raises(ProvenanceMismatch):  # the shared record must agree with the sidecars
        _resolve_world_model(_wm_cfg(provenance_json=str(shared)), [b, bare])

    # item 1: the selected checkpoint is compared with every table
    infos = {"a.pt": dict(WM), "b.pt": wm_b}
    monkeypatch.setattr(models.checkpoint, "load_predictor",
                        lambda path, device="cpu", use_ema=None: types.SimpleNamespace(checkpoint_info=infos[path]))
    fp, _ = _resolve_world_model(_wm_cfg(checkpoint="a.pt"), [a1, a2])
    assert fp["state_dict_sha256"] == "a" * 64
    with pytest.raises(ProvenanceMismatch, match="world_model.checkpoint"):
        _resolve_world_model(_wm_cfg(checkpoint="b.pt"), [a1, a2])
    with pytest.raises(ValueError, match="no provenance.json"):
        _resolve_world_model(_wm_cfg(checkpoint="a.pt"), [bare])
    assert _resolve_world_model(_wm_cfg(checkpoint="b.pt", allow_unverified=True), [bare])[0] == \
        {k: wm_b[k] for k in ("state_dict_sha256", "weights", "path", "step")}
    with pytest.raises(ValueError):
        _resolve_world_model(_wm_cfg(), [])
    assert _resolve_world_model(_wm_cfg(allow_unverified=True), []) == ({}, None)


def test_selection_uses_the_configured_signal():
    rows = _synthetic_rows(n_seeds=3, per_anchor=4)
    for r in rows:
        r.teacher_progress = 1.0 - r.G_out  # teacher labels disagree with the simulator
    ds = ValueDataset(normalize_table(rows_to_frame(rows)), frame_indices=None, mode="real")
    pred = ds.teacher.numpy().copy()  # a teacher_progress output that matches the teacher
    assert _selection_from_pred(pred, ds, "teacher_progress") == pytest.approx(1.0)
    assert _selection_from_pred(pred, ds, "value") == pytest.approx(-1.0)
    # no anchor with varying labels: minus the regression MSE
    single = ValueDataset(normalize_table(rows_to_frame(rows[:1])), frame_indices=None, mode="real")
    assert _selection_from_pred(single.teacher.numpy() + 0.5, single, "teacher_progress") == pytest.approx(-0.25)


def test_teacher_only_ablation_selects_on_teacher(tmp_path):
    rows = _synthetic_rows()
    for r in rows:
        r.teacher_progress, r.G_out, r.G_short, r.success = r.G_out, -r.G_out, -r.G_short, 1 - r.success
    cfg = _train_cfg(tmp_path, ensemble={"signal": "teacher_progress", "size": 1},
                     loss={"w_value": 0.0, "w_success": 0.0, "lambda_rank": 0.0, "lambda_teach": 1.0})
    res = train(cfg, df=rows_to_frame(rows))
    hist = res["metrics"]["history"][0]
    best = [h for h in hist if h.get("best")][-1]
    assert best["val_selection"] == max(h["val_selection"] for h in hist) > 0.5
    assert res["metrics"]["val_dream"]["selection"] > 0.5


def test_split_counts_never_negative():
    assert split_counts(3, (0.05, 0.05, 0.9)) == (1, 1, 1)
    seeds = np.arange(3)
    parts = split_by_seed(seeds, (0.05, 0.05, 0.9))
    assert sorted(np.concatenate(list(parts.values())).tolist()) == [0, 1, 2]
    assert all(len(v) == 1 for v in parts.values())
    for n in range(0, 30):
        for fr in [(0.05, 0.05, 0.9), (0.7, 0.15, 0.15), (1.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.34, 0.33, 0.33)]:
            c = split_counts(n, fr)
            assert sum(c) == n and min(c) >= 0
            if n >= sum(f > 0 for f in fr):
                assert all(ci >= 1 for ci, f in zip(c, fr, strict=True) if f > 0)
            assert all(ci == 0 for ci, f in zip(c, fr, strict=True) if f == 0)
    with pytest.raises(ValueError):
        split_counts(5, (0.5, 0.6, -0.1))


def test_group_rows_one_pass():
    codes = np.random.default_rng(0).integers(0, 50, size=500)
    groups = group_rows(codes)
    for c in np.unique(codes):
        assert np.array_equal(groups[int(c)], np.flatnonzero(codes == c))
    import time

    t0 = time.perf_counter()
    groups = group_rows(np.arange(200_000))  # rollout rows: one anchor each
    assert len(groups) == 200_000 and time.perf_counter() - t0 < 5.0


def test_weighted_loss_matches_subset():
    torch.manual_seed(0)
    out = {k: torch.randn(6) for k in ("value", "success_logit", "teacher_progress")}
    batch = {"value_y": torch.rand(6), "success": (torch.rand(6) > 0.5).float(), "teacher": torch.rand(6),
             "rank_y": torch.rand(6), "anchor": torch.tensor([0, 0, 0, 1, 1, 1])}
    from omegaconf import OmegaConf

    loss_cfg = OmegaConf.create({"w_value": 1, "w_success": 1, "lambda_rank": 1, "rank_margin": 0.0,
                                 "lambda_teach": 1})
    w = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    sub = {k: v[:3] for k, v in batch.items()}
    a = value_head_loss(out, batch, loss_cfg, w)
    b = value_head_loss({k: v[:3] for k, v in out.items()}, sub, loss_cfg)
    assert all(torch.isclose(a[k], b[k]) for k in a)
    # a count of 2 equals the rows duplicated
    w2 = torch.tensor([2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    dup = [0, 0, 1, 2, 3, 4, 5]
    c = value_head_loss(out, batch, loss_cfg, w2)
    d = value_head_loss({k: v[dup] for k, v in out.items()}, {k: v[dup] for k, v in batch.items()}, loss_cfg)
    for k in ("value", "success", "teach"):
        assert torch.isclose(c[k], d[k])


def test_shared_trunk_members():
    cfg = ValueHeadConfig(latent_channels=4, num_tokens=16, d_model=32, n_layers=1, n_heads=2, n_members=3)
    head = LatentValueHead(cfg)
    frames, roles = torch.randn(5, 2, 16, 4), torch.tensor([ROLE_CURRENT, ROLE_LAST])
    assert head(frames, roles)["value"].shape == (3, 5)
    assert member_outputs(_heads(16, 4, k=1)[0], frames, roles)["value"].shape == (1, 5)
    reward = ValueHeadReward([head], world_model=WM)
    dream = torch.randn(5, 3, 16, 4)
    assert reward.ensemble_outputs(dream, RewardContext())["value"].shape == (3, 5)
    mean, std = reward.score_with_uncertainty(dream, RewardContext())
    assert mean.shape == (5,) and (std > 0).all()
    # a shared trunk is much smaller than K copies
    copies = sum(count_parameters(h) for h in _heads(16, 4, k=3))
    assert count_parameters(head) < 0.6 * copies


def test_shared_trunk_training_and_reload(tmp_path):
    cfg = _train_cfg(tmp_path, ensemble={"size": 3, "shared_trunk": True})
    res = train(cfg, df=rows_to_frame(_synthetic_rows()))
    assert res["metrics"]["n_members"] == 3 and res["metrics"]["shared_trunk"]
    assert res["metrics"]["val_dream"]["spearman_mean"] > 0.6
    assert res["metrics"]["val_dream"]["ensemble_std"] > 0
    reward = ValueHeadReward.load(res["checkpoint"], world_model=dict(WM))
    assert len(reward.heads) == 1 and reward.config.n_members == 3
    dream = torch.randn(2, 3, 16, 4)
    assert torch.allclose(reward.score(dream, RewardContext()), res["reward"].score(dream, RewardContext()))


def test_size_sweep_overrides_from_the_cli(tmp_path):
    pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir

    overrides = ["model.d_model=64", "model.n_layers=1", "model.token_patch=2", "ensemble.shared_trunk=true"]
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        default = compose(config_name="pusht_head")
        cfg = compose(config_name="pusht_head", overrides=overrides)
    assert (default.model.d_model, default.model.n_layers, default.model.token_patch) == (128, 2, 1)
    assert not default.ensemble.shared_trunk
    assert (cfg.model.d_model, cfg.model.n_layers, cfg.model.token_patch) == (64, 1, 2)
    from omegaconf import OmegaConf

    cfg = OmegaConf.merge(cfg, {"device": "cpu", "output_dir": str(tmp_path / "out"), "data": {"frame_indices": [1]},
                                "ensemble": {"size": 2}, "optim": {"epochs": 1},
                                "world_model": {"fingerprint": WM}})
    res = train(cfg, df=rows_to_frame(_synthetic_rows(n_seeds=6, per_anchor=3)))
    c = res["reward"].config
    assert (c.d_model, c.n_layers, c.token_patch, c.n_members) == (64, 1, 2, 2)
