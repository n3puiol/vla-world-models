"""Robometer judge (reward/pixel_judge.py), teacher labelling export and the
real-frame gate, with the Robometer model and processor mocked (CPU, no
downloads)."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from reward.base import RewardContext, RewardModel
from reward.pixel_judge import (
    LerobotRobometerBackend,
    RobometerJudge,
    agreement,
    even_indices,
    plan_sequence,
    require_lerobot_rewards,
)
from scripts import label_with_teacher as lwt, robometer_real_frame_gate as gate
from scripts.refinement import Dreamer, RefineConfig, refine
from tests.test_reward_interface import LAYOUT, _chunk, _hist, _mapper

# ---------------------------------------------------------------- fakes


def _tagged(b, h, size=8, base=0):
    """[b, h, size, size, 3] uint8 frames whose pixel [0, 0, 0] is base + 10*i + j
    and whose pixel [0, 0, 1] marks the candidate (for ordering checks)."""
    x = torch.zeros(b, h, size, size, 3, dtype=torch.uint8)
    for i in range(b):
        for j in range(h):
            x[i, j, 0, 0, 0] = base + 10 * i + j
            x[i, j, 0, 0, 1] = i
    return x


class FakeBackend:
    """Progress = pixel [0, 0, 0] / 255 at each frame; success = progress ** 2."""

    def __init__(self):
        self.calls = []

    def __call__(self, frames, tasks):
        assert not torch.is_grad_enabled()
        self.calls.append((frames.clone(), list(tasks)))
        p = frames[..., 0, 0, 0].float() / 255.0
        return p, p**2


class FakePreprocessor:
    def __init__(self):
        self.calls = []

    def __call__(self, batch):
        self.calls.append(batch)
        return {"observation.robometer.input_ids": batch["observation.images.top"]}


class FakeModel:
    config = SimpleNamespace(image_key="observation.images.top", task_key="task", max_frames=8)

    def predict_progress(self, batch):
        v = batch["observation.robometer.input_ids"]  # [B, T, C, H, W]
        p = v[:, :, 0, 0, 0].float() / 255.0
        return SimpleNamespace(progress=p, success_probability=1 - p)


def _judge(**kw):
    backend = kw.pop("backend", None) or FakeBackend()
    return RobometerJudge(backend=backend, device="cpu", **kw), backend


# ---------------------------------------------------------------- assembly


def test_even_indices_and_plan_keep_endpoints():
    assert even_indices(5, 5) == [0, 1, 2, 3, 4]
    assert even_indices(9, 3) == [0, 4, 8]
    assert even_indices(4, 1) == [3]
    # 3 prefix + 5 dream fits 8 exactly
    assert plan_sequence(3, 5, 8) == ([0, 1, 2], [0, 1, 2, 3, 4])
    # too many dream frames: keep dream 0 and last, prefix keeps the first frame
    p, d = plan_sequence(3, 12, 8)
    assert p == [0] and d[0] == 0 and d[-1] == 11 and len(d) == 7
    # long prefix is subsampled, first and last kept
    p, d = plan_sequence(10, 5, 8)
    assert p == [0, 4, 9]
    assert d == [0, 1, 2, 3, 4]
    assert plan_sequence(0, 5, 8) == ([], [0, 1, 2, 3, 4])
    with pytest.raises(ValueError):
        plan_sequence(3, 5, 2)


def test_assemble_prefix_then_dream_ordering_cap_and_uint8():
    judge, _ = _judge()
    dream = _tagged(4, 5, base=100)
    prefix = _tagged(1, 3, base=0)[0]
    frames, cur, last, p_idx, d_idx = judge.assemble(dream, prefix)
    assert frames.dtype == torch.uint8 and frames.shape == (4, 8, 8, 8, 3)
    # prefix (shared), then dream frames in time order
    for i in range(4):
        assert frames[i, :, 0, 0, 0].tolist() == [0, 1, 2] + [100 + 10 * i + j for j in range(5)]
        assert frames[i, 3:, 0, 0, 1].tolist() == [i] * 5  # candidate i keeps its own dream
    assert (cur, last) == (3, 7)
    # frame_indices limit the dream to its first max+1 frames
    frames, cur, last, _, d_idx = judge.assemble(dream, prefix, frame_indices=[2])
    assert frames.shape[1] == 6 and d_idx == [0, 1, 2] and last == 5
    # cap at 8 with a long dream
    long_dream = _tagged(2, 12, base=100)
    frames, *_ = judge.assemble(long_dream, prefix)
    assert frames.shape[1] == 8
    with pytest.raises(ValueError, match="uint8"):
        judge.assemble(dream.float(), prefix)


def test_assemble_resizes_prefix_to_dream_size():
    judge, _ = _judge()
    dream = _tagged(2, 5, size=8)
    prefix = torch.full((3, 16, 16, 3), 50, dtype=torch.uint8)
    frames, *_ = judge.assemble(dream, prefix)
    assert frames.shape[2:4] == (8, 8) and frames.dtype == torch.uint8
    assert int(frames[0, 0, 4, 4, 0]) == 50
    judge2, _ = _judge(frame_size=(4, 4))
    frames, *_ = judge2.assemble(dream, prefix)
    assert frames.shape[2:4] == (4, 4)


def test_flip_180_rotates_every_frame():
    dream = torch.zeros(1, 5, 4, 4, 3, dtype=torch.uint8)
    dream[..., 0, 0, 0] = 7  # top-left marker
    prefix = torch.zeros(3, 4, 4, 3, dtype=torch.uint8)
    prefix[:, 0, 1, 0] = 9
    plain, _ = _judge(image_flip="none")
    flipped, _ = _judge(image_flip="180")
    a, *_ = plain.assemble(dream, prefix)
    b, *_ = flipped.assemble(dream, prefix)
    assert torch.equal(b, torch.flip(a, dims=(-3, -2)))
    assert int(b[0, 4, 3, 3, 0]) == 7 and int(b[0, 0, 3, 2, 0]) == 9


# ---------------------------------------------------------------- scoring


def test_delta_score_batching_and_modes():
    dream = _tagged(4, 5, base=100)
    prefix = _tagged(1, 3, base=0)[0]
    ctx = RewardContext(task="put the bowl on the plate", prefix_frames=prefix)
    lat = torch.zeros(4, 5, 3, 2)

    judge, backend = _judge()
    assert isinstance(judge, RewardModel)
    assert judge.differentiable is False and judge.needs_pixels is True
    s = judge.score(lat, ctx, dream)
    assert len(backend.calls) == 1  # all candidates in one forward pass
    frames, tasks = backend.calls[0]
    assert frames.shape[0] == 4 and tasks == ["put the bowl on the plate"] * 4
    # progress at the last dream frame minus progress at dream frame 0 (prefix cancels)
    assert torch.allclose(s, torch.full((4,), 4 / 255.0))
    assert judge.last.current_pos == 3 and judge.last.last_pos == 7

    last, _ = _judge(mode="progress_last")
    expected = torch.tensor([(104 + 10 * i) / 255.0 for i in range(4)])
    assert torch.allclose(last.score(lat, ctx, dream), expected)
    succ, _ = _judge(mode="success_prob")
    assert torch.allclose(succ.score(lat, ctx, dream), expected**2)
    pref, _ = _judge(current="prefix_last")
    assert torch.allclose(pref.score(lat, ctx, dream), expected - 2 / 255.0)

    chunked, cb = _judge(max_batch=3)
    assert torch.allclose(chunked.score(lat, ctx, dream), s)
    assert [c[0].shape[0] for c in cb.calls] == [3, 1]


def test_score_requires_frames_and_task():
    judge, _ = _judge()
    lat = torch.zeros(2, 5, 3, 2)
    with pytest.raises(ValueError, match="decoded"):
        judge.score(lat, RewardContext(task="x"), None)
    with pytest.raises(ValueError, match="task"):
        judge.score(lat, RewardContext(task=None), _tagged(2, 5))


def test_lerobot_backend_input_format_with_mocked_model():
    pre = FakePreprocessor()
    backend = LerobotRobometerBackend(model=FakeModel(), preprocessor=pre)
    judge = RobometerJudge(backend=backend)
    dream = _tagged(3, 5, base=100)
    prefix = _tagged(1, 3)[0]
    s = judge.score(torch.zeros(3, 5, 2, 2), RewardContext(task="open the drawer", prefix_frames=prefix),
                    dream)
    batch = pre.calls[0]
    video = batch["observation.images.top"]
    assert video.dtype == torch.uint8 and video.shape == (3, 8, 3, 8, 8)  # (B, T, C, H, W)
    assert batch["task"] == "open the drawer"
    # FakeModel: success = 1 - progress; score is progress delta
    assert torch.allclose(s, torch.full((3,), 4 / 255.0))
    with pytest.raises(ValueError, match="uint8"):
        backend(torch.zeros(1, 2, 4, 4, 3), ["t"])


def test_require_lerobot_rewards_rejects_old_versions(monkeypatch):
    import importlib.metadata as md

    monkeypatch.setattr(md, "version", lambda name: "0.4.3")
    with pytest.raises(ImportError, match=r"0\.6\.0"):
        require_lerobot_rewards()


def test_gradient_refinement_refuses_the_judge(tiny_predictor):
    judge = RobometerJudge(backend=FakeBackend(), predictor=tiny_predictor)
    dreamer = Dreamer(tiny_predictor, judge, denoise_steps=2, autocast_dtype=None)
    dreamer.set_context(task="put the bowl on the plate",
                        prefix_frames=torch.zeros(3, 224, 224, 3, dtype=torch.uint8))
    cfg = RefineConfig(trigger="absolute", theta=1e9, K=1)
    args = (_chunk(), dreamer, _mapper(), _hist(tiny_predictor), torch.tensor([256.0, 256.0]),
            LAYOUT, cfg)
    with pytest.raises(ValueError, match="not differentiable"):
        refine("refine", *args)
    with pytest.raises(ValueError, match="not differentiable"):
        refine("null_refine", *args)
    refined, stats = refine("best_of_n", *args)  # selection runs with decoded uint8 dreams
    assert stats.triggered and refined.shape == _chunk().shape


# ---------------------------------------------------------------- veto


def test_agreement_veto():
    a = agreement(torch.tensor([0.1, 0.5]), torch.tensor([0.3, 0.2]))
    assert a.chosen == 1 and not a.accept and a.execute == 0
    assert a.judge_gain == pytest.approx(-0.1)
    b = agreement([0.1, 0.5], [0.3, 0.25], margin=0.1)
    assert b.accept and b.execute == 1
    c = agreement([0.0, 0.2, 0.4, 0.6], [0.0, 0.1, 0.2, 0.3])
    assert c.accept and c.spearman == pytest.approx(1.0)
    assert agreement([0.5, 0.1], [0.0, 1.0]).accept  # head keeps the original
    with pytest.raises(ValueError):
        agreement([0.1, 0.2], [0.1])


# ---------------------------------------------------------------- labelling export


def test_export_lerobot_scores_schema(tmp_path):
    src = tmp_path / "robometer.parquet"
    info = {"provenance": {"model": {"id": "lerobot/Robometer-4B", "revision": "abc"}}}
    t = pa.table({
        "index": np.arange(5, dtype=np.int64),
        "episode_index": np.array([0, 0, 0, 1, 1], dtype=np.int64),
        "frame_index": np.array([0, 1, 2, 0, 1], dtype=np.int64),
        "robometer.progress": np.linspace(0, 1, 5).astype(np.float32),
        "robometer.success_probability": np.linspace(0, 0.5, 5).astype(np.float32),
    }).replace_schema_metadata({b"lerobot.scores.info": json.dumps(info).encode()})
    pq.write_table(t, src)
    meta = {"dataset": {"repo_id": "lerobot/libero_plus", "revision": "deadbeef"},
            "checkpoint": {"id": "lerobot/Robometer-4B", "revision": "abc"}}
    out = lwt.export_lerobot_scores(src, tmp_path / "labels" / "x.parquet", meta)
    got = pq.read_table(out)
    assert got.column_names[:4] == list(lwt.LABEL_COLUMNS)
    assert got.schema.field("episode_index").type == pa.int64()
    assert got.schema.field("frame_index").type == pa.int64()
    assert got.schema.field("progress").type == pa.float32()
    assert got.schema.field("success_probability").type == pa.float32()
    m = lwt.read_label_meta(out)
    assert m["dataset"]["revision"] == "deadbeef" and m["checkpoint"]["revision"] == "abc"
    assert m["lerobot_scores_info"] == info
    assert json.loads(out.with_suffix(".json").read_text())["dataset"]["repo_id"] == "lerobot/libero_plus"


# ---------------------------------------------------------------- branching dataset

SOURCES = ["policy_default", "policy", "perturb", "perturb", "hold", "reverse", "policy_sweep"]


def _write_branching_dir(root):
    """Fake output of `branching_validation.py generate`: 4 anchors (3 test,
    1 train), 7 candidates each. Candidate c ends at progress pixel 10*c, so
    the judge ranks by c; G_out = c with candidates 4 and 5 swapped. Frames
    are stored in reverse candidate order to check latent_index."""
    (root / "latents").mkdir(parents=True)
    rows = []
    for a in range(4):
        first = np.full((8, 8, 3), 1, dtype=np.uint8)
        hist = np.zeros((16, 8, 8, 3), dtype=np.uint8)
        hist[:, 0, 0, 0] = 100 + np.arange(16)
        real = np.zeros((7, 5, 8, 8, 3), dtype=np.uint8)
        for c in range(7):
            li = 6 - c
            real[li, :, 0, 0, 0] = [115, 2, 4, 6, 10 * c]
            rows.append({"anchor_id": a, "candidate_id": c, "source": SOURCES[c],
                         "G_out": {4: 5.0, 5: 4.0}.get(c, float(c)), "G_short": float(c),
                         "task": "put the bowl on the plate", "split": "train" if a == 3 else "test",
                         "latent_file": f"latents/anchor_{a:05d}.npz", "latent_index": li})
        np.savez(root / "latents" / f"anchor_{a:05d}.npz", first_frame=first, history_frames=hist,
                 real_frames=real)
    pd.DataFrame(rows).to_parquet(root / "candidates.parquet")
    (root / "meta.json").write_text(json.dumps({"layout": {"future_offsets": [0, 3, 6, 9, 12]}}))
    return root


def test_load_branching_anchors_prefix_frames_and_filters(tmp_path):
    d = _write_branching_dir(tmp_path / "D")
    anchors = gate.load_branching_anchors(d)
    assert [a["anchor_id"] for a in anchors] == [0, 1, 2]  # test split only
    a = anchors[0]
    assert a["frames"].shape == (6, 5, 8, 8, 3) and a["frames"].dtype == torch.uint8  # no policy_sweep
    assert a["frames"][:, -1, 0, 0, 0].tolist() == [0, 10, 20, 30, 40, 50]  # latent_index respected
    assert a["prefix"][:, 0, 0, 0].tolist() == [1, 100, 115]  # first frame, history spread, newest kept
    assert a["default"] == 0 and a["sources"][0] == "policy_default"
    everything = gate.load_branching_anchors(d, split=None, sources=None)
    assert len(everything) == 4 and everything[0]["frames"].shape[0] == 7


def test_gate_t1_on_branching_dataset(tmp_path):
    anchors = gate.load_branching_anchors(_write_branching_dir(tmp_path / "D"))
    judge, backend = _judge()
    summary, rows = gate.run_t1(judge, anchors)
    assert len(backend.calls) == 3  # one batched forward per anchor
    assert backend.calls[0][0].shape[:2] == (6, 8)  # 3 prefix + 5 future frames
    assert 0.8 < summary["spearman_g_out"]["mean"] < 1.0
    assert summary["regret_g_out"]["mean"] == pytest.approx(1.0)  # picks c=5, best is c=4
    assert summary["spearman_g_short"]["mean"] == pytest.approx(1.0)
    assert summary["pass_spearman"] and summary["n_anchors"] == 3


def test_label_branching_dataset_schema_and_targets(tmp_path):
    d = _write_branching_dir(tmp_path / "D")
    backend = FakeBackend()
    table = lwt.label_branching_dataset(d, backend, num_subsampled_frames=4, batch_size=4, split="test")
    assert table.num_rows == 3 * 7 * 5
    out = lwt.write_labels(table, tmp_path / "branches.parquet", {"source": "branching_dataset"})
    got = pq.read_table(out)
    assert got.column_names[:4] == list(lwt.LABEL_COLUMNS)
    assert got.schema.field("progress").type == pa.float32()
    df = got.to_pandas()
    c3 = df[(df.anchor_id == 0) & (df.candidate_id == 3)].sort_values("future_index")
    # 17 prefix frames (first + 16 history); targets are frame t and the 4 future frames
    assert c3.frame_index.tolist() == [16, 17, 18, 19, 20]
    assert np.allclose(c3.progress, np.array([115, 2, 4, 6, 30]) / 255.0)
    assert all(c[0].shape[1] == 4 for c in backend.calls)  # 4 subsampled frames per prediction


def test_gate_t0_metrics():
    def ep(final, success, task):
        f = torch.zeros(8, 8, 8, 3, dtype=torch.uint8)
        f[:, 0, 0, 0] = torch.linspace(0, final, 8).round().to(torch.uint8)
        return gate.Episode(f, task, success)

    eps = [ep(200, True, "a"), ep(180, True, "b"), ep(40, False, "a"), ep(60, False, "b")]
    judge, _ = _judge()
    summary, rows = gate.run_t0(judge, eps)
    assert summary["auroc_progress"] == pytest.approx(1.0) and summary["pass_auroc"]
    assert summary["static_rise"]["mean"] == pytest.approx(0.0)
    assert summary["voc"]["mean"] == pytest.approx(1.0)
    assert gate.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)


# ---------------------------------------------------------------- review fixes


def test_prefix_last_keeps_the_newest_real_frame_with_a_long_future():
    p, d = plan_sequence(3, 12, 8, keep_newest_prefix=True)
    assert p == [0, 2] and d[0] == 0 and d[-1] == 11 and len(d) == 6
    assert plan_sequence(1, 12, 8, keep_newest_prefix=True)[0] == [0]
    judge, _ = _judge(current="prefix_last")
    prefix = _tagged(1, 3, base=0)[0]  # progress pixels 0, 1, 2 (newest = 2)
    dream = _tagged(2, 12, base=100)
    frames, cur, last, p_idx, _ = judge.assemble(dream, prefix)
    assert frames.shape[1] == 8 and p_idx == [0, 2]
    assert int(frames[0, cur, 0, 0, 0]) == 2  # delta taken at the newest real frame
    s = judge.score(torch.zeros(2, 12, 2, 2), RewardContext(task="t", prefix_frames=prefix), dream)
    assert torch.allclose(s, torch.tensor([111 - 2, 121 - 2]) / 255.0)


def test_top1_tie_credit_averages_over_the_tied_set():
    r = gate._top1([0.0, 1.0, 1.0], [1.0, 0.0, 3.0], default_index=0)
    assert r["beats_default"] == pytest.approx(0.5)
    assert r["regret"] == pytest.approx(1.5) and r["gain_vs_default"] == pytest.approx(0.5)
    assert gate._top1([0.0, 2.0], [1.0, 1.0])["beats_default"] == pytest.approx(0.5)


def test_hub_dataset_root_is_scoped_to_the_commit(tmp_path):
    sha = "a" * 40
    assert lwt.dataset_root("lerobot/libero_plus", None, sha, tmp_path) == (
        tmp_path / "robometer_labels" / "lerobot" / "libero_plus" / sha)
    other = lwt.dataset_root("lerobot/libero_plus", None, "b" * 40, tmp_path)
    assert other != lwt.dataset_root("lerobot/libero_plus", None, sha, tmp_path)
    assert lwt.dataset_root("local/rollouts", tmp_path / "mine", None, tmp_path) == tmp_path / "mine"
    with pytest.raises(SystemExit):
        lwt.dataset_root("lerobot/libero_plus", None, "main", tmp_path)
    with pytest.raises(SystemExit):
        lwt.dataset_root("lerobot/libero_plus", None, None, tmp_path)


def test_flip_is_part_of_the_score_provenance_and_checked_on_export(tmp_path):
    inner = SimpleNamespace(name="robometer", descriptors={},
                            provenance={"model": {"id": "lerobot/Robometer-4B"}},
                            score_episode=lambda ds, ep: ("scored", ep))
    a, b = lwt.FlipRecordingScorer(inner, "none"), lwt.FlipRecordingScorer(inner, "180")
    # lerobot refuses to resume staged parts whose info (with this provenance) differs
    assert a.provenance != b.provenance
    assert b.provenance["dataset_transforms"] == {"image_flip": "180"}
    assert b.provenance["model"] == inner.provenance["model"] and "dataset_transforms" not in inner.provenance
    assert b.score_episode(None, 3) == ("scored", 3) and b.name == "robometer"

    src = tmp_path / "robometer.parquet"
    info = {"provenance": b.provenance}
    pq.write_table(pa.table({
        "episode_index": np.zeros(2, dtype=np.int64), "frame_index": np.arange(2, dtype=np.int64),
        "robometer.progress": np.zeros(2, dtype=np.float32),
        "robometer.success_probability": np.zeros(2, dtype=np.float32),
    }).replace_schema_metadata({b"lerobot.scores.info": json.dumps(info).encode()}), src)
    lwt.export_lerobot_scores(src, tmp_path / "ok.parquet", {"image_flip": "180"})
    with pytest.raises(ValueError, match="image_flip"):
        lwt.export_lerobot_scores(src, tmp_path / "bad.parquet", {"image_flip": "none"})
