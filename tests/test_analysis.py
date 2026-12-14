"""Exact McNemar on a hand-computed table, Holm correction, closed-loop helpers."""

import argparse

import numpy as np
import pytest

pytest.importorskip("scipy")

from scripts.analyze_closed_loop import holm, mcnemar_exact  # noqa: E402


def test_mcnemar_exact_hand_table():
    # 10 discordant pairs: B wins 8, A wins 2 -> two-sided binomial p = 112/1024
    a = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=bool)
    b = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=bool)
    r = mcnemar_exact(a, b)
    assert (r["b_only"], r["a_only"], r["discordant"]) == (8, 2, 10)
    assert r["p_value"] == pytest.approx(112 / 1024)


def test_mcnemar_no_discordant():
    a = np.array([1, 0, 1], dtype=bool)
    assert mcnemar_exact(a, a)["p_value"] == 1.0


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)  # monotone: max(0.04 * 1, 0.06)
    assert holm({"x": 0.6, "y": 0.7}) == {"x": 1.0, "y": 1.0}  # capped at 1


def test_closed_loop_args_and_hash():
    from scripts.closed_loop_eval import args_hash, build_parser, resolve_args

    p = build_parser()
    a = resolve_args(p.parse_args(["--condition", "refine", "--output_dir", "/tmp/x"]))
    assert (a.optimize_window, a.reward_frame, a.optimizer, a.accept_noise_draws, a.r_now_source,
            a.weights, a.latent_cache) == ("executed", "end_of_executed", "sgd_normalized", 4,
                                           "dream0", "auto", True)
    legacy = resolve_args(p.parse_args(["--condition", "refine", "--output_dir", "/tmp/x",
                                        "--legacy_refinement"]))
    assert (legacy.optimize_window, legacy.reward_frame, legacy.optimizer, legacy.accept_noise_draws,
            legacy.r_now_source, legacy.weights, legacy.latent_cache) == (
        "all", "last", "adam", 0, "real", "raw", False)
    # explicit flags win over --legacy_refinement
    mixed = resolve_args(p.parse_args(["--condition", "refine", "--output_dir", "/tmp/x",
                                       "--legacy_refinement", "--optimizer", "sgd_normalized"]))
    assert mixed.optimizer == "sgd_normalized"

    b = argparse.Namespace(**vars(a))
    b.output_dir = "/elsewhere"
    assert args_hash(a) == args_hash(b)
    b.theta = 0.5
    assert args_hash(a) != args_hash(b)
