import numpy as np
import pytest

from iplwp.evaluate import assign_folds, calibration_table, classification_metrics, cross_validate
from iplwp.features import chase_frame
from iplwp.models import ModelConfig


def test_match_folds_never_split_a_match(sim_balls):
    ids = chase_frame(sim_balls)["match_id"].to_numpy()
    folds = assign_folds(ids, 5, "match", seed=1)
    per_match = {}
    for m, f in zip(ids, folds):
        per_match.setdefault(m, set()).add(f)
    assert all(len(s) == 1 for s in per_match.values())
    assert set(folds) == set(range(5))
    for k in range(5):
        assert not set(ids[folds == k]) & set(ids[folds != k])


def test_ball_folds_do_split_matches(sim_balls):
    ids = chase_frame(sim_balls)["match_id"].to_numpy()
    folds = assign_folds(ids, 5, "ball", seed=1)
    assert set(ids[folds == 0]) & set(ids[folds != 0])


def test_assign_folds_rejects_bad_arguments():
    with pytest.raises(ValueError):
        assign_folds(np.array(["a", "b"]), 5, "match")
    with pytest.raises(ValueError):
        assign_folds(np.array(["a", "b", "c"]), 2, "random")


def test_metrics_and_calibration():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.05, 0.15, 0.95, 0.85, 0.75, 0.3])
    m = classification_metrics(y, p)
    assert m["roc_auc"] == 1.0
    assert 0 < m["brier"] < 0.1
    table = calibration_table(y, p, n_bins=10)
    assert table["n"].sum() == len(y)
    assert len(table) == 10


def test_cross_validate_runs_both_splits(sim_balls):
    subset = sim_balls[sim_balls["match_id"] < "sim-00080"]
    cfg = ModelConfig(n_estimators=40)
    honest = cross_validate(subset, n_splits=3, split="match", config=cfg)
    leaky = cross_validate(subset, n_splits=3, split="ball", config=cfg)
    for r in (honest, leaky):
        for metrics in (r.chase, r.baseline, r.first_innings):
            assert 0 < metrics["log_loss"] < 1.0
            assert 0.5 < metrics["roc_auc"] <= 1.0
        assert r.score["mae"] > 0
        assert r.calibration["n"].sum() == r.n_chase_rows
    d = honest.to_dict()
    assert d["split"] == "match" and len(d["calibration"]) == 10
