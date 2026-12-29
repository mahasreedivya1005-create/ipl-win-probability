import numpy as np
import pytest

from iplwp.features import chase_frame, first_innings_frame
from iplwp.models import WinProbabilityModel, naive_projection


@pytest.fixture(scope="module")
def chase(sim_balls):
    return chase_frame(sim_balls)


def test_probabilities_are_in_unit_interval(trained, sim_balls, chase):
    p2 = trained.chase_win_prob(chase)
    p1 = trained.first_innings_win_prob(first_innings_frame(sim_balls))
    for p in (p1, p2):
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()


def test_more_wickets_in_hand_raises_win_probability(trained, chase):
    rows = chase[(chase["wickets_in_hand"] <= 8) & (chase["runs_needed"] > 0) & (chase["balls_left"] > 0)]
    better = rows.copy()
    better["wickets_in_hand"] += 2
    p, p_better = trained.chase_win_prob(rows), trained.chase_win_prob(better)
    assert p_better.mean() > p.mean() + 0.02
    assert (p_better >= p - 1e-9).all()


def test_more_runs_needed_lowers_win_probability(trained, chase):
    rows = chase[(chase["runs_needed"] > 0) & (chase["balls_left"] > 0) & (chase["wickets_in_hand"] > 0)]
    harder = rows.copy()
    harder["runs_needed"] += 20
    harder["required_run_rate"] = np.minimum(harder["runs_needed"] * 6 / harder["balls_left"], 36)
    assert trained.chase_win_prob(harder).mean() < trained.chase_win_prob(rows).mean() - 0.05


def test_start_table_is_non_increasing_in_target(trained):
    table = trained.start_table
    assert table[0] == 1.0
    assert (np.diff(table) <= 1e-12).all()
    assert table[120] > table[200]


def test_terminal_states_are_certain(trained, chase):
    won = chase[chase["runs_needed"] == 0]
    assert (trained.chase_win_prob(won) == 1.0).all()
    out = chase[(chase["wickets_in_hand"] == 0) & (chase["runs_needed"] > 0)]
    assert len(out) and (trained.chase_win_prob(out) == 0.0).all()


def test_score_model_beats_run_rate_projection_in_sample(trained, sim_balls):
    first = first_innings_frame(sim_balls)
    pred = trained.predict_final_total(first)
    assert (pred >= first["runs"]).all()
    err_model = np.abs(pred - first["final_total"]).mean()
    err_naive = np.abs(naive_projection(first) - first["final_total"]).mean()
    assert err_model < err_naive


def test_save_and_load_round_trip(trained, chase, tmp_path):
    trained.save(tmp_path / "m")
    loaded = WinProbabilityModel.load(tmp_path / "m")
    np.testing.assert_allclose(loaded.chase_win_prob(chase), trained.chase_win_prob(chase), rtol=1e-6)
    np.testing.assert_allclose(loaded.start_table, trained.start_table, rtol=1e-6)
    with pytest.raises(FileNotFoundError):
        WinProbabilityModel.load(tmp_path / "missing")
