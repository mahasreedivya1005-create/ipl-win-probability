import numpy as np
import pytest
from conftest import make_balls

from iplwp.features import (
    CHASE_FEATURES,
    FIRST_INNINGS_FEATURES,
    chase_frame,
    completed_match_ids,
    first_innings_frame,
    innings_state,
    smoothed_rate,
)

INNINGS_1 = [
    (0, 1, 0, 0, True),
    (0, 0, 1, 0, False),
    (0, 4, 0, 0, True),
    (0, 0, 0, 1, True),
    (0, 6, 0, 0, True),
]
INNINGS_2 = [
    (0, 2, 0, 0, True),
    (0, 0, 0, 1, True),
    (0, 4, 0, 0, True),
]


@pytest.fixture
def hand_built():
    return make_balls({1: INNINGS_1, 2: INNINGS_2}, winner="A")


def test_cumulative_state_counts_wides_as_runs_not_balls(hand_built):
    state = innings_state(hand_built)
    first = state[state["innings"] == 1]
    assert first["runs"].tolist() == [1, 2, 6, 6, 12]
    assert first["wickets"].tolist() == [0, 0, 0, 1, 1]
    assert first["balls"].tolist() == [1, 1, 2, 3, 4]
    assert (first["final_total"] == 12).all()


def test_first_innings_features(hand_built):
    frame = first_innings_frame(hand_built)
    assert list(frame.columns[-len(FIRST_INNINGS_FEATURES) - 1 : -1]) == list(FIRST_INNINGS_FEATURES)
    last = frame.iloc[-1]
    assert last["balls_left"] == 116
    assert last["wickets_in_hand"] == 9
    assert last["current_run_rate"] == pytest.approx((12 + 16) * 6 / (4 + 12))
    assert last["phase"] == 0
    assert last["final_total"] == 12


def test_recent_run_rate_uses_last_30_legal_balls():
    deliveries = [(0, 0, 1, 0, False)]
    deliveries += [(i // 6, 6, 0, 0, True) for i in range(10)]
    deliveries += [((10 + i) // 6, 1, 0, 0, True) for i in range(30)]
    state = innings_state(make_balls({1: deliveries, 2: [(0, 0, 0, 0, True)]}))
    first = state[state["innings"] == 1].set_index("balls")
    assert first.loc[10, "recent_runs"] == 61
    assert first.loc[10, "recent_balls"] == 10
    assert first.loc[35, "recent_runs"] == 5 * 6 + 25
    assert first.loc[40, "recent_runs"] == 30
    assert first.loc[40, "recent_balls"] == 30


def test_smoothed_rate_shrinks_early_rates():
    assert smoothed_rate(np.array([0]), np.array([0]))[0] == pytest.approx(8.0)
    assert smoothed_rate(np.array([6]), np.array([1]))[0] < 12
    assert smoothed_rate(np.array([1000]), np.array([1000]))[0] == pytest.approx(6.0, abs=0.1)


def test_chase_features_on_hand_built_innings(hand_built):
    frame = chase_frame(hand_built)
    assert list(frame.columns[6:-1]) == list(CHASE_FEATURES)
    assert len(frame) == len(INNINGS_2) + 1
    start = frame.iloc[0]
    assert start["ball_in_over"] == 0
    assert start["runs_needed"] == 13 and start["balls_left"] == 120 and start["wickets_in_hand"] == 10
    assert start["required_run_rate"] == pytest.approx(13 * 6 / 120)
    row = frame.iloc[2]
    assert row["target"] == 13
    assert row["runs_needed"] == 11
    assert row["balls_left"] == 118
    assert row["wickets_in_hand"] == 9
    assert row["required_run_rate"] == pytest.approx(11 * 6 / 118)
    crr = (2 + 16) * 6 / 14
    assert row["rate_gap"] == pytest.approx(11 * 6 / 118 - crr)
    assert row["projected_margin"] == pytest.approx(2 + crr * 118 / 6 - 13)
    assert (frame["won"] == 0).all()


def test_ties_are_excluded_from_chase_rows(hand_built):
    tie = make_balls({1: INNINGS_1, 2: INNINGS_2}, winner="", match_id="tie")
    both = __import__("pandas").concat([hand_built, tie])
    assert list(completed_match_ids(both)) == ["m1"]
    assert set(chase_frame(both)["match_id"]) == {"m1"}
