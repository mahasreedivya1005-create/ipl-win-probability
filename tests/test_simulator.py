import pandas as pd
import pytest

from iplwp.simulator import OUTCOMES, outcome_probabilities, simulate_matches

BOUNDARY = [OUTCOMES.index(4), OUTCOMES.index(6)]
WICKET = OUTCOMES.index(-1)


def test_same_seed_is_identical():
    pd.testing.assert_frame_equal(simulate_matches(20, seed=3), simulate_matches(20, seed=3))


def test_different_seed_differs():
    assert not simulate_matches(20, seed=3).equals(simulate_matches(20, seed=4))


def test_states_are_legal(sim_balls):
    g = sim_balls.groupby(["match_id", "innings"])
    assert (g["is_legal"].sum() <= 120).all()
    assert (g["wickets"].sum() <= 10).all()
    assert sim_balls["over"].between(0, 19).all()
    per_over = sim_balls.groupby(["match_id", "innings", "over"])["is_legal"].sum()
    assert (per_over <= 6).all()
    assert (sim_balls["runs_total"] >= 0).all()
    assert (sim_balls.loc[~sim_balls["is_legal"], "wickets"] == 0).all()


def test_chase_stops_at_target_and_winner_is_consistent(sim_balls):
    totals = sim_balls.groupby(["match_id", "innings"])["runs_total"].sum().unstack()
    for match_id, match in sim_balls.groupby("match_id"):
        second = match[match["innings"] == 2]
        target = totals.loc[match_id, 1] + 1
        before_last = second["runs_total"].iloc[:-1].sum()
        assert before_last < target
        t1, t2 = totals.loc[match_id, 1], totals.loc[match_id, 2]
        bat1 = match["batting_team"].iloc[0]
        bat2 = second["batting_team"].iloc[0]
        expected = bat2 if t2 > t1 else bat1 if t2 < t1 else ""
        assert match["winner"].iloc[0] == expected


def test_outcome_probabilities_respond_to_aggression_and_skill():
    base = outcome_probabilities(1, 2, 60)
    assert sum(base) == pytest.approx(1.0)
    aggressive = outcome_probabilities(1, 2, 60, aggression=0.8)
    assert sum(aggressive[i] for i in BOUNDARY) > sum(base[i] for i in BOUNDARY)
    assert aggressive[WICKET] > base[WICKET]
    skilled = outcome_probabilities(1, 2, 60, skill=0.3)
    assert skilled[WICKET] < base[WICKET]
    tail = outcome_probabilities(1, 8, 60)
    assert sum(tail[i] for i in BOUNDARY) < sum(base[i] for i in BOUNDARY)
    with pytest.raises(ValueError):
        outcome_probabilities(3, 0, 60)


def test_scoring_is_t20_like(sim_balls):
    first_totals = sim_balls[sim_balls["innings"] == 1].groupby("match_id")["runs_total"].sum()
    assert 130 <= first_totals.mean() <= 190
    assert 20 <= first_totals.std() <= 45
