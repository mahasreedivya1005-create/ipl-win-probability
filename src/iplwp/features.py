"""Turn the ball table into match-state feature frames.

Every row describes the state *after* a delivery. Two frames are built:

* ``first_innings_frame`` -> features for the final-score regressor, label ``final_total``.
* ``chase_frame`` -> features for the chase win-probability classifier, label ``won``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from iplwp.schema import BALLS_PER_INNINGS, MAX_WICKETS, validate_balls

RECENT_BALLS = 30
MAX_RATE = 36.0
PRIOR_RATE = 8.0
PRIOR_BALLS = 12

FIRST_INNINGS_FEATURES: tuple[str, ...] = (
    "runs",
    "wickets",
    "balls",
    "wickets_in_hand",
    "balls_left",
    "current_run_rate",
    "recent_run_rate",
    "phase",
)

CHASE_FEATURES: tuple[str, ...] = (
    "runs_needed",
    "balls_left",
    "wickets_in_hand",
    "target",
    "required_run_rate",
    "current_run_rate",
    "rate_gap",
    "recent_run_rate",
    "projected_margin",
)

# +1: win probability may only rise with the feature; -1: only fall; 0: free.
CHASE_MONOTONE: dict[str, int] = {
    "runs_needed": -1,
    "balls_left": 1,
    "wickets_in_hand": 1,
    "required_run_rate": -1,
}

STATE_COLUMNS: tuple[str, ...] = ("match_id", "innings", "batting_team", "bowling_team", "over", "ball_in_over")


def _phase(balls: np.ndarray) -> np.ndarray:
    return np.select([balls < 36, balls < 90], [0, 1], default=2)


def smoothed_rate(runs: np.ndarray, balls: np.ndarray) -> np.ndarray:
    """Runs per over, shrunk towards ``PRIOR_RATE`` by ``PRIOR_BALLS`` pseudo-balls.

    A raw rate after one ball (a six = 36 per over) makes projections explode;
    the prior keeps early-innings rates sensible and fades out as balls accrue.
    """
    runs = np.asarray(runs, dtype=float)
    balls = np.asarray(balls, dtype=float)
    return (runs + PRIOR_RATE / 6.0 * PRIOR_BALLS) * 6.0 / (balls + PRIOR_BALLS)


def innings_state(balls: pd.DataFrame) -> pd.DataFrame:
    """Cumulative state after every delivery of every innings.

    Adds ``runs``, ``wickets`` and ``balls`` (legal balls bowled so far), the
    runs and legal balls of the last ``RECENT_BALLS`` legal balls, and the
    innings ``final_total``. Rows keep the order in which they were bowled.
    """
    df = validate_balls(balls)
    keys = ["match_id", "innings"]
    df = df.sort_values(keys, kind="stable").reset_index(drop=True)
    grouped = df.groupby(keys, sort=False)
    out = df.loc[:, list(STATE_COLUMNS) + ["winner"]].copy()
    out["runs"] = grouped["runs_total"].cumsum().to_numpy()
    out["wickets"] = np.minimum(grouped["wickets"].cumsum().to_numpy(), MAX_WICKETS)
    legal = df["is_legal"].astype("int64")
    out["balls"] = legal.groupby([df["match_id"], df["innings"]], sort=False).cumsum().to_numpy()

    group_id = grouped.ngroup().to_numpy()
    offset = group_id.astype("int64") * 10_000
    global_balls = out["balls"].to_numpy() + offset
    runs = out["runs"].to_numpy()
    j = np.searchsorted(global_balls, global_balls - RECENT_BALLS, side="right") - 1
    first_row = np.r_[0, np.flatnonzero(np.diff(group_id)) + 1]
    group_start = first_row[group_id]
    has_prior = j >= group_start
    out["recent_runs"] = np.where(has_prior, runs - runs[np.maximum(j, 0)], runs)
    out["recent_balls"] = np.minimum(out["balls"].to_numpy(), RECENT_BALLS)
    out["final_total"] = out.groupby(keys, sort=False)["runs"].transform("last")
    return out


def _common(state: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=state.index)
    balls = state["balls"].to_numpy()
    out["wickets_in_hand"] = MAX_WICKETS - state["wickets"].to_numpy()
    out["balls_left"] = BALLS_PER_INNINGS - balls
    out["current_run_rate"] = smoothed_rate(state["runs"].to_numpy(), balls)
    out["recent_run_rate"] = smoothed_rate(state["recent_runs"].to_numpy(), state["recent_balls"].to_numpy())
    return out


def first_innings_features(state: pd.DataFrame) -> pd.DataFrame:
    """Score-model features from a frame with runs, wickets, balls, recent_runs, recent_balls."""
    out = _common(state)
    out["runs"] = state["runs"].to_numpy()
    out["wickets"] = state["wickets"].to_numpy()
    out["balls"] = state["balls"].to_numpy()
    out["phase"] = _phase(state["balls"].to_numpy())
    return out.loc[:, list(FIRST_INNINGS_FEATURES)]


def chase_features(state: pd.DataFrame) -> pd.DataFrame:
    """Chase-model features from a frame with runs, wickets, balls, recent_runs, recent_balls, target."""
    out = _common(state)
    runs = state["runs"].to_numpy()
    target = state["target"].to_numpy()
    balls_left = out["balls_left"].to_numpy()
    runs_needed = np.maximum(target - runs, 0)
    out["runs_needed"] = runs_needed
    out["target"] = target
    rrr = np.where(runs_needed > 0, runs_needed * 6.0 / np.maximum(balls_left, 1), 0.0)
    out["required_run_rate"] = np.minimum(rrr, MAX_RATE)
    out["rate_gap"] = out["required_run_rate"] - out["current_run_rate"]
    out["projected_margin"] = runs + out["current_run_rate"].to_numpy() * balls_left / 6.0 - target
    return out.loc[:, list(CHASE_FEATURES)]


def completed_match_ids(balls: pd.DataFrame) -> np.ndarray:
    """Matches with both innings and a winner (ties and no-results dropped)."""
    has_both = balls.groupby("match_id")["innings"].nunique() == 2
    has_winner = balls.groupby("match_id")["winner"].first() != ""
    ok = has_both & has_winner
    return ok[ok].index.to_numpy()


def first_innings_frame(balls: pd.DataFrame, state: pd.DataFrame | None = None) -> pd.DataFrame:
    """Score-model rows: identifiers, features and ``final_total`` for every first-innings ball."""
    state = innings_state(balls) if state is None else state
    ids = set(balls.groupby("match_id")["innings"].nunique().loc[lambda s: s == 2].index)
    first = state[(state["innings"] == 1) & state["match_id"].isin(ids)]
    feats = first_innings_features(first)
    frame = pd.concat([first.loc[:, list(STATE_COLUMNS)], feats, first[["final_total"]]], axis=1)
    return frame.reset_index(drop=True)


def _chase_start_rows(second: pd.DataFrame) -> pd.DataFrame:
    """One 'before the first ball' row per chase (0/0 after 0 balls), marked ball_in_over = 0."""
    start = second.groupby("match_id", sort=False).head(1).copy()
    start["over"] = 0
    start["ball_in_over"] = 0
    for col in ("runs", "wickets", "balls", "recent_runs", "recent_balls"):
        start[col] = 0
    return start


def chase_frame(
    balls: pd.DataFrame,
    state: pd.DataFrame | None = None,
    include_start: bool = True,
) -> pd.DataFrame:
    """Chase-model rows: identifiers, features and ``won`` for every second-innings ball.

    With ``include_start`` each chase also gets a row for the state before its
    first ball, so the model is trained on the exact state used to turn a
    projected first-innings total into a win probability.
    """
    state = innings_state(balls) if state is None else state
    completed = set(completed_match_ids(balls))
    totals = state[state["innings"] == 1].groupby("match_id")["final_total"].first()
    second = state[(state["innings"] == 2) & state["match_id"].isin(completed)].copy()
    if include_start and not second.empty:
        start = _chase_start_rows(second)
        second = pd.concat([start, second]).sort_values("match_id", kind="stable")
    second["target"] = second["match_id"].map(totals).to_numpy() + 1
    feats = chase_features(second)
    frame = pd.concat([second.loc[:, list(STATE_COLUMNS)], feats], axis=1)
    frame["won"] = (second["winner"] == second["batting_team"]).astype("int64").to_numpy()
    return frame.reset_index(drop=True)
