"""Ball-by-ball win probability for one match, as a table or a text sparkline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from iplwp.features import chase_features, first_innings_features, innings_state
from iplwp.models import WinProbabilityModel

SPARK_CHARS = "▁▂▃▄▅▆▇█"


def match_timeline(balls: pd.DataFrame, model: WinProbabilityModel, match_id: str) -> pd.DataFrame:
    """One row per delivery with the score and P(batting-first side wins) after it."""
    match = balls[balls["match_id"] == match_id]
    if match.empty:
        raise KeyError(f"match {match_id!r} not found")
    if match["innings"].nunique() != 2:
        raise ValueError(f"match {match_id!r} does not have two innings")
    state = innings_state(match)
    first = state[state["innings"] == 1]
    second = state[state["innings"] == 2].copy()
    second["target"] = int(first["runs"].iloc[-1]) + 1

    p1 = model.first_innings_win_prob(first_innings_features(first))
    p2 = 1.0 - model.chase_win_prob(chase_features(second))
    out = state.loc[:, ["innings", "batting_team", "over", "ball_in_over", "runs", "wickets", "balls"]].copy()
    out["delivery"] = np.arange(len(out))
    out["p_bat_first_win"] = np.concatenate([p1, p2])
    events = match.sort_values(["innings"], kind="stable").reset_index(drop=True)
    out["event"] = _events(events)
    return out.reset_index(drop=True)


def _events(match: pd.DataFrame) -> list[str]:
    labels = []
    for rb, rx, wk, legal in match[["runs_batter", "runs_extras", "wickets", "is_legal"]].itertuples(index=False):
        if wk:
            labels.append("W")
        elif not legal:
            labels.append(f"{rb + rx}x")
        elif rx:
            labels.append(f"{rx}lb")
        else:
            labels.append(str(rb) if rb else ".")
    return labels


def sparkline(values: np.ndarray | list[float], width: int | None = None) -> str:
    """Render probabilities in [0, 1] as block characters, optionally resampled to ``width``."""
    v = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
    if v.size == 0:
        return ""
    if width is not None and width > 0 and v.size > width:
        idx = np.linspace(0, v.size - 1, width).round().astype(int)
        v = v[idx]
    levels = np.minimum((v * len(SPARK_CHARS)).astype(int), len(SPARK_CHARS) - 1)
    return "".join(SPARK_CHARS[i] for i in levels)


def over_summary(timeline: pd.DataFrame) -> pd.DataFrame:
    """Score and win probability at the end of each over of each innings."""
    last = timeline.groupby(["innings", "over"], sort=False).tail(1)
    return last.loc[:, ["innings", "batting_team", "over", "runs", "wickets", "p_bat_first_win"]].reset_index(drop=True)


def biggest_swings(timeline: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Deliveries with the largest absolute change in win probability."""
    t = timeline.copy()
    t["swing"] = t["p_bat_first_win"].diff().fillna(0.0)
    order = t["swing"].abs().sort_values(ascending=False, kind="stable").index[:n]
    return t.loc[order, ["innings", "over", "ball_in_over", "event", "runs", "wickets", "p_bat_first_win", "swing"]]
