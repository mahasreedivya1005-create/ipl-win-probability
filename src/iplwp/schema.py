"""The tidy ball-by-ball table shared by the simulator and the Cricsheet loader.

One row per delivery, in the order the deliveries were bowled.

| column        | type | meaning                                                     |
|---------------|------|-------------------------------------------------------------|
| match_id      | str  | unique match key                                            |
| date          | str  | ISO date of the match                                       |
| venue         | str  | ground name                                                 |
| innings       | int  | 1 (batting first) or 2 (chasing)                            |
| batting_team  | str  |                                                             |
| bowling_team  | str  |                                                             |
| over          | int  | 0-based over number                                         |
| ball_in_over  | int  | 1-based delivery number within the over, extras included    |
| runs_batter   | int  | runs off the bat                                            |
| runs_extras   | int  | wides, no-balls, byes, leg-byes                             |
| runs_total    | int  | runs_batter + runs_extras                                   |
| wickets       | int  | dismissals on this delivery (retired hurt excluded)         |
| is_legal      | bool | False for wides and no-balls (they do not use up a ball)    |
| winner        | str  | winning team, or "" for a tie / no result                   |
"""

from __future__ import annotations

import pandas as pd

BALL_COLUMNS: tuple[str, ...] = (
    "match_id",
    "date",
    "venue",
    "innings",
    "batting_team",
    "bowling_team",
    "over",
    "ball_in_over",
    "runs_batter",
    "runs_extras",
    "runs_total",
    "wickets",
    "is_legal",
    "winner",
)

BALLS_PER_INNINGS = 120
MAX_WICKETS = 10


def validate_balls(df: pd.DataFrame) -> pd.DataFrame:
    """Check that ``df`` has the tidy schema and return it with canonical dtypes."""
    missing = [c for c in BALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"ball table is missing columns: {missing}")
    out = df.loc[:, list(BALL_COLUMNS)].copy()
    for col in ("match_id", "date", "venue", "batting_team", "bowling_team"):
        out[col] = out[col].astype(str)
    out["winner"] = out["winner"].fillna("").astype(str)
    for col in ("innings", "over", "ball_in_over", "runs_batter", "runs_extras", "runs_total", "wickets"):
        out[col] = out[col].astype("int64")
    out["is_legal"] = out["is_legal"].astype(bool)
    bad = out.loc[~out["innings"].isin([1, 2]), "innings"].unique()
    if len(bad):
        raise ValueError(f"innings must be 1 or 2, found {sorted(bad)}")
    if (out["runs_total"] != out["runs_batter"] + out["runs_extras"]).any():
        raise ValueError("runs_total must equal runs_batter + runs_extras")
    return out


def read_balls(path: str) -> pd.DataFrame:
    """Read a ball table written by ``write_balls`` (CSV, optionally gzipped)."""
    return validate_balls(pd.read_csv(path, keep_default_na=False, dtype={"match_id": str, "date": str}))


def write_balls(df: pd.DataFrame, path: str) -> None:
    validate_balls(df).to_csv(path, index=False)
