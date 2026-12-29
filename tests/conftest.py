from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iplwp.features import chase_frame, first_innings_frame, innings_state  # noqa: E402
from iplwp.models import ModelConfig, WinProbabilityModel, train  # noqa: E402
from iplwp.schema import BALL_COLUMNS  # noqa: E402
from iplwp.simulator import simulate_matches  # noqa: E402

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def sim_balls() -> pd.DataFrame:
    return simulate_matches(300, seed=11)


@pytest.fixture(scope="session")
def trained(sim_balls: pd.DataFrame) -> WinProbabilityModel:
    state = innings_state(sim_balls)
    config = ModelConfig(n_estimators=120, seed=0)
    return train(first_innings_frame(sim_balls, state), chase_frame(sim_balls, state), config)


def make_balls(innings: dict[int, list[tuple]], winner: str = "B", match_id: str = "m1") -> pd.DataFrame:
    """Build a ball table from {innings: [(over, runs_batter, runs_extras, wickets, is_legal), ...]}.

    Team A bats first, team B second.
    """
    rows = []
    for inn, deliveries in innings.items():
        bat, bowl = ("A", "B") if inn == 1 else ("B", "A")
        counter: dict[int, int] = {}
        for over, rb, rx, wk, legal in deliveries:
            counter[over] = counter.get(over, 0) + 1
            rows.append((match_id, "2026-01-01", "V", inn, bat, bowl, over, counter[over], rb, rx, rb + rx, wk, legal, winner))
    return pd.DataFrame(rows, columns=list(BALL_COLUMNS))
