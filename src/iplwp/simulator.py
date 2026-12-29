"""Seeded synthetic T20 match simulator.

Each legal ball is drawn from a categorical distribution over
{0, 1, 2, 3, 4, 6, wicket}. The base distribution depends on the phase
(powerplay, middle overs, death) and is tilted by:

* batting strength vs bowling strength of the two teams (plus per-match form),
* wickets lost (lower-order batters are weaker; a side that is several down
  with many balls left plays more conservatively),
* chase pressure in the second innings (a high required rate raises both the
  boundary rate and the wicket rate).

Wides, no-balls and leg-byes are added on top. The output has exactly the
schema in :mod:`iplwp.schema`, so every downstream step works the same on
simulated and real (Cricsheet) data.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from iplwp.schema import BALL_COLUMNS, BALLS_PER_INNINGS, MAX_WICKETS, validate_balls

OUTCOMES: tuple[int, ...] = (0, 1, 2, 3, 4, 6, -1)
WICKET = -1

BASE_PROBS: dict[int, tuple[float, ...]] = {
    0: (0.42, 0.30, 0.060, 0.005, 0.130, 0.035, 0.050),
    1: (0.32, 0.42, 0.085, 0.005, 0.095, 0.045, 0.030),
    2: (0.28, 0.34, 0.090, 0.005, 0.130, 0.075, 0.080),
}

TEAM_NAMES: tuple[str, ...] = (
    "Harbour Hawks",
    "Desert Falcons",
    "River Rhinos",
    "Coastal Cyclones",
    "Hill Tigers",
    "Plains Panthers",
    "Valley Vipers",
    "Metro Mavericks",
    "Lake Lions",
    "Forest Foxes",
)

VENUES: tuple[str, ...] = ("North Oval", "Bay Stadium", "Ridge Ground", "Central Park Arena", "Old Pavilion")


@dataclass(frozen=True)
class Team:
    name: str
    batting: float
    bowling: float


@dataclass(frozen=True)
class SimConfig:
    wide_rate: float = 0.035
    noball_rate: float = 0.004
    legbye_rate: float = 0.04
    strength_sd: float = 0.15
    form_sd: float = 0.06


def phase_of_over(over: int) -> int:
    """0 = powerplay (overs 1-6), 1 = middle (7-15), 2 = death (16-20)."""
    if over < 6:
        return 0
    if over < 15:
        return 1
    return 2


def outcome_probabilities(
    phase: int,
    wickets_lost: int,
    balls_left: int,
    skill: float = 0.0,
    aggression: float = 0.0,
) -> list[float]:
    """Probabilities for ``OUTCOMES`` on the next legal ball.

    ``skill`` > 0 means the batting side is stronger than the bowling side:
    more boundaries and fewer wickets. ``aggression`` > 0 means the batters
    are taking more risk: more boundaries *and* more wickets, fewer dots.
    """
    if phase not in BASE_PROBS:
        raise ValueError(f"phase must be 0, 1 or 2, got {phase}")
    skill = skill - 0.18 * max(0, wickets_lost - 5)
    if wickets_lost >= 6 and balls_left > 30:
        aggression -= 0.35
    if phase == 2 and wickets_lost <= 4:
        aggression += 0.2
    weights = list(BASE_PROBS[phase])
    weights[0] *= math.exp(-0.5 * aggression - 0.3 * skill)
    for i in (4, 5):
        weights[i] *= math.exp(aggression + skill)
    weights[6] *= math.exp(0.8 * aggression - skill)
    total = sum(weights)
    return [w / total for w in weights]


def make_teams(rng: random.Random, sd: float = 0.15) -> list[Team]:
    return [Team(name, rng.gauss(0.0, sd), rng.gauss(0.0, sd)) for name in TEAM_NAMES]


def _draw(rng: random.Random, probs: list[float]) -> int:
    u = rng.random()
    acc = 0.0
    for outcome, p in zip(OUTCOMES, probs):
        acc += p
        if u < acc:
            return outcome
    return OUTCOMES[-1]


def _chase_aggression(runs_needed: int, balls_left: int) -> float:
    if balls_left <= 0:
        return 0.0
    required_rate = runs_needed * 6.0 / balls_left
    return max(-0.6, min(1.0, (required_rate - 8.5) / 4.0))


def _play_innings(
    rng: random.Random,
    cfg: SimConfig,
    skill: float,
    target: int | None,
) -> tuple[list[tuple[int, int, int, int, int, bool]], int]:
    """Simulate one innings.

    Returns rows of (over, ball_in_over, runs_batter, runs_extras, wickets, is_legal)
    and the innings total.
    """
    rows: list[tuple[int, int, int, int, int, bool]] = []
    runs = wickets = legal = 0
    over = 0
    while over < BALLS_PER_INNINGS // 6 and wickets < MAX_WICKETS:
        ball_in_over = 0
        legal_in_over = 0
        while legal_in_over < 6 and wickets < MAX_WICKETS:
            if target is not None and runs >= target:
                break
            ball_in_over += 1
            u = rng.random()
            if u < cfg.wide_rate:
                rows.append((over, ball_in_over, 0, 1, 0, False))
                runs += 1
                continue
            balls_left = BALLS_PER_INNINGS - legal
            aggression = _chase_aggression(target - runs, balls_left) if target is not None else 0.0
            probs = outcome_probabilities(phase_of_over(over), wickets, balls_left, skill, aggression)
            outcome = _draw(rng, probs)
            if u < cfg.wide_rate + cfg.noball_rate:
                bat = 0 if outcome == WICKET else outcome
                rows.append((over, ball_in_over, bat, 1, 0, False))
                runs += bat + 1
                continue
            legal += 1
            legal_in_over += 1
            if outcome == WICKET:
                wickets += 1
                rows.append((over, ball_in_over, 0, 0, 1, True))
            elif outcome == 0 and rng.random() < cfg.legbye_rate:
                rows.append((over, ball_in_over, 0, 1, 0, True))
                runs += 1
            else:
                rows.append((over, ball_in_over, outcome, 0, 0, True))
                runs += outcome
        if target is not None and runs >= target:
            break
        over += 1
    return rows, runs


def simulate_matches(
    n_matches: int = 1000,
    seed: int = 0,
    config: SimConfig | None = None,
) -> pd.DataFrame:
    """Simulate ``n_matches`` complete T20 matches and return the tidy ball table."""
    if n_matches < 1:
        raise ValueError("n_matches must be >= 1")
    cfg = config or SimConfig()
    rng = random.Random(seed)
    teams = make_teams(rng, cfg.strength_sd)
    start = date(2026, 3, 20)
    records: list[tuple] = []
    for m in range(n_matches):
        home, away = rng.sample(teams, 2)
        bat_first, bat_second = (home, away) if rng.random() < 0.5 else (away, home)
        venue = rng.choice(VENUES)
        form1, form2 = rng.gauss(0.0, cfg.form_sd), rng.gauss(0.0, cfg.form_sd)
        skill1 = bat_first.batting - bat_second.bowling + form1 - form2
        skill2 = bat_second.batting - bat_first.bowling + form2 - form1
        rows1, total1 = _play_innings(rng, cfg, skill1, target=None)
        rows2, total2 = _play_innings(rng, cfg, skill2, target=total1 + 1)
        if total2 > total1:
            winner = bat_second.name
        elif total2 < total1:
            winner = bat_first.name
        else:
            winner = ""
        match_id = f"sim-{m:05d}"
        day = (start + timedelta(days=m // 2)).isoformat()
        for innings, rows, bat, bowl in ((1, rows1, bat_first, bat_second), (2, rows2, bat_second, bat_first)):
            for over, ball, rb, rx, wk, legal in rows:
                records.append(
                    (match_id, day, venue, innings, bat.name, bowl.name, over, ball, rb, rx, rb + rx, wk, legal, winner)
                )
    return validate_balls(pd.DataFrame.from_records(records, columns=list(BALL_COLUMNS)))
