"""The two XGBoost models and the logistic baseline.

* ``score model``: first-innings final total from the current state (regression).
* ``chase model``: P(chasing side wins) from the current chase state (classification),
  with monotone constraints on runs needed, balls left, wickets in hand and the
  required rate.

During the first innings the batting-first side's win probability is derived
by combining the two: the projected total (plus an empirical residual
distribution for the current stage of the innings) is turned into a target, and
the chase model's probability at the start of that chase is averaged over the
residual quantiles. The start-of-chase curve is made non-increasing in the
target with isotonic regression (a running minimum would bias it low).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from iplwp.features import CHASE_FEATURES, CHASE_MONOTONE, FIRST_INNINGS_FEATURES, chase_features
from iplwp.schema import BALLS_PER_INNINGS, MAX_WICKETS

BASELINE_FEATURES: tuple[str, ...] = ("runs_needed", "balls_left")
MAX_TARGET = 400
RESIDUAL_BIN_BALLS = 10
N_RESIDUAL_BINS = BALLS_PER_INNINGS // RESIDUAL_BIN_BALLS
QUANTILES = np.linspace(0.025, 0.975, 39)


@dataclass(frozen=True)
class ModelConfig:
    n_estimators: int = 300
    max_depth: int = 4
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 5.0
    monotone: bool = True
    n_jobs: int = 2
    seed: int = 0

    def xgb_params(self) -> dict:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "min_child_weight": self.min_child_weight,
            "tree_method": "hist",
            "n_jobs": self.n_jobs,
            "random_state": self.seed,
        }


def fit_score_model(frame: pd.DataFrame, config: ModelConfig = ModelConfig()) -> XGBRegressor:
    model = XGBRegressor(objective="reg:squarederror", **config.xgb_params())
    model.fit(frame.loc[:, list(FIRST_INNINGS_FEATURES)], frame["final_total"])
    return model


def fit_chase_model(frame: pd.DataFrame, config: ModelConfig = ModelConfig()) -> XGBClassifier:
    params = config.xgb_params()
    if config.monotone:
        params["monotone_constraints"] = tuple(CHASE_MONOTONE.get(f, 0) for f in CHASE_FEATURES)
    model = XGBClassifier(objective="binary:logistic", eval_metric="logloss", **params)
    model.fit(frame.loc[:, list(CHASE_FEATURES)], frame["won"])
    return model


def fit_baseline(frame: pd.DataFrame) -> Pipeline:
    """Logistic regression on runs needed and balls left only."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(frame.loc[:, list(BASELINE_FEATURES)], frame["won"])
    return model


def naive_projection(frame: pd.DataFrame) -> np.ndarray:
    """Current run rate carried to the end of the innings."""
    return frame["runs"].to_numpy() + frame["current_run_rate"].to_numpy() * frame["balls_left"].to_numpy() / 6.0


def _residual_bin(balls: np.ndarray) -> np.ndarray:
    return np.minimum(balls // RESIDUAL_BIN_BALLS, N_RESIDUAL_BINS - 1)


def residual_quantiles(balls: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    """Quantiles of (actual - predicted) final total per 10-ball stage, shape (bins, len(QUANTILES))."""
    bins = _residual_bin(balls)
    table = np.zeros((N_RESIDUAL_BINS, len(QUANTILES)))
    overall = np.quantile(residuals, QUANTILES) if len(residuals) else np.zeros(len(QUANTILES))
    for b in range(N_RESIDUAL_BINS):
        r = residuals[bins == b]
        table[b] = np.quantile(r, QUANTILES) if len(r) >= 20 else overall
    return table


def oof_score_residuals(frame: pd.DataFrame, config: ModelConfig, n_splits: int = 3) -> np.ndarray:
    """Out-of-fold residuals of the score model, split by match so no match is in both halves."""
    residuals = np.zeros(len(frame))
    groups = frame["match_id"].to_numpy()
    n_splits = min(n_splits, len(np.unique(groups)))
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(frame, groups=groups):
        model = fit_score_model(frame.iloc[train_idx], config)
        pred = model.predict(frame.iloc[test_idx].loc[:, list(FIRST_INNINGS_FEATURES)])
        residuals[test_idx] = frame["final_total"].to_numpy()[test_idx] - pred
    return residuals


def chase_start_state(targets: np.ndarray) -> pd.DataFrame:
    zeros = np.zeros(len(targets), dtype="int64")
    return pd.DataFrame(
        {"runs": zeros, "wickets": zeros, "balls": zeros, "recent_runs": zeros, "recent_balls": zeros, "target": targets}
    )


@dataclass
class WinProbabilityModel:
    score_model: XGBRegressor
    chase_model: XGBClassifier
    residual_table: np.ndarray
    start_table: np.ndarray = field(default_factory=lambda: np.zeros(0))
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.start_table.size == 0:
            self.start_table = self._build_start_table()

    def _build_start_table(self) -> np.ndarray:
        targets = np.arange(MAX_TARGET + 1)
        p = self.chase_win_prob(chase_features(chase_start_state(targets)))
        p[0] = 1.0
        iso = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0)
        return iso.fit_transform(targets, p)

    def predict_final_total(self, frame: pd.DataFrame) -> np.ndarray:
        pred = self.score_model.predict(frame.loc[:, list(FIRST_INNINGS_FEATURES)]).astype(float)
        return np.maximum(pred, frame["runs"].to_numpy())

    def chase_win_prob(self, frame: pd.DataFrame) -> np.ndarray:
        """P(chasing side wins) for each chase state."""
        p = self.chase_model.predict_proba(frame.loc[:, list(CHASE_FEATURES)])[:, 1]
        runs_needed = frame["runs_needed"].to_numpy()
        done = (frame["balls_left"].to_numpy() <= 0) | (frame["wickets_in_hand"].to_numpy() <= 0)
        p = np.where(runs_needed <= 0, 1.0, np.where(done, 0.0, p))
        return np.clip(p, 0.0, 1.0)

    def first_innings_win_prob(self, frame: pd.DataFrame) -> np.ndarray:
        """P(batting-first side wins) for each first-innings state."""
        runs = frame["runs"].to_numpy().astype(float)
        balls = frame["balls"].to_numpy()
        finished = (balls >= BALLS_PER_INNINGS) | (frame["wickets"].to_numpy() >= MAX_WICKETS)
        pred = self.predict_final_total(frame)
        totals = pred[:, None] + self.residual_table[_residual_bin(balls)]
        totals = np.maximum(totals, runs[:, None])
        totals = np.where(finished[:, None], runs[:, None], totals)
        targets = np.clip(np.rint(totals).astype(int) + 1, 1, MAX_TARGET)
        return 1.0 - self.start_table[targets].mean(axis=1)

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.score_model.save_model(d / "score_model.json")
        self.chase_model.save_model(d / "chase_model.json")
        np.save(d / "residual_table.npy", self.residual_table)
        (d / "meta.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> "WinProbabilityModel":
        d = Path(directory)
        required = ["score_model.json", "chase_model.json", "residual_table.npy", "meta.json"]
        missing = [name for name in required if not (d / name).exists()]
        if missing:
            raise FileNotFoundError(f"model directory {d} is missing {missing}; run `iplwp train` first")
        score = XGBRegressor()
        score.load_model(d / "score_model.json")
        chase = XGBClassifier()
        chase.load_model(d / "chase_model.json")
        meta = json.loads((d / "meta.json").read_text())
        return cls(score, chase, np.load(d / "residual_table.npy"), meta=meta)


def train(
    first: pd.DataFrame,
    chase: pd.DataFrame,
    config: ModelConfig = ModelConfig(),
    meta: dict | None = None,
) -> WinProbabilityModel:
    """Fit both models on the given frames (callers decide which matches go in)."""
    if first.empty or chase.empty:
        raise ValueError("need at least one completed match to train")
    residuals = oof_score_residuals(first, config)
    table = residual_quantiles(first["balls"].to_numpy(), residuals)
    info = {"config": asdict(config), **(meta or {})}
    return WinProbabilityModel(fit_score_model(first, config), fit_chase_model(chase, config), table, meta=info)
