"""Cross-validated evaluation with match-level folds, plus the ball-level leak demo.

Balls from the same match are highly correlated: they share the target, the
outcome label and most of the state. A ball-level random split puts
neighbouring balls of the same match in train and test, so the model can
memorise match outcomes and the score looks better than it will be on a new
match. ``split="match"`` (whole matches assigned to folds) is the honest setting;
``split="ball"`` exists only to measure how much the leak inflates the score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from iplwp.features import CHASE_FEATURES, chase_frame, first_innings_frame, innings_state
from iplwp.models import BASELINE_FEATURES, ModelConfig, fit_baseline, naive_projection, train

Split = Literal["match", "ball"]


def classification_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
    }


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2)))}


def calibration_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Reliability bins of equal width on [0, 1]: count, mean prediction, observed win rate."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        rows.append(
            {
                "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
                "n": n,
                "mean_pred": float(p[mask].mean()) if n else float("nan"),
                "observed": float(y[mask].mean()) if n else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def assign_folds(match_ids: np.ndarray, n_splits: int, split: Split, seed: int = 0) -> np.ndarray:
    """Fold number for every row.

    ``match``: every match gets one fold, so all of its balls (in either frame)
    land on the same side of every split. ``ball``: each row is assigned
    independently, which is the leaky setting.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    rng = np.random.default_rng(seed)
    match_ids = np.asarray(match_ids)
    if split == "match":
        unique = np.unique(match_ids)
        if len(unique) < n_splits:
            raise ValueError(f"need at least {n_splits} matches for {n_splits}-fold CV, got {len(unique)}")
        fold_of = dict(zip(unique[rng.permutation(len(unique))], np.arange(len(unique)) % n_splits))
        return np.array([fold_of[m] for m in match_ids], dtype=int)
    if split == "ball":
        return rng.permutation(np.arange(len(match_ids)) % n_splits)
    raise ValueError(f"split must be 'match' or 'ball', got {split!r}")


@dataclass
class SplitResult:
    split: str
    chase: dict[str, float]
    baseline: dict[str, float]
    score: dict[str, float]
    score_baseline: dict[str, float]
    first_innings: dict[str, float]
    calibration: pd.DataFrame = field(repr=False)
    first_calibration: pd.DataFrame = field(repr=False)
    n_chase_rows: int = 0
    n_first_rows: int = 0
    n_matches: int = 0

    def to_dict(self) -> dict:
        return {
            "split": self.split,
            "n_matches": self.n_matches,
            "n_chase_rows": self.n_chase_rows,
            "n_first_rows": self.n_first_rows,
            "chase_model": self.chase,
            "chase_baseline": self.baseline,
            "score_model": self.score,
            "score_baseline": self.score_baseline,
            "first_innings_win_prob": self.first_innings,
            "calibration": self.calibration.to_dict(orient="records"),
            "first_innings_calibration": self.first_calibration.to_dict(orient="records"),
        }


def cross_validate(
    balls: pd.DataFrame,
    n_splits: int = 5,
    split: Split = "match",
    config: ModelConfig = ModelConfig(),
    seed: int = 0,
) -> SplitResult:
    """Out-of-fold metrics for the full pipeline and its baselines.

    In each fold both models are trained on the training rows only, then used
    for (a) chase win probability, (b) first-innings final score and (c) the
    batting-first side's win probability during the first innings, which
    chains the two models.
    """
    state = innings_state(balls)
    chase = chase_frame(balls, state)
    first = first_innings_frame(balls, state)
    completed = set(chase["match_id"])
    first = first[first["match_id"].isin(completed)].reset_index(drop=True)
    if not completed:
        raise ValueError("no completed matches to evaluate")

    all_ids = np.concatenate([chase["match_id"].to_numpy(), first["match_id"].to_numpy()])
    folds = assign_folds(all_ids, n_splits, split, seed)
    chase_fold, first_fold = folds[: len(chase)], folds[len(chase) :]

    p_model = np.zeros(len(chase))
    p_base = np.zeros(len(chase))
    pred_total = np.zeros(len(first))
    p_first = np.zeros(len(first))
    for k in range(n_splits):
        c_tr, c_te = chase_fold != k, chase_fold == k
        f_tr, f_te = first_fold != k, first_fold == k
        model = train(first[f_tr], chase[c_tr], config)
        p_model[c_te] = model.chase_model.predict_proba(chase.loc[c_te, list(CHASE_FEATURES)])[:, 1]
        base = fit_baseline(chase[c_tr])
        p_base[c_te] = base.predict_proba(chase.loc[c_te, list(BASELINE_FEATURES)])[:, 1]
        pred_total[f_te] = model.predict_final_total(first[f_te])
        p_first[f_te] = model.first_innings_win_prob(first[f_te])

    y = chase["won"].to_numpy()
    total = first["final_total"].to_numpy()
    winners = balls.groupby("match_id")["winner"].first()
    y_first = (first["match_id"].map(winners) == first["batting_team"]).astype(int).to_numpy()
    return SplitResult(
        split=split,
        chase=classification_metrics(y, p_model),
        baseline=classification_metrics(y, p_base),
        score=regression_metrics(total, pred_total),
        score_baseline=regression_metrics(total, naive_projection(first)),
        first_innings=classification_metrics(y_first, p_first),
        calibration=calibration_table(y, p_model),
        first_calibration=calibration_table(y_first, p_first),
        n_chase_rows=len(chase),
        n_first_rows=len(first),
        n_matches=len(completed),
    )
