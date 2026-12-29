"""Command line interface: ``iplwp simulate | load-cricsheet | train | evaluate | replay | matches``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from iplwp.cricsheet import load_cricsheet
from iplwp.evaluate import SplitResult, cross_validate
from iplwp.features import chase_frame, first_innings_frame, innings_state
from iplwp.models import ModelConfig, WinProbabilityModel, train as train_models
from iplwp.replay import biggest_swings, match_timeline, over_summary, sparkline
from iplwp.schema import read_balls, write_balls
from iplwp.simulator import simulate_matches

app = typer.Typer(add_completion=False, help="Ball-by-ball T20 win probability.")
console = Console()

DEFAULT_DATA = "data/simulated.csv.gz"
DEFAULT_MODELS = "models"


def _load(data: str) -> pd.DataFrame:
    if not Path(data).exists():
        raise typer.BadParameter(f"{data} not found; run `iplwp simulate` or `iplwp load-cricsheet` first")
    return read_balls(data)


def _ensure_parent(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


@app.command()
def simulate(
    matches: int = typer.Option(1200, help="Number of matches to simulate."),
    seed: int = typer.Option(7, help="Random seed."),
    out: str = typer.Option(DEFAULT_DATA, help="Output CSV (gzip if it ends in .gz)."),
) -> None:
    """Simulate matches and write the tidy ball-by-ball table."""
    df = simulate_matches(matches, seed=seed)
    _ensure_parent(out)
    write_balls(df, out)
    totals = df[df["innings"] == 1].groupby("match_id")["runs_total"].sum()
    firsts = df.drop_duplicates("match_id")
    bat_first = (firsts["winner"] == firsts["batting_team"]).mean()
    ties = (firsts["winner"] == "").mean()
    console.print(
        f"wrote {len(df):,} deliveries from {matches} matches to {out}\n"
        f"first-innings total: mean {totals.mean():.1f}, sd {totals.std():.1f}; "
        f"batting first won {bat_first:.1%}, ties {ties:.1%}"
    )


@app.command("load-cricsheet")
def load_cricsheet_cmd(
    path: str = typer.Argument(..., help="Cricsheet .zip, folder of .json files, or one .json file."),
    out: str = typer.Option("data/cricsheet.csv.gz", help="Output CSV."),
    keep_reduced: bool = typer.Option(False, help="Keep rain-affected / reduced-overs matches."),
) -> None:
    """Convert Cricsheet ball-by-ball JSON into the tidy ball table."""
    df, report = load_cricsheet(path, skip_reduced=not keep_reduced)
    _ensure_parent(out)
    write_balls(df, out)
    console.print(f"loaded {report.loaded} matches ({len(df):,} deliveries) to {out}; skipped: {report.skipped or 'none'}")


@app.command()
def train(
    data: str = typer.Option(DEFAULT_DATA, help="Ball table CSV."),
    model_dir: str = typer.Option(DEFAULT_MODELS, help="Where to save the models."),
    holdout: float = typer.Option(0.2, help="Fraction of matches held out (never trained on) for replay."),
    seed: int = typer.Option(0, help="Seed for the holdout split and XGBoost."),
    n_estimators: int = typer.Option(300, help="Trees per model."),
) -> None:
    """Fit the score model and the chase model on all non-held-out matches."""
    if not 0.0 <= holdout < 1.0:
        raise typer.BadParameter("holdout must be in [0, 1)")
    balls = _load(data)
    state = innings_state(balls)
    first, chase = first_innings_frame(balls, state), chase_frame(balls, state)
    ids = np.sort(chase["match_id"].unique())
    rng = np.random.default_rng(seed)
    held = set(rng.choice(ids, size=int(round(holdout * len(ids))), replace=False)) if holdout else set()
    config = ModelConfig(n_estimators=n_estimators, seed=seed)
    meta = {"data": data, "n_train_matches": len(ids) - len(held), "holdout_match_ids": sorted(held)}
    model = train_models(first[~first["match_id"].isin(held)], chase[~chase["match_id"].isin(held)], config, meta)
    model.save(model_dir)
    console.print(
        f"trained on {meta['n_train_matches']} matches ({(~chase['match_id'].isin(held)).sum():,} chase states), "
        f"held out {len(held)}; saved to {model_dir}/"
    )


def _metrics_table(results: list[SplitResult]) -> Table:
    table = Table(title="Win probability (out-of-fold)")
    for col in ("split", "states", "model", "log loss", "Brier", "ROC-AUC"):
        table.add_column(col)
    for r in results:
        rows = (
            ("2nd innings", "XGBoost chase model", r.chase),
            ("2nd innings", "logistic(runs needed, balls left)", r.baseline),
            ("1st innings", "score model -> chase model", r.first_innings),
        )
        for states, name, m in rows:
            table.add_row(r.split, states, name, f"{m['log_loss']:.4f}", f"{m['brier']:.4f}", f"{m['roc_auc']:.4f}")
    return table


def _score_table(results: list[SplitResult]) -> Table:
    table = Table(title="First-innings final score (out-of-fold)")
    for col in ("split", "model", "MAE (runs)", "RMSE (runs)"):
        table.add_column(col)
    for r in results:
        for name, m in (("XGBoost", r.score), ("run-rate projection", r.score_baseline)):
            table.add_row(r.split, name, f"{m['mae']:.2f}", f"{m['rmse']:.2f}")
    return table


def _calibration_table(r: SplitResult) -> Table:
    table = Table(title=f"Calibration ({r.split}-level folds): mean predicted vs observed win rate")
    for col in ("bin", "chase n", "chase pred", "chase obs", "1st-inn n", "1st-inn pred", "1st-inn obs"):
        table.add_column(col)
    for c, f in zip(r.calibration.itertuples(index=False), r.first_calibration.itertuples(index=False)):
        table.add_row(
            c.bin, f"{c.n:,}", f"{c.mean_pred:.3f}", f"{c.observed:.3f}",
            f"{f.n:,}", f"{f.mean_pred:.3f}", f"{f.observed:.3f}",
        )
    return table


@app.command()
def evaluate(
    data: str = typer.Option(DEFAULT_DATA, help="Ball table CSV."),
    folds: int = typer.Option(5, help="Number of CV folds."),
    leak_demo: bool = typer.Option(True, help="Also run the leaky ball-level random split for comparison."),
    report: str = typer.Option("reports/evaluation.json", help="Where to write the JSON report."),
    seed: int = typer.Option(0, help="Seed for fold assignment and XGBoost."),
    n_estimators: int = typer.Option(300, help="Trees per model."),
) -> None:
    """Cross-validate with match-level folds (and optionally the leaky ball-level split)."""
    balls = _load(data)
    config = ModelConfig(n_estimators=n_estimators, seed=seed)
    results = [cross_validate(balls, folds, "match", config, seed)]
    if leak_demo:
        results.append(cross_validate(balls, folds, "ball", config, seed))
    honest = results[0]
    console.print(
        f"{honest.n_matches} completed matches, {honest.n_chase_rows:,} chase states, "
        f"{honest.n_first_rows:,} first-innings states, {folds}-fold CV"
    )
    console.print(_metrics_table(results))
    console.print(_score_table(results))
    console.print(_calibration_table(honest))
    if leak_demo:
        leak = results[1]
        console.print(
            f"Leak check: the ball-level split reports log loss {leak.chase['log_loss']:.4f} vs "
            f"{honest.chase['log_loss']:.4f} and ROC-AUC {leak.chase['roc_auc']:.4f} vs {honest.chase['roc_auc']:.4f} "
            "for the same model. Only the match-level numbers estimate performance on unseen matches."
        )
    _ensure_parent(report)
    Path(report).write_text(json.dumps([r.to_dict() for r in results], indent=2))
    console.print(f"report written to {report}")


@app.command()
def replay(
    match_id: str = typer.Argument(..., help="Match id, e.g. sim-00012."),
    data: str = typer.Option(DEFAULT_DATA, help="Ball table CSV."),
    model_dir: str = typer.Option(DEFAULT_MODELS, help="Trained model directory."),
    width: int = typer.Option(60, help="Sparkline width per innings."),
) -> None:
    """Print a match's win-probability path: sparkline, per-over table and biggest swings."""
    model = WinProbabilityModel.load(model_dir)
    balls = _load(data)
    try:
        tl = match_timeline(balls, model, match_id)
    except (KeyError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    held = set(model.meta.get("holdout_match_ids", []))
    teams = tl.groupby("innings")["batting_team"].first()
    winner = balls.loc[balls["match_id"] == match_id, "winner"].iloc[0] or "tie / no result"
    note = "held-out match" if match_id in held else "WARNING: this match was in the training set"
    console.print(f"[bold]{match_id}[/bold]: {teams[1]} (batting first) vs {teams[2]}; winner: {winner} ({note})")
    for inn in (1, 2):
        part = tl[tl["innings"] == inn]
        last = part.iloc[-1]
        console.print(
            f"innings {inn} {teams[inn]:<18} {int(last.runs)}/{int(last.wickets)}  "
            f"P({teams[1]} wins) {sparkline(part['p_bat_first_win'].to_numpy(), width)}"
        )
    table = Table(title=f"End of each over: P({teams[1]} wins)")
    for col in ("inn", "over", "score", "P(win)", ""):
        table.add_column(col)
    for row in over_summary(tl).itertuples(index=False):
        bar = "█" * int(round(row.p_bat_first_win * 20))
        table.add_row(str(row.innings), str(row.over + 1), f"{row.runs}/{row.wickets}", f"{row.p_bat_first_win:.2f}", bar)
    console.print(table)
    swings = Table(title="Biggest swings")
    for col in ("inn", "ball", "event", "score", "P(win)", "change"):
        swings.add_column(col)
    for row in biggest_swings(tl).itertuples(index=False):
        swings.add_row(
            str(row.innings), f"{row.over}.{row.ball_in_over}", row.event, f"{row.runs}/{row.wickets}",
            f"{row.p_bat_first_win:.2f}", f"{row.swing:+.2f}",
        )
    console.print(swings)


@app.command()
def matches(
    data: str = typer.Option(DEFAULT_DATA, help="Ball table CSV."),
    model_dir: str = typer.Option(DEFAULT_MODELS, help="Trained model directory."),
    limit: int = typer.Option(10, help="How many to list."),
) -> None:
    """List held-out matches (good candidates for `replay`)."""
    model = WinProbabilityModel.load(model_dir)
    balls = _load(data)
    held = model.meta.get("holdout_match_ids", [])[:limit]
    summary = balls[balls["match_id"].isin(held)].groupby(["match_id", "innings"])["runs_total"].sum().unstack()
    firsts = balls[balls["match_id"].isin(held)].drop_duplicates("match_id").set_index("match_id")
    table = Table(title="Held-out matches")
    for col in ("match_id", "batting first", "1st inns", "2nd inns", "winner"):
        table.add_column(col)
    for mid in held:
        table.add_row(mid, firsts.loc[mid, "batting_team"], str(summary.loc[mid, 1]), str(summary.loc[mid, 2]), firsts.loc[mid, "winner"])
    console.print(table)


if __name__ == "__main__":
    app()
