import json

import numpy as np
import pytest
from typer.testing import CliRunner

from iplwp.cli import app
from iplwp.replay import SPARK_CHARS, biggest_swings, match_timeline, over_summary, sparkline


def test_sparkline_levels_and_width():
    assert sparkline([0.0, 0.5, 1.0]) == SPARK_CHARS[0] + SPARK_CHARS[4] + SPARK_CHARS[-1]
    assert len(sparkline(np.linspace(0, 1, 200), width=50)) == 50
    assert sparkline([]) == ""


def test_timeline_covers_every_delivery_and_ends_on_the_result(trained, sim_balls):
    for match_id in ("sim-00001", "sim-00002", "sim-00003"):
        match = sim_balls[sim_balls["match_id"] == match_id]
        tl = match_timeline(sim_balls, trained, match_id)
        assert len(tl) == len(match)
        assert tl["p_bat_first_win"].between(0, 1).all()
        winner = match["winner"].iloc[0]
        bat_first = match["batting_team"].iloc[0]
        final = tl["p_bat_first_win"].iloc[-1]
        if winner:
            assert final == (1.0 if winner == bat_first else 0.0)
        summary = over_summary(tl)
        assert summary.groupby("innings").size().max() <= 20
        assert len(biggest_swings(tl, n=3)) == 3


def test_unknown_match_raises(trained, sim_balls):
    with pytest.raises(KeyError):
        match_timeline(sim_balls, trained, "nope")


def test_cli_end_to_end(tmp_path):
    runner = CliRunner()
    data = str(tmp_path / "balls.csv.gz")
    models = str(tmp_path / "models")
    report = str(tmp_path / "eval.json")
    r = runner.invoke(app, ["simulate", "--matches", "60", "--seed", "1", "--out", data])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["train", "--data", data, "--model-dir", models, "--n-estimators", "30"])
    assert r.exit_code == 0, r.output
    held = json.loads((tmp_path / "models" / "meta.json").read_text())["holdout_match_ids"]
    assert held
    r = runner.invoke(app, ["evaluate", "--data", data, "--folds", "3", "--n-estimators", "30", "--report", report])
    assert r.exit_code == 0, r.output
    assert [x["split"] for x in json.loads(open(report).read())] == ["match", "ball"]
    r = runner.invoke(app, ["replay", held[0], "--data", data, "--model-dir", models])
    assert r.exit_code == 0, r.output
    assert "held-out match" in r.output
    r = runner.invoke(app, ["matches", "--data", data, "--model-dir", models])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["replay", "sim-99999", "--data", data, "--model-dir", models])
    assert r.exit_code != 0
