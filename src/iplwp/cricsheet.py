"""Loader for Cricsheet ball-by-ball JSON (https://cricsheet.org/format/json/).

Download the IPL archive yourself (``ipl_json.zip`` from cricsheet.org) and
point the loader at the zip or at the extracted folder. The fields read are::

    {
      "info": {
        "dates": ["2023-04-01"],
        "teams": ["Team A", "Team B"],
        "venue": "Some Stadium",
        "overs": 20,
        "outcome": {"winner": "Team A", "by": {"runs": 12}}
                   | {"result": "tie", "eliminator": "Team B"}
                   | {"result": "no result"}
                   | {"winner": "...", "method": "D/L"}
      },
      "innings": [
        {
          "team": "Team A",
          "overs": [
            {"over": 0, "deliveries": [
              {"batter": "...", "bowler": "...",
               "runs": {"batter": 1, "extras": 1, "total": 2},
               "extras": {"wides": 1} | {"noballs": 1} | {"byes": 1} | {"legbyes": 1},
               "wickets": [{"player_out": "...", "kind": "caught"}]}
            ]}
          ],
          "target": {"overs": 20, "runs": 181},
          "super_over": true
        }
      ]
    }

Super-over innings are skipped. Wides and no-balls are not legal balls.
"retired hurt" / "retired not out" are not counted as wickets. Ties and
no-results get ``winner = ""`` and are excluded from training later. With
``skip_reduced=True`` (the default) matches decided by a rain rule or played
over fewer than 20 overs are skipped, because the state features assume a full
120-ball innings.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from iplwp.schema import BALL_COLUMNS, validate_balls

NOT_DISMISSALS = {"retired hurt", "retired not out"}


@dataclass
class LoadReport:
    loaded: int = 0
    skipped: dict[str, int] = field(default_factory=dict)

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


class SkipMatch(Exception):
    """Raised for a match that should not be used (reason in the message)."""


def parse_match(data: dict[str, Any], match_id: str, skip_reduced: bool = True) -> list[tuple]:
    """Rows of the tidy ball table for one Cricsheet match document."""
    info = data.get("info", {})
    outcome = info.get("outcome", {})
    teams = info.get("teams", [])
    if len(teams) != 2:
        raise SkipMatch("not two teams")
    if skip_reduced and (outcome.get("method") or info.get("overs", 20) != 20):
        raise SkipMatch("reduced overs / rain rule")
    innings_list = [inn for inn in data.get("innings", []) if not inn.get("super_over")]
    if not innings_list:
        raise SkipMatch("no deliveries")
    if skip_reduced and any(inn.get("target", {}).get("overs", 20) != 20 for inn in innings_list):
        raise SkipMatch("reduced overs / rain rule")
    if len(innings_list) > 2:
        raise SkipMatch("more than two innings")

    winner = outcome.get("winner", "") or ""
    day = (info.get("dates") or [""])[0]
    venue = info.get("venue", "")
    rows: list[tuple] = []
    for number, inn in enumerate(innings_list, start=1):
        bat = inn["team"]
        if bat not in teams:
            raise SkipMatch("unknown batting team")
        bowl = teams[1] if bat == teams[0] else teams[0]
        for over in inn.get("overs", []):
            for ball, d in enumerate(over.get("deliveries", []), start=1):
                runs = d.get("runs", {})
                extras = d.get("extras", {})
                rb = int(runs.get("batter", 0))
                rx = int(runs.get("extras", 0))
                wickets = sum(1 for w in d.get("wickets", []) if w.get("kind") not in NOT_DISMISSALS)
                legal = "wides" not in extras and "noballs" not in extras
                rows.append((match_id, day, venue, number, bat, bowl, int(over["over"]), ball, rb, rx, rb + rx, wickets, legal, winner))
    return rows


def _iter_documents(path: Path) -> Iterable[tuple[str, dict]]:
    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in sorted(zf.namelist()):
                if name.endswith(".json"):
                    yield Path(name).stem, json.loads(zf.read(name))
    elif path.is_file() and path.suffix == ".json":
        yield path.stem, json.loads(path.read_text())
    elif path.is_dir():
        for p in sorted(path.glob("*.json")):
            yield p.stem, json.loads(p.read_text())
    else:
        raise FileNotFoundError(f"{path} is not a .json file, a .zip archive or a directory of .json files")


def load_cricsheet(path: str | Path, skip_reduced: bool = True) -> tuple[pd.DataFrame, LoadReport]:
    """Load a Cricsheet JSON file, folder or zip into the tidy ball table."""
    report = LoadReport()
    rows: list[tuple] = []
    for match_id, doc in _iter_documents(Path(path)):
        if "innings" not in doc:
            report.skip("not a match file")
            continue
        try:
            rows.extend(parse_match(doc, match_id, skip_reduced))
            report.loaded += 1
        except SkipMatch as exc:
            report.skip(str(exc))
    df = pd.DataFrame.from_records(rows, columns=list(BALL_COLUMNS))
    return validate_balls(df), report
