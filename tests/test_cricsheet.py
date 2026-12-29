import json
import zipfile

import pandas as pd
import pytest
from conftest import DATA_DIR

from iplwp.cricsheet import load_cricsheet
from iplwp.features import chase_frame

SAMPLE = DATA_DIR / "sample_match.json"


def test_sample_match_parses():
    df, report = load_cricsheet(SAMPLE)
    assert report.loaded == 1 and report.skipped == {}
    assert set(df["innings"]) == {1, 2}
    first = df[df["innings"] == 1]
    second = df[df["innings"] == 2]
    assert len(first) == 10 and len(second) == 7
    assert first["runs_total"].sum() == 17
    assert second["runs_total"].sum() == 20
    assert first["is_legal"].sum() == 8
    assert first["wickets"].sum() == 1
    assert first["batting_team"].iloc[0] == "Alpha XI" and first["bowling_team"].iloc[0] == "Beta XI"
    assert (df["winner"] == "Beta XI").all()
    assert df["match_id"].iloc[0] == "sample_match"
    assert df["date"].iloc[0] == "2024-04-05"


def test_sample_match_feeds_chase_features():
    df, _ = load_cricsheet(SAMPLE)
    frame = chase_frame(df)
    assert (frame["target"] == 18).all()
    assert (frame["won"] == 1).all()
    assert frame["runs_needed"].iloc[-1] == 0


def test_zip_and_directory_give_same_table(tmp_path):
    folder = tmp_path / "ipl"
    folder.mkdir()
    (folder / "sample_match.json").write_text(SAMPLE.read_text())
    (folder / "README.txt").write_text("not a match")
    archive = tmp_path / "ipl_json.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(SAMPLE, "sample_match.json")
        zf.writestr("README.txt", "not a match")
    from_dir, _ = load_cricsheet(folder)
    from_zip, _ = load_cricsheet(archive)
    pd.testing.assert_frame_equal(from_dir, from_zip)


def _variant(tmp_path, name, **outcome):
    doc = json.loads(SAMPLE.read_text())
    doc["info"]["outcome"] = outcome
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(doc))
    return path


def test_rain_affected_match_is_skipped_unless_kept(tmp_path):
    _variant(tmp_path, "dls", winner="Beta XI", by={"runs": 3}, method="D/L")
    df, report = load_cricsheet(tmp_path)
    assert df.empty and report.skipped == {"reduced overs / rain rule": 1}
    kept, _ = load_cricsheet(tmp_path, skip_reduced=False)
    assert kept["match_id"].nunique() == 1


def test_tie_has_empty_winner(tmp_path):
    path = _variant(tmp_path, "tie", result="tie", eliminator="Beta XI")
    df, _ = load_cricsheet(path)
    assert (df["winner"] == "").all()
    assert chase_frame(df).empty


def test_bad_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cricsheet(tmp_path / "missing.csv")
