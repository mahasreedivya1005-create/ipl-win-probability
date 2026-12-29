"""Streamlit replay dashboard: `streamlit run app.py` after `iplwp simulate` and `iplwp train`."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from iplwp.models import WinProbabilityModel
from iplwp.replay import biggest_swings, match_timeline
from iplwp.schema import read_balls

st.set_page_config(page_title="T20 win probability replay", layout="wide")


@st.cache_data
def load_balls(path: str) -> pd.DataFrame:
    return read_balls(path)


@st.cache_resource
def load_model(path: str) -> WinProbabilityModel:
    return WinProbabilityModel.load(path)


st.sidebar.header("Inputs")
data_path = st.sidebar.text_input("Ball table", "data/simulated.csv.gz")
model_dir = st.sidebar.text_input("Model directory", "models")
if not Path(data_path).exists() or not Path(model_dir, "meta.json").exists():
    st.error("Run `iplwp simulate` and `iplwp train` first (or point the sidebar at your own files).")
    st.stop()

balls = load_balls(data_path)
model = load_model(model_dir)
held = model.meta.get("holdout_match_ids", [])
only_held = st.sidebar.checkbox("Only matches the model never saw", value=bool(held))
choices = held if only_held and held else sorted(balls["match_id"].unique())
firsts = balls.drop_duplicates("match_id").set_index("match_id")


def label(match_id: str) -> str:
    row = firsts.loc[match_id]
    return f"{match_id}: {row.batting_team} vs {row.bowling_team}"


match_id = st.sidebar.selectbox("Match", choices, format_func=label)
timeline = match_timeline(balls, model, match_id)
teams = timeline.groupby("innings")["batting_team"].first()
winner = firsts.loc[match_id, "winner"] or "tie / no result"
scores = timeline.groupby("innings").last()

st.title("Ball-by-ball win probability")
cols = st.columns(3)
cols[0].metric(f"{teams[1]} (batting first)", f"{scores.loc[1, 'runs']}/{scores.loc[1, 'wickets']}")
cols[1].metric(teams[2], f"{scores.loc[2, 'runs']}/{scores.loc[2, 'wickets']}")
cols[2].metric("Winner", winner)

fig, ax = plt.subplots(figsize=(11, 4))
x = timeline["delivery"]
ax.plot(x, timeline["p_bat_first_win"], color="#1f5fa8", linewidth=1.8)
ax.axhline(0.5, color="#999999", linewidth=0.8, linestyle="--")
boundary = timeline.index[timeline["innings"] == 2][0]
ax.axvline(boundary - 0.5, color="#555555", linewidth=0.8)
wk = timeline["event"] == "W"
ax.scatter(x[wk], timeline.loc[wk, "p_bat_first_win"], color="#c0392b", s=18, zorder=3, label="wicket")
ax.set_ylim(0, 1)
ax.set_xlabel("delivery (innings break marked)")
ax.set_ylabel(f"P({teams[1]} wins)")
ax.legend(loc="upper right", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
st.pyplot(fig)

if match_id not in held:
    st.warning("This match was in the training set, so the curve is optimistic. Tick the sidebar box for held-out matches.")

st.subheader("Biggest swings")
st.dataframe(biggest_swings(timeline, n=8), hide_index=True)
