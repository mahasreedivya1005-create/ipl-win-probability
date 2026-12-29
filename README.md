# ipl-win-probability

Ball-by-ball win probability for T20 cricket. One XGBoost model projects the
first-innings final score, a second gives the chasing side's chance of winning
from the live chase state, and the two are chained so every delivery of a match
gets a win probability. Evaluation splits by **match**, never by ball: balls from
one match share the target and the result, so a ball-level random split leaks
the answer and inflates every metric. The repo measures that leak instead of
just warning about it.

Everything runs offline on a bundled, seeded match simulator. A loader for the
public [Cricsheet](https://cricsheet.org) ball-by-ball JSON lets you run the same
pipeline on real IPL matches (you download the data yourself).

## Features

- **Seeded T20 simulator** that writes the same tidy ball table as the real-data
  loader. Run and wicket probabilities depend on the phase (powerplay, middle,
  death), wickets lost, batting vs bowling strength, per-match form and chase
  pressure. Wides, no-balls and leg-byes included.
- **Cricsheet loader** for a `.zip`, a folder or a single `.json`: skips
  super-over innings and rain-reduced matches, treats wides and no-balls as
  non-legal balls, and does not count "retired hurt" as a wicket.
- **Score model** (XGBoost regressor): final first-innings total from runs,
  wickets, balls bowled, current and last-30-ball run rate, and phase.
- **Chase model** (XGBoost classifier): P(chase wins) from runs needed, balls
  left, wickets in hand, target, required vs current run rate and projected
  margin, with **monotone constraints** (more wickets or balls never lowers the
  chaser's probability; more runs needed never raises it).
- **First-innings win probability** from both models: projected total plus an
  out-of-fold residual distribution for the current stage of the innings,
  pushed through the chase model's start-of-chase curve.
- **Leak-free evaluation**: whole matches are assigned to folds; out-of-fold
  log loss, Brier score, ROC-AUC and reliability tables, against a logistic
  baseline on runs needed and balls left. The same run repeats with a
  ball-level split so the leak shows up as a number.
- **Replay**: `iplwp replay MATCH_ID` prints sparklines, an over-by-over table
  and the biggest swings; `app.py` is a Streamlit dashboard of the same curve.

## Install

```bash
git clone https://github.com/mahasreedivya1005-create/ipl-win-probability.git && cd ipl-win-probability
python -m venv .venv && source .venv/bin/activate
pip install -e .            # CLI and models
pip install -e ".[app]"     # plus Streamlit and matplotlib for the dashboard
pip install pytest && pytest -q
```

Python 3.10+. CPU only.

## Quickstart (synthetic data, about 30 s in total)

```bash
iplwp simulate                 # 1,200 seeded matches -> data/simulated.csv.gz
iplwp train                    # fit both models on 80% of matches -> models/
iplwp evaluate                 # 5-fold match-level CV + ball-level leak check -> reports/evaluation.json
iplwp matches                  # list held-out matches
iplwp replay sim-00016         # replay one of them in the terminal
streamlit run app.py           # the dashboard
```

`train` holds out 20% of matches (`--holdout`) and records their ids, so
`replay` and the dashboard can show matches the model never saw; replaying a
training match prints a warning.

## Real data (Cricsheet IPL)

1. Download the IPL archive (`ipl_json.zip`) from <https://cricsheet.org/downloads/>.
2. Convert, then run the same commands with `--data`:

```bash
iplwp load-cricsheet ipl_json.zip --out data/ipl.csv.gz
iplwp train    --data data/ipl.csv.gz
iplwp evaluate --data data/ipl.csv.gz
iplwp replay <cricsheet-match-id> --data data/ipl.csv.gz
```

The loader reads `info.teams`, `info.dates`, `info.venue`, `info.overs`,
`info.outcome` (`winner`, `result`, `method`) and, per innings, `team`,
`super_over`, `target` and `overs[].deliveries[]` (`runs.batter`,
`runs.extras`, `extras.wides` / `extras.noballs`, `wickets[].kind`). The full
expected schema is documented in `src/iplwp/cricsheet.py`, and
`tests/data/sample_match.json` is a small hand-written example. Ties and no
results are kept in the table with an empty winner and left out of training.
I have not run the pipeline on the real archive in this repo (no network here),
so no real-data numbers are reported.

## Example output

All numbers below come from the bundled **synthetic simulator** (`iplwp simulate`
with the defaults: 1,200 matches, seed 7), not from real IPL data. Times are
wall-clock on a laptop CPU.

```text
$ iplwp simulate
wrote 281,460 deliveries from 1200 matches to data/simulated.csv.gz
first-innings total: mean 155.0, sd 32.2; batting first won 43.0%, ties 3.8%

$ iplwp train
trained on 924 matches (103,560 chase states), held out 231; saved to models/

$ iplwp evaluate          # about 21 s
1155 completed matches, 130,092 chase states, 141,348 first-innings states, 5-fold CV
                              Win probability (out-of-fold)
┏━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━┓
┃ split ┃ states      ┃ model                             ┃ log loss ┃ Brier  ┃ ROC-AUC ┃
┡━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━┩
│ match │ 2nd innings │ XGBoost chase model               │ 0.4294   │ 0.1398 │ 0.8781  │
│ match │ 2nd innings │ logistic(runs needed, balls left) │ 0.4812   │ 0.1582 │ 0.8455  │
│ match │ 1st innings │ score model -> chase model        │ 0.6040   │ 0.2082 │ 0.7324  │
│ ball  │ 2nd innings │ XGBoost chase model               │ 0.3571   │ 0.1161 │ 0.9163  │
│ ball  │ 2nd innings │ logistic(runs needed, balls left) │ 0.4800   │ 0.1578 │ 0.8461  │
│ ball  │ 1st innings │ score model -> chase model        │ 0.5994   │ 0.2069 │ 0.7350  │
└───────┴─────────────┴───────────────────────────────────┴──────────┴────────┴─────────┘
         First-innings final score (out-of-fold)
┏━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━┓
┃ split ┃ model               ┃ MAE (runs) ┃ RMSE (runs) ┃
┡━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━┩
│ match │ XGBoost             │ 14.80      │ 20.14       │
│ match │ run-rate projection │ 17.73      │ 24.18       │
│ ball  │ XGBoost             │ 14.50      │ 19.81       │
│ ball  │ run-rate projection │ 17.73      │ 24.18       │
└───────┴─────────────────────┴────────────┴─────────────┘
         Calibration (match-level folds): mean predicted vs observed win rate
┏━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┓
┃ bin     ┃ chase n ┃ chase pred ┃ chase obs ┃ 1st-inn n ┃ 1st-inn pred ┃ 1st-inn obs ┃
┡━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━┩
│ 0.0-0.1 │ 21,145  │ 0.026      │ 0.046     │ 7,028     │ 0.059        │ 0.120       │
│ 0.1-0.2 │ 7,214   │ 0.148      │ 0.160     │ 15,815    │ 0.153        │ 0.184       │
│ 0.2-0.3 │ 7,171   │ 0.250      │ 0.286     │ 17,702    │ 0.251        │ 0.276       │
│ 0.3-0.4 │ 7,776   │ 0.351      │ 0.401     │ 28,644    │ 0.355        │ 0.391       │
│ 0.4-0.5 │ 8,896   │ 0.451      │ 0.474     │ 25,431    │ 0.445        │ 0.481       │
│ 0.5-0.6 │ 9,546   │ 0.551      │ 0.562     │ 17,526    │ 0.547        │ 0.581       │
│ 0.6-0.7 │ 10,778  │ 0.651      │ 0.638     │ 12,919    │ 0.648        │ 0.685       │
│ 0.7-0.8 │ 12,112  │ 0.752      │ 0.749     │ 9,271     │ 0.742        │ 0.748       │
│ 0.8-0.9 │ 14,678  │ 0.852      │ 0.819     │ 3,936     │ 0.843        │ 0.832       │
│ 0.9-1.0 │ 30,776  │ 0.968      │ 0.949     │ 3,076     │ 0.959        │ 0.939       │
└─────────┴─────────┴────────────┴───────────┴───────────┴──────────────┴─────────────┘
Leak check: the ball-level split reports log loss 0.3571 vs 0.4294 and ROC-AUC 0.9163 vs 0.8781 for
the same model. Only the match-level numbers estimate performance on unseen matches.
```

A close held-out match (over-by-over table trimmed to the last overs of the chase):

```text
$ iplwp replay sim-00016 --width 40
sim-00016: Forest Foxes (batting first) vs Plains Panthers; winner: Plains Panthers (held-out match)
innings 1 Forest Foxes       153/8  P(Forest Foxes wins) ▄▃▃▂▂▃▂▃▃▃▃▃▂▃▃▃▃▃▃▃▃▃▃▃▃▃▂▂▁▂▂▂▂▂▃▃▃▃▃▄
innings 2 Plains Panthers    154/5  P(Forest Foxes wins) ▃▃▄▄▇▆▅▅▅▆▆▆▆▅▅▅▄▄▄▅▅▃▄▄▃▃▃▃▃▂▂▂▂▂▂▂▃▅▂▁
     End of each over: P(Forest Foxes wins)
┏━━━━━┳━━━━━━┳━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ inn ┃ over ┃ score ┃ P(win) ┃                 ┃
┡━━━━━╇━━━━━━╇━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ ... │      │       │        │                 │
│ 1   │ 20   │ 153/8 │ 0.38   │ ████████        │
│ ... │      │       │        │                 │
│ 2   │ 17   │ 127/3 │ 0.18   │ ████            │
│ 2   │ 18   │ 135/3 │ 0.19   │ ████            │
│ 2   │ 19   │ 142/5 │ 0.47   │ █████████       │
│ 2   │ 20   │ 154/5 │ 0.00   │                 │
└─────┴──────┴───────┴────────┴─────────────────┘
                 Biggest swings
┏━━━━━┳━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━━┳━━━━━━━━┓
┃ inn ┃ ball ┃ event ┃ score ┃ P(win) ┃ change ┃
┡━━━━━╇━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━━╇━━━━━━━━┩
│ 2   │ 19.5 │ 4     │ 154/5 │ 0.00   │ -0.42  │
│ 2   │ 19.1 │ 6     │ 148/5 │ 0.16   │ -0.31  │
│ 2   │ 18.5 │ W     │ 140/5 │ 0.51   │ +0.19  │
│ 2   │ 18.1 │ W     │ 135/4 │ 0.36   │ +0.17  │
│ 2   │ 19.3 │ .     │ 149/5 │ 0.37   │ +0.16  │
└─────┴──────┴───────┴───────┴────────┴────────┘
```

**Reading the results.** On held-out matches the chase model beats the
two-feature logistic baseline (log loss 0.429 vs 0.481, ROC-AUC 0.878 vs
0.846), and the score model's MAE is 14.8 runs against 17.7 for carrying the
current run rate forward. The ball-level split makes the same XGBoost model
look much better (ROC-AUC 0.916), while the low-capacity logistic baseline
barely moves (0.846 either way): the leak rewards models flexible enough to
memorise individual matches. First-innings probabilities are weaker (ROC-AUC
0.73) because half a match is still unplayed, and in this run they lean about
3 to 4 points towards the chasing side in the middle bins.

## Design decisions

- **Match-level folds everywhere.** Each match is assigned to one fold, and
  that assignment is shared by the score-model frame and the chase-model frame,
  so the chained first-innings probability never sees a test match's chase in
  training. The score model's residual quantiles are also out-of-fold by match.
- **State after each delivery** is the unit of prediction. Wides and no-balls
  add runs but not balls; the chase frame also gets one "before the first
  ball" row per match, because that exact state is what turns a projected
  total into a first-innings win probability.
- **Smoothed run rates.** Current and recent run rates are shrunk towards 8 per
  over with 12 pseudo-balls. A raw rate after one six is 36 per over, which made
  the projected-margin feature explode early in a chase. In the first version
  (raw rates, no start-of-chase rows) the replay of `sim-00002` dropped 22 points
  on the first ball of the chase, a 3. With smoothing and the start rows it
  moves 8 points, and the mean first-ball move over the 231 held-out matches is
  3.9 points.
- **Monotone constraints** on runs needed, balls left, wickets in hand and the
  required rate encode cricket facts that the data only shows noisily, so a
  replay never shows a wicket helping the batting side.
- **Isotonic start-of-chase curve.** The chase model's probability at the
  start of a chase is made non-increasing in the target with isotonic
  regression. A running minimum (the first version) biased it low: on the
  held-out start-of-chase rows it averaged 0.50 against 0.57 from the raw
  model, which pushed first-innings probabilities about 7 points towards the
  side batting first.
- **Terminal states are exact**: target reached means 1.0; all out or balls
  used up short of the target means 0.0. Metrics are computed on the raw model
  output, without this override, so the comparison with the baseline is fair.
- **Simulator first.** It emits the exact Cricsheet-derived schema, so tests and
  the demo run offline and deterministically, and the real-data path is the
  same code after `load-cricsheet`.

## Limitations

- All reported numbers are from simulated matches. The simulator is plausible,
  not real: totals average 155 with a 3.8% tie rate (real T20 ties are rarer),
  there are no individual players, venues have no effect, and team strengths
  are fixed for the whole dataset.
- The models ignore team identity, player quality, venue and toss. On real IPL
  data, scoring has drifted upwards across seasons; folds here are random by
  match, and a season-forward split would be the stricter test for real data.
- Rain-affected (DLS) and reduced-overs matches are skipped, because every
  feature assumes a 120-ball innings.
- The chase model is a little overconfident at the extremes (predicted 0.968
  vs observed 0.949 in the top bin of the run above). No post-hoc calibration
  is applied.
- The dashboard is a local Streamlit app, not a hosted service.

## Tests

```bash
pytest -q
```

34 tests cover simulator determinism and legal states, features on a
hand-built innings, the Cricsheet loader on the bundled sample (zip, folder,
rain-rule and tie variants), match-level folds with no overlap, probability
ranges and monotonic behaviour of the trained model, save/load, replay and an
end-to-end CLI run. CI runs them on Python 3.12.

## License

MIT, see [LICENSE](LICENSE).
