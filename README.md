# NBA workload: league-wide next-game injury risk (2023-24)

Personal portfolio project. Public game logs and pregame injury reports are combined with workload and schedule features to estimate **next-game injury risk**, evaluated with time-respecting holdouts. A static dashboard covers all 30 teams, scored by one pooled, isotonic-calibrated XGBoost model.

**Label source:** daily NBA pregame injury reports via the [nbainjuries](https://pypi.org/project/nbainjuries/) Python package, fetched once per game date and cached locally.

> Not medical advice, not betting advice, not an official league product.

[Static dashboard](https://nathankyryk.github.io/nba_injuries_leaguewide/)

---

## At a glance

| Topic | Details |
| --- | --- |
| **What** | Reproducible pipeline from public game logs and injury reports to league-wide next-game risk scores, with a static dashboard and CLI evaluation |
| **Stack** | Python, pandas, scikit-learn, XGBoost, static HTML/JS dashboard, CLI (`nba-injury`) |
| **Headline eval** | 25% per-team chronological tail, n=11,156, prevalence 20.3%. Calibrated XGB: ROC-AUC 0.9494, Brier 0.0457. Stacked meta-learner: ROC-AUC 0.9525, Brier 0.0450. Calibration cuts Brier about 29% vs uncalibrated with overlapping AUC CIs |
| **Demo** | Open `nba_minutes_dashboard.html` after `rebuild-league-dashboard` (or `index.html`, which redirects) |

### Confusion matrices (held-out tail)

Calibrated XGB vs the listing-persistence baseline at a fixed **30%** alert threshold:

![Confusion matrices](readme/confusion_matrices.svg)

At that threshold, the calibrated model trades some false positives for higher recall than the naive rule that today's listing persists into the next game. To refresh metrics and the figure:

```bash
python -m nba_injury_analysis.cli eval-report --json-out reports/last_eval.json
python scripts/rebuild_eval_snapshot.py --in-json reports/last_eval.json
python scripts/render_readme_charts.py
```

---

## Quick start

```bash
pip install -r requirements.txt
pip install -e ".[dashboard]"          # nba_api + xgboost + nbainjuries

# 1) Game logs for all 30 teams -> data/teams/{slug}_{season}.csv
python -m nba_injury_analysis.cli ingest-team-canonicals --season 2023-24

# 2) Pregame injury reports for the same dates (cached per date under data/injury_reports/)
python -m nba_injury_analysis.cli ingest-injury-reports --season 2023-24

# 3) Train the calibrated pooled XGB -> artifacts/dashboard_risk_xgb.joblib
python -m nba_injury_analysis.cli train-risk-artifact

# 4) Build the 30-team dashboard payload -> nba_dashboard_data.js
python -m nba_injury_analysis.cli rebuild-league-dashboard

# 5) Open in a browser
#    nba_minutes_dashboard.html   (or index.html, which redirects)
```

Other commands:

```bash
python -m nba_injury_analysis.cli eval-report                       # headline metrics, baselines, holdouts
python -m nba_injury_analysis.cli eval-report --json-out reports/last_eval.json
python -m nba_injury_analysis.cli tune-risk-artifact                # grouped time-series CV grid search
python -m nba_injury_analysis.cli pool-manifest                     # snapshot of data/teams/ for reproducibility
python -m nba_injury_analysis.cli rescore-league-dashboard          # offline rescore from existing CSVs (no nba_api)
```

On Windows, if `nba-injury` is not on PATH, use `python -m nba_injury_analysis.cli ...`.

---

## Repository layout

```
src/nba_injury_analysis/              Package (CLI, features, labels, models, eval)
tests/                                Pytest suite (also runs in CI)
scripts/                              rebuild_eval_snapshot.py, render_readme_charts.py,
                                      summarize_eval_report.py, verify_dashboard_team_names.py
data/teams/{slug}_{season}.csv        Canonical per-team gamelogs + labels + features (committed)
data/eval_snapshot.json               Headline eval metrics (dashboard strip + README confusion matrix)
data/injury_reports/                  Cached daily pregame injury reports (gitignored, re-fetchable)
artifacts/dashboard_risk_xgb.joblib   Trained isotonic-calibrated XGB (regenerable)
readme/confusion_matrices.svg         README confusion-matrix figure
nba_minutes_dashboard.html            Dashboard shell (loads nba_dashboard_data.js)
nba_dashboard_app.js                  Chart UI (Chart.js)
nba_dashboard_data.js                 Generated dashboard payload (rebuild-league-dashboard)
index.html                            Redirect to nba_minutes_dashboard.html
.github/workflows/ci.yml              Pytest on push / PR
requirements.txt                      Minimum deps
requirements-lock.txt                 pip freeze snapshot for portfolio reproduce
pyproject.toml                        Package + extras ([dashboard], [dev])
```

---

## Methodology

### Prediction target

- **Row-level proxy `true_injury_flag`** is 1 when a player's pregame report row meets either:
  1. `Current Status` in {`Out`, `Questionable`, `Doubtful`}, or
  2. `Reason` matches an injury-keyword regex (`Sprain|Bruise|Strain|Soreness|Fracture|Spasm|Pain|Tear|Contusion|Concussion|Knee|Ankle|Hamstring|Back|Hip|Shin|Finger|Wrist|Quad|Tibialis|Foot|Shoulder|Elbow|Groin|Thigh|Calf|Achilles`)
  
  and not an exclusion keyword (`Illness|Infection|Rest|Management|Personal|G League|Coach|Not With Team|DNP - Coach|Trade`).

- **`next_game_injury`** at row *t* is `true_injury_flag` at the next chronological row for the same `player_name`. The model is scored after game *t* using information available through game *t*, predicting the listing proxy on the next row.

- Multi-horizon labels `next_3game_injury` and `next_7game_injury` are emitted for the eval report (any positive in the next 3 or 7 games).

- The executable contract lives in `src/nba_injury_analysis/labels.py` (`LABEL_VERSION`). Bump that string and retrain if the rules change.

### Features (18 columns)

Defined in `src/nba_injury_analysis/league_risk_features.py` as `DASHBOARD_RISK_FEATURE_COLUMNS`. Workload, rest, schedule density, rolling usage, and recent listing context, all built strictly from current and prior rows of the same `player_name` sorted by `GAME_DATE`.

The set includes `true_injury_flag` (today's listing) as an explicit input. That column is the strongest single baseline on this panel, and giving the booster the same signal raised held-out AUC from about 0.85 to about 0.95.

### Model

- **Base:** XGBoost classifier. Hyperparameters (`max_depth=3`, `n_estimators=400`, `learning_rate=0.03`) came from a grouped forward-chaining time-series CV grid search (`tune-risk-artifact`). The top five candidates were within 0.001 mean AUC; fold std was about 0.006.

- **Calibration:** `IsotonicCalibratedClassifier` wrapper fit on a stratified random 20% holdout of train rows (the base XGB never sees the calibration slice). Preserves ranking and cuts Brier about 29%.

- **Stacked meta-learner (reported, not shipped):** logistic regression on `(calibrated_xgb_score, current_listing_flag, roll5_prior_injury_rate)`. Adds a small additional Brier improvement with overlapping AUC CIs.

### Evaluation (`eval-report`)

Each run refits XGB on a chronological train slice only, then scores the held-out tail.

| Split | What it stresses |
| --- | --- |
| Per-team 25% tail (headline) | Latest games within each franchise; pooled and per-team tables |
| Pool-wide calendar 25% | Stack all rows by `GAME_DATE`, hold out the last 25%. Closer to a single global rollout date |
| Whole-franchise holdout | Train with zero rows from held-out `source_team` values; score those teams |
| Latest / earliest `canonical_season` holdout | Train on other seasons only; score the held-out season (needs at least two seasons) |

When the pool is large enough, the report also writes reliability bins (uncalibrated and calibrated), 95% percentile bootstrap CIs (n_boot=1000) on ROC-AUC and Brier for uncalibrated, calibrated, and stacked XGB, multi-horizon refits at 3 and 7 games, a logistic baseline on the same 18 features, ablations zeroing schedule, workload, and listing columns, permutation importance, role-bin slices (`MIN >= 28` vs below), a threshold tuning note, per-team AUC vs a `>= 0.55 with n >= 5000` gate, and high-risk row snapshots.

Filters and options:

```bash
python -m nba_injury_analysis.cli eval-report --season 2023-24
python -m nba_injury_analysis.cli eval-report --team pacers,bulls,cavaliers
python -m nba_injury_analysis.cli eval-report --teams-dir path/to/teams
python -m nba_injury_analysis.cli eval-report --eval-holdout-teams bulls,cavaliers
python -m nba_injury_analysis.cli eval-report --no-group-holdout
```

### Baselines

- `baseline_always_zero`: predicts no next-game positives (AUC = 0.5)
- `baseline_prevalence_train`: constant probability equal to train prevalence
- `baseline_current_listing`: today's listing flag as tomorrow's score (injury persistence). Strong baseline; beating it is non-trivial
- `baseline_roll5_prior_injury_rate`: rolling mean of prior `true_injury_flag` (excludes current game)

A label-timing audit (`label_shift_audit_next_game_injury`) is printed every run. Non-zero mismatch counts mean rows are not player/date ordered the way the label assumes.

---

## Data policy

- **Seasons:** default ingest seasons are `2021-22`, `2022-23`, and `2023-24` (override with repeatable `--season`). The committed pool is `2023-24` for all 30 franchises.
- **Game type:** regular season only (`nba_api` season type `Regular Season`). Playoffs, Play-In, All-Star, and Preseason are excluded unless you extend ingest.
- **DNP / inactive:** `is_dnp` and `is_played` are derived from minutes and box availability. Rest, coach, injury, and G-League assignment collapse into availability unless raw report columns distinguish them.
- **Two-way contracts:** not modeled separately; players appear only when they have player-game rows for the team.
- **Trades:** history is per `player_name` within a single team file; cross-team stitching is not done in v0.
- **Cleveland legacy `cavs_*.csv`:** loader skips it when `cavaliers_*.csv` exists, so CLE is not double-counted.
- **Labels:** proxy from report text and status (`labels.py`), not clinician diagnosis. No practice load, imaging, or internal medical notes.

Reproducibility: `pool-manifest` snapshots the on-disk pool (paths, bytes, mtimes). `requirements-lock.txt` pins the environment used for portfolio freezes.

---

## What's gitignored

Everything regenerable or environment-specific:

- `data/injury_reports/` (about 160 cached daily reports per season; refetch via `nbainjuries`)
- `reports/` (local `eval-report` and hyperparameter-search outputs)
- `runs/` (CLI run manifests and logs)
- `artifacts/` (`dashboard_risk_xgb.joblib`, regenerable via `train-risk-artifact`)
- `.venv/`, `.env*`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `.coverage`, `htmlcov/`
- `.idea/`, `.vscode/`, `.DS_Store`, `Thumbs.db`

Committed by design: `data/teams/*.csv` (the pooled training set), `data/eval_snapshot.json` (headline metrics), `nba_dashboard_data.js` (dashboard payload), and `readme/confusion_matrices.svg` (README figure).

---

## License / data

NBA and related data are subject to NBA and upstream API terms. This repo is for portfolio and research use.
