# ApexDelta

**Pre-Qualifying Formula 1 Grid & Lap-Time Gap Prediction using a Scale-Aligned CatBoost Ensemble (YetiRank + MAE) and Bayesian Ridge Spread Calibration.**

ApexDelta predicts each driver's qualifying gap to pole (`delta_to_pole_s`) and starting grid order **strictly before qualifying begins**, combining multi-season [FastF1](https://docs.fastf1.dev/) practice telemetry, past-only season-to-date momentum features, and year-aware driver/constructor ratings.

---

## Highlights

- **Zero-Leakage Pre-Qualifying Pipeline**: Strictly separates pre-qualifying features (`preq` mode) from in-session qualifying context (`midq` mode) and enforces automated leakage guards against qualifying sector times, target-derived ranks, and qualifying-session weather.
- **Scale-Aligned YetiRank + MAE Ensemble**: Pairs a learning-to-rank model (`CatBoostRanker` with `YetiRank`, optimizing pole-first relevance per event) with a gap regressor (`CatBoostRegressor` with `MAE`). Per-event robust spread alignment converts unitless ranking logits onto the regressor's physical seconds scale before adaptive blending.
- **Bayesian Ridge Spread Calibration**: Learns a post-hoc temperature-scaling model on **genuine out-of-fold (OOF)** ensemble predictions using pre-qualifying event context (practice pace parity, track cluster, practice temperature, and Empirical Bayes priors) to produce realistic P90–P10 spreads while strictly preserving the predicted qualifying order. Persisted as plain JSON (no pickle/joblib).
- **Chronological Walk-Forward Validation**: Evaluated strictly forward in time across 38 Grands Prix (2024–2025) plus a completely blind holdout test on the **2025 Dutch Grand Prix (Zandvoort)**.

---

## Architecture

```mermaid
flowchart LR
    A[FastF1 Timing & Weather\n2023–2025 FP1–FP3 + Q] --> B[data/build_quali_table.py\nPractice Pace, Sectors & Weather]
    B --> C[make_quali_dataset.py\nPast-Only S2D Form & Track History]
    C --> D[(quali_dataset.parquet)]
    D --> E[train_ensemble_catboost.py\nWalk-Forward CV + YetiRank & MAE]
    E --> F[(CatBoost Models\n+ OOF Predictions)]
    F --> G[train_spread_calibrator.py\nBayesian Ridge + EB Shrinkage]
    G --> H[(spread_calibrator/\nJSON Params)]
    F --> I[predict_ensemble_holdout.py\nBlind Event Inference]
    H --> I
```

---

## Feature Engineering (`preq` Mode — 91 Features)

All `preq` features are strictly knowable after FP3 (or FP1 on Sprint weekends) and before Q1 starts:

| Category | Features | Purpose |
| :--- | :--- | :--- |
| **Practice Pace & Sectors** | `fp{1,2,3}_best_lap_s`, `fp{1,2,3}_delta_to_fastest`, `fp{1,2,3}_position`, `fp{1,2,3}_long_run_pace`, `fp_best_delta_to_fastest`, `fp_s{1,2,3}_delta_to_fastest` | Cross-track normalized single-lap pace, sector strengths, and 5+ lap long-run pace |
| **Theoretical Best & Teammate Gap** | `fp_theoretical_best_s`, `fp_theoretical_delta_to_fastest`, `fp_best_vs_theoretical_gap`, `fp_best_delta_to_teammate`, `fp3_delta_to_teammate`, `fp_total_laps` | Captures true single-lap potential (sum of best practice sectors), time left on the table, and driver execution vs. teammate |
| **Past-Only Form & Momentum (S2D)** | `drv_delta_prev`, `drv_delta_mean_s2d`, `drv_delta_last3_mean`, `drv_delta_trend`, `drv_q3_rate_s2d`, `drv_teammate_delta_mean_s2d`, `team_best_last3_mean`, `team_delta_trend` | Strictly shifted (prior-rounds-only) rolling form, Q3 consistency, teammate edge, and in-season car upgrade trajectory |
| **Track History** | `trk_delta_prev`, `trk_delta_mean_prior`, `trk_appearances_prior` | Driver's historical performance at the same circuit across prior seasons |
| **Pre-Qualifying Weather & Track Evolution** | `fp_latest_airtemp`, `fp_latest_tracktemp`, `fp_latest_humidity`, `fp_latest_windspeed`, `fp_latest_wind_sin/cos`, `fp_latest_rainfall`, `fp_tracktemp_delta_fp1_fp3`, `track_improvement_fp1_fp3`, `fp_track_disruptions`, `is_sprint_weekend` | Measured weather from the latest practice session prior to qualifying, FP1→FP3 grip evolution, non-green practice disruptions, and Sprint format indicator |
| **Driver & Constructor Priors** | `rating_overall`, `rating_pace`, `rating_racecraft`, `rating_awareness`, `rating_experience`, `team_constructor_rating`, `team_qualifying_strength`, `team_development`, `team_reliability` | Year-specific (2023–2025) driver & team ratings with normalized team naming across rebrands |

---

## Verified Benchmarks

### 1. Expanding Walk-Forward CV (38 Events, 2024–2025)

Each event is predicted by a fresh ensemble trained strictly on chronologically earlier rounds (minimum 22 prior events, covering the full 2023 season before predicting 2024–2025):

| Model / Subset | MAE (s) | Spearman $\rho$ | Kendall $\tau$ | Mean Grid Pos Error | Pole Hit Rate | Top-3 Overlap | Q3 (Top-10) Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ensemble (Dry / Normal, P90–P10 $\le$ 4s, 36 events)** | **0.386** | **0.778** | **0.608** | **2.84** | 30.6% | **63.0%** | **81.1%** |
| **Ensemble (All 38 events, incl. wet-to-dry)** | **0.508** | **0.761** | **0.594** | **2.94** | 31.6% | **61.4%** | 80.3% |
| MAE Regressor (All 38 events) | 0.509 | 0.759 | 0.590 | 2.97 | 31.6% | 58.8% | 80.3% |
| YetiRank, scale-aligned (All 38 events) | 0.522 | 0.754 | 0.588 | 2.98 | **44.7%** | 57.9% | **80.8%** |

* **Spread Calibration (Leave-One-Event-Out across 36 dry OOF events)**: Bayesian Ridge calibration reduced LOEO P90–P10 spread MAE from **0.363s → 0.325s** (bringing mean predicted spread from `1.373s` closer to the true dry average of `1.630s`), and reduced overall 38-event spread MAE from **0.701s → 0.619s**.

### 2. Blind Holdout Test — 2025 Dutch Grand Prix (Zandvoort)

Completely excluded from dataset training and spread calibration, with holdout targets blanked before computing season-to-date features:

- **Blind MAE**: `0.257s` | **Spearman $\rho$**: `0.736` | **Kendall $\tau$**: `0.587` | **Mean Position Error**: `2.95`
- **Calibrated P90–P10 Spread**: `1.452s` vs. Actual `1.321s` (uncalibrated: `1.075s`)
- **Top-3 Overlap**: `67%` (nailed the exact McLaren front-row lockout: **P1 Piastri**, **P2 Norris** within `0.018s`, and **Verstappen** within `0.025s` of actual delta)

```text
 pred_pos Driver        TeamName pred_delta_s  actual_pos actual_delta_s
        1    PIA         McLaren       0.000s           1         0.000s
        2    NOR         McLaren       0.030s           2         0.012s
        3    RUS        Mercedes       0.207s           5         0.593s
        4    VER Red Bull Racing       0.288s           3         0.263s
        5    LEC         Ferrari       0.556s           6         0.678s
        6    ALO    Aston Martin       0.782s          13         0.968s
        7    HAM         Ferrari       0.855s           7         0.728s
        8    SAI        Williams       1.001s          10         0.843s
```

---

## Quick Start

### 1. Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
```bash
# 1. Build 2023–2025 dataset (downloads & caches FastF1 data on first run)
python make_quali_dataset.py --years 2023 2024 2025 --holdout-year 2025 --holdout-names Zandvoort Dutch

# 2. Run chronological walk-forward CV, save OOF predictions, and train final ensemble
python train_ensemble_catboost.py --mode preq

# 3. Train Bayesian Ridge spread calibrator on genuine out-of-fold predictions
python train_spread_calibrator.py

# 4. Evaluate on a held-out Grand Prix
python predict_ensemble_holdout.py --year 2025 --gp Zandvoort

# 5. Optional: analyze P90–P10 spreads across all validated events
python analyze_spreads.py
```

*(Add `--offline` to `make_quali_dataset.py` or `predict_ensemble_holdout.py` once your local `.fastf1_cache/` is populated.)*

### 3. Run Verification Tests
```bash
python test_quali_builder.py
```
Verifies qualifying table extraction, new pre-qualifying features, strict `preq` zero-leakage guarantees, past-only S2D computation, and exact Bayesian Ridge JSON save/load round-trip.

---

## Project Structure

```text
ApexDelta/
├── data/
│   ├── build_quali_table.py      # FastF1 session extraction, practice pace/sectors, pre-Q weather
│   ├── drivers.py                # Year-aware (2023–2025) driver ratings & validation
│   └── teams.py                  # Year-aware constructor ratings & team-name normalization
├── ensemble.py                   # Shared feature hygiene, YetiRank+MAE ensemble & evaluation metrics
├── spread_calibrator.py          # Bayesian Ridge + Empirical Bayes spread calibrator (JSON I/O)
├── make_quali_dataset.py         # Multi-season dataset builder + past-only S2D momentum features
├── train_ensemble_catboost.py    # Walk-forward CV trainer & OOF prediction generator
├── train_spread_calibrator.py    # Out-of-fold Bayesian Ridge calibrator trainer
├── predict_ensemble_holdout.py   # Blind holdout event predictor & evaluation report
├── analyze_spreads.py            # OOF actual vs. raw vs. calibrated spread diagnostics
├── test_quali_builder.py         # Unit & leakage-guard verification suite
└── requirements.txt
```

---

## Known Limitations & Roadmap

- **Wet-to-Dry Qualifying Sessions**: Sudden rain transitions between Q1 and Q3 (e.g., 2024 Silverstone or São Paulo) can create 7–15s Q1-to-pole gaps that cannot be anticipated from dry practice sessions alone. Training targets are winsorized at 4.0s to prevent those outliers from distorting dry predictions.
- **External Weather Forecasts**: Pre-qualifying weather currently uses measured telemetry from the latest practice session (`FP3` or `FP1` on Sprint weekends) rather than a live meteorological forecast API for qualifying hour.
- **Manual Driver/Team Priors & Mid-Season Swaps**: Static ratings in `data/drivers.py` and `data/teams.py` are manually curated per season; mid-season rookie call-ups not listed in the season table gracefully fall back to `NaN` ratings and rely on practice telemetry and team priors.
- **Next Steps**: Integrate live qualifying-hour rain forecast probabilities, add tyre-compound allocation features from practice stints, and expose a lightweight CLI/web dashboard for race-weekend predictions.
