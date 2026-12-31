# 🏎️ ApexDelta

> *"Who takes pole before Q1 even goes green — and by how many tenths?"* — A strictly leak-free Formula 1 qualifying prediction engine powered by FastF1 practice telemetry, a scale-aligned CatBoost ensemble (YetiRank + MAE), and Bayesian Ridge spread calibration.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![FastF1](https://img.shields.io/badge/Telemetry-FastF1_3.10-E10600?logo=formula1&logoColor=white)
![CatBoost](https://img.shields.io/badge/Ensemble-CatBoost_YetiRank_%2B_MAE-FFCC00)
![Calibration](https://img.shields.io/badge/Calibration-Bayesian_Ridge_%2B_EB-8A2BE2)
![Tests](https://img.shields.io/badge/Tests-3%2F3_Passing-2EA043)

---

## 💡 Inspiration

Predicting Formula 1 qualifying is deceptively tricky. Most hobby F1 ML projects either predict coarse finishing buckets, accidentally leak in-session qualifying data (like sector times or qualifying weather), or train a single regressor whose predicted P1-to-P20 lap-time spreads look nothing like a real F1 grid (producing 5+ second gaps on a track where the entire field is separated by 1.5 seconds, or collapsing everyone into half a second).

I wanted to build a model that answers **both** questions an F1 strategist cares about **strictly after FP3 (or FP1 on Sprint weekends) and before Q1 starts**:
1. **Grid Order** — Who locks out the front row, and who makes Q3?
2. **Realistic Time Deltas (`delta_to_pole_s`)** — How many tenths separate P1 from P2, P10, and P20 on *this* specific circuit under *these* track conditions?

---

## 🔍 What It Does

**ApexDelta** is an end-to-end pre-qualifying ML pipeline covering the **2023–2025 Formula 1 seasons** (`1,187` driver-event rows across `60` Grands Prix):

| Stage | What Happens |
|-------|-------------|
| 📡 **Practice Telemetry & Weather Extraction** | Pulls clean green-flag laps from **FP1, FP2, and FP3** via FastF1, computing single-lap deltas, normalized sector strengths, theoretical best laps (`best S1 + S2 + S3`), 5+ lap long-run pace, teammate gaps, practice disruptions, and measured pre-qualifying track weather |
| 📈 **Past-Only Season-to-Date (S2D) Momentum** | Engineers strictly shifted historical features — rolling 3-round driver & car pace trends, prior Q3 appearance rates, season-to-date teammate qualifying edge, and multi-year circuit history — with automated guards preventing target leakage |
| 🧠 **Scale-Aligned Ranking + Regression Ensemble** | Trains a pairwise learning-to-rank model (**CatBoost `YetiRank`**) alongside a physical gap regressor (**CatBoost `MAE`**), mapping unitless ranking scores onto the regressor's per-event seconds scale before adaptive confidence blending |
| 🎯 **Bayesian Ridge Spread Calibration** | Learns a post-hoc temperature-scaling model on **genuine out-of-fold (OOF)** predictions using practice parity, circuit cluster, temperature buckets, and Empirical Bayes priors to calibrate P90–P10 spreads without altering grid order |
| 🧪 **Chronological Walk-Forward & Blind Holdout** | Evaluates strictly forward in time across **38 Grands Prix (2024–2025)** plus a completely blind holdout test on the **2025 Dutch Grand Prix (Zandvoort)** |

---

## 🏗️ How I Built It

### Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                 FastF1 Timing, Track Status & Weather               │
│            2023–2025 Seasons · FP1 / FP2 / FP3 + Qualifying         │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────┐
│                 Feature Engineering & Leakage Guard                 │
│                                                                     │
│  ┌────────────────────────────┐  ┌───────────────────────────────┐  │
│  │  data/build_quali_table.py │  │     make_quali_dataset.py     │  │
│  │  Practice sectors, theo    │  │  Shifted S2D form, 3-round    │  │
│  │  bests, teammate deltas,   │  │  upgrade trends, Q3 rate,     │  │
│  │  FP weather & disruptions  │  │  prior circuit history        │  │
│  └─────────────┬──────────────┘  └───────────────┬───────────────┘  │
│                └────────────────┬────────────────┘                  │
│                                 ▼                                   │
│           quali_dataset.parquet (91 pre-Q features, 0 leaks)        │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────┐
│                 CatBoost Qualifying Ensemble (ensemble.py)          │
│                                                                     │
│  ┌────────────────────────────┐  ┌───────────────────────────────┐  │
│  │   CatBoostRanker           │  │   CatBoostRegressor           │  │
│  │   Loss: YetiRank (grouped) │  │   Loss: MAE (winsorized 4.0s) │  │
│  │   Pole-first [0,1] target  │  │   Physical seconds anchor     │  │
│  └─────────────┬──────────────┘  └───────────────┬───────────────┘  │
│                └────────────────┬────────────────┘                  │
│                                 ▼                                   │
│         Per-Event P90–P10 Scale Alignment + Adaptive Blending       │
└──────────────────┬───────────────────────────────┬──────────────────┘
                   │ Out-of-Fold (OOF) Preds       │ Raw Event Preds
┌──────────────────▼──────────────────┐            │
│    Bayesian Ridge Calibrator        │            │
│      (spread_calibrator.py)         │            │
│  Track clusters · Practice parity   │            │
│  Empirical Bayes priors · JSON I/O  │            │
└──────────────────┬──────────────────┘            │
                   │ Temperature T                 │
┌──────────────────▼───────────────────────────────▼──────────────────┐
│            Blind Holdout Predictor (predict_ensemble_holdout.py)    │
│       Calibrated Delta-to-Pole (s) + Predicted Starting Grid        │
└─────────────────────────────────────────────────────────────────────┘
```

### Tech Stack

| Layer | Technology |
|-------|-----------|
| **Telemetry & Schedule** | `fastf1` (official F1 timing, sector splits, weather streams, race-control & track-status feeds) |
| **Gradient Boosting Ensemble** | `catboost` (`CatBoostRanker` with `YetiRank` + `CatBoostRegressor` with `MAE`) |
| **Bayesian Calibration** | `scikit-learn` (`BayesianRidge`, `StandardScaler`), Empirical Bayes shrinkage, pure JSON serialization |
| **Data & Metrics** | `pandas`, `numpy`, `pyarrow` (Parquet storage), `scipy.stats` (Spearman $\rho$ & Kendall $\tau$) |
| **Verification** | `test_quali_builder.py` (schema checks, strict `preq` leakage guards, JSON round-trip tests) |

### Feature Breakdown (`preq` Mode — 91 Strictly Pre-Qualifying Features)

| Category | Key Features | Why It Matters |
|----------|-------------|----------------|
| ⏱️ **Practice Pace & Sectors** | `fp{1,2,3}_best_lap_s`, `fp{1,2,3}_delta_to_fastest`, `fp_best_delta_to_fastest`, `fp_s{1,2,3}_delta_to_fastest`, `fp{1,2,3}_long_run_pace` | Normalizes single-lap and sector pace across circuits of different lengths (e.g., 65s Spielberg vs. 105s Spa) |
| 🧩 **Theoretical Best & Teammate Gap** | `fp_theoretical_best_s`, `fp_theoretical_delta_to_fastest`, `fp_best_vs_theoretical_gap`, `fp_best_delta_to_teammate`, `fp3_delta_to_teammate`, `fp_total_laps` | Uncovers true one-lap potential (`best S1 + S2 + S3`) when traffic ruins a flying lap, and isolates driver execution from car pace |
| 🔥 **Past-Only Momentum (S2D)** | `drv_delta_last3_mean`, `drv_delta_trend`, `drv_q3_rate_s2d`, `drv_teammate_delta_mean_s2d`, `team_best_last3_mean`, `team_delta_trend` | Captures mid-season upgrade surges (e.g., McLaren/Mercedes) and driver-vs-teammate qualifying edge using strictly prior rounds |
| 🗺️ **Circuit History** | `trk_delta_prev`, `trk_delta_mean_prior`, `trk_appearances_prior` | Tracks driver affinity for specialist circuits (Monaco, Singapore, Monza) across prior seasons |
| 🌦️ **Pre-Q Weather & Track Evolution** | `fp_latest_airtemp`, `fp_latest_tracktemp`, `fp_latest_humidity`, `fp_latest_wind_sin/cos`, `fp_latest_rainfall`, `fp_tracktemp_delta_fp1_fp3`, `track_improvement_fp1_fp3`, `fp_track_disruptions`, `is_sprint_weekend` | Uses measured weather from the final practice session before Q1, grip evolution, red/yellow flag disruptions, and Sprint weekend detection |
| 🏁 **Driver & Constructor Priors** | `rating_overall`, `rating_pace`, `rating_racecraft`, `team_constructor_rating`, `team_qualifying_strength`, `team_development` | Year-specific (2023–2025) baseline priors with automatic team-name normalization across rebrands |

### Key Design Decisions

* **Pole-First Normalized YetiRank Relevance**: `YetiRank` weights the top of a ranked list most heavily. Transforming `delta_to_pole_s` into per-event `[0, 1]` relevance (`1.0` = pole, `0.0` = slowest) ensures ranking gradients focus on pole and Q3 shootouts rather than back-of-grid ordering.
* **Scale Alignment Before Ensembling**: `CatBoostRanker` outputs unitless logits while `CatBoostRegressor` outputs seconds. Mapping the ranker's per-event P90–P10 spread onto the MAE model's spread before blending preserves pairwise ranking gains without distorting physical lap-time gaps.
* **Out-of-Fold Bayesian Calibration with JSON Persistence**: Training a post-hoc calibrator on in-sample tree predictions underestimates spread variance. Saving walk-forward out-of-fold predictions (`oof_predictions_preq.parquet`) gives the Bayesian Ridge calibrator leak-free residuals, and storing closed-form posterior parameters (`coef_`, `intercept_`, `alpha_`, `sigma_`) in JSON eliminates brittle `pickle`/`joblib` binaries.
* **Strict Blind Holdout S2D Computation**: During holdout inference, the target event's `delta_to_pole_s` is explicitly blanked to `NaN` (and future rounds are excluded) *before* computing season-to-date features, making target leakage mathematically impossible.

---

## 📊 Verified Benchmarks

### 1. Expanding Walk-Forward Cross-Validation (38 Grands Prix, 2024–2025)

Every race weekend in 2024 and 2025 (up to the holdout) is predicted by a fresh ensemble trained **strictly on earlier chronological rounds** (minimum 22 prior events):

| Model / Subset | MAE (s) | Spearman $\rho$ | Kendall $\tau$ | Mean Grid Pos Error | Pole Hit Rate | Top-3 Overlap | Q3 (Top-10) Overlap |
|----------------|:-------:|:---------------:|:--------------:|:-------------------:|:-------------:|:-------------:|:-------------------:|
| 🏆 **Ensemble (Dry / Normal $\le$ 4s, 36 events)** | **0.386** | **0.778** | **0.608** | **2.84** | 30.6% | **63.0%** | **81.1%** |
| **Ensemble (All 38 events, incl. wet-to-dry)** | **0.508** | **0.761** | **0.594** | **2.94** | 31.6% | **61.4%** | 80.3% |
| MAE Regressor (All 38 events) | 0.509 | 0.759 | 0.590 | 2.97 | 31.6% | 58.8% | 80.3% |
| YetiRank, scale-aligned (All 38 events) | 0.522 | 0.754 | 0.588 | 2.98 | **44.7%** | 57.9% | **80.8%** |

* **Leave-One-Event-Out Spread Calibration**: Across the 36 dry OOF events, Bayesian Ridge calibration reduced P90–P10 spread MAE from **`0.363s` → `0.325s`** (and from **`0.701s` → `0.619s`** across all 38 events) while preserving exact grid ordering.

### 2. Blind Holdout — 2025 Dutch Grand Prix (Zandvoort)

Held out from dataset training and calibrator fitting, predicted strictly from pre-qualifying inputs:

* **Blind MAE**: `0.257s` · **Spearman $\rho$**: `0.736` · **Kendall $\tau$**: `0.587` · **Mean Grid Position Error**: `2.95`
* **Calibrated P90–P10 Spread**: `1.452s` vs. Actual `1.321s` *(uncalibrated: `1.075s`)*
* **Front-Row Lockout Nailed**: Predicted **P1 Piastri (`0.000s`)** and **P2 Norris (`+0.030s` vs. actual `+0.012s`)**, plus **Verstappen** within `0.025s` of his actual gap to pole.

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

## 🚧 Challenges I Ran Into

* **Hunting Down Subtle Pre-Qualifying Data Leakage**: Early iterations accidentally retained qualifying sector times (`s1_s`, `s2_s`, `s3_s`), unshifted per-event helper ranks, and qualifying-session median weather as a proxy for weather forecasts. Stripping every in-session artifact and replacing them with practice theoretical bests, normalized practice sector deltas, and measured FP3/FP1 weather made the pipeline genuinely blind — and those new features ended up taking **10 of the top 15 feature-importance slots**.
* **Blending Unitless Ranking Logits with Seconds**: Raw `YetiRank` outputs arbitrary logit scores that blew up predicted P1–P20 spreads to 5+ seconds when averaged directly with `MAE` predictions. Aligning per-event P90–P10 spreads prior to blending fixed the unit mismatch cleanly.
* **Wet-to-Dry Qualifying Outliers**: In changing conditions (like 2023 Spa/Zandvoort or 2024 Silverstone/São Paulo), drivers eliminated on wet tyres in Q1 sit 10–17 seconds off a dry Q3 pole lap. Without winsorizing training targets at `4.0s` and normalizing per-event ranking relevance, just five wet-to-dry weekends dominated gradient updates for dry races.
* **Constructor Rebrands & Sprint Weekends**: Across 2023–2025, AlphaTauri became Visa Cash App RB and then Racing Bulls, Alfa Romeo became Kick Sauber, and Sprint weekends dropped FP2 and FP3 entirely. Building canonical team-name normalization and flexible latest-session fallbacks (`FP3 → FP2 → FP1` + `is_sprint_weekend`) kept multi-season joins clean.

---

## 🏆 Accomplishments I'm Proud Of

* **81.1% Q3 Accuracy & 0.386s Dry MAE Strictly Pre-Qualifying**: Predicting dry qualifying deltas across 36 walk-forward events to within ~3.8 tenths on average — and identifying 8 out of 10 Q3 qualifiers before a single car leaves the pit lane in Q1.
* **44.7% Standalone YetiRank Pole Hit Rate**: Nearly half of all 2024–2025 pole-sitters were ranked P1 out-of-fold by the pole-weighted ranker alone, while the full ensemble beat both individual models across MAE, Spearman $\rho$, Kendall $\tau$, Mean Position Error, and Top-3 overlap.
* **Nailing the 2025 Zandvoort Front Row Within Hundredths**: On the completely unseen 2025 Dutch GP holdout, ApexDelta called Piastri P1 (`0.000s`) and Norris P2 (`+0.030s` vs. `+0.012s` actual) with a calibrated spread within `0.13s` of reality.
* **Zero-Pickle Model & Calibrator Persistence**: Everything persists via native CatBoost `.cbm` files and human-readable JSON posterior parameters (`spread_calibrator/*.json`), verified by exact round-trip unit tests.

---

## 📚 What I Learned

* **Relative & Theoretical Practice Features Beat Raw Lap Times**: Tree models generalize across circuits far better on `fp_theoretical_delta_to_fastest`, `fp_s2_delta_to_fastest`, and `fp_best_delta_to_teammate` than on raw 70s–105s lap times.
* **Ranking and Regression Solve Different Halves of the Problem**: Learning-to-rank (`YetiRank`) is sharper at picking pole position (`44.7%` vs. `31.6%`), whereas `MAE` regression anchors physical time gaps — scale-aligning and combining them gives the best overall grid correlation and podium overlap.
* **Chronological Discipline Changes Everything**: Random K-fold splits leak future car upgrades backward in time; strict expanding walk-forward validation + out-of-fold calibration is essential for honest motorsport modeling.

---

## 🔮 Known Limitations & Roadmap

* **Sudden Q1→Q3 Weather Swings**: Dry practice sessions cannot anticipate rain arriving mid-qualifying. Integrating a live qualifying-hour meteorological rain-probability API is the biggest accuracy unlock for mixed-condition weekends.
* **Practice Tyre Compound Adjustments**: Practice fastest laps set on Hard or Medium tyres look artificially slow compared to Soft-tyre qualifying sims; adjusting practice deltas by compound offset is a natural next feature.
* **Mid-Season Driver Swaps**: Static seasonal rating priors in `data/drivers.py` fall back gracefully to `NaN` for mid-season call-ups (relying on practice telemetry and team priors); dynamic Elo/Bayesian driver ratings updated round-by-round would remove manual curation.

---

## 🚀 Quick Start

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Build 2023–2025 dataset (downloads & caches FastF1 data on first run; add --offline once cached)
python make_quali_dataset.py --years 2023 2024 2025 --holdout-year 2025 --holdout-names Zandvoort Dutch

# 3. Run 38-event walk-forward CV, save OOF predictions, and train final CatBoost ensemble
python train_ensemble_catboost.py --mode preq

# 4. Train Bayesian Ridge spread calibrator on out-of-fold predictions
python train_spread_calibrator.py

# 5. Run blind holdout prediction & evaluation (e.g., 2025 Dutch GP)
python predict_ensemble_holdout.py --year 2025 --gp Zandvoort

# 6. Inspect P90–P10 spread diagnostics & run verification test suite
python analyze_spreads.py
python test_quali_builder.py
```

---

## 📁 Project Structure

```text
ApexDelta/
├── data/
│   ├── build_quali_table.py      # FastF1 extraction: practice pace, sectors, theoretical bests & FP weather
│   ├── drivers.py                # Year-aware (2023–2025) driver ratings & validation checks
│   └── teams.py                  # Year-aware constructor ratings & multi-era team-name normalization
├── spread_calibrator/            # Saved JSON posterior parameters (BayesianRidge + StandardScaler + EB priors)
├── ensemble.py                   # Strict feature hygiene, scale-aligned YetiRank+MAE ensemble & metrics
├── spread_calibrator.py          # Bayesian Ridge + Empirical Bayes spread calibrator (zero-pickle JSON I/O)
├── make_quali_dataset.py         # Multi-season Parquet builder + past-only S2D momentum & circuit history
├── train_ensemble_catboost.py    # Expanding walk-forward CV trainer & OOF prediction generator
├── train_spread_calibrator.py    # Out-of-fold Bayesian Ridge spread calibrator trainer
├── predict_ensemble_holdout.py   # Blind holdout event predictor & predicted-vs-actual grid report
├── analyze_spreads.py            # Actual vs. raw OOF vs. calibrated P90–P10 spread analysis
├── test_quali_builder.py         # Verification suite (builder, leakage guards & calibrator JSON round-trip)
└── requirements.txt              # Python dependencies
```
