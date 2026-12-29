"""
Predict qualifying grid and calibrated delta-to-pole gaps for a held-out Grand Prix
using the trained CatBoost ensemble and Bayesian Ridge spread calibrator.

Guarantees zero target leakage during season-to-date feature computation by blanking
the holdout event's true `delta_to_pole_s` before computing historical form features.
"""

import argparse

import fastf1
import numpy as np
import pandas as pd

from data.build_quali_table import build_quali_table_for_event
from data.drivers import driver_ratings_df, validate_driver_table
from ensemble import EnsembleQualifyingPredictor, evaluate_event_predictions
from make_quali_dataset import add_season_to_date_features
from spread_calibrator import SpreadCalibrator

fastf1.Cache.enable_cache(".fastf1_cache")

S2D_PREFIXES = ("drv_", "team_", "trk_")
S2D_EXTRA = {"quali_rank", "team_best_delta", "_quali_rank", "_is_q3", "_team_best_delta", "_drv_gap_to_team_best"}


def strip_s2d(df: pd.DataFrame) -> pd.DataFrame:
    """Drop previously computed S2D columns so they can be recomputed cleanly."""
    cols = [c for c in df.columns if c.startswith(S2D_PREFIXES) or c in S2D_EXTRA]
    return df.drop(columns=cols, errors="ignore")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict qualifying order on a held-out F1 event.")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--gp", type=str, default="Zandvoort")
    parser.add_argument("--data", type=str, default="quali_dataset.parquet")
    parser.add_argument("--model-prefix", type=str, default="catboost_quali_ensemble_preq")
    parser.add_argument("--calibrator-dir", type=str, default="spread_calibrator")
    parser.add_argument("--offline", action="store_true", help="Use local FastF1 cache only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.offline:
        fastf1.Cache.offline_mode(True)

    # 1) Load historical training dataset (strictly excludes holdout event)
    base = pd.read_parquet(args.data)

    # 2) Build raw event table for holdout GP and attach year-specific driver ratings
    evt = build_quali_table_for_event(args.year, args.gp)
    rates = driver_ratings_df(year=args.year)
    validate_driver_table(rates)
    evt = evt.merge(rates, on="Driver", how="left")

    holdout_round = int(evt["round"].iloc[0])
    event_name = str(evt["track"].iloc[0])

    # Keep true qualifying deltas ONLY for post-hoc evaluation after prediction
    true_deltas = evt[["Driver", "delta_to_pole_s"]].rename(columns={"delta_to_pole_s": "actual_delta_s"}).copy()

    # 3) Compute strictly past-only S2D features (blank holdout delta_to_pole_s + exclude any rounds >= holdout in same year)
    base_prior = base[~((base["year"] == args.year) & (base["round"] >= holdout_round))].copy()
    evt_blind = evt.copy()
    evt_blind["delta_to_pole_s"] = np.nan

    both = pd.concat([strip_s2d(base_prior), strip_s2d(evt_blind)], ignore_index=True)
    both = add_season_to_date_features(both)

    df_evt = both[(both["year"] == args.year) & (both["round"] == holdout_round)].reset_index(drop=True)

    # 4) Load trained ensemble and predict
    ensemble = EnsembleQualifyingPredictor()
    ensemble.load(args.model_prefix)
    yhat_raw, metadata = ensemble.predict(df_evt, df_evt[["year", "round"]], adaptive_weights=True)

    # 5) Apply Bayesian Ridge spread calibration
    calibrator = SpreadCalibrator()
    calibrator.load(args.calibrator_dir)
    yhat_cal, calib_meta = calibrator.calibrate_predictions(yhat_raw, df_evt, use_shrinkage=True)

    df_evt["pred_delta_raw_s"] = yhat_raw
    df_evt["pred_delta_s"] = yhat_cal
    df_evt["rank_pred"] = metadata["rank_predictions"]
    df_evt["mae_pred"] = metadata["mae_predictions"]

    # Attach actual qualifying results purely for reporting holdout accuracy
    df_evt = df_evt.merge(true_deltas, on="Driver", how="left")
    df_evt["actual_pos"] = df_evt["actual_delta_s"].rank(method="first", ascending=True).astype("Int64")

    out = df_evt.sort_values("pred_delta_s").reset_index(drop=True)
    out["pred_pos"] = np.arange(1, len(out) + 1)

    print("=== APEXDELTA HOLDOUT QUALIFYING PREDICTION ===")
    print(f"Event: {args.year} R{holdout_round:02d} — {event_name}")
    print(
        f"Ensemble Weights: Rank={metadata['rank_weight']:.3f}, MAE={metadata['mae_weight']:.3f} | "
        f"Model Agreement (Spearman): {metadata['confidence_metrics']['agreement']:.3f}"
    )
    print(
        f"Spread Calibration ({calib_meta['mode']}): "
        f"P90-P10 {calib_meta['s_pred_original']:.3f}s -> {calib_meta['s_final']:.3f}s "
        f"(T={calib_meta['temperature']:.3f}, cluster={calib_meta['track_cluster']}, "
        f"temp={calib_meta['temp_bucket']})"
    )

    display_cols = ["pred_pos", "Driver", "TeamName", "pred_delta_s", "actual_pos", "actual_delta_s"]
    print("\nPredicted vs Actual Grid:")
    print(
        out[display_cols].to_string(
            index=False,
            formatters={
                "pred_delta_s": lambda v: f"{v:.3f}s",
                "actual_delta_s": lambda v: f"{v:.3f}s" if pd.notna(v) else "N/A",
            },
        )
    )

    if out["actual_delta_s"].notna().all():
        m_raw = evaluate_event_predictions(out["actual_delta_s"].values, out["pred_delta_raw_s"].values, out[["year", "round"]])
        m_cal = evaluate_event_predictions(out["actual_delta_s"].values, out["pred_delta_s"].values, out[["year", "round"]])
        print("\n=== Holdout Evaluation (Strictly Blind Pre-Qualifying) ===")
        print(
            f"Calibrated: MAE={m_cal['mae_s']:.3f}s | Spearman={m_cal['spearman']:.3f} | "
            f"Kendall={m_cal['kendall']:.3f} | Mean Pos Err={m_cal['mean_pos_err']:.2f} | "
            f"Top-3={m_cal['top3_overlap']*100:.0f}% | Top-10={m_cal['top10_overlap']*100:.0f}% | "
            f"P90-P10={m_cal['pred_p90_p10_s']:.3f}s (Actual: {m_cal['true_p90_p10_s']:.3f}s)"
        )
        print(
            f"Uncalibrated: MAE={m_raw['mae_s']:.3f}s | P90-P10={m_raw['pred_p90_p10_s']:.3f}s"
        )


if __name__ == "__main__":
    main()
