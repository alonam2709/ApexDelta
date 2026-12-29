"""
Analyze actual vs out-of-fold predicted vs calibrated qualifying spreads (P90 - P10)
across all validated events.
"""

import argparse

import numpy as np
import pandas as pd

from spread_calibrator import SpreadCalibrator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze actual vs predicted qualifying spreads.")
    parser.add_argument("--data", type=str, default="quali_dataset.parquet")
    parser.add_argument("--oof", type=str, default="oof_predictions_preq.parquet")
    parser.add_argument("--calibrator-dir", type=str, default="spread_calibrator")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.data)
    oof = pd.read_parquet(args.oof)

    merged = df.merge(
        oof[["year", "round", "Driver", "oof_ensemble_pred"]],
        on=["year", "round", "Driver"],
        how="inner",
    ).dropna(subset=["oof_ensemble_pred", "delta_to_pole_s"])

    calibrator = SpreadCalibrator()
    calibrator.load(args.calibrator_dir)

    actual_spreads, raw_spreads, cal_spreads = [], [], []
    for (year, rnd), grp in merged.groupby(["year", "round"]):
        y_true = grp["delta_to_pole_s"].values
        y_raw = grp["oof_ensemble_pred"].values
        y_cal, _ = calibrator.calibrate_predictions(y_raw, grp, use_shrinkage=True)

        actual_spreads.append(float(np.percentile(y_true, 90) - np.percentile(y_true, 10)))
        raw_spreads.append(float(np.percentile(y_raw, 90) - np.percentile(y_raw, 10)))
        cal_spreads.append(float(np.percentile(y_cal, 90) - np.percentile(y_cal, 10)))

    print("=== QUALIFYING SPREAD ANALYSIS (P90 - P10) ===")
    print(f"Events analyzed:      {len(actual_spreads)}")
    print(f"Actual spread:        {np.mean(actual_spreads):.3f}s ± {np.std(actual_spreads):.3f}s")
    print(f"Raw OOF spread:       {np.mean(raw_spreads):.3f}s ± {np.std(raw_spreads):.3f}s")
    print(f"Calibrated spread:    {np.mean(cal_spreads):.3f}s ± {np.std(cal_spreads):.3f}s")
    print(f"Raw spread MAE:       {np.mean(np.abs(np.array(raw_spreads) - np.array(actual_spreads))):.3f}s")
    print(f"Calibrated spread MAE:{np.mean(np.abs(np.array(cal_spreads) - np.array(actual_spreads))):.3f}s")


if __name__ == "__main__":
    main()
