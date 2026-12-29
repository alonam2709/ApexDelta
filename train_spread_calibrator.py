"""
Train the Bayesian Ridge Spread Calibrator using genuine out-of-fold (OOF)
ensemble predictions saved by `train_ensemble_catboost.py`.
"""

import argparse

import pandas as pd

from spread_calibrator import SpreadCalibrator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Bayesian Ridge spread calibrator on OOF predictions.")
    parser.add_argument("--data", type=str, default="quali_dataset.parquet")
    parser.add_argument("--oof", type=str, default="oof_predictions_preq.parquet")
    parser.add_argument("--out", type=str, default="spread_calibrator")
    parser.add_argument("--k-eb", type=float, default=5.0, help="Empirical Bayes shrinkage strength")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=== SPREAD CALIBRATOR TRAINING ===")
    df = pd.read_parquet(args.data)
    oof = pd.read_parquet(args.oof)

    merged = df.merge(
        oof[["year", "round", "Driver", "oof_ensemble_pred"]],
        on=["year", "round", "Driver"],
        how="inner",
    )
    valid = merged.dropna(subset=["oof_ensemble_pred", "delta_to_pole_s"]).reset_index(drop=True)
    print(
        f"Loaded {len(valid)} OOF rows across "
        f"{valid.groupby(['year', 'round']).ngroups} events."
    )

    calibrator = SpreadCalibrator(clip_bounds=(0.7, 1.35))
    metrics = calibrator.fit_from_oof(valid, valid["oof_ensemble_pred"].values, k_eb=args.k_eb)

    print("\n=== Leave-One-Event-Out Spread Calibration Summary ===")
    print(f"Events calibrated:         {int(metrics['n_events'])}")
    print(f"Mean true P90-P10 spread:  {metrics['mean_true_spread_s']:.3f}s")
    print(f"Mean raw OOF spread:       {metrics['mean_raw_pred_spread_s']:.3f}s")
    print(f"LOEO Spread MAE (raw):     {metrics['loeo_raw_spread_mae_s']:.3f}s")
    print(f"LOEO Spread MAE (calib):   {metrics['loeo_cal_spread_mae_s']:.3f}s")

    calibrator.save(args.out)
    print(f"\nSaved Bayesian Ridge spread calibrator -> {args.out}/")


if __name__ == "__main__":
    main()
