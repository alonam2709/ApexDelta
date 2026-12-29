"""
Train and walk-forward cross-validate the CatBoost Qualifying Ensemble
(YetiRank + MAE) from `quali_dataset.parquet`.

Also saves genuine out-of-fold (OOF) predictions to `oof_predictions_<mode>.parquet`
so `train_spread_calibrator.py` can fit the Bayesian Ridge spread calibrator with zero
in-sample leakage.
"""

import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ensemble import (
    EnsembleQualifyingPredictor,
    evaluate_event_predictions,
    pick_features,
    prepare_feature_matrix,
)


def build_walkforward_splits(
    df: pd.DataFrame,
    min_history_events: int = 8,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Expanding-window chronological walk-forward CV across all seasons:
    for each event (year, round) once at least `min_history_events` prior events exist,
    train on strictly earlier events and validate on the current event.
    """
    ordered = df[["year", "round"]].drop_duplicates().sort_values(["year", "round"]).reset_index(drop=True)
    event_order = list(zip(ordered["year"].tolist(), ordered["round"].tolist()))

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(min_history_events, len(event_order)):
        val_y, val_r = event_order[i]
        train_mask = (df["year"] < val_y) | ((df["year"] == val_y) & (df["round"] < val_r))
        valid_mask = (df["year"] == val_y) & (df["round"] == val_r)
        if train_mask.sum() > 0 and valid_mask.sum() > 0:
            splits.append((df.index[train_mask].values, df.index[valid_mask].values))
    return splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CatBoost Qualifying Ensemble.")
    parser.add_argument("--data", type=str, default="quali_dataset.parquet")
    parser.add_argument("--mode", type=str, choices=["preq", "midq"], default="preq")
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-history-events", type=int, default=22)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_parquet(args.data)
    df = df.dropna(subset=["delta_to_pole_s"]).sort_values(["year", "round", "Driver"]).reset_index(drop=True)
    print(
        f"Loaded {args.data}: {len(df)} rows across "
        f"{df.groupby(['year', 'round']).ngroups} events ({sorted(df['year'].unique().tolist())})"
    )

    feat_cols, cat_cols = pick_features(df, args.mode)
    X, _ = prepare_feature_matrix(df, feat_cols, cat_cols)
    y = df["delta_to_pole_s"].values.astype(np.float64)
    print(f"Mode: {args.mode} | Features: {len(feat_cols)} ({len(cat_cols)} categorical)")

    splits = build_walkforward_splits(df, min_history_events=args.min_history_events)
    if not splits:
        raise SystemExit("Not enough events for walk-forward CV.")

    oof_ens = np.full(len(df), np.nan, dtype=np.float64)
    oof_rank = np.full(len(df), np.nan, dtype=np.float64)
    oof_mae = np.full(len(df), np.nan, dtype=np.float64)

    fold_metrics: List[Dict[str, float]] = []
    weights_used: List[Tuple[float, float]] = []

    print(f"\n=== Expanding Walk-Forward CV [{args.mode}] ({len(splits)} events) ===")
    for i, (tr, va) in enumerate(splits, 1):
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        ytr, yva = y[tr], y[va]
        gtr = df.iloc[tr][["year", "round"]].reset_index(drop=True)
        gva = df.iloc[va][["year", "round"]].reset_index(drop=True)

        model = EnsembleQualifyingPredictor()
        model.train(Xtr, ytr, cat_cols, gtr, iters=args.iters, seed=args.seed)

        pred_ens, meta = model.predict(Xva, gva, adaptive_weights=True)
        oof_ens[va] = pred_ens
        oof_rank[va] = meta["rank_predictions"]
        oof_mae[va] = meta["mae_predictions"]
        weights_used.append((meta["rank_weight"], meta["mae_weight"]))

        m = evaluate_event_predictions(yva, pred_ens, gva)
        fold_metrics.append(m)

        ev_y = int(df.iloc[va[0]]["year"])
        ev_r = int(df.iloc[va[0]]["round"])
        ev_t = str(df.iloc[va[0]]["track"])
        print(
            f"Fold {i:02d} ({ev_y} R{ev_r:02d} {ev_t[:22]:22s}): "
            f"MAE={m['mae_s']:.3f}s | Spearman={m['spearman']:.3f} | "
            f"PosErr={m['mean_pos_err']:.2f} | W=[R:{meta['rank_weight']:.2f}, M:{meta['mae_weight']:.2f}]"
        )

    # Overall OOF summary across all validated events + dry/normal sessions (P90-P10 <= 4s)
    oof_mask = ~np.isnan(oof_ens)
    oof_df = df.loc[oof_mask, ["year", "round"]].reset_index(drop=True)
    y_oof = y[oof_mask]

    summary_ens = evaluate_event_predictions(y_oof, oof_ens[oof_mask], oof_df)
    summary_rank = evaluate_event_predictions(y_oof, oof_rank[oof_mask], oof_df)
    summary_mae = evaluate_event_predictions(y_oof, oof_mae[oof_mask], oof_df)

    # Also report dry/normal session subset (excludes wet-to-dry sessions with >4s Q1-Q3 spread)
    ev_spreads = (
        df.loc[oof_mask]
        .groupby(["year", "round"])["delta_to_pole_s"]
        .transform(lambda s: s.quantile(0.9) - s.quantile(0.1))
    )
    dry_mask = oof_mask.copy()
    dry_mask[oof_mask] = (ev_spreads.values <= 4.0)
    dry_df = df.loc[dry_mask, ["year", "round"]].reset_index(drop=True)
    summary_dry = evaluate_event_predictions(y[dry_mask], oof_ens[dry_mask], dry_df)

    print("\n==== Walk-Forward OOF Summary (All Validated Events) ====")
    for label, s in [
        ("Ensemble (YetiRank+MAE)", summary_ens),
        ("YetiRank (scale-aligned)", summary_rank),
        ("MAE Regressor", summary_mae),
    ]:
        print(
            f"{label:25s}: MAE={s['mae_s']:.3f}s | Spearman={s['spearman']:.3f} | "
            f"Kendall={s['kendall']:.3f} | PosErr={s['mean_pos_err']:.2f} | "
            f"Pole={s['pole_hit_rate']*100:.1f}% | Top3={s['top3_overlap']*100:.1f}% | "
            f"Q3={s['top10_overlap']*100:.1f}% | P90-P10={s['pred_p90_p10_s']:.2f}s (true {s['true_p90_p10_s']:.2f}s)"
        )
    print(
        f"{'Ensemble (Dry <=4s)':25s}: MAE={summary_dry['mae_s']:.3f}s | Spearman={summary_dry['spearman']:.3f} | "
        f"Kendall={summary_dry['kendall']:.3f} | PosErr={summary_dry['mean_pos_err']:.2f} | "
        f"Pole={summary_dry['pole_hit_rate']*100:.1f}% | Top3={summary_dry['top3_overlap']*100:.1f}% | "
        f"Q3={summary_dry['top10_overlap']*100:.1f}% | P90-P10={summary_dry['pred_p90_p10_s']:.2f}s (true {summary_dry['true_p90_p10_s']:.2f}s)"
    )

    avg_rw = float(np.mean([w[0] for w in weights_used]))
    print(f"Average ensemble weights: Rank={avg_rw:.3f}, MAE={1.0 - avg_rw:.3f}")

    # Save OOF predictions for leak-free spread calibrator training
    oof_out = df[["year", "round", "Driver"]].copy()
    oof_out["oof_ensemble_pred"] = oof_ens
    oof_out["oof_rank_pred"] = oof_rank
    oof_out["oof_mae_pred"] = oof_mae
    oof_path = f"oof_predictions_{args.mode}.parquet"
    oof_out.to_parquet(oof_path, index=False)
    print(f"\nSaved out-of-fold predictions -> {oof_path}")

    # Train final ensemble on full dataset
    print("\n=== Training final ensemble on full training dataset ===")
    final_model = EnsembleQualifyingPredictor()
    final_model.train(X, y, cat_cols, df[["year", "round"]], iters=args.iters, seed=args.seed)

    model_prefix = f"catboost_quali_ensemble_{args.mode}"
    final_model.save(model_prefix)
    print(f"Saved ensemble -> {model_prefix}_rank.cbm, {model_prefix}_mae.cbm, {model_prefix}_meta.json")

    # Feature importance snapshot (top 15 from MAE model)
    importances = final_model.mae_model.get_feature_importance()
    top_idx = np.argsort(importances)[::-1][:15]
    print("\nTop 15 Features (MAE model importance):")
    for idx in top_idx:
        print(f"  {feat_cols[idx]:35s} {importances[idx]:.2f}")


if __name__ == "__main__":
    main()
