"""
End-to-end verification tests for ApexDelta:
  1. Single-event qualifying + pre-qualifying practice table builder
  2. Strict pre-qualifying leakage guard
  3. Past-only season-to-date momentum & teammate-edge features
  4. Bayesian Ridge SpreadCalibrator JSON save/load round-trip
"""

import tempfile
import fastf1
import numpy as np
import pandas as pd

from data.build_quali_table import build_quali_table_for_event
from ensemble import ALWAYS_DROP, LAP_CONTEXT, pick_features
from make_quali_dataset import add_season_to_date_features
from spread_calibrator import SpreadCalibrator

fastf1.Cache.enable_cache(".fastf1_cache")
fastf1.Cache.offline_mode(True)


def test_quali_builder() -> pd.DataFrame:
    df = build_quali_table_for_event(2024, "Bahrain")

    assert df["Driver"].is_unique, "Expected one row per driver"
    assert abs(df["delta_to_pole_s"].min()) < 1e-9, "Pole delta min should be 0.0"
    assert pd.api.types.is_datetime64_any_dtype(df["lap_end"]), "lap_end must be datetime"

    # Mid-Q traffic & tyre features
    for col in ("cars_ontrack_concurrent_excl_self", "stint_laps_before_best", "outlap_duration_s"):
        assert col in df.columns, f"Missing column: {col}"
    assert (df["cars_ontrack_concurrent_excl_self"] >= 0).all()
    assert df["cars_ontrack_concurrent_excl_self"].max() <= 20
    slb = df["stint_laps_before_best"].dropna()
    assert (slb >= 0).all() and slb.max() <= 10
    od = df["outlap_duration_s"].dropna()
    assert (od > 0).all() and od.max() < 600

    # New leak-free pre-qualifying features
    expected_new = [
        "fp_best_delta_to_fastest",
        "fp_s1_delta_to_fastest",
        "fp_s2_delta_to_fastest",
        "fp_s3_delta_to_fastest",
        "fp_theoretical_best_s",
        "fp_theoretical_delta_to_fastest",
        "fp_best_vs_theoretical_gap",
        "fp_total_laps",
        "fp_best_delta_to_teammate",
        "fp3_delta_to_teammate",
        "fp_latest_airtemp",
        "fp_latest_tracktemp",
        "fp_latest_humidity",
        "fp_latest_windspeed",
        "fp_latest_wind_sin",
        "fp_latest_wind_cos",
        "fp_track_disruptions",
        "is_sprint_weekend",
    ]
    missing = [c for c in expected_new if c not in df.columns]
    assert not missing, f"Missing new pre-qualifying features: {missing}"
    assert df["fp_theoretical_delta_to_fastest"].notna().sum() >= 15
    assert df["fp_latest_tracktemp"].notna().all()

    print(f"[PASS] test_quali_builder ({len(df)} drivers, {len(df.columns)} columns)")
    return df


def test_leakage_guard(sample_df: pd.DataFrame) -> None:
    # Simulate two consecutive rounds so S2D features populate
    r1 = sample_df.copy()
    r2 = sample_df.copy()
    r2["round"] = int(r1["round"].iloc[0]) + 1
    r2["delta_to_pole_s"] = np.nan  # Blind future qualifying session

    combined = add_season_to_date_features(pd.concat([r1, r2], ignore_index=True))

    # Verify temporary target helpers were dropped
    for forbidden in ("quali_rank", "team_best_delta", "_quali_rank", "_team_best_delta"):
        assert forbidden not in combined.columns, f"Leaked helper column present: {forbidden}"

    # Verify new S2D features exist and populated on round 2 using only round 1
    r2_out = combined[combined["round"] == int(r1["round"].iloc[0]) + 1]
    for col in (
        "drv_delta_last3_mean",
        "drv_rank_last3_mean",
        "drv_delta_trend",
        "drv_q3_rate_s2d",
        "drv_teammate_delta_mean_s2d",
        "team_best_last3_mean",
        "team_delta_trend",
    ):
        assert col in combined.columns, f"Missing new S2D feature: {col}"
        assert r2_out[col].notna().all(), f"Expected {col} to be populated for round 2"

    # Verify pick_features in preq mode excludes ALL targets, sectors, and in-session qualifying data
    preq_feats, _ = pick_features(combined, mode="preq")
    leaked = set(preq_feats) & (ALWAYS_DROP | LAP_CONTEXT)
    assert not leaked, f"Leaked columns found in preq features: {leaked}"

    print(f"[PASS] test_leakage_guard ({len(preq_feats)} strictly pre-qualifying features)")


def test_calibrator_roundtrip() -> None:
    rng = np.random.default_rng(42)
    rows = []
    for rnd in range(1, 13):
        track = ["Bahrain Grand Prix", "Monaco Grand Prix", "Italian Grand Prix"][rnd % 3]
        for i in range(20):
            true_d = i * 0.08 + rng.normal(0, 0.03)
            rows.append({
                "year": 2024,
                "round": rnd,
                "track": track,
                "Driver": f"D{i:02d}",
                "TeamName": f"T{i // 2}",
                "practice_best_overall": 90.0 + i * 0.09,
                "fp_latest_tracktemp": 20.0 + (rnd % 3) * 10.0,
                "is_sprint_weekend": 0.0,
                "delta_to_pole_s": max(0.0, true_d),
                "oof_pred": max(0.0, true_d * 1.35 + rng.normal(0, 0.04)),
            })
    df_syn = pd.DataFrame(rows)

    cal = SpreadCalibrator(clip_bounds=(0.6, 1.4))
    metrics = cal.fit_from_oof(df_syn, df_syn["oof_pred"].values)
    assert metrics["loeo_cal_spread_mae_s"] <= metrics["loeo_raw_spread_mae_s"], (
        f"Calibrator did not improve synthetic spread MAE: {metrics}"
    )

    ev = df_syn[df_syn["round"] == 1].copy()
    pred_before, meta_before = cal.calibrate_predictions(ev["oof_pred"].values, ev, use_shrinkage=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        cal.save(tmpdir)
        cal2 = SpreadCalibrator()
        cal2.load(tmpdir)
        pred_after, meta_after = cal2.calibrate_predictions(ev["oof_pred"].values, ev, use_shrinkage=True)

    assert np.allclose(pred_before, pred_after, atol=1e-9), "Calibrator save/load mismatch"
    assert abs(float(meta_before["log_s_std"]) - float(meta_after["log_s_std"])) < 1e-9
    # Strict order preservation
    assert np.array_equal(np.argsort(ev["oof_pred"].values), np.argsort(pred_after))

    print("[PASS] test_calibrator_roundtrip (exact BayesianRidge JSON save/load & order preservation)")


if __name__ == "__main__":
    sample = test_quali_builder()
    test_leakage_guard(sample)
    test_calibrator_roundtrip()
    print("\nAll ApexDelta tests passed.")
