"""
Build the multi-season F1 qualifying dataset (`quali_dataset.parquet`) with
past-only season-to-date (S2D) form, momentum, teammate-edge, and track history features.
"""

import argparse
from typing import List, Set, Tuple

import fastf1
import numpy as np
import pandas as pd

from data.build_quali_table import build_quali_table_for_event
from data.drivers import driver_ratings_df, validate_driver_table

fastf1.Cache.enable_cache(".fastf1_cache")


def build_events(years: List[int]) -> List[Tuple[int, int]]:
    """Query the official F1 schedule via FastF1 and return (year, round_number) pairs."""
    events: List[Tuple[int, int]] = []
    for y in years:
        sched = fastf1.get_event_schedule(y, include_testing=False)
        for _, row in sched.iterrows():
            rnd = int(row["RoundNumber"])
            if rnd > 0:
                events.append((y, rnd))
    return events


def get_rounds_by_names(year: int, name_parts: List[str]) -> Set[int]:
    """Resolve round numbers in `year` whose EventName matches any substring in `name_parts`."""
    rounds: Set[int] = set()
    try:
        sched = fastf1.get_event_schedule(year, include_testing=False)
        for name in name_parts:
            matches = sched[sched["EventName"].str.contains(str(name), case=False, na=False)]
            for _, row in matches.iterrows():
                rounds.add(int(row["RoundNumber"]))
    except Exception as e:
        print(f"[warn] Could not resolve holdout rounds for {year}: {e}")
    return rounds


def add_season_to_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly past-only (shifted) form, momentum, teammate-gap, and track-history
    features. Current-event target helpers (`_quali_rank`, `_team_best_delta`) are dropped
    before returning so they can never leak into training features.

    Added features:
      - Driver S2D:
          drv_delta_prev, drv_rank_prev, drv_delta_mean_s2d, drv_delta_best_s2d,
          drv_rank_mean_s2d, drv_rounds_so_far,
          drv_delta_last3_mean, drv_rank_last3_mean, drv_delta_trend,
          drv_q3_rate_s2d, drv_teammate_delta_mean_s2d
      - Team S2D:
          team_best_prev, team_best_mean_s2d, team_best_best_s2d, team_rounds_so_far,
          team_best_last3_mean, team_delta_trend
      - Track history across seasons (prior appearances only):
          trk_delta_prev, trk_delta_mean_prior, trk_appearances_prior
    """
    d = df.copy()
    d = d.sort_values(["year", "round", "Driver"]).reset_index(drop=True)

    # Temporary per-event rank (lower = faster); NaN if delta_to_pole_s is unknown (e.g. future/blind event)
    d["_quali_rank"] = (
        d.groupby(["year", "round"])["delta_to_pole_s"]
        .rank(method="first", ascending=True)
    )
    d["_is_q3"] = (d["_quali_rank"] <= 10).where(d["_quali_rank"].notna(), np.nan)

    # ---- TEAM S2D (computed before driver teammate gap) ----
    if "TeamName" in d.columns:
        team_evt = (
            d.groupby(["year", "round", "TeamName"], dropna=False)["delta_to_pole_s"]
            .min()
            .reset_index(name="_team_best_delta")
        )
        team_evt = team_evt.sort_values(["year", "TeamName", "round"])
        gteam = team_evt.groupby(["year", "TeamName"], group_keys=False)

        team_evt["team_best_prev"] = gteam["_team_best_delta"].shift(1)
        team_evt["team_best_mean_s2d"] = gteam["_team_best_delta"].apply(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )
        team_evt["team_best_best_s2d"] = gteam["_team_best_delta"].apply(
            lambda s: s.shift(1).cummin()
        )
        team_evt["team_best_last3_mean"] = gteam["_team_best_delta"].apply(
            lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
        )
        team_evt["team_delta_trend"] = (
            team_evt["team_best_last3_mean"] - team_evt["team_best_mean_s2d"]
        )
        team_evt["team_rounds_so_far"] = gteam.cumcount()

        d = d.merge(team_evt, on=["year", "round", "TeamName"], how="left")
        d["_drv_gap_to_team_best"] = d["delta_to_pole_s"] - d["_team_best_delta"]
    else:
        d["_drv_gap_to_team_best"] = np.nan

    # ---- DRIVER S2D ----
    d = d.sort_values(["year", "Driver", "round"])
    gdrv = d.groupby(["year", "Driver"], group_keys=False)

    d["drv_delta_prev"] = gdrv["delta_to_pole_s"].shift(1)
    d["drv_rank_prev"] = gdrv["_quali_rank"].shift(1)
    d["drv_delta_mean_s2d"] = gdrv["delta_to_pole_s"].apply(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    d["drv_delta_best_s2d"] = gdrv["delta_to_pole_s"].apply(
        lambda s: s.shift(1).cummin()
    )
    d["drv_rank_mean_s2d"] = gdrv["_quali_rank"].apply(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    d["drv_delta_last3_mean"] = gdrv["delta_to_pole_s"].apply(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    )
    d["drv_rank_last3_mean"] = gdrv["_quali_rank"].apply(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    )
    d["drv_delta_trend"] = d["drv_delta_last3_mean"] - d["drv_delta_mean_s2d"]
    d["drv_q3_rate_s2d"] = gdrv["_is_q3"].apply(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    d["drv_teammate_delta_mean_s2d"] = gdrv["_drv_gap_to_team_best"].apply(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    d["drv_rounds_so_far"] = gdrv.cumcount()

    # ---- TRACK history across years (prior appearances only) ----
    d = d.sort_values(["Driver", "track", "year", "round"])
    gtrk = d.groupby(["Driver", "track"], group_keys=False)
    d["trk_delta_prev"] = gtrk["delta_to_pole_s"].shift(1)
    d["trk_delta_mean_prior"] = gtrk["delta_to_pole_s"].apply(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    d["trk_appearances_prior"] = gtrk.cumcount()

    # Drop temporary target-derived helper columns so they can NEVER leak
    d = d.drop(
        columns=["_quali_rank", "_is_q3", "_team_best_delta", "_drv_gap_to_team_best"],
        errors="ignore",
    )

    return d.sort_values(["year", "round", "Driver"]).reset_index(drop=True)


def build_and_save_dataset(
    years: List[int],
    holdout_year: int = 2025,
    holdout_names: List[str] = None,
    out_path: str = "quali_dataset.parquet",
    offline: bool = False,
) -> pd.DataFrame:
    """Build multi-season qualifying dataset, merge driver ratings, add S2D features, and save."""
    if holdout_names is None:
        holdout_names = ["Zandvoort", "Dutch"]

    if offline:
        fastf1.Cache.offline_mode(True)

    all_events = build_events(years)
    holdout_rounds = get_rounds_by_names(holdout_year, holdout_names) if holdout_names else set()
    if holdout_rounds:
        print(f"Holding out {holdout_year} rounds ({holdout_names}): {sorted(holdout_rounds)}")

    events = [(y, r) for (y, r) in all_events if not (y == holdout_year and r in holdout_rounds)]
    print(f"Building qualifying dataset for {len(events)} scheduled events across {years}...")

    frames: List[pd.DataFrame] = []
    for y, rnd in events:
        try:
            df_evt = build_quali_table_for_event(y, rnd)
            if df_evt.empty:
                continue
            if "year" not in df_evt.columns:
                df_evt["year"] = y
            if "round" not in df_evt.columns:
                df_evt["round"] = rnd
            frames.append(df_evt)
            print(f"  Built {y} R{rnd:02d} ({df_evt['track'].iloc[0]}): {len(df_evt)} drivers")
        except Exception as e:
            print(f"  [warn] Skipping {y} R{rnd:02d}: {e}")

    if not frames:
        raise RuntimeError("No events were built; exiting without saving.")

    df = pd.concat(frames, ignore_index=True)

    # Merge year-aware driver ratings
    ratings_frames: List[pd.DataFrame] = []
    for y in sorted(df["year"].unique()):
        try:
            rates = driver_ratings_df(year=int(y)).copy()
            validate_driver_table(rates)
            rates["year"] = int(y)
            ratings_frames.append(rates)
        except Exception as e:
            print(f"  [warn] Ratings missing for {y}: {e}")

    if ratings_frames:
        ratings = pd.concat(ratings_frames, ignore_index=True)
        df = df.merge(ratings, on=["Driver", "year"], how="left")

    # Add past-only season-to-date and track history features
    df = add_season_to_date_features(df)

    # Safety re-check: ensure holdout rounds are excluded
    if holdout_rounds:
        before = len(df)
        df = df[~((df["year"] == holdout_year) & (df["round"].isin(holdout_rounds)))].reset_index(drop=True)
        if len(df) != before:
            print(f"Removed {before - len(df)} holdout rows in safety check.")

    df.to_parquet(out_path, index=False)
    print(f"Saved {out_path}: {len(df)} rows x {len(df.columns)} columns across {df.groupby(['year', 'round']).ngroups} events.")
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build multi-season F1 qualifying dataset.")
    parser.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025])
    parser.add_argument("--holdout-year", type=int, default=2025)
    parser.add_argument("--holdout-names", type=str, nargs="*", default=["Zandvoort", "Dutch"])
    parser.add_argument("--out", type=str, default="quali_dataset.parquet")
    parser.add_argument("--offline", action="store_true", help="Use local FastF1 cache only")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_and_save_dataset(
        years=args.years,
        holdout_year=args.holdout_year,
        holdout_names=args.holdout_names,
        out_path=args.out,
        offline=args.offline,
    )
