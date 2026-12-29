"""
Qualifying table builder using FastF1.

Builds a tidy one-row-per-driver qualifying table for a single Grand Prix event,
combining:
  - Qualifying target (best clean lap from highest segment reached: Q3 > Q2 > Q1)
  - In-session qualifying context (for mid-qualifying analysis only; dropped in pre-Q mode)
  - Pre-qualifying practice pace, sector deltas, theoretical best laps, long-run pace,
    and teammate gaps from FP1 / FP2 / FP3
  - Measured pre-qualifying practice weather and track evolution (zero qualifying weather leakage)
  - Normalized team ratings
"""

import datetime
from typing import Dict, Iterable, List, Optional, Tuple

import fastf1
import numpy as np
import pandas as pd
from fastf1.core import Laps as F1Laps, Session as F1Session

from .teams import normalize_team_name, team_ratings_df


# ---- 1) Qualifying session helpers -----------------------------------------

def _resolve_session_start(qsession: F1Session) -> pd.Timestamp:
    """
    Resolve an absolute session-start timestamp for a FastF1 Session so
    relative lap timestamps can be aligned with weather timelines.
    """
    try:
        t0 = getattr(qsession, "t0_date", None)
        ss = getattr(qsession, "session_start_time", None)
        if t0 is not None:
            start_ts = pd.to_datetime(t0)
            if ss is not None and not pd.isna(ss):
                start_ts = start_ts + pd.to_timedelta(ss)
            return start_ts
    except Exception:
        pass

    for attr in ("date", "session_date", "session_start", "session_start_time"):
        try:
            val = getattr(qsession, attr, None)
            if val is not None:
                return pd.to_datetime(val)
        except Exception:
            continue

    try:
        ev = getattr(qsession, "event", None) or {}
        for key in ("SessionDate", "EventDate", "Date", "session_date", "date"):
            val = ev.get(key) if isinstance(ev, dict) else None
            if val is not None:
                return pd.to_datetime(val)
    except Exception:
        pass

    return pd.Timestamp("1970-01-01")


def _clean_quali_laps(laps: F1Laps) -> F1Laps:
    """
    Keep only representative green-flag qualifying laps:
      - accurate timing rows
      - not deleted by stewards
      - within 107% quicklap threshold
      - excluding pit in/out laps
      - green flag track status ('1')
    """
    laps = laps.pick_accurate()
    try:
        laps = laps.pick_not_deleted()
    except Exception:
        if "Deleted" in laps.columns:
            laps = laps[laps["Deleted"].fillna(False) == False]
    laps = laps.pick_quicklaps().pick_wo_box()
    try:
        laps = laps.pick_track_status("1")
    except Exception:
        laps = laps[laps["TrackStatus"].fillna("").str.contains("1")]
    return laps


def _best_clean_lap(laps: F1Laps) -> Optional[pd.Series]:
    """Return the fastest clean lap for a single driver within a session part."""
    laps = _clean_quali_laps(laps)
    if len(laps) == 0:
        return None
    return laps.pick_fastest()


def _best_q_by_part(qsession: F1Session) -> pd.DataFrame:
    """
    Build one row per driver with their best clean lap from the highest
    qualifying part reached (Q3 > Q2 > Q1).
    """
    try:
        q1, q2, q3 = qsession.laps.split_qualifying_sessions()
    except Exception:
        q1, q2, q3 = qsession.laps, None, None

    session_start_ts = _resolve_session_start(qsession)

    parts: List[pd.DataFrame] = []
    for name, qlaps in [("Q1", q1), ("Q2", q2), ("Q3", q3)]:
        if qlaps is None or len(qlaps) == 0:
            continue

        rows = []
        for drv in qlaps["Driver"].dropna().unique():
            drv_laps: F1Laps = qlaps.pick_drivers(drv)
            lap: Optional[pd.Series] = _best_clean_lap(drv_laps)
            if lap is None:
                continue

            t = lap["Time"]
            if pd.isna(t):
                lap_end = pd.NaT
                session_minutes = None
            else:
                if isinstance(t, (pd.Timedelta, datetime.timedelta)):
                    lap_end = session_start_ts + pd.to_timedelta(t)
                else:
                    try:
                        lap_end = pd.to_datetime(t)
                    except Exception:
                        try:
                            lap_end = session_start_ts + pd.to_timedelta(t)
                        except Exception:
                            lap_end = pd.NaT
                session_minutes = (
                    (lap_end - session_start_ts).total_seconds() / 60.0
                    if pd.notna(lap_end)
                    else None
                )

            rows.append({
                "Driver": lap["Driver"],
                "session_part": name,
                "best_q_lap_s": lap["LapTime"].total_seconds(),
                "s1_s": lap["Sector1Time"].total_seconds() if pd.notna(lap["Sector1Time"]) else None,
                "s2_s": lap["Sector2Time"].total_seconds() if pd.notna(lap["Sector2Time"]) else None,
                "s3_s": lap["Sector3Time"].total_seconds() if pd.notna(lap["Sector3Time"]) else None,
                "compound": lap.get("Compound", None),
                "fresh_tyre": lap.get("FreshTyre", None),
                "tyre_life": lap.get("TyreLife", None),
                "lap_end": lap_end,
                "session_minutes": session_minutes,
            })

        if rows:
            parts.append(pd.DataFrame(rows))

    if not parts:
        return pd.DataFrame(columns=[
            "Driver", "session_part", "best_q_lap_s", "s1_s", "s2_s", "s3_s",
            "compound", "fresh_tyre", "tyre_life", "lap_end", "session_minutes",
        ])

    df = pd.concat(parts, ignore_index=True)
    part_rank = {"Q3": 3, "Q2": 2, "Q1": 1}
    df["part_rank"] = df["session_part"].map(part_rank)
    df.sort_values(
        ["Driver", "part_rank", "best_q_lap_s"],
        ascending=[True, False, True],
        inplace=True,
    )
    df = df.drop_duplicates(subset=["Driver"], keep="first")
    return df


def _median_weather(session: F1Session) -> Dict[str, Optional[float]]:
    """Session-level median weather summary with safe fallbacks."""
    out: Dict[str, Optional[float]] = {
        "airtemp": None,
        "tracktemp": None,
        "humidity": None,
        "windspeed": None,
        "winddirection": None,
        "rainfall": None,
    }
    try:
        cols = [
            c for c in ["AirTemp", "TrackTemp", "Humidity", "WindSpeed", "WindDirection", "Rainfall"]
            if c in session.weather_data.columns
        ]
        wx = session.weather_data[cols].copy()
        med = wx.median(numeric_only=True)
        out.update({
            "airtemp": float(med["AirTemp"]) if "AirTemp" in med and pd.notna(med["AirTemp"]) else None,
            "tracktemp": float(med["TrackTemp"]) if "TrackTemp" in med and pd.notna(med["TrackTemp"]) else None,
            "humidity": float(med["Humidity"]) if "Humidity" in med and pd.notna(med["Humidity"]) else None,
            "windspeed": float(med["WindSpeed"]) if "WindSpeed" in med and pd.notna(med["WindSpeed"]) else None,
            "winddirection": float(med["WindDirection"]) if "WindDirection" in med and pd.notna(med["WindDirection"]) else None,
        })
        if "Rainfall" in wx.columns and len(wx) > 0:
            out["rainfall"] = float(wx["Rainfall"].astype(float).mean())
    except Exception:
        pass
    return out


def _attach_per_lap_weather(qsession: F1Session, quali_df: pd.DataFrame) -> pd.DataFrame:
    """Join qualifying weather at each driver's best lap end-time (mid-Q context)."""
    want = ["Time", "AirTemp", "TrackTemp", "Humidity", "WindSpeed", "WindDirection"]
    try:
        wx = qsession.weather_data[want].copy().sort_values("Time")
        laps = quali_df.copy()
        if "lap_end" not in laps.columns:
            raise ValueError("lap_end column missing")
        # Align weather relative Time to absolute timestamps if needed
        session_start_ts = _resolve_session_start(qsession)
        if pd.api.types.is_timedelta64_dtype(wx["Time"]):
            wx["Time"] = session_start_ts + wx["Time"]
        laps = laps.sort_values("lap_end").rename(columns={"lap_end": "Time"})
        merged = pd.merge_asof(laps, wx, on="Time", direction="nearest")
        merged = merged.rename(columns={
            "AirTemp": "lap_airtemp",
            "TrackTemp": "lap_tracktemp",
            "Humidity": "lap_humidity",
            "WindSpeed": "lap_windspeed",
            "WindDirection": "lap_winddirection",
        })
        rad = np.deg2rad(merged["lap_winddirection"].astype(float))
        merged["lap_wind_sin"] = np.sin(rad)
        merged["lap_wind_cos"] = np.cos(rad)
        merged = merged.rename(columns={"Time": "lap_end"})
        return merged
    except Exception:
        out = quali_df.copy()
        for c in [
            "lap_airtemp", "lap_tracktemp", "lap_humidity",
            "lap_windspeed", "lap_winddirection", "lap_wind_sin", "lap_wind_cos",
        ]:
            if c not in out.columns:
                out[c] = np.nan
        return out


def _add_traffic_and_tyre_features(qsession: F1Session, quali_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add in-session traffic and tyre-usage depth features (mid-Q context):
      - cars_ontrack_concurrent_excl_self: other cars on track at push lap end
      - stint_laps_before_best: laps completed in stint prior to push lap
      - outlap_duration_s: duration of the warm-up lap immediately before push lap
    """
    if ("lap_end" not in quali_df.columns) or ("session_part" not in quali_df.columns):
        return quali_df

    session_start_ts = _resolve_session_start(qsession)
    try:
        q1, q2, q3 = qsession.laps.split_qualifying_sessions()
    except Exception:
        q1, q2, q3 = qsession.laps, None, None

    part_map = {"Q1": q1, "Q2": q2, "Q3": q3}

    out = quali_df.copy()
    out["cars_ontrack_concurrent_excl_self"] = 0
    out["stint_laps_before_best"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["outlap_duration_s"] = np.nan

    for part_name, qlaps in part_map.items():
        if qlaps is None or len(qlaps) == 0:
            continue

        laps_all = qlaps.dropna(subset=["LapTime"]).copy()
        if pd.api.types.is_timedelta64_dtype(laps_all["Time"]):
            laps_all["lap_end_abs"] = session_start_ts + pd.to_timedelta(laps_all["Time"])
        else:
            t_abs = pd.to_datetime(laps_all["Time"], errors="coerce")
            t_rel = pd.to_timedelta(laps_all["Time"], errors="coerce")
            laps_all["lap_end_abs"] = t_abs.fillna(session_start_ts + t_rel)

        laps_all["lap_start_abs"] = laps_all["lap_end_abs"] - pd.to_timedelta(laps_all["LapTime"])

        if "PitOutTime" in laps_all.columns:
            laps_all = laps_all.sort_values(["Driver", "lap_end_abs"]).copy()
            laps_all["stint_id"] = (
                laps_all.groupby("Driver")["PitOutTime"]
                .apply(lambda s: s.notna().astype(int).cumsum())
                .reset_index(level=0, drop=True)
            )
        else:
            laps_all["stint_id"] = laps_all.groupby("Driver").ngroup() + 1

        laps_all["stint_pos"] = laps_all.groupby(["Driver", "stint_id"]).cumcount() + 1

        sel = out["session_part"].eq(part_name)
        for i in out.index[sel]:
            drv = out.at[i, "Driver"]
            t = out.at[i, "lap_end"]
            if pd.isna(t):
                continue

            concurrent = ((laps_all["lap_start_abs"] <= t) & (laps_all["lap_end_abs"] >= t)).sum()
            out.at[i, "cars_ontrack_concurrent_excl_self"] = max(0, int(concurrent) - 1)

            g = laps_all[laps_all["Driver"] == drv]
            if g.empty:
                continue
            j = (g["lap_end_abs"] - t).abs().idxmin()
            stint_id = g.at[j, "stint_id"]
            stint_pos = g.at[j, "stint_pos"]

            out.at[i, "stint_laps_before_best"] = pd.NA if pd.isna(stint_pos) else int(stint_pos) - 1

            same_stint = g[g["stint_id"] == stint_id].sort_values("lap_end_abs")
            prev_rows = same_stint[same_stint["lap_end_abs"] < g.at[j, "lap_end_abs"]]
            if not prev_rows.empty:
                out.at[i, "outlap_duration_s"] = float(
                    pd.to_timedelta(prev_rows.iloc[-1]["LapTime"]).total_seconds()
                )

    return out


# ---- 2) Pre-qualifying practice, weather & track evolution helpers ---------

def _count_track_disruptions(session: F1Session) -> int:
    """Count non-green track status events (yellow, SC, VSC, red flag) in a practice session."""
    try:
        ts = getattr(session, "track_status", None)
        if ts is None or len(ts) == 0 or "Status" not in ts.columns:
            return 0
        # Status '1' = AllClear (green); 2=Yellow, 4=SC, 5=Red, 6=VSC, 7=VSC Ending
        non_green = ts["Status"].astype(str).isin({"2", "4", "5", "6"})
        return int(non_green.sum())
    except Exception:
        return 0


def _extract_practice_bundle(year: int, gp: int | str) -> Tuple[pd.DataFrame, Dict[str, Optional[float]]]:
    """
    Load FP1, FP2, FP3 once per event and extract:
      1) Per-driver practice pace, sector deltas, theoretical best laps, and long-run pace.
      2) Event-level pre-qualifying weather (latest practice session before qualifying),
         track evolution (FP1 -> FP3), track disruptions, and sprint-weekend indicator.

    All outputs are strictly knowable BEFORE qualifying starts (zero target leakage).
    """
    practice_frames: List[pd.DataFrame] = []
    session_fastest: Dict[str, float] = {}
    session_weather: Dict[str, Dict[str, Optional[float]]] = {}
    available_sessions: List[str] = []
    total_disruptions = 0

    for session_name in ["FP1", "FP2", "FP3"]:
        prefix = session_name.lower()
        try:
            session = fastf1.get_session(year, gp, session_name)
            session.load(telemetry=False, laps=True, weather=True, messages=True)
            laps = session.laps.pick_accurate()
            try:
                laps = laps.pick_not_deleted()
            except Exception:
                if "Deleted" in laps.columns:
                    laps = laps[laps["Deleted"].fillna(False) == False]
            laps = laps.dropna(subset=["LapTime"])
            if len(laps) == 0:
                continue

            available_sessions.append(session_name)
            session_weather[session_name] = _median_weather(session)
            total_disruptions += _count_track_disruptions(session)

            fastest_lap_time = laps["LapTime"].min().total_seconds()
            session_fastest[session_name] = fastest_lap_time
            positions = laps.groupby("Driver")["LapTime"].min().rank(method="min")

            driver_features: Dict[str, Dict[str, Optional[float]]] = {}
            for driver in laps["Driver"].dropna().unique():
                driver_laps = laps[laps["Driver"] == driver]
                if len(driver_laps) == 0:
                    continue

                best_lap = driver_laps["LapTime"].min().total_seconds()
                pos = positions.get(driver, None)
                delta_to_fastest = best_lap - fastest_lap_time
                laps_completed = len(driver_laps)

                cutoff_time = best_lap * 1.07
                rep_laps = driver_laps[driver_laps["LapTime"].dt.total_seconds() <= cutoff_time]
                avg_lap = (
                    rep_laps["LapTime"].mean().total_seconds()
                    if len(rep_laps) > 0
                    else best_lap
                )

                # Long run pace (5+ consecutive representative laps)
                long_run_pace: Optional[float] = None
                if len(rep_laps) >= 5:
                    lap_numbers = rep_laps["LapNumber"].sort_values()
                    consecutive_groups: List[List[float]] = []
                    current_group = [lap_numbers.iloc[0]]
                    for k in range(1, len(lap_numbers)):
                        if lap_numbers.iloc[k] == lap_numbers.iloc[k - 1] + 1:
                            current_group.append(lap_numbers.iloc[k])
                        else:
                            if len(current_group) >= 5:
                                consecutive_groups.append(current_group)
                            current_group = [lap_numbers.iloc[k]]
                    if len(current_group) >= 5:
                        consecutive_groups.append(current_group)

                    if consecutive_groups:
                        long_run_times = [
                            rep_laps[rep_laps["LapNumber"].isin(grp)]["LapTime"].mean().total_seconds()
                            for grp in consecutive_groups
                        ]
                        long_run_pace = min(long_run_times)

                s1_best = (
                    driver_laps["Sector1Time"].min().total_seconds()
                    if not driver_laps["Sector1Time"].isna().all()
                    else None
                )
                s2_best = (
                    driver_laps["Sector2Time"].min().total_seconds()
                    if not driver_laps["Sector2Time"].isna().all()
                    else None
                )
                s3_best = (
                    driver_laps["Sector3Time"].min().total_seconds()
                    if not driver_laps["Sector3Time"].isna().all()
                    else None
                )

                driver_features[driver] = {
                    f"{prefix}_best_lap_s": best_lap,
                    f"{prefix}_position": float(pos) if pos is not None and pd.notna(pos) else None,
                    f"{prefix}_delta_to_fastest": delta_to_fastest,
                    f"{prefix}_laps_completed": float(laps_completed),
                    f"{prefix}_avg_lap_s": avg_lap,
                    f"{prefix}_long_run_pace": long_run_pace,
                    f"{prefix}_sector1_best": s1_best,
                    f"{prefix}_sector2_best": s2_best,
                    f"{prefix}_sector3_best": s3_best,
                }

            if driver_features:
                practice_frames.append(pd.DataFrame.from_dict(driver_features, orient="index"))

        except Exception:
            # Sprint weekends legitimately lack FP2 and FP3
            continue

    # Merge per-driver practice frames
    if practice_frames:
        result = practice_frames[0]
        for df_p in practice_frames[1:]:
            result = result.merge(df_p, left_index=True, right_index=True, how="outer")

        best_lap_cols = [c for c in result.columns if c.endswith("_best_lap_s")]
        pos_cols = [c for c in result.columns if c.endswith("_position")]
        laps_cols = [c for c in result.columns if c.endswith("_laps_completed")]
        long_run_cols = [c for c in result.columns if c.endswith("_long_run_pace")]
        s1_cols = [c for c in result.columns if c.endswith("_sector1_best")]
        s2_cols = [c for c in result.columns if c.endswith("_sector2_best")]
        s3_cols = [c for c in result.columns if c.endswith("_sector3_best")]

        if best_lap_cols:
            result["practice_best_overall"] = result[best_lap_cols].min(axis=1)
            weekend_best = result["practice_best_overall"].min()
            result["fp_best_delta_to_fastest"] = result["practice_best_overall"] - weekend_best
            result["practice_consistency"] = result[best_lap_cols].std(axis=1)

        if "fp1_best_lap_s" in result.columns and "fp3_best_lap_s" in result.columns:
            result["practice_improvement"] = result["fp3_best_lap_s"] - result["fp1_best_lap_s"]

        if pos_cols:
            result["practice_avg_position"] = result[pos_cols].mean(axis=1)

        if laps_cols:
            result["fp_total_laps"] = result[laps_cols].fillna(0).sum(axis=1)

        if long_run_cols:
            best_long_run = result[long_run_cols].min(axis=1)
            result["practice_long_run_rank"] = best_long_run.rank(method="min")

        # Theoretical best lap and normalized practice sector deltas (leak-free replacement for quali s1/s2/s3)
        if s1_cols and s2_cols and s3_cols:
            best_s1 = result[s1_cols].min(axis=1)
            best_s2 = result[s2_cols].min(axis=1)
            best_s3 = result[s3_cols].min(axis=1)
            result["fp_s1_delta_to_fastest"] = best_s1 - best_s1.min()
            result["fp_s2_delta_to_fastest"] = best_s2 - best_s2.min()
            result["fp_s3_delta_to_fastest"] = best_s3 - best_s3.min()

            theo_best = best_s1 + best_s2 + best_s3
            result["fp_theoretical_best_s"] = theo_best
            result["fp_theoretical_delta_to_fastest"] = theo_best - theo_best.min()
            if "practice_best_overall" in result.columns:
                result["fp_best_vs_theoretical_gap"] = result["practice_best_overall"] - theo_best

        result.reset_index(inplace=True)
        result.rename(columns={"index": "Driver"}, inplace=True)
    else:
        result = pd.DataFrame()

    # Event-level pre-qualifying weather (latest practice session before qualifying)
    latest_wx: Dict[str, Optional[float]] = {}
    for s_name in ("FP3", "FP2", "FP1"):
        if s_name in session_weather:
            latest_wx = session_weather[s_name]
            break

    wind_dir = latest_wx.get("winddirection")
    wind_sin = float(np.sin(np.deg2rad(wind_dir))) if wind_dir is not None else None
    wind_cos = float(np.cos(np.deg2rad(wind_dir))) if wind_dir is not None else None

    # Track & temperature evolution from FP1 to FP3
    track_improvement: Optional[float] = None
    grip_level: Optional[float] = None
    if "FP1" in session_fastest and "FP3" in session_fastest and session_fastest["FP1"] > 0:
        track_improvement = session_fastest["FP1"] - session_fastest["FP3"]
        grip_level = float(np.clip(track_improvement / session_fastest["FP1"] * 100.0, 0.0, 5.0))

    fp1_wx = session_weather.get("FP1", {})
    fp3_wx = session_weather.get("FP3", {})
    fp_tracktemp_delta = (
        float(fp3_wx["tracktemp"]) - float(fp1_wx["tracktemp"])
        if fp1_wx.get("tracktemp") is not None and fp3_wx.get("tracktemp") is not None
        else None
    )
    fp_airtemp_delta = (
        float(fp3_wx["airtemp"]) - float(fp1_wx["airtemp"])
        if fp1_wx.get("airtemp") is not None and fp3_wx.get("airtemp") is not None
        else None
    )

    is_sprint = 1.0 if ("FP1" in available_sessions and "FP2" not in available_sessions and "FP3" not in available_sessions) else 0.0

    event_context: Dict[str, Optional[float]] = {
        "fp_latest_airtemp": latest_wx.get("airtemp"),
        "fp_latest_tracktemp": latest_wx.get("tracktemp"),
        "fp_latest_humidity": latest_wx.get("humidity"),
        "fp_latest_windspeed": latest_wx.get("windspeed"),
        "fp_latest_wind_sin": wind_sin,
        "fp_latest_wind_cos": wind_cos,
        "fp_latest_rainfall": latest_wx.get("rainfall"),
        "fp_tracktemp_delta_fp1_fp3": fp_tracktemp_delta,
        "fp_airtemp_delta_fp1_fp3": fp_airtemp_delta,
        "track_improvement_fp1_fp3": track_improvement,
        "track_grip_level": grip_level,
        "fp_track_disruptions": float(total_disruptions),
        "is_sprint_weekend": is_sprint,
    }

    return result, event_context


# ---- 3) Build one-event qualifying table -----------------------------------

def build_quali_table_for_event(year: int, gp: int | str) -> pd.DataFrame:
    """
    Return a tidy qualifying table for a single event (one row per driver).
    `gp` may be a round number or event name (e.g., "Bahrain", "Zandvoort").
    """
    q = fastf1.get_session(year, gp, "Q")
    q.load(telemetry=False, laps=True, weather=True, messages=True)

    meta = {
        "year": year,
        "round": int(q.event["RoundNumber"]),
        "track": q.event["EventName"],
        "country": q.event.get("Country", None),
    }

    # Target & mid-Q context
    quali = _best_q_by_part(q)
    quali = _attach_per_lap_weather(q, quali)
    q_wx = _median_weather(q)
    quali = quali.assign(
        airtemp=q_wx["airtemp"],
        tracktemp=q_wx["tracktemp"],
        humidity=q_wx["humidity"],
        windspeed=q_wx["windspeed"],
        winddirection=q_wx["winddirection"],
    )
    quali = _add_traffic_and_tyre_features(q, quali)

    # Target variable
    pole = quali["best_q_lap_s"].min()
    quali["pole_time_s"] = pole
    quali["delta_to_pole_s"] = quali["best_q_lap_s"] - pole

    # Strictly pre-qualifying practice, weather, and track evolution features
    try:
        practice_features, event_context = _extract_practice_bundle(year, gp)
        if not practice_features.empty:
            quali = quali.merge(practice_features, on="Driver", how="left")
        for key, value in event_context.items():
            quali[key] = value
    except Exception as e:
        print(f"[warn] Could not extract practice bundle for {year} {gp}: {e}")

    # Merge official session results (TeamName, Position) and normalized team ratings
    try:
        cols = ["Abbreviation", "TeamName", "Position"]
        keep = [c for c in cols if c in q.results.columns]
        res = q.results[keep].rename(columns={"Abbreviation": "Driver"})
        quali = quali.merge(res, on="Driver", how="left")

        if "TeamName" in quali.columns:
            quali["TeamName"] = quali["TeamName"].apply(normalize_team_name)
            team_ratings = team_ratings_df(year)
            quali = quali.merge(team_ratings, on="TeamName", how="left")

            # Teammate-relative practice pace (isolates driver execution from car pace)
            if "practice_best_overall" in quali.columns:
                team_fp_best = quali.groupby("TeamName")["practice_best_overall"].transform("min")
                quali["fp_best_delta_to_teammate"] = quali["practice_best_overall"] - team_fp_best
            if "fp3_best_lap_s" in quali.columns:
                team_fp3_best = quali.groupby("TeamName")["fp3_best_lap_s"].transform("min")
                quali["fp3_delta_to_teammate"] = quali["fp3_best_lap_s"] - team_fp3_best
    except Exception as e:
        print(f"[warn] Could not merge session results or team data: {e}")

    for k, v in meta.items():
        quali[k] = v

    # Ordered column schema
    base_cols = [
        "year", "round", "track", "country",
        "Driver", "TeamName", "session_part", "best_q_lap_s", "delta_to_pole_s",
        "s1_s", "s2_s", "s3_s", "compound", "fresh_tyre", "tyre_life",
        "stint_laps_before_best", "outlap_duration_s",
        "session_minutes", "lap_end",
        "cars_ontrack_concurrent_excl_self",
        "lap_airtemp", "lap_tracktemp", "lap_humidity", "lap_windspeed", "lap_winddirection",
        "lap_wind_sin", "lap_wind_cos",
        "airtemp", "tracktemp", "humidity", "windspeed", "winddirection",
        "pole_time_s",
    ]

    team_cols = [
        "team_full_name", "team_country", "team_color",
        "team_constructor_rating", "team_reliability", "team_development",
        "team_qualifying_strength", "team_race_pace",
    ]

    practice_cols = [
        "fp1_best_lap_s", "fp1_position", "fp1_delta_to_fastest", "fp1_laps_completed",
        "fp1_avg_lap_s", "fp1_long_run_pace", "fp1_sector1_best", "fp1_sector2_best", "fp1_sector3_best",
        "fp2_best_lap_s", "fp2_position", "fp2_delta_to_fastest", "fp2_laps_completed",
        "fp2_avg_lap_s", "fp2_long_run_pace", "fp2_sector1_best", "fp2_sector2_best", "fp2_sector3_best",
        "fp3_best_lap_s", "fp3_position", "fp3_delta_to_fastest", "fp3_laps_completed",
        "fp3_avg_lap_s", "fp3_long_run_pace", "fp3_sector1_best", "fp3_sector2_best", "fp3_sector3_best",
        "practice_best_overall", "fp_best_delta_to_fastest", "practice_improvement",
        "practice_avg_position", "practice_consistency", "practice_long_run_rank",
        "fp_total_laps",
        "fp_s1_delta_to_fastest", "fp_s2_delta_to_fastest", "fp_s3_delta_to_fastest",
        "fp_theoretical_best_s", "fp_theoretical_delta_to_fastest", "fp_best_vs_theoretical_gap",
        "fp_best_delta_to_teammate", "fp3_delta_to_teammate",
    ]

    preq_weather_track_cols = [
        "fp_latest_airtemp", "fp_latest_tracktemp", "fp_latest_humidity",
        "fp_latest_windspeed", "fp_latest_wind_sin", "fp_latest_wind_cos",
        "fp_latest_rainfall", "fp_tracktemp_delta_fp1_fp3", "fp_airtemp_delta_fp1_fp3",
        "track_improvement_fp1_fp3", "track_grip_level",
        "fp_track_disruptions", "is_sprint_weekend",
    ]

    all_possible_cols = base_cols + team_cols + practice_cols + preq_weather_track_cols
    if "Position" in quali.columns:
        all_possible_cols.append("Position")

    cols = [c for c in all_possible_cols if c in quali.columns]
    return quali[cols]


# ---- 4) Multi-event dataset helper -----------------------------------------

def build_quali_dataset(
    events: Iterable[Tuple[int, int | str]],
    ratings_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build and concatenate qualifying tables for multiple (year, gp) pairs."""
    frames = []
    for year, gp in events:
        try:
            frames.append(build_quali_table_for_event(year, gp))
        except Exception as e:
            print(f"[warn] Skipping {year} {gp} due to: {e}")
    data = pd.concat(frames, ignore_index=True)
    if ratings_df is not None:
        data = data.merge(ratings_df, on="Driver", how="left")
    return data
