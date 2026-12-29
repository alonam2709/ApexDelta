"""
Shared CatBoost Qualifying Ensemble (YetiRank + MAE) with strict feature hygiene,
scale-aligned adaptive blending, and qualifying evaluation metrics.
"""

import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor, Pool
from scipy.stats import kendalltau, spearmanr

# Columns that must NEVER be used as model inputs (direct targets, sector times
# that sum to best_q_lap_s, or target-derived intermediate helpers).
ALWAYS_DROP = {
    "delta_to_pole_s",
    "best_q_lap_s",
    "pole_time_s",
    "lap_end",
    "Position",
    "s1_s",
    "s2_s",
    "s3_s",
    "quali_rank",
    "team_best_delta",
    "_quali_rank",
    "_is_q3",
    "_team_best_delta",
    "_drv_gap_to_team_best",
    "Q1",
    "Q2",
    "Q3",
}

# Redundant 1-to-1 metadata aliases (already captured by Driver and TeamName)
REDUNDANT_META_COLS = {
    "team_full_name",
    "team_color",
    "team_country",
    "driver_name",
    "team_name",
}

# Columns only known DURING qualifying (allowed in mid-Q mode, dropped in pre-Q mode).
LAP_CONTEXT = {
    "session_minutes",
    "lap_airtemp",
    "lap_tracktemp",
    "lap_humidity",
    "lap_windspeed",
    "lap_winddirection",
    "lap_wind_sin",
    "lap_wind_cos",
    "airtemp",
    "tracktemp",
    "humidity",
    "windspeed",
    "winddirection",
    "cars_ontrack_concurrent_excl_self",
    "stint_laps_before_best",
    "outlap_duration_s",
    "tyre_life",
    "fresh_tyre",
    "compound",
    "session_part",
}


def pick_features(df: pd.DataFrame, mode: str = "preq") -> Tuple[List[str], List[str]]:
    """
    Select valid input feature columns and categorical columns for the requested mode:
      - 'preq': strictly pre-qualifying (zero qualifying-session leakage)
      - 'midq': includes in-session qualifying context (still drops direct targets & sectors)
    """
    if mode not in ("preq", "midq"):
        raise ValueError("mode must be 'preq' or 'midq'")

    drop = set(ALWAYS_DROP) | set(REDUNDANT_META_COLS)
    if mode == "preq":
        drop |= LAP_CONTEXT

    feats = [c for c in df.columns if c not in drop]
    cats = [
        c for c in feats
        if pd.api.types.is_object_dtype(df[c])
        or pd.api.types.is_string_dtype(df[c])
        or isinstance(df[c].dtype, pd.CategoricalDtype)
    ]
    return feats, cats


def prepare_feature_matrix(
    df: pd.DataFrame,
    feat_cols: List[str],
    cat_cols: List[str],
) -> Tuple[pd.DataFrame, List[int]]:
    """
    Align and sanitize a DataFrame into CatBoost-ready feature matrix X and
    categorical column indices.
    """
    X = pd.DataFrame(index=df.index)
    cat_set = set(cat_cols)

    for c in feat_cols:
        if c not in df.columns:
            X[c] = "NA" if c in cat_set else np.nan
        elif c in cat_set:
            s = df[c].astype("object").where(df[c].notna(), "NA").astype(str)
            X[c] = s.replace({"nan": "NA", "None": "NA", "<NA>": "NA"})
        else:
            if pd.api.types.is_bool_dtype(df[c]):
                X[c] = df[c].astype("float64")
            else:
                X[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")

    cat_idx = [feat_cols.index(c) for c in cat_cols if c in feat_cols]
    return X, cat_idx


def per_event_minshift(pred: np.ndarray, groups_df: pd.DataFrame) -> np.ndarray:
    """Shift predictions so each (year, round) event has min = 0.0."""
    out = np.asarray(pred, dtype=np.float64).copy()
    gdf = groups_df.reset_index(drop=True)
    for idx in gdf.groupby(["year", "round"]).groups.values():
        arr_idx = np.asarray(list(idx), dtype=int)
        out[arr_idx] -= out[arr_idx].min()
    return out


def align_ranker_scale_to_mae(
    rank_gap: np.ndarray,
    mae_norm: np.ndarray,
    groups_df: pd.DataFrame,
) -> np.ndarray:
    """
    Map unitless YetiRank gap scores (already negated & min-shifted so P1 = 0)
    onto the MAE regressor's per-event seconds scale using robust P90-P10 spread.
    Preserves YetiRank's exact ordering while keeping ensemble blending in seconds.
    """
    out = np.asarray(rank_gap, dtype=np.float64).copy()
    mae = np.asarray(mae_norm, dtype=np.float64)
    gdf = groups_df.reset_index(drop=True)

    for idx in gdf.groupby(["year", "round"]).groups.values():
        arr_idx = np.asarray(list(idx), dtype=int)
        if len(arr_idx) < 2:
            continue
        r_vals = out[arr_idx] - out[arr_idx].min()
        m_vals = mae[arr_idx] - mae[arr_idx].min()

        r_span = float(np.percentile(r_vals, 90) - np.percentile(r_vals, 10))
        m_span = float(np.percentile(m_vals, 90) - np.percentile(m_vals, 10))

        if r_span <= 1e-6:
            r_span = float(r_vals.max() - r_vals.min())
        if m_span <= 1e-6:
            m_span = float(m_vals.max() - m_vals.min())

        if r_span > 1e-6 and m_span > 1e-6:
            out[arr_idx] = r_vals * (m_span / r_span)
        else:
            out[arr_idx] = r_vals
    return out


def calculate_prediction_spread(predictions: np.ndarray, groups_df: pd.DataFrame) -> float:
    """Calculate the average P90-P10 spread of predictions per event."""
    spreads: List[float] = []
    gdf = groups_df.reset_index(drop=True)
    for idx in gdf.groupby(["year", "round"]).groups.values():
        arr_idx = np.asarray(list(idx), dtype=int)
        if len(arr_idx) > 2:
            spreads.append(
                float(np.percentile(predictions[arr_idx], 90) - np.percentile(predictions[arr_idx], 10))
            )
    return float(np.mean(spreads)) if spreads else 0.0


def calculate_prediction_confidence(
    rank_scaled: np.ndarray,
    mae_norm: np.ndarray,
    groups_df: pd.DataFrame,
) -> Dict[str, float]:
    """Compute rank-agreement (Spearman) and spread consistency diagnostics."""
    try:
        corr = spearmanr(rank_scaled, mae_norm).statistic
        agreement = float(corr) if corr is not None and math.isfinite(corr) else 0.0
    except Exception:
        agreement = 0.0

    rank_spread = calculate_prediction_spread(rank_scaled, groups_df)
    mae_spread = calculate_prediction_spread(mae_norm, groups_df)

    gdf = groups_df.reset_index(drop=True)
    rank_vars, mae_vars = [], []
    for idx in gdf.groupby(["year", "round"]).groups.values():
        arr_idx = np.asarray(list(idx), dtype=int)
        if len(arr_idx) > 2:
            rank_vars.append(float(np.var(rank_scaled[arr_idx])))
            mae_vars.append(float(np.var(mae_norm[arr_idx])))

    return {
        "agreement": agreement,
        "rank_spread": rank_spread,
        "mae_spread": mae_spread,
        "rank_consistency": 1.0 / (1.0 + float(np.mean(rank_vars))) if rank_vars else 0.5,
        "mae_consistency": 1.0 / (1.0 + float(np.mean(mae_vars))) if mae_vars else 0.5,
    }


def adaptive_ensemble_weights(
    rank_scaled: np.ndarray,
    mae_norm: np.ndarray,
    groups_df: pd.DataFrame,
) -> Tuple[float, float]:
    """
    Choose adaptive blend weights for scale-aligned YetiRank vs MAE predictions.
    """
    metrics = calculate_prediction_confidence(rank_scaled, mae_norm, groups_df)

    # Start slightly favoring MAE for absolute gap accuracy while leveraging YetiRank for order
    rank_weight = 0.45
    mae_weight = 0.55

    if metrics["agreement"] < 0.7:
        if metrics["rank_consistency"] > metrics["mae_consistency"]:
            rank_weight += 0.15
            mae_weight -= 0.15
        else:
            mae_weight += 0.15
            rank_weight -= 0.15

    consistency_diff = metrics["rank_consistency"] - metrics["mae_consistency"]
    rank_weight += 0.1 * consistency_diff
    mae_weight -= 0.1 * consistency_diff

    rank_weight = max(0.2, min(0.8, rank_weight))
    mae_weight = 1.0 - rank_weight
    return float(rank_weight), float(mae_weight)


def evaluate_event_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups_df: pd.DataFrame,
) -> Dict[str, float]:
    """
    Compute qualifying-specific evaluation metrics averaged across events:
      - mae_s: Mean Absolute Error in seconds
      - spearman: True Spearman rank correlation (scipy.stats.spearmanr)
      - kendall: Kendall's tau rank correlation
      - mean_pos_err: Mean Absolute Grid Position Error (in grid places)
      - pole_hit_rate: Fraction of events where predicted P1 == actual P1
      - top3_overlap: Average fraction of actual top-3 captured in predicted top-3
      - top10_overlap: Average fraction of actual Q3 (top-10) captured in predicted top-10
      - true_p90_p10_s / pred_p90_p10_s: Actual vs predicted P90-P10 spread in seconds
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    gdf = groups_df.reset_index(drop=True)

    spearmans, kendalls, pos_errs = [], [], []
    pole_hits, top3_hits, top10_hits = [], [], []
    true_spreads, pred_spreads = [], []

    for idx in gdf.groupby(["year", "round"]).groups.values():
        arr_idx = np.asarray(list(idx), dtype=int)
        if arr_idx.size < 3:
            continue
        yt = y_t[arr_idx]
        yp = y_p[arr_idx]

        sp = spearmanr(yt, yp).statistic
        if sp is not None and math.isfinite(sp):
            spearmans.append(float(sp))

        kt = kendalltau(yt, yp).statistic
        if kt is not None and math.isfinite(kt):
            kendalls.append(float(kt))

        # Grid ranks (1 = fastest)
        true_rank = pd.Series(yt).rank(method="first", ascending=True).values
        pred_rank = pd.Series(yp).rank(method="first", ascending=True).values
        pos_errs.append(float(np.mean(np.abs(true_rank - pred_rank))))

        true_order = np.argsort(yt)
        pred_order = np.argsort(yp)
        pole_hits.append(1.0 if pred_order[0] == true_order[0] else 0.0)
        k3 = min(3, len(arr_idx))
        k10 = min(10, len(arr_idx))
        top3_hits.append(len(set(pred_order[:k3]) & set(true_order[:k3])) / k3)
        top10_hits.append(len(set(pred_order[:k10]) & set(true_order[:k10])) / k10)

        true_spreads.append(float(np.percentile(yt, 90) - np.percentile(yt, 10)))
        pred_spreads.append(float(np.percentile(yp, 90) - np.percentile(yp, 10)))

    return {
        "mae_s": float(np.mean(np.abs(y_t - y_p))),
        "spearman": float(np.mean(spearmans)) if spearmans else float("nan"),
        "kendall": float(np.mean(kendalls)) if kendalls else float("nan"),
        "mean_pos_err": float(np.mean(pos_errs)) if pos_errs else float("nan"),
        "pole_hit_rate": float(np.mean(pole_hits)) if pole_hits else float("nan"),
        "top3_overlap": float(np.mean(top3_hits)) if top3_hits else float("nan"),
        "top10_overlap": float(np.mean(top10_hits)) if top10_hits else float("nan"),
        "true_p90_p10_s": float(np.mean(true_spreads)) if true_spreads else float("nan"),
        "pred_p90_p10_s": float(np.mean(pred_spreads)) if pred_spreads else float("nan"),
    }


def _make_group_ids_and_relevance(
    y: np.ndarray,
    groups_df: pd.DataFrame,
    max_delta_clip: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    CatBoost YetiRank requires:
      1) Rows grouped contiguously by group_id (sorted by year, round).
      2) Higher relevance = better (pole gets 1.0, slowest car gets 0.0).

    Per-event normalization on clipped deltas prevents wet-to-dry sessions
    (where Q1-vs-Q3 gaps can exceed 10s) from dominating ranking gradients.
    """
    gdf = groups_df[["year", "round"]].reset_index(drop=True)
    sort_order = np.lexsort((gdf["round"].values, gdf["year"].values))

    gdf_s = gdf.iloc[sort_order].reset_index(drop=True)
    y_s = np.clip(np.asarray(y, dtype=np.float64)[sort_order], 0.0, max_delta_clip)

    gid = (
        gdf_s["year"].astype(str).str.cat(gdf_s["round"].astype(str), sep="-")
        .astype("category")
        .cat.codes.values
    )

    # Normalized [0, 1] per-event relevance: pole = 1.0, slowest = 0.0
    y_rel = np.zeros_like(y_s)
    for idx in gdf_s.groupby(["year", "round"]).groups.values():
        arr_idx = np.asarray(list(idx), dtype=int)
        span = float(y_s[arr_idx].max() - y_s[arr_idx].min())
        if span > 1e-6:
            y_rel[arr_idx] = (y_s[arr_idx].max() - y_s[arr_idx]) / span
        else:
            y_rel[arr_idx] = 0.0

    return sort_order, gid, y_rel


class EnsembleQualifyingPredictor:
    """
    Ensemble of CatBoostRanker (YetiRank) + CatBoostRegressor (MAE) with
    scale-aligned adaptive weighting.
    """

    def __init__(self) -> None:
        self.rank_model: Optional[CatBoostRanker] = None
        self.mae_model: Optional[CatBoostRegressor] = None
        self.feature_cols: Optional[List[str]] = None
        self.categorical_cols: Optional[List[str]] = None
        self.cat_idx: Optional[List[int]] = None

    def train(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_cols: List[str],
        groups_df: pd.DataFrame,
        iters: int = 400,
        seed: int = 42,
        target_clip_s: float = 4.0,
    ) -> None:
        """Train YetiRank (on normalized per-event relevance) and MAE regressor."""
        feat_cols = list(X.columns)
        X_clean, cat_idx = prepare_feature_matrix(X, feat_cols, cat_cols)

        # Sort rows by event for CatBoostRanker group contiguity
        sort_order, gid_sorted, y_rel_sorted = _make_group_ids_and_relevance(
            y, groups_df, max_delta_clip=target_clip_s
        )
        X_rank = X_clean.iloc[sort_order].reset_index(drop=True)

        self.rank_model = CatBoostRanker(
            loss_function="YetiRank",
            depth=5,
            learning_rate=0.04,
            l2_leaf_reg=5.0,
            iterations=iters,
            random_seed=seed,
            thread_count=-1,
            allow_writing_files=False,
            verbose=False,
        )
        self.rank_model.fit(
            Pool(X_rank, y_rel_sorted, group_id=gid_sorted, cat_features=cat_idx)
        )

        # Winsorize extreme wet-to-dry Q1 outliers during training only (evaluation uses raw y)
        y_train = np.clip(np.asarray(y, dtype=np.float64), 0.0, target_clip_s)
        self.mae_model = CatBoostRegressor(
            loss_function="MAE",
            depth=5,
            learning_rate=0.04,
            l2_leaf_reg=5.0,
            iterations=iters,
            random_seed=seed,
            thread_count=-1,
            allow_writing_files=False,
            verbose=False,
        )
        self.mae_model.fit(Pool(X_clean, y_train, cat_features=cat_idx))

        self.feature_cols = feat_cols
        self.categorical_cols = [c for c in cat_cols if c in feat_cols]
        self.cat_idx = cat_idx

    def predict(
        self,
        df_or_X: pd.DataFrame,
        groups_df: pd.DataFrame,
        adaptive_weights: bool = True,
    ) -> Tuple[np.ndarray, Dict]:
        """Predict per-event delta to pole (seconds) using scale-aligned YetiRank + MAE."""
        if (
            self.rank_model is None
            or self.mae_model is None
            or self.feature_cols is None
            or self.categorical_cols is None
        ):
            raise RuntimeError("Models not loaded or trained.")

        X_clean, cat_idx = prepare_feature_matrix(df_or_X, self.feature_cols, self.categorical_cols)
        pool = Pool(X_clean, cat_features=cat_idx)

        # YetiRank predicts higher = faster, so negate to get gap direction (lower = faster)
        rank_raw = np.asarray(self.rank_model.predict(pool), dtype=np.float64)
        mae_raw = np.asarray(self.mae_model.predict(pool), dtype=np.float64)

        mae_norm = per_event_minshift(mae_raw, groups_df)
        rank_gap = per_event_minshift(-rank_raw, groups_df)
        rank_scaled = align_ranker_scale_to_mae(rank_gap, mae_norm, groups_df)

        if adaptive_weights:
            rank_weight, mae_weight = adaptive_ensemble_weights(rank_scaled, mae_norm, groups_df)
        else:
            rank_weight, mae_weight = 0.5, 0.5

        ensemble_pred = per_event_minshift(
            rank_weight * rank_scaled + mae_weight * mae_norm,
            groups_df,
        )

        metadata = {
            "rank_predictions": rank_scaled,
            "mae_predictions": mae_norm,
            "rank_weight": rank_weight,
            "mae_weight": mae_weight,
            "confidence_metrics": calculate_prediction_confidence(rank_scaled, mae_norm, groups_df),
        }
        return ensemble_pred, metadata

    def save(self, model_prefix: str) -> None:
        """Persist CatBoost models and JSON feature metadata."""
        if (
            self.rank_model is None
            or self.mae_model is None
            or self.feature_cols is None
            or self.categorical_cols is None
            or self.cat_idx is None
        ):
            raise RuntimeError("Models not trained yet. Call train() first.")

        self.rank_model.save_model(f"{model_prefix}_rank.cbm")
        self.mae_model.save_model(f"{model_prefix}_mae.cbm")

        meta = {
            "feature_cols": self.feature_cols,
            "categorical_cols": self.categorical_cols,
            "cat_idx": self.cat_idx,
        }
        with open(f"{model_prefix}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def load(self, model_prefix: str) -> None:
        """Load CatBoost models and JSON feature metadata."""
        self.rank_model = CatBoostRanker()
        self.rank_model.load_model(f"{model_prefix}_rank.cbm")

        self.mae_model = CatBoostRegressor()
        self.mae_model.load_model(f"{model_prefix}_mae.cbm")

        with open(f"{model_prefix}_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.feature_cols = meta["feature_cols"]
        self.categorical_cols = meta["categorical_cols"]
        self.cat_idx = meta["cat_idx"]
