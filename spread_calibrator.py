"""
Bayesian Ridge Spread Calibrator with Empirical Bayes shrinkage and JSON persistence.

Calibrates per-event qualifying delta-to-pole spreads (P90 - P10) using out-of-fold
ensemble predictions and pre-qualifying event context (practice pace parity, track
cluster, practice temperature bucket, and Empirical Bayes track/team/driver priors),
while strictly preserving the predicted qualifying order.
"""

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler


STREET_KEYWORDS = ("monaco", "singapore", "baku", "azerbaijan", "miami", "las vegas", "jeddah", "saudi")
HIGH_SPEED_KEYWORDS = ("monza", "italian", "spa", "belgian", "silverstone", "british", "bahrain", "austrian")


def classify_track_cluster(track_name: str) -> str:
    """Classify a circuit into a coarse qualifying-spread cluster."""
    t = str(track_name).lower()
    if any(k in t for k in STREET_KEYWORDS):
        return "street"
    if any(k in t for k in HIGH_SPEED_KEYWORDS):
        return "high_speed"
    return "standard"


def classify_temp_bucket(temp_c: Optional[float]) -> str:
    """Discretize pre-qualifying temperature into cold / mild / hot."""
    if temp_c is None or pd.isna(temp_c):
        return "mild"
    if temp_c < 22.0:
        return "cold"
    if temp_c > 35.0:
        return "hot"
    return "mild"


class SpreadCalibrator:
    """
    Bayesian Ridge post-hoc spread calibrator.

    Learns a mapping from pre-qualifying event features + raw ensemble spread (`log_s_pred`)
    to the expected true qualifying P90-P10 spread (`log_s_true`), applies precision-weighted
    Bayesian shrinkage toward the track-cluster prior, and rescales predicted deltas via
    bounded multiplicative temperature scaling (which strictly preserves grid order).
    """

    TRACK_CLUSTERS = ("standard", "street", "high_speed")
    TEMP_BUCKETS = ("cold", "mild", "hot")

    def __init__(self, clip_bounds: Tuple[float, float] = (0.7, 1.35)) -> None:
        self.clip_bounds = clip_bounds
        self.mode: str = "bayesian"
        self.is_fitted: bool = False

        # Learned BayesianRidge parameters (stored as plain numpy arrays for JSON round-trip)
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.alpha_: float = 1.0
        self.lambda_: float = 1.0
        self.sigma_: Optional[np.ndarray] = None

        # StandardScaler parameters
        self.scaler_mean_: Optional[np.ndarray] = None
        self.scaler_scale_: Optional[np.ndarray] = None

        # Feature schema, imputation means, Empirical Bayes lookup tables, and cluster priors
        self.feature_names: List[str] = []
        self.num_fill_values: Dict[str, float] = {}
        self.eb_priors: Dict[str, object] = {}
        self.track_priors: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def _fit_eb_priors(df: pd.DataFrame, k: float = 5.0) -> Dict[str, object]:
        """Fit Empirical Bayes shrunk mean delta-to-pole priors on training rows."""
        global_mean = float(df["delta_to_pole_s"].mean())

        def shrunk_map(col: str) -> Dict[str, float]:
            if col not in df.columns:
                return {}
            stats = df.groupby(col)["delta_to_pole_s"].agg(["count", "mean"])
            return {
                str(key): float((row["count"] * row["mean"] + k * global_mean) / (row["count"] + k))
                for key, row in stats.iterrows()
            }

        return {
            "global_mean": global_mean,
            "track_eb": shrunk_map("track"),
            "team_eb": shrunk_map("TeamName"),
            "driver_eb": shrunk_map("Driver"),
        }

    @staticmethod
    def _extract_event_row(
        event_df: pd.DataFrame,
        pred: np.ndarray,
        eb_priors: Dict[str, object],
        include_target: bool = False,
    ) -> Dict[str, object]:
        """Extract strictly pre-qualifying event-level calibration features for one weekend."""
        pred_arr = np.asarray(pred, dtype=np.float64)
        pred_arr = pred_arr - pred_arr.min()
        s_pred = float(np.percentile(pred_arr, 90) - np.percentile(pred_arr, 10))
        if s_pred <= 1e-6:
            s_pred = float(pred_arr.max() - pred_arr.min())

        track = str(event_df["track"].iloc[0]) if "track" in event_df.columns else "Unknown"
        track_cluster = classify_track_cluster(track)

        # Practice pace parity (P90-P10 of best practice lap across drivers)
        fp_spread = np.nan
        if "practice_best_overall" in event_df.columns:
            p_times = pd.to_numeric(event_df["practice_best_overall"], errors="coerce").dropna()
            if len(p_times) >= 5:
                fp_spread = float(p_times.quantile(0.9) - p_times.quantile(0.1))
        if pd.isna(fp_spread):
            fp_cols = [c for c in event_df.columns if c.startswith("fp") and c.endswith("_best_lap_s")]
            if fp_cols:
                p_times = event_df[fp_cols].apply(pd.to_numeric, errors="coerce").min(axis=1).dropna()
                if len(p_times) >= 5:
                    fp_spread = float(p_times.quantile(0.9) - p_times.quantile(0.1))

        # Pre-qualifying practice temperature (strictly NO qualifying weather)
        temp_val = None
        for col in ("fp_latest_tracktemp", "fp_latest_airtemp"):
            if col in event_df.columns:
                med = pd.to_numeric(event_df[col], errors="coerce").median()
                if pd.notna(med):
                    temp_val = float(med)
                    break
        temp_bucket = classify_temp_bucket(temp_val)

        # Empirical Bayes shrunk priors mapped from training lookup tables
        gmean = float(eb_priors.get("global_mean", 1.0))
        track_eb_map: Dict[str, float] = eb_priors.get("track_eb", {})  # type: ignore[assignment]
        team_eb_map: Dict[str, float] = eb_priors.get("team_eb", {})    # type: ignore[assignment]
        drv_eb_map: Dict[str, float] = eb_priors.get("driver_eb", {})   # type: ignore[assignment]

        track_bias = float(track_eb_map.get(track, gmean))
        team_bias = (
            float(event_df["TeamName"].astype(str).map(team_eb_map).fillna(gmean).mean())
            if "TeamName" in event_df.columns
            else gmean
        )
        driver_bias = (
            float(event_df["Driver"].astype(str).map(drv_eb_map).fillna(gmean).mean())
            if "Driver" in event_df.columns
            else gmean
        )

        is_sprint = (
            float(pd.to_numeric(event_df["is_sprint_weekend"], errors="coerce").iloc[0])
            if "is_sprint_weekend" in event_df.columns
            and pd.notna(event_df["is_sprint_weekend"].iloc[0])
            else 0.0
        )

        row: Dict[str, object] = {
            "year": int(event_df["year"].iloc[0]),
            "round": int(event_df["round"].iloc[0]),
            "track": track,
            "s_pred": s_pred,
            "log_s_pred": float(np.log(max(s_pred, 0.05))),
            "grid_size": float(len(event_df)),
            "fp_spread": float(fp_spread) if pd.notna(fp_spread) else np.nan,
            "is_sprint_weekend": is_sprint,
            "track_bias_eb": track_bias,
            "team_bias_eb": team_bias,
            "driver_bias_eb": driver_bias,
            "track_cluster": track_cluster,
            "temp_bucket": temp_bucket,
        }

        if include_target and "delta_to_pole_s" in event_df.columns:
            y_true = pd.to_numeric(event_df["delta_to_pole_s"], errors="coerce").dropna().values
            s_true = float(np.percentile(y_true, 90) - np.percentile(y_true, 10))
            row["s_true"] = s_true
            row["log_s_true"] = float(np.log(max(s_true, 0.05)))

        return row

    def _build_design_matrix(self, event_df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        """Build fixed-schema numeric + one-hot design matrix (deterministic across train/load)."""
        num_cols = [
            "log_s_pred",
            "grid_size",
            "fp_spread",
            "is_sprint_weekend",
            "track_bias_eb",
            "team_bias_eb",
            "driver_bias_eb",
        ]

        if fit:
            self.num_fill_values = {}
            for col in num_cols:
                vals = pd.to_numeric(event_df[col], errors="coerce")
                med = float(vals.median()) if vals.notna().any() else 0.0
                self.num_fill_values[col] = med

        parts: List[np.ndarray] = []
        names: List[str] = []

        for col in num_cols:
            vals = pd.to_numeric(event_df[col], errors="coerce").fillna(
                self.num_fill_values.get(col, 0.0)
            )
            parts.append(vals.values.astype(np.float64))
            names.append(col)

        # Deterministic one-hot encoding (drop first level for identifiability)
        for cluster in self.TRACK_CLUSTERS[1:]:
            parts.append((event_df["track_cluster"].astype(str) == cluster).astype(np.float64).values)
            names.append(f"track_cluster_{cluster}")

        for bucket in self.TEMP_BUCKETS[1:]:
            parts.append((event_df["temp_bucket"].astype(str) == bucket).astype(np.float64).values)
            names.append(f"temp_bucket_{bucket}")

        if fit:
            self.feature_names = names

        return np.column_stack(parts)

    def _predict_log_spread(self, X_scaled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Exact closed-form Bayesian Ridge predictive mean and standard deviation."""
        assert self.coef_ is not None and self.sigma_ is not None
        mean = X_scaled @ self.coef_ + self.intercept_
        # Posterior predictive variance: 1/alpha_ + x^T Sigma x
        epistemic_var = np.sum((X_scaled @ self.sigma_) * X_scaled, axis=1)
        total_var = np.maximum((1.0 / self.alpha_) + epistemic_var, 1e-8)
        return mean, np.sqrt(total_var)

    def fit_from_oof(
        self,
        df: pd.DataFrame,
        oof_preds: pd.Series | np.ndarray,
        k_eb: float = 5.0,
        max_true_spread_s: float = 4.5,
    ) -> Dict[str, float]:
        """
        Fit the Bayesian Ridge calibrator using genuine out-of-fold (OOF) predictions.

        Excludes extreme wet-to-dry qualifying outliers (`s_true > max_true_spread_s`)
        so dry-session spread calibration is not distorted by 10s+ Q1/Q3 weather swings.
        Evaluates Leave-One-Event-Out (LOEO) spread calibration error before fitting
        final parameters on all eligible OOF events.
        """
        work = df.copy().reset_index(drop=True)
        work["_oof_pred"] = np.asarray(oof_preds, dtype=np.float64)
        work = work[work["_oof_pred"].notna() & work["delta_to_pole_s"].notna()].reset_index(drop=True)

        # Filter extreme wet-to-dry qualifying outliers for spread calibration fitting
        ev_spread = work.groupby(["year", "round"])["delta_to_pole_s"].transform(
            lambda s: float(np.percentile(s, 90) - np.percentile(s, 10))
        )
        work = work[ev_spread <= max_true_spread_s].reset_index(drop=True)

        event_keys = list(work.groupby(["year", "round"]).groups.keys())
        if len(event_keys) < 6:
            raise ValueError(f"Need at least 6 OOF events to fit spread calibrator, got {len(event_keys)}")

        # 1) Leave-One-Event-Out evaluation (computes EB priors strictly on N-1 events)
        loeo_raw_errs: List[float] = []
        loeo_cal_errs: List[float] = []
        loeo_rows_for_final: List[Dict[str, object]] = []

        for val_key in event_keys:
            is_val = (work["year"] == val_key[0]) & (work["round"] == val_key[1])
            tr_df = work[~is_val]
            va_df = work[is_val]

            fold_eb = self._fit_eb_priors(tr_df, k=k_eb)

            tr_rows = [
                self._extract_event_row(grp, grp["_oof_pred"].values, fold_eb, include_target=True)
                for _, grp in tr_df.groupby(["year", "round"])
            ]
            va_row = self._extract_event_row(va_df, va_df["_oof_pred"].values, fold_eb, include_target=True)

            tr_ev = pd.DataFrame(tr_rows)
            va_ev = pd.DataFrame([va_row])

            tmp = SpreadCalibrator(clip_bounds=self.clip_bounds)
            X_tr = tmp._build_design_matrix(tr_ev, fit=True)
            y_tr = tr_ev["log_s_true"].values.astype(np.float64)

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)

            br = BayesianRidge()
            br.fit(X_tr_s, y_tr)

            tmp.coef_ = np.asarray(br.coef_, dtype=np.float64)
            tmp.intercept_ = float(br.intercept_)
            tmp.alpha_ = float(br.alpha_)
            tmp.lambda_ = float(br.lambda_)
            tmp.sigma_ = np.asarray(br.sigma_, dtype=np.float64)
            tmp.scaler_mean_ = np.asarray(scaler.mean_, dtype=np.float64)
            tmp.scaler_scale_ = np.asarray(scaler.scale_, dtype=np.float64)
            tmp.eb_priors = fold_eb
            tmp._fit_track_priors(tr_ev)
            tmp.is_fitted = True

            va_cal, _ = tmp.calibrate_predictions(va_df["_oof_pred"].values, va_df, use_shrinkage=True)
            s_cal = float(np.percentile(va_cal, 90) - np.percentile(va_cal, 10))
            s_raw = float(va_row["s_pred"])
            s_true = float(va_row["s_true"])

            loeo_raw_errs.append(abs(s_raw - s_true))
            loeo_cal_errs.append(abs(s_cal - s_true))

        # 2) Fit final calibrator on all OOF events
        self.eb_priors = self._fit_eb_priors(work, k=k_eb)
        for _, grp in work.groupby(["year", "round"]):
            loeo_rows_for_final.append(
                self._extract_event_row(grp, grp["_oof_pred"].values, self.eb_priors, include_target=True)
            )
        calib_df = pd.DataFrame(loeo_rows_for_final)

        X_all = self._build_design_matrix(calib_df, fit=True)
        y_all = calib_df["log_s_true"].values.astype(np.float64)

        scaler = StandardScaler()
        X_all_s = scaler.fit_transform(X_all)

        br = BayesianRidge()
        br.fit(X_all_s, y_all)

        self.coef_ = np.asarray(br.coef_, dtype=np.float64)
        self.intercept_ = float(br.intercept_)
        self.alpha_ = float(br.alpha_)
        self.lambda_ = float(br.lambda_)
        self.sigma_ = np.asarray(br.sigma_, dtype=np.float64)
        self.scaler_mean_ = np.asarray(scaler.mean_, dtype=np.float64)
        self.scaler_scale_ = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float64)
        self._fit_track_priors(calib_df)

        self.mode = "bayesian"
        self.is_fitted = True

        return {
            "n_events": float(len(calib_df)),
            "loeo_raw_spread_mae_s": float(np.mean(loeo_raw_errs)),
            "loeo_cal_spread_mae_s": float(np.mean(loeo_cal_errs)),
            "mean_true_spread_s": float(calib_df["s_true"].mean()),
            "mean_raw_pred_spread_s": float(calib_df["s_pred"].mean()),
        }

    def _fit_track_priors(self, calib_df: pd.DataFrame) -> None:
        """Compute empirical log-spread priors per track cluster for Bayesian shrinkage."""
        global_mean = float(calib_df["log_s_true"].mean())
        global_var = float(max(calib_df["log_s_true"].var(ddof=1), 0.05))
        self.track_priors = {}
        for cluster in self.TRACK_CLUSTERS:
            sub = calib_df.loc[calib_df["track_cluster"] == cluster, "log_s_true"]
            if len(sub) >= 3:
                self.track_priors[cluster] = {
                    "mean": float(sub.mean()),
                    "var": float(max(sub.var(ddof=1), 0.02)),
                }
            else:
                self.track_priors[cluster] = {"mean": global_mean, "var": global_var}

    def calibrate_predictions(
        self,
        yhat_raw: np.ndarray,
        event_df: pd.DataFrame,
        use_shrinkage: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """
        Rescale one event's predicted deltas using Bayesian Ridge temperature scaling.
        Strictly preserves the predicted qualifying order.
        """
        if not self.is_fitted or self.scaler_mean_ is None or self.scaler_scale_ is None:
            raise RuntimeError("Calibrator not fitted. Call fit_from_oof() or load() first.")

        yhat = np.asarray(yhat_raw, dtype=np.float64)
        yhat = yhat - yhat.min()

        row = self._extract_event_row(event_df, yhat, self.eb_priors, include_target=False)
        ev_df = pd.DataFrame([row])

        X = self._build_design_matrix(ev_df, fit=False)
        X_scaled = (X - self.scaler_mean_) / self.scaler_scale_

        log_s_arr, log_std_arr = self._predict_log_spread(X_scaled)
        log_s_pred = float(log_s_arr[0])
        log_s_std = float(log_std_arr[0])

        cluster = str(row["track_cluster"])
        if use_shrinkage and cluster in self.track_priors:
            prior_mean = float(self.track_priors[cluster]["mean"])
            prior_var = float(self.track_priors[cluster]["var"])
            pred_var = max(log_s_std ** 2, 1e-6)
            prec_pred = 1.0 / pred_var
            prec_prior = 1.0 / max(prior_var, 1e-6)
            log_s_post = (prec_pred * log_s_pred + prec_prior * prior_mean) / (prec_pred + prec_prior)
        else:
            log_s_post = log_s_pred

        s_pred = float(row["s_pred"])
        s_hat = float(np.exp(log_s_post))
        temperature = float(np.clip(s_hat / max(s_pred, 1e-6), self.clip_bounds[0], self.clip_bounds[1]))

        calibrated = yhat * temperature
        s_final = float(np.percentile(calibrated, 90) - np.percentile(calibrated, 10))

        metadata: Dict[str, object] = {
            "mode": self.mode,
            "s_pred_original": s_pred,
            "s_hat_calibrated": s_hat,
            "s_final": s_final,
            "temperature": temperature,
            "log_s_pred": log_s_pred,
            "log_s_std": log_s_std,
            "used_shrinkage": use_shrinkage,
            "track_cluster": cluster,
            "temp_bucket": str(row["temp_bucket"]),
        }
        return calibrated, metadata

    def save(self, folder_path: str) -> None:
        """Save all calibrator parameters as clean JSON (no pickle/joblib)."""
        if not self.is_fitted or self.coef_ is None or self.sigma_ is None:
            raise RuntimeError("Calibrator not fitted yet.")
        assert self.scaler_mean_ is not None and self.scaler_scale_ is not None

        os.makedirs(folder_path, exist_ok=True)

        model_params = {
            "mode": self.mode,
            "alpha_": float(self.alpha_),
            "lambda_": float(self.lambda_),
            "intercept_": float(self.intercept_),
            "coef_": [float(v) for v in self.coef_.flatten()],
            "sigma_": [[float(x) for x in row] for row in self.sigma_.tolist()],
        }
        with open(os.path.join(folder_path, "model_params.json"), "w", encoding="utf-8") as f:
            json.dump(model_params, f, indent=2)

        scaler_params = {
            "mean_": [float(v) for v in self.scaler_mean_.flatten()],
            "scale_": [float(v) for v in self.scaler_scale_.flatten()],
        }
        with open(os.path.join(folder_path, "scaler_params.json"), "w", encoding="utf-8") as f:
            json.dump(scaler_params, f, indent=2)

        metadata = {
            "feature_names": self.feature_names,
            "num_fill_values": self.num_fill_values,
            "eb_priors": self.eb_priors,
            "track_priors": self.track_priors,
            "clip_bounds": list(self.clip_bounds),
        }
        with open(os.path.join(folder_path, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    def load(self, folder_path: str) -> None:
        """Load calibrator parameters from JSON files."""
        with open(os.path.join(folder_path, "model_params.json"), "r", encoding="utf-8") as f:
            mp = json.load(f)

        self.mode = str(mp.get("mode", "bayesian"))
        self.alpha_ = float(mp["alpha_"])
        self.lambda_ = float(mp["lambda_"])
        self.intercept_ = float(mp["intercept_"])
        self.coef_ = np.asarray(mp["coef_"], dtype=np.float64)
        self.sigma_ = np.asarray(mp["sigma_"], dtype=np.float64)

        with open(os.path.join(folder_path, "scaler_params.json"), "r", encoding="utf-8") as f:
            sp = json.load(f)
        self.scaler_mean_ = np.asarray(sp["mean_"], dtype=np.float64)
        self.scaler_scale_ = np.asarray(sp["scale_"], dtype=np.float64)

        with open(os.path.join(folder_path, "metadata.json"), "r", encoding="utf-8") as f:
            md = json.load(f)
        self.feature_names = list(md["feature_names"])
        self.num_fill_values = dict(md["num_fill_values"])
        self.eb_priors = dict(md["eb_priors"])
        self.track_priors = dict(md["track_priors"])
        self.clip_bounds = (float(md["clip_bounds"][0]), float(md["clip_bounds"][1]))
        self.is_fitted = True
