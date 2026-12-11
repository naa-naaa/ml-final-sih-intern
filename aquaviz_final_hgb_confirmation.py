"""
AquaViz — FINAL HGB confirmation (event-time feature set)
=========================================================

Purpose:
  One final, fair check of the V4 event-time feature set using 5-fold
  GroupKFold validation. Every station is held out in exactly one fold.
  HGB is compared against DummyMedian, RandomForest and ExtraTrees.

Run from the aquaviz-ml project root:
  python aquaviz_final_hgb_confirmation.py

Input:
  data/processed/aquaviz_recharge_ml_v2/
      aquaviz_recharge_tier_a_training.parquet

Outputs:
  data/processed/aquaviz_final_hgb_validation/
      fold_metrics.csv
      out_of_station_predictions.csv
      model_summary.csv
      final_validation_report.json
  models/aquaviz_final/
      aquaviz_hgb_provisional.joblib   (only if HGB passes the validation gate)

Important:
  Tier A target_recharge_mm is a provisional recession-corrected WTF/Sy
  scenario, NOT field-measured recharge. This script validates agreement
  with that provisional target on unseen stations. It cannot establish
  physical recharge accuracy without independent field measurements.

Feature policy:
  Uses V4 event-time inputs: event-date groundwater reading/history,
  rainfall/ET context, strict reference Sy and hydrogeological context.
  These are only acceptable for an event-time estimator if each is genuinely
  available at the moment the app makes its estimate. No station ID, target,
  event label, corrected rise, recession correction or target-derived field
  is used as a predictor.

Decision gate:
  HGB must have positive pooled out-of-station R² AND at least 5% lower
  station-balanced RMSE than DummyMedian. Otherwise no model artifact is
  saved and the report records NO_GO.

This is the final confirmation run; do not use Tier B.
"""
from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    ExtraTreesRegressor,
)

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path.cwd()
DATA_PATH = ROOT / "data/processed/aquaviz_recharge_ml_v2/aquaviz_recharge_tier_a_training.parquet"
OUT_DIR = ROOT / "data/processed/aquaviz_final_hgb_validation"
MODEL_DIR = ROOT / "models/aquaviz_final"
REPORT_PATH = OUT_DIR / "final_validation_report.json"
TARGET = "target_recharge_mm"
GROUP = "station_code"
N_SPLITS = 5
SEED = 2026
MIN_RMSE_IMPROVEMENT = 0.05

NUMERIC_FEATURES = [
    "feature_groundwater_level_m", "source_readings",
    "rainfall_mm", "rain_gauge_count", "rain_source_records",
    "et_value", "et_source_records", "month_sin", "month_cos",
    "gw_mean_3d", "gw_mean_7d", "gw_std_7d", "gw_min_7d",
    "gw_max_7d", "gw_count_7d", "gw_mean_15d", "gw_mean_30d",
    "gw_std_30d", "gw_min_30d", "gw_max_30d", "gw_count_30d",
    "rain_sum_3d", "rain_sum_7d", "rain_sum_15d", "rain_sum_30d",
    "rain_count_7d", "rain_count_30d", "et_mean_7d", "et_mean_30d",
    "et_count_7d", "et_count_30d", "gw_previous_record",
    "gw_seven_records_prior", "gw_thirty_records_prior",
    "previous_reading_gap_days", "strict_reference_sy",
    "strict_sy_match_distance_km",
]
CATEGORICAL_FEATURES = [
    "feature_state", "feature_district", "wellAquiferType", "well_type",
    "aquifer_type", "principal_aquifer_group", "major_aquifer_subclass",
    "geological_age", "classification_status",
]

def onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def make_preprocessor(num_cols, cat_cols):
    transformers = []
    if num_cols:
        transformers.append((
            "numeric",
            Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True))]),
            num_cols,
        ))
    if cat_cols:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", onehot()),
            ]),
            cat_cols,
        ))
    return ColumnTransformer(transformers, remainder="drop")

def make_model(name, num_cols, cat_cols):
    if name == "DummyMedian":
        return DummyRegressor(strategy="median")
    if name == "RandomForest":
        estimator = RandomForestRegressor(
            n_estimators=350, max_features=0.8, min_samples_leaf=3,
            n_jobs=-1, random_state=SEED,
        )
    elif name == "ExtraTrees":
        estimator = ExtraTreesRegressor(
            n_estimators=350, max_features=0.8, min_samples_leaf=3,
            n_jobs=-1, random_state=SEED,
        )
    elif name == "HistGradientBoosting":
        estimator = HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=2.0, min_samples_leaf=20,
            early_stopping=False, random_state=SEED,
        )
    else:
        raise ValueError(name)

    prep = make_preprocessor(num_cols, cat_cols)
    return Pipeline([("preprocess", prep), ("model", estimator)])

def metric_pack(y, pred, stations):
    y = np.asarray(y, dtype=float)
    pred = np.maximum(np.asarray(pred, dtype=float), 0.0)
    stations = np.asarray(stations).astype(str)
    per_station = []
    for sid in np.unique(stations):
        mask = stations == sid
        per_station.append(float(np.sqrt(mean_squared_error(y[mask], pred[mask]))))
    denom = float(np.sum((y - np.mean(y)) ** 2))
    nse = float(1 - np.sum((y - pred) ** 2) / denom) if denom > 0 else None
    sum_y = float(np.sum(y))
    return {
        "R2": float(r2_score(y, pred)) if len(y) > 1 else None,
        "RMSE_mm": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE_mm": float(mean_absolute_error(y, pred)),
        "station_balanced_RMSE_mm": float(np.mean(per_station)),
        "NSE": nse,
        "PBIAS_percent": float(100 * np.sum(y - pred) / sum_y) if sum_y else None,
        "rows": int(len(y)),
        "stations": int(len(np.unique(stations))),
    }

def main():
    print("AquaViz final HGB confirmation — V4 event-time feature set")
    print("=" * 72)
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing Tier A dataset: {DATA_PATH}\n"
            "Do not rebuild the dataset; check that the existing V2 Tier A file is present."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        OUT_DIR / "fold_metrics.csv",
        OUT_DIR / "out_of_station_predictions.csv",
        OUT_DIR / "model_summary.csv",
        REPORT_PATH,
        MODEL_DIR / "aquaviz_hgb_provisional.joblib",
    ]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite previous outputs. Rename/archive these first:\n"
            + "\n".join(existing)
        )

    df = pd.read_parquet(DATA_PATH)
    required = [TARGET, GROUP] + NUMERIC_FEATURES + CATEGORICAL_FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError("V2 Tier A file is missing required columns: " + ", ".join(missing))

    if "primary_supervised_target_eligible" in df.columns:
        eligible = df["primary_supervised_target_eligible"].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        )
        df = df.loc[eligible].copy()

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df[GROUP] = df[GROUP].astype(str).str.strip()
    df = df.dropna(subset=[TARGET, GROUP])
    df = df[(df[TARGET] >= 0) & (df[GROUP] != "")].copy()

    # Use only columns that have at least one observed value.
    num_cols = [c for c in NUMERIC_FEATURES if df[c].notna().any()]
    cat_cols = [c for c in CATEGORICAL_FEATURES if df[c].notna().any()]
    if len(num_cols) + len(cat_cols) < 3:
        raise RuntimeError("Insufficient usable predictor columns.")

    X = df[num_cols + cat_cols].copy()
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for c in cat_cols:
        X[c] = X[c].astype("object").where(X[c].notna(), np.nan)

    y = df[TARGET].astype(float).to_numpy()
    groups = df[GROUP].astype(str).to_numpy()
    n_stations = len(np.unique(groups))
    if n_stations < N_SPLITS:
        raise RuntimeError(f"Need at least {N_SPLITS} stations; found {n_stations}.")

    print(f"Tier A rows: {len(df):,}")
    print(f"Unique stations: {n_stations}")
    print(f"Predictors: {len(num_cols)} numeric + {len(cat_cols)} categorical")
    print(f"Target range: {np.min(y):.3f}–{np.max(y):.3f} mm")
    print("Tier B is not used. Each station appears in exactly one test fold.")

    cv = GroupKFold(n_splits=N_SPLITS)
    model_names = ["DummyMedian", "RandomForest", "ExtraTrees", "HistGradientBoosting"]
    fold_rows = []
    prediction_rows = []

    for fold, (tr, te) in enumerate(cv.split(X, y, groups), start=1):
        train_stations = set(groups[tr])
        test_stations = set(groups[te])
        if train_stations & test_stations:
            raise RuntimeError(f"Station overlap detected in fold {fold}.")

        print(f"\nFold {fold}/{N_SPLITS}: train {len(train_stations)} stations; test {len(test_stations)}")
        for name in model_names:
            model = make_model(name, num_cols, cat_cols)
            model.fit(X.iloc[tr], y[tr])
            pred = np.maximum(model.predict(X.iloc[te]), 0.0)
            metrics = metric_pack(y[te], pred, groups[te])
            fold_rows.append({"fold": fold, "model": name, **metrics})
            for row_idx, actual, predicted, station in zip(te, y[te], pred, groups[te]):
                prediction_rows.append({
                    "fold": fold,
                    "model": name,
                    "row_index": int(row_idx),
                    "station_code": str(station),
                    "actual_provisional_target_mm": float(actual),
                    "predicted_provisional_target_mm": float(predicted),
                    "absolute_error_mm": float(abs(actual - predicted)),
                })
            print(
                f"  {name:22s} R2={metrics['R2']:.4f} "
                f"RMSE={metrics['RMSE_mm']:.3f} "
                f"MAE={metrics['MAE_mm']:.3f} "
                f"station-RMSE={metrics['station_balanced_RMSE_mm']:.3f}"
            )

    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.DataFrame(prediction_rows)
    fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    pred_df.to_csv(OUT_DIR / "out_of_station_predictions.csv", index=False)

    summary_rows = []
    pooled_metrics = {}
    for name in model_names:
        part = pred_df[pred_df["model"] == name].sort_values("row_index")
        # GroupKFold tests each row once; guard against duplicate or missing predictions.
        if part["row_index"].nunique() != len(df):
            raise RuntimeError(f"{name}: expected one held-out prediction per Tier A row.")
        pooled_metrics[name] = metric_pack(
            part["actual_provisional_target_mm"].to_numpy(),
            part["predicted_provisional_target_mm"].to_numpy(),
            part["station_code"].to_numpy(),
        )
        f = fold_df[fold_df["model"] == name]
        summary_rows.append({
            "model": name,
            **pooled_metrics[name],
            "fold_R2_mean": float(f["R2"].mean()),
            "fold_R2_std": float(f["R2"].std(ddof=1)),
            "fold_station_RMSE_mean": float(f["station_balanced_RMSE_mm"].mean()),
            "fold_station_RMSE_std": float(f["station_balanced_RMSE_mm"].std(ddof=1)),
        })

    summary = pd.DataFrame(summary_rows).sort_values("station_balanced_RMSE_mm")
    summary.to_csv(OUT_DIR / "model_summary.csv", index=False)

    base = pooled_metrics["DummyMedian"]["station_balanced_RMSE_mm"]
    hgb = pooled_metrics["HistGradientBoosting"]["station_balanced_RMSE_mm"]
    improvement = (base - hgb) / base if base > 0 else None
    hgb_pass = (
        pooled_metrics["HistGradientBoosting"]["R2"] is not None
        and pooled_metrics["HistGradientBoosting"]["R2"] > 0
        and improvement is not None
        and improvement >= MIN_RMSE_IMPROVEMENT
    )

    report = {
        "status": "HGB_PASSES_PROXY_VALIDATION_GATE" if hgb_pass else "NO_GO_HGB_NOT_CONFIRMED",
        "validation_design": "5-fold GroupKFold; station-disjoint; every Tier A row tested exactly once",
        "dataset": {
            "path": str(DATA_PATH),
            "tier": "Tier A only",
            "rows": int(len(df)),
            "stations": int(n_stations),
            "target": TARGET,
            "target_meaning": "Provisional recession-corrected WTF/Sy scenario; not field-measured recharge",
        },
        "features": {"numeric": num_cols, "categorical": cat_cols},
        "pooled_out_of_station_metrics": pooled_metrics,
        "hgb_station_balanced_rmse_improvement_vs_dummy_median": improvement,
        "deployment_gate": {
            "requires_positive_pooled_R2": True,
            "requires_at_least_5_percent_station_balanced_RMSE_improvement": True,
            "passed": bool(hgb_pass),
        },
        "physical_validation": {
            "status": "NOT_ESTABLISHED",
            "reason": "No independent field-measured recharge labels were supplied; metrics are against provisional WTF/Sy-derived targets.",
        },
        "input_availability_warning": (
            "Before deployment, confirm every event-time predictor is available at inference time. "
            "If not, remove it and rerun this same validation."
        ),
        "decision": (
            "HGB may be retained as a provisional-target emulator, not as a field-validated recharge model."
            if hgb_pass else
            "Do not select HGB for deployment. It did not pass the predefined out-of-station baseline gate."
        ),
    }

    if hgb_pass:
        final_model = make_model("HistGradientBoosting", num_cols, cat_cols)
        final_model.fit(X, y)
        artifact = {
            "model": final_model,
            "model_name": "HistGradientBoosting",
            "target": TARGET,
            "target_interpretation": "Provisional WTF/Sy-derived scenario, not measured recharge",
            "numeric_features": num_cols,
            "categorical_features": cat_cols,
            "validation_report": report,
            "deployment_status": "PROVISIONAL_ONLY_REQUIRES_FIELD_VALIDATION",
        }
        joblib.dump(artifact, MODEL_DIR / "aquaviz_hgb_provisional.joblib")
        report["model_artifact"] = str(MODEL_DIR / "aquaviz_hgb_provisional.joblib")
    else:
        report["model_artifact"] = None

    REPORT_PATH.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("\n" + "=" * 72)
    print("FINAL DECISION:", report["status"])
    print(f"HGB pooled out-of-station R2: {pooled_metrics['HistGradientBoosting']['R2']:.4f}")
    print(f"DummyMedian station-RMSE: {base:.3f} mm")
    print(f"HGB station-RMSE: {hgb:.3f} mm")
    print(f"Improvement vs baseline: {improvement * 100:.2f}%" if improvement is not None else "Improvement: N/A")
    print(f"Report: {REPORT_PATH}")
    if hgb_pass:
        print("HGB passed proxy validation only. Field-measured recharge validation is still required.")
    else:
        print("HGB did not pass. No model artifact was saved.")

if __name__ == "__main__":
    main()
