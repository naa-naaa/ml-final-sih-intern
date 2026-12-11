"""
AquaViz Recharge Model Comparison v4
====================================
Compares Tier A-only and Tier A + Tier B proxy experiments using the SAME
station-wise Tier A holdout, with ANN/MLP included.

Run from project root:
    python aquaviz_recharge_model_comparison_v4.py

Inputs:
  data/processed/aquaviz_recharge_ml_v2/aquaviz_recharge_tier_a_training.parquet
  data/processed/aquaviz_recharge_ml_v2/aquaviz_recharge_tier_b_review_only.parquet

Outputs:
  data/processed/aquaviz_recharge_ml_v4/recharge_model_comparison_v4.csv
  data/processed/aquaviz_recharge_ml_v4/recharge_model_comparison_v4.json
  models/aquaviz_recharge_ml_v4/*.joblib

Caveat:
Tier A targets are provisional WTF/Sy-derived labels. Tier B targets are
uncorrected WTF×Sy proxies. Neither is field-measured recharge.
"""
from pathlib import Path
import json
import warnings
import inspect
import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path.cwd()
DATA_DIR = ROOT / "data/processed/aquaviz_recharge_ml_v2"
TIER_A_PATH = DATA_DIR / "aquaviz_recharge_tier_a_training.parquet"
TIER_B_PATH = DATA_DIR / "aquaviz_recharge_tier_b_review_only.parquet"
OUT_DIR = ROOT / "data/processed/aquaviz_recharge_ml_v4"
MODEL_DIR = ROOT / "models/aquaviz_recharge_ml_v4"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TIER_B_WEIGHT = 0.25

NUMERIC_CANDIDATES = [
    "feature_groundwater_level_m", "source_readings",
    "rainfall_mm", "rain_gauge_count", "rain_source_records",
    "et_value", "et_source_records", "month_sin", "month_cos",
    "gw_mean_3d", "gw_mean_7d", "gw_std_7d", "gw_min_7d", "gw_max_7d", "gw_count_7d",
    "gw_mean_15d", "gw_mean_30d", "gw_std_30d", "gw_min_30d", "gw_max_30d", "gw_count_30d",
    "rain_sum_3d", "rain_sum_7d", "rain_sum_15d", "rain_sum_30d",
    "rain_count_7d", "rain_count_30d", "et_mean_7d", "et_mean_30d",
    "et_count_7d", "et_count_30d", "gw_previous_record",
    "gw_seven_records_prior", "gw_thirty_records_prior", "previous_reading_gap_days",
    "strict_reference_sy", "strict_sy_match_distance_km"
]
CATEGORICAL_CANDIDATES = [
    "feature_state", "feature_district", "wellAquiferType", "well_type",
    "aquifer_type", "principal_aquifer_group", "major_aquifer_subclass",
    "geological_age", "classification_status"
]

def make_onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def clean_X(df, numeric_cols, categorical_cols):
    X = df[numeric_cols + categorical_cols].copy()
    for c in numeric_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for c in categorical_cols:
        X[c] = X[c].astype(object)
        X[c] = X[c].where(pd.notna(X[c]), np.nan)
        X[c] = X[c].replace({"<NA>": np.nan, "nan": np.nan, "None": np.nan, "": np.nan})
    return X

def make_pipeline(model, numeric_cols, categorical_cols, scale_numeric=False):
    transformers = []
    if numeric_cols:
        num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        cat = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_onehot())
        ])
        transformers.append(("cat", cat, categorical_cols))
    prep = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("preprocess", prep), ("model", clone(model))])

def metrics(y, pred, station_ids):
    pred = np.maximum(np.asarray(pred, dtype=float), 0.0)
    y = np.asarray(y, dtype=float)
    station_frame = pd.DataFrame({"station": station_ids, "actual": y, "pred": pred})
    per_station = []
    for _, g in station_frame.groupby("station"):
        per_station.append({
            "mae": mean_absolute_error(g.actual, g.pred),
            "rmse": np.sqrt(mean_squared_error(g.actual, g.pred))
        })
    pbias_den = float(np.sum(y))
    return {
        "R2": float(r2_score(y, pred)),
        "RMSE_mm": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE_mm": float(mean_absolute_error(y, pred)),
        "station_balanced_RMSE_mm": float(np.mean([x["rmse"] for x in per_station])),
        "station_balanced_MAE_mm": float(np.mean([x["mae"] for x in per_station])),
        "PBIAS_percent": float(100.0 * np.sum(pred - y) / pbias_den) if pbias_den else None,
        "heldout_stations": int(len(per_station)),
        "heldout_rows": int(len(y))
    }

def model_definitions():
    return {
        "DummyMedian": (DummyRegressor(strategy="median"), False),
        "RandomForest": (RandomForestRegressor(
            n_estimators=350, min_samples_leaf=3, max_features=0.8,
            n_jobs=-1, random_state=RANDOM_STATE
        ), False),
        "ExtraTrees": (ExtraTreesRegressor(
            n_estimators=350, min_samples_leaf=3, max_features=0.8,
            n_jobs=-1, random_state=RANDOM_STATE
        ), False),
        "HistGradientBoosting": (HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=2.0, random_state=RANDOM_STATE
        ), False),
        "ANN_MLP": (MLPRegressor(
            hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
            alpha=0.01, learning_rate_init=0.001, max_iter=700,
            early_stopping=False, random_state=RANDOM_STATE
        ), True)
    }

def fit_augmented(pipe, XA_train, yA_train, XB, yB, model_name):
    X_aug = pd.concat([XA_train, XB], ignore_index=True)
    y_aug = np.concatenate([yA_train, yB])
    model = pipe.named_steps["model"]
    supports_sample_weight = "sample_weight" in inspect.signature(model.fit).parameters

    if supports_sample_weight:
        weights = np.concatenate([
            np.ones(len(yA_train), dtype=float),
            np.full(len(yB), TIER_B_WEIGHT, dtype=float)
        ])
        pipe.fit(X_aug, y_aug, model__sample_weight=weights)
        return pipe, "per-row Tier B sample weight 0.25"

    # For MLP versions without sample_weight: retain approximately 25% of
    # Tier B rows, giving them approximately the same aggregate weight as
    # 0.25 per row. This is a stochastic sensitivity experiment.
    rng = np.random.default_rng(RANDOM_STATE)
    n_keep = max(1, int(round(len(XB) * TIER_B_WEIGHT)))
    keep = np.sort(rng.choice(len(XB), size=n_keep, replace=False))
    X_sub = pd.concat([XA_train, XB.iloc[keep]], ignore_index=True)
    y_sub = np.concatenate([yA_train, yB[keep]])
    pipe.fit(X_sub, y_sub)
    return pipe, f"Tier B random 25% row subsample ({n_keep} rows); approximate weight"

def main():
    print("AquaViz — Recharge Model Comparison v4 (including ANN/MLP)")
    print("=" * 78)
    if not TIER_A_PATH.exists() or not TIER_B_PATH.exists():
        raise FileNotFoundError(
            "Required Tier A/B Parquet files are missing. Run the v2 dataset builder first."
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    A = pd.read_parquet(TIER_A_PATH)
    B = pd.read_parquet(TIER_B_PATH)
    needed_a = {"station_code", "target_recharge_mm", "primary_supervised_target_eligible"}
    needed_b = {"station_code", "exploratory_unadjusted_wtf_sy_proxy_mm"}
    if not needed_a.issubset(A.columns):
        raise RuntimeError(f"Tier A missing columns: {sorted(needed_a - set(A.columns))}")
    if not needed_b.issubset(B.columns):
        raise RuntimeError(f"Tier B missing columns: {sorted(needed_b - set(B.columns))}")

    A["station_code"] = A.station_code.astype(str)
    B["station_code"] = B.station_code.astype(str)
    A["target_recharge_mm"] = pd.to_numeric(A.target_recharge_mm, errors="coerce")
    B["exploratory_unadjusted_wtf_sy_proxy_mm"] = pd.to_numeric(
        B.exploratory_unadjusted_wtf_sy_proxy_mm, errors="coerce"
    )
    A = A[
        A.primary_supervised_target_eligible.astype(str).str.lower().isin(["true", "1"])
        & A.target_recharge_mm.notna()
        & np.isfinite(A.target_recharge_mm)
        & A.target_recharge_mm.ge(0)
    ].copy()
    B = B[
        B.exploratory_unadjusted_wtf_sy_proxy_mm.notna()
        & np.isfinite(B.exploratory_unadjusted_wtf_sy_proxy_mm)
        & B.exploratory_unadjusted_wtf_sy_proxy_mm.ge(0)
    ].copy()

    overlap = set(A.station_code) & set(B.station_code)
    if overlap:
        raise RuntimeError(
            f"Tier A and Tier B station sets overlap ({len(overlap)}). "
            "Stop: tier assignment must be mutually exclusive for this comparison."
        )

    numeric_cols = [c for c in NUMERIC_CANDIDATES if c in A.columns and c in B.columns]
    categorical_cols = [c for c in CATEGORICAL_CANDIDATES if c in A.columns and c in B.columns]
    numeric_cols = [c for c in numeric_cols if A[c].notna().any() or B[c].notna().any()]
    categorical_cols = [c for c in categorical_cols if A[c].notna().any() or B[c].notna().any()]
    if len(numeric_cols) + len(categorical_cols) < 3:
        raise RuntimeError("Too few common predictor columns across Tier A and Tier B.")

    XA = clean_X(A, numeric_cols, categorical_cols)
    XB = clean_X(B, numeric_cols, categorical_cols)
    yA = A.target_recharge_mm.to_numpy(dtype=float)
    yB = B.exploratory_unadjusted_wtf_sy_proxy_mm.to_numpy(dtype=float)
    groups = A.station_code.to_numpy()

    # Fixed station holdout: identical seed/logic for all model families.
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(XA, yA, groups))
    X_train, X_test = XA.iloc[train_idx], XA.iloc[test_idx]
    y_train, y_test = yA[train_idx], yA[test_idx]
    g_train, g_test = groups[train_idx], groups[test_idx]
    if set(g_train) & set(g_test):
        raise RuntimeError("Station leakage detected in Tier A split.")
    if set(B.station_code.astype(str)) & set(g_test):
        raise RuntimeError("Tier B station overlaps held-out Tier A stations.")

    print(f"Tier A: {len(A):,} labels / {A.station_code.nunique()} stations")
    print(f"Tier B: {len(B):,} uncorrected proxies / {B.station_code.nunique()} stations")
    print(f"Tier A split: {len(train_idx):,} train rows / {len(test_idx):,} test rows")
    print(f"Stations: {len(np.unique(g_train))} train / {len(np.unique(g_test))} held out")
    print(f"Features: {len(numeric_cols)} numeric + {len(categorical_cols)} categorical")
    print("Models: Dummy, Random Forest, Extra Trees, HistGradientBoosting, ANN/MLP")
    print("\nTraining...")

    rows = []
    fitted = {}
    for name, (estimator, scale_numeric) in model_definitions().items():
        # Tier A primary
        primary = make_pipeline(estimator, numeric_cols, categorical_cols, scale_numeric)
        primary.fit(X_train, y_train)
        pred_a = primary.predict(X_test)
        m_a = metrics(y_test, pred_a, g_test)
        rows.append({"experiment": "TIER_A_PRIMARY", "model": name, **m_a})
        fitted[(name, "A")] = primary

        # Tier A + Tier B proxy experiment, same Tier A held-out test.
        augmented = make_pipeline(estimator, numeric_cols, categorical_cols, scale_numeric)
        augmented, weight_method = fit_augmented(
            augmented, X_train, y_train, XB, yB, name
        )
        pred_ab = augmented.predict(X_test)
        m_ab = metrics(y_test, pred_ab, g_test)
        rows.append({
            "experiment": "TIER_A_PLUS_TIER_B_PROXY_EXPERIMENTAL",
            "model": name,
            "tier_b_weight_method": weight_method,
            **m_ab
        })
        fitted[(name, "AB")] = augmented

        print(
            f"  {name:24s} | A R2={m_a['R2']:.4f}, station-RMSE={m_a['station_balanced_RMSE_mm']:.3f} "
            f"| A+B R2={m_ab['R2']:.4f}, station-RMSE={m_ab['station_balanced_RMSE_mm']:.3f}"
        )

    result = pd.DataFrame(rows)
    result.to_csv(OUT_DIR / "recharge_model_comparison_v4.csv", index=False)

    primary_rows = result[result.experiment.eq("TIER_A_PRIMARY")]
    best_a = primary_rows.sort_values(
        ["station_balanced_RMSE_mm", "station_balanced_MAE_mm"]
    ).iloc[0]
    exp_rows = result[result.experiment.eq("TIER_A_PLUS_TIER_B_PROXY_EXPERIMENTAL")]
    best_ab = exp_rows.sort_values(
        ["station_balanced_RMSE_mm", "station_balanced_MAE_mm"]
    ).iloc[0]

    joblib.dump(fitted[(best_a.model, "A")], MODEL_DIR / "best_tier_a_primary_model.joblib")
    joblib.dump(fitted[(best_ab.model, "AB")], MODEL_DIR / "best_tier_a_plus_tier_b_experimental_model.joblib")

    report = {
        "status": "COMPLETED",
        "target_caveat": "Tier A labels are provisional WTF/Sy-derived scenarios, not field-measured recharge.",
        "tier_b_caveat": "Tier B labels are uncorrected WTF×Sy proxies and are experimental only.",
        "tier_a_rows": int(len(A)),
        "tier_a_stations": int(A.station_code.nunique()),
        "tier_b_proxy_rows": int(len(B)),
        "tier_b_stations": int(B.station_code.nunique()),
        "tier_a_train_rows": int(len(train_idx)),
        "tier_a_test_rows": int(len(test_idx)),
        "tier_a_train_stations": int(len(np.unique(g_train))),
        "tier_a_test_stations": int(len(np.unique(g_test))),
        "tier_b_weight": TIER_B_WEIGHT,
        "numeric_predictors": numeric_cols,
        "categorical_predictors": categorical_cols,
        "best_tier_a_primary": best_a.to_dict(),
        "best_tier_a_plus_tier_b_experimental": best_ab.to_dict(),
        "all_results": rows,
        "selection_rule": "Lowest station-balanced RMSE, then station-balanced MAE, on the same held-out Tier A stations.",
        "warning": "Only six held-out stations; results are a preliminary comparison and may be sensitive to the split."
    }
    with open(OUT_DIR / "recharge_model_comparison_v4.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))

    print("\n" + "=" * 78)
    print("V4 COMPARISON COMPLETE")
    print(f"Best Tier A primary: {best_a.model}")
    print(f"  R2={best_a.R2:.4f} | RMSE={best_a.RMSE_mm:.3f} | MAE={best_a.MAE_mm:.3f}")
    print(f"  Station-balanced RMSE={best_a.station_balanced_RMSE_mm:.3f} | "
          f"MAE={best_a.station_balanced_MAE_mm:.3f}")
    print(f"Best Tier A+B experimental: {best_ab.model}")
    print(f"  R2={best_ab.R2:.4f} | RMSE={best_ab.RMSE_mm:.3f} | MAE={best_ab.MAE_mm:.3f}")
    print(f"  Station-balanced RMSE={best_ab.station_balanced_RMSE_mm:.3f} | "
          f"MAE={best_ab.station_balanced_MAE_mm:.3f}")
    print(f"\nCSV: {OUT_DIR / 'recharge_model_comparison_v4.csv'}")
    print(f"JSON: {OUT_DIR / 'recharge_model_comparison_v4.json'}")
    print(f"Models: {MODEL_DIR}")
    print("\nReminder: metrics are against provisional scenario labels, not observed field recharge.")

if __name__ == "__main__":
    main()
