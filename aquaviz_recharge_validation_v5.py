"""
AquaViz Recharge Validation v5 — one script for:
1) conservative feature-leakage screening,
2) repeated unseen-station validation,
3) ANN/MLP architecture tuning,
4) model comparison and provisional model selection.

Run from project root:
    python aquaviz_recharge_validation_v5.py

Inputs (created by the existing v2 dataset builder):
  data/processed/aquaviz_recharge_ml_v2/aquaviz_recharge_tier_a_training.parquet
  data/processed/aquaviz_recharge_ml_v2/aquaviz_recharge_tier_b_review_only.parquet

Outputs:
  data/processed/aquaviz_recharge_ml_v5/feature_leakage_audit.csv
  data/processed/aquaviz_recharge_ml_v5/repeated_validation_results.csv
  data/processed/aquaviz_recharge_ml_v5/repeated_validation_summary.csv
  data/processed/aquaviz_recharge_ml_v5/recharge_validation_report_v5.json
  models/aquaviz_recharge_ml_v5/*.joblib

Important scientific caveat:
Tier A targets are provisional WTF/Sy-derived labels, not field-measured recharge.
Tier B targets are uncorrected WTF×Sy proxies and are used only in a clearly
labelled experimental augmentation. Metrics evaluate agreement with Tier A
provisional labels, not independently observed recharge.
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

warnings.filterwarnings("ignore")

ROOT = Path.cwd()
DATA_DIR = ROOT / "data/processed/aquaviz_recharge_ml_v2"
A_PATH = DATA_DIR / "aquaviz_recharge_tier_a_training.parquet"
B_PATH = DATA_DIR / "aquaviz_recharge_tier_b_review_only.parquet"
OUT_DIR = ROOT / "data/processed/aquaviz_recharge_ml_v5"
MODEL_DIR = ROOT / "models/aquaviz_recharge_ml_v5"

SEED = 42
N_SPLITS = 10                 # 10 repeated unseen-station holdouts
TEST_SIZE = 0.20
TIER_B_WEIGHT = 0.25
MAX_ITER_MLP = 650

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

# Deliberately conservative: remove all groundwater-level and Sy-derived inputs.
# These can encode the same water-level rise / Sy terms used to construct WTF labels.
LEAKAGE_TOKENS = (
    "groundwater", "ground_water", "gwl", "gw_", "water_level",
    "specific_yield", "strict_reference_sy", "sy_match", "recharge",
    "wtf", "rise", "recession"
)
SAFE_ALLOWLIST = {
    "source_readings", "rainfall_mm", "rain_gauge_count", "rain_source_records",
    "et_value", "et_source_records", "month_sin", "month_cos",
    "rain_sum_3d", "rain_sum_7d", "rain_sum_15d", "rain_sum_30d",
    "rain_count_7d", "rain_count_30d", "et_mean_7d", "et_mean_30d",
    "et_count_7d", "et_count_30d",
    "feature_state", "feature_district", "wellAquiferType", "well_type",
    "aquifer_type", "principal_aquifer_group", "major_aquifer_subclass",
    "geological_age", "classification_status"
}

def onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def clean_X(df, num_cols, cat_cols):
    x = df[num_cols + cat_cols].copy()
    for c in num_cols:
        x[c] = pd.to_numeric(x[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for c in cat_cols:
        x[c] = x[c].astype(object)
        x[c] = x[c].where(pd.notna(x[c]), np.nan)
        x[c] = x[c].replace({"<NA>": np.nan, "nan": np.nan, "None": np.nan, "": np.nan})
    return x

def pipeline_for(estimator, num_cols, cat_cols, scale_numeric=False):
    transformers = []
    if num_cols:
        steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", onehot())
        ]), cat_cols))
    pre = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("preprocess", pre), ("model", clone(estimator))])

def metrics(y, pred, station_ids):
    pred = np.maximum(np.asarray(pred, dtype=float), 0.0)
    y = np.asarray(y, dtype=float)
    frame = pd.DataFrame({"station": station_ids, "actual": y, "pred": pred})
    by_station = []
    for _, g in frame.groupby("station"):
        by_station.append((
            mean_absolute_error(g.actual, g.pred),
            np.sqrt(mean_squared_error(g.actual, g.pred))
        ))
    return {
        "R2": float(r2_score(y, pred)) if len(y) > 1 else None,
        "RMSE_mm": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE_mm": float(mean_absolute_error(y, pred)),
        "station_balanced_RMSE_mm": float(np.mean([v[1] for v in by_station])),
        "station_balanced_MAE_mm": float(np.mean([v[0] for v in by_station])),
        "PBIAS_percent": float(100 * np.sum(pred-y) / np.sum(y)) if np.sum(y) else None,
        "heldout_stations": int(frame.station.nunique()),
        "heldout_rows": int(len(frame))
    }

def model_specs():
    specs = {
        "DummyMedian": (DummyRegressor(strategy="median"), False),
        "RandomForest": (RandomForestRegressor(
            n_estimators=250, min_samples_leaf=3, max_features=0.8,
            n_jobs=-1, random_state=SEED
        ), False),
        "ExtraTrees": (ExtraTreesRegressor(
            n_estimators=250, min_samples_leaf=3, max_features=0.8,
            n_jobs=-1, random_state=SEED
        ), False),
        "HistGradientBoosting": (HistGradientBoostingRegressor(
            max_iter=220, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=2.0, random_state=SEED
        ), False)
    }
    # Small, controlled ANN search rather than an unbounded hyperparameter sweep.
    for arch, alpha in [((32, 16), 0.01), ((64, 32), 0.01), ((64, 32), 0.1), ((128, 64), 0.01)]:
        name = f"ANN_MLP_{arch[0]}_{arch[1]}_a{alpha}"
        specs[name] = (MLPRegressor(
            hidden_layer_sizes=arch, activation="relu", solver="adam",
            alpha=alpha, learning_rate_init=0.001, max_iter=MAX_ITER_MLP,
            early_stopping=False, random_state=SEED
        ), True)
    return specs

def fit_augmented(pipe, XA, yA, XB, yB, estimator, seed):
    xall = pd.concat([XA, XB], ignore_index=True)
    yall = np.concatenate([yA, yB])
    if "sample_weight" in inspect.signature(estimator.fit).parameters:
        weights = np.concatenate([
            np.ones(len(yA), dtype=float),
            np.full(len(yB), TIER_B_WEIGHT, dtype=float)
        ])
        pipe.fit(xall, yall, model__sample_weight=weights)
        return "Tier B per-row sample weight 0.25"
    # MLPRegressor in common sklearn versions lacks sample_weight.
    # Subsampling approximates a lower aggregate contribution from Tier B.
    rng = np.random.default_rng(seed)
    n = max(1, int(round(len(XB) * TIER_B_WEIGHT)))
    take = np.sort(rng.choice(len(XB), size=n, replace=False))
    pipe.fit(pd.concat([XA, XB.iloc[take]], ignore_index=True),
             np.concatenate([yA, yB[take]]))
    return f"Tier B subsample {n}/{len(XB)} rows (approximate weighting)"

def main():
    print("AquaViz Recharge Validation v5")
    print("=" * 78)
    if not A_PATH.exists() or not B_PATH.exists():
        raise FileNotFoundError("Tier A/B Parquet inputs not found. Run the existing v2 dataset builder first.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    A = pd.read_parquet(A_PATH)
    B = pd.read_parquet(B_PATH)
    required_a = {"station_code", "target_recharge_mm", "primary_supervised_target_eligible"}
    required_b = {"station_code", "exploratory_unadjusted_wtf_sy_proxy_mm"}
    if not required_a.issubset(A.columns):
        raise RuntimeError(f"Tier A missing columns: {sorted(required_a-set(A.columns))}")
    if not required_b.issubset(B.columns):
        raise RuntimeError(f"Tier B missing columns: {sorted(required_b-set(B.columns))}")

    A["station_code"] = A.station_code.astype(str)
    B["station_code"] = B.station_code.astype(str)
    A["target_recharge_mm"] = pd.to_numeric(A.target_recharge_mm, errors="coerce")
    B["exploratory_unadjusted_wtf_sy_proxy_mm"] = pd.to_numeric(B.exploratory_unadjusted_wtf_sy_proxy_mm, errors="coerce")
    A = A[
        A.primary_supervised_target_eligible.astype(str).str.lower().isin(["true", "1"])
        & A.target_recharge_mm.notna() & np.isfinite(A.target_recharge_mm)
        & A.target_recharge_mm.ge(0)
    ].copy()
    B = B[
        B.exploratory_unadjusted_wtf_sy_proxy_mm.notna()
        & np.isfinite(B.exploratory_unadjusted_wtf_sy_proxy_mm)
        & B.exploratory_unadjusted_wtf_sy_proxy_mm.ge(0)
    ].copy()

    overlap = set(A.station_code) & set(B.station_code)
    if overlap:
        raise RuntimeError(f"Tier A and Tier B station overlap ({len(overlap)} stations); resolve tier assignment first.")

    common = set(A.columns) & set(B.columns)
    candidates = [c for c in NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES if c in common]
    selected = [c for c in candidates if c in SAFE_ALLOWLIST and not any(t in c.lower() for t in LEAKAGE_TOKENS)]
    removed = [c for c in candidates if c not in selected]

    audit_rows = []
    for c in candidates:
        low = c.lower()
        reasons = []
        if c not in SAFE_ALLOWLIST:
            reasons.append("not in conservative predictor allowlist")
        if any(t in low for t in LEAKAGE_TOKENS):
            reasons.append("contains groundwater/Sy/target-derived leakage-risk term")
        audit_rows.append({
            "feature": c,
            "decision": "RETAIN_FOR_SCREENED_RUN" if c in selected else "EXCLUDE_FROM_SCREENED_RUN",
            "reason": "conservative external/context feature" if c in selected else "; ".join(reasons)
        })
    pd.DataFrame(audit_rows).to_csv(OUT_DIR / "feature_leakage_audit.csv", index=False)

    num_cols = [c for c in selected if c in NUMERIC_CANDIDATES]
    cat_cols = [c for c in selected if c in CATEGORICAL_CANDIDATES]
    num_cols = [c for c in num_cols if A[c].notna().any() or B[c].notna().any()]
    cat_cols = [c for c in cat_cols if A[c].notna().any() or B[c].notna().any()]
    if len(num_cols) + len(cat_cols) < 2:
        raise RuntimeError(
            "Too few leakage-screened features are present. Inspect feature_leakage_audit.csv and dataset schema."
        )

    XA = clean_X(A, num_cols, cat_cols)
    XB = clean_X(B, num_cols, cat_cols)
    yA = A.target_recharge_mm.to_numpy(float)
    yB = B.exploratory_unadjusted_wtf_sy_proxy_mm.to_numpy(float)
    groups = A.station_code.to_numpy()

    print(f"Tier A: {len(A):,} labels / {A.station_code.nunique()} stations")
    print(f"Tier B: {len(B):,} uncorrected proxy rows / {B.station_code.nunique()} stations")
    print(f"Leakage audit: {len(selected)} retained / {len(removed)} excluded candidate features")
    print(f"Retained predictors: {len(num_cols)} numeric + {len(cat_cols)} categorical")
    print(f"Repeated station holdouts: {N_SPLITS}, each about {int(TEST_SIZE*100)}% of stations")
    print("Tier B remains proxy-only experimental data.")

    split_list = list(GroupShuffleSplit(
        n_splits=N_SPLITS, test_size=TEST_SIZE, random_state=SEED
    ).split(XA, yA, groups))
    all_rows = []
    fold_best_models = {}
    specs = model_specs()

    total = len(split_list) * len(specs) * 2
    run_no = 0
    for fold_no, (tr, te) in enumerate(split_list, start=1):
        Xtr, Xte = XA.iloc[tr], XA.iloc[te]
        ytr, yte = yA[tr], yA[te]
        gtr, gte = groups[tr], groups[te]
        if set(gtr) & set(gte):
            raise RuntimeError(f"Station leakage in fold {fold_no}")
        if set(B.station_code) & set(gte):
            raise RuntimeError(f"Tier B/test station overlap in fold {fold_no}")

        for model_name, (estimator, scaled) in specs.items():
            # Tier A-only model
            pipe_a = pipeline_for(estimator, num_cols, cat_cols, scaled)
            pipe_a.fit(Xtr, ytr)
            pred_a = pipe_a.predict(Xte)
            m_a = metrics(yte, pred_a, gte)
            all_rows.append({
                "fold": fold_no, "experiment": "TIER_A_ONLY",
                "model": model_name, **m_a
            })
            run_no += 1

            # Tier A + Tier B proxy sensitivity model
            pipe_ab = pipeline_for(estimator, num_cols, cat_cols, scaled)
            weight_note = fit_augmented(pipe_ab, Xtr, ytr, XB, yB, estimator, SEED + fold_no)
            pred_ab = pipe_ab.predict(Xte)
            m_ab = metrics(yte, pred_ab, gte)
            all_rows.append({
                "fold": fold_no, "experiment": "TIER_A_PLUS_TIER_B_PROXY_EXPERIMENTAL",
                "model": model_name, "tier_b_weight_method": weight_note, **m_ab
            })
            run_no += 1

            print(
                f"Fold {fold_no:02d}/{N_SPLITS} | {model_name:25s} "
                f"| A RMSE={m_a['station_balanced_RMSE_mm']:.3f} "
                f"| A+B RMSE={m_ab['station_balanced_RMSE_mm']:.3f}"
            )

            # Save fold-1 fitted versions only as diagnostics; final refit happens below.
            if fold_no == 1:
                fold_best_models[(model_name, "A")] = pipe_a
                fold_best_models[(model_name, "AB")] = pipe_ab

    results = pd.DataFrame(all_rows)
    results.to_csv(OUT_DIR / "repeated_validation_results.csv", index=False)

    metric_cols = [
        "R2", "RMSE_mm", "MAE_mm", "station_balanced_RMSE_mm",
        "station_balanced_MAE_mm", "PBIAS_percent"
    ]
    summary = results.groupby(["experiment", "model"])[metric_cols].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join([str(x) for x in col if str(x) != ""]).rstrip("_")
        if isinstance(col, tuple) else str(col) for col in summary.columns
    ]
    summary.to_csv(OUT_DIR / "repeated_validation_summary.csv", index=False)

    # Select by mean station-balanced RMSE, then mean station-balanced MAE.
    primary = summary[summary["experiment"].eq("TIER_A_ONLY")].copy()
    primary = primary.sort_values([
        "station_balanced_RMSE_mm_mean", "station_balanced_MAE_mm_mean"
    ])
    experimental = summary[
        summary["experiment"].eq("TIER_A_PLUS_TIER_B_PROXY_EXPERIMENTAL")
    ].copy().sort_values([
        "station_balanced_RMSE_mm_mean", "station_balanced_MAE_mm_mean"
    ])
    best_primary = primary.iloc[0]
    best_exp = experimental.iloc[0]

    # Refit selected architectures on all Tier A labels; augmented artifact remains experimental.
    selected_primary_name = best_primary["model"]
    selected_exp_name = best_exp["model"]
    primary_estimator, primary_scaled = specs[selected_primary_name]
    exp_estimator, exp_scaled = specs[selected_exp_name]

    final_primary = pipeline_for(primary_estimator, num_cols, cat_cols, primary_scaled)
    final_primary.fit(XA, yA)
    joblib.dump(final_primary, MODEL_DIR / "best_tier_a_primary_model.joblib")

    final_exp = pipeline_for(exp_estimator, num_cols, cat_cols, exp_scaled)
    fit_augmented(final_exp, XA, yA, XB, yB, exp_estimator, SEED + 999)
    joblib.dump(final_exp, MODEL_DIR / "best_tier_a_plus_tier_b_experimental_model.joblib")

    report = {
        "status": "COMPLETED",
        "tier_a_rows": int(len(A)),
        "tier_a_stations": int(A.station_code.nunique()),
        "tier_b_proxy_rows": int(len(B)),
        "tier_b_stations": int(B.station_code.nunique()),
        "repeated_group_holdouts": N_SPLITS,
        "holdout_fraction": TEST_SIZE,
        "tier_b_weight": TIER_B_WEIGHT,
        "leakage_screening": {
            "policy": "Conservative allowlist retaining rain, ET, calendar, source-count and static aquifer/context features; excluding groundwater-level and Sy/target-derived predictors.",
            "retained_features": selected,
            "excluded_features": removed,
            "audit_csv": str(OUT_DIR / "feature_leakage_audit.csv")
        },
        "best_tier_a_only": best_primary.to_dict(),
        "best_tier_a_plus_tier_b_experimental": best_exp.to_dict(),
        "interpretation": (
            "Use mean and standard deviation across repeated unseen-station holdouts. "
            "Tier A+B is a pseudo-label sensitivity experiment only. "
            "Final model artifacts are refitted on all available Tier A rows; the experimental artifact also uses Tier B proxies. "
            "Neither artifact is validated against field-measured recharge."
        ),
        "caveat": (
            "Repeated random group holdouts overlap in their test stations across repeats and are not independent external validation. "
            "The number of unique stations remains small. An independent field recharge dataset is needed for physical validation."
        )
    }
    with open(OUT_DIR / "recharge_validation_report_v5.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))

    print("\n" + "=" * 78)
    print("VALIDATION V5 COMPLETE")
    print(f"Best Tier A-only candidate: {selected_primary_name}")
    print(f"  Mean station-balanced RMSE: {best_primary['station_balanced_RMSE_mm_mean']:.3f} "
          f"+/- {best_primary['station_balanced_RMSE_mm_std']:.3f} mm")
    print(f"  Mean R2: {best_primary['R2_mean']:.4f} +/- {best_primary['R2_std']:.4f}")
    print(f"Best Tier A+B experimental candidate: {selected_exp_name}")
    print(f"  Mean station-balanced RMSE: {best_exp['station_balanced_RMSE_mm_mean']:.3f} "
          f"+/- {best_exp['station_balanced_RMSE_mm_std']:.3f} mm")
    print(f"  Mean R2: {best_exp['R2_mean']:.4f} +/- {best_exp['R2_std']:.4f}")
    print("\nOutputs:")
    print(OUT_DIR / "feature_leakage_audit.csv")
    print(OUT_DIR / "repeated_validation_results.csv")
    print(OUT_DIR / "repeated_validation_summary.csv")
    print(OUT_DIR / "recharge_validation_report_v5.json")
    print("Models:", MODEL_DIR)
    print("\nDo not call this physical recharge validation: targets remain provisional WTF/Sy scenarios.")

if __name__ == "__main__":
    main()
