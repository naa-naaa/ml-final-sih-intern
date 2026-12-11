# AquaViz ML — Backend Handoff Repository

**Purpose:** This repository contains the selected AquaViz forecasting and provisional recharge-estimation model artifacts, their essential inference/reference scripts, and the documentation needed by the VEE backend team to integrate them.

**Audience:** AquaViz ML team and VEE backend team  
**Scope:** Model handoff and backend integration. This is not the complete model-training dataset repository.

---

## 1. What this repository contains

AquaViz currently has two distinct ML inference components:

1. **Groundwater forecasting**
   - 7-day horizon: persistence baseline (a deterministic rule, not a trained ML estimator).
   - 30-day horizon: XGBoost model.
   - 90-day horizon: HistGradientBoosting model.
   - The selected models and horizon policy are packaged in one `joblib` bundle.

2. **Provisional recharge estimation**
   - HistGradientBoosting regression pipeline.
   - Predicts `target_recharge_mm`, a provisional recession-corrected WTF/Sy-derived scenario.
   - It is **not** a field-measured recharge model and is marked provisional pending independent field validation.

The two components have different targets, features and meanings. Do not merge their outputs or treat them as interchangeable.

---

## 2. Files to include in the handoff repository

Use clean canonical filenames (remove download suffixes such as `(1)`, `(2)` or `(3)`).

### 2.1 Essential model artifacts — required

| File | Purpose | Backend use |
|---|---|---|
| `models/aquaviz_forecasting_bundle_v1.joblib` | Combined forecasting bundle containing the selected 30-day and 90-day estimators, feature list and horizon policy. The 7-day policy is persistence. | Load once at application startup and reuse for inference. |
| `models/aquaviz_hgb_provisional.joblib` | Final provisional recharge HGB pipeline and its metadata, including target interpretation, numeric/categorical feature lists, validation report and deployment status. | Load once at startup and reuse for recharge inference. |

These are the two principal model files the backend needs to integrate.

### 2.2 Essential lightweight scripts — include

| File | Purpose | How the backend team should use it |
|---|---|---|
| `scripts/persistence_forecaster.py` | Implements the 7-day persistence rule: predicted level equals the latest valid groundwater level. | Use as a reference implementation for the 7-day endpoint, or implement the same rule directly. The combined bundle also documents this policy. |
| `scripts/aquaviz_final_hgb_confirmation.py` | Final HGB confirmation/validation script using the V4 event-time feature set and station-disjoint GroupKFold validation. | Read for model provenance, selected feature definitions, validation design and deployment caveats. It is not an inference endpoint or a production feature generator. |

### 2.3 Model reports — strongly recommended

| File | Purpose |
|---|---|
| `reports/aquaviz_forecasting_bundle_v1_report.json` | Describes the selected forecasting horizons, algorithms, artifact keys, feature count and persistence policy. |
| `reports/final_validation_report.json` | Records the final recharge HGB validation result, selected features, validation metrics and physical-validation caveat. |

Keep these reports with the corresponding artifacts. They help the backend team understand exactly which model is being loaded and what its validation does—and does not—establish.

---

## 3. Supporting scripts — reference only, not production inference

These scripts are useful for understanding how the artifacts were created or how experiments were compared. They should **not** be called on every API request and are not substitutes for an online feature-generation module.

| File | What it does | Recommended treatment |
|---|---|---|
| `scripts/build_aquaviz_forecasting_bundle.py` | Packages already-trained 30-day XGBoost and 90-day HistGradientBoosting artifacts into the combined forecast bundle. It does not train or modify those models. | Reference/build utility only. Backend does not need to run it if the supplied bundle is present. |
| `scripts/compare_forecasting_candidates.py` | Compares LightGBM and HistGradientBoosting forecasting candidates on existing chronological train/validation splits and reports persistence on the same rows. | Experiment/evaluation reference only. Not required for inference. |
| `scripts/aquaviz_recharge_dataset_builder_v2.py` | Builds the offline two-tier recharge ML dataset from historical groundwater, rainfall, ET, provisional event, specific-yield and hydrogeological reference data. It creates Tier A training rows and Tier B review-only proxy rows. | Important feature-engineering/provenance reference. Do not run as a live API feature builder. |
| `scripts/aquaviz_recharge_validation_v5.py` | Performs leakage screening and repeated unseen-station experiments, including Tier A and Tier B sensitivity analysis. | Historical experiment only. It is not the final HGB confirmation artifact and must not be used to replace the final validation report. |
| `scripts/aquaviz_recharge_model_comparison_v4.py` | Compares Tier A-only and Tier A + Tier B proxy experiments using station-wise holdouts. | Historical model-comparison reference only. |
| `scripts/aquaviz_train_final_recharge_models.py` | Earlier training/validation workflow for a leakage-free V3 dataset and model experiments. | Historical experiment; do not treat its model as the selected final V4-event-time HGB artifact. |

### 3.1 Optional scientific provenance scripts

Include these only if the backend/technical reviewers want to audit how the provisional recharge target was constructed. They are not needed to load or call the final HGB model:

| File | Role in the offline recharge methodology |
|---|---|
| `scripts/aquaviz_phase5_provisional_wtf_screening.py` | Screens daily groundwater records and identifies provisional water-table rise events. |
| `scripts/aquaviz_phase11_recession_dry_window_assessment.py` | Assesses dry-window/recession candidates and prepares a shortlist. |
| `scripts/aquaviz_phase12_recession_parameter_preparation.py` | Prepares reviewable station-level recession parameters; does not itself calculate final recharge labels. |
| `scripts/aquaviz_phase13_provisional_wtf_event_dataset.py` | Applies provisional recession correction to water-table rise events. |
| `scripts/aquaviz_phase16_provisional_recharge_scenarios.py` | Applies eligible provisional specific-yield matches to derive provisional recharge scenarios. |

These scripts depend on earlier phase outputs and source datasets. Do not put the full historical data chunks into the backend repository merely to make these scripts runnable.

### 3.2 Optional forecasting data-preparation reference

| File | Role | Treatment |
|---|---|---|
| `scripts/build_daily_dataset.py` | Creates a daily station dataset from cleaned groundwater records by grouping by agency, station and date and taking the median reading. | Historical/offline preprocessing reference. It is not a live inference feature generator. |

---

## 4. Recommended repository structure

```text
aquaviz-ml-handoff/
│
├── README.md
├── models/
│   ├── aquaviz_forecasting_bundle_v1.joblib
│   └── aquaviz_hgb_provisional.joblib
│
├── scripts/
│   ├── persistence_forecaster.py
│   ├── aquaviz_final_hgb_confirmation.py
│   ├── build_aquaviz_forecasting_bundle.py
│   ├── compare_forecasting_candidates.py
│   ├── aquaviz_recharge_dataset_builder_v2.py
│   ├── aquaviz_recharge_validation_v5.py
│   ├── aquaviz_recharge_model_comparison_v4.py
│   ├── aquaviz_train_final_recharge_models.py
│   ├── build_daily_dataset.py
│   └── provenance/                 # optional phase 5/11/12/13/16 scripts
│
├── reports/
│   ├── aquaviz_forecasting_bundle_v1_report.json
│   └── final_validation_report.json
│
├── docs/
│   ├── MODEL_INPUT_CONTRACT.md      # backend feature contract to finalise
│   └── INTEGRATION_NOTES.md         # optional endpoint and deployment notes
│
└── .gitignore
```

If you want a smaller handoff repository, keep only the two model artifacts, persistence script, final HGB confirmation script, the two reports and this README. Put the other scripts in `scripts/reference/` or omit them.

---

## 5. Forecasting model: expected inputs

The combined bundle contains 14 ordered features:

| Feature | Meaning / how backend should prepare it |
|---|---|
| `groundwater_level_m` | Latest valid groundwater level at the forecast origin, in metres. |
| `gw_lag_1d` | Groundwater level for the 1-day lag. |
| `gw_lag_7d` | Groundwater level for the 7-day lag. |
| `gw_lag_14d` | Groundwater level for the 14-day lag. |
| `gw_lag_30d` | Groundwater level for the 30-day lag. |
| `gw_lag_60d` | Groundwater level for the 60-day lag. |
| `gw_rolling_mean_7d` | Rolling mean of groundwater level over the 7-day window. |
| `gw_rolling_mean_30d` | Rolling mean over the 30-day window. |
| `gw_rolling_std_30d` | Rolling standard deviation over the 30-day window. |
| `gw_rolling_mean_60d` | Rolling mean over the 60-day window. |
| `month` | Calendar month at forecast origin. |
| `day_of_year` | Day number in the year at forecast origin. |
| `seasonal_sin` | Seasonal sine encoding used during training. |
| `seasonal_cos` | Seasonal cosine encoding used during training. |

**Important:** the latest groundwater value alone is not sufficient for the 30-day and 90-day models. Backend must retrieve the station's historical daily groundwater series and reproduce the lag/rolling features using the same time alignment and aggregation rules as training.

The bundle's input contract says:
- One row per station and forecast origin.
- Preserve the feature names and order.
- `groundwater_level_m` is required for all horizons.
- Pass `NaN` for unavailable lag/rolling features; do not substitute zero.
- The 7-day forecast is persistence: `prediction = latest groundwater_level_m`.
- 30-day uses the bundled XGBoost estimator.
- 90-day uses the bundled HistGradientBoosting estimator.

The exact window boundary, daily aggregation, timezone/date alignment and seasonal encoding must be matched to the training pipeline before production. The bundle builder's feature list is the contract for column names/order, but the backend team should verify the original training preprocessing implementation before assuming undocumented edge-case behaviour.

---

## 6. Recharge estimation model: expected inputs

The HGB artifact contains a preprocessing pipeline and model. The backend should pass the raw feature columns to the pipeline; the pipeline handles its configured imputation/encoding. The backend must still create the correct feature values and units.

### 6.1 Numeric features (37)

```text
feature_groundwater_level_m
source_readings
rainfall_mm
rain_gauge_count
rain_source_records
et_value
et_source_records
month_sin
month_cos
gw_mean_3d
gw_mean_7d
gw_std_7d
gw_min_7d
gw_max_7d
gw_count_7d
gw_mean_15d
gw_mean_30d
gw_std_30d
gw_min_30d
gw_max_30d
gw_count_30d
rain_sum_3d
rain_sum_7d
rain_sum_15d
rain_sum_30d
rain_count_7d
rain_count_30d
et_mean_7d
et_mean_30d
et_count_7d
et_count_30d
gw_previous_record
gw_seven_records_prior
gw_thirty_records_prior
previous_reading_gap_days
strict_reference_sy
strict_sy_match_distance_km
```

### 6.2 Categorical features (9)

```text
feature_state
feature_district
wellAquiferType
well_type
aquifer_type
principal_aquifer_group
major_aquifer_subclass
geological_age
classification_status
```

### 6.3 What the backend must generate

The recharge feature set is not just the latest groundwater, rainfall and ET values. It includes:
- Groundwater rolling statistics over 3, 7, 15 and 30 days.
- Groundwater record counts and previous-record lags.
- Gap in days between readings.
- Rainfall sums and counts over multiple windows.
- ET means and counts over 7- and 30-day windows.
- Calendar encodings.
- Static station/block hydrogeological metadata.
- A strict reference specific-yield match and its match distance.

The V2 dataset builder is the best supplied reference for how the **offline training dataset** was assembled. It depends on historical datasets and event/reference files. It is not a drop-in online inference service. The backend team needs to implement a production feature-generation service that uses its own historical store and reproduces the training definitions.

### 6.4 Missing rainfall and ET

Rainfall and ET may be unavailable for some stations/dates. Do not fabricate observations or silently convert missing values into real zeros.

Recommended handling:
- Keep missing raw values as null/NaN in the feature-generation stage.
- Calculate rolling means/sums/counts from the valid observations according to the agreed window policy.
- Populate source/record counts accurately.
- Pass missing values through to the model pipeline where the pipeline's imputer supports them.
- If required groundwater history or static metadata is missing, return a clear insufficient-input status rather than inventing feature values.
- Confirm the model pipeline's behaviour with explicit missing-value integration tests.

---

## 7. Critical architecture requirement: retain historical data

The current backend template may expose only the latest groundwater reading and the latest rainfall/ET values. That is not enough to construct all features for the 30-day/90-day forecast and recharge model.

The backend should retain or query historical station observations, with at least:
- Station identifier.
- Observation timestamp/date.
- Groundwater level and unit.
- Rainfall value, source and timestamp when available.
- ET value, source and timestamp when available.
- Station/block identity and hydrogeological metadata.

The precise retention window should be agreed against the longest feature window and model training semantics. At minimum, the forecast requires up to 60 days of lag history plus the rolling windows; recharge requires up to 30-day groundwater/rainfall/ET windows and record-based lags. Keep enough additional history to handle missing/irregular observations and date alignment.

A single latest-value API response cannot recreate historical lags or rolling statistics. If history is not available, the backend cannot truthfully generate all model inputs.

---

## 8. What these model outputs mean

### Forecasting
- Output is a groundwater-level forecast in metres for the requested horizon.
- 7-day is persistence, not a separately trained model.
- 30-day and 90-day are learned model outputs.
- Return the station, forecast origin, target horizon/date, unit, model/method and input-data freshness with the prediction.

### Recharge estimation
- Output is `target_recharge_mm`.
- It represents a **provisional recession-corrected WTF/Sy-derived scenario**, not independently field-measured recharge.
- The final validation report records a 5-fold station-disjoint validation on 2,322 Tier A rows across 28 stations.
- Reported HGB pooled out-of-station R² was approximately 0.5395 and station-balanced RMSE approximately 9.868 mm; the report's physical validation status is `NOT_ESTABLISHED`.
- Present this as a provisional estimate and preserve the caveat in API metadata/UI labels.

### Separate block storage-change calculation
The block-level groundwater storage-change metric discussed for the map is a separate deterministic calculation. It is not the HGB recharge model output.

Do not multiply the HGB recharge prediction by specific yield again. The HGB target was already derived from a WTF/Sy-based provisional scenario.

---

## 9. Suggested backend inference flow

```text
Latest station request
        |
        v
Fetch station metadata + historical observations
        |
        v
Validate timestamps, units, duplicates and missingness
        |
        +------------------------------+
        |                              |
        v                              v
Forecast feature builder        Recharge feature builder
(14 ordered features)           (37 numeric + 9 categorical)
        |                              |
        v                              v
Forecast bundle                 HGB provisional pipeline
        |                              |
        v                              v
7d persistence / 30d / 90d      provisional recharge estimate
        |                              |
        +---------------+--------------+
                        |
                        v
              API response with units,
              model/method, dates,
              data freshness and caveats
```

Recommended implementation separation:
1. `historical_data_service` — fetches station history and metadata.
2. `forecast_feature_builder` — produces the exact 14 forecast features.
3. `recharge_feature_builder` — produces the exact 46 recharge features.
4. `model_loader` — loads both joblib artifacts once at process startup.
5. `inference_service` — invokes the model and applies the horizon policy.
6. `response_formatter` — returns prediction, unit, origin, horizon, data quality and caveats.

These are suggested backend modules, not files currently supplied in this repository.

---

## 10. What should NOT be committed to this handoff repository

Do not commit the entire training corpus or raw data chunks just to hand off the models.

Normally exclude:
- Large raw groundwater, rainfall and ET files.
- Large Parquet training/validation datasets.
- Intermediate phase outputs and event-level training datasets.
- Duplicate model artifacts and old candidate models not selected for deployment.
- Local machine paths and temporary outputs.
- `.env` files, credentials, API keys or database passwords.

Use `.gitignore` entries such as:

```gitignore
.env
.env.*
!.env.example
__pycache__/
*.py[cod]
.venv/
venv/
data/raw/
data/processed/
*.parquet
*.csv
*.tmp
```

If a small, anonymised test fixture is needed, create a separate deliberately small sample file and document that it is synthetic/test-only.

---

## 11. Dependency and artifact compatibility

`joblib` artifacts are Python pickle-based objects. The backend environment must use compatible Python and library versions.

Before deployment:
1. Confirm the Python, scikit-learn, XGBoost, NumPy, pandas and joblib versions used when the artifacts were created.
2. Record those versions in an inference requirements file (for example, `requirements-inference.txt`).
3. Test loading both artifacts in the exact backend container/runtime.
4. Run a known-input smoke test and compare the result with the ML environment.
5. Do not load joblib files from untrusted sources.

The supplied reports do not fully establish a complete pinned inference environment. The ML team should provide the original environment/lock file or a `pip freeze` from the environment that successfully loads and runs these artifacts. Do not guess package versions.

---

## 12. Backend integration checklist

### Before coding
- [ ] Confirm both model artifacts are present and accessible.
- [ ] Confirm compatible Python/library versions.
- [ ] Agree on station identifiers and timestamp/timezone conventions.
- [ ] Confirm groundwater measurement interpretation and units.
- [ ] Confirm how daily readings are aggregated and how duplicates are handled.
- [ ] Confirm the historical-data retention/query strategy.
- [ ] Confirm station metadata fields and strict Sy reference mapping availability.

### Feature generation
- [ ] Implement the 14 forecast features exactly.
- [ ] Implement the 37 numeric and 9 categorical recharge features.
- [ ] Match rolling-window and lag definitions to training.
- [ ] Handle missing rainfall/ET without inventing observations.
- [ ] Preserve nulls and source counts correctly.
- [ ] Return insufficient-input status where required features cannot be constructed.

### Inference and API
- [ ] Load models once at startup, not on every request.
- [ ] Implement 7-day persistence rule.
- [ ] Implement 30-day and 90-day bundle inference.
- [ ] Implement provisional recharge inference separately.
- [ ] Return units, forecast origin, target date/horizon and data freshness.
- [ ] Include the provisional recharge caveat in the response.
- [ ] Keep block storage-change calculation separate.

### Testing
- [ ] Test a station with complete history.
- [ ] Test missing rainfall.
- [ ] Test missing ET.
- [ ] Test missing/irregular groundwater dates.
- [ ] Test insufficient historical readings.
- [ ] Test unknown categorical values.
- [ ] Compare backend feature rows with ML-generated reference rows.
- [ ] Compare backend predictions with known ML-environment predictions.
- [ ] Test stale data and invalid units.

---

## 13. Is this repository sufficient to hand over?

**Sufficient for the backend team to begin integration:** yes, if the repository includes:
- Both selected `.joblib` artifacts.
- The persistence script.
- The final HGB confirmation script.
- The two model reports.
- This README and a clearly documented feature contract.

**Not sufficient for production inference by itself:** the backend still needs:
- A working historical observation store/query.
- Forecast and recharge online feature-generation modules.
- Confirmed model dependency versions.
- Small reference test cases (feature rows and expected predictions) for parity testing.
- A decision on missing-history and missing-climate-data behaviour.

The supplied training/data-builder scripts explain how datasets were prepared, but they do not constitute a ready-made online inference API. The backend team must build the online feature builders and test them against the training definitions.

---

## 14. Final recommended handoff package

### Required
- `models/aquaviz_forecasting_bundle_v1.joblib`
- `models/aquaviz_hgb_provisional.joblib`
- `scripts/persistence_forecaster.py`
- `scripts/aquaviz_final_hgb_confirmation.py`
- `reports/aquaviz_forecasting_bundle_v1_report.json`
- `reports/final_validation_report.json`
- `README.md` (this document)

### Recommended reference folder
- `scripts/build_aquaviz_forecasting_bundle.py`
- `scripts/compare_forecasting_candidates.py`
- `scripts/aquaviz_recharge_dataset_builder_v2.py`
- `scripts/aquaviz_recharge_validation_v5.py`
- `scripts/aquaviz_recharge_model_comparison_v4.py`
- `scripts/aquaviz_train_final_recharge_models.py`
- `scripts/build_daily_dataset.py`
- Optional `scripts/provenance/` Phase 5/11/12/13/16 scripts.

**Do not add every raw data chunk or every historical candidate model.** Keep the repository focused on the selected artifacts, traceability and the exact information the backend needs to implement inference.
