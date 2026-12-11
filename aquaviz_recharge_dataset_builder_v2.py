"""
AquaViz — Recharge ML Dataset Builder v2
Builds a two-tier event dataset without treating uncorrected Tier B scenarios
as supervised recharge labels.

Tier A:
  Reviewed Phase-16 provisional WTF/Sy scenarios with recession parameter,
  strict nearby Sy-reference candidate, and no targeted anomaly hold.
  These are provisional method-derived labels, not measured recharge.

Tier B:
  Candidate rise events without a matched recession parameter, but with a
  strict nearby Sy-reference candidate and no targeted anomaly hold.
  Retained for audit/sensitivity work only. No supervised recharge target is
  assigned. An uncorrected WTF x Sy proxy is provided for inspection only.

The source groundwater/climate/reference files are never modified.
"""
from pathlib import Path
import json
import math
import sys
import duckdb
import pandas as pd

ROOT = Path.cwd()

GW = ROOT / "data/processed/cgwb_ggz_pipeline/cgwb_ggz_daily.parquet"
RAIN = ROOT / "data/processed/recharge_data_audit/rainfall_daily_raw.parquet"
ET = ROOT / "data/processed/recharge_data_audit/et_daily_raw.parquet"
EVENTS = ROOT / "data/processed/recharge_data_clean/phase16_provisional_recharge_scenarios_reviewed.csv"
SY = ROOT / "data/processed/recharge_data_clean/ggz_reference_sy_matches_v2.csv"
GEO = ROOT / "data/processed/recharge_data_clean/station_hydrogeological_classification.csv"
RECESSION = ROOT / "data/processed/recharge_data_clean/phase12_station_recession_parameters.csv"

OUT = ROOT / "data/processed/aquaviz_recharge_ml_v2"
COMBINED = OUT / "aquaviz_recharge_all_tiers.parquet"
TIER_A = OUT / "aquaviz_recharge_tier_a_training.parquet"
TIER_B = OUT / "aquaviz_recharge_tier_b_review_only.parquet"
AUDIT = OUT / "aquaviz_recharge_station_audit_v2.csv"
REPORT = OUT / "aquaviz_recharge_dataset_report_v2.json"

MEMORY_LIMIT = "4GB"
THREADS = 1
MAX_TEMP = "12GB"


def qpath(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def require_files(paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required project files are missing:\n- " + "\n- ".join(missing) +
            "\nCheck the paths; do not rerun earlier pipeline phases."
        )


def as_bool(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def main():
    print("AquaViz — Recharge ML Dataset Builder v2")
    print("=" * 78)
    require_files([GW, RAIN, ET, EVENTS, SY, GEO, RECESSION])

    OUT.mkdir(parents=True, exist_ok=True)
    outputs = [COMBINED, TIER_A, TIER_B, AUDIT, REPORT]
    existing = [p.name for p in outputs if p.exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing output(s) in {OUT}: {existing}. "
            "Rename/archive this output folder first if you intentionally want a fresh run."
        )

    # ----- Read and validate the event labels and station-level Sy evidence -----
    ev = pd.read_csv(EVENTS, low_memory=False)
    sy = pd.read_csv(SY, low_memory=False)
    required_ev = {
        "station_code", "observation_date", "recession_parameter_match",
        "provisional_water_table_rise_m", "provisional_recharge_mm_scenario",
        "ml_training_eligible", "source_anomaly_review_status",
        "measurement_interpretation_status"
    }
    required_sy = {
        "ggz_station_code", "sy_candidate", "match_status",
        "aquifer_type_agreement", "nearest_distance_km"
    }
    if not required_ev.issubset(ev.columns):
        raise RuntimeError(f"Phase-16 reviewed file missing columns: {sorted(required_ev-set(ev.columns))}")
    if not required_sy.issubset(sy.columns):
        raise RuntimeError(f"Sy reference file missing columns: {sorted(required_sy-set(sy.columns))}")

    ev["station_code"] = ev["station_code"].astype(str).str.strip()
    ev["observation_date"] = pd.to_datetime(ev["observation_date"], errors="coerce").dt.normalize()
    for c in ["provisional_water_table_rise_m", "provisional_recharge_mm_scenario"]:
        ev[c] = pd.to_numeric(ev[c], errors="coerce")
    ev["recession_parameter_match_bool"] = as_bool(ev["recession_parameter_match"])
    ev["ml_training_eligible_bool"] = as_bool(ev["ml_training_eligible"])
    ev["anomaly_hold_bool"] = ev["source_anomaly_review_status"].astype(str).str.contains(
        "HOLD_SOURCE_DATA_ANOMALY_REVIEW", case=False, na=False
    )

    sy["ggz_station_code"] = sy["ggz_station_code"].astype(str).str.strip()
    sy["sy_candidate"] = pd.to_numeric(sy["sy_candidate"], errors="coerce")
    sy["nearest_distance_km"] = pd.to_numeric(sy["nearest_distance_km"], errors="coerce")
    strict = (
        sy["match_status"].eq("CLOSE_AND_AQUIFER_AGREES_REVIEW_REQUIRED")
        & as_bool(sy["aquifer_type_agreement"])
        & sy["nearest_distance_km"].le(1.0)
        & sy["sy_candidate"].gt(0)
        & sy["sy_candidate"].lt(1)
    )
    sy_strict = sy.loc[strict].copy()
    if sy_strict["ggz_station_code"].duplicated().any():
        raise RuntimeError("Multiple strict Sy reference rows per GGZ station; resolve ambiguity before building labels.")
    sy_map = sy_strict.set_index("ggz_station_code")

    ev["strict_sy_reference_candidate"] = ev["station_code"].isin(sy_map.index)
    ev["strict_reference_sy"] = ev["station_code"].map(sy_map["sy_candidate"])
    ev["strict_sy_match_distance_km"] = ev["station_code"].map(sy_map["nearest_distance_km"])
    ev["strict_sy_reference_station"] = ev["station_code"].map(sy_map.get("reference_station_code_as_in_csv", pd.Series(dtype=object)))
    ev["strict_sy_aquifer_agreement"] = ev["station_code"].map(sy_map["aquifer_type_agreement"])

    # Require the strict match to agree with the value already carried in Phase 16.
    if "sy_candidate" in ev.columns:
        ev["phase16_sy_candidate"] = pd.to_numeric(ev["sy_candidate"], errors="coerce")
        mismatch = (
            ev["strict_sy_reference_candidate"]
            & ev["phase16_sy_candidate"].notna()
            & ((ev["phase16_sy_candidate"] - ev["strict_reference_sy"]).abs() > 1e-9)
        )
        if mismatch.any():
            raise RuntimeError(
                f"{int(mismatch.sum())} event rows have a Phase-16 Sy value that conflicts "
                "with the strict Sy reference file. Resolve the station mapping before proceeding."
            )

    valid_event = ev["observation_date"].notna() & ev["station_code"].ne("")
    valid_event &= ev["strict_sy_reference_candidate"]
    valid_event &= ~ev["anomaly_hold_bool"]

    tier_a_mask = (
        valid_event
        & ev["recession_parameter_match_bool"]
        & ev["ml_training_eligible_bool"]
        & ev["provisional_recharge_mm_scenario"].notna()
        & ev["provisional_recharge_mm_scenario"].ge(0)
    )
    tier_b_mask = (
        valid_event
        & ~ev["recession_parameter_match_bool"]
        & ev["provisional_water_table_rise_m"].notna()
        & ev["provisional_water_table_rise_m"].gt(0)
    )

    ev["dataset_tier"] = "EXCLUDED_OR_HOLD"
    ev.loc[tier_a_mask, "dataset_tier"] = "TIER_A_CORRECTED_PROVISIONAL"
    ev.loc[tier_b_mask, "dataset_tier"] = "TIER_B_UNCORRECTED_REVIEW_ONLY"

    ev["target_recharge_mm"] = pd.NA
    ev.loc[tier_a_mask, "target_recharge_mm"] = ev.loc[tier_a_mask, "provisional_recharge_mm_scenario"]
    ev["exploratory_unadjusted_wtf_sy_proxy_mm"] = pd.NA
    ev.loc[tier_b_mask, "exploratory_unadjusted_wtf_sy_proxy_mm"] = (
        ev.loc[tier_b_mask, "provisional_water_table_rise_m"]
        * ev.loc[tier_b_mask, "strict_reference_sy"] * 1000.0
    )
    ev["primary_supervised_target_eligible"] = tier_a_mask
    ev["tier_b_is_training_label"] = False
    ev["label_interpretation"] = "NOT_A_MEASURED_RECHARGE_OBSERVATION"
    ev.loc[tier_a_mask, "label_interpretation"] = "PROVISIONAL_RECESSION_CORRECTED_WTF_SY_SCENARIO"
    ev.loc[tier_b_mask, "label_interpretation"] = "UNCORRECTED_WTF_SY_PROXY_REVIEW_ONLY"

    selected = ev.loc[tier_a_mask | tier_b_mask].copy()
    if selected.empty:
        raise RuntimeError("No Tier A or Tier B events passed the strict Sy/event checks.")
    if selected.duplicated(["station_code", "observation_date"]).any():
        dup = selected.loc[selected.duplicated(["station_code", "observation_date"], keep=False),
                            ["station_code", "observation_date"]].head(10)
        raise RuntimeError(f"Duplicate station/date event keys found:\n{dup.to_string(index=False)}")

    tier_a_rows = int(tier_a_mask.sum())
    tier_b_rows = int(tier_b_mask.sum())
    tier_a_stations = int(ev.loc[tier_a_mask, "station_code"].nunique())
    tier_b_stations = int(ev.loc[tier_b_mask, "station_code"].nunique())

    print(f"Phase-16 reviewed input rows: {len(ev):,}")
    print(f"Strict Sy reference stations: {len(sy_strict):,}")
    print(f"Tier A corrected provisional labels: {tier_a_rows:,} rows / {tier_a_stations} stations")
    print(f"Tier B uncorrected review-only events: {tier_b_rows:,} rows / {tier_b_stations} stations")
    print("Tier B will NOT receive a supervised recharge target.")

    # Keep only event rows selected above for the history join.
    event_sql = selected.copy()
    event_sql["observation_date"] = event_sql["observation_date"].dt.date
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
    con.execute(f"SET threads={THREADS}")
    con.execute("SET preserve_insertion_order=false")
    temp_dir = OUT / "duckdb_temp"
    temp_dir.mkdir(exist_ok=True)
    con.execute(f"SET temp_directory={qpath(temp_dir)}")
    con.execute(f"SET max_temp_directory_size='{MAX_TEMP}'")

    # Validate schemas so a changed upstream file fails early and clearly.
    gw_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({qpath(GW)})").fetchall()}
    need_gw = {"stationCode", "stationName", "state", "district", "observation_date",
               "groundwater_level_m", "source_readings"}
    if not need_gw.issubset(gw_cols):
        raise RuntimeError(f"Groundwater Parquet missing columns: {sorted(need_gw-gw_cols)}")
    rain_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({qpath(RAIN)})").fetchall()}
    need_rain = {"state", "district", "station_code", "station_name", "agency",
                 "latitude", "longitude", "date", "rainfall_value", "unit"}
    if not need_rain.issubset(rain_cols):
        raise RuntimeError(f"Rainfall Parquet missing columns: {sorted(need_rain-rain_cols)}")
    et_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({qpath(ET)})").fetchall()}
    need_et = {"state", "district", "agency", "date", "et_value", "unit"}
    if not need_et.issubset(et_cols):
        raise RuntimeError(f"ET Parquet missing columns: {sorted(need_et-et_cols)}")

    con.register("selected_events_df", event_sql)
    con.execute("CREATE TEMP VIEW events AS SELECT * FROM selected_events_df")
    con.execute(f"CREATE TEMP VIEW geology AS SELECT * FROM read_csv_auto({qpath(GEO)}, HEADER=TRUE)")
    con.execute(f"CREATE TEMP VIEW sy_all AS SELECT * FROM read_csv_auto({qpath(SY)}, HEADER=TRUE)")
    con.execute(f"CREATE TEMP VIEW recession AS SELECT * FROM read_csv_auto({qpath(RECESSION)}, HEADER=TRUE)")

    con.execute("""
    CREATE TEMP VIEW event_stations AS
    SELECT DISTINCT CAST(station_code AS VARCHAR) AS station_code FROM events
    """)

    # Climate aggregation retains the same operational assumptions as v1.
    # Rainfall is summed per gauge/day then averaged across gauges per district/day.
    con.execute(f"""
    CREATE TEMP VIEW rain_district_daily AS
    WITH raw AS (
      SELECT state, district, station_code, station_name, agency, latitude, longitude,
             CAST(date AS DATE) AS obs_date,
             TRY_CAST(rainfall_value AS DOUBLE) AS rainfall_value,
             LOWER(TRIM(COALESCE(unit,''))) AS unit
      FROM read_parquet({qpath(RAIN)})
      WHERE date IS NOT NULL AND rainfall_value IS NOT NULL
      GROUP BY ALL
    ), gauge_day AS (
      SELECT state, district, station_code, obs_date,
             SUM(rainfall_value) AS rain_station_day_mm,
             COUNT(*) AS rain_records
      FROM raw WHERE unit='mm'
      GROUP BY state, district, station_code, obs_date
    )
    SELECT LOWER(TRIM(state)) AS state_key, LOWER(TRIM(district)) AS district_key,
           obs_date, AVG(rain_station_day_mm) AS rainfall_mm,
           COUNT(*) AS rain_gauge_count, SUM(rain_records) AS rain_source_records
    FROM gauge_day GROUP BY 1,2,3
    """)

    con.execute(f"""
    CREATE TEMP VIEW et_district_daily AS
    WITH raw AS (
      SELECT state, district, agency, CAST(date AS DATE) AS obs_date,
             TRY_CAST(et_value AS DOUBLE) AS et_value, COALESCE(unit,'') AS unit
      FROM read_parquet({qpath(ET)})
      WHERE date IS NOT NULL AND et_value IS NOT NULL
      GROUP BY ALL
    )
    SELECT LOWER(TRIM(state)) AS state_key, LOWER(TRIM(district)) AS district_key,
           obs_date, AVG(et_value) AS et_value,
           COUNT(*) AS et_source_records,
           STRING_AGG(DISTINCT unit, '|') AS et_units_seen
    FROM raw GROUP BY 1,2,3
    """)

    con.execute(f"""
    CREATE TEMP VIEW daily AS
    SELECT CAST(g.stationCode AS VARCHAR) AS station_code,
           g.stationName AS station_name, g.state, g.district,
           CAST(g.observation_date AS DATE) AS observation_date,
           TRY_CAST(g.groundwater_level_m AS DOUBLE) AS groundwater_level_m,
           TRY_CAST(g.source_readings AS INTEGER) AS source_readings,
           rd.rainfall_mm, rd.rain_gauge_count, rd.rain_source_records,
           ed.et_value, ed.et_source_records, ed.et_units_seen
    FROM read_parquet({qpath(GW)}) g
    INNER JOIN event_stations es ON CAST(g.stationCode AS VARCHAR)=es.station_code
    LEFT JOIN rain_district_daily rd
      ON LOWER(TRIM(g.state))=rd.state_key
     AND LOWER(TRIM(g.district))=rd.district_key
     AND CAST(g.observation_date AS DATE)=rd.obs_date
    LEFT JOIN et_district_daily ed
      ON LOWER(TRIM(g.state))=ed.state_key
     AND LOWER(TRIM(g.district))=ed.district_key
     AND CAST(g.observation_date AS DATE)=ed.obs_date
    WHERE g.observation_date IS NOT NULL
      AND g.groundwater_level_m IS NOT NULL
    QUALIFY ROW_NUMBER() OVER (
      PARTITION BY CAST(g.stationCode AS VARCHAR), CAST(g.observation_date AS DATE)
      ORDER BY TRY_CAST(g.source_readings AS INTEGER) DESC NULLS LAST
    )=1
    """)

    con.execute("""
    CREATE TEMP VIEW daily_features AS
    SELECT *,
      EXTRACT(MONTH FROM observation_date) AS month_num,
      SIN(2*PI()*EXTRACT(MONTH FROM observation_date)/12.0) AS month_sin,
      COS(2*PI()*EXTRACT(MONTH FROM observation_date)/12.0) AS month_cos,
      AVG(groundwater_level_m) OVER w3 AS gw_mean_3d,
      AVG(groundwater_level_m) OVER w7 AS gw_mean_7d,
      STDDEV_SAMP(groundwater_level_m) OVER w7 AS gw_std_7d,
      MIN(groundwater_level_m) OVER w7 AS gw_min_7d,
      MAX(groundwater_level_m) OVER w7 AS gw_max_7d,
      COUNT(groundwater_level_m) OVER w7 AS gw_count_7d,
      AVG(groundwater_level_m) OVER w15 AS gw_mean_15d,
      AVG(groundwater_level_m) OVER w30 AS gw_mean_30d,
      STDDEV_SAMP(groundwater_level_m) OVER w30 AS gw_std_30d,
      MIN(groundwater_level_m) OVER w30 AS gw_min_30d,
      MAX(groundwater_level_m) OVER w30 AS gw_max_30d,
      COUNT(groundwater_level_m) OVER w30 AS gw_count_30d,
      SUM(rainfall_mm) OVER w3 AS rain_sum_3d,
      SUM(rainfall_mm) OVER w7 AS rain_sum_7d,
      SUM(rainfall_mm) OVER w15 AS rain_sum_15d,
      SUM(rainfall_mm) OVER w30 AS rain_sum_30d,
      COUNT(rainfall_mm) OVER w7 AS rain_count_7d,
      COUNT(rainfall_mm) OVER w30 AS rain_count_30d,
      AVG(et_value) OVER w7 AS et_mean_7d,
      AVG(et_value) OVER w30 AS et_mean_30d,
      COUNT(et_value) OVER w7 AS et_count_7d,
      COUNT(et_value) OVER w30 AS et_count_30d,
      LAG(groundwater_level_m,1) OVER ord AS gw_previous_record,
      LAG(groundwater_level_m,7) OVER ord AS gw_seven_records_prior,
      LAG(groundwater_level_m,30) OVER ord AS gw_thirty_records_prior,
      LAG(observation_date,1) OVER ord AS previous_record_date
    FROM daily
    WINDOW
      w3 AS (PARTITION BY station_code ORDER BY observation_date RANGE BETWEEN INTERVAL 2 DAY PRECEDING AND CURRENT ROW),
      w7 AS (PARTITION BY station_code ORDER BY observation_date RANGE BETWEEN INTERVAL 6 DAY PRECEDING AND CURRENT ROW),
      w15 AS (PARTITION BY station_code ORDER BY observation_date RANGE BETWEEN INTERVAL 14 DAY PRECEDING AND CURRENT ROW),
      w30 AS (PARTITION BY station_code ORDER BY observation_date RANGE BETWEEN INTERVAL 29 DAY PRECEDING AND CURRENT ROW),
      ord AS (PARTITION BY station_code ORDER BY observation_date)
    """)

    con.execute("""
    CREATE TEMP VIEW event_features AS
    SELECT e.*,
      f.station_name AS feature_station_name,
      f.state AS feature_state,
      f.district AS feature_district,
      f.observation_date AS feature_date,
      f.groundwater_level_m AS feature_groundwater_level_m,
      f.source_readings,
      f.rainfall_mm, f.rain_gauge_count, f.rain_source_records,
      f.et_value, f.et_source_records, f.et_units_seen,
      f.month_num, f.month_sin, f.month_cos,
      f.gw_mean_3d, f.gw_mean_7d, f.gw_std_7d, f.gw_min_7d, f.gw_max_7d, f.gw_count_7d,
      f.gw_mean_15d, f.gw_mean_30d, f.gw_std_30d, f.gw_min_30d, f.gw_max_30d, f.gw_count_30d,
      f.rain_sum_3d, f.rain_sum_7d, f.rain_sum_15d, f.rain_sum_30d,
      f.rain_count_7d, f.rain_count_30d,
      f.et_mean_7d, f.et_mean_30d, f.et_count_7d, f.et_count_30d,
      f.gw_previous_record, f.gw_seven_records_prior, f.gw_thirty_records_prior,
      DATE_DIFF('day', f.previous_record_date, f.observation_date) AS previous_reading_gap_days
    FROM events e
    LEFT JOIN daily_features f
      ON CAST(e.station_code AS VARCHAR)=f.station_code
     AND CAST(e.observation_date AS DATE)=f.observation_date
    """)

    con.execute("""
    CREATE TEMP VIEW geo_one AS
    SELECT CAST(station_code AS VARCHAR) AS station_code,
      ANY_VALUE(wellAquiferType) AS wellAquiferType,
      ANY_VALUE(well_type) AS well_type,
      ANY_VALUE(aquifer_type) AS aquifer_type,
      ANY_VALUE(principal_aquifer_group) AS principal_aquifer_group,
      ANY_VALUE(major_aquifer_subclass) AS major_aquifer_subclass,
      ANY_VALUE(geological_age) AS geological_age,
      ANY_VALUE(classification_status) AS classification_status
    FROM geology GROUP BY 1
    """)

    con.execute("""
    CREATE TEMP VIEW final_data AS
    SELECT ef.*, g.wellAquiferType, g.well_type, g.aquifer_type,
      g.principal_aquifer_group, g.major_aquifer_subclass, g.geological_age,
      g.classification_status,
      CASE WHEN ef.feature_date IS NULL THEN 'NO_MATCHING_DAILY_FEATURE_ROW'
           ELSE 'FEATURE_ROW_MATCHED' END AS feature_join_status
    FROM event_features ef
    LEFT JOIN geo_one g ON CAST(ef.station_code AS VARCHAR)=g.station_code
    """)

    # Materialize combined dataset and the two explicitly separated tiers.
    con.execute(f"COPY (SELECT * FROM final_data ORDER BY station_code, observation_date) TO {qpath(COMBINED)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.execute(f"COPY (SELECT * FROM final_data WHERE dataset_tier='TIER_A_CORRECTED_PROVISIONAL' ORDER BY station_code, observation_date) TO {qpath(TIER_A)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.execute(f"COPY (SELECT * FROM final_data WHERE dataset_tier='TIER_B_UNCORRECTED_REVIEW_ONLY' ORDER BY station_code, observation_date) TO {qpath(TIER_B)} (FORMAT PARQUET, COMPRESSION ZSTD)")

    summary = con.execute("""
      SELECT dataset_tier,
        COUNT(*) AS rows,
        COUNT(DISTINCT station_code) AS stations,
        COUNT(*) FILTER (WHERE feature_join_status='FEATURE_ROW_MATCHED') AS feature_matched_rows,
        COUNT(*) FILTER (WHERE feature_join_status<>'FEATURE_ROW_MATCHED') AS feature_missing_rows,
        COUNT(target_recharge_mm) AS supervised_target_rows,
        MIN(observation_date) AS first_date,
        MAX(observation_date) AS last_date
      FROM final_data
      GROUP BY dataset_tier
      ORDER BY dataset_tier
    """).fetchdf()
    total_features = con.execute("""
      SELECT COUNT(*) AS rows,
        COUNT(*) FILTER (WHERE feature_join_status='FEATURE_ROW_MATCHED') AS matched,
        COUNT(*) FILTER (WHERE feature_join_status<>'FEATURE_ROW_MATCHED') AS unmatched
      FROM final_data
    """).fetchdf().iloc[0].to_dict()
    con.close()

    # Station-level audit: include all Sy reference catalogue stations.
    sy_audit = sy.copy()
    sy_audit["strict_sy_reference_candidate"] = strict
    recession_df = pd.read_csv(RECESSION, low_memory=False)
    recession_df["station_code"] = recession_df["station_code"].astype(str).str.strip()
    recession_stations = set(recession_df["station_code"])
    event_station_tiers = selected.groupby("station_code")["dataset_tier"].agg(
        lambda x: "|".join(sorted(set(x)))
    ).to_dict()
    sy_audit["has_recession_parameter"] = sy_audit["ggz_station_code"].isin(recession_stations)
    sy_audit["has_phase13_event"] = sy_audit["ggz_station_code"].isin(set(ev["station_code"]))
    sy_audit["dataset_tier"] = sy_audit["ggz_station_code"].map(event_station_tiers).fillna("NO_INCLUDED_EVENT")
    sy_audit["station_training_status"] = "NO_INCLUDED_EVENT"
    sy_audit.loc[sy_audit["strict_sy_reference_candidate"] & sy_audit["has_phase13_event"] & ~sy_audit["has_recession_parameter"],
                 "station_training_status"] = "TIER_B_REVIEW_ONLY"
    sy_audit.loc[sy_audit["strict_sy_reference_candidate"] & sy_audit["has_phase13_event"] & sy_audit["has_recession_parameter"],
                 "station_training_status"] = "TIER_A_PROVISIONAL_LABELS"
    sy_audit.to_csv(AUDIT, index=False)

    # Reconcile actual observed counts and report all exclusions transparently.
    report = {
        "status": "COMPLETED",
        "purpose": "Two-tier event-level provisional WTF/Sy recharge ML dataset",
        "input_phase16_rows": int(len(ev)),
        "input_event_stations": int(ev["station_code"].nunique()),
        "strict_sy_reference_stations_in_catalogue": int(len(sy_strict)),
        "phase13_event_stations_with_strict_sy_candidate": int(ev.loc[ev["strict_sy_reference_candidate"], "station_code"].nunique()),
        "target_tier_a": {
            "rows": tier_a_rows,
            "stations": tier_a_stations,
            "target": "provisional_recharge_mm_scenario",
            "meaning": "Reviewed provisional recession-corrected WTF/Sy scenario; not measured recharge."
        },
        "review_only_tier_b": {
            "rows": tier_b_rows,
            "stations": tier_b_stations,
            "target_recharge_mm": "NULL — deliberately not used as supervised recharge label",
            "diagnostic_proxy": "positive provisional_water_table_rise_m * strict_reference_sy * 1000; uncorrected and not validated recharge"
        },
        "excluded_or_held_rows": int(len(ev) - tier_a_rows - tier_b_rows),
        "source_anomaly_hold_rows": int(ev["anomaly_hold_bool"].sum()),
        "combined_dataset": {
            "rows": int(total_features["rows"]),
            "feature_matched_rows": int(total_features["matched"]),
            "feature_unmatched_rows": int(total_features["unmatched"]),
            "stations": int(selected["station_code"].nunique())
        },
        "tier_summary": summary.to_dict(orient="records"),
        "features": [
            "groundwater level at event date",
            "groundwater rolling statistics over 3/7/15/30 days",
            "rainfall rolling totals over 3/7/15/30 days",
            "ET rolling means over 7/30 days",
            "calendar seasonality",
            "well/aquifer and regional geology descriptors"
        ],
        "important_exclusions": [
            "Tier B events are not assigned a supervised recharge target because no matched recession parameter exists.",
            "Tier B unadjusted WTF x Sy values are diagnostic proxies only and must not be used as recharge labels.",
            "Sy references are nearby catalogue candidates requiring manual station-level confirmation.",
            "GGZ measurement sign/reference convention remains provisional and must be confirmed.",
            "Recession parameters and Tier A targets are provisional method-derived estimates, not independent field measurements.",
            "District-level rainfall/ET aggregation is an operational approximation; rainfall units and ET units/spatial representativeness require review.",
            "Do not interpret model R2 against Tier A as independent field-recharge accuracy."
        ],
        "memory_limit": MEMORY_LIMIT,
        "threads": THREADS,
        "outputs": {
            "combined": str(COMBINED),
            "tier_a_training": str(TIER_A),
            "tier_b_review_only": str(TIER_B),
            "station_audit": str(AUDIT),
            "report": str(REPORT)
        }
    }
    REPORT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    print("\n" + "=" * 78)
    print("AQUAVIZ TWO-TIER RECHARGE DATASET BUILD COMPLETED")
    print("=" * 78)
    print(f"Tier A: {tier_a_rows:,} rows / {tier_a_stations} stations (primary provisional labels)")
    print(f"Tier B: {tier_b_rows:,} rows / {tier_b_stations} stations (review only; no target)")
    print(f"Combined rows: {int(total_features['rows']):,}")
    print(f"Feature matches: {int(total_features['matched']):,}")
    print(f"Feature missing: {int(total_features['unmatched']):,}")
    print(f"Output folder: {OUT.resolve()}")
    print("\nUse ONLY the Tier A file for primary supervised recharge training.")
    print("Tier B is retained for review/sensitivity work, not as labelled recharge.")
    print("No source datasets were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[STOP] {type(exc).__name__}: {exc}")
        raise
