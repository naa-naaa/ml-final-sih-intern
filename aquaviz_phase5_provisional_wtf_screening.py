from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "recharge_data_clean"

INPUT = DATA / "phase3b_pilot_climate_daily.parquet"
OUT_DAILY = DATA / "phase5_provisional_water_table_rise_daily.parquet"
OUT_EVENTS = DATA / "phase5_provisional_rise_events.csv"
OUT_STATIONS = DATA / "phase5_station_rise_summary.csv"
OUT_REPORT = DATA / "phase5_provisional_wtf_report.txt"


def pick(df, names, required=True):
    for name in names:
        if name in df.columns:
            return name
    if required:
        raise KeyError(f"Required column not found. Tried: {names}")
    return None


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing {INPUT}. Run Phase 3B first.")

    df = pd.read_parquet(INPUT)

    station_col = pick(df, ["stationCode", "station_code", "station_id"])
    date_col = pick(df, ["observation_date", "date"])
    depth_col = pick(df, ["groundwater_level_m", "gwl_m", "water_level_m"])
    rain_col = pick(df, ["rainfall_mm", "rainfall"], required=False)
    et_col = pick(df, ["et_value", "et_mm", "evapotranspiration"], required=False)

    df[station_col] = df[station_col].astype(str)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[depth_col] = pd.to_numeric(df[depth_col], errors="coerce")
    if rain_col:
        df[rain_col] = pd.to_numeric(df[rain_col], errors="coerce")
    if et_col:
        df[et_col] = pd.to_numeric(df[et_col], errors="coerce")

    df = df.dropna(subset=[station_col, date_col, depth_col]).copy()
    df = df.sort_values([station_col, date_col])
    df = df.drop_duplicates([station_col, date_col], keep="last")

    # PROVISIONAL ONLY:
    # Treat recorded value as depth below ground surface (m).
    # Positive water-table rise = previous depth - current depth.
    grouped = df.groupby(station_col, sort=False)
    df["previous_date"] = grouped[date_col].shift(1)
    df["previous_recorded_depth_m"] = grouped[depth_col].shift(1)
    df["gap_days"] = (df[date_col] - df["previous_date"]).dt.days
    df["depth_change_m"] = df[depth_col] - df["previous_recorded_depth_m"]
    df["provisional_water_table_rise_m"] = -df["depth_change_m"]
    df["provisional_rise_rate_m_per_day"] = (
        df["provisional_water_table_rise_m"] / df["gap_days"].where(df["gap_days"] > 0)
    )

    # Restrict event candidates to near-daily intervals (1-3 days).
    # 0.10 m rise is a screening threshold, not a validated hydrologic threshold.
    df["provisional_rise_candidate"] = (
        df["gap_days"].between(1, 3)
        & (df["provisional_water_table_rise_m"] >= 0.10)
    )
    df["provisional_depth_status"] = np.select(
        [df[depth_col] < 0, df[depth_col] == 0, df[depth_col] > 0],
        ["NEGATIVE_DEPTH_ABOVE_GROUND_IF_BGL", "AT_GROUND_SURFACE_IF_BGL", "POSITIVE_DEPTH_BELOW_GROUND_IF_BGL"],
        default="MISSING"
    )
    df["measurement_interpretation_status"] = "PROVISIONAL_BGL_ASSUMPTION_NOT_CONFIRMED"
    df["recharge_estimate_status"] = "NOT_CALCULATED_SY_UNCONFIRMED"

    events = df[df["provisional_rise_candidate"]].copy()
    event_cols = [
        station_col, date_col, "previous_date", "gap_days",
        "previous_recorded_depth_m", depth_col,
        "provisional_water_table_rise_m", "provisional_rise_rate_m_per_day",
    ]
    if rain_col:
        event_cols.append(rain_col)
    if et_col:
        event_cols.append(et_col)
    events = events[event_cols].rename(columns={
        station_col: "station_code",
        date_col: "event_date",
        depth_col: "recorded_depth_m",
    })
    events["event_interpretation"] = "PROVISIONAL_WATER_TABLE_RISE_NOT_CONFIRMED_RECHARGE"

    station_summary = (
        df.groupby(station_col)
        .agg(
            daily_records=(depth_col, "count"),
            date_start=(date_col, "min"),
            date_end=(date_col, "max"),
            negative_depth_days=(depth_col, lambda x: int((x < 0).sum())),
            zero_depth_days=(depth_col, lambda x: int((x == 0).sum())),
            positive_depth_days=(depth_col, lambda x: int((x > 0).sum())),
            provisional_rise_candidate_days=("provisional_rise_candidate", "sum"),
            median_provisional_rise_m=("provisional_water_table_rise_m", "median"),
            max_provisional_rise_m=("provisional_water_table_rise_m", "max"),
        )
        .reset_index()
        .rename(columns={station_col: "station_code"})
    )
    station_summary["measurement_interpretation_status"] = "PROVISIONAL_BGL_ASSUMPTION_NOT_CONFIRMED"
    station_summary["recharge_estimate_status"] = "NOT_CALCULATED_SY_UNCONFIRMED"

    df.to_parquet(OUT_DAILY, index=False)
    events.to_csv(OUT_EVENTS, index=False)
    station_summary.to_csv(OUT_STATIONS, index=False)

    report = [
        "AquaViz Phase 5 — Provisional Water-Table Rise Screening",
        "=" * 68,
        f"Stations analysed: {df[station_col].nunique():,}",
        f"Daily station-date rows: {len(df):,}",
        f"Provisional rise candidate intervals: {len(events):,}",
        f"Stations with candidate rises: {events['station_code'].nunique() if len(events) else 0:,}",
        "",
        "PROVISIONAL ASSUMPTION:",
        "- For sensitivity testing only, recorded GGZ values are treated as depth below ground surface (m).",
        "- Provisional water-table rise = previous depth - current depth.",
        "- Negative recorded depth is labelled as above-ground water level under this assumption.",
        "- This assumption is supported by the NWDP telemetry dataset description but is not yet confirmed",
        "  for every GGZ API record or station-specific sensor reference.",
        "",
        "SCIENTIFIC LIMITATIONS:",
        "- A water-table rise is not automatically recharge; pumping, river interaction, sensor effects,",
        "  barometric effects, and other processes can also change groundwater levels.",
        "- The 0.10 m threshold and 1-3 day interval are screening settings, not validated event criteria.",
        "- No recession correction, specific yield, storage coefficient, or recharge depth is applied.",
        "- No ML target labels are generated.",
        "- Do not present these results as measured or validated recharge.",
        "",
        "Next required inputs before quantitative WTF:",
        "1. Confirmation of GGZ dataValue datum/sign convention and station sensor reference.",
        "2. Confirmed Sy values for unconfined stations.",
        "3. Hydrograph recession segments and defensible antecedent recession correction.",
        "4. Rainfall/ET units and temporal aggregation validation.",
        "",
        f"Daily provisional series: {OUT_DAILY}",
        f"Candidate rise events: {OUT_EVENTS}",
        f"Station summary: {OUT_STATIONS}",
    ]
    OUT_REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print("\n[SUCCESS] Phase 5 provisional screening outputs created.")


if __name__ == "__main__":
    main()
