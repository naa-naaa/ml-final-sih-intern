from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "recharge_data_clean"
DAILY_PATH = DATA / "phase5_provisional_water_table_rise_daily.parquet"
SCREEN_PATH = DATA / "phase10_recession_candidate_screening.csv"
OUT_ALL = DATA / "phase11_recession_dry_window_assessment.csv"
OUT_SHORTLIST = DATA / "phase11_recession_priority_shortlist.csv"
OUT_REPORT = DATA / "phase11_recession_shortlist_report.txt"

def main():
    for p in [DAILY_PATH, SCREEN_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Complete previous phases first.")
    daily = pd.read_parquet(DAILY_PATH)
    screen = pd.read_csv(SCREEN_PATH, low_memory=False)
    st = "station_code" if "station_code" in daily.columns else "stationCode"
    dt, rain = "observation_date", "rainfall_value"
    for c in [st, dt, rain]:
        if c not in daily.columns:
            raise KeyError(f"Missing expected column {c}")
    daily[st] = daily[st].astype(str)
    daily[dt] = pd.to_datetime(daily[dt], errors="coerce")
    daily[rain] = pd.to_numeric(daily[rain], errors="coerce")
    daily = daily.dropna(subset=[st, dt]).sort_values([st, dt]).drop_duplicates([st, dt], keep="last")
    screen["station_code"] = screen["station_code"].astype(str)
    screen["segment_start_date"] = pd.to_datetime(screen["segment_start_date"], errors="coerce")
    screen["segment_end_date"] = pd.to_datetime(screen["segment_end_date"], errors="coerce")
    rows = []
    for _, seg in screen.iterrows():
        station, start, end = seg["station_code"], seg["segment_start_date"], seg["segment_end_date"]
        if pd.isna(start) or pd.isna(end):
            continue
        sd = daily[daily[st] == station]
        during = sd[(sd[dt] >= start) & (sd[dt] <= end)]
        prior = sd[(sd[dt] >= start - pd.Timedelta(days=7)) & (sd[dt] < start)]
        def describe(window, expected):
            vals = window[rain].dropna()
            n = len(vals)
            pos, zero, neg = int((vals > 0).sum()), int((vals == 0).sum()), int((vals < 0).sum())
            status = "NO_RAINFALL_RECORD" if n == 0 else ("POSITIVE_VALUE_PRESENT" if pos else ("NEGATIVE_VALUE_REVIEW" if neg else "OBSERVED_ZERO_ONLY"))
            return n, zero, pos, neg, (n / expected if expected else np.nan), status
        duration = max(1, (end.normalize() - start.normalize()).days + 1)
        d, p = describe(during, duration), describe(prior, 7)
        tier = str(seg.get("quality_tier", ""))
        tier_ab = tier in {"TIER_A_STRONG_LINEAR_FIT", "TIER_B_ACCEPTABLE_LINEAR_FIT"}
        both_zero = d[5] == "OBSERVED_ZERO_ONLY" and p[5] == "OBSERVED_ZERO_ONLY"
        slope = pd.to_numeric(pd.Series([seg.get("linear_depth_recession_rate_m_day", np.nan)]), errors="coerce").iloc[0]
        rows.append({
            "segment_id": seg["segment_id"], "station_code": station,
            "segment_start_date": start, "segment_end_date": end, "quality_tier": tier,
            "linear_depth_recession_rate_m_day": slope,
            "linear_fit_r2": seg.get("linear_fit_r2", np.nan),
            "linear_fit_rmse_m": seg.get("linear_fit_rmse_m", np.nan),
            "rainfall_observed_days_during": d[0], "rainfall_zero_days_during": d[1],
            "rainfall_positive_days_during": d[2], "rainfall_negative_days_during": d[3],
            "rainfall_coverage_fraction_during": d[4], "rainfall_status_during": d[5],
            "rainfall_observed_days_prior_7d": p[0], "rainfall_zero_days_prior_7d": p[1],
            "rainfall_positive_days_prior_7d": p[2], "rainfall_negative_days_prior_7d": p[3],
            "rainfall_coverage_fraction_prior_7d": p[4], "rainfall_status_prior_7d": p[5],
            "high_slope_review_flag": bool(pd.notna(slope) and slope > 0.50),
            "dry_window_candidate_status": "PRIORITY_CANDIDATE_ZERO_VALUES_OBSERVED_BOTH_WINDOWS" if tier_ab and both_zero else "REVIEW_REQUIRED",
            "recession_physical_validation": "NOT_VALIDATED",
            "rainfall_units_and_semantics": "UNVERIFIED"
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_ALL, index=False)
    shortlist = out[
        out["quality_tier"].isin(["TIER_A_STRONG_LINEAR_FIT", "TIER_B_ACCEPTABLE_LINEAR_FIT"])
        & (out["rainfall_status_during"] == "OBSERVED_ZERO_ONLY")
        & (out["rainfall_status_prior_7d"] == "OBSERVED_ZERO_ONLY")
    ].copy()
    shortlist = shortlist.sort_values(
        ["high_slope_review_flag", "rainfall_coverage_fraction_during", "rainfall_coverage_fraction_prior_7d", "linear_fit_r2"],
        ascending=[True, False, False, False]
    )
    shortlist.to_csv(OUT_SHORTLIST, index=False)
    report = [
        "AquaViz Phase 11 — Recession Candidate Dry-Window Assessment",
        "=" * 72,
        f"All segments assessed: {len(out):,}",
        f"Tier A/B segments with observed zero rainfall only during segment AND prior 7 days: {len(shortlist):,}",
        f"Stations represented in priority shortlist: {shortlist['station_code'].nunique() if len(shortlist) else 0:,}",
        f"Priority shortlist segments with slope >0.50 m/day review flag: {int(shortlist['high_slope_review_flag'].sum()) if len(shortlist) else 0:,}",
        "",
        "IMPORTANT INTERPRETATION:",
        "- Observed zero only means all available non-null rainfall values in that window were zero.",
        "- It does not prove every day has a rainfall observation or that the period was truly rain-free.",
        "- Coverage fractions are reported separately; no arbitrary coverage cutoff is used.",
        "- Rainfall units, interval/cumulative meaning and spatial aggregation remain unverified.",
        "- Tier A/B plus zero-only observations create a review shortlist, not validated natural recession.",
        "- Positive rainfall values do not automatically invalidate a segment.",
        "- No recession correction, Sy application, recharge estimate or ML target is produced.",
        "",
        f"All segment assessment: {OUT_ALL}",
        f"Priority shortlist: {OUT_SHORTLIST}"
    ]
    OUT_REPORT.write_text("\\n".join(report) + "\\n", encoding="utf-8")
    print("\\n".join(report))
    print("\\n[SUCCESS] Phase 11 recession shortlist created.")

if __name__ == "__main__":
    main()
