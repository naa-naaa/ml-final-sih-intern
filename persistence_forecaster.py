"""
Seven-day groundwater forecast using the persistence baseline.

This is a deterministic forecasting rule, not a trained ML model.
It assumes the groundwater level remains unchanged over the forecast horizon.
"""


def forecast_7_day(latest_groundwater_level_m: float) -> dict:
    """
    Generate a 7-day groundwater level forecast.

    Args:
        latest_groundwater_level_m: Latest valid groundwater level in metres.

    Returns:
        Dictionary containing the forecast and method details.
    """
    if latest_groundwater_level_m is None:
        raise ValueError("Latest groundwater level is required.")

    level = float(latest_groundwater_level_m)

    if not (-500 <= level <= 500):
        raise ValueError("Groundwater level is outside the accepted range.")

    return {
        "forecast_horizon_days": 7,
        "predicted_groundwater_level_m": level,
        "method": "persistence",
        "description": "Forecast equals the latest observed groundwater level."
    }
