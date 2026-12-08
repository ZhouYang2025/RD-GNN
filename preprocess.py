"""Prepare the RDGNN station input from local hourly CSV files."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


WEATHER_LIMITS = {
    "PRS": (300, 1100),
    "PRS_Sea": (800, 1100),
    "TEM": (-80, 80),
    "DPT": (-80, 80),
    "RHU": (0, 100),
    "WIN_D_Avg_10mi": (0, 361),
    "WIN_S_Avg_10mi": (0, 100),
    "VIS_HOR_10MI": (None, 90000),
}
POLLUTION_LIMITS = {
    "AQI": (0, 1500),
    "PM2.5": (0, 2000),
    "PM10": (0, 3000),
    "SO2": (0, 1000),
    "NO2": (0, 1000),
    "O3": (0, 1000),
    "CO": (0, 50),
}
POLLUTION = list(POLLUTION_LIMITS)
TARGETS = [
    "PRS_Sea", "TEM", "DPT", "RHU", "U_wind", "V_wind", "VIS_HOR_10MI", *POLLUTION,
]
FEATURES = ["PRS", *TARGETS, "month", "day", "hour", "lon", "lat", "alti"]
GEOGRAPHY = ["lon", "lat", "alti"]


def read_hourly_csv(path: Path, limits: dict, quality_control: bool) -> pd.DataFrame:
    """Read the normalized CSV schema and mask invalid observations."""
    frame = pd.read_csv(path, dtype={"station_id": "string"})
    if frame["station_id"].isna().any():
        raise ValueError(f"{path} contains missing station IDs")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
    if frame["timestamp"].isna().any() or (frame["timestamp"] != frame["timestamp"].dt.floor("h")).any():
        raise ValueError(f"{path} must contain valid timestamps on the hour")
    for feature, (minimum, maximum) in limits.items():
        # An absent measurement column is treated as missing for all rows.
        values = pd.to_numeric(frame.get(feature, np.nan), errors="coerce")
        values = pd.Series(values, index=frame.index)
        values = values.where(np.isfinite(values))
        values = values.where(values == values.clip(lower=minimum, upper=maximum))
        qc = f"Q_{feature}"
        if quality_control and qc in frame:
            values = values.mask(pd.to_numeric(frame[qc], errors="coerce").isin([1, 2, 8, 9]))
        frame[feature] = values
    if quality_control:
        frame["VIS_HOR_10MI"] = frame["VIS_HOR_10MI"].clip(upper=35000)
    return frame[["timestamp", "station_id", *limits]]


def prepare_inputs(data_dir: Path, init_time: pd.Timestamp, past_len: int):
    """Return standardized data, masks, station IDs, distances and statistics."""
    station_frame = pd.read_csv(data_dir / "stations.csv", dtype={"station_id": "string"})
    ids = station_frame["station_id"]
    coordinates = station_frame[GEOGRAPHY].to_numpy(dtype=np.float32)
    if ids.empty or ids.isna().any() or ids.duplicated().any() or not np.isfinite(coordinates).all():
        raise ValueError("stations.csv must have unique IDs and finite coordinates")
    station_ids = ids.tolist()

    times = pd.date_range(end=init_time, periods=past_len, freq="h")
    index = pd.MultiIndex.from_product([times, station_ids], names=["timestamp", "station_id"])
    weather = read_hourly_csv(data_dir / "meteo.csv", WEATHER_LIMITS, quality_control=True)
    weather = weather[weather["timestamp"].isin(times) & weather["station_id"].isin(station_ids)]
    if weather.empty:
        raise ValueError("No meteorological records match the selected window and station list")
    if weather.duplicated(["timestamp", "station_id"]).any():
        raise ValueError("meteo.csv contains duplicate timestamp and station ID pairs")
    aligned = weather.set_index(["timestamp", "station_id"]).reindex(index)
    speed = aligned.pop("WIN_S_Avg_10mi")
    direction = np.radians(aligned.pop("WIN_D_Avg_10mi"))
    aligned["U_wind"] = -speed * np.sin(direction)
    aligned["V_wind"] = -speed * np.cos(direction)

    aqi_path = data_dir / "aqi.csv"
    if aqi_path.is_file():
        mapping = json.loads((data_dir / "matches.json").read_text())
        links = pd.DataFrame(
            [(station, str(aqi_id)) for station in station_ids for aqi_id in mapping.get(station, [])],
            columns=["station_id", "aqi_id"],
        ).drop_duplicates()
        observations = read_hourly_csv(aqi_path, POLLUTION_LIMITS, quality_control=False)
        observations = observations[observations["timestamp"].isin(times)].rename(columns={"station_id": "aqi_id"})
        means = observations.groupby(["timestamp", "aqi_id"], as_index=False)[POLLUTION].mean()
        matched = means.merge(links, on="aqi_id").groupby(["timestamp", "station_id"])[POLLUTION].mean()
        aligned = aligned.join(matched.reindex(index))
    else:
        aligned[POLLUTION] = np.nan

    # RDGNN was trained with Beijing local calendar features.
    local = times.tz_convert("Asia/Shanghai")
    calendar = np.column_stack([(local.month - 1) / 11, (local.day - 1) / 30, local.hour / 23])
    aligned[["month", "day", "hour"]] = np.repeat(calendar, len(station_ids), axis=0)
    spread = np.ptp(coordinates, axis=0)
    spatial = (coordinates - coordinates.min(axis=0)) / np.where(spread == 0, 1, spread)
    aligned[GEOGRAPHY] = np.tile(spatial, (past_len, 1))
    # The real-time pipeline masks the entire input when an hour of weather data is absent.
    aligned.loc[~index.get_level_values("timestamp").isin(weather["timestamp"]), :] = np.nan

    raw = aligned[FEATURES].to_numpy(dtype=np.float32).reshape(past_len, len(station_ids), len(FEATURES))
    stats = json.loads((data_dir / "stats.json").read_text())
    means = np.array([stats[key]["mean"] for key in FEATURES], dtype=np.float32)
    stds = np.array([stats[key]["std"] for key in FEATURES], dtype=np.float32)
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds <= 0).any():
        raise ValueError("stats.json must contain finite means and positive standard deviations")
    mask = np.isfinite(raw)
    inputs = np.where(mask, (raw - means) / stds, 0)
    return (
        torch.from_numpy(inputs).unsqueeze(0),
        torch.from_numpy(mask.astype(np.float32)).unsqueeze(0),
        station_ids,
        stats,
    )
