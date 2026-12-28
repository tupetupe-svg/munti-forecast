import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

SHEET_URL = os.getenv("SHEET_URL", "")
SHEET_NAME = os.getenv("SHEET_NAME", "Munti.AirWater Sensor Log")
LAT, LON = 14.3939, 121.0412  # Muntinlupa City
TIMEZONE = "Asia/Manila"
PHT = timezone(timedelta(hours=8))
FORECAST_DAYS = 7
MIN_LOCAL_USABLE_ROWS = 10

# Calibration safety guards (prevents short/heated sensor samples from skewing forecasts)
MIN_BIAS_OVERLAP_HOURS = 24
MAX_ABS_AIR_BIAS_C = 2.0
MAX_ABS_HUM_BIAS_PCT = 10.0

LOCAL_FEATURES = [
    "V0_AirC", "V1_Humidity", "V3_WaterC", "dow_sin", "dow_cos",
    "air_lag_1", "air_lag_2", "air_lag_3",
    "hum_lag_1", "hum_lag_2", "hum_lag_3",
    "water_lag_1", "water_lag_2", "water_lag_3",
]
HYBRID_FEATURES = [
    "Air_C", "Humidity", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "air_lag_1", "air_lag_2", "air_lag_3",
    "hum_lag_1", "hum_lag_2", "hum_lag_3",
]


def sheet_url_to_csv(sheet_url: str, sheet_name: str) -> str:
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9_-]+)", sheet_url)
    if not match:
        raise ValueError("Invalid SHEET_URL")
    return (
        f"https://docs.google.com/spreadsheets/d/{match.group(1)}"
        f"/gviz/tq?tqx=out:csv&sheet={quote(sheet_name)}"
    )


def load_sensor_df() -> pd.DataFrame | None:
    if not SHEET_URL:
        return None
    try:
        df = pd.read_csv(sheet_url_to_csv(SHEET_URL, SHEET_NAME))
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="mixed", errors="coerce")
        df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").set_index("Timestamp")
        cols = ["V0_AirC", "V1_Humidity", "V3_WaterC"]
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df[cols] = df[cols].replace(0, np.nan)
        return df[cols]
    except Exception as exc:
        print(f"Warning: Hindi mabasa ang Google Sheet ({exc}).")
        return None


def try_local_daily_forecast(df_clean: pd.DataFrame):
    df_daily = df_clean.resample("1D").mean()
    is_na = df_daily.isna().any(axis=1)
    run_id = (is_na != is_na.shift()).cumsum()
    run_len = is_na.groupby(run_id).transform("size")
    df_interp = df_daily.interpolate(limit_area="inside")
    df_daily = df_interp.where(~(is_na & (run_len > 1))).dropna()
    if df_daily.empty:
        return None, {"local_usable_rows": 0, "local_latest_streak": 0}

    block_id = (df_daily.index.to_series().diff() > pd.Timedelta(days=1) * 1.5).cumsum()
    df_feat = df_daily.copy()
    df_feat["dow_sin"] = np.sin(2 * np.pi * df_feat.index.day_of_week / 7.0)
    df_feat["dow_cos"] = np.cos(2 * np.pi * df_feat.index.day_of_week / 7.0)
    grp = df_feat.groupby(block_id)
    for lag in [1, 2, 3]:
        df_feat[f"air_lag_{lag}"] = grp["V0_AirC"].shift(lag)
        df_feat[f"hum_lag_{lag}"] = grp["V1_Humidity"].shift(lag)
        df_feat[f"water_lag_{lag}"] = grp["V3_WaterC"].shift(lag)
    df_feat["target_air"] = grp["V0_AirC"].shift(-1)
    df_feat["target_water"] = grp["V3_WaterC"].shift(-1)
    df_feat["target_hum"] = grp["V1_Humidity"].shift(-1)
    df_model = df_feat.dropna()

    latest_block = df_daily[block_id == block_id.iloc[-1]].tail(4)
    meta = {
        "local_usable_rows": int(len(df_model)),
        "local_latest_streak": int(len(latest_block)),
    }
    if len(df_model) < MIN_LOCAL_USABLE_ROWS or len(latest_block) < 4:
        return None, meta

    split = max(1, min(len(df_model) - 1, int(len(df_model) * 0.8)))
    X_train, X_test = df_model[LOCAL_FEATURES].iloc[:split], df_model[LOCAL_FEATURES].iloc[split:]
    models, metrics = {}, {}
    for target_col, key in [
        ("target_air", "air_temp_c"),
        ("target_water", "water_temp_c"),
        ("target_hum", "humidity_pct"),
    ]:
        y_train, y_test = df_model[target_col].iloc[:split], df_model[target_col].iloc[split:]
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=5, random_state=42)
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        metrics[key] = {
            "mae": round(float(mean_absolute_error(y_test, preds)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
        }
        m.fit(df_model[LOCAL_FEATURES], df_model[target_col])
        models[key] = m

    window = latest_block.copy()
    rows = []
    for _ in range(FORECAST_DAYS):
        cur_date = window.index[-1]
        next_date = cur_date + pd.Timedelta(days=1)
        cur, lag1, lag2, lag3 = window.iloc[-1], window.iloc[-2], window.iloc[-3], window.iloc[-4]
        dow = cur_date.day_of_week
        X_row = pd.DataFrame([{
            "V0_AirC": float(cur["V0_AirC"]),
            "V1_Humidity": float(cur["V1_Humidity"]),
            "V3_WaterC": float(cur["V3_WaterC"]),
            "dow_sin": math.sin(2 * math.pi * dow / 7.0),
            "dow_cos": math.cos(2 * math.pi * dow / 7.0),
            "air_lag_1": float(lag1["V0_AirC"]),
            "air_lag_2": float(lag2["V0_AirC"]),
            "air_lag_3": float(lag3["V0_AirC"]),
            "hum_lag_1": float(lag1["V1_Humidity"]),
            "hum_lag_2": float(lag2["V1_Humidity"]),
            "hum_lag_3": float(lag3["V1_Humidity"]),
            "water_lag_1": float(lag1["V3_WaterC"]),
            "water_lag_2": float(lag2["V3_WaterC"]),
            "water_lag_3": float(lag3["V3_WaterC"]),
        }])[LOCAL_FEATURES]

        p_air = float(models["air_temp_c"].predict(X_row)[0])
        p_water = float(models["water_temp_c"].predict(X_row)[0])
        p_hum = float(np.clip(models["humidity_pct"].predict(X_row)[0], 0, 100))
        rows.append({
            "date": next_date.strftime("%Y-%m-%d"),
            "air_c": round(p_air, 2),
            "water_c": round(p_water, 2),
            "humidity_pct": round(p_hum, 2),
            "raw_om_air_c": None,
        })
        window = pd.concat([
            window,
            pd.DataFrame([[p_air, p_hum, p_water]], columns=["V0_AirC", "V1_Humidity", "V3_WaterC"], index=[next_date]),
        ]).tail(4)

    meta["metrics"] = metrics
    return rows, meta


def fetch_open_meteo_hourly(url: str, params: dict) -> pd.DataFrame:
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()["hourly"]
    return pd.DataFrame({
        "Timestamp": pd.to_datetime(data["time"]),
        "Air_C": pd.to_numeric(data["temperature_2m"], errors="coerce"),
        "Humidity": pd.to_numeric(data["relative_humidity_2m"], errors="coerce"),
    }).set_index("Timestamp")


def run_hybrid_forecast(today_pht, df_sensor: pd.DataFrame | None):
    archive_end = today_pht - timedelta(days=5)  # ERA5 ~5-day delay
    archive_start = archive_end - timedelta(days=364)

    df_arch = fetch_open_meteo_hourly(
        "https://archive-api.open-meteo.com/v1/archive",
        {
            "latitude": LAT,
            "longitude": LON,
            "start_date": archive_start.isoformat(),
            "end_date": archive_end.isoformat(),
            "hourly": "temperature_2m,relative_humidity_2m",
            "timezone": TIMEZONE,
        },
    )
    df_recent = fetch_open_meteo_hourly(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": LAT,
            "longitude": LON,
            "hourly": "temperature_2m,relative_humidity_2m",
            "past_days": 92,
            "forecast_days": 1,
            "timezone": TIMEZONE,
        },
    )

    df_om_hourly = pd.concat([df_arch, df_recent])
    df_om_hourly = df_om_hourly[~df_om_hourly.index.duplicated(keep="last")].sort_index()

    # Treat yesterday as the last complete day so a 12:05 AM run forecasts starting TODAY
    last_complete_day = today_pht - timedelta(days=1)
    df_om_hourly = df_om_hourly.loc[:f"{last_complete_day.isoformat()} 23:59:59"]
    df_om_daily = df_om_hourly.resample("1D").mean().interpolate().dropna()

    df_feat = df_om_daily.copy()
    df_feat["dow_sin"] = np.sin(2 * np.pi * df_feat.index.day_of_week / 7.0)
    df_feat["dow_cos"] = np.cos(2 * np.pi * df_feat.index.day_of_week / 7.0)
    df_feat["doy_sin"] = np.sin(2 * np.pi * df_feat.index.day_of_year / 365.25)
    df_feat["doy_cos"] = np.cos(2 * np.pi * df_feat.index.day_of_year / 365.25)
    for lag in [1, 2, 3]:
        df_feat[f"air_lag_{lag}"] = df_feat["Air_C"].shift(lag)
        df_feat[f"hum_lag_{lag}"] = df_feat["Humidity"].shift(lag)
    df_feat["target_air"] = df_feat["Air_C"].shift(-1)
    df_feat["target_hum"] = df_feat["Humidity"].shift(-1)
    df_model = df_feat.dropna()

    split = int(len(df_model) * 0.8)
    X_train, X_test = df_model[HYBRID_FEATURES].iloc[:split], df_model[HYBRID_FEATURES].iloc[split:]
    models, metrics = {}, {}
    for target_col, key in [("target_air", "air_temp_c"), ("target_hum", "humidity_pct")]:
        y_train, y_test = df_model[target_col].iloc[:split], df_model[target_col].iloc[split:]
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=42)
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        metrics[key] = {
            "mae": round(float(mean_absolute_error(y_test, preds)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
        }
        m.fit(df_model[HYBRID_FEATURES], df_model[target_col])
        models[key] = m

    measured_air_bias, measured_hum_bias, overlap_hours = 0.0, 0.0, 0
    applied_air_bias, applied_hum_bias = 0.0, 0.0
    bias_status = "skipped_insufficient_overlap"
    water_reg, water_formula = None, None
    prev_air_cal = float(df_om_daily["Air_C"].iloc[-1])

    if df_sensor is not None and not df_sensor.empty:
        df_sensor_hr = df_sensor.resample("1h").mean().dropna()
        overlap = df_sensor_hr.join(df_om_hourly, how="inner")
        overlap_hours = int(len(overlap))
        if overlap_hours > 0:
            measured_air_bias = float((overlap["V0_AirC"] - overlap["Air_C"]).mean())
            measured_hum_bias = float((overlap["V1_Humidity"] - overlap["Humidity"]).mean())
        if overlap_hours >= MIN_BIAS_OVERLAP_HOURS:
            applied_air_bias = float(np.clip(measured_air_bias, -MAX_ABS_AIR_BIAS_C, MAX_ABS_AIR_BIAS_C))
            applied_hum_bias = float(np.clip(measured_hum_bias, -MAX_ABS_HUM_BIAS_PCT, MAX_ABS_HUM_BIAS_PCT))
            bias_status = (
                "applied"
                if (applied_air_bias == measured_air_bias and applied_hum_bias == measured_hum_bias)
                else "clamped"
            )
        if len(df_sensor_hr) >= 2:
            water_reg = LinearRegression().fit(df_sensor_hr[["V0_AirC"]], df_sensor_hr["V3_WaterC"])
            water_formula = f"Water ≈ {water_reg.coef_[0]:.3f} * Air + {water_reg.intercept_:.2f}"
        if len(df_sensor_hr) > 0 and overlap_hours >= MIN_BIAS_OVERLAP_HOURS:
            prev_air_cal = float(df_sensor_hr["V0_AirC"].iloc[-1])

    window = df_om_daily.tail(4).copy()
    rows = []
    for _ in range(FORECAST_DAYS):
        cur_date = window.index[-1]
        next_date = cur_date + pd.Timedelta(days=1)
        cur, lag1, lag2, lag3 = window.iloc[-1], window.iloc[-2], window.iloc[-3], window.iloc[-4]
        dow, doy = cur_date.day_of_week, cur_date.day_of_year
        X_row = pd.DataFrame([{
            "Air_C": float(cur["Air_C"]),
            "Humidity": float(cur["Humidity"]),
            "dow_sin": math.sin(2 * math.pi * dow / 7.0),
            "dow_cos": math.cos(2 * math.pi * dow / 7.0),
            "doy_sin": math.sin(2 * math.pi * doy / 365.25),
            "doy_cos": math.cos(2 * math.pi * doy / 365.25),
            "air_lag_1": float(lag1["Air_C"]),
            "air_lag_2": float(lag2["Air_C"]),
            "air_lag_3": float(lag3["Air_C"]),
            "hum_lag_1": float(lag1["Humidity"]),
            "hum_lag_2": float(lag2["Humidity"]),
            "hum_lag_3": float(lag3["Humidity"]),
        }])[HYBRID_FEATURES]

        p_air_raw = float(models["air_temp_c"].predict(X_row)[0])
        p_hum_raw = float(np.clip(models["humidity_pct"].predict(X_row)[0], 0, 100))
        p_air_cal = p_air_raw + applied_air_bias
        p_hum_cal = float(np.clip(p_hum_raw + applied_hum_bias, 0, 100))

        water_val = None
        if water_reg is not None:
            eff_air = 0.7 * p_air_cal + 0.3 * prev_air_cal
            water_val = round(float(water_reg.predict(pd.DataFrame({"V0_AirC": [eff_air]}))[0]), 2)

        rows.append({
            "date": next_date.strftime("%Y-%m-%d"),
            "air_c": round(p_air_cal, 2),
            "water_c": water_val,
            "humidity_pct": round(p_hum_cal, 2),
            "raw_om_air_c": round(p_air_raw, 2),
        })
        window = pd.concat([
            window,
            pd.DataFrame([[p_air_raw, p_hum_raw]], columns=["Air_C", "Humidity"], index=[next_date]),
        ]).tail(4)
        prev_air_cal = p_air_cal

    calibration = {
        "overlap_hours": overlap_hours,
        "bias_status": bias_status,
        "measured_air_bias_c": round(measured_air_bias, 2),
        "measured_humidity_bias_pct": round(measured_hum_bias, 2),
        "air_bias_c": round(applied_air_bias, 2),
        "humidity_bias_pct": round(applied_hum_bias, 2),
        "water_proxy_formula": water_formula,
    }
    return rows, metrics, calibration


def main():
    now_pht = datetime.now(PHT)
    today_pht = now_pht.date()

    df_sensor = load_sensor_df()
    local_rows, local_meta = (
        try_local_daily_forecast(df_sensor)
        if df_sensor is not None
        else (None, {"local_usable_rows": 0, "local_latest_streak": 0})
    )

    if local_rows is not None:
        mode = "local_daily"
        forecast_rows = local_rows
        metrics = local_meta["metrics"]
        calibration = None
    else:
        mode = "hybrid_open_meteo"
        forecast_rows, metrics, calibration = run_hybrid_forecast(today_pht, df_sensor)

    payload = {
        "updated_at": now_pht.isoformat(timespec="seconds"),
        "timezone": TIMEZONE,
        "mode": mode,
        "local_data_status": {
            "usable_daily_rows": local_meta["local_usable_rows"],
            "latest_consecutive_days": local_meta["local_latest_streak"],
        },
        "model_metrics": metrics,
        "calibration": calibration,
        "forecast": forecast_rows,
        "attribution": "Weather data by Open-Meteo.com (CC BY 4.0)",
    }

    with open("forecast.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved forecast.json | mode={mode} | days={len(forecast_rows)}")


if __name__ == "__main__":
    main()
