"""下载历史逐日气象。

    python scripts/download_weather.py --start 2019-01-01 --end 2024-12-31

数据源：Open-Meteo 的 ERA5 再分析归档接口，完全免费、不需要 Key、支持任意起止日期。
    https://archive-api.open-meteo.com/v1/archive

取的是走廊中心点的格点值。走廊只有十几公里长时单点足够；
线路很长（几百公里跨气候区）时应改成沿线多点取值，脚本里的 ``--points`` 就是干这个的，
下游按最近站点匹配即可。

产出 ``data/processed/weather_daily.csv``，字段与合成数据一致，并补上连续无雨日数。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corridor.config import AOI, DATA_PROCESSED                               # noqa: E402

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
DAILY_VARS = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
              "relative_humidity_2m_mean", "relative_humidity_2m_min",
              "wind_speed_10m_max", "wind_direction_10m_dominant", "precipitation_sum"]


def fetch_daily(lon: float, lat: float, start: str, end: str, url: str = ARCHIVE) -> pd.DataFrame:
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "daily": ",".join(DAILY_VARS), "timezone": "Asia/Shanghai",
              "wind_speed_unit": "ms"}
    print(f"请求 Open-Meteo ... ({lon:.4f}, {lat:.4f}) {start} ~ {end}")
    proxies = {
        "http": "http://127.0.0.1:7890",
        "https": "http://127.0.0.1:7890",
    }
    r = requests.get(url, params=params, timeout=120, proxies=proxies)
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.DataFrame({
        "date": pd.to_datetime(d["time"]),
        "temp_c": d["temperature_2m_mean"],
        "temp_max_c": d["temperature_2m_max"],
        "rh_pct": d["relative_humidity_2m_mean"],
        "rh_min_pct": d["relative_humidity_2m_min"],
        "wind_ms": d["wind_speed_10m_max"],
        "wind_dir_deg": d["wind_direction_10m_dominant"],
        "precip_mm": d["precipitation_sum"],
    })


def add_dry_days(df: pd.DataFrame, threshold_mm: float = 1.0) -> pd.DataFrame:
    """连续无有效降水日数：山火预报里单因子解释力最强的变量之一。"""
    df = df.sort_values("date").reset_index(drop=True)
    dry, run = np.zeros(len(df), dtype=int), 0
    for i, p in enumerate(df["precip_mm"].fillna(0.0)):
        run = 0 if p >= threshold_mm else run + 1
        dry[i] = run
    df["dry_days"] = dry
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="下载历史逐日气象")
    ap.add_argument("--bbox", nargs=4, type=float, default=list(AOI),
                    metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--points", type=int, default=1, help="沿 bbox 对角线取几个格点")
    args = ap.parse_args()

    west, south, east, north = args.bbox
    frames = []
    for k in range(args.points):
        t = 0.5 if args.points == 1 else k / (args.points - 1)
        lon, lat = west + t * (east - west), south + t * (north - south)
        df = fetch_daily(lon, lat, args.start, args.end)
        df["station_id"] = f"WX-{k + 1:02d}"
        df["lon"], df["lat"] = round(lon, 4), round(lat, 4)
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out = pd.concat([add_dry_days(g) for _, g in out.groupby("station_id")], ignore_index=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    path = DATA_PROCESSED / "weather_daily.csv"
    out.round(2).to_csv(path, index=False)
    print(f"已写出 {path}：{len(out)} 条，"
          f"{out['date'].min().date()} ~ {out['date'].max().date()}，"
          f"最长连旱 {out['dry_days'].max()} 天")


if __name__ == "__main__":
    main()
