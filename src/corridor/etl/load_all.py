"""把 ``data/processed`` 下的数据灌进数据库。

    python -m corridor.etl.load_all              # 需要先 docker compose up -d 并跑过 init_db.py

之所以做成"文件 -> 库"而不是"接口 -> 库"，是因为下载脚本已经把各源统一成了同一批 CSV/栅格，
ETL 只负责落库与派生（算桩号、拼线路几何、建告警），职责边界干净、可重跑。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from corridor.config import DATA_PROCESSED, LineDesign                        # noqa: E402
from corridor.db import connect, executemany, wkt_linestring, wkt_point       # noqa: E402
from corridor.lrs import Chainage                                             # noqa: E402

LINE_ID = "L-DEMO-220"


def load_line(towers: pd.DataFrame, design: LineDesign) -> Chainage:
    """写入线路与杆塔，顺带把桩号算好落库。"""
    ch = Chainage(towers["lon"].to_numpy(), towers["lat"].to_numpy(), towers["tower_id"].tolist())
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM corridor.line WHERE line_id = %s", (LINE_ID,))
        cur.execute(
            "INSERT INTO corridor.line (line_id, name, voltage_kv, conductor, land_class,"
            " length_m, geom) VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (LINE_ID, design.name, design.voltage_kv, design.conductor, design.land_class,
             float(ch.length), wkt_linestring(ch.lon, ch.lat)))
        conn.commit()

    rows = [(r.tower_id, LINE_ID, int(r.seq), float(ch.station[i]), float(r.ground_z),
             float(r.attach_height_m), bool(r.is_strain), wkt_point(r.lon, r.lat))
            for i, r in enumerate(towers.itertuples())]
    executemany("INSERT INTO corridor.tower (tower_id, line_id, seq, station_m, ground_z,"
                " attach_height_m, is_strain, geom) VALUES %s", rows)
    print(f"  线路 1 条、杆塔 {len(rows)} 基")
    return ch


def load_hazards(hazards: pd.DataFrame) -> None:
    rows = [(r.hazard_id, r.kind, float(r.height_m), float(r.ground_z), wkt_point(r.lon, r.lat))
            for r in hazards.itertuples()]
    with connect() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE corridor.hazard")
        conn.commit()
    executemany("INSERT INTO corridor.hazard (hazard_id, kind, height_m, ground_z, geom)"
                " VALUES %s", rows)
    print(f"  隐患点 {len(rows)} 个")


def load_weather(wx: pd.DataFrame, lon: float, lat: float, station_id: str = "WX-01") -> None:
    """逐日气象按当地正午写入 hypertable；若源数据是逐小时则直接按小时写。"""
    ts = pd.to_datetime(wx["date"]) + pd.Timedelta(hours=12)
    rows = [(t.isoformat(), station_id, float(r.temp_c), float(r.rh_pct), float(r.wind_ms),
             float(r.wind_dir_deg), float(r.precip_mm), wkt_point(lon, lat))
            for t, r in zip(ts, wx.itertuples())]
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM corridor.wx_obs WHERE station_id = %s", (station_id,))
        conn.commit()
    executemany("INSERT INTO corridor.wx_obs (obs_time, station_id, temp_c, rh_pct, wind_ms,"
                " wind_dir_deg, precip_mm, geom) VALUES %s", rows)
    print(f"  气象观测 {len(rows)} 条")


def load_fires(fires: pd.DataFrame) -> None:
    ts = pd.to_datetime(fires["acq_date"]) + pd.Timedelta(hours=13)
    rows = [(t.isoformat(), str(getattr(r, "satellite", "N")),
             str(getattr(r, "instrument", "VIIRS")), float(r.brightness), float(r.frp),
             str(r.confidence), str(getattr(r, "daynight", "D"))[:1],
             wkt_point(r.longitude, r.latitude))
            for t, r in zip(ts, fires.itertuples())]
    with connect() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE corridor.fire_point")
        conn.commit()
    executemany("INSERT INTO corridor.fire_point (acq_time, satellite, instrument, brightness,"
                " frp, confidence, daynight, geom) VALUES %s", rows)
    print(f"  历史火点 {len(rows)} 个")


def refresh_aggregates() -> None:
    """手工刷一次连续聚合，否则刚灌完的历史数据不会立刻出现在 wx_daily 里。"""
    with connect(autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("CALL refresh_continuous_aggregate('corridor.wx_daily', NULL, NULL)")
    print("  已刷新连续聚合 wx_daily")


def main() -> None:
    ap = argparse.ArgumentParser(description="把处理好的数据灌进数据库")
    ap.add_argument("--dir", default=str(DATA_PROCESSED))
    args = ap.parse_args()
    d = Path(args.dir)

    towers = pd.read_csv(d / "line_towers.csv")
    print("灌库中 ...")
    ch = load_line(towers, LineDesign())
    load_hazards(pd.read_csv(d / "hazards.csv"))
    load_weather(pd.read_csv(d / "weather_daily.csv", parse_dates=["date"]),
                 float(np.mean(ch.lon)), float(np.mean(ch.lat)))
    load_fires(pd.read_csv(d / "fire_points.csv"))
    refresh_aggregates()
    print("完成。试试：")
    print("  SELECT * FROM corridor.point_to_station('L-DEMO-220',"
          " ST_SetSRID(ST_MakePoint(102.56, 25.01), 4326));")
    print("  SELECT * FROM corridor.hazards_in_corridor('L-DEMO-220');")


if __name__ == "__main__":
    main()
