"""下载 NASA FIRMS 卫星火点。

    set FIRMS_MAP_KEY=你的key
    python scripts/download_firms.py --start 2019-01-01 --end 2024-12-31

数据源：NASA FIRMS Area API，免费 MAP_KEY 在
    https://firms.modaps.eosdis.nasa.gov/api/map_key/
申请，几分钟发到邮箱。接口一次最多取 10 天，本脚本自动分片并做限速重试。

传感器建议：
* ``VIIRS_SNPP_SP``  375 m，2012 年至今的标准品，做历史训练集用它；
* ``VIIRS_NOAA20_NRT`` / ``VIIRS_SNPP_NRT``  近实时，做上线后的日常预警用；
* ``MODIS_SP``       1 km，2000 年至今，需要更长历史序列时补充。

火点是"探测到的热异常"而不是"林火"，秸秆焚烧、砖窑、火炬都会进来。
脚本保留 ``confidence`` 与 ``type`` 字段，训练前可按需过滤——这一步不做，模型会学一堆工业热源。
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corridor.config import AOI, DATA_PROCESSED, DATA_RAW, FIRMS_MAP_KEY      # noqa: E402

BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
MAX_DAYS = 5                                            # 接口单次上限


def fetch_chunk(map_key: str, source: str, bbox, start: pd.Timestamp, days: int) -> pd.DataFrame:
    west, south, east, north = bbox
    area = f"{west},{south},{east},{north}"
    url = f"{BASE}/{map_key}/{source}/{area}/{days}/{start.date()}"
    for attempt in range(4):
        proxies = {
            "http": "http://127.0.0.1:7890",
            "https": "http://127.0.0.1:7890",
        }
        r = requests.get(url, timeout=180, proxies=proxies)
        if r.status_code == 200 and not r.text.lstrip().startswith("Invalid"):
            text = r.text.strip()
            if not text or text.count("\n") < 1:
                return pd.DataFrame()
            return pd.read_csv(io.StringIO(text))
        wait = 5 * (attempt + 1)
        print(f"    {start.date()} 请求未成功（{r.status_code}: {r.text.strip()}），{wait}s 后重试")
        time.sleep(wait)
    print(f"    {start.date()} 放弃，跳过该分片")
    return pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description="下载 FIRMS 火点")
    ap.add_argument("--bbox", nargs=4, type=float, default=list(AOI),
                    metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    ap.add_argument("--source", default="VIIRS_SNPP_SP")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--min-confidence", default="n", choices=["l", "n", "h"],
                    help="VIIRS 置信度下限：l 低 / n 名义 / h 高")
    args = ap.parse_args()

    if not FIRMS_MAP_KEY:
        raise SystemExit("缺少 FIRMS_MAP_KEY，请先申请并设置环境变量")

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    frames, cur = [], start
    while cur <= end:
        days = min(MAX_DAYS, (end - cur).days + 1)
        print(f"  {cur.date()} 起 {days} 天 ...")
        df = fetch_chunk(FIRMS_MAP_KEY, args.source, tuple(args.bbox), cur, days)
        if len(df):
            frames.append(df)
        cur += pd.Timedelta(days=days)
        time.sleep(1.0)                                  # 温和限速，别把免费额度打爆

    if not frames:
        raise SystemExit("没有取到任何火点，检查 bbox、时间段与 MAP_KEY 额度")
    raw = pd.concat(frames, ignore_index=True).drop_duplicates()
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    raw.to_csv(DATA_RAW / f"firms_{args.source}.csv", index=False)

    order = {"l": 0, "n": 1, "h": 2}
    df = raw.copy()
    if df["confidence"].dtype == object:                 # VIIRS 是 l/n/h
        df = df[df["confidence"].map(order).fillna(1) >= order[args.min_confidence]]
    else:                                                # MODIS 是 0~100
        df = df[df["confidence"] >= {"l": 0, "n": 30, "h": 80}[args.min_confidence]]

    keep = ["latitude", "longitude", "acq_date", "acq_time", "satellite", "instrument",
            "confidence", "frp", "daynight"]
    bright = next((c for c in ("bright_ti4", "brightness", "bright_t31") if c in df.columns), None)
    out = df[[c for c in keep if c in df.columns]].copy()
    out["brightness"] = df[bright] if bright else pd.NA

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    path = DATA_PROCESSED / "fire_points.csv"
    out.to_csv(path, index=False)
    print(f"已写出 {path}：原始 {len(raw)} 条，过滤后 {len(out)} 条，"
          f"{out['acq_date'].min()} ~ {out['acq_date'].max()}")
    print("提醒：火点含工业热源与农业焚烧，若只关心林火，请结合土地覆盖再过滤一次。")


if __name__ == "__main__":
    main()
