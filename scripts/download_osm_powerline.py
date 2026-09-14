"""从 OpenStreetMap 下载真实的输电线路与杆塔。

    python scripts/download_osm_powerline.py --voltage 220000 --list
    python scripts/download_osm_powerline.py --voltage 220000 --pick 0

数据源：Overpass API（免费、无需注册）。OSM 里 ``power=line`` 的 way 的节点就是塔位，
其中带 ``power=tower`` 标签的节点是真实杆塔，因此"线路几何 + 塔位序列"可以一次拿全。

注意：OSM 的输电线路在国内覆盖并不完整，塔高、导线型号、耐张塔标记都没有，
本脚本会按电压等级给出工程缺省值并显式标注为估计值——这一点必须在简历里说清楚，
把估计值说成实测值是这类项目最容易被问倒的地方。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corridor.config import AOI, DATA_PROCESSED, DATA_RAW                     # noqa: E402
from corridor.raster import Raster                                            # noqa: E402

# 将原代码：
# OVERPASS = "https://overpass-api.de/api/interpreter"

# 替换为镜像节点：
OVERPASS = "https://overpass.kumi.systems/api/interpreter"

# 按电压等级给的工程缺省值：呼高、导线型号、耐张段典型档数
DEFAULTS = {
    110: {"height": 24.0, "conductor": "LGJ-240/30", "strain_every": 8},
    220: {"height": 30.0, "conductor": "LGJ-300/40", "strain_every": 6},
    330: {"height": 36.0, "conductor": "LGJ-400/35", "strain_every": 5},
    500: {"height": 45.0, "conductor": "LGJ-630/45", "strain_every": 5},
}

QUERY = """
[out:json][timeout:180];
(
  way["power"="line"]["voltage"~"{voltage}"]({south},{west},{north},{east});
);
(._;>;);
out body;
"""


# 可选：将第 33 行的 OVERPASS 改为响应更快的镜像源（避免官方节点频发限流）：
# OVERPASS = "https://overpass.kumi.systems/api/interpreter"
def fetch(bbox, voltage: int) -> dict:
    """向 Overpass 请求指定电压等级的线路及其全部节点。"""
    west, south, east, north = bbox
    q = QUERY.format(voltage=voltage, south=south, west=west, north=north, east=east)
    print(f"请求 Overpass ... bbox={bbox} voltage={voltage}")

    proxies = {
        "http": "http://127.0.0.1:7890",
        "https": "http://127.0.0.1:7890",
    }

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
    }

    r = requests.post(OVERPASS, data={"data": q}, headers=headers, timeout=300, proxies=proxies)
    r.raise_for_status()
    data = r.json()
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    out = DATA_RAW / f"osm_power_{voltage}.json"
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"  原始响应已存 {out}（{len(data.get('elements', []))} 个要素）")
    return data


def parse_lines(data: dict) -> list[dict]:
    """把 Overpass 响应整理成"每条线路一个 dict"。"""
    nodes = {e["id"]: e for e in data["elements"] if e["type"] == "node"}
    lines = []
    for e in data["elements"]:
        if e["type"] != "way" or "nodes" not in e:
            continue
        pts = [nodes[n] for n in e["nodes"] if n in nodes]
        if len(pts) < 3:
            continue
        lines.append({
            "osm_id": e["id"],
            "name": e.get("tags", {}).get("name", f"way/{e['id']}"),
            "voltage": e.get("tags", {}).get("voltage", ""),
            "cables": e.get("tags", {}).get("cables", ""),
            "n_node": len(pts),
            "lon": np.array([p["lon"] for p in pts]),
            "lat": np.array([p["lat"] for p in pts]),
            # OSM 里带 power=tower 的节点是真实塔位，power=pole 是电杆
            "is_tower": np.array([p.get("tags", {}).get("power") in ("tower", "portal")
                                  for p in pts]),
        })
    return lines


def to_towers(line: dict, voltage_kv: int, dem: Raster | None) -> pd.DataFrame:
    """把一条线路转成本项目的杆塔表。"""
    d = DEFAULTS.get(voltage_kv, DEFAULTS[220])
    n = line["lon"].size
    ground = (dem.sample(line["lon"], line["lat"]) if dem is not None else np.full(n, np.nan))
    df = pd.DataFrame({
        "tower_id": [f"N{i + 1:03d}" for i in range(n)],
        "seq": np.arange(n),
        "lon": np.round(line["lon"], 6),
        "lat": np.round(line["lat"], 6),
        "ground_z": np.round(ground, 1),
        # 塔高与耐张塔位置 OSM 没有，按电压等级给工程缺省值，标为估计
        "attach_height_m": d["height"],
        "is_strain": [(i % d["strain_every"] == 0) or i in (0, n - 1) for i in range(n)],
        "height_source": "estimated",
    })
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="从 OSM 下载输电线路与杆塔")
    ap.add_argument("--bbox", nargs=4, type=float, default=list(AOI),
                    metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    ap.add_argument("--voltage", type=int, default=220000, help="OSM voltage 标签值，单位伏")
    ap.add_argument("--list", action="store_true", help="只列出候选线路，不写文件")
    ap.add_argument("--pick", type=int, help="选择第几条线路写成 line_towers.csv")
    ap.add_argument("--max-tower", type=int, default=120, help="超长线路只取前 N 基塔")
    args = ap.parse_args()

    data = fetch(tuple(args.bbox), args.voltage)
    lines = sorted(parse_lines(data), key=lambda x: -x["n_node"])
    if not lines:
        print("该范围内没有匹配的线路，换个 bbox 或电压等级再试。")
        return

    print(f"\n共 {len(lines)} 条候选线路：")
    for i, ln in enumerate(lines[:20]):
        real = int(ln["is_tower"].sum())
        print(f"  [{i:>2}] {ln['name'][:34]:<34} 节点 {ln['n_node']:>4}"
              f"（其中标注为杆塔 {real:>4}） voltage={ln['voltage']}")
    if args.list or args.pick is None:
        print("\n用 --pick N 选一条写入 data/processed/line_towers.csv")
        return

    dem_path = DATA_PROCESSED / "dem.npz"
    dem = Raster.read(dem_path) if dem_path.exists() else None
    if dem is None:
        print("提示：还没有 dem.npz，塔基高程留空；建议先跑 download_dem.py")

    ln = lines[args.pick]
    df = to_towers(ln, args.voltage // 1000, dem).head(args.max_tower)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = DATA_PROCESSED / "line_towers.csv"
    df.to_csv(out, index=False)
    print(f"\n已写出 {out}：{len(df)} 基塔，线路 {ln['name']}")
    print("塔高与耐张塔位置为按电压等级估计的缺省值，正式使用需替换为台账数据。")


if __name__ == "__main__":
    main()
