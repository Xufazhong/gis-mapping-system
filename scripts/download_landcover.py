"""下载土地覆盖数据并映射成本项目的可燃物类别。

    python scripts/download_landcover.py

数据源：Copernicus Global Land Cover 100 m（2019 版，Zenodo 公开托管，无需注册）。
全球按 20°x20° 分幅，文件名前缀是瓦片西北角，例如滇中落在 ``E100N40``。
单幅约 200~400 MB，下载一次即可重复使用。

备选：ESA WorldCover 10 m（更细，但 S3 桶是 requester-pays，需要 AWS 账号）。

Copernicus 的类别码映射到本项目的 1~7 类，映射表见 ``LC_MAP``。
映射是有信息损失的：把"郁闭林"和"开放林"合并成一类会掩盖可燃物载量差异，
真做生产模型应该保留原始类别码并让树模型自己去切。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corridor.config import AOI, DATA_PROCESSED, DATA_RAW                     # noqa: E402
from corridor.raster import Raster                                            # noqa: E402

ZENODO = ("https://zenodo.org/records/3939050/files/"
          "{tile}_PROBAV_LC100_global_v3.0.1_2019-nrt_"
          "Discrete-Classification-map_EPSG-4326.tif?download=1")
CELL_DEG = 0.001

# Copernicus 类别码 -> 本项目类别（1 阔叶林 2 针叶林 3 灌木 4 草地 5 耕地 6 建设用地 7 水体）
LC_MAP = {
    111: 2, 113: 2, 121: 2, 123: 2,                      # 针叶/落叶针叶，郁闭与开放
    112: 1, 114: 1, 115: 1, 116: 1,                      # 常绿/落叶阔叶及混交，郁闭
    122: 1, 124: 1, 125: 1, 126: 1,                      # 同上，开放
    20: 3,                                               # 灌木
    30: 4, 90: 4, 100: 4,                                # 草本、湿地、苔藓地衣
    40: 5,                                               # 耕地
    50: 6,                                               # 建设用地
    60: 4, 70: 6,                                        # 稀疏植被按草地、冰雪按不可燃
    80: 7, 200: 7,                                       # 内陆水体、海洋
}


def tile_name(lon: float, lat: float) -> str:
    """按经纬度算出所属的 20 度瓦片名，如 (102.5, 25) -> E100N40。"""
    lon0 = int(np.floor(lon / 20.0) * 20)
    lat0 = int(np.ceil(lat / 20.0) * 20)
    ew = f"E{lon0:03d}" if lon0 >= 0 else f"W{abs(lon0):03d}"
    ns = f"N{lat0:02d}" if lat0 >= 0 else f"S{abs(lat0):02d}"
    return f"{ew}{ns}"


def download(tile: str) -> Path:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    out = DATA_RAW / f"lc100_{tile}.tif"
    if out.exists():
        print(f"  已有 {out}，跳过下载")
        return out
    url = ZENODO.format(tile=tile)
    print(f"下载土地覆盖瓦片 {tile}（约 200~400 MB，耐心等）...")
    proxies = {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
    with requests.get(url, timeout=1800, stream=True, proxies=proxies) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
    print(f"  已存 {out}（{out.stat().st_size / 1e6:.0f} MB）")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="下载土地覆盖并映射为可燃物类别")
    ap.add_argument("--bbox", nargs=4, type=float, default=list(AOI),
                    metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    ap.add_argument("--cell", type=float, default=CELL_DEG)
    ap.add_argument("--tif", help="跳过下载，直接转换本地已有的 GeoTIFF")
    args = ap.parse_args()

    west, south, east, north = args.bbox
    tif = Path(args.tif) if args.tif else download(tile_name(west, north))

    try:
        src = Raster.read(tif)
    except ImportError:
        raise SystemExit("读取 GeoTIFF 需要 rasterio：pip install rasterio")

    sub = src.clip(west, south, east, north).resample_to(args.cell, args.cell, method="nearest")
    codes = np.rint(sub.data).astype(int)
    mapped = np.full(codes.shape, 4, dtype=float)        # 未列出的类别按草地处理
    for src_code, dst_code in LC_MAP.items():
        mapped[codes == src_code] = dst_code

    dst = Raster(mapped, sub.lon0, sub.lat0, sub.dlon, sub.dlat)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    path = dst.write(DATA_PROCESSED / "landcover.npz")
    uniq, cnt = np.unique(mapped.astype(int), return_counts=True)
    share = {int(u): round(float(c) / mapped.size, 3) for u, c in zip(uniq, cnt)}
    print(f"已写出 {path}：{dst.shape[0]}x{dst.shape[1]} 像元，类别占比 {share}")


if __name__ == "__main__":
    main()
