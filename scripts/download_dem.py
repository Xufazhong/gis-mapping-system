"""下载数字高程模型（DEM）并转成项目统一网格。

    set OPENTOPOGRAPHY_API_KEY=你的key          （Windows CMD；PowerShell 用 $env:...）
    python scripts/download_dem.py

数据源：OpenTopography 的 Global DEM API，默认取 Copernicus GLO-30（30 m，全球免费）。
API Key 在 https://portal.opentopography.org/ 注册后免费获取，个人使用额度足够。

备选（无需 Key，但要手工挑瓦片）：
* NASA SRTMGL1  https://e4ftl01.cr.usgs.gov/MEASURES/SRTMGL1.003/   需 EarthData 账号
* ALOS AW3D30   https://www.eorc.jaxa.jp/ALOS/en/aw3d30/            需注册

产出 ``data/processed/dem.npz``，与合成数据同名同格式，下游脚本无需改动。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corridor.config import AOI, DATA_PROCESSED, DATA_RAW, OPENTOPO_API_KEY   # noqa: E402
from corridor.raster import Raster                                            # noqa: E402

API = "https://portal.opentopography.org/API/globaldem"
CELL_DEG = 0.001                                         # 目标网格约 100 m，与演示数据一致


def download(bbox, demtype: str, api_key: str) -> Path:
    west, south, east, north = bbox
    params = {"demtype": demtype, "south": south, "north": north, "west": west, "east": east,
              "outputFormat": "GTiff", "API_Key": api_key}
    print(f"请求 {demtype} ... bbox={bbox}")
    r = requests.get(API, params=params, timeout=600, stream=True)
    if r.status_code != 200:
        raise SystemExit(f"下载失败 HTTP {r.status_code}: {r.text[:300]}")
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    out = DATA_RAW / f"dem_{demtype}.tif"
    with open(out, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    print(f"  已存 {out}（{out.stat().st_size / 1e6:.1f} MB）")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="下载 DEM 并转成项目网格")
    ap.add_argument("--bbox", nargs=4, type=float, default=list(AOI),
                    metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    ap.add_argument("--demtype", default="COP30",
                    choices=["COP30", "COP90", "SRTMGL1", "SRTMGL3", "AW3D30"])
    ap.add_argument("--cell", type=float, default=CELL_DEG, help="目标像元大小（度）")
    ap.add_argument("--tif", help="跳过下载，直接转换本地已有的 GeoTIFF")
    args = ap.parse_args()

    if args.tif:
        tif = Path(args.tif)
    else:
        if not OPENTOPO_API_KEY:
            raise SystemExit("缺少 OPENTOPOGRAPHY_API_KEY，请先设置环境变量或用 --tif 指定本地文件")
        tif = download(tuple(args.bbox), args.demtype, OPENTOPO_API_KEY)

    try:
        src = Raster.read(tif)
    except ImportError:
        raise SystemExit("读取 GeoTIFF 需要 rasterio：pip install rasterio（Windows 建议用 conda）")

    print(f"  原始 {src.shape[0]}x{src.shape[1]} 像元，像元 {src.dlon:.6f}°")
    dst = src.clip(*args.bbox).resample_to(args.cell, args.cell)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    path = dst.write(DATA_PROCESSED / "dem.npz")
    print(f"  已写出 {path}：{dst.shape[0]}x{dst.shape[1]} 像元，"
          f"高程 {dst.data.min():.0f}~{dst.data.max():.0f} m")


if __name__ == "__main__":
    main()
