"""生成一套结构与真实数据完全一致的合成数据，用于离线跑通全流程。

真实数据请用 ``scripts/download_*.py`` 下载；本脚本的意义是：
没有网络、没有 NASA MAP_KEY、没有 GDAL 的机器上也能 ``python run_demo.py`` 看到结果，
并且给山火模型一个**已知的真实生成过程**，方便验证模型确实学到了信号而不是噪声。

输出目录 ``data/processed``：
    dem.npz              高程 (m)
    landcover.npz        土地覆盖分类码
    line_towers.csv      杆塔序列（含耐张塔标记）
    hazards.csv          走廊隐患点
    weather_daily.csv    逐日气象
    fire_points.csv      历史火点（FIRMS 字段风格）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corridor.raster import Raster                       # noqa: E402

# 演示区域：滇中山区，山火与输电走廊矛盾突出的典型地形
AOI = (102.40, 24.85, 103.05, 25.35)                     # west, south, east, north
CELL_DEG = 0.001                                         # 约 100 m
LC_NAMES = {1: "常绿阔叶林", 2: "针叶林", 3: "灌木", 4: "草地", 5: "耕地", 6: "建设用地", 7: "水体"}


def _fractal_field(shape, rng, beta: float = 2.4) -> np.ndarray:
    """用 1/f^beta 功率谱合成分形随机场，得到形态自然的山地地形。"""
    nrow, ncol = shape
    fy = np.fft.fftfreq(nrow)[:, None]
    fx = np.fft.fftfreq(ncol)[None, :]
    f = np.hypot(fy, fx)
    f[0, 0] = 1e-6
    spec = np.fft.fft2(rng.normal(size=shape)) * f ** (-beta / 2.0)
    spec[0, 0] = 0.0
    z = np.real(np.fft.ifft2(spec))
    return (z - z.min()) / (z.max() - z.min() + 1e-12)


def make_dem(rng) -> Raster:
    """高程 1450~2950 m 的中山地形，坡度中位约 12 度、极值约 40 度。"""
    ncol = int(round((AOI[2] - AOI[0]) / CELL_DEG)) + 1
    nrow = int(round((AOI[3] - AOI[1]) / CELL_DEG)) + 1
    z = 1450.0 + 1500.0 * _fractal_field((nrow, ncol), rng, beta=2.6)
    yy = np.linspace(0, 1, nrow)[:, None]
    z += 120.0 * np.sin(2 * np.pi * yy)                  # 叠加一条近东西走向的山脊
    z = gaussian_filter(z, sigma=1.2)                    # 抑制高频噪声，得到真实的山脊-沟谷形态
    return Raster(z, AOI[0], AOI[3], CELL_DEG, CELL_DEG)


def make_landcover(dem: Raster, rng) -> Raster:
    """按高程与随机场分配植被类型，低洼处为耕地与水体，高处为林地。"""
    z = dem.data
    noise = _fractal_field(z.shape, rng, beta=2.0)
    zn = (z - z.min()) / (z.max() - z.min())
    lc = np.full(z.shape, 4, dtype=np.int16)             # 默认草地
    lc[(zn > 0.30) & (noise > 0.45)] = 1                 # 常绿阔叶林
    lc[(zn > 0.55) & (noise > 0.60)] = 2                 # 针叶林
    lc[(zn > 0.20) & (noise <= 0.45) & (noise > 0.30)] = 3
    lc[zn < 0.20] = 5                                    # 耕地
    lc[(zn < 0.08) & (noise < 0.25)] = 7                 # 水体
    lc[(zn < 0.25) & (noise > 0.85)] = 6                 # 建设用地
    return Raster(lc.astype(float), dem.lon0, dem.lat0, dem.dlon, dem.dlat)


def site_towers(path_lon, path_lat, dem: Raster, rng,
                min_span: float = 280.0, max_span: float = 520.0,
                sag_ref: float = 12.0, span_ref: float = 400.0,
                h_min: float = 24.0, h_max: float = 54.0) -> pd.DataFrame:
    """在给定路径上做简化的塔位排定（排杆定位）。

    真实设计里这一步由平断面图上的"模板法"完成：把导线弧垂模板沿地面移动，
    保证任意点对地距离不小于规程限值，同时让塔高尽量低、档距尽量大。
    这里用等价的解析条件做贪心搜索——对候选档，令挂点连线扣除弧垂后仍高出地面 C，
    可解出候选塔所需的最小挂点高程；在 [min_span, max_span] 窗口内选塔高代价最小的候选。
    """
    from corridor.geoutils import LocalENU, polyline_length

    enu = LocalENU.from_points(path_lon, path_lat)
    px, py = enu.forward(path_lon, path_lat)
    s_path = polyline_length(px, py)
    z_path = dem.sample(path_lon, path_lat)

    idx = [0]
    attach_z = [float(z_path[0]) + 30.0]                 # 首基耐张塔取 30 m 挂点
    clearance_req = 6.5 + rng.uniform(1.5, 4.0)          # 220 kV 对地限值加设计裕度
    while True:
        i = idx[-1]
        lo = np.searchsorted(s_path, s_path[i] + min_span)
        hi = np.searchsorted(s_path, s_path[i] + max_span)
        if lo >= len(s_path):
            break
        hi = min(hi, len(s_path) - 1)
        best = None
        for j in range(lo, hi + 1):
            span = float(s_path[j] - s_path[i])
            f = sag_ref * (span / span_ref) ** 2         # 弧垂随档距平方增长
            t = (s_path[i:j + 1] - s_path[i]) / span
            need = (clearance_req + z_path[i:j + 1] + 4 * f * t * (1 - t)
                    - attach_z[-1] * (1 - t))
            with np.errstate(divide="ignore", invalid="ignore"):
                e1 = np.max(np.where(t > 1e-6, need / np.maximum(t, 1e-6), -np.inf))
            h1 = float(e1 - z_path[j])
            if not (h_min <= h1 <= h_max):
                continue
            cost = h1 - 0.02 * span                      # 塔越矮越好，档距越大越省塔
            if best is None or cost < best[0]:
                best = (cost, j, h1, e1)
        if best is None:                                 # 窗口内无可行解则缩短档距重新搜索
            lo2 = np.searchsorted(s_path, s_path[i] + 120.0)
            for j in range(lo2, lo):
                span = float(s_path[j] - s_path[i])
                f = sag_ref * (span / span_ref) ** 2
                t = (s_path[i:j + 1] - s_path[i]) / span
                need = (clearance_req + z_path[i:j + 1] + 4 * f * t * (1 - t)
                        - attach_z[-1] * (1 - t))
                e1 = np.max(np.where(t > 1e-6, need / np.maximum(t, 1e-6), -np.inf))
                if h_min <= float(e1 - z_path[j]) <= h_max:
                    best = (0.0, j, float(e1 - z_path[j]), float(e1))
                    break
        if best is None:                                 # 仍无解：抬到最高塔，标记为设计紧张点
            j = min(lo, len(s_path) - 1)
            e1 = float(z_path[j] + h_max)
            best = (0.0, j, h_max, e1)
        idx.append(best[1])
        attach_z.append(float(best[3]))
        if s_path[best[1]] > s_path[-1] - min_span:
            break

    n = len(idx)
    ground = z_path[idx]
    height = np.clip(np.array(attach_z) - ground, h_min, h_max)
    height = np.ceil(height / 3.0) * 3.0                 # 塔高按 3 m 级差取整
    return pd.DataFrame({
        "tower_id": [f"N{k + 1:03d}" for k in range(n)],
        "seq": np.arange(n),
        "lon": np.round(path_lon[idx], 6), "lat": np.round(path_lat[idx], 6),
        "ground_z": np.round(ground, 1),
        "attach_height_m": height,
        "is_strain": [(k % 6 == 0) or k in (0, n - 1) for k in range(n)],
    })


def make_line(dem: Raster, rng, n_node: int = 900) -> pd.DataFrame:
    """生成一条自西南向东北、全长约 15 km 的 220 kV 线路，并完成塔位排定。"""
    t = np.linspace(0, 1, n_node)
    lon = 102.52 + t * 0.115 + 0.006 * np.sin(3.1 * np.pi * t)
    lat = 24.98 + t * 0.075 + 0.005 * np.cos(2.3 * np.pi * t)
    return site_towers(lon, lat, dem, rng)


def make_hazards(towers: pd.DataFrame, dem: Raster, rng, n: int = 60) -> pd.DataFrame:
    """在走廊两侧 0~60 m 随机布设树木/房屋/施工机械。"""
    idx = rng.integers(0, len(towers) - 1, n)
    t = rng.random(n)
    lon = towers["lon"].to_numpy()[idx] * (1 - t) + towers["lon"].to_numpy()[idx + 1] * t
    lat = towers["lat"].to_numpy()[idx] * (1 - t) + towers["lat"].to_numpy()[idx + 1] * t
    lon += rng.normal(0, 2.5e-4, n)                      # 约 ±25 m 横向散布
    lat += rng.normal(0, 2.5e-4, n)
    kind = rng.choice(["tree", "building", "machine"], size=n, p=[0.65, 0.25, 0.10])
    height = np.where(kind == "tree", rng.uniform(6, 22, n),
                      np.where(kind == "building", rng.uniform(3, 12, n), rng.uniform(8, 18, n)))
    return pd.DataFrame({
        "hazard_id": [f"H{i + 1:03d}" for i in range(n)],
        "kind": kind, "lon": lon.round(6), "lat": lat.round(6),
        "ground_z": dem.sample(lon, lat).round(1), "height_m": height.round(1),
    })


def make_weather(rng, start: str = "2021-01-01", end: str = "2024-12-31") -> pd.DataFrame:
    """逐日气象：干湿季分明的滇中气候，含温度、湿度、风速风向、降水。"""
    days = pd.date_range(start, end, freq="D")
    doy = days.dayofyear.to_numpy()
    season = np.cos(2 * np.pi * (doy - 15) / 365.25)      # 干季冬春为 +1, 雨季夏秋为 -1
    temp = 15.5 - 5.0 * season + rng.normal(0, 2.2, len(days))
    rh = 65.0 + 20.0 * (-season) + rng.normal(0, 8.0, len(days))
    rh = np.clip(rh, 12, 99)
    wind = np.clip(2.2 + 1.9 * season + rng.gamma(2.0, 0.9, len(days)), 0.3, 22.0)
    wdir = (200 + 60 * season + rng.normal(0, 40, len(days))) % 360
    wet_p = np.clip(0.10 + 0.42 * (-season), 0.02, 0.72)  # 雨季降水概率高
    precip = np.where(rng.random(len(days)) < wet_p, rng.gamma(1.4, 7.0, len(days)), 0.0)
    df = pd.DataFrame({"date": days, "temp_c": temp.round(2), "rh_pct": rh.round(1),
                       "wind_ms": wind.round(2), "wind_dir_deg": wdir.round(1),
                       "precip_mm": precip.round(2)})
    # 连续无有效降水日数，山火预报中最强的单一因子之一
    dry = np.zeros(len(df), dtype=int)
    run = 0
    for i, p in enumerate(df["precip_mm"]):
        run = 0 if p >= 1.0 else run + 1
        dry[i] = run
    df["dry_days"] = dry
    return df


def make_fire_points(dem: Raster, lc: Raster, wx: pd.DataFrame, rng) -> pd.DataFrame:
    """按"已知的真实强度函数"抽样火点，供模型学习与验证。

    空间强度 = 可燃物 x 坡度 x 坡向(阳坡) x 高程带 x 人为聚集随机场；
    时间强度 = 高温 x 低湿 x 连旱 x 当日降水抑制。
    除随机场外的因子都能由模型的特征还原，因此可用来检验模型是否真的学到了东西。
    """
    slope, aspect = dem.slope_aspect()
    # 可燃物权重：针叶林含油脂最易燃，耕地与建设用地几乎不发生林火
    fuel_w = np.select([lc.data == 1, lc.data == 2, lc.data == 3, lc.data == 4,
                        lc.data == 5, lc.data == 6, lc.data == 7],
                       [1.00, 3.00, 1.60, 0.70, 0.25, 0.02, 0.0], default=0.2)
    slope_w = 0.5 + 1.5 * np.clip(slope / 30.0, 0, 1.5)              # 坡度越陡越易蔓延
    aspect_w = 1.0 + 0.85 * np.cos(np.deg2rad(aspect - 180.0))       # 阳坡受晒干燥
    band = np.exp(-((dem.data - 2050.0) / 420.0) ** 2)               # 中山带人为活动最密集
    elev_w = 0.35 + 1.3 * band
    human = _fractal_field(dem.shape, rng, beta=2.2)                 # 未被特征解释的随机聚集
    static = fuel_w * slope_w * aspect_w * elev_w * (0.70 + 0.6 * human)
    static /= static.mean()

    lon_g, lat_g = dem.lonlat_grid()
    flat_p = static.ravel()
    flat_p = flat_p / flat_p.sum()
    recs = []
    for _, row in wx.iterrows():
        daily = (np.exp(0.09 * (row.temp_c - 12.0))
                 * np.exp(-0.055 * (row.rh_pct - 35.0))
                 * (1.0 + 0.16 * min(row.dry_days, 30))
                 * (0.25 if row.precip_mm > 1 else 1.0))
        lam = 1.10 * daily                               # 全区日均火点数
        k = rng.poisson(max(lam, 0.0))
        if k == 0:
            continue
        idx = rng.choice(flat_p.size, size=k, p=flat_p)
        for j in idx:
            r, c = divmod(int(j), dem.shape[1])
            recs.append({
                "acq_date": row.date.date().isoformat(),
                "longitude": round(float(lon_g[r, c]) + rng.normal(0, 3e-4), 5),
                "latitude": round(float(lat_g[r, c]) + rng.normal(0, 3e-4), 5),
                "brightness": round(float(rng.normal(330, 18)), 1),
                "frp": round(float(rng.gamma(2.0, 8.0)), 1),
                "confidence": rng.choice(["l", "n", "h"], p=[0.15, 0.6, 0.25]),
                "satellite": "N", "instrument": "VIIRS", "daynight": rng.choice(["D", "N"], p=[.7, .3]),
            })
    return pd.DataFrame(recs)


def main() -> None:
    ap = argparse.ArgumentParser(description="生成离线演示数据")
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--seed", type=int, default=20260910)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("[1/6] 合成 DEM ...")
    dem = make_dem(rng)
    dem.write(out / "dem.npz")
    print(f"      {dem.shape[0]}x{dem.shape[1]} 像元, 高程 {dem.data.min():.0f}~{dem.data.max():.0f} m")

    print("[2/6] 合成土地覆盖 ...")
    lc = make_landcover(dem, rng)
    lc.write(out / "landcover.npz")

    print("[3/6] 生成线路与杆塔 ...")
    towers = make_line(dem, rng)
    towers.to_csv(out / "line_towers.csv", index=False)
    print(f"      {len(towers)} 基杆塔, 耐张塔 {int(towers['is_strain'].sum())} 基, "
          f"塔高 {towers['attach_height_m'].min():.0f}~{towers['attach_height_m'].max():.0f} m")

    print("[4/6] 生成走廊隐患点 ...")
    make_hazards(towers, dem, rng).to_csv(out / "hazards.csv", index=False)

    print("[5/6] 生成逐日气象 ...")
    wx = make_weather(rng)
    wx.to_csv(out / "weather_daily.csv", index=False)

    print("[6/6] 生成历史火点 ...")
    fires = make_fire_points(dem, lc, wx, rng)
    fires.to_csv(out / "fire_points.csv", index=False)
    print(f"      {len(fires)} 个火点, 时间跨度 {wx['date'].min().date()} ~ {wx['date'].max().date()}")
    print(f"完成，输出目录: {out}")


if __name__ == "__main__":
    main()
