"""林火蔓延推演：最小到达时间（Minimum Travel Time）法。

蔓延速率采用王正非模型经毛贤敏订正的形式，这是国内林火研究中最常用的经验模型：

.. math::

   R = R_0 \\cdot K_s \\cdot K_w \\cdot K_\\varphi,\\quad
   K_w = e^{0.1783 V},\\quad K_\\varphi = e^{3.533 (\\tan\\varphi)^{1.2}}

其中 :math:`R_0` 为初始蔓延速率（按可燃物类型给定），:math:`K_s` 为可燃物配置系数，
:math:`V` 为地表风速，:math:`\\varphi` 为坡度。非最大蔓延方向按椭圆模型插值。

传播用 Dijkstra 而不是逐时间步的元胞自动机：把栅格看成图，边权 = 边长 / 该方向蔓延速率，
一次最短路即得到全场"火线到达时间"。相比定步长 CA，它没有时间步长离散误差，
也不会因为八邻域限制产生方形火场畸变，且复杂度只有 O(N log N)。
思路与 FARSITE / Cell2Fire 的 MTT 求解器同源，但实现只有百来行。
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from ..raster import Raster

# 各可燃物类型的初始蔓延速率 R0 (m/min) 与可燃物配置系数 Ks。
# R0 指"无风、平地、可燃物干燥"下的地表火蔓延速度，取值为文献量级的缺省值；
# 上生产前必须用当地历史火场的过火轮廓与时间反演标定，这是本模型最大的不确定来源。
FUEL_MODEL: dict[int, tuple[float, float]] = {
    1: (1.20, 1.00),                                     # 常绿阔叶林：郁闭度高、地表可燃物中等
    2: (1.80, 1.30),                                     # 针叶林：含油脂，蔓延快
    3: (2.20, 1.15),                                     # 灌木：细小可燃物多
    4: (3.00, 0.90),                                     # 草地：速燃但强度低
    5: (0.60, 0.55),                                     # 耕地：可燃物不连续
    6: (0.05, 0.10),                                     # 建设用地
    7: (0.00, 0.00),                                     # 水体，不可燃
}

def _make_neighbors(order: int = 2) -> list[tuple[int, int]]:
    """生成邻域偏移。order=1 为八邻域，order=2 追加马步邻域共 16 个方向。

    方向数不足会让高偏心率的椭圆火场退化成细长条：八邻域只有 45 度的角分辨率，
    而大风下的火场离心率可达 0.9 以上，必须用 16 邻域才能把椭圆展开。
    这也是 FARSITE 的 MTT 求解器采用 16/24 邻域格网的原因。
    """
    offs = {(dr, dc) for dr in range(-order, order + 1) for dc in range(-order, order + 1)
            if (dr, dc) != (0, 0) and np.gcd(abs(dr), abs(dc)) == 1}
    return sorted(offs)


_NEIGHBORS = _make_neighbors(2)


@dataclass
class SpreadResult:
    """蔓延推演结果。"""

    arrival_min: Raster                                  # 火线到达时间 (min)，未过火为 inf
    burned_area_ha: float
    horizon_min: float

    def contour_geojson(self, levels=(30, 60, 120, 240, 480)) -> dict:
        """把到达时间栅格转成等时线多边形（外轮廓，用行程扫描提取边界像元）。"""
        feats = []
        for lv in levels:
            mask = self.arrival_min.data <= lv
            if not mask.any():
                continue
            feats.append({"type": "Feature",
                          "properties": {"minutes": lv, "area_ha": _area_ha(mask, self.arrival_min)},
                          "geometry": {"type": "MultiPoint",
                                       "coordinates": _boundary_points(mask, self.arrival_min)}})
        return {"type": "FeatureCollection", "features": feats}


def _area_ha(mask: np.ndarray, r: Raster) -> float:
    ew, ns = r.cell_size_m()
    return round(float(mask.sum()) * ew * ns / 10000.0, 1)


def _boundary_points(mask: np.ndarray, r: Raster, max_pts: int = 900) -> list[list[float]]:
    """提取过火区边界像元的经纬度，抽稀后用于前端画等时线。"""
    p = np.pad(mask, 1)
    edge = mask & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
    rows, cols = np.nonzero(edge)
    if rows.size > max_pts:
        idx = np.linspace(0, rows.size - 1, max_pts).astype(int)
        rows, cols = rows[idx], cols[idx]
    return [[round(r.lon0 + c * r.dlon, 6), round(r.lat0 - rr * r.dlat, 6)]
            for rr, c in zip(rows, cols)]


def _direction_factor(theta_deg: np.ndarray, theta_max_deg: float, lb: float) -> np.ndarray:
    """椭圆方向模型：给定最大蔓延方向与长宽比 lb，返回各方向速率相对最大值的比例。"""
    e = np.sqrt(max(lb**2 - 1.0, 0.0)) / lb              # 椭圆离心率
    d = np.deg2rad(theta_deg - theta_max_deg)
    return (1.0 - e) / (1.0 - e * np.cos(d))


def simulate(dem: Raster, landcover: Raster, ignition_lon: float, ignition_lat: float,
             wind_ms: float, wind_dir_deg: float, horizon_min: float = 480.0,
             moisture_factor: float = 1.0, wind_reduction: float = 0.6,
             subsample: int = 1) -> SpreadResult:
    """推演火线到达时间。

    Parameters
    ----------
    wind_dir_deg
        风的**来向**（气象习惯，270 表示西风），内部换算为蔓延去向。
    moisture_factor
        可燃物湿度订正，1.0 为标准干燥状态，雨后可取 0.3~0.6。
    wind_reduction
        林内风速折减系数。气象站给的是 10 m 高度开阔风速，而林火蔓延受控于冠层下
        的地表风，郁闭林分通常只有 0.3~0.6，这一步不做的话蔓延速度会严重高估。
    subsample
        对栅格降采样倍数，用于大范围快速推演。
    """
    if subsample > 1:
        dem = Raster(dem.data[::subsample, ::subsample], dem.lon0, dem.lat0,
                     dem.dlon * subsample, dem.dlat * subsample)
        landcover = Raster(landcover.data[::subsample, ::subsample], landcover.lon0,
                           landcover.lat0, landcover.dlon * subsample, landcover.dlat * subsample)

    nrow, ncol = dem.data.shape
    ew, ns = dem.cell_size_m()
    slope, aspect = dem.slope_aspect()
    lc = np.rint(landcover.data).astype(int)

    # 强制将土地覆盖裁剪至与 DEM 相同的 (nrow, ncol)，规避 1 像素采样偏差
    if lc.shape != (nrow, ncol):
        lc = lc[:nrow, :ncol]

    r0 = np.zeros_like(dem.data, dtype=float)
    ks = np.zeros_like(dem.data, dtype=float)
    for code, (rate, k) in FUEL_MODEL.items():
        r0[lc == code] = rate
        ks[lc == code] = k
    r0 *= moisture_factor

    wind_sfc = max(wind_ms, 0.0) * wind_reduction         # 折算到林内地表风速
    kw = float(np.exp(0.1783 * wind_sfc))                 # 风速订正系数
    spread_dir = (wind_dir_deg + 180.0) % 360.0           # 气象来向 -> 蔓延去向
    kphi = np.exp(3.533 * np.clip(np.tan(np.deg2rad(np.minimum(slope, 55.0))), 0, 3.0) ** 1.2)
    upslope = (aspect + 180.0) % 360.0                    # 坡向指下坡，上坡方向与之相反

    # 风与坡按 Rothermel 的矢量叠加约定合成：phi = K - 1，方向矢量相加后再还原为倍率。
    # 单独有风时退化为 R0*Ks*Kw，单独有坡时退化为 R0*Ks*Kphi，与王正非模型一致。
    pw, ps = kw - 1.0, kphi - 1.0
    vx = pw * np.sin(np.deg2rad(spread_dir)) + ps * np.sin(np.deg2rad(upslope))
    vy = pw * np.cos(np.deg2rad(spread_dir)) + ps * np.cos(np.deg2rad(upslope))
    mag = np.hypot(vx, vy)
    theta_max = (np.rad2deg(np.arctan2(vx, vy)) + 360.0) % 360.0
    r_max = r0 * ks * (1.0 + mag)                         # 最大蔓延方向上的速率 (m/min)

    # 火场长宽比按 Alexander(1985)：LB = 1 + 8.729[1 - exp(-0.030 U)]^2.155，U 为 km/h。
    # 该式只以风速为自变量，直接用会漏掉坡度的拉伸效应——无风陡坡下火场会退化成圆形。
    # 因此先把风与坡的合成效应 mag 反解成"等效风速"（Kw = exp(0.1783 U) 的逆），
    # 再代入长宽比公式，这样上坡火同样会被拉长，且纯风况下与原式完全一致。
    u_eq_kmh = np.log1p(mag) / 0.1783 * 3.6
    lb = np.clip(1.0 + 8.729 * (1.0 - np.exp(-0.030 * u_eq_kmh)) ** 2.155, 1.0, 10.0)
    ecc = np.sqrt(np.maximum(lb**2 - 1.0, 0.0)) / lb      # 逐像元的椭圆离心率

    arrival = np.full((nrow, ncol), np.inf)
    r_ign = int(round((dem.lat0 - ignition_lat) / dem.dlat))
    c_ign = int(round((ignition_lon - dem.lon0) / dem.dlon))
    if not (0 <= r_ign < nrow and 0 <= c_ign < ncol):
        raise ValueError("起火点落在栅格范围之外")
    arrival[r_ign, c_ign] = 0.0

    # 把方向因子展开成标量运算：cos(az - theta) = cos(az)cos(theta) + sin(az)sin(theta)，
    # 预先算好每个像元的 cos/sin(theta_max)，堆循环里就只剩加减乘除。
    ct = np.cos(np.deg2rad(theta_max))
    st = np.sin(np.deg2rad(theta_max))
    nbrs = []
    for dr, dc in _NEIGHBORS:
        dx, dy = dc * ew, -dr * ns                        # 行号向南增大，故取负
        az = np.arctan2(dx, dy)                           # 方位角 (rad)，正北为 0 顺时针
        nbrs.append((dr, dc, float(np.hypot(dx, dy)), float(np.cos(az)), float(np.sin(az))))

    heap: list[tuple[float, int, int]] = [(0.0, r_ign, c_ign)]
    while heap:
        t, r, c = heapq.heappop(heap)
        if t > arrival[r, c] or t > horizon_min:
            continue
        rate_here = r_max[r, c]
        if rate_here <= 1e-6:
            continue
        ct_h, st_h, e_h = ct[r, c], st[r, c], ecc[r, c]
        for dr, dc, dist, caz, saz in nbrs:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < nrow and 0 <= cc < ncol) or r_max[rr, cc] <= 1e-6:
                continue
            rate = rate_here * (1.0 - e_h) / (1.0 - e_h * (caz * ct_h + saz * st_h))
            if rate <= 1e-6:
                continue
            nt = t + dist / rate
            if nt < arrival[rr, cc] and nt <= horizon_min:
                arrival[rr, cc] = nt
                heapq.heappush(heap, (nt, rr, cc))

    burned = np.isfinite(arrival)
    return SpreadResult(
        arrival_min=Raster(arrival, dem.lon0, dem.lat0, dem.dlon, dem.dlat),
        burned_area_ha=_area_ha(burned, dem), horizon_min=horizon_min)


def impact_on_line(result: SpreadResult, chainage, sample_step_m: float = 30.0,
                   threat_width_m: float = 200.0) -> dict:
    """把蔓延结果落到线路上：最早到达的桩号与时间、受威胁区间。"""
    s = np.arange(0.0, chainage.length, sample_step_m)
    lon, lat = chainage.station_to_point(s)
    # 到达时间栅格里未过火像元是 inf，双线性插值会把 inf 扩散到整个边界，必须用最近邻
    t = result.arrival_min.sample(lon, lat, method="nearest")
    # 走廊两侧各取一条平行线，模拟 threat_width 的威胁带
    for off in (-threat_width_m / 2, threat_width_m / 2):
        pts = [chainage.offset_point(float(v), off) for v in s]
        t = np.fmin(t, result.arrival_min.sample(np.array([p[0] for p in pts]),
                                                 np.array([p[1] for p in pts]),
                                                 method="nearest"))
    hit = np.isfinite(t)
    if not hit.any():
        return {"hit": False, "message": "推演时长内火线未到达走廊"}
    k = int(np.nanargmin(np.where(hit, t, np.inf)))
    return {
        "hit": True,
        "first_arrival_min": round(float(t[k]), 1),
        "station_m": round(float(s[k]), 1),
        "tag": chainage.station_to_tag(float(s[k])),
        "threatened_from_m": round(float(s[hit].min()), 1),
        "threatened_to_m": round(float(s[hit].max()), 1),
        "threatened_length_m": round(float(hit.sum() * sample_step_m), 1),
    }
