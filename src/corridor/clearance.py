"""净空安全校验与走廊隐患入侵检测。

把 :mod:`corridor.catenary` 算出的导线线形放到真实地形上，逐档给出：

* 对地最小净空与越限位置（含风偏后的横向位移，取风偏落点处的地面高程）；
* 走廊内隐患点（树木、房屋、施工机械）的三维净距与告警等级；
* 多气象工况扫描，输出最不利工况——这是巡检排期真正需要的结论。

安全距离限值按 GB 50545《110 kV~750 kV 架空输电线路设计规范》整理，
生产环境请以规范原文与本地反措要求为准，本表用于原型演示。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catenary import (Conductor, WeatherCase, combined_load, conductor_line,
                       representative_span, solve_state_equation)

# 对地/对物最小安全距离 (m)：电压等级 -> 地物类别
CLEARANCE_LIMITS: dict[int, dict[str, float]] = {
    110: {"ground": 6.0, "residential": 7.0, "tree": 4.0, "building": 5.0, "road": 7.0},
    220: {"ground": 6.5, "residential": 7.5, "tree": 4.5, "building": 6.0, "road": 8.0},
    330: {"ground": 7.5, "residential": 8.5, "tree": 5.5, "building": 7.0, "road": 9.0},
    500: {"ground": 11.0, "residential": 14.0, "tree": 7.0, "building": 9.0, "road": 14.0},
}

# 山火工况下的净空附加要求 (m)：烟尘与高温使空气间隙击穿强度显著下降
FIRE_EXTRA_CLEARANCE: dict[int, float] = {110: 3.0, 220: 4.0, 330: 5.0, 500: 7.0}

# 线路保护区半宽 (m)，与 sql/02_lrs_functions.sql 里的 corridor_width_m 保持一致
CORRIDOR_HALF_WIDTH: dict[int, float] = {110: 10.0, 220: 15.0, 330: 20.0, 500: 25.0}


@dataclass
class Hazard:
    """走廊隐患点。"""

    hazard_id: str
    kind: str                                           # tree / building / machine / road
    lon: float
    lat: float
    ground_z: float                                     # 地面高程 (m)
    height_m: float                                     # 物体高度 (m)

    @property
    def top_z(self) -> float:
        return self.ground_z + self.height_m


@dataclass
class SpanCheckResult:
    """单档单工况的校验结果。"""

    span_index: int
    case_name: str
    sigma_mpa: float
    sag_m: float
    swing_deg: float
    min_ground_clearance: float
    min_at_station_m: float
    limit_m: float
    margin_m: float                                     # 净空裕度 = 实际 - 限值，负值即越限
    hazard_alarms: list[dict]

    @property
    def level(self) -> str:
        """告警等级：裕度 <0 危急，<1 m 严重，<2 m 注意。"""
        if self.margin_m < 0:
            return "critical"
        if self.margin_m < 1.0:
            return "major"
        if self.margin_m < 2.0:
            return "warning"
        return "normal"


def check_span(chainage, dem, span_index: int, conductor: Conductor, voltage_kv: int,
               attach_height_m, sigma_ref_mpa: float, gamma_ref: float,
               temp_ref_c: float, case: WeatherCase,
               hazards: list[Hazard] | None = None, land_class: str = "ground",
               n_sample: int = 121, rep_span_m: float | None = None) -> SpanCheckResult:
    """校验一档导线在给定气象工况下的净空。

    Parameters
    ----------
    chainage : corridor.lrs.Chainage
        线路线性参考对象，其顶点即杆塔位置。
    dem : corridor.raster.Raster
        数字高程模型。
    sigma_ref_mpa, gamma_ref, temp_ref_c
        控制工况（一般取年平均气温工况）的应力、比载与温度。
    attach_height_m
        导线挂点相对塔基地面的高度，可传标量或逐塔数组。
    rep_span_m
        解状态方程用的代表档距。张力沿整个耐张段是连通的，正确做法是按耐张段的
        代表档距求一次应力、再套用到段内每一档；缺省时退化为按本档档距单独求解。
    """
    hazards = hazards or []
    s0, s1 = chainage.station[span_index], chainage.station[span_index + 1]
    span_m = float(s1 - s0)

    # ---- 1. 由控制工况推算当前工况的水平应力与线形
    gv, gh, gamma = combined_load(conductor, case)
    sigma = solve_state_equation(conductor, rep_span_m or span_m, sigma_ref_mpa, gamma_ref,
                                 temp_ref_c, gamma, case.temp_c)
    lon_t, lat_t = chainage.lon[span_index:span_index + 2], chainage.lat[span_index:span_index + 2]
    z_base = dem.sample(lon_t, lat_t)
    hh = np.atleast_1d(np.asarray(attach_height_m, dtype=float))
    h_l, h_r = (hh[span_index], hh[span_index + 1]) if hh.size > 1 else (hh[0], hh[0])
    z_left, z_right = float(z_base[0]) + h_l, float(z_base[1]) + h_r
    line = conductor_line(span_m, z_left, z_right, sigma, gv, gh, n=n_sample)

    # ---- 2. 沿档采样地面高程，风偏时取偏移落点处的地面
    stations = s0 + line["s"]
    pts = [chainage.offset_point(float(st), float(off)) for st, off in zip(stations, line["y"])]
    lon_s = np.array([p[0] for p in pts])
    lat_s = np.array([p[1] for p in pts])
    z_ground = dem.sample(lon_s, lat_s)
    clearance = line["z"] - z_ground

    limit = CLEARANCE_LIMITS[voltage_kv][land_class]

    # 兜底：若整档导线落点超出 DEM 范围导致全为 NaN，赋予默认安全大值避免 min 排序崩溃
    if np.all(np.isnan(clearance)):
        k = len(clearance) // 2
        min_clr = 99.0
        margin = 99.0
    else:
        k = int(np.nanargmin(clearance))
        min_clr = float(clearance[k])
        margin = float(clearance[k]) - limit

    # ---- 3. 隐患点三维净距：把隐患投影到桩号，再取导线同桩号处的三维坐标
    half = CORRIDOR_HALF_WIDTH[voltage_kv]
    alarms = []
    for h in hazards:
        loc = chainage.point_to_station(h.lon, h.lat)
        if not (s0 <= loc["station_m"] <= s1):
            continue
        reach = half + (h.height_m if h.kind == "tree" else 0.0)
        if abs(loc["offset_m"]) > reach:
            continue
        d_along = stations - loc["station_m"]
        d_side = loc["offset_m"] - line["y"]
        d_h = np.hypot(d_along, d_side)
        d_v = line["z"] - h.top_z
        d_all = np.where(d_v > 0, np.hypot(d_h, d_v), d_h)
        j = int(np.argmin(d_all))
        h_limit = CLEARANCE_LIMITS[voltage_kv].get(h.kind, limit)
        alarms.append({
            "hazard_id": h.hazard_id, "kind": h.kind,
            "station_m": round(loc["station_m"], 1), "tag": loc["tag"],
            "vertical_m": round(float(d_v[j]), 2),
            "horizontal_m": round(float(d_h[j]), 2),
            "distance_3d_m": round(float(d_all[j]), 2),
            "limit_m": h_limit, "margin_m": round(float(d_all[j]) - h_limit, 2),
            "lon": h.lon, "lat": h.lat,
        })

    return SpanCheckResult(
        span_index=span_index, case_name=case.name, sigma_mpa=round(sigma, 2),
        sag_m=round(line["sag"], 2), swing_deg=round(line["swing_deg"], 1),
        min_ground_clearance=round(min_clr, 2),
        min_at_station_m=round(float(stations[k]), 1),
        limit_m=limit, margin_m=round(margin, 2),
        hazard_alarms=sorted(alarms, key=lambda a: a["margin_m"]),
    )




def scan_line(chainage, dem, conductor: Conductor, voltage_kv: int, attach_height_m,
              sigma_ref_mpa: float, gamma_ref: float, temp_ref_c: float,
              cases: list[WeatherCase], hazards: list[Hazard] | None = None,
              sections: list[tuple[int, int]] | None = None) -> list[SpanCheckResult]:
    """全线逐档扫描全部工况，每档只保留最不利结果。

    传入 ``sections``（耐张段的起止塔下标，见 :class:`corridor.lrs.LineTopology`）时，
    按段计算代表档距，这与设计院的做法一致；不传则每档独立求解，结果偏保守。
    """
    rep = {}
    if sections:
        for a, b in sections:
            r = representative_span(chainage.span_lengths[a:b])
            for i in range(a, b):
                rep[i] = r
    worst: list[SpanCheckResult] = []
    for i in range(chainage.lon.size - 1):
        results = [check_span(chainage, dem, i, conductor, voltage_kv, attach_height_m,
                              sigma_ref_mpa, gamma_ref, temp_ref_c, c, hazards,
                              rep_span_m=rep.get(i)) for c in cases]
        worst.append(min(results, key=lambda r: r.margin_m))
    return worst


def fire_clearance_requirement(voltage_kv: int, land_class: str = "ground") -> float:
    """山火工况下该电压等级需要的对地净空 (m)。"""
    return CLEARANCE_LIMITS[voltage_kv][land_class] + FIRE_EXTRA_CLEARANCE[voltage_kv]
