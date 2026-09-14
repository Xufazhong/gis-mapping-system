"""架空导线力学：比载、状态方程、悬链线线形与风偏。

实现依据《架空输电线路设计规范》(GB 50545) 与教科书通用公式，全部自行实现，
不依赖任何电力设计商业软件。核心是两步：

1. **比载**：把冰、风、自重折算成"单位长度、单位截面上的荷载" gamma (N/(m*mm^2))；
2. **状态方程**：已知某一气象状态 (t1, gamma1, sigma1)，求另一状态 (t2, gamma2) 下的应力

   .. math::

      \\sigma_2 - \\frac{E\\gamma_2^2 l^2}{24\\sigma_2^2}
        = \\sigma_1 - \\frac{E\\gamma_1^2 l^2}{24\\sigma_1^2} - \\alpha E (t_2 - t_1)

   这是一个关于 sigma_2 的三次方程，用 Brent 法在物理可行区间内求根。

有了 sigma 就有了悬链线参数 a = sigma / gamma，进而得到线形、弧垂和任意点高程，
这正是净空校验与山火烟尘闪络判据的输入。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

G = 9.80665                                             # 重力加速度 (m/s^2)
ICE_DENSITY = 0.9e-3                                    # 覆冰密度 (g/mm^3)


@dataclass(frozen=True)
class Conductor:
    """导线型号参数。"""

    name: str
    d_mm: float                                         # 计算外径 (mm)
    area_mm2: float                                     # 总截面积 (mm^2)
    mass_kg_per_m: float                                # 单位长度质量 (kg/m)
    e_mpa: float                                        # 综合弹性模量 (MPa)
    alpha_per_c: float                                  # 线膨胀系数 (1/°C)
    rts_kn: float                                       # 额定拉断力 (kN)

    @property
    def rts_stress_mpa(self) -> float:
        """瞬时破坏应力 (MPa)。"""
        return self.rts_kn * 1000.0 / self.area_mm2


# 常用钢芯铝绞线，数据取自导线产品手册的标称值
CONDUCTORS: dict[str, Conductor] = {
    "LGJ-240/30": Conductor("LGJ-240/30", 21.60, 275.19, 0.9220, 76000, 19.6e-6, 75.62),
    "LGJ-300/40": Conductor("LGJ-300/40", 23.94, 338.99, 1.1330, 76000, 19.6e-6, 92.22),
    "LGJ-400/35": Conductor("LGJ-400/35", 26.82, 425.24, 1.3490, 65000, 20.5e-6, 103.67),
    "LGJ-630/45": Conductor("LGJ-630/45", 33.60, 674.35, 2.0790, 63000, 20.9e-6, 150.34),
}


# ---------------------------------------------------------------------- 比载
def self_weight_load(c: Conductor) -> float:
    """自重比载 gamma_1，单位 N/(m*mm^2)。"""
    return G * c.mass_kg_per_m / c.area_mm2


def ice_load(c: Conductor, ice_mm: float) -> float:
    """覆冰比载 gamma_2（不含自重），ice_mm 为等效冰厚。"""
    if ice_mm <= 0:
        return 0.0
    mass = np.pi * ice_mm * (c.d_mm + ice_mm) * 1000.0 * ICE_DENSITY / 1000.0  # kg/m
    return G * mass / c.area_mm2


def wind_load(c: Conductor, wind_ms: float, ice_mm: float = 0.0,
              shape_coef: float = 1.1, alpha: float = 1.0) -> float:
    """风比载 gamma_4，按风压 ``w = 0.625 v^2`` 计算，覆冰时迎风面按冰后外径。

    shape_coef 为体形系数（导线外径 <17 mm 取 1.2，否则 1.1），alpha 为风压不均匀系数。
    """
    d_eff = c.d_mm + 2.0 * max(ice_mm, 0.0)
    pressure = 0.625 * wind_ms**2                       # 风压 (N/m^2)
    return alpha * shape_coef * pressure * d_eff * 1e-3 / c.area_mm2


@dataclass(frozen=True)
class WeatherCase:
    """一个气象工况。"""

    name: str
    temp_c: float
    wind_ms: float = 0.0
    ice_mm: float = 0.0


def combined_load(c: Conductor, case: WeatherCase) -> tuple[float, float, float]:
    """返回 (垂直比载, 水平风比载, 综合比载)。"""
    gv = self_weight_load(c) + ice_load(c, case.ice_mm)
    gh = wind_load(c, case.wind_ms, case.ice_mm)
    return gv, gh, float(np.hypot(gv, gh))


def swing_angle_deg(gv: float, gh: float) -> float:
    """风偏角 (deg)，导线平面绕挂点向下风侧摆动的角度。"""
    return float(np.rad2deg(np.arctan2(gh, gv)))


# ---------------------------------------------------------------------- 状态方程
def solve_state_equation(c: Conductor, span_m: float,
                         sigma1_mpa: float, gamma1: float, t1_c: float,
                         gamma2: float, t2_c: float) -> float:
    """由已知工况 1 求工况 2 的水平应力 sigma_2 (MPa)。

    对不等高档，span_m 应传入代表档距（见 :func:`representative_span`）。
    """
    e, alpha = c.e_mpa, c.alpha_per_c
    rhs = sigma1_mpa - e * gamma1**2 * span_m**2 / (24.0 * sigma1_mpa**2) - alpha * e * (t2_c - t1_c)

    def f(s: float) -> float:
        return s - e * gamma2**2 * span_m**2 / (24.0 * s**2) - rhs

    lo, hi = 1e-3, c.rts_stress_mpa * 1.5              # 物理上应力必为正且不超过破坏应力
    if f(lo) * f(hi) > 0:                              # 极端参数下扩大搜索区间兜底
        hi *= 10.0
    return float(brentq(f, lo, hi, xtol=1e-10, rtol=1e-12))


def representative_span(span_lengths: np.ndarray, height_diffs: np.ndarray | None = None) -> float:
    """耐张段代表档距（等效档距）：sqrt(sum(l^3) / sum(l))。

    传入高差时按斜档距修正，山区大高差场景下必要。
    """
    l = np.asarray(span_lengths, dtype=float)
    if height_diffs is not None:
        l = np.hypot(l, np.asarray(height_diffs, dtype=float))
    return float(np.sqrt(np.sum(l**3) / np.sum(l)))


def safety_factor(c: Conductor, sigma_mpa: float) -> float:
    """安全系数 = 瞬时破坏应力 / 当前应力，规范要求不小于 2.5。"""
    return c.rts_stress_mpa / sigma_mpa


# ---------------------------------------------------------------------- 线形
def catenary_a(sigma_mpa: float, gamma: float) -> float:
    """悬链线参数 a = sigma / gamma (m)。"""
    return sigma_mpa / gamma


def sag_parabola(gamma: float, span_m: float, sigma_mpa: float) -> float:
    """抛物线近似弧垂 f = gamma * l^2 / (8 * sigma) (m)，用于快速估算与互校。"""
    return gamma * span_m**2 / (8.0 * sigma_mpa)


def _lowest_point_offset(span_m: float, dh_m: float, a: float) -> float:
    """解析解直接计算大高差悬链线最低点位置 x0，无需数值迭代求解。"""
    u = span_m / (2.0 * a)
    denom = 2.0 * a * np.sinh(u) if u > 1e-6 else span_m
    return float(span_m / 2.0 - a * np.arcsinh(dh_m / denom))


def catenary_profile(span_m: float, dh_m: float, a: float, n: int = 201) -> tuple[np.ndarray, np.ndarray]:
    """不等高档悬链线线形。

    Returns
    -------
    s : np.ndarray
        自左挂点起的水平距离 (m)。
    z : np.ndarray
        相对左挂点的高程增量 (m)，右端恰为 ``dh_m``。
    """
    x0 = _lowest_point_offset(span_m, dh_m, a)
    s = np.linspace(0.0, span_m, n)
    z = a * (np.cosh((s - x0) / a) - np.cosh(x0 / a))
    return s, z


def max_sag(span_m: float, dh_m: float, a: float) -> float:
    """最大弧垂 (m)：导线与两挂点连线之间的最大垂直距离。"""
    s, z = catenary_profile(span_m, dh_m, a, n=401)
    chord = dh_m * s / span_m
    return float(np.max(chord - z))


def conductor_line(span_m: float, z_left: float, z_right: float,
                   sigma_mpa: float, gamma_v: float, gamma_h: float,
                   n: int = 201) -> dict:
    """给定挂点高程与比载，返回一档导线的三维线形（含风偏）。

    Returns
    -------
    dict
        ``s`` 沿档水平距离、``z`` 导线绝对高程、``y`` 风偏后的横向偏移（下风侧为正）、
        ``sag`` 最大弧垂、``swing_deg`` 风偏角。
    """
    gamma = float(np.hypot(gamma_v, gamma_h))
    a = catenary_a(sigma_mpa, gamma)
    theta = np.deg2rad(swing_angle_deg(gamma_v, gamma_h))
    s, dz = catenary_profile(span_m, z_right - z_left, a, n=n)
    drop = (z_right - z_left) * s / span_m - dz          # 相对弦线的下垂量，恒 >= 0
    return {
        "s": s,
        "z": z_left + (z_right - z_left) * s / span_m - drop * np.cos(theta),
        "y": drop * np.sin(theta),
        "sag": float(np.max(drop)),
        "swing_deg": float(np.rad2deg(theta)),
        "a": a,
    }
