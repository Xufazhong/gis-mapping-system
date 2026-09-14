"""导线力学的单元测试：用解析近似、边界条件与物理单调性互相印证。"""

import numpy as np
import pytest

from corridor.catenary import (CONDUCTORS, WeatherCase, catenary_a, catenary_profile,
                               combined_load, conductor_line, ice_load, max_sag,
                               representative_span, safety_factor, sag_parabola,
                               self_weight_load, solve_state_equation, swing_angle_deg,
                               wind_load)

C = CONDUCTORS["LGJ-400/35"]


def test_self_weight_load_matches_handbook():
    """LGJ-400/35 的自重比载手册值约 0.031 N/(m*mm^2)。"""
    assert self_weight_load(C) == pytest.approx(0.0311, abs=5e-4)


def test_ice_load_scales_with_thickness():
    """覆冰比载对冰厚超线性：冰环截面正比于 b(d+b)。"""
    g5, g10 = ice_load(C, 5.0), ice_load(C, 10.0)
    assert g10 / g5 == pytest.approx(10 * (C.d_mm + 10) / (5 * (C.d_mm + 5)), rel=1e-9)
    assert ice_load(C, 0.0) == 0.0


def test_wind_load_quadratic_in_speed():
    """风压正比于风速平方。"""
    assert wind_load(C, 20.0) / wind_load(C, 10.0) == pytest.approx(4.0, rel=1e-9)


def test_parabola_and_catenary_agree_on_normal_spans():
    """常规档距下抛物线近似与悬链线弧垂的相对偏差应在 5% 以内。"""
    gamma = self_weight_load(C)
    sigma = 0.25 * C.rts_stress_mpa
    for span in (200.0, 400.0, 600.0):
        f_p = sag_parabola(gamma, span, sigma)
        f_c = max_sag(span, 0.0, catenary_a(sigma, gamma))
        assert abs(f_p - f_c) < 0.05 * max(f_p, 1.0)


def test_state_equation_temperature_monotonic():
    """升温使应力下降、弧垂增大——这正是山火烘烤导致净空不足的物理链条。"""
    gamma = self_weight_load(C)
    s0 = 0.25 * C.rts_stress_mpa
    sig = [solve_state_equation(C, 400.0, s0, gamma, 15.0, gamma, t)
           for t in (-20.0, 0.0, 20.0, 40.0, 70.0)]
    assert all(a > b for a, b in zip(sig, sig[1:]))
    sag = [sag_parabola(gamma, 400.0, s) for s in sig]
    assert all(a < b for a, b in zip(sag, sag[1:]))


def test_state_equation_returns_reference_state():
    """把目标工况设成参考工况本身，应当解回原应力。"""
    gamma = self_weight_load(C)
    assert solve_state_equation(C, 350.0, 60.0, gamma, 15.0, gamma, 15.0) == pytest.approx(
        60.0, rel=1e-9)


def test_ice_increases_tension_and_reduces_safety_factor():
    gamma1 = self_weight_load(C)
    s0 = 0.22 * C.rts_stress_mpa
    _, _, g_ice = combined_load(C, WeatherCase("覆冰", -5.0, 10.0, 10.0))
    s_ice = solve_state_equation(C, 400.0, s0, gamma1, 15.0, g_ice, -5.0)
    assert s_ice > s0
    assert safety_factor(C, s_ice) < safety_factor(C, s0)


def test_catenary_profile_hits_both_supports():
    """不等高档线形必须严格通过两端挂点。"""
    for dh in (-80.0, 0.0, 120.0):
        s, z = catenary_profile(450.0, dh, a=1800.0, n=101)
        assert z[0] == pytest.approx(0.0, abs=1e-6)
        assert z[-1] == pytest.approx(dh, abs=1e-6)
        assert s[0] == 0.0 and s[-1] == pytest.approx(450.0, abs=1e-9)


def test_conductor_line_never_above_chord():
    """导线任意点都不应高于两挂点连线。"""
    gv, gh, _ = combined_load(C, WeatherCase("常温", 20.0))
    line = conductor_line(400.0, 1000.0, 1040.0, 60.0, gv, gh)
    chord = 1000.0 + 40.0 * line["s"] / 400.0
    assert np.all(line["z"] <= chord + 1e-9)
    assert line["sag"] > 0


def test_wind_swings_conductor_sideways():
    """有风时导线平面偏转，但同一水平应力下竖向弧垂不变。

    这是一个容易被写错的地方：弧垂沿导线平面的分量正比于综合比载 gamma，
    而该平面相对铅垂面转了 arctan(gamma_h/gamma_v)，两者相乘后竖向分量恰好只剩
    gamma_v * l^2 / (8 sigma)——与有没有风无关。真实工程中风偏之所以让竖向弧垂变小，
    是因为风同时把水平应力 sigma 拉高了，那一步由状态方程负责，不在本函数里。

    等式只在抛物线近似下严格成立；这里用的是精确悬链线，故留 0.2% 的容差。
    """
    gv, gh, _ = combined_load(C, WeatherCase("大风", 10.0, 25.0))
    line = conductor_line(400.0, 1000.0, 1000.0, 80.0, gv, gh)
    calm = conductor_line(400.0, 1000.0, 1000.0, 80.0, gv, 0.0)
    assert line["swing_deg"] == pytest.approx(swing_angle_deg(gv, gh), rel=1e-9)
    assert np.max(np.abs(line["y"])) > 1.0
    assert np.max(np.abs(calm["y"])) == pytest.approx(0.0, abs=1e-12)
    assert np.min(line["z"]) == pytest.approx(float(np.min(calm["z"])), rel=2e-3)


def test_representative_span():
    """等档距时代表档距等于档距本身；不等档距时由长档主导。"""
    assert representative_span(np.full(5, 400.0)) == pytest.approx(400.0, rel=1e-9)
    assert 400.0 < representative_span(np.array([200.0, 600.0])) < 600.0
