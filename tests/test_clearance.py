"""净空校验的测试：用可解析构造的平地地形检查限值判定与隐患告警。"""

import numpy as np
import pytest

from corridor.catenary import CONDUCTORS, WeatherCase, self_weight_load
from corridor.clearance import (CLEARANCE_LIMITS, Hazard, check_span,
                                fire_clearance_requirement, scan_line)
from corridor.lrs import Chainage
from corridor.raster import Raster

C = CONDUCTORS["LGJ-300/40"]
LON = np.array([102.500, 102.504, 102.508, 102.512])
LAT = np.array([25.000, 25.000, 25.000, 25.000])


def flat_dem(elev: float = 1000.0) -> Raster:
    return Raster(np.full((81, 81), elev), 102.49, 25.02, 0.0005, 0.0005)


def setup(attach: float = 30.0):
    ch = Chainage(LON, LAT)
    return ch, flat_dem(), attach, 0.22 * C.rts_stress_mpa, self_weight_load(C)


def test_flat_ground_clearance_equals_height_minus_sag():
    """平地上最小净空 = 挂点高 - 最大弧垂。"""
    ch, dem, h, sig, g = setup()
    r = check_span(ch, dem, 1, C, 220, h, sig, g, 15.0, WeatherCase("常温", 20.0))
    assert r.min_ground_clearance == pytest.approx(h - r.sag_m, abs=0.05)


def test_higher_temperature_reduces_clearance():
    """温度越高弧垂越大、净空越小，这是山火告警的物理依据。"""
    ch, dem, h, sig, g = setup()
    gaps = [check_span(ch, dem, 1, C, 220, h, sig, g, 15.0,
                       WeatherCase(f"{t}C", float(t))).min_ground_clearance
            for t in (0, 20, 40, 70)]
    assert all(a > b for a, b in zip(gaps, gaps[1:]))


def test_level_thresholds():
    """告警等级严格按裕度分档，且低塔一定触发危急。"""
    ch, dem, _, sig, g = setup()
    low = check_span(ch, dem, 1, C, 220, 12.0, sig, g, 15.0, WeatherCase("高温", 70.0))
    high = check_span(ch, dem, 1, C, 220, 45.0, sig, g, 15.0, WeatherCase("高温", 70.0))
    assert low.margin_m < 0 and low.level == "critical"
    assert high.margin_m > 2 and high.level == "normal"


def test_voltage_level_changes_limit():
    """电压等级越高，对地限值越严。"""
    limits = [CLEARANCE_LIMITS[v]["ground"] for v in (110, 220, 330, 500)]
    assert all(a < b for a, b in zip(limits, limits[1:]))


def test_representative_span_changes_stress():
    """代表档距不同，同一档解出的应力不同——这是按耐张段统一求解的意义。"""
    ch, dem, h, sig, g = setup()
    a = check_span(ch, dem, 1, C, 220, h, sig, g, 15.0, WeatherCase("高温", 60.0))
    b = check_span(ch, dem, 1, C, 220, h, sig, g, 15.0, WeatherCase("高温", 60.0),
                   rep_span_m=600.0)
    assert a.sigma_mpa != b.sigma_mpa


def test_hazard_alarm_reports_three_d_distance():
    """走廊内的高树应被算出三维净距并给出负裕度。"""
    ch, dem, h, sig, g = setup()
    lon_mid, lat_mid = ch.station_to_point(ch.station[1] + 200.0)
    tall = Hazard("H1", "tree", float(lon_mid), float(lat_mid), 1000.0, 26.0)
    far = Hazard("H2", "tree", float(lon_mid), float(lat_mid) + 0.02, 1000.0, 26.0)
    r = check_span(ch, dem, 1, C, 220, h, sig, g, 15.0, WeatherCase("高温", 70.0),
                   hazards=[tall, far])
    ids = [a["hazard_id"] for a in r.hazard_alarms]
    assert ids == ["H1"]                                  # 档外的隐患不应进入本档告警
    a = r.hazard_alarms[0]
    assert a["limit_m"] == CLEARANCE_LIMITS[220]["tree"]
    assert a["margin_m"] < 0
    # 导线落在树冠高度以内，安全距离只剩水平间距
    assert a["vertical_m"] < 0
    assert a["distance_3d_m"] == pytest.approx(a["horizontal_m"], abs=1e-6)


def test_hazard_above_conductor_uses_slant_distance():
    """导线高于树顶时，安全距离是到树顶的三维斜距。"""
    ch, dem, h, sig, g = setup()
    lon_mid, lat_mid = ch.station_to_point(ch.station[1] + 200.0)
    low = Hazard("H3", "tree", float(lon_mid), float(lat_mid), 1000.0, 3.0)
    r = check_span(ch, dem, 1, C, 220, 40.0, sig, g, 15.0, WeatherCase("常温", 20.0),
                   hazards=[low])
    a = r.hazard_alarms[0]
    assert a["vertical_m"] > 0
    assert a["distance_3d_m"] >= a["vertical_m"] - 1e-9
    assert a["margin_m"] > 0


def test_scan_line_returns_worst_case_per_span():
    """全线扫描每档只留最不利工况。"""
    ch, dem, h, sig, g = setup()
    cases = [WeatherCase("常温", 20.0), WeatherCase("高温", 70.0)]
    out = scan_line(ch, dem, C, 220, h, sig, g, 15.0, cases)
    assert len(out) == ch.lon.size - 1
    assert all(r.case_name == "高温" for r in out)         # 平地上高温永远最不利


def test_fire_requirement_is_stricter():
    for v in (110, 220, 330, 500):
        assert fire_clearance_requirement(v) > CLEARANCE_LIMITS[v]["ground"]
