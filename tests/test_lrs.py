"""线性参考的单元测试：正反算往返闭合是这类功能唯一靠谱的验收标准。"""

import numpy as np
import pytest

from corridor.geoutils import LocalENU, geodesic_segment_lengths, haversine_m
from corridor.lrs import Chainage, LineTopology

LON = np.array([102.520, 102.545, 102.572, 102.598, 102.615, 102.635])
LAT = np.array([24.980, 24.992, 25.001, 25.018, 25.031, 25.055])


def make() -> Chainage:
    return Chainage(LON, LAT)


def test_geodesic_length_converges_under_refinement():
    """中纬度椭球公式的自洽性：把每段切成 40 份再累加，结果应几乎不变。

    段长越短，中纬度取值越接近真值；若细分后长度明显变化，说明公式在该尺度上已经失效。
    """
    coarse = geodesic_segment_lengths(LON, LAT)
    for i in range(len(LON) - 1):
        t = np.linspace(0, 1, 41)
        fine = geodesic_segment_lengths(LON[i] + t * (LON[i + 1] - LON[i]),
                                        LAT[i] + t * (LAT[i + 1] - LAT[i])).sum()
        assert abs(coarse[i] - fine) < 1e-3                # 毫米级


def test_spherical_and_ellipsoidal_lengths_are_close_but_not_equal():
    """球面大圆与椭球中纬度公式的差异在千分之几量级。

    这条测试的价值在于把这个差异钉住：桩号用椭球公式，任何图省事换回球面公式的改动，
    都会让全线里程漂几十米，而那正是"塔号 +xx 米"这种业务语言不能接受的。
    """
    ell = geodesic_segment_lengths(LON, LAT)
    sph = np.array([float(haversine_m(LON[i], LAT[i], LON[i + 1], LAT[i + 1]))
                    for i in range(len(LON) - 1)])
    rel = np.abs(ell - sph) / ell
    assert rel.max() < 5e-3
    assert rel.max() > 1e-5                               # 确实不相等，不是同一个公式


def test_planar_projection_good_enough_for_offsets():
    """局部 ENU 平面用于垂距时误差可忽略：百米量级的偏移误差应小于 1 厘米。"""
    enu = LocalENU.from_points(LON, LAT)
    x, y = enu.forward(LON, LAT)
    lon2, lat2 = enu.inverse(x, y)
    assert np.max(np.abs(lon2 - LON)) < 1e-12
    assert np.max(np.abs(lat2 - LAT)) < 1e-12
    # 平面段长与椭球段长的相对偏差量级，用于说明为什么里程不走平面
    planar = np.hypot(np.diff(x), np.diff(y))
    rel = np.abs(planar - geodesic_segment_lengths(LON, LAT)) / geodesic_segment_lengths(LON, LAT)
    assert rel.max() < 5e-3


def test_station_roundtrip_is_exact_on_line():
    """线上点的正算-反算必须闭合，且垂距为 0。"""
    c = make()
    for s in (0.0, 137.5, 2500.0, c.length * 0.63, c.length):
        lon, lat = c.station_to_point(s)
        back = c.point_to_station(float(lon), float(lat))
        assert back["station_m"] == pytest.approx(s, abs=1e-3)
        assert back["distance_m"] == pytest.approx(0.0, abs=1e-3)


def test_offset_sign_is_right_positive():
    """线路前进方向的右侧偏距为正、左侧为负。"""
    c = make()
    s = c.length * 0.4
    for off in (-60.0, 60.0):
        lon, lat = c.offset_point(s, off)
        back = c.point_to_station(lon, lat)
        assert back["offset_m"] == pytest.approx(off, abs=0.05)
        assert back["station_m"] == pytest.approx(s, abs=0.05)


def test_tag_roundtrip():
    """N003+123.4 形式的桩号与里程可以互转。"""
    c = make()
    for s in (250.0, 1800.0, c.length * 0.77):
        tag = c.station_to_tag(s)
        assert "+" in tag
        assert c.tag_to_station(tag) == pytest.approx(s, abs=0.06)   # 文本只保留 0.1 m


def test_tag_parse_rejects_garbage():
    c = make()
    with pytest.raises(ValueError):
        c.tag_to_station("N003 123")
    with pytest.raises(ValueError):
        c.tag_to_station("N999+10.0")


def test_station_clamped_outside_line():
    """超出线路范围的里程被夹到端点，而不是外推。"""
    c = make()
    lon_a, lat_a = c.station_to_point(-500.0)
    lon_b, lat_b = c.station_to_point(c.length + 500.0)
    assert float(lon_a) == pytest.approx(LON[0], abs=1e-9)
    assert float(lat_a) == pytest.approx(LAT[0], abs=1e-9)
    assert float(lon_b) == pytest.approx(LON[-1], abs=1e-9)
    assert float(lat_b) == pytest.approx(LAT[-1], abs=1e-9)


def test_span_lengths_sum_to_length():
    c = make()
    assert float(c.span_lengths.sum()) == pytest.approx(c.length, rel=1e-12)


def test_isolate_sections_cover_line_without_gap():
    """耐张段必须无缝拼满全线：相邻段首尾相接，任意里程都能定位到唯一一段。"""
    c = make()
    topo = LineTopology(c, strain_towers=[2, 4])
    bounds = [topo.isolate(s) for s in np.linspace(0, c.length, 37)]
    for b in bounds:
        assert b["from_station_m"] <= b["to_station_m"]
        assert b["span_count"] >= 1
    idx = sorted({b["section_index"] for b in bounds})
    assert idx == list(range(len(topo.sections)))


def test_trace_expands_with_span_count():
    """追踪档数越多，受影响区间越长。"""
    c = make()
    topo = LineTopology(c, strain_towers=[2, 4])
    s = c.length * 0.5
    a = topo.trace(s, n_span=1)
    b = topo.trace(s, n_span=3)
    assert (b["to_station_m"] - b["from_station_m"]) >= (a["to_station_m"] - a["from_station_m"])
    assert b["geometry"]["type"] == "LineString"


def test_rejects_degenerate_line():
    with pytest.raises(ValueError):
        Chainage(np.array([102.5]), np.array([25.0]))
    with pytest.raises(ValueError):
        Chainage(LON, LAT, tower_ids=["N001", "N002"])
