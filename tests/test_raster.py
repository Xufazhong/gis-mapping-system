"""栅格容器的测试：在解析可算的面上验证采样、坡度坡向与重采样。"""

import numpy as np
import pytest

from corridor.raster import Raster


def plane(slope_pct: float = 0.30, n: int = 51, cell: float = 0.001) -> Raster:
    """构造一个严格朝正南倾斜的平面，坡度与坡向都有解析解。"""
    ns = cell * 110540.0                                 # 南北向像元实际长度 (m)
    z = np.arange(n)[:, None] * ns * slope_pct * -1.0    # 行号向南增大、高程递减 -> 朝南下坡
    return Raster(np.tile(z, (1, n)).astype(float), 102.0, 25.0, cell, cell)


def test_bounds_and_cellsize():
    r = plane()
    w, s, e, n = r.bounds
    assert w == pytest.approx(102.0)
    assert n == pytest.approx(25.0)
    assert e == pytest.approx(102.0 + 50 * 0.001)
    assert s == pytest.approx(25.0 - 50 * 0.001)
    ew, ns = r.cell_size_m()
    assert ns == pytest.approx(110.54, rel=1e-6)
    assert ew == pytest.approx(0.001 * 111320.0 * np.cos(np.deg2rad(24.975)), rel=1e-6)


def test_bilinear_sample_is_exact_on_linear_field():
    """双线性插值对线性场应当没有误差。"""
    r = plane()
    lat = np.array([25.0 - 0.0123, 25.0 - 0.0271])
    lon = np.array([102.01, 102.02])
    got = r.sample(lon, lat)
    exp = -(25.0 - lat) / 0.001 * 110.54 * 0.30
    assert np.allclose(got, exp, atol=1e-6)


def test_sample_outside_returns_nodata():
    r = plane()
    assert np.isnan(r.sample([100.0], [25.0])).all()


def test_slope_aspect_on_known_plane():
    """朝南 30% 的坡，坡度 arctan(0.3)=16.7 度，坡向 180 度。"""
    r = plane(0.30)
    slope, aspect = r.slope_aspect()
    inner = (slice(2, -2), slice(2, -2))                 # 边缘用 edge 填充，只查内部
    assert np.allclose(slope[inner], np.rad2deg(np.arctan(0.30)), atol=1e-6)
    assert np.allclose(aspect[inner], 180.0, atol=1e-6)


def test_hillshade_in_unit_range():
    r = plane(0.30)
    h = r.hillshade()
    assert h.shape == r.shape
    assert h.min() >= 0.0 and h.max() <= 1.0


def test_resample_preserves_linear_field():
    r = plane(0.30)
    q = r.resample_to(0.002, 0.002)
    assert q.shape[0] < r.shape[0]
    mid_lat = 25.0 - 0.02
    assert q.sample([102.01], [mid_lat])[0] == pytest.approx(
        float(r.sample([102.01], [mid_lat])[0]), abs=1e-6)


def test_clip_keeps_requested_window():
    r = plane()
    c = r.clip(102.01, 24.98, 102.03, 25.0)
    w, s, e, n = c.bounds
    assert w <= 102.01 + 1e-9 and e >= 102.03 - 1e-9
    assert s <= 24.98 + 1e-9 and n >= 25.0 - 1e-9


def test_roundtrip_npz():
    """写盘再读回，栅格的数据与地理参考都应一字不差。"""
    import tempfile
    from pathlib import Path

    r = plane()
    with tempfile.TemporaryDirectory() as d:
        q = Raster.read(r.write(Path(d) / "x.npz"))
    assert np.allclose(q.data, r.data)
    assert float(q.lon0) == pytest.approx(r.lon0)
    assert float(q.lat0) == pytest.approx(r.lat0)
    assert float(q.dlon) == pytest.approx(r.dlon)
    assert float(q.dlat) == pytest.approx(r.dlat)
