"""火蔓延模型的测试：验证方向性、可燃物阻断与到达时间的物理合理性。"""

import numpy as np
import pytest

from corridor.fire.spread import FUEL_MODEL, _make_neighbors, simulate
from corridor.lrs import Chainage
from corridor.raster import Raster

N = 121
CELL = 0.001


def flat(elev: float = 1000.0) -> Raster:
    return Raster(np.full((N, N), elev), 102.0, 25.06, CELL, CELL)


def uniform_fuel(code: int = 3) -> Raster:
    return Raster(np.full((N, N), float(code)), 102.0, 25.06, CELL, CELL)


def center() -> tuple[float, float]:
    return 102.0 + (N // 2) * CELL, 25.06 - (N // 2) * CELL


def test_neighbor_sets():
    """八邻域 8 个方向，二阶邻域 16 个方向且不含共线重复。"""
    assert len(_make_neighbors(1)) == 8
    assert len(_make_neighbors(2)) == 16
    assert (2, 2) not in _make_neighbors(2)               # 与 (1,1) 共线，会被约掉


def test_no_wind_flat_terrain_is_isotropic():
    """无风、平地、均质可燃物时火场应接近圆形。"""
    lon, lat = center()
    r = simulate(flat(), uniform_fuel(), lon, lat, wind_ms=0.0, wind_dir_deg=0.0,
                 horizon_min=60.0)
    burned = np.isfinite(r.arrival_min.data)
    rows, cols = np.nonzero(burned)
    dr = rows.max() - rows.min()
    dc = cols.max() - cols.min()
    ew, ns = r.arrival_min.cell_size_m()
    assert (dr * ns) / (dc * ew) == pytest.approx(1.0, rel=0.15)


def test_wind_pushes_fire_downwind():
    """西风（来向 270）应让火场明显向东伸展，且东侧到达更早。"""
    lon, lat = center()
    r = simulate(flat(), uniform_fuel(), lon, lat, wind_ms=10.0, wind_dir_deg=270.0,
                 horizon_min=120.0)
    a = r.arrival_min
    east = a.sample([lon + 0.008], [lat], method="nearest")[0]
    west = a.sample([lon - 0.008], [lat], method="nearest")[0]
    assert np.isfinite(east)
    assert not np.isfinite(west) or east < west


def test_upslope_faster_than_downslope():
    """同样无风时，上坡蔓延应快于下坡。"""
    ns = CELL * 110540.0
    z = np.arange(N)[:, None] * ns * 0.35                # 行号向南增大、高程升高 -> 南侧是上坡
    dem = Raster(np.tile(z, (1, N)).astype(float), 102.0, 25.06, CELL, CELL)
    lon, lat = center()
    r = simulate(dem, uniform_fuel(), lon, lat, wind_ms=0.0, wind_dir_deg=0.0, horizon_min=120.0)
    south = r.arrival_min.sample([lon], [lat - 0.006], method="nearest")[0]
    north = r.arrival_min.sample([lon], [lat + 0.006], method="nearest")[0]
    assert np.isfinite(south)
    assert not np.isfinite(north) or south < north


def test_water_blocks_spread():
    """水体不可燃，应当把火场完全挡在一侧。"""
    lc = np.full((N, N), 3.0)
    lc[:, N // 2 + 5:] = 7.0                             # 东侧一整块水体
    lon, lat = center()
    r = simulate(flat(), Raster(lc, 102.0, 25.06, CELL, CELL), lon, lat,
                 wind_ms=8.0, wind_dir_deg=270.0, horizon_min=240.0)
    assert not np.isfinite(r.arrival_min.data[:, N // 2 + 6:]).any()


def test_arrival_time_increases_with_distance():
    """到达时间应随距离单调增长。"""
    lon, lat = center()
    r = simulate(flat(), uniform_fuel(), lon, lat, wind_ms=4.0, wind_dir_deg=270.0,
                 horizon_min=180.0)
    a = r.arrival_min
    ts = [a.sample([lon + d], [lat], method="nearest")[0] for d in (0.001, 0.002, 0.004)]
    ts = [t for t in ts if np.isfinite(t)]
    assert len(ts) >= 2
    assert all(x < y for x, y in zip(ts, ts[1:]))


def test_horizon_limits_burned_area():
    """推演时长越短，过火面积越小。"""
    lon, lat = center()
    small = simulate(flat(), uniform_fuel(), lon, lat, 6.0, 270.0, horizon_min=60.0)
    large = simulate(flat(), uniform_fuel(), lon, lat, 6.0, 270.0, horizon_min=180.0)
    assert small.burned_area_ha < large.burned_area_ha


def test_faster_fuel_burns_more_area():
    """草地的初始蔓延速率高于阔叶林，同样时长过火面积应更大。"""
    lon, lat = center()
    assert FUEL_MODEL[4][0] > FUEL_MODEL[1][0]
    grass = simulate(flat(), uniform_fuel(4), lon, lat, 5.0, 270.0, horizon_min=120.0)
    broad = simulate(flat(), uniform_fuel(1), lon, lat, 5.0, 270.0, horizon_min=120.0)
    assert grass.burned_area_ha > broad.burned_area_ha


def test_ignition_outside_grid_raises():
    with pytest.raises(ValueError):
        simulate(flat(), uniform_fuel(), 100.0, 25.0, 5.0, 270.0)


def test_impact_on_line_reports_earliest_arrival():
    """线路受威胁时应给出最早到达的桩号与时间。"""
    from corridor.fire.spread import impact_on_line
    lon, lat = center()
    ch = Chainage(np.array([lon + 0.004, lon + 0.004]), np.array([lat - 0.01, lat + 0.01]))
    r = simulate(flat(), uniform_fuel(), lon, lat, 10.0, 270.0, horizon_min=240.0)
    out = impact_on_line(r, ch)
    assert out["hit"] is True
    assert out["first_arrival_min"] > 0
    assert 0 <= out["station_m"] <= ch.length
