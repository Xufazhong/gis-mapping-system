"""服务层的冒烟测试。

依赖 data/processed 下的数据，因此先判断文件在不在——没有就跳过，
这样 CI 上 clone 完直接跑 pytest 不会红一片。
"""

import pytest

from corridor.config import DATA_PROCESSED

NEEDED = ["dem.npz", "landcover.npz", "line_towers.csv", "hazards.csv",
          "weather_daily.csv", "fire_points.csv"]
HAS_DATA = all((DATA_PROCESSED / f).exists() for f in NEEDED)
skip_no_data = pytest.mark.skipif(not HAS_DATA, reason="先跑 python scripts/make_demo_data.py")


@skip_no_data
def test_line_info_is_self_consistent():
    from corridor.api import CorridorService
    svc = CorridorService()
    info = svc.line_info()
    assert info["tower_count"] == len(info["coordinates"])
    assert info["span_min_m"] <= info["representative_span_m"] <= info["span_max_m"]
    assert info["length_m"] > 0
    assert info["safety_factor"] > 2.5                    # 规程要求的最小安全系数


@skip_no_data
def test_lrs_roundtrip_through_service():
    from corridor.api import CorridorService
    svc = CorridorService()
    s = svc.line_info()["length_m"] * 0.4
    p = svc.station_to_point(s)
    back = svc.point_to_station(p["lon"], p["lat"])
    assert back["station_m"] == pytest.approx(s, abs=0.05)
    assert back["tag"] == p["tag"]


@skip_no_data
def test_isolate_contains_query_station():
    from corridor.api import CorridorService
    svc = CorridorService()
    s = svc.line_info()["length_m"] * 0.61
    sec = svc.isolate(s)
    assert sec["from_station_m"] <= s <= sec["to_station_m"]


@skip_no_data
def test_span_profile_arrays_are_aligned():
    from corridor.api import CorridorService
    svc = CorridorService()
    p = svc.span_profile(3, temp_c=70.0)
    assert len(p["s"]) == len(p["z_conductor"]) == len(p["z_ground"])
    assert p["s"][0] == 0.0 and p["s"][-1] == pytest.approx(p["span_m"], abs=0.2)
    assert p["margin_m"] == pytest.approx(p["min_clearance_m"] - p["limit_m"], abs=0.01)
    assert p["safety_factor"] > 1.0


@skip_no_data
def test_span_profile_rejects_bad_index():
    from corridor.api import CorridorService
    svc = CorridorService()
    with pytest.raises(IndexError):
        svc.span_profile(10 ** 6)


@skip_no_data
def test_scan_covers_every_span():
    from corridor.api import CorridorService
    svc = CorridorService()
    out = svc.scan()
    assert len(out) == svc.line_info()["tower_count"] - 1
    assert {r["level"] for r in out} <= {"normal", "warning", "major", "critical"}
    for r in out:
        assert r["margin_m"] == pytest.approx(r["clearance_m"] - r["limit_m"], abs=0.02)


@skip_no_data
def test_simulate_fire_returns_contours():
    from corridor.api import CorridorService
    svc = CorridorService()
    info = svc.line_info()
    lon, lat = info["coordinates"][len(info["coordinates"]) // 2]
    out = svc.simulate_fire(lon - 0.012, lat, wind_ms=10.0, wind_dir_deg=270.0,
                            horizon_min=300.0)
    assert out["burned_ha"] > 0
    assert out["contours"]["type"] == "FeatureCollection"
    assert all(f["properties"]["minutes"] > 0 for f in out["contours"]["features"])


@skip_no_data
def test_bundle_matches_service_when_present():
    """run_demo.py 生成的数据包必须和服务层现算的结果对得上。"""
    import json
    from corridor.api import CorridorService
    from corridor.config import WEB_DIR
    path = WEB_DIR / "data" / "bundle.json"
    if not path.exists():
        pytest.skip("先跑 python run_demo.py")
    bundle = json.loads(path.read_text(encoding="utf-8"))
    svc = CorridorService()
    assert len(bundle["spans"]) == svc.line_info()["tower_count"] - 1
    assert bundle["line"]["length_m"] == pytest.approx(svc.line_info()["length_m"], abs=0.2)
    for sp in bundle["spans"][:5]:
        p = svc.span_profile(sp["index"], temp_c=70.0)
        assert p["span_tag"] == sp["tag"]
        assert p["limit_m"] == sp["profile"]["limit_m"]
