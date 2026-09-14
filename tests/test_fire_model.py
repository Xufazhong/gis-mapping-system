"""火险模型的测试：验证特征工程的正确性与验证方案的可用性。

刻意不断言 AUC 达到某个数值——那取决于数据，不该由单测来锁死。
这里只检查"流程能跑通、特征算得对、空间分块真的把相邻样本分开了"。
"""

import numpy as np
import pandas as pd
import pytest

from corridor.fire.features import (DYNAMIC_FEATURES, FEATURES, StaticLayers, build_dataset,
                                    distance_to_line, enrich_weather, sample_features)
from corridor.fire.risk import RISK_LEVELS, grade
from corridor.lrs import Chainage
from corridor.raster import Raster

N = 61
CELL = 0.002


def layers() -> StaticLayers:
    rng = np.random.default_rng(0)
    dem = Raster(1500 + 300 * rng.random((N, N)), 102.0, 25.06, CELL, CELL)
    lc = Raster(rng.integers(1, 6, (N, N)).astype(float), 102.0, 25.06, CELL, CELL)
    return StaticLayers.build(dem, lc)


def chainage() -> Chainage:
    return Chainage(np.array([102.02, 102.06, 102.10]), np.array([24.98, 25.00, 25.02]))


def weather(days: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    d = pd.date_range("2022-01-01", periods=days, freq="D")
    return pd.DataFrame({
        "date": d, "temp_c": 15 + 8 * np.sin(np.arange(days) / 58.0),
        "rh_pct": np.clip(60 + rng.normal(0, 10, days), 15, 98),
        "wind_ms": np.abs(rng.normal(3, 1.5, days)),
        "wind_dir_deg": rng.uniform(0, 360, days),
        "precip_mm": np.where(rng.random(days) < 0.3, rng.gamma(1.5, 6, days), 0.0),
        "dry_days": 0,
    })


def test_enrich_weather_rolling_sums():
    """滚动降水与连旱天数的定义要对得上。"""
    wx = enrich_weather(weather(60))
    assert wx["precip_7d"].iloc[10] == pytest.approx(wx["precip_mm"].iloc[4:11].sum(), abs=0.01)
    assert wx["precip_30d"].iloc[40] == pytest.approx(wx["precip_mm"].iloc[11:41].sum(), abs=0.01)
    assert (wx["vpd_kpa"] >= 0).all()
    assert set(DYNAMIC_FEATURES).issubset(wx.columns)


def test_vpd_increases_with_temperature_and_dryness():
    wx = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=4),
                       "temp_c": [10.0, 30.0, 10.0, 30.0],
                       "rh_pct": [80.0, 80.0, 20.0, 20.0],
                       "wind_ms": 2.0, "wind_dir_deg": 0.0, "precip_mm": 0.0, "dry_days": 0})
    v = enrich_weather(wx)["vpd_kpa"].to_numpy()
    assert v[1] > v[0] and v[2] > v[0] and v[3] > max(v[1], v[2])


def test_distance_to_line_zero_on_line():
    ch = chainage()
    s = np.linspace(0, ch.length, 15)
    lon, lat = ch.station_to_point(s)
    assert np.max(distance_to_line(ch, lon, lat)) < 1e-3


def test_distance_to_line_matches_point_to_station():
    """批量实现与逐点实现必须一致。"""
    ch = chainage()
    rng = np.random.default_rng(3)
    lon = 102.0 + rng.random(20) * 0.12
    lat = 24.97 + rng.random(20) * 0.08
    batch = distance_to_line(ch, lon, lat)
    one = [ch.point_to_station(float(a), float(b))["distance_m"] for a, b in zip(lon, lat)]
    assert np.allclose(batch, one, atol=1e-6)


def test_sample_features_shape_and_columns():
    lay, ch, wx = layers(), chainage(), enrich_weather(weather())
    lon = np.array([102.03, 102.05, 102.07])
    lat = np.array([24.99, 25.00, 25.01])
    dates = pd.Series(pd.to_datetime(["2022-02-01", "2022-03-01", "2022-04-01"]))
    x = sample_features(lay, ch, wx, lon, lat, dates)
    assert list(x.columns) == FEATURES
    assert len(x) == 3
    assert x.notna().all().all()
    # 周期编码必须落在单位圆上
    assert np.allclose(x["doy_sin"] ** 2 + x["doy_cos"] ** 2, 1.0, atol=1e-9)


def test_build_dataset_labels_and_groups():
    lay, ch, wx = layers(), chainage(), weather()
    rng = np.random.default_rng(7)
    n = 300
    fires = pd.DataFrame({
        "acq_date": rng.choice(wx["date"].astype(str).to_numpy(), n),
        "longitude": 102.0 + rng.random(n) * 0.11,
        "latitude": 24.97 + rng.random(n) * 0.11,
    })
    x, y, groups, dates = build_dataset(fires, lay, ch, wx, neg_ratio=2)
    assert set(np.unique(y)) == {0, 1}
    assert 0.2 < y.mean() < 0.5
    assert len(x) == len(y) == len(groups) == len(dates)
    assert len(np.unique(groups)) > 1
    assert x[FEATURES].notna().all().all()


def test_build_dataset_excludes_non_fuel_negatives():
    """负样本不应落在水体或建设用地上。"""
    lay = layers()
    lay.landcover.data[:, :30] = 7.0                      # 左半边全是水
    ch, wx = chainage(), weather()
    rng = np.random.default_rng(11)
    fires = pd.DataFrame({"acq_date": rng.choice(wx["date"].astype(str).to_numpy(), 150),
                          "longitude": 102.08 + rng.random(150) * 0.03,
                          "latitude": 24.98 + rng.random(150) * 0.06})
    x, y, _, _ = build_dataset(fires, lay, ch, wx, neg_ratio=3)
    assert not ((y == 0) & x["landcover"].isin([6, 7])).any()


def test_grade_produces_five_levels():
    v = np.linspace(0, 1, 200)
    lv = grade(v)
    assert set(lv) == set(RISK_LEVELS)
    assert lv[0] == RISK_LEVELS[0] and lv[-1] == RISK_LEVELS[-1]
    assert grade(np.array([])) == []
