"""火险推理：把训练好的模型落到网格与线路上。

两个输出：

* :func:`risk_raster`   给定日期的火点发生概率栅格，用于画热力图；
* :func:`corridor_risk` 按耐张段/档聚合的走廊风险清单，直接对应巡检与特护的调度粒度。

风险等级用分位数阈值而不是绝对概率，因为发生率随季节波动极大，
绝对阈值在雨季会全绿、在防火期会全红，对调度没有区分度。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..lrs import Chainage
from ..raster import Raster
from .features import FEATURES, NON_FUEL_CLASSES, StaticLayers, enrich_weather, sample_features

RISK_LEVELS = ["低", "较低", "中", "较高", "高"]


def risk_raster(model, layers: StaticLayers, chainage: Chainage, wx: pd.DataFrame,
                date, subsample: int = 4) -> Raster:
    """生成指定日期的火险概率栅格。

    subsample 用于抽稀网格加速推理，前端热力图不需要原始分辨率。
    """
    dem = layers.dem
    lon = dem.lon0 + np.arange(0, dem.shape[1], subsample) * dem.dlon
    lat = dem.lat0 - np.arange(0, dem.shape[0], subsample) * dem.dlat
    gx, gy = np.meshgrid(lon, lat)
    flat_lon, flat_lat = gx.ravel(), gy.ravel()
    dates = pd.Series([pd.Timestamp(date)] * flat_lon.size)
    x = sample_features(layers, chainage, enrich_weather(wx), flat_lon, flat_lat, dates)
    p = model.predict(x[FEATURES])
    p[np.isin(x["landcover"].to_numpy(), NON_FUEL_CLASSES)] = 0.0
    return Raster(p.reshape(gx.shape), lon[0], lat[0],
                  dem.dlon * subsample, dem.dlat * subsample)


def corridor_risk(risk: Raster, chainage: Chainage, buffer_m: float = 500.0,
                  step_m: float = 50.0, n_offset: int = 5) -> pd.DataFrame:
    """按档统计走廊缓冲区内的火险，返回逐档风险表。"""
    offsets = np.linspace(-buffer_m, buffer_m, n_offset)
    rows = []
    for i in range(chainage.lon.size - 1):
        s0, s1 = chainage.station[i], chainage.station[i + 1]
        s = np.arange(s0, s1 + 1e-6, step_m)
        vals = []
        for off in offsets:
            pts = [chainage.offset_point(float(v), float(off)) for v in s]
            vals.append(risk.sample(np.array([p[0] for p in pts]),
                                    np.array([p[1] for p in pts])))
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        rows.append({
            "span_index": i,
            "span_tag": f"{chainage.tower_ids[i]}-{chainage.tower_ids[i + 1]}",
            "from_station_m": round(float(s0), 1), "to_station_m": round(float(s1), 1),
            "risk_mean": round(float(np.mean(v)), 4) if v.size else 0.0,
            "risk_p90": round(float(np.percentile(v, 90)), 4) if v.size else 0.0,
        })
    df = pd.DataFrame(rows)
    df["level"] = grade(df["risk_p90"].to_numpy())
    return df


def grade(values: np.ndarray, quantiles=(0.2, 0.4, 0.6, 0.8)) -> list[str]:
    """按分位数把连续风险值映射到五级预警。"""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return []
    cuts = np.quantile(v, quantiles)
    idx = np.searchsorted(cuts, v, side="right")
    return [RISK_LEVELS[int(i)] for i in idx]
