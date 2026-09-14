"""山火发生概率模型的样本构建与特征工程。

正样本取历史火点，负样本在同一时空域内随机抽取"当日未发生火点"的位置。
负样本抽样有两个必须处理的坑，否则模型指标会虚高：

1. **空间缓冲**：负样本不能落在当日正样本附近（默认 1.5 km 内剔除），
   否则同一场火的边缘像元会被当成负例；
2. **时间配平**：负样本的日期分布必须与正样本一致地覆盖全年，
   若只在火点当天抽负样本，模型会退化成"背下哪天是防火期"。

特征分三组：地形与可燃物（静态）、气象与干旱（动态）、时间周期编码。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..lrs import Chainage
from ..raster import Raster

# 参与建模的可燃物类别，水体与建设用地不产生林火，直接剔除
NON_FUEL_CLASSES = (6, 7)

STATIC_FEATURES = ["elev_m", "slope_deg", "aspect_sin", "aspect_cos", "landcover",
                   "dist_to_line_m", "tpi_m"]
DYNAMIC_FEATURES = ["temp_c", "rh_pct", "wind_ms", "precip_mm", "dry_days",
                    "precip_7d", "precip_30d", "temp_max_7d", "vpd_kpa", "fwi_lite"]
TIME_FEATURES = ["doy_sin", "doy_cos"]
FEATURES = STATIC_FEATURES + DYNAMIC_FEATURES + TIME_FEATURES
CATEGORICAL = ["landcover"]


@dataclass
class StaticLayers:
    """预先算好的静态图层，避免逐样本重复计算。"""

    dem: Raster
    landcover: Raster
    slope: Raster
    aspect: Raster
    tpi: Raster                                          # 地形位置指数，正值为山脊

    @classmethod
    def build(cls, dem: Raster, landcover: Raster, tpi_window: int = 9) -> "StaticLayers":
        slope, aspect = dem.slope_aspect()
        k = tpi_window
        pad = np.pad(dem.data, k // 2, mode="edge")
        cum = np.cumsum(np.cumsum(pad, axis=0), axis=1)
        cum = np.pad(cum, ((1, 0), (1, 0)))
        nrow, ncol = dem.data.shape
        box = (cum[k:k + nrow, k:k + ncol] - cum[0:nrow, k:k + ncol]
               - cum[k:k + nrow, 0:ncol] + cum[0:nrow, 0:ncol]) / (k * k)
        tpi = dem.data - box
        mk = lambda a: Raster(a, dem.lon0, dem.lat0, dem.dlon, dem.dlat)   # noqa: E731
        return cls(dem, landcover, mk(slope), mk(aspect), mk(tpi))


def distance_to_line(chainage: Chainage, lon, lat) -> np.ndarray:
    """批量计算点到线路的最短平面距离 (m)。"""
    px, py = chainage.enu.forward(np.asarray(lon), np.asarray(lat))
    ax, ay = chainage.x[:-1][None, :], chainage.y[:-1][None, :]
    dx = (chainage.x[1:] - chainage.x[:-1])[None, :]
    dy = (chainage.y[1:] - chainage.y[:-1])[None, :]
    seg2 = dx * dx + dy * dy
    t = np.clip(((px[:, None] - ax) * dx + (py[:, None] - ay) * dy) / np.maximum(seg2, 1e-9), 0, 1)
    return np.min(np.hypot(px[:, None] - (ax + t * dx), py[:, None] - (ay + t * dy)), axis=1)


def enrich_weather(wx: pd.DataFrame) -> pd.DataFrame:
    """给逐日气象加上滚动干旱指标与简化火险指数。"""
    df = wx.sort_values("date").copy()
    df["precip_7d"] = df["precip_mm"].rolling(7, min_periods=1).sum().round(2)
    df["precip_30d"] = df["precip_mm"].rolling(30, min_periods=1).sum().round(2)
    df["temp_max_7d"] = df["temp_c"].rolling(7, min_periods=1).max().round(2)
    es = 0.6108 * np.exp(17.27 * df["temp_c"] / (df["temp_c"] + 237.3))   # 饱和水汽压 (kPa)
    df["vpd_kpa"] = (es * (1 - df["rh_pct"] / 100.0)).round(3)            # 水汽压差
    # 简化火险指数：高温低湿大风叠加连旱，量纲无意义，仅作单调风险度量
    df["fwi_lite"] = (0.35 * df["vpd_kpa"] * 10 + 0.25 * df["wind_ms"]
                      + 0.40 * np.minimum(df["dry_days"], 40) / 4.0).round(3)
    return df


def sample_features(layers: StaticLayers, chainage: Chainage, wx: pd.DataFrame,
                    lon: np.ndarray, lat: np.ndarray, dates: pd.Series) -> pd.DataFrame:
    """给定时空点，装配完整特征表。"""
    aspect = layers.aspect.sample(lon, lat)
    feat = pd.DataFrame({
        "elev_m": layers.dem.sample(lon, lat),
        "slope_deg": layers.slope.sample(lon, lat),
        "aspect_sin": np.sin(np.deg2rad(aspect)),
        "aspect_cos": np.cos(np.deg2rad(aspect)),
        "landcover": np.nan_to_num(layers.landcover.sample(lon, lat, method="nearest"),
                                   nan=0.0).astype(int),
        "dist_to_line_m": distance_to_line(chainage, lon, lat),
        "tpi_m": layers.tpi.sample(lon, lat),
    })
    wx_idx = wx.set_index(pd.to_datetime(wx["date"]).dt.normalize())
    d = pd.to_datetime(pd.Series(dates).to_numpy()).normalize()
    for col in DYNAMIC_FEATURES:
        feat[col] = wx_idx[col].reindex(d).to_numpy()
    doy = d.dayofyear.to_numpy()
    feat["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feat["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return feat


def build_dataset(fires: pd.DataFrame, layers: StaticLayers, chainage: Chainage,
                  wx: pd.DataFrame, neg_ratio: int = 3, exclude_radius_m: float = 1500.0,
                  block_deg: float = 0.05, seed: int = 42,
                  date_sampling: str = "uniform") -> tuple[pd.DataFrame, np.ndarray,
                                                           np.ndarray, pd.Series]:
    """构建训练集。

    Parameters
    ----------
    date_sampling : {"uniform", "match_positive"}
        负样本日期的抽法，直接决定模型回答的是哪个问题：

        * ``uniform``        全时段均匀抽样，模型同时学"何时"与"何处"，
          用于日常火险预报（默认）；
        * ``match_positive`` 日期分布与正样本一致，气象季节性被人为抹平，
          模型只学"何处"，用于绘制与天气无关的静态易燃底图。

    Returns
    -------
    X, y, groups, dates
        ``groups`` 为空间分块编号，供 GroupKFold 做空间交叉验证。
    """
    rng = np.random.default_rng(seed)
    wx = enrich_weather(wx)
    fires = fires.copy()
    fires["date"] = pd.to_datetime(fires["acq_date"]).dt.normalize()

    lon_g, lat_g = layers.dem.lonlat_grid()
    fuel_mask = ~np.isin(layers.landcover.data.astype(int), NON_FUEL_CLASSES)
    # 对齐网格尺寸，消除 DEM 与土地覆盖因采样产生的 1 像素偏差
    if fuel_mask.shape != lon_g.shape:
        fuel_mask = fuel_mask[:lon_g.shape[0], :lon_g.shape[1]]

    cand_lon, cand_lat = lon_g[fuel_mask], lat_g[fuel_mask]

    n_neg = int(len(fires) * neg_ratio)
    pick = rng.integers(0, cand_lon.size, n_neg)
    neg_lon = cand_lon[pick] + rng.normal(0, layers.dem.dlon / 2, n_neg)
    neg_lat = cand_lat[pick] + rng.normal(0, layers.dem.dlat / 2, n_neg)
    if date_sampling == "match_positive":
        neg_date = pd.to_datetime(rng.choice(fires["date"].to_numpy(), size=n_neg))
    else:
        all_days = pd.to_datetime(wx["date"]).dt.normalize().to_numpy()
        neg_date = pd.to_datetime(rng.choice(all_days, size=n_neg))

    # 抖动可能把点推到相邻像元，落回水体或建设用地上，必须按最终位置再判一次
    keep = ~np.isin(np.nan_to_num(layers.landcover.sample(neg_lon, neg_lat, method="nearest"),
                                  nan=0.0).astype(int), NON_FUEL_CLASSES)
    # 再剔除与当日火点过近的负样本
    by_day = {d: g[["longitude", "latitude"]].to_numpy() for d, g in fires.groupby("date")}
    deg = exclude_radius_m / 111000.0
    for i in range(n_neg):
        if not keep[i]:
            continue
        pts = by_day.get(neg_date[i])
        if pts is None:
            continue
        dlon = (pts[:, 0] - neg_lon[i]) * np.cos(np.deg2rad(neg_lat[i]))
        if np.any(np.hypot(dlon, pts[:, 1] - neg_lat[i]) < deg):
            keep[i] = False
    neg_lon, neg_lat, neg_date = neg_lon[keep], neg_lat[keep], neg_date[keep]

    lon = np.concatenate([fires["longitude"].to_numpy(), neg_lon])
    lat = np.concatenate([fires["latitude"].to_numpy(), neg_lat])
    dates = pd.Series(np.concatenate([fires["date"].to_numpy(), neg_date.to_numpy()]))
    y = np.concatenate([np.ones(len(fires), dtype=int), np.zeros(neg_lon.size, dtype=int)])

    x = sample_features(layers, chainage, wx, lon, lat, dates)
    x = x.assign(lon=lon, lat=lat)
    groups = ((lat // block_deg).astype(int) * 100000 + (lon // block_deg).astype(int))
    ok = x[FEATURES].notna().all(axis=1).to_numpy()
    return x[ok].reset_index(drop=True), y[ok], groups[ok], dates[ok].reset_index(drop=True)
