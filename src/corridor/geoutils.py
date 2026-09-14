"""本地平面投影与折线量算工具。

走廊类应用的作用范围通常在 100 km 以内，直接用 WGS84 椭球在参考点处的曲率半径
做局部 ENU（东-北-天）线性化即可，几十公里内平面距离误差在分米量级，
既避免了 pyproj/UTM 分带的工程复杂度，也保证核心算法模块零地理依赖、可单测。

超出 ~150 km 或需要与 PostGIS 严格对齐时，请改用 ``corridor.db`` 中的 SQL 侧量算。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WGS84_A = 6378137.0                                     # 椭球长半轴 (m)
WGS84_F = 1.0 / 298.257223563                           # 扁率
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)                    # 第一偏心率平方


@dataclass(frozen=True)
class LocalENU:
    """以 (lat0, lon0) 为原点的局部东北平面坐标系。"""

    lat0: float                                         # 原点纬度 (deg)
    lon0: float                                         # 原点经度 (deg)

    @property
    def _radii(self) -> tuple[float, float]:
        """返回原点处的子午圈曲率半径 M 与卯酉圈曲率半径 N。"""
        s = np.sin(np.deg2rad(self.lat0))
        w = np.sqrt(1.0 - WGS84_E2 * s * s)
        m = WGS84_A * (1.0 - WGS84_E2) / w**3
        n = WGS84_A / w
        return float(m), float(n)

    @classmethod
    def from_points(cls, lon: np.ndarray, lat: np.ndarray) -> "LocalENU":
        """用一组点的质心建立坐标系原点。"""
        return cls(lat0=float(np.mean(lat)), lon0=float(np.mean(lon)))

    def forward(self, lon, lat):
        """经纬度 (deg) -> 平面坐标 (m)。"""
        m, n = self._radii
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        x = np.deg2rad(lon - self.lon0) * n * np.cos(np.deg2rad(self.lat0))
        y = np.deg2rad(lat - self.lat0) * m
        return x, y

    def inverse(self, x, y):
        """平面坐标 (m) -> 经纬度 (deg)。"""
        m, n = self._radii
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        lon = self.lon0 + np.rad2deg(x / (n * np.cos(np.deg2rad(self.lat0))))
        lat = self.lat0 + np.rad2deg(y / m)
        return lon, lat


def haversine_m(lon1, lat1, lon2, lat2) -> np.ndarray:
    """球面大圆距离 (m)，用于与投影结果互校。"""
    r = 6371008.8                                       # 平均地球半径 (m)
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dp = p2 - p1
    dl = np.deg2rad(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def polyline_length(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """返回平面折线各顶点的累计里程数组，首点为 0。"""
    seg = np.hypot(np.diff(x), np.diff(y))
    return np.concatenate([[0.0], np.cumsum(seg)])


def geodesic_segment_lengths(lon, lat) -> np.ndarray:
    """逐段椭球距离 (m)：按段中点纬度取曲率半径的中纬度公式。

    桩号是全线累加出来的，投影线性化那点相对误差累计几十公里后会变成十几米，
    对"某某塔 +156 米"这种业务语言是不可接受的，所以里程一律走这个公式，
    只有垂距、法向偏移这类局部量才用 :class:`LocalENU` 的平面坐标。
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    phim = np.deg2rad(0.5 * (lat[:-1] + lat[1:]))
    sn = np.sin(phim)
    w = np.sqrt(1.0 - WGS84_E2 * sn * sn)
    m = WGS84_A * (1.0 - WGS84_E2) / w**3               # 子午圈曲率半径
    n = WGS84_A / w                                     # 卯酉圈曲率半径
    return np.hypot(np.deg2rad(np.diff(lat)) * m,
                    np.deg2rad(np.diff(lon)) * n * np.cos(phim))


def geodesic_cumulative(lon, lat) -> np.ndarray:
    """折线各顶点的椭球累计里程，首点为 0。"""
    return np.concatenate([[0.0], np.cumsum(geodesic_segment_lengths(lon, lat))])


def bearing_deg(x0: float, y0: float, x1: float, y1: float) -> float:
    """平面坐标下由起点指向终点的方位角，正北为 0，顺时针为正。"""
    return float((np.rad2deg(np.arctan2(x1 - x0, y1 - y0)) + 360.0) % 360.0)
