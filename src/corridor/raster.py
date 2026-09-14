"""轻量栅格容器。

只支持"北向上、等经纬度间隔"的规则网格，这是 SRTM/Copernicus DEM、
Copernicus 土地覆盖等公开数据重采样后的常见形态，够用且零依赖。
若安装了 rasterio，:meth:`Raster.read` / :meth:`Raster.write` 会直接读写 GeoTIFF；
否则回退到 ``.npz``，保证在没有 GDAL 的环境里也能跑通全流程。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Raster:
    """等经纬度栅格。``data[0, 0]`` 位于西北角像元中心。"""

    data: np.ndarray                                    # (nrow, ncol)
    lon0: float                                         # 左上角像元中心经度
    lat0: float                                         # 左上角像元中心纬度
    dlon: float                                         # 经度方向像元大小 (deg, >0)
    dlat: float                                         # 纬度方向像元大小 (deg, >0, 向南递减)
    nodata: float = np.nan

    # ------------------------------------------------------------------ 基本信息
    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """返回 (west, south, east, north)，按像元中心。"""
        nrow, ncol = self.data.shape
        return (self.lon0, self.lat0 - (nrow - 1) * self.dlat,
                self.lon0 + (ncol - 1) * self.dlon, self.lat0)

    def cell_size_m(self) -> tuple[float, float]:
        """像元的东西/南北向实际尺寸 (m)，按中心纬度换算。"""
        lat_c = self.lat0 - 0.5 * (self.data.shape[0] - 1) * self.dlat
        return (self.dlon * 111320.0 * np.cos(np.deg2rad(lat_c)), self.dlat * 110540.0)

    def lonlat_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """返回与 data 同形的经度、纬度网格。"""
        nrow, ncol = self.data.shape
        lon = self.lon0 + np.arange(ncol) * self.dlon
        lat = self.lat0 - np.arange(nrow) * self.dlat
        return np.meshgrid(lon, lat)

    # ------------------------------------------------------------------ 采样
    def sample(self, lon, lat, method: str = "bilinear") -> np.ndarray:
        """在给定经纬度处采样，越界返回 nodata。"""
        lon = np.atleast_1d(np.asarray(lon, dtype=float))
        lat = np.atleast_1d(np.asarray(lat, dtype=float))
        col = (lon - self.lon0) / self.dlon
        row = (self.lat0 - lat) / self.dlat
        nrow, ncol = self.data.shape
        out = np.full(lon.shape, self.nodata, dtype=float)
        ok = (col >= 0) & (col <= ncol - 1) & (row >= 0) & (row <= nrow - 1)
        if not np.any(ok):
            return out
        if method == "nearest":
            out[ok] = self.data[np.rint(row[ok]).astype(int), np.rint(col[ok]).astype(int)]
            return out
        c0 = np.clip(np.floor(col[ok]).astype(int), 0, ncol - 2)
        r0 = np.clip(np.floor(row[ok]).astype(int), 0, nrow - 2)
        fc, fr = col[ok] - c0, row[ok] - r0
        d = self.data
        out[ok] = ((1 - fr) * ((1 - fc) * d[r0, c0] + fc * d[r0, c0 + 1])
                   + fr * ((1 - fc) * d[r0 + 1, c0] + fc * d[r0 + 1, c0 + 1]))
        return out

    def clip(self, west: float, south: float, east: float, north: float) -> "Raster":
        """按经纬度范围裁剪，返回新栅格。"""
        nrow, ncol = self.data.shape
        c0 = int(np.clip(np.floor((west - self.lon0) / self.dlon), 0, ncol - 1))
        c1 = int(np.clip(np.ceil((east - self.lon0) / self.dlon), 0, ncol - 1))
        r0 = int(np.clip(np.floor((self.lat0 - north) / self.dlat), 0, nrow - 1))
        r1 = int(np.clip(np.ceil((self.lat0 - south) / self.dlat), 0, nrow - 1))
        return Raster(self.data[r0:r1 + 1, c0:c1 + 1].copy(),
                      self.lon0 + c0 * self.dlon, self.lat0 - r0 * self.dlat,
                      self.dlon, self.dlat, self.nodata)

    # ------------------------------------------------------------------ 地形派生
    def slope_aspect(self) -> tuple[np.ndarray, np.ndarray]:
        """Horn 三阶有限差分法计算坡度 (deg) 与坡向 (deg, 正北为 0 顺时针)。"""
        z = self.data.astype(float)
        ew, ns = self.cell_size_m()
        p = np.pad(z, 1, mode="edge")
        dzdx = ((p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:])
                - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])) / (8.0 * ew)
        dzdy = ((p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:])
                - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])) / (8.0 * ns)
        slope = np.rad2deg(np.arctan(np.hypot(dzdx, dzdy)))
        aspect = (np.rad2deg(np.arctan2(-dzdx, dzdy)) + 360.0) % 360.0
        return slope, aspect

    def resample_to(self, dlon: float, dlat: float, method: str = "bilinear") -> "Raster":
        """重采样到指定像元大小，用于把不同来源的栅格对齐到同一张网格上。"""
        w, s_, e, n = self.bounds
        lon = np.arange(w, e + 1e-12, dlon)
        lat = np.arange(n, s_ - 1e-12, -dlat)
        gx, gy = np.meshgrid(lon, lat)
        data = self.sample(gx.ravel(), gy.ravel(), method=method).reshape(gx.shape)
        return Raster(data, lon[0], lat[0], dlon, dlat, self.nodata)

    def hillshade(self, azimuth_deg: float = 315.0, altitude_deg: float = 45.0,
                  z_factor: float = 1.5) -> np.ndarray:
        """标准山体阴影，取值 0~1，用作地图底图比直接渲染高程可读性好得多。"""
        slope, aspect = self.slope_aspect()
        sl = np.arctan(z_factor * np.tan(np.deg2rad(slope)))
        az = np.deg2rad(360.0 - azimuth_deg + 90.0)
        alt = np.deg2rad(altitude_deg)
        shade = (np.sin(alt) * np.cos(sl)
                 + np.cos(alt) * np.sin(sl) * np.cos(az - np.deg2rad(aspect)))
        return np.clip(shade, 0.0, 1.0)

    # ------------------------------------------------------------------ 读写
    def write(self, path: str | Path) -> Path:
        """写出栅格。扩展名为 .tif 且 rasterio 可用时写 GeoTIFF，否则写 .npz。"""
        path = Path(path)
        if path.suffix.lower() in {".tif", ".tiff"}:
            try:
                import rasterio
                from rasterio.transform import from_origin
            except ImportError:
                path = path.with_suffix(".npz")
            else:
                tr = from_origin(self.lon0 - self.dlon / 2, self.lat0 + self.dlat / 2,
                                 self.dlon, self.dlat)
                with rasterio.open(path, "w", driver="GTiff", height=self.data.shape[0],
                                   width=self.data.shape[1], count=1, dtype="float32",
                                   crs="EPSG:4326", transform=tr, nodata=self.nodata,
                                   compress="deflate") as dst:
                    dst.write(self.data.astype("float32"), 1)
                return path
        np.savez_compressed(path, data=self.data, meta=np.array(
            [self.lon0, self.lat0, self.dlon, self.dlat, self.nodata]))
        return path

    @classmethod
    def read(cls, path: str | Path) -> "Raster":
        """读取 GeoTIFF 或 .npz。"""
        path = Path(path)
        if path.suffix.lower() == ".npz":
            z = np.load(path)
            lon0, lat0, dlon, dlat, nodata = z["meta"]
            return cls(z["data"], lon0, lat0, dlon, dlat, nodata)
        import rasterio                                  # 仅 GeoTIFF 分支需要
        with rasterio.open(path) as src:
            data = src.read(1).astype(float)
            tr = src.transform
            nodata = src.nodata if src.nodata is not None else np.nan
            if src.nodata is not None:
                data[data == src.nodata] = np.nan
        return cls(data, tr.c + tr.a / 2, tr.f + tr.e / 2, abs(tr.a), abs(tr.e), nodata)
