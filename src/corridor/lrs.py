"""线性参考系统（LRS）：桩号 <-> 地理坐标双向映射，以及耐张段隔离与上下游追踪。

输电线路的业务语言是"塔号 + 档内距离"（例如 ``N023+156.4``），而空间数据的语言是经纬度。
本模块把两者打通：

* :meth:`Chainage.station_to_point`  桩号 -> 经纬度（正算）
* :meth:`Chainage.point_to_station`  经纬度 -> 桩号 + 垂距（反算，含最近投影点）
* :meth:`Chainage.tag_to_station`    ``N023+156.4`` -> 全线累计里程
* :meth:`LineTopology.isolate`       给定桩号，返回其所属耐张段（检修隔离区间）
* :meth:`LineTopology.trace`         沿线路上下游追踪 N 档，用于影响范围圈定

同样的模型换个词表就是管道的"里程桩 + 阀室隔离段"，实现完全复用。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .geoutils import LocalENU, geodesic_cumulative

_TAG_RE = re.compile(r"^\s*(?P<pre>[A-Za-z#]*)(?P<no>\d+)\s*\+\s*(?P<off>\d+(?:\.\d+)?)\s*$")


@dataclass
class Chainage:
    """一条线路的线性参考载体。

    Parameters
    ----------
    lon, lat : np.ndarray
        杆塔（或折线顶点）序列，必须按线路走向排序。
    tower_ids : list[str] | None
        与顶点一一对应的塔号，缺省用 ``N001`` 递增生成。
    """

    lon: np.ndarray
    lat: np.ndarray
    tower_ids: list[str] | None = None
    enu: LocalENU = field(init=False)
    x: np.ndarray = field(init=False)
    y: np.ndarray = field(init=False)
    station: np.ndarray = field(init=False)             # 各塔的全线累计里程 (m)

    def __post_init__(self) -> None:
        self.lon = np.asarray(self.lon, dtype=float)
        self.lat = np.asarray(self.lat, dtype=float)
        if self.lon.size < 2:
            raise ValueError("线路至少需要两个顶点")
        self.enu = LocalENU.from_points(self.lon, self.lat)
        self.x, self.y = self.enu.forward(self.lon, self.lat)
        self.station = geodesic_cumulative(self.lon, self.lat)
        if self.tower_ids is None:
            self.tower_ids = [f"N{i + 1:03d}" for i in range(self.lon.size)]
        elif len(self.tower_ids) != self.lon.size:
            raise ValueError("塔号数量与顶点数量不一致")

    # ------------------------------------------------------------------ 基本属性
    @property
    def length(self) -> float:
        """全线长度 (m)。"""
        return float(self.station[-1])

    @property
    def span_lengths(self) -> np.ndarray:
        """逐档水平档距 (m)。"""
        return np.diff(self.station)

    # ------------------------------------------------------------------ 正算
    def station_to_xy(self, s: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """里程 -> 平面坐标，档内按直线插值。"""
        s = np.clip(np.asarray(s, dtype=float), 0.0, self.length)
        i = np.clip(np.searchsorted(self.station, s, side="right") - 1, 0, self.lon.size - 2)
        seg = self.station[i + 1] - self.station[i]
        t = np.where(seg > 0, (s - self.station[i]) / np.where(seg > 0, seg, 1.0), 0.0)
        return self.x[i] + t * (self.x[i + 1] - self.x[i]), self.y[i] + t * (self.y[i + 1] - self.y[i])

    def station_to_point(self, s: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """里程 -> 经纬度。"""
        return self.enu.inverse(*self.station_to_xy(s))

    def offset_point(self, s: float, offset_m: float) -> tuple[float, float]:
        """在里程 s 处沿法向偏移 offset_m（右侧为正），返回经纬度。

        用于生成风偏后的导线平面位置、走廊边线等。
        """
        i = int(np.clip(np.searchsorted(self.station, s, side="right") - 1, 0, self.lon.size - 2))
        dx, dy = self.x[i + 1] - self.x[i], self.y[i + 1] - self.y[i]
        n = np.hypot(dx, dy) or 1.0
        px, py = self.station_to_xy(s)
        lon, lat = self.enu.inverse(px + offset_m * dy / n, py - offset_m * dx / n)
        return float(lon), float(lat)

    # ------------------------------------------------------------------ 反算
    def point_to_station(self, lon: float, lat: float) -> dict:
        """经纬度 -> 桩号。返回里程、垂距、投影点与所在档。

        对每一档做点到线段的投影，取垂距最小者；这与 PostGIS 的
        ``ST_LineLocatePoint`` 语义一致，但额外给出档号与带符号的偏距。
        """
        px, py = self.enu.forward(lon, lat)
        ax, ay = self.x[:-1], self.y[:-1]
        bx, by = self.x[1:], self.y[1:]
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        t = np.where(seg2 > 0, ((px - ax) * dx + (py - ay) * dy) / np.where(seg2 > 0, seg2, 1.0), 0.0)
        t = np.clip(t, 0.0, 1.0)
        qx, qy = ax + t * dx, ay + t * dy
        dist = np.hypot(px - qx, py - qy)
        i = int(np.argmin(dist))
        cross = dx[i] * (py - ay[i]) - dy[i] * (px - ax[i])  # 叉积定左右
        # 档内按比例插值到椭球里程，而不是用平面段长，避免长线路上的里程漂移
        s = float(self.station[i] + t[i] * (self.station[i + 1] - self.station[i]))
        q_lon, q_lat = self.enu.inverse(qx[i], qy[i])
        return {
            "station_m": s,
            "offset_m": float(-np.sign(cross) * dist[i]),   # 线路前进方向右侧为正
            "distance_m": float(dist[i]),
            "span_index": i,
            "span_tag": f"{self.tower_ids[i]}-{self.tower_ids[i + 1]}",
            "tag": self.station_to_tag(s),
            "snap_lon": float(q_lon),
            "snap_lat": float(q_lat),
        }

    # ------------------------------------------------------------------ 桩号文本
    def station_to_tag(self, s: float) -> str:
        """里程 -> ``N023+156.4`` 形式的桩号文本。"""
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.station, s, side="right") - 1, 0, self.lon.size - 2))
        return f"{self.tower_ids[i]}+{s - self.station[i]:.1f}"

    def tag_to_station(self, tag: str) -> float:
        """``N023+156.4`` -> 全线累计里程 (m)。"""
        m = _TAG_RE.match(tag)
        if not m:
            raise ValueError(f"无法解析桩号: {tag!r}，期望形如 'N023+156.4'")
        key = f"{m.group('pre') or 'N'}{int(m.group('no')):03d}"
        try:
            i = self.tower_ids.index(key)
        except ValueError as exc:
            raise ValueError(f"塔号 {key} 不在本线路上") from exc
        return float(self.station[i] + float(m.group("off")))


@dataclass
class LineTopology:
    """线路拓扑：耐张塔切分出的检修隔离段，以及上下游追踪。"""

    chainage: Chainage
    strain_towers: list[int]                            # 耐张塔在杆塔序列中的下标

    def __post_init__(self) -> None:
        n = self.chainage.lon.size
        pts = sorted({0, n - 1, *(int(i) for i in self.strain_towers)})
        self.sections = [(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]

    def isolate(self, station_m: float) -> dict:
        """返回给定里程所属的耐张段（停电检修的最小隔离单元）。"""
        s = float(np.clip(station_m, 0.0, self.chainage.length))
        for k, (a, b) in enumerate(self.sections):
            if self.chainage.station[a] <= s <= self.chainage.station[b]:
                return {
                    "section_index": k,
                    "from_tower": self.chainage.tower_ids[a],
                    "to_tower": self.chainage.tower_ids[b],
                    "from_station_m": float(self.chainage.station[a]),
                    "to_station_m": float(self.chainage.station[b]),
                    "span_count": b - a,
                }
        raise ValueError("里程超出线路范围")

    def trace(self, station_m: float, n_span: int = 2) -> dict:
        """以给定里程为中心，向上下游各追踪 n_span 档，返回受影响区间。"""
        ch = self.chainage
        i = int(np.clip(np.searchsorted(ch.station, station_m, side="right") - 1, 0, ch.lon.size - 2))
        a = max(0, i - n_span)
        b = min(ch.lon.size - 1, i + 1 + n_span)
        lon, lat = ch.lon[a:b + 1], ch.lat[a:b + 1]
        return {
            "upstream_tower": ch.tower_ids[a],
            "downstream_tower": ch.tower_ids[b],
            "from_station_m": float(ch.station[a]),
            "to_station_m": float(ch.station[b]),
            "geometry": {"type": "LineString",
                         "coordinates": [[float(u), float(v)] for u, v in zip(lon, lat)]},
        }
