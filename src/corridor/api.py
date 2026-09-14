"""后端服务。

    uvicorn corridor.api:app --reload --app-dir src
    浏览器打开 http://127.0.0.1:8000

设计上把业务逻辑全放在 :class:`CorridorService` 里，FastAPI 路由只做参数解析与转发。
好处是服务层可以脱离 Web 框架单测（见 tests/test_service.py），
也方便以后换成命令行工具或定时任务复用同一套逻辑。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .catenary import (CONDUCTORS, WeatherCase, combined_load, conductor_line,
                       representative_span, safety_factor, self_weight_load,
                       solve_state_equation)
from .clearance import CLEARANCE_LIMITS, Hazard, check_span
from .config import CheckCases, DATA_PROCESSED, LineDesign, MODEL_DIR, WEB_DIR
from .fire.features import StaticLayers, enrich_weather
from .fire.risk import corridor_risk, risk_raster
from .fire.spread import impact_on_line, simulate
from .lrs import Chainage, LineTopology
from .raster import Raster


class CorridorService:
    """加载一次数据，之后所有查询都在内存里算。"""

    def __init__(self, data_dir: Path = DATA_PROCESSED, design: LineDesign | None = None):
        self.design = design or LineDesign()
        self.dem = Raster.read(data_dir / "dem.npz")
        self.landcover = Raster.read(data_dir / "landcover.npz")
        self.towers = pd.read_csv(data_dir / "line_towers.csv")
        self.hazards_df = pd.read_csv(data_dir / "hazards.csv")
        self.wx = enrich_weather(pd.read_csv(data_dir / "weather_daily.csv", parse_dates=["date"]))
        self.chainage = Chainage(self.towers["lon"].to_numpy(), self.towers["lat"].to_numpy(),
                                 self.towers["tower_id"].tolist())
        self.topology = LineTopology(self.chainage,
                                     [i for i, v in enumerate(self.towers["is_strain"]) if v])
        self.hazards = [Hazard(r.hazard_id, r.kind, r.lon, r.lat, r.ground_z, r.height_m)
                        for r in self.hazards_df.itertuples()]
        self.conductor = CONDUCTORS[self.design.conductor]
        self.gamma_ref = self_weight_load(self.conductor)
        self.sigma_ref = self.design.ref_tension_ratio * self.conductor.rts_stress_mpa
        self._layers: StaticLayers | None = None
        self._model = None

    # ------------------------------------------------------------------ 惰性资源
    @property
    def layers(self) -> StaticLayers:
        """静态图层算一次要几百毫秒，按需构建并缓存。"""
        if self._layers is None:
            self._layers = StaticLayers.build(self.dem, self.landcover)
        return self._layers

    @property
    def model(self):
        """火险模型；没训练过时返回 None，相关接口会给出明确提示。"""
        if self._model is None:
            path = MODEL_DIR / "fire_occurrence.pkl"
            if path.exists():
                from .fire.train import FireModel
                self._model = FireModel.load(path)
        return self._model

    # ------------------------------------------------------------------ 线路与 LRS
    def line_info(self) -> dict:
        ch = self.chainage
        return {
            "name": self.design.name, "voltage_kv": self.design.voltage_kv,
            "conductor": self.conductor.name, "length_m": round(ch.length, 1),
            "tower_count": int(ch.lon.size), "section_count": len(self.topology.sections),
            "span_min_m": round(float(ch.span_lengths.min()), 1),
            "span_max_m": round(float(ch.span_lengths.max()), 1),
            "representative_span_m": round(representative_span(ch.span_lengths), 1),
            "safety_factor": round(safety_factor(self.conductor, self.sigma_ref), 2),
            "coordinates": [[round(float(a), 6), round(float(b), 6)]
                            for a, b in zip(ch.lon, ch.lat)],
        }

    def station_to_point(self, station_m: float) -> dict:
        lon, lat = self.chainage.station_to_point(station_m)
        return {"station_m": round(float(station_m), 1),
                "tag": self.chainage.station_to_tag(station_m),
                "lon": round(float(lon), 6), "lat": round(float(lat), 6)}

    def point_to_station(self, lon: float, lat: float) -> dict:
        return self.chainage.point_to_station(lon, lat)

    def isolate(self, station_m: float) -> dict:
        return self.topology.isolate(station_m)

    def trace(self, station_m: float, n_span: int = 2) -> dict:
        return self.topology.trace(station_m, n_span)

    # ------------------------------------------------------------------ 净空
    def span_profile(self, span_index: int, temp_c: float = 40.0, wind_ms: float = 0.0,
                     ice_mm: float = 0.0) -> dict:
        """给定工况返回一档的平断面数据，供前端画剖面图。"""
        ch = self.chainage
        if not 0 <= span_index < ch.lon.size - 1:
            raise IndexError("档序号越界")
        s0, s1 = ch.station[span_index], ch.station[span_index + 1]
        span_m = float(s1 - s0)
        case = WeatherCase("自定义", temp_c=temp_c, wind_ms=wind_ms, ice_mm=ice_mm)
        gv, gh, gamma = combined_load(self.conductor, case)
        a, b = self._section_bounds(span_index)
        rep = representative_span(ch.span_lengths[a:b])
        sigma = solve_state_equation(self.conductor, rep, self.sigma_ref, self.gamma_ref,
                                     self.design.ref_temp_c, gamma, temp_c)

        h = self.towers["attach_height_m"].to_numpy()
        z_base = self.dem.sample(ch.lon[span_index:span_index + 2], ch.lat[span_index:span_index + 2])
        line = conductor_line(span_m, float(z_base[0]) + h[span_index],
                              float(z_base[1]) + h[span_index + 1], sigma, gv, gh, n=101)
        pts = [ch.offset_point(float(s0 + s), float(off)) for s, off in zip(line["s"], line["y"])]
        z_ground = self.dem.sample(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        limit = CLEARANCE_LIMITS[self.design.voltage_kv][self.design.land_class]
        gap = line["z"] - z_ground
        k = int(np.nanargmin(gap))
        return {
            "span_index": span_index,
            "span_tag": f"{ch.tower_ids[span_index]}-{ch.tower_ids[span_index + 1]}",
            "span_m": round(span_m, 1), "representative_span_m": round(rep, 1),
            "sigma_mpa": round(sigma, 2),
            "safety_factor": round(safety_factor(self.conductor, sigma), 2),
            "sag_m": round(line["sag"], 2), "swing_deg": round(line["swing_deg"], 1),
            "limit_m": limit,
            "min_clearance_m": round(float(gap[k]), 2),
            "min_at_m": round(float(line["s"][k]), 1),
            "margin_m": round(float(gap[k]) - limit, 2),
            "s": [round(float(v), 1) for v in line["s"]],
            "z_conductor": [round(float(v), 2) for v in line["z"]],
            "z_ground": [round(float(v), 2) for v in z_ground],
        }

    def _section_bounds(self, span_index: int) -> tuple[int, int]:
        """返回该档所属耐张段的起止塔下标。"""
        for a, b in self.topology.sections:
            if a <= span_index < b:
                return a, b
        return 0, self.chainage.lon.size - 1

    def scan(self, cases: list[WeatherCase] | None = None) -> list[dict]:
        """全线逐档扫描，返回可直接序列化的结果。"""
        cases = cases or CheckCases().cases
        ch, out = self.chainage, []
        h = self.towers["attach_height_m"].to_numpy()
        for i in range(ch.lon.size - 1):
            a, b = self._section_bounds(i)
            rep = representative_span(ch.span_lengths[a:b])
            rs = [check_span(ch, self.dem, i, self.conductor, self.design.voltage_kv, h,
                             self.sigma_ref, self.gamma_ref, self.design.ref_temp_c, c,
                             self.hazards, self.design.land_class, rep_span_m=rep)
                  for c in cases]
            r = min(rs, key=lambda x: x.margin_m)
            out.append({"span_index": i,
                        "span_tag": f"{ch.tower_ids[i]}-{ch.tower_ids[i + 1]}",
                        "case": r.case_name, "level": r.level, "sag_m": r.sag_m,
                        "swing_deg": r.swing_deg, "clearance_m": r.min_ground_clearance,
                        "limit_m": r.limit_m, "margin_m": r.margin_m,
                        "hazards": r.hazard_alarms})
        return out

    # ------------------------------------------------------------------ 火险
    def daily_weather(self, date: str) -> dict:
        row = self.wx.loc[self.wx["date"] == pd.Timestamp(date)]
        if row.empty:
            raise KeyError(f"没有 {date} 的气象数据")
        r = row.iloc[0]
        return {k: (float(r[k]) if k != "date" else str(r[k].date())) for k in
                ["date", "temp_c", "rh_pct", "wind_ms", "wind_dir_deg", "precip_mm",
                 "dry_days", "vpd_kpa", "fwi_lite"]}

    def risk(self, date: str, subsample: int = 4) -> dict:
        """指定日期的走廊分段火险。"""
        if self.model is None:
            raise RuntimeError("尚未训练火险模型，请先执行 python run_demo.py")
        raster = risk_raster(self.model, self.layers, self.chainage, self.wx, date,
                             subsample=subsample)
        df = corridor_risk(raster, self.chainage)
        return {"date": str(pd.Timestamp(date).date()),
                "weather": self.daily_weather(date),
                "spans": df.to_dict("records")}

    def simulate_fire(self, lon: float, lat: float, wind_ms: float, wind_dir_deg: float,
                      horizon_min: float = 480.0, moisture_factor: float = 1.0) -> dict:
        res = simulate(self.dem, self.landcover, lon, lat, wind_ms, wind_dir_deg,
                       horizon_min=horizon_min, moisture_factor=moisture_factor)
        return {"ignition": [round(lon, 6), round(lat, 6)],
                "wind_ms": wind_ms, "wind_dir_deg": wind_dir_deg,
                "horizon_min": horizon_min, "burned_ha": res.burned_area_ha,
                "impact": impact_on_line(res, self.chainage),
                "contours": res.contour_geojson()}


@lru_cache(maxsize=1)
def get_service() -> CorridorService:
    """进程内单例，避免每个请求都重新读栅格。"""
    return CorridorService()


# ---------------------------------------------------------------------- Web 层
def create_app():
    """构建 FastAPI 应用。放在函数里，方便没装 fastapi 时也能 import 本模块。"""
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    api = FastAPI(title="输电走廊净空与山火预警原型", version="0.1.0")

    class FireRequest(BaseModel):
        lon: float
        lat: float
        wind_ms: float = 6.0
        wind_dir_deg: float = 270.0
        horizon_min: float = 480.0
        moisture_factor: float = 1.0

    def guard(fn, *a, **kw):
        """把服务层异常翻译成 HTTP 错误，避免 500 掩盖真实原因。"""
        try:
            return fn(*a, **kw)
        except (KeyError, IndexError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @api.get("/api/line")
    def line():
        return get_service().line_info()

    @api.get("/api/lrs/forward")
    def lrs_forward(station_m: float = Query(..., ge=0)):
        return guard(get_service().station_to_point, station_m)

    @api.get("/api/lrs/inverse")
    def lrs_inverse(lon: float, lat: float):
        return guard(get_service().point_to_station, lon, lat)

    @api.get("/api/lrs/isolate")
    def lrs_isolate(station_m: float):
        return guard(get_service().isolate, station_m)

    @api.get("/api/lrs/trace")
    def lrs_trace(station_m: float, n_span: int = 2):
        return guard(get_service().trace, station_m, n_span)

    @api.get("/api/span/{span_index}/profile")
    def span_profile(span_index: int, temp_c: float = 40.0, wind_ms: float = 0.0,
                     ice_mm: float = 0.0):
        return guard(get_service().span_profile, span_index, temp_c, wind_ms, ice_mm)

    @api.get("/api/scan")
    def scan():
        return get_service().scan()

    @api.get("/api/fire/risk")
    def fire_risk(date: str):
        return guard(get_service().risk, date)

    @api.post("/api/fire/simulate")
    def fire_simulate(req: FireRequest):
        return guard(get_service().simulate_fire, req.lon, req.lat, req.wind_ms,
                     req.wind_dir_deg, req.horizon_min, req.moisture_factor)

    @api.get("/api/bundle")
    def bundle():
        """run_demo.py 预生成的数据包，前端首屏一次拉完，避免十几个并发请求。"""
        path = WEB_DIR / "data" / "bundle.json"
        if not path.exists():
            raise HTTPException(status_code=409, detail="请先执行 python run_demo.py 生成数据包")
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    @api.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    if (WEB_DIR / "data").exists():
        api.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    return api


try:                                                     # 没装 fastapi 时仍可 import 服务层
    app = create_app()
except ImportError:                                      # pragma: no cover - 取决于运行环境
    app = None
