"""全局配置。

数据库连接信息从环境变量读取，其余参数集中在这里，避免散落在脚本各处。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .catenary import WeatherCase

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
WEB_DIR = ROOT / "web"

# 研究区（滇中），下载脚本与演示数据共用
AOI = (102.40, 24.85, 103.05, 25.35)                     # west, south, east, north


@dataclass
class LineDesign:
    """被校验线路的设计参数。"""

    name: str = "220kV 演示线路"
    voltage_kv: int = 220
    conductor: str = "LGJ-300/40"
    # 控制工况：年平均气温、无风无冰，初始张力取瞬时破坏应力的 22%（安全系数约 4.5）
    ref_temp_c: float = 15.0
    ref_tension_ratio: float = 0.22
    land_class: str = "ground"


@dataclass
class CheckCases:
    """净空校验用的气象工况集合。"""

    cases: list[WeatherCase] = field(default_factory=lambda: [
        WeatherCase("最高气温", temp_c=40.0),
        WeatherCase("覆冰", temp_c=-5.0, wind_ms=10.0, ice_mm=10.0),
        WeatherCase("最大风", temp_c=10.0, wind_ms=25.0),
        WeatherCase("山火烘烤", temp_c=70.0),             # 火场下方导线温升导致弧垂显著增大
    ])


def db_url() -> str:
    """从环境变量拼装 PostgreSQL 连接串。"""
    return (f"postgresql://{os.getenv('PGUSER', 'corridor')}:"
            f"{os.getenv('PGPASSWORD', 'corridor')}@"
            f"{os.getenv('PGHOST', 'localhost')}:{os.getenv('PGPORT', '5432')}/"
            f"{os.getenv('PGDATABASE', 'corridor')}")


FIRMS_MAP_KEY = os.getenv("FIRMS_MAP_KEY", "18ea1380630c04245edc05e628f62f39")           # NASA FIRMS 免费申请
OPENTOPO_API_KEY = os.getenv("OPENTOPOGRAPHY_API_KEY", "74e06c889c628c6032bd0444d978e412")
