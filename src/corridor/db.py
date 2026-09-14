"""数据库访问的最小封装。

只用 psycopg2，不引入 ORM：本项目的写入是批量 COPY 式的、读取是带 PostGIS 函数的原生 SQL，
ORM 在这两件事上都只会添乱。
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from .config import db_url


@contextmanager
def connect(autocommit: bool = False):
    """获取数据库连接。psycopg2 缺失时给出明确提示而不是堆栈。"""
    try:
        import psycopg2
    except ImportError as exc:                           # 只跑离线算法时不需要这个依赖
        raise RuntimeError("需要 psycopg2：pip install psycopg2-binary") from exc
    conn = psycopg2.connect(db_url())
    conn.autocommit = autocommit
    try:
        yield conn
    finally:
        conn.close()


def run_sql_file(path: str | Path) -> None:
    """执行一个 .sql 文件。建表脚本全部写成幂等的，可以反复执行。"""
    sql = Path(path).read_text(encoding="utf-8")
    with connect(autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(sql)


def fetch(sql: str, params: tuple = ()) -> list[dict]:
    """执行查询并返回字典列表。"""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def executemany(sql: str, rows: list[tuple], page_size: int = 5000) -> int:
    """批量写入，用 execute_values 而不是逐条 execute，量大时差一个数量级。"""
    from psycopg2.extras import execute_values
    if not rows:
        return 0
    with connect() as conn, conn.cursor() as cur:
        execute_values(cur, sql, rows, page_size=page_size)
        conn.commit()
        return len(rows)


def wkt_point(lon: float, lat: float) -> str:
    """经纬度转 EWKT，直接拼进 SQL 交给 PostGIS 解析。"""
    return f"SRID=4326;POINT({lon:.7f} {lat:.7f})"


def wkt_linestring(lon, lat) -> str:
    """顶点序列转 EWKT LineString。"""
    pts = ", ".join(f"{a:.7f} {b:.7f}" for a, b in zip(lon, lat))
    return f"SRID=4326;LINESTRING({pts})"
