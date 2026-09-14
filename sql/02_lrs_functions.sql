-- 线性参考与走廊分析的 SQL 侧实现。
-- 与 Python 侧 corridor/lrs.py 是同一套语义的两个实现：Python 用于批量算法，
-- SQL 用于"一条 SQL 就能回答"的业务查询（前端点选、告警落图、隐患排查）。
-- tests/test_lrs.py 里有两者的一致性对拍思路说明。

SET search_path TO corridor, public;

-- ---------------------------------------------------------------- 工具
-- 自动判定几何所在的 UTM 分带 SRID，避免在 4326 上直接算长度（那是度不是米）
CREATE OR REPLACE FUNCTION utm_srid(g geometry) RETURNS int AS $$
    SELECT CASE WHEN ST_Y(ST_Centroid(g)) >= 0 THEN 32600 ELSE 32700 END
           + (floor((ST_X(ST_Centroid(g)) + 180) / 6)::int + 1);
$$ LANGUAGE sql IMMUTABLE STRICT;

-- 线路在米制坐标系下的几何，后续所有量算都基于它
CREATE OR REPLACE FUNCTION line_geom_m(p_line_id text) RETURNS geometry AS $$
    SELECT ST_Transform(geom, utm_srid(geom)) FROM line WHERE line_id = p_line_id;
$$ LANGUAGE sql STABLE STRICT;

CREATE OR REPLACE FUNCTION line_length_m(p_line_id text) RETURNS double precision AS $$
    SELECT ST_Length(line_geom_m(p_line_id));
$$ LANGUAGE sql STABLE STRICT;

-- ---------------------------------------------------------------- 正算：桩号 -> 坐标
CREATE OR REPLACE FUNCTION station_to_point(p_line_id text, p_station_m double precision)
RETURNS geometry(Point, 4326) AS $$
    SELECT ST_Transform(
             ST_LineInterpolatePoint(
               line_geom_m(p_line_id),
               LEAST(GREATEST(p_station_m / NULLIF(line_length_m(p_line_id), 0), 0), 1)),
             4326);
$$ LANGUAGE sql STABLE STRICT;

-- 里程 -> 人读桩号文本，如 N018+268.6
CREATE OR REPLACE FUNCTION station_to_tag(p_line_id text, p_station_m double precision)
RETURNS text AS $$
    SELECT t.tower_id || '+' || to_char(p_station_m - t.station_m, 'FM999999990.0')
    FROM tower t
    WHERE t.line_id = p_line_id AND t.station_m <= p_station_m
    ORDER BY t.station_m DESC
    LIMIT 1;
$$ LANGUAGE sql STABLE STRICT;

-- 人读桩号文本 -> 里程
CREATE OR REPLACE FUNCTION tag_to_station(p_line_id text, p_tag text)
RETURNS double precision AS $$
    SELECT t.station_m + split_part(p_tag, '+', 2)::double precision
    FROM tower t
    WHERE t.line_id = p_line_id AND t.tower_id = split_part(p_tag, '+', 1);
$$ LANGUAGE sql STABLE STRICT;

-- ---------------------------------------------------------------- 反算：坐标 -> 桩号
DROP TYPE IF EXISTS station_ref CASCADE;
CREATE TYPE station_ref AS (
    station_m   double precision,
    offset_m    double precision,      -- 到线路中心线的垂距
    tag         text,
    span_tag    text,                  -- 所在档，如 N018-N019
    snap_geom   geometry(Point, 4326)  -- 垂足
);

CREATE OR REPLACE FUNCTION point_to_station(p_line_id text, p_point geometry)
RETURNS station_ref AS $$
DECLARE
    g_m    geometry := line_geom_m(p_line_id);
    p_m    geometry := ST_Transform(ST_SetSRID(p_point, 4326), ST_SRID(g_m));
    frac   double precision := ST_LineLocatePoint(g_m, p_m);
    s      double precision := frac * ST_Length(g_m);
    r      station_ref;
BEGIN
    r.station_m := s;
    r.offset_m  := ST_Distance(g_m, p_m);
    r.tag       := station_to_tag(p_line_id, s);
    r.snap_geom := ST_Transform(ST_LineInterpolatePoint(g_m, frac), 4326);
    SELECT a.tower_id || '-' || b.tower_id INTO r.span_tag
    FROM tower a
    JOIN tower b ON b.line_id = a.line_id AND b.seq = a.seq + 1
    WHERE a.line_id = p_line_id AND a.station_m <= s AND b.station_m >= s
    LIMIT 1;
    RETURN r;
END;
$$ LANGUAGE plpgsql STABLE;

-- ---------------------------------------------------------------- 耐张段隔离
-- 给定里程，返回其所属耐张段（停电检修的最小隔离单元）。
-- 换成管道场景就是"给定里程返回所属阀室隔离段"，只是边界表从耐张塔换成阀室。
CREATE OR REPLACE FUNCTION isolate_section(p_line_id text, p_station_m double precision)
RETURNS TABLE (from_tower text, to_tower text,
               from_station_m double precision, to_station_m double precision,
               span_count int, geom geometry(LineString, 4326)) AS $$
WITH strain AS (
    SELECT tower_id, seq, station_m FROM tower
    WHERE line_id = p_line_id
      AND (is_strain OR seq = (SELECT min(seq) FROM tower WHERE line_id = p_line_id)
                     OR seq = (SELECT max(seq) FROM tower WHERE line_id = p_line_id))
    ORDER BY seq
), seg AS (
    SELECT tower_id AS from_tower, seq AS from_seq, station_m AS from_station_m,
           lead(tower_id)  OVER (ORDER BY seq) AS to_tower,
           lead(seq)       OVER (ORDER BY seq) AS to_seq,
           lead(station_m) OVER (ORDER BY seq) AS to_station_m
    FROM strain
)
SELECT s.from_tower, s.to_tower, s.from_station_m, s.to_station_m,
       (s.to_seq - s.from_seq)::int,
       ST_Transform(ST_LineSubstring(line_geom_m(p_line_id),
             s.from_station_m / line_length_m(p_line_id),
             s.to_station_m   / line_length_m(p_line_id)), 4326)
FROM seg s
WHERE s.to_tower IS NOT NULL
  AND p_station_m BETWEEN s.from_station_m AND s.to_station_m;
$$ LANGUAGE sql STABLE;

-- 上下游追踪：以给定里程为中心，向两侧各追 n 档，返回受影响区段
CREATE OR REPLACE FUNCTION trace_spans(p_line_id text, p_station_m double precision, p_n int)
RETURNS TABLE (from_tower text, to_tower text, geom geometry(LineString, 4326)) AS $$
WITH here AS (
    SELECT seq FROM tower
    WHERE line_id = p_line_id AND station_m <= p_station_m
    ORDER BY station_m DESC LIMIT 1
), bounds AS (
    SELECT greatest((SELECT seq FROM here) - p_n,
                    (SELECT min(seq) FROM tower WHERE line_id = p_line_id)) AS lo,
           least((SELECT seq FROM here) + p_n + 1,
                 (SELECT max(seq) FROM tower WHERE line_id = p_line_id)) AS hi
)
SELECT a.tower_id, b.tower_id,
       ST_Transform(ST_LineSubstring(line_geom_m(p_line_id),
             a.station_m / line_length_m(p_line_id),
             b.station_m / line_length_m(p_line_id)), 4326)
FROM bounds, tower a, tower b
WHERE a.line_id = p_line_id AND b.line_id = p_line_id
  AND a.seq = bounds.lo AND b.seq = bounds.hi;
$$ LANGUAGE sql STABLE;

-- ---------------------------------------------------------------- 走廊隐患排查
-- 动态缓冲区：不同电压等级的走廊宽度不同，缓冲半径随电压走
CREATE OR REPLACE FUNCTION corridor_width_m(p_voltage_kv int) RETURNS double precision AS $$
    SELECT CASE p_voltage_kv WHEN 110 THEN 10.0 WHEN 220 THEN 15.0
                             WHEN 330 THEN 20.0 WHEN 500 THEN 25.0 ELSE 15.0 END;
$$ LANGUAGE sql IMMUTABLE STRICT;

-- 找出落在走廊缓冲区内的隐患，按桩号排序，直接可作为巡检工单
CREATE OR REPLACE FUNCTION hazards_in_corridor(p_line_id text, p_extra_m double precision DEFAULT 20)
RETURNS TABLE (hazard_id text, kind text, height_m double precision,
               station_m double precision, tag text, offset_m double precision) AS $$
    SELECT h.hazard_id, h.kind, h.height_m,
           (point_to_station(p_line_id, h.geom)).station_m,
           (point_to_station(p_line_id, h.geom)).tag,
           (point_to_station(p_line_id, h.geom)).offset_m
    FROM hazard h, line l
    WHERE l.line_id = p_line_id
      AND ST_DWithin(h.geom::geography, l.geom::geography,
                     corridor_width_m(l.voltage_kv) + p_extra_m)
    ORDER BY 4;
$$ LANGUAGE sql STABLE;

-- 火点威胁查询：某时段内落在走廊 p_radius_m 内的火点，附带桩号
CREATE OR REPLACE FUNCTION fires_near_line(p_line_id text, p_from timestamptz,
                                           p_to timestamptz, p_radius_m double precision DEFAULT 5000)
RETURNS TABLE (acq_time timestamptz, frp real, distance_m double precision,
               station_m double precision, tag text) AS $$
    SELECT f.acq_time, f.frp,
           ST_Distance(f.geom::geography, l.geom::geography),
           (point_to_station(p_line_id, f.geom)).station_m,
           (point_to_station(p_line_id, f.geom)).tag
    FROM fire_point f, line l
    WHERE l.line_id = p_line_id
      AND f.acq_time >= p_from AND f.acq_time < p_to
      AND ST_DWithin(f.geom::geography, l.geom::geography, p_radius_m)
    ORDER BY 3;
$$ LANGUAGE sql STABLE;
