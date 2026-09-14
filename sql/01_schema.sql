-- 时空底座：矢量（线路/杆塔/隐患）与时序（气象/火点/告警）共库
-- 执行：psql -f sql/01_schema.sql   或   python scripts/init_db.py

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE SCHEMA IF NOT EXISTS corridor;
SET search_path TO corridor, public;

-- ---------------------------------------------------------------- 矢量层
CREATE TABLE IF NOT EXISTS line (
    line_id      text PRIMARY KEY,
    name         text NOT NULL,
    voltage_kv   int  NOT NULL,
    conductor    text,                                   -- 导线型号，如 LGJ-300/40
    land_class   text DEFAULT 'ground',                  -- 对地距离限值取哪一类地面
    length_m     double precision,
    geom         geometry(LineString, 4326) NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_line_geom ON line USING gist (geom);

CREATE TABLE IF NOT EXISTS tower (
    tower_id         text,
    line_id          text REFERENCES line(line_id) ON DELETE CASCADE,
    seq              int  NOT NULL,                      -- 沿线路走向的顺序号，桩号的基准
    station_m        double precision,                   -- 全线累计里程，入库时算好
    ground_z         double precision,                   -- 塔基地面高程 (m)
    attach_height_m  double precision,                   -- 导线挂点相对塔基的高度 (m)
    is_strain        boolean DEFAULT false,              -- 是否耐张塔（检修隔离段的边界）
    geom             geometry(Point, 4326) NOT NULL,
    PRIMARY KEY (line_id, tower_id)
);
CREATE INDEX IF NOT EXISTS idx_tower_geom ON tower USING gist (geom);
CREATE INDEX IF NOT EXISTS idx_tower_seq  ON tower (line_id, seq);

CREATE TABLE IF NOT EXISTS hazard (
    hazard_id    text PRIMARY KEY,
    kind         text NOT NULL,                          -- tree / building / machine / road
    height_m     double precision,
    ground_z     double precision,
    survey_time  timestamptz DEFAULT now(),
    geom         geometry(Point, 4326) NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hazard_geom ON hazard USING gist (geom);

-- ---------------------------------------------------------------- 时序层
CREATE TABLE IF NOT EXISTS wx_obs (
    obs_time      timestamptz NOT NULL,
    station_id    text        NOT NULL,
    temp_c        real,
    rh_pct        real,
    wind_ms       real,
    wind_dir_deg  real,
    precip_mm     real,
    geom          geometry(Point, 4326)
);
SELECT create_hypertable('wx_obs', 'obs_time', if_not_exists => true);
CREATE INDEX IF NOT EXISTS idx_wx_station ON wx_obs (station_id, obs_time DESC);

CREATE TABLE IF NOT EXISTS fire_point (
    acq_time    timestamptz NOT NULL,
    satellite   text,
    instrument  text,
    brightness  real,
    frp         real,                                    -- 火辐射功率 (MW)
    confidence  text,
    daynight    char(1),
    geom        geometry(Point, 4326) NOT NULL
);
SELECT create_hypertable('fire_point', 'acq_time', if_not_exists => true);
CREATE INDEX IF NOT EXISTS idx_fire_geom ON fire_point USING gist (geom);

CREATE TABLE IF NOT EXISTS alarm (
    alarm_id    bigserial,
    alarm_time  timestamptz NOT NULL DEFAULT now(),
    line_id     text,
    alarm_type  text  NOT NULL,                          -- 净空不足 / 通道隐患 / 山火威胁
    level       text  NOT NULL,                          -- warning / major / critical
    station_m   double precision,
    tag         text,                                    -- 人读桩号，如 N018+268.6
    payload     jsonb,
    geom        geometry(Point, 4326),
    PRIMARY KEY (alarm_id, alarm_time)
);
SELECT create_hypertable('alarm', 'alarm_time', if_not_exists => true);
CREATE INDEX IF NOT EXISTS idx_alarm_geom ON alarm USING gist (geom);

-- ---------------------------------------------------------------- 连续聚合
-- TimescaleDB 的连续聚合：逐小时观测自动物化成逐日统计，火险特征直接查这张视图，
-- 不必每次训练都从原始表重算。
CREATE MATERIALIZED VIEW IF NOT EXISTS wx_daily
WITH (timescaledb.continuous) AS
SELECT time_bucket('1 day', obs_time) AS day,
       station_id,
       avg(temp_c)        AS temp_c,
       max(temp_c)        AS temp_max_c,
       avg(rh_pct)        AS rh_pct,
       min(rh_pct)        AS rh_min_pct,
       avg(wind_ms)       AS wind_ms,
       max(wind_ms)       AS wind_max_ms,
       sum(precip_mm)     AS precip_mm
FROM wx_obs
GROUP BY 1, 2
WITH NO DATA;

SELECT add_continuous_aggregate_policy('wx_daily',
       start_offset => INTERVAL '90 days',
       end_offset   => INTERVAL '1 hour',
       schedule_interval => INTERVAL '1 hour',
       if_not_exists => true);

-- 原始观测保留一年，之后只留日聚合，控制存储增长
SELECT add_retention_policy('wx_obs', INTERVAL '365 days', if_not_exists => true);
