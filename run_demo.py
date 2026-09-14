"""一条命令跑通全链路，不需要数据库、不需要网络。

    python scripts/make_demo_data.py      # 先生成（或用 download_*.py 换成真实数据）
    python run_demo.py

产出：
    outputs/01_span_profile.png      单档平断面：地形、导线线形、净空裕度
    outputs/02_line_clearance.png    全线逐档净空裕度与告警等级
    outputs/03_fire_model.png        三套验证方案对比与特征重要性
    outputs/04_fire_spread.png       火蔓延到达时间与线路受威胁区段
    outputs/alarms.csv               告警清单
    web/data/bundle.json             前端一次性加载的数据包
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

plt.rcParams["font.sans-serif"] = ["DengXian", "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["figure.dpi"] = 130

from corridor.catenary import (CONDUCTORS, combined_load, conductor_line,      # noqa: E402
                               representative_span, safety_factor, self_weight_load,
                               solve_state_equation)
from corridor.clearance import CLEARANCE_LIMITS, Hazard, scan_line           # noqa: E402
from corridor.config import CheckCases, LineDesign, OUTPUT_DIR, DATA_PROCESSED, MODEL_DIR, WEB_DIR
from corridor.fire.features import StaticLayers, build_dataset, enrich_weather  # noqa: E402
from corridor.fire.risk import corridor_risk, risk_raster                    # noqa: E402
from corridor.fire.spread import impact_on_line, simulate                    # noqa: E402
from corridor.fire.train import feature_importance, train_final              # noqa: E4 02
from corridor.api import CorridorService                                     # noqa: E402
from corridor.lrs import Chainage, LineTopology                              # noqa: E402
from corridor.raster import Raster                                           # noqa: E402

LEVEL_COLOR = {"normal": "#3f9d6d", "warning": "#e0a63c", "major": "#e2703a", "critical": "#c8402f"}


def load_inputs():
    """读入处理好的数据。"""
    d = DATA_PROCESSED
    dem = Raster.read(d / "dem.npz")
    lc = Raster.read(d / "landcover.npz")
    towers = pd.read_csv(d / "line_towers.csv")
    hazards = pd.read_csv(d / "hazards.csv")
    wx = pd.read_csv(d / "weather_daily.csv", parse_dates=["date"])
    fires = pd.read_csv(d / "fire_points.csv")
    ch = Chainage(towers["lon"].to_numpy(), towers["lat"].to_numpy(), towers["tower_id"].tolist())
    return dem, lc, towers, hazards, wx, fires, ch


# ---------------------------------------------------------------- 1. 净空校验
def step_clearance(dem, towers, hazards, ch, topo, design: LineDesign):
    cond = CONDUCTORS[design.conductor]
    gamma_ref = self_weight_load(cond)
    sigma_ref = design.ref_tension_ratio * cond.rts_stress_mpa
    l_rep = representative_span(ch.span_lengths)
    print(f"  导线 {cond.name}  代表档距 {l_rep:.0f} m  控制应力 {sigma_ref:.1f} MPa "
          f"(K={safety_factor(cond, sigma_ref):.2f})")

    hz = [Hazard(r.hazard_id, r.kind, r.lon, r.lat, r.ground_z, r.height_m)
          for r in hazards.itertuples()]
    results = scan_line(ch, dem, cond, design.voltage_kv, towers["attach_height_m"].to_numpy(),
                        sigma_ref, gamma_ref, design.ref_temp_c, CheckCases().cases, hz,
                        sections=topo.sections)
    return cond, gamma_ref, sigma_ref, results


def plot_span_profile(dem, towers, ch, cond, sigma_ref, gamma_ref, design, span_index, path):
    """画单档平断面图：地面线、导线线形、净空裕度。"""
    s0, s1 = ch.station[span_index], ch.station[span_index + 1]
    span_m = float(s1 - s0)
    z_base = dem.sample(ch.lon[span_index:span_index + 2], ch.lat[span_index:span_index + 2])
    h = towers["attach_height_m"].to_numpy()
    z_l, z_r = float(z_base[0]) + h[span_index], float(z_base[1]) + h[span_index + 1]

    s_axis = np.linspace(0, span_m, 201)
    lon_s, lat_s = ch.station_to_point(s0 + s_axis)
    z_ground = dem.sample(lon_s, lat_s)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9.6, 6.6), height_ratios=[3, 1.5], sharex=True)
    limit = CLEARANCE_LIMITS[design.voltage_kv][design.land_class]
    ax.fill_between(s_axis, z_ground.min() - 15, z_ground, color="#cdbca4", zorder=1)
    ax.plot(s_axis, z_ground, color="#6b5b45", lw=1.3, label="地面线", zorder=2)
    for case, color in zip(CheckCases().cases, ["#2f6f9f", "#5aa9c9", "#7a5aa8", "#c8402f"]):
        gv, gh, gamma = combined_load(cond, case)
        sigma = solve_state_equation(cond, span_m, sigma_ref, gamma_ref,
                                     design.ref_temp_c, gamma, case.temp_c)
        line = conductor_line(span_m, z_l, z_r, sigma, gv, gh, n=201)
        ax.plot(line["s"], line["z"], lw=1.7, color=color, zorder=3,
                label=f"{case.name}  $f$={line['sag']:.1f} m")
        gap = line["z"] - z_ground
        ax2.plot(s_axis, gap - limit, color=color, lw=1.5)
        k = int(np.argmin(gap))
        if case.name == CheckCases().cases[-1].name:
            ax2.plot(s_axis[k], gap[k] - limit, "o", ms=5, color=color)
            ax2.annotate(f"最小净空 {gap[k]:.2f} m", (s_axis[k], gap[k] - limit),
                         textcoords="offset points", xytext=(8, 8), fontsize=8.5, color=color)
    for xt, zt, hh in ((0.0, z_base[0], h[span_index]), (span_m, z_base[1], h[span_index + 1])):
        ax.plot([xt, xt], [zt, zt + hh], color="#2b2b2b", lw=3.0, solid_capstyle="butt", zorder=4)
    ax.set_xlim(-0.04 * span_m, 1.04 * span_m)
    ax.set_ylabel("高程 / m")
    ax.set_title(f"{design.name}  {ch.tower_ids[span_index]}–{ch.tower_ids[span_index + 1]} "
                 f"档平断面（档距 {span_m:.0f} m，塔高 {h[span_index]:.0f}/{h[span_index + 1]:.0f} m）")
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax.grid(alpha=0.22)

    ax2.axhline(0, color="#c8402f", lw=1.1, ls="--")
    ax2.set_xlabel("档内水平距离 / m")
    ax2.set_ylabel("净空裕度 / m")
    ax2.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_line_clearance(results, ch, path):
    """全线逐档最不利净空裕度。"""
    margins = [r.margin_m for r in results]
    colors = [LEVEL_COLOR[r.level] for r in results]
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.bar(range(len(margins)), margins, color=colors, width=0.82)
    ax.axhline(0, color="#333", lw=1.0)
    ax.set_xlabel("档序号")
    ax.set_ylabel("最不利工况净空裕度 / m")
    ax.set_title("全线逐档净空裕度（负值即低于规程限值）")
    ax.set_xticks(range(0, len(margins), 5))
    ax.grid(axis="y", alpha=0.25)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in LEVEL_COLOR.values()]
    ax.legend(handles, ["正常", "注意", "严重", "危急"], ncol=4, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- 2. 山火概率模型
def step_fire_model(dem, lc, ch, wx, fires):
    layers = StaticLayers.build(dem, lc)
    x, y, groups, dates = build_dataset(fires, layers, ch, wx)
    print(f"  样本 {x.shape[0]} 条（正例率 {y.mean():.1%}），空间分块 {len(np.unique(groups))} 个")
    model = train_final(x, y, groups, dates)
    for k, v in model.metrics.items():
        print(f"    {k:18s} AUC={v['auc']:.3f}  PR-AUC={v['pr_auc']:.3f}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "fire_occurrence.pkl")
    imp = feature_importance(model, x, y, n_repeat=3)
    return layers, model, imp


def plot_fire_model(model, imp, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1, 1.35])
    names = {"random_kfold": "随机 KFold", "spatial_blockcv": "空间分块 CV",
             "temporal_holdout": "时间外推"}
    keys = [k for k in names if k in model.metrics]
    ax1.bar([names[k] for k in keys], [model.metrics[k]["auc"] for k in keys],
            color=["#9fb3c8", "#2f6f9f", "#1f4b6e"], width=0.6)
    for i, k in enumerate(keys):
        ax1.text(i, model.metrics[k]["auc"] + 0.01, f"{model.metrics[k]['auc']:.3f}",
                 ha="center", fontsize=9)
    ax1.set_ylim(0.5, 1.0)
    ax1.set_ylabel("AUC")
    ax1.set_title("三套验证方案对比")
    ax1.grid(axis="y", alpha=0.25)

    top = imp.head(12).iloc[::-1]
    ax2.barh(top["feature"], top["auc_drop"], color="#2f6f9f")
    ax2.set_xlabel("打乱该特征后的 AUC 下降量")
    ax2.set_title("排列重要性")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- 3. 蔓延推演
def plot_spread(dem, res, ch, impact, ignition, path):
    """火线到达时间图：山体阴影底图 + 等时线 + 线路受威胁区段。"""
    arr = res.arrival_min.data.copy()
    arr[~np.isfinite(arr)] = np.nan
    ext = (res.arrival_min.bounds[0], res.arrival_min.bounds[2],
           res.arrival_min.bounds[1], res.arrival_min.bounds[3])
    fig, ax = plt.subplots(figsize=(8.8, 6.4))
    shade = Raster(gaussian_filter(dem.data, 3.0), dem.lon0, dem.lat0,
                   dem.dlon, dem.dlat).hillshade()       # 出图用的地形底纹另外平滑一次
    ax.imshow(shade, extent=(dem.bounds[0], dem.bounds[2], dem.bounds[1], dem.bounds[3]),
              cmap="gray", vmin=0.15, vmax=1.0, origin="upper", zorder=0)
    im = ax.imshow(arr, extent=ext, origin="upper", cmap="YlOrRd_r", alpha=0.78, zorder=1)
    cs = ax.contour(np.linspace(ext[0], ext[1], arr.shape[1]),
                    np.linspace(ext[3], ext[2], arr.shape[0]), arr,
                    levels=[30, 60, 120, 240, 480], colors="#222", linewidths=0.7, zorder=2)
    ax.clabel(cs, fmt="%d min", fontsize=7)
    ax.plot(ch.lon, ch.lat, color="#1b6ac9", lw=2.0, label="220 kV 线路", zorder=3)
    ax.plot(*ignition, marker="*", ms=15, color="#c8402f", mec="w", mew=0.6,
            label="起火点", zorder=4)
    if impact.get("hit"):
        s_seg = np.linspace(impact["threatened_from_m"], impact["threatened_to_m"], 40)
        lo, la = ch.station_to_point(s_seg)
        ax.plot(lo, la, color="#c8402f", lw=4.0, alpha=0.85, zorder=3,
                label=f"受威胁 {impact['threatened_length_m']:.0f} m")
        lon_h, lat_h = ch.station_to_point(impact["station_m"])
        ax.plot(lon_h, lat_h, marker="o", ms=9, mfc="none", mec="#111", mew=1.6, zorder=5,
                label=f"首至 {impact['tag']}  {impact['first_arrival_min']:.0f} min")
    pad = 0.012
    lon_min, lon_max = min(ignition[0], ch.lon.min()) - pad, max(ignition[0], ch.lon.max()) + pad
    lat_min, lat_max = min(ignition[1], ch.lat.min()) - pad, max(ignition[1], ch.lat.max()) + pad
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_xlabel("经度 / °E")
    ax.set_ylabel("纬度 / °N")
    ax.set_title(f"火线到达时间推演（过火 {res.burned_area_ha:.0f} ha）")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    fig.colorbar(im, ax=ax, label="到达时间 / min", shrink=0.85)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (WEB_DIR / "data").mkdir(parents=True, exist_ok=True)
    design = LineDesign()
    t_all = time.time()

    print("[1/5] 读入数据 ...")
    dem, lc, towers, hazards, wx, fires, ch = load_inputs()
    topo = LineTopology(ch, [i for i, v in enumerate(towers["is_strain"]) if v])
    print(f"  线路 {ch.length / 1000:.2f} km，{len(towers)} 基塔，"
          f"档距 {ch.span_lengths.min():.0f}~{ch.span_lengths.max():.0f} m，"
          f"{len(topo.sections)} 个耐张段")

    print("[2/5] 逐档净空校验 ...")
    cond, gamma_ref, sigma_ref, results = step_clearance(dem, towers, hazards, ch, topo, design)
    worst = min(results, key=lambda r: r.margin_m)
    print(f"  最不利：{ch.tower_ids[worst.span_index]}-{ch.tower_ids[worst.span_index + 1]} "
          f"档，{worst.case_name}工况，净空 {worst.min_ground_clearance:.2f} m，"
          f"裕度 {worst.margin_m:+.2f} m（{worst.level}）")
    plot_span_profile(dem, towers, ch, cond, sigma_ref, gamma_ref, design,
                      worst.span_index, OUTPUT_DIR / "01_span_profile.png")
    plot_line_clearance(results, ch, OUTPUT_DIR / "02_line_clearance.png")

    print("[3/5] 训练山火发生概率模型 ...")
    layers, model, imp = step_fire_model(dem, lc, ch, wx, fires)
    plot_fire_model(model, imp, OUTPUT_DIR / "03_fire_model.png")

    print("[4/5] 高火险日火险制图与走廊分段 ...")
    wxe = enrich_weather(wx)
    # 情景日取"火险指数 x 风速"最高的一天：既干又有风，才是真正的跳闸高发日
    peak = wxe.loc[(wxe["fwi_lite"] * wxe["wind_ms"]).idxmax(), "date"]
    risk = risk_raster(model, layers, ch, wx, peak, subsample=4)
    span_risk = corridor_risk(risk, ch)
    print(f"  取火险最高日 {peak.date()}，走廊内 P90 概率 "
          f"{span_risk['risk_p90'].max():.3f}，高风险档 "
          f"{(span_risk['level'] == '高').sum()} 个")

    print("[5/5] 火蔓延推演 ...")
    hot = span_risk.sort_values("risk_p90", ascending=False).iloc[0]
    row = wxe.loc[wxe["date"] == peak].iloc[0]
    # 起火点放在高风险档的上风向 1.2 km 处，模拟"火自远处烧向走廊"的典型威胁场景
    bearing = np.deg2rad(float(row["wind_dir_deg"]))
    mid = 0.5 * (hot["from_station_m"] + hot["to_station_m"])
    lon_c, lat_c = ch.station_to_point(float(mid))
    ign_lon = float(lon_c) + 1200.0 * np.sin(bearing) / (111320 * np.cos(np.deg2rad(float(lat_c))))
    ign_lat = float(lat_c) + 1200.0 * np.cos(bearing) / 110540.0
    res = simulate(dem, lc, ign_lon, ign_lat, float(row["wind_ms"]), float(row["wind_dir_deg"]),
                   horizon_min=480.0, moisture_factor=1.0)
    impact = impact_on_line(res, ch)
    print(f"  过火面积 {res.burned_area_ha:.0f} ha；" +
          (f"火线 {impact['first_arrival_min']:.0f} min 到达 {impact['tag']}，"
           f"受威胁 {impact['threatened_length_m']:.0f} m" if impact["hit"] else impact["message"]))
    plot_spread(dem, res, ch, impact, (ign_lon, ign_lat), OUTPUT_DIR / "04_fire_spread.png")

    # ------------------------------------------------------------ 汇总告警与前端数据包
    alarms = []
    for r in results:
        if r.level != "normal":
            alarms.append({"type": "净空不足", "level": r.level, "case": r.case_name,
                           "span": f"{ch.tower_ids[r.span_index]}-{ch.tower_ids[r.span_index + 1]}",
                           "detail": f"净空 {r.min_ground_clearance:.2f} m，裕度 {r.margin_m:+.2f} m"})
        for a in r.hazard_alarms:
            if a["margin_m"] < 1.0:
                alarms.append({"type": f"通道隐患-{a['kind']}", "level": "critical",
                               "case": r.case_name, "span": a["tag"],
                               "detail": f"三维净距 {a['distance_3d_m']:.2f} m，限值 {a['limit_m']} m"})
    if impact.get("hit"):
        alarms.append({"type": "山火威胁", "level": "critical", "case": str(peak.date()),
                       "span": impact["tag"],
                       "detail": f"火线预计 {impact['first_arrival_min']:.0f} min 到达，"
                                 f"受威胁 {impact['threatened_length_m']:.0f} m"})
    pd.DataFrame(alarms).to_csv(OUTPUT_DIR / "alarms.csv", index=False)

    # 前端在没有后端时也要能完整工作，所以把每档的平断面抽稀后一并打进数据包
    svc = CorridorService()
    section_starts = {a for a, _ in topo.sections}

    def compact_profile(i: int, n: int = 21) -> dict:
        pr = svc.span_profile(i, temp_c=CheckCases().cases[-1].temp_c)
        idx = np.linspace(0, len(pr["s"]) - 1, n).astype(int)
        return {"span_m": pr["span_m"], "limit_m": pr["limit_m"], "sigma_mpa": pr["sigma_mpa"],
                "safety_factor": pr["safety_factor"], "swing_deg": pr["swing_deg"],
                "min_clearance_m": pr["min_clearance_m"],
                "s": [pr["s"][j] for j in idx],
                "z_conductor": [pr["z_conductor"][j] for j in idx],
                "z_ground": [pr["z_ground"][j] for j in idx]}

    bundle = {
        "line": {"name": design.name, "voltage_kv": design.voltage_kv,
                 "length_m": round(ch.length, 1),
                 "coordinates": [[round(float(a), 6), round(float(b), 6)]
                                 for a, b in zip(ch.lon, ch.lat)]},
        "towers": [{"id": t.tower_id, "lon": t.lon, "lat": t.lat, "h": t.attach_height_m,
                    "strain": bool(t.is_strain)} for t in towers.itertuples()],
        "spans": [{"index": r.span_index,
                   "tag": f"{ch.tower_ids[r.span_index]}-{ch.tower_ids[r.span_index + 1]}",
                   "length_m": round(float(ch.span_lengths[r.span_index]), 1),
                   "section_start": r.span_index in section_starts,
                   "level": r.level, "margin_m": r.margin_m, "case": r.case_name,
                   "sag_m": r.sag_m, "swing_deg": r.swing_deg,
                   "clearance_m": r.min_ground_clearance,
                   "risk_level": span_risk.loc[r.span_index, "level"],
                   "risk_p90": float(span_risk.loc[r.span_index, "risk_p90"]),
                   "profile": compact_profile(r.span_index),
                   "coordinates": [[round(float(ch.lon[r.span_index]), 6),
                                    round(float(ch.lat[r.span_index]), 6)],
                                   [round(float(ch.lon[r.span_index + 1]), 6),
                                    round(float(ch.lat[r.span_index + 1]), 6)]]}
                  for r in results],
        "hazards": hazards.to_dict("records"),
        "alarms": alarms,
        "fire": {"date": str(peak.date()), "ignition": [round(ign_lon, 6), round(ign_lat, 6)],
                 "wind_ms": float(row["wind_ms"]), "wind_dir_deg": float(row["wind_dir_deg"]),
                 "burned_ha": res.burned_area_ha, "impact": impact,
                 "contours": res.contour_geojson()},
        "metrics": model.metrics,
    }
    with open(WEB_DIR / "data" / "bundle.json", "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False)
    print(f"\n完成，用时 {time.time() - t_all:.1f}s。图件在 {OUTPUT_DIR}，"
          f"前端数据包 {WEB_DIR / 'data' / 'bundle.json'}")


if __name__ == "__main__":
    main()
