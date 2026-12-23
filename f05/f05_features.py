#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F05 轨迹特征提取（与训练脚本逐列对齐）。

输入：一条船的轨迹 DataFrame，列名支持：
  time/t/v/d 或 时间/速度/方向；坐标支持 x,y（投影米）或 lon,lat（经纬度）。

输出：dict，包含 LightGBM 模型 `features` 所需的 128 维特征。
本模块只做特征，不加载模型、不读许可证，便于单测和复用。
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.stats import kurtosis, skew

# 训练新模型时建议剔除的重复/共线特征（仅训练侧使用）。
# 注意：extract_features 仍必须输出这 3 列——现有 model_best.txt 的
# 128 维特征契约包含它们，删掉会让现网模型直接缺特征报错。
REMOVED_DUPLICATE_FEATURES = ("sinuosity_paper", "v_skew", "v_kurtosis")

SPEED_BINS = np.array([-0.001, 0.85, 2.17, 5.18, 12.0, np.inf])

COLUMN_ALIASES = {
    "渔船ID": "ship", "ship_id": "ship", "mmsi": "ship", "vessel_id": "ship",
    "速度": "v", "speed": "v", "sog": "v", "SOG": "v",
    "方向": "d", "course": "d", "cog": "d", "COG": "d", "heading": "d",
    "经度": "lon", "longitude": "lon", "LON": "lon",
    "纬度": "lat", "latitude": "lat", "LAT": "lat",
    "时间": "time", "timestamp": "time", "datetime": "time",
}


def parse_time(s: pd.Series, year: int = 2020) -> pd.Series:
    """H5 的 'MMDD HH:MM:SS'（无年份）或完整时间字符串。"""
    s = s.astype(str).str.strip()
    if s.str.match(r"^\d{4}\s+\d{1,2}:\d{2}:\d{2}$").fillna(False).all():
        mmdd = s.str.slice(0, 4)
        rest = s.str.slice(4)
        return pd.to_datetime(
            f"{year}-" + mmdd.str.slice(0, 2) + "-" + mmdd.str.slice(2, 4) + rest,
            errors="coerce",
        )
    return pd.to_datetime(s, errors="coerce")


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def norm_entropy(counts) -> float:
    p = np.asarray(counts, dtype=float)
    p = p[p > 0]
    if p.size <= 1:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(counts)))


def stop_runs(is_stop, t_sec):
    """停船段数（>=2 点）与最长停船小时数。"""
    if len(is_stop) < 2:
        return 0, 0.0
    padded = np.r_[False, is_stop, False]
    d = np.diff(padded.astype(np.int8))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    lengths = ends - starts
    n_stops = int((lengths >= 2).sum())
    longest = 0.0
    for s, e, L in zip(starts, ends, lengths):
        if L >= 2:
            longest = max(longest, (t_sec[e - 1] - t_sec[s]) / 3600.0)
    return n_stops, float(longest)


def stop_durations(v, t_sec):
    is_stop = v < 0.85
    if len(is_stop) < 2:
        return 0, 0.0, 0.0
    padded = np.r_[False, is_stop, False]
    dd = np.diff(padded.astype(np.int8))
    starts = np.where(dd == 1)[0]
    ends = np.where(dd == -1)[0]
    durs = []
    for s, e in zip(starts, ends):
        if e - s >= 2:
            durs.append((t_sec[e - 1] - t_sec[s]) / 3600.0)
    if not durs:
        return 0, 0.0, 0.0
    return len(durs), float(np.mean(durs)), float(np.max(durs))


def add_local_xy(d: pd.DataFrame) -> pd.DataFrame:
    """统一到局部米制坐标：有 x/y 直接用并去中心；只有 lon/lat 则等距投影。"""
    d = d.copy()
    if "x" in d.columns and "y" in d.columns:
        d["x"] = d["x"].astype(float) - float(d["x"].mean())
        d["y"] = d["y"].astype(float) - float(d["y"].mean())
        return d
    lat0 = float(d["lat"].mean())
    lon0 = float(d["lon"].mean())
    d["x"] = (d["lon"].to_numpy(dtype=float) - lon0) * 111320.0 * np.cos(np.deg2rad(lat0))
    d["y"] = (d["lat"].to_numpy(dtype=float) - lat0) * 110540.0
    return d


def extract_ship_features(d: pd.DataFrame) -> Dict[str, Any]:
    """基础 94 维特征；d 需含 t/v/d 和 x/y。"""
    d = d.sort_values("t")
    x = d["x"].to_numpy(dtype=float)
    y = d["y"].to_numpy(dtype=float)
    v = d["v"].to_numpy(dtype=float)
    course = d["d"].to_numpy(dtype=float)
    t_sec = d["t"].to_numpy(dtype="datetime64[s]").astype(np.int64)
    hours = d["t"].dt.hour.to_numpy(dtype=int)
    n = len(d)

    dur_h = max((t_sec[-1] - t_sec[0]) / 3600.0, 0.0) if n > 1 else 0.0
    dt = np.diff(t_sec).astype(float)
    dt_min_all = np.where(dt > 0, dt / 60.0, np.nan)
    dt_min = dt_min_all[np.isfinite(dt_min_all)]
    if dt_min.size == 0:
        dt_min = np.array([np.nan])

    dx = np.diff(x)
    dy = np.diff(y)
    dist = np.hypot(dx, dy)
    with np.errstate(divide="ignore", invalid="ignore"):
        implied = np.where(dt > 0, dist / dt * 1.94384, 0.0)
    valid = (dt > 0) & (dt <= 7200) & (dist > 0) & (implied <= 30.0)
    move = valid & (implied > 0.5)

    path_m = float(dist[valid].sum())
    path_km = path_m / 1000.0
    net_m = float(np.hypot(x[-1] - x[0], y[-1] - y[0])) if n > 1 else 0.0
    net_km = net_m / 1000.0
    cx, cy = x.mean(), y.mean()
    rg_km = float(np.sqrt(np.mean((x - cx) ** 2 + (y - cy) ** 2)) / 1000.0)
    bbox_km2 = float((x.max() - x.min()) * (y.max() - y.min()) / 1e6) if n > 1 else 0.0

    v_p10, v_p25, v_p50, v_p75, v_p90 = np.percentile(v, [10, 25, 50, 75, 90])
    v_p95, v_p99 = np.percentile(v, [95, 99])
    v_iqr = float(v_p75 - v_p25)
    v_band = np.histogram(v, bins=SPEED_BINS)[0] / max(n, 1)
    v_gt12 = float(np.mean(v >= 12.0))
    stop_ratio = float(np.mean(v < 0.85))
    moving_ratio = 1.0 - stop_ratio
    mean_speed_moving = float(v[v >= 0.85].mean()) if np.any(v >= 0.85) else 0.0

    n_stops, longest_stop_h = stop_runs(v < 0.85, t_sec)

    turn = wrap_deg(np.diff(course))
    if move.sum():
        abs_turn = np.abs(turn[move])
        turn_rate = np.clip(abs_turn / np.maximum(dt_min_all[move], 1e-6), 0, 1000)
        turn_move = turn[move]
        accel = np.diff(v) / np.maximum(dt_min_all, 1e-6)
        accel_m = np.clip(accel[move], -50, 50)
    else:
        abs_turn = np.array([0.0])
        turn_rate = np.array([0.0])
        turn_move = np.array([0.0])
        accel_m = np.array([0.0])
    turn_hist = np.histogram(np.clip(turn_move, -180, 180), bins=np.linspace(-180, 180, 13))[0]
    turn_entropy = norm_entropy(turn_hist)

    rad = np.deg2rad(course)
    R = float(np.hypot(np.mean(np.sin(rad)), np.mean(np.cos(rad))))
    course_std_deg = float(np.rad2deg(np.sqrt(max(-2.0 * np.log(max(R, 1e-6)), 0.0))))

    step_v = (v[1:] + v[:-1]) / 2.0
    if path_m > 0 and valid.sum():
        path_band = np.histogram(step_v[valid], bins=SPEED_BINS, weights=dist[valid])[0] / path_m
    else:
        path_band = np.zeros(5)

    active_days = max(int(d["t"].dt.date.nunique()), 1)
    night_ratio = float(np.mean((hours < 6) | (hours >= 18)))
    hour_entropy = norm_entropy(np.histogram(hours, bins=np.arange(25))[0])
    n_turns_per_hour = float(np.sum(abs_turn > 30) / max(dur_h, 1e-6))
    sharp_turn_ratio = float(np.mean(abs_turn > 60)) if len(abs_turn) else 0.0

    states = np.digitize(v, SPEED_BINS[1:-1])
    if len(states) > 1:
        trans = states[1:] != states[:-1]
        n_trans = int(trans.sum())
        same_state_ratio = float(1.0 - trans.mean())
        stop_to_move = int(np.sum((states[:-1] == 0) & (states[1:] > 0)))
        move_to_stop = int(np.sum((states[:-1] > 0) & (states[1:] == 0)))
    else:
        n_trans = 0
        same_state_ratio = 0.0
        stop_to_move = 0
        move_to_stop = 0
    state_entropy = norm_entropy(v_band)

    if n >= 3 and np.std(x) > 1e-9 and np.std(y) > 1e-9:
        eig = np.maximum(np.linalg.eigvalsh(np.cov(np.vstack([x, y]))), 1e-9)
        pca_elongation = float(np.sqrt(eig[1] / eig[0]))
        pca_eig_ratio = float(eig[1] / eig[0])
    else:
        pca_elongation = 1.0
        pca_eig_ratio = 1.0
    try:
        hull_area_km2 = float(ConvexHull(np.column_stack([x, y])).volume / 1e6) if n >= 3 else 0.0
    except Exception:
        hull_area_km2 = 0.0

    sum_turn = float(turn[move].sum()) if move.sum() else 0.0
    abs_sum_turn = float(abs_turn.sum())
    loop_count = abs_sum_turn / 360.0
    net_rotation = sum_turn / 360.0
    turn_symmetry = abs(sum_turn) / max(abs_sum_turn, 1e-6)
    mean_abs_turn = float(abs_turn.mean())
    turn_p95 = float(np.percentile(abs_turn, 95))
    turning_radius = float(min(path_km / max(np.deg2rad(abs_sum_turn), 1e-6), 1e6))

    gap = np.r_[0.0, dt]
    trip_ids = np.cumsum(gap > 6 * 3600)
    trip_durs, trip_paths, trip_pts, trip_speeds = [], [], [], []
    for tid in np.unique(trip_ids):
        idx = np.where(trip_ids == tid)[0]
        if len(idx) < 2:
            continue
        tt = t_sec[idx]
        trip_durs.append((tt[-1] - tt[0]) / 3600.0)
        step_idx = idx[:-1]
        trip_paths.append(float(dist[step_idx][valid[step_idx]].sum()) / 1000.0)
        trip_pts.append(int(len(idx)))
        trip_speeds.append(float(v[idx].mean()))
    n_trips = len(trip_durs)

    op = (v >= 2.17) & (v <= 5.18)
    padded = np.r_[False, op, False]
    dd = np.diff(padded.astype(np.int8))
    starts = np.where(dd == 1)[0]
    ends = np.where(dd == -1)[0]
    op_durs, op_paths, op_straights, op_turns = [], [], [], []
    for s, e in zip(starts, ends):
        if e - s < 3:
            continue
        idx = np.arange(s, e)
        tt = t_sec[idx]
        op_durs.append((tt[-1] - tt[0]) / 3600.0)
        step_idx = idx[:-1]
        p = float(dist[step_idx][valid[step_idx]].sum()) / 1000.0
        op_paths.append(p)
        net = float(np.hypot(x[idx[-1]] - x[idx[0]], y[idx[-1]] - y[idx[0]])) / 1000.0
        op_straights.append(net / max(p, 1e-6))
        tr = wrap_deg(np.diff(course[idx]))
        if len(tr):
            op_turns.append(float(np.mean(np.abs(tr))))
    n_op = len(op_durs)

    d0 = np.hypot(x - x[0], y - y[0]) / 1000.0
    max_dist_from_start_km = float(d0.max())
    course_entropy = norm_entropy(np.histogram(course, bins=np.linspace(0, 360, 13))[0])

    f = OrderedDict()
    f["n_points"] = n
    f["duration_h"] = dur_h
    f["dt_mean_min"] = float(np.nanmean(dt_min)) if len(dt_min) else np.nan
    f["dt_std_min"] = float(np.nanstd(dt_min)) if len(dt_min) else np.nan
    f["dt_median_min"] = float(np.nanmedian(dt_min)) if len(dt_min) else np.nan

    f["v_mean"] = float(v.mean())
    f["v_std"] = float(v.std())
    f["v_median"] = float(v_p50)
    f["v_iqr"] = v_iqr
    f["v_p10"] = float(v_p10)
    f["v_p25"] = float(v_p25)
    f["v_p75"] = float(v_p75)
    f["v_p90"] = float(v_p90)
    f["v_p95"] = float(v_p95)
    f["v_p99"] = float(v_p99)
    f["v_min"] = float(v.min())
    f["v_max"] = float(v.max())
    f["v_band0_lt085"] = float(v_band[0])
    f["v_band1_085_217"] = float(v_band[1])
    f["v_band2_217_518"] = float(v_band[2])
    f["v_band3_518_12"] = float(v_band[3])
    f["v_band4_ge12"] = float(v_band[4])
    f["v_gt12"] = v_gt12
    f["stop_ratio"] = stop_ratio
    f["moving_ratio"] = moving_ratio
    f["mean_speed_moving"] = mean_speed_moving
    f["n_stops"] = n_stops
    f["n_stops_per_day"] = float(n_stops / active_days)
    f["longest_stop_h"] = longest_stop_h

    f["path_km"] = path_km
    f["net_km"] = net_km
    f["straightness"] = float(np.clip(net_m / max(path_m, 1e-6), 0, 1))
    f["sinuosity"] = float(np.clip(path_m / max(net_m, 1e-6), 1, 1000))
    f["radius_gyration_km"] = rg_km
    f["bbox_km2"] = bbox_km2
    f["path_band0_lt085"] = float(path_band[0])
    f["path_band1_085_217"] = float(path_band[1])
    f["path_band2_217_518"] = float(path_band[2])
    f["path_band3_518_12"] = float(path_band[3])
    f["path_band4_ge12"] = float(path_band[4])

    f["turn_rate_mean"] = float(turn_rate.mean())
    f["turn_rate_std"] = float(turn_rate.std())
    f["turn_rate_p90"] = float(np.percentile(turn_rate, 90))
    f["turn_entropy"] = turn_entropy
    f["sharp_turn_ratio"] = sharp_turn_ratio
    f["n_turns_per_hour"] = n_turns_per_hour
    f["heading_change_per_km"] = float(np.clip(abs_turn.sum() / max(path_km, 1e-6), 0, 1e5))
    f["course_concentration"] = R
    f["course_std_deg"] = course_std_deg
    f["accel_mean"] = float(accel_m.mean())
    f["accel_std"] = float(accel_m.std())

    f["night_ratio"] = night_ratio
    f["hour_entropy"] = hour_entropy
    f["active_days"] = active_days
    f["points_per_day"] = float(n / active_days)
    f["duration_per_day_h"] = float(dur_h / active_days)

    f["state_entropy"] = float(state_entropy)
    f["n_state_transitions"] = n_trans
    f["transition_rate_per_h"] = float(n_trans / max(dur_h, 1e-6))
    f["same_state_ratio"] = same_state_ratio
    f["stop_to_move"] = stop_to_move
    f["move_to_stop"] = move_to_stop
    f["pca_elongation"] = pca_elongation
    f["pca_eig_ratio"] = pca_eig_ratio
    f["hull_area_km2"] = hull_area_km2
    f["hull_area_per_path"] = float(hull_area_km2 / max(path_km, 1e-6))
    f["hull_ratio"] = float(hull_area_km2 / max(path_km ** 2, 1e-9))
    f["loop_count"] = loop_count
    f["net_rotation"] = net_rotation
    f["turn_symmetry"] = turn_symmetry
    f["mean_abs_turn_deg"] = mean_abs_turn
    f["turn_p95_deg"] = turn_p95
    f["turning_radius_km_per_rad"] = turning_radius
    f["n_trips"] = n_trips
    f["trip_dur_mean_h"] = float(np.mean(trip_durs)) if trip_durs else 0.0
    f["trip_dur_max_h"] = float(np.max(trip_durs)) if trip_durs else 0.0
    f["trip_path_mean_km"] = float(np.mean(trip_paths)) if trip_paths else 0.0
    f["trip_path_max_km"] = float(np.max(trip_paths)) if trip_paths else 0.0
    f["trip_points_mean"] = float(np.mean(trip_pts)) if trip_pts else 0.0
    f["trip_speed_mean"] = float(np.mean(trip_speeds)) if trip_speeds else 0.0
    f["n_op_segments"] = n_op
    f["op_total_h"] = float(np.sum(op_durs)) if op_durs else 0.0
    f["op_longest_h"] = float(np.max(op_durs)) if op_durs else 0.0
    f["op_path_km"] = float(np.sum(op_paths)) if op_paths else 0.0
    f["op_path_ratio"] = float(np.sum(op_paths) / max(path_km, 1e-6)) if op_paths else 0.0
    f["op_straightness_mean"] = float(np.mean(op_straights)) if op_straights else 0.0
    f["op_turn_mean_deg"] = float(np.mean(op_turns)) if op_turns else 0.0
    f["max_dist_from_start_km"] = max_dist_from_start_km
    f["course_entropy"] = course_entropy
    f["night_op_ratio"] = float(np.mean(op & ((hours < 6) | (hours >= 18))))
    f["day_op_ratio"] = float(np.mean(op & ~((hours < 6) | (hours >= 18))))
    f["v_cv"] = float(v.std() / max(v.mean(), 1e-6))
    f["v_p90_over_p50"] = float(v_p90 / max(v_p50, 0.01))
    f["v_p99_over_p50"] = float(v_p99 / max(v_p50, 0.01))
    return f


def extract_features(d: pd.DataFrame) -> Dict[str, Any]:
    """基础 94 维 + 论文 39 维补充，共 128 维。"""
    d = d.sort_values("t")
    d2 = add_local_xy(d)
    f = extract_ship_features(d2)

    x = d2["x"].to_numpy(dtype=float)
    y = d2["y"].to_numpy(dtype=float)
    v = d2["v"].to_numpy(dtype=float)
    course = d2["d"].to_numpy(dtype=float)
    t_sec = d2["t"].to_numpy(dtype="datetime64[s]").astype(np.int64)
    dt = np.diff(t_sec).astype(float)
    dt_min = np.where(dt > 0, dt / 60.0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.hypot(np.diff(x), np.diff(y))
        implied = np.where(dt > 0, dist / dt * 1.94384, 0.0)
    valid = (dt > 0) & (dt <= 7200) & (dist > 0) & (implied <= 30.0)
    move = valid & (implied > 0.5)

    # 1) Activity range（坐标无关，km）
    f["x_span_km"] = float((x.max() - x.min()) / 1000.0)
    f["y_span_km"] = float((y.max() - y.min()) / 1000.0)

    # 2) Displacement distribution（米）
    dx = np.diff(x)
    dy = np.diff(y)
    for name, arr in (("delta_x", dx), ("delta_y", dy)):
        f[f"{name}_median"] = float(np.median(arr)) if len(arr) else 0.0
        f[f"{name}_iqr"] = float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) else 0.0

    # 3) Speed interval proportions（论文四段）
    f["speed_ratio_0"] = float(np.mean(v < 0.85))
    f["speed_ratio_1"] = float(np.mean((v >= 0.85) & (v < 2.17)))
    f["speed_ratio_2"] = float(np.mean((v >= 2.17) & (v < 5.18)))
    f["speed_ratio_3"] = float(np.mean(v >= 5.18))

    # 4) Cumulative turning（6 步窗口，约 1 h）
    turn = wrap_deg(np.diff(course))
    abs_turn = np.abs(turn)
    abs_turn_m = abs_turn[move] if move.sum() else np.array([0.0])
    win = 6
    cum = np.convolve(abs_turn_m, np.ones(win), mode="valid") if len(abs_turn_m) >= win else abs_turn_m
    f["cumul_turn_mean"] = float(cum.mean())
    f["cumul_turn_std"] = float(cum.std())
    f["cumul_turn_max"] = float(cum.max())

    # 5) Trajectory shape
    path_m = float(dist[valid].sum())
    path_km = path_m / 1000.0
    net_m = float(np.hypot(x[-1] - x[0], y[-1] - y[0])) if len(x) > 1 else 0.0
    f["sinuosity_paper"] = float(np.clip(path_m / max(net_m, 1e-6), 1, 1000))
    dc = np.hypot(x - x.mean(), y - y.mean()) / 1000.0
    f["median_dist_to_center_km"] = float(np.median(dc))
    rad = np.deg2rad(course)
    R = float(np.hypot(np.mean(np.sin(rad)), np.mean(np.cos(rad))))
    f["direction_consistency"] = R
    f["course_concentration"] = R
    f["course_mean_deg"] = float((np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) + 360) % 360)

    # 6) Stop events
    n_stop, stop_avg, stop_max = stop_durations(v, t_sec)
    f["stop_count_paper"] = n_stop
    f["stop_avg_dur_h"] = stop_avg
    f["stop_max_dur_h"] = stop_max

    # 7-9) Speed moments / shape
    f["speed_skewness"] = float(skew(v)) if np.std(v) > 1e-9 else 0.0
    f["speed_kurtosis"] = float(kurtosis(v)) if np.std(v) > 1e-9 else 0.0
    f["v_skew"] = f["speed_skewness"]
    f["v_kurtosis"] = f["speed_kurtosis"]

    # 10) Motion change rate -- median / IQR
    if move.sum():
        tr = np.clip(abs_turn[move] / np.maximum(dt_min[move], 1e-6), 0, 1000)
        ac = np.clip(np.diff(v)[move] / np.maximum(dt_min[move], 1e-6), -50, 50)
    else:
        tr = np.array([0.0])
        ac = np.array([0.0])
    f["turn_rate_median"] = float(np.median(tr))
    f["turn_rate_iqr"] = float(np.percentile(tr, 75) - np.percentile(tr, 25))
    f["acc_median"] = float(np.median(ac))
    f["acc_iqr"] = float(np.percentile(ac, 75) - np.percentile(ac, 25))

    # 12) Spatial shape
    x_span = float(x.max() - x.min())
    y_span = float(y.max() - y.min())
    f["bbox_aspect_ratio"] = float(max(x_span, y_span) / max(min(x_span, y_span), 1e-6))
    if move.sum() >= 3 and np.std(v[:-1][move]) > 1e-9 and np.std(v[1:][move]) > 1e-9:
        f["speed_autocorr_lag1"] = float(np.corrcoef(v[:-1][move], v[1:][move])[0, 1])
    else:
        f["speed_autocorr_lag1"] = 0.0

    is_stop = v < 0.85
    if is_stop.sum() >= 2:
        H, _, _ = np.histogram2d(x[is_stop], y[is_stop], bins=4)
        f["stop_spatial_entropy"] = norm_entropy(H.ravel())
    else:
        f["stop_spatial_entropy"] = 0.0

    turn_idx = np.where((abs_turn > 30) & move)[0]
    f["turn_point_density"] = float(len(turn_idx) / max(path_km, 1e-6))
    if len(turn_idx) >= 2:
        gaps = np.diff(t_sec[turn_idx]).astype(float)
        gaps = gaps[gaps > 0]
        f["turn_gap_cv"] = float(np.std(gaps) / max(np.mean(gaps), 1e-6)) if len(gaps) else 0.0
    else:
        f["turn_gap_cv"] = 0.0

    bbox_diag_km = float(np.hypot(x_span, y_span) / 1000.0)
    if path_km > 1.0 and bbox_diag_km > 1.0:
        f["fractal_dim"] = float(np.log(path_km) / np.log(bbox_diag_km))
    else:
        f["fractal_dim"] = 1.0
    f["fractal_dim"] = float(np.clip(f["fractal_dim"], 0.1, 10.0))
    return f


def prepare_track(df: pd.DataFrame, ship: Optional[str] = None, year: int = 2020) -> pd.DataFrame:
    """清洗一条船的原始轨迹，输出 t/v/d + x/y 或 lon/lat。"""
    d = df.copy()
    for src, dst in COLUMN_ALIASES.items():
        if src in d.columns and dst not in d.columns:
            d = d.rename(columns={src: dst})
    if "t" not in d.columns:
        if "time" not in d.columns:
            raise ValueError("轨迹缺少时间列（time/t）")
        d["t"] = d["time"]
    if "v" not in d.columns or "d" not in d.columns:
        raise ValueError("轨迹缺少速度/航向列（v/d 或 速度/方向）")
    for col in ("v", "d", "x", "y", "lat", "lon"):
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")

    if pd.api.types.is_datetime64_any_dtype(d["t"]):
        pass
    elif pd.api.types.is_numeric_dtype(d["t"]):
        d["t"] = pd.to_datetime(d["t"], unit="s", errors="coerce")
    else:
        d["t"] = parse_time(d["t"], year=year)

    if "ship" not in d.columns:
        d["ship"] = ship if ship is not None else 0
    elif ship is not None:
        d["ship"] = ship

    coords = [c for c in ("x", "y") if c in d.columns]
    if len(coords) != 2:
        coords = [c for c in ("lat", "lon") if c in d.columns]
        if len(coords) != 2:
            raise ValueError("轨迹缺少坐标列（x,y 或 lat,lon）")
    d = d.dropna(subset=["t", "v", "d"] + coords)
    d = d[(d["v"] >= 0) & (d["v"] <= 30) & (d["d"] >= 0) & (d["d"] <= 360)]
    d = d.drop_duplicates(subset=["t"]).sort_values("t").reset_index(drop=True)
    if len(d) < 2:
        raise ValueError("有效轨迹点少于 2 个")
    return d


def extract_track_features(df: pd.DataFrame, ship: Optional[str] = None, year: int = 2020) -> Dict[str, Any]:
    d = prepare_track(df, ship=ship, year=year)
    return extract_features(d)


def features_frame(df: pd.DataFrame, ship_col: str = "ship", year: int = 2020) -> pd.DataFrame:
    """多条船批量提取；df 需含 ship 列。"""
    rows = []
    for ship, d in df.groupby(ship_col, sort=False):
        f = extract_features(prepare_track(d, ship=ship, year=year))
        f["ship"] = ship
        rows.append(f)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 作业段切分（停泊 / 航渡 / 作业）
# ---------------------------------------------------------------------------
def _smooth_states(states: np.ndarray, window: int = 3) -> np.ndarray:
    """用奇数滑动窗口多数投票平滑单点速度噪声。"""
    n = len(states)
    w = max(1, int(window))
    if w % 2 == 0:
        w += 1
    if w == 1 or n < w:
        return states.copy()
    half = w // 2
    out = states.copy()
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        vals, counts = np.unique(states[lo:hi], return_counts=True)
        out[i] = vals[int(np.argmax(counts))]
    return out


def _merge_short_runs(states: np.ndarray, min_points: int = 3) -> np.ndarray:
    """将短于 min_points 的碎片状态并入相邻主状态（单点抖动抑制）。"""
    out = states.copy()
    n = len(out)
    if min_points <= 1 or n <= min_points:
        return out
    changed = True
    iters = 0
    while changed and iters < 5:
        changed = False
        iters += 1
        i = 0
        while i < n:
            j = i + 1
            while j < n and out[j] == out[i]:
                j += 1
            run_len = j - i
            if run_len < min_points:
                left = out[i - 1] if i > 0 else None
                right = out[j] if j < n else None
                if left is not None and right is not None:
                    fill = left if left == right else left
                elif left is not None:
                    fill = left
                elif right is not None:
                    fill = right
                else:
                    fill = out[i]
                if fill != out[i]:
                    out[i:j] = fill
                    changed = True
            i = j
    return out


def segment_track(
    df: pd.DataFrame,
    stop_speed: float = 0.85,
    transit_speed: float = 6.0,
    smooth_window: int = 3,
    min_segment_points: int = 3,
) -> pd.DataFrame:
    """将清洗后的轨迹切分为三类状态：stopped（停泊）、operation（作业）、transit（航渡）。

    新增列：
    - seg_state: "stopped" | "operation" | "transit"
    - seg_id: 连续同状态段编号（从 0 开始）
    """
    if df is None or len(df) == 0:
        raise ValueError("轨迹为空")
    d = df.sort_values("t").reset_index(drop=True).copy()
    v = d["v"].astype(float).to_numpy()

    # 编码：0=stopped, 1=operation, 2=transit
    codes = np.ones(len(v), dtype=int)
    codes[v < float(stop_speed)] = 0
    codes[v >= float(transit_speed)] = 2

    codes = _smooth_states(codes, window=smooth_window)
    codes = _merge_short_runs(codes, min_points=min_segment_points)

    label_map = {0: "stopped", 1: "operation", 2: "transit"}
    d["seg_state"] = [label_map[int(c)] for c in codes]

    seg_ids = np.zeros(len(codes), dtype=int)
    for i in range(1, len(codes)):
        seg_ids[i] = seg_ids[i - 1] + (1 if codes[i] != codes[i - 1] else 0)
    d["seg_id"] = seg_ids
    return d


def summarize_segments(df_seg: pd.DataFrame) -> Dict[str, Any]:
    """统计停泊/作业/航渡各状态的点数、时长（小时）与占比。"""
    if "seg_state" not in df_seg.columns:
        raise ValueError("请先调用 segment_track")
    # t 可能是 datetime64[ns/us/s] 或 epoch 秒；统一转 datetime64[s] 再取秒，
    # 避免 astype("int64")/1e9 在非 ns 分辨率下算错时长。
    t_sec = pd.to_datetime(df_seg["t"]).to_numpy(dtype="datetime64[s]").astype(np.int64).astype(float)
    dt_h = np.zeros(len(df_seg), dtype=float)
    if len(df_seg) > 1:
        dt_h[1:] = np.maximum(np.diff(t_sec), 0.0) / 3600.0
    total_h = float(dt_h.sum())
    total_n = len(df_seg)
    summary: Dict[str, Any] = {
        "n_segments": int(df_seg["seg_id"].nunique()),
        "total_points": int(total_n),
        "total_duration_h": round(total_h, 3),
        "states": {},
    }
    for st in ("stopped", "operation", "transit"):
        mask = (df_seg["seg_state"] == st).to_numpy()
        dur = float(dt_h[mask].sum())
        cnt = int(mask.sum())
        summary["states"][st] = {
            "points": cnt,
            "point_ratio": round(cnt / max(total_n, 1), 4),
            "duration_h": round(dur, 3),
            "duration_ratio": round(dur / max(total_h, 1e-9), 4) if total_h > 0 else 0.0,
        }
    return summary


def extract_operation_track(
    df: pd.DataFrame,
    stop_speed: float = 0.85,
    transit_speed: float = 6.0,
    smooth_window: int = 3,
    min_segment_points: int = 3,
    include_brief_stops: bool = True,
    max_brief_stop_h: float = 1.0,
    min_op_points: int = 12,
    min_op_duration_h: float = 1.5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """过滤港内停靠和高速航渡段，提取用于分类的作业子轨迹。

    - include_brief_stops=True 时保留夹在作业段之间、时长不超过 max_brief_stop_h 的短时漂流/停顿
      （避免误删刺网、张网作业中的真实低速点）。
    - 若过滤后作业点过少或时长过短，自动回退到完整轨迹并在 info["fallback_full"] 标记为 True。
    """
    d_seg = segment_track(
        df,
        stop_speed=stop_speed,
        transit_speed=transit_speed,
        smooth_window=smooth_window,
        min_segment_points=min_segment_points,
    )
    info = summarize_segments(d_seg)

    keep = (d_seg["seg_state"] == "operation").to_numpy().copy()
    if include_brief_stops and d_seg["seg_id"].nunique() >= 3:
        seg_ids = sorted(d_seg["seg_id"].unique().tolist())
        for idx in range(1, len(seg_ids) - 1):
            sid = seg_ids[idx]
            prev_st = d_seg.loc[d_seg["seg_id"] == seg_ids[idx - 1], "seg_state"].iloc[0]
            next_st = d_seg.loc[d_seg["seg_id"] == seg_ids[idx + 1], "seg_state"].iloc[0]
            m = (d_seg["seg_id"] == sid).to_numpy()
            cur_st = d_seg.loc[m, "seg_state"].iloc[0]
            if cur_st == "stopped" and prev_st == "operation" and next_st == "operation":
                t_sub = d_seg.loc[m, "t"]
                dur_h = (t_sub.max() - t_sub.min()).total_seconds() / 3600.0
                if dur_h <= max_brief_stop_h:
                    keep |= m

    d_op = d_seg.loc[keep].reset_index(drop=True)
    op_dur_h = (
        (d_op["t"].max() - d_op["t"].min()).total_seconds() / 3600.0
        if len(d_op) >= 2 else 0.0
    )
    if len(d_op) < min_op_points or op_dur_h < min_op_duration_h:
        info["fallback_full"] = True
        info["selected_points"] = int(len(d_seg))
        return d_seg, info

    info["fallback_full"] = False
    info["selected_points"] = int(len(d_op))
    info["selected_duration_h"] = round(float(op_dur_h), 3)
    return d_op, info
