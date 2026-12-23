"""两阶段拧紧曲线异常检测：阶段一总体曲线形态初筛 + 阶段二四类现场故障 T–θ 事件检测。仅使用本条曲线，故障码表示疑似机理。"""

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np


FAULT_NAMES = {
    '01': '屈服/压溃/跟转',
    '02': '认帽/脱帽',
    '03': '粘滑/尖叫',
    '05': '滑扣/滑帽',
}
_RULES = {
    '01': ('stiffness_loss', '终拧尾部两个连续角度窗口刚度均显著低于前段'),
    '02': ('early_disengagement', '早期低载荷峰明显释放后重新建立扭矩'),
    '03': ('stick_slip', '夹紧段反复出现有转角支撑的扭矩回落和恢复'),
    '05': ('loaded_slip', '带载继续旋转时扭矩显著回撤或失载空转'),
}


@dataclass(frozen=True)
class GlobalMorphologyLimits:
    """阶段一：总体曲线形态初筛阈值（不依赖 T1/T2 分段）。"""

    major_crash_drop: float = 0.20          # 单次大幅失载跌幅 >= 20% 峰值
    major_crash_release: float = 0.35       # 且相对局部峰释放 >= 35%
    max_major_crashes_two_step: int = 2     # auto/two_step 下容许 1 次疑似停枪，>=2 次必拦截
    free_spin_prior_load: float = 0.25      # 失载前需曾建立 >= 25% 峰值载荷
    free_spin_low_load: float = 0.15        # 失载后扭矩 <= 15% 峰值（且 <= 0.4 * run_max）
    max_free_spin_deg: float = 5.0          # 连续低载空转角 >= 5.0°（远高于正常停枪 ~1.5°）
    under_peak_ratio_thresh: float = 0.85   # 低于历史峰值 85% 视作失载/未恢复区间
    max_under_peak_ratio: float = 0.30      # 夹紧段总转角中处于未恢复区间的占比阈值
    min_under_peak_deg: float = 10.0        # 且绝对角度 >= 10°
    post_peak_angle_ratio: float = 0.30     # 峰值后继续转动占比 >= 30%
    post_peak_drop_ratio: float = 0.25      # 且末值较峰值跌落 >= 25%

    def __post_init__(self):
        ratios = (
            self.major_crash_drop, self.major_crash_release, self.free_spin_prior_load,
            self.free_spin_low_load, self.under_peak_ratio_thresh, self.max_under_peak_ratio,
            self.post_peak_angle_ratio, self.post_peak_drop_ratio,
        )
        if not all(0 < v < 1 for v in ratios):
            raise ValueError('总体形态初筛比例阈值必须在 (0, 1) 之间')
        if self.max_major_crashes_two_step < 1 or self.max_free_spin_deg <= 0 or self.min_under_peak_deg <= 0:
            raise ValueError('总体形态初筛计数与角度阈值必须为正')


@dataclass(frozen=True)
class FocusedLimits:
    """阶段二初始工程阈值，非现场标定值。占比均为 0–1，角度单位为度。"""

    min_drop_deg: float = 0.2
    near_static_deg: float = 0.01     # 尾部连续增扭时的总转角容差
    min_cycle_drop: float = 0.015     # 相对于全曲线峰值（中高载荷）
    min_cycles: int = 3
    min_recovery: float = 0.60        # 相对于本次跌落
    loaded_fraction: float = 0.50
    early_release: float = 0.25       # 相对于早期局部峰值
    min_early_load: float = 0.15      # 02 假贴合峰下界，过滤低扭矩快旋阻力波动
    max_tail_ratio: float = 0.30      # 相对于本条曲线前段参考刚度
    # V2.0.2：对照实测曲线补齐的区分与鲁棒性参数
    severe_peak_drop: float = 0.25    # 达到此峰值占比跌幅的带载跌落禁止降级为 03
    severe_release_ratio: float = 0.35  # 达到此局部释放比例的带载跌落禁止降级为 03
    min_cycle_local_release: float = 0.015  # 粘滑单周期最小局部释放比（与 min_cycle_drop 一致）
    low_load_cycle_drop: float = 0.04      # 低载荷段(<loaded_fraction)过滤正常旋入/齿轮锯齿的周期跌幅门槛
    max_cycle_gap_deg: float = 25.0   # 强粘滑周期聚簇允许的最大相邻间隔角度
    weak_cycle_gap_deg: float = 8.0   # 弱波动簇(<2次达到single_drop)要求的紧密相邻间隔角度
    min_free_spin_deg: float = 3.0    # 窗口内失载空转平台最小连续转角
    mid_load_floor: float = 0.25      # 非早期中载荷严重失载的下界（填补 0.25–0.50 盲区）
    mid_load_release: float = 0.50    # 非早期中载荷严重失载的局部释放比阈值
    max_tail_jitter_deg: float = 0.15  # 尾段斜率计算允许的单步编码器微抖动倒转角
    # V2.0.4：根据全量 OK 报警审查报告补充的慢漂与小释放过滤
    max_early_drop_deg: float = 60.0  # 轻微早期回撤(<15%)允许的最大跨度，过滤超长快旋摩擦慢漂
    min_loaded_release: float = 0.10  # 轻微带载跌落(<10%峰值)所需的最小局部释放比

    def __post_init__(self):
        ratios = (
            self.min_cycle_drop, self.min_recovery, self.loaded_fraction,
            self.early_release, self.min_early_load, self.max_tail_ratio, self.severe_peak_drop,
            self.severe_release_ratio, self.min_cycle_local_release,
            self.low_load_cycle_drop, self.mid_load_floor, self.mid_load_release,
            self.min_loaded_release,
        )
        if not all(0 < v < 1 for v in ratios) or self.min_cycles < 2:
            raise ValueError('专项阈值要求比例在 (0, 1)，周期数至少 2')
        if not 0 <= self.near_static_deg < self.min_drop_deg:
            raise ValueError('静止容差不得为负，且必须小于最小回撤转角')
        if (
            self.max_cycle_gap_deg <= 0
            or not (0 < self.weak_cycle_gap_deg <= self.max_cycle_gap_deg)
            or self.min_free_spin_deg <= 0
            or self.max_tail_jitter_deg < 0
            or self.max_early_drop_deg <= 0
        ):
            raise ValueError('角度间隔、空转角与早期跨度阈值必须为正，且 weak_cycle_gap_deg <= max_cycle_gap_deg，抖动容差不得为负')


def drawdown_pairs(values: np.ndarray, floor: float) -> Iterator[Tuple[int, int]]:
    """滞回峰谷状态机。跌幅跨过噪声门槛后，直到反弹跨过同一门槛才结束一次回撤。"""
    peak = trough = 0
    falling = False
    for i in range(1, len(values)):
        if not falling:
            if values[i] > values[peak]:
                peak = i
            elif values[peak] - values[i] >= floor:
                falling, trough = True, i
        elif values[i] < values[trough]:
            trough = i
        elif values[i] - values[trough] >= floor:
            yield peak, trough
            falling, peak = False, i
    if falling:
        yield peak, trough


def _find_free_spin_runs(
    t: np.ndarray,
    theta: np.ndarray,
    start: int,
    end: int,
    *,
    prior_load: float,
    low_load: float,
    min_deg: float,
) -> List[Dict]:
    """检测曾建立显著载荷后跌至低载荷区并持续前转的失载空转段。"""
    seg_t = t[start:end + 1]
    seg_x = theta[start:end + 1]
    if len(seg_t) < 2:
        return []
    run_max = np.maximum.accumulate(seg_t)
    mask = (run_max >= prior_load) & (seg_t <= low_load) & (seg_t <= 0.40 * run_max)
    if not np.any(mask):
        return []

    ext = np.concatenate([[False], mask, [False]])
    bounds = np.diff(ext.astype(int))
    starts = np.where(bounds == 1)[0]
    ends = np.where(bounds == -1)[0] - 1

    runs: List[Dict] = []
    for s_rel, e_rel in zip(starts, ends):
        span_deg = float(seg_x[e_rel] - seg_x[s_rel])
        if span_deg < min_deg:
            continue
        collapse_idx = start + int(np.argmax(seg_t[:s_rel + 1]))
        reengage_max = float(np.max(seg_t[e_rel:])) if e_rel < len(seg_t) else float(seg_t[e_rel])
        runs.append({
            'start_idx': int(start + s_rel),
            'end_idx': int(start + e_rel),
            'collapse_idx': int(collapse_idx),
            'free_spin_start_angle': float(seg_x[s_rel]),
            'free_spin_end_angle': float(seg_x[e_rel]),
            'free_spin_deg': span_deg,
            'prior_load_ratio': float(run_max[s_rel]),
            'low_load_ratio': float(np.min(seg_t[s_rel:e_rel + 1])),
            'reengaged_load_ratio': reengage_max,
        })
    return runs


def screen_global_morphology(
    torque_med: np.ndarray,
    theta: np.ndarray,
    kp: Dict,
    *,
    limits: GlobalMorphologyLimits,
    process_mode: str = 'auto',
) -> Dict:
    """
    阶段一：总体曲线形态初筛（不依赖 T1/T2 几何分段）。
    快速拦截“一眼即异常”的整条波形：多次大幅失载、建载后长距离空转、大比例未恢复区间、峰后塌陷。
    """
    snug = int(kp.get('snug_idx', 0))
    t_peak = float(kp.get('T_peak', 0.0))
    if kp.get('theta_snug') is None or t_peak <= 1e-6 or len(theta) - snug < 4:
        return {'passed': True, 'is_gross_anomaly': False, 'flags': [], 'reasons': [], 'metrics': {}}

    x = theta[snug:]
    clamp_span = float(x[-1] - x[0])
    if clamp_span < 0.5:
        return {'passed': True, 'is_gross_anomaly': False, 'flags': [], 'reasons': [], 'metrics': {}}

    t = torque_med[snug:] / t_peak

    # 先按已验证停枪窗口切分有效活动段，避免把合法 T1 停枪重复计为大幅失载
    stop_windows = kp.get('stop_windows') or (
        [(int(kp.get('t1_start_idx', 0)), int(kp.get('t1_end_idx', 0)))]
        if kp.get('has_real_t1_stop')
        else []
    )
    if stop_windows:
        active_windows = []
        cursor = 0
        for s_raw, e_raw in sorted(stop_windows):
            s_rel = max(cursor, min(int(s_raw) - snug, len(t) - 1))
            e_rel = max(s_rel, min(int(e_raw) - snug, len(t) - 1))
            if s_rel > cursor:
                active_windows.append((cursor, s_rel))
            cursor = e_rel
        if len(t) - 1 > cursor:
            active_windows.append((cursor, len(t) - 1))
        if not active_windows:
            active_windows = [(0, len(t) - 1)]
    else:
        active_windows = [(0, len(t) - 1)]

    # 1. 有效活动段内大幅失载次数 & 2. 建载后低载长距离空转角度 & 3. 未恢复区间占比
    major_crash_count = 0
    max_crash_drop = 0.0
    post_load_free_spin_deg = 0.0
    under_peak_deg = 0.0
    active_span = 0.0
    for ws, we in active_windows:
        if we - ws < 1:
            continue
        seg_t = t[ws:we + 1]
        seg_x = x[ws:we + 1]
        for p, v in drawdown_pairs(seg_t, floor=0.03):
            if (seg_x[v] - seg_x[p]) < 0.2 or seg_t[p] <= 0:
                continue
            drop = float(seg_t[p] - seg_t[v])
            if drop >= limits.major_crash_drop and (drop / float(seg_t[p])) >= limits.major_crash_release:
                major_crash_count += 1
                if drop > max_crash_drop:
                    max_crash_drop = drop
        fs_runs = _find_free_spin_runs(
            t, x, ws, we,
            prior_load=limits.free_spin_prior_load,
            low_load=limits.free_spin_low_load,
            min_deg=0.0,
        )
        if fs_runs:
            post_load_free_spin_deg = max(
                post_load_free_spin_deg, max(r['free_spin_deg'] for r in fs_runs)
            )
        seg_rm = np.maximum.accumulate(seg_t)
        dx_pos = np.maximum(np.diff(seg_x), 0.0)
        under_mask = (seg_rm[:-1] >= limits.free_spin_prior_load) & (
            seg_t[:-1] < limits.under_peak_ratio_thresh * seg_rm[:-1]
        )
        under_peak_deg += float(np.sum(dx_pos[under_mask]))
        active_span += max(0.0, float(seg_x[-1] - seg_x[0]))
    under_peak_angle_ratio = float(under_peak_deg / active_span) if active_span > 1e-6 else 0.0

    # 4. 峰值后长距离塌陷
    peak_rel = int(np.argmax(t))
    post_peak_angle_ratio = max(0.0, float(x[-1] - x[peak_rel])) / clamp_span
    post_peak_drop_ratio = float(t[peak_rel] - t[-1])

    flags: List[str] = []
    reasons: List[str] = []
    # 已验证 stop_windows 已从 active_windows 中排除，故两步/三步模式下 >=2 次未解释大幅失载必拦截
    crash_limit = 1 if process_mode == 'single_step' else limits.max_major_crashes_two_step

    if major_crash_count >= crash_limit:
        flags.append('gross_multi_crash')
        reasons.append(f'夹紧段出现{major_crash_count}次大幅失载')
    if post_load_free_spin_deg >= limits.max_free_spin_deg:
        flags.append('gross_free_spin')
        reasons.append(f'建载后低载空转达{post_load_free_spin_deg:.1f}°')
    if under_peak_angle_ratio >= limits.max_under_peak_ratio and under_peak_deg >= limits.min_under_peak_deg:
        flags.append('gross_under_peak')
        reasons.append(f'未恢复区间占夹紧转角{under_peak_angle_ratio:.0%}')
    if post_peak_angle_ratio >= limits.post_peak_angle_ratio and post_peak_drop_ratio >= limits.post_peak_drop_ratio:
        flags.append('gross_post_peak_collapse')
        reasons.append(f'峰值后继续旋转{post_peak_angle_ratio:.0%}且跌落{post_peak_drop_ratio:.0%}')

    return {
        'passed': not flags,
        'is_gross_anomaly': bool(flags),
        'flags': flags,
        'reasons': reasons,
        'metrics': {
            'major_crash_count': int(major_crash_count),
            'max_crash_drop': float(max_crash_drop),
            'post_load_free_spin_deg': float(post_load_free_spin_deg),
            'under_peak_deg': float(under_peak_deg),
            'under_peak_angle_ratio': float(under_peak_angle_ratio),
            'post_peak_angle_ratio': float(post_peak_angle_ratio),
            'post_peak_drop_ratio': float(post_peak_drop_ratio),
            'clamp_span_deg': float(clamp_span),
            'crash_limit': int(crash_limit),
        },
    }


def _event(code, theta, start, end, value, threshold, **evidence):
    rule, description = _RULES[code]
    return {
        'code': code, 'rule': rule, 'description': description,
        'fault_hint': '疑似' + FAULT_NAMES[code],
        'severity': 'medium' if code == '03' else 'high',
        'value': float(value), 'threshold': float(threshold),
        'start_idx': int(start), 'end_idx': int(end),
        'start_angle': float(theta[start]), 'end_angle': float(theta[end]),
        'evidence': evidence,
    }


def _cluster_cycles(cycles, theta, max_gap_deg: float) -> List[List[Tuple[int, int, int, float]]]:
    """按相邻周期角度间隔将回撤-恢复周期聚簇，防止把远隔的孤立小波动拼成粘滑。"""
    if not cycles:
        return []
    clusters = [[cycles[0]]]
    for cur in cycles[1:]:
        prev_v = clusters[-1][-1][1]
        if float(theta[cur[0]] - theta[prev_v]) <= max_gap_deg:
            clusters[-1].append(cur)
        else:
            clusters.append([cur])
    return clusters


def _loss_events(t, theta, start, end, *, early_allowed, limits, single_drop, noise_floor):
    """t 为经中值去毛刺并按原始峰值缩放的扭矩。一个窗口不能跨越真实 T1。"""
    floor = max(noise_floor, limits.min_cycle_drop)
    pairs = [(start + p, start + v) for p, v in drawdown_pairs(t[start:end + 1], floor)]
    cycles = []
    heavy_slips = []
    other_losses = []
    heavy_starts = set()

    for i, (p, v) in enumerate(pairs):
        # 只允许恢复到下一次回撤之前，不把多次阶梯式缓跌误当成振荡。
        next_peak = pairs[i + 1][0] if i + 1 < len(pairs) else end
        angle = float(theta[v] - theta[p])
        if angle < limits.min_drop_deg or t[p] <= 0:
            continue
        drop = float(t[p] - t[v])
        load = float(t[p])
        local_release = drop / load
        recovery = float((t[next_peak] - t[v]) / drop)

        # 严重带载失载（如反复 35%-85% 跳牙/跌落）：绝不进入 03 粘滑周期簇，防止被覆盖删除
        is_heavy_slip = load >= limits.loaded_fraction and (
            drop >= limits.severe_peak_drop or local_release >= limits.severe_release_ratio
        )
        cycle_floor = limits.low_load_cycle_drop if load < limits.loaded_fraction else limits.min_cycle_drop
        if (
            not is_heavy_slip
            and load >= limits.min_early_load
            and recovery >= limits.min_recovery
            and drop >= cycle_floor
            and local_release >= limits.min_cycle_local_release
        ):
            cycles.append((p, v, next_peak, drop))

        if drop <= single_drop:
            continue
        early = early_allowed and (theta[p] - theta[start]) <= 0.5 * (theta[end] - theta[start])
        if early and load < limits.loaded_fraction:
            recovered = (
                float(np.max(t[v:end + 1])) >= t[p] - noise_floor
                if (drop >= 0.18 and local_release >= 0.80)
                else t[next_peak] >= t[p] - noise_floor
            )
            if (
                load < limits.min_early_load
                or local_release < limits.early_release
                or (drop < 0.15 and angle > limits.max_early_drop_deg)
                or not recovered
            ):
                continue
            code = '02'
        elif load >= limits.loaded_fraction:
            if drop < 0.10 and local_release < limits.min_loaded_release:
                continue
            code = '05'
        elif (not early) and load >= limits.mid_load_floor and local_release >= limits.mid_load_release and drop >= max(single_drop, 0.15):
            # 填补非早期中载荷（25%-50% 峰值）严重失载被 else: continue 静默丢弃的盲区
            code = '05'
            is_heavy_slip = True
        else:
            continue

        ev = _event(
            code, theta, p, v, drop, single_drop, load_ratio=load, drop_deg=angle,
            local_release=local_release, recovery_ratio=recovery, recovery_idx=next_peak,
        )
        if code == '05' and is_heavy_slip:
            heavy_slips.append(ev)
            heavy_starts.add(p)
        else:
            other_losses.append(ev)

    # 聚簇输出 03 粘滑（弱波动簇要求更紧密的角度间隔），仅移除同一簇内非严重失载的损失事件
    stick_slip_events = []
    clustered_members = set()
    for cluster in _cluster_cycles(cycles, theta, limits.max_cycle_gap_deg):
        if sum(1 for c in cluster if c[3] >= single_drop) >= 2:
            sub_clusters = [cluster]
        else:
            sub_clusters = _cluster_cycles(cluster, theta, limits.weak_cycle_gap_deg)
        for sub in sub_clusters:
            if len(sub) >= limits.min_cycles:
                clustered_members.update(p for p, _, _, _ in sub)
                stick_slip_events.append(_event(
                    '03', theta, sub[0][0], sub[-1][2], len(sub), limits.min_cycles,
                    cycle_count=len(sub), max_drop=max(c[3] for c in sub),
                    trough_indices=[c[1] for c in sub],
                ))
    other_losses = [e for e in other_losses if e['start_idx'] not in clustered_members or e['start_idx'] in heavy_starts]

    # 同窗多次大幅带载失载聚合为一条主 05 事件（保留全部次数与跌幅证据），单次保持原样
    slip_events = []
    if len(heavy_slips) == 1:
        slip_events.append(heavy_slips[0])
    elif len(heavy_slips) > 1:
        strongest = max(heavy_slips, key=lambda e: e['value'])
        ev = dict(strongest)
        ev['start_idx'] = min(e['start_idx'] for e in heavy_slips)
        ev['end_idx'] = max(e['end_idx'] for e in heavy_slips)
        ev['start_angle'] = float(theta[ev['start_idx']])
        ev['end_angle'] = float(theta[ev['end_idx']])
        ev['evidence'] = {
            **strongest['evidence'],
            'repeat_count': len(heavy_slips),
            'max_drop': float(strongest['value']),
            'drop_indices': [(e['start_idx'], e['end_idx']) for e in heavy_slips],
            'drop_angles': [(round(e['start_angle'], 2), round(e['end_angle'], 2)) for e in heavy_slips],
        }
        slip_events.append(ev)

    # 窗口内建载后低载长距离空转平台建模（作为 05 失载空转证据）
    fs_runs = _find_free_spin_runs(
        t, theta, start, end,
        prior_load=limits.mid_load_floor,
        low_load=0.15,
        min_deg=limits.min_free_spin_deg,
    )
    if fs_runs:
        longest = max(fs_runs, key=lambda r: r['free_spin_deg'])
        fs_meta = {
            'free_spin_deg': longest['free_spin_deg'],
            'prior_load_ratio': longest['prior_load_ratio'],
            'low_load_ratio': longest['low_load_ratio'],
            'reengaged_load_ratio': longest['reengaged_load_ratio'],
            'free_spin_start_angle': longest['free_spin_start_angle'],
            'free_spin_end_angle': longest['free_spin_end_angle'],
        }
        attached = False
        for ev in slip_events:
            if ev['start_idx'] <= longest['end_idx'] and ev['end_idx'] >= longest['collapse_idx']:
                ev['evidence'] = {**ev['evidence'], **fs_meta}
                ev['end_idx'] = max(ev['end_idx'], longest['end_idx'])
                ev['end_angle'] = float(theta[ev['end_idx']])
                attached = True
                break
        if not attached:
            drop_val = max(0.0, longest['prior_load_ratio'] - longest['low_load_ratio'])
            ev = _event(
                '05', theta, longest['collapse_idx'], longest['end_idx'],
                drop_val, single_drop,
                load_ratio=longest['prior_load_ratio'],
                drop_deg=float(theta[longest['end_idx']] - theta[longest['collapse_idx']]),
                local_release=drop_val / max(longest['prior_load_ratio'], 1e-6),
                **fs_meta,
            )
            slip_events.append(ev)

    return other_losses + slip_events + stick_slip_events


def _segment_ols_slope(
    x: np.ndarray, t: np.ndarray, a: float, b: float
) -> Optional[float]:
    """按原始采样顺序在目标角度区间 [a, b] 内做最小二乘斜率拟合（绝不排序）。"""
    in_bin = np.where((x >= a) & (x <= b))[0]
    if len(in_bin) >= 2:
        xs, ys = x[in_bin], t[in_bin]
    else:
        # 稀疏采样兜底：用区间前最后一个点与区间后第一个点做割线支撑（保持时间顺序）
        left = np.where(x < a)[0]
        right = np.where(x > b)[0]
        if len(left) == 0 or len(right) == 0:
            return None
        i0, i1 = int(left[-1]), int(right[0])
        if i1 <= i0:
            return None
        xs = np.array([x[i0], x[i1]], dtype=np.float64)
        ys = np.array([t[i0], t[i1]], dtype=np.float64)

    span = float(np.ptp(xs))
    if span < 0.05:
        return None
    dx = xs - float(np.mean(xs))
    denom = float(np.dot(dx, dx))
    if denom < 1e-12:
        return None
    dy = ys - float(np.mean(ys))
    slope = float(np.dot(dx, dy) / denom)
    return slope if np.isfinite(slope) else None


def _tail_ratio(t, theta, start, width, max_jitter_deg: float = 0.15):
    """三段角度 OLS 斜率中位数作参考；尾部两个半窗都要变软。容忍微抖动且绝不按角度排序。"""
    x = theta[start:]
    t_seg = t[start:]
    if len(x) < 8 or float(x[-1] - x[0]) < 2 * width:
        return None
    if np.any(np.diff(x) < -max_jitter_deg):
        return None

    split = float(x[-1]) - width
    if np.count_nonzero(x < split) < 4 or np.count_nonzero(x >= split) < 3:
        return None

    knots = np.r_[np.linspace(float(x[0]), split, 4), split + width / 2.0, float(x[-1])]
    slopes = []
    for k in range(5):
        s = _segment_ols_slope(x, t_seg, float(knots[k]), float(knots[k + 1]))
        if s is None:
            return None
        slopes.append(s)

    ref = float(np.median(slopes[:3]))
    if not 0 < ref <= 500 or not np.all(np.isfinite(slopes)):
        return None
    ratio = float(max(abs(slopes[3]), abs(slopes[4])) / ref)
    tail_candidates = np.where(x >= split)[0]
    tail_start_rel = int(tail_candidates[0]) if len(tail_candidates) > 0 else len(x) - 1
    return {
        'start_idx': int(start + tail_start_rel),
        'width_deg': float(width),
        'k_ref': ref,
        'tail_ratio': ratio,
        'tail_slopes': [float(slopes[3]), float(slopes[4])],
    }


def extract_focused(
    torque, theta, kp, features, *, limits, single_drop, noise_floor,
    min_plateau_deg, max_plateau_deg, plateau_ratio, require_stop, min_stall_samples,
    global_limits: Optional[GlobalMorphologyLimits] = None,
    process_mode: str = 'auto',
):
    """输入为去毛刺的有效信号；标准特征与原始峰值不被覆盖。"""
    snug, s, e = kp['snug_idx'], kp['t1_start_idx'], kp['t1_end_idx']
    stop = kp['has_real_t1_stop']
    g_limits = global_limits or GlobalMorphologyLimits()
    global_screen = screen_global_morphology(
        torque, theta, kp, limits=g_limits, process_mode=process_mode
    )
    if kp['theta_snug'] is None or theta[-1] - theta[snug] < 0.1:
        return {
            'fault_events': [], 'review_reason': '缺少有效夹紧转角',
            'tail_evidence': None, 'global_screen': global_screen,
        }

    t = torque / kp['T_peak']
    stop_windows = kp.get('stop_windows') or ([(s, e)] if stop else [])
    if stop_windows:
        windows = []
        cursor = snug
        for idx_w, (ws, we) in enumerate(sorted(stop_windows)):
            if ws > cursor:
                windows.append((cursor, ws, idx_w == 0))
            cursor = we
        if len(t) - 1 > cursor:
            windows.append((cursor, len(t) - 1, False))
    else:
        windows = [(snug, len(t) - 1, True)]
    events = []
    for first, last, early in windows:
        events.extend(_loss_events(
            t, theta, first, last, early_allowed=early, limits=limits,
            single_drop=single_drop, noise_floor=noise_floor,
        ))

    # 取 3°–8° 范围内的尾段窗口；剔除 T1e -> T1s 的弹性再加载陡墙，避免 k_ref 被虚高拉升。
    tail_start = e
    if stop:
        above = np.where(torque[e:] >= float(kp['T1s']))[0]
        if len(above) > 0:
            tail_start = e + int(above[0])
    span = theta[-1] - theta[tail_start]
    width = min(max_plateau_deg, max(min_plateau_deg, plateau_ratio * span))
    tail = (
        _tail_ratio(torque, theta, tail_start, width, max_jitter_deg=limits.max_tail_jitter_deg)
        if width >= 0.2
        else None
    )
    if tail is not None and tail['tail_ratio'] <= limits.max_tail_ratio:
        i = tail['start_idx']
        # 仅解释仍处于高载荷的持续软化，不把大幅失载后空转重复报为屈服。
        if min(t[i], t[-1]) >= 0.8 and not any(
            ev['code'] in ('03', '05') and ev['end_idx'] >= i for ev in events
        ):
            events.append(_event(
                '01', theta, i, len(t) - 1, 1 - tail['tail_ratio'], 1 - limits.max_tail_ratio,
                **tail,
            ))

    # 编码器可能仍有极小漂移。固定观察多点总跨度，避免一个量化点或 1kHz 慢速弹性建扭触发复核。
    window = min_stall_samples + 1
    near_static = (
        len(t) - e >= window and np.ptp(theta[-window:]) <= limits.near_static_deg
        and t[-1] - t[-window] > 0.10
    )
    mid_stall_thresh = max(15, min_stall_samples, int(0.05 * max(len(t) - snug, 1)))
    mid_stall = (
        features['s1_stall_samples'] >= mid_stall_thresh
        and features.get('s1_stall_torque_rise_ratio', 0.0) >= 0.30
    )
    review_reason = None
    if require_stop and not stop:
        review_reason = '指定两步工艺但未识别到真实停枪'
    elif near_static or mid_stall:
        review_reason = '显著增扭期间角度近乎不变'
    return {
        'fault_events': events, 'review_reason': review_reason,
        'tail_evidence': tail, 'global_screen': global_screen,
    }


def check_focused(features: Dict) -> Dict:
    """同一证据不通过旧规则投票；若阶段二未命中但总体初筛拦截，由初筛兜底报 NG。"""
    events = features.get('fault_events', [])
    reason = features.get('review_reason', '缺少原始扭矩–角度信号')
    global_screen = features.get('global_screen')
    gross = bool(global_screen and global_screen.get('is_gross_anomaly'))
    codes = list(dict.fromkeys(e['code'] for e in events))

    violations = list(events)
    if events:
        status = 'NG'
    elif gross:
        status = 'NG'
        metrics = global_screen.get('metrics', {})
        violations.append({
            'rule': 'global_morphology',
            'description': '总体曲线形态初筛异常：' + '、'.join(global_screen.get('reasons', [])),
            'fault_hint': '总体曲线形态显著异常',
            'severity': 'high',
            'value': float(max(metrics.get('major_crash_count', 0), 1)),
            'threshold': float(max(metrics.get('crash_limit', 1), 1)),
            'evidence': metrics,
        })
    elif reason:
        status = 'REVIEW'
    else:
        status = 'OK'

    skipped, passed = [], []
    for code, (rule, _) in _RULES.items():
        if code not in codes:
            unavailable = reason or (code == '01' and features.get('tail_evidence') is None)
            (skipped if unavailable else passed).append(rule)
    diagnosis = ['疑似' + FAULT_NAMES[code] for code in codes]
    if not events and gross:
        diagnosis.append('总体形态异常：' + '、'.join(global_screen.get('reasons', [])))
    if reason:
        diagnosis.append('需复核：' + reason)
    return {
        'status': status, 'is_anomaly': status != 'OK', 'fault_codes': codes,
        'fault_events': events, 'violations': violations,
        'passed_rules': passed, 'skipped_rules': skipped,
        'diagnosis': diagnosis or ['正常'],
        'global_screen': global_screen,
        'features': features,
    }
