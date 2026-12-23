"""
基于物理规则的拧紧曲线异常检测器 (V2.0.4)
Rule-based Tightening Curve Anomaly Detector (V2.0.4)

依据《拧紧过程特征说明书 V1.00》及 InfluxDB 原始 PF6000 曲线校准演进：
- 保留真实扭矩-角度 (T–θ) 物理域信息，不再仅依赖时间索引重采样
- 自适应贴合点 θ_snug 替代硬编码 20 N·m 截断；剥离峰后短角断电惯性卸荷
- 几何识别两/三步拧紧停枪窗口 stop_windows（兼容负向弹性回弹、单点尖刺及陡降缘修正）
- 提取 18 项过程特征（D² 预留为 None 供 V2.1 同组基线使用），严格区分 N/A (None) 与 0
- 提供兼容模式 legacy（12 条规则）与两阶段专项模式 focused（阶段一总体形态初筛 + 阶段二 01/02/03/05 事件检测）
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from focused_rules import (
    FocusedLimits,
    GlobalMorphologyLimits,
    check_focused,
    drawdown_pairs,
    extract_focused,
    screen_global_morphology,
)

__version__ = "2.0.4"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 18 项标准过程特征键名（对应《拧紧过程特征说明书 V1.00》）
PROCESS_FEATURE_KEYS: Tuple[str, ...] = (
    "dtheta1",
    "dtheta2",
    "k2",
    "g_min_s1",
    "g_min_s2",
    "a_min_s1",
    "rs_torque_mean",
    "rs_torque_std",
    "theta_snug",
    "delta",
    "dtheta_stop",
    "eta",
    "energy",
    "n_rev",
    "l_plat",
    "rho",
    "r_ratio",
    "d2",
)


def _median_filter_3(arr: np.ndarray) -> np.ndarray:
    """纯 NumPy 3 点中值滤波（仅用于峰值候选定位，不改变原始扭矩峰值读数）。"""
    if len(arr) < 3:
        return arr.copy()
    padded = np.pad(arr, (1, 1), mode="edge")
    stacked = np.vstack([padded[:-2], padded[1:-1], padded[2:]])
    return np.median(stacked, axis=0)


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """兼容 NumPy 1.x 与 2.x 的梯形数值积分。"""
    if len(y) < 2 or len(x) < 2:
        return 0.0
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(x)))


def _ols_slope(theta_seg: np.ndarray, torque_seg: np.ndarray) -> Optional[float]:
    """
    最小二乘线性回归斜率 dT/dθ（单位：N·m/°）。
    严格执行口径边界：角度跨度 < 0.1° 或 |slope| > 500 N·m/° 时返回 None (N/A)。
    """
    if len(theta_seg) < 2 or len(torque_seg) < 2:
        return None
    angle_span = float(np.max(theta_seg) - np.min(theta_seg))
    if angle_span < 0.1:
        return None
    x = theta_seg - float(np.mean(theta_seg))
    denom = float(np.dot(x, x))
    if denom < 1e-12:
        return None
    y = torque_seg - float(np.mean(torque_seg))
    slope = float(np.dot(x, y) / denom)
    if not np.isfinite(slope) or abs(slope) > 500.0:
        return None
    return slope


def _binned_min_slope(
    theta_seg: np.ndarray, torque_seg: np.ndarray, n_bins: int
) -> Optional[float]:
    """
    等样本分箱最小二乘回归斜率最小值（用于 g_min(S1) 8 箱、g_min(S2) 10 箱）。
    相邻箱共享边界点以防漏掉箱间跌落；不可识别时返回 None (N/A)。
    """
    n = len(theta_seg)
    if n < 4 or len(torque_seg) < 4:
        return None
    if float(np.max(theta_seg) - np.min(theta_seg)) < 0.1:
        return None

    actual_bins = min(n_bins, n // 2)
    if actual_bins < 1:
        return None

    edges = np.linspace(0, n - 1, actual_bins + 1).round().astype(int)
    valid_slopes: List[float] = []
    for b in range(actual_bins):
        s_idx = int(edges[b])
        e_idx = int(edges[b + 1])
        if e_idx <= s_idx:
            continue
        slope = _ols_slope(theta_seg[s_idx : e_idx + 1], torque_seg[s_idx : e_idx + 1])
        if slope is not None:
            valid_slopes.append(slope)

    if not valid_slopes:
        return None
    return float(min(valid_slopes))


def _find_local_maxima(arr: np.ndarray, start: int, end: int) -> List[int]:
    """
    在开区间 (start, end) 内查找局部极大值位置（兼容平顶峰，取下降前最后一个峰顶点）。
    """
    if end - start < 2:
        return []
    maxima: List[int] = []
    was_rising = False
    for i in range(start + 1, end):
        if arr[i] > arr[i - 1]:
            was_rising = True
        elif arr[i] < arr[i - 1]:
            if was_rising and (i - 1) > start:
                maxima.append(i - 1)
            was_rising = False
    if was_rising and end < len(arr) and arr[end] < arr[end - 1] and (end - 1) > start:
        maxima.append(end - 1)
    return maxima


class RuleBasedDetector:
    """
    基于物理规则的拧紧曲线异常检测器 (V2.0)

    核心检测维度：
    1. 自适应预处理与关键点识别：θ_snug、T1 停枪台阶、T2 肩部、T_peak
    2. 结构形态与单调性：rising_ratio、回撤幅度(amplitude_single / amplitude_total)、
       夹紧段反转波动(fluctuation / n_rev_clamp)
    3. 角度域斜率与平台：k2、分箱最小斜率 g_min(S1/S2)、屈服平台 L_plat、尾段软化 ρ
    4. 旋入与终拧控制：卡滞/倒转 a_min(S1)、快旋阻力 rs_torque_mean、过冲率 η
    """

    def __init__(
        self,
        min_torque_threshold: float = 20.0,
        target_length: int = 500,
        rising_ratio_threshold: float = 0.50,
        max_fluctuation_count: int = 3,
        fluctuation_sensitivity: float = 0.003,
        max_single_drop: float = 0.05,
        max_total_drop: float = 0.10,
        # V2.0 新增物理规则参数
        process_mode: str = "auto",
        min_t1_stop_angle: float = -3.0,
        max_t1_stop_angle: float = 5.0,
        max_shutoff_coast_deg: float = 2.5,
        drop_noise_floor: float = 0.005,
        min_slope_drop_ratio: float = 0.50,
        max_plateau_angle: float = 8.0,
        min_plateau_angle: float = 3.0,
        max_plateau_ratio: float = 0.25,
        min_tail_slope_ratio: float = 0.25,
        min_stall_samples: int = 5,
        max_angle_reversal_s1: float = 0.5,
        max_rundown_ratio: float = 0.035,
        max_overshoot_pct: float = 10.0,
        detection_mode: str = "legacy",
        focused_limits: Optional[FocusedLimits] = None,
        global_limits: Optional[GlobalMorphologyLimits] = None,
    ):
        """
        参数:
        - min_torque_threshold: V1.0 兼容字段（V2.0 默认使用自适应贴合点 θ_snug）
        - target_length: 标准化可视化曲线长度
        - rising_ratio_threshold: 上升段最小占比（0-1）
        - max_fluctuation_count: 夹紧段允许的最大连续负斜率段数（n_rev_clamp）
        - fluctuation_sensitivity: 负斜率判定噪声灵敏度系数（相对峰值）
        - max_single_drop: 峰谷回撤允许的最大单次下降幅度（相对峰值，默认 5%）
        - max_total_drop: 峰谷回撤允许的最大累计下降幅度（相对峰值，默认 10%）
        - process_mode: 工艺模式 ("auto" | "single_step" | "two_step")
        - max_t1_stop_angle: auto 模式下合法 T1 停枪台阶允许的最大转角漂移（°）
        - drop_noise_floor: 回撤状态机去噪阈值（相对峰值）
        - min_slope_drop_ratio: 分箱最小斜率负跌落比例阈值（相对 k2）
        - max_plateau_angle: L_plat 硬阈值（°）
        - min_plateau_angle: L_plat 与占比联判时的最小角度门槛（°）
        - max_plateau_ratio: L_plat 占 T1 后总角度的最大允许比例
        - min_tail_slope_ratio: 末段梯度比 ρ = k_tail / k2 的最小允许值
        - min_stall_samples: 卡滞判定所需连续无角度增量样本数（伴随扭矩显著上升）
        - max_angle_reversal_s1: S1 内允许的最大单点角度反转（°）
        - max_rundown_ratio: 快旋段均值占 T2 的最大允许比例
        - max_overshoot_pct: 允许的最大过冲率 η（%）
        - detection_mode: legacy 保持 V2.0 规则；focused 只判定 01/02/03/05 四类事件
        - focused_limits: 专项事件阈值（其余通用阈值仍从检测器传入）
        - global_limits: 阶段一总体曲线形态初筛阈值
        """
        if detection_mode not in ("legacy", "focused"):
            raise ValueError("detection_mode 必须为 'legacy' 或 'focused'")
        self.detection_mode = detection_mode
        self.focused_limits = focused_limits or FocusedLimits()
        self.global_limits = global_limits or GlobalMorphologyLimits()
        if process_mode not in ("auto", "single_step", "two_step"):
            raise ValueError(
                f"process_mode 必须为 'auto'、'single_step' 或 'two_step'，收到: {process_mode}"
            )

        self.min_torque_threshold = min_torque_threshold
        self.target_length = target_length
        self.rising_ratio_threshold = rising_ratio_threshold
        self.max_fluctuation_count = max_fluctuation_count
        self.fluctuation_sensitivity = fluctuation_sensitivity
        self.max_single_drop = max_single_drop
        self.max_total_drop = max_total_drop

        self.process_mode = process_mode
        self.min_t1_stop_angle = min_t1_stop_angle
        self.max_t1_stop_angle = max_t1_stop_angle
        self.max_shutoff_coast_deg = max_shutoff_coast_deg
        self.drop_noise_floor = drop_noise_floor
        self.min_slope_drop_ratio = min_slope_drop_ratio
        self.max_plateau_angle = max_plateau_angle
        self.min_plateau_angle = min_plateau_angle
        self.max_plateau_ratio = max_plateau_ratio
        self.min_tail_slope_ratio = min_tail_slope_ratio
        self.min_stall_samples = min_stall_samples
        self.max_angle_reversal_s1 = max_angle_reversal_s1
        self.max_rundown_ratio = max_rundown_ratio
        self.max_overshoot_pct = max_overshoot_pct

    @staticmethod
    def _clean_1d_signal(values: List[float]) -> Optional[np.ndarray]:
        """将输入转为 float64 数组，过滤/插值孤立非有限值；坏点超过 10% 返回 None。"""
        try:
            arr = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return None
        # 标量、嵌套通道不是一维信号；不能静默 flatten 后跨通道拼接。
        if arr.ndim != 1 or arr.size < 10:
            return None
        finite_mask = np.isfinite(arr)
        invalid_count = int(len(arr) - np.sum(finite_mask))
        if invalid_count == 0:
            return arr
        if invalid_count / len(arr) > 0.10 or int(np.sum(finite_mask)) < 2:
            return None
        idx = np.arange(len(arr))
        return np.interp(idx, idx[finite_mask], arr[finite_mask])

    def _detect_keypoints(
        self, torque: np.ndarray, theta: np.ndarray, angle_available: bool
    ) -> Dict:
        """
        依据说明书几何口径识别关键点：
        - peak_idx / T_peak（使用原始扭矩）
        - snug_idx（自适应贴合点 θ_snug）
        - t1_start_idx / t1_end_idx / has_real_t1_stop（真实停枪台阶或 25% 峰值回退）
        - t2_idx / T2（峰值前最后一个 ≥85% 峰值的稳定肩部局部极大，否则取峰值）
        """
        n = len(torque)
        peak_idx = int(np.argmax(torque))
        t_peak = float(torque[peak_idx])

        # 1. 自适应贴合点 θ_snug：max(4% 峰值, 基线 + 4*MAD, 0.25 N·m)，持续 3 点
        pre_peak = torque[:peak_idx]
        low_t = pre_peak[pre_peak < 0.05 * t_peak]
        if len(low_t) >= 5:
            baseline = float(np.median(low_t))
            mad = float(np.median(np.abs(low_t - baseline)))
            snug_thresh = max(0.04 * t_peak, baseline + 4.0 * mad, 0.25)
        else:
            snug_thresh = max(0.04 * t_peak, 0.25)

        snug_idx = None
        for i in range(0, peak_idx + 1):
            win_end = min(i + 3, peak_idx + 1)
            if np.all(torque[i:win_end] > snug_thresh):
                snug_idx = i
                break
        if snug_idx is None:
            above = np.where(torque[: peak_idx + 1] >= snug_thresh)[0]
            snug_idx = int(above[0]) if len(above) > 0 else 0

        # 2. T1 识别（停枪台阶优先，否则回退到贴合后首次达 25% 峰值）
        fallback_candidates = np.where(
            torque[snug_idx : peak_idx + 1] >= 0.25 * t_peak
        )[0]
        if len(fallback_candidates) > 0:
            fallback_t1 = snug_idx + int(fallback_candidates[0])
        else:
            fallback_t1 = (snug_idx + peak_idx) // 2

        t1_start_idx = fallback_t1
        t1_end_idx = fallback_t1
        has_real_t1_stop = False
        stop_windows: List[Tuple[int, int]] = []

        t_med = _median_filter_3(torque[: peak_idx + 1])

        if self.process_mode != "single_step" and (peak_idx - snug_idx) >= 5:
            raw_peaks = _find_local_maxima(t_med, snug_idx, peak_idx)
            prom_min = max(0.03 * t_peak, 0.8)
            drop_min = max(0.015 * t_peak, 0.5)

            seen_p = set()
            candidates: List[Tuple[int, int, float, float, float]] = []
            for cand in raw_peaks:
                lo = max(snug_idx + 1, cand - 1)
                hi = min(peak_idx - 1, cand + 1)
                p = lo + int(np.argmax(torque[lo : hi + 1]))
                if p in seen_p:
                    continue
                seen_p.add(p)

                t_p = float(torque[p])
                if not (0.08 * t_peak <= t_p <= 0.86 * t_peak):
                    continue

                # 用 3 点中值曲线 t_med 计算突显度与回落谷，避免单点尖刺截断 left_bound 导致 prom=0
                t_pm = float(t_med[cand])
                left_bound = cand
                while left_bound > snug_idx and t_med[left_bound - 1] <= t_pm:
                    left_bound -= 1
                left_min = float(np.min(t_med[left_bound : cand + 1]))

                right_bound = cand
                while right_bound < peak_idx and t_med[right_bound + 1] <= t_pm:
                    right_bound += 1
                if right_bound <= cand:
                    continue
                right_seg = t_med[cand : right_bound + 1]
                rel_v = int(np.argmin(right_seg))
                v = cand + rel_v
                right_min = float(right_seg[rel_v])

                valley_tol = max(0.005 * t_peak, 0.2)
                enforce_stop_angle = angle_available and (
                    self.process_mode == "auto" or self.detection_mode == "focused"
                )
                t1_end = v
                while t1_end < right_bound and t_med[t1_end + 1] <= right_min + valley_tol:
                    t1_end += 1

                # 若原始扭矩紧邻处更低，确保谷底点贴近真实谷底（绝不截断平底长塌陷）
                v_lo = max(p + 1, t1_end - 1)
                v_hi = min(peak_idx - 1, t1_end + 1)
                if v_hi >= v_lo:
                    t1_end_cand = v_lo + int(np.argmin(torque[v_lo : v_hi + 1]))
                    if torque[t1_end_cand] <= right_min + valley_tol:
                        t1_end = max(t1_end, t1_end_cand)

                # 在真实谷底 t1_end 确定后，仅对跨过停枪角度上界的候选修正平顶肩部陡降边缘
                cand_tp = t_p
                if (
                    enforce_stop_angle
                    and float(theta[t1_end] - theta[p]) > self.max_t1_stop_angle
                ):
                    onset_thresh = t_pm - max(0.03 * t_peak, 0.5)
                    onset_hits = np.where(t_med[cand:v] >= onset_thresh)[0]
                    if len(onset_hits) > 0:
                        p_onset = cand + int(onset_hits[-1])
                        dth_onset = float(theta[t1_end] - theta[p_onset])
                        if self.min_t1_stop_angle <= dth_onset <= self.max_t1_stop_angle:
                            p = p_onset
                            cand_tp = max(t_p, float(torque[p]))

                prominence = t_pm - max(left_min, right_min)
                post_drop = t_pm - right_min

                if prominence < prom_min or post_drop < drop_min:
                    continue
                if t_med[min(t1_end, len(t_med) - 1)] >= 0.995 * t_pm and torque[t1_end] >= 0.995 * cand_tp:
                    continue

                # 专项模式即使指定了两步，也不能把大角度打滑直接豁免为停枪；允许停枪期间轻微弹性回弹。
                if enforce_stop_angle:
                    dtheta_stop = float(theta[t1_end] - theta[p])
                    if dtheta_stop < self.min_t1_stop_angle or dtheta_stop > self.max_t1_stop_angle:
                        continue

                candidates.append((p, t1_end, prominence, post_drop, cand_tp))

            # 统计非重叠大幅窄角停顿/跌落候选
            heavy_cands = [
                c for c in sorted(candidates, key=lambda x: x[0])
                if c[3] >= max(0.15 * t_peak, 2.0) and (c[3] / max(c[4], 1e-6)) >= 0.35
            ]
            non_overlap_heavy: List[Tuple[int, int, float, float, float]] = []
            last_end = -1
            for c in heavy_cands:
                if c[0] > last_end:
                    non_overlap_heavy.append(c)
                    last_end = c[1]

            # 区分合法三步递进停枪（恰好 2 段、阶梯抬升 t_p2 >= 1.35 * t_p1 且首段 < 0.55 T_peak）与反复跳牙
            is_valid_staged_stops = (
                len(non_overlap_heavy) == 2
                and non_overlap_heavy[0][4] < 0.55 * t_peak
                and non_overlap_heavy[1][4] >= 1.35 * non_overlap_heavy[0][4]
                and non_overlap_heavy[1][4] <= 0.75 * t_peak
                and self.process_mode != "single_step"
            )

            stop_windows: List[Tuple[int, int]] = []
            if candidates and (len(non_overlap_heavy) < 2 or is_valid_staged_stops):
                best = max(candidates, key=lambda x: x[2])
                t1_start_idx, t1_end_idx = best[0], best[1]
                has_real_t1_stop = True
                if is_valid_staged_stops:
                    stop_windows = [(c[0], c[1]) for c in non_overlap_heavy]
                else:
                    stop_windows = [(t1_start_idx, t1_end_idx)]

        # 3. T2 识别（峰值前最后一个 ≥85% 峰值的稳定肩部局部极大；否则取峰值）
        t2_idx = peak_idx
        t2_val = t_peak

        if (peak_idx - t1_end_idx) >= 3:
            t2_candidates = _find_local_maxima(t_med, t1_end_idx, peak_idx)
            dip_min = max(0.01 * t_peak, 0.3)
            for cand in reversed(t2_candidates):
                lo = max(t1_end_idx + 1, cand - 1)
                hi = min(peak_idx - 1, cand + 1)
                q = lo + int(np.argmax(torque[lo : hi + 1]))
                t_q = float(torque[q])
                if t_q < 0.85 * t_peak:
                    continue
                if t_peak <= t_q * 1.005:
                    continue
                valley_after_q = float(np.min(torque[q : peak_idx + 1]))
                if valley_after_q < t_q - dip_min:
                    t2_idx = q
                    t2_val = t_q
                    break

        return {
            "snug_idx": int(snug_idx),
            "snug_threshold": float(snug_thresh),
            "t1_start_idx": int(t1_start_idx),
            "t1_end_idx": int(t1_end_idx),
            "has_real_t1_stop": bool(has_real_t1_stop),
            "t1_source": "observed" if has_real_t1_stop else "virtual",
            "stop_windows": stop_windows,
            "t2_idx": int(t2_idx),
            "peak_idx": int(peak_idx),
            "T_peak": float(t_peak),
            "T1s": float(torque[t1_start_idx]),
            "T1e": float(torque[t1_end_idx]),
            "T2": float(t2_val),
            "theta_snug": float(theta[snug_idx]) if angle_available else None,
            "theta_t1s": float(theta[t1_start_idx]) if angle_available else None,
            "theta_t1e": float(theta[t1_end_idx]) if angle_available else None,
            "theta_t2": float(theta[t2_idx]) if angle_available else None,
            "theta_peak": float(theta[peak_idx]) if angle_available else None,
            "active_length": int(n),
        }

    def preprocess_signals(
        self, torque_data: List[float], angle_data: List[float]
    ) -> Optional[Dict]:
        """
        V2.0 信号预处理：
        1. 清洗非有限值并对齐扭矩与角度长度
        2. 角度归零偏移，判断角度通道是否有效
        3. 截断最大角度之后的卸载/回弹尾段
        4. 识别关键点（θ_snug, T1s/T1e, T2, T_peak）
        5. 生成向后兼容的 500 点归一化夹紧段曲线（供可视化/兼容接口使用）
        """
        torque = self._clean_1d_signal(torque_data)
        angle = self._clean_1d_signal(angle_data)
        if torque is None or angle is None:
            return None

        if self.detection_mode == "focused" and len(torque) != len(angle):
            return None  # 两路信号不同步，不能判定回撤发生的角度
        min_len = min(len(torque), len(angle))
        if min_len < 10:
            return None
        torque = torque[:min_len]
        angle = angle[:min_len]

        theta = angle - angle[0]
        angle_available = bool(np.ptp(theta) >= 1e-6)
        raw_peak = float(np.max(torque))

        shutoff_coast_deg = 0.0
        if angle_available:
            # 最大角度可能连续出现，编码器停在同一刻度（含 ±0.01° 微抖）时扭矩仍可上升。
            # 只在未进入明显卸荷前保留保持段，避免把回弹后再触顶当成增扭。
            first = int(np.argmax(theta))
            end = first + 1
            peak_so_far = float(torque[first])
            while end < min_len and abs(float(theta[end] - theta[first])) <= 0.01:
                if float(torque[end]) < 0.95 * peak_so_far:
                    break
                if float(torque[end]) > peak_so_far:
                    peak_so_far = float(torque[end])
                end += 1
            active_end = first + int(np.argmax(torque[first:end])) + 1
            if active_end < 10:
                return None
            torque = torque[:active_end]
            theta = theta[:active_end]

            # 剥离峰后短角断电惯性卸荷段（PF6000 停枪后 0.1°–2.5° 内未再恢复的尾段，
            # 以及 2.5°–3.0° 内单调轻微续滑卸荷 <=15% 且几乎无反弹的尾段）
            pk = int(np.argmax(torque))
            t_pk = float(torque[pk])
            coast_deg = float(theta[-1] - theta[pk])
            if (
                pk < len(torque) - 1
                and 0.0 <= coast_deg <= self.max_shutoff_coast_deg + 0.5
                and t_pk > 1e-6
                and pk >= 9
            ):
                post = torque[pk:]
                rebound = float(np.max(post - np.minimum.accumulate(post)))
                is_standard_coast = (
                    coast_deg <= self.max_shutoff_coast_deg and rebound < 0.15 * t_pk
                )
                is_mild_extended_coast = (
                    coast_deg > self.max_shutoff_coast_deg
                    and rebound < 0.05 * t_pk
                    and (t_pk - float(post[-1])) <= 0.15 * t_pk
                )
                if (is_standard_coast or is_mild_extended_coast) and float(post[-1]) <= 0.98 * t_pk:
                    shutoff_coast_deg = coast_deg
                    torque = torque[: pk + 1]
                    theta = theta[: pk + 1]

        if float(np.max(torque)) <= 1e-6 or float(np.ptp(torque)) < 1e-6:
            return None

        keypoints = self._detect_keypoints(torque, theta, angle_available)
        keypoints.update(
            active_end_idx=len(torque) - 1,
            trimmed_sample_count=min_len - len(torque),
            raw_peak_torque=raw_peak,
            shutoff_coast_deg=float(shutoff_coast_deg),
        )
        snug_idx = keypoints["snug_idx"]

        # 生成兼容 V1.0 的 500 点归一化后贴合曲线
        post_snug_torque = torque[snug_idx:]
        if len(post_snug_torque) < 2:
            post_snug_torque = torque
        old_idx = np.linspace(0.0, len(post_snug_torque) - 1, len(post_snug_torque))
        new_idx = np.linspace(0.0, len(post_snug_torque) - 1, self.target_length)
        resampled = np.interp(new_idx, old_idx, post_snug_torque)

        min_val = float(np.min(resampled))
        max_val = float(np.max(resampled))
        if max_val - min_val < 1e-6:
            normalized = np.zeros(self.target_length, dtype=np.float32)
        else:
            normalized = ((resampled - min_val) / (max_val - min_val)).astype(np.float32)

        return {
            "torque": torque,
            "theta": theta,
            "angle_available": angle_available,
            "keypoints": keypoints,
            "normalized_curve": normalized,
        }

    def preprocess_curve(
        self, torque_data: List[float], angle_data: List[float]
    ) -> Optional[np.ndarray]:
        """向后兼容接口：返回预处理后的固定长度归一化曲线，无效则返回 None。"""
        bundle = self.preprocess_signals(torque_data, angle_data)
        if bundle is None:
            return None
        return bundle["normalized_curve"]

    def _analyze_drawdowns(
        self, segments: List[np.ndarray], scale: float
    ) -> Dict[str, float]:
        """
        峰谷回撤状态机分析：
        - 同时捕获陡降与缓慢持续跌落（修复 V1.0 单点差分漏检缓跌的缺陷）
        - 使用 drop_noise_floor 过滤传感器量化噪声
        - 按分段传入，自然跳过合法的 T1 停枪台阶
        """
        if scale <= 1e-12:
            return {"max_single_drop": 0.0, "total_drop": 0.0, "drop_count": 0}

        drops: List[float] = []
        floor = self.drop_noise_floor

        for raw_seg in segments:
            if len(raw_seg) < 2:
                continue
            seg = raw_seg / scale
            drops.extend(float(seg[p] - seg[v]) for p, v in drawdown_pairs(seg, floor))

        if not drops:
            return {"max_single_drop": 0.0, "total_drop": 0.0, "drop_count": 0}
        return {
            "max_single_drop": float(max(drops)),
            "total_drop": float(sum(drops)),
            "drop_count": int(len(drops)),
        }

    def _count_negative_slope_runs(
        self,
        segments: List[Tuple[np.ndarray, np.ndarray]],
        angle_available: bool,
        noise_tol: float,
    ) -> int:
        """
        统计 dT/dθ < 0（或无角度时 ΔT < 0）且满足噪声门槛、长度至少 2 个连续窗口的段数。
        """
        total_runs = 0
        for t_seg, th_seg in segments:
            if len(t_seg) < 3:
                continue
            dt = np.diff(t_seg)
            if angle_available:
                dth = np.diff(th_seg)
                is_neg = (dth > 1e-4) & (dt < -noise_tol)
            else:
                is_neg = dt < -noise_tol

            if not np.any(is_neg):
                continue

            extended = np.concatenate([[False], is_neg, [False]])
            boundaries = np.diff(extended.astype(int))
            starts = np.where(boundaries == 1)[0]
            ends = np.where(boundaries == -1)[0]
            for s, e in zip(starts, ends):
                if (e - s) >= 2:
                    total_runs += 1
        return int(total_runs)

    def _compute_plateau(
        self,
        theta_seg: np.ndarray,
        torque_seg: np.ndarray,
        k2: Optional[float],
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        计算 T1 后低斜率平台最长连续角度 L_plat = max run(|k| < 0.1 * k2)。
        采用自适应步进窗口（窗口跨度 >= max(0.2°, span/40) 且 >= 3 点），
        确保不同采样率下斜率回归稳定且满足 >= 0.1° 的口径要求。
        """
        if k2 is None or k2 <= 0.0 or len(theta_seg) < 4:
            return None, None
        span_post_t1 = float(theta_seg[-1] - theta_seg[0])
        if span_post_t1 < 0.2:
            return None, None

        step_angle = max(0.2, span_post_t1 / 40.0)
        windows: List[Tuple[int, int, Optional[float]]] = []
        n = len(theta_seg)
        i = 0
        while i < n - 2:
            j = i + 2
            while j < n - 1 and (theta_seg[j] - theta_seg[i]) < step_angle:
                j += 1
            slope = _ols_slope(theta_seg[i : j + 1], torque_seg[i : j + 1])
            windows.append((i, j, slope))
            if j >= n - 1:
                break
            i = j

        if not windows:
            return None, None

        valid_count = sum(1 for _, _, s in windows if s is not None)
        if valid_count == 0:
            return None, None

        slope_limit = 0.1 * k2
        max_plat = 0.0
        run_start_idx: Optional[int] = None
        run_end_idx: Optional[int] = None

        for w_start, w_end, slope in windows:
            if slope is not None and abs(slope) < slope_limit:
                if run_start_idx is None:
                    run_start_idx = w_start
                run_end_idx = w_end
            else:
                if run_start_idx is not None and run_end_idx is not None:
                    plat = float(theta_seg[run_end_idx] - theta_seg[run_start_idx])
                    if plat > max_plat:
                        max_plat = plat
                run_start_idx = None
                run_end_idx = None

        if run_start_idx is not None and run_end_idx is not None:
            plat = float(theta_seg[run_end_idx] - theta_seg[run_start_idx])
            if plat > max_plat:
                max_plat = plat

        l_plat = float(max(0.0, max_plat))
        l_plat_ratio = float(l_plat / span_post_t1) if span_post_t1 > 0 else None
        return l_plat, l_plat_ratio

    def _analyze_s1_stall(
        self,
        torque: np.ndarray,
        theta: np.ndarray,
        segments: List[Tuple[int, int]],
        t_peak: float,
        angle_available: bool,
    ) -> Tuple[int, float]:
        """
        检测夹紧过程中持续角度卡滞（连续多点 Δθ <= 1e-4 且扭矩显著上升 > 3% T_peak），
        避免编码器单点量化 Δθ=0 产生误报。
        """
        if not angle_available or t_peak <= 1e-6:
            return 0, 0.0

        max_stall_len = 0
        max_rise_ratio = 0.0
        min_torque_rise = 0.15 * t_peak

        for seg_start, seg_end in segments:
            if seg_end - seg_start < 2:
                continue
            dth = np.diff(theta[seg_start : seg_end + 1])
            stalled = dth <= 1e-4
            if not np.any(stalled):
                continue

            extended = np.concatenate([[False], stalled, [False]])
            boundaries = np.diff(extended.astype(int))
            starts = np.where(boundaries == 1)[0]
            ends = np.where(boundaries == -1)[0]
            for s, e in zip(starts, ends):
                run_len = int(e - s)
                t0 = float(torque[seg_start + s])
                t1 = float(torque[seg_start + e])
                rise = t1 - t0
                if rise > min_torque_rise and run_len > max_stall_len:
                    max_stall_len = run_len
                    max_rise_ratio = float(rise / t_peak)

        return max_stall_len, max_rise_ratio

    def _extract_features_legacy_1d(self, curve: np.ndarray) -> Dict:
        """向后兼容：直接传入一维归一化数组时提取基础特征，角度类特征置为 None。"""
        curve = np.asarray(curve, dtype=np.float64).ravel()
        features: Dict[str, Optional[Union[float, int, bool]]] = {
            k: None for k in PROCESS_FEATURE_KEYS
        }
        max_torque = float(np.max(curve)) if len(curve) > 0 else 0.0
        max_idx = int(np.argmax(curve)) if len(curve) > 0 else 0
        end_idx = max(len(curve) - 1, 0)
        rising_ratio = float(max_idx / end_idx) if end_idx > 0 else 0.0

        drop_info = self._analyze_drawdowns([curve], scale=max(max_torque, 1e-6))
        noise_tol = max(self.fluctuation_sensitivity * max(max_torque, 1.0) * 0.5, 1e-4)
        n_rev = self._count_negative_slope_runs(
            [(curve, np.zeros_like(curve))], angle_available=False, noise_tol=noise_tol
        )

        features.update(
            {
                "n_rev": n_rev,
                "n_rev_clamp": n_rev,
                "max_torque": max_torque,
                "peak_torque_raw": max_torque,
                "t1_torque_raw": None,
                "t2_torque_raw": max_torque,
                "has_real_t1_stop": False,
                "max_idx": max_idx,
                "start_idx": 0,
                "end_idx": end_idx,
                "curve_length": len(curve),
                "rising_ratio": rising_ratio,
                "max_single_drop": drop_info["max_single_drop"],
                "total_drop": drop_info["total_drop"],
                "drop_count": drop_info["drop_count"],
                "fluctuation_count": n_rev,
                "is_monotonic": (
                    drop_info["max_single_drop"] <= self.max_single_drop
                    and drop_info["total_drop"] <= self.max_total_drop
                ),
                "l_plat_ratio": None,
                "rs_sample_count": 0,
                "s1_stall_samples": 0,
                "s1_stall_torque_rise_ratio": 0.0,
                "global_screen": None,
            }
        )
        return features

    def extract_features(self, data: Union[Dict, np.ndarray]) -> Dict:
        """
        提取全部 18 项过程特征及 V1.0 兼容指标。
        支持传入 preprocess_signals 返回的字典（V2.0）或一维归一化数组（V1.0 兼容）。
        """
        if not isinstance(data, dict):
            return self._extract_features_legacy_1d(data)

        torque: np.ndarray = data["torque"]
        theta: np.ndarray = data["theta"]
        angle_available: bool = data["angle_available"]
        kp: Dict = data["keypoints"]
        norm_curve: np.ndarray = data["normalized_curve"]

        snug_idx = kp["snug_idx"]
        t1_start_idx = kp["t1_start_idx"]
        t1_end_idx = kp["t1_end_idx"]
        has_real_t1_stop = kp["has_real_t1_stop"]
        t2_idx = kp["t2_idx"]
        peak_idx = kp["peak_idx"]
        t_peak = kp["T_peak"]
        t2_val = kp["T2"]

        # 01 / 02: Δθ1, Δθ2
        dtheta1 = (
            float(theta[t1_start_idx] - theta[snug_idx]) if angle_available else None
        )
        dtheta2 = (
            float(theta[t2_idx] - theta[t1_end_idx]) if angle_available else None
        )

        # 03: k2 (T1e -> T2 最小二乘斜率)
        k2 = (
            _ols_slope(theta[t1_end_idx : t2_idx + 1], torque[t1_end_idx : t2_idx + 1])
            if angle_available
            else None
        )

        # 04 / 05: g_min(S1) 8 箱, g_min(S2) 10 箱
        g_min_s1 = (
            _binned_min_slope(
                theta[snug_idx : t1_start_idx + 1],
                torque[snug_idx : t1_start_idx + 1],
                n_bins=8,
            )
            if angle_available
            else None
        )
        g_min_s2 = (
            _binned_min_slope(
                theta[t1_end_idx : t2_idx + 1],
                torque[t1_end_idx : t2_idx + 1],
                n_bins=10,
            )
            if angle_available
            else None
        )

        # 06: a_min(S1) 逐点最小角度增量
        a_min_s1: Optional[float] = None
        if angle_available and (t1_start_idx - snug_idx) >= 3:
            dth_s1 = np.diff(theta[snug_idx : t1_start_idx + 1])
            if len(dth_s1) >= 3 and float(np.max(dth_s1)) > 0.0:
                a_min_s1 = float(np.min(dth_s1))

        # 07 / 08: rs_torque_mean, rs_torque_std (i < snug_idx 且 T < 0.05 * T2)
        rs_torque_mean: Optional[float] = None
        rs_torque_std: Optional[float] = None
        rs_sample_count = 0
        if snug_idx > 0 and t2_val > 1e-6:
            pre_snug = torque[:snug_idx]
            rs_vals = pre_snug[pre_snug < 0.05 * t2_val]
            rs_sample_count = int(len(rs_vals))
            if rs_sample_count >= 1:
                rs_torque_mean = float(np.mean(rs_vals))
            if rs_sample_count >= 2:
                rs_torque_std = float(np.std(rs_vals))

        # 09: θ_snug
        theta_snug = float(theta[snug_idx]) if angle_available else None

        # 10 / 11: δ, Δθ_stop（仅在识别到真实停枪台阶时有效）
        delta: Optional[float] = None
        dtheta_stop: Optional[float] = None
        if has_real_t1_stop and torque[t1_start_idx] > 1e-6:
            delta = float(
                (torque[t1_start_idx] - torque[t1_end_idx]) / torque[t1_start_idx] * 100.0
            )
            if angle_available:
                dtheta_stop = float(theta[t1_end_idx] - theta[t1_start_idx])

        # 12: η 过冲率
        eta: Optional[float] = (
            float((t_peak - t2_val) / t2_val * 100.0) if t2_val > 1e-6 else None
        )

        # 13: E 峰值前拧紧做功 (J)
        energy: Optional[float] = None
        if angle_available and peak_idx >= 2:
            theta_rad = np.deg2rad(theta[: peak_idx + 1])
            energy = _trapezoid(torque[: peak_idx + 1], theta_rad)

        # 14: n_rev（全曲线）与 n_rev_clamp（夹紧段，剔除合法停枪台阶）
        # stall_ranges 额外剔除 T1e -> 回载至 98% T1s 的弹性再加载段，避免硬连接停枪后 Δθ≈0° 误触发 REVIEW
        stop_windows = kp.get("stop_windows") or (
            [(t1_start_idx, t1_end_idx)] if has_real_t1_stop else []
        )
        if stop_windows:
            stall_ranges: List[Tuple[int, int]] = []
            cursor = snug_idx
            for ws, we in sorted(stop_windows):
                if ws > cursor:
                    stall_ranges.append((cursor, ws))
                reload_target = 0.98 * float(torque[ws])
                rel = np.where(torque[we : peak_idx + 1] >= reload_target)[0]
                cursor = (we + int(rel[0])) if len(rel) > 0 else peak_idx
            if peak_idx > cursor:
                stall_ranges.append((cursor, peak_idx))
        else:
            stall_ranges = [(snug_idx, peak_idx)]

        if has_real_t1_stop:
            full_segments = [
                (torque[: t1_start_idx + 1], theta[: t1_start_idx + 1]),
                (torque[t1_end_idx:], theta[t1_end_idx:]),
            ]
            clamp_segments = [
                (torque[snug_idx : t1_start_idx + 1], theta[snug_idx : t1_start_idx + 1]),
                (torque[t1_end_idx:], theta[t1_end_idx:]),
            ]
            drawdown_segments = [
                torque[snug_idx : t1_start_idx + 1],
                torque[t1_end_idx:],
            ]
        else:
            full_segments = [(torque, theta)]
            clamp_segments = [(torque[snug_idx:], theta[snug_idx:])]
            drawdown_segments = [torque[snug_idx:]]

        n_rev = self._count_negative_slope_runs(
            full_segments, angle_available=angle_available, noise_tol=0.02
        )
        clamp_noise_tol = max(self.fluctuation_sensitivity * t_peak * 0.5, 0.02)
        n_rev_clamp = self._count_negative_slope_runs(
            clamp_segments, angle_available=angle_available, noise_tol=clamp_noise_tol
        )

        # 15: L_plat
        l_plat: Optional[float] = None
        l_plat_ratio: Optional[float] = None
        if angle_available and k2 is not None and k2 > 0.0:
            l_plat, l_plat_ratio = self._compute_plateau(
                theta[t1_end_idx:], torque[t1_end_idx:], k2
            )

        # 16: ρ = k_tail / k2（峰值前末 20% 角度回归斜率 / k2）
        rho: Optional[float] = None
        if angle_available and k2 is not None and k2 > 1e-6:
            span_s2_peak = float(theta[peak_idx] - theta[t1_end_idx])
            if span_s2_peak >= 0.5:
                tail_theta_start = float(theta[peak_idx]) - 0.20 * span_s2_peak
                th_s2_peak = theta[t1_end_idx : peak_idx + 1]
                tq_s2_peak = torque[t1_end_idx : peak_idx + 1]
                tail_mask = th_s2_peak >= tail_theta_start
                if int(np.sum(tail_mask)) >= 2:
                    k_tail = _ols_slope(th_s2_peak[tail_mask], tq_s2_peak[tail_mask])
                    if k_tail is not None:
                        rho = float(k_tail / k2)

        # 17: r = Δθ1 / (Δθ1 + Δθ2)
        r_ratio: Optional[float] = None
        if dtheta1 is not None and dtheta2 is not None and (dtheta1 + dtheta2) > 0.0:
            r_ratio = float(dtheta1 / (dtheta1 + dtheta2))

        # 18: D²（V2.1 同组基线预留）
        d2 = None

        # 上升段占比（优先角度域，退化到索引域）
        if angle_available:
            post_snug_angle_span = float(theta[-1] - theta[snug_idx])
            if post_snug_angle_span > 0.1:
                rising_ratio = float(
                    (theta[peak_idx] - theta[snug_idx]) / post_snug_angle_span
                )
            else:
                denom_idx = max(len(torque) - 1 - snug_idx, 1)
                rising_ratio = float((peak_idx - snug_idx) / denom_idx)
        else:
            denom_idx = max(len(torque) - 1 - snug_idx, 1)
            rising_ratio = float((peak_idx - snug_idx) / denom_idx)
        rising_ratio = float(np.clip(rising_ratio, 0.0, 1.0))

        # 峰谷回撤分析
        drop_info = self._analyze_drawdowns(drawdown_segments, scale=t_peak)

        # 持续角度卡滞分析
        s1_stall_samples, s1_stall_torque_rise_ratio = self._analyze_s1_stall(
            torque, theta, stall_ranges, t_peak, angle_available
        )

        # 组装完整特征字典
        features = {
            # 18 项过程特征
            "dtheta1": dtheta1,
            "dtheta2": dtheta2,
            "k2": k2,
            "g_min_s1": g_min_s1,
            "g_min_s2": g_min_s2,
            "a_min_s1": a_min_s1,
            "rs_torque_mean": rs_torque_mean,
            "rs_torque_std": rs_torque_std,
            "theta_snug": theta_snug,
            "delta": delta,
            "dtheta_stop": dtheta_stop,
            "eta": eta,
            "energy": energy,
            "n_rev": n_rev,
            "l_plat": l_plat,
            "rho": rho,
            "r_ratio": r_ratio,
            "d2": d2,
            # V2.0 辅助与诊断特征
            "n_rev_clamp": n_rev_clamp,
            "l_plat_ratio": l_plat_ratio,
            "rs_sample_count": rs_sample_count,
            "s1_stall_samples": s1_stall_samples,
            "s1_stall_torque_rise_ratio": s1_stall_torque_rise_ratio,
            "peak_torque_raw": float(t_peak),
            "t1_torque_raw": float(kp["T1s"]),
            "t2_torque_raw": float(t2_val),
            "has_real_t1_stop": bool(has_real_t1_stop),
            "t1_source": "observed" if has_real_t1_stop else "virtual",
            "stop_windows": kp.get("stop_windows", []),
            # V1.0 兼容字段
            "max_torque": float(np.max(norm_curve)) if len(norm_curve) > 0 else 1.0,
            "max_idx": int(np.argmax(norm_curve)) if len(norm_curve) > 0 else 0,
            "start_idx": 0,
            "end_idx": max(len(norm_curve) - 1, 0),
            "curve_length": len(norm_curve),
            "rising_ratio": rising_ratio,
            "max_single_drop": drop_info["max_single_drop"],
            "total_drop": drop_info["total_drop"],
            "drop_count": drop_info["drop_count"],
            "fluctuation_count": n_rev_clamp,
            "is_monotonic": (
                drop_info["max_single_drop"] <= self.max_single_drop
                and drop_info["total_drop"] <= self.max_total_drop
            ),
        }
        torque_med = _median_filter_3(torque)
        if self.detection_mode == "focused":
            features.update(extract_focused(
                torque_med, theta, kp, features,
                limits=self.focused_limits, single_drop=self.max_single_drop,
                noise_floor=self.drop_noise_floor, min_plateau_deg=self.min_plateau_angle,
                max_plateau_deg=self.max_plateau_angle, plateau_ratio=self.max_plateau_ratio,
                require_stop=self.process_mode == "two_step", min_stall_samples=self.min_stall_samples,
                global_limits=self.global_limits, process_mode=self.process_mode,
            ))
        else:
            features["global_screen"] = screen_global_morphology(
                torque_med, theta, kp, limits=self.global_limits, process_mode=self.process_mode
            )
        return features

    def check_rules(self, features: Dict) -> Dict:
        """
        执行 V2.0 全部物理规则检查（对 N/A 特征安全跳过，不将 N/A 当作 0 处理）。
        """
        if self.detection_mode == "focused":
            return check_focused(features)

        violations: List[Dict] = []
        passed_rules: List[str] = []
        skipped_rules: List[str] = []

        # 1. 上升段占比
        rising_ratio = features.get("rising_ratio")
        if rising_ratio is None:
            skipped_rules.append("rising_ratio")
        elif rising_ratio < self.rising_ratio_threshold:
            violations.append(
                {
                    "rule": "rising_ratio",
                    "description": "上升段占比过低",
                    "fault_hint": "滑牙/脱帽/提前卸荷",
                    "value": float(rising_ratio),
                    "threshold": float(self.rising_ratio_threshold),
                    "severity": "high",
                }
            )
        else:
            passed_rules.append("rising_ratio")

        # 2. 单次下降幅度（峰谷回撤）
        max_single_drop = features.get("max_single_drop")
        if max_single_drop is None:
            skipped_rules.append("amplitude_single")
        elif max_single_drop > self.max_single_drop:
            violations.append(
                {
                    "rule": "amplitude_single",
                    "description": "单次下降幅度过大",
                    "fault_hint": "滑扣/脱帽/扭矩跌落",
                    "value": float(max_single_drop),
                    "threshold": float(self.max_single_drop),
                    "severity": "high",
                }
            )
        else:
            passed_rules.append("amplitude_single")

        # 3. 累计下降幅度
        total_drop = features.get("total_drop")
        if total_drop is None:
            skipped_rules.append("amplitude_total")
        elif total_drop > self.max_total_drop:
            violations.append(
                {
                    "rule": "amplitude_total",
                    "description": "累计下降幅度过大",
                    "fault_hint": "持续打滑/多次跌落",
                    "value": float(total_drop),
                    "threshold": float(self.max_total_drop),
                    "severity": "high",
                }
            )
        else:
            passed_rules.append("amplitude_total")

        # 4. 夹紧段波动反转次数 (n_rev_clamp)
        fluctuation_count = features.get("fluctuation_count")
        if fluctuation_count is None:
            skipped_rules.append("fluctuation")
        elif fluctuation_count > self.max_fluctuation_count:
            violations.append(
                {
                    "rule": "fluctuation",
                    "description": "夹紧段负斜率波动次数过多",
                    "fault_hint": "粘滑/尖叫/二次贴合",
                    "value": float(fluctuation_count),
                    "threshold": float(self.max_fluctuation_count),
                    "severity": "medium",
                }
            )
        else:
            passed_rules.append("fluctuation")

        # 5. 第二步回归斜率 k2 非正
        k2 = features.get("k2")
        if k2 is None:
            skipped_rules.append("k2_non_positive")
        elif k2 <= 0.0:
            violations.append(
                {
                    "rule": "k2_non_positive",
                    "description": "终拧段刚度斜率 k2 非正",
                    "fault_hint": "终拧滑牙/空转失效",
                    "value": float(k2),
                    "threshold": 0.0,
                    "severity": "high",
                }
            )
        else:
            passed_rules.append("k2_non_positive")

        # 6. 第二步分箱最小斜率 g_min(S2)
        g_min_s2 = features.get("g_min_s2")
        if g_min_s2 is None or k2 is None or k2 <= 0.0:
            skipped_rules.append("g_min_s2")
        else:
            s2_thresh = min(-self.min_slope_drop_ratio * k2, -0.05)
            if g_min_s2 < s2_thresh:
                violations.append(
                    {
                        "rule": "g_min_s2",
                        "description": "终拧段分箱斜率显著为负",
                        "fault_hint": "终拧打滑/扭矩回落",
                        "value": float(g_min_s2),
                        "threshold": float(s2_thresh),
                        "severity": "high",
                    }
                )
            else:
                passed_rules.append("g_min_s2")

        # 7. 第一步分箱最小斜率 g_min(S1)
        g_min_s1 = features.get("g_min_s1")
        if g_min_s1 is None or k2 is None or k2 <= 0.0:
            skipped_rules.append("g_min_s1")
        else:
            s1_thresh = min(-self.min_slope_drop_ratio * k2, -0.05)
            if g_min_s1 < s1_thresh:
                violations.append(
                    {
                        "rule": "g_min_s1",
                        "description": "第一步分箱斜率显著为负",
                        "fault_hint": "第一步跌落/屈服前兆/螺纹干涉",
                        "value": float(g_min_s1),
                        "threshold": float(s1_thresh),
                        "severity": "medium",
                    }
                )
            else:
                passed_rules.append("g_min_s1")

        # 8. 屈服/滑牙低斜率平台 L_plat
        l_plat = features.get("l_plat")
        l_plat_ratio = features.get("l_plat_ratio")
        if l_plat is None:
            skipped_rules.append("yield_plateau")
        else:
            ratio_val = float(l_plat_ratio) if l_plat_ratio is not None else 0.0
            hit_hard = l_plat >= self.max_plateau_angle
            hit_rel = (
                l_plat >= self.min_plateau_angle and ratio_val >= self.max_plateau_ratio
            )
            if hit_hard or hit_rel:
                eff_thresh = (
                    self.max_plateau_angle if hit_hard else self.min_plateau_angle
                )
                violations.append(
                    {
                        "rule": "yield_plateau",
                        "description": "T1 后出现过长低斜率平台 (L_plat)",
                        "fault_hint": "屈服/压溃/滑牙平台",
                        "value": float(l_plat),
                        "threshold": float(eff_thresh),
                        "severity": "high",
                    }
                )
            else:
                passed_rules.append("yield_plateau")

        # 9. 尾段梯度比 ρ = k_tail / k2
        rho = features.get("rho")
        dtheta2 = features.get("dtheta2")
        if rho is None or (dtheta2 is not None and dtheta2 < 2.0):
            skipped_rules.append("tail_softening")
        elif rho < self.min_tail_slope_ratio:
            violations.append(
                {
                    "rule": "tail_softening",
                    "description": "尾段斜率比 ρ 过低（尾段明显变软）",
                    "fault_hint": "尾段变软/屈服/滑牙",
                    "value": float(rho),
                    "threshold": float(self.min_tail_slope_ratio),
                    "severity": "high",
                }
            )
        else:
            passed_rules.append("tail_softening")

        # 10. 旋入卡滞 / 角度反转 (a_min_s1 & 持续卡滞)
        a_min_s1 = features.get("a_min_s1")
        s1_stall_samples = int(features.get("s1_stall_samples", 0) or 0)
        if a_min_s1 is None and s1_stall_samples == 0:
            skipped_rules.append("angle_stall")
        elif a_min_s1 is not None and a_min_s1 < -self.max_angle_reversal_s1:
            violations.append(
                {
                    "rule": "angle_stall",
                    "description": "第一步角度出现异常倒转",
                    "fault_hint": "旋入受阻/咬死/角度通道卡住",
                    "value": float(a_min_s1),
                    "threshold": float(-self.max_angle_reversal_s1),
                    "severity": "medium",
                }
            )
        elif s1_stall_samples >= self.min_stall_samples:
            violations.append(
                {
                    "rule": "angle_stall",
                    "description": "夹紧段角度持续卡滞但扭矩显著上升",
                    "fault_hint": "旋入受阻/咬死/角度通道卡住",
                    "value": float(s1_stall_samples),
                    "threshold": float(self.min_stall_samples),
                    "severity": "medium",
                }
            )
        else:
            passed_rules.append("angle_stall")

        # 11. 快旋段阻力过高 (rs_torque_mean / T2)
        rs_torque_mean = features.get("rs_torque_mean")
        rs_sample_count = int(features.get("rs_sample_count", 0) or 0)
        t2_raw = features.get("t2_torque_raw")
        if rs_torque_mean is None or rs_sample_count < 5 or not t2_raw or t2_raw <= 0:
            skipped_rules.append("rundown_resistance")
        else:
            rs_ratio = float(rs_torque_mean / t2_raw)
            if rs_ratio > self.max_rundown_ratio:
                violations.append(
                    {
                        "rule": "rundown_resistance",
                        "description": "快旋段平均阻力过高",
                        "fault_hint": "快旋阻力过高/错牙/认帽异常",
                        "value": float(rs_ratio),
                        "threshold": float(self.max_rundown_ratio),
                        "severity": "medium",
                    }
                )
            else:
                passed_rules.append("rundown_resistance")

        # 12. 终拧过冲率 η
        eta = features.get("eta")
        if eta is None:
            skipped_rules.append("overshoot")
        elif eta > self.max_overshoot_pct:
            violations.append(
                {
                    "rule": "overshoot",
                    "description": "T2 后扭矩过冲率 η 过高",
                    "fault_hint": "终拧过冲/停枪不及时",
                    "value": float(eta),
                    "threshold": float(self.max_overshoot_pct),
                    "severity": "medium",
                }
            )
        else:
            passed_rules.append("overshoot")

        is_anomaly = len(violations) > 0
        diagnosis: List[str] = []
        for v in violations:
            hint = v["fault_hint"]
            if hint not in diagnosis:
                diagnosis.append(hint)
        if not diagnosis:
            diagnosis = ["正常"]

        return {
            "is_anomaly": is_anomaly,
            "status": "NG" if is_anomaly else "OK",
            "violations": violations,
            "passed_rules": passed_rules,
            "skipped_rules": skipped_rules,
            "diagnosis": diagnosis,
            "global_screen": features.get("global_screen"),
            "features": features,
        }

    def predict_single(
        self, torque_data: List[float], angle_data: List[float]
    ) -> Optional[Dict]:
        """检测单条曲线，返回包含规则判定、18 项过程特征、关键点及故障诊断的字典。"""
        bundle = self.preprocess_signals(torque_data, angle_data)
        if bundle is None:
            return None

        features = self.extract_features(bundle)
        result = self.check_rules(features)
        result["processed_curve"] = bundle["normalized_curve"]
        result["keypoints"] = bundle["keypoints"]
        result["torque_trimmed"] = bundle["torque"]
        result["theta_trimmed"] = bundle["theta"]
        result["angle_available"] = bundle["angle_available"]
        return result

    def predict(self, curves: List[List[List[float]]]) -> List[Dict]:
        """
        批量检测曲线。
        参数 curves 格式: [[[torque1], [angle1]], [[torque2], [angle2]], ...]
        """
        results: List[Dict] = []
        for i, curve in enumerate(curves):
            valid_pair = isinstance(curve, (list, tuple)) and len(curve) == 2
            result = self.predict_single(*curve) if valid_pair else None
            if result is None:
                rule = "invalid_curve" if valid_pair else "invalid_format"
                reason = "曲线信号无效" if valid_pair else "数据格式异常"
                logger.warning("曲线 %d：%s", i, reason)
                result = {
                    "status": "INVALID_DATA", "is_anomaly": True,
                    "fault_codes": [], "fault_events": [],
                    "violations": [{
                        "rule": rule, "description": reason, "fault_hint": reason,
                        "value": 0.0, "threshold": 0.0, "severity": "high",
                    }],
                    "passed_rules": [], "skipped_rules": [],
                    "diagnosis": [reason], "global_screen": None, "features": {},
                }
            results.append(result)
        return results

    def get_summary(self, results: List[Dict]) -> Dict:
        """生成检测结果摘要（含违规统计、故障诊断统计与 18 项特征 N/A 覆盖统计）。"""
        total = len(results)
        anomalies = sum(1 for r in results if r.get("is_anomaly"))
        normal = total - anomalies

        violation_stats: Dict[str, int] = {}
        diagnosis_stats: Dict[str, int] = {}
        na_stats: Dict[str, int] = {k: 0 for k in PROCESS_FEATURE_KEYS}

        status_counts = {k: 0 for k in ("OK", "NG", "REVIEW", "INVALID_DATA")}
        fault_counts: Dict[str, int] = {}
        gross_anomaly_count = 0
        for result in results:
            status_counts[result.get("status", "NG" if result.get("is_anomaly") else "OK")] += 1
            gs = result.get("global_screen")
            if gs and gs.get("is_gross_anomaly"):
                gross_anomaly_count += 1
            for code in result.get("fault_codes", []):
                fault_counts[code] = fault_counts.get(code, 0) + 1
            for v in result.get("violations", []):
                rule_name = v["rule"]
                violation_stats[rule_name] = violation_stats.get(rule_name, 0) + 1

            for d in result.get("diagnosis", []):
                if d != "正常":
                    diagnosis_stats[d] = diagnosis_stats.get(d, 0) + 1

            feats = result.get("features", {})
            for k in PROCESS_FEATURE_KEYS:
                if feats.get(k) is None:
                    na_stats[k] += 1

        return {
            "total_curves": total,
            "status_counts": status_counts,
            "fault_counts": fault_counts,
            "gross_anomaly_count": gross_anomaly_count,
            "normal_count": normal,
            "anomaly_count": anomalies,
            "anomaly_rate": anomalies / total if total > 0 else 0.0,
            "violation_stats": violation_stats,
            "diagnosis_stats": diagnosis_stats,
            "na_stats": na_stats,
        }
