"""
规则检测器预测模块 (V2.0.4)
Rule-based Detector Prediction Module (V2.0.4)
"""

import logging
from typing import Dict, List, Optional

import numpy as np

from rulesCY import RuleBasedDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _safe_mean(values: List[Optional[float]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not valid:
        return None
    return float(np.mean(valid))


def _fmt(val: Optional[float], digits: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    return f"{val:.{digits}f}"


class RulesPredictor:
    """
    规则检测器预测封装类 (V2.0)
    提供确定性连续异常评分、统一 predict 接口以及详细诊断接口 predict_detailed。
    """

    def __init__(self, safety_threshold: float = 0.5768, **detector_kwargs):
        """
        初始化规则检测器

        参数:
        - safety_threshold: 安全阈值（0-1之间），用于区分正常 (< threshold) 与异常 (>= threshold)
        - detector_kwargs: 透传给 RuleBasedDetector 的配置参数
        """
        self.detector = RuleBasedDetector(**detector_kwargs)

        # 保存核心配置参数（保持 V1.0 属性兼容）
        self.rising_ratio_threshold = self.detector.rising_ratio_threshold
        self.max_fluctuation_count = self.detector.max_fluctuation_count
        self.max_single_drop = self.detector.max_single_drop
        self.max_total_drop = self.detector.max_total_drop
        self.safety_threshold = float(safety_threshold)
        if not 0.0 < self.safety_threshold < 1.0:
            raise ValueError("safety_threshold 必须在 (0, 1) 之间")

    def _compute_score(self, result: Dict) -> float:
        """
        计算确定性连续异常评分：
        - focused: 以最强的独立专项事件评分，REVIEW 保守拦截。
        - legacy 正常曲线: 基于各有效指标接近各自阈值的风险度，映射到 [0.001, safety_threshold)
        - 异常曲线: 基于违规项严重度权重与超限幅度，映射到 [safety_threshold, 1.0]
        """
        is_anomaly = bool(result.get("is_anomaly", False))
        features = result.get("features", {})
        violations = result.get("violations", [])

        if self.detector.detection_mode == "focused":
            # 二值接口保守拦截 REVIEW 和无效数据；只有 NG 有故障码。
            if result["status"] == "INVALID_DATA":
                return 1.0
            if result["status"] == "REVIEW":
                return self.safety_threshold
            if not is_anomaly:
                return min(0.01, self.safety_threshold * 0.5)
            # 用最强事件相对于自身阈值的倍数，避免同源证据叠加；不是故障概率。
            strength = max(e["value"] / max(e["threshold"], 1e-6) for e in violations)
            return float(1.0 - (1.0 - self.safety_threshold) / (1.0 + strength))

        if not is_anomaly:
            utils: List[float] = []

            rising_ratio = features.get("rising_ratio")
            if rising_ratio is not None and self.rising_ratio_threshold < 1.0:
                span = max(1.0 - self.rising_ratio_threshold, 1e-6)
                u = (1.0 - float(rising_ratio)) / span
                utils.append(float(np.clip(u, 0.0, 0.99)))

            max_single_drop = features.get("max_single_drop")
            if max_single_drop is not None and self.max_single_drop > 0.0:
                utils.append(float(np.clip(max_single_drop / self.max_single_drop, 0.0, 0.99)))

            total_drop = features.get("total_drop")
            if total_drop is not None and self.max_total_drop > 0.0:
                utils.append(float(np.clip(total_drop / self.max_total_drop, 0.0, 0.99)))

            fluct_count = features.get("fluctuation_count")
            if fluct_count is not None:
                denom = max(float(self.max_fluctuation_count) + 1.0, 1.0)
                utils.append(float(np.clip(float(fluct_count) / denom, 0.0, 0.99)))

            l_plat = features.get("l_plat")
            if l_plat is not None and self.detector.max_plateau_angle > 0.0:
                utils.append(
                    float(np.clip(l_plat / self.detector.max_plateau_angle, 0.0, 0.99))
                )

            rho = features.get("rho")
            if rho is not None and self.detector.min_tail_slope_ratio < 1.0:
                denom = max(1.0 - self.detector.min_tail_slope_ratio, 1e-6)
                u = (1.0 - float(rho)) / denom
                utils.append(float(np.clip(u, 0.0, 0.99)))

            eta = features.get("eta")
            if eta is not None and self.detector.max_overshoot_pct > 0.0:
                utils.append(
                    float(np.clip(eta / self.detector.max_overshoot_pct, 0.0, 0.99))
                )

            if not utils:
                risk = 0.05
            else:
                risk = 0.7 * float(max(utils)) + 0.3 * float(np.mean(utils))

            score = 0.01 + risk * (self.safety_threshold * 0.94)
            return float(np.clip(score, 0.001, self.safety_threshold - 1e-4))

        # 异常曲线：无效格式或无效曲线直接给满分 1.0
        for v in violations:
            if v.get("rule") in ("invalid_format", "invalid_curve"):
                return 1.0

        total_weight = 0.0
        for v in violations:
            rule = v.get("rule", "")
            val = float(v.get("value", 0.0))
            thresh = float(v.get("threshold", 0.0))
            base_w = 1.0 if v.get("severity") == "high" else 0.55

            if rule in ("rising_ratio", "tail_softening"):
                excess = max(thresh - val, 0.0) / max(abs(thresh), 1e-6)
            elif rule in ("g_min_s1", "g_min_s2"):
                excess = max(thresh - val, 0.0) / max(abs(thresh), 1e-6)
            elif rule == "k2_non_positive":
                excess = 0.5 + min(abs(val) / 10.0, 0.5)
            elif rule == "angle_stall" and thresh < 0:
                excess = max(thresh - val, 0.0) / max(abs(thresh), 1e-6)
            else:
                excess = max(val - thresh, 0.0) / max(abs(thresh), 1.0)

            total_weight += base_w * (1.0 + min(float(excess), 1.0))

        severity_index = 1.0 - float(np.exp(-0.7 * total_weight))
        score = self.safety_threshold + severity_index * (1.0 - self.safety_threshold)
        return float(np.clip(score, self.safety_threshold, 1.0))

    def predict_detailed(self, curves) -> Dict:
        """
        执行批量预测并返回完整结构化结果（含评分、逐条明细与摘要）。
        """
        if not curves:
            logger.warning("输入曲线为空")
            return self._empty_detailed_result()

        results = self.detector.predict(curves)
        summary = self.detector.get_summary(results)
        anomaly_scores = [self._compute_score(r) for r in results]

        total_curves = len(curves)
        normal_count = summary["normal_count"]
        anomaly_count = summary["anomaly_count"]

        rising_ratios = [
            r.get("features", {}).get("rising_ratio") for r in results if r.get("features")
        ]
        fluctuations = [
            r.get("features", {}).get("fluctuation_count")
            for r in results
            if r.get("features")
        ]
        l_plats = [
            r.get("features", {}).get("l_plat") for r in results if r.get("features")
        ]
        rhos = [r.get("features", {}).get("rho") for r in results if r.get("features")]
        k2s = [r.get("features", {}).get("k2") for r in results if r.get("features")]

        logger.info("预测完成(%s): %d条曲线 %s", self.detector.detection_mode, total_curves, summary["status_counts"])
        logger.info(
            f"二值接口 - 通过:{normal_count}条, 拦截:{anomaly_count}条 "
            f"({summary['anomaly_rate'] * 100:.2f}%)"
        )
        logger.info(
            f"物理特征均值 - rising_ratio:{_fmt(_safe_mean(rising_ratios))}, "
            f"k2:{_fmt(_safe_mean(k2s), 2)}, L_plat:{_fmt(_safe_mean(l_plats), 2)}°, "
            f"ρ:{_fmt(_safe_mean(rhos), 3)}, n_rev_clamp:{_fmt(_safe_mean(fluctuations), 2)}"
        )

        if summary["violation_stats"]:
            logger.info(f"违规统计: {summary['violation_stats']}")
        if summary["diagnosis_stats"]:
            logger.info(f"故障诊断分布: {summary['diagnosis_stats']}")

        return {
            "threshold": self.safety_threshold,
            "recon_errors": anomaly_scores,
            "results": results,
            "summary": summary,
        }

    def predict(self, curves) -> Dict:
        """
        预测模块（兼容 V1.0 接口契约）

        返回:
        - dict: {'threshold': float, 'recon_errors': List[float]}
        """
        detailed = self.predict_detailed(curves)
        return {
            "threshold": detailed["threshold"],
            "recon_errors": detailed["recon_errors"],
        }

    def _empty_result(self) -> Dict:
        return {
            "threshold": self.safety_threshold,
            "recon_errors": [],
        }

    def _empty_detailed_result(self) -> Dict:
        return {
            "threshold": self.safety_threshold,
            "recon_errors": [],
            "results": [],
            "summary": self.detector.get_summary([]),
        }


def _make_single_step_normal() -> List[List[float]]:
    """正常单步拧紧曲线：快旋(0.4 Nm) + 贴合 + 线性建立扭矩至 100 Nm。"""
    angle = np.concatenate(
        [np.linspace(0.0, 220.0, 120), np.linspace(220.0, 310.0, 180)[1:]]
    )
    t_rd = np.full(120, 0.4)
    t_clamp = np.linspace(0.4, 100.0, 180)[1:]
    torque = np.concatenate([t_rd, t_clamp])
    return [torque.tolist(), angle.tolist()]


def _make_two_step_normal() -> List[List[float]]:
    """正常两步拧紧曲线：带真实 T1 停枪台阶 (δ≈50%, Δθ_stop≈1.0°) 与 T2 峰值。"""
    angle_rd = np.linspace(0.0, 180.0, 80)
    t_rd = np.full(80, 0.5)

    angle_s1 = np.linspace(180.0, 220.0, 60)[1:]
    t_s1 = np.linspace(0.5, 45.0, 60)[1:]

    # 停枪保持段：转角漂移 1.0°，扭矩从 45 Nm 松弛到 22.5 Nm
    angle_stop = np.linspace(220.0, 221.0, 15)[1:]
    t_stop = np.linspace(45.0, 22.5, 15)[1:]

    angle_s2 = np.linspace(221.0, 275.0, 80)[1:]
    t_s2 = np.linspace(22.5, 100.0, 80)[1:]

    angle = np.concatenate([angle_rd, angle_s1, angle_stop, angle_s2])
    torque = np.concatenate([t_rd, t_s1, t_stop, t_s2])
    return [torque.tolist(), angle.tolist()]


def _make_yielding_plateau() -> List[List[float]]:
    """异常：屈服/压溃平台（扭矩不跌落但达到 90 Nm 后角度继续走 18° 几乎不增扭）。"""
    angle_rd = np.linspace(0.0, 180.0, 80)
    t_rd = np.full(80, 0.4)
    angle_climb = np.linspace(180.0, 230.0, 70)[1:]
    t_climb = np.linspace(0.4, 90.0, 70)[1:]
    angle_plat = np.linspace(230.0, 248.0, 50)[1:]
    t_plat = np.linspace(90.0, 91.2, 50)[1:]

    angle = np.concatenate([angle_rd, angle_climb, angle_plat])
    torque = np.concatenate([t_rd, t_climb, t_plat])
    return [torque.tolist(), angle.tolist()]


def _make_stripping_drop() -> List[List[float]]:
    """异常：滑牙/滑帽缓慢持续跌落（峰值后在长角度内缓慢跌落 50%）。"""
    angle = np.linspace(0.0, 340.0, 260)
    t_rd = np.full(60, 0.4)
    t_rise = np.linspace(0.4, 100.0, 100)
    t_drop = np.linspace(100.0, 50.0, 100)
    torque = np.concatenate([t_rd, t_rise, t_drop])
    return [torque.tolist(), angle.tolist()]


def _make_stick_slip() -> List[List[float]]:
    """异常：粘滑/尖叫（夹紧段伴随多次周期性扭矩振荡跌落）。"""
    angle_rd = np.linspace(0.0, 160.0, 60)
    t_rd = np.full(60, 0.5)
    angle_clamp = np.linspace(160.0, 260.0, 180)[1:]
    base = np.linspace(0.5, 100.0, 180)[1:]
    osc = 9.0 * np.sin(np.linspace(0.0, 10.0 * np.pi, len(base)))
    torque = np.concatenate([t_rd, np.maximum(0.2, base + osc)])
    angle = np.concatenate([angle_rd, angle_clamp])
    return [torque.tolist(), angle.tolist()]


def _make_false_snug_drop() -> List[List[float]]:
    """异常：认帽/脱帽（贴合初期出现假贴合峰跌落后再重新建立扭矩）。"""
    angle_rd = np.linspace(0.0, 150.0, 60)
    t_rd = np.full(60, 0.4)
    angle_s1 = np.linspace(150.0, 210.0, 90)[1:]
    t_spike = np.concatenate(
        [
            np.linspace(0.4, 38.0, 30),
            np.linspace(38.0, 16.0, 30),
            np.linspace(16.0, 42.0, 29),
        ]
    )
    angle_s2 = np.linspace(210.0, 260.0, 70)[1:]
    t_s2 = np.linspace(42.0, 100.0, 70)[1:]
    angle = np.concatenate([angle_rd, angle_s1, angle_s2])
    torque = np.concatenate([t_rd, t_spike, t_s2])
    return [torque.tolist(), angle.tolist()]


def _make_angle_stall() -> List[List[float]]:
    """异常：旋入受阻/咬死/角度通道卡住（S1 角度连续 10 点停滞但扭矩跃升 18%）。"""
    angle_rd = np.linspace(0.0, 150.0, 60)
    t_rd = np.full(60, 0.5)

    angle_pre = np.linspace(150.0, 180.0, 30)[1:]
    t_pre = np.linspace(0.5, 25.0, 30)[1:]

    angle_stall = np.full(12, 180.0)
    t_stall = np.linspace(25.0, 45.0, 12)

    angle_post = np.linspace(180.0, 240.0, 80)[1:]
    t_post = np.linspace(45.0, 100.0, 80)[1:]

    angle = np.concatenate([angle_rd, angle_pre, angle_stall, angle_post])
    torque = np.concatenate([t_rd, t_pre, t_stall, t_post])
    return [torque.tolist(), angle.tolist()]


def _make_overshoot() -> List[List[float]]:
    """异常：终拧过冲（T2 肩部在 88 Nm ≈ 86% 峰值，之后微落再冲高到 102 Nm，η≈15.9%）。"""
    angle_rd = np.linspace(0.0, 160.0, 60)
    t_rd = np.full(60, 0.4)
    angle_s2 = np.linspace(160.0, 245.0, 100)[1:]
    t_s2 = np.linspace(0.4, 88.0, 100)[1:]
    angle_dip = np.linspace(245.0, 248.0, 8)[1:]
    t_dip = np.linspace(88.0, 85.0, 8)[1:]
    angle_over = np.linspace(248.0, 255.0, 12)[1:]
    t_over = np.linspace(85.0, 102.0, 12)[1:]

    angle = np.concatenate([angle_rd, angle_s2, angle_dip, angle_over])
    torque = np.concatenate([t_rd, t_s2, t_dip, t_over])
    return [torque.tolist(), angle.tolist()]


def demo():
    """演示 V2.0 物理规则检测与确定性打分"""
    predictor = RulesPredictor()

    cases = [
        ("正常-单步拧紧", _make_single_step_normal(), False),
        ("正常-两步拧紧(含T1停枪)", _make_two_step_normal(), False),
        ("异常-屈服压溃平台(L_plat/ρ)", _make_yielding_plateau(), True),
        ("异常-滑牙缓慢跌落", _make_stripping_drop(), True),
        ("异常-粘滑尖叫波动", _make_stick_slip(), True),
        ("异常-认帽脱帽早期跌落", _make_false_snug_drop(), True),
        ("异常-咬死角度卡滞", _make_angle_stall(), True),
        ("异常-终拧过冲(η)", _make_overshoot(), True),
    ]

    print("\n" + "=" * 72)
    print("RuleBasedDetector V2.0 物理场景演示")
    print("=" * 72)

    curves = [c[1] for c in cases]
    detailed = predictor.predict_detailed(curves)
    threshold = detailed["threshold"]

    all_ok = True
    for (name, _, expected_anom), score, res in zip(
        cases, detailed["recon_errors"], detailed["results"]
    ):
        pred_anom = score >= threshold
        matched = pred_anom == expected_anom
        if not matched:
            all_ok = False
        rules = [v["rule"] for v in res.get("violations", [])]
        diag = ", ".join(res.get("diagnosis", []))
        print(
            f"[{'PASS' if matched else 'FAIL'}] {name:<26} | "
            f"分数={score:.4f} (阈值={threshold:.4f}) | "
            f"判定={'异常' if pred_anom else '正常'} | 诊断={diag} | 违规={rules}"
        )

    assert all_ok, "演示用例中存在未通过预期判定的场景"
    print("\n✅ 所有 V2.0 演示用例均符合预期，且评分 100% 确定性。")


if __name__ == "__main__":
    demo()
