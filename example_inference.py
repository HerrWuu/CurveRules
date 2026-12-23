"""
CurveRules V2.0.4 完整推理接口示例（可直接运行，零额外依赖）

覆盖 4 类典型集成场景：
1. 单条曲线实时推理（CurveDetector.predict_single + JSON 格式化）
2. 混合批次推理与状态分流（CurvePredictor.predict_detailed / predict）
3. 工位定制工艺模式与阈值配置（process_mode + FocusedLimits + GlobalMorphologyLimits）
4. 可直接嵌入 FastAPI / Flask / Kafka 消费端的业务服务封装（TighteningInspectionService）

运行方式：
    python3 -B example_inference.py
"""

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from curve_detector import PROCESS_FEATURE_KEYS, CurveDetector, CurvePredictor, __version__
from focused_rules import FocusedLimits, GlobalMorphologyLimits


def _to_json_safe(obj: Any) -> Any:
    """递归将 NumPy 标量/数组及非有限浮点转换为原生 JSON 安全对象（N/A 保留为 None）。"""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return str(obj)


def format_result_for_api(
    curve_id: str,
    result: Optional[Dict[str, Any]],
    score: Optional[float] = None,
) -> Dict[str, Any]:
    """
    将单条检测结果转换为精简、严格可 JSON 序列化的 API 响应体。
    - 自动剔除体积较大的原始序列字段（torque_trimmed / theta_trimmed）
    - 保留全部核心诊断信息与 18 项标准过程特征（N/A 保持 None）
    """
    if result is None:
        return {
            "curve_id": str(curve_id),
            "version": __version__,
            "status": "INVALID_DATA",
            "is_anomaly": True,
            "score": 1.0 if score is None else _to_json_safe(score),
            "fault_codes": [],
            "diagnosis": ["曲线信号无效"],
            "global_screen": None,
            "fault_events": [],
            "keypoints": None,
            "features": {},
        }

    kp = result.get("keypoints")
    kp_summary = None
    if isinstance(kp, dict):
        kp_summary = {
            "T_peak": kp.get("T_peak"),
            "theta_snug": kp.get("theta_snug"),
            "t1_source": kp.get("t1_source"),
            "T1s": kp.get("T1s"),
            "T1e": kp.get("T1e"),
            "stop_windows": kp.get("stop_windows", []),
            "shutoff_coast_deg": kp.get("shutoff_coast_deg", 0.0),
        }

    raw_feats = result.get("features") or {}
    compact_features = (
        {k: raw_feats.get(k) for k in PROCESS_FEATURE_KEYS}
        if raw_feats
        else {}
    )

    payload = {
        "curve_id": str(curve_id),
        "version": __version__,
        "status": result.get("status"),
        "is_anomaly": bool(result.get("is_anomaly", False)),
        "score": score,
        "fault_codes": list(result.get("fault_codes") or []),
        "diagnosis": list(result.get("diagnosis") or []),
        "global_screen": result.get("global_screen"),
        "fault_events": list(result.get("fault_events") or []),
        "keypoints": kp_summary,
        "features": compact_features,
    }
    return _to_json_safe(payload)


class TighteningInspectionService:
    """
    业务服务封装示例：初始化时复用单例 CurvePredictor，可直接接入 HTTP 接口或消息队列。
    """

    def __init__(self, safety_threshold: float = 0.5768, **detector_kwargs: Any):
        self.predictor = CurvePredictor(
            safety_threshold=safety_threshold, **detector_kwargs
        )

    def inspect_one(
        self, curve_id: str, torque: Sequence[float], angle: Sequence[float]
    ) -> Dict[str, Any]:
        """单条曲线实时质检，返回 JSON-safe 字典。"""
        out = self.predictor.predict_detailed([[torque, angle]])
        return format_result_for_api(
            curve_id, out["results"][0], score=out["recon_errors"][0]
        )

    def inspect_batch(
        self, items: Sequence[Tuple[str, Sequence[float], Sequence[float]]]
    ) -> Dict[str, Any]:
        """批量曲线质检，按原始输入顺序返回精简结果与统计摘要。"""
        if not items:
            return {
                "threshold": self.predictor.safety_threshold,
                "summary": self.predictor.detector.get_summary([]),
                "items": [],
            }
        curves = [[tq, ang] for _, tq, ang in items]
        out = self.predictor.predict_detailed(curves)
        formatted = [
            format_result_for_api(cid, res, score=sc)
            for (cid, _, _), res, sc in zip(items, out["results"], out["recon_errors"])
        ]
        return _to_json_safe(
            {
                "threshold": out["threshold"],
                "summary": {
                    "total_curves": out["summary"]["total_curves"],
                    "status_counts": out["summary"]["status_counts"],
                    "fault_counts": out["summary"]["fault_counts"],
                    "gross_anomaly_count": out["summary"]["gross_anomaly_count"],
                },
                "items": formatted,
            }
        )


# --- 演示用合成曲线构造（仅用于让本示例脚本开箱即跑，不依赖数据库） ---

def _make_two_step_normal() -> Tuple[List[float], List[float]]:
    a = np.concatenate([
        np.linspace(0.0, 180.0, 80),
        np.linspace(180.0, 220.0, 60)[1:],
        np.linspace(220.0, 221.0, 15)[1:],
        np.linspace(221.0, 275.0, 80)[1:],
    ])
    t = np.concatenate([
        np.full(80, 0.5),
        np.linspace(0.5, 45.0, 60)[1:],
        np.linspace(45.0, 22.5, 15)[1:],
        np.linspace(22.5, 100.0, 80)[1:],
    ])
    return t.tolist(), a.tolist()


def _make_single_step_normal() -> Tuple[List[float], List[float]]:
    a = np.concatenate([np.linspace(0.0, 220.0, 120), np.linspace(220.0, 310.0, 180)[1:]])
    t = np.concatenate([np.full(120, 0.4), np.linspace(0.4, 100.0, 180)[1:]])
    return t.tolist(), a.tolist()


def _make_yielding_01() -> Tuple[List[float], List[float]]:
    a = np.concatenate([
        np.linspace(0.0, 180.0, 80),
        np.linspace(180.0, 230.0, 70)[1:],
        np.linspace(230.0, 248.0, 50)[1:],
    ])
    t = np.concatenate([
        np.full(80, 0.4),
        np.linspace(0.4, 90.0, 70)[1:],
        np.linspace(90.0, 91.2, 50)[1:],
    ])
    return t.tolist(), a.tolist()


def _make_false_snug_02() -> Tuple[List[float], List[float]]:
    a = np.concatenate([
        np.linspace(0.0, 150.0, 60),
        np.linspace(150.0, 210.0, 90)[1:],
        np.linspace(210.0, 260.0, 70)[1:],
    ])
    t = np.concatenate([
        np.full(60, 0.4),
        np.linspace(0.4, 38.0, 30),
        np.linspace(38.0, 16.0, 30),
        np.linspace(16.0, 42.0, 29),
        np.linspace(42.0, 100.0, 70)[1:],
    ])
    return t.tolist(), a.tolist()


def _make_stick_slip_03() -> Tuple[List[float], List[float]]:
    a = np.concatenate([np.linspace(0.0, 160.0, 60), np.linspace(160.0, 260.0, 180)[1:]])
    base = np.linspace(0.5, 100.0, 180)[1:]
    osc = 9.0 * np.sin(np.linspace(0.0, 10.0 * np.pi, len(base)))
    t = np.concatenate([np.full(60, 0.5), np.maximum(0.2, base + osc)])
    return t.tolist(), a.tolist()


def _make_free_spin_05() -> Tuple[List[float], List[float]]:
    knots = [
        (0.0, 0.5), (40.0, 0.5), (75.0, 43.0), (76.5, 8.0),
        (112.0, 99.0), (114.0, 0.5), (154.0, 0.5), (165.0, 104.0),
    ]
    x, y = np.array(knots).T
    a = np.linspace(x[0], x[-1], round((x[-1] - x[0]) / 0.5) + 1)
    t = np.interp(a, x, y)
    return t.tolist(), a.tolist()


def _fmt_opt(val: Optional[float], unit: str = "", digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}{unit}"


# --- 4 个完整调用示例 ---

def example_single_curve() -> Dict[str, Any]:
    """示例 1：单条曲线实时推理（含判空、关键点与 JSON 响应输出）。"""
    print("\n=== 示例 1：单条曲线实时推理（05 失载空转） ===")
    detector = CurveDetector(process_mode="auto")
    torque, angle = _make_free_spin_05()

    result = detector.predict_single(torque, angle)
    if result is None:
        print("无效信号（通道长度不一致、坏点过多或信号常量）")
        return format_result_for_api("C-0001", None)

    kp = result["keypoints"]
    feats = result["features"]
    print(
        f"判定={result['status']} | 故障码={result['fault_codes']} | "
        f"诊断={', '.join(result['diagnosis'])}"
    )
    print(
        f"关键点: T_peak={kp['T_peak']:.2f} N·m, θ_snug={_fmt_opt(kp['theta_snug'], '°')}, "
        f"T1={kp['t1_source']} ({kp['T1s']:.1f}→{kp['T1e']:.1f} N·m), "
        f"coast={kp['shutoff_coast_deg']:.2f}°"
    )
    print(
        f"过程特征(示例): k2={_fmt_opt(feats['k2'], ' N·m/°')}, "
        f"delta={_fmt_opt(feats['delta'], '%')}, dtheta_stop={_fmt_opt(feats['dtheta_stop'], '°')}, "
        f"d2={_fmt_opt(feats['d2'])}"
    )
    print(
        f"阶段一初筛: is_gross_anomaly={result['global_screen']['is_gross_anomaly']}, "
        f"flags={result['global_screen']['flags']}"
    )
    for ev in result["fault_events"]:
        print(
            f"事件 [{ev['code']}] {ev['rule']} | 角度=[{ev['start_angle']:.2f}°, {ev['end_angle']:.2f}°] | "
            f"value={ev['value']:.3f} >= thresh={ev['threshold']:.3f}"
        )

    api_payload = format_result_for_api("C-0001", result)
    print("精简 JSON 输出:")
    print(json.dumps(api_payload, ensure_ascii=False, indent=2))
    return api_payload


def example_batch_predict() -> Dict[str, Any]:
    """示例 2：批量混合曲线推理与按 status 正确分流（不混淆 is_anomaly）。"""
    print("\n=== 示例 2：批量推理与状态分流 ===")
    predictor = CurvePredictor(process_mode="auto", safety_threshold=0.5768)

    t_ok2, a_ok2 = _make_two_step_normal()
    t_01, a_01 = _make_yielding_01()
    t_02, a_02 = _make_false_snug_02()
    t_03, a_03 = _make_stick_slip_03()
    t_05, a_05 = _make_free_spin_05()
    t_no_ang, _ = _make_single_step_normal()

    batch = [
        ("OK-2STEP", [t_ok2, a_ok2]),
        ("FAULT-01", [t_01, a_01]),
        ("FAULT-02", [t_02, a_02]),
        ("FAULT-03", [t_03, a_03]),
        ("FAULT-05", [t_05, a_05]),
        ("NO-ANGLE", [t_no_ang, [0.0] * len(t_no_ang)]),  # -> REVIEW
        ("BAD-LEN", [t_ok2, a_ok2[:-1]]),                  # -> INVALID_DATA
        ("BAD-NAN", [[float("nan")] * 30, list(range(30))]),  # -> INVALID_DATA
    ]
    curves = [pair for _, pair in batch]

    # 详单接口（推荐用于质检平台/追溯）
    detailed = predictor.predict_detailed(curves)
    # 简洁接口（仅返回 {'threshold', 'recon_errors'}）
    compat = predictor.predict(curves)
    assert detailed["recon_errors"] == compat["recon_errors"]

    for (cid, _), r, score in zip(batch, detailed["results"], detailed["recon_errors"]):
        if r["status"] == "OK":
            action = "放行"
        elif r["status"] == "NG":
            action = f"拦截报警 {r['fault_codes']}"
        elif r["status"] == "REVIEW":
            action = "转人工复核（非确认故障）"
        else:
            action = "数据异常告警（排查采集）"
        print(f"  {cid:<10} | {r['status']:<12} | score={score:.4f} | {action}")

    summary = detailed["summary"]
    print(f"汇总 status_counts: {summary['status_counts']}")
    print(f"汇总 fault_counts : {summary['fault_counts']}")
    print(f"初筛 gross 命中数 : {summary['gross_anomaly_count']}")
    return detailed


def example_custom_station_config() -> None:
    """示例 3：按工位定制工艺模式、两阶段阈值与安全评分阈值。"""
    print("\n=== 示例 3：工位定制配置 ===")
    t_single, a_single = _make_single_step_normal()

    # 场景 A：已知为单步工位，锁定 process_mode="single_step"
    single_det = CurveDetector(
        process_mode="single_step",
        focused_limits=FocusedLimits(max_tail_ratio=0.30, weak_cycle_gap_deg=8.0),
        global_limits=GlobalMorphologyLimits(max_free_spin_deg=5.0),
    )
    r_single = single_det.predict_single(t_single, a_single)
    print(f"  single_step 工位检测单步曲线 -> status={r_single['status']}, t1_source={r_single['keypoints']['t1_source']}")

    # 场景 B：强校验两步工位，未检测到真实 T1 停枪则自动标记 REVIEW
    two_step_det = CurveDetector(process_mode="two_step")
    r_two = two_step_det.predict_single(t_single, a_single)
    print(f"  two_step 工位检测无停枪曲线  -> status={r_two['status']}, diagnosis={r_two['diagnosis']}")

    # 场景 C：提高弱波动判定门槛（如某工位允许 3% 以下轻度粘滑波动）
    t_03, a_03 = _make_stick_slip_03()
    relaxed_pred = CurvePredictor(
        safety_threshold=0.60,
        focused_limits=FocusedLimits(min_cycle_drop=0.025, min_cycles=4),
    )
    out = relaxed_pred.predict_detailed([[t_03, a_03]])
    print(
        f"  放宽粘滑门槛(min_cycles=4)   -> status={out['results'][0]['status']}, "
        f"score={out['recon_errors'][0]:.4f} (thresh={out['threshold']})"
    )


def example_end_to_end_pipeline_hook() -> Dict[str, Any]:
    """示例 4：复用 TighteningInspectionService，直接产出可跨网络传输的 JSON 响应。"""
    print("\n=== 示例 4：业务服务封装（JSON 响应） ===")
    service = TighteningInspectionService(process_mode="auto")
    t_ok, a_ok = _make_two_step_normal()
    t_01, a_01 = _make_yielding_01()

    response = service.inspect_batch([
        ("BOLT-001", t_ok, a_ok),
        ("BOLT-002", t_01, a_01),
        ("BOLT-003", t_ok, a_ok[:-2]),
    ])
    json_text = json.dumps(response, ensure_ascii=False)
    print(f"  批量响应 JSON 长度={len(json_text)} 字符 | summary={response['summary']}")
    return response


def main() -> None:
    example_single_curve()
    example_batch_predict()
    example_custom_station_config()
    example_end_to_end_pipeline_hook()


if __name__ == "__main__":
    main()
