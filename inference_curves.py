"""
手动推理指定曲线ID (V2.0.4)
Manual Inference for Specific Curve IDs (V2.0.4)
"""

import argparse
import json
import logging
import sqlite3
from pathlib import Path

import numpy as np

from RulesPredict import RulesPredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 数据库配置
LOCAL_DB_FILE = "/Users/ryan/Desktop/Ryan_Algorithm/database/curves_dataset.db"


def fmt_val(v, unit: str = "", digits: int = 3) -> str:
    """None-safe 格式化辅助函数（绝不把 N/A 格式化为 0）。"""
    if v is None:
        return "N/A"
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{int(v)}{unit}"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "N/A"
    return f"{fv:.{digits}f}{unit}"


def load_curves_by_ids(curve_ids, db_path=None):
    """
    根据curve_id列表从数据库加载曲线

    参数:
    - curve_ids: curve_id列表

    返回: [{'curve_id': ..., 'curve': [[torque], [angle]], 'status': ...}, ...]
    """
    db = Path(db_path or LOCAL_DB_FILE).resolve()
    if not db.is_file():
        logger.error(f"数据库文件不存在: {db}")
        return []

    conn = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    cursor = conn.cursor()

    curves_data = []

    try:
        for curve_id in curve_ids:
            cursor.execute(
                "SELECT curve_id, status, torque_curve, angle_curve FROM curves WHERE curve_id=?",
                (str(curve_id),),
            )
            result = cursor.fetchone()

            if result:
                cid, status, torque_json, angle_json = result

                try:
                    torque_data = json.loads(torque_json)
                    angle_data = (
                        json.loads(angle_json)
                        if angle_json
                        else [0.0] * len(torque_data)
                    )

                    curves_data.append(
                        {
                            "curve_id": cid,
                            "curve": [torque_data, angle_data],
                            "status": status,
                        }
                    )

                    logger.info(f"成功加载曲线: {cid} (Status={status})")

                except Exception as e:
                    logger.error(f"解析曲线 {curve_id} 失败: {e}")
            else:
                logger.warning(f"未找到曲线: {curve_id}")

    finally:
        conn.close()

    return curves_data


def print_inference_results(curves_data, predictor):
    """
    打印 V2.0 推理结果、关键点、18 项过程特征与故障诊断报告
    """
    if not curves_data:
        print("没有可推理的曲线数据")
        return

    curves = [item["curve"] for item in curves_data]
    detailed = predictor.predict_detailed(curves)
    detailed_results = detailed["results"]
    scores = detailed["recon_errors"]
    threshold = detailed["threshold"]

    print("\n" + "=" * 84)
    print("                         推理结果报告 (V2.0)                         ")
    print("=" * 84)

    for i, (data, detail, score) in enumerate(
        zip(curves_data, detailed_results, scores)
    ):
        curve_id = data["curve_id"]
        status = data["status"]
        is_anomaly = detail["is_anomaly"]
        features = detail.get("features", {})
        kp = detail.get("keypoints", {})
        violations = detail.get("violations", [])
        passed_rules = detail.get("passed_rules", [])
        skipped_rules = detail.get("skipped_rules", [])
        diagnosis = detail.get("diagnosis", ["正常"])

        print(f"\n【曲线 {i + 1}】")
        print(f"  Curve ID: {curve_id}")
        print(
            f"  数据库状态: {'正常 (Status=1)' if status == 1 else f'异常 (Status={status})'}"
        )
        print(f"  规则检测结果: {detail['status']} ({predictor.detector.detection_mode})")
        print(f"  故障诊断指向: {', '.join(diagnosis)}")
        print(f"  异常分数: {score:.6f} (阈值: {threshold:.4f})")

        gs = detail.get("global_screen")
        if gs:
            gm = gs.get("metrics", {})
            gs_status = f"初筛拦截 ({', '.join(gs.get('flags', []))})" if gs.get("is_gross_anomaly") else "通过"
            print(
                f"  总体形态初筛: {gs_status} | "
                f"大幅失载={fmt_val(gm.get('major_crash_count'), '次', 0)} | "
                f"低载空转={fmt_val(gm.get('post_load_free_spin_deg'), '°', 2)} | "
                f"未恢复占比={fmt_val(gm.get('under_peak_angle_ratio'), '', 3)}"
            )

        for event in detail.get("fault_events", []):
            print(f"  事件 {event['code']}：{event['description']} | "
                  f"{event['start_angle']:.2f}° → {event['end_angle']:.2f}° | "
                  f"采样点 {event['start_idx']} → {event['end_idx']}")
            print(f"    测量证据: {event['evidence']}")
        if detail["status"] == "INVALID_DATA":
            continue

        if kp:
            print("\n  几何关键点:")
            print(
                f"    - 贴合点 θ_snug: {fmt_val(kp.get('theta_snug'), '°', 2)} "
                f"(阈值: {fmt_val(kp.get('snug_threshold'), ' N·m', 2)})"
            )
            print(
                f"    - T1 停枪台阶: {'是' if kp.get('has_real_t1_stop') else '否(25%峰值回退)'} | "
                f"T1s={fmt_val(kp.get('T1s'), ' N·m', 2)} @ {fmt_val(kp.get('theta_t1s'), '°', 2)} -> "
                f"T1e={fmt_val(kp.get('T1e'), ' N·m', 2)} @ {fmt_val(kp.get('theta_t1e'), '°', 2)}"
            )
            print(
                f"    - T2 / 峰值: T2={fmt_val(kp.get('T2'), ' N·m', 2)} @ {fmt_val(kp.get('theta_t2'), '°', 2)} | "
                f"T_peak={fmt_val(kp.get('T_peak'), ' N·m', 2)} @ {fmt_val(kp.get('theta_peak'), '°', 2)}"
            )

        print("\n  V2.0 过程特征 (18 项):")
        print(
            f"    01 Δθ1={fmt_val(features.get('dtheta1'), '°', 2)} | "
            f"02 Δθ2={fmt_val(features.get('dtheta2'), '°', 2)} | "
            f"03 k2={fmt_val(features.get('k2'), ' N·m/°', 3)}"
        )
        print(
            f"    04 g_min(S1)={fmt_val(features.get('g_min_s1'), ' N·m/°', 3)} | "
            f"05 g_min(S2)={fmt_val(features.get('g_min_s2'), ' N·m/°', 3)} | "
            f"06 a_min(S1)={fmt_val(features.get('a_min_s1'), '°/点', 4)}"
        )
        print(
            f"    07 rs_mean={fmt_val(features.get('rs_torque_mean'), ' N·m', 3)} | "
            f"08 rs_std={fmt_val(features.get('rs_torque_std'), ' N·m', 3)} | "
            f"09 θ_snug={fmt_val(features.get('theta_snug'), '°', 2)}"
        )
        print(
            f"    10 δ={fmt_val(features.get('delta'), '%', 2)} | "
            f"11 Δθ_stop={fmt_val(features.get('dtheta_stop'), '°', 2)} | "
            f"12 η={fmt_val(features.get('eta'), '%', 2)}"
        )
        print(
            f"    13 E={fmt_val(features.get('energy'), ' J', 2)} | "
            f"14 n_rev={fmt_val(features.get('n_rev'), '', 0)} (夹紧段={fmt_val(features.get('n_rev_clamp'), '', 0)}) | "
            f"15 L_plat={fmt_val(features.get('l_plat'), '°', 2)}"
        )
        print(
            f"    16 ρ={fmt_val(features.get('rho'), '', 3)} | "
            f"17 r={fmt_val(features.get('r_ratio'), '', 3)} | "
            f"18 D²={fmt_val(features.get('d2'), '', 2)}"
        )

        print("\n  核心形态与回撤指标:")
        print(
            f"    - rising_ratio={fmt_val(features.get('rising_ratio'), '', 4)} (>= {predictor.rising_ratio_threshold:.2f}) | "
            f"max_single_drop={fmt_val(features.get('max_single_drop'), '', 4)} (<= {predictor.max_single_drop:.2f}) | "
            f"total_drop={fmt_val(features.get('total_drop'), '', 4)} (<= {predictor.max_total_drop:.2f})"
        )

        if violations:
            print(f"\n  违规项 ({len(violations)}条):")
            for v in violations:
                print(f"    ❌ {v['description']} [{v.get('fault_hint', '')}]")
                print(
                    f"       规则: {v['rule']} | 实际值: {fmt_val(v.get('value'), '', 4)} | "
                    f"阈值: {fmt_val(v.get('threshold'), '', 4)} | 严重程度: {v.get('severity', '')}"
                )
        elif detail["status"] == "OK":
            print("\n  ✅ 通过所有适用规则检查")

        if passed_rules:
            print(f"\n  通过的规则: {', '.join(passed_rules)}")
        if skipped_rules:
            print(f"  跳过的规则(N/A): {', '.join(skipped_rules)}")

        print("\n  判定:")
        if detail["status"] == "REVIEW":
            print("    需要复核，不能据此认定故障。")
        elif is_anomaly:
            print(f"    🔴 异常曲线 (分数: {score:.6f} >= {threshold:.4f})")
        else:
            print(f"    🟢 正常曲线 (分数: {score:.6f} < {threshold:.4f})")

        print("-" * 84)


def visualize_curves(curves_data, predictor):
    """
    可视化曲线及其检测结果：
    - 当角度通道有效时绘制真实扭矩-角度 (T-θ) 曲线并标注 θ_snug, T1s/T1e, T2, T_peak
    - 当角度通道无效时退化绘制归一化曲线
    """
    if not curves_data:
        return

    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    curves = [item["curve"] for item in curves_data]
    detailed_results = predictor.detector.predict(curves)

    n_curves = len(curves_data)
    n_cols = min(3, n_curves)
    n_rows = (n_curves + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 4.5 * n_rows))
    if n_curves == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n_rows > 1 else axes

    for i, (data, detail, ax) in enumerate(zip(curves_data, detailed_results, axes)):
        angle_avail = bool(detail.get("angle_available", False))
        torque_trimmed = detail.get("torque_trimmed")
        theta_trimmed = detail.get("theta_trimmed")
        processed_curve = detail.get("processed_curve")

        if processed_curve is None and torque_trimmed is None:
            ax.text(
                0.5,
                0.5,
                f"Curve {data['curve_id']}\n无效曲线",
                ha="center",
                va="center",
                fontsize=12,
            )
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            continue

        is_anomaly = detail["is_anomaly"]
        color = "red" if is_anomaly else "green"
        features = detail.get("features", {})
        kp = detail.get("keypoints", {})
        diag = ", ".join(detail.get("diagnosis", ["正常"]))

        if angle_avail and torque_trimmed is not None and theta_trimmed is not None:
            ax.plot(theta_trimmed, torque_trimmed, color=color, linewidth=1.8)
            for event in detail.get("fault_events", []):
                ax.axvspan(event["start_angle"], event["end_angle"], color="orange",
                           alpha=0.18, label=f"Event {event['code']}")
            if kp:
                th_snug = kp.get("theta_snug")
                if th_snug is not None:
                    ax.axvline(
                        x=th_snug,
                        color="#0f766e",
                        linestyle=":",
                        alpha=0.8,
                        label="θ_snug",
                    )
                if kp.get("has_real_t1_stop"):
                    ax.scatter(
                        [kp.get("theta_t1s"), kp.get("theta_t1e")],
                        [kp.get("T1s"), kp.get("T1e")],
                        color="orange",
                        s=35,
                        zorder=5,
                        label="T1s/T1e",
                    )
                ax.scatter(
                    [kp.get("theta_t2")],
                    [kp.get("T2")],
                    color="purple",
                    s=35,
                    zorder=5,
                    label="T2",
                )
                ax.scatter(
                    [kp.get("theta_peak")],
                    [kp.get("T_peak")],
                    color="blue",
                    marker="^",
                    s=45,
                    zorder=5,
                    label="T_peak",
                )
            ax.set_xlabel("Angle (deg)")
            ax.set_ylabel("Torque (Nm)")
        else:
            ax.plot(processed_curve, color=color, linewidth=1.8)
            max_idx = features.get("max_idx", 0)
            if 0 <= max_idx < len(processed_curve):
                ax.axvline(
                    x=max_idx,
                    color="blue",
                    linestyle="--",
                    alpha=0.5,
                    label="Max Point",
                )
            ax.set_xlabel("Normalized Index")
            ax.set_ylabel("Normalized Torque")

        curve_id = data["curve_id"]
        status_text = "正常" if data["status"] == 1 else "异常"
        detect_text = detail["status"]

        title = (
            f"Curve ID: {curve_id} | DB:{status_text} | 检测:{detect_text}\n"
            f"诊断: {diag}\n"
            f"k2={fmt_val(features.get('k2'), '', 2)} | "
            f"L_plat={fmt_val(features.get('l_plat'), '°', 1)} | "
            f"ρ={fmt_val(features.get('rho'), '', 2)} | "
            f"g_min(S2)={fmt_val(features.get('g_min_s2'), '', 2)}"
        )

        ax.set_title(title, fontsize=8.5)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")

    for j in range(len(curves_data), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig("inference_results.png", dpi=150, bbox_inches="tight")
    print("\n可视化结果已保存: inference_results.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="按 curve_id 查看原始曲线关键点与故障证据")
    parser.add_argument("curve_ids", nargs="*", default=["26373117666"])
    parser.add_argument("--db", type=Path, default=LOCAL_DB_FILE)
    parser.add_argument("--mode", choices=("legacy", "focused"), default="focused")
    parser.add_argument("--process", choices=("auto", "single_step", "two_step"), default="auto")
    parser.add_argument("--plot", action="store_true", help="输出关键点与事件区间图（需 matplotlib）")
    args = parser.parse_args()
    curves_data = load_curves_by_ids(args.curve_ids, args.db)
    if not curves_data:
        parser.error("未加载任何曲线，请检查 curve_id 和本地数据库")
    predictor = RulesPredictor(detection_mode=args.mode, process_mode=args.process)
    print_inference_results(curves_data, predictor)
    if args.plot:
        visualize_curves(curves_data, predictor)


if __name__ == "__main__":
    main()
