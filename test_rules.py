"""拧紧曲线回测：只读本地库，区分人工确认故障、设备状态、未知和无效数据。"""

import argparse
import csv
import json
import logging
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from focused_rules import FAULT_NAMES
from rulesCY import PROCESS_FEATURE_KEYS, RuleBasedDetector

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ==================== 数据库配置 ====================
LOCAL_DB_FILE = "/Users/ryan/Desktop/Ryan_Algorithm/database/curves_dataset.db"


def fmt_val(v, unit: str = "", digits: int = 3) -> str:
    """None-safe 格式化函数。"""
    if v is None:
        return "N/A"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return "N/A"
    return f"{fv:.{digits}f}{unit}"


def load_labels(csv_path):
    """ID 和两位故障码按文本读取；未确认、非目标或冲突标注不作为正负样本。"""
    labels = {}
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid = row["curve_id"].strip()
            if not cid or row["is_deleted"].strip() != "0":
                continue
            code = row["risk_code"].strip().zfill(2)
            if row["label_cate"].strip().upper() != "Y" or code not in FAULT_NAMES:
                code = None
            if cid in labels and labels[cid] != code:
                code = None
            labels[cid] = code
    return labels


def _decode_curve(torque_json, angle_json):
    try:
        torque = json.loads(torque_json)
        angle = json.loads(angle_json) if angle_json else [0.0] * len(torque)
        return [torque, angle]
    except (TypeError, ValueError):
        return [None, None]  # 进入 INVALID_DATA，而不是从分母清单中消失


def evaluate_db(detector, db_path, labels, keep_plots=False):
    """逐条推理一次。设备 OK、设备 NG、人工已知异常、未知四组互斥。"""
    groups = {key: [] for key in ("DB_OK", "DB_NG", "HUMAN_NG", "UNKNOWN")}
    missing = set(labels)
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        rows = conn.execute("SELECT curve_id, status, torque_curve, angle_curve FROM curves")
        for cid, status, torque_json, angle_json in rows:
            cid = str(cid)
            code = labels.get(cid)
            if cid in labels:
                group = "HUMAN_NG" if code else "UNKNOWN"
                missing.discard(cid)
            else:
                group = {1: "DB_OK", 0: "DB_NG"}.get(status, "UNKNOWN")
            result = detector.predict([_decode_curve(torque_json, angle_json)])[0]
            if not keep_plots or group not in ("DB_OK", "HUMAN_NG"):
                for key in ("processed_curve", "theta_trimmed", "torque_trimmed"):
                    result.pop(key, None)
            groups[group].append({"curve_id": cid, "code": code, "result": result})
    return groups, sorted(missing)


def class_metrics(labels, human_ng):
    """检出与同码命中分开。无效、缺失、复核不能当作成功检出。"""
    results = {row["curve_id"]: row["result"] for row in human_ng}
    metrics = {}
    for code in FAULT_NAMES:
        ids = [cid for cid, label in labels.items() if label == code]
        counts = Counter(results[cid]["status"] if cid in results else "MISSING" for cid in ids)
        usable = counts["OK"] + counts["NG"]
        detected = [cid for cid in ids if results.get(cid, {}).get("status") == "NG"]
        metrics[code] = {
            "labeled": len(ids), "usable": usable, "missing": counts["MISSING"],
            "invalid": counts["INVALID_DATA"], "review": counts["REVIEW"],
            "detected": len(detected),
            "matched": sum(code in results[cid].get("fault_codes", []) for cid in detected),
            "missed_ids": [cid for cid in ids if results.get(cid, {}).get("status") == "OK"],
        }
    return metrics


def save_false_positives(normal_data, output_dir="false_positives"):
    """保留原输出目录；里面是设备 OK 报警，尚未经人工确认为误报。"""
    import matplotlib.pyplot as plt

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    logger.info("开始保存设备 OK 报警曲线...")

    normal_results = [item["result"] for item in normal_data]

    fp_count = 0
    violation_counts = {}

    for idx, result in enumerate(normal_results):
        if result["status"] != "NG":
            continue

        fp_count += 1
        violations = result.get("violations", [])
        if not violations:
            continue

        primary_violation = violations[0]["rule"]
        save_dir = output_path / primary_violation
        save_dir.mkdir(exist_ok=True)
        violation_counts[primary_violation] = (
            violation_counts.get(primary_violation, 0) + 1
        )

        processed_curve = result.get("processed_curve")
        if processed_curve is None:
            continue

        curve_id = normal_data[idx]["curve_id"]
        features = result.get("features", {})
        diag = ", ".join(result.get("diagnosis", []))

        plt.figure(figsize=(10, 6))
        if result.get("angle_available") and result.get("theta_trimmed") is not None:
            plt.plot(
                result["theta_trimmed"],
                result["torque_trimmed"],
                linewidth=1.8,
            )
            plt.xlabel("Angle (deg)")
            plt.ylabel("Torque (Nm)")
        else:
            plt.plot(processed_curve, linewidth=2)
            plt.axhline(y=0, color="gray", linestyle="--", alpha=0.3)
            plt.xlabel("Index")
            plt.ylabel("Normalized Torque")

        plt.grid(True, alpha=0.3)

        title = (
            f"Curve ID: {curve_id} | Violation: {primary_violation} | 诊断: {diag}\n"
            f"Rising: {fmt_val(features.get('rising_ratio'), '', 3)}, "
            f"Drop(S/T): {fmt_val(features.get('max_single_drop'), '', 3)}/{fmt_val(features.get('total_drop'), '', 3)}, "
            f"n_rev_clamp: {fmt_val(features.get('n_rev_clamp'), '', 0)}\n"
            f"k2: {fmt_val(features.get('k2'), '', 2)}, "
            f"L_plat: {fmt_val(features.get('l_plat'), '°', 2)}, "
            f"ρ: {fmt_val(features.get('rho'), '', 3)}, "
            f"g_min(S2): {fmt_val(features.get('g_min_s2'), '', 2)}"
        )
        plt.title(title, fontsize=9)

        filepath = save_dir / f"{curve_id}.png"
        plt.savefig(filepath, dpi=100, bbox_inches="tight")
        plt.close()

        if fp_count % 100 == 0:
            logger.info(f"已保存 {fp_count} 条设备 OK 报警曲线...")

    logger.info("\n设备 OK 报警曲线保存完成！")
    logger.info(f"总计: {fp_count} 条")
    for rule_name, cnt in sorted(violation_counts.items()):
        logger.info(f"  - {rule_name}: {cnt} 条 -> {output_path / rule_name}")


def visualize_results(normal_data, csv_data_objs):
    """只画可评估结果，不把复核或无效画成成功检出。"""
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    logger.info("绘制 CSV 异常样本检测结果...")

    csv_data_objs = [x for x in csv_data_objs if x["result"]["status"] in ("OK", "NG")]
    if csv_data_objs:
        csv_results = [item["result"] for item in csv_data_objs]

        plt.figure(figsize=(15, 8))
        all_csv_values = []

        for i, (result, data_obj) in enumerate(zip(csv_results, csv_data_objs)):
            if result.get("processed_curve") is None:
                continue

            processed_curve = result["processed_curve"]
            is_detected = result["is_anomaly"]

            all_csv_values.extend(processed_curve)

            color = "red" if is_detected else "green"
            status = "检出" if is_detected else "【漏检】"
            label_text = f"Sample {i + 1} ({data_obj['curve_id']} / {data_obj['code']}) - {status}"

            linewidth = 3 if not is_detected else 1
            alpha = 1.0 if not is_detected else 0.6

            plt.plot(
                processed_curve,
                color=color,
                label=label_text,
                linewidth=linewidth,
                alpha=alpha,
            )

        if len(all_csv_values) > 0:
            all_csv_values = np.array(all_csv_values)
            try:
                y_min, y_max = np.percentile(all_csv_values, [1, 99])
                if np.isfinite(y_min) and np.isfinite(y_max) and y_max > y_min:
                    y_margin = (y_max - y_min) * 0.1
                    plt.ylim(y_min - y_margin, y_max + y_margin)
            except Exception as e:
                logger.warning(f"无法设置 y 轴范围: {e}")

        plt.axhline(y=0, color="gray", linestyle="--", alpha=0.3)
        plt.title("人工确认异常样本检测结果", fontsize=14)
        plt.legend(loc="best", fontsize="small")
        plt.grid(True, alpha=0.3)
        plt.savefig("csv_anomalies_rules_viz.png", dpi=150, bbox_inches="tight")
        print("已保存: csv_anomalies_rules_viz.png (绿色为漏检样本)")
        plt.close()
    else:
        print("无 CSV 异常样本，跳过绘制。")

    logger.info("绘制设备 OK 报警样本...")

    if normal_data:
        normal_results = [item["result"] for item in normal_data]
        fp_indices = [i for i, r in enumerate(normal_results) if r["status"] == "NG"]

        if len(fp_indices) > 0:
            top_fp_indices = fp_indices[:5]
            plt.figure(figsize=(15, 8))

            all_values = []
            curves_to_plot = []

            for idx in top_fp_indices:
                result = normal_results[idx]
                if result.get("processed_curve") is None:
                    continue

                processed_curve = result["processed_curve"]
                violations = result["violations"]
                curves_to_plot.append((processed_curve, idx, violations))
                all_values.extend(processed_curve)

            for processed_curve, idx, violations in curves_to_plot:
                violation_desc = ", ".join([v["rule"] for v in violations])
                plt.plot(processed_curve, label=f"Alarm {idx} ({violation_desc})")

            if len(all_values) > 0:
                all_values = np.array(all_values)
                try:
                    y_min, y_max = np.percentile(all_values, [1, 99])
                    if np.isfinite(y_min) and np.isfinite(y_max) and y_max > y_min:
                        y_margin = (y_max - y_min) * 0.1
                        plt.ylim(y_min - y_margin, y_max + y_margin)
                except Exception as e:
                    logger.warning(f"无法设置 y 轴范围: {e}")

            plt.title("设备 OK 中的报警样本 (Top 5)", fontsize=14)
            plt.legend(loc="best", fontsize="small")
            plt.grid(True, alpha=0.3)
            plt.savefig("normal_fp_rules_viz.png", dpi=150, bbox_inches="tight")
            print(f"已保存: normal_fp_rules_viz.png (展示 {len(top_fp_indices)} 条设备 OK 报警样本)")
            plt.close()
        else:
            print("无设备 OK 报警样本，跳过绘制。")


def _print_na_coverage(summary: dict, title: str):
    """打印 18 项特征有效率/NA 统计。"""
    total = summary.get("total_curves", 0)
    na_stats = summary.get("na_stats", {})
    if total == 0 or not na_stats:
        return
    print(f"  - {title} 18项特征有效覆盖:")
    parts = []
    for k in PROCESS_FEATURE_KEYS:
        na_cnt = na_stats.get(k, 0)
        valid_cnt = total - na_cnt
        parts.append(f"{k}:{valid_cnt}/{total}")
    print("    " + " | ".join(parts))


def _rate(num, denom):
    return f"{num}/{denom} ({num / denom:.1%})" if denom else "N/A"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=LOCAL_DB_FILE, type=Path)
    parser.add_argument("--labels", default=Path(__file__).with_name("data.csv"), type=Path)
    parser.add_argument("--mode", choices=("focused", "legacy"), default="focused")
    parser.add_argument("--process", choices=("single_step", "two_step", "auto"), default="auto")
    parser.add_argument("--plot", action="store_true", help="同时保存报警样本图（需要 matplotlib）")
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error(f"数据库不存在，请用 --db 指定已有 SQLite 文件：{args.db}")
    if not args.labels.is_file():
        parser.error(f"标注文件不存在：{args.labels}")
    labels = load_labels(args.labels)
    detector = RuleBasedDetector(detection_mode=args.mode, process_mode=args.process)
    groups, missing = evaluate_db(detector, args.db, labels, keep_plots=args.plot)
    print(f"拧紧曲线回测 | 模式={args.mode} 工艺={args.process} | 库中未找到的标注 ID: {missing}")
    for group, rows in groups.items():
        summary = detector.get_summary([r["result"] for r in rows])
        counts = summary["status_counts"]
        print(f"\n{group}: {len(rows)} 条，{counts}")
        if group == "UNKNOWN":
            continue
        metric = "设备 OK 报警率（非真实误报率）" if group == "DB_OK" else "检出率"
        print(f"  {metric}: {_rate(counts['NG'], counts['OK'] + counts['NG'])}")
        print(f"  规则: {summary['violation_stats']}，诊断: {summary['diagnosis_stats']}")
        _print_na_coverage(summary, group)
    print("\n人工确认故障：分母为可评估条数（OK + NG），同码命中仅适用于专项模式")
    for code, m in class_metrics(labels, groups["HUMAN_NG"]).items():
        matched = _rate(m["matched"], m["usable"]) if args.mode == "focused" else "N/A"
        print(f"  {code} {FAULT_NAMES[code]}: 标注={m['labeled']} 缺失={m['missing']} "
              f"无效={m['invalid']} 复核={m['review']} 检出={_rate(m['detected'], m['usable'])} "
              f"同码命中={matched} 漏检ID={m['missed_ids']}")
    if args.plot:
        visualize_results(groups["DB_OK"], groups["HUMAN_NG"])
        save_false_positives(groups["DB_OK"])


if __name__ == "__main__":
    main()
