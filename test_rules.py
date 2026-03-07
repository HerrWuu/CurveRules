"""
基于规则的拧紧曲线异常检测 - 测试脚本
Rule-based Tightening Curve Anomaly Detection - Test Script
"""

import pandas as pd
import numpy as np
import logging
import sqlite3
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from rulesCY import RuleBasedDetector

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== 数据库配置 ====================
LOCAL_DB_FILE = "/Users/ryan/Desktop/Ryan_Algorithm/database/curves_dataset.db"


def load_data_from_local_db():
    """
    从本地 SQLite 加载所有数据
    返回: (normal_data, abnormal_db_data)
    每条数据格式为: {'curve': [[torque], [angle]], 'curve_id': ...}
    """
    if not Path(LOCAL_DB_FILE).exists():
        logger.error(f"本地数据库文件 {LOCAL_DB_FILE} 不存在，请先运行 sync_to_local_db.py")
        return [], []
        
    conn = sqlite3.connect(LOCAL_DB_FILE)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT curve_id, status, torque_curve, angle_curve FROM curves")
        rows = cursor.fetchall()
        
        normal_data = []
        abnormal_db_data = []
        
        for curve_id, status, torque_json, angle_json in tqdm(rows, desc="Loading local DB"):
            try:
                torque_data = json.loads(torque_json)
                angle_data = json.loads(angle_json) if angle_json else [0.0] * len(torque_data)
                
                # 确保长度一致
                min_len = min(len(torque_data), len(angle_data))
                torque_data = torque_data[:min_len]
                angle_data = angle_data[:min_len]
                
                # 新格式: {'curve': [[torque], [angle]], 'curve_id': ...}
                data_obj = {
                    'curve': [torque_data, angle_data],
                    'curve_id': curve_id
                }
                
                # 1=Normal, 0=Abnormal
                if status == 1:
                    normal_data.append(data_obj)
                else:
                    abnormal_db_data.append(data_obj)
                    
            except Exception as e:
                logger.warning(f"Error parsing curve {curve_id}: {e}")
                continue
                
        return normal_data, abnormal_db_data
        
    except Exception as e:
        logger.error(f"Local DB error: {e}")
        return [], []
    finally:
        conn.close()


def load_csv_anomalies(csv_path):
    """
    加载CSV中的已知异常样本
    返回格式: [{'curve': [[torque], [angle]], 'label': ..., 'curve_id': ..., 'source': ...}, ...]
    """
    if not Path(csv_path).exists():
        logger.warning(f"CSV文件未找到: {csv_path}")
        return []

    df = pd.read_csv(csv_path)
    conn = sqlite3.connect(LOCAL_DB_FILE)
    cursor = conn.cursor()
    
    csv_anomalies = []
    
    try:
        for _, row in df.iterrows():
            curve_id = str(row['curve_id'])
            label = row['label_name']
            
            # 从本地DB查（同时获取扭矩和角度）
            cursor.execute("SELECT torque_curve, angle_curve FROM curves WHERE curve_id=?", (curve_id,))
            result = cursor.fetchone()
            
            if result:
                torque_data = json.loads(result[0])
                angle_data = json.loads(result[1]) if result[1] else [0.0] * len(torque_data)
                
                # 确保长度一致
                min_len = min(len(torque_data), len(angle_data))
                torque_data = torque_data[:min_len]
                angle_data = angle_data[:min_len]
                
                csv_anomalies.append({
                    'curve': [torque_data, angle_data],  # 新格式
                    'label': 'CSV_' + str(label), 
                    'curve_id': curve_id,
                    'source': 'CSV'
                })
    except Exception as e:
        logger.error(f"Loading CSV error: {e}")
    finally:
        conn.close()
        
    logger.info(f"从CSV加载了 {len(csv_anomalies)} 条异常样本")
    return csv_anomalies


def save_false_positives(detector, normal_data, output_dir="false_positives"):
    """
    保存所有误报的正常曲线，按违规类型分类存储
    
    参数:
    - detector: 检测器实例
    - normal_data: 正常数据列表 [{'curve': [[torque], [angle]], 'curve_id': ...}, ...]
    - output_dir: 输出目录
    """
    import os
    from pathlib import Path
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # 创建子目录（按违规类型）
    rising_ratio_dir = output_path / "rising_ratio"
    amplitude_single_dir = output_path / "amplitude_single"
    amplitude_total_dir = output_path / "amplitude_total"
    fluctuation_dir = output_path / "fluctuation"
    invalid_dir = output_path / "invalid_curve"
    other_dir = output_path / "other"
    
    rising_ratio_dir.mkdir(exist_ok=True)
    amplitude_single_dir.mkdir(exist_ok=True)
    amplitude_total_dir.mkdir(exist_ok=True)
    fluctuation_dir.mkdir(exist_ok=True)
    invalid_dir.mkdir(exist_ok=True)
    other_dir.mkdir(exist_ok=True)
    
    logger.info("开始保存误报曲线...")
    
    # 提取曲线数据
    normal_curves = [item['curve'] for item in normal_data]
    
    # 检测所有正常曲线
    normal_results = detector.predict(normal_curves)
    
    # 找出所有误报
    fp_count = 0
    violation_counts = {
        'rising_ratio': 0,
        'amplitude_single': 0,
        'amplitude_total': 0,
        'fluctuation': 0,
        'invalid_curve': 0,
        'other': 0
    }
    
    for idx, result in enumerate(normal_results):
        if not result['is_anomaly']:
            continue
        
        fp_count += 1
        
        # 获取违规类型
        violations = result.get('violations', [])
        if not violations:
            continue
        
        # 取第一个违规类型作为分类依据
        primary_violation = violations[0]['rule']
        
        # 确定保存目录
        if primary_violation == 'rising_ratio':
            save_dir = rising_ratio_dir
            violation_counts['rising_ratio'] += 1
        elif primary_violation == 'amplitude_single':
            save_dir = amplitude_single_dir
            violation_counts['amplitude_single'] += 1
        elif primary_violation == 'amplitude_total':
            save_dir = amplitude_total_dir
            violation_counts['amplitude_total'] += 1
        elif primary_violation == 'fluctuation':
            save_dir = fluctuation_dir
            violation_counts['fluctuation'] += 1
        elif primary_violation == 'invalid_curve':
            save_dir = invalid_dir
            violation_counts['invalid_curve'] += 1
        else:
            save_dir = other_dir
            violation_counts['other'] += 1
        
        # 绘制并保存曲线
        processed_curve = result.get('processed_curve')
        if processed_curve is None:
            continue
        
        # 获取 curve_id
        curve_id = normal_data[idx]['curve_id']
        
        plt.figure(figsize=(10, 6))
        plt.plot(processed_curve, linewidth=2)
        plt.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
        plt.grid(True, alpha=0.3)
        
        # 添加标题和信息
        features = result['features']
        title = f"Curve ID: {curve_id}\n"
        title += f"Rising Ratio: {features.get('rising_ratio', 0):.4f}, "
        title += f"Max Idx: {features.get('max_idx', 0)}, "
        title += f"Monotonic: {features.get('is_monotonic', False)}, "
        title += f"Fluctuations: {features.get('fluctuation_count', 0)}\n"
        title += f"Single Drop: {features.get('max_single_drop', 0):.4f}, "
        title += f"Total Drop: {features.get('total_drop', 0):.4f}\n"
        title += f"Violation: {primary_violation}"
        
        plt.title(title, fontsize=9)
        plt.xlabel('Index')
        plt.ylabel('Normalized Torque')
        
        # 保存文件 - 使用 curve_id 作为文件名
        filename = f"{curve_id}.png"
        filepath = save_dir / filename
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        plt.close()
        
        # 每100个打印一次进度
        if fp_count % 100 == 0:
            logger.info(f"已保存 {fp_count} 条误报曲线...")
    
    # 打印统计信息
    logger.info(f"\n误报曲线保存完成！")
    logger.info(f"总计: {fp_count} 条")
    logger.info(f"  - 上升段占比违规: {violation_counts['rising_ratio']} 条 -> {rising_ratio_dir}")
    logger.info(f"  - 单次下降违规: {violation_counts['amplitude_single']} 条 -> {amplitude_single_dir}")
    logger.info(f"  - 累计下降违规: {violation_counts['amplitude_total']} 条 -> {amplitude_total_dir}")
    logger.info(f"  - 波动违规: {violation_counts['fluctuation']} 条 -> {fluctuation_dir}")
    logger.info(f"  - 无效曲线: {violation_counts['invalid_curve']} 条 -> {invalid_dir}")
    if violation_counts['other'] > 0:
        logger.info(f"  - 其他违规: {violation_counts['other']} 条 -> {other_dir}")


def visualize_results(detector, normal_data, abnormal_db_data, csv_data_objs):
    """
    可视化检测结果
    """
    # 设置字体（避免中文乱码）
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 1. 可视化 CSV 异常样本
    logger.info("绘制 CSV 异常样本检测结果...")
    
    csv_curves = [item['curve'] for item in csv_data_objs]
    if len(csv_curves) > 0:
        csv_results = detector.predict(csv_curves)
        
        plt.figure(figsize=(15, 8))
        
        # 收集所有有效数据用于计算 y 轴范围
        all_csv_values = []
        
        for i, (result, data_obj) in enumerate(zip(csv_results, csv_data_objs)):
            if result.get('processed_curve') is None:
                continue
                
            processed_curve = result['processed_curve']
            is_detected = result['is_anomaly']
            
            all_csv_values.extend(processed_curve)
            
            color = 'red' if is_detected else 'green'  # 检出=红，漏检=绿
            status = "检出" if is_detected else "【漏检】"
            label_text = f"Sample {i+1} ({data_obj['label']}) - {status}"
            
            # 为了不让图太乱，只给漏检的加粗
            linewidth = 3 if not is_detected else 1
            alpha = 1.0 if not is_detected else 0.6
            
            plt.plot(processed_curve, color=color, label=label_text, linewidth=linewidth, alpha=alpha)
        
        # 设置合理的 y 轴范围
        if len(all_csv_values) > 0:
            all_csv_values = np.array(all_csv_values)
            try:
                y_min, y_max = np.percentile(all_csv_values, [1, 99])
                if np.isfinite(y_min) and np.isfinite(y_max) and y_max > y_min:
                    y_margin = (y_max - y_min) * 0.1
                    plt.ylim(y_min - y_margin, y_max + y_margin)
            except Exception as e:
                logger.warning(f"无法设置 y 轴范围: {e}")
                
        plt.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
        plt.title(f"CSV 异常样本检测结果 (规则检测)", fontsize=14)
        plt.legend(loc='best', fontsize='small')
        plt.grid(True, alpha=0.3)
        plt.savefig("csv_anomalies_rules_viz.png", dpi=150, bbox_inches='tight')
        print("已保存: csv_anomalies_rules_viz.png (绿色为漏检样本)")
        plt.close()
    else:
        print("无 CSV 异常样本，跳过绘制。")

    # 2. 可视化正常数据中的误报 (False Positives)
    logger.info("绘制正常数据误报样本...")
    
    normal_curves = [item['curve'] for item in normal_data]
    if len(normal_curves) > 0:
        normal_results = detector.predict(normal_curves)
        
        # 找出被判为异常的正常样本
        fp_indices = [i for i, r in enumerate(normal_results) if r['is_anomaly']]
        
        if len(fp_indices) > 0:
            # 最多取 5 个
            top_fp_indices = fp_indices[:5]
            
            plt.figure(figsize=(15, 8))
            
            all_values = []
            curves_to_plot = []
            
            for idx in top_fp_indices:
                result = normal_results[idx]
                if result.get('processed_curve') is None:
                    continue
                    
                processed_curve = result['processed_curve']
                violations = result['violations']
                
                curves_to_plot.append((processed_curve, idx, violations))
                all_values.extend(processed_curve)
            
            # 绘制曲线
            for processed_curve, idx, violations in curves_to_plot:
                violation_desc = ", ".join([v['rule'] for v in violations])
                plt.plot(processed_curve, label=f"FP Sample {idx} ({violation_desc})")
            
            # 设置合理的 y 轴范围
            if len(all_values) > 0:
                all_values = np.array(all_values)
                try:
                    y_min, y_max = np.percentile(all_values, [1, 99])
                    if np.isfinite(y_min) and np.isfinite(y_max) and y_max > y_min:
                        y_margin = (y_max - y_min) * 0.1
                        plt.ylim(y_min - y_margin, y_max + y_margin)
                except Exception as e:
                    logger.warning(f"无法设置 y 轴范围: {e}")
                
            plt.title(f"正常数据中的'误报'样本 (Top 5)", fontsize=14)
            plt.legend(loc='best', fontsize='small')
            plt.grid(True, alpha=0.3)
            plt.savefig("normal_fp_rules_viz.png", dpi=150, bbox_inches='tight')
            print(f"已保存: normal_fp_rules_viz.png (展示 {len(top_fp_indices)} 条误报样本)")
            plt.close()
        else:
            print("无误报样本，跳过绘制。")


def main():
    print("=" * 60)
    print("基于规则的拧紧曲线异常检测")
    print("Rule-based Tightening Curve Anomaly Detection")
    print("=" * 60)
    
    # 1. 数据准备
    print("\n【步骤1】从本地数据库加载所有数据...")
    normal_data, abnormal_db_data = load_data_from_local_db()
            
    print(f"数据加载统计:")
    print(f"  - 正常曲线 (Status=1): {len(normal_data)} 条")
    print(f"  - 数据库异常 (Status!=1): {len(abnormal_db_data)} 条")
    
    if len(normal_data) < 10:
        logger.warning(f"正常样本太少 ({len(normal_data)}条)，请先运行 sync_to_local_db.py 抓取更多数据！")
        
    # 2. 加载 CSV 异常数据
    print("\n【步骤2】加载CSV异常数据...")
    csv_data_objs = load_csv_anomalies('data.csv')
    csv_curves = [item['curve'] for item in csv_data_objs]
    
    # 3. 创建规则检测器（使用默认参数）
    print("\n【步骤3】创建规则检测器...")
    detector = RuleBasedDetector()
    
    print(f"检测器配置:")
    print(f"  - 起点阈值: {detector.min_torque_threshold}")
    print(f"  - 目标长度: {detector.target_length}")
    print(f"  - 上升段占比阈值: {detector.rising_ratio_threshold}")
    print(f"  - 最大波动次数: {detector.max_fluctuation_count}")
    print(f"  - 波动灵敏度: {detector.fluctuation_sensitivity}")
    
    # 4. 检测
    print("\n【步骤4】执行规则检测...")
    
    print("--- 检测正常数据 ---")
    normal_curves = [item['curve'] for item in normal_data]
    normal_results = detector.predict(normal_curves)
    normal_summary = detector.get_summary(normal_results)
    
    print("--- 检测 DB 异常数据 ---")
    if len(abnormal_db_data) > 0:
        abnormal_db_curves = [item['curve'] for item in abnormal_db_data]
        abnormal_db_results = detector.predict(abnormal_db_curves)
        abnormal_db_summary = detector.get_summary(abnormal_db_results)
    else:
        abnormal_db_results = []
        abnormal_db_summary = {'total_curves': 0, 'anomaly_count': 0, 'anomaly_rate': 0}
        
    print("--- 检测 CSV 异常数据 ---")
    if len(csv_curves) > 0:
        csv_results = detector.predict(csv_curves)
        csv_summary = detector.get_summary(csv_results)
    else:
        csv_results = []
        csv_summary = {'total_curves': 0, 'anomaly_count': 0, 'anomaly_rate': 0}
    
    # 5. 结果分析
    print("\n" + "="*60)
    print("                检测结果报告 (Results)                ")
    print("="*60)
    
    # 5.1 正常数据（误报率）
    print(f"\n【1. 正常数据 (误报率验证)】:")
    print(f"  - 总数量: {normal_summary['total_curves']} 条")
    print(f"  - 误判为异常: {normal_summary['anomaly_count']} 条")
    print(f"  - 误报率: {normal_summary['anomaly_rate']:.2%}")
    if normal_summary.get('violation_stats'):
        print(f"  - 违规统计: {normal_summary['violation_stats']}")
    
    # 5.2 DB异常数据（检出率）
    print(f"\n【2. DB中的异常数据 (Status!=1)】:")
    print(f"  - 总数量: {abnormal_db_summary['total_curves']} 条")
    print(f"  - 检出异常: {abnormal_db_summary['anomaly_count']} 条")
    print(f"  - 检出率: 【 {abnormal_db_summary['anomaly_rate']:.2%} 】")
    if abnormal_db_summary.get('violation_stats'):
        print(f"  - 违规统计: {abnormal_db_summary['violation_stats']}")
    
    # 评价
    if abnormal_db_summary['total_curves'] > 0:
        rate = abnormal_db_summary['anomaly_rate']
        if rate > 0.80:
            print("  -> 评价: 优秀 (成功识别绝大多数异常)")
        elif rate > 0.50:
            print("  -> 评价: 普通 (能识别部分，可能存在漏网之鱼)")
        else:
            print("  -> 评价: 较差 (大部分异常未被识别)")
    
    # 5.3 CSV异常数据（检出率）
    print(f"\n【3. CSV中的已知异常 (Known NG)】:")
    print(f"  - 总数量: {csv_summary['total_curves']} 条")
    print(f"  - 检出异常: {csv_summary['anomaly_count']} 条")
    print(f"  - 检出率: 【 {csv_summary['anomaly_rate']:.2%} 】")
    if csv_summary.get('violation_stats'):
        print(f"  - 违规统计: {csv_summary['violation_stats']}")
    
    # 评价
    if csv_summary['total_curves'] > 0:
        rate = csv_summary['anomaly_rate']
        if rate > 0.80:
            print("  -> 评价: 优秀 (成功识别绝大多数异常)")
        elif rate > 0.50:
            print("  -> 评价: 普通 (能识别部分，可能存在漏网之鱼)")
        else:
            print("  -> 评价: 较差 (大部分异常未被识别)")
    
    # 6. 详细分析：展示一些具体案例
    print("\n" + "="*60)
    print("                详细案例分析                ")
    print("="*60)
    
    # 6.1 展示一些漏检的CSV异常样本
    if len(csv_results) > 0:
        missed_csv = [(i, r, csv_data_objs[i]) for i, r in enumerate(csv_results) if not r['is_anomaly']]
        if len(missed_csv) > 0:
            print(f"\n【漏检的CSV异常样本】({len(missed_csv)}条):")
            for i, (idx, result, data_obj) in enumerate(missed_csv[:5]):  # 最多显示5条
                print(f"\n  样本 {idx+1} ({data_obj['label']}):")
                print(f"    - curve_id: {data_obj['curve_id']}")
                print(f"    - 特征: {result['features']}")
                print(f"    - 通过的规则: {result['passed_rules']}")
        else:
            print(f"\n【漏检的CSV异常样本】: 无 (全部检出！)")
    
    # 6.2 展示一些误报的正常样本
    if len(normal_results) > 0:
        fp_normal = [(i, r) for i, r in enumerate(normal_results) if r['is_anomaly']]
        if len(fp_normal) > 0:
            print(f"\n【误报的正常样本】({len(fp_normal)}条):")
            for i, (idx, result) in enumerate(fp_normal[:5]):  # 最多显示5条
                print(f"\n  样本 {idx+1}:")
                print(f"    - 特征: {result['features']}")
                print(f"    - 违规项:")
                for v in result['violations']:
                    print(f"      * {v['description']}: {v['value']:.4f} (阈值: {v['threshold']:.4f})")
        else:
            print(f"\n【误报的正常样本】: 无 (完美！)")
    
    # 7. 可视化
    print("\n" + "="*60)
    print("                可视化分析                ")
    print("="*60)
    
    visualize_results(detector, normal_data, abnormal_db_data, csv_data_objs)
    
    # 8. 保存误报曲线
    print("\n" + "="*60)
    print("                保存误报曲线                ")
    print("="*60)
    
    save_false_positives(detector, normal_data, output_dir="false_positives")
    
    print("\n" + "="*60)
    print("检测完成！")
    print("="*60)


if __name__ == '__main__':
    main()
