"""
手动推理指定曲线ID
Manual Inference for Specific Curve IDs
"""

import sqlite3
import json
import logging
from pathlib import Path
from RulesPredict import RulesPredictor
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 数据库配置
LOCAL_DB_FILE = "/Users/ryan/Desktop/Ryan_Algorithm/database/curves_dataset.db"


def load_curves_by_ids(curve_ids):
    """
    根据curve_id列表从数据库加载曲线
    
    参数:
    - curve_ids: curve_id列表
    
    返回: [{'curve_id': ..., 'curve': [[torque], [angle]], 'status': ...}, ...]
    """
    if not Path(LOCAL_DB_FILE).exists():
        logger.error(f"数据库文件不存在: {LOCAL_DB_FILE}")
        return []
    
    conn = sqlite3.connect(LOCAL_DB_FILE)
    cursor = conn.cursor()
    
    curves_data = []
    
    try:
        for curve_id in curve_ids:
            cursor.execute(
                "SELECT curve_id, status, torque_curve, angle_curve FROM curves WHERE curve_id=?",
                (str(curve_id),)
            )
            result = cursor.fetchone()
            
            if result:
                cid, status, torque_json, angle_json = result
                
                try:
                    torque_data = json.loads(torque_json)
                    angle_data = json.loads(angle_json) if angle_json else [0.0] * len(torque_data)
                    
                    # 确保长度一致
                    min_len = min(len(torque_data), len(angle_data))
                    torque_data = torque_data[:min_len]
                    angle_data = angle_data[:min_len]
                    
                    curves_data.append({
                        'curve_id': cid,
                        'curve': [torque_data, angle_data],
                        'status': status
                    })
                    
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
    打印推理结果和详细指标
    
    参数:
    - curves_data: 曲线数据列表
    - predictor: 预测器实例
    """
    if not curves_data:
        print("没有可推理的曲线数据")
        return
    
    # 提取曲线用于预测
    curves = [item['curve'] for item in curves_data]
    
    # 执行预测
    result = predictor.predict(curves)
    
    # 获取详细结果（直接调用detector）
    detailed_results = predictor.detector.predict(curves)
    
    print("\n" + "="*80)
    print("                         推理结果报告                         ")
    print("="*80)
    
    for i, (data, detail, score) in enumerate(zip(curves_data, detailed_results, result['recon_errors'])):
        curve_id = data['curve_id']
        status = data['status']
        is_anomaly = detail['is_anomaly']
        features = detail.get('features', {})
        violations = detail.get('violations', [])
        passed_rules = detail.get('passed_rules', [])
        
        print(f"\n【曲线 {i+1}】")
        print(f"  Curve ID: {curve_id}")
        print(f"  数据库状态: {'正常 (Status=1)' if status == 1 else f'异常 (Status={status})'}")
        print(f"  规则检测结果: {'异常' if is_anomaly else '正常'}")
        print(f"  异常分数: {score:.6f} (阈值: {result['threshold']:.4f})")
        
        print(f"\n  特征指标:")
        print(f"    - 上升段占比 (Rising Ratio): {features.get('rising_ratio', 0):.4f}")
        print(f"    - 最高点位置 (Max Index): {features.get('max_idx', 0)}")
        print(f"    - 曲线长度 (Curve Length): {features.get('curve_length', 0)}")
        print(f"    - 单调性 (Is Monotonic): {features.get('is_monotonic', False)}")
        print(f"    - 波动次数 (Fluctuation Count): {features.get('fluctuation_count', 0)}")
        print(f"    - 最大单次下降 (Max Single Drop): {features.get('max_single_drop', 0):.4f}")
        print(f"    - 累计下降幅度 (Total Drop): {features.get('total_drop', 0):.4f}")
        
        print(f"\n  阈值对比:")
        print(f"    - 上升段占比阈值: >= {predictor.rising_ratio_threshold:.2f}")
        print(f"    - 最大波动次数: <= {predictor.max_fluctuation_count}")
        print(f"    - 最大单次下降: <= {predictor.max_single_drop:.2f}")
        print(f"    - 最大累计下降: <= {predictor.max_total_drop:.2f}")
        
        if violations:
            print(f"\n  违规项 ({len(violations)}条):")
            for v in violations:
                print(f"    ❌ {v['description']}")
                print(f"       规则: {v['rule']}")
                print(f"       实际值: {v['value']:.4f}")
                print(f"       阈值: {v['threshold']:.4f}")
                print(f"       严重程度: {v['severity']}")
        else:
            print(f"\n  ✅ 通过所有规则检查")
        
        if passed_rules:
            print(f"\n  通过的规则: {', '.join(passed_rules)}")
        
        print(f"\n  判定:")
        if is_anomaly:
            print(f"    🔴 异常曲线 (分数: {score:.6f} >= {result['threshold']:.4f})")
        else:
            print(f"    🟢 正常曲线 (分数: {score:.6f} < {result['threshold']:.4f})")
        
        print("-" * 80)


def visualize_curves(curves_data, predictor):
    """
    可视化曲线及其检测结果
    
    参数:
    - curves_data: 曲线数据列表
    - predictor: 预测器实例
    """
    if not curves_data:
        return
    
    # 设置中文字体（macOS）
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    curves = [item['curve'] for item in curves_data]
    detailed_results = predictor.detector.predict(curves)
    
    # 创建子图
    n_curves = len(curves_data)
    n_cols = min(3, n_curves)
    n_rows = (n_curves + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
    if n_curves == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n_rows > 1 else axes
    
    for i, (data, detail, ax) in enumerate(zip(curves_data, detailed_results, axes)):
        processed_curve = detail.get('processed_curve')
        
        if processed_curve is None:
            ax.text(0.5, 0.5, f"Curve {data['curve_id']}\n无效曲线", 
                   ha='center', va='center', fontsize=12)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            continue
        
        # 绘制曲线
        is_anomaly = detail['is_anomaly']
        color = 'red' if is_anomaly else 'green'
        ax.plot(processed_curve, color=color, linewidth=2)
        
        # 标记最高点
        features = detail.get('features', {})
        max_idx = features.get('max_idx', 0)
        if 0 <= max_idx < len(processed_curve):
            ax.axvline(x=max_idx, color='blue', linestyle='--', alpha=0.5, label='Max Point')
        
        # 设置标题
        curve_id = data['curve_id']
        status_text = "正常" if data['status'] == 1 else "异常"
        detect_text = "检出异常" if is_anomaly else "判定正常"
        
        title = f"Curve ID: {curve_id}\n"
        title += f"DB状态: {status_text} | 检测: {detect_text}\n"
        title += f"上升段: {features.get('rising_ratio', 0):.3f} | "
        title += f"波动: {features.get('fluctuation_count', 0)} | "
        title += f"单次降: {features.get('max_single_drop', 0):.3f}"
        
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('Index')
        ax.set_ylabel('Normalized Torque')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    
    # 隐藏多余的子图
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.savefig("inference_results.png", dpi=150, bbox_inches='tight')
    print(f"\n可视化结果已保存: inference_results.png")
    plt.close()


def main():
    """
    主函数：在这里输入要推理的curve_id列表
    """
    print("="*80)
    print("                    手动推理指定曲线                    ")
    print("="*80)
    
    # ==================== 在这里输入要推理的curve_id ====================
    # 示例：curve_ids = ['18594117654', '19002117655', '22528117659']
    
    curve_ids = [
        '26373117666',
        # '18491117654', 
        # '19236117656',
        # '19286117656',
        # '19576117656',
        # '20165117656',
        # '20168117656', 
        # '20171117656',
        # '20258117656',
        # '20288117656'
        # '20422117656',
        # '20891117657', 
        # '22511117659',
        # '32805117683',
        
    ]
    
    # ==================================================================
    
    print(f"\n要推理的曲线ID: {curve_ids}")
    print(f"总计: {len(curve_ids)} 条曲线\n")
    
    # 1. 加载曲线数据
    print("【步骤1】从数据库加载曲线...")
    curves_data = load_curves_by_ids(curve_ids)
    
    if not curves_data:
        print("❌ 未能加载任何曲线数据，请检查curve_id是否正确")
        return
    
    print(f"✅ 成功加载 {len(curves_data)} 条曲线\n")
    
    # 2. 创建预测器
    print("【步骤2】创建规则预测器...")
    predictor = RulesPredictor()
    print(f"✅ 预测器已就绪 (阈值: {predictor.safety_threshold:.4f})\n")
    
    # 3. 执行推理并打印结果
    print("【步骤3】执行推理...")
    print_inference_results(curves_data, predictor)
    
    # 4. 可视化
    print("\n【步骤4】生成可视化...")
    visualize_curves(curves_data, predictor)
    
    print("\n" + "="*80)
    print("推理完成！")
    print("="*80)


if __name__ == '__main__':
    main()
