"""
导出指定曲线的原始数据到CSV
Export Raw Curve Data to CSV
"""

import sqlite3
import json
import pandas as pd
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 数据库配置
LOCAL_DB_FILE = "/Users/ryan/Desktop/Ryan_Algorithm/database/curves_dataset.db"


def load_curves_by_ids(curve_ids):
    """
    根据curve_id列表从数据库加载曲线原始数据
    
    参数:
    - curve_ids: curve_id列表
    
    返回: [{'curve_id': ..., 'status': ..., 'torque': [...], 'angle': [...]}, ...]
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
                    angle_data = json.loads(angle_json) if angle_json else []
                    
                    curves_data.append({
                        'curve_id': cid,
                        'status': status,
                        'torque': torque_data,
                        'angle': angle_data
                    })
                    
                    logger.info(f"✅ 成功加载曲线: {cid} (Status={status}, 长度={len(torque_data)})")
                    
                except Exception as e:
                    logger.error(f"❌ 解析曲线 {curve_id} 失败: {e}")
            else:
                logger.warning(f"⚠️  未找到曲线: {curve_id}")
                
    finally:
        conn.close()
    
    return curves_data


def export_to_csv(curves_data, output_file="exported_curves.csv"):
    """
    将曲线数据导出到CSV文件（仅宽格式，仅扭矩数据）
    
    参数:
    - curves_data: 曲线数据列表
    - output_file: 输出文件名
    """
    if not curves_data:
        logger.error("没有数据可导出")
        return
    
    # 宽格式（每条曲线一行，仅扭矩数据）
    wide_data = []
    for data in curves_data:
        wide_data.append({
            'curve_id': data['curve_id'],
            'status': data['status'],
            'torque_length': len(data['torque']),
            'torque_data': json.dumps(data['torque'])
        })
    
    df_wide = pd.DataFrame(wide_data)
    df_wide.to_csv(output_file, index=False, encoding='utf-8-sig')
    logger.info(f"✅ 数据已保存: {output_file}")
    
    # 打印统计信息
    print("\n" + "="*60)
    print("导出统计")
    print("="*60)
    print(f"总曲线数: {len(curves_data)}")
    print(f"输出文件: {output_file}")
    print(f"格式: 宽格式（每条曲线一行，仅扭矩数据）")
    print("="*60)


def print_summary(curves_data):
    """
    打印数据摘要
    """
    if not curves_data:
        return
    
    print("\n" + "="*60)
    print("数据摘要")
    print("="*60)
    
    for i, data in enumerate(curves_data, 1):
        print(f"\n【曲线 {i}】")
        print(f"  Curve ID: {data['curve_id']}")
        status_text = '正常 (Status=1)' if data['status'] == 1 else f"异常 (Status={data['status']})"
        print(f"  状态: {status_text}")
        print(f"  扭矩数据点数: {len(data['torque'])}")
        
        if len(data['torque']) > 0:
            torque = data['torque']
            print(f"  扭矩范围: [{min(torque):.2f}, {max(torque):.2f}]")
            print(f"  扭矩前5个点: {torque[:5]}")
    
    print("\n" + "="*60)


def main():
    """
    主函数：在这里输入要导出的curve_id列表
    """
    print("="*60)
    print("          导出曲线原始数据到CSV          ")
    print("="*60)
    
    # ==================== 在这里输入要导出的curve_id ====================
    # 示例：curve_ids = ['18594117654', '19002117655', '22528117659']
    
    curve_ids = [
        '18594117654',
        '20165117656',
        '21229117657',
        '22187117659',
        '22511117659',
        '39677117696'
    ]
    
    # ==================================================================
    
    print(f"\n要导出的曲线ID: {curve_ids}")
    print(f"总计: {len(curve_ids)} 条曲线\n")
    
    # 1. 加载曲线数据
    print("【步骤1】从数据库加载曲线...")
    curves_data = load_curves_by_ids(curve_ids)
    
    if not curves_data:
        print("\n❌ 未能加载任何曲线数据，请检查curve_id是否正确")
        return
    
    print(f"\n✅ 成功加载 {len(curves_data)}/{len(curve_ids)} 条曲线")
    
    # 2. 打印数据摘要
    print_summary(curves_data)
    
    # 3. 导出到CSV
    print("\n【步骤2】导出到CSV文件...")
    export_to_csv(curves_data, output_file="exported_curves.csv")
    
    print("\n" + "="*60)
    print("导出完成！")
    print("="*60)


if __name__ == '__main__':
    main()
