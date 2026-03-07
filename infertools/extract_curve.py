import sqlite3
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 本地数据库文件
LOCAL_DB_FILE = "curves_dataset.db"

def extract_curve_from_torque_threshold(curve_id=None, torque_threshold=20.0):
    """
    从数据库中提取一条曲线数据，包含扭矩和角度
    从扭矩大于指定阈值开始截取
    
    参数:
        curve_id: 曲线ID，如果为None则随机取一条
        torque_threshold: 扭矩阈值（Nm），默认20.0
    
    返回:
        dict: {
            'curve_id': 曲线ID,
            'torque': 扭矩数组,
            'angle': 角度数组,
            'status': 状态 (1=正常, 0=异常)
        }
    """
    conn = sqlite3.connect(LOCAL_DB_FILE)
    cursor = conn.cursor()
    
    # 如果没有指定curve_id，随机取一条
    if curve_id is None:
        cursor.execute("SELECT curve_id FROM curves LIMIT 1")
        result = cursor.fetchone()
        if not result:
            print("数据库中没有数据！")
            conn.close()
            return None
        curve_id = result[0]
    
    # 查询曲线数据
    cursor.execute(
        "SELECT curve_id, torque_curve, angle_curve, status FROM curves WHERE curve_id=?",
        (curve_id,)
    )
    result = cursor.fetchone()
    conn.close()
    
    if not result:
        print(f"未找到曲线ID: {curve_id}")
        return None
    
    curve_id, torque_json, angle_json, status = result
    
    # 解析JSON数据
    torque_data = json.loads(torque_json)
    angle_data = json.loads(angle_json) if angle_json else []
    
    # 转换为numpy数组便于处理
    torque_array = np.array(torque_data)
    angle_array = np.array(angle_data) if angle_data else np.zeros_like(torque_array)
    
    # 找到第一个扭矩大于阈值的索引
    indices = np.where(torque_array > torque_threshold)[0]
    
    if len(indices) == 0:
        print(f"曲线 {curve_id} 中没有扭矩大于 {torque_threshold} Nm 的数据点")
        return None
    
    start_idx = indices[0]
    
    # 从该索引开始截取数据
    torque_filtered = torque_array[start_idx:]
    angle_filtered = angle_array[start_idx:]
    
    # 只保留角度单调递增的部分，去除回弹段
    if len(angle_filtered) > 1:
        angle_diff = np.diff(angle_filtered)
        # 找到第一个角度递减的位置
        negative_indices = np.where(angle_diff < 0)[0]
        if len(negative_indices) > 0:
            # 截取到第一个递减点之前
            end_idx = negative_indices[0] + 1
            torque_filtered = torque_filtered[:end_idx]
            angle_filtered = angle_filtered[:end_idx]
    
    torque_filtered = torque_filtered.tolist()
    angle_filtered = angle_filtered.tolist()
    
    result_data = {
        'curve_id': curve_id,
        'torque': torque_filtered,
        'angle': angle_filtered,
        'status': status,
        'data_points': len(torque_filtered),
        'torque_max': max(torque_filtered),
        'torque_min': min(torque_filtered),
        'angle_max': max(angle_filtered) if angle_filtered else 0,
        'angle_min': min(angle_filtered) if angle_filtered else 0
    }
    
    return result_data

def print_curve_info(curve_data):
    """打印曲线信息"""
    if not curve_data:
        return
    
    print("\n" + "="*50)
    print(f"曲线ID: {curve_data['curve_id']}")
    print(f"状态: {'正常' if curve_data['status'] == 1 else '异常'}")
    print(f"数据点数: {curve_data['data_points']}")
    print(f"扭矩范围: {curve_data['torque_min']:.2f} ~ {curve_data['torque_max']:.2f} Nm")
    print(f"角度范围: {curve_data['angle_min']:.2f} ~ {curve_data['angle_max']:.2f} 度")
    print("="*50)
    print(f"\n前10个数据点:")
    print(f"扭矩: {curve_data['torque'][:10]}")
    print(f"角度: {curve_data['angle'][:10]}")

def plot_curve(curve_data, save_path=None):
    """
    绘制扭矩-角度曲线图
    以第一个角度值为0点，角度为x轴，扭矩为y轴
    
    参数:
        curve_data: 曲线数据字典
        save_path: 保存路径，如果为None则显示图形
    """
    if not curve_data:
        print("没有数据可绘制")
        return
    
    # 获取角度和扭矩数据
    angle_array = np.array(curve_data['angle'])
    torque_array = np.array(curve_data['torque'])
    
    # 以第一个角度值为0点，进行偏移
    if len(angle_array) > 0:
        angle_offset = angle_array[0]
        angle_normalized = angle_array - angle_offset
    else:
        angle_normalized = angle_array
    
    # 创建图形
    plt.figure(figsize=(12, 6))
    
    # 根据状态选择颜色
    color = 'green' if curve_data['status'] == 1 else 'red'
    status_text = '正常' if curve_data['status'] == 1 else '异常'
    
    # 绘制曲线
    plt.plot(angle_normalized, torque_array, color=color, linewidth=1.5, label=f'状态: {status_text}')
    
    # 设置标题和标签
    plt.title(f"扭矩-角度曲线 (ID: {curve_data['curve_id']})", fontsize=14, fontweight='bold')
    plt.xlabel('角度 (度)', fontsize=12)
    plt.ylabel('扭矩 (Nm)', fontsize=12)
    
    # 添加网格
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # 添加图例
    plt.legend(loc='best', fontsize=10)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图形已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()

if __name__ == "__main__":
    # 提取一条曲线，从扭矩大于20Nm开始
    curve = extract_curve_from_torque_threshold(torque_threshold=20.0)
    
    if curve:
        print_curve_info(curve)
        
        # 保存数据到JSON文件
        output_file = f"curve_{curve['curve_id']}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(curve, f, indent=2, ensure_ascii=False)
        print(f"\n数据已保存到: {output_file}")
        
        # 绘制并保存图形
        plot_file = f"curve_{curve['curve_id']}.png"
        plot_curve(curve, save_path=plot_file)
