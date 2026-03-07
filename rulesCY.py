"""
基于规则的拧紧曲线异常检测器
Rule-based Tightening Curve Anomaly Detector
"""

import numpy as np
import logging
from typing import List, Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RuleBasedDetector:
    """
    基于物理规则的拧紧曲线异常检测器
    
    检测规则：
    1. 曲线预处理：
       - 起点：第一个扭矩>20Nm的位置
       - 终点：角度第一次达到最大值的位置往前推2个点
       - 归一化到[0,1]，重采样到固定长度500
    2. 最高点检测：找到max扭矩位置
    3. 上升段占比：从起点到最高点占整根有效曲线的比例 >= 阈值（默认68%）
    4. 单调性检查：检查整根曲线的下降幅度（单次≤5%，累计≤10%）
    5. 波动检查：统计整根曲线的显著波动次数
    """
    
    def __init__(self, 
                 min_torque_threshold: float = 20.0,
                 target_length: int = 500,
                 rising_ratio_threshold: float = 0.50,
                 max_fluctuation_count: int = 3,
                 fluctuation_sensitivity: float = 0.003,
                 max_single_drop: float = 0.03,
                 max_total_drop: float = 0.10):
        """
        参数:
        - min_torque_threshold: 起点判定阈值（原始扭矩值）
        - target_length: 标准化后的曲线长度
        - rising_ratio_threshold: 上升段最小占比（0-1），计算方式：max_idx / (end_idx - start_idx)
        - max_fluctuation_count: 允许的最大波动次数（超过此值判定为异常）
        - fluctuation_sensitivity: 波动检测灵敏度（归一化后的最小变化量）
        - max_single_drop: 单次下降的最大允许幅度（超过此值判定为异常）
        - max_total_drop: 累计下降的最大允许幅度（超过此值判定为异常）
        """
        self.min_torque_threshold = min_torque_threshold
        self.target_length = target_length
        self.rising_ratio_threshold = rising_ratio_threshold
        self.max_fluctuation_count = max_fluctuation_count
        self.fluctuation_sensitivity = fluctuation_sensitivity
        self.max_single_drop = max_single_drop
        self.max_total_drop = max_total_drop
        
    def preprocess_curve(self, torque_data: List[float], angle_data: List[float]) -> Optional[np.ndarray]:
        """
        预处理曲线：
        1. 找到扭矩>threshold的起点
        2. 从起点开始截取扭矩和角度数据
        3. 取两者长度最小值，截断较长的数据
        4. 在角度数据中找第一次达到最大值的位置，往前推3个点作为终点
        5. 用终点截断扭矩曲线
        6. 重采样到固定长度并归一化
        
        参数:
        - torque_data: 扭矩数据
        - angle_data: 角度数据
        
        返回: 处理后的曲线，如果无效则返回None
        """
        torque = np.array(torque_data, dtype=np.float32)
        angle = np.array(angle_data, dtype=np.float32)
        
        if len(torque) == 0 or len(angle) == 0:
            return None
        
        # 1. 找到起点（第一个扭矩>阈值的位置）
        start_idx = 0
        for i, value in enumerate(torque):
            if value > self.min_torque_threshold:
                start_idx = i
                break
        
        # 2. 从起点开始截取扭矩和角度数据
        torque_from_start = torque[start_idx:]
        angle_from_start = angle[start_idx:]
        
        # 3. 取两者长度最小值，截断较长的数据
        min_len = min(len(torque_from_start), len(angle_from_start))
        torque_trimmed = torque_from_start[:min_len]
        angle_trimmed = angle_from_start[:min_len]
        
        # 如果截断后太短，认为无效
        if min_len < 10:
            return None
        
        # 4. 在角度数据中找第一次达到最大值的位置，往前推3个点作为终点
        max_angle = np.max(angle_trimmed)
        max_angle_idx = -1
        
        # 从左往右找第一次达到最大值的位置
        for i in range(len(angle_trimmed)):
            if angle_trimmed[i] == max_angle:
                max_angle_idx = i
                break
        
        # 如果没找到最大值（理论上不会发生），使用最后一个点
        if max_angle_idx == -1:
            max_angle_idx = len(angle_trimmed) - 1
        
        # 往前推3个点作为终点，但不能小于0
        end_idx = max(0, max_angle_idx - 2)
        
        # 5. 用终点截断扭矩曲线
        final_curve = torque_trimmed[:end_idx + 1]
        
        # 如果最终曲线太短，认为无效
        if len(final_curve) < 10:
            return None
        
        # 6. 重采样到固定长度
        old_indices = np.linspace(0, len(final_curve) - 1, len(final_curve))
        new_indices = np.linspace(0, len(final_curve) - 1, self.target_length)
        resampled = np.interp(new_indices, old_indices, final_curve)
        
        # 7. 归一化到[0, 1]
        min_val = np.min(resampled)
        max_val = np.max(resampled)
        
        if max_val - min_val < 1e-6:  # 防止除零
            return None
        
        normalized = (resampled - min_val) / (max_val - min_val)
        
        # 处理NaN
        if np.isnan(normalized).any():
            normalized = np.nan_to_num(normalized, nan=0.0)
        
        return normalized
    
    def extract_features(self, curve: np.ndarray) -> Dict:
        """
        提取曲线特征
        
        返回特征字典：
        - max_torque: 最大扭矩值（归一化后）
        - max_idx: 最大扭矩位置索引
        - start_idx: 起点索引（预处理后固定为0）
        - end_idx: 终点索引（预处理后固定为len-1）
        - rising_ratio: 上升段占比 = max_idx / end_idx
                       表示从起点到最高点占整根有效曲线的比例
        - is_monotonic: 是否单调递增
        - fluctuation_count: 波动次数
        - max_single_drop: 最大单次下降幅度
        - total_drop: 累计下降幅度
        """
        features = {}
        
        # 基本特征
        features['max_torque'] = float(np.max(curve))
        features['max_idx'] = int(np.argmax(curve))
        features['start_idx'] = 0  # 预处理后起点固定为0
        features['end_idx'] = len(curve) - 1  # 终点为最后一个索引
        features['curve_length'] = len(curve)
        
        # 上升段占比：max_idx / end_idx
        # 表示从起点（扭矩>20）到最高点占整根有效曲线（起点到角度最大值）的比例
        features['rising_ratio'] = features['max_idx'] / features['end_idx'] if features['end_idx'] > 0 else 0
        
        # 单调性检查（检查整根曲线）
        drop_info = self._analyze_drops(curve)
        features['max_single_drop'] = drop_info['max_single_drop']
        features['total_drop'] = drop_info['total_drop']
        features['fluctuation_count'] = drop_info['fluctuation_count']
        
        # 判断是否单调（基于振幅限制）
        features['is_monotonic'] = (features['max_single_drop'] <= self.max_single_drop and 
                                   features['total_drop'] <= self.max_total_drop)
        
        return features
    
    def _analyze_drops(self, segment: np.ndarray) -> Dict:
        """
        分析曲线的下降情况
        
        基于一阶导数符号变化识别下降段：
        - 下降段开始：导数从非负变为负
        - 下降段结束：导数从负变为非负
        - 单次下降幅度：下降段起点值 - 终点值
        
        返回:
        - max_single_drop: 最大单次下降幅度（一个完整下降段的幅度）
        - total_drop: 累计下降幅度（所有下降段幅度之和）
        - fluctuation_count: 波动次数（下降段的数量）
        """
        if len(segment) < 2:
            return {
                'max_single_drop': 0.0,
                'total_drop': 0.0,
                'fluctuation_count': 0
            }
        
        # 计算一阶导数
        diff = np.diff(segment)
        
        # 判断每个点是否在下降（导数<0）
        # 使用灵敏度阈值过滤噪声
        threshold = self.fluctuation_sensitivity
        is_descending = diff < -threshold
        
        if not np.any(is_descending):
            # 没有显著下降，完美单调递增
            return {
                'max_single_drop': 0.0,
                'total_drop': 0.0,
                'fluctuation_count': 0
            }
        
        # 识别下降段的边界
        # 在数组前后添加False，方便检测边界
        extended = np.concatenate([[False], is_descending, [False]])
        
        # 找到下降段的起始和结束位置
        # diff = 1: 从非下降变为下降（段开始）
        # diff = -1: 从下降变为非下降（段结束）
        boundaries = np.diff(extended.astype(int))
        
        start_indices = np.where(boundaries == 1)[0]  # 下降段开始的索引
        end_indices = np.where(boundaries == -1)[0]   # 下降段结束的索引
        
        # 计算每个下降段的幅度
        drop_amplitudes = []
        for start_idx, end_idx in zip(start_indices, end_indices):
            # start_idx: 下降开始前的位置（曲线索引）
            # end_idx: 下降结束后的位置（曲线索引）
            # 下降幅度 = 起点值 - 终点值
            drop_amplitude = segment[start_idx] - segment[end_idx]
            drop_amplitudes.append(drop_amplitude)
        
        # 统计结果
        if len(drop_amplitudes) > 0:
            max_single_drop = float(np.max(drop_amplitudes))
            total_drop = float(np.sum(drop_amplitudes))
            fluctuation_count = len(drop_amplitudes)
        else:
            max_single_drop = 0.0
            total_drop = 0.0
            fluctuation_count = 0
        
        return {
            'max_single_drop': max_single_drop,
            'total_drop': total_drop,
            'fluctuation_count': fluctuation_count
        }
    
    def _check_monotonic(self, segment: np.ndarray) -> bool:
        """
        检查曲线是否有大幅度下降（已废弃，保留用于兼容）
        
        策略：
        1. 不使用平滑，直接检测原始曲线
        2. 找出所有下降段
        3. 如果存在大幅度下降（幅度超过阈值），判定为非单调
        """
        if len(segment) < 2:
            return True
        
        # 计算一阶导数（不平滑）
        diff = np.diff(segment)
        
        # 找出所有下降的点
        descending_points = diff < 0
        
        if not np.any(descending_points):
            # 没有下降点，完美单调递增
            return True
        
        # 检查下降幅度
        # 找出连续下降段的累计下降幅度
        descending_values = diff[descending_points]
        
        # 如果存在单次下降超过阈值的，判定为非单调
        max_single_drop = np.abs(np.min(descending_values))
        
        # 或者累计下降幅度超过阈值
        total_drop = np.abs(np.sum(descending_values))
        
        # 判定标准：
        # 1. 单次下降超过限制，或
        # 2. 累计下降超过限制
        if max_single_drop > self.max_single_drop or total_drop > self.max_total_drop:
            return False
        
        return True
    
    def _count_fluctuations(self, segment: np.ndarray) -> int:
        """
        统计曲线中的大幅度波动次数（改进版：统计所有显著的下降）
        
        策略：
        1. 不统计方向改变次数（容易被合并）
        2. 直接统计显著下降的次数
        3. 每次显著下降都算一次波动
        """
        if len(segment) < 3:
            return 0
        
        # 计算一阶导数（不平滑）
        diff = np.diff(segment)
        
        # 找出所有显著的下降点（下降幅度 > 阈值）
        # 阈值：1%的下降才算（提高阈值，降低敏感度）
        threshold = self.fluctuation_sensitivity * 1.0
        significant_drops = diff < -threshold
        
        # 统计显著下降的次数
        # 但要合并连续的下降（连续下降算1次）
        if not np.any(significant_drops):
            return 0
        
        # 找出下降段的起始点
        # 方法：检测从非下降到下降的转换点
        drop_starts = np.diff(np.concatenate([[False], significant_drops, [False]])).astype(int)
        # drop_starts[i] = 1 表示第i个位置开始下降
        # drop_starts[i] = -1 表示第i个位置结束下降
        
        # 统计下降段的数量（起始点数量）
        num_drops = np.sum(drop_starts == 1)
        
        return int(num_drops)
    
    def check_rules(self, features: Dict) -> Dict:
        """
        检查所有规则
        
        返回:
        {
            'is_anomaly': bool,
            'violations': List[Dict],  # 违规项列表
            'passed_rules': List[str],  # 通过的规则
            'features': Dict  # 特征值
        }
        """
        violations = []
        passed_rules = []
        
        # 规则1: 上升段占比检查
        if features['rising_ratio'] < self.rising_ratio_threshold:
            violations.append({
                'rule': 'rising_ratio',
                'description': f"上升段占比过低",
                'value': features['rising_ratio'],
                'threshold': self.rising_ratio_threshold,
                'severity': 'high'
            })
        else:
            passed_rules.append('rising_ratio')
        
        # 规则2: 振幅检查（单次下降）
        if features['max_single_drop'] > self.max_single_drop:
            violations.append({
                'rule': 'amplitude_single',
                'description': f"单次下降幅度过大",
                'value': features['max_single_drop'],
                'threshold': self.max_single_drop,
                'severity': 'high'
            })
        else:
            passed_rules.append('amplitude_single')
        
        # 规则3: 振幅检查（累计下降）
        if features['total_drop'] > self.max_total_drop:
            violations.append({
                'rule': 'amplitude_total',
                'description': f"累计下降幅度过大",
                'value': features['total_drop'],
                'threshold': self.max_total_drop,
                'severity': 'high'
            })
        else:
            passed_rules.append('amplitude_total')
        
        # 规则4: 波动次数检查
        if features['fluctuation_count'] > self.max_fluctuation_count:
            violations.append({
                'rule': 'fluctuation',
                'description': f"波动次数过多",
                'value': features['fluctuation_count'],
                'threshold': self.max_fluctuation_count,
                'severity': 'medium'
            })
        else:
            passed_rules.append('fluctuation')
        
        # 判定结果
        is_anomaly = len(violations) > 0
        
        return {
            'is_anomaly': is_anomaly,
            'violations': violations,
            'passed_rules': passed_rules,
            'features': features
        }
    
    def predict_single(self, torque_data: List[float], angle_data: List[float]) -> Optional[Dict]:
        """
        检测单条曲线
        
        参数:
        - torque_data: 扭矩数据
        - angle_data: 角度数据
        
        返回: 检测结果字典，如果曲线无效则返回None
        """
        # 1. 预处理
        processed_curve = self.preprocess_curve(torque_data, angle_data)
        
        if processed_curve is None:
            return None
        
        # 2. 提取特征
        features = self.extract_features(processed_curve)
        
        # 3. 检查规则
        result = self.check_rules(features)
        
        # 4. 添加处理后的曲线（用于可视化）
        result['processed_curve'] = processed_curve
        
        return result
    
    def predict(self, curves: List[List[List[float]]]) -> List[Dict]:
        """
        批量检测曲线
        
        参数:
        - curves: 曲线数据列表，格式为 [[[torque1], [angle1]], [[torque2], [angle2]], ...]
                 每条曲线包含两个数组：[扭矩数据, 角度数据]
        
        返回: 检测结果列表
        """
        results = []
        
        for i, curve in enumerate(curves):
            # 检查格式
            if not isinstance(curve, (list, tuple)) or len(curve) != 2:
                logger.warning(f"曲线 {i} 格式错误，应为 [[torque], [angle]]")
                results.append({
                    'is_anomaly': True,
                    'violations': [{'rule': 'invalid_format', 'description': '曲线格式错误'}],
                    'passed_rules': [],
                    'features': {}
                })
                continue
            
            torque_data = curve[0]
            angle_data = curve[1]
            
            result = self.predict_single(torque_data, angle_data)
            
            if result is None:
                logger.warning(f"曲线 {i} 预处理失败，跳过")
                results.append({
                    'is_anomaly': True,
                    'violations': [{'rule': 'invalid_curve', 'description': '曲线无效'}],
                    'passed_rules': [],
                    'features': {}
                })
            else:
                results.append(result)
        
        return results
    
    def get_summary(self, results: List[Dict]) -> Dict:
        """
        生成检测结果摘要
        """
        total = len(results)
        anomalies = sum(1 for r in results if r['is_anomaly'])
        normal = total - anomalies
        
        # 统计各类违规
        violation_stats = {}
        for result in results:
            for v in result.get('violations', []):
                rule_name = v['rule']
                violation_stats[rule_name] = violation_stats.get(rule_name, 0) + 1
        
        return {
            'total_curves': total,
            'normal_count': normal,
            'anomaly_count': anomalies,
            'anomaly_rate': anomalies / total if total > 0 else 0,
            'violation_stats': violation_stats
        }

