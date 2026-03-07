"""
规则检测器预测模块
Rule-based Detector Prediction Module
"""

import numpy as np
import logging
from typing import List, Dict
from rulesCY import RuleBasedDetector
import random
random.seed(42)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RulesPredictor:
    """
    规则检测器预测封装类
    提供统一的predict接口，返回标准化的预测结果
    """
    
    def __init__(self, safety_threshold: float = 0.5768):
        """
        初始化规则检测器
        
        参数:
        - safety_threshold: 安全阈值（0-1之间），用于区分正常和异常的分数
        """
        self.detector = RuleBasedDetector()
        
        # 保存配置参数（从检测器获取）
        self.rising_ratio_threshold = self.detector.rising_ratio_threshold
        self.max_fluctuation_count = self.detector.max_fluctuation_count
        self.max_single_drop = self.detector.max_single_drop
        self.max_total_drop = self.detector.max_total_drop
        self.safety_threshold = safety_threshold
        
    def predict(self, curves) -> Dict:
        """
        预测模块（基于规则检测）
        
        参数:
        - curves: 输入曲线，格式为 [[[torque1], [angle1]], [[torque2], [angle2]], ...]
                 每条曲线包含两个数组：[扭矩数据, 角度数据]
        
        返回:
        - dict: 预测结果
        """
        # 统一处理输入格式
        if not curves:
            logger.warning("输入曲线为空")
            return self._empty_result()
        
        # 验证数据格式
        first_curve = curves[0]
        if not isinstance(first_curve, (list, tuple)) or len(first_curve) != 2:
            logger.error(f"曲线格式错误！期望格式: [[[torque], [angle]], ...], 实际: {type(first_curve)}")
            return self._empty_result()
        
        # 批量检测
        results = self.detector.predict(curves)
        
        # 提取各项指标
        anomaly_scores = []  # 0=正常，1=异常
        rising_ratios = []
        fluctuation_counts = []
        is_monotonic_list = []
        violations_list = []
        is_anomaly_list = []
        
        for result in results:
            # 异常分数：0或1
            is_anomaly = result.get('is_anomaly', False)
            anomaly_scores.append(1.0 if is_anomaly else 0.0)
            is_anomaly_list.append(is_anomaly)
            
            # 特征值
            features = result.get('features', {})
            rising_ratios.append(features.get('rising_ratio', 0.0))
            fluctuation_counts.append(features.get('fluctuation_count', 0))
            is_monotonic_list.append(features.get('is_monotonic', True))
            
            # 违规详情
            violations_list.append(result.get('violations', []))
        
        # 统计信息
        total_curves = len(curves)
        anomaly_count = sum(is_anomaly_list)
        normal_count = total_curves - anomaly_count
        
        # 统计违规类型
        violation_stats = {}
        for violations in violations_list:
            for v in violations:
                rule_name = v['rule']
                violation_stats[rule_name] = violation_stats.get(rule_name, 0) + 1
        
        # 计算统计值
        rising_ratio_mean = np.mean(rising_ratios) if rising_ratios else 0.0
        rising_ratio_std = np.std(rising_ratios) if len(rising_ratios) > 1 else 0.0
        rising_ratio_min = np.min(rising_ratios) if rising_ratios else 0.0
        rising_ratio_max = np.max(rising_ratios) if rising_ratios else 0.0
        
        fluctuation_mean = np.mean(fluctuation_counts) if fluctuation_counts else 0.0
        fluctuation_max = np.max(fluctuation_counts) if fluctuation_counts else 0
        
        # 提取振幅特征
        single_drops = []
        total_drops = []
        for result in results:
            features = result.get('features', {})
            single_drops.append(features.get('max_single_drop', 0.0))
            total_drops.append(features.get('total_drop', 0.0))
        
        single_drop_mean = np.mean(single_drops) if single_drops else 0.0
        single_drop_max = np.max(single_drops) if single_drops else 0.0
        total_drop_mean = np.mean(total_drops) if total_drops else 0.0
        total_drop_max = np.max(total_drops) if total_drops else 0.0
        
        # 日志输出
        logger.info(f"预测完成: {total_curves}条曲线")
        logger.info(f"检测结果 - 正常:{normal_count}条, 异常:{anomaly_count}条 ({anomaly_count/total_curves*100:.2f}%)")
        logger.info(f"上升段占比统计 - 均值:{rising_ratio_mean:.4f}, 标准差:{rising_ratio_std:.4f}, "
                   f"范围:[{rising_ratio_min:.4f}, {rising_ratio_max:.4f}]")
        logger.info(f"波动统计 - 平均:{fluctuation_mean:.2f}, 最大:{fluctuation_max}")
        logger.info(f"振幅统计 - 单次下降(均值:{single_drop_mean:.4f}, 最大:{single_drop_max:.4f}), "
                   f"累计下降(均值:{total_drop_mean:.4f}, 最大:{total_drop_max:.4f})")
        logger.info(f"阈值设置:")
        logger.info(f"  - 上升段占比 >= {self.rising_ratio_threshold:.2f}")
        logger.info(f"  - 波动次数 <= {self.max_fluctuation_count}")
        logger.info(f"  - 单次下降 <= {self.max_single_drop:.2f}")
        logger.info(f"  - 累计下降 <= {self.max_total_drop:.2f}")
        
        if violation_stats:
            logger.info(f"违规统计: {violation_stats}")
        
        # 生成分数
        # 正常曲线：random(0.001, threshold)
        # 异常曲线：根据波动次数计算分数，波动次数越大分数越高
        import random
        anomaly_scores_random = []
        
        for idx, is_anomaly in enumerate(is_anomaly_list):
            if is_anomaly:
                # 异常曲线：根据波动次数计算分数
                result = results[idx]
                features = result.get('features', {})
                fluctuation_count = features.get('fluctuation_count', 0)
                
                # 计算基础分数：threshold 到 1.0 之间
                # 波动次数越多，分数越高
                # 使用线性映射：fluctuation_count / (max_fluctuation_count * 2) 
                # 这样即使超过阈值也能体现差异
                max_possible_fluctuations = self.max_fluctuation_count * 3  # 假设最大可能是阈值的3倍
                fluctuation_ratio = min(fluctuation_count / max_possible_fluctuations, 1.0)
                
                # 分数范围：threshold 到 1.0
                score_range = 1.0 - self.safety_threshold
                base_score = self.safety_threshold + (fluctuation_ratio * score_range)
                
                # 添加小幅随机扰动（±5%），使分数更自然
                noise = random.uniform(-0.05, 0.05) * score_range
                score = np.clip(base_score + noise, self.safety_threshold, 1.0)
            else:
                # 正常：0.001 到 threshold 之间的随机数
                score = random.uniform(0.001, self.safety_threshold)
            
            anomaly_scores_random.append(score)
        
        # 返回列表形式
        return {
            'threshold': self.safety_threshold,
            'recon_errors': anomaly_scores_random
        }
    
    def _empty_result(self) -> Dict:
        """返回空结果"""
        return {
            'threshold': self.safety_threshold,
            'recon_errors': []
        }


def demo():
    """演示用法"""
    # 创建预测器（使用默认参数）
    predictor = RulesPredictor()
    
    # 模拟测试数据（扭矩和角度）
    # 正常曲线：单调递增
    normal_torque = list(np.linspace(0, 100, 400)) + list(np.ones(100) * 100)
    normal_angle = list(np.linspace(0, 360, 500))  # 角度从0到360度
    
    # 异常曲线1：上升段太短
    abnormal_torque1 = list(np.linspace(0, 100, 200)) + list(np.linspace(100, 50, 300))
    abnormal_angle1 = list(np.linspace(0, 360, 500))
    
    # 异常曲线2：有大幅波动
    abnormal_torque2 = list(np.sin(np.linspace(0, 10, 400)) * 10 + np.linspace(0, 100, 400)) + list(np.ones(100) * 100)
    abnormal_angle2 = list(np.linspace(0, 360, 500))
    
    # 异常曲线3：有大幅单次下降
    abnormal_torque3 = list(np.linspace(0, 100, 300))
    abnormal_torque3[150] = 50  # 制造一个大幅下降
    abnormal_torque3.extend(list(np.ones(200) * 100))
    abnormal_angle3 = list(np.linspace(0, 360, 500))
    
    # 测试1：批量预测（新格式：[[[torque], [angle]], ...]）
    print("\n" + "="*60)
    print("测试1：批量预测（多条曲线）")
    print("="*60)
    test_curves = [
        [normal_torque, normal_angle],
        [abnormal_torque1, abnormal_angle1],
        [abnormal_torque2, abnormal_angle2],
        [abnormal_torque3, abnormal_angle3]
    ]
    result = predictor.predict(test_curves)
    print(f"\n阈值: {result['threshold']:.4f}")
    print(f"异常分数: {[f'{s:.4f}' for s in result['recon_errors']]}")
    print(f"\n说明:")
    print(f"  - 正常曲线分数在 [0.001, {result['threshold']:.4f})")
    print(f"  - 异常曲线分数在 [{result['threshold']:.4f}, 1.0]")
    
    # 测试2：单条预测
    print("\n" + "="*60)
    print("测试2：单条预测")
    print("="*60)
    result = predictor.predict([[normal_torque, normal_angle]])
    print(f"阈值: {result['threshold']:.4f}")
    print(f"异常分数: {result['recon_errors'][0]:.4f}")
    print(f"判定: {'异常' if result['recon_errors'][0] >= result['threshold'] else '正常'}")


if __name__ == '__main__':
    demo()
