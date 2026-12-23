"""
RuleBasedDetector & RulesPredictor V2.0 单元测试套件
覆盖：
1. 正常工况（单步、含噪单步、两步含合法 T1 停枪、低扭矩 12 Nm 螺栓）
2. 全部物理故障模式（屈服平台、缓跌滑牙、终拧段中段打滑、粘滑振荡、认帽/脱帽、快旋阻力过高、咬死卡滞、终拧过冲）
3. 边界条件与 N/A 语义（全零角度、单步 delta/dtheta_stop=None、无快旋段 rs_torque_*=None、无效曲线、确定性、V1.0 兼容）
"""

import unittest

import numpy as np

from RulesPredict import RulesPredictor
from rulesCY import PROCESS_FEATURE_KEYS, RuleBasedDetector


def make_single_step_normal(target_torque: float = 100.0):
    angle = np.concatenate(
        [np.linspace(0.0, 200.0, 100), np.linspace(200.0, 280.0, 160)[1:]]
    )
    torque = np.concatenate(
        [np.full(100, 0.4), np.linspace(0.4, target_torque, 160)[1:]]
    )
    return torque.tolist(), angle.tolist()


def make_two_step_normal():
    angle_rd = np.linspace(0.0, 180.0, 80)
    t_rd = np.full(80, 0.5)

    angle_s1 = np.linspace(180.0, 220.0, 60)[1:]
    t_s1 = np.linspace(0.5, 45.0, 60)[1:]

    # 合法 T1 停枪保持段：角度漂移 1.0°，扭矩衰减 50%
    angle_stop = np.linspace(220.0, 221.0, 15)[1:]
    t_stop = np.linspace(45.0, 22.5, 15)[1:]

    angle_s2 = np.linspace(221.0, 275.0, 80)[1:]
    t_s2 = np.linspace(22.5, 100.0, 80)[1:]

    angle = np.concatenate([angle_rd, angle_s1, angle_stop, angle_s2])
    torque = np.concatenate([t_rd, t_s1, t_stop, t_s2])
    return torque.tolist(), angle.tolist()


class TestCurveRulesV2(unittest.TestCase):
    def setUp(self):
        self.detector = RuleBasedDetector()
        self.predictor = RulesPredictor()

    def test_normal_single_step(self):
        t, a = make_single_step_normal(100.0)
        res = self.detector.predict_single(t, a)
        self.assertIsNotNone(res)
        self.assertFalse(res["is_anomaly"], f"误报: {res['violations']}")
        self.assertEqual(res["diagnosis"], ["正常"])
        feats = res["features"]
        self.assertIsNotNone(feats["k2"])
        self.assertGreater(feats["k2"], 0.5)
        self.assertIsNotNone(feats["rho"])
        self.assertGreater(feats["rho"], 0.8)
        self.assertIsNotNone(feats["energy"])
        self.assertGreater(feats["energy"], 0.0)

    def test_normal_noisy_single_step(self):
        rng = np.random.default_rng(123)
        t, a = make_single_step_normal(100.0)
        t_arr = np.asarray(t) + rng.normal(0.0, 0.25, size=len(t))
        t_arr = np.maximum(0.0, t_arr)
        res = self.detector.predict_single(t_arr.tolist(), a)
        self.assertIsNotNone(res)
        self.assertFalse(res["is_anomaly"], f"带噪正常曲线误报: {res['violations']}")

    def test_normal_two_step_with_t1_stop(self):
        t, a = make_two_step_normal()
        res = self.detector.predict_single(t, a)
        self.assertIsNotNone(res)
        self.assertFalse(res["is_anomaly"], f"两步正常曲线误报: {res['violations']}")
        feats = res["features"]
        self.assertTrue(feats["has_real_t1_stop"])
        self.assertIsNotNone(feats["delta"])
        self.assertAlmostEqual(feats["delta"], 50.0, delta=3.0)
        self.assertIsNotNone(feats["dtheta_stop"])
        self.assertLessEqual(feats["dtheta_stop"], 5.0)
        self.assertLessEqual(feats["max_single_drop"], 0.05)

    def test_normal_low_torque_bolt(self):
        t, a = make_single_step_normal(target_torque=12.0)
        res = self.detector.predict_single(t, a)
        self.assertIsNotNone(res)
        self.assertFalse(res["is_anomaly"], f"低扭矩螺栓误报: {res['violations']}")
        self.assertGreater(res["features"]["theta_snug"], 100.0)

    def test_fault_yielding_plateau(self):
        angle_rd = np.linspace(0.0, 180.0, 80)
        t_rd = np.full(80, 0.4)
        angle_climb = np.linspace(180.0, 230.0, 70)[1:]
        t_climb = np.linspace(0.4, 90.0, 70)[1:]
        angle_plat = np.linspace(230.0, 248.0, 50)[1:]
        t_plat = np.linspace(90.0, 91.2, 50)[1:]

        angle = np.concatenate([angle_rd, angle_climb, angle_plat]).tolist()
        torque = np.concatenate([t_rd, t_climb, t_plat]).tolist()

        res = self.detector.predict_single(torque, angle)
        self.assertIsNotNone(res)
        self.assertTrue(res["is_anomaly"])
        rules = {v["rule"] for v in res["violations"]}
        self.assertIn("yield_plateau", rules)
        self.assertIn("tail_softening", rules)

    def test_fault_gradual_stripping_drop(self):
        angle = np.linspace(0.0, 340.0, 260).tolist()
        torque = np.concatenate(
            [
                np.full(60, 0.4),
                np.linspace(0.4, 100.0, 100),
                np.linspace(100.0, 50.0, 100),
            ]
        ).tolist()

        res = self.detector.predict_single(torque, angle)
        self.assertIsNotNone(res)
        self.assertTrue(res["is_anomaly"])
        rules = {v["rule"] for v in res["violations"]}
        self.assertIn("amplitude_single", rules)
        self.assertIn("rising_ratio", rules)
        self.assertGreater(res["features"]["max_single_drop"], 0.45)

    def test_fault_mid_s2_wide_angle_slip_not_t1_stop(self):
        angle_rd = np.linspace(0.0, 160.0, 60)
        t_rd = np.full(60, 0.4)
        angle_up1 = np.linspace(160.0, 210.0, 60)[1:]
        t_up1 = np.linspace(0.4, 65.0, 60)[1:]
        # 大角度 (15°) 显著滑牙跌落：决不能被误识别为合法 T1 停枪台阶
        angle_slip = np.linspace(210.0, 225.0, 30)[1:]
        t_slip = np.linspace(65.0, 40.0, 30)[1:]
        angle_up2 = np.linspace(225.0, 275.0, 60)[1:]
        t_up2 = np.linspace(40.0, 100.0, 60)[1:]

        angle = np.concatenate([angle_rd, angle_up1, angle_slip, angle_up2]).tolist()
        torque = np.concatenate([t_rd, t_up1, t_slip, t_up2]).tolist()

        res = self.detector.predict_single(torque, angle)
        self.assertIsNotNone(res)
        self.assertTrue(res["is_anomaly"])
        self.assertFalse(res["features"]["has_real_t1_stop"])
        rules = {v["rule"] for v in res["violations"]}
        self.assertTrue({"amplitude_single", "g_min_s2"} & rules)

    def test_fault_stick_slip(self):
        angle_rd = np.linspace(0.0, 160.0, 60)
        t_rd = np.full(60, 0.5)
        angle_clamp = np.linspace(160.0, 260.0, 180)[1:]
        base = np.linspace(0.5, 100.0, 180)[1:]
        osc = 9.0 * np.sin(np.linspace(0.0, 10.0 * np.pi, len(base)))
        torque = np.concatenate([t_rd, np.maximum(0.2, base + osc)]).tolist()
        angle = np.concatenate([angle_rd, angle_clamp]).tolist()

        res = self.detector.predict_single(torque, angle)
        self.assertIsNotNone(res)
        self.assertTrue(res["is_anomaly"])
        rules = {v["rule"] for v in res["violations"]}
        self.assertIn("fluctuation", rules)
        self.assertIn("amplitude_total", rules)

    def test_fault_false_snug_drop(self):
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

        angle = np.concatenate([angle_rd, angle_s1, angle_s2]).tolist()
        torque = np.concatenate([t_rd, t_spike, t_s2]).tolist()

        res = self.detector.predict_single(torque, angle)
        self.assertIsNotNone(res)
        self.assertTrue(res["is_anomaly"])
        rules = {v["rule"] for v in res["violations"]}
        self.assertTrue({"amplitude_single", "g_min_s1"} & rules)

    def test_fault_high_rundown_resistance(self):
        angle = np.concatenate(
            [np.linspace(0.0, 200.0, 100), np.linspace(200.0, 280.0, 150)[1:]]
        ).tolist()
        # 快旋扭矩 4.5 Nm（低于 5% T2=5 Nm 故属于快旋段，但高于 3.5% T2 阈值）
        torque = np.concatenate(
            [np.full(100, 4.5), np.linspace(4.5, 100.0, 150)[1:]]
        ).tolist()

        res = self.detector.predict_single(torque, angle)
        self.assertIsNotNone(res)
        self.assertTrue(res["is_anomaly"])
        rules = {v["rule"] for v in res["violations"]}
        self.assertIn("rundown_resistance", rules)

    def test_fault_angle_stall(self):
        angle = np.concatenate(
            [
                np.linspace(0.0, 150.0, 60),
                np.linspace(150.0, 180.0, 30)[1:],
                np.full(12, 180.0),
                np.linspace(180.0, 240.0, 80)[1:],
            ]
        ).tolist()
        torque = np.concatenate(
            [
                np.full(60, 0.5),
                np.linspace(0.5, 25.0, 30)[1:],
                np.linspace(25.0, 45.0, 12),
                np.linspace(45.0, 100.0, 80)[1:],
            ]
        ).tolist()

        res = self.detector.predict_single(torque, angle)
        self.assertIsNotNone(res)
        self.assertTrue(res["is_anomaly"])
        rules = {v["rule"] for v in res["violations"]}
        self.assertIn("angle_stall", rules)

    def test_fault_overshoot(self):
        angle = np.concatenate(
            [
                np.linspace(0.0, 160.0, 60),
                np.linspace(160.0, 245.0, 100)[1:],
                np.linspace(245.0, 248.0, 8)[1:],
                np.linspace(248.0, 255.0, 12)[1:],
            ]
        ).tolist()
        torque = np.concatenate(
            [
                np.full(60, 0.4),
                np.linspace(0.4, 88.0, 100)[1:],
                np.linspace(88.0, 85.0, 8)[1:],
                np.linspace(85.0, 102.0, 12)[1:],
            ]
        ).tolist()

        res = self.detector.predict_single(torque, angle)
        self.assertIsNotNone(res)
        self.assertTrue(res["is_anomaly"])
        rules = {v["rule"] for v in res["violations"]}
        self.assertIn("overshoot", rules)
        self.assertGreater(res["features"]["eta"], 10.0)

    def test_na_semantics_and_edge_cases(self):
        # 1. 全零角度：角度类特征必须为 None，而非 0
        t_only = np.concatenate([np.full(30, 0.4), np.linspace(0.4, 100.0, 100)]).tolist()
        a_zero = [0.0] * len(t_only)
        res_zero = self.detector.predict_single(t_only, a_zero)
        self.assertIsNotNone(res_zero)
        self.assertFalse(res_zero["is_anomaly"])
        feats_z = res_zero["features"]
        for key in (
            "dtheta1",
            "dtheta2",
            "k2",
            "g_min_s1",
            "g_min_s2",
            "a_min_s1",
            "theta_snug",
            "delta",
            "dtheta_stop",
            "energy",
            "l_plat",
            "rho",
            "r_ratio",
            "d2",
        ):
            self.assertIsNone(feats_z[key], f"全零角度时 {key} 应为 None")

        # 2. 单步曲线：delta 和 dtheta_stop 必须为 None，而非 0
        t_s, a_s = make_single_step_normal()
        res_s = self.detector.predict_single(t_s, a_s)
        self.assertIsNone(res_s["features"]["delta"])
        self.assertIsNone(res_s["features"]["dtheta_stop"])
        self.assertIsNone(res_s["features"]["d2"])

        # 3. 无快旋段曲线：rs_torque_mean 和 rs_torque_std 必须为 None
        t_pre = np.linspace(10.0, 100.0, 80).tolist()
        a_pre = np.linspace(0.0, 60.0, 80).tolist()
        res_pre = self.detector.predict_single(t_pre, a_pre)
        self.assertIsNotNone(res_pre)
        self.assertIsNone(res_pre["features"]["rs_torque_mean"])
        self.assertIsNone(res_pre["features"]["rs_torque_std"])

        # 4. 无效/常量/NaN 曲线返回 score=1.0
        bad_curves = [
            [[1.0, 2.0], [0.0, 1.0]],
            [[5.0] * 50, np.linspace(0, 10, 50).tolist()],
            [[float("nan")] * 50, np.linspace(0, 10, 50).tolist()],
        ]
        pred_bad = self.predictor.predict(bad_curves)
        for s in pred_bad["recon_errors"]:
            self.assertEqual(s, 1.0)

    def test_determinism_and_backwards_compatibility(self):
        t_n, a_n = make_single_step_normal()
        t_2, a_2 = make_two_step_normal()
        curves = [
            [t_n, a_n],
            [t_2, a_2],
            [
                np.concatenate([np.full(40, 0.4), np.linspace(0.4, 100.0, 80), np.linspace(100.0, 40.0, 80)]).tolist(),
                np.linspace(0.0, 300.0, 200).tolist(),
            ],
        ]
        out1 = self.predictor.predict(curves)
        out2 = self.predictor.predict(curves)
        self.assertEqual(out1["recon_errors"], out2["recon_errors"])
        self.assertEqual(out1["threshold"], out2["threshold"])
        self.assertLess(out1["recon_errors"][0], out1["threshold"])
        self.assertLess(out1["recon_errors"][1], out1["threshold"])
        self.assertGreaterEqual(out1["recon_errors"][2], out1["threshold"])

        # 向后兼容接口检查
        norm_curve = self.detector.preprocess_curve(t_n, a_n)
        self.assertIsNotNone(norm_curve)
        self.assertEqual(len(norm_curve), self.detector.target_length)
        self.assertAlmostEqual(float(np.min(norm_curve)), 0.0, places=5)
        self.assertAlmostEqual(float(np.max(norm_curve)), 1.0, places=5)

        legacy_feats = self.detector.extract_features(norm_curve)
        for k in PROCESS_FEATURE_KEYS:
            self.assertIn(k, legacy_feats)
        self.assertIn("rising_ratio", legacy_feats)
        self.assertIn("max_single_drop", legacy_feats)
        self.assertIn("total_drop", legacy_feats)
        self.assertIn("fluctuation_count", legacy_feats)


if __name__ == "__main__":
    unittest.main(verbosity=2)
