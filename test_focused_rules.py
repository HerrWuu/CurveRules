"""专项规则回归测试。全部使用合成 T–θ 轨迹，不依赖现场数据库。"""

import unittest

import numpy as np

from focused_rules import FocusedLimits
from RulesPredict import (
    RulesPredictor, _make_false_snug_drop, _make_overshoot, _make_single_step_normal,
    _make_stick_slip, _make_stripping_drop, _make_two_step_normal, _make_yielding_plateau,
)
from rulesCY import RuleBasedDetector


def ramp(knots, step=0.25):
    """从 (角度, 扭矩) 物理拐点构造轨迹。"""
    x, y = np.array(knots).T
    angle = np.linspace(x[0], x[-1], round((x[-1] - x[0]) / step) + 1)
    return [np.interp(angle, x, y).tolist(), angle.tolist()]


class TestFocusedRules(unittest.TestCase):
    def setUp(self):
        self.detector = RuleBasedDetector(detection_mode='focused')

    def test_target_codes_and_sampling(self):
        for code, make in [('01', _make_yielding_plateau), ('02', _make_false_snug_drop),
                           ('03', _make_stick_slip), ('05', _make_stripping_drop)]:
            t, a = make()
            ix = np.arange(len(t))
            for factor in (0.25, 0.5, 1, 2, 4):
                with self.subTest(code=code, factor=factor):
                    new_ix = np.linspace(0, ix[-1], round(ix[-1] * factor) + 1)
                    result = self.detector.predict_single(
                        np.interp(new_ix, ix, t), np.interp(new_ix, ix, a) + 1000.0
                    )
                    self.assertEqual(result['status'], 'NG')
                    self.assertEqual(result['fault_codes'], [code])
                    event, = result['fault_events']
                    self.assertGreater(event['end_angle'], event['start_angle'])
                    self.assertLess(event['end_idx'], len(new_ix))
                    self.assertGreaterEqual(event['value'], event['threshold'])
                    self.assertTrue(event['evidence'])

    def test_legal_step_and_out_of_scope_are_not_target_faults(self):
        for make in (_make_single_step_normal, _make_two_step_normal, _make_overshoot):
            r = self.detector.predict_single(*make())
            self.assertEqual(r['status'], 'OK')
            self.assertEqual(r['fault_events'], [])
        self.assertTrue(RuleBasedDetector().predict_single(*_make_overshoot())['is_anomaly'])

    def test_soft_joint_vs_sustained_softening(self):
        soft = ramp([(0, 0.4), (80, 0.4), (440, 100)])
        shoulder = ramp([(0, 0.4), (80, 0.4), (160, 100), (162, 100)])
        for curve in (soft, shoulder):
            self.assertEqual(self.detector.predict_single(*curve)['status'], 'OK')
        for final in (90, 95):  # 平顶和仍在上升、但刚度衰减的非平顶
            curve = ramp([(0, 0.4), (80, 0.4), (160, 90), (180, final)])
            r = self.detector.predict_single(*curve)
            self.assertEqual(r['fault_codes'], ['01'])
            self.assertLess(r['features']['tail_evidence']['tail_ratio'], 0.35)

    def test_noise_and_one_sample_glitch(self):
        t, a = _make_single_step_normal()
        t += np.random.default_rng(7).normal(0, 0.15, len(t))
        t[-35] -= 25
        self.assertEqual(self.detector.predict_single(t, a)['status'], 'OK')

    def test_abrupt_and_mid_ramp_slip(self):
        for curve in [
            ramp([(0, 0.4), (80, 0.4), (160, 100), (161, 60), (175, 60)]),
            ramp([(0, 0.4), (80, 0.4), (140, 65), (155, 40), (200, 100)]),
        ]:
            r = self.detector.predict_single(*curve)
            self.assertFalse(r['keypoints']['has_real_t1_stop'])
            self.assertEqual(r['fault_codes'], ['05'])

    def test_real_stop_does_not_hide_second_drop(self):
        t, a = _make_two_step_normal()
        r = self.detector.predict_single(t + [95, 80, 60], a + [276, 277, 278])
        self.assertEqual(r['keypoints']['t1_source'], 'observed')
        self.assertEqual(r['fault_codes'], ['05'])
        self.assertGreater(r['fault_events'][0]['start_idx'], r['keypoints']['t1_end_idx'])

    def test_separate_cycles_from_unrecovered_drop(self):
        t, a = _make_stick_slip()
        r = self.detector.predict_single(t + [95, 85, 75, 65], a + [261, 262, 263, 264])
        self.assertCountEqual(r['fault_codes'], ['03', '05'])
        self.assertEqual(len(r['fault_events']), 2)

    def test_weak_cycles_need_repeated_recovery(self):
        prefix = [(0, 0.4), (50, 0.4), (100, 80)]
        repeated = [(102, 78), (104, 83), (106, 81), (108, 86), (110, 84), (112, 90)]
        one = ramp(prefix + repeated[:2] + [(130, 100)])
        many = ramp(prefix + repeated + [(130, 100)])
        self.assertEqual(self.detector.predict_single(*one)['status'], 'OK')
        self.assertEqual(self.detector.predict_single(*many)['fault_codes'], ['03'])
        strict = RuleBasedDetector(detection_mode='focused', focused_limits=FocusedLimits(min_cycles=4))
        self.assertEqual(strict.predict_single(*many)['status'], 'OK')

    def test_peak_hold_and_unloading(self):
        t, a = _make_single_step_normal()
        r = self.detector.predict_single(t + [90, 85, 60, 10], a + [310, 310, 308, 305])
        self.assertEqual(r['status'], 'OK')
        self.assertEqual(r['keypoints']['trimmed_sample_count'], 4)
        r = self.detector.predict_single(t + [105, 110, 115, 120, 125, 90], a + [310] * 6)
        self.assertEqual(r['keypoints']['T_peak'], 125)
        self.assertEqual(r['keypoints']['trimmed_sample_count'], 1)
        self.assertEqual(r['status'], 'REVIEW')
        self.assertEqual(r['fault_codes'], [])

    def test_near_static_tail_is_review_not_product_failure(self):
        t, a = _make_single_step_normal()
        r = self.detector.predict_single(
            t + [105, 110, 115, 120, 125], a + [a[-1] + i * 0.001 for i in range(1, 6)]
        )
        self.assertEqual(r['keypoints']['T_peak'], 125)
        self.assertEqual(r['status'], 'REVIEW')
        self.assertFalse(r['fault_codes'])

    def test_batch_isolation_degraded_and_empty(self):
        p = RulesPredictor(detection_mode='focused')
        t, a = _make_single_step_normal()
        curves = [[], [t, a], [None, a], ['bad', a], [t, [0] * len(t)], [t, a[:-1]],
                  _make_false_snug_drop(), [[t], a], [t, a], [float('inf'), a]]
        out = p.predict_detailed(curves)
        self.assertEqual(len(out['results']), len(curves))
        self.assertEqual(out['summary']['status_counts'], {'OK': 2, 'NG': 1, 'INVALID_DATA': 6, 'REVIEW': 1})
        self.assertEqual(out['summary']['fault_counts'], {'02': 1})
        self.assertEqual(out['recon_errors'], p.predict(curves[::-1])['recon_errors'][::-1])
        for r, score in zip(out['results'], out['recon_errors']):
            self.assertEqual(r['is_anomaly'], score >= out['threshold'])
            if r['status'] == 'INVALID_DATA':
                self.assertEqual(score, 1.0)
        self.assertEqual(p.predict([])['recon_errors'], [])
        self.assertEqual(RulesPredictor().predict([[], [t, a]])['recon_errors'], [1.0, 0.01])

    def test_mode_and_missing_t1(self):
        with self.assertRaises(ValueError):
            RuleBasedDetector(detection_mode='typo')
        p = RuleBasedDetector(detection_mode='focused', process_mode='two_step')
        r = p.predict_single(*_make_single_step_normal())
        self.assertEqual(r['status'], 'REVIEW')
        self.assertIsNone(r['features']['delta'])
        self.assertEqual(r['keypoints']['t1_source'], 'virtual')

    def test_observed_normal_two_step_with_s1_sawtooth_and_springback(self):
        # 复现 8191191117945 形态：S1 含 ~1.7% 峰值锯齿波动，T1 释放 66% 仅漂移 1.5°，峰后回弹
        a_rd = np.linspace(0.0, 28.0, 56)
        t_rd = np.full(56, 0.3)

        a_s1 = np.linspace(28.0, 68.0, 160)[1:]
        t_s1 = np.linspace(0.3, 41.0, 160)[1:] + 1.0 * np.sin(np.linspace(0.0, 30.0 * np.pi, 159))

        a_stop = np.linspace(68.0, 69.5, 10)[1:]
        t_stop = np.linspace(41.0, 14.0, 10)[1:]

        a_rec = np.linspace(69.5, 71.5, 12)[1:]
        t_rec = np.linspace(14.0, 41.0, 12)[1:]

        a_s2 = np.linspace(71.5, 121.0, 160)[1:]
        t_s2 = np.linspace(41.0, 120.0, 160)[1:]

        # 峰后卸载回弹（不应进入夹紧判定）
        a_ret = np.linspace(121.0, 118.0, 20)[1:]
        t_ret = np.linspace(120.0, 0.5, 20)[1:]

        angle = np.concatenate([a_rd, a_s1, a_stop, a_rec, a_s2, a_ret])
        torque = np.concatenate([t_rd, t_s1, t_stop, t_rec, t_s2, t_ret])
        r = self.detector.predict_single(torque, angle)
        self.assertEqual(r['status'], 'OK', f"正常两步带锯齿误报: {r['diagnosis']}")
        self.assertEqual(r['keypoints']['t1_source'], 'observed')
        self.assertFalse(r['global_screen']['is_gross_anomaly'])

    def test_observed_s2drop_repeated_heavy_crashes(self):
        # 复现 s2drop 形态：连续多次 80% 短角大幅失载与重建，绝不能误豁免 T1 或降级为 03
        knots = [(0.0, 0.5), (10.0, 0.5), (14.0, 130.0)]
        x = 14.0
        for pk in (135.0, 143.0, 150.0, 158.0, 166.0, 172.0):
            knots.extend([(x + 0.6, 24.0), (x + 3.0, pk)])
            x += 3.0
        knots.extend([(x + 0.6, 20.0), (x + 2.0, 35.0)])
        t, a = ramp(knots, step=0.2)
        r = self.detector.predict_single(t, a)
        self.assertTrue(r['global_screen']['is_gross_anomaly'])
        self.assertIn('gross_multi_crash', r['global_screen']['flags'])
        self.assertEqual(r['keypoints']['t1_source'], 'virtual')
        self.assertEqual(r['status'], 'NG')
        self.assertIn('05', r['fault_codes'])
        self.assertNotEqual(r['fault_codes'], ['03'])
        slip = next(e for e in r['fault_events'] if e['code'] == '05')
        self.assertGreaterEqual(slip['evidence'].get('repeat_count', 1), 5)

    def test_observed_s1drop_early_and_repeated_crashes(self):
        # 复现 s1drop 形态：第一步及后续多次大幅跌落与重建
        knots = [
            (0.0, 0.5), (10.0, 0.5), (20.0, 95.0), (24.0, 50.0), (28.0, 98.0),
            (30.0, 12.0), (35.0, 132.0), (36.0, 30.0), (40.0, 145.0),
            (41.0, 28.0), (45.0, 155.0), (46.0, 25.0), (50.0, 162.0),
        ]
        t, a = ramp(knots, step=0.25)
        r = self.detector.predict_single(t, a)
        self.assertTrue(r['global_screen']['is_gross_anomaly'])
        self.assertIn('gross_multi_crash', r['global_screen']['flags'])
        self.assertEqual(r['keypoints']['t1_source'], 'virtual')
        self.assertIn('05', r['fault_codes'])

    def test_observed_plateau_collapse_freespin_reengage(self):
        # 复现 plateau 形态：建载 42 Nm -> 失载至 0.5 Nm -> 空转 45° -> 尾段重建至 43.5 Nm
        knots = [
            (0.0, 0.5), (20.0, 18.0), (80.0, 24.0), (110.0, 42.0),
            (114.0, 0.5), (159.0, 0.5), (168.0, 43.5),
        ]
        t, a = ramp(knots, step=0.5)
        r = self.detector.predict_single(t, a)
        self.assertTrue(r['global_screen']['is_gross_anomaly'])
        self.assertIn('gross_free_spin', r['global_screen']['flags'])
        self.assertEqual(r['status'], 'NG')
        self.assertEqual(r['fault_codes'], ['05'])
        slip = r['fault_events'][0]
        self.assertGreaterEqual(slip['evidence']['free_spin_deg'], 30.0)

    def test_observed_g1_t1_then_collapse_freespin_reengage(self):
        # 复现 g1 形态：保留唯一合法 T1（43->8，1.5°），但仍拦截后续 99->0 + 40° 空转 + 104 Nm
        knots = [
            (0.0, 0.5), (40.0, 0.5), (75.0, 43.0), (76.5, 8.0),
            (112.0, 99.0), (114.0, 0.5), (154.0, 0.5), (165.0, 104.0),
        ]
        t, a = ramp(knots, step=0.5)
        r = self.detector.predict_single(t, a)
        self.assertTrue(r['global_screen']['is_gross_anomaly'])
        self.assertIn('gross_free_spin', r['global_screen']['flags'])
        self.assertEqual(r['keypoints']['t1_source'], 'observed')
        self.assertIn('05', r['fault_codes'])
        slip = next(e for e in r['fault_events'] if e['code'] == '05')
        self.assertGreaterEqual(slip['evidence']['free_spin_deg'], 30.0)

    def test_observed_s2_short_softening_with_jitter_and_springback(self):
        # 复现 s2 形态：约 13° 短 S2 尾段显著软化，含 -0.02° 微抖动与峰后回弹
        a_rd = np.linspace(0.0, 20.0, 25)
        t_rd = np.full(25, 0.5)
        a_s1 = np.linspace(20.0, 50.0, 35)[1:]
        t_s1 = np.linspace(0.5, 30.0, 35)[1:]
        a_stop = np.linspace(50.0, 51.0, 8)[1:]
        t_stop = np.linspace(30.0, 15.0, 8)[1:]
        a_s2 = np.linspace(51.0, 64.0, 80)[1:]
        t_s2 = np.interp(a_s2, [51.0, 54.0, 58.0, 64.0], [15.0, 85.0, 114.0, 120.0])
        # 在 S2 中段注入编码器微小反向抖动（-0.02°），不应导致 _tail_ratio 返回 None
        a_s2[25] -= 0.02
        a_s2[50] -= 0.02
        # 峰后回弹卸荷
        a_ret = np.linspace(64.0, 58.0, 25)[1:]
        t_ret = np.linspace(120.0, 0.5, 25)[1:]

        angle = np.concatenate([a_rd, a_s1, a_stop, a_s2, a_ret])
        torque = np.concatenate([t_rd, t_s1, t_stop, t_s2, t_ret])
        r = self.detector.predict_single(torque, angle)
        self.assertFalse(r['global_screen']['is_gross_anomaly'])
        self.assertEqual(r['status'], 'NG')
        self.assertEqual(r['fault_codes'], ['01'])
        self.assertLess(r['features']['tail_evidence']['tail_ratio'], 0.35)

    def test_mid_load_non_early_collapse_caught(self):
        # 填补非早期中载荷（40% 峰值）失载被 else: continue 静默丢弃的盲区
        knots = [
            (0.0, 0.4), (50.0, 0.4), (140.0, 40.0),
            (145.0, 2.0), (160.0, 2.0), (200.0, 100.0),
        ]
        t, a = ramp(knots, step=0.5)
        r = self.detector.predict_single(t, a)
        self.assertEqual(r['status'], 'NG')
        self.assertIn('05', r['fault_codes'])
        slip = next(e for e in r['fault_events'] if e['code'] == '05')
        self.assertGreaterEqual(slip['evidence']['free_spin_deg'], 10.0)

    def test_global_screen_fallback_safety_net(self):
        # 当阶段二事件门槛被刻意调高而漏检时，阶段一总体形态初筛仍应兜底拦截并给出合法评分
        knots = [
            (0.0, 0.4), (20.0, 0.4), (50.0, 42.0), (52.0, 18.0),
            (60.0, 44.0), (62.0, 19.0), (80.0, 100.0),
        ]
        t, a = ramp(knots, step=0.25)
        p = RulesPredictor(detection_mode='focused', max_single_drop=0.50)
        out = p.predict_detailed([[t, a]])
        r = out['results'][0]
        self.assertTrue(r['global_screen']['is_gross_anomaly'])
        self.assertEqual(r['status'], 'NG')
        self.assertEqual(r['fault_codes'], [])
        self.assertEqual(r['violations'][0]['rule'], 'global_morphology')
        self.assertGreaterEqual(out['recon_errors'][0], out['threshold'])

    def test_v203_pf6000_shutoff_coastdown_trimmed(self):
        # 复现 PF6000（C08R/H02）峰后 0.5° 内未恢复的断电惯性卸荷（跌落 50%）
        t, a = _make_two_step_normal()
        t_ext = t + [92.0, 76.0, 62.0, 50.0]
        a_ext = a + [a[-1] + 0.15, a[-1] + 0.30, a[-1] + 0.42, a[-1] + 0.50]
        r = self.detector.predict_single(t_ext, a_ext)
        self.assertEqual(r['status'], 'OK', f"峰后惯性卸荷误报: {r['diagnosis']}")
        self.assertFalse(r['global_screen']['is_gross_anomaly'])
        self.assertGreater(r['keypoints']['shutoff_coast_deg'], 0.4)

    def test_v203_t1_stop_with_negative_springback(self):
        # 复现 Y03/Q02 两步停枪期间轻微反向回弹（-0.8°）与深释放（92%）
        knots = [
            (0.0, 0.4), (30.0, 0.4), (50.0, 36.0),
            (49.2, 3.0), (65.0, 60.0),
        ]
        x = np.array([k[0] for k in knots])
        y = np.array([k[1] for k in knots])
        counts = [40, 40, 12, 40]
        a = np.concatenate([np.linspace(x[i], x[i + 1], counts[i], endpoint=(i == 3)) for i in range(4)])
        t = np.concatenate([np.linspace(y[i], y[i + 1], counts[i], endpoint=(i == 3)) for i in range(4)])
        r = self.detector.predict_single(t.tolist(), a.tolist())
        self.assertEqual(r['keypoints']['t1_source'], 'observed')
        self.assertEqual(r['status'], 'OK', f"停枪微回弹误报: {r['diagnosis']}")
        self.assertLess(r['features']['dtheta_stop'], 0.0)
        self.assertFalse(r['global_screen']['is_gross_anomaly'])

    def test_v203_deep_t1_stop_no_fake_freespin(self):
        # 复现 H02 seq=38481：99.5% 深释放合法停枪后平稳重建，初筛不应误报空转
        knots = [
            (0.0, 0.4), (30.0, 0.4), (46.0, 56.0), (46.9, 0.2),
            (53.0, 16.0), (66.0, 121.0),
        ]
        t, a = ramp(knots, step=0.2)
        r = self.detector.predict_single(t, a)
        self.assertEqual(r['keypoints']['t1_source'], 'observed')
        self.assertFalse(r['global_screen']['is_gross_anomaly'], f"深释放T1误触发初筛: {r['global_screen']}")
        self.assertEqual(r['status'], 'OK')

    def test_v203_c08r_low_load_gearbox_ripple_ignored(self):
        # 复现 C08R S1 低载荷段 ~2.5% 峰值周期性齿轮波动，不应误报 03 粘滑
        a_rd = np.linspace(0.0, 200.0, 80)
        t_rd = np.full(80, 0.2)
        a_s1 = np.linspace(200.0, 260.0, 180)[1:]
        t_s1 = np.linspace(0.2, 18.0, 180)[1:] + 0.5 * np.sin(np.linspace(0.0, 20.0 * np.pi, 179))
        a_stop = np.linspace(260.0, 261.2, 10)[1:]
        t_stop = np.linspace(18.0, 6.0, 10)[1:]
        a_s2 = np.linspace(261.2, 285.0, 80)[1:]
        t_s2 = np.linspace(6.0, 40.0, 80)[1:]
        r = self.detector.predict_single(
            np.concatenate([t_rd, t_s1, t_stop, t_s2]),
            np.concatenate([a_rd, a_s1, a_stop, a_s2]),
        )
        self.assertEqual(r['status'], 'OK', f"C08R 低载锯齿误报: {r['diagnosis']}")

    def test_v203_1khz_slow_windup_not_review(self):
        # 1 kHz 采样下 25 点静止但仅增扭 6%，不应误标 REVIEW
        a_rd = np.linspace(0.0, 100.0, 600)
        t_rd = np.full(600, 0.3)
        a_up1 = np.linspace(100.0, 130.0, 400)[1:]
        t_up1 = np.linspace(0.3, 50.0, 400)[1:]
        a_flat = np.full(25, 130.0)
        t_flat = np.linspace(50.0, 56.0, 25)
        a_up2 = np.linspace(130.0, 170.0, 500)[1:]
        t_up2 = np.linspace(56.0, 100.0, 500)[1:]
        r = self.detector.predict_single(
            np.concatenate([t_rd, t_up1, t_flat, t_up2]),
            np.concatenate([a_rd, a_up1, a_flat, a_up2]),
        )
        self.assertEqual(r['status'], 'OK', f"1kHz 慢速建扭误判 REVIEW: {r['diagnosis']}")

    def test_v203_three_step_staged_stops_ok(self):
        # 复现 H03 合法三步递进停枪（30 -> 停 -> 60 -> 停 -> 120 Nm）
        segs = [
            ((0.0, 0.4), (30.0, 0.4), 40),
            ((30.0, 0.4), (55.0, 32.0), 40),
            ((55.0, 32.0), (54.4, 2.0), 10),
            ((54.4, 2.0), (70.0, 60.0), 45),
            ((70.0, 60.0), (69.5, 25.0), 10),
            ((69.5, 25.0), (88.0, 120.0), 60),
        ]
        a = np.concatenate([np.linspace(p0[0], p1[0], n, endpoint=(i == len(segs) - 1)) for i, (p0, p1, n) in enumerate(segs)])
        t = np.concatenate([np.linspace(p0[1], p1[1], n, endpoint=(i == len(segs) - 1)) for i, (p0, p1, n) in enumerate(segs)])
        r = self.detector.predict_single(t.tolist(), a.tolist())
        self.assertEqual(r['keypoints']['t1_source'], 'observed')
        self.assertEqual(len(r['keypoints']['stop_windows']), 2)
        self.assertFalse(r['global_screen']['is_gross_anomaly'], f"三步递进停枪误触初筛: {r['global_screen']}")
        self.assertEqual(r['status'], 'OK', f"三步递进停枪误报: {r['diagnosis']}")

    def test_v203_t1_with_adjacent_spike_not_prom_zero(self):
        # 复现 H02/Y04/C08R：T1 峰旁存在单点尖刺时不得因 raw left_bound 截断导致 prom=0 漏识别
        t, a = _make_two_step_normal()
        pk_t1 = int(np.argmax(np.array(t) >= 44.0))
        t[pk_t1 - 1] = 46.2  # 紧邻单点尖刺高于 t1s
        t[pk_t1] = 44.8
        t[pk_t1 + 1] = 44.5
        r = self.detector.predict_single(t, a)
        self.assertEqual(r['keypoints']['t1_source'], 'observed')
        self.assertEqual(r['status'], 'OK', f"带单点尖刺的T1误报: {r['diagnosis']}")

    def test_v203_post_peak_brake_ringing_and_low_rundown_bump(self):
        # 复现 Y03 峰后 0.8° 内含 ~8% 刹车振铃的断电卸荷 + 低扭矩快旋扰动(10% 峰值)
        a_rd = np.linspace(0.0, 200.0, 80)
        t_rd = np.interp(a_rd, [0.0, 50.0, 65.0, 120.0, 200.0], [0.3, 0.3, 6.0, 0.4, 0.4])
        a_cl = np.linspace(200.0, 250.0, 80)[1:]
        t_cl = np.linspace(0.4, 60.0, 80)[1:]
        a_post = np.linspace(250.0, 250.8, 12)[1:]
        t_post = np.array([45.0, 34.0, 30.0, 34.8, 32.0, 29.0, 26.0, 24.0, 22.0, 20.0, 18.0])
        r = self.detector.predict_single(
            np.concatenate([t_rd, t_cl, t_post]),
            np.concatenate([a_rd, a_cl, a_post]),
        )
        self.assertEqual(r['status'], 'OK', f"峰后刹车振铃/低载快旋波动误报: {r['diagnosis']}")

    def test_v204_elastic_reload_not_review_or_tail_softening(self):
        # 复现 Y03 P1 / H10 P2：深释放 T1 后经极陡弹性回载(Δθ≈0°)，再正常线性升扭至 60 Nm
        a_rd = np.linspace(0.0, 20.0, 30)
        t_rd = np.full(30, 0.3)
        a_s1 = np.linspace(20.0, 35.0, 40)[1:]
        t_s1 = np.linspace(0.3, 35.0, 40)[1:]
        a_stop = np.linspace(35.0, 34.8, 12)[1:]
        t_stop = np.linspace(35.0, 2.0, 12)[1:]
        # 弹性回载段：连续 35 点几乎无角度变化但扭矩由 2 -> 35 Nm
        a_reload = np.full(35, 34.8)
        t_reload = np.linspace(2.0, 35.0, 35)
        # 回载后正常 S2 终拧（前段斜率 ~2.2 Nm/°，尾段微凹但仍约 0.85 Nm/° > 0.30*k_ref）
        a_s2 = np.linspace(34.8, 49.8, 100)[1:]
        t_s2 = np.interp(a_s2, [34.8, 40.0, 45.0, 49.8], [35.0, 47.0, 55.8, 60.0])
        r = self.detector.predict_single(
            np.concatenate([t_rd, t_s1, t_stop, t_reload, t_s2]),
            np.concatenate([a_rd, a_s1, a_stop, a_reload, a_s2]),
        )
        self.assertEqual(r['keypoints']['t1_source'], 'observed')
        self.assertEqual(r['status'], 'OK', f"合法弹性回载误判为 REVIEW 或 01: {r['diagnosis']}")

    def test_v204_t1_onset_cliff_and_valley_tol_bounded(self):
        # 1. 复现 H05 P1 #26：S1 顶部短暂平台后 1.6° 陡降停枪，应以陡降边缘认定合法 T1
        knots_shoulder = [
            (0.0, 0.5), (30.0, 0.5), (90.0, 75.5), (96.0, 74.0),
            (97.6, 45.5), (120.0, 120.0), (160.0, 200.0),
        ]
        r1 = self.detector.predict_single(*ramp(knots_shoulder, step=0.25))
        self.assertEqual(r1['keypoints']['t1_source'], 'observed')
        self.assertEqual(r1['status'], 'OK', f"S1 平顶肩部停枪误报: {r1['diagnosis']}")

        # 2. 复现 Q01 P1 #91：粗步长左邻峰(47.5°, 25.2Nm)与真实陡降缘(50.0°, 25.0Nm)->谷底(53.5°~53.6°, 8.8Nm)
        #    原始跨度 6.1° > 5.0°，经陡降缘修正后真实停枪仅 ~3.6°，不应误判为无 T1 滑扣
        a_q = [
            0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0,
            47.5, 50.0, 51.2, 52.4, 53.5, 53.6, 55.0, 58.0, 62.0, 66.0, 70.0, 74.0,
        ]
        t_q = [
            0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 5.0, 12.0, 20.0,
            25.2, 25.0, 19.0, 13.0, 8.8, 8.9, 16.0, 28.0, 40.0, 50.0, 58.0, 65.0,
        ]
        r2 = self.detector.predict_single(t_q, a_q)
        self.assertEqual(r2['keypoints']['t1_source'], 'observed')
        self.assertLessEqual(r2['features']['dtheta_stop'], self.detector.max_t1_stop_angle)
        self.assertEqual(r2['status'], 'OK', f"左邻峰偏移停枪误报: {r2['diagnosis']}")

    def test_v204_mild_extended_coast_vs_post_peak_collapse(self):
        # 复现 H06 P1 #71：峰后 2.68° 单调惯性续滑（跌落 10.6%，无反弹）应剥离为 OK
        t, a = _make_two_step_normal()
        t_mild = t + [97.0, 94.0, 91.5, 89.4]
        a_mild = a + [a[-1] + 0.7, a[-1] + 1.4, a[-1] + 2.1, a[-1] + 2.68]
        r_ok = self.detector.predict_single(t_mild, a_mild)
        self.assertEqual(r_ok['status'], 'OK', f"2.7°轻微单调续滑误报: {r_ok['diagnosis']}")
        self.assertGreater(r_ok['keypoints']['shutoff_coast_deg'], 2.5)

        # 反例：3.0° 且跌落 40% 的峰后严重失载绝不能被剥离
        t_bad = t + [90.0, 75.0, 60.0]
        a_bad = a + [a[-1] + 1.0, a[-1] + 2.0, a[-1] + 3.0]
        r_ng = self.detector.predict_single(t_bad, a_bad)
        self.assertEqual(r_ng['status'], 'NG')
        self.assertEqual(r_ng['fault_codes'], ['05'])

    def test_v204_sparse_undulations_and_low_load_chatter_not_03(self):
        # 1. 复现 Y04 P3：相邻回撤间隔 ~20°（远超 8°）的缓慢起伏不应聚簇成 03 粘滑
        knots_sparse = [
            (0.0, 0.3), (10.0, 0.3), (20.0, 20.0), (21.2, 10.0),
            (30.0, 26.0), (31.0, 24.4), (35.0, 28.0),
            (50.0, 32.0), (51.0, 30.4), (55.0, 35.0),
            (72.0, 40.0), (73.0, 38.4), (95.0, 54.0),
        ]
        r1 = self.detector.predict_single(*ramp(knots_sparse, step=0.25))
        self.assertEqual(r1['status'], 'OK', f"长间隔线程起伏误报 03: {r1['diagnosis']}")

        # 2. 复现 H03 P3 #8：载荷 <15% 峰值的初始咬合抖动不应触发 03 粘滑
        knots_low = [
            (0.0, 0.4), (10.0, 0.4),
            (15.0, 12.0), (16.0, 1.0), (18.0, 11.5), (19.0, 1.0),
            (21.0, 11.0), (22.0, 1.0), (45.0, 60.0), (45.8, 28.0), (75.0, 120.0),
        ]
        r2 = self.detector.predict_single(*ramp(knots_low, step=0.25))
        self.assertEqual(r2['status'], 'OK', f"低载荷(<15%)咬合抖动误报 03: {r2['diagnosis']}")

    def test_v204_slow_rundown_drift_not_02_and_t1_not_double_counted(self):
        # 1. 复现 Q01 P1 #92：早期 220° 超慢 6.1% 阻力漂移不应误报 02
        knots_drift = [
            (0.0, 0.3), (20.0, 0.3), (120.0, 10.0), (340.0, 6.0),
            (460.0, 28.0), (461.2, 14.0), (500.0, 65.0),
        ]
        r1 = self.detector.predict_single(*ramp(knots_drift, step=1.0))
        self.assertEqual(r1['status'], 'OK', f"超慢早期阻力漂移误报 02: {r1['diagnosis']}")

        # 2. 已验证的合法 T1 停枪绝不能计入 global_screen.metrics['major_crash_count']
        r2 = self.detector.predict_single(*_make_two_step_normal())
        self.assertEqual(r2['keypoints']['t1_source'], 'observed')
        self.assertEqual(r2['global_screen']['metrics']['major_crash_count'], 0)

        # 3. 复现 Q01 P1：快旋中段中等扰动(load=18%, drop=8%, rel=44%)在下一小峰前未恢复时不误报 02
        knots_bump = [
            (0.0, 0.3), (10.0, 0.3), (30.0, 11.7), (45.0, 6.5),
            (60.0, 9.5), (75.0, 6.0), (110.0, 26.0), (111.2, 14.0), (140.0, 65.0),
        ]
        r3 = self.detector.predict_single(*ramp(knots_bump, step=0.5))
        self.assertEqual(r3['status'], 'OK', f"未即时恢复的快旋中等扰动误报 02: {r3['diagnosis']}")


if __name__ == '__main__':
    unittest.main(verbosity=2)
