# CurveRules 工程交接文档 (HANDOFF)

**当前版本**：V2.0.4（2026-12-23，已完成零遗留清理）  
**适用对象**：接手进行现场工艺复核、生产集成、阈值微调及 V2.1 同组基线演进的工程师或 AI Agent。

---

## 1. 仓库结构（仅保留当前 V2.0.4 方案）

| 文件 | 角色与职责 | 依赖要求 |
|---|---|---|
| [curve_detector.py](curve_detector.py) | 核心检测器 `CurveDetector`、批量预测封装 `CurvePredictor`、`PROCESS_FEATURE_KEYS`（18 项过程特征）与 `demo()` | 仅 `numpy` + 标准库 |
| [focused_rules.py](focused_rules.py) | 两阶段检测：`GlobalMorphologyLimits` / `screen_global_morphology` 与 `FocusedLimits` / `extract_focused` / `check_focused` | 仅 `numpy` + 标准库 |
| [example_inference.py](example_inference.py) | 完整推理接口示例（单条实时、批量状态分流、工位定制、`TighteningInspectionService` 与 JSON 序列化） | 仅 `numpy` + 标准库 |
| [test_detector.py](test_detector.py) | 完整单元测试、`N/A` 语义、异常输入隔离、示例接口与实测形态回归套件（35 项） | 仅 `numpy` + `unittest` |
| [reports/ok_alarms_report_v204.html](reports/ok_alarms_report_v204.html) | 1,200 条 InfluxDB 工具 OK 原始曲线中全部 83 条报警的离线 SVG 审查报告 | 浏览器离线打开 |
| [README.md](README.md) | 项目总览、架构、API 与校准结果摘要 | — |
| [CHANGELOG.md](CHANGELOG.md) | 历史版本演进日志 | — |
| [.gitignore](.gitignore) | 忽略 Python 缓存、`.venv/`、`.DS_Store`、`*.db`、`*.gz` 等 | — |

**已验证环境**：Python `3.11+`、NumPy `1.26.4`（服务器）与 `2.4.6`（本地）。核心推理纯 NumPy + 标准库实现，无 `scipy` / `sklearn` 依赖。

---

## 2. 算法流水线与接口

```text
输入: [torque_data, angle_data]
  │
  ▼  1. CurveDetector.preprocess_signals()
  ├─ 清洗非有限值 (坏点 >10% -> None / INVALID_DATA) + 严格等长校验
  ├─ 角度归零 (theta = angle - angle[0])，判断 angle_available (ptp >= 1e-6)
  ├─ 保留峰顶 ±0.01° 等角保持段 (未跌破 95% 当前峰值)，截断后续卸载
  ├─ 剥离峰后短角 PF6000 断电惯性卸荷 (<=2.5° 反弹<15%，或 2.5°–3.0° 单调反弹<5% 且跌落<=15%)
  └─ _detect_keypoints(): 识别 θ_snug、T_peak、T2 及 stop_windows（中值曲线突显度、[-3°,5°] 回弹、陡降缘修正）
  │
  ▼  2. CurveDetector.extract_features()
  ├─ 提取 18 项标准过程特征（不可识别统一 None，绝不填 0；d2 预留 None）
  ├─ stall_ranges 剔除 T1e -> 98% T1s 弹性再加载段（避免硬连接停枪后 Δθ≈0° 误判 REVIEW）
  └─ 调用 extract_focused()
  │
  ▼  3. focused_rules.screen_global_morphology()（阶段一）
  ├─ 先按已验证 stop_windows 切分活动段，避免合法 T1 重复计次
  └─ 评估 4 项全局不变量：gross_multi_crash / gross_free_spin / gross_under_peak / gross_post_peak_collapse
  │
  ▼  4. focused_rules.extract_focused() & check_focused()（阶段二）
  ├─ 定位 01/02/03/05 四类 T–θ 事件，给出起止角度、采样下标与量化 evidence
  ├─ 若阶段二未命中但阶段一拦截，由 global_morphology 兜底判 NG (fault_codes=[])
  └─ 输出互斥 status: OK / NG / REVIEW / INVALID_DATA
  │
  ▼  5. CurvePredictor._compute_score()
  └─ 确定性评分: INVALID_DATA=1.0, REVIEW=threshold, OK=min(0.01, threshold/2),
     NG = 1 - (1 - threshold) / (1 + max(value / threshold))
```

### 生产调用示例

```python
from curve_detector import CurveDetector, CurvePredictor
from focused_rules import FocusedLimits, GlobalMorphologyLimits

predictor = CurvePredictor(
    safety_threshold=0.5768,
    process_mode="auto",  # 若确定单步/两步工艺，可锁定为 "single_step" / "two_step"
    focused_limits=FocusedLimits(),
    global_limits=GlobalMorphologyLimits(),
)

out = predictor.predict_detailed([[torque_list, angle_list]])
r = out["results"][0]
print(r["status"], r["fault_codes"], r["diagnosis"])
for ev in r["fault_events"]:
    print(ev["code"], ev["start_angle"], ev["end_angle"], ev["evidence"])

# 仅需单条评估（无效输入返回 None）
single = CurveDetector().predict_single(torque_list, angle_list)
```

> **重要提醒**：`is_anomaly` 与 `recon_errors` 会保守拦截 `REVIEW` 与 `INVALID_DATA`，不能用来统计产品故障率；请始终用 `out["summary"]["status_counts"]` 与 `fault_counts` 区分状态与故障码。

---

## 3. 核心参数与边界（V2.0.4）

### `CurveDetector` 通用参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `process_mode` | `"auto"` | `"auto"` \| `"single_step"` \| `"two_step"`；已知单步时设为 `"single_step"` 可防小角度滑扣被误豁免 |
| `max_single_drop` | `0.05` | 阶段二 `02/05` 峰谷回撤门槛（相对原始峰值） |
| `drop_noise_floor` | `0.005` | 峰谷回撤状态机去噪门槛 |
| `min_t1_stop_angle` / `max_t1_stop_angle` | `-3.0` / `5.0` | 合法 `T1` 停枪窗口允许的净转角范围（°），兼容负向弹性回弹 |
| `max_shutoff_coast_deg` | `2.5` | 标准峰后断电惯性卸荷剥离上限（°）；`2.5°–3.0°` 仅剥离单调轻微卸荷 |
| `min_plateau_angle` / `max_plateau_angle` / `max_plateau_ratio` | `3.0` / `8.0` / `0.25` | `01` 尾段窗口角度下限、上限与跨度占比 |
| `min_stall_samples` | `5` | 尾部/中段卡滞 `REVIEW` 检查的基础样本点数 |

### `FocusedLimits` 关键参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `max_tail_ratio` | `0.30` | `01` 尾段两个半窗刚度相对前段参考刚度的上限（起点推进至 `T1e` 后首次达 `T1s` 处） |
| `min_early_load` / `loaded_fraction` | `0.15` / `0.50` | `02` 假贴合峰下界与 `03` 周期最低载荷门限 / 早期与带载分界 |
| `early_release` / `max_early_drop_deg` | `0.25` / `60.0` | `02` 局部释放比例上限与轻微回撤（`< 15%`）允许的最大跨度（°） |
| `min_cycle_drop` / `low_load_cycle_drop` | `0.015` / `0.04` | `03` 中高载荷 / 低载荷（`< 50%`）周期最小跌幅（相对峰值） |
| `min_cycles` / `min_recovery` | `3` / `0.60` | `03` 至少连续周期数与每次回撤后最低恢复比例 |
| `max_cycle_gap_deg` / `weak_cycle_gap_deg` | `25.0` / `8.0` | `03` 幅值感知聚簇间隔：强粘滑允许 `25.0°`，弱波动簇收紧至 `8.0°` |
| `severe_peak_drop` / `severe_release_ratio` | `0.25` / `0.35` | 达到此任一阈值的带载跌落锁定为 `05`，不被 `03` 覆盖 |
| `min_loaded_release` / `min_free_spin_deg` | `0.10` / `3.0` | `05` 轻微跌落（`< 10%`）最小局部释放比与失载空转平台最小连续转角 |

---

## 4. 本地验证命令

```bash
python3 -B -m unittest discover -v
python3 -B example_inference.py
python3 -B curve_detector.py
python3 -m py_compile curve_detector.py focused_rules.py example_inference.py test_detector.py
```

---

## 5. 后续行动清单 (Next Actions)

1. **与工艺/工具侧确认 `H06 P1` 末段脉冲特征**：
   - 在 [reports/ok_alarms_report_v204.html](reports/ok_alarms_report_v204.html) 的 83 条报警中，`H06 P1` 占 43 条（末段存在反复大幅脉冲/失载且 `008 - T_peak` 中位数偏大）。确认是否为正常多脉冲拧紧策略或离合/冲击异常；若属特定工艺，按程序单独处理，不放宽全局规则。
2. **可选优化：高有效旋入力矩（Prevailing Torque）螺栓的 `θ_snug` 与快旋矩形凹槽检测**：
   - 针对如 `H10 P2` 这类快旋阶段存在 `6–8 N·m` 防松阻力平台的螺栓，当前 `snug` 阈值会在防松区提前触发；可区分“防松平台”与“真实贴合拐点”，并评估是否将快旋期 `50°–55°` 突然归零/负值的脱载矩形凹槽（套筒跳边或短暂跟转）单列提示。
3. **演进至 V2.1 同组基线**：
   - 在积累足量按 `(equip_code, program_no, bolt_no)` 分组的正常曲线后，基于 18 项标准特征构建同组分布与马氏距离 `D²` 联合离群检测。

---

## 6. 避坑指南

1. **`N/A` 语义**：无角度通道、单步无 `T1`、跨度 `< 0.1°` 或 `|slope| > 500` 时对应特征为 `None`，绝不可替换为 `0`。
2. **`T2 >= 85% T_peak` 约束**：几何识别的过冲率 `η` 理论上限约为 `17.65%`；更大幅值的双峰跌落会由 `05` 捕获。
3. **无排序原则**：`focused_rules._tail_ratio` 严格按原始采样顺序做区间 OLS 拟合，绝不可按角度排序（否则会破坏回弹/抖动轨迹）。
4. **数据库接入规范**：仅对时序库原始微秒 `(扭矩, 角度)` 信号做只读读取与评估，且不得将数据库或 SSH 凭据写入仓库。
