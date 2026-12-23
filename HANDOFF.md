# CurveRules 工程交接文档 (HANDOFF)

**当前版本**：V2.0.4（2026-12-23）  
**基准文档**：[拧紧过程特征说明书_V1.00_20261215.html](拧紧过程特征说明书_V1.00_20261215.html)  
**适用对象**：接手进行真实数据库回测、现场阈值微调、生产集成以及 V2.1 演进的工程师或 AI Agent。

---

## 本次接手先看：两阶段检测（V2.0.4：基于 113 条 OK 报警全量审查完成误报修正）

[选择依据与计划](PLAN.md) · [专项与初筛实现](focused_rules.py) · [合成与实测形态回归测试](test_focused_rules.py) · [临时库测试](test_backtest.py) · [V2.0.4 OK 审查报告](reports/ok_alarms_report_v204.html) · [V2.0.3 审查报告](reports/ok_alarms_report_v203.html)

**V2.0.4 关键修正（聚焦从枪端 OK 原始曲线中精准筛选真异常）**：
- `rulesCY.py`：`stall_ranges` 剔除 `T1e → 98% T1s` 弹性再加载段（`REVIEW: 7 → 0`）；`_detect_keypoints` 完整走完谷底后再对超界候选做陡降缘修正（`H05 #26`、`Q01 #91`）；`preprocess_signals` 新增 `2.5°–3.0°` 温和单调续滑剥离（`H06 #71`）。
- `focused_rules.py`：`_tail_ratio` 起点推进至 `T1e` 后首次达 `T1s` 处且 `max_tail_ratio=0.30`（`01: 12 → 4`）；幅值感知 `03` 聚簇（强粘滑保持 `max_cycle_gap_deg=25.0°`，弱波动簇收紧至 `weak_cycle_gap_deg=8.0°`，并要求 `load >= 0.15`，`Y04: 7 → 0`、`MILD_STICK_SLIP: 14 → 3`）；新增 `max_early_drop_deg=60.0`、`min_loaded_release=0.10` 及分级 `02` 恢复校验；`screen_global_morphology` 先切分 `stop_windows` 再计数大幅失载并将 `under_peak` 门限对齐至 `0.25`。
- **实测效果（1,200 条 InfluxDB `db_ts.history` 工具 OK 曲线，8.44 ms/curve）**：`OK` `1,117`、`NG` **`83`（6.92%，较 V2.0.3 减少 30 条）**、`REVIEW` **`0`**、`Gross% = 3.92%`、`T1` 识别率 **`97.58%`**；`H02/Q01/Y04` 全部清零，`C08R/H01/H03` 各仅 2 条，`Y03` `8` 条、`H10` `10` 条、`H05` `14` 条、`H06` `45` 条（其中 `H06 P1` 43 条、`H06 P5` 2 条）。
- **工程提示**：`H06 P1` 剩余 43 条报警多表现为末段反复大幅脉冲/失载（V2.0.3 同组实测 `008 - T_peak` 中位数约 `+17.4 N·m`），需由工艺/工具侧确认是否为该程序正常多脉冲策略或传感器/离合器打滑异常。

**V2.0.3 关键校准（基于 10 采集器 / 1,679 条 InfluxDB `db_ts.history` 原始曲线）**：
- 新增参数：`max_shutoff_coast_deg=2.5`（剥离峰后短角断电惯性卸荷，含 `<=15%` 轻微刹车振铃）、`min_t1_stop_angle=-3.0`（容忍 `T1` 停枪微回弹）、`FocusedLimits.min_early_load=0.15`（过滤低载快旋扰动）、`FocusedLimits.low_load_cycle_drop=0.04`（覆盖 `<50%` 峰值区间过滤 `S1` 齿轮锯齿）。
- `T1` 突显度改用 `t_med` 计算消除单点尖刺 `prom=0`；支持合法三步递进停枪（`stop_windows`），`screen_global_morphology` 与 `extract_focused` 均按已确认停枪窗口分段评估；放宽硬连接 1 kHz 慢建扭的 `REVIEW` 门槛。
- **实测效果（`focused` 模式，8.14 ms/curve）**：`OK_ALL`（1,200 条）总报警率 **`9.5%`**（其中 `H02` `0.0%`、`Q01` `1.7%`、`C08R/H01/H03` `2.5%`、`Y04` `5.8%`；`T1` 识别率 **`97.3%`**、`REVIEW` 仅 **`0.6%`**；113 条报警中 99 条为显著物理异常如大幅跳牙/43°–163° 空转/尾段刚度降 70%–90%，仅 **14 条 = 1.17%** 为 1.5%–5% 轻度粘滑边界）；`NG_ALL`（479 条）检出率 **`79.1%`**（`Gross% = 57.6%`）。
- 若某工位（如 `Y04`）希望减少轻度 `03` 提示，可按工位传入 `FocusedLimits(min_cycle_drop=0.03)` 或 `0.04` 微调；如需结合静态上下限拦截纯 `torque_low` / `angle_low`，需在下游与控制器公差并集判断。
- **阶段一总体形态初筛**（`GlobalMorphologyLimits` / `screen_global_morphology`）：在 `result["global_screen"]` 输出 `is_gross_anomaly / flags / reasons / metrics`（`gross_multi_crash`、`gross_free_spin`、`gross_under_peak`、`gross_post_peak_collapse`），`get_summary()` 新增 `gross_anomaly_count`。专项模式下若阶段二未命中但阶段一拦截，由 `global_morphology` 规则兜底判 `NG`（`fault_codes=[]`）。
- 可通过 `RulesPredictor(detection_mode="focused", global_limits=GlobalMorphologyLimits(), focused_limits=FocusedLimits())` 调整两阶段阈值。

**当前阶段**：已完成 InfluxDB 原始曲线无标注物理验证与两轮校准；待结合现场人工复核最终确认 `03` 轻度粘滑阈值及目标工位 `process_mode`。库默认 `legacy`，避免未回测先改变已有调用的判定集；两个分析脚本默认 `focused`。两个模式相互独立，不再把任意一条旧规则超限当作四类故障。原 18 项特征仍可查看，D² 保持 `None`。部署时需同时带上 `rulesCY.py`、`RulesPredict.py` 和 `focused_rules.py`。

```python
from RulesPredict import RulesPredictor
from focused_rules import FocusedLimits

predictor = RulesPredictor(detection_mode="focused", process_mode="auto",
                           focused_limits=FocusedLimits())
out = predictor.predict_detailed([[torque_list, angle_list]])
r = out["results"][0]
print(r["status"], r["fault_codes"], r["diagnosis"])
for event in r["fault_events"]:
    print(event["code"], event["start_angle"], event["end_angle"], event["evidence"])
```

### 当前规则与边界（V2.0.4 口径，待工艺侧最终复核 `H06 P1`）

- 共用：原始峰值作幅度标尺，专项回撤和刚度使用三点中值去毛刺信号。预处理剥离 `<= 2.5°`（反弹 `< 15%`）或 `2.5°–3.0°` 温和单调（反弹 `< 5%`、总跌落 `<= 15%`）的峰后断电惯性卸荷。`t1_source=observed` 时分别扫描贴合→T1s 与 T1e→结束，不跨停枪；`virtual` 是 25% 峰值回退点，不能当作合法释放。自动与专项两步模式均要求停枪净漂移处于 `[-3.0°, 5.0°]`（兼容负向弹性回弹）；完整走完谷底后再对超界候选做陡降缘修正，避免截断平底塌陷。如果已知是单步，请传 `process_mode="single_step"`，避免小角度滑扣被豁免。事件位置用归零后的度数及原采样下标，不是绝对编码器读数。
- 阶段一 `global_screen`：先按已验证 `stop_windows` 切分活动段，再统计 `major_crash_count`（避免合法 `T1` 停枪重复计次）、`post_load_free_spin_deg`、`under_peak`（先验载荷门限 `0.25`）及峰后塌陷；阶段二未命中时兜底判 `NG`（`rule="global_morphology"`）。
- `01 stiffness_loss`：自 `T1e` 后首次回到 `T1s` 处开始（剔除陡峭弹性再加载墙，避免虚高拉升 `k_ref`）至有效末端，取跨度 15% 并限制为 3–8° 作为尾窗。此前三等角段 OLS 斜率中位数为正参考刚度。尾窗两个半窗的斜率绝对值均不超过参考值的 `30%`（`max_tail_ratio=0.30`），窗口起末载荷至少为峰值的 80%，且不与已识别的粘滑或失载重叠。容忍 `±0.15°` 单步微抖动且绝不按角度排序；不可计算则记入 `skipped_rules`。
- `02 early_disengagement`：早期窗口前半程、局部峰位于 `[15%, 50%)` 峰值（`min_early_load=0.15`），回落超过全峰 5% 且至少释放局部峰 25%；轻微早期回撤（`< 15%`）要求跨度 `<= 60.0°`（`max_early_drop_deg=60.0`），过滤超长快旋慢漂；完全大释放（`drop >= 18%` 且 `local_release >= 80%`）允许在窗口后续内恢复，其余要求在下次显著回撤前恢复至局部峰附近。
- `03 stick_slip`：要求周期 `load >= 0.15` 峰值、有转角支撑（`>= 0.2°`），同一连续夹紧段至少 3 次跌落恢复（中/高载荷 `>= 1.5%`、低载荷 `< 50%` 需 `>= 4.0%` 峰值），每次恢复至少为该次跌幅的 60%。启用幅值感知聚簇：强粘滑簇（`>= 2` 次达 `single_drop`）允许间隔 `max_cycle_gap_deg=25.0°`，弱波动簇收紧至 `weak_cycle_gap_deg=8.0°`。严重带载跌落锁定为 `05`，不被 `03` 覆盖。
- `05 loaded_slip`：局部峰达到全峰 50% 以上（或非早期中载荷 `25%–50%` 且释放 `>= 50%`、跌幅 `>= 15%`），单次峰谷回撤超过全峰 5%；轻微跌落（`< 10%` 峰值）额外要求 `local_release >= 10%`（`min_loaded_release=0.10`）。同时建模建载后低载长距离空转平台（`free_spin_deg >= 3.0°`）。
- `REVIEW` 复核：`stall_ranges` 已剔除 `T1e → 98% T1s` 弹性再加载段，消除硬连接正常停枪回载误判 `REVIEW`（V2.0.4 在 1,200 条 OK 实测中 `REVIEW = 0`）。

`status` 为 `OK`（适用的专项规则未命中）、`NG`（存在疑似事件）、`REVIEW`（缺少有效夹紧转角、声明两步却无真实停枪、增扭时角度几乎停住，且无明确事件）或 `INVALID_DATA`（批量入口格式错误、通道无效、专项模式长度不等）。无角度数据可传同长全零数组获得 `REVIEW`。若存在明确事件且另有复核提示，状态为 `NG`，提示在 `diagnosis` 中。注意：`predict_single` 对无效输入依然返回 `None`，批量入口才返回无效状态。

**不能用 `is_anomaly` 或 `anomaly_count` 统计产品故障**：旧二值契约将复核（分数等于阈值）和无效（1.0）都保守拦截；NG 使用最强事件相对门槛的倍数评分，不累加同源证据，也不是故障概率。用 `summary["status_counts"]` 看状态，用 `fault_counts` 按曲线统计故障码。`safety_threshold` 仍是评分分界，不是物理灵敏度开关。

### 验证与后续命令

**绘图只使用已有曲线**。`.venv/bin/python -B plot_examples.py` 读取《拧紧过程特征说明书 V1.00》内嵌的 SVG，原样渲染 6 幅实测曲线，输出到 [examples/observed/](examples/observed/)。[正常停枪与终拧跌落](examples/observed/stop_vs_drop.png) · [反复波动与低斜率平台](examples/observed/oscillation_and_plateau.png) · [第一步跌落与终拧软化](examples/observed/early_drop_and_softening.png)。来源标签和读数不等于专项算法判定，不从图形反推采样数据。旧版 `examples/faults.png` 和 `examples/stop_vs_slip.png` 是历史仿真图，本脚本不再生成。项目 `.venv` 已安装 Matplotlib 3.9.4、NumPy 2.0.2、resvg-py 0.2.0；有原始库后使用下方 `inference_curves.py --plot` 对指定真实 ID 运行检测。

```bash
# 无需数据库或绘图库
python3 -B -m unittest discover
python3 -B RulesPredict.py   # 兼容模式的 8 个仿真场景

# 现场数据就绪后，替换 DB 路径。可加 --process single_step / two_step
DB=/path/to/curves_dataset.db
python3 test_rules.py --db "$DB" --mode focused
python3 test_rules.py --db "$DB" --mode legacy
python3 inference_curves.py --db "$DB" --mode focused 21163117657
```

`--plot` 才需要 matplotlib；不加时仅输出文本。设备 OK 报警图沿用 `false_positives/` 目录名，它们**不是**人工确认误报。CSV 有效故障的同一 ID 不再计入设备组，未知、冲突和非目标标注单列，已删除记录不作标签。逐类分母为 `OK + NG`，另看缺失、无效和复核数量。现场优先核对所有已知异常和 T1 分段，再讨论阈值，不基于合成数据给出生产指标。

---

## 以下为 V2.0.0 兼容模式的原始交接记录

旧版脚本参数、默认行为、依赖和验收清单以本页上方更新为准。

## 1. 项目概览与文件导航

`CurveRules` 是面向扭矩–角度法拧紧曲线的**无监督/物理规则异常检测模块**。V2.0 完成了从“单通道时间索引归一化形态”向“扭矩–角度（`T–θ`）物理特征域”的升级，可在**不依赖历史样本基线**的前提下直接推理和诊断。

| 文件 | 角色与职责 | 依赖要求 |
|---|---|---|
| [rulesCY.py](rulesCY.py) | 核心检测器 `RuleBasedDetector` V2.0.4 与 `PROCESS_FEATURE_KEYS`（信号清洗、关键点与 `stop_windows` 识别、18 项特征、12 条兼容规则、`focused` 入口） | 仅 `numpy` + 标准库 |
| [focused_rules.py](focused_rules.py) | 两阶段检测模块（`GlobalMorphologyLimits` / `screen_global_morphology` + `FocusedLimits` / `01/02/03/05` 事件检测） | 仅 `numpy` + 标准库 |
| [RulesPredict.py](RulesPredict.py) | 统一预测封装 `RulesPredictor`（确定性连续评分、`predict()` / `predict_detailed()`、8 场景物理 `demo()`） | 仅 `numpy` + 标准库 |
| [test_v2_rules.py](test_v2_rules.py) | V2.0 `unittest` 自动化测试套件（14 项用例，覆盖正常、8 类故障、`N/A` 语义、确定性与兼容性） | 仅 `numpy` + `unittest` |
| [test_focused_rules.py](test_focused_rules.py) | 两阶段专项规则及实测形态回归测试（33 项用例，含 V2.0.2–V2.0.4 实测校准用例） | 仅 `numpy` + `unittest` |
| [test_backtest.py](test_backtest.py) | 临时 SQLite 库只读行为、标签互斥分组与逐类分母测试（2 项用例） | `unittest`, `sqlite3` |
| [test_rules.py](test_rules.py) | 历史数据库与 `data.csv` 批量回测脚本（支持 `--mode focused/legacy` 与可选 `--plot`） | `numpy`, `sqlite3`（可选 `matplotlib`） |
| [inference_curves.py](inference_curves.py) | 指定 `curve_id` 手动推理与可选 `T–θ` 关键点可视化脚本 | `numpy`, `sqlite3`（可选 `matplotlib`） |
| [plot_examples.py](plot_examples.py) | 从说明书内嵌 SVG 原样渲染实测曲线到 `examples/observed/` | `matplotlib`, `resvg-py` |
| [reports/ok_alarms_report_v204.html](reports/ok_alarms_report_v204.html) | V2.0.4 全量 83 条工具 OK 报警离线 SVG 审查报告（另保留 [v203 报告](reports/ok_alarms_report_v203.html) 供对照） | 离线浏览器打开即可 |
| [data.csv](data.csv) | 已知异常样本清单（工位 `FA-PTO-ST01-AT01`，含 `01 屈服/压溃/跟转`、`02 认帽/脱帽`、`03 粘滑/尖叫`、`05 滑扣/滑帽`、`99 尚不明确`） | — |
| [export_curves_to_csv.py](export_curves_to_csv.py) | 按 `curve_id` 导出原始扭矩数据到宽格式 CSV | `pandas`, `sqlite3` + 本地 DB |
| [infertools/sync_to_local_db.py](infertools/sync_to_local_db.py) | 从远程 MySQL + InfluxDB 拉取单工位曲线到本地 `curves_dataset.db` | `pymysql`, `influxdb`, `tqdm` |
| [infertools/extract_curve.py](infertools/extract_curve.py) | 旧版单条曲线提取与绘图小工具（仍沿用旧版 20 Nm 截断逻辑，未改动） | `matplotlib`, `sqlite3` |
| [CHANGELOG.md](CHANGELOG.md) | 完整版本演进日志（V1.0.0 → V2.0.4） | — |
| [PLAN.md](PLAN.md) | V2.0.1 四类专项规则选择依据与验收边界 | — |
| [拧紧过程特征说明书_V1.00_20261215.html](拧紧过程特征说明书_V1.00_20261215.html) | 18 项过程特征定义、公式、口径与真实曲线配图说明书 | 离线浏览器打开即可 |

**已验证运行环境**：Python `3.11.14`、NumPy `2.4.6`（核心推理模块不引入 `scipy`/`sklearn`，纯 `numpy` 实现且兼容 NumPy 1.x/2.x）。

---

## 2. V2.0 算法流水线架构

```text
输入: [torque_data, angle_data]
  │
  ▼  1. preprocess_signals()
  ├─ 非有限值清洗 (坏点 >10% → invalid_curve, score=1.0)
  ├─ 长度对齐 + 角度归零 (theta = angle - angle[0])
  ├─ 判断 angle_available (ptp(theta) >= 1e-6)
  └─ 截断最大角度之后的卸载回弹段 ([:argmax(theta)+1])
  │
  ▼  2. _detect_keypoints()
  ├─ T_peak / peak_idx (严格使用原始扭矩)
  ├─ θ_snug: max(4% T_peak, 基线+4*MAD, 0.25 Nm) 连续 3 点突破
  ├─ T1s/T1e: 寻找满足 prominence/回落幅度且 Δθ_stop <= 5°(auto) 的停枪台阶
  │           (无台阶时回退至贴合后首次达 25% T_peak)
  └─ T2: 峰值前最后一个 ≥85% T_peak 的稳定肩部局部极大 (否则取 T_peak)
  │
  ▼  3. extract_features()
  ├─ 提取 18 项过程特征 (不可识别统一置 None，绝不填 0；d2 预留 None)
  ├─ _analyze_drawdowns(): 峰谷回撤状态机 (剔除合法 T1 停枪段)
  ├─ _count_negative_slope_runs(): 统计 n_rev 与 n_rev_clamp
  ├─ _compute_plateau(): 计算 T1 后 |k|<0.1*k2 最长平台 L_plat 与占比
  └─ _analyze_s1_stall(): 检测连续 Δθ≈0 且扭矩抬升 >3% 峰值的卡滞
  │
  ▼  4. check_rules() & RulesPredictor._compute_score()
  ├─ 对 12 条规则逐一判定 (特征为 None 则记入 skipped_rules 并跳过)
  ├─ 生成 violations, passed_rules, skipped_rules, diagnosis
  └─ 输出确定性连续分数: 正常 ∈ [0.001, 0.5768), 异常 ∈ [0.5768, 1.0]
```

---

## 3. 快速接入与运行命令

### 3.1 生产推理接口（推荐）

```python
from RulesPredict import RulesPredictor

# 默认工艺模式 process_mode="auto"，同时兼容单步与两步（含合法 T1 停枪）
predictor = RulesPredictor(safety_threshold=0.5768)

# 兼容旧版返回契约: {'threshold': float, 'recon_errors': List[float]}
out = predictor.predict([[torque_list, angle_list]])

# 若需获取 18 项特征、违规明细与中文故障诊断:
detailed = predictor.predict_detailed([[torque_list, angle_list]])
first_res = detailed["results"][0]
print(first_res["is_anomaly"], first_res["diagnosis"], first_res["features"]["k2"])
```

若已知目标工位确定为**单步拧紧**或**两步拧紧**，可通过透传参数锁定模式，避免误识别或增强 `T1` 捕获：

```python
predictor = RulesPredictor(process_mode="single_step")  # 或 "two_step"
```

### 3.2 本地验证命令

```bash
# 1. 运行 V2.0 单元测试（不依赖数据库）
python3 test_v2_rules.py

# 2. 运行 8 场景物理仿真演示
python3 RulesPredict.py

# 3. 挂载真实 curves_dataset.db 后运行全量批测（可用 --db 指定实际路径）
python3 test_rules.py --db <path/to/curves_dataset.db> --mode focused

# 4. 单条曲线排查与 T-θ 关键点绘图
python3 inference_curves.py
```

---

## 4. 12 条规则与调参手册

所有参数均在 [RuleBasedDetector.__init__](rulesCY.py) 中定义，并可通过 `RulesPredictor(safety_threshold=..., **detector_kwargs)` 传入。

| # | 规则名 (`rule`) | 严重度 | 触发条件（默认值） | 关键参数与默认值 | 故障指向 (`fault_hint`) |
|---|---|---|---|---|---|
| 1 | `rising_ratio` | `high` | 角度域（无角度则索引域）上升段占比 `< 0.50` | `rising_ratio_threshold=0.50` | 滑牙/脱帽/提前卸荷 |
| 2 | `amplitude_single` | `high` | 峰谷回撤最大单次下降 `> 5%` 峰值 | `max_single_drop=0.05`, `drop_noise_floor=0.005` | 滑扣/脱帽/扭矩跌落 |
| 3 | `amplitude_total` | `high` | 峰谷回撤累计下降 `> 10%` 峰值 | `max_total_drop=0.10` | 持续打滑/多次跌落 |
| 4 | `fluctuation` | `medium` | 夹紧段连续负斜率段数 `n_rev_clamp > 3` | `max_fluctuation_count=3`, `fluctuation_sensitivity=0.003` | 粘滑/尖叫/二次贴合 |
| 5 | `k2_non_positive` | `high` | `k2 <= 0.0` | — | 终拧滑牙/空转失效 |
| 6 | `g_min_s2` | `high` | `g_min_s2 < min(-0.50 * k2, -0.05)` | `min_slope_drop_ratio=0.50` | 终拧打滑/扭矩回落 |
| 7 | `g_min_s1` | `medium` | `g_min_s1 < min(-0.50 * k2, -0.05)` | `min_slope_drop_ratio=0.50` | 第一步跌落/屈服前兆/螺纹干涉 |
| 8 | `yield_plateau` | `high` | `L_plat >= 8.0°` 或 (`L_plat >= 3.0°` 且占比 `>= 25%`) | `max_plateau_angle=8.0`, `min_plateau_angle=3.0`, `max_plateau_ratio=0.25` | 屈服/压溃/滑牙平台 |
| 9 | `tail_softening` | `high` | `dtheta2 >= 2.0°` 且 `ρ < 0.25` | `min_tail_slope_ratio=0.25` | 尾段变软/屈服/滑牙 |
| 10 | `angle_stall` | `medium` | `a_min_s1 < -0.5°` 或连续 `≥ 5` 点角度卡滞且扭矩增 `> 3%` 峰值 | `max_angle_reversal_s1=0.5`, `min_stall_samples=5` | 旋入受阻/咬死/角度通道卡住 |
| 11 | `rundown_resistance` | `medium` | 快旋采样点 `≥ 5` 且 `rs_torque_mean / T2 > 3.5%` | `max_rundown_ratio=0.035` | 快旋阻力过高/错牙/认帽异常 |
| 12 | `overshoot` | `medium` | 过冲率 `η > 10.0%` | `max_overshoot_pct=10.0` | 终拧过冲/停枪不及时 |

### 真实数据回测调参建议
- **若正常样本在 `fluctuation` 或 `amplitude_single` 误报偏多**：优先检查采样噪声水平，适当增大 `drop_noise_floor`（如 `0.005 -> 0.01`）或 `fluctuation_sensitivity`（如 `0.003 -> 0.006`）。
- **若两步拧紧在停枪段被误判为滑牙**：检查 `false_positives/` 中该曲线的 `dtheta_stop`，若现场正常切换角度漂移大于 `5.0°`，可将 `max_t1_stop_angle` 放宽至 `7.0°~8.0°`，或显式设 `process_mode="two_step"`。
- **若部分“过冲/粘滑/认帽”类实际正常波动过严**：先观察 `test_rules.py` 输出的 `diagnosis_stats` 与 `violation_stats`，优先放宽 `medium` 级阈值（如 `max_overshoot_pct`、`max_rundown_ratio`、`min_stall_samples`），保持 `high` 级规则对滑牙、屈服、断跌的高灵敏度。
- **若正常软连接螺栓在 `yield_plateau` 误报**：确认是否为 `L_plat` 在大行程贴合段轻微偏低，可调整 `max_plateau_angle`（如 `8.0 -> 10.0`）或提高 `max_plateau_ratio`（如 `0.25 -> 0.35`）。

---

## 5. 后续行动清单 (Next Actions)

1. **与工艺/工具侧确认 `H06 P1` 末段脉冲特征**：
   - 在 [reports/ok_alarms_report_v204.html](reports/ok_alarms_report_v204.html) 的 83 条报警中，`H06 P1` 占 43 条；确认其是否为正常多脉冲拧紧策略或离合/冲击异常。若为特定工艺策略，应按程序单独建模，不建议放宽全局阈值。
2. **可选优化：高防松阻力螺栓的 `θ_snug` 识别与快旋凹槽检测**：
   - 如 `H10 P2` 这类带 `6–8 N·m` 有效旋入力矩（Prevailing Torque）的螺栓，默认 `snug` 门槛会在防松区提前触发；可进一步区分“防松平台”与“真实贴合拐点”，并评估是否将快旋期 `50°–55°` 矩形脱载凹槽（套筒跳边/短暂跟转）单列提示。
3. **接入目标工位 `curves_dataset.db`（如有）复核 `data.csv` 清单**：
   - 传入 `--db <path/to/curves_dataset.db>` 执行 `python3 test_rules.py --mode focused`，复核人工确认异常样本并决定是否将默认模式切换为 `focused`。
4. **演进至 V2.1 同组基线**：
   - 完成上述确认后，按第 7 节推进同组 OK 基线分布与马氏距离 `D²` 联合离群检测。

---

## 6. 已知边界与避坑指南 (Pitfalls)

1. **`N/A (None)` 不可转为 `0`**：无角度通道、无真实 `T1` 停枪台阶（单步）、角度跨度 `< 0.1°` 或斜率异常（`|slope| > 500`）时，对应特征必定为 `None`，`check_rules` 会自动跳过并在 `skipped_rules` 中记录。任何下游统计或格式化代码都必须做 `is None` 判空（可复用 `fmt_val`）。
2. **`T2 >= 85% T_peak` 口径决定的 `η` 上限**：按说明书口径，只有 `T2 >= 0.85 * T_peak` 的肩部极大值才会被识别为 `T2`，因此几何识别出的 `η = (T_peak - T2) / T2` 理论上限约为 `(1 - 0.85) / 0.85 ≈ 17.65%`。若出现极端二次高尖峰（`T2 < 0.85 * T_peak`），该故障会由 `amplitude_single` / `g_min_s2` 捕获，而非 `overshoot`。
3. **`d2` 当前恒为 `None`**：马氏距离 `D²` 依赖同组 OK 样本分布，属于 V2.1 范围，V2.0 中不参与规则触发与打分。
4. **同步脚本元数据与凭据注意**：[infertools/sync_to_local_db.py](infertools/sync_to_local_db.py) 目前未拉取 `equip_code`、`program_no`、`bolt_no` 分组字段，且脚本中硬编码了内网数据库测试连接配置，上线前需迁移至环境变量或配置文件。

---

## 7. V2.1 演进路线图

当完成 V2.0 真实库回测后，按以下顺序推进 V2.1（引入同组 OK 基线与联合离群检测）：

1. **补齐分组表结构**：在 `sync_to_local_db.py` 的 `curves` 表中增加 `equip_code`、`program_no`、`bolt_no` 字段，并按 `(equip_code, program_no, bolt_no)` 分组。
2. **离线基线拟合模块**：基于同组 `status=1` 正常样本，统计 18 项特征的 `p5–p95` 分位（针对 `k2`、`r_ratio`、`Δθ1`、`Δθ2`、`E`、`θ_snug`、`rs_torque_std`），并对 `(Δθ1, Δθ2)` 按 `1%/99%` 缩尾后拟合中位数中心与 **Ledoit–Wolf 收缩协方差**（可用环境已安装的 `scikit-learn 1.6.1`）。
3. **上线 `D²` 与 P0/P1/P2 分层评分**：填实特征 `d2`，避免对 18 项特征简单做单边 OR 叠加导致误报上升，并用 `test_rules.py` 做 V2.0 vs V2.1 的 A/B 对比验收。
