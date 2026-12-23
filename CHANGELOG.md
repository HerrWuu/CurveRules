# 更新日志 (CHANGELOG)

本文档记录 `CurveRules` 拧紧曲线物理规则异常检测项目的功能演进、接口变更与验证状态。

---

## [V2.0.4-clean] - 2026-12-23 · 零遗留清理与模块重构

彻底移除全部旧版规则、兼容模式代码、历史脚本、旧测试、旧报告与参考素材，仓库精简为仅保留当前 V2.0.4 两阶段方案（8 个文件）：

- **全新精简核心入口**：
  - 新增 [curve_detector.py](curve_detector.py)（`CurveDetector`、`CurvePredictor`、`PROCESS_FEATURE_KEYS`、`__version__ = "2.0.4"` 与内置 `demo()`），完整承接 V2.0.4 `focused` 预处理、`T1`/`stop_windows` 识别、18 项过程特征提取及确定性评分；完全移除 `legacy` 12 规则与 V1.0 归一化兼容分支，并已与清理前的 V2.0.4 `focused` 模式完成 14 条曲线 × 3 种工艺模式的 100% 逐字段等价验证。
  - 保留 [focused_rules.py](focused_rules.py)（核心逻辑未改动）与最新离线报告 [reports/ok_alarms_report_v204.html](reports/ok_alarms_report_v204.html)。
  - 新增 [test_detector.py](test_detector.py)（34 项纯 NumPy + `unittest` 回归测试，覆盖四类故障、采样密度、输入隔离、`N/A` 语义及 V2.0.2–V2.0.4 实测形态）。
- **已删除的旧文件**：全部旧规则与工具脚本（`rulesCY.py`、`RulesPredict.py`、`test_rules.py`、`inference_curves.py`、`export_curves_to_csv.py`、`infertools/`、`data.csv`）、旧测试与中间文档（`test_v2_rules.py`、`test_backtest.py`、`test_focused_rules.py`、`plot_examples.py`、`PLAN.md`）、旧版报告 `reports/ok_alarms_report_v203.html`、`examples/` 及说明书 HTML。
- **文档更新**：同步重写 [README.md](README.md) 与 [HANDOFF.md](HANDOFF.md) 以匹配当前精简架构。
- **推理接口示例**：新增 [example_inference.py](example_inference.py)（纯 NumPy + 标准库），完整演示单条实时推理、混合批次状态分流、工位定制阈值/工艺模式及 JSON-safe 服务封装 `TighteningInspectionService` / `format_result_for_api`，并在 [test_detector.py](test_detector.py) 中补充序列化与状态分流回归测试（35/35 OK）。

---

## [V2.0.4] - 2026-12-23 · 基于 113 条工具 OK 报警审查报告的误报修正

逐条审查 `reports/ok_alarms_report_v203.html` 中的全部 113 条 `NG` 与 7 条 `REVIEW` 工具 OK 曲线，针对确认的 6 类算法误报根因进行修正（不依赖 ClickHouse 预计算表，仅基于 InfluxDB `db_ts.history` 原始时序曲线验证）：

### 一、代码变更（[rulesCY.py](rulesCY.py)、[focused_rules.py](focused_rules.py)）
1. **剔除 `T1e → T1s` 弹性再加载段对 `REVIEW` 与 `01` 的双重污染**：
   - `extract_features()` 构建 `stall_ranges` 时剔除 `T1e` 回载至 `98% T1s` 的硬连接弹性再加载段，消除全部 **7/7 条误标 `REVIEW`**（`H10 P2` 4 条、`Y03 P1` 3 条）。
   - `extract_focused()` 计算尾段刚度 `_tail_ratio` 时起点推进至 `T1e` 后首次达到 `T1s` 处，避免陡峭弹性回载墙虚高拉升 `k_ref`；`FocusedLimits.max_tail_ratio` 回调至 `0.30`（与说明书 `min_tail_slope_ratio=0.30` 对齐），将 `01` 报警由 `12` 条降至 **`4` 条**。
2. **`T1` 陡降缘修正（不截断 `valley_tol` 平底塌陷）**：
   - `_detect_keypoints()` 在完整走完谷底 `t1_end` 后，仅当 `theta[t1_end] - theta[p] > max_t1_stop_angle` 时将起点修正至 `t_med` 陡降缘 `p_onset`（解决 `H05 P1 #26` 平顶肩部及 `Q01 P1 #91` 左邻峰偏移误判），同时保留 `15°` 以上平底塌陷的自然拒认。
3. **峰后温和单调续滑剥离**：`preprocess_signals()` 在原有 `<=2.5°`（反弹 `<15%`）基础上，补充 `2.5°–3.0°` 内单调轻微卸荷（反弹 `<5%`、总跌落 `<=15%`）剥离，消除 `H06 P1 #71`（`2.68°`, `10.6%`）误报。
4. **幅值感知 `03` 粘滑聚簇与低载过滤**：
   - `03` 周期要求 `load >= min_early_load (0.15)`，过滤 `H03 P3 #8` 初始咬合低载抖动。
   - 保留强粘滑（簇内 `>=2` 次达 `single_drop`）的 `max_cycle_gap_deg=25.0°`，新增 `weak_cycle_gap_deg=8.0°` 约束弱波动簇，消除全部 **7/7 条 `Y04 P3`** 及 `Y03 P5 #106`、`H05 #23`、`H06 P5 #72`、`H10 #89/#90` 长间隔起伏误报。
5. **`02`/`05` 慢漂与小释放过滤 + 阶段一去重计数**：
   - 新增 `max_early_drop_deg=60.0`（过滤超长快旋慢漂如 `Q01 P1 #92`）与 `min_loaded_release=0.10`（过滤 `H10 P2 #86` 轻微回撤）；`02` 恢复校验仅在严重完全释放（`drop>=18%` 且 `local_release>=80%`）时放宽至窗口后续最大值，避免快旋中段未恢复小扰动误报。
   - `screen_global_morphology()` 先按已验证 `stop_windows` 切分活动段再统计 `major_crash_count`，避免合法 `T1` 停枪重复计次，并将 `under_peak` 先验载荷门限对齐至 `free_spin_prior_load (0.25)`。

### 二、验证与前后对比（1,200 条 InfluxDB 工具 OK 原始曲线）
- 本地测试：`python3 -B -m unittest discover -v` **49/49 OK**（新增 5 项 V2.0.4 回归测试）；`python3 -B RulesPredict.py` **8/8 PASS**。
- **OK 异常挖掘报告对比**（`reports/ok_alarms_report_v203.html` → `reports/ok_alarms_report_v204.html`，单曲线 `8.44 ms`）：
  - `OK` 放行：`1,080` → **`1,117`**｜`NG` 报警：`113 (9.47%)` → **`83 (6.92%)`**｜`REVIEW`：`7` → **`0`**
  - `Gross%`：`4.33%` → **`3.92%`**｜`T1` 识别率：`97.33%` → **`97.58%`**
  - 分工位 `NG`：`H02: 0→0`、`Q01: 2→0`、`Y04: 7→0`、`C08R: 3→2`、`H01: 3→2`、`H03: 3→2`、`Y03: 14→8`、`H10: 16→10`、`H05: 17→14`、`H06: 48→45`（其中 `H06 P1` 占 43 条、`H06 P5` 占 2 条）。
  - 严重度分布：`SEVERE_SLIP_OR_CRASH: 69→65`、`MILD_STICK_SLIP: 14→3`、`TAIL_SOFTENING(01): 12→4`、`SEVERE_STICK_SLIP(03): 10→7`、`EARLY_CAP_DROP(02): 4→2`、`MILD_SLIP(05): 4→2`。

---

## [V2.0.3] - 2026-12-23 · 基于 InfluxDB 原始时序曲线的两轮校准

直接读取服务器 InfluxDB `db_ts.history` 原始微秒级 `(扭矩, 角度)` 曲线（10 个采集器、1,679 条曲线：1,200 条枪端 OK + 479 条枪端 NG，完全不依赖 ClickHouse 预计算表），定位并修复真实 PF6000 波形与仿真假设间的 5 项关键差异：

### 一、代码变更（[rulesCY.py](rulesCY.py)、[focused_rules.py](focused_rules.py)）
1. **剥离峰后短角断电惯性卸荷（含轻微刹车振铃）**：新增 `max_shutoff_coast_deg: float = 2.5`；在 `argmax(theta)` 截断后，若 `pk` 至末端 `<= 2.5°` 且未出现 `>= 15% T_peak` 反弹、末值 `<= 98% T_peak`，视为 PF6000 断电惯性卸荷并截断至 `pk`（`keypoints["shutoff_coast_deg"]` 记录角度），消除将其误判为 `05` 与 `gross_multi_crash`。
2. **`T1` 停枪识别中值化与回弹容忍 + 合法三步递进停枪**：
   - 新增 `min_t1_stop_angle: float = -3.0`，允许停枪间隙轻微弹性回弹（如 `Y03`/`H03` 实测 `-1.7° ~ -0.02°`）。
   - 突显度 `prominence` 与回落谷搜索改在 3 点中值曲线 `t_med` 上进行，修复峰旁单点尖刺截断 `left_bound` 导致 `prom=0` 漏识别 `T1` 的 Bug。
   - 新增 `keypoints["stop_windows"]` / `features["stop_windows"]`：区分合法三步递进停枪（恰好 2 段窄角停顿、`t_p1 < 0.55 T_peak`、`1.35 * t_p1 <= t_p2 <= 0.75 T_peak`）与反复跳牙（`>= 3` 段或同量级反复崩溃），解决 `H03` 三步工艺大面积误报。
3. **阶段一初筛感知已确认停枪窗口**：`screen_global_morphology` 在存在已确认 `stop_windows` 时拆分活跃窗口分别评估 `gross_free_spin` / `gross_under_peak`（并在合法三步停枪下放宽 `crash_limit`），消除深释放（`delta = 90%–99.8%`）正常停枪误触初筛。
4. **过滤低载 `S1` 齿轮锯齿与低扭矩快旋扰动**：`FocusedLimits.low_load_cycle_drop` 提升至 `0.04` 并覆盖 `load < loaded_fraction (0.50)`；新增 `min_early_load: float = 0.15`，避免快旋段 `5.7%–12%` 阻力波动误报 `02`。
5. **1 kHz 硬连接慢速建扭防误判 `REVIEW`**：`_analyze_s1_stall` 提升 `min_torque_rise` 至 `0.15 * T_peak`；`extract_focused` 尾部 `near_static` 要求增扭 `> 0.10 T_peak`，中段卡滞 `REVIEW` 要求持续 `>= max(15, 5% 夹紧点数)` 且增扭 `>= 30% T_peak`。

### 二、测试与实测对比（仅 InfluxDB `db_ts.history` 原始曲线）
- 本地新增 8 项 V2.0.3 回归用例（[test_focused_rules.py](test_focused_rules.py)），覆盖 PF6000 峰后卸荷、负向停枪回弹、99.5% 深释放 `T1`、`C08R` 低载锯齿、1 kHz 慢速建扭、三步递进停枪、`T1` 旁单点尖刺、峰后 ~8% 刹车振铃与低载快旋扰动。
- **服务器原始曲线 A/B 结果**（`focused` 模式，8.14 ms/curve）：
  - `OK_ALL`（1,200 条）总报警率：`67.9%`（V2.0.2）→ `17.8%`（R1）→ **`9.5%`（113/1,193，R2）**
  - `OK_ALL` 初筛 `Gross%`：`25.5%` → `5.3%` → **`4.3%`**；`T1` 识别率：`75%` → `90.8%` → **`97.3%`**；`REVIEW`：`85` → **`7`（0.6%）**
  - 分工位 `OK` 报警率：`H02` **`0.0%`**、`Q01` **`1.7%`**、`C08R/H01/H03` **`2.5%`**、`Y04` **`5.8%`**、`Y03` `12.0%`、`H10` `13.8%`、`H05` `14.2%`、`H06` `40.0%`（主要为 `H06 P1` 真实反复跳牙失载）。
  - **113 条枪端 OK 报警的原始波形严重度拆解**：`SEVERE_SLIP_OR_CRASH` 69 条（5.75%）、`TAIL_SOFTENING(01)` 12 条（1.00%）、`SEVERE_STICK_SLIP(>=5%)` 10 条（0.83%）、`EARLY_CAP_DROP(02)` 4 条（0.33%）、`MILD_SLIP(5–15%)` 4 条（0.33%）、**仅 `MILD_STICK_SLIP(1.5–5%)` 14 条（1.17%）属轻度边界波动**。
  - `NG_ALL`（479 条）：**检出率 `79.1%`（370/468 可评估，`Gross% = 57.6%`，11 条 `INVALID_DATA`）**；漏检样本主要为曲线本身平滑但静态最终值未达标的情况。

---

## [V2.0.2] - 2026-12-23 · 两阶段总体形态初筛与实测波形结构修正

对照《拧紧过程特征说明书 V1.00》提取的 6 幅真实 SVG 曲线（`examples/observed/`），新增阶段一总体形态初筛并修复 6 项实测结构缺陷：

- **新增阶段一：总体曲线形态初筛（`GlobalMorphologyLimits` / `screen_global_morphology`）**：
  - 不依赖 `T1/T2` 分段，直接基于贴合后夹紧曲线计算 4 项全局不变量：大幅失载次数（`gross_multi_crash`，`auto/two_step` 下容许 1 次疑似停枪、`single_step` 下 `>= 1` 次即拦截）、建载后低载长距离空转角（`gross_free_spin`）、低于历史峰值 85% 的未恢复转角占比（`gross_under_peak`）及峰后塌陷（`gross_post_peak_collapse`）。
  - 结果挂接在 `result["global_screen"]`（兼容与专项模式均输出），`get_summary()` 新增 `gross_anomaly_count`；专项模式阶段二未命中但阶段一拦截时，由 `global_morphology` 规则兜底判 `NG` 并保留合法确定性评分。
- **修复 6 项实测波形结构问题（[focused_rules.py](focused_rules.py)、[rulesCY.py](rulesCY.py)）**：
  1. **严重失载不再被 `03` 覆盖删除**：局部释放 `>= 35%` 或峰值跌幅 `>= 25%` 的带载跌落锁定为高严重度 `05 loaded_slip`（不进入 `03` 周期簇），同窗多次大幅失载聚合记录 `repeat_count` / `drop_indices` / `drop_angles`。
  2. **建载后失载空转平台建模与中载荷盲区填补**：`_find_free_spin_runs` 提取 `free_spin_deg` / `prior_load_ratio` / `reengaged_load_ratio` 并挂接/输出为 `05`；填补非早期中载荷（`25%–50%` 峰值）严重失载此前被 `else: continue` 静默丢弃的漏洞。
  3. **过滤正常 `S1` 旋入小锯齿**：`03` 周期新增低载荷门槛（`load < 0.35` 时需 `>= 2.5%` 峰值跌幅）、最小局部释放（`1.5%`）及相邻周期角间隔聚簇（`max_cycle_gap_deg = 25°`）。
  4. **多峰跳牙禁止误豁免 `T1` 停枪**：`_detect_keypoints` 若检测到 `>= 2` 个非重叠大幅窄角跌落候选，拒绝将任一点标记为合法 `T1` 停枪（`t1_source="virtual"`）。
  5. **`_tail_ratio` 容忍编码器微抖动**：取消要求严格单调的 `np.interp` 方案，改为严格保持原始采样顺序（绝不排序）的区间 OLS 斜率对比，容忍 `±0.15°` 内单步抖动并保留稀疏采样兜底。
  6. **峰顶等角保持容差放宽**：`preprocess_signals` 在 `abs(theta[end] - theta[first]) <= 0.01°` 且扭矩未明显卸荷（`>= 95%` 当前峰值）时继续保留保持段最高峰。
- **报告与测试**：[inference_curves.py](inference_curves.py) 新增总体形态初筛摘要打印；[test_focused_rules.py](test_focused_rules.py) 新增 8 项对应 6 幅实测形态及初筛兜底的回归用例。**仍待接入真实 `curves_dataset.db` 或 `拧紧曲线数据_20261210_184617.tsv` 标定阈值。**

---

## [V2.0.1] - 2026-12-23 · 四类专项规则（待现场验证）

- **范围**：按 [PLAN.md](PLAN.md) 聚焦 `01` 屈服/压溃/跟转、`02` 认帽/脱帽、`03` 粘滑/尖叫、`05` 滑扣/滑帽。新增 [focused_rules.py](focused_rules.py)，利用夹紧分段、峰谷恢复及同条曲线的刚度对比定位异常。粘滑周期不重复当作多个跌落评分；不推断声学或机械根因。
- **接口**：`RulesPredictor(detection_mode="focused")` 显式启用。库默认 `legacy` 保留原 12 条规则及 `predict()` 返回契约，标准特征口径不变。专项 `predict_detailed()` 逐条返回 `status / fault_codes / fault_events`，摘要新增 `status_counts / fault_counts`。`REVIEW` 和 `INVALID_DATA` 都按二值拦截，但不能算故障命中。
- **修复**：首条格式错误不再清空整批；标量、嵌套和不可转数值的通道逐条隔离。首次到最大角度后保留连续等角段内的最高扭矩，截去后续释放；专项模式对增扭时转角近乎不变的情况提示复核。两步模式在专项检测中也限制停枪漂移。
- **回测和排查**：`test_rules.py`、`inference_curves.py` 默认 `--mode focused`，支持 `--db`、`--process` 和可选 `--plot`。只读 SQLite，人工标注与设备分组互斥，逐类区分检出与同码命中。单条报告展示事件区间。默认文本模式仅需标准库和 NumPy。
- **验证**：`python3 -B -m unittest discover` 28/28；`python3 -B RulesPredict.py` 8/8。覆盖 ¼–4 倍合成采样密度、角度平移、噪声、两步停枪、软连接、终端保持与释放、批次顺序和临时库。**没有用真实产线曲线做验收，未标定生产阈值。**
- **可视化**：`plot_examples.py` 改为只从说明书内嵌 SVG 渲染已有实测曲线，保存到 `examples/observed/`；不重建采样数据、不调用仿真函数、不把原图标签当作专项算法结果。

---

## [V2.0.0] - 2026-12-23

依据《拧紧过程特征说明书 V1.00》（`拧紧过程特征说明书_V1.00_20261215.html`）完成物理域规则体系升级（不依赖历史同组基线库，纯 `numpy` + Python 标准库实现，兼容 NumPy 1.x 与 2.x）。

### 一、升级背景与解决的核心痛点

1. **修复角度轴信息丢失**：V1.0 在预处理阶段仅用角度最大值截断尾段，随后丢弃角度并按采样索引重采样至 500 点，无法识别屈服平台、软连接滑牙、咬死卡滞等角度域特征。
2. **移除硬编码 `20 Nm` 起点**：V1.0 固定以 `torque > 20.0` 截取起点，既丢弃快旋/认帽段信息，也不适配低扭矩（如 `< 20 Nm`）螺栓，且在峰值低于 20 Nm 时起点会静默保持 `0`。
3. **攻克“平顶不跌落”与“缓跌”漏检**：V1.0 的 4 条规则均依赖明显扭矩下降或峰值提前，对屈服/压溃平台（扭矩持平、角度继续增加）以及缓慢持续跌落（单步变化小于灵敏度阈值）容易漏检。
4. **避免两步停枪误报**：V1.0 未区分合法 `T1` 停枪保持回落与终拧异常打滑。
5. **消除随机打分**：V1.0 在 `RulesPredict.py` 中对正常样本和部分异常样本使用 `random` 生成分数，导致同一批曲线每次预测结果不一致且与物理严重度脱节。

---

### 二、逐文件变更明细

#### 1. `rulesCY.py` — 核心检测器 `RuleBasedDetector` 升级至 V2.0
- **新增模块级常量与纯 NumPy 辅助函数**：
  - `PROCESS_FEATURE_KEYS`：18 项标准过程特征键名元组。
  - `_median_filter_3`：3 点中值滤波（仅用于 `T1/T2` 峰值候选定位，不改变原始扭矩读数）。
  - `_trapezoid`：显式梯形积分（避免 NumPy 2.x 移除 `np.trapz` 导致的兼容问题）。
  - `_ols_slope`：最小二乘回归斜率 `dT/dθ`，严格执行 `angle_span < 0.1°` 或 `|slope| > 500 N·m/°` 返回 `None (N/A)` 的口径边界。
  - `_binned_min_slope`：等样本分箱最小斜率计算（用于 `g_min(S1)` 8 箱、`g_min(S2)` 10 箱）。
  - `_find_local_maxima`：局部极大值查找（兼容平顶峰）。
- **预处理与关键点识别（`preprocess_signals` / `_detect_keypoints`）**：
  - 新增 `_clean_1d_signal` 清洗非有限值（孤立 `NaN/Inf` 线性插值，坏点 `> 10%` 判定为无效曲线）。
  - 自动归零角度并识别 `angle_available`（全零/常量角度通道自动降级）。
  - 自适应贴合点 `θ_snug`：`max(4% 峰值, 基线 + 4×MAD, 0.25 N·m)` 持续 3 点突破。
  - 几何识别 `T1`（`t1_start_idx` / `t1_end_idx` / `has_real_t1_stop`）：支持 `process_mode`（`"auto" | "single_step" | "two_step"`）；`"auto"` 模式下要求 `0 <= Δθ_stop <= max_t1_stop_angle`（默认 `5.0°`），防止把大角度滑牙跌落误判为合法停枪台阶；无真实台阶时回退至贴合后首次达到 25% 峰值处。
  - 几何识别 `T2`：峰值前最后一个 `≥ 85%` 峰值且其后存在真实微落的稳定肩部局部极大；无肩部时取峰值。
  - 保留 `preprocess_curve` 方法返回 500 点归一化后贴合曲线以兼容 V1.0 调用方。
- **18 项过程特征与物理状态机（`extract_features`）**：
  - 完整提取：`dtheta1`、`dtheta2`、`k2`、`g_min_s1`、`g_min_s2`、`a_min_s1`、`rs_torque_mean`、`rs_torque_std`、`theta_snug`、`delta`、`dtheta_stop`、`eta`、`energy`、`n_rev`、`l_plat`、`rho`、`r_ratio`，以及预留为 `None` 的 `d2`（V2.1 同组基线使用）。
  - 严格执行 **`N/A` 绝不填 `0`**：不可识别的特征一律置为 `None`。
  - 新增辅助指标：`n_rev_clamp`（剔除合法 `T1` 停枪段的夹紧段负斜率连续段数）、`l_plat_ratio`、`rs_sample_count`、`s1_stall_samples`、`s1_stall_torque_rise_ratio`、`peak_torque_raw`、`t1_torque_raw`、`t2_torque_raw`、`has_real_t1_stop`。
  - `_analyze_drawdowns`：峰谷回撤状态机，同时捕获陡降与缓跌，并跳过合法 `T1` 停枪台阶。
  - `_compute_plateau`：自适应角度步进窗口计算 `T1` 后低斜率（`|k| < 0.1 * k2`）最长连续角度 `L_plat`。
  - `_analyze_s1_stall`：检测连续多点 `Δθ <= 1e-4` 且伴随扭矩上升 `> 3% T_peak` 的持续角度卡滞。
  - 保留 `_extract_features_legacy_1d` 以兼容直接传入一维数组的旧用法。
- **12 条物理规则与故障指向（`check_rules` / `get_summary`）**：
  - 规则列表：`rising_ratio`、`amplitude_single`、`amplitude_total`、`fluctuation`、`k2_non_positive`、`g_min_s2`、`g_min_s1`、`yield_plateau`、`tail_softening`、`angle_stall`、`rundown_resistance`、`overshoot`。
  - 对缺失特征（`None`）安全跳过并记录到 `skipped_rules`，不误判。
  - 每条违规附带 `fault_hint`（中文故障指向），汇总输出 `diagnosis`；`get_summary` 新增 `diagnosis_stats` 与 `na_stats`（18 项特征 `N/A` 统计）。

#### 2. `RulesPredict.py` — 确定性评分与物理场景演示
- 移除 `import random` 与 `random.seed(42)`。
- `RulesPredictor.__init__` 支持 `**detector_kwargs` 透传至 `RuleBasedDetector`。
- 新增 `_compute_score`：
  - 正常曲线按各有效特征逼近阈值的程度映射到 `[0.001, safety_threshold)`。
  - 异常曲线按规则 `severity`（`high=1.0` / `medium=0.55`）及超限幅度映射至 `[safety_threshold, 1.0]`，无效格式/曲线直接得 `1.0`。
- 新增 `predict_detailed(curves)` 返回 `{'threshold', 'recon_errors', 'results', 'summary'}`，同时保持 `predict(curves)` 返回 `{'threshold', 'recon_errors'}` 的向后兼容契约。
- 升级 `demo()` 为 8 组物理仿真曲线（单步正常、两步含 `T1` 停枪正常、屈服平台、滑牙缓跌、粘滑振荡、认帽脱帽、咬死卡滞、终拧过冲）并带断言校验。

#### 3. `inference_curves.py` — 单条推理报告与可视化升级
- 新增 `fmt_val` `None`-safe 格式化函数，对 `None/NaN` 统一显示 `N/A`。
- `print_inference_results` 新增几何关键点（`θ_snug`、`T1s/T1e`、`T2`、`T_peak`）、18 项过程特征全览、故障诊断指向及跳过规则列表。
- `visualize_curves` 在角度通道有效时绘制真实 `T–θ` 曲线并标注 `θ_snug`、`T1s/T1e`、`T2`、`T_peak`，角度无效时自动退化绘制归一化曲线。

#### 4. `test_rules.py` — 批量评测与误报分类升级
- `save_false_positives` 改为按主违规规则名动态建子目录（不再硬编码 5 个目录），支持绘制真实 `T–θ` 曲线与 V2.0 物理指标标题。
- `main()` 增加 V2.0 检测器参数摘要、`diagnosis_stats` 分布以及 `_print_na_coverage`（18 项特征有效覆盖率统计）。

#### 5. `test_v2_rules.py`（新增）
- 新增 14 项 `unittest` 单元测试，覆盖：
  - 4 类正常工况：单步正常、带噪单步、两步含合法 `T1` 停枪、低扭矩（12 Nm）螺栓。
  - 8 类故障模式：屈服平台、缓跌滑牙、终拧段大角度打滑（验证不被误认成 `T1` 停枪）、粘滑振荡、认帽/脱帽早期跌落、快旋阻力过高、咬死卡滞、终拧过冲。
  - 边界与 `N/A` 语义：全零角度、单步 `delta`/`dtheta_stop=None`、无快旋段 `rs_torque_*=None`、无效/常量/`NaN` 曲线、评分确定性与 V1.0 接口兼容性。

---

### 三、兼容性与默认行为变化提示

1. **接口兼容**：`RuleBasedDetector` 的 `preprocess_curve`、`extract_features`、`check_rules`、`predict_single`、`predict`、`get_summary` 以及 `RulesPredictor.predict` 返回键名保持向后兼容。
2. **行为变更**：
   - `max_single_drop` 默认值由 `0.03` 调整为 `0.05`（与原 docstring 一致并匹配峰谷回撤状态机口径）。
   - 曲线截断起点由固定 `20.0 Nm` 改为自适应 `θ_snug`（`min_torque_threshold` 参数保留但不再用于起点硬截断）。
   - `RulesPredictor.predict` 的 `recon_errors` 由随机值变为 100% 确定性连续物理评分。
   - 不可识别的过程特征严格返回 `None` 而非 `0.0`。

---

### 四、验证记录

- `python3 test_v2_rules.py`：14/14 项测试全部通过（`OK`）。
- `python3 RulesPredict.py`：8/8 组物理场景演示全部 `PASS`，正常样本得分 `0.0100 < 0.5768`，异常样本得分 `0.7706 ~ 0.9988 >= 0.5768`。
- `python3 -m py_compile rulesCY.py RulesPredict.py inference_curves.py test_rules.py test_v2_rules.py`：退出码 `0`。
- **待补充验证**：当时开发环境未挂载本地 `curves_dataset.db`，真实产线曲线批量回测需在有数据库文件的环境中执行 `python3 test_rules.py` 完成（后续已于 V2.0.3 / V2.0.4 直接基于 InfluxDB 原始曲线完成验证）。

---

## [V1.0.0] - 2026-03-07

- 初始提交（commit `95a62ed`）：基于归一化时间索引扭矩曲线的 4 规则检测器（`rising_ratio`、`amplitude_single`、`amplitude_total`、`fluctuation`），配套基础预测封装、单条推理脚本、批测脚本及数据同步/导出工具。
