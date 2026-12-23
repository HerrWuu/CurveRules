# CurveRules（V2.0.4）

面向**扭矩–角度法（`T–θ`）拧紧曲线**的两阶段物理规则异常检测模块。  
核心代码仅依赖 **Python 标准库 + NumPy**（兼容 NumPy 1.x / 2.x），无需历史同组基线即可直接完成信号预处理、关键点识别、18 项过程特征提取、总体形态初筛、四类故障事件定位及确定性评分。

---

## 检测架构

1. **信号预处理与关键点识别**（[curve_detector.py](curve_detector.py)）
   - 严格校验扭矩与角度等长，插值孤立非有限值（坏点 `> 10%` 判 `INVALID_DATA`），角度归零。
   - 保留峰顶等角保持段（`±0.01°`、未跌破 `95%` 峰值），剥离峰后短角 PF6000 断电惯性卸荷（`<= 2.5°` 且反弹 `< 15%`，或 `2.5°–3.0°` 单调温和卸荷且反弹 `< 5%`、总跌落 `<= 15%`）。
   - 自适应识别贴合点 `θ_snug` 及合法两/三步停枪窗口 `stop_windows`（3 点中值曲线计算突显度，兼容 `[-3.0°, 5.0°]` 负向弹性回弹、单点尖刺及平顶肩部陡降缘修正）。
   - 提取 18 项标准过程特征（不可识别统一返回 `None`，`d2` 预留给 V2.1 同组基线），并在计算卡滞特征 `stall_ranges` 时剔除 `T1e → 98% T1s` 弹性再加载段。
2. **阶段一：总体曲线形态初筛**（[focused_rules.py](focused_rules.py) · `screen_global_morphology`）
   - 先按已验证 `stop_windows` 切分活动夹紧段，再评估 4 类全局不变量：`gross_multi_crash`、`gross_free_spin`、`gross_under_peak`（先验载荷门限 `0.25`）、`gross_post_peak_collapse`。
   - 若阶段二未命中但阶段一拦截，由 `global_morphology` 规则兜底判 `NG`。
3. **阶段二：四类故障事件定位**（[focused_rules.py](focused_rules.py) · `extract_focused` / `check_focused`）
   - `01` `stiffness_loss`：疑似屈服/压溃/跟转（剔除弹性回载墙后时间顺序 OLS 尾段刚度比 `<= 0.30`）
   - `02` `early_disengagement`：疑似认帽/脱帽（早期 `[15%, 50%)` 载荷峰释放与分级恢复校验，`max_early_drop_deg=60.0°`）
   - `03` `stick_slip`：疑似粘滑/尖叫（`load >= 0.15`、幅值感知聚簇：强粘滑 `25.0°` / 弱波动簇 `8.0°`）
   - `05` `loaded_slip`：疑似滑扣/滑帽（带载跌落、非早期中载荷盲区、建载后低载空转平台 `>= 3.0°`，轻微跌落 `< 10%` 要求 `local_release >= 0.10`）

输出状态严格互斥：`OK` / `NG` / `REVIEW` / `INVALID_DATA`。

---

## 快速开始

### Python API

```python
from curve_detector import CurveDetector, CurvePredictor
from focused_rules import FocusedLimits, GlobalMorphologyLimits

predictor = CurvePredictor(
    safety_threshold=0.5768,
    process_mode="auto",  # "auto" | "single_step" | "two_step"
    focused_limits=FocusedLimits(),
    global_limits=GlobalMorphologyLimits(),
)

# 批量详单接口
out = predictor.predict_detailed([[torque_list, angle_list]])
r = out["results"][0]
print(r["status"], r["fault_codes"], r["diagnosis"])
for ev in r["fault_events"]:
    print(ev["code"], ev["start_angle"], ev["end_angle"], ev["evidence"])

# 简洁评分接口：{'threshold': float, 'recon_errors': List[float]}
scores = predictor.predict([[torque_list, angle_list]])

# 单条直接推理（无效输入返回 None）
det = CurveDetector()
single = det.predict_single(torque_list, angle_list)
```

> 说明：二值字段 `is_anomaly` 与连续分数 `recon_errors` 会保守拦截 `REVIEW`（分数等于阈值）与 `INVALID_DATA`（分数 `1.0`）；统计实际故障请使用 `out["summary"]["status_counts"]` 与 `fault_counts`。

### 命令行验证

```bash
# 运行全部单元测试（纯 NumPy，无需数据库）
python3 -B -m unittest discover -v

# 运行完整推理接口示例（单条 / 批量分流 / 工位配置 / JSON 服务封装）
python3 -B example_inference.py

# 运行 6 组核心物理场景确定性演示
python3 -B curve_detector.py
```

---

## 实测原始曲线校准摘要（InfluxDB，1,200 条工具 OK 曲线）

在 10 个采集器、每工位等距抽样 120 条枪端 OK（`007=1`）原始微秒级 `T–θ` 曲线上（单曲线耗时 `8.44 ms`）：

| 版本 | 算法放行 `OK` | OK 报警 `NG`（占比） | `REVIEW` | `Gross%` | 真实 `T1` 识别率 |
|---|---:|---:|---:|---:|---:|
| V2.0.2（校准前） | — | `67.9%` | — | `25.5%` | `75.0%` |
| V2.0.3 | 1,080 | 113（9.47%） | 7 | 4.33% | 97.33% |
| **V2.0.4** | **1,117** | **83（6.92%）** | **0** | **3.92%** | **97.58%** |

- **分工位报警数（V2.0.4）**：`H02: 0`、`Q01: 0`、`Y04: 0`、`C08R: 2`、`H01: 2`、`H03: 2`、`Y03: 8`、`H10: 10`、`H05: 14`、`H06: 45`（其中 `H06 P1` 43 条、`H06 P5` 2 条）。
- **工艺备注**：剩余 83 条报警中 `H06 P1` 单一程序占 43 条（末段呈现反复大幅脉冲/失载且 `008 - T_peak` 存在明显差值），其余 9 个工位 + `H06 P5` 合计仅 40 条（`3.5%`）。建议由工艺侧单独确认 `H06 P1` 是否为正常多脉冲策略，不建议为单一程序放宽全局规则。
- **离线全量可视化审查报告**：[reports/ok_alarms_report_v204.html](reports/ok_alarms_report_v204.html)（含全部 83 条报警曲线的放大/全量双视图内联 SVG）。

---

## 仓库文件

| 文件 | 说明 | 依赖 |
|---|---|---|
| [curve_detector.py](curve_detector.py) | V2.0.4 主入口：`CurveDetector`、`CurvePredictor`、`PROCESS_FEATURE_KEYS` 及演示 `demo()` | `numpy` + 标准库 |
| [focused_rules.py](focused_rules.py) | 两阶段检测：`GlobalMorphologyLimits` / `screen_global_morphology` 与 `FocusedLimits` / `01/02/03/05` 事件检测 | `numpy` + 标准库 |
| [example_inference.py](example_inference.py) | 完整可运行推理接口示例（单条、批量分流、工位定制、JSON-safe `TighteningInspectionService`） | `numpy` + 标准库 |
| [test_detector.py](test_detector.py) | V2.0.4 单元测试、边界与 `N/A` 语义、示例接口及实测波形回归套件（35 项） | `numpy`, `unittest` |
| [reports/ok_alarms_report_v204.html](reports/ok_alarms_report_v204.html) | V2.0.4 工具 OK 报警全量离线 SVG 审查报告（83 条 NG，0 条 REVIEW） | 浏览器离线打开 |
| [CHANGELOG.md](CHANGELOG.md) | 完整版本演进记录 | — |
| [HANDOFF.md](HANDOFF.md) | 工程交接文档、参数手册与后续路线图 | — |
| [.gitignore](.gitignore) | 忽略规则（缓存、虚拟环境、数据库、压缩包等） | — |
