# CurveRules（V2.0.4）

面向**扭矩–角度法（`T–θ`）拧紧曲线**的物理规则异常检测模块。  
核心推理仅依赖 **Python 标准库 + NumPy**（兼容 NumPy 1.x / 2.x，无需 `scipy` / `sklearn`），不依赖历史同组基线即可直接对单条或批量曲线进行物理特征提取、异常拦截与故障机理诊断。

---

## 核心特性与检测架构

系统提供两套相互独立的检测模式：

- **`focused` 专项模式（推荐，两阶段架构）**：聚焦现场四类高价值 `T–θ` 故障机理（`01` 屈服/压溃/跟转、`02` 认帽/脱帽、`03` 粘滑/尖叫、`05` 滑扣/滑帽）。
  1. **信号预处理与关键点识别**（[rulesCY.py](rulesCY.py)）：清洗非有限值、对齐长度、角度归零、保留峰顶等角保持段、剥离峰后短角断电惯性卸荷（含 `2.5°–3.0°` 温和单调续滑），基于 3 点中值曲线识别自适应贴合点 `θ_snug` 与合法两/三步停枪窗口 `stop_windows`（兼容负向弹性回弹、单点尖刺及平顶肩部陡降缘修正）。
  2. **阶段一：总体曲线形态初筛**（`screen_global_morphology`）：不依赖 `T1/T2` 分段，基于已切分的活动夹紧段拦截 4 类显著全局异常（`gross_multi_crash`、`gross_free_spin`、`gross_under_peak`、`gross_post_peak_collapse`）；阶段二未命中时作为安全兜底判 `NG`（`rule="global_morphology"`）。
  3. **阶段二：四类故障事件定位**（`extract_focused` / `check_focused`）：结合峰谷滞回状态机、载荷分层、幅值感知粘滑聚簇（强粘滑 `25.0°` / 弱波动簇 `8.0°`）与剔除弹性回载墙后的时间顺序 OLS 尾段刚度比（`max_tail_ratio=0.30`），输出 `status`（`OK` / `NG` / `REVIEW` / `INVALID_DATA`）、`fault_codes`、`fault_events`（含角度区间与量化证据）及中文诊断。
- **`legacy` 兼容模式（默认）**：保留 V2.0 的 18 项标准过程特征（不可识别统一置 `None`，`D²` 预留为 `None` 供 V2.1 使用）与 12 条物理规则判定，确保已有调用方契约不变。

---

## 快速开始

### Python API

```python
from RulesPredict import RulesPredictor
from focused_rules import FocusedLimits, GlobalMorphologyLimits

# 推荐：两阶段专项模式（focused）
predictor = RulesPredictor(
    detection_mode="focused",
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

# 兼容旧版二值接口：返回 {'threshold': float, 'recon_errors': List[float]}
compat = predictor.predict([[torque_list, angle_list]])
```

> 注意：`legacy` 与 `focused` 的 `is_anomaly` / `recon_errors` 会保守拦截 `REVIEW` 与 `INVALID_DATA`，统计产品故障请使用 `out["summary"]["status_counts"]` 与 `fault_counts`。

### 常用命令

```bash
# 运行全部单元测试（49 项，无需数据库或绘图库）
python3 -B -m unittest discover -v

# 运行 8 组物理场景确定性演示（legacy 模式）
python3 -B RulesPredict.py

# 使用本地 SQLite 库批量回测或单条排查（可选 --plot，需要 matplotlib）
python3 test_rules.py --db /path/to/curves_dataset.db --mode focused
python3 inference_curves.py --db /path/to/curves_dataset.db --mode focused <curve_id>

# 从《拧紧过程特征说明书 V1.00》内嵌 SVG 原样渲染 6 幅实测曲线
python3 -B plot_examples.py
```

---

## 实测原始曲线校准摘要（InfluxDB，1,200 条工具 OK 曲线）

在 10 个采集器、每工位等距抽样 120 条枪端 OK（`007=1`）原始微秒级 `T–θ` 曲线上的演进结果（完全不依赖 ClickHouse 预计算表，单曲线耗时 `8.44 ms`）：

| 版本 | 算法放行 `OK` | OK 报警 `NG`（占比） | `REVIEW` | `Gross%` | 真实 `T1` 识别率 |
|---|---:|---:|---:|---:|---:|
| V2.0.2（校准前） | — | `67.9%` | — | `25.5%` | `75.0%` |
| V2.0.3 | 1,080 | 113（9.47%） | 7 | 4.33% | 97.33% |
| **V2.0.4** | **1,117** | **83（6.92%）** | **0** | **3.92%** | **97.58%** |

- **分工位报警数（V2.0.4）**：`H02: 0`、`Q01: 0`、`Y04: 0`、`C08R: 2`、`H01: 2`、`H03: 2`、`Y03: 8`、`H10: 10`、`H05: 14`、`H06: 45`（其中 `H06 P1` 43 条、`H06 P5` 2 条）。
- **工程备注**：剩余 83 条报警中 `H06 P1` 单一程序占 43 条（末段呈现反复大幅脉冲/失载且 `008 - T_peak` 存在明显差值），其余 9 个工位 + `H06 P5` 合计仅 40 条（`3.5%`）。建议工艺侧单独确认 `H06 P1` 是否为正常多脉冲策略，不建议为单一程序放宽全局规则。
- **离线全量可视化审查报告**：[reports/ok_alarms_report_v204.html](reports/ok_alarms_report_v204.html)（83 条）｜[reports/ok_alarms_report_v203.html](reports/ok_alarms_report_v203.html)（113 条 + 7 条 REVIEW）。

---

## 目录导航

| 文件 / 目录 | 说明 | 核心依赖 |
|---|---|---|
| [rulesCY.py](rulesCY.py) | `RuleBasedDetector` 核心检测器（预处理、`T1/T2` 识别、18 项特征、`legacy` 12 规则与 `focused` 入口） | `numpy` + 标准库 |
| [focused_rules.py](focused_rules.py) | 两阶段检测实现（`GlobalMorphologyLimits` / `screen_global_morphology` + `FocusedLimits` / `01/02/03/05`） | `numpy` + 标准库 |
| [RulesPredict.py](RulesPredict.py) | 统一预测封装 `RulesPredictor`（确定性连续评分、`predict()` / `predict_detailed()`、8 场景 `demo()`） | `numpy` + 标准库 |
| [test_v2_rules.py](test_v2_rules.py) | V2.0 基础规则、边界与 `N/A` 语义单元测试（14 项） | `numpy`, `unittest` |
| [test_focused_rules.py](test_focused_rules.py) | 两阶段专项规则与实测形态回归测试（33 项） | `numpy`, `unittest` |
| [test_backtest.py](test_backtest.py) | 临时库只读性、标注互斥分组与逐类分母测试（2 项） | `unittest`, `sqlite3` |
| [test_rules.py](test_rules.py) | 本地 SQLite 库批量回测脚本（支持 `--mode focused/legacy` 与可选 `--plot`） | `numpy`, `sqlite3`（可选 `matplotlib`） |
| [inference_curves.py](inference_curves.py) | 指定 `curve_id` 推理与可选 `T–θ` 关键点可视化脚本 | `numpy`, `sqlite3`（可选 `matplotlib`） |
| [plot_examples.py](plot_examples.py) | 说明书内嵌真实 SVG 曲线提取渲染脚本 | `matplotlib`, `resvg-py` |
| [examples/observed/](examples/observed/) | 从说明书提取的 6 幅真实拧紧曲线原图 | — |
| [reports/](reports/) | 离线单文件 HTML/SVG 工具 OK 报警全量审查报告 | 浏览器离线打开 |
| [data.csv](data.csv) | 已知异常样本标注清单 | — |
| [export_curves_to_csv.py](export_curves_to_csv.py) | 原始曲线批量导出 CSV 工具 | `pandas`, `sqlite3` |
| [infertools/](infertools/) | 历史单工位拉取与旧版单曲线查看工具（未随 V2.0 改动） | `pymysql`, `influxdb`, `matplotlib` |
| [CHANGELOG.md](CHANGELOG.md) | V1.0.0 → V2.0.4 完整版本演进日志 | — |
| [HANDOFF.md](HANDOFF.md) | 工程交接文档、阈值手册与后续路线图 | — |
| [PLAN.md](PLAN.md) | V2.0.1 四类专项规则设计依据与验收边界 | — |
| [拧紧过程特征说明书_V1.00_20261215.html](拧紧过程特征说明书_V1.00_20261215.html) | 18 项过程特征定义与口径基准说明书 | 浏览器离线打开 |
