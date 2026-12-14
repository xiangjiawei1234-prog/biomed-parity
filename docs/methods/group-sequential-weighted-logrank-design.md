# 非比例风险试验的加权 log-rank 样本量反算

`weighted_logrank_design` 反算达到目标把握度所需的入组率倍数、末次分析时入组人数和各次分析的累计事件数。风险、脱落、入组时段与各层入组比例沿用原计划，所有时段与分层的入组率乘以同一倍数。支持普通 log-rank、Fleming–Harrington 与封顶权重。 [gsDesign2::gs_design_wlr](https://merck.github.io/gsDesign2/reference/gs_design_wlr.html) · [得分矩与越界概率](group-sequential-weighted-logrank.md)

```python
import numpy as np

from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import FlemingHarringtonWeight
from biomed_parity.group_sequential_weighted_logrank_design import weighted_logrank_design

trial = SurvivalTrial(
    control_hazards=[0.071, 0.083],
    hazard_durations=[5],
    control_dropout=0.011,
    accrual_rates=[11, 13],
    accrual_durations=[4, 8],
    allocation_ratio=1.5,
)
design = weighted_logrank_design(
    trial,
    analysis_times=[25],
    information_fractions=[0.53, 1],
    hazard_ratios=[0.94, 0.62],
    weight=FlemingHarringtonWeight(0.2, 0.4),
    information_scale="alternative",
    upper_boundaries=[2.65, 2.16],
    lower_boundaries=[-0.25, 0],
    beta=0.12,
)
assert np.isclose(design.power, 1 - 0.12)
print(design.sample_size, design.event_targets)
```

## 日历与目标把握度

- 只指定 `analysis_times` 时，各次分析在给定日历时点进行。只给末次日历时点并指定 `information_fractions` 时，按累计信息量反算期中时点。两向量等长时，各次期中分析使用日历下限与信息量目标日期的较晚者，末次日历时点固定。
- 信息分数须严格递增至 1。共享零假设尺度和分别采用两种尺度时，按零假设信息安排日历。共享备择尺度时，按备择信息安排日历。
- 可指定上下 Z 边界或按累计概率花费校准。校准上边界时，`binding=True` 将先前无效性停止计入 α 花费。默认的非约束校准忽略这些停止。计算最终越界概率时，两种校准都应用实际的上下边界。使用备择假设花费下界时，每个候选入组规模都会重算下界。 [无效界花费](group-sequential-futility-spending.md)
- 在给定权重和日历下，共同入组率倍数使信息量成比例变化。标准化均值按倍数的平方根增长。至少一次可越过的上边界须有正漂移。各活跃分析的漂移均非负时，对首次越过上边界的总概率求根，使其等于 `1 - beta`。上下界固定时也支持漂移变号。备择假设花费下界随入组规模重校准，支持早期与后期漂移变号。

`trial` 为缩放后的入组计划，`information` 保留各期分层预计人数、事件、双假设信息量与得分漂移，`operating_characteristics` 返回已选尺度上的上、下边界及首次越界概率。`sample_size` 取末次分析日期的累计预计入组数。若原定入组在该日期后继续，`information.planned_enrollment` 为原计划完成后的缩放人数。`event_targets` 为备择下各期累计预计事件数。

设置 `enrollment_multiple=5` 可要求末次分析前的总入组量为指定倍数，整数结果以 `planned_enrollment` 返回。漂移均非负时将连续结果向上取整。固定边界且漂移变号时直接在整数倍数上搜索首个可行规模。动态无效界未设置人数上限时使用连续求根后向上取整，存在多个根时不保证最小规模。所有分层和时间段沿用相同的缩放倍数，再计算信息量、花费边界和停止概率。备择假设下的自动无效花费按最终整数入组量重校准。

早期伤害、晚期获益的备择可能只在一段入组规模内达到目标。固定边界下，逐期提高正态得分均值，会提高该路径在无效停止前越过疗效界的机会。搜索对规模区间逐期取最大可能均值，用其越界概率作上界，从较小规模开始检查。这样可以找到常规倍增样点之间的可行区间。连续搜索受相对规模和积分的数值分辨率限制。若整数格点上没有可行规模，会报告错误。

## 与 R 参考的口径

gsDesign2 1.2.0 的 `gs_design_wlr` 在固定日历上使用 `gs_info_wlr` 的得分漂移；由信息分数反推出的新期中时点则使用平均风险比的负对数。这里全程使用加权得分漂移。gsDesign2 在其 `h0_info` 设置下，根据缩放后的共享尺度信息量与原备择信息量之比换算入组率。Python 在所选尺度上直接求共同倍数，并以该入组率重算真实的两套矩。R 的 `h1_info` 输出报表内两列信息量使用同一备择尺度，Python 的原始矩始终保留零与备择两列。 [gsDesign2 1.2.0 包装函数源码](https://github.com/Merck/gsDesign2/blob/v1.2.0/R/gs_design_wlr.R) · [分尺度越界概率](group-sequential-weighted-logrank.md#越界概率)

## 本地验证

两组整数入组对照覆盖固定日历和按零假设信息分数安排分析。独立 R 积分核对所选入组量达到目标把握度，以及少一个分配倍数时低于目标。 [整数倍数](../../validation/group_sequential_weighted_logrank_design/integer-targets.json) · [R 参考结果](../../validation/group_sequential_weighted_logrank_design/integer-expected.json)

漂移变号的三个目标使用独立风险集积分及 R 的条件正态积分核对。首例在入组率倍数约 2.96 首次达到 90% 把握度，到约 61.82 再度降至 90%。另一例连续区间可行，但指定 5,500 人的分配倍数时无解。第三例达到 87.05% 把握度的入组率倍数仅在约 21.014 到 21.196 之间。两套 Python 环境各通过 53 项相关检查，含实时 R 对照。 [R 反算](../../validation/group_sequential_weighted_logrank_design/mixed-drift.R) · [参考值](../../validation/group_sequential_weighted_logrank_design/mixed-drift-expected.json)

五个人工案例覆盖固定日历、单期闭式样本量、两种信息量目标日历、日历下限、分段且两臂不同的脱落，以及固定与 α 花费疗效边界。R 4.5.3 参考使用分段积分、`uniroot` 和 mvtnorm 1.4.2 的确定性正态矩形积分。独立 R 参考与 Python 的倍数最大绝对差低于 `1.5e-10`、预计入组人数低于 `2e-8`、边界低于 `6e-11`。两组固定日历再调用 gsDesign2 1.2.0 的公开 `h1_info` 接口，核对规模、事件、漂移、两套概率和边界。包的默认得分积分与分段独立参考有数值差异，两组公开接口的规模倍数差低于 `1.1e-4`，预计入组人数差低于 `0.017`。 [R 参考脚本](../../validation/group_sequential_weighted_logrank_design/oracle.R) · [人工案例](../../validation/group_sequential_weighted_logrank_design/cases.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_WLR_REFERENCE_LIB="$PWD/.r-lib/wlr-reference" \
  .venv/bin/python -m pytest -q -W error tests/test_group_sequential_weighted_logrank_design.py
```

## 有入组上限时验证最小人数

同时指定 `enrollment_multiple=110, max_enrollment=440`，程序依次为 110、220、330 和 440 人重算信息量、边界和把握度，返回首个达到目标的方案。如果所有允许的批次都未达标，抛出 `ValueError`。上限包含端点，末尾不足一批的人数不计入候选。计算成本随批次数增加，最小性只适用于指定批次和数值积分精度。

早期不利、后期有利的两期方案在 70% 目标下需要 440 人。另用单组件 MaxCombo 进行数值压力测试，将目标降至 1%，并反转效应方向。独立 R 积分验证了 10 到 500 人之间的 50 个批次。10 人时已达标，20 至 280 人均未达标，290 人时再次达标。若要求每批 20 人，首个可行人数为 300。[复现脚本](../../validation/group_sequential_maxcombo/futility.R)
