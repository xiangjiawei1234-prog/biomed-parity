# 两阶段条件把握度重估

`ConditionalPowerRule` 对应 gsDesign 3.11.0 的 `ssrCP`。适用前提是两阶段标准化统计量具有独立增量，信息量与人数或事件数成正比。所有规模参数使用同一单位，每单位效应乘以累计规模的平方根得到 Z 的均值。下例取自 [R 对照](../../validation/group_sequential_reassessment/oracle.R) 的两阶段设计。

```python
from biomed_parity.group_sequential_reassessment import ConditionalPowerRule

rule = ConditionalPowerRule(
    interim=116.8411247970963, planned=259.64694399354732,
    lower=.217792450339531, upper=2.826181622744579, final_upper=1.978050523857476,
    window=(.4, .9), target=.9, max_factor=1.8, overrun=6,
)
result = rule.reassess([0, 1.5, 2.5, 3])
print(result.total, result.revised_power)
print(rule.operating_characteristics([0, .12, .20, .26]))
```

期中 Z 触及上下界即停止，计入决策延迟期间的 `overrun`，后续检验结果为 NaN。继续试验时，默认用期中 Z 除以期中规模的平方根估计效应，也可设置固定 `assumed_effect`。按原计划计算的条件把握度落在闭区间 `window` 内时重新求解总量，最多为原计划的 `max_factor` 倍。其他继续试验的情形保留原总量。输出为连续值。沿用 R 的平方公式，若窗口上限高于目标，可能出现缩减。负效应或达到上限时应检查 `revised_power`，无法保证达到目标。

| 规则 | 第二阶段标准化增量临界值 |
| --- | --- |
| z2NC | 保留原计划的信息权重 |
| z2Z | 按改变后的规模重算权重，沿用 R 的六次追加迭代 |
| z2Fisher | 用两个单侧 p 值的 Fisher 组合检验 |

Z 为 1.5 时，默认规则将总量调整到 465.7143，重估后条件把握度为 0.90。z2Z 达到上限 467.3645，条件把握度为 0.8810。R 表中 z2Z 的 `z2` 将原计划总量作为增量传入，得到 1.37566。Python 用 `reported_critical` 保留这个值，用 `increment_critical` 返回按实际第二阶段增量计算的 1.41803。

## 验证和限制

四个方案各比较 14 个期中 Z 值，涵盖提前停止、保持原计划、调整与达到上限。对每个方案另取四个真实效应，按调整窗口和规模上限分段积分。Python 与调用 R 的 `ssrCP` 逐点重估再用 `integrate` 积分的结果比较，拒绝概率绝对误差小于 1e−10，期望总量绝对误差小于 1e−8。

`operating_characteristics` 始终使用实际增量临界值。z2Z 在真实效应 .12 下得到 0.52779544，R `Power.ssrCP` 返回 0.52586560。两者的差异见[双基准快照](../../validation/group_sequential_reassessment/expected.json)。选择组合规则后应重新核对零效应下的拒绝概率，改变信息权重可能改变一类错误。当前仅覆盖一次重估，未提供任意自定义组合函数。

## 从观察到的风险集重排分析日历

`InterimEventForecast` 按截止日仍在随访的人员逐一计算未来事件概率，并对截止日之后的计划入组量积分。已发生的事件只计一次。已发生事件、脱落或不再随访的人员不进入 `ages`。每位在险者的随访年龄、试验组标志及从零开始的分层编号一一对应。

```python
from biomed_parity.group_sequential_event_forecast import InterimEventForecast
from biomed_parity.group_sequential_survival import SurvivalTrial

trial = SurvivalTrial(
    control_hazards=[[.08, .04], [.12, .09]], hazard_durations=[4],
    control_dropout=[.01, .02], experimental_dropout=[.015, .005],
    allocation_ratio=2, accrual_durations=[5, 4, 7],
    accrual_rates=[[10, 3], [9, 5], [15, 8]],
)
forecast = InterimEventForecast(
    trial, cutoff=7.5, observed_events=30, ages=[0, 1, 2, 3, 4, 5, 6, 7, 7.5],
    experimental=[False, True, False, False, True, True, False, True, False],
    strata=[0, 0, 1, 1, 0, 1, 0, 1, 0], hazard_ratios=[[1.1, .85], [.55, .7]],
)
rule = ConditionalPowerRule(30, 60, .412210228792216, 2.749965931835218,
                            1.98113147526348, max_factor=1.8, window=(.4, .9))
decision, date = forecast.reassess(rule, 1.65, max_time=48)
print(decision.total, date)
print(forecast.analysis_times([35, 60, 96], max_time=48))
```

本例以事件为信息单位，期中已观察到 30 个事件。原目标 60 个预计在第 14.3157 个月达到。条件把握度重估得到 95.2443 个事件，日历按 96 个事件计算，预计在第 18.2435 个月达到。[独立 R 校验](../../validation/group_sequential_reassessment/calendar.R) 以两段累积发生率和数值积分核对七个日历时点，并反求四个事件目标。

- `max_time` 是从试验起点计算的最晚日历时间。目标在该时点仍不可达会报错。提前停止返回期中决策日期，决策延迟期间的额外事件不推迟该日期。
- 连续总量及其条件把握度保留在 `decision`。日历用向上取整的事件数，若上限本身非整数，日历目标可能略高于连续上限。
- 这里将条件期望事件数反解为日期，未建模达到事件数的随机时间分布。风险率、脱落率与未来入组计划来自输入模型。期中 Z 和实际风险集分别更新信息目标和计数预测。按事件数近似信息量需另行核实，特别是非比例风险与加权检验。

## 用盲态事件表更新加权 log-rank 设计

`blinded_logrank_update` 对应 gsDesign2 的 `gs_update_ahr` 中用合并事件数更新 WLR 的路径。它只需要各风险时段及各层的累计事件数，不需要按治疗组揭盲。风险比来自预设方案。表的键从 0 开始，值的形状、时段和层顺序须与 `hazard_ratios` 一致。省略的期次保留原设计的漂移和零假设信息量。

```python
from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import (
    blinded_logrank_update, weighted_logrank_information,
)

trial = SurvivalTrial(control_hazards=[.07, .09], hazard_durations=[4], control_dropout=.001,
                      allocation_ratio=2, accrual_durations=[12], accrual_rates=[15])
plan = weighted_logrank_information(trial, analysis_times=[8, 15, 26], hazard_ratios=[1.15, .56])
updated = blinded_logrank_update(
    plan, {0: [20, 6], 1: [32, 40]}, allocation_ratio=2, hazard_ratios=[1.15, .56],
    efficacy_timing=[.22, .62, 1], lower_boundaries=[-1.3, -.25, float("-inf")],
    spending="hsd", parameter=-4, alpha=.02,
)
print(updated.events, updated.information, updated.operating_characteristics.upper_boundaries)
```

按累计事件数对各时段的对数风险比加权，取加权均值的负数作为漂移参数。若试验组占比为 p，当期信息量等于累计事件数乘以 p(1−p)。更新后两种假设共用该信息尺度。`efficacy_timing` 控制疗效花费，`event_fractions` 给出事件比例。返回从试验起点计算的各期首次越界概率，逐期累加即为累计概率。计算未以已观察到的 Z 为条件。

[R 校验](../../validation/group_sequential_reassessment/blinded.R) 包括完整和部分更新、约束性及非约束性无效界。对齐输入方案后，三组算例与提高积分精度的 `gs_power_npe` 核对，两侧边界和累计概率绝对差小于 1e−8。直接使用 Python 原设计时，部分更新保留原末期积分差异，最终把握度与 `gs_update_ahr` 相差约 0.000073。当前接口不自动更新日历日期，也未核对 R 的独立 AHR 设计对象。
