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
