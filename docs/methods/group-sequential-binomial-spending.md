# 精确二项序贯的花费和整数事件数

`binomial_spending_design` 从各期累计观察事件数计算整数停止界。事件数较小的一端用于疗效，较大的一端用于无效和伤害。支持 gsDesign 4.0.0 的四种非绑定设计。 [gsDesign 精确转换](https://keaven.github.io/gsDesign/reference/toBinomialExact.html) · [精确二项方法手册](https://keaven.github.io/gsd-tech-manual/binomial-exact.html)

| `test_type` | 整数停止界 |
| --- | --- |
| 1 | 单侧疗效 |
| 4 | 疗效及备择假设下的无效花费 |
| 6 | 疗效及零假设下的大事件数停止 |
| 8 | 疗效、备择无效花费及零假设伤害监测 |

~~~python
from biomed_parity.group_sequential_binomial_spending import (
    binomial_spending_design, binomial_spending_sample_size,
)

fixed = binomial_spending_design(
    [38, 76, 118], .50, .30, test_type=8, beta=.15, astar=.08,
    test_harm=[True, False, True],
)
print(fixed.efficacy_boundaries, fixed.futility_boundaries, fixed.harm_boundaries)

sized = binomial_spending_sample_size(
    [.30, .64, 1.], .50, .30, maximum_events=65, beta=.15,
)
print(sized.sample_sizes, sized.power)
~~~

疗效的理论 α 花费忽略非绑定的大事件数停止。每一期用未花费的累计预算确定相容的整数界，离散尾概率留下的余额可在后续启用期使用。类型 4 和 6 延续非递减的大事件数停止界及相容计数范围。类型 6 的 `astar=1-alpha` 且末期下界花费时间达到 1 时，末期采用最小相容的大事件数界。

类型 8 在零假设下往伤害单独监测路径中分配 `astar`。这条路径在前期应用疗效界和伤害界。主试验中的大事件数停止概率则按无效和伤害分项。`achieved_harm_spending` 报告单独监测的累计伤害概率，`operating_characteristics.harm` 报告主试验的分项概率。若某期只检验伤害，主试验在备择下也可能发生这类停止。

`planned_events` 可设为方案中原定的末期事件数，默认是传入的末期值。也可分别指定 `efficacy_timing`、`lower_timing` 和 `harm_timing`。`max_spend=True` 将末期花费时点设为 1。标准花费函数包括 Lan–DeMets O’Brien–Fleming 和 Hwang–Shih–DeCani，也支持同签名的自定义累计函数。

## 从生存设计转换

沿用 `toBinomialExact` 的换算。给定风险比 $h$ 和实验组与对照组入组比例 $r$，实验组的条件事件概率取 $rh/(1+rh)$。`binomial_spending_from_survival` 从 `group_sequential_survival_design` 的输出读取两种假设的风险比、入组比例及花费设置，可直接用 `observed_events` 在实际分析期重校准。未给出实际事件数时，将计划事件数四舍五入。计划末期事件数始终作为默认花费时点的分母。可以显式覆盖花费设置及采用的非绑定类型。与 R 对照的六组观察事件数也验证了该转换入口。

~~~python
from biomed_parity.group_sequential_binomial_spending import binomial_spending_from_survival
from biomed_parity.group_sequential_survival import group_sequential_survival_design

survival_plan = group_sequential_survival_design(test_type=4, futility_parameter=-2)
exact_plan = binomial_spending_from_survival(survival_plan)
print(exact_plan.sample_sizes, exact_plan.efficacy_boundaries)
~~~

## 最小事件数

整数反算接受一个明确的最大事件数。候选末期计数先按信息比例计算各期整数计数，中点向上舍入。Neyman–Pearson 随机化检验的把握度提供理论上限，用于排除必然达不到目标的较小事件数。余下候选按升序逐一重校准。每增加一个事件后，整数阈值及把握度可能下降，因此不对实际序贯把握度作单调假设。

在 R 4.5.3 和 gsDesign 4.0.0 中通过 `gsSurv` 与 `toBinomialExact` 核对六个场景，所有整数界一致。逐期概率最大绝对差为 `4.45e-15`，期望停止事件数差小于 `6.26e-13`。另逐个对照 40 至 65 的 26 个候选末期事件数。85% 把握度首次出现在 59 个事件，此时把握度约为 85.45%，60 个事件时约为 83.53%。

~~~bash
R_LIBS_USER="$PWD/.r-lib" BIOMED_GSDESIGN_REFERENCE_LIB="$PWD/.r-lib/gsdesign-reference" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_group_sequential_binomial_spending.py
~~~
