# 正态序贯试验的伤害界

`normal_harm_probabilities` 将正态 Z 统计量的首次停止分为疗效、无效和伤害。疗效使用上尾，无效和伤害使用下尾。同一期两条下界均越过时归为伤害。返回各期的 `upper`、`futility`、`harm` 和 `continuing`，其中 `lower` 为无效与伤害之和。累计首次停止概率与剩余概率合计为 1。

~~~python
from biomed_parity.group_sequential_spending import normal_harm_probabilities

result = normal_harm_probabilities(
    information_fractions=[.35, .65, 1.],
    efficacy_boundaries=[3., 2.5, 2.],
    futility_boundaries=[-.7, -.4, 0.],
    harm_boundaries=[-1.8, -1.5, -1.3],
    effect=2.,
)
print(result.upper, result.futility, result.harm, result.continuing)
~~~

`effect` 为末次分析的标准化均值，较早各期按信息比例平方根缩放。用负无穷或在对应测试掩码中用 `False` 关闭某期的下界。两个下界可重叠，也可独立启用。

## 加权 log-rank 的伤害监测

`weighted_logrank_power` 和 `weighted_logrank_design` 支持传入固定 `harm_boundaries` 或配置 `harm_spending=HarmSpending(...)`。后者按零假设信息量计算下尾累计花费，支持 Hwang–Shih–DeCani、Lan–DeMets O’Brien–Fleming、自定义函数和单独的伤害花费时间。该接口沿用 gsDesign2 1.2.0，将同一期的伤害界限制在无效界及以下。在无效界关闭的期次，伤害界也关闭。 [gsDesign2 非恒定效应序贯设计](https://merck.github.io/gsDesign2/reference/gs_power_npe.html)

加权 log-rank 的 `null.harm` 和 `alternative.harm` 从主试验仍在继续的路径累加首次伤害停止的概率，并可与同一结果中的疗效和无效概率相加。`harm_monitoring_null.lower` 和 `harm_monitoring_alternative.lower` 对应 gsDesign2 报告的单独伤害监测路径，只用疗效和伤害两条边界判定能否继续。这些值属于另一组停止规则。样本量仍由主疗效及无效设计的目标把握度确定，然后在选定样本量下评估伤害监测。 [无效界花费与样本量](group-sequential-futility-spending.md)

本地用 gsDesign2 1.2.0 和 mvtnorm 对照四个设计。包括固定和花费型伤害界、独立信息尺度、跳过期次、与无效界相接，以及主路径的分项概率。Z 边界最大绝对差为 `6.14e-7`，概率最大绝对差为 `1.01e-8`。

~~~bash
R_LIBS_USER="$PWD/.r-lib" BIOMED_WLR_REFERENCE_LIB="$PWD/.r-lib/wlr-reference" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_group_sequential_harm.py
~~~
