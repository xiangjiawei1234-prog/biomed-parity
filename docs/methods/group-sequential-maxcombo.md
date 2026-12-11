# 非比例风险下的 MaxCombo 组序贯监测

MaxCombo 在每次分析取预先指定的加权 log-rank Z 统计量的最大值，并按各组件及各期的联合分布计算越界概率。适合较难在试验规划时确定效应何时出现的生存终点。该实现覆盖 gsDesign2 的信息量和把握度计算中，使用 Fleming–Harrington 权重和大样本正态近似的路径。 [R 信息量入口](https://merck.github.io/gsDesign2/reference/gs_info_combo.html) · [R 把握度入口](https://merck.github.io/gsDesign2/reference/gs_power_combo.html)

```python
from biomed_parity.group_sequential_maxcombo import maxcombo_information, maxcombo_power
from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import FlemingHarringtonWeight

trial = SurvivalTrial(
    control_hazards=[0.046, 0.060],
    hazard_durations=[4],
    control_dropout=0.003,
    accrual_durations=[5, 7],
    accrual_rates=[25, 38],
)
information = maxcombo_information(
    trial,
    weights=[
        FlemingHarringtonWeight(0, 0),
        FlemingHarringtonWeight(0, 0.6),
        FlemingHarringtonWeight(0.8, 0.4),
    ],
    hazard_ratios=[1, 0.6],
    analysis_times=[8, 18, 32],
    active=[[True, False, False], [True, False, False], [True, True, True]],
)
result = maxcombo_power(
    information, upper_boundaries=[3.1, 2.6, 2.28],
    lower_boundaries=[-1.5, -0.3, 0.1],
)
print(information.drift)
print(result.alternative.upper, result.power, result.type1_error, result.design_type1_error)
```

## 得分、相关性与分析时间

- `FlemingHarringtonWeight(rho, gamma)` 在随访年龄上采用合并生存概率的 `rho` 次方与失败概率的 `gamma` 次方之积。两指数为零时是普通 log-rank。两个权重的乘积用在同一次随访年龄的交叉信息量计算中。
- `active` 为按分析期排列的布尔矩阵。每一行至少启用一个组件，省略时在每期使用全部权重。`mean_score`、`information` 与 `null_information` 按分析和组件排列。协方差矩阵取启用项，先按分析排序，期内保持原组件顺序。跨期协方差积分至较早分析时点。完全相同或线性依赖的权重可以形成有效的奇异协方差矩阵。
- `analysis_times` 指定日历时间，`event_targets` 指定备择假设下的累计预计事件目标。两者同时提供时每期选两种要求中较晚者。风险随受试者的随访时间变化，试验入组率随日历时间变化。两臂脱落可分别按随访期和分层指定。各层的得分和交叉信息量独立积分后相加。
- 备择假设按指定风险比计算，零假设将两臂事件风险设为按分配比例加权的共同风险，并沿用各臂的脱落率。默认为每个假设使用其对应的协方差。Z 的方向定义为正值有利于试验组，备择均值为负的得分均值除以得分标准差。 [加权 log-rank 风险与权重细节](group-sequential-weighted-logrank.md)

## 效能与停止规则

每期的疗效和无效边界都作用于该期启用组件的 **最大** Z。返回的 `upper`、`lower` 是逐期首次越界概率，`continuing` 是该期结束时仍可继续的概率。`power` 是备择假设下累计疗效概率，`type1_error` 是按实际停止规则计算的零假设累计疗效概率。

可传入固定疗效上界，也可通过 `alpha` 和 `spending="hsd"` 或 `"ldof"` 校准上界。默认的花费时间为各启用组件中最小的累计零假设信息分数，每个分数按该组件末次日历分析的预计信息标准化。可以用 `spending_fractions` 指定共同花费日程。无效下界可固定为有限值或负无穷，默认各期均不作无效停止。默认 `binding=False` 计算设计零假设概率时忽略无效界，`binding=True` 将无效停止纳入校准。`design_type1_error` 按该设计口径报告。

`futility_spending=FutilitySpending(.16, hypothesis="alternative", timing=[.4, 1])` 按备择假设校准首次无效越界概率。使用 `hypothesis="null"` 则在零假设下校准。可通过 `test_futility` 关闭指定期次，累计花费移至下一个启用期。若目标增量超过当前疗效界下剩余的概率质量，则无效界取等于疗效界。无独立时间时，备择使用其自身的信息分数，采用共同信息口径时使用该共同分数。 [R 花费函数入口](https://merck.github.io/gsDesign2/reference/gs_spending_combo.html)

`convention="gsdesign2"` 复现 1.2.0 中两种假设共用备择相关矩阵、用对应期和末期预计入组规模换算备择漂移的约定。Python 始终按分析期向对应的组件施加边界，并允许有限与负无穷下界混用。各期存在多个组件且旧版 R 计算依赖输入排列的设计，采用独立 R 矩计算和正态积分核验。 [gsDesign2 1.2.0 参考源码](https://github.com/Merck/gsDesign2/blob/v1.2.0/R/gs_power_combo.R)

多元正态积分的精度受组件相关、联合维度和极端概率影响。可以通过 `max_points` 增大积分预算，并以 `integration_tolerance` 调整目标容差。有限的前期无效边界通过容斥法处理，计算开销随这类前期的数量增加。权重的 `tau` 截断仍待验证。 [固定日历的样本量反算](group-sequential-maxcombo-design.md) · [观测数据的序贯检验](maxcombo-sequential.md)

## 本地验证

自动无效花费另用三个 R 风险集和多元正态积分案例，核对基于备择或零假设的首次无效概率、约束性和跳期。gsDesign2 1.2.0 的公开 `gs_power_combo` 将内部信息分数传给 `gs_spending_combo`，本机给定的 `timing` 未改变实际时钟。Python 使用从 R 读取的实际时钟复核公开入口的界值及概率。 [R 对照](../../validation/group_sequential_maxcombo/futility.R) · [参考输出](../../validation/group_sequential_maxcombo/futility-expected.json)

五个合成案例包括四个线性相关的 Fleming–Harrington 组件、早期普通 log-rank 与末期组合、风险交叉、分层且两臂各自脱落的事件触发计划，以及零效应。独立 R 参考通过分段积分验证两套得分协方差、入组和事件，并用 mvtnorm 验证逐期疗效、无效与继续概率。两个兼容案例额外调用 gsDesign2 1.2.0 的公开接口。使用其约定时，公开包的累计越界概率与 Python 的最大绝对差约为 `6.8e-4`。独立积分用于对照相同统计定义，概率绝对容差为 `3e-5`；近奇异四组件协方差案例使用 `1e-4` 以吸收不同 CPU/BLAS 构建的积分路径差异。 [R 参考脚本](../../validation/group_sequential_maxcombo/oracle.R) · [参考结果](../../validation/group_sequential_maxcombo/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_WLR_REFERENCE_LIB="$PWD/.r-lib/wlr-reference" \
  .venv/bin/python -m pytest -q -W error tests/test_group_sequential_maxcombo.py
```
