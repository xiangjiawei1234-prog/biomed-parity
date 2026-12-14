# MaxCombo 分析时点和样本量反算

`maxcombo_design` 根据指定的分析时间、Fleming–Harrington 组件和目标把握度，反算所需的共同入组率倍数。各入组期与各分层的入组率乘同一个倍数，风险、脱落率、分配比例和分析时间沿用设计输入。返回末期预计入组人数、各分析期累计事件数、缩放后的入组计划及零假设和备择下的逐期越界概率。 [gsDesign2 样本量入口](https://merck.github.io/gsDesign2/reference/gs_design_combo.html) · [MaxCombo 得分与越界概率](group-sequential-maxcombo.md)

```python
from biomed_parity.group_sequential_maxcombo_design import maxcombo_design
from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import FlemingHarringtonWeight

trial = SurvivalTrial(
    control_hazards=[0.046, 0.060],
    hazard_durations=[4],
    control_dropout=0.003,
    accrual_durations=[5, 7],
    accrual_rates=[25, 38],
)
result = maxcombo_design(
    trial, [FlemingHarringtonWeight(0, 0), FlemingHarringtonWeight(0, 0.6)],
    hazard_ratios=[1, 0.60], analysis_times=[8, 18, 32],
    active=[[True, False], [True, False], [True, True]],
    upper_boundaries=[3.1, 2.6, 2.28], lower_boundaries=[-1.5, -0.3, 0.1],
    beta=0.15,
)
print(result.sample_size, result.event_targets, result.power)
print(result.trial.accrual_rates)
```

## 按预计进度安排分析

固定日历之外，`maxcombo_design` 可按两种进度安排期中分析。只给末次日期时，例如 `analysis_times=[26]`，程序在该日期前求解期中时点。给出各期日期时，例如 `analysis_times=[14, 26]`，第一期最早在第 14 个月进行。两种进度参数互斥，分数须严格递增并以 1 结束。

- `information_fractions=[.45, 1]` 要求所有曾启用的组件均达到各自末期零假设信息量的 45%。只在后期启用的组件也计入，始终停用的组件不计入。
- `event_fractions=[.45, 1]` 按备择下预计累计事件数与末期预计事件数的比值排期。`spending_fractions` 单独控制花费，不能据此改变日期。

[独立 R 计算](../../validation/group_sequential_maxcombo_design/timing.R) 分别对每个组件求根，再取最晚日期。两期试验每月入组 15 人，持续 12 个月，风险比由 1.15 降至 0.56。达到 45% 预计事件数需 12.0012 个月，普通 log-rank 达到 45% 信息量需 12.0793 个月，同时考虑 FH(0,1) 后需 17.8549 个月。共同缩放入组率会保留这些比例，因此反算样本量与按批取整时沿用该日历。这里使用计划参数，尚未纳入实际期中观察值。

## 日历与求解

- `analysis_times` 是固定、严格递增的日历时点。`active` 按分析期指定参与最大 Z 统计量的组件。可传入固定疗效边界，或用 Hwang–Shih–DeCani 或 Lan–DeMets O’Brien–Fleming 花费校准上界。无效边界固定，`binding` 决定无效停止是否纳入零假设边界校准。
- 得分的均值和协方差与入组量成比例，标准化备择均值与入组量的平方根成比例。用固定的观察期和边界求解累计疗效概率达到 `1 - beta` 的最小入组倍数。至少一项受监测的漂移须为正。支持同一期不同组件的漂移符号相反，也支持各期之间变号。两条停止边界均为无穷且方向相反的期次可完全跳过。
- `sample_size` 是末次分析时已入组的人数。末次分析早于入组结束时，`information.planned_enrollment` 仍表示全计划入组量。分层、分段与两臂脱落的相对结构保留。可在 `information` 查看同一方案的逐期计数和得分矩。
- 默认 `convention="separate"` 使用两种假设各自的得分协方差。`convention="gsdesign2"` 使用 gsDesign2 1.2.0 的共享相关及早期漂移换算。
- `enrollment_multiple` 要求末次分析前的总入组量为指定的分配倍数。`planned_enrollment` 给出选定的整数方案。固定边界且漂移变号时直接检查整数格点。用相同的固定日历重新预测事件、得分协方差及越界概率。

`FutilitySpending(..., hypothesis="null")` 可以在入组反算中自动校准无效界。固定日历下，共同入组倍数保留零假设的相关矩阵和花费分数，所得边界可以直接用于搜索。备择假设花费时，每个候选规模都更新备择均值和无效界。若采用约束性无效停止且未预先指定疗效界，后续疗效界同步重算。末期无效判断不改变此前的疗效越界概率，搜索时省略此项，返回结果时按最终规模完整计算。 [把握度与无效花费](group-sequential-maxcombo.md#效能与停止规则)

漂移变号的搜索利用固定边界下疗效概率对各得分均值的单调性。对每段入组规模分别提高所有组件的均值到各自可能最大值，用最大统计量的越界概率估计该段可达到的上界。连续搜索及可行性判定的精度取决于多元正态积分的 `integration_tolerance` 和 `max_points`。目标非常接近峰值时，可以收紧容差并增加积分点数。

## 本地验证

两组整数方案覆盖分层入组和末次分析仍在招募的情形。R 分别计算所选入组量和少一个倍数的把握度。 [整数倍数](../../validation/group_sequential_maxcombo_design/integer-targets.json) · [R 参考结果](../../validation/group_sequential_maxcombo_design/integer-expected.json)

三组混合符号漂移采用独立 R 联合正态积分，覆盖不同期次启用不同权重、每期监测两个组件和同一期组件反向。首例在入组倍数约 1.366 首次达到 90% 把握度，在约 3.877 回落至 90%。最小可行的 10 人倍数为 250 人，指定 900 人倍数时无解。 [R 核对](../../validation/group_sequential_maxcombo_design/mixed-drift.R) · [参考结果](../../validation/group_sequential_maxcombo_design/mixed-drift-expected.json)

独立 R 分段积分、联合正态越界和数值求根覆盖四组人工设计。包含四组件线性相关、早期普通 log-rank 与末期组合、分层脱落及有约束无效停止、末次分析早于入组结束。与独立参考相比，本机末期预计样本量最大绝对差约为 `1.5e-4` 人，逐期概率最大差约为 `7.4e-6`。另用 gsDesign2 1.2.0 的 `gs_design_combo` 核对两组在预计入组结束后完成的固定边界设计，样本量差小于 `0.09` 人，累计越界概率差小于 `5.9e-4`。 [R 验证脚本](../../validation/group_sequential_maxcombo_design/oracle.R) · [参考结果](../../validation/group_sequential_maxcombo_design/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_WLR_REFERENCE_LIB="$PWD/.r-lib/wlr-reference" \
  .venv/bin/python -m pytest -q -W error tests/test_group_sequential_maxcombo_design.py
```

## 随规模变化的无效界

`FutilitySpending(.16, hypothesis="alternative", parameter=-1, timing=[.4, 1])` 可传给两期设计。程序按入组倍数的平方根调整均值，扩大搜索区间直至目标被夹住，再求根。整批设计先把该根对应的规模向上取整，再重新计算实际把握度和上下界。与固定边界路径不同，若动态设计存在多个根或局部峰值，此算法不能保证全局最小规模。应复核返回的把握度。

在每期启用不同组件的独立 R 对照中，目标把握度 70%，非约束性和约束性方案的连续入组倍数分别约为 1.41003 和 1.39084，按 10 人一批均需 260 人。另在早期不利、后期有利的单组件方案中以一维条件正态积分独立核对。早期尚未完成入组时，MaxCombo 默认用标准化得分，加权 log-rank 的备择均值另含当期入组占计划入组的比例，参考计算分别处理。[R 对照](../../validation/group_sequential_maxcombo/futility.R)

## 有入组上限时验证最小人数

同时指定 `enrollment_multiple=110, max_enrollment=440`，程序依次为 110、220、330 和 440 人重算信息量、边界和把握度，返回首个达到目标的方案。如果所有允许的批次都未达标，抛出 `ValueError`。上限包含端点，末尾不足一批的人数不计入候选。计算成本随批次数增加，最小性只适用于指定批次和数值积分精度。

早期不利、后期有利的两期方案在 70% 目标下需要 440 人。另用单组件 MaxCombo 进行数值压力测试，将目标降至 1%，并反转效应方向。独立 R 积分验证了 10 到 500 人之间的 50 个批次。10 人时已达标，20 至 280 人均未达标，290 人时再次达标。若要求每批 20 人，首个可行人数为 300。[复现脚本](../../validation/group_sequential_maxcombo/futility.R)
