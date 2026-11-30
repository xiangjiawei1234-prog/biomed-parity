# 加权 log-rank 试验的无效界花费

`FutilitySpending` 用累计概率花费校准下界。它可传给 `weighted_logrank_power` 评估既定样本量，也可传给 `weighted_logrank_design` 按目标把握度反算入组与事件数。支持按备择假设花费 Type II 错误，或按零假设花费下尾错误。两种假设可以使用不同的信息量和相关结构。 [gsDesign2 花费边界](https://merck.github.io/gsDesign2/articles/usage-gs-spending-bound.html)

~~~python
from biomed_parity.group_sequential_spending import FutilitySpending
from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank_design import weighted_logrank_design

trial = SurvivalTrial(
    control_hazards=[.08], hazard_durations=[],
    accrual_rates=[20], accrual_durations=[12], allocation_ratio=1.,
)
plan = weighted_logrank_design(
    trial, analysis_times=[12, 18, 24], hazard_ratios=[.65],
    alpha=.025, beta=.15, spending="hsd",
    futility_spending=FutilitySpending(.15, spending="hsd", parameter=-2),
    test_futility=[False, True, True],
)
print(plan.sample_size, plan.event_targets, plan.operating_characteristics.lower_boundaries)
~~~

上下界各自可选 Hwang–Shih–DeCani、Lan–DeMets O’Brien–Fleming，或可调用的累计花费函数。自定义函数接收 `(budget, timing, parameter)`，返回同长度、非递减且位于零与预算之间的累计花费。可用 `efficacy_timing` 和 `FutilitySpending.timing` 单独指定上下界的花费时间。末期时间小于 1 时保留预算余量。`test_efficacy` 和 `test_futility` 控制各期是否启用相应边界，跳过的花费留至下一个启用期。也可用固定上界配合自动下界。 [gsDesign2 加权 log-rank 设计](https://merck.github.io/gsDesign2/reference/gs_design_wlr.html)

`binding=True` 在校准后续疗效界时扣除已越过无效界的零假设路径。下界花费始终基于所选假设下尚未越过任何边界的路径。返回的越界概率均应用实际的上下界。若指定样本量下的两种花费要求使下界超过上界，就在该期令两界相等，并以首次越界概率报告实际花费。

入组反算会在每个候选规模重新校准备择假设下的下界，直到累计疗效概率达到 `1 - beta`。例如下界总预算等于 `beta` 且末期两侧均启用时，最后一期的两界可在目标样本量处相接。返回人数和事件数为连续期望。

可为同一设计另行计算 [正态伤害界与停止概率](group-sequential-harm.md)。

本地核对 gsDesign2 1.2.0 的四组固定设计与一组延迟获益样本量反算，覆盖绑定和非绑定、两种下界花费假设、独立花费时间、跳过分析期与自定义幂函数。边界最大绝对差为 `2.38e-7`，首次越界和继续概率最大绝对差为 `6.75e-8`。目标把握度为 85% 的设计，入组率倍数最大绝对差为 `1.06e-7`，末期事件数差小于 `1e-5`。

~~~bash
R_LIBS_USER="$PWD/.r-lib" BIOMED_WLR_REFERENCE_LIB="$PWD/.r-lib/wlr-reference" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_group_sequential_futility_spending.py
~~~
