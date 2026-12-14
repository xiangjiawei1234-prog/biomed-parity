# gsDesign 生存试验样本量与分析时间

在比例风险假设下，`group_sequential_survival` 计算两臂生存试验的预期事件数、入组人数、固定分析样本量和组序贯分析时间。接口采用连续期望值，时间单位由使用者选择，同一设计的入组率、事件风险率、脱落风险率和时长应使用一致的单位。 [gsDesign 生存设计参考](https://keaven.github.io/gsDesign/reference/nSurv.html)

```python
from biomed_parity.group_sequential_survival import (
    SurvivalTrial,
    group_sequential_survival_design,
)

trial = SurvivalTrial(
    control_hazards=[0.12, 0.09],
    hazard_durations=[8],
    hazard_ratio=0.70,
    control_dropout=0.01,
    accrual_rates=[5, 15],
    accrual_durations=[4, 16],
    allocation_ratio=1.5,
)
design = group_sequential_survival_design(
    [0.4, 0.7, 1],
    trial=trial,
    minimum_followup=6,
    test_type=4,
)
print(design.event_targets)
print(design.analysis_times)
print(design.counts.total_enrollment)
print(design.upper_boundaries)
```

| Python 接口 | 对应 R 接口 | 结果 |
| --- | --- | --- |
| `SurvivalTrial` | `lambdaC`、`hr`、`hr0`、`eta`、`etaE`、`gamma`、`R`、`S`、`ratio` | 对照事件率、零假设与备择风险比、各臂脱落风险率、总入组率、分段时长和试验组与对照组的入组分配比。 |
| `expected_survival_events(trial, analysis_time)` | `eEvents`，以及共有脱落风险时的 `nEventsIA` | 指定分析时间在备择下各臂、各分层的预计入组人数和事件数。 |
| `survival_event_time(trial, target_events, max_time=...)` | `tEventsIA` | 由绝对目标事件数反求分析时间。可用最终事件数乘以信息分数来指定目标。 |
| `fixed_survival_design` | `nSurv` | 固定分析的预计人数、事件数、调整后的入组计划及功效。 |
| `group_sequential_survival_design` | `gsSurv` | 各期的信息分数、事件目标、分析时间、各臂预计人数及事件数、疗效、无效与伤害界。 |
| `integer_survival_design` | `toInteger(gsSurv(...))` | 整数事件目标、满足分配倍数的总入组数、更新后的分析日历和越界概率。 |

风险率和入组率矩阵按「分段 × 分层」组织。标量表示各段、各层共用同一风险率或入组率。一维序列逐段给出率，在现有分层间共享。风险分段基于入组后的随访时长，最后一段持续至所有分析时点。入组分段基于试验开始后的日历时长，到计划入组截止日结束。`SurvivalTrialCounts` 的各臂字段在单点预测中以一维分层数组返回，在组序贯设计中以「分析期次 × 分层」矩阵返回。`total_enrollment` 和 `total_events` 对分层及两臂求和。

## 样本量与日历时间

- `solve="accrual_rate"` 使用固定的研究时间和最短随访时间，按同一比例调整所有入组率。`beta=None` 计算现有计划的功效，可用于固定设计和单次分析的组序贯接口。
- `solve="accrual_duration"` 保持入组率和最短随访时间，调整入组截止日。较长的入组期沿用最后一段入组率，较短的入组期在相应时点截断计划。
- `solve="followup_duration"` 保持给定的入组率和入组时长，调整最终分析前的最短随访时间。

固定设计支持 `LachinFoulkes`、`Schoenfeld`、`Freedman` 和 `BernsteinLagakos` 方法。Lachin–Foulkes 与 Bernstein–Lagakos 根据各臂和分层的预计事件数估计零假设与备择下的信息量。Schoenfeld 和 Freedman 根据备择的总事件数及入组分配比缩放样本量，这两种方法要求零假设风险比为 1，Freedman 另限单分层。Lachin–Foulkes 的固定入组率时长求解采用 R 3.11.0 的合并分层信息公式。 [gsDesign 固定设计方法说明](https://keaven.github.io/gsDesign/articles/SurvivalOverview.html)

组序贯设计覆盖 1–4 型检验和下述 6、8 型监测。用参考固定设计及标准化 Z 效应所需的比例计算最终事件目标，再以预设信息分数计算各次的目标事件数。`fixed_design` 保留参考固定设计。求解组序贯随访时长时，参考固定设计采用组序贯的最终时间，入组率经固定设计校准。对称检验的把握度与 R 一样按备择方向的上界首次越界概率计算。`sided` 控制 `alpha / sided` 的单侧预算。 [组序贯边界](group-sequential.md) · [gsDesign 检验类型说明](https://keaven.github.io/gsDesign/reference/gsDesign.html)

### 6 型无效和 8 型伤害监测

- `test_type=6` 按零假设分配无效花费，用 `astar` 给出下尾概率预算。默认 `astar=1-alpha/sided`，此时调整各期无效花费，使最终分析的无效界和疗效界重合。
- `test_type=8` 使用 4 型疗效和无效界与日历，另按零假设的 `astar` 分配伤害预算，默认 0.10。每期伤害界受同一期无效界约束，未花费的预算延续到后续期。返回 `harm_boundaries`，可和无效界一同交给 `normal_harm_probabilities` 计算互斥的疗效、无效和伤害首次停止概率。默认用 Lan–DeMets Pocock 的 `harm_spending="ldpocock"`，也支持 `"hsd"` 与 `"ldof"`。 [伤害停止概率](group-sequential-harm.md)
- 通过 `binomial_spending_from_survival` 转换为整数事件计数界时，沿用 `astar` 及伤害花费设置。 [精确事件计数界](group-sequential-binomial-spending.md)

gsDesign 4.0.0 的六组公开 `gsSurv` 对照覆盖 6 型末期重合与固定零假设预算、8 型受限伤害花费、分层试验、入组速率反算、入组时长和随访时长。期中分析时间、预计事件数、Z 界和首次停止概率最大绝对差分别为 `7.05e-8`、`9.94e-7`、`1.00e-8` 和 `3.45e-9`。其中两个计划另调用 `toBinomialExact`，所有整数界一致。 [R 对照脚本](../../validation/group_sequential_survival_multistop/oracle.R) · [参考输出](../../validation/group_sequential_survival_multistop/expected.json)

对每个分析时点，将入组分段转换为随访年龄，并和事件及脱落风险的分段一起确定积分区间。在每一段中积分各臂事件累计发生率乘以入组率。通过 Brent 法从预计累计事件数反求各次分析的时间。两臂始终分别使用各自的脱落风险率。R gsDesign 3.11.0 的 `nEventsIA` 对两臂均采用对照组脱落风险，因此给定不同脱落率时，备择试验组的期中预计事件数及期中分析时间可能与 `gsSurv` 不同。此时按臂调用 R `eEvents` 校验。 [gsDesign 日历事件函数](https://keaven.github.io/gsDesign/reference/nSurv.html)

## 整数事件目标和入组日历

```python
from biomed_parity.group_sequential_survival import group_sequential_survival_design, integer_survival_design

continuous = group_sequential_survival_design([0.36, 0.72, 1.0])
rounded = integer_survival_design(continuous, enrollment_multiple=2)
```

默认向上取整末期事件目标，距整数不超过 0.01 时取该整数。`round_up_final=False` 取最近整数。期中目标随末期事件数重新计算，并确保各期目标均为正整数且严格递增。总入组数取原日历内可达到末期目标的最小分配倍数，允许相差 0.01 个预计事件。整数分配比 `r:1` 默认使用 `r+1` 的倍数，`enrollment_multiple` 可指定如 `3:2` 所需的倍数 5。整个入组日历的各段速率按同一倍数缩放。 [gsDesign 取整说明](https://keaven.github.io/gsDesign/reference/toInteger.html)

随机入组和事件时间的期中预测仍以期望计数表示。末期时间沿用原计划，期中时间按更新后的信息分数和末期预计事件数反算。`power` 依据新事件日程、Z 界和原计划的每事件备择漂移计算。

四个 gsDesign 3.11.0 对照覆盖 2:1 分期入组、4 型非约束无效边界、6 型整数就近取整和指定分配倍数的单次分析。比对各期事件目标、分析时间、预计入组和事件数、Z 界及实际上界越界概率。 [用例](../../validation/group_sequential_survival_integer/cases.json) · [R 脚本](../../validation/group_sequential_survival_integer/oracle.R) · [参考结果](../../validation/group_sequential_survival_integer/expected.json)

若已有实际事件数和当前在险者随访年龄，可用[期中事件预测与样本量重估](group-sequential-reassessment.md)更新分析时间。

## 本地验证

```bash
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q \
    tests/test_group_sequential_survival.py tests/test_group_sequential_survival_integer.py
R_LIBS_USER="$PWD/.r-lib" .venv/bin/python validation/group_sequential_survival/verify.py
BIOMED_GSDESIGN_REFERENCE_LIB="$PWD/.r-lib/gsdesign-reference" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q tests/test_group_sequential_survival_multistop.py
```

用 R 4.5.3 和 gsDesign 3.11.0 比较 15 个合成案例。覆盖多段入组与随访风险、分层、非等比例分配、各臂独立脱落、不同固定设计方法、四种组序贯检验、三种求解目标和单次分析。固定设计与日历投影使用绝对容差 `1e-8` 和相对容差 `1e-10`。组序贯设计的时长绝对容差为 `3e-5` 个时间单位，其他数值采用绝对容差 `7e-7` 和相对容差 `5e-7`，涵盖两种边界积分算法的差异。纯 Python 测试还检查常风险解析公式、近零事件率和反算的时间。
