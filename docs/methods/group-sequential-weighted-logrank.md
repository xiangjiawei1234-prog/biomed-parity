# 非比例风险下的加权 log-rank 组序贯设计

`group_sequential_weighted_logrank` 根据预设入组和随访计划，计算试验各期的预计事件数、加权 log-rank 得分矩、信息量和首次越界概率。可用于比较延迟效应、风险交叉与比例风险下的分析计划。主接口对应 gsDesign2 的 `gs_info_wlr` 和 `gs_power_wlr` 渐近方法。 [得分矩与信息量](https://merck.github.io/gsDesign2/reference/gs_info_wlr.html) · [组序贯把握度](https://merck.github.io/gsDesign2/reference/gs_power_wlr.html)

```python
from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import (
    FlemingHarringtonWeight,
    weighted_logrank_information,
    weighted_logrank_power,
)

trial = SurvivalTrial(
    control_hazards=[0.055, 0.063],
    hazard_durations=[5],
    control_dropout=0.005,
    accrual_rates=[10, 15],
    accrual_durations=[3, 6],
)
information = weighted_logrank_information(
    trial,
    hazard_ratios=[1, 0.58],
    event_targets=[13, 26, 44],
    weight=FlemingHarringtonWeight(survival_power=0, failure_power=1),
)
operating = weighted_logrank_power(information, information_scale="alternative")
print(information.analysis_times, information.counts.total_events)
print(operating.upper_boundaries, operating.power, operating.type1_error)
```

## 日历计划与得分矩

沿用 [`SurvivalTrial`](group-sequential-survival.md) 的时间和数组规范。风险矩阵按「随访分段 × 分层」排列，最后一段风险延伸至各次分析。入组率按「日历分段 × 分层」排列，于计划入组截止日停止。`hazard_ratios` 按随访分段指定试验组与对照组的事件风险比。两臂脱落风险可以随随访分段和分层各自变化。`event_targets` 使用备择情形的累计预计事件数，若还指定 `analysis_times`，对每次分析取时间下限与事件目标投影时间两者中的较晚值。

各层分别计算两臂风险集的比例，并对分段入组和随访的事件强度进行积分。权重使用相应假设下的合并生存曲线，按入组分配比例加权。脱落影响在险人数。零假设下两臂采用同一套分配加权事件风险，各自沿用原有脱落风险。得分均值与信息量跨层求和。

| 输入或结果 | 含义 |
| --- | --- |
| `weight="logrank"` | 单位权重。 |
| `FlemingHarringtonWeight(survival_power, failure_power)` | 合并生存概率与失败概率的幂乘积，对应 R 的 `rho`、`gamma`。 |
| `ModestLogrankWeight(maximum, truncation_age)` | 合并生存概率倒数，上限为 `maximum`，随访年龄可截于 `truncation_age`。 |
| `counts` | 各次分析在备择下的两臂、各分层预计入组人数和事件数。 |
| `mean_score`、`delta` | 预期得分总量及按全计划入组人数标准化的均值。 |
| `sigma2`、`theta` | 备择下的信息量除以该次的已入组人数，以及 `-delta / sigma2`。 |
| `information`、`null_information` | 备择与零假设下的加权得分信息量。 |
| `average_hazard_ratio` | 按等分配的风险集权重计算的平均风险比，沿用参考包定义。 |

## 越界概率

`information_scale="null"` 默认在两个假设下都采用零假设信息量，对应 R 的 `h0_info`。`"alternative"` 在两个假设下采用备择信息量，对应 `h1_info`。`"separate"` 在各个假设下分别采用各自的信息量计算时间相关和标准化 Z 统计量，各期采用同一组 Z 边界。gsDesign2 1.2.0 的 `h0_h1_info` 在第一期以零假设信息量换算备择边界，随后按备择信息量积分。采用两套信息量时，Python 统一以各假设自己的信息量处理每期边界。 [gsDesign2 概率递推源码](https://github.com/Merck/gsDesign2/blob/v1.2.0/R/gs_power_npe.R)

可以直接传入 `upper_boundaries` 和 `lower_boundaries`。省略上界时，根据零假设信息分数校准单侧 α，提供 `hsd` 与 `ldof`。省略下界时，各期下界为负无穷。默认 `binding=False`，校准上界时忽略下界。`binding=True` 将前期在下界停止的概率纳入校准。返回的 `null`、`alternative` 始终应用传入的两个边界，分别报告每期上界、下界首次越界与继续概率。`power` 与 `type1_error` 分别表示备择与零假设下，按实际停止规则发生上界越界的概率。

可以从目标把握度反算入组规模与预计事件数，也可用累计花费自动校准无效性边界。多组权重的联合检验见 MaxCombo。R 的 `event_driven` 和 `generalized_schoenfeld` 近似仍待核对。 [样本量反算](group-sequential-weighted-logrank-design.md) · [无效界花费](group-sequential-futility-spending.md) · [MaxCombo](group-sequential-maxcombo.md)

## 本地验证

```bash
.venv/bin/python -m pytest -q tests/test_group_sequential_weighted_logrank.py
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_WLR_REFERENCE_LIB="$PWD/.r-lib/wlr-reference" \
  .venv/bin/python -m pytest -q tests/test_group_sequential_weighted_logrank.py
```

使用五个合成案例验证延迟效应、按事件与日历时间触发、风险交叉、封顶权重和两臂随时间变化的脱落。独立参考使用 R 4.5.3 的分段 `integrate` 和 mvtnorm 1.4.2 的确定性正态积分。测试对得分矩要求相对容差 `2e-9` 和绝对容差 `1e-10`，对 Z 边界及累计越界概率要求绝对容差 `2e-7` 和 `5e-8`。

四个共同脱落风险案例另与 gsDesign2 1.2.0 和 npsurvSS 1.1.0 交叉核对。gsDesign2 的均值与方差对整个随访区间执行积分，Python 按风险与入组转折点分段，另对事件目标时间进行独立求解。参考包与分段积分的最大 `delta` 差约为 `2.47e-6`，最大 `theta` 差约为 `1.64e-3`。给两边输入相同的得分矩时，直接比较边界和概率，绝对容差分别为 `2e-5` 和 `6e-6`。各层信息可加性通过分层拟合验证，两臂独立脱落通过分段 R 积分验证。此版本 gsDesign2 的加权得分矩以单层和首段脱落率构造风险模型。 [gsDesign2 加权信息量源码](https://github.com/Merck/gsDesign2/blob/v1.2.0/R/gs_info_wlr.R)

参考数据保存在 `validation/group_sequential_weighted_logrank/expected.json`。运行 `oracle.R` 并传入同目录 `cases.json` 的路径，即可根据当前的 R 包版本重新生成参考数据。
