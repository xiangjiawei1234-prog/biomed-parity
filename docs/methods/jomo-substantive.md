# 与回归分析模型相容的联合插补

`impute_substantive_linear`、`impute_substantive_glm` 和 `impute_substantive_ordinal` 联合插补结局与缺失协变量。对应 R 入口为 `jomo.lm`、`jomo.glm` 和 `jomo.polr`。候选协变量的接受概率使用指定分析模型的结局似然，因此协变量的二次项、交互项和其他逐行变换会直接约束插补。 [jomo 方法文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.lm)

```python
import numpy as np

from biomed_parity.jomo_substantive import SubstantiveModelOptions, impute_substantive_linear

def design(covariates):
    exposure, treatment, adjustment = covariates.T
    return np.column_stack([
        np.ones(len(covariates)), exposure, treatment, exposure**2,
        adjustment, exposure * treatment,
    ])

result = impute_substantive_linear(
    outcome, covariates, design,
    category_levels={1: [0, 1]},
    options=SubstantiveModelOptions(burn_in=2500, thin=150),
    m=20,
    seed=46,
)
```

`design` 接收只读的完整协变量矩阵，也会收到需要更新的行子集。提供截距、交互项和其他变换时，每次调用都要生成相同顺序的列。协变量矩阵内可以包含供联合插补用的辅助变量，分析函数可只选所需的列。分类协变量使用声明的数值标签，最后一类为潜变量的基准。结果同时返回 `outcomes`、`covariates`、`coefficients` 和 `residual_variance`，所有字段的第一轴均为抽样序号。

协变量使用联合高斯模型。名义类别通过无界潜在正态模型表示。更新缺失协变量时，每轮在潜变量尺度逐坐标提出候选值，再同时用协变量模型及分析模型计算接受概率。更新分析参数后，按当前分析设计抽取缺失结局。高斯模型的残差方差先验默认取完整病例回归的残差方差，可用 `residual_prior_scale` 指定。`covariate_prior_scale` 用于所有协变量均连续时的逆 Wishart 更新。 [jomo 2.7-6 源包](https://cran.r-project.org/src/contrib/jomo_2.7-6.tar.gz)

`impute_substantive_glm(..., family="binomial")` 采用 `jomo.glm` 的 probit 链接，结局用 `0`、`1` 和 `NaN` 表示。候选协变量的接受概率用二元结局的边缘概率计算，分析系数用截断正态潜变量更新，`residual_variance` 固定为 1。`family="gaussian"` 选择与线性入口相同的模型。 [jomo.glm 方法文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.glm)

`impute_substantive_ordinal` 采用 `jomo.polr` 的序数 probit 模型。传入 `outcome_levels` 声明三个或更多结局等级的顺序，使用 `NaN` 表示缺失。序数设计省略截距，由有序阈值确定潜变量位置。`thresholds` 返回每次插补对应的阈值抽样，`residual_variance` 固定为 1。仅估计阈值时，设计函数可返回零列矩阵。 [jomo.polr 方法文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.polr)

## 高斯、二项与序数混合分析模型

`impute_substantive_mixed` 对应 `jomo.lmer` 的高斯分析模型，协变量模型采用共用残差协方差。传入每行的簇 ID，以及分析模型的固定效应设计和随机效应设计。随机设计可以使用有缺失的协变量，接受候选值时会同时更新两个设计。 [jomo.lmer 方法文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.lmer)

```python
from biomed_parity.jomo_substantive_mixed import SubstantiveMixedOptions, impute_substantive_mixed

def random_design(covariates):
    return np.column_stack([np.ones(len(covariates)), covariates[:, 0]])

result = impute_substantive_mixed(
    outcome, covariates, site, design, random_design,
    category_levels={1: [0, 1]},
    options=SubstantiveMixedOptions(burn_in=5000, thin=100),
    m=20,
    seed=46,
)
```

协变量联合模型和结局分析模型分别估计随机效应。协变量模型为每个潜在或连续协变量设一个簇随机截距。分析残差和随机效应协方差的先验尺度默认取完整病例 REML，可通过 `residual_prior_scale` 和 `substantive_random_prior_scale` 指定。协变量随机截距的先验尺度可用 `covariate_random_prior_scale` 指定。`random_effects` 的三个轴依次为抽样、按 `cluster_ids` 排列的簇和随机设计列。`random_covariance` 保存每次抽样的分析随机效应协方差矩阵。字符串和数值簇 ID 均可使用。 [多层分析模型相容插补方法](https://doi.org/10.1002/sim.9549)

缺失协变量的 Metropolis 更新交替使用局部随机游走和联合协变量模型的条件正态提议。后者的提议密度和联合协变量模型密度相消，接受概率由结局似然的比值决定。

在同一入口加入 `family="binomial"` 对应 `jomo.glmer` 的共用协方差路径。结局用 `0`、`1` 和 `NaN` 表示。分析模型使用 probit 链接，协变量候选值按二项结局的边缘概率验收。更新固定和随机效应时使用截断正态潜在结局，残差方差固定为 1。随机效应协方差的默认先验尺度遵循 R，取完整病例 logit 混合拟合的协方差。 [jomo.glmer 方法文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.glmer)

指定 `family="ordinal"` 并用 `outcome_levels` 声明三个或更多等级的顺序，对应 `jomo.clmm` 的共用协方差路径。固定设计省略截距，随机设计仍可包含簇随机截距和斜率。完整病例的序数 probit 混合模型提供初始固定系数、阈值与随机效应先验尺度。结果的 `thresholds` 保存逐次有序阈值。 [jomo.clmm 方法文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.clmm)

### 协变量的簇特异残差

设置 `SubstantiveMixedOptions(covariate_residual_covariance="random")` 为各簇估计独立的残差矩阵，并用层级逆 Wishart 先验在簇之间共享信息。`"fixed"` 与 `"random"` 调用相同的层级模型，遵循 R 2.7-6 分析模型相容入口的两个选项。`covariate_residual_covariance` 返回按 `cluster_ids` 排列的矩阵抽样，`covariate_residual_degrees` 返回层级自由度抽样。协变量矩阵含名义等级时，矩阵按输入列和各列潜变量顺序展开。`covariate_residual_df_start` 默认取一级协变量列数加 50，最低为潜变量展开后的维数。`covariate_residual_df_prior` 默认取同一初始值，对应 R 的 `a.prior`。

Python 默认贯穿整条链更新层级自由度。`restart_covariate_residual_df=True` 可复现 R 在烧入结束后及相邻保留抽样之间重新使用初始自由度的规则。高斯随机斜率参考数据含高、低两个簇内暴露方差组，并同时核对 CRAN 原版和保存自由度状态的隔离构建。 [簇特异残差 R 基准](../../validation/jomo_substantive_mixed/README.md#簇特异协变量残差)

Python 默认先从边缘分布更新自由度，再据此抽取尺度矩阵。`covariate_residual_scale_update="previous_df"` 可回放原版 R 先按旧自由度抽尺度的顺序。用于对照该顺序的二项长链出现了极端暴露抽样，合并蒙特卡洛标准误也随之增大。采用默认顺序与隔离 R 基准对照，含簇级风险的二项 23 项和序数 29 项预测及后验量均在 4 个合并蒙特卡洛标准误内。 [异质残差与簇级协变量基准](../../validation/jomo_substantive_mixed/README.md#簇级协变量与异质残差)

### 簇级协变量

用 `cluster_covariates` 提供按排序后簇 ID 排列的数据，每簇一行，缺失填 `NaN`。固定和随机设计收到的矩阵在原行级协变量之后附上对应簇的共享列。分析似然以整个簇的结果验收某个簇级候选值。联合协变量模型同时估计行级随机截距和簇级协变量的相关性。

返回的 `cluster_covariates` 保留抽样、簇和原协变量列三个轴。`cluster_category_levels` 可声明簇级名义列，索引相对于簇级矩阵。指定联合先验 `covariate_random_prior_scale` 时，按一级潜在协变量的随机截距、二级潜在协变量依次排列。二级固定系数更新默认采用 R `jomo2smcC` 的边缘方式，可用 `cluster_coefficient_update="conditional"` 选择给定一级随机效应的条件方式。 [簇级协变量基准](../../validation/jomo_substantive_mixed/cluster-covariates.R)

设置 `record_covariate_parameters=True` 后，`covariate_trace` 保存行级和簇级协变量模型系数、行级协变量的簇随机截距、联合随机协方差，以及两层连续值和名义潜变量的抽样。`covariate_residual_covariance` 也会保存共用残差矩阵。采样轴与完成数据一致。用 `thin=1` 可保留烧入后的逐轮轨迹。 [R MCMCchain 基准](../../validation/jomo_substantive_mixed/README.md#簇级协变量)

## Cox 比例风险分析模型

`impute_substantive_cox` 接收已观测的右删失随访时间和 `0` 或 `1` 事件指标，插补连续和名义协变量。Cox `design` 省略截距。候选协变量的接受概率纳入该行所在的全部风险集的部分似然变化。与 `jomo.coxph` 一样，系数随完成数据逐列更新。返回 `covariates`、`coefficients` 和 `partial_log_likelihood`，插补数据按输入行顺序返回。 [jomo.coxph 方法文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.coxph)

```python
from biomed_parity.jomo_substantive_cox import impute_substantive_cox

def cox_design(covariates):
    exposure, treatment, adjustment = covariates.T
    return np.column_stack([exposure, treatment, exposure**2, adjustment, exposure * treatment])

result = impute_substantive_cox(
    time, event, covariates, cox_design,
    category_levels={1: [0, 1]},
    options=SubstantiveModelOptions(burn_in=2500, thin=150),
    m=20,
    seed=46,
)
```

并列时间默认使用 Breslow 风险集，同一时刻的事件共享风险集。`ties="efron"` 在同一时刻的各分母中逐步扣除并列发生事件者的风险权重。`ties="jomo-2.7-6"` 按稳定输入顺序逐行更新并列风险集，复现原版约定。传入 `entry=` 时，可用 Breslow 或 Efron 风险集。每个事件仅纳入 `entry < event_time <= time` 的记录，完整病例初始化和协变量更新采用相同规则。 [Cox 参考与并列规则](../../validation/jomo_substantive_cox/README.md)

每人有多条起止记录时，用 `unit_index` 将记录映射至 `covariates` 中的零基行号。`record_covariates` 可包含完整观测的时变变量，设计函数收到基线变量和时变变量，可生成两者的交互。插补候选按人评估，接受后同步更新该人的全部记录。允许记录之间有空档，区间须互不重叠。结果按参与者输入顺序返回。缺失的时变轨迹和不完整生存结局仍待扩展。 [多记录 R 对照](../../validation/jomo_substantive_cox/README.md#时变协变量与共享基线插补)

## 本地对照

单层高斯、二项与序数基准分别包含 320、420 和 440 行。R 4.5.3 与 `jomo` 2.7-6 各生成 288 份插补，Python 各生成 336 份。各组模型均含缺失连续暴露的二次项，以及暴露与分类干预的交互项。每组核对 8 项插补预测矩及逐份重拟合结果。高斯另核对残差方差，序数另核对三个阈值。15、14 和 16 项指标分别在合并蒙特卡洛标准误的四倍内。 [高斯 R 脚本](../../validation/jomo_substantive/oracle.R) · [二项 R 脚本](../../validation/jomo_substantive/probit.R) · [序数 R 脚本](../../validation/jomo_substantive/ordinal.R)

高斯混合基准含 29 个簇和 390 行，将有缺失的暴露同时用于固定项和随机斜率。原版 R 与引入条件正态提议的隔离构建各运行六条链，各生成 1,440 份插补。Python 生成 288 份，核对 8 项预测矩和逐份混合模型重拟合所得的 10 项指标，并另行核对完整病例 REML 先验。 [混合模型 R 基准](../../validation/jomo_substantive_mixed/README.md)

二项混合基准含 32 个簇和 592 行，仍包括使用缺失暴露的随机斜率。R 各保留 480 份插补和后验参数抽样，Python 保留 384 份，核对 9 项预测矩、6 个固定系数和 3 个随机协方差分量的后验均值。 [二项混合 R 基准](../../validation/jomo_substantive_mixed/probit.R)

Cox 基准含 244 行，R 和 Python 分别保留 384 和 240 份插补，核对 7 项预测矩和逐份重拟合的 6 项统计量。 [Cox R 基准](../../validation/jomo_substantive_cox/oracle.R)

序数混合基准含四个结局等级、592 行和 32 个簇。R 各保留 480 份插补和后验参数抽样，Python 保留 384 份，核对 13 项预测矩、5 个固定系数、3 个阈值和 3 个随机协方差分量。高斯异质残差基准同样含 592 行和 32 个簇，两个 R 构建各保留 480 份插补，核对包括分组预测矩在内的 22 项统计量。 [序数混合 R 基准](../../validation/jomo_substantive_mixed/ordinal.R) · [异质混合 R 基准](../../validation/jomo_substantive_mixed/heterogeneous.R)

连续簇级协变量基准含 565 行和 42 个簇，其中 9 个簇的共享协变量整簇缺失。R 保留 480 份插补，Python 保留 288 份，核对 12 项预测矩和 11 项逐份重拟合量，覆盖一级暴露与簇级风险的交互。另一组数据同时插补连续和三类簇级协变量，另核对 19 项预测与重拟合量。 [连续簇级 R 基准](../../validation/jomo_substantive_mixed/cluster-covariates.R) · [名义簇级 R 基准](../../validation/jomo_substantive_mixed/cluster-nominal.R)

同一跨层设计还核对二项和四级序数 probit 的簇级缺失。两组分别比对 21 和 27 项预测与分析后验统计量。高斯组另核对 14 项协变量模型轨迹统计量。 [二项簇级 R 基准](../../validation/jomo_substantive_mixed/cluster-probit.R) · [序数簇级 R 基准](../../validation/jomo_substantive_mixed/cluster-ordinal.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_jomo_substantive*.py
```
