# 多结局 Meta 分析的随机效应协方差

`meta_multivariate` 拟合 `metafor::rma.mv(random = ~ outcome | study)` 对应的多结局随机效应项。每项研究有一个结局随机效应向量，其协方差为待估计的 `G`，该向量在研究间独立。同一研究重复报告某个结局时，对应行共享同一随机效应。实际报告的结局可以因研究而异。已知抽样方差或协方差 `V` 由调用方提供。边际协方差在 `V` 上加上与每行研究和结局相匹配的 `G` 元素，并叠加可选的其他随机效应项。 [metafor 多变量模型](https://wviechtb.github.io/metafor/reference/rma.mv.html)

## 接口

```python
import numpy as np
from biomed_parity.meta_multivariate import meta_multivariate

result = meta_multivariate(
    [0.15, 0.35, 0.95, 1.10, 0.30, 0.81, -0.20, 0.22, 0.64, 1.02, 0.08, -0.25],
    np.full(12, 0.04),
    studies=np.repeat(np.arange(6), 2),
    outcomes=["baseline", "followup"] * 6,
    outcome_levels=["baseline", "followup"],
    moderators=np.tile([0, 1], 6),
    structure="UN",
)
print(result.fit.coefficients, result.random_covariance)
```

| `structure` | `G` 的参数 |
| --- | --- |
| `UN` | 各结局各有方差，每对结局的相关可独立变化 |
| `CS` | 共同方差和共同的非对角相关 |
| `HCS` | 各结局各有方差，共同的非对角相关 |
| `ID` | 共同方差，结局随机效应独立 |
| `DIAG` | 各结局各有方差，结局随机效应独立 |
| `AR` | 共同方差，滞后 `d` 的相关为 `ρ**d` |
| `HAR` | 各结局各有方差，滞后 `d` 的相关为 `ρ**d` |
| `CAR` | 共同方差，相关随实际时点距离指数衰减 |

结局默认按首次出现顺序排列。对等间距时点用 `outcome_levels` 指定 `AR` 或 `HAR` 的时点顺序。`CAR` 的结局标签为数值时点，相关按两时点的绝对差计算。`UN` 在全自由拟合时用下三角矩阵参数化 `G`。复合对称结构的相关下限为 `-1/(J-1)`，其中 `J` 为结局数。估计后通过广义最小二乘计算固定效应。`result.fit` 提供系数、系数协方差、Wald 区间、异质性与联合检验、对数似然及边际协方差。`result.random_covariance` 和 `result.random_correlation` 按 `outcome_levels` 返回。方差为零时，对应的相关系数为 NaN。

`method` 接受 `REML` 或 `ML`。`test` 支持正态 Wald、t、Knapp–Hartung 和带下限的调整。`dfs="contain"` 检查每一列设计在研究、研究内结局及额外随机截距分组内的变化。多层预测和影响诊断接口可接收 `result.fit`。删除诊断默认重估协方差，`reestimate=False` 沿用原拟合的协方差。 [影响诊断](meta-influence.md)

`random_intercepts` 可加入按中心、地区或其他分组变化的独立随机截距。`covariance_components` 可传入其他已知半正定协方差核，每项各有非负方差倍数。用 `fixed_variances` 固定指定名称的额外项方差，其余额外项方差和 `G` 联合估计。额外项方差从 `result.fit.variance_components` 读取。新设计的总异质性随行变化时，传入 `heterogeneity`，包括相应的 `G` 对角元素及额外项贡献。

## 联合拟合与固定参数

`meta_multivariate_terms` 接受名称到 `MetaOutcomeTerm` 的映射。每项可使用自己的分组、结局顺序和协方差结构，同一行的不同随机效应贡献相加。每项的结局协方差和相关矩阵分别由 `random_covariances` 和 `random_correlations` 按名称返回。两个结局项对应 R 的 `tau2/rho` 与 `gamma2/phi`。 [metafor 模型与固定参数](https://wviechtb.github.io/metafor/reference/rma.mv.html#fixing-variancecorrelation-components)

用 `variances` 和 `correlations` 固定项内参数，可在 `meta_multivariate` 或 `MetaOutcomeTerm` 中指定。`None` 和 `NaN` 条目由模型估计。共享方差或共享相关各用一个值，异质方差按结局顺序输入。对 `CAR`，固定的相关是相距一个原始时间单位的相关。`UN` 的相关向量按下三角逐列输入，四结局时顺序为 `21, 31, 41, 32, 42, 43`。部分固定的 `UN` 在估计自由参数时对相关矩阵施加半正定约束。求解会保留固定秩亏子矩阵所隐含的线性关系，并填入由已知相关唯一决定的条目。零方差结局的相关结果为 NaN。

```python
import numpy as np
from biomed_parity.meta_multivariate import MetaOutcomeTerm, meta_multivariate_terms

study = np.repeat(np.arange(6), 2)
visit = np.tile([0, 1], 6)
center = (study + visit) % 3
result = meta_multivariate_terms(
    [0.15, 0.35, 0.95, 1.10, 0.30, 0.81, -0.20, 0.22, 0.64, 1.02, 0.08, -0.25],
    np.full(12, 0.04),
    {
        "study": MetaOutcomeTerm(study, visit, "UN", variances=[0.12, None], correlations=0.35),
        "center": MetaOutcomeTerm(center, visit, "CS", variances=0.04),
    },
    moderators=visit,
)
print(result.random_covariances)
```

## 剖面似然区间

两种拟合接口均可设置 `profile=True`，按 `confidence_level` 计算待估方差和相关的似然比区间。每次固定一个目标参数，并在原模型约束下重新拟合所有其余自由协方差参数。固定参数和拟合时未定义的相关会从自动选择中跳过。达到参数域边界时，端点可为零、相关边界或无穷大。相关的数值搜索从拟合值向两侧寻找越过似然比临界值的位置。 [metafor 区间说明](https://wviechtb.github.io/metafor/reference/confint.rma.html)

可用 `profile={"study": [("correlation", 0)], "center": [("variance", 0)]}` 选择多个项中的参数。单个协方差项入口使用 `profile=[("correlation", 0)]`。索引从零开始，与固定参数向量的顺序相同。`parameter_intervals` 的每条结果含 `estimate`、`lower` 和 `upper`。多项回归按项名再按 `(类型, 索引)` 读取。额外随机截距及已知协方差核的区间通过 `fit.variance_intervals` 读取，定向选择时其索引为零。`CAR` 的估计值和区间使用一个原始时间单位的相关。

## 联合拟合结局项与连续随机斜率

通过 `meta_multivariate_terms(..., random_slopes={"center": MetaRandomSlopeTerm(center, dose)})` 在同一模型中添加按中心分组的随机截距和剂量斜率。结局项、斜率项及其他随机效应共享同一条似然，原有部分固定参数、整块固定的斜率协方差、定向剖面区间和删除重估均可使用。估计的矩阵与区间按项名读取。结局矩阵沿用结局顺序，斜率矩阵与区间沿用随机设计的原始单位。 [随机斜率](meta-random-slopes.md) · [metafor 联合结构](https://wviechtb.github.io/metafor/reference/rma.mv.html)

在同一个入口传入 `spatial_terms` 可纳入一个或多个按距离构造的随机效应。空间参数与结局协方差、斜率及截距一起估计，并可同时请求不同类型参数的剖面区间。 [混合空间项](meta-spatial.md#混合空间项)

`variance_groups` 可把附加的随机截距和已知协方差核约束为共用一个方差。要在混合模型中选择该方差的区间，使用原项名和 `("variance", 0)`。 [共享方差](meta-multilevel.md#共享方差)

## 结局方差和相关的等值约束

在 `MetaOutcomeTerm` 中传入 `variance_groups=["paired", "paired", None]`，前两个结局共用一个方差，第三个结局单独估计。单项入口 `meta_multivariate` 使用 `outcome_variance_labels`。同组多个固定值按均值约束整组。剖面区间固定整组方差，删除某个结局后仍可从同组保留结局估计共享方差。无结构模型同时约束相关矩阵为半正定。 [metafor `vccon` 源码](https://github.com/cran/metafor/blob/5.2-1/R/rma.mv.r)

`UN` 的 `correlation_groups` 与 `correlations` 使用同一顺序。三个结局的标签 `["shared", "shared", None]` 令第一结局与另两个结局的相关系数相同。单项入口使用 `outcome_correlation_labels`。共享相关也支持固定值传播、剖面区间及删除重估。求解时将共享关系纳入半正定补全，无法补全的约束会报错。

## 删除重估

`meta_influence(result.fit, cluster=cluster)` 对每个删除单元重新拟合结局项和其他自由方差。`deleted_parameters` 按名称返回矩阵，第一轴为删除顺序，后两轴沿用原始结局顺序。删除后消失的结局可使其独立方差归零。离散自回归保留原结局间隔。保留数据只含偶数滞后时，沿用原拟合的相关符号。完全固定的协方差可直接用于条件诊断。 [影响诊断](meta-influence.md)

## 验证与范围

R 4.5.3、metafor 5.0-1 的十二组人工场景覆盖八种结构、两种似然、缺结局、同研究同结局重复汇报、已知非对角 `V`、负自相关、非等间隔时点、包含性自由度及可估计或固定的额外随机截距。对照包括 `G`、系数与系数协方差、置信区间、联合统计量和似然。核对中 `G` 最大绝对偏差低于 `2.3e-6`，对数似然最大绝对偏差低于 `1.5e-10`。单结局特例另与原生随机截距拟合比较。 [对照用例](../../validation/meta_multivariate/cases.json) · [R 参考脚本](../../validation/meta_multivariate/oracle.R) · [参考输出](../../validation/meta_multivariate/expected.json)

另有六组使用 metafor 5.2-1 的交叉双项对照，覆盖 `UN/HAR`、`CS/CAR` 与 `ID/DIAG`，包括联合估计、部分固定和全部固定。核对两项协方差、边际协方差元素、Wald 推断和对数似然。在本机主要环境中，协方差最大绝对偏差约为 `1.7e-6`，对数似然低于 `1e-10`。Python 单元测试另核对四结局相关输入顺序、秩亏补全、完全相关和不相容约束。 [用例](../../validation/meta_multivariate_terms/cases.json) · [R 脚本](../../validation/meta_multivariate_terms/oracle.R) · [参考结果](../../validation/meta_multivariate_terms/expected.json)

三组双项模型核对六个 90% 剖面似然区间，覆盖共同方差、不等间隔相关、部分固定的无结构相关及异质方差。本机与 `confint.rma.mv` 的区间端点最大绝对差约为 `2.0e-8`。另核对方差零边界、额外方差分量以及有两个分离置信区域的相关参数。 [参数选择](../../validation/meta_multivariate_terms/profile-targets.json) · [R 区间结果](../../validation/meta_multivariate_terms/profile-expected.json)

三组双项模型还核对了十次删除，包括删除研究批次、完整结局和完整随访时点。删除完整结局时，使用保留结局上相应的原有约束重新拟合 R 参考，再将协方差扩回原维度。该构造保留原有的固定相关。 [删除范围](../../validation/meta_multivariate_terms/influence-targets.json) · [R 删除结果](../../validation/meta_multivariate_terms/influence-expected.json)

结局项与随机斜率的三组联合模型覆盖 `UN/GDIAG`、部分固定的 `UN/GEN` 和已知斜率协方差下的 `HCS`。本机与 metafor 5.2-1 的拟合协方差最大绝对差约为 `4.9e-6`，对数似然约为 `1.3e-10`。另核对一个斜率方差区间和四次联合删除重估。 [用例](../../validation/meta_outcomes_and_slopes/cases.json) · [R 脚本](../../validation/meta_outcomes_and_slopes/oracle.R) · [参考结果](../../validation/meta_outcomes_and_slopes/expected.json)

三个等值方差场景与 metafor 5.2-1 对照，覆盖 `DIAG`、`UN`、固定值传播、90% 剖面区间及三次整结局删除。固定值传播的 `UN` 参考输出少计了一个自由参数，Python 按实际估计维度计数，其拟合系数、协方差及似然均经过对照。 [R 脚本](../../validation/meta_outcome_variance_groups/oracle.R) · [参考结果](../../validation/meta_outcome_variance_groups/expected.json)

另两个 `UN` 场景核对方差与相关同时共享、固定相关传播、一个相关区间和四次联合删除。 [R 脚本](../../validation/meta_outcome_variance_groups/oracle.R) · [参考结果](../../validation/meta_outcome_variance_groups/expected.json)

估计参数无法识别时会报错，包括无结构模型缺少可用于识别相关的结局对、待估离散自回归的有效观测只有偶数滞后，以及无结构结局项与同分组的自由随机截距重合。

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error \
    tests/test_meta_multivariate.py tests/test_meta_multivariate_terms.py \
    tests/test_meta_outcomes_and_slopes.py tests/test_meta_outcome_variance_groups.py
```

## 稀疏多结局模型

`meta_multivariate` 和 `meta_multivariate_terms` 接受 `sparse=True`，也可通过 SciPy 稀疏抽样协方差或已知核自动启用。每个研究内部的效应量对按结局编号映射到随机效应协方差的下三角。不同研究的结构化随机效应不形成跨研究配对。其他交叉随机项和已知抽样协方差仍能产生跨研究关联。

返回的结局协方差、相关矩阵和回归系数协方差保留小型数组，拟合对象的 `marginal_covariance` 按效应量排列，使用稀疏存储。联合模型可包含多个结局项、随机斜率和共享方差的标量核。剖面区间与删除重拟合继续使用原模型的稀疏表示。

验证包括 R 固定案例的单项拟合、联合拟合、随机斜率与结局组合、区间及删除诊断。另有 4,000 项研究、每项 3 个结局的平衡设计，按样本协方差扣除已知抽样方差独立核对 REML 估计。该例的 12,000 阶边际矩阵有 36,000 个非零元素。
