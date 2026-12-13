# 相关效应量的多层 Meta 回归

`biomed_parity.meta_multilevel.meta_multilevel` 接收效应量及已知抽样协方差，拟合广义最小二乘模型。通过命名随机截距指定研究、终点或中心等随机分组。可以拟合交叉分组，也可以用联合标签表示嵌套分组。该方法的对应 R 入口为 `metafor::rma.mv`。 [metafor 多层模型手册](https://wviechtb.github.io/metafor/reference/rma.mv.html)

## 输入和结果

```python
import numpy as np

from biomed_parity.meta_multilevel import meta_cluster_robust, meta_multilevel

yi = [0.16, 0.32, 0.05, 0.28, 0.54, 0.35, 0.61, 0.76]
vi = np.array([0.04, 0.06, 0.05, 0.05, 0.06, 0.03, 0.04, 0.05])
study = np.repeat(["A", "B", "C", "D"], 2)
dose = [1, 2, 1, 2, 1, 2, 1, 2]

same_study = study[:, None] == study[None, :]
V = 0.25 * np.sqrt(vi[:, None] * vi) * same_study
np.fill_diagonal(V, vi)

fit = meta_multilevel(
    yi, V, moderators=dose,
    random_intercepts={"study": study},
    test="t", dfs="contain", profile=True,
)
robust = meta_cluster_robust(fit, study, correction="CR2")

print(fit.coefficients, fit.inference.confidence_intervals)
print(fit.variance_components, fit.variance_intervals)
print(robust.inference.degrees_of_freedom, robust.omnibus)
```

- 每行对应一个效应量。抽样方差向量表示对角协方差。给定完整矩阵时保留非对角项；抽样协方差可以半正定，最终拟合的边际协方差需要正定。
- `moderators` 可传一列或多列数值设计，默认添加截距。调用前明确类别对照编码。以研究和研究内终点为两层时，传入一个研究标签向量及一个 `(研究, 终点)` 标签向量。交叉项使用独立的标签向量。
- `covariance_components` 可传一个或多个已知的效应量级半正定矩阵，例如按研究标签展开后的已知相关矩阵。乘在每个矩阵上的非负方差系数默认估计，也可以用 `fixed_variances` 固定部分或全部系数。
- `method="REML"` 为默认估计，`method="ML"` 使用完整极大似然。返回固定效应、协方差、边际协方差、残差、对数似然、残余异质性检验和联合检验。默认联合检验涵盖所有非截距系数。可选 `tested_coefficients` 使用从零开始的索引。
- 固定效应支持正态检验、t 检验和 Knapp–Hartung 调整。t 检验可用残差自由度、分组包含规则或显式自由度。包含规则依据随机截距的组内变异判定。具有已知相关核的模型可直接给定自由度。
- `profile=True` 对估计过的方差分量逐一固定候选值，重估其他分量并反解似然比界值。区间是渐近区间；下限可达零。固定方差不出现在剖面区间结果中。 [metafor 区间手册](https://wviechtb.github.io/metafor/reference/confint.rma.html)

`meta_cluster_robust` 支持 CR0、CR1 和 CR2。CR0 和 CR1 按聚类数减去系数数计算自由度。CR2 使用块对角边际协方差作为工作模型，返回 Satterthwaite 单系数检验和近似 Hotelling T² 联合检验。聚类变量需能划分独立组；CR2 会拒绝在组间有实质相关性的边际协方差。 [metafor 稳健推断](https://wviechtb.github.io/metafor/reference/robust.html) · [clubSandwich Meta 分析示例](https://jepusto.github.io/clubSandwich/articles/meta-analysis-with-CRVE.html)

## 共享方差

`variance_groups={"study": "shared", "center": "shared"}` 让两个命名项共用方差。分组可以包含随机截距和已知协方差核。求解器把同组核相加，并按一个参数计数。返回的估计与区间仍按原项名读取。若同组任一项有固定值，使用组内已提供固定值的均值。删除后重估沿用同一分组。`meta_multivariate_terms` 可同时估计结构化结局、斜率或空间项。 [metafor `vccon` 源码](https://github.com/cran/metafor/blob/5.2-1/R/rma.mv.r) · [多结局模型](meta-multivariate.md)

## 稀疏多层模型

设置 `sparse=True` 或传入 SciPy 稀疏抽样协方差或协方差核，即可保留稀疏边际矩阵。

```python
from scipy.sparse import diags
from biomed_parity.meta_multilevel import meta_multilevel

result = meta_multilevel(
    effects, diags(sampling_variances, format="csc"),
    random_intercepts={"study": study}, method="REML", profile=True,
)
nonzero_entries = result.marginal_covariance.nnz
```

稀疏路径支持 ML、REML、固定与共享的标量方差、剖面区间、影响诊断及 CR0、CR1、CR2。CR2 仍要求边际协方差按所选聚类成块。`meta_hatvalues(..., matrix=True)` 返回完整稠密帽子矩阵，可按默认选项仅计算对角。稀疏似然直接对边际协方差分解，方差梯度按连通块合并右端项，分批计算精确的迹。结构化结局、空间项和随机斜率的专用入口仍使用稠密计算。 [metafor 稀疏选项](https://wviechtb.github.io/metafor/reference/rma.mv.html) · [SciPy 稀疏分解](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html)

## 本地验证

八个合成方案包括嵌套和交叉随机效应、相关抽样误差、部分固定方差、已知分组相关、边界方差和无截距 GLS。参考环境为 R 4.5.3、metafor 5.0-1、clubSandwich 0.7.0。对照固定效应、模型与边际协方差、似然、异质性、方差区间及稳健推断。交叉方案的最大方差绝对差约为 `7.53e-7`，两端对数似然差约为 `4.1e-11`。使用相对容差 `1.5e-5`，其余方案为 `3e-6`，绝对容差 `4e-8`。另用闭式独立效应模型、等大小聚类和重排行验证。 [共同输入](../../validation/meta_multilevel/cases.json) · [R 快照](../../validation/meta_multilevel/expected.json)

四个 metafor 5.2-1 对照核对待估共享方差、一项固定全组及组内固定值取均值。其中一个同时估计 HCS 结局协方差。两个 90% 区间用 R 固定同组两个方差并重新拟合，从似然比反解。另复核八次整组删除的系数和方差。HCS 参考从预先指定的正定协方差开始搜索，并检查拟合协方差的半正定性。 [R 对照脚本](../../validation/meta_variance_groups/oracle.R) · [参考结果](../../validation/meta_variance_groups/expected.json)

两组 metafor 5.2-1 的稀疏拟合涵盖行顺序打乱后的块对角 REML 和跨研究带状 ML。验证方差、系数、似然、异质性、区间，以及稀疏与稠密路径的帽子值和删除诊断。12,000 行的平衡样例采用 48,000 个非零协方差元素，方差估计与闭式解相差低于 `1e-8`。 [R 对照脚本](../../validation/meta_multilevel_sparse/oracle.R) · [参考结果](../../validation/meta_multilevel_sparse/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error \
    tests/test_meta_multilevel.py tests/test_meta_variance_groups.py tests/test_meta_multilevel_sparse.py
```

## Python 候选对照

在嵌套和交叉样例中，`pimeta` 1.1.10 复现了固定效应、方差分量与单系数 CR2。嵌套 CR2 标准误的最大绝对差约为 `2.1e-9`。固定外层方差的 ML 场景中，系数和方差分量的最大绝对差低于 `7e-10`。`profile_rmamv` 可生成 `sigma2` 剖面曲线。该版的测试调用仍缺少 `sigma2` 区间入口、已知相关矩阵 `R`、HTZ 联合检验、曼哈顿空间距离、球形空间核以及指定两种不同随机协方差结构的接口。 [pimeta 1.1.10](https://pypi.org/project/pimeta/1.1.10/) · [可执行候选审计](../../validation/meta_multilevel/audit_pimeta.py) · [版本 1.1.10 审计结果](../../validation/meta_multilevel/pimeta-1.1.10.json) · [版本 1.0.0 历史结果](../../validation/meta_multilevel/pimeta-1.0.0.json)

稀疏拟合另见[多结局](meta-multivariate.md#稀疏多结局模型)、[随机斜率](meta-random-slopes.md#稀疏拟合)和[空间项](meta-spatial.md#稀疏空间协方差)。 [开发顺序](../development.md)
