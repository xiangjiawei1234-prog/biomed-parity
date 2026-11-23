# 自定义密度的 ROC 平滑与重抽样

两套入口分别覆盖 pROC 的 `smooth(method="density")` 函数型密度，以及 `smooth(method="fitdistr")` 的自定义参数分布。病例和对照可采用不同的估计器或分布，每组分别拟合并在共享网格上积分。 [pROC 平滑手册](https://search.r-project.org/CRAN/refmans/pROC/html/smooth.html) · [MASS 极大似然拟合](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/fitdistr.html)

## 返回密度值的函数

`smooth_roc` 的 `density_controls` 与 `density_cases` 可各自接受函数。函数接收本组分数及 `n`、`lower`、`upper`、`bw`、`kernel` 关键字参数，在指定等距网格上返回有限非负密度向量，也可返回含 `y` 向量的映射。网格为合并分数范围按 `cut × bw` 向外延展，`bw` 已包含 `adjust`。当另一组省略函数时，使用同一网格的默认核估计。点估计也可搭配同长度的密度表。

```python
import numpy as np
from scipy.stats import norm

from biomed_parity.roc_smoothing import smooth_roc
from biomed_parity.roc_smooth_bootstrap import bootstrap_smooth_auc_ci

labels = [0, 0, 0, 0, 1, 1, 1, 1]
scores = [0.34, 0.81, 1.46, 2.3, 0.61, 1.35, 2.13, 2.98]

def gaussian_mixture(x, *, n, lower, upper, bw, kernel):
    grid = np.linspace(lower, upper, n)
    return norm.pdf(grid[:, None], loc=x, scale=0.82 * bw).mean(axis=1)

curve = smooth_roc(labels, scores, method="density", density_controls=gaussian_mixture)
interval = bootstrap_smooth_auc_ci(
    labels, scores, method="density", density_controls=gaussian_mixture,
    n_resamples=200, random_state=270,
)
print(curve.auc, interval.confidence_interval)
```

## 自定义参数分布

`ParametricDensityModel` 接受分布名称、向量化 `logpdf`、自由参数起始值、可选固定参数与逐参数界限。以 `start` 的插入顺序报告自由参数。组内未加权极大似然拟合使用该组原始分数，平滑密度在合并分数最小值与最大值之间评价。支持范围以外可返回 `-inf` 表示零密度，支持范围内的分数应有有限对数密度。每个拟合网格要求至少一处正的有限密度。

```python
from scipy.stats import gamma

from biomed_parity.roc_parametric import ParametricDensityModel, smooth_parametric_roc

def gamma_logpdf(x, *, rate, shape):
    return gamma.logpdf(x, shape, scale=1 / rate)

gamma_fixed = ParametricDensityModel(
    name="gamma_fixed", logpdf=gamma_logpdf,
    start={"rate": 1.6}, fixed={"shape": 2.4},
    bounds={"rate": (1e-4, None)},
)
curve = smooth_parametric_roc(
    [0, 0, 0, 0, 1, 1, 1, 1],
    [0.34, 0.81, 1.46, 2.3, 0.61, 1.35, 2.13, 2.98],
    control_distribution=gamma_fixed, case_distribution="normal",
)
print(curve.auc, curve.control_fit.estimates, curve.control_fit.standard_errors)
```

内点且观测信息可逆时，通过数值 Hessian 计算自由参数协方差与标准误。估计触及界限、信息失秩或数值 Hessian 无法求逆时，协方差与标准误返回 `None`。含边界奇异点的分布应选用在合并网格上具有有限密度的参数化或评分范围。

区间与检验在每个重抽样内重新计算自定义密度或估计分布，包括 AUC 区间、固定特异度的灵敏度区间、配对和独立 AUC 比较，以及固定灵敏度或特异度比较。重抽样入口的 `density_controls` 和 `density_cases` 接受函数，参数模型通过 `method="fitdistr"` 的 `control_distribution`、`case_distribution` 传入。固定操作点比较可为每条曲线给出独立的 `ROCPointSmoothing`。 [平滑曲线 Bootstrap](roc-smooth-bootstrap.md) · [固定操作点比较](roc-point-test.md)

## 本地验证

R 4.5.3、pROC 1.19.1 与 MASS 7.3-65 的 6 个点估计和 5 个重抽样场景覆盖函数与函数、默认核、密度表的组合，以及 Weibull、logistic、固定形状 Gamma 和内置正态的组合。135 次固定抽样同时调用 R 公开的 `ci.auc`、`ci.se` 或 `roc.test` 检查区间和检验。对数似然与协方差另用 R 数值 Hessian 对照，固定形状 Gamma 用闭式估计和方差再核验。本机函数型密度的归一化坐标最大绝对差小于 `1e-15`，三个自定义参数模型的坐标差小于 `1.2e-9`，系数差小于 `3.8e-9`。 [验证例](../../validation/roc_custom/cases.json) · [R 对照](../../validation/roc_custom/oracle.R) · [输出快照](../../validation/roc_custom/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_roc_custom.py
```
