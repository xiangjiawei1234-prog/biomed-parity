# 调查加权计数、Gamma 与分组准二项回归

`svyglm` 支持 `family="poisson"`、`"quasipoisson"`、`"gamma"` 的对数链接，以及 `"quasibinomial"` 的分组计数逻辑回归。各模型使用全样本权重和逐列复制权重拟合，报告设计协方差、系数检验和 Wald 区间。协变量矩阵、调查域、权重缩放与自由度沿用既有接口。 [R 调查回归](https://search.r-project.org/CRAN/refmans/survey/html/svyglm.html) · [R 分布和链接](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/family.html) · [Python 调查 GLM](survey-glm.md)

```python
import numpy as np

from biomed_parity.survey_glm import svyglm
from biomed_parity.survey_jackknife import as_svrepdesign

design = as_svrepdesign(
    weights=[1.1, 1.1, 0.8, 0.8, 1.3, 1.3, 1.0, 1.0],
    psu=["a", "a", "b", "b", "c", "c", "d", "d"],
)
exposure = np.array([1.2, 1.4, 0.8, 1.3, 1.5, 1.5, 1.1, 1.4])
fit = svyglm(
    [2, 3, 1, 4, 6, 3, 2, 5],
    [0, 1, 0, 1, 0, 1, 0, 1],
    design,
    family="quasipoisson",
    offset=np.log(exposure),
)
print(np.exp(fit.coefficients), fit.standard_errors, fit.dispersion)
```

- 两种 Poisson 模型使用非负数值结局和相同的均值方程。准 Poisson 可用于非整数的非负结局。Gamma 要求正结局，入口使用 `Gamma(link="log")`。所有对数链接的偏移量都在对数均值上叠加。若用暴露量拟合发生率，偏移量设为暴露量的自然对数。
- `naive_covariance` 为全样本未乘离散参数的模型协方差。`dispersion` 采用 survey 复制设计摘要的加权 Pearson 统计量除以完整行数。Poisson 的模型方差关系仍为均值，输出的诊断离散度可以不同于 1。系数推断使用复制协方差。
- 分组准二项的 `values` 是两列矩阵，依次为成功次数和失败次数。全样本权重乘以每行试验次数，`fitted_values` 返回概率。默认每次复制拟合也保留试验次数。`grouped_replication="survey"` 复现 survey 4.5 将原计数换算为比例传给复制拟合、同时省略试验次数的处理。两种设置的全样本系数相同，复制协方差可以不同。
- 含截距且所有正权重行的计数均为零时，有限的 Poisson 截距不可估计。达到该情形的复制剔除并发出警告。分组模型中零试验行对默认拟合没有权重。复制不满秩或无法得到有限收敛解时，系数按原复制列记录为缺失并沿用现有方差规则。

## 本地验证

R 4.5.3、survey 4.5 的八个案例覆盖 JK1、Fay 和外部复制权重、偏移量、调查域与缺失、全样本零权重、复制秩不足及分组计数。逐项核对系数、朴素和设计协方差、离差、离散度、拟合值、自由度与区间。分组默认路径使用 R `glm.fit` 逐复制保留试验次数，再用 `survey::svrVar` 独立汇总。两例中省略试验次数造成的复制系数最大差为 `0.41045`，协方差元素最大差为 `0.18916`。每种对数链接的仅截距和固定偏移量另有闭式对照。 [R 参考脚本](../../validation/survey_glm_families/oracle.R) · [对照结果](../../validation/survey_glm_families/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_survey_glm.py tests/test_survey_glm_families.py
```
