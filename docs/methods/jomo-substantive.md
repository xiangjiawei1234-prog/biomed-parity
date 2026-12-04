# 与高斯、二项或序数分析模型相容的联合插补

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

## 本地对照

高斯、二项与序数基准分别包含 320、420 和 440 行。R 4.5.3 与 `jomo` 2.7-6 各生成 288 份插补，Python 各生成 336 份。各组模型均含缺失连续暴露的二次项，以及暴露与分类干预的交互项。每组核对 8 项插补预测矩及逐份重拟合结果。高斯另核对残差方差，序数另核对三个阈值。15、14 和 16 项指标分别在合并蒙特卡洛标准误的四倍内。混合与生存分析模型仍待迁移。 [高斯 R 脚本](../../validation/jomo_substantive/oracle.R) · [二项 R 脚本](../../validation/jomo_substantive/probit.R) · [序数 R 脚本](../../validation/jomo_substantive/ordinal.R)

混合分析模型的 R 基准已固定。该场景将有缺失的暴露同时用于固定项和随机斜率，存档 240 份 R 插补的 18 项摘要。 [混合模型 R 基准](../../validation/jomo_substantive_mixed/README.md)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_jomo_substantive.py
```
