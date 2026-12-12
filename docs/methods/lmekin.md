# 已知协方差核的高斯线性混合模型

`lmekin` 用 ML 或 REML 拟合具有一个或多个已知随机效应协方差核的高斯模型。随机设计可同时编码相关中心截距、随机斜率和交叉批次效应。固定设计按输入使用，截距需显式提供。 [R lmekin 方法](https://search.r-project.org/CRAN/refmans/coxme/html/lmekin.html)

```python
from biomed_parity.lmekin import lmekin

fit = lmekin(
    response, fixed_design, random_design, [site_kernel, batch_kernel],
    method="REML", kernel_ratios=[None, 0.7],
    weights=measurement_precision, offset=known_mean,
)
```

每个 `kernel_ratios` 元素为相对于残差方差的尺度，`None` 表示估计，`0.7` 表示该核的绝对尺度是估计残差方差的 0.7 倍。`weights` 乘在各行的残差精度上，`offset` 以系数 1 加入均值。`coefficients` 和 `covariance` 给出 GLS 固定参数及模型协方差。`random_effects` 是 BLUP，`marginal_mean` 和 `conditional_mean` 分别给出固定部分及加上 BLUP 后的拟合值。估计的核尺度可以在零边界，REML 会检查消除固定效应后各方差分量能否区分。

statsmodels 0.14.6 使用 `MixedLM` 与 `VCSpec`，将每个核分解成独立随机系数的设计列。四个实测场景的固定系数最大绝对差约 `1.51e-6`，固定协方差差异最大约 `5.64e-5`。glimix-core 3.1.14 的单核 ML 与 REML 对照均通过。REML 的目标值需要扣除 `log(det(X.T @ X)) / 2` 才能按 R 使用的固定设计口径比较。 [Statsmodels 方差分量](https://www.statsmodels.org/stable/examples/notebooks/generated/variance_components.html) · [glimix-core](https://pypi.org/project/glimix-core/3.1.14/) · [本机结果](../../validation/lmekin/candidate-results.json)

CRAN `lmekin` 2.2-22 在本地案例中接受病例权重和偏移表达式，拟合结果逐字段等于普通模型。Python 按残差精度和均值处理它们，并与通过变量变换构造的独立 R 模型对照。 [R 对照与复核步骤](../../validation/lmekin/README.md)

## 公式与分组预测

```python
from biomed_parity.lmekin_formula import lmekin_formula

model = lmekin_formula(
    "y ~ x + z + (1 + x | site) + (1 | lab) + offset(known_offset)",
    data, [site_kernel, lab_kernel], weights="weights", method="REML",
)
print(model.random_columns, model.omitted_rows)
conditional = model.predict(new_data)
population = model.predict(new_data, conditional=False)
```

随机项按公式顺序拼接，各项内按效应再按组别排列。示例的随机设计依次为全部中心截距、全部中心斜率和全部实验室截距。传入的每个核均覆盖完整随机设计，可在无关列块填零。省略核时，每类随机系数使用一个独立方差分量，相关截距与斜率需显式提供核。`(a + b | 1)` 可直接使用两列随机设计。 [R 公式接口](https://search.r-project.org/CRAN/refmans/coxme/html/lmekin.html)

按 `subset` 选择行，缺失行默认剔除。`used_rows` 和 `omitted_rows` 使用原表零基行号。可在 `factor_levels` 指定组别与分类变量的顺序。固定设计支持主效应、层级交互和去截距。新数据默认使用已拟合组的随机效应，新组的总体均值可用 `conditional=False` 预测。

`(1 | site/lab)` 为每个中心内的实验室和每个中心分别设置随机截距。同一实验室编号在不同中心对应不同效应。标签按多列组合匹配，核尺度顺序与 R 的嵌套截距一致，从最内层开始。`kernel_ratios=[.6, .3]` 分别给定中心内实验室和中心的相对方差。 [R 嵌套对照](../../validation/lmekin/oracle.R)

## 稀疏随机设计与协方差核

传入 SciPy 稀疏随机设计或稀疏核即可启用稀疏拟合。固定设计仍使用稠密数组。下面以从零开始、连续编号的中心为例。

```python
import numpy as np
from scipy import sparse

rows = np.arange(len(site))
z = sparse.csr_matrix((np.ones(len(rows)), (rows, site)))
fit = lmekin(response, fixed_design, z, sparse.eye(z.shape[1]), method="REML")
predictions = fit.predict(fixed_design, z)
```

先按残差精度白化，记随机设计为 Z、相对协方差为 G。用稀疏 LU 分解求解与单位矩阵加 GZᵀZ 对应的方程，同时计算行列式。该形式可处理零方差分量和奇异核。REML 用固定设计投影后的协方差分量内积检查可辨识性。相关核或交叉设计仍可能导致稀疏分解产生大量填充。

稀疏拟合的 `random_covariance` 为 SciPy 稀疏矩阵，`prediction_error_covariance` 为线性算子，可用矩阵乘法获取指定对比的误差协方差。随机效应与设计交叉积均为对角结构时，可直接计算所有行的标准误。其他结构逐批求解，避免构造完整的误差协方差。

## 均值和新观测的逐点区间

```python
population = fit.predict(new_fixed)
latent = fit.predict(new_fixed, new_random, offset=new_offset)
future = fit.predict(new_fixed, new_random, offset=new_offset, observation_precision=1.)
```

仅提供固定设计可估计总体均值或固定效应对比。随机设计的列与训练时一一对应，传入后按已拟合的随机效应预测。`prediction_error_covariance` 按固定、随机效应排列，包含两者的交叉误差。预测新观测时，额外加入残差方差除以新行相对精度。各结果均含 `estimate`、`standard_error`、`lower` 和 `upper`。

默认使用 95% 逐点正态区间，方差分量取拟合值。如果所有核的相对尺度均事先给定，可指定 `interval="t"`，采用样本量减固定设计秩的自由度，ML 残差方差同步作自由度校正。独立 R 对照用混合模型方程计算三种目标的误差，用白化后的 `lm` 核对固定对比的 t 区间。 [R 对照脚本](../../validation/lmekin/oracle.R)

## 固定效应的小样本推断

```python
model = lmekin_formula(
    "y ~ x + z + (1 | site) + (1 | lab)", data, method="REML", small_sample=True,
)
slopes = [[0, 1, 0], [0, 0, 1]]
individual = model.fit.contrast(slopes, null=[0.2, -0.1], confidence_level=.90)
joint = model.fit.joint_test(slopes, null=[0.2, -0.1])
```

数组和公式入口都支持 `small_sample=True`。单行对比用 Satterthwaite 自由度计算双侧 t 检验和逐项区间。联合检验按对比协方差的有效秩确定分子自由度，用正交对比的方差不确定性近似分母自由度。线性相关的假设行必须有一致的零假设值。 [lmerTest 对比方法](https://github.com/runehaubo/lmerTestR/blob/master/R/contest.R)

在对数相对方差和对数残差方差尺度上，使用观测信息和固定系数协方差的数值导数。计算量随估计分量数近似二次增长。方差估计落在零边界或信息矩阵非正定时，该近似不可用。此校正针对固定效应。三组不平衡数据在稀疏与稠密入口均与 `lmerTest` 的 ML、REML 结果核对。 [R 小样本对照](../../validation/lmekin/satterthwaite.R)
