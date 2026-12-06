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

CRAN `lmekin` 2.2-22 在本地案例中接受病例权重和偏移表达式，拟合结果逐字段等于普通模型。Python 按残差精度和均值处理它们，并与通过变量变换构造的独立 R 模型对照。大型稀疏核、公式及小样本推断仍待系统验证。 [R 对照与复核步骤](../../validation/lmekin/README.md)
