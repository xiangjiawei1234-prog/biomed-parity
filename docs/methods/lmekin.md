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

## 均值和新观测的逐点区间

```python
population = fit.predict(new_fixed)
latent = fit.predict(new_fixed, new_random, offset=new_offset)
future = fit.predict(new_fixed, new_random, offset=new_offset, observation_precision=1.)
```

仅提供固定设计可估计总体均值或固定效应对比。随机设计的列与训练时一一对应，传入后按已拟合的随机效应预测。`prediction_error_covariance` 按固定、随机效应排列，包含两者的交叉误差。预测新观测时，额外加入残差方差除以新行相对精度。各结果均含 `estimate`、`standard_error`、`lower` 和 `upper`。

默认使用 95% 逐点正态区间，方差分量取拟合值。如果所有核的相对尺度均事先给定，可指定 `interval="t"`，采用样本量减固定设计秩的自由度，ML 残差方差同步作自由度校正。估计核尺度时的小样本校正仍待验证。独立 R 对照用混合模型方程计算三种目标的误差，用白化后的 `lm` 核对固定对比的 t 区间。 [R 对照脚本](../../validation/lmekin/oracle.R)
