# 有序模型中的簇随机效应

`fit_clustered_ordinal` 为有序累计概率模型添加簇层随机效应，并对该效应积分以最大化边际似然。支持 logistic、probit、loglog、cloglog 和 cauchit 五种链接，可使用精确或删失结局、偏移量、病例权重和斜率惩罚。结局既可用显式端点和级别表示，也可直接使用 [自动支持编码](ordinal-censoring.md)。 [rms 手册](https://cran.r-project.org/web/packages/rms/rms.pdf) · [Harrell 的数值方法说明](https://hbiostat.org/r/rms/orm-random-effects-methodology)

~~~python
import numpy as np
from scipy.special import expit
from biomed_parity.rms_ordinal_mixed import fit_clustered_ordinal

rng = np.random.default_rng(606)
clusters = np.repeat(np.arange(24), 8)
x = rng.normal(size=(len(clusters), 1))
signal = .45 * x[:, 0] + .75 * rng.normal(size=24)[clusters]
probability = expit(signal[:, None] + np.array([1., .07, -1.1]))
y = (rng.random(len(x))[:, None] < probability).sum(axis=1)

fit = fit_clustered_ordinal(x, y, clusters)
print(fit.random_scale, fit.predict_proba([[0.], [1.]]))
~~~

普通随机截距对同簇记录施加 $\sigma u$，其中 $u$ 服从标准正态分布。设置 `mixture` 后，使用行尺度 $[ (1-m)\sigma_1 + m\sigma_2 ]u$，$m$ 在 $[0,1]$ 之间。$\sigma_1$ 固定方向为非负，$\sigma_2$ 可为负，两者共用同一个簇潜变量。估计的尺度分别保存在 `random_scale` 和 `second_random_scale`。

### 公式接口

```python
from biomed_parity.rms_ordinal_formula import fit_ordinal_formula

fit = fit_ordinal_formula(
    "outcome ~ marker + cluster(site) + mix_re(stage_weight) + offset(log_exposure)",
    observations,
)
population = fit.predict_proba(new_observations)
conditional = fit.predict_proba(new_observations, latent=0)
```

`cluster(site)` 指定簇，`mix_re(stage_weight)` 指定每行混合权重。公式拟合报告因结局、协变量、簇、混合权重和偏移缺失而省略的原始行。新数据的边际预测对标准正态潜变量积分，无需提供簇标识。提供标量或逐行 `latent` 可以计算给定潜变量的条件概率。两组公开 R 公式对照覆盖普通随机截距和带负第二尺度的模型，核对行筛选、斜率、阈值、尺度、边际似然及两类预测。 [Harrell 的方法说明](https://hbiostat.org/r/rms/orm-random-effects-methodology) · [R 公式验证](../../validation/rms_ordinal_mixed/formula.R)

用每个簇条件众数和曲率做自适应 Gauss–Hermite 积分。默认从 7 个节点开始，沿 `quadrature_orders` 的序列重拟合，直至相邻阶数的总惩罚对数似然差达到 `quadrature_tolerance`，或节点数达到序列末端。`quadrature_order` 和 `quadrature_converged` 记录结果。也可指定单一阶数。优化梯度包含节点位置和尺度的变化，单节点可用于 Laplace 近似。

协方差按阈值、固定斜率和随机尺度排列，可通过 `compute_covariance=False` 跳过。普通随机截距估计为零时使用固定效应拟合及其协方差，随机尺度相关的行列为缺失。预测默认对新簇的标准正态潜变量积分。`latent` 可指定条件预测的标准正态潜变量值，例如训练簇对应的 `latent_modes`。混合尺度拟合的预测还需给定新行的 `mixture`。返回类别概率、超越概率和指定评分的期望。

R 4.5.3 和 rms 8.2-1 下核对七个合成场景，涵盖五种链接、权重、惩罚、区间删失、带负二级尺度的混合效应及小簇高方差。独立 R 以 181 个标准正态节点计算边际似然，参数及协方差的最大绝对差分别为 `4.82e-7` 和 `7.21e-7`。五个场景另与公开 `orm.fit` 对照，高方差场景两边都使用 31 个自适应节点，全部场景的最大参数差为 `4.61e-5`。

~~~bash
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_rms_ordinal_mixed.py
~~~
