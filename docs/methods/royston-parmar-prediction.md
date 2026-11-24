# 个体条件生存预测与置信区间

`predict_royston_parmar_profiles` 从已拟合的 Royston–Parmar 模型计算指定协变量个体的条件生存概率、瞬时风险、累计风险、限制平均生存时间（RMST）和事件时间分位数。每行位置与辅助设计对应一个个体。支持已编码的分类变量及时间变化效应。相对生存模型返回净生存相关的量。 [flexsurv::summary](https://chjackson.github.io/flexsurv/reference/summary.flexsurvreg.html) · [flexsurv::predict](https://chjackson.github.io/flexsurv/reference/predict.flexsurvreg.html) · [样条回归拟合](royston-parmar-regression.md)

```python
import numpy as np

from biomed_parity.royston_parmar_prediction import predict_royston_parmar_profiles
from biomed_parity.royston_parmar_regression import fit_royston_parmar

i = np.arange(1, 71)
x = ((i * 7) % 23 - 11) / 10
time = np.exp(1.3 + 0.2 * x + 0.55 * np.sin(3 * i))
right = np.where(i % 5 > 0, time, np.inf)
fit = fit_royston_parmar(time, right, x[:, None])

prediction = predict_royston_parmar_profiles(
    fit, [1.0, 3.0, 6.0], design=[[-0.5], [0.5]], entry=[[0.5], [1.0]],
    measure="survival", confidence_level=0.90, n_resamples=200, seed=42,
)
print(prediction.estimate)
print(prediction.confidence_intervals)
```

## 时间与入组约定

| `measure` | `evaluation` | 当预测时间 \(t\) 到达入组时间 \(s\) 后的估计量 |
| --- | --- | --- |
| `survival` | 有限随访时间 | \(S(t)/S(s)\) |
| `hazard` | 有限随访时间 | \(h(t)\) |
| `cumhaz` | 有限随访时间 | \(H(t)-H(s)\) |
| `rmst` | 有限随访时间 | \(\int_s^t S(u)/S(s)\,du\)，即从入组到随访截止的期望生存时长 |
| `quantile` | 严格介于 0 和 1 的概率 \(p\) | 满足 \(S(t)/S(s)=1-p\) 的绝对随访时间 |

入组前的条件生存概率为 1，瞬时风险、累计风险和 RMST 为 0。时间和入组点沿用拟合数据的随访单位。条件计算使用对数生存概率，适用于原始生存概率已数值下溢的入组点。

默认计算所有个体与评估值的组合，形状为「个体 × 评估值」。`entry` 可是公共标量、与评估值对齐的一维数组，或者按个体和评估值广播的二维数组。每个个体一个入组时间时传入单列数组。设置 `cross=False` 后，每个个体与对应的单个评估值配对，一维 `entry` 可按个体排列。

## 参数 Bootstrap

- 指定 `confidence_level` 计算标准误与等尾逐点置信区间。生成抽样时使用拟合系数与完整协方差，`n_resamples` 默认为 1,000，`seed` 控制复现。省略 `confidence_level` 时返回点估计。
- `coefficient_draws` 支持导入外部抽样，包括 R 的 `normboot.flexsurvreg` 原始结果。系数依次为基线样条系数、位置回归系数、按样条参数编号升序排列的辅助回归系数。每次抽样在全部个体间共享，保留共同拟合造成的相关性。
- `draws` 的形状为「抽样 × 个体 × 评估值」。当某组系数在某个个体产生非单调曲线或非有限估计时，该个体的这次抽样记为 `NaN`，对应的 `valid_draws` 项为 `False`。标准误使用有效抽样的样本标准差，等尾区间由线性插值得到，`confidence_intervals` 的最后一轴为下限与上限。 [R 样本分位数 type 7](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/quantile.html)

## 跨语言验证

在三个合成队列中分别用 flexsurv 拟合风险、优势和正态连接的样条。以 R 的同一组系数抽样计算点估计、逐次结果、标准误和百分位数区间。独立参照直接使用 R 的样条分布函数、数值积分及求根。Python 与独立参照的最大绝对差为 RMST 的 `1.79e-11`，分位数的 `2.43e-13`，其余三项低于 `1e-15`。

flexsurv 2.4.0 的公开 `summary` 和 `predict` 与独立参照的最大绝对差为 RMST 的 `4.89e-8`，其余四项低于 `1e-13`。flexsurv 2.3.2 的条件风险额外乘以入组时的生存概率，本地已用实际输出核对该版本差异，Python 采用 2.4.0 的条件风险公式。2.3.2 的 `predict` 缺少 `B` 参数，使用其点估计和 `summary` 的抽样推断做对照。 [R 对照脚本](../../validation/royston_parmar_prediction/oracle.R)
