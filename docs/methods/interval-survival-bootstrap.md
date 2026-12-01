# 区间删失半参数回归的生存概率 Bootstrap

`bootstrap_interval_regression` 可在同一组病例或群组重拟合中估计指定协变量组合的生存概率区间。每次重拟合均使用其自身的 Turnbull 支持和回归系数。对于跨过查询时点的支持区间，计算 `P(T > t)` 的下界与上界，并分别量化两条曲线的重抽样波动。 [半参数回归](interval-regression.md) · [病例重抽样](interval-bootstrap.md) · [群组重抽样](interval-cluster-bootstrap.md)

对分层模型，`prediction_strata` 可为每个预测剖面指定其所在层，也可用单个值为所有剖面指定同一层。各层剖面的同时带使用同批完整预测。若某轮遗漏了查询的层，该轮标为预测失败，仍保留可估计的共同系数。独立 R 对照覆盖两层病例 Bootstrap、三层整群 Bootstrap 共十次重拟合，逐轮系数及生存界最大绝对差分别为 `1.80e-7` 和 `5.48e-8`。 [分层 R 重拟合](../../validation/interval_regression_stratified/oracle.R) · [参考输出](../../validation/interval_regression_stratified/expected.json)

`entry` 将每条记录的拟合入组时点用于原拟合和各轮重拟合。`prediction_entry` 为所有剖面指定同一预测入组时点，也可逐剖面给出。两种生存界均以存活至预测入组为条件，整段同时带同时检查预测入组时刻和入组后的右极限。若某轮拟合后一个剖面无法存活至指定入组，记录为预测失败。三轮独立 PH 重抽样对照的条件曲线与整段临界值最大绝对差分别为 `1.01e-8` 和 `2.29e-8`。 [延迟入组 R 重拟合](../../validation/interval_regression_entry/oracle.R) · [参考输出](../../validation/interval_regression_entry/expected.json)

```python
import numpy as np

from biomed_parity.interval_bootstrap import bootstrap_interval_regression

i = np.arange(1, 41)
x = ((i * 7) % 13 - 6) / 4
elapsed = np.exp(1.1 - 0.36 * x + 0.48 * (np.sin(i * 1.7) + np.cos(i * 0.93)))
left = np.minimum(np.floor(elapsed * 2) / 2, 4.5)
right = np.where(left < 4.5, left + 0.5, np.inf)

result = bootstrap_interval_regression(
    left, right, x,
    n_resamples=50, seed=42,
    prediction_times=[1, 2.25, 3, 4.5],
    prediction_moderators=[[0], [1]],
    prediction_transform="arcsin_sqrt",
)
survival = result.survival
print(survival.estimate[0])
print(survival.simultaneous_lower[0, :, 0], survival.simultaneous_upper[0, :, 1])
```

## 输出与计算

- `prediction_times` 为有限非负向量，返回值保留输入顺序。`prediction_moderators` 每行对应一个协变量组合，也可传入单个向量。省略协变量组合时使用全零向量。省略 `prediction_times` 和 `prediction_range` 时只计算回归系数推断。
- `estimate` 和各推断数组的轴依次为协变量组合、时点、识别界，最后一轴的顺序为下界、上界。下界累计完全位于时点之后的支持区间质量，上界累计可能位于时点之后的支持区间质量。`replicates` 在最前面增加成功抽样轴。
- `standard_error` 是成功抽样的样本标准差。`pointwise_lower` 和 `pointwise_upper` 对每个坐标在概率尺度上独立取等尾经验分位数。分位数使用线性插值，与 R 的 `type = 7` 一致。
- `simultaneous_lower` 和 `simultaneous_upper` 共用一个临界值。每次成功抽样先取其预测与**原拟合预测**的最大绝对差，最大值覆盖所有组合、时点和两种识别界。再取这些最大值的 `confidence_level` 分位数，在原拟合两侧加减临界值，截到有效取值范围后转回概率。`prediction_transform="identity"` 使用概率尺度，`"arcsin_sqrt"` 使用 `asin(sqrt(S))`，支持概率为 0 或 1 的时点。
- 仅给 `prediction_times` 时，同时带覆盖输入网格。`survival.failed_replicates` 记录原抽样顺序中拟合或预测失败的零基下标。预测失败时，有限的系数仍用于系数推断。成功预测少于两次时，标准误、区间和临界值为 `NaN`，原拟合预测及已有重抽样预测仍返回。

## 整段时间的同时带

指定 `prediction_range=(start, end)` 后，每轮在整个时间段上求最大偏差。区间支持的端点及相邻端点之间的开区间已涵盖阶梯曲线的全部取值。两种识别界和所有预测剖面共用该轮的最大值。右端可用 `np.inf`。若省略 `prediction_times`，逐点结果默认在范围的有限端点返回。

```python
result = bootstrap_interval_regression(
    left, right, x, n_resamples=50, seed=42,
    prediction_range=(1, 4.5), prediction_times=[1, 2.25, 4.5],
)
estimate, lower, upper = result.survival.band.evaluate([1.5, 3])
```

`band.evaluate` 可在指定范围内查询原估计与同时带，返回数组轴为协变量组合、时点和识别界。逐点百分位区间仍按 `prediction_times` 报告。这些区间描述给定重抽样方案的波动。区间删失基线 NPMLE 的名义覆盖率需要按删失机制和抽样设计单独验证。`icenReg::survCIs` 的公开支持范围为全参数和贝叶斯模型。 [icenReg::ic_sp](https://search.r-project.org/CRAN/refmans/icenReg/html/ic_sp.html) · [icenReg::survCIs](https://search.r-project.org/CRAN/refmans/icenReg/html/survCIs.html)

## 本地验证

R 4.5.3 和 icenReg 2.0.16 的公开 `ic_sp` 与 `getSCurves` 对照 12 次无权重病例 PH 和 9 次分数权重群组 PO 的成功重抽样，以及 1 次奇异群组抽样。R 对照脚本从公开返回的支持区间和生存值重建识别界，再用 R 基础函数独立计算逐点区间与同时带。归一化误差可能使 PH 生存值的最后一个元素出现 `NaN`，脚本在确认质量和约等于 1 后将该理论端点设为 0。绝对容差为 `8e-6`。 [icenReg::getSCurves](https://search.r-project.org/CRAN/refmans/icenReg/html/getSCurves.html) · [R 对照脚本](../../validation/interval_survival_bootstrap/oracle.R)

整段同时带在两层 PH 病例抽样和三层 PO 整群抽样中另作独立 R 对照，涵盖有限时间、开放至无穷的时间范围及两种尺度。两组临界值与新时点的带界最大绝对差分别为 `1.18e-8` 和 `1.64e-8`。 [分层 R 对照](../../validation/interval_regression_stratified/oracle.R) · [参考输出](../../validation/interval_regression_stratified/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_interval_survival_bootstrap.py tests/test_interval_regression_stratified.py
```
