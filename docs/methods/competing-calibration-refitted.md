# 重拟合竞争风险模型的连续近邻校准

`bootstrap_refitted_nne_calibration` 在固定随访时点上重拟合风险模型，重建近邻校准曲线，并将各轮曲线对齐到同一个概率网格。观测风险可用局部 Aalen–Johansen 累积发生率或 Jackknife 伪值均值。 [R 近邻校准](https://search.r-project.org/CRAN/refmans/riskRegression/html/plotCalibration.html)

```python
from biomed_parity.competing_calibration_refitted import bootstrap_refitted_nne_calibration

# refit 接收训练行号、验证行号和单元素时点数组。
result = bootstrap_refitted_nne_calibration(
    time, status, horizon, refit,
    grid=[0.15, 0.25, 0.35, 0.45],
    cause=1, n_resamples=500, seed=2026,
)
print(result.grid, result.observed.simultaneous_interval)
print(result.gap.estimate, result.gap.pointwise_interval)
```

默认同一队列用同一组行重抽开发和校准样本。独立开发队列通过 `training_size` 指明行数，`resample="both"` 独立重抽两个队列，`"training"` 或 `"validation"` 分别只重抽一侧。仅重抽校准队列时，复用完整开发样本拟合的预测。可提供固定索引重放，重复行按其抽样倍数进入近邻及累积发生率估计。

`point` 保留原样本的风险节点与近邻数量。自动带宽只在原始预测上估计一次，后续重抽按固定比例重建各轮的邻域。可指定严格递增的概率网格，默认采用原曲线节点。各轮只在自身风险范围内线性插值，局部估计缺失时保留缺口。校准队列随访不足时，该轮的校准值缺失。

`observed` 和 `gap` 提供估计值、逐轮曲线、标准误、百分位区间和同时带。每格校准差为观测风险减该格预测概率。逐点区间使用该格的有效轮，同时带用覆盖原曲线全部有定义网格点的轮估计最大绝对偏差。`valid_counts` 和 `complete_count` 分别给出采用的轮数。 [固定预测的条件方差](competing-calibration-bootstrap.md) · [固定风险组的外部校准](competing-calibration-external.md)

R 4.5.3 和 riskRegression 2026.03.11 用 `lm` 重估分数、用公开 `plotCalibration` 生成原始节点及每轮近邻曲线。四组方案、36 次固定抽样覆盖同队列、独立双样本、训练重拟合、仅校准重抽、两种观测风险、自动带宽与随访不足。逐轮及区间最大绝对差为 `1.83e-15`。 [R 对照脚本](../../validation/competing_calibration_refitted/oracle.R) · [参考结果](../../validation/competing_calibration_refitted/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_competing_calibration_refitted.py
```
