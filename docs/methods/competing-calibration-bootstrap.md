# 竞争风险校准的 Bootstrap 区间

有独立开发队列且需在重复中重拟合模型时，可用 [双样本外部校准](competing-calibration-external.md)。

`bootstrap_competing_risk_calibration` 用于固定时点的模型校准外部验证。原始预测值确定分组或近邻，抽样后沿用组和预测横坐标。在每次病例重抽样中，重新计算组内 Aalen–Johansen 风险或全队列 Jackknife 伪值，再按原近邻汇总。支持指定切点、分位数组及固定或自动选择带宽的近邻。 [校准点估计](competing-risk-calibration.md) · [R 校准手册](https://search.r-project.org/CRAN/refmans/riskRegression/html/plotCalibration.html)

```python
from biomed_parity.competing_calibration_bootstrap import bootstrap_competing_risk_calibration

fit = bootstrap_competing_risk_calibration(
    time=[1, 2, 3, 4, 1, 2, 3, 5], status=[1, 2, 0, 0, 0, 1, 2, 0],
    risks=[.10, .13, .17, .20, .32, .43, .50, .57], horizon=2.5,
    groups=[0., .25, 1.], n_resamples=400, seed=74,
)
print(fit.point.observed, fit.pointwise_interval, fit.simultaneous_interval)
```

逐点区间取各点有效抽样的百分位，同时带取完整抽样在原始有效网格上最大绝对偏离的分位数。`valid_counts` 和 `complete_count` 分别报告逐点及全网格有效次数。局部风险的同时带限制在概率区间，伪值均值的区间保留原尺度。抽样在某点为空或缺少随访支持时保留缺失；有效抽样不足两次时区间缺失。结果反映给定模型与分组的验证队列不确定性。`bootstrap_indices` 提供零基病例重抽样矩阵，也可指定随机种子。

4 组合成案例用独立 R 逐事件风险集和逐一删除重算，并调用 `prodlim` 验证有完整支持的风险和伪值。对照覆盖两种分组、两种估计量、两种目标事件和 64 次固定抽样，含全缺失抽样及随访不足的局部分组。逐次估计、标准误及两类区间的最大绝对差为 `1.84e-15`。 [R 对照脚本](../../validation/competing_calibration_bootstrap/oracle.R)
