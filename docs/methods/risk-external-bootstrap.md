# 竞争风险外部验证的双样本 Bootstrap

`bootstrap_external_competing_risks` 用于开发队列与外部验证队列相互独立的研究。默认分别有放回重抽两个队列。每次用开发样本重拟合所有模型，对同一个外部样本预测，并在该外部样本重估删失权重。输出逐时点的动态 AUC、Brier、积分 Brier 和配对模型差。 [R `Score` 评分约定](https://search.r-project.org/CRAN/refmans/riskRegression/html/Score.html) · [Python 评分](competing-risk-scores.md)

```python
from biomed_parity.risk_external_bootstrap import bootstrap_external_competing_risks

result = bootstrap_external_competing_risks(
    validation_time, validation_status, [30, 90, 180],
    {"candidate": refit_candidate, "baseline": refit_baseline},
    training_size=len(training_data), n_resamples=400, seed=12,
)
print(result.point.auc.estimate, result.auc.standard_error, result.auc.valid_counts)
```

回调的参数依次是开发行号、外部验证行号和时点。两组行号分别从各自数据的零开始，保留重复。返回「外部验证选中行 × 时点」概率矩阵。`training_indices` 和 `validation_indices` 可以固定一组或两组抽样，对应行组成一次重复。设置 `resample="training"` 可固定外部队列和删失拟合。设置 `resample="validation"` 可固定已训练模型的预测。默认边际 Kaplan–Meier；给出删失协变量或层变量时用逆向 Cox。

`point` 使用完整的两个队列。Bootstrap 汇总值另含逐次估计、抽样平均、标准误和百分位区间。配对差值在同一个外部验证抽样内计算。某次外部样本的随访过短，超出支持的时点保留缺失；缺少有效病例或对照时 AUC 保留缺失。`valid_counts` 显示每个量可用的重复数。

4 组合成对照用 `prodlim` 重拟合两种分组风险模型，逐次调用 riskRegression 2026.03.11 的公开 `Score`。24 次固定抽样覆盖两队列同时重抽、仅开发或仅验证重抽、短随访样本以及边际和分层 Cox 删失权重。逐次和汇总结果最大绝对差为 `3.14e-8`。主环境通过 89 项风险评分和校准测试，最低依赖环境通过 7 项专项测试。 [R 对照脚本](../../validation/risk_external_bootstrap/oracle.R)
