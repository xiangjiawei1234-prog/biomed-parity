# 竞争风险同队列 Bootstrap 与乐观度校正

`bootstrap_apparent_competing_risks` 在同一队列中重抽、重拟合并计算表观评分。每次拟合同时在该次样本和原始队列评分，得到配对的乐观度。可用于动态 AUC、Brier 和积分 Brier，以及多个候选模型之间的配对差。 [R Score 评分约定](https://search.r-project.org/CRAN/refmans/riskRegression/html/Score.html) · [R 重抽样模型验证](https://search.r-project.org/CRAN/refmans/rms/html/validate.html)

```python
from biomed_parity.risk_apparent_bootstrap import bootstrap_apparent_competing_risks

# refit_base 与 refit_extended 接收训练行号、预测行号及评估时点。
fit = bootstrap_apparent_competing_risks(
    time, status, horizons,
    {"base": refit_base, "extended": refit_extended},
    n_resamples=500, seed=2026, cause=1,
)
covariance, complete_draws = fit.auc.covariance()
print(fit.auc.apparent.standard_error, fit.auc.optimism_corrected)
print(fit.contrasts[0].brier.optimism_corrected)
```

- 回调每轮按有放回训练行号拟合一次，对原始队列所有行返回概率矩阵。表观评分取该矩阵中的重抽行并保留重复倍数，同时重估本轮删失机制。原始队列评分使用同一模型和原队列删失权重。可传入固定 `train_indices` 回放抽样。边际 Kaplan–Meier 和带协变量或分层的反向 Cox 删失模型均可用。
- `apparent`、`original` 和 `optimism` 分别给出逐轮分数及其均值、标准误、百分位区间与有效轮数。乐观度为本轮表观分数减本轮原队列分数。`optimism_corrected` 为完整数据表观分数减平均乐观度。AUC 与 Brier 均用同一差值定义。校正结果为点估计。
- 短随访轮的表观分数在超出该轮支持时点时保留缺失。病例或对照不足时 AUC 保留缺失。各量的摘要使用各自有效轮，乐观度只从两侧均有分数的轮计算。`covariance()` 按模型和时点展开，使用所选指标中具有全套有限值的轮。
- `point` 含完整数据拟合的分数及固定预测下的影响量。模型重拟合和同一队列重抽的联合变异可从各指标的 `apparent` 分布读取。独立开发和外部验证队列见[双样本外部验证](risk-external-bootstrap.md)。

R 4.5.3 和 riskRegression 2026.03.11 对两个目标原因、18 次固定训练重抽、两个产品限模型及三个时点，与公开 `Score` 逐次核对。R 与 Python 参考预测均在局部训练随访末端保持最后一个累积发生率。边际 Kaplan–Meier 逐次分数最大绝对差为 `1.17e-15`。分层 Cox 下，逐次分数、联合协方差和校正点最大绝对差为 `3.70e-8`、`4.23e-10` 和 `3.96e-9`。 [R 对照脚本](../../validation/risk_apparent_bootstrap/oracle.R) · [参考结果](../../validation/risk_apparent_bootstrap/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_risk_apparent_bootstrap.py
```
