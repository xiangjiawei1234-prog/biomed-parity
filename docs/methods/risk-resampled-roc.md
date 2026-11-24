# 竞争风险重抽样 ROC 汇总

`roc_resampled_competing_risks` 用袋外或折外风险构造各次验证的 IPCW 曲线，并在统一网格等权平均。删失模型在原样本上拟合，各次验证沿用同一组逆概率权重。默认使用反向 Kaplan–Meier，传入 `censoring_covariates` 或 `censoring_strata` 可使用反向 Cox 模型。 [riskRegression::Score 手册](https://search.r-project.org/CRAN/refmans/riskRegression/html/Score.html)

```python
from biomed_parity.risk_resampled_roc import roc_resampled_competing_risks

result = roc_resampled_competing_risks(
    [1., 2., 4., 5., 6.], [1, 2, 1, 0, 2], [3.],
    [[[.8], [.5], [.4]], [[.7], [.6], [.2]]],
    validation_indices=[[0, 1, 3], [0, 2, 4]],
    cause=1, roc_grid=[0., .25, .5, .75, 1.],
)
print(result.false_positive_rate[0, 0])
print(result.true_positive_rate[0, 0])
```

- 无 `validation_indices` 时，预测数组的轴为验证次数、模型、受试者、时点。单模型可省略模型轴。验证集外的受试者各模型各时点均用 `NaN`。也可逐次传入紧凑预测矩阵及对应的从 0 起始的行索引。带 `keep_predictions=True` 的袋外验证结果可直接传入其 `predictions`。重复交叉验证可将每次重复的完整折外风险作为一组。
- `breaks` 是计算分次曲线的风险阈值，含等于阈值的风险。若设为 `None`，使用该次验证的各个不同风险值。坐标插值遇到同一网格轴值时，取另一轴的中位数。区间外低端补 0，高端补 1。
- 默认 `roc_method="vertical"` 固定假阳性率并平均真阳性率。`"horizontal"` 固定真阳性率并平均假阳性率。两条平均坐标数组均按模型、远期时点和网格排列。`resampled_rate` 增加验证次数轴，保留各次插值得到的非固定坐标。`valid_resamples` 报告每个模型与时点的有效验证次数。曲线不可定义的验证默认跳过，可用 `skip_undefined=False` 要求报错。

## 本地验证

用 riskRegression 2026.03.11 的 `Score` 重做两组公开袋外验证，涵盖无放回子抽样、有放回 Bootstrap、两种删失模型和两个目标原因，再用独立 R 权重及插值复算每次曲线。每组包含两个预测模型、四次验证、三个远期时点及两种网格方向。分次和公开平均曲线的最大绝对差低于 `7e-16`。

同版 `Score` 的重复三折和留一 Bootstrap 分支会将网格位置也纳入平均，使每个模型与时点只剩一对坐标。原生接口逐网格位置保留坐标；重复三折案例独立验证了整条曲线，并复现了 R 额外平均后的单点结果。 [R 参考脚本](../../validation/risk_resampled_roc/oracle.R) · [袋外验证](risk-bootstrap.md)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_risk_resampled_roc.py
```
