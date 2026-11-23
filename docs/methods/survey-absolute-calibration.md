# 调查校准的绝对权重界

`calibrate`、`calibrated_total` 和 `calibrate_replicates` 的 `bounds_const=True` 将 `bounds=(lower, upper)` 应用于最终分析权重。下、上界可分别为共同数值或逐行向量。三种校准距离继续使用同一目标总体控制总量。 [survey 校准接口](https://r-survey.r-forge.r-project.org/pkgdown/docs/reference/calibrate.html) · [校准模型和输入约定](survey-calibration.md)

```python
from biomed_parity.survey_calibration import calibrate

fit = calibrate(
    [1.2, 1.4, 1.8, 2.1, 2.4],
    [[1, 0], [1, 1], [1, 2], [1, 3], [1, 4]],
    [10.0, 24.0],
    calfun="logit", bounds=(0.8, 3.1), bounds_const=True,
)
print(fit.weights, fit.control_totals)
```

- 绝对界保留原始权重单位。重复设计的完整样本和每一列复制分析权重分别校准，从各自的原始权重转换上下界。原始零权重行继续保持零。Logit 距离要求绝对界严格包住每个正的原始权重。Raking 距离使用非负权重。
- 线性、raking 和 logit 绝对界使用各自的凸距离，求解器的变量数等于独立控制列数。控制总量无法达到时，完整校准报告误差。使用 `force=True` 可获得带警告的最终迭代与残差。
- survey 4.5 的一阶段公开校准在可行的常规输入上使用 `bounds.const=TRUE` 解释绝对界。它会在目标与样本总量差异较大时重缩放原始权重，Python 在绝对界模式下始终使用原始单位。所测 survey 4.5 的重复设计方法对 `bounds.const=TRUE` 和 `FALSE` 使用相同的乘数界。原生绝对界对照逐列调用的 R 一阶段校准。用 `bounds_const=False` 可复现乘数界。

四组人工数据对照线性、raking、logit、一阶段 Taylor 总量及三列复制权重。所测完整与复制权重最大绝对差小于 `6e-15`，Taylor 协方差误差小于 `6e-14`。本例绝对上界取 2.2 时，与 survey 的重复设计乘数界结果最多相差约 0.176。另用闭式设计核对了目标总体显著放大、不可行约束和 20,000 行校准。 [R 对照脚本](../../validation/survey_absolute_calibration/oracle.R) · [参考结果](../../validation/survey_absolute_calibration/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_survey_absolute_calibration.py
```
