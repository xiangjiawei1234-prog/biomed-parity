# 固定灵敏度或特异度的 ROC 曲线比较

`bootstrap_roc_point_test` 对应 pROC 的 `roc.test(method="specificity")` 和 `roc.test(method="sensitivity")`。给定特异度时比较灵敏度，给定灵敏度时比较特异度。两条曲线可以使用相同受试者或互相独立的样本，并可分别选择经验曲线或平滑方法。 [pROC 检验手册](https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html) · [ROC 坐标](roc-thresholds.md) · [平滑 ROC](roc-smoothing.md)

```python
from biomed_parity.roc_point_test import ROCPointSmoothing, bootstrap_roc_point_test

labels = [0, 1, 0, 1, 0, 1, 0, 0, 1, 0]
first = [0.2, 0.3, 0.7, 0.8, 0.1, 0.9, 0.4, 0.5, 0.6, 0.8]
second = [0.3, 0.5, 0.6, 0.7, 0.1, 0.8, 0.4, 0.9, 0.5, 0.8]
result = bootstrap_roc_point_test(
    labels, first, second, specificity=0.8, random_state=92,
    smoothing_2=ROCPointSmoothing("density", n=64),
)
print(result.estimate_1, result.estimate_2, result.standard_error, result.p_value)
```

- 只提供一组标签时默认配对。独立第二组样本通过 `labels_2` 传入。对同标签次序的独立样本也可显式设置 `paired=False`。
- `smoothing_1` 和 `smoothing_2` 分别控制如何重拟合。可选 `binormal`、`density`、`fitdistr`、`logcondens` 或 `logcondens.smooth`。省略平滑设置时使用经验曲线。参数估计沿用现有 [核密度与对数凹平滑](roc-smoothing.md) 和 [参数分布平滑](roc-parametric.md) 入口。
- 每条曲线默认依据较高分数识别病例。`direction_1="auto"` 或 `direction_2="auto"` 基于各自原始样本确定方向后固定用于重抽样。`percent=True` 将固定比例及返回坐标、AUC 和标准误放在 0–100 尺度。
- 精确命中多个坐标时取 pROC 规定的第一个特异度点或最后一个灵敏度点，非精确匹配使用相邻点线性插值。

默认分层重抽样保持各曲线的病例和对照样本量。配对曲线在每次抽样共享同一组索引。指定 `bootstrap_indices_1` 可重放抽样。独立曲线可分别指定两张零基索引矩阵。两张矩阵应有相同行数，各自列数应为相应样本量。只传其中一张时，以该矩阵的行数为另一组独立生成抽样。任一曲线无法拟合时整次抽样舍弃。

标准误为两曲线同一次抽样所得坐标差的样本标准差。统计量为原始曲线坐标差除以此标准误，支持双侧或单侧标准正态检验。结果的 `estimate_1` 和 `estimate_2` 是比较的坐标，`auc_1` 和 `auc_2` 单独保留 pROC 返回的面积。坐标差和标准误同为零时，pROC 在两条 AUC 相同且所有有效抽样差均为零的情况下返回统计量零。 [pROC Bootstrap 运算](https://github.com/xrobin/pROC/blob/v1.19.1/R/bootstrap.R)

## 本地验证

用 R 4.5.3、pROC 1.19.1、MASS 7.3-65 和 logcondens 2.1.9 验证 9 个合成场景，共 387 次固定抽样。覆盖经验曲线、混合经验和核密度、独立参数分布和对数凹平滑、双正态、百分制及零方差边界。参考脚本逐次重拟合并调用公开 `roc.test()`。两端均舍弃 25 次抽样。在 0–1 尺度上，原始坐标、差值及标准误最大绝对偏差低于 `1.2e-14`，检验统计量和 p 值低于 `2e-14`。 [用例](../../validation/roc_point_test/cases.json) · [R 参考脚本](../../validation/roc_point_test/oracle.R) · [参考值](../../validation/roc_point_test/expected.json)

当前推断使用从重抽样数据重拟合的曲线。外部给定的固定密度与自定义分布未进入此入口。pROC 在个别退化的双正态曲线上可能于求取坐标时终止，数值对照覆盖参考检验可用的场景。 [双正态端点约定](roc-smoothing.md)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_roc_point_test.py
```
