# Venkatraman 全曲线置换检验

`venkatraman_roc_test` 检验两个二分类经验 ROC 曲线在所有操作点是否相同。既可比较同一批受试者的两种评分，也可比较两个独立样本。检验覆盖完整曲线，使用双侧曲线差异统计量。 [pROC 检验手册](https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html) · [成对检验论文](https://doi.org/10.1093/biomet/83.4.835) · [独立样本检验论文](https://pubmed.ncbi.nlm.nih.gov/11129471/)

```python
from biomed_parity.roc_bootstrap import roc_auc
from biomed_parity.roc_venkatraman import venkatraman_roc_test

labels = [0, 0, 0, 1, 1, 1]
first = [1, 3, 5, 2, 4, 6]
second = [1, 2, 6, 3, 4, 5]

result = venkatraman_roc_test(
    labels, first, second, n_permutations=999, random_state=20261122,
)

print(roc_auc(labels, first), roc_auc(labels, second))  # 两个 AUC 均为 2/3
print(result.statistic, result.p_value)  # 曲线差异统计量为 4
```

## 设计与统计口径

- `labels`、`labels_2` 使用 0 表示对照，1 表示病例，每个样本需包含两类。只提供一组标签时默认成对，两列评分按受试者顺序配齐。独立样本传入第二组标签，或用 `paired=False` 指定两组同样的标签顺序但来自不同受试者。
- 成对统计量在每个整数秩阈值核对两组的错分人数，累加绝对差。置换在受试者内交换两组秩，并按 pROC 约定对留在原组的秩加入随机扰动后重新排名。
- 独立样本在各自的秩阈值计算病例与对照的经验分布，将其加权转为分位坐标与错分率。两条错分率曲线在共同分位区间内做线性插值，对绝对差使用梯形求和。置换将两组加扰动的秩合并，分别在病例和对照池内重排并保留各组人数。
- `ties_method` 接受 `first`、`last`、`average`、`min`、`max` 和 `random`。`direction_1` 与 `direction_2` 可设为 `<`、`>` 或 `auto`，两曲线方向不同时会报告提示，统计量仍基于原分数的升序秩。接口针对未平滑的经验评分。
- `unpaired_prevalence="proc"` 复现 pROC 1.19.1 的独立样本权重，即合并病例总数除以第一组人数的两倍。两组人数不等时，该权重随样本顺序而变，极端比例下可能大于 1。`unpaired_prevalence="pooled"` 使用合并病例总数除以两组总人数。返回的 `case_fraction` 记录实际权重。 [pROC 参考实现](https://github.com/xrobin/pROC/blob/master/R/venkatraman.R)
- `p_value` 为置换统计量大于等于观察统计量的比例，极端观测可得到零。默认 2,000 次置换。可用 `random_state` 控制 NumPy 生成的随机数，或用固定计划复现给定置换。

## 固定计划

`PairedROCPermutations` 的 `swap` 矩阵每行是一轮置换，每列是一位受试者，`True` 表示交换。两组 `jitter_1`、`jitter_2` 为原样本顺序的均匀随机数，内部减去 0.5 形成秩扰动。`IndependentROCPermutations` 用 `control_order` 和 `case_order` 提供每轮两类池的零起始排列。每个池按第一组、第二组的顺序拼接，各组内部保留原顺序。随机并列处理另需两张 `tie_breakers` 矩阵，首行提供观察统计量的并列排序键，其余行依次对应各轮置换。

## 本地验证

用 pROC 1.19.1 的公开 `roc.test(method="venkatraman")` 核对九组人工输入和 247 次置换，覆盖成对与独立设计、全部六种并列处理，以及反向和不同方向。另在独立样本统计量中代入合并病例权重，用同一计划核对 59 次置换。成对统计量和全部 p 值逐项一致，独立样本统计量最大绝对差低于 `3e-17`。一组不等人数的案例中，兼容权重和合并权重给出的 p 值分别为 0.25 和 0.28125。 [可复现案例](../../validation/roc_venkatraman/cases.json) · [R 参考脚本](../../validation/roc_venkatraman/oracle.R) · [置换计划及参考值](../../validation/roc_venkatraman/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  python -m pytest -q -W error tests/test_roc_venkatraman.py
```
