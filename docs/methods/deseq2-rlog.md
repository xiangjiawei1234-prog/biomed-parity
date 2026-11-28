# DESeq2 固定离散度的正则化对数变换

`rlog` 实现 DESeq2 `rlog(blind=FALSE)` 使用已有离散度趋势和先验方差的分支。它将计数转换到以 2 为底的对数尺度，可用于样本聚类和探索性分析。各特征拟合负二项模型，以归一化因子作偏移项，样本效应向特征截距收缩。 [DESeq2 用户指南](https://www.bioconductor.org/packages/release/bioc/vignettes/DESeq2/inst/doc/DESeq2.html#regularized-log-transformation) · [原始论文](https://doi.org/10.1186/s13059-014-0550-8)

```python
from biomed_parity.rlog import rlog

fit = rlog(
    [[1, 0, 2], [20, 31, 17]],
    dispersion_fit=[0.6, 0.12],
    beta_prior_variance=0.9,
    size_factors=[0.85, 1.3, 0.92],
)
new = rlog(
    [[3], [24]],
    dispersion_fit=[0.6, 0.12],
    beta_prior_variance=fit.beta_prior_variance,
    size_factors=[1.1],
    intercept=fit.intercept,
)
print(new.transformed)
```

- `counts` 的行是特征，列为样本，值为非负 32 位整数。`dispersion_fit` 使用按该行排列的趋势拟合离散度，对应 DESeq2 的 `dispFit`。`beta_prior_variance` 是对数底数为 2 的样本效应先验方差，可提供正数或省略并由数据估计。
- `size_factors` 按样本排列。`normalization_factors` 可提供同形的逐特征逐样本因子，且优先使用。省略两者时使用单位因子。拟合截距至少需要两个样本，冻结截距支持单个新样本。
- `transformed` 与输入矩阵同形。`intercept` 保存每个特征的拟合或冻结截距，可与同一特征顺序的离散度和先验方差复用。拟合阶段的全零特征及冻结阶段的非有限截距对应零变换值和负无穷截距。冻结阶段具有有限截距的全零特征仍参与变换。`converged` 按特征记录数值拟合状态，跳过的特征或达到数值停止限制的特征标为 `False`。
- 加权更新将拟合均值下限设为 0.5，并沿用 DESeq2 对行内偏差变化的停止条件。冻结应用时，样本共同参与每行的停止判定。 [DESeq2 rlog 实现](https://github.com/thelovelab/DESeq2/blob/devel/R/rlog.R)

自动先验使用各特征的归一化均值 \(m_g\) 与离散度 \(\alpha_g\)，以 \((1/m_g+\alpha_g)^{-1}\) 对加 0.5 后的绝对对数偏差加权。取加权第 95 百分位并除以标准正态分布第 97.5 百分位，所得值平方即方差。冻结截距时，权重和中心沿用归一化因子乘入截距之前的均值。估计方差为零或权重不可确定时，可传入已知先验方差。 [DESeq2 手册](https://bioconductor.org/packages/release/bioc/manuals/DESeq2/man/DESeq2.pdf)

## 本地验证

R 4.5.3、DESeq2 1.50.2 的公开 `rlog` 对照包含 4 组固定先验和 3 组自动先验，覆盖拟合和冻结截距、两种因子、零计数行、零离散度以及单样本弱先验分支。自动先验方差与变换值的最大绝对差分别为 `2.67e-15` 和 `6.67e-15`。主要与最低依赖环境均通过 21 项测试。 [R 对照脚本](../../validation/rlog/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_rlog.py
```
