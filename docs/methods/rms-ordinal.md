# 有序结局的累积概率回归

`fit_ordinal` 从编码好的斜率设计拟合有序结局。模型用 \(P(Y\geq y_j\mid X)=F(\alpha_j+X\beta+\mathrm{offset})\) 表示超过各级的概率，截距按结局级别严格递减。`family` 支持 logistic、probit、loglog、cloglog 和 cauchit。`levels` 可给出自定义级别顺序。返回阈值截距、斜率、观测信息协方差和惩罚前后的对数似然。 [rms `orm` 手册](https://search.r-project.org/CRAN/refmans/rms/html/orm.html)

```python
from biomed_parity.rms_ordinal import fit_ordinal

fit = fit_ordinal(
    [[1], [2], [3], [4], [2], [3], [4], [5], [5]],
    ["none", "mild", "mild", "severe", "none", "severe", "mild", "severe", "none"],
    levels=["none", "mild", "severe"], penalty=.5,
)
print(fit.predict_exceedance([[3], [5]]))
print(fit.predict_proba([[3], [5]]))
print(fit.predict_mean([[3], [5]], scores=[0, 1, 3]))
```

位置设计省略截距列，`x=None` 拟合仅阈值模型。病例权重可为分数，每个级别需有正权重。`normwt=True` 把权重和调整为输入行数。偏移量按链接尺度给出。惩罚仅作用于斜率，支持各列惩罚因子和共同半正定矩阵，也可用 `categorical_blocks` 生成处理编码因子的默认惩罚。默认返回全部协方差；`full_covariance=False` 用带状阈值信息和 Schur 补计算斜率协方差，内存随阈值数线性增长。预测概率按级别顺序排列，`predict_mean` 对数字级别或自定义分值取条件期望。

本地 R 4.5.3、rms 8.2-1 的 7 组公开 `orm.fit` 对照覆盖五种链接、普通及归一化权重、零权重、偏移量、分类组惩罚、字符串顺序、仅阈值及二元特例。系数与协方差的最大绝对差分别为 `3.33e-9` 和 `4.56e-11`，类别概率最大绝对差为 `1.06e-9`。另核对 511 个阈值的斜率推断以及极端预测概率。最低依赖环境通过 15 项专项测试。 [R 对照脚本](../../validation/rms_ordinal/oracle.R)
