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

## 公式、缺失行与预测

```python
from biomed_parity.rms_ordinal_formula import fit_ordinal_formula

fit = fit_ordinal_formula(
    "outcome ~ rcs(age, 4) * treatment + offset(log_exposure)", observations,
    levels=["severe", "moderate", "well"],
    factor_levels={"treatment": ["control", "active"]},
    weights="weight",
)
print(fit.columns, fit.omitted_rows)
print(fit.predict_proba(new_observations))
```

`fit_ordinal_formula` 接收命名列数据，支持处理编码、数字有序因子的 `scored` 编码、算术表达式、`pol`、`lsp`、`rcs`、带主效应的交互及加性偏移。自动样条结点在取训练子集后估计，计算结点时只考虑该变量缺失。预测复用训练的结点和编码顺序。`subset` 接受零基行号或布尔掩码，`used_rows` 和 `omitted_rows` 对应原数据。`na_action="raise"` 可以拒绝有缺失的训练行。预测以原有顺序返回，输入缺失的行用 `NaN` 占位。

`rcs(age, 4) %ia% rcs(marker, 4)` 保留至少一侧为线性分量的五列交互。两变量都须在公式中有主效应。用 `age %ia% marker` 可在保留各自样条主效应时只加入两者的线性交互。R 对照覆盖两侧样条、样条与因子，以及只加入线性交互，并核对操作数反序后的列顺序。 [rms 变换手册](https://search.r-project.org/CRAN/refmans/rms/help/rcs.html)

rms 8.2-1 的 `orm` 拟合使用公式偏移。在本地对照中，`predict.orm` 新数据概率与省略新行偏移的手算一致。Python 在预测时应用新行偏移，按 R 拟合系数和链接函数直接核对。 [R 公式对照](../../validation/rms_ordinal/formula.R)

### 自定义变换

`gTrans` 使用 `transforms` 注册的 Python 函数。输入是带缺失掩码的一列，输出为行数相同的数值向量或矩阵。用 `OrdinalBasis` 指定列名和从零开始的非线性列号。例如下例将标志物超过阈值的部分记作第二列，在受限交互中将该列视为非线性项。 [rms 变换说明](https://search.r-project.org/CRAN/refmans/rms/html/rms.trans.html)

```python
import numpy as np
from biomed_parity.rms_ordinal_formula import OrdinalBasis, fit_ordinal_formula

def threshold(x):
    return np.ma.column_stack((x, np.maximum(x - 0.3, 0)))

model = fit_ordinal_formula(
    "y ~ gTrans(marker, threshold) + age", data,
    transforms={"threshold": OrdinalBasis(threshold, ("marker", "excess"), nonlinear=(1,))},
)
probabilities = model.predict_proba(new_data)
```

拟合对象保存变换函数，预测时复用。若阈值依赖训练数据，应预先计算并保存在函数中。使用 `np.ma.column_stack` 可保留输入缺失掩码。R 对照覆盖逻辑指示变量、分段线性变换、二次项与双侧自定义受限交互。

## 逐阈值拟合优度

```python
model = fit_ordinal_formula("severity ~ age + marker + cluster(site)", data, compute_gof=True)
for level, z, p in zip(model.gof.thresholds, model.gof.z, model.gof.pvalue):
    print(level, z, p)
```

仅用于精确观察的有序结局。每个阈值对应二元指示量 `Y >= level`。`squared_error` 为预测误差平方和，`expected` 为对应的 Bernoulli 方差之和。将 `1 - 2p` 按方差加权回归到常数和固定设计列上，以加权残差范数为 `standard_deviation`，得到标准化差值与双侧正态 p 值。各阈值单独计算，未做多重比较校正。数组调用可使用 `biomed_parity.ordinal_gof.ordinal_gof(fit, x, y)`，传入拟合时使用的完整行。

此处复现 `rms` 8.2-1 的 `residuals(type="gof")`。在本地普通和簇模型中，R 存储的线性预测值只含固定斜率与参考截距。偏移和病例权重参与拟合，诊断阶段未额外加入偏移或病例权重。簇模型的统计量未对随机效应积分，也未校正簇内相关性，不能作为簇稳健检验解释。[普通模型 R 对照](../../validation/rms_ordinal/formula.R) · [簇模型 R 对照](../../validation/rms_ordinal_mixed/formula.R)

## 删失或只观察到区间的结局

如果结局的支持区间尚未确定，可先用 [自动支持编码](ordinal-censoring.md) 估计并合并区间，再把编码传给 `fit_ordinal`。

公式 `Ocens(lower, upper) ~ age + treatment` 会在删除缺失行后建立支持区间。用 `y_precision` 设置用于数值区间编码的舍入位数，也可以用 `levels` 指定支持集。以 `censoring_convention="rms_8.2-1"` 复现该包的公式结果时，只有精确与右删失观测的资料沿用 Kaplan–Meier 快捷编码，混合删失资料复现该版本的额外阈值移动。两组 R 对照同时检查缺失行、合并尾部、区间支持、系数、协方差和新数据概率。 [R 删失公式对照](../../validation/rms_ordinal/formula-censoring.R)

组内相关或重复测量的结局可在同一公式中使用 `cluster(site)`。 [簇随机效应模型](rms-ordinal-mixed.md)

传入 `upper` 后，`y` 是每行的下界，`upper` 是上界。两端有限时纳入两端对应的级别。数值左删失使用 `(-inf, b)`，右删失使用 `(a, inf)`，有限端点按开放区间解释。可用 `levels` 明确指定数值支持集；省略时使用精确观测值作为支持。字符串结局支持有限区间，可传入顺序明确的 `levels`。

`censoring_convention="rms_8.2-1"` 用于复现该版本在相同支持网格上的单侧删失结果。在映射到开放区间后，该版本还将阈值向区间内移动一级，边缘阈值按现有级别截断。本地拟合、逐行得分及底层索引均核对了差异。默认 `"open"` 沿用手册中的开放端点规则。数值支持由调用者给定或来自精确观测，支持网格以外的尾部类别可由调用者明确纳入。 [R 删失手册](https://cran.rstudio.com/web/packages/rms/rms.pdf) · [rms 8.2-1 阈值索引](https://raw.githubusercontent.com/cran/rms/8.2-1/src/ormidx.f90)

3 组对照覆盖闭区间、单侧删失、病例权重、偏移量和惩罚。兼容模式与公开拟合的最大系数差为 `1.58e-8`，默认模式与独立 R 似然优化的最大系数差为 `1.38e-8`。在所测的两组混合删失中，两种口径的系数最大差约 `0.128`。rms 8.2-1 的有序字符串删失调用在内部中位数运算时报错，已用同序整数编码对照其有限区间拟合。宽区间使用稀疏阈值信息；`full_covariance=False` 可只保留斜率协方差。两套依赖环境的有序回归测试各通过 21 项。 [删失 R 对照](../../validation/rms_ordinal_censored/oracle.R)

精确有序结局的重抽样验证和变量筛选见[有序结局的内部验证](rms-ordinal-validation.md)。
