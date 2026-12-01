# 半参数区间删失比例风险与比例优势

`fit_interval_regression` 对应 `icenReg::ic_sp` 的 `model="ph"` 和 `model="po"`。它用准确时间、有限区间、左删失和右删失共同估计回归系数和基线生存。基线概率质量位于观测区间最大交集，可指定开闭端点和病例权重。 [icenReg 半参数接口](https://search.r-project.org/CRAN/refmans/icenReg/html/ic_sp.html) · [方法论文](https://www.jstatsoft.org/article/view/v081i12) · [端点定义](interval-censoring.md)

```python
import numpy as np
from biomed_parity.interval_regression import fit_interval_regression

fit = fit_interval_regression(
    [0, 1, 1, 2, 3, 3, 4, 5],
    [1, 2, 1, 4, 4, np.inf, 4, np.inf],
    [0, 1, 0, 1, 0, 0, 1, 1],
    model="ph",
)
print(fit.coefficients, fit.log_likelihood)
print(fit.distribution([1]).survival_bounds([1, 2.5, 4]))
```

## 统计口径

- `moderators` 可以是一列或数值设计矩阵。基线吸收截距。分类列和其他设计列由调用方编码。
- PH 使用 `S(t|x) = S0(t)**exp(x @ beta)`。比例优势采用 icenReg 的生存优势方向，`logit(S(t|x)) = logit(S0(t)) + x @ beta`。
- 每行似然是该人的事件区间概率。基线的有限累积风险增量限制为非负。优化使用解析导数和多个初值，并检查投影梯度。
- `baseline` 为协变量全零时的概率分布，`distribution(row)` 为指定一行的分布。两者均返回每个最大交集的质量和生存概率界。就给定的拟合质量而言，界限来自每个交集内事件位置尚未确定的部分。

## 分层基线

传入每个观测的 `strata`，例如研究中心。每层以本层的最大交集拟合基线，所有层联合估计同一组回归系数。用于估计斜率的层内协变量对比必须合起来满秩。只有一个支持区间的层保留其分布，对系数的似然贡献为常数。只含零权重行的层不进入拟合。

```python
fit = fit_interval_regression(left, right, design, strata=sites, weights=case_weights)
site_baseline = fit.baselines["site-a"]
site_prediction = fit.distribution(profile, stratum="site-a").survival_bounds(times)
```

分层接口沿用 `ic_sp` 的 PH 和 PO 链接。每层基线单独估计的 PH 定义也用于 Stata 的 `stintcox`。 [icenReg 方法](https://www.jstatsoft.org/article/view/v081i12) · [Stata 分层接口](https://www.stata.com/manuals/ststintcox.pdf)

## 延迟入组

用 `entry` 传入逐人入组时点，或为所有观测指定同一时点。每行按严格存活至入组后计算条件似然。拟合取观测事件区间与入组窗口的交集，排除在入组时刻及之前发生的事件。若一条记录只说明已入组，其似然贡献为 1。分层拟合在本层建立支持区间，并在所有有信息的层联合估计斜率。

```python
fit = fit_interval_regression(left, right, design, entry=enrollment, strata=sites, model="ph")
distribution = fit.distribution(profile, stratum="site-a")
conditional_bounds = distribution.survival_bounds(times, entry=prediction_entry)
```

支持区间按观测端点和入组时点切分，使每个区间的观测与入组关系固定。PH 在最早入组前将基线生存归一为 1。若早期风险集耗尽且随后仍有入组，可能只有趋近的条件似然上确界。对这种 PH 结构抛出异常。PO 在观测区间概率与存活至入组的归一项中分别使用生存优势链接。 [PH 条件似然](https://doi.org/10.1111/j.0006-341X.2002.00064.x) · [非参数极大似然的存在性](https://doi.org/10.1111/j.1467-9868.2005.00516.x) · [条件生存界](interval-censoring.md)

## 对照与范围

R 4.5.3 和 icenReg 2.0.16 的六组人工数据对照包括一至两个协变量、分数权重、端点组合及多种删失。最大绝对偏差为系数 `2.1e-6`、对数似然 `5.6e-11`、生存概率 `9.0e-7`。生存对照包括全零及非零协变量。 [本地 R 脚本](../../validation/interval_regression/oracle.R) · [参考输出](../../validation/interval_regression/expected.json)

分层用独立的 R 似然枚举最大交集并优化概率质量。两层 PH、三层 PO 和单层对照中，系数、对数似然和预测生存的最大绝对差分别为 `8.60e-8`、`4.12e-13` 和 `2.85e-8`。单层另外调用 `icenReg::ic_sp` 验证。分层病例及整群 Bootstrap 可同时核对系数协方差和各层预测。 [分层 R 脚本](../../validation/interval_regression_stratified/oracle.R) · [参考输出](../../validation/interval_regression_stratified/expected.json) · [Bootstrap 预测](interval-survival-bootstrap.md)

延迟入组另核对单层 PH 与带分数权重的两层 PO。独立 R 端点枚举及条件似然涵盖横跨入组的区间、精确事件、右删失及两种端点开闭组合，使用 nloptr 2.2.1 求解。回归系数、对数似然及预测生存界的最大绝对差分别为 `2.19e-7`、`1.11e-12` 和 `5.04e-8`。精确事件与右删失的特例另对照 `survival::survfit` 的入组时间并列。 [延迟入组 R 脚本](../../validation/interval_regression_entry/oracle.R) · [参考输出](../../validation/interval_regression_entry/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error \
  tests/test_interval_regression.py tests/test_interval_regression_stratified.py tests/test_interval_regression_entry.py
```
