# 延迟入组的区间删失比例优势样条

P1 生存方法 `fit_interval_odds_spline` 对应 `regPOspline::po_fit`，估计基线失败优势的单调 I 样条。支持精确、左删失、区间删失及右删失记录的混合，以及逐人延迟入组和病例权重。拟合、预测和绘图均可在 Python 完成。 [regPOspline](https://github.com/luwstat/regPOspline) · [方法论文](https://doi.org/10.1002/bimj.70132)

```python
from biomed_parity.interval_odds_spline import fit_interval_odds_spline
from biomed_parity.interval_odds_spline_plot import plot_interval_odds_spline

fit = fit_interval_odds_spline(left, right, design, entry=enrollment, order=3, n_knots=5)
intervals = fit.confidence_interval(0.95)
prediction = fit.predict([1, 2, 3], [0.35, 1], entry=0.75)
figure, axes = plot_interval_odds_spline(fit)
```

## 迁移口径

令 $O_0(t)$ 为非负 I 样条系数的加权和，个体生存为 $S(t\mid x)=1/(1+O_0(t)\exp(x\beta))$。精确事件使用密度 $f(t)$，有限区间使用 $S(L)-S(R)$，右删失使用 $S(L)$。有延迟入组 $C$ 时，以 $S(C)$ 归一化，并取观测事件区间与 $T>C$ 的交集。回归参数表示失败优势的对数比。

- `order` 是 M 样条阶数。 `knots` 包含左右边界，或者用 `n_knots` 在零和最大有限观测时间加 `0.01` 之间等距取结点。末结点之后失败优势保持常数，预测可保留正的尾部生存质量。
- `entry` 可为标量或每条观测一个值。精确事件必须发生在入组之后。右端为 `inf` 或 `NaN` 表示右删失。有限区间保留原精度，极窄区间用 M 样条积分计算概率。
- 系数、样条系数和可选初始值用原始协变量尺度。省略预测协变量时计算零剖面。给出预测 `entry` 时，生存概率、密度和失败优势按入组时仍存活计算。
- 拟合直接最大化带非负样条约束的观测似然。 `covariance` 按回归系数、样条系数的顺序排列。边界样条系数的行列用 `NaN` 标记，其他项由给定活跃约束的观测信息计算。AIC 与 BIC 使用模型中参数总数，BIC 的样本数是正权重记录数。
- `interval_odds_spline_log_likelihood` 可核对给定参数的似然，`interval_odds_spline_basis` 返回 I 样条和 M 样条。绘图使用可选 Matplotlib，三个面板依次为生存、风险和失败优势。

## 已运行的 R 参考

R 4.5.3、`regPOspline` 0.1.1（源码提交 `5c0dd4b`）及 `nleqslv` 3.3.7。上游 500 人合成数据有 96 个精确事件、98 个左删失、205 个有限区间和 101 个右删失。R 默认容差得到 AIC `1356.765680`，改用 `conv_cri=1e-18` 后与 Python 的 AIC 差为 `3.30e-9`，斜率最大绝对差为 `6.41e-8`。 [上游固定版本](https://github.com/luwstat/regPOspline/tree/5c0dd4b374234f1c930006b6b96017a114369ad6) · [R 默认设置](../../validation/regpo_reference/expected.json)

四种阶数的 I 样条和 M 样条与 R 基函数最大绝对差为 `4.45e-15`。独立 R 似然另对照自定结点的加权延迟入组、等距结点的无截断拟合及上游合成例。三组的对数似然、回归系数和标准误最大绝对差分别为 `6.26e-13`、`5.83e-11` 和 `3.78e-11`。固定系数似然、协方差、Wald 区间及条件预测也参与对照。 [R 对照脚本](../../validation/interval_odds_spline/oracle.R) · [参考输出](../../validation/interval_odds_spline/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_REGPO_REFERENCE_LIB="$PWD/.r-lib/regpo-reference" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_interval_odds_spline.py tests/test_interval_odds_spline_plot.py
```
