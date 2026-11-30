# 参数化区间删失生存回归

`fit_interval_parametric` 对应 R `icenReg::ic_par` 的比例风险（PH）、比例优势（PO）和加速失效时间（AFT）模型。基线可选 `exponential`、`weibull`、`loglogistic`、`lnorm`、`gamma` 和 `generalgamma`。同一个拟合可混用准确时间、有限区间、左删失和右删失。 [R 参数模型手册](https://search.r-project.org/CRAN/refmans/icenReg/html/ic_par.html)

```python
import numpy as np
from biomed_parity.interval_parametric import fit_interval_parametric

left = [0, 0.8, 0.9, 1.5, 1.9, 2.8, 3.2, 4, 3.7, 3.5]
right = [0.7, 1, 0.9, np.inf, 2.1, 2.8, 3.8, np.inf, 4.6, np.nan]
dose = np.array([[0], [0], [1], [0], [1], [0], [1], [1], [0], [1]])
fit = fit_interval_parametric(left, right, dose, distribution="weibull", model="ph")

print(fit.coefficients, fit.covariance)
print(fit.survival([1, 3, 5], [1]))
print(fit.quantile([0.1, 0.5, 0.9], [1]))
```

### 延迟入组与右截断

拟合时通过 `entry` 指定入组时间，通过 `right_truncation` 指定纳入所允许的最晚事件时间。两者接受标量或每人一个值，默认分别为零和正无穷。样本取自 `entry < T <= right_truncation`。右删失仍由观测的右端点表示。 [flexsurv 截断参数](https://chjackson.github.io/flexsurv/reference/flexsurvreg.html)

```python
fit = fit_interval_parametric(left, right, dose, entry=0.4, right_truncation=6)
print(fit.survival([1, 3, 5], [1], entry=0.4, right_truncation=6))
print(fit.quantile([0.1, 0.5, 0.9], [1], entry=0.4))
```

区间观测先与纳入窗口求交，再除以该窗口的事件概率。准确时间使用密度除以同一概率。覆盖整个窗口的观测贡献对数似然零。预测默认返回原总体的生存及分位数。传入截断边界即可按指定窗口预测，分位概率 0 和 1 分别返回该窗口的两个端点。

## 输入与统计口径

- 左端点取零表示左删失，右端点取 `np.inf` 或 `np.nan` 表示右删失。准确事件使用正值且左右端点相等。按本地核验的 icenReg 约定，宽度严格小于 `1e-6` 的区间也按中点密度计入似然。其余区间使用区间概率，计算时选用数值更稳定的对数分布概率或对数生存概率。
- `moderators` 为每行一个观测的数值矩阵。一列设计也使用二维矩阵。由基线吸收截距，分类变量由调用方编码。预测传入原设计单位的协变量。省略时使用输入设计的算术均值，包括零权重记录。病例权重参与似然和观测信息，因此整体倍乘权重会改变协方差及对数似然。
- 记 `η = (x − center) @ coefficients`。PH 使用 `S(t | x) = S₀(t)^exp(η)`，PO 使用 `logit S(t | x) = logit S₀(t) + η`，AFT 使用 `S(t | x) = S₀(t / exp(η))`。`survival`、`event_probability` 和 `quantile` 按 NumPy 广播，可成对输入时间和协变量行，也可加一维做网格预测。 [R 预测接口](https://search.r-project.org/CRAN/refmans/icenReg/html/getFitEsts.html)
- `covariance` 是未惩罚的加权负对数似然的观测信息逆，参数顺序为 `baseline_parameters` 后接 `coefficients`，基线参数名称见 `baseline_parameter_names`。用同一权重定义可复现预测及参数尺度。

## Gamma 与广义 Gamma

Gamma 的参数为 `log_shape`、`log_scale`。广义 Gamma 使用 Prentice 参数化 `mu`、`log_s` 和原尺度 `Q`，默认拟合有符号形状。设 `positive_shape=True` 可复现 icenReg 的正形状约束，结果的参数与协方差仍按原尺度 `Q` 返回。零形状为对数正态分布，接近零时用连续展开保持形状影响。Gamma 的下溢尾概率及其分位数按对数概率计算。 [广义 Gamma 参数化](https://chjackson.github.io/flexsurv/reference/GenGamma.html)

icenReg 2.0.16 在广义 Gamma 拟合中将标记为 `Q` 的系数当作 `log(Q)`，公开预测却直接将该值当作形状。将拟合结果的形状指数化后，公开概率与独立分布函数一致。此时包内正形状分位函数仍使用反向 Gamma 尾，Python 预测使用事件概率对应的分位数。对照文件保留包内原始输出以及换算形状后的公开输出。 [icenReg 2.0.16 源码](https://cran.r-project.org/package=icenReg)

## 本地验证

R 4.5.3、icenReg 2.0.16 的 22 组对照覆盖六种分布与三种模型的交叉组合、另外三组负形状广义 Gamma，以及一个仅含基线的加权模型。参数、对数似然及分位时间的最大绝对差分别为 `3.16e-7`、`1.57e-12` 和 `5.84e-7`。协方差相对包内输出的最大绝对差为 `4.04e-5`，相对用基础 R 分布函数及 `numDeriv::hessian` 独立计算的观测信息逆为 `2.29e-8`。负形状用独立 R 极大似然拟合。另将 Gamma 双尾和接近零的有符号广义 Gamma 与 R 对照，并用带权指数模型的闭式解验证似然和协方差。 [R 对照脚本](../../validation/interval_parametric/oracle.R) · [参考结果](../../validation/interval_parametric/expected.json)

另用八组独立 R 条件似然验证六种分布、三种回归模型及混合删失。其中延迟入组加右删失、仅右截断及双侧截断各用 `flexsurvreg` 2.3.2 和 2.4.0 公开接口核对一次，采用 Nelder–Mead 优化公开似然。直接对照的系数和对数似然最大绝对差为 `2.16e-6` 和 `5.43e-11`。八组独立对照的协方差、条件事件概率及条件分位时间最大绝对差为 `1.86e-7`、`1.24e-7` 和 `6.29e-6`。另用带权延迟入组指数模型闭式解及极端尾部进行核验。 [截断 R 对照脚本](../../validation/interval_parametric_truncation/oracle.R) · [截断参考结果](../../validation/interval_parametric_truncation/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error \
    tests/test_interval_parametric.py tests/test_interval_parametric_truncation.py
```
