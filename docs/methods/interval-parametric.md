# 参数化区间删失生存回归

`fit_interval_parametric` 对应 R `icenReg::ic_par` 的比例风险（PH）、比例优势（PO）和加速失效时间（AFT）模型。可选基线分布为 `exponential`、`weibull`、`loglogistic` 和 `lnorm`。同一个拟合可混用准确时间、有限区间、左删失和右删失。 [R 参数模型手册](https://search.r-project.org/CRAN/refmans/icenReg/html/ic_par.html)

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

## 输入与统计口径

- 左端点取零表示左删失，右端点取 `np.inf` 或 `np.nan` 表示右删失。准确事件使用正值且左右端点相等。按本地核验的 icenReg 约定，宽度严格小于 `1e-6` 的区间也按中点密度计入似然。其余区间使用区间概率，计算时选用数值更稳定的对数分布概率或对数生存概率。
- `moderators` 为每行一个观测的数值矩阵。一列设计也使用二维矩阵。由基线吸收截距，分类变量由调用方编码。预测传入原设计单位的协变量。省略时使用输入设计的算术均值，包括零权重记录。病例权重参与似然和观测信息，因此整体倍乘权重会改变协方差及对数似然。
- 记 `η = (x − center) @ coefficients`。PH 使用 `S(t | x) = S₀(t)^exp(η)`，PO 使用 `logit S(t | x) = logit S₀(t) + η`，AFT 使用 `S(t | x) = S₀(t / exp(η))`。`survival`、`event_probability` 和 `quantile` 按 NumPy 广播，可成对输入时间和协变量行，也可加一维做网格预测。 [R 预测接口](https://search.r-project.org/CRAN/refmans/icenReg/html/getFitEsts.html)
- `covariance` 是未惩罚的加权负对数似然的观测信息逆，参数顺序为 `baseline_parameters` 后接 `coefficients`，基线参数名称见 `baseline_parameter_names`。用同一权重定义可复现预测及参数尺度。Gamma、广义 Gamma 和左截断另行验证。

## 本地验证

R 4.5.3、icenReg 2.0.16 的 13 组对照覆盖四种分布与三种模型的交叉组合，以及仅含基线的加权模型。数据含零和分数权重、两种 R 响应表示和极短区间。参数、对数似然及分位时间的最大绝对差分别为 `1.51e-7`、`1.57e-12` 和 `5.84e-7`。协方差相对包内输出的最大绝对差为 `3.92e-5`，相对用基础 R 分布函数及 `numDeriv::hessian` 独立计算的观测信息逆为 `2.53e-8`。另用带权指数模型的闭式解检验了似然、协方差及概率端点。 [R 对照脚本](../../validation/interval_parametric/oracle.R) · [参考结果](../../validation/interval_parametric/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_interval_parametric.py
```
