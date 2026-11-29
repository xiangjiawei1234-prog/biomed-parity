# 调查 Gamma 回归的恒等和倒数链接

`svyglm_taylor` 和 `svyglm` 的 `family="gamma"` 支持 `link="identity"`、`link="inverse"` 和默认的 `link="log"`。链接作用于同一个设计矩阵与偏移量形成的线性预测量。Taylor 入口按抽样设计线性化，重复权重入口用全样本系数初始化各次重拟合。 [R survey 手册](https://search.r-project.org/CRAN/refmans/survey/html/svyglm.html) · [R Gamma 链接](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/family.html)

```python
from biomed_parity.survey_glm_taylor import svyglm_taylor

fit = svyglm_taylor(
    [1.4, 2.6, 1.7, 3.1, 2.9, 2.4],
    [-0.7, -0.2, 0.1, 0.4, 0.6, 1.0],
    [1, 2, 1, 1.5, 1.5, 1],
    family="gamma", link="inverse", start=[0.5, 0.0],
)
print(fit.predict([0, 0.5], type="response", vcov=True).estimate)
```

Gamma 方差函数为 \(V(\mu)=\mu^2\)。恒等链接给出 \(\mu=\eta\) 和 \(d\mu/d\eta=1\)，倒数链接给出 \(\mu=1/\eta\) 和 \(d\mu/d\eta=-\mu^2\)。拟合以工作权重 \(w(d\mu/d\eta)^2/\mu^2\) 更新系数。可用 `start` 按系数顺序提供产生有限正均值的起点。默认以观察响应初始化均值，若首次系数更新越出定义域则提示提供起点。已有可行系数时会折半越界步长。Taylor 协方差沿用 R 的最终工作残差和末轮工作权重，响应预测协方差以逆链接的导数作 delta 变换。

本地 R 4.5.3、survey 4.5 的 8 组合成案例覆盖两种链接、分层多阶段抽样、有限总体修正、零病例权重、调查域、无截距、偏移量和 18 次重复权重重拟合。两组 R 调用实际触发步长折半。系数、设计协方差和响应协方差的最大绝对差分别为 `4.06e-14`、`7.49e-16` 和 `5.33e-15`。另对仅截距的情形核对加权均值及其倒数。 [R 对照脚本](../../validation/survey_gamma_links/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_survey_gamma_links.py
```
