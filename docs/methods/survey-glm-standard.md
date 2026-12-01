# 调查 GLM 的标准分布与链接

`svyglm` 使用重复权重计算方差，`svyglm_taylor` 使用 Taylor 线性化。两者使用相同的分布、链接、偏移量及可行步长规则。协变量使用数值列，因子由调用方先展开为设计列。 [R 的分布与链接](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/family.html) · [重复权重 GLM](survey-glm.md) · [Taylor GLM](survey-glm-taylor.md)

| `family` | 支持的 `link`，默认值列在首位 |
| --- | --- |
| `gaussian` | `identity`、`log`、`inverse` |
| `binomial`、`quasibinomial` | `logit`、`probit`、`cauchit`、`log`、`identity`、`cloglog` |
| `poisson`、`quasipoisson` | `log`、`identity`、`sqrt` |
| `gamma` | `log`、`identity`、`inverse` |
| `inverse.gaussian` | `1/mu^2`、`inverse`、`identity`、`log` |
| `quasi` | `identity`、`log`、`inverse`、`logit`、`probit`、`cauchit`、`cloglog`、`sqrt`、`1/mu^2` |
| `negative_binomial` | `log`、`identity`、`sqrt` |

二项和准二项的响应可为 0 到 1 的比例向量，也可为成功数和失败数两列。分组响应的试验总数进入完整样本权重。重复拟合默认保留试验总数，`grouped_replication="survey"` 使用 survey 4.5 的比例重复拟合。逆高斯响应必须为正，方差函数为均值的立方。部分链接需要可行的初始均值，可用 `start` 提供系数。

`family="quasi"` 的 `variance` 接受 `"constant"`、`"mu(1-mu)"`、`"mu"`、`"mu^2"`、`"mu^3"`。省略时使用常数方差。负二项模型用 `theta` 给出固定正形状，方差为 $\mu + \mu^2/\theta$，对应 `MASS::negative.binomial(theta)`。 [R 准似然](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/family.html) · [MASS 固定形状负二项](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/negative.binomial.html)

```python
from biomed_parity.survey_glm_taylor import svyglm_taylor

fit = svyglm_taylor(values, covariates, sampling_weights, psu=clusters,
                   strata=strata, family="inverse.gaussian")
estimated = fit.predict(new_covariates, offset=new_offset, type="response", vcov=True)
```

Taylor 预测的响应尺度协方差使用逆链接的导数。拟合使用线性预测量上的偏移，在预测时用 `offset` 为各剖面明确指定。R 对照先取得链接尺度的预测和协方差，再加入查询偏移量、应用 R 分布对象的逆链接及导数。

27 组直接 `survey::svyglm` 对照覆盖两种设计方差、分层与有限总体校正、调查域、分组比例和带偏移量的预测。其中五组一般准似然覆盖所有内置方差函数，四组固定形状负二项覆盖三种链接。系数、设计协方差和响应尺度预测的最大绝对差分别为 `3.56e-15`、`1.78e-15` 和 `8.44e-15`。 [R 脚本](../../validation/survey_glm_standard/oracle.R) · [参考输出](../../validation/survey_glm_standard/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_survey_glm_standard.py
```
