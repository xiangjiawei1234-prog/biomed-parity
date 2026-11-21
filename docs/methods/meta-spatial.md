# Meta 回归的空间随机效应

`meta_spatial` 对应 `metafor::rma.mv` 的空间相关结构。在同一分组内，空间随机效应协方差随观测位置间的欧氏距离变化，不同分组的空间项独立。把该空间项和可选的额外随机效应项加到已知抽样协方差 `V` 上，即得边际协方差。 [metafor 空间模型手册](https://wviechtb.github.io/metafor/reference/rma.mv.html)

```python
from biomed_parity.meta_spatial import meta_spatial

result = meta_spatial(
    [0.3, 0.35, -0.2, 0.8, 0.55, 0.05],
    [0.06, 0.05, 0.08, 0.06, 0.07, 0.05],
    coordinates=[[0, 0], [0.5, 0.1], [1.4, 0.1], [0, 0], [0.4, 0.2], [1.3, 0.2]],
    groups=["clinic_a"] * 3 + ["clinic_b"] * 3,
    structure="SPEXP",
    rho=0.8,
)
print(result.tau2, result.fit.inference.confidence_intervals)
```

## 接口与估计

`coordinates` 支持逐行的一维坐标或两列平面坐标。省略 `groups` 时所有观测属于同一分组。同一分组内同一位置的记录共享空间随机效应。令 `d` 为欧氏距离，令 `u = d / rho`，空间协方差是 `tau2` 乘以下表的相关函数。 [metafor 参数定义](https://wviechtb.github.io/metafor/reference/rma.mv.html)

| 结构 | 名称 | 相关函数 |
| --- | --- | --- |
| `SPEXP` | 指数型 | `exp(-u)` |
| `SPGAU` | 高斯型 | `exp(-u**2)` |
| `SPLIN` | 线性截断 | `max(1-u, 0)` |
| `SPRAT` | 有理二次 | `1/(1+u**2)` |
| `SPSPH` | 球形 | `max(1-u, 0)**2 * (1+u/2)` |

`tau2` 是空间方差，`rho` 是与坐标同量纲的距离参数。设为 `None` 的参数由 ML 或 REML 估计。给定距离参数时优化方差。估计距离参数时，在对数尺度搜索方差分量的剖面似然，并比较零和无穷的边界。零距离参数下，同组不同位置的空间效应独立。无穷距离参数下，空间项退化为分组随机截距。估计方差为零时，空间相关系数和待估距离参数返回 `NaN`。当组内无正距离，或空间方差为正且剖面似然在数值上持平时，接口报告距离参数不可识别。对二维线性截断核检查半正定性。

可通过 `moderators` 加入调节变量，通过 `random_intercepts` 或 `covariance_components` 加入额外的随机截距或已知协方差核。`fixed_variances` 为额外项固定方差。结果的 `random_covariance` 和 `random_correlation` 按观测行排列。其 `fit` 提供固定效应推断、边际协方差和对数似然，可继续用于多层预测及条件删除诊断。删除时需要重新估计的空间距离参数仍待扩展。 [多层回归](meta-multilevel.md) · [预测](meta-prediction.md) · [影响诊断](meta-influence.md)

## 本地验证

R 4.5.3 和 metafor 5.0-1 的九个人工场景覆盖五种核、ML 与 REML、部分固定和全部固定的空间参数、同位置观测及额外随机截距。对照空间和边际协方差、方差分量、距离参数、固定效应与 Wald 区间，并核对残差及包含性自由度。在本机主要环境中，距离参数的最大绝对偏差低于 `1.2e-6`，协方差抽查元素低于 `5.6e-7`。边界场景中，R 的额外随机截距方差约为 `2.1e-7`，Python 在非负约束下取零。 [用例](../../validation/meta_spatial/cases.json) · [R 对照脚本](../../validation/meta_spatial/oracle.R) · [参考结果](../../validation/meta_spatial/expected.json)

目前覆盖单个欧氏距离空间项。其他距离度量、预计算距离矩阵以及空间协方差参数的区间仍待验收。

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_meta_spatial.py
```
