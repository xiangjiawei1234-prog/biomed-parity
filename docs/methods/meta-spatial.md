# Meta 回归的空间随机效应

`meta_spatial` 对应 `metafor::rma.mv` 的空间相关结构。在同一分组内，空间随机效应协方差由观测位置间的距离决定。不同分组的空间项独立。把该空间项和可选的额外随机效应项加到已知抽样协方差 `V` 上，即得边际协方差。 [metafor 空间模型手册](https://wviechtb.github.io/metafor/reference/rma.mv.html)

```python
from biomed_parity.meta_spatial import meta_spatial

result = meta_spatial(
    [0.3, 0.35, -0.2, 0.8, 0.55, 0.05],
    [0.06, 0.05, 0.08, 0.06, 0.07, 0.05],
    coordinates=[[0, 0], [0.5, 0.1], [1.4, 0.1], [0, 0], [0.4, 0.2], [1.3, 0.2]],
    groups=["clinic_a"] * 3 + ["clinic_b"] * 3,
    structure="SPEXP",
    rho=0.8,
    profile=True,
)
print(result.tau2, result.tau2_interval, result.fit.inference.confidence_intervals)
```

## 接口与估计

`coordinates` 接受一维坐标或每行对应一个效应的多列坐标矩阵。默认 `distance="euclidean"` 使用欧氏距离。`maximum` 取最大坐标差的绝对值，`manhattan` 取坐标差绝对值之和。`gcd` 接受经度、纬度两列十进制度坐标，通过 WGS84 椭球近似计算距离，`rho` 的单位为公里。经度按 360 度取同余，同一极点的经度视作等价。 [metafor 参数定义](https://wviechtb.github.io/metafor/reference/rma.mv.html) · [sp 的距离定义](https://search.r-project.org/CRAN/refmans/sp/html/spDistsN1.html)

预计算距离可通过 `distance_matrix` 传入。矩阵须有限、对称、非负且对角线为零。默认矩阵行列按效应顺序排列。若矩阵按站点排列，传入 `distance_levels` 指定行列共享的站点顺序，并用 `location_ids` 指定每个效应的站点。矩阵可包含本次拟合未使用的站点。`distance` 也可传入函数，接收整个二维坐标数组并返回按效应行列排列的距离矩阵。 [metafor 源码](https://github.com/wviechtb/metafor/blob/master/R/rma.mv.r)

省略 `groups` 时所有观测属于同一分组。同组距离为零的观测共享空间随机效应。计算包含性自由度时，站点按唯一坐标或显式站点 ID 识别。对未命名的逐行距离矩阵，使用相同的矩阵行识别重复站点。令 `u = d / rho`，空间协方差是 `tau2` 乘以下表的相关函数。

| 结构 | 名称 | 相关函数 |
| --- | --- | --- |
| `SPEXP` | 指数型 | `exp(-u)` |
| `SPGAU` | 高斯型 | `exp(-u**2)` |
| `SPLIN` | 线性截断 | `max(1-u, 0)` |
| `SPRAT` | 有理二次 | `1/(1+u**2)` |
| `SPSPH` | 球形 | `max(1-u, 0)**2 * (1+u/2)` |

`tau2` 是空间方差，`rho` 与距离使用同一单位。设为 `None` 的参数由 ML 或 REML 估计。给定距离参数时优化方差。估计距离参数时，在对数尺度搜索方差分量的剖面似然，并比较零和无穷的边界。零距离参数下，同组不同位置的空间效应独立。无穷距离参数下，空间项退化为分组随机截距。估计方差为零时，待估距离参数返回 `NaN`，稠密空间相关矩阵全为 `NaN`，稀疏路径的相关矩阵返回 `None`。当组内无正距离，或空间方差为正且剖面似然在数值上持平时，接口报告距离参数不可识别。Python 要求随机效应相关矩阵半正定。对可能产生不定相关矩阵的距离与核组合逐组检查，并在拟合时搜索半正定范围。

可通过 `moderators` 加入调节变量，通过 `random_intercepts` 或 `covariance_components` 加入额外的随机截距或已知协方差核。`fixed_variances` 为额外项固定方差。结果的 `random_covariance` 和 `random_correlation` 按观测行排列。其 `fit` 提供固定效应推断、边际协方差和对数似然，可继续用于多层预测及删除诊断。删除诊断默认重估待估的空间参数和额外方差。 [多层回归](meta-multilevel.md) · [预测](meta-prediction.md) · [影响诊断](meta-influence.md)

## 方差与距离的剖面似然区间

设置 `profile=True` 后，`tau2_interval` 和 `rho_interval` 返回空间方差与距离参数的区间，`fit.variance_intervals` 按名称返回空间和额外方差分量的区间。每次固定待求区间的参数，并重新估计其他自由协方差参数。以自由度为 1 的卡方分位数反演似然比，覆盖水平由 `confidence_level` 指定。 [metafor 区间手册](https://wviechtb.github.io/metafor/reference/confint.rma.html)

固定的空间参数及空间方差为零时未识别的距离参数，其区间为 `None`。距离区间沿估计值两侧搜索似然比边界。包含参数域边界的区间可返回 `0` 或 `inf`。例如同一组内只有截距固定效应时，距离参数趋于无穷会使空间项退化为一个随机截距，REML 投影可能使空间方差上限无界。

## 混合空间项

`meta_multivariate_terms` 通过 `spatial_terms` 接收命名的 `MetaSpatialTerm`。各空间项可使用自己的位置、分组、距离和核。可同时加入结局协方差项、连续随机斜率、随机截距和已知协方差核。只拟合空间项或斜率时传入空的 `outcome_terms`。

```python
from biomed_parity.meta_multivariate import meta_multivariate_terms
from biomed_parity.meta_spatial import MetaSpatialTerm

result = meta_multivariate_terms(
    effects, sampling_covariance, {},
    spatial_terms={
        "study": MetaSpatialTerm(coordinates=coordinates, groups=study, structure="SPGAU"),
        "center": MetaSpatialTerm(coordinates=coordinates, groups=center, distance="manhattan"),
    },
    profile={"center": [("range", 0)]},
)
center_variance = result.spatial_parameters["center"].tau2
center_range = result.spatial_parameters["center"].rho
center_interval = result.parameter_intervals["center"][("range", 0)]
```

使用 `("variance", 0)` 选择空间方差区间。计算某个区间时，其他自由参数按同一边际似然重新估计。`random_covariances` 和 `random_correlations` 中的空间矩阵沿输入观测顺序排列。`meta_influence` 删除后重新估计空间项，`deleted_parameters[name]` 的两列按方差、距离排列。对于一般距离和可能非半正定的核，拟合按分组约束相关矩阵的最小特征值。

联合优化使用共享的 ML 或 REML 目标函数。每一步直接计算空间核及参数导数，REML 在残差子空间计算目标函数。每个空间项使用观测数平方量级的矩阵存储。

## 本地验证

R 4.5.3 和 metafor 5.0-1 的九个人工场景覆盖五种核、ML 与 REML、部分固定和全部固定的空间参数、同位置观测及额外随机截距。对照空间和边际协方差、方差分量、距离参数、固定效应与 Wald 区间，并核对残差及包含性自由度。在本机主要环境中，距离参数的最大绝对偏差低于 `1.2e-6`，协方差抽查元素低于 `5.6e-7`。边界场景中，R 的额外随机截距方差约为 `2.1e-7`，Python 在非负约束下取零。 [用例](../../validation/meta_spatial/cases.json) · [R 对照脚本](../../validation/meta_spatial/oracle.R) · [参考结果](../../validation/meta_spatial/expected.json)

另有七组对照覆盖最大坐标距离、三维曼哈顿距离、跨日期变更线的 WGS84 距离、带重复站点和未用站点的命名矩阵，以及自定义加权 Minkowski 距离。WGS84 参考使用 sp 2.2-3。四组使用 `confint.rma.mv` 核对 90% 区间，覆盖联合估计、固定距离、固定空间方差，以及交叉随机截距方差。两个曼哈顿距离场景中，R 报告距离下限低于可搜索范围。本地剖面在零距极限仍在置信集合内，返回下限 0。其余区间端点在本机主要环境中的最大绝对偏差低于 `1.1e-10`。 [用例](../../validation/meta_spatial_distances/cases.json) · [R 对照脚本](../../validation/meta_spatial_distances/oracle.R) · [参考结果](../../validation/meta_spatial_distances/expected.json)

其中两个场景另核对 20 次逐组删除重估，覆盖交叉随机截距的联合估计和已知空间方差下的距离估计。

混合拟合新增四组 metafor 5.2-1 对照，覆盖 `UN/SPEXP`、`GEN/SPEXP`、`SPGAU/SPEXP`、部分固定参数和带索引的预计算距离。另核对两个 90% 区间，分别针对方差和距离。测试还覆盖四次逐组删除重估以及五种核的解析导数。 [用例](../../validation/meta_mixed_spatial/cases.json) · [R 对照脚本](../../validation/meta_mixed_spatial/oracle.R) · [参考结果](../../validation/meta_mixed_spatial/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error \
    tests/test_meta_spatial.py tests/test_meta_spatial_distances.py tests/test_meta_mixed_spatial.py
```

## 稀疏空间协方差

`meta_spatial` 与 `meta_multivariate_terms` 接受 `sparse=True`，也可传入 SciPy 稀疏抽样协方差或已知核。只对同组的地点对计算距离与相关系数。同组重合地点保持完全相关。空间随机协方差、可定义的相关矩阵和拟合边际协方差采用稀疏存储。结局或随机斜率自身的低维参数矩阵仍为普通数组。

单空间项对候选距离参数逐次优化方差。联合模型用当前空间协方差更新分解，用各参数的导数矩阵计算得分。删除诊断仍按被删记录所在的原始坐标重建相关矩阵。稀疏路径的剖面区间与稠密模型使用相同的似然比阈值。

若只有一个大组，指数或高斯核通常仍会产生接近完整的矩阵。需检查半正定性时，逐个组将局部相关矩阵展开进行特征值计算。自定义距离函数和显式距离矩阵仍按输入的完整地点集合处理。小样本剖面区间可能在稠密路径更快。

测试覆盖五种核、固定和自由距离、WGS84、重复地点、两种空间项交叉及与随机斜率或多结局联合拟合。另以 3,000 个独立组，每组 4 条记录，验证 12,000 阶边际协方差中仅存 48,000 个非零项。
