# 汇总分析的相关随机斜率

`meta_random_slopes` 对应 `metafor::rma.mv` 的 `GEN` 和 `GDIAG` 结构。每个随机斜率项独立定义分组和数值设计列。它向同组记录的边际协方差加入 $Z G Z^T$，不同项可使用嵌套或交叉分组。已知抽样协方差可包含跨研究元素。 [metafor 随机斜率说明](https://wviechtb.github.io/metafor/reference/rma.mv.html)

```python
from biomed_parity.meta_random_slopes import MetaRandomSlopeTerm, meta_random_slopes

result = meta_random_slopes(
    effects, sampling_covariance,
    {
        "study": MetaRandomSlopeTerm(study_id, followup, structure="GEN"),
        "centre": MetaRandomSlopeTerm(centre_id, dose, structure="GDIAG"),
    },
    moderators=design,
    method="REML",
)
print(result.random_covariances["study"])
print(result.fit.inference.confidence_intervals)
```

`GEN` 估计随机系数的半正定协方差，`GDIAG` 估计对角方差。`intercept=False` 关闭该随机项的截距，固定效应截距由外层选项控制。分组内的预测列可以随时间或剂量变化。协方差按输入单位返回，`covariance` 可指定某个随机项的整块已知矩阵。多个待估随机项和可选的标量方差分量联合拟合。重合项导致方差分量不可识别时抛出异常。

两种似然均复用 GLS 与现有的系数推断。使用 `test="t", dfs="contain"` 时，按固定调节项在哪些随机分组内保持常数计算自由度。零方差随机系数的相关系数为 `NaN`。 [多层拟合](meta-multilevel.md) · [多结局协方差](meta-multivariate.md)

四组 metafor 5.0-1 的直接对照覆盖相关随机截距与斜率、无随机截距的两个斜率、交叉 `GEN` 与 `GDIAG` 项、整块固定的协方差、抽样协方差中的跨研究相关及包含性自由度。随机协方差、固定效应系数及对数似然的最大绝对差分别为 `1.12e-7`、`6.40e-9` 和 `3.68e-12`。 [R 脚本](../../validation/meta_random_slopes/oracle.R) · [参考输出](../../validation/meta_random_slopes/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_meta_random_slopes.py
```
