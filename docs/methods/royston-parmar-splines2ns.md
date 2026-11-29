# `splines2ns` 自然样条参数与预测

从 flexsurv 的 `spline="splines2ns"` 模型提取样条结点和系数后，可在 Python 直接计算生存分布及分位数。结点向量包含两端边界，在模型拟合所用的对数或原始时间尺度上排列。`gamma` 最后一轴顺序为显式截距、随后由 `naturalSpline(intercept=FALSE)` 定义的样条系数。可逐行传入结点与系数。 [flexsurv 样条模型](https://chjackson.github.io/flexsurv/reference/flexsurvspline.html)

```python
from biomed_parity.royston_parmar import royston_parmar, royston_parmar_basis_transform

knots = [-2, 3]
gamma = [-1, 1.4]
distribution = royston_parmar([1, 3, 5], gamma, knots=knots, spline="splines2ns")
transform = royston_parmar_basis_transform(knots, source="splines2ns", target="rp")
rp_gamma = transform @ gamma
print(distribution.survival)
```

也可将 `spline="splines2ns"` 传给 `royston_parmar_quantile`，包括上尾及对数概率。`royston_parmar_basis_transform` 双向返回线性变换 \(M\)，可用 \(M\Sigma M^\top\) 转换对应样条系数的协方差。它从三次 B 样条的两端零曲率约束构造归一化自然基，在共同的结点上与 Royston–Parmar 基对齐。两套自然基在边界外均按线性尾部延伸。 [Wang 和 Yan 补充材料](https://jds-online.org/journal/JDS/article/1243/file/9197)

本地 flexsurv 2.4.0、splines2 0.5.4 对照包含五组共有结点及三组逐行结点系数，含零至三个内结点、三种链接、两种时间尺度和边界外预测。直接 R 分布值的最大绝对差为 `9.95e-14`。最大分位数相对差为 `8.42e-14`，出现在约 57,784 的上尾。 [R 对照脚本](../../validation/royston_parmar_splines2ns/oracle.R)

## 回归拟合与不确定性

`fit_royston_parmar(..., spline="splines2ns")` 在所选基上拟合并返回系数及协方差。位置回归的列乘以截距基。`ancillary={1: x1, 2: x2}` 可为不同样条基列传入不同的协变量矩阵。`initial` 按基线系数、位置回归、辅助基编号升序排列，使用模型选定的参数基。可用 `royston_parmar_log_likelihood(..., spline="splines2ns")` 对行别参数重新计算似然。拟合结果可用于个体条件预测、边际标准化、竞争风险和多状态工作流。 [回归主接口](royston-parmar-regression.md)

三组公开 `flexsurvspline` 拟合对照覆盖带权风险模型的两个辅助基和多个位置协变量、正态模型的混合删失，以及优势模型的延迟入组。默认初值下的对数似然最大绝对差为 `5.24e-11`，最大系数差为 `8.74e-6`。混合删失组中，相对独立 R 高阶差分协方差，公开 R 和 Python 的相对 Frobenius 差分别约为 `9.00e-5` 和 `1.88e-7`。两套 Python 环境均通过 14 项相关专项测试。 [拟合 R 对照](../../validation/royston_parmar_splines2ns_fit/oracle.R)
