# 样条生存模型边际标准化的参数 Bootstrap

`bootstrap_standardize_royston_parmar` 为单事件 Royston–Parmar 模型的边际生存、瞬时风险、限制平均生存时间（RMST）及事件时间分位数计算标准误和逐点置信区间，可同时计算场景间的差值或比值。拟合系数按联合渐近正态分布抽样，目标人群的协变量与权重固定。 [flexsurv::standsurv](https://chjackson.github.io/flexsurv/reference/standsurv.html) · [边际标准化的估计量](royston-parmar-standardization.md)

```python
import numpy as np

from biomed_parity.royston_parmar_bootstrap import bootstrap_standardize_royston_parmar
from biomed_parity.royston_parmar_regression import fit_royston_parmar
from biomed_parity.royston_parmar_standardization import RoystonParmarScenario

i = np.arange(1, 71)
x = ((i * 7) % 23 - 11) / 10
arm = i % 2
time = np.exp(1.3 - 0.4 * arm + 0.2 * x + 0.55 * np.sin(3 * i))
right = np.where(i % 5 > 0, time, np.inf)
fit = fit_royston_parmar(time, right, np.column_stack((arm, x)))
scenarios = {
    "control": RoystonParmarScenario(np.column_stack((np.zeros(len(i)), x))),
    "treatment": RoystonParmarScenario(np.column_stack((np.ones(len(i)), x))),
}
result = bootstrap_standardize_royston_parmar(
    fit, [1.0, 3.0, 6.0], scenarios, measure="survival",
    contrast="difference", reference="control",
    n_resamples=200, seed=42, confidence_level=0.90,
)
print(result.contrasts["treatment"].estimate)
print(result.contrasts["treatment"].confidence_intervals)
```

## 抽样与推断

- 默认生成 1,000 组系数，使用原拟合的系数均值与完整协方差，可用 `n_resamples` 与 `seed` 控制。每次抽样对所有场景使用同一组系数，以保留共享拟合引入的相关性。先逐次计算场景间的差值或比值，再汇总区间。
- 已有抽样可通过 `coefficient_draws` 输入。矩阵每行是一组系数，依次排列基线样条系数、位置回归系数及按样条参数编号升序排列的辅助回归系数。指定矩阵时可省略拟合协方差，且不能同时设置 `n_resamples` 或 `seed`。
- `curves` 与 `contrasts` 包含原拟合的点估计、抽样结果的样本标准差及等尾百分位数区间。区间水平由 `confidence_level` 指定，默认为 0.95。端点通过相邻顺序统计量线性插值获得。 [R 样本分位数 type 7](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/quantile.html)
- `curve_draws` 与 `contrast_draws` 保留抽样与评估点的对应关系，行与 `coefficient_draws` 对齐，列与 `evaluation` 对齐。分位数计算遇到无效分布时，该场景的对应抽样行记录为 `NaN`。比值遇到零分母时也记录为 `NaN`。推断逐列使用有限值，只有一个有限值时区间两端等于该值，标准误为 `NaN`。没有有限值时区间和标准误均为 `NaN`。

## 本地验证

R 4.5.3 和 flexsurv 2.3.2 的三个案例覆盖加权比例风险、带内部结点的比例优势和含辅助系数的正态链接，区间水平涵盖 80%、90% 和 95%。逐次比较两条场景曲线与对比，共核对 972 个抽样预测，以及原拟合点估计、标准误和区间。生存及风险率的最大绝对偏差小于 `2e-14`，RMST 小于 `9e-6`，分位数小于 `3.6e-5`。后两者分别涉及数值积分和边际分布求根。 [R 对照脚本](../../validation/royston_parmar_bootstrap/oracle.R) · [参考结果](../../validation/royston_parmar_bootstrap/expected.json)

CRAN 的 flexsurv 2.3.2 在各场景重新抽取系数，场景对比的区间整理还使用固定的 95% 端点列名。对照脚本使用公开接口核对点估计，并逐场景向内部 `boot.standsurv` 传入同一组抽样。标准误与指定水平的百分位数区间由 R 的原始抽样预测计算。 [CRAN 软件包](https://cran.r-project.org/package=flexsurv)

上游 flexsurv 2.4.0 已改为共享抽样，并按置信水平整理列名。在独立的 R 库中安装该版本源码后，对照脚本还确认了三个案例的点估计、标准误和区间与公开的 `standsurv(boot = TRUE)` 一致。 [上游更新记录](https://chjackson.github.io/flexsurv/news/index.html) · [验证使用的源码](https://github.com/chjackson/flexsurv/blob/90e5429d805d26d9dbe371e51b87424791dae53d/R/standsurv.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_royston_parmar_bootstrap.py
```
