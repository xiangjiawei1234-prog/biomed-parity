# 样条生存模型的边际标准化

`standardize_royston_parmar` 将拟合模型用在同一目标人群的不同协变量设定上。它计算边际生存、瞬时风险、限制平均生存时间（RMST）和分位数，也可比较不同设定。 [flexsurv::standsurv](https://chjackson.github.io/flexsurv/reference/standsurv.html) · [样条模型拟合](royston-parmar-regression.md)

```python
import numpy as np
from biomed_parity.royston_parmar_regression import fit_royston_parmar
from biomed_parity.royston_parmar_standardization import (
    RoystonParmarScenario, standardize_royston_parmar,
)

i = np.arange(1, 71)
x = ((i * 7) % 23 - 11) / 10
arm = i % 2
time = np.exp(1.3 - 0.4 * arm + 0.2 * x + 0.55 * np.sin(3 * i))
right = np.where(i % 5 > 0, time, np.inf)
fit = fit_royston_parmar(time, right, np.column_stack((arm, x)))
scenarios = {
    "control": RoystonParmarScenario(np.column_stack((np.zeros(len(x)), x))),
    "treatment": RoystonParmarScenario(np.column_stack((np.ones(len(x)), x))),
}
result = standardize_royston_parmar(
    fit, [1.0, 3.0, 6.0], scenarios, measure="rmst",
    contrast="difference", confidence_level=0.95,
)
print(result.contrasts["treatment"].estimate)
print(result.contrasts["treatment"].confidence_intervals)
```

每个 `RoystonParmarScenario` 接收按拟合顺序编码的 `design`，以及可选的 `ancillary` 和逐行 `weights`。零权重行不参加平均。省略设计列时，相应的线性预测贡献为零。用同一目标人群在不同处置设定之间进行标准化时，分别组成各场景的设计并传入同一组权重。

| `measure` | 估计量 |
| --- | --- |
| `"survival"` | 个体生存概率的加权平均 |
| `"hazard"` | 个体密度之加权平均除以边际生存概率 |
| `"rmst"` | 对边际生存曲线从零积分到指定时点 |
| `"quantile"` | 反解边际分布。此时评估点为介于 0 和 1 的下尾概率 |

`contrast="difference"` 或 `"ratio"` 将其他场景与 `reference` 比较，默认参照首个场景。提供 `confidence_level` 时，使用共享拟合的系数协方差和解析梯度计算 delta 标准误。标准误在原尺度报告。区间支持 `none`、`log`、`loglog` 或 `logit` 变换，差值默认使用原尺度，比例默认使用对数尺度。推断以给定的目标人群和权重为条件。

## 本地验证

R 4.5.3 和 flexsurv 2.3.2 的三组人工场景包括比例风险、比例优势和正态链接、权重与辅助样条系数。九组场景与估计量组合核对点估计、两种对比、标准误和区间。用共同拟合参数核对标准化算法，并用原生拟合复跑估计量。R 以有限差分求 delta 梯度且采用较宽的分位数求根容差。实测点估计差小于 `8e-6`，标准误的绝对偏差小于 `3.4e-4`，区间端点差小于 `8e-5`。Python 的四种解析梯度另用中心差分核验。 [R 参考脚本](../../validation/royston_parmar_standardization/oracle.R) · [参考值](../../validation/royston_parmar_standardization/expected.json)

适用范围为单事件的 Royston–Parmar 拟合。相对生存拟合可叠加人群死亡率表计算全因边际量。多个模型的竞争发生率属于后续范围。 [边际标准化的参数 Bootstrap](royston-parmar-bootstrap.md) · [全因边际标准化](royston-parmar-population.md)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_royston_parmar_standardization.py
```
