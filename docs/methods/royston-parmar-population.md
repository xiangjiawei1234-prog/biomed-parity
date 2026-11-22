# 相对生存模型的全因标准化

给 `RoystonParmarScenario` 提供 `population_mortality`，`standardize_royston_parmar` 将相对生存拟合和目标人群死亡率表结合，计算边际全因生存、瞬时风险、限制平均生存时间和事件时间分位数。场景沿用已有的目标人群权重、共享拟合的差值或比值，以及 delta 区间和参数 Bootstrap。 [flexsurv 标准化说明](https://chjackson.github.io/flexsurv/reference/standsurv.html) · [相对生存拟合](royston-parmar-relative.md) · [人群死亡率表](population-mortality.md)

```python
import json
from pathlib import Path

import numpy as np

from biomed_parity.population_mortality import PopulationMortality
from biomed_parity.royston_parmar_regression import fit_royston_parmar
from biomed_parity.royston_parmar_standardization import RoystonParmarScenario, standardize_royston_parmar

training = json.loads(Path("validation/royston_parmar_relative/cases.json").read_text())[0]
spec = json.loads(Path("validation/royston_parmar_population/cases.json").read_text())
right = [np.inf if t is None else t for t in training["right"]]
fit = fit_royston_parmar(
    training["left"], right, training["design"], knots=training["knots"],
    entry=training["entry"], weights=training["weights"], ancillary={1: training["ancillary"]},
    background_hazard=training["background"],
)
population = PopulationMortality.from_table(
    spec["age_breakpoints"], spec["calendar_breakpoints"], spec["hazards"],
    spec["age"], spec["calendar"], strata=spec["strata"],
)
scenarios = {
    f"at{x}": RoystonParmarScenario(
        np.full((len(population), 1), x), {1: np.asarray(spec["ancillary"])[:, None]},
        spec["weights"], population_mortality=population,
    )
    for x in spec["scenario_x"]
}
result = standardize_royston_parmar(
    fit, spec["times"], scenarios, measure="survival",
    contrast="difference", confidence_level=0.95,
)
print(result.curves["at0.0"].estimate)
print(result.contrasts["at0.8"].confidence_intervals)
```

- 先对每位目标人群的个体净生存与背景生存求乘积，再对乘积加权平均。边际全因风险以仍存活的个体加权，个体风险为背景与超额风险之和。零时点的超额分量沿用样条接口约定，零时点的背景分量取初始率。其他时点的死亡率表断点取新时段的风险率。
- 一条人口死亡率轨迹可应用于所有场景行，多条轨迹须与该场景的设计和权重行对齐。参数不确定性来自同一超额风险拟合，人口死亡率和人群权重固定。
- RMST 在样条结点与背景率变点之间分段积分。分位数由边际全因生存曲线求根。分位数的 delta 推断使用估计点的边际密度，恰在背景率不连续处的正态近似需要谨慎解释。
- 省略各场景的 `population_mortality` 可得到净生存及对应的净分布估计。场景对比要求统一使用净分布或全因分布。 [标准化及不确定性接口](royston-parmar-standardization.md) · [参数 Bootstrap](royston-parmar-bootstrap.md)

## 本地验证

在 flexsurv 2.4.0 对照两个加权场景的全因生存、风险、RMST、分位数及差值。独立 R 积分逐段处理年龄和历年换档，另用 Richardson 导数核对生存和瞬时风险的标准误及置信区间。Python 另对四种估计量和比值对比验证了解析梯度，并用恒定超额及背景风险的闭式结果核对 Bootstrap 输出。 [R 参考脚本](../../validation/royston_parmar_population/oracle.R) · [人工病例](../../validation/royston_parmar_population/cases.json)

本例中，R 公开接口的 RMST 与精确分段积分相差小于 `2.7e-7`，分位数相差小于 `2.6e-5`。其背景风险使用 `0.001` 个单位的前向差分，查询点距换档不足该步长时，案例中的风险差约为 `7.73e-4`。生存及风险标准误的差异可用相同的前向背景风险和单侧系数数值导数复现。R 公开的全因加权 RMST 和分位数使用名为 `weights` 的列，参考脚本按该版本同时传入 `(weights)` 和同值的 `weights`。

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_FLEXSURV_REFERENCE_LIB="$PWD/.pytest_cache/flexsurv-audit-lib" \
  .venv/bin/python -m pytest -q -W error tests/test_royston_parmar_population.py
```
