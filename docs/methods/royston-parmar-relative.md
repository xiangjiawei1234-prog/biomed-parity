# Royston–Parmar 相对生存回归

当目标人群的期望死亡率已知时，`fit_royston_parmar(..., background_hazard=...)` 用全因死亡记录拟合超额风险。在生存时间尺度相同的前提下，总体风险等于人群背景风险加超额风险，个体总生存率等于背景生存率乘以模型的净生存率。此入口对应 flexsurv 的 `bhazard`。 [flexsurv 回归说明](https://chjackson.github.io/flexsurv/reference/flexsurvreg.html) · [相对生存原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5868723/)

```python
import json
from pathlib import Path

import numpy as np

from biomed_parity.royston_parmar_regression import fit_royston_parmar

data = json.loads(Path("validation/royston_parmar_relative/cases.json").read_text())[0]
upper = np.array([np.inf if t is None else t for t in data["right"]])
population = np.array([np.nan if h is None else h for h in data["background"]])
fit = fit_royston_parmar(
    data["left"], upper, np.asarray(data["design"]), knots=data["knots"],
    entry=data["entry"], weights=data["weights"], background_hazard=population,
    ancillary={1: data["ancillary"]},
)
print(fit.relative_survival, fit.coefficients, fit.log_likelihood)
net = fit.predict([1, 3, 5], design=[1], ancillary={1: [0]}, entry=0.3)
print(net.survival, net.hazard)
```

- 精确死亡事件传该时点的人群瞬时死亡率。各行风险率与分析时间使用相同计量单位。
- 左删失和区间删失传背景人群在相应区间内的条件死亡概率，范围为 0 至 1。发生延迟进入时，从区间左端点和进入时点中较晚的一项开始计算。
- 右删失行的背景值可用 `np.nan`。总体条件生存概率中的背景部分是已知常数，拟合保留与模型参数有关的对数似然。拟合输出的风险、生存、分位数和条件预测描述超额死亡率对应的净分布。
- 背景值按原始数据的行顺序传入。拟合支持频数或分数权重、样条协变量及辅助参数，与常规样条回归共用参数顺序。提供背景值时，拟合对象的 `relative_survival` 为 `True`。
- 人群死亡率表能生成各记录所需的背景值和未来预测轨迹。预测时可在目标人群上把背景死亡率与拟合的超额风险结合。 [人群死亡率表](population-mortality.md) · [全因标准化](royston-parmar-population.md)

## 本地验证

在两组公开 flexsurv 拟合中核对 132 条人工记录，另用独立 R 似然对照 10 条固定参数记录，覆盖三种样条链接。拟合系数最大绝对差为 `2.27e-7`，净分布输出最大差为 `1.04e-7`。区间删失使用独立 R Richardson 数值 Hessian 核对协方差。flexsurv 2.4.0 修正了背景死亡率与延迟进入同时存在时的拟合问题，旧版的该路径用独立 R 似然覆盖。 [上游更新记录](https://chjackson.github.io/flexsurv/news/index.html) · [R 对照脚本](../../validation/royston_parmar_relative/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_FLEXSURV_REFERENCE_LIB="$PWD/.pytest_cache/flexsurv-audit-lib" \
  .venv/bin/python -m pytest -q -W error tests/test_royston_parmar_relative.py
```
