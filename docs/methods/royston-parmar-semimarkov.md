# 半 Markov 样条转移与停留时间

`simulate_royston_parmar_semimarkov` 模拟每次入状态后重新计时的多状态过程。每条转移使用自己的样条强度和协变量，可表示复发、缓解和吸收状态。返回数组按预测时间、起始状态和当前状态排列。 [flexsurv 转移概率](https://search.r-project.org/CRAN/refmans/flexsurv/html/pmatrix.simfs.html) · [flexsurv 停留时间](https://search.r-project.org/CRAN/refmans/flexsurv/html/totlos.simfs.html)

```python
import numpy as np

from biomed_parity.royston_parmar_regression import RoystonParmarFit
from biomed_parity.royston_parmar_semimarkov import simulate_royston_parmar_semimarkov

def edge(rate, shape):
    return RoystonParmarFit(np.array([np.log(rate), shape]), np.empty(0), {}, None,
                           np.array([-3., 3.]), "hazard", "log", 0., 0)

result = simulate_royston_parmar_semimarkov(
    ["well", "ill", "dead"],
    {(0, 1): edge(.30, 1.2), (1, 0): edge(.22, .9), (1, 2): edge(.08, 1.1)},
    [0., 1., 3., 6.], n_paths=10_000, seed=42,
)
print(result.transition_probabilities[:, 0])
print(result.time_in_state[:, 0])
```

给定当前状态的已停留时间 \(a\)，每条出边将条件累计风险 \(H(a)-\log(1-U)\) 反解为事件发生时在该状态的年龄。取最早事件，转到对应状态并重置时钟。`initial_durations` 可指定各起始状态的已停留时间，默认为 0；`times` 是预测开始后经过的时间。停留时间从预测开始累计，各行和为该预测时长。

`uniforms` 可重放固定 CDF 随机数，轴为路径、模拟步和按第一个及第二个状态下标排序的转移，也可前置起始状态轴。模拟步耗尽会报错。`probability_monte_carlo_error` 和 `time_monte_carlo_error` 估计有限路径数带来的标准误。当前方法使用固定的拟合系数和协变量，模型参数不确定性须在路径模拟之外评估。

R 对照包含三组可逆图和五个时点，含样条中段、初始已停留时间及吸收态。12 条固定路径分别从各状态开始重放，概率与停留时间的最大绝对差分别为 `3.34e-16` 和 `7.33e-15`。两组另外与 flexsurv 2.4.0 和 2.3.2 的公开接口核对，R 和 Python 各按起始状态模拟 20,000 条路径。概率最大差 `0.0114`，停留时间最大差 `0.0303`，符合预先选定的 Monte Carlo 容差。另用矩阵指数和数值积分验证了指数转移退化为 Markov 的情形。 [R 对照脚本](../../validation/royston_parmar_semimarkov/oracle.R)

## 在入状态时更新协变量

`covariate_rates` 为每条需要更新的转移提供一个 `RoystonParmarScenario`，记录各编码列每单位预测时间的变化率。`profiles` 提供预测起点的编码。若位置设计包含年龄和固定分组，可分别传入 `design=[age0, group]` 与 `design=[1, 0]`。辅助样条系数的设计列也可更新。模型在到达状态时更新协变量，此次停留期间保持该值。初始已停留时长与从预测起点经过的时间各有独立含义。该入口使用随时间线性变化的编码列，对应 flexsurv `sim.fmsm(tcovs=...)` 的入状态更新约定。 [R 手册](https://search.r-project.org/CRAN/refmans/flexsurv/html/sim.fmsm.html)

R 公开调用覆盖年龄随时间增长的指数图，两端各按起始状态模拟 20,000 条路径。概率最大差 `0.00830`，停留时间最大差 `0.0487`。两组固定随机数重放也覆盖辅助系数变化、混合样条链接及非零初始停留，最大绝对差为概率 `4.45e-16`、停留时间 `5.78e-15`。参数 Bootstrap 使用同一更新规则。主环境 17 项半 Markov 测试与最低依赖环境 5 项专项测试通过。 [R 对照脚本](../../validation/royston_parmar_semimarkov_covariates/oracle.R)

## 非线性入状态编码

使用 `entry_profiles` 可在每次进入状态时重新计算设计列。每条转移绑定一个函数，输入是一维向量，表示各条路径自预测起点以来的时间。函数返回一个 `RoystonParmarScenario`，每个输入时刻对应一行。起始状态按时间零计算，即使已在该状态停留一段时间。函数应确定性地重建拟合时的编码及列顺序。

```python
import numpy as np
from biomed_parity.royston_parmar_standardization import RoystonParmarScenario

def at_entry(t):
    age = 60 + t
    centered = age - 60
    return RoystonParmarScenario(
        design=np.column_stack((centered, centered**2)),
        ancillary={1: np.sqrt(t)[:, None]},
    )

prediction = simulate_royston_parmar_semimarkov(
    states, models, times, entry_profiles={(1, 2): at_entry}, seed=74,
)
```

同一条边只选一种更新方式。使用函数时，该边不再传 `profiles` 或 `covariate_rates`。函数返回完整编码，不能带人群权重或人口死亡率表。每批入状态时间检查样条端点和区间内部的最小导数。未触及的入状态时间不在检查范围内。参数区间函数接收相同的 `entry_profiles`，每次抽样都用该次模型系数计算风险。

R 对照在位置设计中加入对数变换和时点阈值，在辅助设计中加入平方根变换，使用 `Hsurvspline` 和 `qsurvspline` 逐跳重放同一批随机数。对照涵盖初始已停留时长、可逆转移与吸收态。[固定路径对照](../../validation/royston_parmar_semimarkov_covariates/oracle.R)
