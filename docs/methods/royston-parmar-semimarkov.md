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
