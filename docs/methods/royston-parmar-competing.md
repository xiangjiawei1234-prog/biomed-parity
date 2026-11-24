# 多原因 Royston–Parmar 累积发生率与状态驻留时间

`predict_royston_parmar_competing` 合并各原因的样条风险，从共同的无事件状态计算事件自由生存、各原因累积发生率及指定窗口内的期望状态驻留时间。各原因可用不同链接、结点和协变量。已知人群死亡率可作为额外的吸收结局，用于将背景死亡和超额死亡分开。 [flexsurv::pmatrix.fs](https://chjackson.github.io/flexsurv/reference/pmatrix.fs.html) · [flexsurv::totlos.fs](https://chjackson.github.io/flexsurv/reference/totlos.fs.html)

```python
import numpy as np

from biomed_parity.royston_parmar_competing import predict_royston_parmar_competing
from biomed_parity.royston_parmar_regression import RoystonParmarFit

def exponential_fit(rate):
    return RoystonParmarFit(
        np.array([np.log(rate), 1.0]), np.empty(0), {}, None,
        np.array([-3.0, 3.0]), "hazard", "log", 0.0, 1,
    )

prediction = predict_royston_parmar_competing(
    {"event_a": exponential_fit(0.2), "event_b": exponential_fit(0.3)},
    times=[1.0, 3.0, 5.0], entry=1.0,
)
print(prediction.states, prediction.occupancy)
print(prediction.time_in_state)
```

- 输入时点和 `entry` 使用同一绝对时间尺度。预测条件是进入时无事件；驻留时间从进入时起算。零时点使用连续风险过程的右极限。各模型需提供非负的原因别风险。
- `profiles` 按原因名提供 `RoystonParmarScenario` 的位置和辅助设计。一个设计行可广播至整个目标人群；多个设计行依共同目标人群对齐。`weights` 用于整个人群平均。启用 `return_individual=True` 可查看参加平均的个体结果。
- 首列是无事件状态，余列按输入原因顺序排列。将全因生存乘以对应的瞬时原因风险后积分，即得到各原因的累积发生率。计算在样条结点及人口率表换档间分段。每个时间点的各状态概率和为 1，各状态驻留时间和为 `time-entry`。
- `bootstrap_royston_parmar_competing` 返回逐点经验区间及标准误，默认从各原因的估计协方差独立抽取参数。可传入按原因对齐的 `coefficient_draws`，保留已知的跨原因依赖。含无效风险曲线的抽样在 `valid_draws` 标记，保留原抽样位置。

## 本地验证

三组合成场景覆盖五个地标、背景死亡率，以及三种样条链接联合拟合。独立 R 积分的个体状态概率及驻留时间最大绝对差分别为 `1.11e-15` 和 `1.27e-14`。正进入时点的原始 `totlos.fs` 从零时点的状态分布继续积分，验证脚本按进入无事件概率进行条件化，再与原生驻留时间比较。两个地标另用指定的五组参数抽样核对标准误和百分位区间。 [R 对照](../../validation/royston_parmar_competing/oracle.R) · [人工案例](../../validation/royston_parmar_competing/cases.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_FLEXSURV_REFERENCE_LIB="$PWD/.pytest_cache/flexsurv-audit-lib" \
  .venv/bin/python -m pytest -q -W error tests/test_royston_parmar_competing.py
```
