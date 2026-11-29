# 半 Markov 样条预测的参数区间

参数重抽样可同时使用 `covariate_rates`，按每次入状态时的时间更新协变量。 [时变协变量约定](royston-parmar-semimarkov.md#在入状态时更新协变量)

`bootstrap_royston_parmar_semimarkov` 对以进入状态为起点计时的多状态样条模型计算占用概率和预期停留时间的逐点百分位区间。原始拟合和每次参数抽样均从指定初始停留时长开始模拟，跳转后重新计时。 [半 Markov 点预测](royston-parmar-semimarkov.md) · [flexsurv 转移概率区间](https://chjackson.github.io/flexsurv/reference/pmatrix.simfs.html) · [flexsurv 停留时间区间](https://chjackson.github.io/flexsurv/reference/totlos.simfs.html)

```python
from biomed_parity.royston_parmar_semimarkov_bootstrap import bootstrap_royston_parmar_semimarkov

result = bootstrap_royston_parmar_semimarkov(
    ["well", "ill", "dead"],
    {(0, 1): onset_fit, (1, 0): recovery_fit, (1, 2): mortality_fit},
    [1.0, 2.0, 4.0], initial_durations=[0.0, 0.5, 0.0],
    n_resamples=250, n_paths=4_000, seed=42, confidence_level=0.90,
)
recovery = result.transition_probability_intervals[:, 1, 0]
illness_time = result.time_in_state_intervals[:, 1, 1]
```

- 默认从各转移的系数协方差独立生成 1,000 组渐近正态抽样。也可传入 `coefficient_draws`，为每条转移指定行对齐的抽样矩阵，以保留跨转移相关性。每行依次排列基线样条系数、位置系数及按样条参数编号排列的辅助系数。
- 每个参数组合默认模拟每起始状态 10,000 条路径。`seed` 分开控制参数抽样和路径模拟，调整路径数可保留同一组参数抽样。也可用 `uniforms` 让原始拟合与全部抽样共用同一批 CDF 随机数。最后一轴按 `(源状态, 目标状态)` 排序，前面依次是路径与跳转步骤，可在最前面增加起始状态轴。
- `transition_probability_standard_error` 和 `time_in_state_standard_error` 是有效参数抽样之间的样本标准差，用于描述参数预测不确定性。有限路径数也会影响这些抽样结果。逐次路径模拟误差另由 `probability_monte_carlo_error_draws` 和 `time_monte_carlo_error_draws` 提供，原始拟合的模拟误差在 `point` 中。增加 `n_paths` 或重放更多固定路径可减小模拟误差。
- 每轮抽样的矩阵轴依次为预测时间、起始状态、目标状态。逐次输出再增加首轴抽样编号，逐点区间再增加末轴上下限。产生无效样条的参数抽样保留原位置并记为 `NaN`，用 `valid_draws` 查阅。仅一组有效抽样时区间两端相同，参数标准误缺失。路径跳转步数耗尽时会报错，可增加 `max_steps` 或增大固定随机数的步数轴后重试。

## 本地 R 对照

在三状态可逆图上独立用 R 重放四个时点、12 条共享路径和五组相关系数，其中一组含非单调样条。对照覆盖三种链接、非零初始停留和跨两个样条参数的辅助设计。参数预测值及区间的最大绝对差约为 `5.33e-15`，路径标准误最大绝对差约为 `2.93e-9`。

另对同一组指数转移的 `pmatrix.simfs(ci=TRUE)` 和 `totlos.simfs(ci=TRUE)` 重放公开抽样流程，各 24 组参数及 6,000 条路径。R 重放精确恢复两个公开区间。用同批系数和独立路径比较 Python 与 R，区间端点最大差约为 `0.0108` 个概率单位和 `0.00872` 个时间单位。 [对照脚本](../../validation/royston_parmar_semimarkov_bootstrap/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_royston_parmar_semimarkov_bootstrap.py
```
