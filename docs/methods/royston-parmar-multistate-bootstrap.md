# 多状态样条预测的参数 Bootstrap

`bootstrap_royston_parmar_multistate` 对可逆 Markov 状态图计算转移概率与预期停留时间的标准误和逐点百分位区间。每次参数抽样重算整个图，起算时间和各转移的协变量保持一致。 [多状态预测](royston-parmar-multistate.md) · [flexsurv 转移矩阵](https://search.r-project.org/CRAN/refmans/flexsurv/html/pmatrix.fs.html) · [flexsurv 状态停留时间](https://search.r-project.org/CRAN/refmans/flexsurv/html/totlos.fs.html)

```python
from biomed_parity.royston_parmar_multistate_bootstrap import bootstrap_royston_parmar_multistate

result = bootstrap_royston_parmar_multistate(
    ["well", "ill", "dead"],
    {(0, 1): onset_fit, (1, 0): recovery_fit, (1, 2): mortality_fit},
    [1.0, 2.0, 4.0], entry=1.0,
    n_resamples=250, seed=42, confidence_level=0.90,
)
recovery_interval = result.transition_probability_intervals[:, 1, 0]
illness_time_interval = result.time_in_state_intervals[:, 1, 1]
```

- 默认用各拟合的系数协方差做 1,000 次渐近正态抽样，转移间独立。`coefficient_draws` 接受每条转移的外部抽样矩阵。各矩阵按行对齐以保留转移之间的相关性，列依次为基线样条系数、位置系数及按样条参数编号排列的辅助系数。
- `point` 来自原始拟合。逐次结果的轴为抽样、预测时间、起始状态、目标状态，区间结果的最后一轴为下限和上限。标准误是有效抽样的样本标准差。产生无效转移强度或求解失败的抽样保留其原有位置，矩阵记为 `NaN`，由 `valid_draws` 标识。
- 延迟入组从入组状态开始积分。对照 flexsurv 的停留时间时，对每轮抽样先校正原点条件下的积分增量，再计算百分位区间。两项区间均为单个矩阵单元的逐点区间。

## 跨语言验证

在四条转移的可逆合成图上回放五行相关参数抽样，覆盖零起点和延迟入组的 10 个时点。独立 R `deSolve` 求解逐轮转移矩阵和停留时间，再用 R 样本标准差和分位数汇总。Python 逐轮结果与独立参照的最大绝对差分别为 `1.27e-10` 和 `3.63e-10`，两类区间的最大绝对差为 `1.50e-10`。flexsurv 2.4.0 的公开区间在相同抽样下可逐项核对，在延迟入组样例中，原始 `totlos.fs` 区间与入组条件区间的最大差约为 `0.481` 个随访时间单位。 [本地对照脚本](../../validation/royston_parmar_multistate_bootstrap/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_royston_parmar_multistate_bootstrap.py
```
