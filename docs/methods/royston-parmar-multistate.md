# 可逆多状态样条转移与停留时间

`predict_royston_parmar_multistate` 接受一张状态转移图和每条转移的 Royston–Parmar 样条拟合。所有转移沿共同随访时间轴计算，可有循环、康复转移、多个终末状态和不同的样条链接。每条转移可指定一行位置及辅助协变量。没有出边的状态为吸收态。 [flexsurv 转移矩阵](https://search.r-project.org/CRAN/refmans/flexsurv/html/pmatrix.fs.html) · [flexsurv 状态停留时间](https://search.r-project.org/CRAN/refmans/flexsurv/html/totlos.fs.html)

```python
from biomed_parity.royston_parmar_multistate import predict_royston_parmar_multistate

# Each fitted edge uses the same absolute follow-up clock.
result = predict_royston_parmar_multistate(
    ["well", "ill", "dead"],
    {(0, 1): onset_fit, (1, 0): recovery_fit, (1, 2): mortality_fit},
    [1.0, 2.0, 4.0], entry=1.0,
)
ill_to_well = result.transition_probabilities[:, 1, 0]
ill_time_after_onset = result.time_in_state[:, 1, 1]
```

数组轴依次为预测时间、起始状态和目标状态。给定时点 \(s\) 的起始状态，转移矩阵满足 \(P(s,s)=I\) 与 \(\partial_t P(s,t)=P(s,t)Q(t)\)。停留时间 \(A(s,t)=\int_s^t P(s,u)\,du\) 同时积分。概率各行和为 1，时间各行和为 \(t-s\)。`entry` 给出 \(s\)，`times` 给出一组不早于 \(s\) 的绝对随访时间，可重复且保留输入顺序。起点为零时使用幂时间变量求解，左尾风险可在零点发散且有有限积分。积分在样条结点分段，用带稀疏 Jacobian 的 Radau 法处理不同量级的转移速率。

这一接口适用于转移强度由共同时间轴与当前状态决定的连续时间 Markov 模型。按进入状态后经过的时长计算风险属于半 Markov 模型，需要相应的时钟和预测算法。当前返回固定协变量的点估计。 [模型与拟合](royston-parmar-regression.md) · [吸收态竞争风险和参数区间](royston-parmar-competing.md)

## 本地对照

可逆三状态合成图设有四条转移，覆盖风险、优势及正态链接、零时点奇异风险，以及位置和辅助协变量。用独立 R `deSolve` 对照零起点和延迟入组的 10 个时点，Python 的转移概率、停留时间最大绝对差分别为 `4.48e-11` 和 `1.74e-10`。对 flexsurv 2.4.0 公开转移矩阵及校正后的停留时间，最大差分别为 `1.40e-10` 和 `6.35e-10`。另用矩阵指数及其积分验证了左尾形状 `0.17` 和预期状态停留时间为 `1e-6` 的情形。 [R 对照脚本](../../validation/royston_parmar_multistate/oracle.R)

flexsurv 2.4.0 的 `pmatrix.fs(t0=s)` 从时点 \(s\) 的起始状态作条件计算。该版本 `totlos.fs(t0=s)` 给出原点条件下的积分增量 \(A(0,t)-A(0,s)\)。对照以 \(P(0,s)^{-1}\) 左乘增量得到 \(A(s,t)\)。flexsurv 2.3.2 的转移概率也用原点矩阵转换到入组状态。Python 直接从 \(s\) 初始化，适用于原点矩阵接近奇异的预测场景。

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_royston_parmar_multistate.py
```
