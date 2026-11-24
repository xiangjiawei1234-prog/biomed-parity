# Efron 删失 Cox 权重的解析影响函数

反向 Cox 把删失视为事件，得到评分中的逆删失概率权重。给定同一组预测，删失分布由同一批评分对象估计时，个体权重的改变还会通过 Cox 系数与基线累积风险影响其他对象。`_ExactCensoringCox` 提供这一影响函数的解析计算。 [survival::coxph](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/coxph.html)

对同一删失时点，令 `m` 为该时点删失人数，`A` 为其病例权重之和，`R` 为风险集的加权风险之和，`E` 为删失对象的加权风险之和。Efron 基线累积风险的该次跳跃为

\[
\frac{A}{m}\sum_{j=0}^{m-1}\frac{1}{R-(j/m)E}.
\]

求病例权重导数时人数及删失分组固定。直接导数包含分子中的平均删失权重、风险集质量和并列删失质量三项。Cox 系数的导数通过加权 Efron 得分和观测信息矩阵计算，再传递到预测累积风险。对协变量和分层的点估计沿用同一 Efron 拟合。

`sampling_influence(sensitivity, query_indices)` 返回 \(\sum_i s_i \log W_i\) 对各病例权重在全一处的导数。调用方提供评分对对数逆删失权重的灵敏度 `sensitivity`，提前删失对象的灵敏度设为零。已观察到事件的对象使用事件时点左极限，远期时点仍在随访的对象使用右极限。没有删失事件的层，其基线风险和直接贡献为零。含删失的不同层可通过共有 Cox 系数相互影响。

本地用 R 4.5.3 与 survival 3.8-6，分别扰动每条记录的病例权重，重新运行公开的 `coxph` 与 `basehaz`。四组合成案例包含 104 条记录与五个远期时点，覆盖并列删失、协变量、分层、无删失层及全样本无删失。每个评分灵敏度的解析导数与 R 数值导数最大绝对差低于 `5.1e-11`。两个并列案例中，此前简化计算的最大绝对差分别约为 `0.119` 和 `0.077`。 [R 验证脚本](../../validation/censoring_exact/oracle.R) · [固定参考](../../validation/censoring_exact/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_censoring_exact.py
```
