# 组序贯试验的预测把握度

`predictive_power` 在给定期中观察 Z 值后，用效应先验的后验分布计算未来各期发生疗效越界、下界越过及继续观察的概率。先验可用离散概率表示，也可在连续先验的积分网格上提供密度与求积权重的乘积。省略权重时各效应先验质量相同。 [gsDesign 预测把握度](https://search.r-project.org/CRAN/refmans/gsDesign/html/gsCP.html)

```python
from biomed_parity.group_sequential import efficacy_futility_boundaries
from biomed_parity.group_sequential_predictive import predictive_power

design = efficacy_futility_boundaries([0.33, 0.65, 1.0], beta=0.15, binding=False)
result = predictive_power(
    design.information_fractions, design.lower_boundaries, design.upper_boundaries,
    look=0, z=1.2, effects=[-0.4, 0.8, 2.4, 3.5],
    prior_weights=[0.1, 0.3, 0.5, 0.1], respect_lower=True,
)
print(result.posterior_weights, result.upper_total)
```

- `look` 从 0 开始，取最终分析之前的下标。推断以当前 Z 值和试验从该期继续为条件。`effects` 中的值为最终 Z 的边际均值，等于 R 的 `theta * sqrt(n.I[k])`。
- 用期中信息分数 \(t_i\) 与观察值 \(z_i\) 更新第 \(j\) 个效应的先验质量 \(w_j\)，使其后验质量正比于 \(w_j\phi(z_i-\sqrt{t_i}\,\eta_j)\)，再对各效应的条件越界结果取后验平均。`posterior_weights` 保留输入效应的顺序，零先验权重仍为零。
- `upper`、`lower`、`continuing` 与未来分析对应。`upper_total` 是任何未来一期首次越过疗效上界的概率，对应 `gsPP(total=TRUE)`。`respect_lower` 决定预测时是否遵循下界，即使原设计采用非约束性无效边界，也可预测执行该停止规则时的结果。 [条件越界及边界设计](group-sequential.md)

## 本地验证

R 4.5.3 与 gsDesign 3.11.0 在 6 组合成试验设计下比较了实际 `gsPP` 和 `gsCP`，覆盖单侧、对称双侧、约束性和非约束性无效下界、负 Z 与零先验权重。预测上界概率的最大绝对差为 `1.92e-11`，各期概率最大差为 `9.29e-11`，后验质量最大差为 `5.56e-16`。单个未来期次另与共轭正态预测分布的解析式核对。

稳定更新使用相对对数似然。极端验证中 `z=65` 时，gsDesign 3.11.0 的直接密度权重下溢并返回 `NaN`，Python 与独立 R 对数权重及正态尾概率计算一致，得到约 `0.8399996114`。 [R 对照脚本](../../validation/group_sequential_predictive/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_group_sequential_predictive.py
```
