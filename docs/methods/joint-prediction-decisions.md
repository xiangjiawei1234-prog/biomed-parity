# 地标动态预测的净获益和决策成本

`dynamic_decision_curve` 按给定风险阈值比较模型决策、全部干预和均不干预。适用于输入已生成风险预测的单事件地标验证，可与纵向–生存联合模型或其他风险模型连接。 [JMbayes2 净获益](https://drizopoulos.github.io/JMbayes2/reference/tvNB.html) · [预期成本](https://drizopoulos.github.io/JMbayes2/reference/tvEC.html) · [决策曲线](https://drizopoulos.github.io/JMbayes2/reference/decision_curves.html)

```python
import numpy as np

from biomed_parity.joint_prediction_decisions import dynamic_decision_curve

curve = dynamic_decision_curve(
    time=[2.0, 1.3, 3.4, 4.8, 2.7],
    event=[1, 0, 1, 0, 0],
    risks=[0.56, 0.39, 0.50, 0.23, 0.29],
    landmark=1.0, horizon=4.0, thresholds=[0.2, 0.3, 0.5],
    entry=[0.2, 0.3, 0.5, 0.0, 0.4],
    censored_risks=[np.nan, 0.18, np.nan, np.nan, 0.12],
    beta_shape=[2, 4],
)
print(curve.model.net_benefit)
print(curve.model.expected_cost, curve.model.weighted_expected_cost)
print(curve.treat_all.net_benefit, curve.treat_none.net_benefit)
```

## 估计量

- 所有时间使用同一原点。以地标时已进入并仍在随访的人为分母。`risks` 是在地标的无事件历史下、到远期时点的条件事件概率。风险严格大于阈值时判定干预。阈值范围为 `(0, 1)`，输出与输入的阈值次序相同。
- `censoring="model-based"` 使用删失时无事件条件下到同一远期时点的剩余风险，为提前删失者分配病例和对照份额。`censoring="IPCW"` 使用地标风险集的边际 Kaplan–Meier，病例权重为 `1/G(T−)`、随访超过远期时点的对照权重为 `1/G(horizon)`。两个方案均除以风险集原始人数。
- 设阈值为 `p`，加权的真阳性、假阳性、假阴性计数为 TP、FP、FN。净获益为 `(TP - p/(1-p) × FP) / n`，预期成本为 `(p × FP + (1-p) × FN) / n`。两条参照曲线使用同一风险集和权重。
- `beta_shape=[a, b]` 设定个体阈值的 Beta 分布，两项形状须为有限正数。加权预期成本解析积分覆盖整个 `(0, 1)`，与提供了哪些曲线阈值无关。Beta(1, 1) 下模型平均成本为相同权重下 Brier 评分的一半。 [地标 Brier 评分](joint-prediction-accuracy.md)

`convention="jmbayes2"` 对应 JMbayes2 0.6-6 的外部预测入口。它将地标和远期时点各后移 `1e-6`，要求进入时间严格早于偏移后的地标，事件时间严格早于偏移后的远期时点，IPCW 病例分母按右连续的 `G(T)` 取值。标准约定以原时间为准并将远期时点的观测事件纳入病例。Beta 形状目前直接输入。

## 本地验证

以独立 R 公式和公开 `tvNB`、`tvEC`、`tvIWEC`、`decision_curves` 核对三组人工数据。核对覆盖延迟进入、未排序和并列随访、地标边界、阈值等于风险、端点概率及两类删失权重。独立 R 结果对固定阈值逐人计分，对 Beta 平均在每个阈值区间自适应积分。 [R 参考](../../validation/joint_prediction_decisions/oracle.R) · [用例](../../validation/joint_prediction_decisions/cases.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_JMBAYES2_REFERENCE_LIB="$PWD/.r-lib/jmbayes-reference" \
  .venv/bin/python -m pytest -q -W error tests/test_joint_prediction_decisions.py
```
