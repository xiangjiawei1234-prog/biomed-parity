# 地标动态预测的期望预测交叉熵

`dynamic_epce` 用地标以后观测到的单事件时间和右删失时间计算期望预测交叉熵（EPCE）。输入为在地标无事件条件下的预测生存，以及事件时点的预测风险率或短区间条件事件风险。 [JMbayes2 评分手册](https://drizopoulos.github.io/JMbayes2/reference/accuracy.html)

```python
import numpy as np

from biomed_parity.joint_prediction_epce import dynamic_epce

time = np.array([1.2, 2.0, 2.2, 3.6])
event = [1, 0, 1, 0]
rate = np.array([0.6, 0.3, 0.25, 0.15])
landmark, horizon = 1.0, 3.0

log_survival = -rate * (np.minimum(time, horizon) - landmark)
result = dynamic_epce(time, event, log_survival, landmark, horizon, event_hazard=rate)
print(result.score, result.loss_contributions)

eps = 0.001
result = dynamic_epce(
    time, event, log_survival, landmark, horizon,
    short_event_risks=-np.expm1(-rate * eps), eps=eps,
)
print(result.score)
```

## 估计量与输入

- 每行对应一位受试者。进入时间不晚于地标且退出时间晚于地标者纳入评分。远期时点之前或恰在远期时点的观测事件计入事件数。每位受试者的评估时点为其事件或删失时点与远期时点中较早者。
- `log_survival` 是基于地标历史活至评估时点的对数概率。对观测到的窗内事件，损失为 `−log(S) − log(h)`，即负对数事件密度。其余人只贡献负对数生存。预测密度大于 1 时损失可以为负，时间单位须在比较的模型间一致。
- 通过 `event_hazard` 传入事件时点的风险率，或用 `short_event_risks` 传入条件于活至评估时点再经过 `eps` 时间的事件概率。后者除以 `eps` 近似事件风险率。提前删失及远期时点后仍在随访的行允许两类风险率输入填 `NaN`。零事件密度或为零的预测生存对应无穷损失。
- 默认输出使用原时间和延迟进入的地标风险集。`convention="jmbayes2"` 在地标和远期时点加 `1e-6` 并用严格小于偏移后远期时点认定观测事件。复现公开 `tvEPCE` 时，预测值须对应这些偏移后的时间，并以 `short_event_risks` 输入。

## 本地验证

三组人工案例用 R 4.5.3 的指数分布密度和生存函数逐人对照，包括延迟进入、时间边界和负对数损失。两组右删失案例另用 JMbayes2 0.6-6 的公开 `tvEPCE` 验证每人各自的预测时点和两种差分步长，固定输入预测概率以隔离评分算法。 [R 参考](../../validation/joint_prediction_epce/oracle.R) · [用例](../../validation/joint_prediction_epce/cases.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_JMBAYES2_REFERENCE_LIB="$PWD/.r-lib/jmbayes-reference" \
  .venv/bin/python -m pytest -q -W error tests/test_joint_prediction_epce.py
```
