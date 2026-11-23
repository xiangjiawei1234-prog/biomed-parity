# 地标动态预测的生存校准

`dynamic_calibration` 比较地标时点预测的事件风险与远期时点的观察风险。以预测概率经互补对数–对数变换后的自然三次样条作为协变量，使用 Efron 处理并列事件的 Cox 回归拟合校准曲线。输入可来自高斯纵向–生存联合模型，也可来自其他能给出地标风险的模型。 [JMbayes2 校准接口](https://drizopoulos.github.io/JMbayes2/reference/accuracy.html) · [动态风险预测](joint-prediction.md)

```python
import numpy as np

from biomed_parity.joint_prediction_calibration import dynamic_calibration

rng = np.random.default_rng(71)
predicted = rng.uniform(0.05, 0.85, 90)
event_time = rng.exponential(1 / (0.11 + 0.6 * predicted))
censor_time = rng.uniform(0.2, 4.5, len(predicted))
result = dynamic_calibration(
    1 + np.minimum(event_time, censor_time),
    event_time <= censor_time,
    predicted,
    landmark=1.0,
    horizon=3.5,
    prediction_grid=[0.15, 0.35, 0.55, 0.75],
)
print(result.observed)
print(result.confidence_intervals)
print(result.ici, result.e50, result.e90)
```

- 每位受试者提供观察结束时点、事件指标和地标到远期时点的预测风险。默认纳入进入时点不晚于地标且退出时点晚于地标的人，并在远期时点截断随访。恰在远期时点的事件计为已观察事件。纳入者的预测风险须严格介于 0 和 1，`included` 保留原始行对齐，退出地标风险集的受试者的两列风险输出为 `NaN`。
- 默认 25 个或更少观察事件采用 2 个样条自由度，此后采用 3 个。可显式指定正整数 `df`。边界为互补对数–对数预测风险的 5% 与 95% 分位点，内部结点取边界内样本的等分位点。并列内部结点可合并。输出的 Cox 系数沿用 `survival::nsk` 的结点取值基底，首结点为参考。 [R 自然样条基底](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/nsk.html)
- 默认曲线使用原风险的第 1 至第 99 百分位之间的 101 个等距点。可通过 `prediction_grid` 同时指定关注的风险值及其输出顺序。逐点区间以 Cox 模型的对数生存方差为基础，合并基线累计风险与参数协方差，再转换为风险。可设 `confidence_level=None` 仅返回点估计。
- ICI 是地标风险集中预测风险与平滑风险之间绝对差的平均值，E50 和 E90 是该绝对差的中位数和第 90 百分位。指标使用每位受试者自身的预测风险位置。区间描述平滑校准曲线在各点的不确定性。
- `convention="jmbayes2"` 将地标和远期时点均增加 `1e-6`，且要求调整后的远期时点之前至少观察到一个事件，复现 JMbayes2 0.6-6 的时点约定。该版本公开接口在读取计数过程格式的进入与退出列时存在限制。Python 接收 `entry` 方可在拟合前明确确定已进入的地标风险集，并提供按风险端点从低到高排列的区间。

## 本地验证

四个合成用例由 R 4.5.3、survival 3.8-6 的 `nsk`、`coxph` 和 `survfit` 独立对照。覆盖地标与远期边界、并列事件、延迟进入、自定义网格和区间水平，以及重复样条结点。曲线、区间和三种校准指标的最大绝对差低于 `9e-14`。另调用真实 JMbayes2 0.6-6 的 `calibration_plot` 与 `calibration_metrics`，对三组右删失案例注入相同风险，曲线及区间端点的最大绝对差低于 `1.5e-9`。 [R 对照脚本](../../validation/joint_prediction_calibration/oracle.R) · [参考输出](../../validation/joint_prediction_calibration/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_JMBAYES2_REFERENCE_LIB="$PWD/.r-lib/jmbayes-reference" \
  .venv/bin/python -m pytest -q -W error tests/test_joint_prediction_calibration.py
```
