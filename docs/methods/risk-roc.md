# 竞争风险 ROC 曲线与风险切点

`competing_risk_roc` 接收给定时点的预测累积发生率，返回 IPCW 经验 ROC、完整曲线 AUC 和指定切点的灵敏度、特异度、阳性预测值及阴性预测值。每个时点的病例为此前发生目标事件的受试者。对照包括此前发生竞争事件或仍在随访的受试者。删失权重与竞争风险 AUC 和 Brier 评分采用同一拟合。 [riskRegression::Score](https://tagteam.github.io/riskRegression/reference/Score.html) · [竞争风险评分](competing-risk-scores.md)

```python
from biomed_parity.risk_roc import competing_risk_roc

result = competing_risk_roc(
    [1.0, 2.0, 3.0, 4.0], [1, 2, 0, 1], [2.5], [[0.8], [0.6], [0.2], [0.4]],
    cause=1, thresholds=[0.85, 0.6, 0.3, 0.0], cutpoints=[0.6, 0.3],
    confidence_level=0.95,
)
curve = result.curves[0][0]
print(curve.false_positive_rate, curve.true_positive_rate, curve.auc)
print(result.operating_points.specificity.confidence_interval[0, 0])
```

- 预测矩阵按受试者和时点排列，多模型输入增加最前面的模型轴。`curves[model][horizon]` 返回该组合的坐标和 AUC。`thresholds` 可省略，此时使用全部不同的观测预测风险，按降序保留原始跳点。传入自定义网格时沿用输入顺序。AUC 总是使用完整经验曲线，并对同分病例与对照计半分。
- ROC 阈值对应风险大于或等于阈值；`cutpoints` 对应风险严格大于切点。两种比较沿用 R 所用的不同约定。`Score` 的公开表观曲线输出所有风险跳点；预定网格读取这些跳点上的阶梯值。
- 默认阴性预测值除以 IPCW 估计的阴性权重总量。用 `predictive_values="riskregression"` 可复现 R 以总样本量减去 IPCW 阳性权重的约定。分母为零的指标返回 `NaN`。兼容约定在条件删失权重下可能产生超出概率范围的阴性预测值，此时区间保留原尺度。
- 各切点汇总与其标准误按模型、时点、切点排列；逐点区间增加上下端点轴。给出置信水平时返回逐人影响值。默认对边际 Kaplan–Meier 权重的生存乘积求导；使用逆 Cox 权重时，沿用 Cox 权重拟合的影响近似。`conservative=True` 固定估计的删失权重。

## 本地验证

riskRegression 2026.03.11 的三组案例含十二条 ROC 曲线，覆盖第二原因、并列失败与删失、仅单事件和逆 Cox。曲线坐标、AUC 与切点估计的最大绝对差在 `1.2e-15` 以内。独立 R 对逐人的抽样权重做双向扰动并重新估计删失，核对了两种预测值约定的影响函数，最大绝对差为 `1.69e-9`，标准误差小于 `1.22e-10`。逆 Cox 场景的删失时点互不并列。 [R 参考脚本](../../validation/risk_roc/oracle.R) · [人工案例](../../validation/risk_roc/cases.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_risk_roc.py
```
