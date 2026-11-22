# 联合纵向–生存模型的动态风险预测

`dynamic_survival_prediction` 使用一位受试者的重复观测和无事件生存史，估计从地标时点到各远期时点的事件风险。模型支持一个连续标志物的高斯观测、随机截距或相关随机截距和斜率，以及单事件的分段常数基线风险。事件模型通过当前标志物潜在均值与纵向过程关联。 [动态预测原始论文](https://doi.org/10.1111/j.1541-0420.2010.01546.x) · [JMbayes2 动态预测](https://drizopoulos.github.io/JMbayes2/articles/Dynamic_Predictions.html)

```python
from biomed_parity.joint_prediction import JointPredictionDraw, dynamic_survival_prediction

draw = JointPredictionDraw(
    longitudinal_intercept=0.3,
    longitudinal_slope=0.13,
    residual_sd=0.18,
    random_effect_covariance=[[0.22, 0.05], [0.05, 0.04]],
    baseline_rates=[0.27, 0.35],
    association=0.50,
    log_hazard_offset=-0.05,
)

prediction = dynamic_survival_prediction(
    [0.0, 0.35, 0.8], [0.68, 0.74, 0.77],
    landmark=1.0, horizons=[1.0, 1.5, 2.0, 3.0],
    draws=[draw], baseline_breakpoints=[2.0],
)

print(prediction.horizons)
print(prediction.risk)
print(prediction.survival)
```

## 输入和估计目标

- 使用同一时间原点，观测时点位于 `[0, landmark]`，预测时点大于或等于 `landmark`。允许同一时点有多条观测，也允许两条观测向量均为空。输出保持输入的时点次序，地标时点的累计风险为零。
- 每个 `JointPredictionDraw` 包含一组共享参数和针对该受试者的固定效应。纵向截距和斜率已代入相应协变量，对数风险偏移为生存协变量与其系数的线性组合。分段点为严格递增的正数，最后一个基线率延续至最大预测时点之外。随机效应协方差允许半正定，基线率允许为零。
- 对参数抽样 `θ`，先根据纵向历史计算高斯随机效应后验，再用每个随机效应对应的 `S(landmark | b, θ)` 加权。对该分布积分条件事件概率 `1 - S(horizon | b, θ) / S(landmark | b, θ)`，得到该次抽样的边际风险。`risk_draws` 保留各次估计，`draw_log_landmark_survival` 记录每组参数在仅给定纵向数据时的地标生存概率的对数。
- `risk` 和 `survival` 为各参数抽样下概率的等权均值，`log_survival` 通过对数域求和计算。提供多组参数时，`parameter_standard_deviation` 给出跨抽样的样本标准差，`risk_credible_intervals` 给出逐预测时点的等尾经验区间。每组参数对应的随机效应不确定性已经积分。JMbayes2 的公开预测对随机效应和参数一起抽样，其区间对应个人潜在风险的变动。
- 实现解析计算分段累计风险，并在地标无事件后验的众数附近配置高斯–Hermite 求积，应对事件前后风险尺度差异很大的情形。关联效应或远期暴露较大时，可提高 `quadrature_order` 并检查积分收敛。当前预测要求给定模型参数或抽样；该入口只使用当前值关联和单事件。 [高斯联合模型的参数估计](joint-gaussian.md)

## 本地验证

用 R 4.5.3 自适应积分核对五个合成场景，包括有或无历史观测、相关随机斜率、负关联、零风险段、重复时点和罕见地标生存。所有场景合计比较八组参数抽样的风险、对数生存和跨抽样汇总。四组采用默认求积阶数，罕见生存场景使用 160 阶。对照还覆盖几何退化的协方差、极小风险和生存概率下溢的闭式特例。 [自适应积分参考](../../validation/joint_prediction/oracle.R) · [用例与参考输出](../../validation/joint_prediction/expected.json)

使用 JMbayes2 0.6-6 的公开拟合和动态预测接口训练 72 位人工受试者的联合模型，再导出新受试者的 1,200 组模型参数与随机效应。本机将 R 返回的参数和随机效应代入分段累计风险后，逐抽样事件概率最大绝对差为 `2.34e-15`；对同样参数在 Python 中直接积分，四个远期时点的均值与 R 的模拟均值最大绝对差为 `1.64e-4`。对照范围是该模型的风险均值以及给定随机效应的逐次概率。 [直接调用 JMbayes2 的脚本](../../validation/joint_prediction/jmbayes2.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_JMBAYES2_REFERENCE_LIB="$PWD/.r-lib/jmbayes-reference" \
  .venv/bin/python -m pytest -q -W error tests/test_joint_prediction.py
```

将 `BIOMED_JMBAYES2_REFERENCE_LIB` 指向已安装 JMbayes2 0.6-6 的本地 R 库。如果该包已在默认 R 库中，省略此变量即可。默认 Python 测试可使用入库的独立 R 积分快照。
