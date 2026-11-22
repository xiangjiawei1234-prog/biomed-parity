# 联合模型的地标 ROC、AUC 和 Brier 评分

`dynamic_roc` 和 `dynamic_brier` 用固定地标之后的随访记录评价单事件风险预测，支持延迟进入和右删失。输入是任意模型生成的条件事件概率，可连接 `dynamic_survival_prediction` 或已有的验证集预测。 [JMbayes2 评分手册](https://drizopoulos.github.io/JMbayes2/reference/accuracy.html) · [联合模型的地标预测](joint-prediction.md)

```python
import numpy as np

from biomed_parity.joint_prediction_accuracy import dynamic_brier, dynamic_roc

time = [2.0, 1.3, 3.4, 4.8, 2.7, 0.8]
event = [1, 0, 1, 0, 0, 1]
risk = [0.56, 0.39, 0.50, 0.23, 0.29, np.nan]
residual = [np.nan, 0.18, np.nan, np.nan, 0.12, np.nan]
options = dict(landmark=1.0, horizon=4.0, censored_risks=residual)

roc = dynamic_roc(time, event, risk, **options)
brier = dynamic_brier(
    time, event, risk, **options,
    midpoint_risks=[0.32, 0.27, 0.30, 0.15, 0.20, np.nan],
    midpoint_censored_risks=[np.nan, 0.10, np.nan, np.nan, np.nan, np.nan],
)
print(roc.auc, roc.youden_threshold, brier.score, brier.integrated_score)
```

## 输入与输出

- 一行对应一位受试者。`time` 为事件或删失时点，`event` 用 1 表示事件、0 表示删失。时间沿同一原点计量，在地标时已进入且随访结束时间在地标之后的人进入风险集。`risks` 是活至地标时远期事件发生的条件概率，按原始行顺序提供。风险集外的值可填 `NaN`。
- 默认 `censoring="model-based"`。对远期时点前失访的人，在 `censored_risks` 传入活至各自删失时点后至同一远期时点的条件事件概率，借此计算其病例份额和对照份额。标准约定在远期时点恰好删失时，残余事件概率为零。其余行可填 `NaN`。
- `censoring="IPCW"` 使用地标风险集内的边际 Kaplan–Meier 删失生存估计 `G`。标准病例权重为 `1/G(T−)`，随访超过远期时点的对照权重为 `1/G(horizon)`，此前删失的行贡献为零。边际 IPCW 依赖地标风险集内相应的独立删失和正性假设。 [删失下的 Brier 评分](https://pubmed.ncbi.nlm.nih.gov/17240660/)
- ROC 返回 1,001 个生存概率阈值下的真阳性和假阳性比例、加权混淆计数及 F1 和 Youden 最优阈值。用 `1 - risk < threshold` 判为阳性。标准 AUC 按全体离散评分的加权排序计算，同分记半，`grid_auc` 则为阈值网格的梯形积分。只有病例或只有对照时，标准 AUC 返回 `NaN`。
- `risk_draws` 可选，每行为一次参数抽样中对全体受试者的远期风险。每次抽样在同一组删失权重下返回一条 ROC 轨迹。Brier 返回风险集内的平均平方损失和按原始受试者顺序排列的损失贡献。`midpoint_risks` 及所需的 `midpoint_censored_risks` 可计算与 R 一致的 Simpson 平均，由地标零损失、中点和末点三处组成。

## 与 JMbayes2 的约定

`convention="jmbayes2"` 复现 JMbayes2 0.6-6 与 survival 3.8-6 下的输出。该包把地标及远期时点各后移 `1e-6`，使用固定阈值网格的 AUC，IPCW 的 ROC 病例用 `G(T)` 权重且对照用单位权重，Brier 病例用 `1/G(T)`。这一差异会在事件与删失并列时改变分数。已核对该 survival 版本中 `summary(survfit)` 保留未排序查询时点的原始顺序。 [JMbayes2 计算入口与源码](https://drizopoulos.github.io/JMbayes2/reference/accuracy.html)

## 本地验证

用 R 4.5.3、survival 3.8-6 和 JMbayes2 0.6-6 核对 3 组合成案例、两种删失权重及两套约定，含延迟进入、未排序与并列时点、同分和远期边界。标准结果通过独立 R Kaplan–Meier、加权成对 AUC 及平均损失计算。兼容结果调用真实 `tvROC`、`tvAUC`、`tvBrier` 入口并注入同一组固定风险，逐项对照混淆计数、分数、阈值和抽样轨迹。 [案例](../../validation/joint_prediction_accuracy/cases.json) · [R 参考](../../validation/joint_prediction_accuracy/oracle.R) · [参考结果](../../validation/joint_prediction_accuracy/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_JMBAYES2_REFERENCE_LIB="$PWD/.r-lib/jmbayes-reference" \
  .venv/bin/python -m pytest -q -W error tests/test_joint_prediction_accuracy.py
```

省略 `BIOMED_JMBAYES2_REFERENCE_LIB` 时从 R 主库寻找 JMbayes2。R 主库没有安装该包时，实时核对运行独立 R 计算，两套约定仍可使用入库快照核验。
