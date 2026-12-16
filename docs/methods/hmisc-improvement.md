# 二分类风险预测的连续 NRI 与 IDI

[Hmisc::improveProb](https://rdrr.io/cran/Hmisc/man/rcorrp.cens.html) 比较同一批受试者两组事件概率。每行代表同一人，三个输入共同删除缺失行，剩余结局必须同时包含 0 和 1。请传入事件概率，取值在闭区间 [0, 1]。本入口不处理右删失、时间依赖概率或风险等级阈值。

```python
from biomed_parity.hmisc_improvement import improve_prob

fit = improve_prob(
    old=[.1, .2, .6, .7, .3, .4],
    new=[.1, .1, .7, .6, .1, .4],
    outcome=[1, 0, 1, 0, 1, 0],
)
print(fit.nri, fit.idi)
print(fit.summary(level=.95))
```

## 估计与推断

记每人的新概率减旧概率为 $d$。事件组以概率上升为改善，非事件组以概率下降为改善。两组均以全组人数为分母，概率完全相同不计入改善或恶化。

| 输出 | 定义 |
| --- | --- |
| `nri_event`、`nri_non_event` | 各组改善比例减恶化比例 |
| `nri` | 上述两项之和 |
| `improve_sensitivity`、`improve_specificity` | 事件组 $d$ 的均值、非事件组 $-d$ 的均值 |
| `idi` | 两组平均改善之和 |

组内 NRI 方差为改善比例与恶化比例之和减去组内 NRI 的平方，再除以该组人数。IDI 的组内方差贡献是 $d$ 的样本方差除以该组人数。两项总体统计量均合并组内方差后开方。该计算没有计入重新训练模型的不确定性。

`summary()` 依次给出总体 NRI、事件组 NRI、非事件组 NRI、IDI。六列为估计、标准误、Z、双侧 P、正态近似区间下限和上限。只有一个观测的组无法估计样本方差，此时 IDI 标准误及推断为 NaN。标准误为零时，Z 可能为 NaN 或有符号无穷，不能据此认定模型有效。

[本地对照](../../validation/hmisc_improvement/oracle.R)核对 Hmisc 5.3-1 返回的 21 个数值。另按其打印报告使用的正态近似独立计算四行区间表，覆盖 90%、95% 和 99% 置信水平。
