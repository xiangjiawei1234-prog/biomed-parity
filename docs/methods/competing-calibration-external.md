# 竞争风险的双样本外部校准

`bootstrap_external_competing_risk_calibration` 用于已有独立开发和外部验证队列的固定时点校准。每轮可重抽开发队列并重拟合，也可重抽外部验证队列。预测风险、观测累积发生率及两者的差都在同一轮计算。 [竞争风险模型的外部验证](https://doi.org/10.1136/bmj-2021-069249)

~~~python
import numpy as np
from scipy.special import expit
from biomed_parity.competing_calibration_external import (
    bootstrap_external_competing_risk_calibration,
)

development_x = np.column_stack((np.ones(6), [-3, -2, -1, 1, 2, 3]))
development_score = np.array([-2.1, -1.4, -.7, .2, .7, 1.2])
validation_x = np.column_stack((np.ones(8), np.linspace(-2, 2, 8)))

def refit(training_rows, validation_rows, horizons):
    fitted = np.linalg.lstsq(
        development_x[training_rows], development_score[training_rows], rcond=None,
    )[0]
    return expit(validation_x[validation_rows] @ fitted)[:, None]

result = bootstrap_external_competing_risk_calibration(
    [2, 4, 6, 3, 5, 4, 7, 6], [1, 0, 2, 1, 0, 2, 1, 0],
    3.5, refit, training_size=6, cutpoints=[0, .4, .6, 1],
    n_resamples=300, seed=84,
)
print(result.gap.estimate, result.gap.pointwise_interval)
~~~

回调接收两个队列各自的零基行索引及单元素时点向量，返回与验证行等长的一列预测概率。重复索引保留抽样倍数。`resample="both"` 独立重抽两个队列，`"training"` 仅重抽开发队列，`"validation"` 固定原模型并重抽验证队列。可提供两组已记录的索引以复核具体抽样轮。

显式风险切点从 0 递增至 1，内部切点归入左组。也可给定整数，使用原始外部预测算一次分位数，边界扩展至 0 和 1，重复切点合并。各轮使用同一组边界，并根据本轮预测重新归组。空组的结果缺失。组内 Aalen–Johansen 估计要求该组随访覆盖时点。Jackknife 估计先重算整轮验证样本的伪值，再按组取平均。验证样本随访不足或少于两行时，Jackknife 观测值缺失。 [R 固定时点校准接口](https://search.r-project.org/CRAN/refmans/riskRegression/html/plotCalibration.html)

`predicted`、`observed` 和 `gap` 各包含原始估计、重复抽样值、有效次数、标准误、逐组百分位区间和固定网格同时区间。`gap` 按同一轮的观测风险减预测风险计算，保留二者的相关性。同时区间使用原始结果有限的各组，仅纳入这些组均有效的重复，再取各轮最大绝对偏差的分位数。只重抽验证队列且需固定原近邻时，见 [条件校准区间](competing-calibration-bootstrap.md)。

R 4.5.3 对四个场景的 40 次固定重抽样进行了对照。每轮用 R `lm` 重估预测，并以 `prodlim` 和独立逐次删除计算核对 Aalen–Johansen 与伪值。场景含两个队列同时或各自重抽、空风险组、随访不足和两个目标原因。重复校准差最大绝对差为 `2.00e-15`。重拟合模型的连续近邻曲线及区间见[连续校准](competing-calibration-refitted.md)。

~~~bash
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_competing_calibration_external.py
~~~
