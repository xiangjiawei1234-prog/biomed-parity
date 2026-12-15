# 有序回归的固定时点校准

`calibrate_ordinal` 估计在指定时点之后仍未发生事件的概率，并用重抽样校正校准曲线。它对应本地 rms 8.2-1 的 `calibrate.orm` 和 `val.surv(method="smoothkm")`。预测矩阵不含截距，时间取正值。完整随访可省略事件指示，右删失使用 0，观察到事件使用 1。

```python
from biomed_parity.rms_ordinal_calibration import calibrate_ordinal

curve = calibrate_ordinal(
    x, time, horizon=365, grid=[.25, .5, .75], event=event,
    terms={"年龄": [0], "分组": [1, 2]}, n_resamples=200, seed=21,
)
print(curve.grid, curve.calibrated_corrected, curve.counts)
```

## 如何读结果

- `predicted` 是全模型逐行预测。省略 `grid` 时，按全模型预测的显示范围生成 100 个等距概率。若给定 `terms`，原始样本和各训练样本独立进行分组筛选和重新拟合。保留项可查 `original_selection` 和 `bootstrap_kept`。
- `calibrated` 和 `calibrated_corrected` 分别是表观和校正后的生存率。默认 `what="observed-predicted"` 时，`original`、`corrected`、`lower` 和 `upper` 均以相对预测概率的差值表示。需要生存率尺度的区间时选择 `what="observed"`。
- 窗口均值覆盖不到的网格点保留缺失值。检查 `counts` 和 `failed_replicates` 后再解读曲线。训练与测试必须在该点同时有值才计入有效次数。部分轮次缺失时区间也可能缺失。

## 窗口选择

- 默认 `space="n"` 按秩取窗。中心从第 `nignore` 条到倒数第 `nignore` 条，默认 10。可用整数 `xinc` 指定相邻中心相隔的记录数。窗口横坐标为窗内预测分数均值。`varyeps=True` 会在每次重抽样和每个测试折内按可用中心范围收小半径，适用于小测试折。
- `space="x"` 按链接尺度上的距离取窗，横坐标直接使用中心值。例如 `radius=.45, xinc=.125, xlim=(-1.5, 1.5)` 表示中心间距 0.125，纳入距离中心不超过 0.45 的观测。没有数据的窗口跳过。省略 `xlim` 时根据本次样本两端的顺序统计量确定范围，省略 `xinc` 时将范围等分为 100 段。这里的半径和区间都在链接尺度上，返回的 `grid` 仍是概率。
- `bass` 控制超平滑器，取值 0 至 10，默认 8。`span` 控制 LOWESS 跨度，默认 0.25。若选择 `smoother="raw"`，则直接插值各窗口的生存率。

## 计算与边界

默认在模型的链接尺度上对预测排序，按秩取左右各 `radius` 条记录，默认各 30 条，边界处截短。每个窗口用 Kaplan–Meier 估计给定时点的生存率，同一时点的删失记录进入该时点风险集。默认用 [Friedman 超平滑器](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/supsmu.html) 选择局部线性跨度，平滑参数为 8。另可选 `smoother="lowess"` 或 `"raw"`。插值在链接尺度上进行，不外推。

[重采样方法](logistic-validation.md#重采样方法)与内部验证一致。交叉验证时按每折测试人数调整窗口，窗口覆盖整个测试集会使横坐标相同。输入至少需要 23 条记录和 5 个事件。时间点应处于各次拟合的有效支持内。当前不支持左删失、区间删失、随机效应或 hare 平滑。

[公开 R 函数对照](../../validation/rms_ordinal_calibration/oracle.R) 使用 160 条合成记录。九组各十次重抽样，另两组四折验证。新增窗口对照覆盖指定及自动分数网格、可变秩半径、不同中心间距和两种平滑参数。核对逐行预测、十一列结果、缺失位置和筛选记录。自动网格案例在十次重抽样中有七次删除第二个变量。
