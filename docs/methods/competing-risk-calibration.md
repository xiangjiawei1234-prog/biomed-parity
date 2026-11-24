# 固定时点的竞争风险校准

`biomed_parity.competing_calibration.calibrate_competing_risks` 接收对齐的随访时间、事件编码和预测累积发生风险。状态 0 表示右删失，正整数标记事件类型。观察端按指定 `cause` 估计。输出包含横轴预测值、纵轴实际发生风险、每个横轴值的样本数，以及可选的删失伪值。调用者可直接用这两列绘制曲线。 [riskRegression 校准接口](https://search.r-project.org/CRAN/refmans/riskRegression/html/plotCalibration.html) · [Gerds 等方法论文](https://doi.org/10.1002/sim.6152)

```python
from biomed_parity.competing_calibration import calibrate_competing_risks

curve = calibrate_competing_risks(
    time=[1, 2, 2, 3, 4, 5],
    status=[1, 0, 2, 1, 0, 2],
    risks=[.13, .22, .33, .52, .64, .77],
    horizon=3,
    method="nne",
    estimator="jackknife",
)
print(curve.bandwidth, curve.predicted, curve.observed)
```

分位数组使用 `groups` 指定组数或完整的分组边界。近邻法 `method="nne"` 默认将预测概率保留两位小数，`round_digits=0` 或 `None` 保留原精度。局部法在每组单独估计 Aalen–Johansen 累积发生率，超过该组最大随访时间时返回 NaN。无竞争事件时退化为 Kaplan–Meier 的事件风险。Jackknife 法在全队列计算逐行伪值，再按组或近邻求均值。伪值允许超出 [0, 1]。`jackknife_cumulative_incidence` 也可单独调用。 [prodlim 的伪值定义](https://search.r-project.org/CRAN/refmans/prodlim/html/jackknife.html)

## 自动最近邻带宽

每条预测取小于或等于它的预测占比作为经验秩。省略 `bandwidth` 时，Python 对经验秩执行箱形核的两阶段直接代入法。计算使用 401 点线性网格，并在网格上估计高斯核六阶和四阶导数的积分。最近邻半径取带宽乘以样本数后向下取整。`curve.bandwidth` 记录实际带宽，也接受用户传入的固定带宽。分位数法的该字段为 `None`。 [KernSmooth 直接代入法](https://search.r-project.org/CRAN/refmans/KernSmooth/html/dpik.html) · [riskRegression 校准接口](https://search.r-project.org/CRAN/refmans/riskRegression/html/plotCalibration.html)

预测在舍入后全部相同时，带宽取 1，整队列形成一个校准点。riskRegression 2026.03.11 的局部法在这一分支取事件编码的均值。竞争事件示例的均值为 2，Python 的局部法在同一分支返回用 `prodlim` 独立验证的整队列累积发生率。若舍入后有多个预测值且秩四分位距为零，自动选择会报错，可显式指定带宽。直接代入法保留参考实现的右网格截断边界，浮点运算精度可能影响最大秩是否参与计算，进而改变带宽。

按少数离散预测值直接分组时，Python 保留样本和预测的原始对应关系。置信带、模型重拟合与图形样式仍待扩展。

## 本地对照

R 4.5.3、riskRegression 2026.03.11 和 prodlim 2026.03.11 验证七组人工输入。五组经过 `Score` 及 `plotCalibration` 核对预测坐标、校准结果、人数和伪值，包含竞争事件、单事件、显式分组边界、并列随访与并列预测。两组直接核对末尾唯一受试者的删失和事件。最大绝对差低于 `1.6e-14`。另用独立的逐个删除重估验证排序后按风险集线性遍历的伪值计算。

自动带宽另用 KernSmooth 2.23.26 与同版本 R 环境对照六组输入，覆盖半舍入点、并列预测、不舍入、常值与零秩四分位距。五组比较所选带宽、坐标和邻域人数，零四分位距核对 R 与 Python 报错。局部常值的累积发生率由独立拟合验证。扩大到 498 种经验秩分布后，发现一组含 84 个不同预测值的分布因最右网格端点舍入产生约 0.0014 的带宽差异。

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest \
  tests/test_competing_calibration.py tests/test_competing_calibration_bandwidth.py -q
```
