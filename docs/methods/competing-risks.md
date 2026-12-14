# cmprsk 竞争风险分析

`pycmprsk` 提供 Fine–Gray 模型、累积发生率和 Gray 检验。仓库补齐本地对照中发现的两种输出行为。两个接口接受 NumPy 可读数组，可独立用于已有的累积发生率曲线或事件残差。

## Fine–Gray 回归

```python
from biomed_parity.fine_gray import fine_gray

fit = fine_gray(time, status, x, cengroup=site, failcode=3, cencode=9)
if fit.converged:
    incidence = fit.predict(new_x, times=[1, 3, 5])
```

原生实现支持 Python 3.11 和 3.12，无需 R 或 pycmprsk。每人一行，协变量矩阵省略截距。向量代表单列，单个多变量预测对象需要传入二维矩阵。除目标事件和删失外的编码均视为竞争事件。组内独立估计删失分布。分析前应确认各组有足够的删失随访支持。输入需完整且有限。

对时间排序后，以反向累加计算仍在随访者的风险矩，以正向累加计算更早竞争事件的加权贡献。删失生存曲线按 R 的左侧查询规则取值。每个删失组分别累积方差校正项。组数与协变量数固定时，每轮无需构建个体与事件时点的二维风险表。每个删失组仅保存本组观察时点、风险人数和删失跳跃。连续时变模型在目标事件时点更新受影响组的权重，方差修正按各组本地时间索引累积。固定和分段模型逐组临时展开曲线，组数增加时计算成本仍会上升。

`coefficients` 为对数亚分布风险比，`covariance` 是含删失校正的三明治协方差，`information` 是信息矩阵。指定 `variance=False` 可跳过三明治计算。`event_times`、`jumps` 和 `residuals` 每个不同目标事件时点一行，残差按并列事件求和。`predict` 返回个体 × 时点的右连续累积发生率。最后一个目标事件之后保持末值，不能据此推断更远期风险。解释系数前应先检查 `converged`。

[cmprsk 手册](https://cran.r-project.org/web/packages/cmprsk/refman/cmprsk.html#crr) · [R 方差计算](https://github.com/cran/cmprsk/blob/master/src/crr.f) · [Python 版本要求](https://pypi.org/project/pycmprsk/) · [本地 R 对照](../../validation/fine_gray/oracle.R)

### 时变效应

```python
import numpy as np

fit = fine_gray(
    time, status, x, cov2=z, cengroup=site,
    tf=lambda t: np.column_stack((t, np.log1p(t))),
)
incidence = fit.predict(new_x, times=[1, 3, 5], cov2=new_z)
```

上例中 `z` 有两列。第一列的效应随时间线性变化，第二列的效应随 `log(1+t)` 变化。回调在排序去重的目标事件时间上求值，每列乘以相应协变量。预测复用拟合时的时间变换。只含时变效应时可省略固定设计。时变项描述基线协变量与时间的交互，不接受随访期间逐行更新的协变量历史。

对少量重复的时间函数取值，按相同取值合并事件时点，分别计算风险矩。每个时段都使用原始全队列的风险集和删失权重。先累加同一人的得分再计算三明治协方差，以保留跨时段相关性。只预测少量时点时，先按时间函数汇总基线风险增量，再按个体组合。下面的模型允许治疗效应在第 30 天后变化。

```python
fit = fine_gray(time, status, x, cov2=treatment, tf=lambda t: (t >= 30).astype(float))
risk = fit.predict(new_x, [14, 30, 90], cov2=new_treatment)
```

这里的 `x` 和 `new_x` 应包含治疗主效应。第 30 天起，治疗的对数亚分布风险比为主效应与新增系数之和。函数在目标事件时间取值，等于切点的事件计入后一段。

连续变化的时间函数按事件时点更新风险权重。固定项及固定项与时变项之间的交叉乘积，先按受试者累计权重，再统一计算。时变项按以下规则选择计算路径。计算量仍随样本数与不同目标事件时点数的乘积增长。分组删失校正采用区间差分汇总。该路径的性能与固定效应基准不同。[R 时变参考](../../validation/fine_gray/varying.R)

#### 多个连续时变项的性能

多个协变量共用相同时间函数时，先按时间函数对累计风险权重，再求对应的协变量交叉乘积。单个协变量展开为多个时间函数时，先计算不重复的基线协变量对的风险矩，再按时间函数展开。分组检查整列，后期才发生变化的列也能区分。两者都不重复时直接按时点计算矩阵乘积。稳健协方差的得分计算按批处理，每批最多 64 个目标时点，按 8 MiB 的权重缓存预算缩小批次，至少保留一个时点。该预算不含设计矩阵、矩阵乘积和其他临时数组。

[性能脚本](../../validation/fine_gray/benchmark.py) 使用 3,600 人、1,243 个不同目标事件时点、8 个删失组、2 个固定项和 24 个时变项。下表是本机单线程 BLAS 下三次拟合耗时的中位数，包含稳健协方差。新旧模型的对数似然在打印精度下一致。

| 时变设计 | 旧版 `777ac50` | 优化后 | 加速倍数 |
| --- | ---: | ---: | ---: |
| 24 个协变量共用一个时间函数 | 2.619 秒 | 0.432 秒 | 6.06 |
| 6 个协变量各用 4 个时间函数 | 2.666 秒 | 0.436 秒 | 6.11 |
| 1 个协变量用 24 个时间函数 | 2.643 秒 | 0.469 秒 | 5.64 |
| 24 个协变量各用不同的时间函数 | 2.580 秒 | 1.167 秒 | 2.21 |

复现前三行用 `3600 --wide`，最后一行加 `--distinct`。计时受硬件与并发负载影响。四种设计另用 [R cmprsk 对照](../../validation/fine_gray/wide.R) 验证 360 行合成数据。单协变量展开 24 个时间函数的算例，信息矩阵条件数约 1.48 万，稳健协方差使用绝对容差 2e−11 和相对容差 1e−11。其余拟合量使用绝对容差 2e−11，预测用 2e−12。

### 公式与因子水平

```python
from biomed_parity.fine_gray_formula import fine_gray_formula

model = fine_gray_formula(
    "Hist(time, status) ~ age * arm + log1p(marker)", data,
    cause=2, cengroup="site", factor_levels={"arm": ["standard", "low", "high"]},
)
incidence = model.predict(new_data, times=[1, 3, 5])
```

`model.columns` 和 `model.fit.coefficients` 按同一顺序排列。新数据只需提供预测变量，因子沿用训练编码。公式支持固定主效应、含主效应的交互和数值变换。`.` 排除响应及指定的删失组列。先执行 `subset`，再按公式涉及的列删除缺失行，`model.included` 记录原数据零基行号。用 `na_action="raise"` 拒绝缺失值。当前仅支持双参数响应，未实现左截断。

公式中可写 `Hist(time, status) ~ age + arm + cov2(marker)`。单独相加的 `cov2` 项默认与事件时间相乘。自定义时间变换通过 Python 的 `tf` 参数提供。`cov1(age)` 与普通主效应 `age` 等价。

[R 的 FGR 公式](https://search.r-project.org/CRAN/refmans/riskRegression/html/FGR.html) · [FGR 与 model.matrix 加 crr 对照](../../validation/fine_gray/formula.R)

## 给定时点的累计发生率与方差

`cmprsk_timepoints(curve_times, estimates, variances, times)` 接收一条阶梯曲线。曲线时间允许重复，以分别保存跃点前后的值。返回排序并去重的查询时间、右连续估计和方差。在曲线的时点范围之外返回 `NaN`，并省略输入中的 `NaN` 时间。无穷查询时间抛出 `ValueError`。

```python
from biomed_parity.competing_risks import cmprsk_timepoints

times, incidence, variance = cmprsk_timepoints(
    [0, 3, 3, 5],
    [0, 0, 0.25, 0.25],
    [0, 0, 0.04, 0.04],
    [2, 3, 5, 6],
)
```

此例在时间 3 取跳变后的累计发生率 0.25，在时间 6 返回 `NaN`。也可以遍历 `pycmprsk.cuminc(...).curves`，将每条曲线的 `time`、`est` 和 `var` 传入该函数。

## 按唯一目标事件时间合计残差

`cmprsk_residuals_by_time(event_times, event_residuals)` 输入一行一个目标事件的残差矩阵及对应时点。先按照时点稳定排序，再将并列事件的残差相加。返回升序的唯一时点及合计矩阵。映射输入前先应用模型拟合时的完整病例、事件编码和 `subset`，然后按原生残差实际顺序配齐时点。

```python
from biomed_parity.competing_risks import cmprsk_residuals_by_time

times, residuals = cmprsk_residuals_by_time(
    [2, 3, 3],
    [[0.1, -0.2], [0.4, 0.2], [-0.1, 0.3]],
)
```

输出与 R 的 `crr()` 一样在时间 3 使用一行残差。若来自 `pycmprsk` 拟合，返回时点可与 `fit.uftime` 比对。

本地对照涵盖三组、三层分层检验、两个事件类型、并列时点和一个缺失病例，以及目标事件非默认编码、时变效应和分组删失。两种适配后 82 个字段均符合容差。 [验证记录与命令](../../validation/adoption/pycmprsk/README.md)

## 依赖协变量的删失权重

[wtcrsk 的 crr.wt](https://rdrr.io/cran/wtcrsk/man/crr.wt.html) 提供 Cox 删失模型和分层 Cox 删失模型。使用 `fine_gray(..., censoring_covariates=z, cengroup=site)`，各中心共用删失回归系数，基线风险各自估计。省略 `cengroup` 时只有一个基线。省略 `censoring_covariates` 时沿用 cmprsk 的 KM 路径。输入时间以同一单位表示，每行一人。

```python
from biomed_parity.fine_gray_formula import fine_gray_formula

model = fine_gray_formula(
    "Crsk(t, status) ~ treatment + age", data,
    censoring_formula="Cens(t, status) ~ age + severity", cengroup="site",
)
print(model.fit.coefficients, model.fit.censoring_coefficients)
print(model.fit.covariance)
```

两条公式共用子集和完整记录，删失公式还可简写为 `~ age + severity`。新数据预测只需结局模型变量。删失回归使用 Breslow 并列规则。发生竞争事件的个体在后续风险集中按条件删失生存率之比加权，两个端点均包括当时的删失跳跃。默认稳健协方差计入删失回归系数和各层基线的估计误差。`conservative=True` 固定权重，与 R 的同名选项对应，这个名称不保证每个标准误都更大。

### 参考版本和已知差异

[CRAN 归档源码](https://cran.r-project.org/src/contrib/Archive/wtcrsk/wtcrsk_1.6.tar.gz) 版本 1.6，GPL ≥ 2，SHA-256 为 `371877f6e01c3144da45d291dd93fb879f01a137d2bdd0a22e48b69c0cd10f11`。可用 `BIOMED_WTCRSK_REFERENCE_LIB` 指定其安装目录。[包对照](../../validation/fine_gray/cox.R) 和 [独立 R 对照](../../validation/fine_gray/cox-independent.R) 使用同一批 96 人的合成数据。

- 归档版以单精度传值。最早并列记录排在首位且发生竞争事件时，首条记录的删失生存率分母用了下一个时间点。仅调换并列记录的顺序，R 的首个系数就变化约 0.00031 至 0.00044。Python 保留同一时点的共同分母，调换行序后系数与协方差稳定。
- 分层模型的完整标准误与归档版最多相差约 0.00052。Python 将基线扰动限制在对应层内，所有层共同贡献删失回归系数的扰动。独立 R 脚本用 `survival::coxph` 重新估计删失模型，对每位受试者的权重做双向扰动并重拟合，核对完整协方差及固定权重协方差。四个固定效应方案和一个带时变项的方案与 Python 的协方差绝对差均小于 1e−9。
- 此路径需要观测到删失，且删失模型可识别。时变项只作用于结局模型，删失预测因子为基线变量。删失权重逐目标时点计算，计算量随事件时点和样本数的乘积增长。

### 基线累积风险和预测标准误

Cox 删失路径设置 `influence=True` 时，拟合结果保留按输入行排列的系数影响值和基线跳跃对数影响值。公式接口中，行顺序对应 `model.included`。只有开启方差计算时才可使用这个选项。

```python
model = fine_gray_formula(
    "Hist(t, status) ~ treatment + age", data,
    censoring_formula="~ age + severity", cengroup="site", influence=True,
)
print(model.fit.baseline_se)
print(model.predict_se(new_data, times=[6, 12, 24]))
```

`baseline_se` 对应零协变量下的累积亚分布风险。预测标准误则针对固定新资料的累积发生概率，返回「预测对象 × 查询时间」矩阵。计算先合并同一人的系数和基线影响，再对累积风险做概率变换。首个目标事件前的标准误为零。新增存储量与训练人数乘以不同目标事件时点数成正比，默认关闭。

完整校正计入删失权重对基线风险分母的直接影响。wtcrsk 1.6 的基线影响值经回归系数间接计入删失模型估计误差，未单列上述直接项。未分层、无并列的算例中，两种基线标准误的最大绝对差为 0.00273。固定删失权重时与归档版对照的绝对差小于 2e−7，最早记录并列时采用首行非竞争事件的参考排列。独立 R 个案权重微分覆盖四个固定效应方案、一个时变方案及两种方差模式，基线和首个预测对象逐时点标准误与 Python 的最大绝对差小于 1e−9。

#### 少量查询时点的低内存模式

将拟合选项改为 `influence="stream"`，可用 `model.fit.baseline_se_at([6, 12, 24])` 和 `model.predict_se(new_data, times=[6, 12, 24])` 查询标准误。直接调用 `fine_gray` 时，两个方法都在返回的拟合对象上。时间可重复或乱序，包含恰好发生在查询时刻的事件。

该模式保留训练风险集、删失模型和系数影响值，查询时只重算到最晚请求时点。预测按批执行，每批最多 64 个对象。使用对数累积风险归一化跳跃权重，逐时点更新影响值。每批都要重新遍历风险集，因此频繁查询或大批量预测时应实测时间开销。需要完整的逐人基线影响矩阵时仍用 `influence=True`。保存流式模型时须按训练数据管理其访问权限。

[性能脚本](../../validation/fine_gray/benchmark.py) 用 `3600 --influence` 和 `3600 --influence --stream` 分别启动单线程进程。1,209 个目标事件时点，5 个对象查询 3 个时点，本机进程峰值内存分别为 192.4 和 58.3 MiB。该数值包含解释器与依赖库。分层删失、并列时点、固定项及连续时变项的标准误均用个案权重扰动复核。

## Kaplan–Meier 删失权重的预测标准误

在没有删失回归预测因子的模型中，`km_variance="cmprsk"` 仍为默认值，沿用 `cmprsk::crr` 的方差校正。若需要个体预测标准误，可明确选择 `km_variance="case_weight"`。两个选项使用相同的拟合过程，估计系数和点预测保持不变。

```python
from biomed_parity.fine_gray import fine_gray

fit = fine_gray(time, status, x, cengroup=site,
                km_variance="case_weight", influence="stream")
print(fit.baseline_se_at([6, 12, 24]))
print(fit.predict_se(x[:5], times=[6, 12, 24]))
```

个案权重法对每个删失组的 Kaplan–Meier 乘积逐项求导。若竞争事件发生于 s，后续目标事件发生于 t，删失生存率比值包含从 s 到 t 之前的删失跳跃。在险人数为 Y、同一时点删失数为 d 时，负对数跳跃的导数包含分母 Y−d。若整组剩余人员均删失，生存率归零，后续该组的竞争事件权重为零。各组贡献共同进入目标事件风险集，校正不限定于目标事件所在组。这些约定使方差可能不同于默认值。`conservative=True` 可固定估计的删失权重。

[独立 R 核验](../../validation/fine_gray/cox-independent.R) 以 `cox.json` 为数据输入，加 `--km` 选项。对 96 位受试者逐人改变权重，分别调用 `survival::survfit` 并重拟合亚分布风险模型，核对四个固定效应设计和一个连续时变设计。系数、协方差、基线风险增量、基线与个体预测标准误的绝对差均小于 1e−9。个案权重法在方差计算时逐时点重建风险集，超大队列应先评估耗时。
