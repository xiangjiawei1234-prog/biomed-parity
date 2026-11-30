# 复杂抽样 Cox 生存预测

拟合 [调查加权 Cox 模型](survey-cox.md) 时设定 `keep_model=True`，随后调用 `predict_survival` 取得各协变量组合的生存曲线。标准误沿用拟合时的多阶段抽样、亚总体和孤立 PSU 设置。模型基线风险分层和抽样层可以分别指定。

使用 BRR、Jackknife、Bootstrap 等复制权重时，见[复制权重 Cox 的生存曲线与设计协方差](survey-cox-replicates.md#生存曲线与设计协方差)。两相抽样的预测入口见[两相 Cox](survey-cox-twophase.md)。新对象的协变量随时间变化时，见[时变生存轨迹](survey-cox-path.md)。

~~~python
from biomed_parity.survey_cox import svycoxph

model = svycoxph(
    time=[1, 2, 3, 4, 5, 6, 7, 8],
    status=[1, 0, 1, 1, 0, 1, 1, 0],
    covariates=[0, 1, 1, 0, 0, 1, 0, 1],
    weights=[1.1, 1.1, 0.8, 0.8, 1.3, 1.3, 1.0, 1.0],
    psu=["a", "a", "b", "b", "c", "c", "d", "d"],
    strata=[1, 1, 1, 1, 2, 2, 2, 2],
    keep_model=True,
)
curves = model.predict_survival([0, 1], times=[0, 2, 4, 6])
~~~

`survival`、`cumulative_hazard`、`variance_log_survival` 和 `standard_errors` 的每行对应一组新协变量，每列对应一个时点。后两个字段在 `se=False` 时为空。默认时点是拟合样本的不同事件时间，传入 `times` 时保留请求顺序和重复时点。曲线在首个事件前为 1。基线风险分层的模型需要给每组新协变量传入一个已经拟合的 `model_strata` 标签。

默认口径 `convention="linearization"` 用 Breslow 基线风险增量，可搭配 Efron 或 Breslow 的系数拟合。设同一时点的事件权重和为 $D_t$，风险集内的加权相对风险和为 $Y_t$，基线增量为 $D_t/Y_t$。计算方差时同时线性化该比率和拟合系数，再用联合影响函数估计两者的调查设计协方差。生存概率取累计风险的负指数，标准误为生存概率乘以对数生存方差的平方根。 [survey Cox 参考手册](https://search.r-project.org/CRAN/refmans/survey/html/svycoxph.html)

起止时间模型使用训练记录的 `start < t <= time` 风险窗口。各预测行的协变量在整个预测时间内保持固定。时点可沿用拟合时带符号的坐标。

`convention="survey_4.5"` 复现 survey 4.5 对未设基线分层模型的 `predict(..., type="curve")`。它沿用 R 的逐事件输出和同一事件时间的重复行。遇到并列事件时，`se=False` 随同一时点的前序事件减小风险集，`se=True` 为该时点的事件共用风险集。这两个调用在并列事件时可得出不同的曲线点估计。兼容方差沿用 R 的逐事件斜率方差及当前事件交叉项。

在起止时间模型中，`survey_4.5` 采用未加权的记录中心。其 `se=True` 路径将恰在事件时刻进入的记录计入基线风险总量，斜率校正继续使用 Cox 拟合的严格风险集。

R 4.5.3、survey 4.5 和 survival 3.8-6 下核对三个合成场景，包括两阶段 Breslow、三阶段调查域的 Efron 并列事件和三阶段基线风险分层。两个兼容场景的生存概率最大绝对差为 `5.56e-16`，对数生存方差最大绝对差为 `9.77e-15`。默认口径使用 R 逐行扰动抽样权重并重拟合，再用 `svyrecvar` 计算数值影响函数方差，三场景的标准误最大绝对差为 `3.81e-11`。

四个起止时间方案也与 R 逐行扰动重拟合核对，累计风险和设计标准误最大绝对差为 `3.92e-10` 和 `4.84e-11`。三个未分层方案另调用公开 R 预测接口核对两种 `se` 设置，兼容对数生存方差最大绝对差为 `1.22e-15`。 [起止时间 R 对照](../../validation/survey_cox_counting/oracle.R)

~~~bash
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error \
    tests/test_survey_cox_prediction.py tests/test_survey_cox_counting.py
~~~
