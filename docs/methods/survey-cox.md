# survey 的加权 Cox 回归

Python 入口为 `biomed_parity.survey_cox.svycoxph`。支持右删失、起止时间记录、数值设计矩阵、正抽样权重、单阶段或多阶段分层聚类抽样、有限总体修正，以及独立设置的基线风险模型分层。Efron 和 Breslow 两种并列事件算法可选。 [survey 手册](https://r-survey.r-forge.r-project.org/pkgdown/docs/reference/svycoxph.html) · [带权 Cox 与抽样解释](https://www.mayo.edu/research/documents/biostat-58pdf/doc-10027288)

```python
from biomed_parity.survey_cox import svycoxph

fit = svycoxph(
    time=[1, 2, 3, 4, 5, 6, 7, 8],
    status=[1, 0, 1, 1, 0, 1, 1, 0],
    covariates=[0, 1, 1, 0, 0, 1, 0, 1],
    weights=[1.1, 1.1, 0.8, 0.8, 1.3, 1.3, 1.0, 1.0],
    psu=["a", "a", "b", "b", "c", "c", "d", "d"],
    strata=[1, 1, 1, 1, 2, 2, 2, 2],
)
print(fit.hazard_ratios, fit.covariance)
```

每行一个观测。分类变量应在调用前编码为数值列，设计矩阵无需截距。权重以模型样本均值归一化，对应 `rescale=TRUE`。估计的 Cox 得分在个体层面线性化，并在每个抽样层内按 PSU 加总、中心化及作小样本修正。

传入 `start` 后，`time` 表示区间停止时间，每行在 `start < t <= time` 时进入风险集。两个边界须为有限数，并可使用带符号的时间坐标。同一对象有时变协变量时，可在协变量改变处拆为不重叠的记录，各行沿用抽样单位 ID 与抽样权重。事件定义在该行停止时间。近并列校正同时应用于起止边界，校正后区间须仍有正宽度。 [R 计数过程 Cox](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/coxph.html)

多阶段设计将 `psu`、`strata` 和 `fpc` 按行与观测对齐，每列对应一个抽样阶段。同一父单位及子层中的抽样比例须保持恒定。省略抽样层或比例的尾列分别代表不分层或放回抽样。默认沿嵌套抽样单元递归计算 Taylor 方差，`ultimate_cluster=True` 只用首阶段。原设计中只有一个非必入单位的层默认报错，也可用 `lonely_psu` 选择 `remove`、`certainty`、`adjust` 或 `average`。 [多阶段 Taylor 方差](https://search.r-project.org/CRAN/refmans/survey/html/svyrecvar.html)

传入布尔掩码 `subset` 估计亚总体。模型拟合使用掩码选中的观测，抽样方差仍保留各贡献层在原始设计中的单位数，域外行的线性化贡献为零。设计自由度按域内出现的首阶段单位和抽样层计算。域外的随访时间、结局和模型列可以缺失。

返回回归系数、模型协方差、设计调整协方差、标准误、风险比、正态 Wald 风险比区间和 p 值、部分对数似然以及设计和残差自由度。R 回放使用 `method="breslow"` 或 `method="efron"` 指定并列事件算法。抽样分层 `strata` 与模型基线风险分层 `model_strata` 可分别传入。

设定 `keep_model=True` 可用拟合对象计算 [生存预测曲线及标准误](survey-cox-prediction.md)。给定复制权重时见[复制权重 Cox](survey-cox-replicates.md)，两相抽样见[两相 Cox](survey-cox-twophase.md)。

本地使用 R 4.5.3、survey 4.5 和 survival 3.8-6，核对五个单阶段方案及七个两阶段或三阶段方案。多阶段方案包含基线风险模型分层、部分抽样层仅保留一个 PSU 的亚总体、首阶段近似和三种孤立 PSU 方差策略。七个方案的系数最大绝对差为 `4.45e-15`，设计协方差最大绝对差为 `1.50e-15`。另验证重排、权重全局缩放及多阶段方差增量。

另以四个起止时间方案与 `svycoxph(Surv(start, stop, event) ~ ...)` 对照，含延迟入组、同一抽样对象的时变协变量、并列与近并列、带符号时间、两阶段调查域及模型分层。回归系数、设计方差和对数似然的最大绝对差分别为 `5.56e-16`、`4.56e-17` 和 `8.53e-14`。 [起止时间 R 对照脚本](../../validation/survey_cox_counting/oracle.R) · [参考结果](../../validation/survey_cox_counting/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error \
    tests/test_survey_cox.py tests/test_survey_cox_counting.py
```
