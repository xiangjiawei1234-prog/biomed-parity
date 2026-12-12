# 两相抽样的调查加权 Cox 回归

`svycoxph_twophase` 将两相简单随机抽样的概率和方差与 Cox 部分似然结合。第一相可以是独立抽样或分层有限总体抽样。第二相可以在第一相样本上分层抽对象，也可以先分层抽整群再在群内抽对象。两相可以用不同层。 [R 两相抽样](https://search.r-project.org/CRAN/refmans/survey/html/twophase.html) · [两相总量与概率](survey-twophase.md)

```python
import numpy as np

from biomed_parity.survey_cox_twophase import svycoxph_twophase

i = np.arange(1, 25)
phase2 = i % 3 != 0
fit = svycoxph_twophase(
    time=(7 * i) % 13 + 1,
    status=(i % 5 != 0),
    covariates=((11 * i[phase2]) % 19 - 9) / 7,
    phase2=phase2,
    phase2_strata=i % 2,
    keep_model=True,
)
curve = fit.predict_survival([-0.5, 0.5], times=[2, 4, 6])
print(fit.hazard_ratios, curve.standard_errors)
```

- 抽样设计列和 `phase2` 掩码使用第一相抽样框的行序。生存、协变量及模型分层列可以使用全框行序，也可以只提供第二相入样记录。亚总体掩码 `subset` 可与任一行序对齐。返回的 `included` 始终对应第一相抽样框。
- `start` 指定起止时间窗口，风险集使用 `start < t <= time`。同一对象有多条时变协变量记录时，用 `unit_index` 将每条记录映射到第一相抽样框的零基行号。此时各模型列按记录对齐，抽样列和 `subset` 仍按抽样单位对齐。可只传第二相记录，也可传完整记录表。
- 抽样权重为两相概率乘积的倒数。同一抽样单位的记录沿用其抽样权重，各条记录的线性化贡献在计算方差前按单位加总。拟合权重按第二相记录中含调查域外零权重的均值重缩放。设计协方差采用复合 Horvitz–Thompson 公式，`phase1_covariance` 和 `phase2_covariance` 各自保留。
- `predict_survival` 默认加总 Breslow 风险增量。标准误将基线风险及系数同时线性化，并用拟合时的两相设计计算协方差。兼容口径 `convention="survey_4.5"` 在无模型分层、使用全部第二相样本的四组方案与 R 公开曲线输出对照。 [调查 Cox 曲线口径](survey-cox-prediction.md)

本地 R 4.5.3、survey 4.5 和 survival 3.8-6 验证七组数据，包括独立第一相、有限总体交叉分层、整群第二相、第二相普查、起止时间调查域和同一单位多记录。四组直接核对 `svycoxph`，另三组以 `coxph` 的加权系数影响量配合 `twophase2var` 对照。公开 R 入口在模型分层调查域返回长度错误，在两个起止时间调查域返回不同的系数影响量，所报协方差分别最大相差 `0.0151` 和 `0.0583`。 [R 对照脚本](../../validation/survey_cox_twophase/oracle.R) · [参考输出](../../validation/survey_cox_twophase/expected.json)

七组均另用 R 逐行扰动权重并重拟合。系数设计协方差与这套独立结果的最大绝对差为 `5.75e-11`，生存标准误最大绝对差为 `1.91e-11`。四套 R 兼容曲线的对数生存方差最大绝对差为 `7.11e-15`。

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error \
    tests/test_survey_cox_twophase.py tests/test_survey_twophase.py
```

## 按随访记录处理缺失

`svycoxph_twophase` 和 [`svycoxme_twophase`](survey-mixed-cox.md#两相抽样) 默认使用 `missing="raise"`。可显式指定 `missing="omit"`，在第二相已抽中的记录内，对时间、事件、协变量、模型分层等输入按行检查。混合模型同时检查随机效应设计、簇标签和已知偏移。支持 NaN、None 和 NumPy 掩码。无穷值和不合法的时间区间仍按输入错误处理。

- `record_included` 对应第二相的记录顺序。若输入全框多条记录，先用 `phase2[unit_index]` 筛出第二相记录，再对齐这个掩码。
- `included` 与第一相抽样框逐行对齐。只要还有一段有效随访，该受试者就保留在分析中。没有有效记录的单位影响量为零。
- 缺失筛选不改变两相设计或纳入概率。系数估计只使用保留的区间，方差按原抽样单位汇总。该选项不填补随访空档，也不调整与结局有关的缺失机制。

抽样层、抽样单位、第二相纳入指示和记录映射应事先完整。混合模型的协方差核按原簇顺序提供。若某簇的全部标签都缺失，需提供完整的 `cluster_order` 才能定位原核矩阵中的行列。
