# 复制权重的调查加权 Cox 回归

`svycoxph_replicates` 在调查分析权重及每列复制权重上拟合相同的 Cox 模型，使用设计的 `scale`、`rscales` 和 `mse` 构建设计协方差。可与已生成的 BRR、Fay、Jackknife、Bootstrap 或其他复制权重配合。参照分析权重的构造和设计自由度见 [重复权重调查设计](survey-replicates.md)。 [R 复制权重方差](https://search.r-project.org/CRAN/refmans/survey/html/withReplicates.html)

```python
import numpy as np

from biomed_parity.survey_cox_replicates import svycoxph_replicates
from biomed_parity.survey_replicates import svrepdesign

time = [1, 2, 3, 4, 5, 6, 7, 8]
status = [1, 0, 1, 1, 0, 1, 1, 0]
treatment = [0, 1, 1, 0, 0, 1, 0, 1]
weights = [1.1, 1.1, 0.8, 0.8, 1.3, 1.3, 1.0, 1.0]
factors = np.array([
    [1.6, 0.4, 1.1, 0.9], [1.6, 0.4, 1.1, 0.9],
    [0.4, 1.6, 0.8, 1.2], [0.4, 1.6, 0.8, 1.2],
    [1.4, 0.6, 0.7, 1.3], [1.4, 0.6, 0.7, 1.3],
    [0.6, 1.4, 1.4, 0.6], [0.6, 1.4, 1.4, 0.6],
])
design = svrepdesign(weights=weights, repweights=factors, type="other", combined_weights=False,
                     scale=0.25, rscales=[1, 1, 1, 1])
fit = svycoxph_replicates(time, status, treatment, design)
print(fit.hazard_ratios, fit.standard_errors, fit.replicate_estimates)
```

支持右删失和 `start` 起止时间记录、Efron 或 Breslow 并列规则、模型分层和布尔调查域掩码。每次拟合使用同一全样本时间校正。正权重记录的协变量和结局含义与 [Taylor 加权 Cox](survey-cox.md) 一致。复制系数按 `replicate_estimates[复制编号, 回归系数]` 排列，`included` 给出全样本分析域。标准误及 Wald 风险比区间使用复制协方差。朴素协方差和部分对数似然来自全样本 Cox 拟合。

默认 `convention="positive_weights"` 只使用复制分析权重大于零的记录。没有事件、信息阵秩不足或没有有限估计的复制，其系数返回 `NaN`，计算设计方差时剔除。方差中心由 `variance_center` 返回，按设计设置取全样本系数或有效且 `rscales>0` 的复制均值。

`convention="survey_4.5"` 使用 R 包的默认归一化及 `1e-10` 权重位移。Efron 计算会将这些极小权重事件计入并列事件数。复制系数可因此变化，全样本拟合仍使用原抽样权重。 [R 调查加权 Cox](https://search.r-project.org/CRAN/refmans/survey/html/svycoxph.html)

R 4.5.3 和 survey 4.5 的三组方案各包含九次复制，覆盖因子权重与完整分析权重、Efron 和 Breslow、两种方差中心、零复制权重以及起止时间亚总体。默认口径对照 R `withReplicates` 正权重重新拟合，兼容口径对照公开 `svycoxph(..., return.replicates=TRUE)`。两种口径的复制系数及协方差最大绝对差分别为 `1.83e-9` 和 `5.66e-11`。Efron 起止记录中，两类 R 复制系数最大相差 `0.0332`。 [R 对照脚本](../../validation/survey_cox_replicates/oracle.R) · [参考输出](../../validation/survey_cox_replicates/expected.json)

## 生存曲线与设计协方差

拟合时设定 `keep_model=True`。预测在全样本和每次有效复制上重新计算 Breslow 基线风险，再用该次拟合的系数计算固定协变量组合的曲线。由各次累计风险按设计规则计算对数生存方差，生存概率标准误使用 delta 法。

```python
model = svycoxph_replicates(time, status, treatment, design, keep_model=True)
curve = model.predict_survival([0, 1], times=[2, 4, 6], full_covariance=True)
print(curve.survival, curve.standard_errors)
```

`full_covariance=True` 返回对数生存的联合协方差矩阵，按协变量组合依次展开，每组内遵循请求的时点顺序。`return_replicates=True` 返回轴依次为复制、协变量组合、时点的累计风险数组。要求多个基线层联合预测时，`valid_replicates` 标记在每个所需层均有正权重记录且预测有限的复制。`variance_center` 返回累计风险尺度上的方差中心。`se=False` 可仅请求点估计。

用同一批 R 方案核对了三个协变量组合和六个时点。默认口径由 `withReplicates` 同时估计系数和 Breslow 曲线的方差。兼容口径用 R 公开拟合得到的复制系数和对应分析权重计算每条曲线，再调用设计的 `vcov`。复制累计风险、联合协方差和生存标准误的最大绝对差分别为 `5.25e-9`、`1.63e-9` 和 `1.47e-10`。 [R 复制方差](https://search.r-project.org/CRAN/refmans/survey/html/withReplicates.html)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_survey_cox_replicates.py
```
