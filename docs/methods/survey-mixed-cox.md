# 复杂抽样下的混合效应 Cox 回归

`svycoxme` 将病例加权的高斯混合 Cox 拟合、固定效应得分残差及多阶段 Taylor 方差组合在一起。抽样单位由 `psu` 给出，模型随机截距由 `cluster` 给出，两者可来自不同的分类。抽样分层用 `strata`，模型基线风险分层用 `model_strata`。`start` 支持开放入组时间，`fpc` 采用逐阶段抽样比例，`subset` 从原设计选择亚总体。 [CRAN svycoxme 手册](https://cran.r-project.org/web/packages/svycoxme/refman/svycoxme.html#svycoxme)

```python
from biomed_parity.survey_mixed_cox import svycoxme

result = svycoxme(
    stop, event, design, hospital, sampling_weights,
    start=entry, psu=sampling_units, strata=sampling_strata,
    model_strata=baseline_strata, fpc=sampling_fractions,
    subset=domain, ties="efron",
)
```

`result.coefficients` 给出固定系数，`result.covariance` 给出抽样方差，`linearized` 给出按原始行序排列的固定效应影响量。`result.fit.covariance` 是加权部分似然提供的模型协方差。Taylor 入口的 `case_weights` 在抽样权重归一后逐行相乘。可用 `covariance_kernels` 与 `kernel_scales` 拟合相关随机截距。残差自由度为设计自由度减固定系数数目加一。 [相关随机截距方法](coxme-covariance.md)

Taylor 与重复权重入口都支持 `offset=`，按原设计行传入已知对数风险。Taylor 得分残差在含偏移量的风险集中计算。对应的 R 方差对照使用 `survival::coxph` 的得分残差和 `survey::svyrecvar`。 [含偏移的抽样基准](../../validation/survey_mixed_cox/README.md)

两个入口都可用 `cluster=None` 和 `random_design=` 指定随机斜率或交叉效应。`random_effect_ids` 标记设计列，`covariance_kernels` 按设计列排列。亚总体与重复权重只筛选设计行，保留完整核矩阵以维持各随机效应间的相关性。 [显式随机设计](coxme-covariance.md#相关斜率与交叉效应) · [复杂抽样对照](../../validation/survey_mixed_cox/random-design.R)

## Taylor 生存区间

向 `svycoxme`、`svycoxme_twophase` 或 `svycoxme_pps` 传入 `keep_prediction_data=True`，再调用 `result.predict_survival` 或 `result.predict_marginal_survival`。参数与下文重复权重示例相同。模型有分层时，在 `strata` 中传入原始模型分层标签。保存的风险集和联合得分会增加内存开销。

对每条记录的抽样权重取对数并求导。权重归一化时同时计入分母变化。预测使用固定系数与随机效应的联合信息逆矩阵、直接基线跳跃导数和入组前后共用风险的影响量。抽样方差按原始多阶段设计递归汇总。生存标准误由累计风险标准误乘以生存概率得到，区间使用累计风险对数上的正态近似。计算时固定核尺度，因此未包含其估计误差。返回的固定系数协方差仍按 `svycoxme` 的得分残差口径计算。

[R 参考](../../validation/survey_mixed_cox/random-design.R) 对亚总体内每行抽样权重分别向上和向下扰动，重新归一化和拟合，再用 `svyrecvar` 汇总数值导数。另以 Efron 并列事件检验额外病例权重和不同基线分层的整簇数值导数。

两相抽样先将同一人的多条随访记录相加，再计算两相方差的总和。精确 PPS 按实际抽样单位汇总后应用所选的 HT 或 Yates–Grundy 公式。若计算得到明显为负的方差，预测将报错。R 对照按人或抽样单位整体扰动权重，以独立的 Efron 风险集和正态积分计算新个体的条件与边际累计风险。[数值导数](../../validation/survey_mixed_cox/curve-gradient.R) · [两相抽样](../../validation/survey_mixed_cox/two-phase.R) · [精确 PPS](../../validation/survey_mixed_cox/pps.R)

## 重复权重

已有发布权重表时，先用 `svrepdesign` 构建设计，再调用 `svycoxme_replicates(stop, event, design_matrix, hospital, replicate_design)`。每列重复权重都重拟合模型并排除权重为零的行。结果保留 `replicate_estimates` 和方差中心 `variance_center`。

R 1.0.0 的重复权重入口默认将全样本权重归一到和为 1。指定 `rescale=None` 时归一到均值为 1。合并权重的各列共用第一列的均值归一化，非合并权重先乘全样本权重。混合模型的方差参数和固定系数会随这一归一化变化。Python 另接受 `rescale=False` 使用原始权重。 [抽样重复权重方法](survey-replicates.md) · [R 参考及源代码核验](../../validation/survey_mixed_cox/README.md)

### Taylor 生存区间

向 `svycoxme`、`svycoxme_twophase` 或 `svycoxme_pps` 传入 `keep_prediction_data=True`，再调用 `result.predict_survival` 或 `result.predict_marginal_survival`。参数与下文重复权重示例相同。模型有分层时，在 `strata` 中传入原始模型分层标签。保存的风险集和联合得分会增加内存开销。

对每条记录的抽样权重取对数并求导。权重归一化时同时计入分母变化。预测使用固定系数与随机效应的联合信息逆矩阵、直接基线跳跃导数和入组前后共用风险的影响量。抽样方差按原始多阶段设计递归汇总。生存标准误由累计风险标准误乘以生存概率得到，区间使用累计风险对数上的正态近似。计算时固定核尺度，因此未包含其估计误差。返回的固定系数协方差仍按 `svycoxme` 的得分残差口径计算。

[R 参考](../../validation/survey_mixed_cox/random-design.R) 对亚总体内每行抽样权重分别向上和向下扰动，重新归一化和拟合，再用 `svyrecvar` 汇总数值导数。另以 Efron 并列事件检验额外病例权重和不同基线分层的整簇数值导数。

两相抽样先将同一人的多条随访记录相加，再计算两相方差的总和。精确 PPS 按实际抽样单位汇总后应用所选的 HT 或 Yates–Grundy 公式。若计算得到明显为负的方差，预测将报错。R 对照按人或抽样单位整体扰动权重，以独立的 Efron 风险集和正态积分计算新个体的条件与边际累计风险。[数值导数](../../validation/survey_mixed_cox/curve-gradient.R) · [两相抽样](../../validation/survey_mixed_cox/two-phase.R) · [精确 PPS](../../validation/survey_mixed_cox/pps.R)

## 重复权重生存区间

```python
fit = svycoxme_replicates(
    stop, event, x, None, replicate_design, random_design=z,
    covariance_kernels=kernels, start=start, rescale=None, keep_fits=True,
)
conditional = fit.predict_survival(times, new_x, random_design=new_z, entry=entry)
population = fit.predict_marginal_survival(
    times, new_x, random_design=new_z, entry=entry, confidence_level=.90,
)
```

`keep_fits=True` 保留每个成功的复制拟合，会增加内存用量。每次复制都重新预测，含其基线、固定系数、随机效应和自由估计的核尺度。指定 `random_variance` 时所有复制都使用这个给定值。结果的 `survival_se` 和 `cumulative_hazard_se` 分别来自生存率与累计风险的复制方差。方差按设计使用全样本或有效复制均值作中心，`lower` 和 `upper` 采用累计风险对数上的正态近似，默认 95%。只需点估计时可省略保留选项并指定 `confidence_level=None`。

若模型按簇标签拟合且复制删除了目标簇，无法直接获得该簇的条件预测。显式随机设计应在所有复制中使用同一组列。调用内层 `fit.fit` 的预测方法得到的是模型方差口径。[R 复制方差对照](../../validation/survey_mixed_cox/random-design.R)

## 两相抽样

`svycoxme_twophase` 接收完整第一相抽样框和第二相纳入掩码 `phase2`。模型输入可按完整抽样框或第二相顺序提供。每人有多条起止记录时，用 `unit_index` 将每条模型记录映射到第一相抽样框的零基行号。`subset` 选择第二相中的分析域，域外单位在原抽样设计中的影响量取零。拟合默认将域内权重归一到均值为 1，`rescale=False` 使用原始逆纳入概率。 [R 两相抽样手册](https://search.r-project.org/CRAN/refmans/survey/html/twophase.html)

`phase1_covariance` 和 `phase2_covariance` 给出两相各自的方差贡献。`linearized` 按第一相抽样框排列，重复记录先在单位内汇总。支持第一相分层有限总体、第二相分层或整簇抽样，以及相关随机斜率和交叉效应。 [两相抽样混合 Cox 基准](../../validation/survey_mixed_cox/README.md#两相抽样)

`missing="omit"` 可[按随访记录处理缺失](survey-cox-twophase.md#按随访记录处理缺失)。`record_included` 标记第二相内保留的具体区间，`included` 标记第一相抽样框中仍有有效随访的单位。域内权重按保留的记录归一化。

## 无放回 PPS

`svycoxme_pps` 用抽中 PSU 的联合纳入概率矩阵估计方差。对角线给出各 PSU 的边际纳入概率，用于模型权重。矩阵默认按排序后的 PSU 标签排列，`psu_order` 可声明其他顺序。`variance="HT"` 使用 Horvitz–Thompson 方差，`variance="YG"` 使用 Yates–Grundy 方差。每个抽中 PSU 的记录影响量先在 PSU 内汇总。支持单阶段整群、分层和亚总体。 [R 联合纳入概率接口](https://search.r-project.org/CRAN/refmans/survey/html/HR.html) · [PPS 混合 Cox 基准](../../validation/survey_mixed_cox/README.md#无放回-pps)

仅有各阶段边际抽样概率时，可用 `svycoxme(..., pps="brewer", fpc=stage_probabilities)`。每个阶段的抽样单位可有不同的抽样概率，单位内各记录使用同一概率。Brewer 方差按单位自身的有限总体修正加权，并以父单位的抽样概率递归汇总子阶段方差。`ultimate_cluster=True` 只计算第一阶段。 [R PPS 设计](https://search.r-project.org/CRAN/refmans/survey/html/svydesign.html)

### 单阶段边际概率近似

没有联合纳入概率时，`svycoxme_pps` 也支持 Overton 和 Hartley–Rao 两种近似。`inclusion` 按抽中的 PSU 给出一阶纳入概率，每个单位只填一个值。`psu` 和 `strata` 仍与模型记录逐行对齐，`psu_order` 明确概率的顺序。抽样层之间不共享方差项。

```python
from biomed_parity.survey_mixed_cox import svycoxme_pps

fit = svycoxme_pps(
    time, event, x, cluster, psu=site, strata=region,
    inclusion=site_probabilities, psu_order=site_names,
    approximation="HR", hr_psum=population_summary,
    variance="YG", keep_prediction_data=True,
)
```

`approximation="HR"` 时，`population_summary` 是按抽样层标签索引的字典。每层取总体所有单位纳入概率的平方和，除以该层抽中的单位数。单层设计可直接传一个数。省略 `hr_psum` 时按样本中不同 PSU 的平均纳入概率估计。`approximation="overton"` 不使用该汇总量。两种近似均支持 HT 和 YG，以及生存曲线的设计标准误。实现按层汇总加权影响量，无需构造完整的 PSU 两两矩阵。[R 设计文档](https://search.r-project.org/CRAN/refmans/survey/html/svydesign.html) · [总体汇总量定义](https://search.r-project.org/CRAN/refmans/survey/html/HR.html)
