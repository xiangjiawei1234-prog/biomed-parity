# 高斯混合效应 Cox 回归

多中心或家系生存分析可用高斯随机效应表示同簇或相关簇的风险差异。`coxme_covariance` 迁移 `coxme::coxme` 和 `coxmeMlist` 的相关随机截距路径，使用给定的一个或多个协方差核。每个核可使用指定尺度，也可用拉普拉斯积分部分似然估计尺度。支持右删失记录、开放入组区间、分层基线、正病例权重，以及 Breslow 和 Efron 并列规则。 [coxme 方法手册](https://cran.r-project.org/web/packages/coxme/refman/coxme.html#coxme) · [协方差核接口](https://cran.r-project.org/web/packages/coxme/refman/coxme.html#coxmeMlist)

```python
from biomed_parity.coxme_covariance import coxme_covariance

fit = coxme_covariance(
    stop, event, design, site, [family_covariance, independent_covariance],
    cluster_order=site_ids,
    kernel_scales=[None, .25],
    start=entry,
    strata=cohort,
    weights=case_weights,
    offset=known_log_risk,
    ties="efron",
)
```

固定效应设计省略截距。核矩阵行列使用 `cluster_order`，省略时取排序后的簇标签。`kernel_scales` 的每个 `None` 对应一个待估参数。模型的随机效应协方差为各核乘以相应尺度后求和。`coefficients` 和 `covariance` 给出固定系数及其协方差，`random_effects` 是按 `cluster_ids` 排列的条件后验众数，`linear_predictor` 包含每行固定与随机贡献。`integrated_log_likelihood` 用于比较方差结构；`partial_log_likelihood` 与 R 的 `logLik(type="penalized")` 字段对应，实际的惩罚后值另由 `penalized_log_likelihood` 返回。 [coxme 对象及似然说明](https://cran.r-project.org/web/packages/coxme/refman/coxme.html#coxme.object)

`offset` 指定每行进入风险集的已知对数风险。它参与完整模型和零模型的部分似然。`risk_linear_predictor` 合并固定效应、随机效应和偏移量。`linear_predictor` 保留 R 预测接口的固定与随机效应口径。 [含偏移的 R 基准](../../validation/coxme_covariance/README.md)

## 固定效应与整体检验

`fit.contrast()` 返回各固定系数、风险比、对数风险比标准误、z 值、双侧 P 值和风险比区间。可用 `fit.contrast([[1, -1]], confidence_level=.90)` 比较两个固定系数的差。区间使用拟合核尺度下的联合信息矩阵。

`fit.likelihood_test("integrated")` 按积分似然与零模型比较，自由度为固定系数和待估核尺度的数量之和。`fit.likelihood_test("penalized")` 遵循 R 摘要的命名，使用代入随机效应众数的部分似然和惩罚模型有效自由度。两者均返回卡方统计量、自由度、上尾概率和相对零模型的 AIC、BIC 改善量。BIC 使用事件数，重复事件权重不改变这一计数。方差分量落在边界时，R 摘要使用的卡方近似需要单独评估。 [R 摘要对照](../../validation/coxme_covariance/oracle.R)

## 方差尺度区间

在 `coxme_covariance` 或 `coxme_covariance_design` 中传入 `profile_level=.90` 可计算 90% 轮廓似然区间。`fit.kernel_profile.indices` 给出待估核在输入中的零起始位置，`lower` 和 `upper` 沿用原始核的尺度。固定尺度不会得到区间。省略参数时跳过额外拟合。

每次固定一个尺度，重新求解其余自由尺度、固定系数及随机效应众数。从最优点向两侧搜索积分对数似然下降半个一自由度卡方临界值的位置。使用拉普拉斯近似，未加入随机模拟校正。该方法计算各尺度的单独区间，依赖常规大样本近似。接近边界时覆盖率可能偏离名义水平。

搜索使用核对角均值乘以尺度的自然对数，范围为 `[-16, 10]`。到达边界仍未穿越阈值时，下限记为零或上限记为正无穷。这表示在计算范围内未找到相应端点，不能据此判定方差为零。多峰时应另查似然曲线。R 参考对每个候选值用 [coxme 的 vfixed](https://stat.ethz.ch/CRAN/web/packages/coxme/refman/coxme.html#coxme) 复拟合，双核情形另用一维搜索估计另一个分量。[参考脚本](../../validation/coxme_covariance/profile.R)

## 相关斜率与交叉效应

`coxme_covariance_design` 接收任意数值随机设计矩阵。可在同一行编码中心截距、随该行暴露变化的中心斜率和实验室效应。每个核的行列对应 `random_design` 的列，`random_effect_ids` 提供同顺序的标签。核可分别作用于不同列块，缩放后的核之和须为正定。 [显式随机设计基准](../../validation/coxme_covariance/random-design.R)

```python
from biomed_parity.coxme_covariance import coxme_covariance_design

fit = coxme_covariance_design(
    stop, event, design, random_design, [site_kernel, lab_kernel],
    random_effect_ids=effect_labels,
    start=entry, offset=known_log_risk, ties="breslow",
)
```

## 拉普拉斯积分误差

两个入口都可设置 `refine_samples=8192, random_state=24`，在拟合所得固定系数和核尺度处估计积分部分似然的拉普拉斯误差。`fit.refinement` 给出对数修正、蒙特卡洛标准误、修正后的积分对数似然和重要性权重有效样本数。

默认 `refine_method="control"`，使用以后验众数为中心的多元 t 提议分布，并以拉普拉斯高斯近似作控制变量。`refine_df` 默认为 4。 `refine_method="direct"` 直接从拟合的高斯随机效应分布采样。 [coxme 的 refine.n 文档](https://cran.r-project.org/web/packages/coxme/refman/coxme.html#coxme)

独立 R 一维积分核对相关截距的组间差和显式随机斜率两个案例，后者包含延迟入组、分层、病例权重、偏移及 Efron 并列。相关截距例的积分对数修正约为 0.00442，显式斜率例约为 0.00263。两种 Python 估计均落在对应蒙特卡洛误差内，固定种子可复算。相关截距例另核对了 `coxme` 的两种修正输出。 [R 积分与采样](../../validation/coxme_covariance/laplace-refinement.R) · [参考值](../../validation/coxme_covariance/laplace-expected.json)

## 新数据的条件生存

```python
prediction = fit.predict_survival(
    [1, 2, 5], new_covariates,
    cluster=new_sites, strata=new_cohorts, offset=new_log_risk, entry=new_entry,
)
print(prediction.survival)
```

拟合结果的 `baseline` 记录每个分层的事件时刻及累计基线风险。可提供已拟合的簇标签，或用 `random_design` 组合任意已拟合随机效应。省略两者时，预测采用随机效应为零的参考个体。给定 `entry` 时，输出条件于该时刻存活，相应累计风险从入组时重置为零。结果按个体与时刻排列，另返回累计风险和对数风险。

本机 coxme 2.2-22 的 `predict.coxme` 在传入 `newdata` 时返回错误。R 对照将拟合所得对数风险传入 `survival::coxph` 的固定偏移，在各层通过 `survfit` 核对累计基线风险和新数据条件生存。两组案例覆盖 Breslow、加权 Efron、开放左进入、分层与新行偏移。 [R 生存预测手册](https://cran.r-project.org/web/packages/survival/refman/survival.html) · [本地参考](../../validation/coxme_covariance/laplace-expected.json)

### 条件生存的逐点区间

在 `predict_survival` 传入 `confidence_level=.90` 可得到累计风险标准误 `cumulative_hazard_se`、生存概率标准误 `survival_se` 和生存区间 `lower`、`upper`。区间采用 log-minus-log 变换。给定入组时间时，风险增量和基线方差累加事件区间 \((L,t]\) 内的贡献，系数误差使用该区间的联合风险梯度。无风险增量的时刻输出生存 1 和零标准误。

`fit.joint_covariance` 给出固定系数和已拟合随机效应的联合惩罚信息矩阵的逆，列顺序为固定效应后接随机效应。逐点区间使用该协方差与基线风险方差，条件于已拟合的核尺度。对于给定入组时间的相关截距模型和加权分层随机斜率模型，R 的 `coxsurv.fit` 采用同一建模口径，从计数过程预测区间计算标准误和区间端点。 [R 累计风险方差公式](https://github.com/therneau/survival/blob/master/R/coxsurvfit.R) · [R 并列事件计算](https://github.com/therneau/survival/blob/master/R/agsurv.R) · [本地验证脚本](../../validation/coxme_covariance/laplace-refinement.R)

## 边际生存

`fit.predict_marginal_survival` 按拟合的高斯随机效应分布积分，返回个体协变量和分层给定时的人群生存。必须提供一种随机效应方差来源。`cluster` 选取已拟合簇的方差，`random_design` 按拟合协方差计算该行随机效应组合的方差，`random_variance` 可直接指定方差或逐行给定方差。方差为零时使用固定效应曲线。

```python
prediction = fit.predict_marginal_survival(
    [1, 2, 5], new_covariates,
    random_variance=new_site_variance, strata=new_cohorts, confidence_level=.90,
    offset=new_log_risk, entry=new_entry,
)
```

给定入组时间 \(L\) 时，对人群生存计算 \(S(t)/S(L)\)。该比值反映了存活到入组时随机风险的分布变化。结果的 `cumulative_hazard` 为生存曲线的负对数，`linear_predictor` 为积分前的固定效应与偏移。指定 `confidence_level` 后，结果还包括累计风险和生存率的标准误，以及双对数变换下的逐点生存区间。计算固定随机效应方差，未传播方差分量的估计误差。

分子和分母共用入组前的基线风险。实现将基线跳跃分成入组前（含入组时刻）和入组后两段，分别计算生存比对两段的导数，再合并固定效应与随机效应的联合估计误差。通过高斯指数倾斜计算存活者的平均风险倍数。入组后增量极小时采用局部积分，避免相减丢失有效数字。R 对照独立扰动两段基线和拟合系数，每次重新计算风险集和正态积分。

积分在对数尺度定位众数，平缓部分使用 Gauss–Hermite 求积，高方差导致生存项陡降时使用分段自适应积分。两组 R 对照同时核对了条件于入组的曲线，以及从簇、显式随机设计和直接方差得到的预测。另有十个独立 R 数值积分，涵盖普通概率、极端风险和很高的随机效应方差。 [对数正态积分的众数变换](https://math.au.dk/en/forskning/publikationer/instituttets-serier/arkiv/thiele/publication/publication/994) · [R 参考脚本](../../validation/coxme_covariance/laplace-refinement.R)

## 独立分组随机效应

SurPyval 0.31 的 `CoxMixedEffects` 可用于普通分组随机截距、相关随机斜率、嵌套随机效应，以及使用 Efron 并列规则的延迟入组。四个本地 R 对照的固定系数最大绝对差为 `2.1e-6`，并核对了固定协方差、随机效应协方差和随机效应众数。SurPyval 的 `log_likelihood_fitted` 对应 R 的 `logLik(type="penalized")`。R 的相关随机斜率摘要在对角线报告方差，在非对角线报告相关系数，比较前先转换成协方差。 [SurPyval 变更记录](https://surpyval.readthedocs.io/en/latest/changelog.html) · [候选对照](../../validation/coxme_covariance/candidate-results.json)

```python
from surpyval import CoxMixedEffects
from surpyval.univariate.regression.frailty.cox_mixed_effects import RandomEffect

fit = CoxMixedEffects.fit(
    stop, design, c=1 - event, tl=entry,
    random_effects=[RandomEffect(site, slopes=[0], name="site")],
    tie_method="efron",
)
```

`interlace-lme` 0.3.2 在相同随机斜率案例中，固定系数最大绝对差为 0.112，该版本的公式入口拒绝三列 `Surv(start, stop, event)`。其结果保存在同一候选对照中。 [interlace 项目文档](https://heliopais.github.io/interlace/index.html) · [候选对照](../../validation/coxme_covariance/candidate-results.json)

较大稀疏核和 `coxme` 的蒙特卡洛拉普拉斯误差修正仍待扩展。高斯结局的 ML 与 REML 另有 `lmekin` 接口。 [本地复验](../../validation/coxme_covariance/README.md) · [高斯协方差核](lmekin.md)

## 直接估计随机截距和斜率的协方差

`coxme_random_slopes` 假定不同簇独立，每个簇内的随机截距和随机斜率共享同一个待估计的非结构化协方差矩阵。若设计中有一个随机斜率，会估计两个方差和一个协方差。两个随机斜率对应六个自由参数。单独传入固定设计和随机斜率列，固定设计不含截距，随机截距由函数添加。

```python
from biomed_parity.coxme_covariance import coxme_random_slopes
from biomed_parity.cox_zph import cox_zph_mixed

fit = coxme_random_slopes(time, event, x, site, x[:, 0], ties="efron")
print(fit.slope_covariance)
check = cox_zph_mixed(fit, time, event, x, ties="efron")
```

`slope_covariance` 的首行和首列代表截距，后续按斜率输入顺序排列。`random_effects` 和 `random_covariance` 先按系数，再按簇排列。默认簇顺序为标签排序，可用 `cluster_order` 指定。以 `0:中心名` 标记各截距，下一段以 `1:中心名` 标记第一个斜率。此入口的 `kernel_scales` 为空，因为整个协方差块都参与估计。预测时显式随机设计应使用原始单位。

在中心化并标准化的斜率坐标中对 Cholesky 因子进行优化，以对角元素的对数保证正定。每次评价先将协方差还原到原单位，再拟合随机效应众数并计算拉普拉斯积分似然。标准化尺度上对数对角元素达到数值搜索边界 −6 或 4 时报告异常。当前要求簇数大于每簇随机系数数目，使用稠密矩阵，未提供零方差边界估计和协方差参数区间。单个样本的收敛不保证全局最优。

[三组 R 对照](../../validation/coxme_covariance/slopes.R)各有 320 条随访和 16 个簇。单斜率使用 coxme 2.2-22 默认协方差结构，分别核对 Breslow、Efron。R 的 VarCorr 非对角元素表示相关系数，比较前转换为协方差。双斜率算例中默认优化过程遇到无效协方差，改用 R 的 optim 驱动固定矩阵 coxmeMlist 拟合，通过正定参数化独立估计六个参数。三组均核对协方差、固定系数、随机效应、积分似然、比例风险检验表和缩放残差。另检验将输入单位放大或缩小 1,000 倍后协方差换算及预测的一致性。
