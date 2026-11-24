# 复杂抽样 GLM 的 Taylor 线性化

`svyglm_taylor` 对调查权重拟合 GLM，以各行估计方程的系数影响值计算分层、整群和多阶段 Taylor 协方差。当前入口覆盖 Gaussian 恒等链接、准二项 logit 链接、Poisson 与准 Poisson 对数链接，以及 Gamma 对数链接。 [R survey::svyglm 文档](https://search.r-project.org/CRAN/refmans/survey/html/svyglm.html)

```python
import numpy as np

from biomed_parity.survey_glm_taylor import svyglm_taylor

strata = np.repeat([0, 1], 6)
first_stage = np.tile(np.repeat([1, 2], 3), 2)
second_stage = np.tile([1, 2, 3], 4)
x = np.array([0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0])
count = np.array([1, 4, 3, 5, 2, 5, 4, 3, 0, 4, 6, 1])
exposure = np.array([1., 1., 2., 1., 1., 2., 1., 2., 1., 1., 2., 1.])
sampling_weights = np.array([1.5, 1.6, 1.4, 2.1, 1.9, 2., 1.4, 1.5, 1.7, 2., 2.2, 1.8])

fit = svyglm_taylor(
    count, x, sampling_weights, psu=np.column_stack((first_stage, second_stage)),
    strata=strata, fpc=np.tile([0.3, 0.5], (len(count), 1)),
    family="quasipoisson", offset=np.log(exposure),
)
print(fit.coefficients, fit.standard_errors, fit.residual_df)
print(fit.predict([0, 1], offset=np.log([1., 2.]), type="response").estimate)
```

## 抽样设计和权重

- `weights` 为原始调查权重。可选 `case_weights` 在拟合时与原始调查权重相乘。分组准二项结局传入成功次数和失败次数两列，试验总数也乘入模型权重。Poisson 和准 Poisson 共享估计方程与设计协方差。
- 按阶段传入 `psu`、`strata`、`fpc`，矩阵第一列代表第一阶段。`fpc` 使用各阶段的抽样比例。省略某列分层时采用该父单元内一层，省略某列 FPC 时采用该阶段有放回方差。PSU 标签可在不同抽样层或不同父单元间重用。
- `subset` 为按原始行排列的布尔条件。模型估计可删除指定区域之外和缺失资料的行，计算方差时保留贡献层的原始抽取 PSU 数，并对这些行赋零影响。返回 `influence` 和 `included` 与原始行对应，`fitted_values` 仅包含入模行。
- `ultimate_cluster=True` 仅计算第一阶段方差。原设计中仅有一个非确定性 PSU 的层 默认触发错误，也可按 `remove`、`certainty`、`adjust` 或 `average` 处理。只剩一个有观测值 PSU 的域仍按原始样本数计入其余零贡献 PSU。
- 默认 `rescale=True` 以缺失删除前的域样本平均权重归一化。系数和 Taylor 协方差对权重的全局缩放不变。诊断包括未缩放模型信息逆 `naive_covariance`、加权偏差，以及与 `summary.svyglm` 一致的设计加权 Pearson 残差样本方差。
- 设计自由度为入模正调查权重的第一阶段 PSU 数减层数。默认推断自由度为设计自由度加一再减拟合系数数；`df_resid` 可覆盖或用 `np.inf` 进行正态推断。

## 新资料预测

`fit.predict` 可返回链接或响应尺度上的估计、设计标准误和逐点 Wald 区间。指定 `vcov=True` 可获得各新资料行之间的协方差，响应尺度使用逆链接的导数。若设计列为已知总体总量，`total` 可将截距设计列设为总体大小。在预测时可传入模型已知偏移，偏移按链接尺度加入。所测 R 4.5 的 `predict.svyglm` 省略了新资料的偏移项，带偏移的预测以独立 R 逆链接和 delta 变换核对。

## 本地核对

11 组人工生成的设计通过 `survey::svyglm` 对照，包含三阶段嵌套、分层、分组准二项、域与缺失、权重缩放、偏移、仅截距、不含截距、孤立 PSU 策略和新资料预测。系数最大绝对差低于 `7e-15`，Taylor 协方差低于 `1.4e-10`，逐行影响值低于 `4.4e-10`。R 的非线性 GLM 以末次迭代缓存的工作权重构造影响值，Python 在拟合终点计算估计方程得分。当前设计输入为分层和嵌套 PSU 的数值矩阵接口，涉及抽样概率不等的联合纳入矩阵、已校准设计的投影、小样本 Bell–McCaffrey 调整另有统计路径。 [R 核对代码](../../validation/survey_glm_taylor/oracle.R) · [核对参考值](../../validation/survey_glm_taylor/expected.json)
