# 高斯纵向–生存联合模型的边际最大似然

`fit_gaussian_joint` 同时拟合一个连续纵向标志物与一个右删失事件过程。纵向均值采用时间的仿射函数，随机效应可选随机截距或相关随机截距与斜率。事件模型使用分段常数基线风险与标志物当前均值的关联效应。入口与 R `JM::jointModel(..., method="piecewise-PH-GH", parameterization="value")` 的相交范围进行了对照。 [JM 手册](https://cran.r-project.org/web/packages/JM/refman/JM.html)

```python
import json
from pathlib import Path

from biomed_parity.joint_gaussian import fit_gaussian_joint, gaussian_joint_log_likelihood

reference = json.loads(Path("validation/joint_gaussian/expected.json").read_text())
data = reference["fit"]["jm_random_intercept"]
observed = (data["times"], data["measurements"], data["exit_time"], data["event"])
design = dict(
    baseline_breakpoints=[1.3],
    longitudinal_design=data["longitudinal_design"],
    survival_design=data["survival_design"],
)
fit = fit_gaussian_joint(*observed, **design)
assert fit.converged
components = gaussian_joint_log_likelihood(*observed, fit.parameters, **design)
print(fit.parameters.association, fit.parameters.baseline_rates)
print(dict(zip(fit.parameter_names, fit.covariance.diagonal() ** 0.5)))
print(components.individual[:3])

prediction = fit.predict_survival(
    [0.1, 0.7], [1.4, 1.7], landmark=1.0, horizons=[1.0, 1.3, 4.2],
    longitudinal_covariates=[1.0], survival_covariates=[-0.7],
)
print(prediction.risk)
```

## 模型与数据

- 每位受试者输入一个测量时间向量和一个等长标志物值向量。无纵向观测时传入空向量，仍可使用该受试者的生存记录。两套设计矩阵各传入每人一行，固定纵向协变量加到截距，生存协变量加到对数风险。截距由模型和基线风险提供。
- 时间原点为零。记录事件的 `event` 为 1，右删失为 0。`entry` 表示观测事件过程的左截断时点；传入入组前已知的标志物历史时，仍要求各测量时点小于或等于该受试者的退出时点。
- 事件处于断点时归入新时段。给定参数时可传入零基线率与半正定潜在协方差。一个无事件、无入组前暴露的时段，其基线率估计为零。有入组前暴露时，无事件时段的风险仍可能由入组选择与纵向分布联合估得。
- 条件事件风险为基线风险乘以 `exp(固定生存偏移 + association × 当前纵向均值)`。解析累计风险按各时段积分。`individual` 包含纵向密度、给定纵向史的边际生存贡献和延迟进入条件化项，`longitudinal` 为未按入组选择条件化的边际纵向密度。延迟进入项使用进入时点对群体随机效应分布积分的生存概率。
- `GaussianJointFit` 返回估计、总对数似然、收敛标志和优化信息。协方差来自边际似然的观测信息矩阵，按 `parameter_names` 排列于原尺度，随机效应协方差矩阵使用下三角元素。对结构性零率保留零行列。在求解未收敛、可估风险落在边界附近或信息矩阵非正定时，返回 `None`。可通过 `compute_covariance=False` 跳过计算。
- `fit.predict_survival` 将新受试者的两组协变量代入相应固定效应，再按给定测量与地标生存史计算远期风险。该接口给出拟合参数下的点估计。 [给定多组参数的预测与区间](joint-prediction.md)
- 使用高斯–Hermite 求积对共享随机效应积分。关联效应、时间尺度或随机斜率较大时，可以提高 `quadrature_order`，比较积分和拟合结果的稳定性。当前路径覆盖单高斯标志物、当前值关联与单事件右删失。多标志物、非高斯观测、斜率关联、复发和竞争事件、贝叶斯拟合属于后续范围。

## 本地验证

R 4.5.3 独立自适应积分核对了三组固定参数场景的逐人对数似然，涵盖相关随机斜率、延迟进入、空纵向史、零风险时段与精确断点事件。JM 1.5-2 的两组公开拟合含 100 和 145 位人工受试者，另用独立 R 最大似然核对 73 位延迟进入受试者的条件似然、参数及协方差。拟合参考使用公开 `nlminb` 路径，并在 R 调用中抵消 JM 对自定义断点加的 `1e-6`，使基线分段与 Python 使用的精确断点一致。 [R 参考脚本](../../validation/joint_gaussian/oracle.R) · [人工案例](../../validation/joint_gaussian/cases.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_joint_gaussian.py
```
