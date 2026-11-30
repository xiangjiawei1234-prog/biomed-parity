# 调查 Cox 的时变协变量生存预测

通过 `keep_model=True` 保留模型后，可用 `predict_survival_path` 对新对象沿多个协变量区间作预测。支持 [多阶段 Taylor](survey-cox.md)、[两相抽样](survey-cox-twophase.md) 和 [复制权重](survey-cox-replicates.md) 三种拟合入口。 [R survfit 的时变协变量轨迹](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/survfit.coxph.html)

```python
# model 是已保留训练数据的一协变量 Cox 模型。
curves = model.predict_survival_path(
    start=[0, 4, 0],
    stop=[4, 8, 8],
    covariates=[0, 1, 0],
    path_ids=["changed", "changed", "constant"],
    times=[2, 4, 6, 8],
)
print(curves.path_ids, curves.survival, curves.standard_errors)
```

每条轨迹的区间可乱序提供，也可有空档。区间采用左开右闭的 `start < t <= stop`，同一轨迹的区间可相接。模型有独立基线风险层时，每条区间都应给出拟合已有的 `model_strata`，同一轨迹可在区间边界切换层。省略 `path_ids` 时，每行视为一条轨迹。输出按 ID 排序，`times` 保留调用顺序和重复值。

累计风险将各区间中被覆盖的 Breslow 基线风险增量，按该段的协变量相对风险加权后求和。轨迹进入前生存概率为 1，区间空档及最终停止后曲线保持平坦。Taylor 与两相设计同时计算基线风险和回归系数的影响量，将各段贡献加总后按原设计估计方差。复制权重设计在每次复制上计算完整轨迹，`full_covariance=True` 可取得按轨迹和时点展开的联合协方差。`return_replicates=True` 可检查每次复制的累计风险。

本地 R 4.5.3、survival 3.8-6 与 survey 4.5 核对四组口径，涵盖协变量和风险层切换、起止时间域、轨迹空档、同一对象多条训练记录及 Efron 两种复制口径。公开 `survfit(..., id=..., stype=2, ctype=1)` 的连续分层轨迹与 Python 生存概率最大差为 `1.98e-11`。Taylor 和两相结果另与 R 逐行权重扰动重拟合对照，生存标准误最大差为 `2.08e-11`。两种复制口径的逐次轨迹累计风险及联合协方差最大差为 `6.63e-9` 和 `3.95e-9`。 [R 对照脚本](../../validation/survey_cox_path/oracle.R) · [参考输出](../../validation/survey_cox_path/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_survey_cox_path.py
```
