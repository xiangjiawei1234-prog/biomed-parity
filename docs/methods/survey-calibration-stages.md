# 整群与分阶段调查校准

`survey_calibration_stages` 支持两类设计。一类是让同一抽样单元内的记录共用权重乘数，对应 `survey::calibrate` 的 `aggregate.stage` 和 `aggregate.index`。另一类是在各已抽中单元内使用已知控制总量，对应 `survey::calibrate(stage=...)`。 [survey 校准说明](https://r-survey.r-forge.r-project.org/survey/html/calibrate.html) · [普通调查校准](survey-calibration.md)

```python
import numpy as np

from biomed_parity.survey_calibration_stages import (
    calibrate_cluster_constant, calibrated_stage_total,
)

weights = [4., 4., 4., 6., 6., 6.]
x = np.array([0., 1., 2., 0.5, 1.5, 2.5])
controls = np.column_stack((np.ones(len(x)), x))
psu = ["north"] * 3 + ["south"] * 3
clusters = np.column_stack((psu, np.arange(len(x))))
probability = np.asarray([[0.5, 0.5]] * 3 + [[0.5, 1 / 3]] * 3)

aggregate = calibrate_cluster_constant(weights, controls, [32., 43.], psu)
print(aggregate.weights, aggregate.control_totals)

local = calibrated_stage_total(
    x**2, weights, controls, {"north": [6.4, 6.9], "south": [9.2, 14.1]},
    clusters, probability, stage=1, fpc=probability,
)
print(local.estimate, local.standard_errors)
```

## 同一单元内共享乘数

- `aggregate_index` 指定每行所在的抽样单元。与 R 的 `aggregate.stage` 对接时，传入所选阶段的抽样单位编号，并保证这些编号跨上级单元唯一。输入需要提供校准变量矩阵和对应列的总体总量。列全为 1 时控制总体单位总数。
- 默认 `convention="standard"` 使用单元内原始权重加权的校准变量和校准方差因子。乘数应用回原始行权重。这样在权重随行变化时，原始数据的实际校准总量仍可达到目标。
- `convention="survey"` 使用每个单元的控制值算术均值及单元总权重，复现 survey 4.5 的常用聚合路径。单元内权重与控制变量同时变化时，聚合问题可以收敛而原始行总量仍偏离。此时 `cluster_fit.converged` 与 `matched` 分别报告这两项结果。
- `bounds_const=True` 将上下界解释为最终权重的界。同一单元所有正权重行的允许乘数取交集，零权重保持为零。单元级方差因子和共同乘数体现严格的整群约束。R 迭代路径传入单元内各异的行方差或行乘数界时，可能产生不同乘数。
- `calibrate_cluster_replicates` 对全样本和每列复制的分析权重各自求解，保留零权重单元并返回标准的复制设计。随后用设计的 `total` 或 `mean` 获取复制方差。两种约定的差异同样适用于复制样本。 [复制权重设计](survey-replicates.md)

## 已知抽样单元内总量

- `calibrate_within_stage` 的 `stage` 从 1 起计数。第 1 阶段的目标以单元标签为键，第 2 阶段及以上以从第 1 阶段到所选阶段的嵌套标签元组为键。阶段 0 对应已知全体总体总量的普通校准。提供由各阶段条件入样概率组成的行对齐矩阵；到校准阶段的联合入样概率须在该单元内相同。
- 逐单元对条件权重进行无界线性校准。条件权重等于当前全设计权重乘以从第 1 阶段到所选阶段的联合入样概率。返回原始各行的最终权重，并在 `cluster_fits` 中保留每组条件总量和残差。控制矩阵缺秩的报错包含相应单元标签。
- `calibrated_stage_total` 根据抽样层、嵌套单元和各阶段有限总体抽样分数，计算多阶段 SRS 的递归 Taylor 协方差。校准对指定阶段之后的方差使用 GREG 投影。省略 `fpc` 时只计算第 1 阶段的放回抽样方差。第 1 阶段的编号需跨抽样层唯一。目前阶段内基准使用线性校准；PPS、领域孤立 PSU 调整及连续多次阶段校准仍属于后续范围。

## 本地验证

R 4.5.3、survey 4.5 上核对八个合成设计。包括第一与第二阶段共享乘数、线性与有界 raking 和 logit、两种复制权重存储，以及三阶段抽样中第 1 或第 2 阶段的局部控制总量、完整 Taylor 协方差和仅第 1 阶段方差。常量乘数对照包含过零复制列与等权特例。最大绝对差低于 `2e-12`（权重）和 `7e-11`（局部校准的协方差元素）。在一例异质权重中，R 算术聚合重现了权重乘数，但控制总量比目标高约 20.696；默认的加权聚合达到原始行的目标。 [R 对照脚本](../../validation/survey_calibration_stages/oracle.R) · [参考输出](../../validation/survey_calibration_stages/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_survey_calibration_stages.py
```
