# 复杂抽样的 Bootstrap 重复权重

`biomed_parity.survey_bootstrap.as_svrepdesign` 从抽样权重、抽样层和抽样单元生成 Bootstrap 重复权重。返回标准 `SurveyReplicateDesign`，可直接计算加权均值、总量、标准误、协方差和调查域推断。这三种方法适用于初级抽样单元采用简单或分层随机抽样的设计。单阶段 PPS 不放回抽样可使用 Rao–Wu–Yue–Beaumont 重复权重。 [survey 重复权重构造说明](https://r-survey.r-forge.r-project.org/pkgdown/docs/reference/bootweights.html) · [已有重复权重的分析接口](survey-replicates.md) · [单阶段 PPS Bootstrap](survey-pps-bootstrap.md)

```python
from biomed_parity.survey_bootstrap import as_svrepdesign

design = as_svrepdesign(
    [1.8, 2.1, 1.5, 1.7, 2.2, 1.4, 1.6, 2.0],
    psu=["A", "A", "B", "C", "A", "B", "C", "C"],
    strata=["urban"] * 4 + ["rural"] * 4,
    type="subbootstrap",
    replicates=500,
    seed=417,
)
result = design.mean([122, 131, 119, 146, 128, 142, 117, 125])
print(result.estimate, result.standard_errors, result.design_df)
```

| 方法 | 复制方式 | 方差缩放 |
| --- | --- | --- |
| `bootstrap`，Canty–Davison | 每个抽样层从该层的 \(n_h\) 个 PSU 中有放回抽取 \(n_h\) 次。给定有限总体时，随机排列 PSU 并循环填充伪总体，然后无放回抽取。 | \(1/[(B-1)(1-\operatorname{mean}_h(1/n_h))]\) |
| `subbootstrap`，Rao–Wu | 每层有放回抽取 \(n_h-1\) 次，计数乘以 \(n_h/(n_h-1)\)。各层至少有两个 PSU，使用放回抽样口径。 | \(1/(B-1)\) |
| `mrbbootstrap`，Preston | 每个保留的抽样层取 \(\lfloor n_h/2\rfloor\) 个单元。后续阶段从上一级保留单元中抽取，增量由抽样比例和前序子样本比例缩放。 | 总体系数为 1，每列系数为 \(1/(B-1)\) |

`psu` 和 `strata` 按原始数据行排列。省略 `psu` 时每行代表独立 PSU。多阶段设计的 `psu` 传入每阶段一列，后续抽样单元和分层按上级抽样路径嵌套。Canty–Davison 与 Rao–Wu 生成第一阶段复制。Preston 可使用逐阶段的有限总体修正；整个设计未给 `fpc` 时仅用第一阶段。某一阶段只有一个单元时，Preston 将该组的阶段增量设为零。

`fpc` 可为应用于第一阶段的标量或逐行向量，也可为每行每阶段一个值的矩阵。默认传抽样比例，`fpctype="population"` 传总体抽样单元数。数值必须在阶段内的抽样层中一致，未提供的阶段使用零抽样比例。Canty–Davison 的伪总体长度使用样本数除以抽样比例后的整数部分，零比例使用放回抽样。

传入 `seed` 或 NumPy 随机数生成器可复现 Python 抽样。与 R 对照时传入 `draws`，每次复制包含该次按阶段和抽样层首次出现顺序抽取的索引向量。索引是被抽单元最早出现的输入行，以零起算。Preston 省略未进入该次抽样的组和可抽单元少于两个的组。有限总体 Canty–Davison 回放另传 `population_order`，给出每个第一阶段层用于生成伪总体的固定 PSU 排列。

## 本地验证

R 4.5.3 与 survey 4.5 公共转换校验了 10 组人工设计、176 组实际抽样、1,470 个逐行复制因子，以及全样本和调查域的均值、总量、协方差、自由度与两种方差中心。案例覆盖嵌套 PSU、孤立层、完全调查层、有放回与有限总体方案，以及 Preston 的两、三阶段设计。在相同抽样下，逐行因子的最大绝对差低于 `5e-15`。各方法还用 5,000 次带种子抽样核对简单随机抽样下均值的解析方差。 [R 对照脚本](../../validation/survey_bootstrap/oracle.R) · [固定案例](../../validation/survey_bootstrap/cases.json) · [验证结果](../../validation/survey_bootstrap/expected.json)

Python 的复制总量保留所有样本行。R 对照设 `survey.drop.replicates=FALSE`，并单独记录 survey 4.5 默认删除首阶段确定性单元的输出。默认 R 路径在 `mse=TRUE` 时会以完整总量为中心对比已删减的复制总量，首阶段普查的 Canty–Davison 案例中首结局的方差由约 6,224 变成约 5,808,228。首阶段普查仅意味着该阶段方差为零，Preston 中的后续抽样仍能产生方差。所测两阶段案例中删除确定性行使同一方差从约 2,219,393 降至约 981,707。

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_survey_bootstrap.py
```
