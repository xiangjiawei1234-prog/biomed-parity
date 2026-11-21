# BRR 和 Fay 复制权重构造

`brr_replicate_design` 从一阶段分层调查的抽样权重和初级抽样单元（PSU）构造平衡重复抽样（BRR）及 Fay 复制权重。返回标准的 `SurveyReplicateDesign`，可用于调查均值、总量、域估计和支持复制权重的回归。 [R 设计转换](https://search.r-project.org/CRAN/refmans/survey/html/as.svrepdesign.html) · [复制权重设计](survey-replicates.md) · [重复权重 GLM](survey-glm.md)

```python
from biomed_parity.survey_brr import brr_replicate_design

design = brr_replicate_design(
    [2.1, 1.8, 2.2, 1.9, 1.5, 2.5],
    strata=["urban", "urban", "urban", "rural", "rural", "rural"],
    psu=[11, 12, 12, 11, 13, 13],
    rho=0.3,
    mse=True,
)
print(design.mean([126, 147, 133, 142, 120, 138]).standard_errors)
```

## 构造与缩放

每列 Hadamard 模式在各有效分层中选取一个半样本。被选中的半样本使用乘数 `2 - rho`，另一半使用 `rho`。`rho=0` 得到 BRR，`0 < rho < 1` 得到 Fay。设复制数为 `R`，方差乘数为 `1 / (R * (1 - rho)**2)`，各次复制的相对倍数均为 1。默认以复制估计的均值作方差中心。`mse=True` 使用全样本估计。BRR 和 Fay 的构造采用有放回方差近似，显式给出 `fpc` 会报错。 [R 的 BRR 和 Fay 定义](https://search.r-project.org/CRAN/refmans/survey/html/brrweights.html)

PSU 标签在各层内独立识别。省略 `psu` 时每行视为一个 PSU。抽样层默认按字符标签排序，对应 R 在 C 排序区域设置下的次序。对于其他排序约定，可用 `strata_order` 指定完整的抽样层顺序。层内默认按 PSU 首次出现排序。`match` 可以给出逐行的排序变量，或按首次出现顺序给出每个 PSU 的排序值。逐行提供时使用各 PSU 首行的值。

| 层内 PSU 数 | 处理规则 |
| --- | --- |
| 两个 | 分配到两个半样本 |
| 一个 | `small="fail"` 默认报错。 `"split"` 在所有复制中保留原权重。 `"merge"` 依 survey 4.5 的次序合并单 PSU 层 |
| 多于两个 | `large="split"` 默认按排序每两个 PSU 建立一层，要求 PSU 数为偶数。 `"merge"` 按排序分成两个半样本，前半包含向下取整的一半。 `"fail"` 拒绝该层 |

Hadamard 矩阵先为单 PSU 层分配行，再为多 PSU 层和双 PSU 层分配行。survey 4.5 的 `small="merge"` 对四个单 PSU 层会将排序后第 1、3 个和第 2、4 个分组，同组的两个 PSU 落在同一半样本。有确切配对信息时，可先把配对的 PSU 编码在同一抽样层。

`brr_hadamard(n_strata)` 根据有效分层数生成 0/1 矩阵，使用 Sylvester、Paley 及公开的 28 阶和 36 阶基矩阵。首行保留，复制分别对应各列。`hadamard_matrix` 接收自定义方阵，行数需大于有效分层数。矩阵必须有两个取值，转为正负号后具有正交行。按照 survey 的规则，首个元素的取值编码为 0，另一取值编码为 1。 [R Hadamard 手册](https://search.r-project.org/CRAN/refmans/survey/html/hadamard.html) · [28 阶公开矩阵](https://neilsloane.com/hadamard/had.28.1.txt)

## 本地验证

R 4.5.3 和 survey 4.5 的 17 个用例覆盖分层、PSU 匹配、合并、拆分、给定模式及有限总体修正的处理。10 个有效设计逐格核对复制乘数，并核对分析权重、方差缩放、自由度及均值、总量和域总量的每次复制与协方差。另对 1–180 层和六个较大层数核对 186 个自动矩阵的全部元素。 [用例](../../validation/survey_brr/cases.json) · [R 参考脚本](../../validation/survey_brr/oracle.R) · [参考结果](../../validation/survey_brr/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q tests/test_survey_brr.py
```
