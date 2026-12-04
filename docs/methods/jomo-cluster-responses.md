# 行级与簇级响应的联合插补

`impute_jomo_cluster_responses` 按 `jomo2com` 和 `jomo2hr` 的模型联合插补两个层级的连续与名义响应。例如，患者的随访指标是行级响应，中心的质量指标是簇级响应。簇级响应与行级模型的随机系数共享一个协方差矩阵，因此可利用中心现有指标插补该中心的患者结果，也可根据患者结果插补缺失的中心指标。 [jomo 二级插补](https://journal.r-project.org/articles/RJ-2019-028/index.html#imputing-level-2-variables)

```python
import numpy as np

from biomed_parity.jomo_cluster_responses import impute_jomo_cluster_responses
from biomed_parity.multilevel_mixed_jomo import TwoLevelMixedJomoOptions

x1 = np.column_stack([np.ones(len(age)), age])
x2 = np.column_stack([np.ones(len(size)), size])
result = impute_jomo_cluster_responses(
    patient_responses, center_responses, center_for_each_patient,
    cluster_ids=center_ids,
    fixed=x1,
    cluster_fixed=x2,
    category_levels={1: [0, 1]},
    cluster_category_levels={1: [1, 2, 3]},
    options=TwoLevelMixedJomoOptions(burn_in=3000, thin=150),
    m=20,
    seed=46,
)
```

`level1` 每行对应一个患者或访视，`level2` 每行对应一个唯一簇。默认按簇 ID 升序解释二级数据。传入 `cluster_ids` 可使用任意明确顺序，结果在 `cluster_ids` 字段返回该顺序。R 入口 `jomo(Y=…, Y2=…, X2=…)` 按一级数据行重复二级响应和协变量。Python 的 `level2` 和 `cluster_fixed` 每个簇提供一行。

`fixed`、`random` 和 `cluster_fixed` 分别对应 (X_1)、(Z) 和 (X_2)。提供设计矩阵时截距列由调用方添加。省略矩阵时按 `options.intercept` 生成默认设计。分类顺序由各层的数值标签表指定，最后一类为基准。`result.level1` 和 `result.level2` 的第一轴是插补序号，后两轴分别是各层输入的行与响应。

每簇的行级随机系数与簇级响应残差联合抽样。两个层级都支持连续响应和名义响应的组合，分类潜变量块内采用 `jomo` 的识别约束。某簇两个层级都缺失时，共用与随机残差结构用同一组联合抽样生成簇级响应和该簇各行的预测。

`where` 和 `cluster_where` 可为各层选择一部分缺失单元。两个掩码分别与 `level1`、`level2` 同形。其余缺失单元可参与联合模型的内部抽样，返回时保留原值。

## 一级残差协方差

`TwoLevelMixedJomoOptions(residual_covariance=...)` 可选择 `common`、`fixed` 或 `random`。后两项对应 `jomo2hr` 的各簇单独估计和共享逆 Wishart 层级先验。使用固定结构时，有自由残差协方差项的待预测簇需具备一级响应观测。随机结构可以插补两个层级同时缺失的簇。先验和缓存选项与单层响应块共享。 [簇特异结构的选项](multilevel-mixed-jomo.md#簇特异残差协方差)

对于异质结构，二级观测非基准类别的潜变量允许无界取值，基准类别仍用 `latent_bounds`。二级固定效应默认使用 `jomo2hr` 的边缘协方差更新 `cluster_coefficient_update="marginal"`。共用残差结构默认使用 `"conditional"`，条件于一级随机系数更新二级固定效应。两种更新均可显式选择。

Python 默认用当前簇的残差协方差来抽样缺失响应。设置 `residual_missing_pattern="jomo-2.7-6"` 回放原版 R 的缺失模式缓存。 [缓存修正与复验步骤](../../validation/multilevel_jomo_cluster_response/README.md)

## 链式插补

在 `mice_impute` 中使用 `ClusterResponseImputationBlock` 处理将簇级响应按行重复的表。输入中一个簇内同一变量的已观测副本应一致。每次初始化和访视对每个簇级目标使用一个值，其插补结果可供同一轮的后续单列方法或被动变量读取。带标签的分类响应可出现在两个层级。

```python
from biomed_parity.chained_imputation import ClusterResponseImputationBlock, mice_impute

# 列顺序为簇 ID、行级预测变量、簇级预测变量，以及各两项行级和簇级响应。
block = ClusterResponseImputationBlock(
    columns=[3, 4, 5, 6],
    predictor_types=[-2, 1, 0, 0, 0, 0, 0],
    cluster_responses=[5, 6],
    cluster_predictors=[2],
)
result = mice_impute(
    data,
    category_levels={4: ["事件", "无事件"], 6: ["A", "B", "基准"]},
    cluster_response_blocks={"sites": block},
    visit_sequence=["sites"],
    seed=46,
)
```

链式块保留原表的行顺序。簇级目标已有合格观测副本时，直接用该簇的观测值填充需要插补的行。对行级观测单元作留出验证时，用 `ignore` 排除所在行，再用 `where` 指定目标。簇级响应的各次更新使用同一簇标识及相同层级。

## 本地对照

用 R 4.5.3 和 `jomo` 2.7-6 比较 58 个簇，一级含连续和二分类响应，二级含连续和三分类响应。R 和 Python 各生成 360 份插补。共用结构核对 11 项预测矩，固定与随机结构在原版和缓存修正版下分别核对 13 项。对照覆盖簇内散发缺失、一级全部缺失但二级有观测，以及两个层级同时缺失。另检查非排序的字符簇 ID、显式随机斜率和掩码。链式测试核对簇级共享值、原观测和字符标签，包含 R `mice::mice.impute.jomoImpute` 的两次块调用。 [R 基准脚本](../../validation/multilevel_jomo_cluster_response/oracle.R) · [R 链式对照](../../validation/multilevel_jomo_cluster_response/chain.R) · [mitml 二级插补](https://cran.r-project.org/web/packages/mitml/vignettes/Level2.html)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_jomo_cluster_responses.py
```
