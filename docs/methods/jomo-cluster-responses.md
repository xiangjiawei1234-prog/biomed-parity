# 行级与簇级响应的联合插补

`impute_jomo_cluster_responses` 以 `jomo2com` 的模型联合插补两个层级的连续与名义响应。例如，患者的随访指标是行级响应，中心的质量指标是簇级响应。簇级响应与行级模型的随机系数共享一个协方差矩阵，因此可利用中心现有指标插补该中心的患者结果，也可根据患者结果插补缺失的中心指标。 [jomo 二级插补](https://journal.r-project.org/articles/RJ-2019-028/index.html#imputing-level-2-variables)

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

每簇的行级随机系数与簇级响应残差联合抽样。一级误差使用共用协方差。两个层级都支持连续响应和名义响应的组合，分类潜变量块内采用 `jomo` 的识别约束。某簇两个层级都缺失时，从同一组联合抽样生成簇级响应和该簇各行的预测。

## 本地对照

用 R 4.5.3 和 `jomo` 2.7-6 比较 58 个簇，一级含连续和二分类响应，二级含连续和三分类响应。R 和 Python 各生成 360 份插补。11 项预测矩均在合并蒙特卡洛标准误的四倍内。对照覆盖簇内散发缺失、一级全部缺失但二级有观测，以及两个层级同时缺失。另检查非排序的字符簇 ID 与显式随机斜率。该入口当前覆盖 `jomo2com` 的共用残差结构，`jomo2hr` 的簇特异结构和二级响应的链式块仍待迁移。 [R 基准脚本](../../validation/multilevel_jomo_cluster_response/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_jomo_cluster_responses.py
```
