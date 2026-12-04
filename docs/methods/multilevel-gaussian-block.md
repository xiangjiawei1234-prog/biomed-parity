# 两层多响应高斯联合插补

`impute_two_level_gaussian_block` 以一个模型联合插补同一层的多个连续响应。响应共享固定效应和随机效应的设计矩阵，每个响应各有一组系数。行内残差协方差和跨响应随机效应协方差均可自由估计。共享簇效应保留同簇预测的关联，部分观测的响应行还会用同一行的已观测响应约束缺失值。 [pan 手册](https://cran.rstudio.org/web/packages/pan/refman/pan.html#pan)

```python
import numpy as np

from biomed_parity.multilevel_gaussian_block import impute_two_level_gaussian_block

predictors = np.column_stack([cluster, age, visit_time])
y = np.column_stack([systolic, diastolic])
completed = impute_two_level_gaussian_block(y, predictors, [-2, 1, 2], m=20, seed=31)
```

`-2` 为唯一完整的簇 ID，`1` 为固定项，`2` 为同时进入两套设计的协变量，`-1` 为只进入随机效应设计的协变量，`0` 为忽略项。默认向两套设计各添加截距，可用 `intercept=False` 配合显式列构建不同的设计。每个响应的观测数据需要能够识别其固定系数。合格预测行的选定协变量需完整，未指定插补的值保持原样。

函数返回 `m × 行 × 响应` 数组。`observed` 指定可用于拟合的有限响应，默认采用全部有限响应。`where` 指定需要补插的单元，默认采用观察掩码的补集。设置 `where=True` 可对已有值作预测检查。预测该单元时会用同一行其他未要求补插的观测响应作为条件。整个簇都缺失时，每次插补从群体分布为该簇抽取一组共享随机系数。

固定系数使用平坦先验。`TwoLevelGaussianBlockOptions` 的 `residual_prior_df`、`residual_prior_scale` 对应 R 的 `a`、`Binv`，`random_prior_df`、`random_prior_scale` 对应 `c`、`Dinv`。默认自由度为各自协方差的维度，尺度为单位矩阵，和 `mitml::panImpute` 一致。随机系数按响应依次堆叠，每个响应内先排自动截距，再按输入列顺序排随机项。`burn_in` 和 `thin` 分别控制预热迭代和保留抽样间隔。 [mitml 手册](https://cran.r-project.org/web/packages/mitml/refman/mitml.html#panImpute)

设置 `random_covariance="block-diagonal"` 可用 `pan.bd` 的模型。每个响应拥有独立的随机效应协方差块，行内残差仍可跨响应相关。若有 `r` 个响应、每个响应有 `q` 个随机系数，`random_prior_scale` 采用 `r × q × q` 的数组，`random_prior_df` 可以为统一值或每个响应一个值。默认各块以 `q` 为自由度，以单位矩阵为尺度。 [pan.bd 手册](https://cran.rstudio.org/web/packages/pan/refman/pan.html#pan.bd)

设置 `return_parameters=True` 会返回 `GaussianBlockDraws`，含 `completed`、`beta`、`sigma` 和 `psi`。第一轴均为保留的抽样序号，`beta` 的后两轴是固定项和响应。`sigma` 和 `psi` 都以完整方阵返回，分块模型的 `psi` 保留跨块零元素。即使数据完整，也可以请求参数抽样。用 `thin=1` 可保留预热后的每轮参数，供轨迹和收敛检查使用。

## 链式访视

为同一数据表中的连续响应定义命名块，块可与单列方法交替访视。各块可共享响应，一次访视会在后续方法读取预测变量前更新该块的所有目标单元。块所用的协变量来自该链当前数据。以下例子中 `data` 列顺序为簇 ID、年龄、访视时间、两项响应和使用前两项响应构造的派生列。

```python
from biomed_parity.chained_imputation import GaussianImputationBlock, mice_impute

pressure = GaussianImputationBlock([3, 4], [-2, 1, 2, 0, 0, 0])
result = mice_impute(
    data,
    methods=[None] * 5 + [lambda table: table[:, 3] - table[:, 4]],
    gaussian_blocks={"pressure": pressure},
    visit_sequence=["pressure", 5],
    m=5,
    seed=31,
)
```

Python 的块使用上述直接设计编码。R `mice::mice.impute.panImpute` 使用 `mitml` 的类型编码或公式。无显式访视顺序时，单列按索引升序访问，命名块按声明顺序随后访问。省略 `methods` 时，块成员仅接受块更新。块使用 `ignore` 剔除拟合行，并在 `where` 指定的单元生成预测。 [R 块编码](https://amices.org/mice/articles/predictor-codes.html#multivariate-methods-for-blocks)

## R 对照

R 4.5.3 和 `pan` 2.0 对一个三响应数据集分别以 `pan` 和 `pan.bd` 生成 720 份插补。数据包含随机截距、随机斜率、独立的固定与随机设计、自定义协方差先验、散发缺失和整簇缺失。Python 各生成 480 份插补。每种结构核对 15 项预测矩，以及所有固定系数、残差协方差和随机效应协方差中的参数均值，差异均在两端合并蒙特卡洛标准误的四倍内。单独核对了掩码条件分布、固定设计秩亏和链式块与被动列交替访视。连续及分类混合响应、簇特异的协方差和可恢复的 MCMC 状态仍待迁移。 [R 脚本](../../validation/multilevel_gaussian_block/oracle.R) · [参考结果](../../validation/multilevel_gaussian_block/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_multilevel_gaussian_block.py
```
