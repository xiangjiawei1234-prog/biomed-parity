# 两层连续与名义响应联合插补

`impute_two_level_mixed_jomo` 联合插补聚类数据中的连续、二分类和多分类响应。连续响应与各分类的潜变量共享一套两层模型。响应之间的关联可以来自行内残差，也可以来自同簇随机效应。R 对照入口为 `jomo::jomo` 中的 `jomo1ranmix`。 [jomo 模型论文](https://journal.r-project.org/articles/RJ-2019-028/index.html) · [jomo 软件包](https://cran.r-project.org/web/packages/jomo/index.html)

```python
from biomed_parity.multilevel_mixed_jomo import impute_two_level_mixed_jomo
from biomed_parity.multilevel_nominal import TwoLevelNominalOptions

completed = impute_two_level_mixed_jomo(
    y, predictors, types=[-2, 1, 2],
    category_levels={2: [0, 1], 3: [1, 2, 3]},
    options=TwoLevelNominalOptions(burn_in=2000, thin=200),
    m=20,
    seed=46,
)
```

例中 `y` 的前两列为连续响应，后两列为二分类和三分类响应。分类变量以数值标签传入，每个响应最后声明的类别为基准。输出维度是插补次序、原始行、原始响应，观测单元保持原值。`types` 的 `-2` 为完整簇 ID，`1` 为固定项，`-1` 为仅随机项，`2` 为固定及随机项，`0` 为忽略。默认在固定和随机设计中各添加截距。

每个分类响应的潜变量残差协方差块固定为对角 1、非对角 0.5。两层混合分支通过正定性约束下的逐元素 Metropolis 更新估计其他残差项，接受率使用残差似然。固定系数使用平坦先验，随机效应协方差使用逆 Wishart 先验。`random_prior_scale` 可指定其尺度，按原始响应顺序展开分类潜变量，每个潜变量再依次排列随机系数。默认为单位尺度，自由度为展开后的随机系数总维度。`latent_bounds` 默认为 R 2.7-6 在观测分类抽样时采用的 `(-3, 4)`。使用 `None` 可采用无界潜在高斯分布。 [CRAN 源包](https://cran.r-project.org/src/contrib/jomo_2.7-6.tar.gz)

`observed` 指定参与拟合的有限单元。`where` 可选择部分待补插单元。若要对已知值做留出验证，先在 `observed` 中排除该单元，再用 `where` 将其指定为目标。预测同时用到同一行仍参与拟合的响应。

## 链式访视与字符标签

`mice_impute` 的 `mixed_blocks` 可在同一轮中与单列方法和高斯块交替访问。一个混合块可包含字符标签，分类顺序由 `category_levels` 指定，输出保留原始标签。以下示例列顺序为簇、年龄、访视时间、连续结果与分类结果。

```python
from biomed_parity.chained_imputation import MixedImputationBlock, mice_impute

block = MixedImputationBlock([3, 4], [-2, 1, 2, 0, 0])
result = mice_impute(
    data,
    category_levels={4: ["改善", "无变化", "恶化"]},
    mixed_blocks={"outcomes": block},
    visit_sequence=["outcomes"],
    seed=46,
)
```

## 对照结果

插补使用同一行的已知响应、同簇其他行和群体分布。R 4.5.3 与 `jomo` 2.7-6 对两个连续响应、一个二分类和一个三分类响应生成 480 份插补。Python 生成 360 份插补。包含散发缺失和三个整簇缺失，16 项预测矩的差异均在合并蒙特卡洛标准误的四倍内，其中包含行内和同簇跨访视关联。另单独检查非连续数值标签、显式截距、随机斜率、留出掩码以及链式访视中的字符标签。簇级变量可用单独的行级与簇级联合入口。 [行级与簇级联合插补](jomo-cluster-responses.md) [基准目录](../../validation/multilevel_mixed_jomo_reference/README.md)

R `mice` 3.19.0 的 `jomoImpute` 以两轮访视生成两份完整数据。Python 和 R 各自验证了原始观测值与分类等级的保留。 [R 链式脚本](../../validation/multilevel_mixed_jomo_reference/chain.R)

## 簇特异残差协方差

使用 `TwoLevelMixedJomoOptions` 选择一级残差结构。同一个选项也可传给 `MixedImputationBlock` 用于链式访视。`category_levels={}` 选择连续联合模型，链式入口接受全部连续响应的块。

```python
from biomed_parity.multilevel_mixed_jomo import TwoLevelMixedJomoOptions, impute_two_level_mixed_jomo

result = impute_two_level_mixed_jomo(
    y, predictors, [-2, 1, 2], category_levels={2: [0, 1]},
    options=TwoLevelMixedJomoOptions(residual_covariance="random", burn_in=2500, thin=100),
    m=20,
    seed=46,
)
```

| `residual_covariance` | 估计结构 |
| --- | --- |
| `common` | 所有簇共用一套残差协方差，默认选项。 |
| `fixed` | 每簇分别估计残差协方差。存在自由协方差项时，待预测的簇需有可用于估计的观测。 |
| `random` | 簇残差协方差共享逆 Wishart 层级先验，允许有目标簇的结果全部缺失。 |

簇特异结构对固定效应、随机效应、分类潜变量与缺失单元都使用其所属簇的残差协方差。随机结构的 `residual_prior_scale` 对应 R 的 `l1cov.prior`，`residual_df_start` 与 `residual_df_prior` 对应 `a` 和 `a.prior`，默认分别为潜在响应维度加 50、潜在响应维度。Python 对边缘自由度使用切片抽样，随后在更新后的自由度下抽取共同尺度。连续模型对每个无约束协方差执行逆 Wishart 更新。混合模型逐项更新自由协方差，保留每个分类响应的潜变量约束。 [jomo 模型论文](https://journal.r-project.org/articles/RJ-2019-028/index.html)

原版 `jomo` 2.7-6 从全表第一个匹配行取缺失模式的协方差。这会影响不同簇共享同一缺失模式时的预测分布。Python 默认按簇计算，使用 `residual_missing_pattern="jomo-2.7-6"` 可回放原版规则。固定及随机混合模型各对照 14 项预测矩，分别检查原版与只修正缓存的 R 构建。连续模型另对照三种残差结构，各核对 10 项预测矩。 [基准、修正补丁与复验命令](../../validation/multilevel_jomo_heterogeneous/README.md)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_multilevel_mixed_jomo.py
```
