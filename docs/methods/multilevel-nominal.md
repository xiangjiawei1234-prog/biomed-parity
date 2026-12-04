# 两层名义分类插补

`impute_two_level_nominal` 以潜在高斯随机效应模型插补一个名义结局。`mice_impute` 的 `2l.nominal` 方法可在每轮读取同一条链的最新协变量。R 参考是 `jomo` 2.7-6 处理单个分类结局时调用的 `jomo1rancat`。 [jomo 手册](https://cran.unimelb.edu.au/web/packages/jomo/refman/jomo.html#jomo1rancat) · [模型论文](https://journal.r-project.org/archive/2019/RJ-2019-028/index.html)

```python
from biomed_parity.multilevel_nominal import TwoLevelNominalOptions, impute_two_level_nominal

draws = impute_two_level_nominal(
    y, predictors, [-2, 2], levels=[0, 1, 2], m=30, seed=451,
    options=TwoLevelNominalOptions(burn_in=2000, thin=60),
)
```

`predictors` 的两列分别是簇 ID 和同时具有固定效应与随机斜率的协变量。代码 `1` 指定固定效应，`0` 忽略该列。默认在固定和随机设计中加入截距。`observed` 和 `where` 分别控制参与拟合的行和需要抽取结果的行。结果按「插补 × 目标行」排列。直接入口使用数值标签，链式入口也可以保留字符串标签。

对于 (K) 个类别，模型以 `levels` 中的末项为基准，设置 (K-1) 个潜变量。残差方差为 1，残差间协方差为 0.5。若所有潜变量都不大于零，则归入基准类。其余情况归入潜变量最大值对应的类别。拟合数据必须包含每个声明类别。

固定效应使用平坦先验。随机系数的协方差使用逆 Wishart 先验，自由度为随机系数向量长度，尺度默认为单位矩阵。`random_prior_scale` 可给出自定义尺度，依次排列各潜变量的随机截距和斜率。`latent_bounds` 默认沿用 R 2.7-6 对观测类别潜变量的 `(-3, 4)` 约束，设为 `None` 可使用无界潜在正态模型。 [CRAN 源包](https://cran.r-project.org/src/contrib/jomo_2.7-6.tar.gz)

Python 用逐坐标截断正态抽样更新已观测类别的潜变量。拟合时积分掉缺失结局与完全缺失簇的随机效应。预测时，同一簇的目标行共享一次随机效应抽样。部分缺失簇使用该簇的后验效应，完全缺失簇根据当次抽取的协方差模拟一个新簇效应。两种情形均用完整正态分布生成预测潜变量。R 与 Python 分别保持各自种子的可复现性。

## 本地验证

R 对照包括三分类随机截距和四分类随机斜率，其中后者使用带非零协方差的随机效应先验。验证量包括散发缺失及整簇缺失行的类别比例，以及整簇缺失时同簇两行落在同类的概率。另检查极端截断、链式调用和字符串标签。联合插补多个结局、连续与分类混合块及簇特异的层内协方差仍待迁移。 [R 脚本](../../validation/multilevel_nominal_reference/oracle.R) · [基准结果](../../validation/multilevel_nominal_reference/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_multilevel_nominal.py
```
