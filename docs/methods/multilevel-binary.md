# 二元结局的两层链式插补

`biomed_parity.multilevel_binary.impute_two_level_binary` 用两层 logistic 混合模型插补 0/1 结局。也可在 `mice_impute` 中为该列选择 `2l.bin`。预测矩阵用 `-2` 指定完整的簇 ID，用 `1` 指定固定效应，用 `2` 指定同时含固定效应和随机斜率的协变量，用 `0` 忽略该列。默认自动包含固定截距和随机截距。 [mice 两层二元手册](https://amices.org/mice/reference/mice.impute.2l.bin.html) · [Audigier 等人](https://doi.org/10.1214/18-STS646)

```python
from biomed_parity.chained_imputation import mice_impute
from biomed_parity.multilevel_binary import TwoLevelBinaryOptions

# 列 0 是簇编号，列 1 的斜率按簇变化，列 2 是待插补的二元结局
result = mice_impute(
    data, methods=[None, None, "2l.bin"],
    predictor_matrix=[[0, 0, 0], [0, 0, 0], [-2, 2, 0]],
    two_level_options={2: TwoLevelBinaryOptions(random_effects="laplace")},
    m=10, iterations=5, seed=28,
)
```

模型用簇随机效应的条件众数和曲率计算一阶 Laplace 边际似然。同时估计固定效应及随机截距和各随机斜率的协方差。每份插补按固定效应协方差抽取回归系数，按拟合协方差和各簇条件众数的离差矩阵抽取边际协方差。随机效应协方差秩不足时，边际抽样限制在可估计的子空间内。簇内待插补行共享一个随机效应向量，各行随后按自身的预测概率抽取 0 或 1。

完全缺失的簇使用零均值的边际随机效应抽样。部分缺失的簇用 `TwoLevelBinaryOptions.random_effects` 选择抽样方式。

| 选项 | 部分缺失簇的随机效应 |
| --- | --- |
| `laplace` | 条件众数为中心，条件曲率方差为抽样方差，也是 Python 默认值 |
| `eb` | 条件众数为中心，用每份插补抽取的边际方差 |
| `marginal` | 零均值，使用边际方差，对应本机 mice 3.19.0 的行为 |

直接调用返回「独立抽样次数 × 目标行数」矩阵，`observed` 和 `where` 分别控制拟合与抽样。链式入口支持与其他方法迭代更新，原始观测响应只在显式指定 `where` 输出时重新插补，并保留为训练输入。 [新版随机效应策略](https://amices.org/mice/articles/random-effects-2l-bin.html)

## 显式设计与无截距模型

`TwoLevelBinaryOptions(intercept=False)` 使用调用方完整指定的固定与随机效应设计。保留至少一个代码为 `2` 的随机项。若需要固定和随机截距，可直接给出一列全为 1 的预测变量，并标为 `2`。只提供随机斜率列时，可拟合固定和随机两部分都无截距的模型。该模式仅调整列的尺度，以保留设计原点。

mice 3.20.0 的 `2l.bin` 在关闭自动添加时仍将固定和随机项中的第一列用作截距。预先给定截距列的场景已直接运行 `2l.bin`。真正无截距的场景采用 `lme4::glmer` 的显式公式核对固定系数、随机协方差、条件众数和曲率。另对照插补均值与联合协方差，并通过 `mice_impute` 验证选项传递。这两组参考对照也在 mice 3.19.0 下复现。 [mice 3.20.0 实现](https://github.com/cran/mice/blob/3.20.0/R/mice.impute.2l.bin.R) · [用例](../../validation/multilevel_binary_slopes/intercept-cases.json) · [参考结果](../../validation/multilevel_binary_slopes/intercept-expected.json)

用 R 4.5.3、lme4 2.0-1 和 mice 3.19.0 核对三个合成场景。包含部分缺失和完全缺失的簇、相关固定效应和方差在零边界的拟合。系数、随机截距方差、条件众数、曲率方差、固定效应协方差和对数似然与 `glmer` 对照。分布对照使用 R 的拟合结果生成三种策略各 4,200 次抽样，Python 各 2,800 次抽样。旧版 `mice.impute.2l.bin` 实际抽样另行核对边际策略。 [R 参考脚本](../../validation/multilevel_binary/oracle.R) · [验证用例](../../validation/multilevel_binary/cases.json)

随机斜率另对照三个场景，涵盖一个及两个斜率、截距与斜率相关、部分或全部缺失簇和秩亏协方差。系数和随机效应协方差的最大绝对差分别为 `6.58e-6` 和 `1.12e-5`。对于三种抽样方式，每场景分别在 R 和 Python 生成 4,200 和 3,000 份插补，用蒙特卡洛误差核对目标行的均值和联合协方差。单个名义多分类响应可使用独立的潜在高斯模型。 [两层名义分类插补](multilevel-nominal.md) [随机斜率 R 参考](../../validation/multilevel_binary_slopes/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_multilevel_binary*.py
```
