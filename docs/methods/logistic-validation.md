# rms::validate.lrm 二分类模型内部验证

## 功能与接口

`validate_logistic(x, y, *, weights=None, cluster=None, offset=None, weight_type="case", bootstrap_indices=None, n_resamples=None, seed=None, emax_limits=(0, 1), confidence=0.95)` 用普通 bootstrap 量化未惩罚二元 logistic 回归的内部验证偏差。默认行为对应 `rms::validate` 对 `lrm` 模型使用 `method="boot"` 与 `bw=FALSE` 的路径。传入 `weights` 可进行病例加权验证。 [rms::validate.lrm](https://search.r-project.org/CRAN/refmans/rms/html/validate.lrm.html) [Bootstrap 验证方法](https://hbiostat.org/rmsc/validate)

```python
from biomed_parity.calibration import validate_logistic

x = [[0]] * 20 + [[1]] * 20 + [[2]] * 20
y = [0] * 15 + [1] * 5 + [0] * 10 + [1] * 10 + [0] * 5 + [1] * 15
fit = validate_logistic(x, y, weights=[1.0, 1.5] * 30, n_resamples=40, seed=2026)
print(dict(zip(fit.metric_names, fit.corrected)))
```

- `x` 为数值设计矩阵，每行一名对象，由函数内部加截距。将分类变量和样条基等按原模型规范转换为独立的数值列，预先处理缺失值。结局 `y` 使用 0 和 1。
- `weights` 为与结局对齐的有限非负病例权重，可为小数。两类结局都需要正权重。每次抽中一行时沿用该行的权重，重复抽中时逐次计入。零权重行的贡献为零，普通 bootstrap 仍以相同概率抽取原始行。
- 可传入 `bootstrap_indices` 精确复核外部的重采样序列。数组形状为重采样次数 × 原始数据行数，采用 Python 从 0 开始的行索引。默认由 NumPy 生成 40 轮样本，可用 `n_resamples` 与 `seed` 指定，自同一个数值种子生成的 R 序列需通过显式索引迁入。
- `emax_limits` 控制最大校准误差的概率区间，步长与 R 相同为 0.0005。`confidence` 控制校正指标的置信水平，传 `None` 可省略区间。
- 输出按指标顺序提供原始值、重采样训练均值、原样本检验均值、平均乐观偏差、校正值、区间上下限和逐指标成功次数。失败的重采样编号见 `failed_replicates`。

## 计算

在原数据上进行一次最大似然拟合。每轮从原始行有放回抽样，重新拟合模型，再分别在抽样数据和原数据上评估。对原数据上的每轮预测，以原始预测对数几率为解释变量拟合 Logistic 校准截距和斜率。用训练值减原样本检验值得到乐观偏差，再从原始指标扣除平均乐观偏差。 [预测能力重采样](https://search.r-project.org/CRAN/refmans/rms/html/predab.resample.html)

| 行名 | 指标 |
| --- | --- |
| `Dxy` | Somers 等级相关，使用平均秩处理并列 |
| `R2` | Nagelkerke 伪 R² |
| `Intercept`、`Slope` | Logistic 校准截距与斜率 |
| `Emax` | 指定概率区间内的最大校准差异 |
| `D`、`U`、`Q` | 基于对数似然的区分、不可靠性和总体质量指标 |
| `B` | 未重新校准预测的 Brier 分数 |
| `g`、`gp` | Logistic 预测值和预测概率的 Gini 平均差 |

置信区间采用本地 `rms` 8.2-1 版实现中训练值减 1.25 倍检验值的离散程度。成功样本数至少 10 时按总均值分为上下两侧，各自计算对总均值的离散程度。成功样本较少时使用普通样本标准差。 [rms::validate.lrm](https://github.com/harrelfe/rms/blob/master/R/validate.lrm.s) [rms::predab.resample](https://github.com/harrelfe/rms/blob/master/R/predab.resample.s)

## 病例加权

模型重拟合、原样本的校准截距和斜率都使用相应样本的病例权重。检验阶段用重新校准后的预测计算 `Dxy`、`g`、`gp`，用原始预测计算 Brier 分数。加权 `Dxy` 按病例与对照的权重乘积汇总排序，预测并列计半分。`g` 和 `gp` 对样本中的不同抽样位置计算绝对差，再以配对权重乘积加权求平均。

记相应样本的总权重为 `W`，截距模型、重新校准模型及原预测的加权负二倍对数似然分别为 `L0`、`L1`、`Lraw`。`D` 使用 `(L0 - L1 - 1) / W`，`U` 使用 `(Lraw - L1 - 2) / W`。`Q` 为两者之差，`R2` 也以 `W` 归一化对数似然。权重保留用户传入的尺度，整体缩放会改变 `D`、`U`、`Q` 中的固定小样本校正项。

本地 `rms` 8.2-1 的 `lrm` 会提示验证与 bootstrap 忽略模型权重。同一随机状态下，加权和无权重 R 模型的重抽样训练与检验矩阵逐项相同。Python 的加权分支由独立的 R `glm.fit` 重拟合及配对枚举对照。 [rms::lrm](https://search.r-project.org/CRAN/refmans/rms/html/lrm.html) [R GLM](https://search.r-project.org/R/refmans/stats/html/glm.html)

## 本地验证

```bash
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q \
  tests/test_calibration.py tests/test_calibration_weighted.py
R_LIBS_USER="$PWD/.r-lib" .venv/bin/python validation/calibration/verify.py
```

本机使用 R 4.5.3、`rms` 8.2-1、`Hmisc` 5.3-1 和 `jsonlite`。基准含 3 个合成数据集和合计 53 轮 bootstrap，覆盖双变量、弱预测时可能出现负校准斜率、分数并列、限制 `Emax` 的概率区间、两种区间计算路径。R 运行公开 `validate(lrm(...))` 接口，并用同一个 R 随机状态导出实际抽样序列供 Python 读入。指标和区间使用绝对容差 `5e-9`、相对容差 `1e-8`。成功次数与指标行名逐项相等。

另用两组合成数据对照加权路径，共有 18 轮成功拟合及一轮只有一类结局持有正权重的失败抽样。对照了 11 个指标的原始值、训练值、检验值、乐观偏差、校正值和置信区间，最大绝对差低于 `3.4e-10`，成功次数与失败编号一致。用额外测试核对单位权重与默认路径一致，以及零权重行和权重尺度的行为。

## 兼容范围

普通 bootstrap 要求可识别的二元模型。预测变量完全或准完全分离、正权重样本缺少一类结局、样本设计矩阵奇异或校准重拟合失败时，Python 记录失败索引并跳过该次重采样。原模型无法拟合或所有重采样均失败时，抛出明确异常。惩罚模型和外部验证仍需独立核对。 [statsmodels Logit](https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.Logit.html) [scikit-learn 校准](https://scikit-learn.org/stable/modules/calibration.html)

权重类型与整群抽样行号的解释见[病例权重与整群重抽样](rms-backward-validation.md#病例权重与整群重抽样)。


## 已知偏移量

`validate_logistic` 和 `validate_logistic_backward` 接受 `offset`，按原始行提供已知的 logit 风险贡献。偏移量的系数固定为 1。原模型、重抽样内的完整拟合、筛选后重拟合和原始样本预测都使用对应行的偏移量。常数偏移可由截距吸收。

非恒定偏移量下，即使删除所有斜率，个体预测仍可能不同。原样本和训练样本的校准斜率不再固定为 1，三个评价阶段均在完整预测值上估计校准截距和斜率。Brier 分数使用校准前的概率。对照以 R `lrm` 和 `fastbw` 筛选，以 `glm.fit` 加已知偏移重拟合并独立计算 11 项指标。[R 验证脚本](../../validation/rms_backward_validation/offset.R)

## 重采样方法

`validate_logistic`、`validate_logistic_backward` 和 `validate_ordinal` 共用下列选项。精确复现 R 时使用从零开始的行号，Python 的相同种子不保证产生 R 的抽样顺序。

```python
cv = validate_logistic(x, y, method="crossvalidation", n_resamples=5, seed=17)
oob = validate_logistic(x, y, method=".632", n_resamples=200, seed=17)
stratified = validate_logistic(x, y, group=site, n_resamples=200, seed=17)
```

- 默认 `boot` 使用全队列测试。传入 `group` 后各层独立有放回抽样，保持各层人数和行位置，单例固定。指定抽样矩阵时每个位置只能引用同层记录。`cluster` 抽取整簇，两者互斥且仅适用于 `boot`。
- `crossvalidation` 用 `n_resamples` 指定折数，可传入 `fold_order` 固定打乱后的行顺序。复现 rms 8.2-1 时先将每折起点取整，再从此起点计算终点。样本量不能整除折数时可能漏测或重复测试边界记录。需要每行恰好测试一次时应选择可整除的折数。
- `.632` 仅在当轮未抽到的记录上测试。每条记录的总权重为样本量的倒数，在未抽到它的各轮中均分。每轮测试指标按该轮总权重加权。校正值等于 0.368 倍表观值加 0.632 倍加权测试值。若任一记录从未留出，需增加抽样次数。失败轮次不重新分摊权重，使用前应检查 `failed_replicates` 和 `counts`。全缺失指标保留缺失。
- `randomization` 仅打乱训练结局，设计、权重、偏移和测试结局保持原序。用 `permutation_indices` 提供每轮完整排列。这个选项用于检查随机关联。
