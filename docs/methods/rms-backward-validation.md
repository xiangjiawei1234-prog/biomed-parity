# 向后筛选模型的 Bootstrap 验证

`validate_logistic_backward` 将分组向后筛选放入二元逻辑回归的内部验证流程。全样本和每个 Bootstrap 样本分别拟合完整模型，按 `fast_backward` 的 AIC 或 Wald 准则整组筛选，再用保留列重新拟合并计算性能。测试性能使用相应重抽样筛选出的模型在原始样本上的预测。 [R 验证手册](https://search.r-project.org/CRAN/refmans/rms/html/validate.lrm.html) · [分组筛选方法](rms-fastbw.md)

```python
import numpy as np
from scipy.special import expit
from biomed_parity.rms_backward_validation import validate_logistic_backward

rng = np.random.default_rng(202)
age = rng.normal(size=160)
site = rng.integers(0, 3, size=160)
x = np.column_stack((age, site == 1, site == 2))
y = rng.binomial(1, expit(-0.3 + 0.6 * age + 0.4 * (site == 2)))
result = validate_logistic_backward(x, y, {"age": [0], "site": [1, 2]}, n_resamples=20, seed=42)
print(result.original_selection.kept_terms, result.bootstrap_kept.mean(axis=0))
print(result.validation.corrected)
```

`terms` 按零基设计列指定组，未分组的列一直保留。`force` 根据组名保护指定变量。`original_selection` 返回全样本筛选路径，`bootstrap_kept` 按成功重抽样和 `term_names` 报告保留组，失败抽样的原始位置记录在 `validation.failed_replicates`。已拟合的仅截距模型参与定义明确的指标，`Intercept`、`Slope` 和测试 `Emax` 缺失时按训练与测试都有效的成对样本计数。置信区间沿用普通验证的非对称近似。 [指标和区间](logistic-validation.md)

## 病例权重与整群重抽样

`validate_logistic_backward` 和 `validate_logistic` 均可传入 `weights` 与 `cluster`。抽样单位等概率有放回抽取，每个被抽中的簇带入它的所有行。指定 `cluster` 时，`bootstrap_indices` 每列对应一次抽取，列数为簇数，元素是按簇标签排序后的零基编号。不同复制的病例数可以不同。权重随病例进入完整拟合、变量筛选、重拟合和性能评价，不影响抽中概率。

默认 `weight_type="case"` 以不同记录构成有权重的记录对计算 Gini 平均差。若每行代表多个相同个体，指定 `weight_type="frequency"` 并使用整数计数，分母会计入同一行内的零差个体对。该选项仍按行或簇抽样。若希望每个复制个体独立抽样，需要先展开记录。

原有R 4.5.3、rms 8.2-1 的公开 `validate(bw=TRUE)` 提供三个合成案例、36 次重抽样。对照含样条、分类组、强制保留、11 次仅截距重拟合以及 11 个指标。保留组与次数逐项一致，指标和区间的最大绝对差为 `5.14e-10`。另有两组各 10 次整群抽样，使用 28 个大小不等的簇。频数权重对照在 R 先展开记录再整群抽取。Python 直接使用原始记录和计数。 [R 对照脚本](../../validation/rms_backward_validation/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_rms_backward_validation.py
```

已知风险贡献可用 `offset` 传入。详见[偏移量与重新校准](logistic-validation.md#已知偏移量)。

抽样选项与[二分类内部验证](logistic-validation.md#重采样方法)一致。每轮只在训练数据上筛选。置换结局时，保留变量的约束也会生效。本地 rms 8.2-1 中，向量形式的强制保留列在部分置换中触发维度错误，单列约束也出现了被删除的情况。因此置换的 R 对照不带强制保留条件，Python 另测每次保留指定项。
