# 精确二项组序贯推断

对给定累计总事件数，实验组事件数采用二项模型。比例风险假设下，零假设事件概率为 `hr0 * ratio / (1 + hr0 * ratio)`，其中 `ratio` 是实验组与对照组的随机分配比。相对疗效为 `1 - p / (ratio * (1 - p))`，随实验组条件事件概率下降而上升。每个试验场景指定一个固定的条件事件概率。 [gsDesign 精确二项设计](https://keaven.github.io/gsd-tech-manual/binomial-exact.html)

```python
from biomed_parity.group_sequential_binomial_inference import (
    binomial_efficacy_confidence_interval,
    binomial_efficacy_confidence_intervals,
    binomial_repeated_pvalues,
)

sizes = [18, 34, 61]
events = [4, 17, 39]
ratio, hr0 = 2, 0.8
p0 = hr0 * ratio / (1 + hr0 * ratio)
pvalues = binomial_repeated_pvalues(sizes, events, p0, planned_final_events=61)
intervals = binomial_efficacy_confidence_intervals(
    sizes, events, allocation_ratio=ratio, planned_final_events=61,
)
fixed = binomial_efficacy_confidence_interval(39, 61, allocation_ratio=ratio)
print(pvalues.repeated, pvalues.sequential)
print(intervals.sequential.lower, intervals.sequential.upper)
print(fixed.lower, fixed.upper)
```

## 整数检验与反演

- `binomial_repeated_pvalues` 按候选 α 校准单侧整数疗效界。逐期卷积仅保留尚未触及疗效界的计数路径。某期的重复 p 值由该期计数触及整数界的 α 阈值给出，`cumulative` 是截至各期的最小值，`sequential` 是截至最后一个已观测期次的最小值。`efficacy_boundaries` 给出各期在相应重复 p 值处的整数界。默认用下尾疗效，比较实验组事件数小于或等于下界，也可指定 `direction="upper"`。非绑定无效和伤害停止不进入疗效校准。 [R 重复 p 值](https://keaven.github.io/gsDesign/reference/repeatedPValueBinomialExact.html) · [R 序贯 p 值](https://keaven.github.io/gsDesign/reference/sequentialPValueBinomialExact.html)
- `binomial_efficacy_confidence_intervals` 分别反演下尾试验和交换两组事件后的镜像试验。双侧区间在两尾各用 `(1 - confidence_level) / 2` 的 α。返回疗效点估计、每期重复区间及截至各期的交集。若交集为空，序贯下限可以大于上限。 [R 重复置信区间](https://keaven.github.io/gsDesign/reference/repeatedCIBinomialExact.html) · [R 序贯置信区间](https://keaven.github.io/gsDesign/reference/sequentialCIBinomialExact.html)
- `binomial_efficacy_confidence_interval` 对一个固定期次计算 Clopper–Pearson 区间，并把端点转换到疗效尺度。可用 `alternative="lower"` 或 `"upper"` 只报告一侧疗效界。未限定的下界为负无穷，上界为 1。 [R 固定期次置信区间](https://keaven.github.io/gsDesign/reference/ciBinomialExact.html)

两组累计事件数必须非负且分别非递减。默认花费时间为累计总事件数除以 `planned_final_events`，末期超过计划值时将时间截为 1。省略计划总事件数时，最后一个已观测期次用完整预算。也可提供独立的 `spending_times`，或通过 `spending` 传入接收 `(alpha, times)` 的累计花费函数。内置支持 HSD 和 LDOF。

重复 p 值采用与 gsDesign 相同的对数 α 二分法，搜索默认截于 `[1e-20, 0.9999]`。整数界随 α 变化时可能出现非单调跳变，`check=True` 会对 25 点网格内发现的跳变发出警告。仅有一期时，gsDesign 3.11.0 与 4.0.0 的重复 p 值接口可能将结果行重复一次，Python 每期返回一行。 [gsDesign 3.11.0 精确 p 值实现](https://github.com/keaven/gsDesign/blob/v3.11.0/R/binomialExactPValues.R)

## 本地对照

六组累计事件路径覆盖 HSD、LDOF、自定义幂花费、四种非绑定设计类型、提前分析、末期超出计划事件数、两端截断及极端事件计数。另有五组固定期次区间。p 值以 R 4.5.3 的 gsDesign 3.11.0 和 4.0.0 为参考，整数界要求逐项一致。重复与序贯置信区间快照来自维护者发布的 R-universe gsDesign 4.0.0。固定期次区间同时与 R 的 `binom.test` 核对。 [用例](../../validation/group_sequential_binomial_inference/cases.json) · [参考脚本](../../validation/group_sequential_binomial_inference/oracle.R) · [R 快照](../../validation/group_sequential_binomial_inference/expected.json) · [维护者 R-universe](https://keaven.r-universe.dev/gsDesign)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_group_sequential_binomial_inference.py
```

用 `BIOMED_GSDESIGN_REFERENCE_LIB` 指定独立的 4.0.0 R 库，可在同一测试中实时调用 R 的重复与序贯置信区间入口。
