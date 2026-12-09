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

默认的 `inversion="bisection"` 对应 gsDesign 早期构建中的对数 α 二分法，搜索截于 `[1e-20, 0.9999]`。`check=True` 会对 25 点网格内发现的非单调跳变发出警告。仅有一期时，gsDesign 3.11.0 及早期 4.0.0 构建的重复 p 值接口可能将结果行重复一次，Python 每期返回一行。 [gsDesign 3.11.0 精确 p 值实现](https://github.com/keaven/gsDesign/blob/v3.11.0/R/binomialExactPValues.R)

`binomial_repeated_pvalues` 和 `binomial_efficacy_confidence_intervals` 接受 `inversion="hull"`。该模式按新版 gsDesign 追踪整数界每次变化。重复 p 值取仍能接受当前计数的最大候选 α，置信区间取未拒绝概率集合的外端点。支持初始零事件、累计计数不变和重复花费时间。用一基 `final_review` 指定预算耗尽的分析期。自定义 p 值花费函数在各期的累计额须随总 α 非递减。 [新版 R p 值实现](https://github.com/keaven/gsDesign/blob/7474926c329cf1b16239425a5ffd39352afdf401/R/binomialExactPValues.R) · [新版 R 区间实现](https://github.com/keaven/gsDesign/blob/7474926c329cf1b16239425a5ffd39352afdf401/R/ciBinomialExact.R)

实时对照中，第三次分析的观测值为 4/15，p 值经全路径反演为 0.5370，二分法得到 0.4666。另一个小样本例的第二期疗效下限分别为 −2.1175 和 −1.8628。疗效尺度可放大概率端点的数值误差，极端计数对照使用 `tolerance=1e-12`。 [R 对照](../../validation/group_sequential_binomial_inference/hull-intervals.R) · [参考值](../../validation/group_sequential_binomial_inference/expected-hull.json)

## 停止后的精确推断

`binomial_terminal_pvalue` 接收完整预定试验的累计事件数及上下停止界，返回给定零假设概率下的精确单侧 p 值、各期停止概率及尾部贡献。`stage` 从 1 开始。末期的所有可达计数都属于停止样本空间。提前停止须符合预定界。要让某期下界或上界不停止，分别设为 `-1` 或大于该期累计事件数。

支持按停止阶段、最大似然估计、标准化得分和有符号二项似然比排序。按阶段排序时，早期疗效停止排在末期之前，末期排在早期无效停止之前。疗效组内优先较早阶段，无效组内优先较晚阶段。同一期用事件数决定极端程度，所有并列结果都计入尾部。该排序支持 `binomial_stagewise_confidence_interval` 求二项概率的等尾或单侧区间。单次分析得到 Clopper–Pearson 区间。 [组序贯停止后的原始方法](https://rss.onlinelibrary.wiley.com/doi/10.1111/j.1467-9868.2012.01030.x) · [SEQTEST 排序文档](https://support.sas.com/documentation/cdl/en/statug/66103/HTML/default/statug_seqtest_details22.htm)

```python
from biomed_parity.group_sequential_binomial_inference import (
    binomial_stagewise_confidence_interval,
    binomial_terminal_pvalue,
)

plan = ([4, 8, 12], [0, 1, 3], [4, 7, 13])
test = binomial_terminal_pvalue(*plan, stage=1, count=0, probability=.46, ordering="score")
interval = binomial_stagewise_confidence_interval(*plan, stage=1, count=0)
```

独立 R 脚本枚举完整二项路径，核对六个停止情形的四种 p 值、阶段尾部概率和按阶段排序的区间。首期疗效例的按阶段 p 值为 0.0850，按得分排序为 0.1195。 [R 枚举脚本](../../validation/group_sequential_binomial_inference/terminal.R) · [参考输出](../../validation/group_sequential_binomial_inference/expected-terminal.json)

### 任意排序的置信集合

`binomial_terminal_confidence_set` 反演上述四种排序的精确单侧或等尾检验。`intervals` 返回按概率排序的闭区间，允许多段、单点或空集合。`estimate` 返回停止时的观测比例。给定末期总事件数，前缀事件数服从超几何分布，由此得到固定尾部的 Bernstein 多项式系数。得分及似然比排序随零假设变化的交点将参数空间分段。各段分别找根并核对接受区域，交点本身按包含并列的规则计算。

```python
from biomed_parity.group_sequential_binomial_confidence import binomial_terminal_confidence_set

result = binomial_terminal_confidence_set(
    [5, 18], [1, 6], [4, 16], stage=1, count=1, confidence_level=.8, ordering="score",
)
print(result.intervals)
# ((0.021567, 0.597104), (0.599381, 0.616403))，端点已舍入
```

独立 R 对照枚举各期增量，并复核得分与有符号似然比的分离区间、得分并列单点、单侧反演和边界计数。离散概率使用有限样本分布，端点和几乎重合的交点受浮点分辨率限制。其他排序会改变置信集合与原计划疗效决策的对应关系。 [多阶段二项置信集合原始研究](https://hdl.handle.net/1813/8529) · [R 对照](../../validation/group_sequential_binomial_inference/confidence-sets.R) · [参考输出](../../validation/group_sequential_binomial_inference/expected-confidence-sets.json)

### 中位数估计

`binomial_stagewise_median_estimate` 在预定停止样本空间反演各为 0.5 的两尾概率，给出二项事件概率的上下界和算术中点。六组 R 枚举覆盖早停、末期和零事件。 [停止路径对照](../../validation/group_sequential_binomial_inference/expected-terminal.json)

`binomial_terminal_confidence_set(..., confidence_level=0)` 返回使观测结果同时达到两尾各 0.5 的事件概率集合，支持四种排序。得分排序的对照只接受并列点 `2/3`。有符号似然比排序的对照在 0.50242 到 0.50255 之间出现间隙。保留这些集合端点可复核中位数反演遇到的跳变。 [R 参考值](../../validation/group_sequential_binomial_inference/expected-confidence-sets.json)

`binomial_efficacy_median_estimates` 在每个已完成分析用总额为 0.5 的两尾花费函数反演重复界，取对数风险比尺度的中点。序贯界累计保留两侧最强证据，即使上下界交叉，中点仍有定义。双侧无界时返回 `NaN`。由于计数离散，这是近似中位数无偏估计。可用 `scale="HR"` 或默认疗效尺度 `1 - HR`。支持零事件、连续两期事件数不变、独立花费时间和一基 `final_review`。 [gsDesign 方法文档](https://keaven.r-universe.dev/gsDesign/doc/manual.pdf) · [原实现提交](https://github.com/keaven/gsDesign/commit/f12e9c75984287e269b82d37fff88153bb524e79)

```python
from biomed_parity.group_sequential_binomial_median import binomial_efficacy_median_estimates

fit = binomial_efficacy_median_estimates(
    [10, 22, 35], [2, 9, 14], allocation_ratio=2,
    spending_times=[.25, .6, .9], final_review=3, spending="ldpocock", scale="HR",
)
print(fit.sequential.median_unbiased)
# [0.116633, 0.293449, 0.312696]，已舍入
```

整数边界可能随候选事件概率非单调变化。反演逐段追踪边界跳变，保留最后一个未拒绝的概率。三期病例的末期计数为 12/26，在候选概率 0.635 时拒绝，在 0.648 时重新接受。七组用例与 gsDesign 4.0.0 的 R-universe 源码提交 `c64944c`、`7474926` 实时对照，两份 R 输出逐字节一致。 [R 对照](../../validation/group_sequential_binomial_inference/median-estimates.R) · [参考值](../../validation/group_sequential_binomial_inference/expected-median.json)

## 本地对照

六组累计事件路径覆盖 HSD、LDOF、自定义幂花费、四种非绑定设计类型、提前分析、末期超出计划事件数、两端截断及极端事件计数。另有五组固定期次区间。p 值以 R 4.5.3 的 gsDesign 3.11.0 和 4.0.0 为参考，整数界要求逐项一致。重复与序贯置信区间快照来自维护者发布的 R-universe gsDesign 4.0.0。固定期次区间同时与 R 的 `binom.test` 核对。 [用例](../../validation/group_sequential_binomial_inference/cases.json) · [参考脚本](../../validation/group_sequential_binomial_inference/oracle.R) · [R 快照](../../validation/group_sequential_binomial_inference/expected.json) · [维护者 R-universe](https://keaven.r-universe.dev/gsDesign)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error \
  tests/test_group_sequential_binomial_inference.py tests/test_group_sequential_binomial_confidence.py \
  tests/test_group_sequential_binomial_median.py tests/test_group_sequential_binomial_hull.py
```

用 `BIOMED_GSDESIGN_REFERENCE_LIB` 指定独立的 4.0.0 R 库，可在同一测试中实时调用 R 的重复与序贯置信区间入口。

中位数估计的实时对照用 `BIOMED_GSDESIGN_MEDIAN_REFERENCE_LIB` 指定新版 R 库。如果依赖装在另一个库中，可将该目录加到 `R_LIBS_USER`。旧参考库仍用于验证原有快照。
