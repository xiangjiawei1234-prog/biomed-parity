# 单次生存分析的 MaxCombo 检验

`maxcombo_test` 从两组个体的随访时间、事件指示和分组计算各项加权 log-rank 得分，并用得分的联合零假设分布校正最大 Z 统计量的 p 值。支持预先指定的 Fleming–Harrington 组件或以合并 Kaplan–Meier 左极限为输入的权重函数。传入 `alpha` 可计算单次分析的相应联合临界值。 [maxcombo R 手册](https://cran.r-project.org/web/packages/maxcombo/refman/maxcombo.html) · [simtrial 权重与检验](https://merck.github.io/simtrial/reference/maxcombo.html) · [Prior 方法论文](https://doi.org/10.1177/0962280220931560)

```python
from biomed_parity.group_sequential_weighted_logrank import FlemingHarringtonWeight
from biomed_parity.maxcombo_test import maxcombo_test

result = maxcombo_test(
    time=[2, 2, 4, 6, 9, 12, 14, 17, 20, 23],
    event=[1, 0, 1, 1, 0, 1, 0, 1, 1, 0],
    group=["control", "experimental", "control", "experimental", "control",
           "control", "experimental", "experimental", "control", "experimental"],
    group_order=["control", "experimental"],
    weights=[FlemingHarringtonWeight(0, 0), FlemingHarringtonWeight(0, 1)],
    alpha=0.025,
)
print(result.z, result.statistic, result.pvalue, result.critical_value)
```

## 数据与统计量

- `time` 为非负随访退出时间，`event` 为 1 时表示事件，0 表示右删失。第二个组标签为试验组。默认按标签排序，可通过 `group_order` 指定顺序。分层时在层内计算合并生存与得分，然后相加各层得分及协方差。
- `entry` 可提供同一时间轴上的延迟进入时点。风险集采用 `entry < t <= time`；事件和删失同一时点时均纳入这一风险集。有多个并列事件时，用超几何方差有限样本修正。同一风险集中试验组的期望事件数减实际事件数为有利方向的计数差。
- 默认权重为 FH(0, 0)、FH(0, 1)、FH(1, 0) 和 FH(1, 1)，其中 FH(0, 0) 为普通 log-rank。`observed` 和 `expected` 为加权试验组计数，`score` 为加权计数差，`z` 为正向标准化得分。返回原组件顺序的协方差、相关系数和各组件单独 p 值；零方差组件在 `active` 中标记，其标准化输出为 NaN。
- `alternative="greater"` 取正向最大值，`"less"` 取反向最大值，`"two-sided"` 取最大绝对 Z。联合检验直接积分发生越界的互斥事件，保留很小的正尾概率。多元正态积分精度可用 `integration_tolerance` 和 `max_points` 调整。

## R 约定与本地验证

默认 `timefix=True` 采用 survival 的近并列时间合并原则，并对风险人数、事件及 Kaplan–Meier 使用统一合并后的时间。`timefix=False` 只合并精确相等的时点，与 simtrial 1.1.0 的数据路径一致。maxcombo 1.0 先从合并后的 `survfit` 取得时间，再用原始值比较精确相等；本机人工近并列案例少计一项事件，导致其最大 Z 与一致处理后的结果相差约 0.445。该差异已在同一数据上复现。 [maxcombo 源码](https://github.com/cran/maxcombo/blob/master/R/maxcombofunctions.R) · [R 近并列时间规则](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/aeqSurv.html)

六组合成案例与独立 R 风险集、`survfit` 和联合正态积分对照，含分层、延迟进入、并列事件、自定义权重、重复组件及双侧检验。在默认权重的精确并列案例中，两个公开 R 包与 Python 的组件 Z 一致到约 `2e-16`。maxcombo 1.0 的公开 p 值采用包自身的联合积分，所测可比案例最大差约 `4.5e-5`；公开临界值采用迭代求解，其中一个案例触发达到迭代上限的警告，临界值差约 0.0034。另以单组件与 `survival::survdiff` 的解析关系核验普通 log-rank。 [参考脚本](../../validation/maxcombo_test/oracle.R) · [参考结果](../../validation/maxcombo_test/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  BIOMED_MAXCOMBO_REFERENCE_LIB="$PWD/.r-lib/maxcombo-reference" \
  .venv/bin/python -m pytest -q -W error tests/test_maxcombo_test.py
```

这一入口用于预定的单次分析。多次观察的实际检验需要跨期联合风险集和过往停止条件；[试验规划的跨期 MaxCombo](group-sequential-maxcombo.md) 使用设计给定的未来风险和组序贯规则。
