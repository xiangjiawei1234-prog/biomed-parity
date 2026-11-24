# 观察数据的序贯 MaxCombo 检验

根据每位受试者的入组日、终止随访时长、事件状态和治疗组，`sequential_maxcombo_test` 重建各次日历分析的数据。每期可启用不同的权重，返回逐期得分、跨期零假设协方差、MaxCombo 统计量和边际 p 值，再用固定界值或预先指定的型一错误预算计算首次越界。 [R maxcombo 手册](https://cran.rstudio.org/web/packages/maxcombo/refman/maxcombo.html#oogetdoublemaxcombocutoffgroupsequential) · [Prior 2020](https://doi.org/10.1177/0962280220931560)

```python
from biomed_parity.group_sequential_weighted_logrank import FlemingHarringtonWeight
from biomed_parity.maxcombo_sequential import sequential_maxcombo_test

results = sequential_maxcombo_test(
    time=[1, 2, 3, 4, 5, 6, 7, 8],
    event=[1, 1, 1, 0, 1, 1, 0, 1],
    group=[0, 1, 0, 1, 0, 1, 0, 1],
    calendar_entry=[0, 0, 0, 0, 0, 0, 0, 0],
    analysis_times=[3, 8],
    weights=[FlemingHarringtonWeight(0, 0), FlemingHarringtonWeight(0, 1)],
    active=[[True, False], [True, True]],
    cumulative_alpha=[0.005, 0.025],
)
print(results.statistic, results.upper_boundaries)
print(results.null_efficacy, results.type1_error)
```

## 数据和推断约定

- `time` 和可选 `entry` 以每位受试者的入组日为随访时间原点。`calendar_entry` 和 `analysis_times` 使用共同的日历坐标。每期把随访截在该期分析日，计入截至当日已观察到的事件。左截断记录需在截断时点之后才进入该期数据。两组顺序可用 `group_order` 设置，正得分有利于第二组。支持单侧 `alternative="greater"` 或 `"less"`。
- 每期、每个分层单独估计合并 Kaplan–Meier 生存率，按失败时点的左极限计算 FH 权重或指定的权重函数。前后两期的协方差用前期失败时点的并列超几何方差乘以两期各自的权重，再按时点和分层求和。开启 `timefix` 时各期单独归并近并列时点。协方差矩阵按期次顺序展平，仅含激活的权重；得分与 Z 值保留期次 × 权重的列顺序。
- `upper_boundaries` 用于固定疗效界值。也可指定 `cumulative_alpha`，按前后两期的累计预算差校准无条件首次越界概率。另有 `conditional_alpha`，逐期指定在既往未越过疗效界值条件下的概率，此时累计预算等于一减去各期未越界条件概率的连乘。零预算增量给出无穷大疗效界值。
- 可提供固定 `lower_boundaries` 作为无效停止条件。`binding=True` 将下界用于疗效界值的校准；默认仍按下界计算实际的停止概率，按无下界的设计计算预算界值。`conditional_alpha` 使用无绑定下界的校准。统计量达到上界或下界时分别标为疗效或无效停止，`first_crossing` 从 0 开始计期次。
- 跨期相关性是观察数据的代入估计。有时后期风险集的组间分配变化很大，前期重叠方差会使相关矩阵实质上非半正定，接口在此情形报告错误。 [基于计划入组及风险率的 MaxCombo](group-sequential-maxcombo.md) · [单期观察数据方法](maxcombo-test.md)

## 本地对照

五组人造受试者数据覆盖错峰入组、左右方向、改变活跃权重、延迟风险进入、分层、固定或预算界值及绑定无效停止。独立 R 参考用 `survival::survfit` 及风险集计数构建矩阵，再通过 `mvtnorm` 积分求界值。另对两组数据直接调用 `maxcombo` 1.0 的公开统计量和序贯界值，并记录传入该公开方法的相关矩阵。 [R 验证脚本](../../validation/maxcombo_sequential/oracle.R) · [人工数据](../../validation/maxcombo_sequential/cases.json)

`maxcombo` 1.0 的后续分析用 Monte Carlo 估计条件越界概率。R 例中第一期条件预算为 0.18，第二期为 0.09，Python 的对应无条件第二期预算为 0.0738。R 推出的第二期界值在独立联合积分下给出条件概率约 0.09040、无条件概率约 0.07413。保存的 R 参考使用固定的 250,000 次模拟。

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_MAXCOMBO_REFERENCE_LIB="$PWD/.r-lib/maxcombo-reference" \
  BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_maxcombo_sequential.py
```
