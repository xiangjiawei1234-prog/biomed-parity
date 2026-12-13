# 人群死亡率表与预期生存

`PopulationMortality` 从分段常数死亡率计算个体累计风险、瞬时风险率和预期生存。可以输入年龄与历年的率表，也可以直接提供每个个体在随访中的率路径。年龄和历年同时随随访推进，分层在随访中保持固定。可用于生成相对生存回归的背景死亡率，以及标准化分析中的人群预期生存。 [survival::survexp 手册](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/survexp.html)

```python
from biomed_parity.population_mortality import PopulationMortality

mortality = PopulationMortality.from_table(
    age_breakpoints=[40, 60],
    calendar_breakpoints=[2010, 2020, 2030],
    hazards=[[0.003, 0.0025, 0.002], [0.018, 0.015, 0.012]],
    age=[58, 64, 46],
    calendar_time=[2018, 2021, 2025],
)

forecast = mortality.evaluate([0, 2, 5, 10])
print(forecast.survival)
print(forecast.survival.mean(axis=-1))  # Ederer 队列预期生存

background = mortality.background_hazard(
    left=[2.0, 1.0, 4.0],
    right=[2.0, 3.0, float("inf")],
    entry=[0.0, 1.5, 1.0],
)
print(background)
```

## 输入和估计

- 率表的每个轴给出各格的下边界。数组按年龄、历年、可选分层排序。分层用从零开始的整数下标。随访时点、年龄格距及历年格距使用同一时间单位，死亡率按该单位给出。用日死亡率时，年龄也换算成日，历年坐标使用同一原点以来的日数。
- 随访从给定年龄和历年开始。遇到任意一个轴的边界时，移入新率格，两轴同时跨档时共同更新。率表的首尾格延伸到该轴观测范围之外。可直接传入共同或逐人的随访分段点和各段风险率，以使用其他人口分层以及已经算好的率路径。
- 每条路径按各时段的经过时间乘以该段风险率，累加为背景累计风险 \(H^*(t)\)。预期生存为 \(\exp[-H^*(t)]\)。在边界处返回新时段的瞬时率。输出的最后一轴为个体，前面的轴保留所给随访时点形状。
- `background_hazard` 的输入按率路径的个体顺序对齐。精确事件返回事件时点的背景风险率，有限宽度的事件区间返回存活至该区间下界条件下的背景死亡概率，若下界早于入组，则从入组算起。右删失行返回缺失值。该向量可供 Royston–Parmar 相对生存拟合使用。 [相对生存拟合](royston-parmar-relative.md)
- 无删失的 Ederer 队列预测是各个体预期生存的算术均值。可对个体生存应用指定权重，或先用 `subset` 选择研究人群。R survival 3.8-6 的 `survexp` 对 Ederer 调用忽略权重，加权参考值由 R 的个体生存另行汇总。

## 按退出时间估计队列预期生存

```python
cohort = mortality.cohort([0, 2, 5, 10], followup=potential_followup, group=arm)
conditional = mortality.cohort([0, 2, 5, 10], followup=observed_followup,
                               group=arm, method="conditional")
```

- 不提供 `followup` 时用 Ederer 法，所有个体在每个时点均参与平均。
- 提供随访上限时默认用 Hakulinen 法。输入各人潜在随访时长，分段计算仍在随访者的区间末与区间初预期生存总和之比，再连乘。缺省时点取去重后的退出时间。
- 条件法输入实际随访时长，按退出和率变更时点分段，积分风险集中的平均死亡率。两种方法都使用人口率表。没有输入观察到的事件标记，输出不能用作观察生存率。
- `survival` 和 `at_risk` 的行是请求时点，列对应 `groups` 中排序后的组标签。零随访者不计入风险集，在正时点退出者计入该时点。按 R 的约定，某组风险集变空后，Hakulinen 返回零，条件法延续末次结果。解读前请检查该组风险人数。[survexp 方法说明](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/survexp.html)

## 美国生命表的出生年份校正

`PopulationMortality.from_table(..., us_year_intervals=1)` 对应 `survival` 的第四类历年轴。年龄和随访均用天，历年及其格点用自 1970 年 1 月 1 日以来的天数。先用历年减年龄确定出生年份，再以该年 1 月 1 日加年龄作为入组历年坐标。例见[本地公开生命表对照](../../validation/population_mortality/us-public.R)。使用 `survexp.us` 时先把原表的年龄、性别、历年轴重排成年龄、历年、性别。

旧式率表将 `us_year_intervals` 设为原表历年轴的 `factor`，例如 2 或 4。按相邻年率的线性组合生成分段常数率。为复现 survival 3.8-6，最后一个插值下界后直接取末列率，分段数以该版 [pystep](https://github.com/therneau/survival/blob/master/src/pystep.c) 的索引规则为准。旧式因子须不超过年列数，细分后的日界点应互异。普通率表省略此参数，保留原始时间坐标。

## 本地验证

两个合成率表覆盖 10 个个体和 128 个逐人逐时点组合，含年龄和历年同时跨格、日期轴、两侧外推及零死亡率尾部。与 R 4.5.3、survival 3.8-6 的公开 `survexp` 核对累计风险、生存、瞬时率、Ederer 队列生存及回归背景值。所有有限比较的最大绝对差低于 `4e-15`。 [输入](../../validation/population_mortality/cases.json) · [R 参考脚本](../../validation/population_mortality/oracle.R) · [参考输出](../../validation/population_mortality/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  python -m pytest -q -W error tests/test_population_mortality.py
```

美国历年轴另用五个合成个体核对三种编码的 165 个累计风险值。实时测试再读取本地 `survival::survexp.us`，覆盖两个性别、闰日、跨年和两侧外推的 42 个值。公开生命表只在测试时读入。[合成表脚本](../../validation/population_mortality/us-calendar.R)
