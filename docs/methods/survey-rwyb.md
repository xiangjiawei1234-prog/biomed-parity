# 多阶段 Rao–Wu–Yue–Beaumont 重复权重

`rwyb_bootstrap_design` 为任意数量的嵌套抽样阶段构造 Bootstrap 重复权重。每阶段可选简单随机放回或不放回（SRSWR、SRSWOR）、不等概率放回或不放回（PPSWR、PPSWOR）或 Poisson 抽样。例如，住户健康调查可把社区、住户和 Poisson 响应阶段放在同一设计中。已有首阶段 PPSWOR 和可选次阶段 SRSWOR 的调用也可继续使用 [双阶段接口](survey-pps-two-stage.md)。

~~~python
from biomed_parity.survey_rwyb import rwyb_bootstrap_design

design = rwyb_bootstrap_design(
    unit_ids=[[1, 1, 1], [1, 2, 1], [2, 1, 1], [2, 2, 1]],
    strata=[[0, 0, 0]] * 4,
    selection_probabilities=[
        [.4, .5, .84], [.4, .5, .78], [.6, .4, .72], [.6, .4, .9],
    ],
    sampling_methods=["PPSWOR", "SRSWOR", "Poisson"],
    replicates=500,
    seed=72,
)
estimate = design.mean([24.2, 25.1, 20.6, 21.8])
~~~

行对应最终观测，列按阶段排列。次级层和单位自动嵌套在上级单位内。单位内的条件概率必须相同，SRSWOR 还要求层内条件概率相同。放回设计中的 ID 标识每次实际抽取，同一总体单位多次抽到时需分别编码。放回设计输入该层抽取次数乘以单次抽取概率，其他设计输入条件入样概率。分析权重默认取各阶段输入值乘积的倒数，可显式传入调整后的权重。SRSWR 可在提供显式权重时省略概率，以 NaN 表示。 [Beaumont 和 Émond（2022）](https://doi.org/10.3390/stats5020019)

`sampling_methods` 可给出与单位矩阵同形的逐行阶段矩阵。每个条件抽样层内采用同一方法，同阶段其他层可采用不同方法。概率约定、局部权重生成和对子阶段的方差缩放均按所在层计算。原有的逐阶段方法向量仍适用于该阶段所有层。

每个非 Poisson 层有 $n$ 个抽样单位时，从实得单位中均匀有放回抽取 $n-1$ 次。PPSWOR 对非必入单位的因子总量做校正，使用一阶概率近似联合入样概率。Poisson 独立生成均值为 1、方差为 $1-\pi$ 的 Gamma 因子，必入单位因子恒为 1。只含一个非必入单位的层可在最后一个阶段保留，阶段因子为 1。Poisson 层可在任意阶段仅包含一个单位，并按该单位的入样概率抽取因子。

设 $D$ 是截至上一阶段的累计相对方差对角元素，下一阶段将初步因子围绕 1 的变化缩放 $\sqrt{(1-D)/(1+D)}$，各阶段因子相乘。默认 `convention="beaumont_emond"` 按论文式 (19) 处理放回抽样，含多个单位的放回阶段使累计 $D=1$，此后阶段的因子为 1。显式设定 `convention="svrep_0.9.2"` 时，PPSWR 按本地包的实现使用有限总体校正，并以之前各阶段输入概率的乘积作为 $1-D$。该兼容口径要求各阶段概率不超过 1，SRSWR 的零值须搭配显式权重。两种口径都将 Poisson 必入因子设为 1，并支持单次重复。本机 svrep 0.9.2 在所核查的两项边界分别给出零和下标错误。 [svrep 接口](https://search.r-project.org/CRAN/refmans/svrep/html/make_rwyb_bootstrap_weights.html)

`draws` 提供固定重抽样方案，外层每项是一轮重复，内层按阶段及层首次出现的顺序排列。非 Poisson 非单单位层传入 $n-1$ 个零基代表行索引。Poisson 层按非必入单位首次出现的顺序传入已生成的 Gamma 值。仅有必入单位的 Poisson 层和其他单单位层无需条目。返回的设计沿用 `1 / replicates` 方差比例与 `mse` 中心设置，并可直接用于 [重复权重推断](survey-replicates.md)。

本地 R 4.5.3、svrep 0.9.2 和 survey 4.5 共核对 33 次固定重复。场景包括真实 R 接口的三阶段 SRSWOR 设计、四阶段 PPSWOR/PPSWR/SRSWR/Poisson 混合设计、单单位 Poisson 层及论文式 (19) 的 PPSWR。因子最大绝对差为 `7.11e-15`，分析权重最大绝对差为 `2.14e-13`。同时核对总量、均值、调查域均值的重复估计、协方差、标准误和设计自由度。

另对照两个两阶段混合分层设计共 15 次固定重复，覆盖五种抽样方法及两种方差约定。R 分别生成每个局部抽样层的因子，再据父层方差组合。重复因子最大绝对差为 `8.00e-15`，均值和总量的协方差最大绝对差分别为 `7.78e-16` 和 `1.10e-11`。 [混合分层 R 对照](../../validation/survey_rwyb_mixed/oracle.R) · [参考输出](../../validation/survey_rwyb_mixed/expected.json)

~~~bash
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_survey_rwyb.py
~~~
