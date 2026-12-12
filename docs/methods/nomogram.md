# 临床预测模型的列线图分值

`biomed_parity.nomogram.nomogram` 从已有模型系数与设计函数生成可绘制的列线图数据，包含各条预测变量轴、线性预测轴、一个或多个结局轴以及分值换算。支持分类变量、非线性样条和按交互变量取值拆分的多条轴。 [rms::nomogram](https://search.r-project.org/CRAN/refmans/rms/html/nomogram.html)

```python
import numpy as np
from scipy.special import expit
from biomed_parity.nomogram import NomogramTerm, nomogram
from biomed_parity.rms_prediction import datadist

distribution = datadist({"age": [30, 40, 50, 60], "arm": ["A", "B", "A", "B"]})

def design(grid):
    age = grid["age"]
    arm_b = grid["arm"] == "B"
    return np.column_stack((np.ones(len(age)), age, arm_b, age * arm_b))

scale = nomogram(
    distribution, {"age": NomogramTerm([1, 2, 3], [30, 40, 50, 60], by={"arm": None})},
    design, [-4.1, 0.07, 0.55, -0.015], outcomes={"风险": (expit, [-2, -1, 0, 1])},
)
print(scale.predictor_axes, scale.outcome_axes)
```

每个 `NomogramTerm` 指定构成一个打分项的系数列。设计列从零起算。除截距之外，每一列由一个打分项使用。将相关的主效应和交互项列放入同一个打分项，使用 `by` 为该预测变量生成各个限定水平的轴。名义因子的水平默认来自 `datadist`，连续交互变量需提供显式水平。可通过 `intercept_column=None` 表示无截距模型，通过 `linear_offset` 传入已知的线性偏移。

同一打分项的所有条件轴共用最小效应。将每个效应减去该最小值，再用全模型中跨度最大的打分项确定统一的点数尺度。选择每个打分项中适用的一条轴并合计点数，`to_linear_predictor` 可将总点数换回模型预测尺度。`outcomes` 中的变换接受线性预测轴上的数值，并逐个返回结局轴刻度标签。

可显式提供各变量和线性预测的刻度，以对齐既有 R 图。默认连续轴在已观测范围内均匀取点。设 `tick_rule="rms"` 可自动生成接近 `n_ticks` 个间隔的十进制刻度，并返回 `total_ticks`。传入 `observed_linear_predictor=` 可按原拟合样本的预测值范围计算线性轴。自动结局轴先对变换后的范围选刻度，再按 1,000 个线性预测点逆插值。也可给结局轴指定线性预测刻度。 [R pretty 刻度](https://stat.ethz.ch/R-manual/R-devel/library/base/html/pretty.html) · [rms::nomogram](https://search.r-project.org/CRAN/refmans/rms/html/nomogram.html)

本地用 R 4.5.3 和 rms 8.2-1 核对加性样条 OLS 和因子交互 logistic 两类模型。每类分别核对显式与自动刻度，验证各轴效应和分值、共同零点、比例、指数及反 logit 结局刻度与合计分值。另用 10 组区间核对 `pretty` 刻度，涵盖跨零、单值、近常数和大数值范围。 [R 验证脚本](../../validation/nomogram/oracle.R)

## 绘图

安装 `biomed-parity[plot]` 后可用 Matplotlib 绘制。预测变量轴共用单项分值尺度，总分、线性预测和结局轴共用累积分值尺度。密集刻度保留定位线，并在可用位置显示标签。可提供现有 Matplotlib 轴、显示标签和是否显示线性预测轴的选项。 [R 参考轴与刻度](../../validation/nomogram/expected.json)

```python
from biomed_parity.nomogram_plot import plot_nomogram

figure, axes = plot_nomogram(scale, predictor_labels={"age": "Age", "arm": "Arm"})
figure.savefig("nomogram.pdf", bbox_inches="tight")
```

## 分页绘图

```python
from biomed_parity.nomogram_plot import plot_nomogram_pages

pages = plot_nomogram_pages(score, naxes=5, total_sep_page=True)
for index, (figure, ax) in enumerate(pages, 1):
    figure.savefig(f"nomogram-{index}.pdf", bbox_inches="tight")
```

`naxes` 至少为 2，包含页首的分值轴。预测项跨页时重复分值轴。相同预测变量的后续交互行默认占 0.7 行，可用 `ia_space` 调整。`total_sep_page=True` 让总分另起一页。各页沿用完整图的分值换算和水平范围。[R 绘图坐标核对](../../validation/nomogram/oracle.R)

## 模型置信区间

向 `nomogram` 传入系数 `covariance=` 即可计算正态区间，`confidence_levels` 默认取 70% 和 90%。预测变量轴的区间以各刻度所在的完整设计行计算标准误，再换算为分值。线性轴的 `confidence_linear="representative"` 按最多十组的预测分布取组内均值与标准误中位数，`"all"` 保留逐行模型值。结果提供各级区间上下限，绘图可用 `show_confidence=False` 隐藏区间。R 对照涵盖 OLS 的代表性分组和 logistic 的逐行区间。分页、重采样区间和其他 `plot.nomogram` 图形选项仍待扩展。 [R 参考脚本](../../validation/nomogram/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_nomogram.py
```

## Bootstrap 百分位区间

给 `nomogram` 传入 `bootstrap_coefficients=draws`，每行是一次重采样后重新拟合的完整系数向量，列顺序与原始系数一致。至少需要两次有效拟合。不要同时传入 `covariance`。各次拟合应复用同一设计编码、因子水平和样条结点。

图上的零点与每单位分值保持原拟合的尺度。每个预测轴刻度使用完整设计行，把每次重拟合相对原拟合的线性预测差换成分值，加在原刻度分值上。上下限是这些分值的等尾经验分位数，标准误是样本标准差。区间可以超出原分值轴的两端。`confidence_linear="representative"` 先按原始线性预测分组，各次重采样分别取组内平均预测，再求组均值的区间。

这是对已有列线图的逐点不确定性分析。没有重新选择每次拟合的最大分值项或重绘零点。R 对照使用 `rms::bootcov` 在样条线性模型和含因子交互的 logistic 模型上分别生成 59 组系数，用 `predict(type="x")` 和 `quantile` 独立计算上下限。[R 对照计算](../../validation/nomogram/oracle.R)
