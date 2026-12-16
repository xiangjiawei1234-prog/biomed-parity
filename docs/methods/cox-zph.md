# Cox 比例风险假设检验

`cox_zph` 对应 [survival::cox.zph](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/cox.zph.html) 的普通 Cox 模型分支。用于检查协变量效应随时间变化的证据。检验表和残差曲线应结合解释，较大的 P 值不能证明效应恒定。

```python
from biomed_parity.cox_zph import cox_zph

fit = cox_zph(
    time, event, design, strata=site, ties="efron", transform="km",
    terms={"age": [0], "stage": [1, 2]},
)
for label, (stat, df, p) in zip(fit.labels, fit.table):
    print(label, stat, df, p)
```

## 输入和输出

- 设计矩阵不含截距，分类变量提前编码。每个模型项映射到一组从零开始的列号，所有列须各出现一次。省略 `terms` 时逐列检验。
- 事件取 1，右删失取 0。设置 `entry` 时使用左开右闭风险区间。允许正病例权重、分层、固定偏移、Efron 与 Breslow 并列处理。输入应先统一处理缺失。默认合并近似并列时间，可用 `timefix=False` 关闭。
- 默认用相对对数似然变化阈值 `eps=1e-9` 重新拟合。已有相同数据、列顺序、权重和风险集上的拟合结果时可传 `coefficients`，直接计算诊断量。
- `table` 顺序为卡方、自由度、右尾概率。`singledf=True` 将多列项投影为单自由度检验，全局行保持原维度。`global_test=False` 省略全局行。
- `rows` 是事件在输入中的零基行号，与 `time`、`transformed`、`strata` 和 `residuals` 对齐。多列项按拟合系数合成，参考值为 1，单列项参考值为其系数。`variance` 是缩放残差使用的平均信息矩阵的逆。

## 计算与验证

默认变换是合并各层、未加权的事件时点左极限累计失败概率。还支持 `rank`、`log`、`identity` 和输入退出时间向量的自定义函数。中心化减去事件行变换值的均值。对每个时点的风险集信息矩阵分别乘以 1、中心化时间、中心化时间平方，累加得到基线系数与时间交互项的分块信息矩阵。检验时保留所有基线系数，逐项选择交互块，使用完整得分检验。缩放时按各列共同有效的事件数计算平均信息，在相应层内恒定的单列协变量残差置为缺失。

[9 组 R 对照](../../validation/cox_zph/oracle.R)同时使用重新拟合和给定系数两条路径，核对检验表、时间轴、分层、缩放残差和方差。覆盖有并列的延迟入组、权重和偏移、结构性缺失、多列项、单自由度选项及不同收敛阈值。[另 5 组](../../validation/cox_zph/aliases.R)在零系数信息矩阵上按输入顺序检查主元，核对常量、重复、平移和多列项的部分冗余。剔除的系数在输出原位置保留 NaN，对应模型项按有效列重新计数。传入系数时须在这些位置标记 NaN。接近秩亏时列缩放可能影响主元判断。未覆盖精确并列似然、惩罚项、随机效应或随时间变化系数的拟合。

## 诊断曲线

`fit.curve("age", df=4, points=40)` 返回四列，依次为横坐标、平滑系数、上界、下界。拟合自然三次样条时，预测网格与事件时间共同决定内部节点，随后仅用有效的事件残差拟合。上下界是平滑值加减两倍标准误，并非同时置信带。对数变换返回原始时间坐标，其他变换返回变换后的坐标。缺少足够的独立事件时点时抛出异常。

安装可选绘图依赖后，`fit.plot("age", hr=True)` 可在对数纵轴上绘制指数化曲线。可用 `se=False` 隐藏上下界、`residuals=False` 隐藏散点，也可传入 Matplotlib 的 `ax`。对应的 R 对照直接使用 `plot.cox.zph(plot=FALSE)` 返回的曲线。非线性时间变换的横轴标注使用实际变换值，未仿制 R 的原时间刻度插值。
