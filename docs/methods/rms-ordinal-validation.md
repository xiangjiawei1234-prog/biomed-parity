# 有序结局的内部验证

`validate_ordinal` 对照 `rms::validate.orm` 的精确结局路径。可用 logistic、probit、loglog、cloglog 和 cauchit 链接。输入设计省略截距。结局默认按标签排序，非自然顺序的类别应明确给出 `levels`。

```python
from biomed_parity.rms_ordinal_validation import validate_ordinal

result = validate_ordinal(
    x, severity, levels=["轻", "中", "重"], family="probit",
    terms={"年龄": [0], "治疗": [1, 2], "指标": [3]},
    cluster=site, n_resamples=200, seed=4398,
)
for name, value in zip(result.validation.metric_names, result.validation.corrected):
    print(name, value)
```

不传 `terms` 时保留所有预测项。传入后，原始样本与每轮重抽样都独立拟合完整模型，以斜率的联合协方差进行[分组向后筛选](rms-fastbw.md)，再按保留列重新拟合。阈值截距不参加筛选。`original_selection` 为原始筛选路径，`bootstrap_kept` 的行对应成功的重抽样，列按 `term_names` 排列。

`cluster` 表示整群重抽样单位。它不改变条件分布模型。若给定 `bootstrap_indices`，每行用零基位置指定一次抽样。有簇时位置对应排序后的唯一簇标签。每次携带整簇的全部记录，保留重复抽到的簇。默认测试阶段在原始队列上用该轮线性预测值作为单一协变量重新拟合，得到校准斜率和新的阈值截距。

| 字段 | 统计量 |
| --- | --- |
| rho | 预测分数和结局的 Spearman 相关 |
| Dxy | 结局不同的可比对中，一致与不一致对数之差除以可比对数 |
| R2 | 以空模型似然归一化的 Nagelkerke 决定系数 |
| Slope | 训练时为 1，测试时取重新估计的校准斜率 |
| g | 线性预测的 Gini 平均差 |
| pdm | 参考阈值处累积概率偏离 0.5 的平均绝对距离 |

`validation` 提供表观值、训练和测试均值、乐观偏差、校正值、区间和各指标有效次数。单轮拟合失败保留零基编号。仅剩阈值时校准斜率不可估计，该指标不计入有效次数。当前支持无权重的固定效应模型。

[本地 R 脚本](../../validation/rms_ordinal_validation/oracle.R) 采用 160 名合成受试者、四级结局、六组常规模型和每组 12 次抽样，另有四组覆盖[其他抽样方式](logistic-validation.md#重采样方法)。对照覆盖五种链接、逐行或整群抽样和重复筛选。强制删除全部斜率的特例在本地 rms 8.2-1 中未能返回验证表，另按零区分度、零 Gini 差和经验累积概率检验。


## 删失结局的内部验证

```python
result = validate_ordinal(x, lower, upper=upper, n_resamples=100, seed=113)
```

传入上下界时，每轮在抽中的记录上重新生成[有序支持区间](ordinal-censoring.md)。精确事件两端相同，右删失用正无穷上界，左删失用负无穷下界。测试阶段根据测试记录重建支持区间，默认使用原始队列。此时不传 `levels`。右删失使用开放端点。混合删失默认复现本地 rms 8.2-1 端点编码，可用 `censoring_convention="open"` 显式选择开放端点。

删失时不报告 rho。右删失 Dxy 用可比对归一化，较早发生事件的记录可与同一时刻仍在随访但被删失的记录比较。预测并列的对贡献零。实现通过按时间逆序累计预测排名计算，避免构造全部配对矩阵。混合左删失或区间删失时，Dxy 为缺失值，有效次数为零。R2 使用相同端点约定下的空模型似然。pdm 的参考阈值由精确事件的中位数确定。

[R 右删失与混合删失对照](../../validation/rms_ordinal_validation/censoring.R) 分别重放十次抽样，核对各指标的均值、校正值、90% 区间及有效次数。
