# G-rho 检验的数据表和公式接口

`survdiff_formula` 从映射或可按列名读取的数据表提取时间、事件、分组和分层，调用仓库已有的 G-rho 检验。返回结果同时列出实际使用及因缺失剔除的零基行号。 [R survival 手册](https://search.r-project.org/CRAN/refmans/survival/html/survdiff.html) · [数组接口和计算方法](survdiff.md)

```python
from biomed_parity.survival_formula import survdiff_formula

records = {
    "weeks": [1, 2, 4, 5, 1, 3, 4, 6],
    "event": [1, 1, 0, 1, 1, 0, 1, 0],
    "arm": ["control", "treated"] * 4,
    "site": ["north"] * 4 + ["south"] * 4,
}
fit = survdiff_formula("Surv(weeks, event) ~ arm + strata(site)", records)
print(fit.result.statistic, fit.result.pvalue)
```

- `Surv(time, event)` 接受逻辑值和数值事件编码。依据完整事件列判断 `1/2` 编码，再应用 `subset`。`Surv(time)` 将每行作为事件。也支持 `time=`、`event=` 和 `type="right"`，列名可用反引号括起。
- 普通右侧列用 `+` 连接，联合组合确定组。可以同时写多个 `strata(...)` 或在同一个 `strata` 内用逗号分列。`shortlabel` 控制标签是否包含列名，`na.group=TRUE` 在该项中把缺失值保留为单独水平。`levels` 或数据表的分类列可指定顺序。普通字符列按 Python 字符顺序排列，依赖 R 区域排序的报告可显式传入 `levels`。 [R 分层规则](https://search.r-project.org/CRAN/refmans/survival/html/strata.html)
- `.` 展开为数据表中未被生存响应引用的列，`-` 去掉指定分组项。`0` 和 `1` 的截距标记均可用于公式，也支持括号、交叉、嵌套和幂展开后留下单独的组项。可用多个普通列做联合分组，或预先生成一列交互分组值。
- 被减去的项仍参与 R 模型数据表的缺失筛选。有其他分层项时，减去的 `strata` 项也会随其他分层项一起保留在分层键内。核验行筛选可查看返回的 `used_rows` 和 `omitted_rows`。 [R G-rho 公式](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/survdiff.html)
- `offset(probability)` 单独使用，检验给定各对象随访时点的预期生存概率。`subset` 接受布尔掩码、零基整数行号和逻辑表达式。逻辑表达式筛选结果为真值的行。`missing="raise"` 可要求所有入选行有效。
- 时间、事件、普通组、`strata` 和 `offset` 均可使用逐行表达式。支持算术、比较、逻辑 `&`、`|`、`!`，及 `I`、`log`、`log1p`、`exp`、`sqrt`、`round`、`is.na`、`ifelse` 等函数。`I(...)` 内按算术处理符号。 [R 模型公式](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/formula.html)
- 分组和分层支持 `factor`、`as.factor`、`ordered` 和 `as.ordered`。`levels=c(...)` 定义分组顺序，`labels=c(...)` 可重命名或合并组。`exclude=NULL` 可将缺失值作为一个水平保留。 [R 因子参数](https://stat.ethz.ch/R-manual/R-devel/library/base/html/factor.html)
- `cut` 可按临床阈值或指定的等宽区间数对数值分组。`right` 决定区间闭合方向，`include.lowest` 可纳入另一侧边界。`labels` 可命名或合并区间，`labels=FALSE` 可在子集表达式中使用从 1 起算的分段编号。区间之外和输入缺失的值按缺失处理。 [R 数值分段](https://stat.ethz.ch/R-manual/R-devel/library/base/html/cut.html)
- [数值秩](https://stat.ethz.ch/R-manual/R-devel/library/base/html/rank.html)支持平均、最小、最大、按原顺序或逆序打破并列。默认把缺失值按原顺序排到末尾，`na.last=FALSE` 排在开头，`na.last="keep"` 保留缺失标记。不支持随机打破并列或缩短数据长度的 `na.last=NA`。
- [单列标准化](https://stat.ethz.ch/R-manual/R-devel/library/base/html/scale.html)默认忽略缺失值计算均值和样本标准差。`scale(x, center=FALSE)` 用平方和除以有效样本量减一后开方，分母至少为 1。也可以指定中心和尺度数值。返回一维结果，不附带矩阵属性。
- 分组、分层和筛选可使用 `mean`（含截尾比例 `trim`）、`median`、样本标准差 `sd` 和 [R 的九种分位数算法](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/quantile.html)。例如 `cut(age, quantile(age, na.rm=TRUE), include.lowest=TRUE)` 默认按第 7 型四分位数分组。分位点重合时需改用不同断点。公式中的汇总在应用子集和删除缺失行之前计算。若希望按某一子集的分布确定界值，请先筛选数据再传入函数。分位数仅返回数值，未保留百分比名称。
- `%in%` 可按 `c(...)` 或其他向量限定纳入名单。例如 `subset="site %in% c('north', 'south')"`。名单可以显式包含 `NA`。Python 的 `None` 和显式掩码表示 R 的 `NA`，浮点 `np.nan` 表示 `NaN`。两者在数值集合中独立匹配。`is.na` 同时识别两者，`is.nan` 只识别后者。可用 `is.finite` 和 `is.infinite` 筛选有限值和无穷值。如果数据读入时已把两种缺失都转换成浮点 NaN，则无法恢复原始区别。 [R 匹配语义](https://stat.ethz.ch/R-manual/R-devel/library/base/html/match.html) · [R 运算优先级](https://stat.ethz.ch/R-manual/R-devel/library/base/html/Syntax.html)
- `Surv(pmin(t, 60), event == 1 & t <= 60)` 将随访截到 60，并把之后发生的事件视作截止时仍未发生。若截止前全无事件，统计量为零，p 值为 NaN。`pmin` 和 `pmax` 支持数值向量、常量和 `na.rm=TRUE`。忽略缺失的规则可能改变纳入记录，应在分析前明确指定。
- 数值变换另支持 `trunc`、`expm1` 及标准逻辑分布的 `qlogis`。
- 单样本参考概率可用 `pexp`、`pgamma`、`pweibull`、`pnorm`、`plnorm` 和 `plogis`。例如 `Surv(t, event) ~ offset(pweibull(t, shape=1.7, scale=4, lower.tail=FALSE))` 使用观察时点的生存概率。分布参数可为标量或与记录对齐的数值列，`lower.tail` 和 `log.p` 需要单个逻辑值。
- Gamma 参考曲线可写为 `Surv(t, event) ~ offset(pgamma(t, shape=1.5, scale=20, lower.tail=FALSE))`。第三个位置参数为 `rate`，等价写法为 `rate=0.05`。同时提供两个互为倒数的标量会发出警告，不一致则报错。按对数尾概率筛选时直接用 `log.p=TRUE`，以免先算极小概率再取对数时丢失信息。
- 对数尾概率可用于极端值筛选。传给 `offset` 前应转回概率尺度。若生存概率下溢为零，期望事件数为正无穷，正指数加权的统计量仍可能有限。
- 数值序列可用于子集和断点。例如 `visit %in% 3:9` 包含第 3 到第 9 次访视，`cut(weeks, breaks=3 * 0:4)` 使用 0、3、6、9、12 五个断点。支持递减序列。

```python
fit = survdiff_formula(
    "Surv(log1p(weeks), event == 1) ~ arm + strata(site)",
    records,
    subset="weeks >= 1 & !is.na(arm)",
)
```

## 用户定义的逐行函数

通过 `functions` 将公式中的函数名映射到 Python 可调用对象。函数接受 NumPy 掩码数组，支持位置参数和命名参数。函数可保留输入缺失掩码，也可显式补齐缺失值。作为响应、分组、分层、偏移或子集使用的结果应与数据行对齐。

```python
import numpy as np

fit = survdiff_formula(
    "Surv(adjusted(weeks, add=.5), event) ~ arm + strata(site)",
    records,
    functions={"adjusted": lambda weeks, add: np.log1p(weeks + add)},
)
```

分层摘要 `fit.strata_table` 保留单个 `strata(...)` 在筛选前已定义且筛选后计数为零的层。`fit.result.strata` 与检验矩阵的列对齐，列出实际参与计算的层。 [R 参考实现](https://github.com/therneau/survival/blob/master/R/survdiff.R)

R 4.5.3、survival 3.8-6 的公开函数验证了 [81 组公式](../../validation/survival_formula/cases.json)，涵盖命名和转换后的响应、逻辑子集、组合分组、因子重编码、公式项展开与删除、多列分层、反引号、`1/2` 状态编码和单样本概率偏移。数值分段对照核对了未排序与无穷断点、边界、合并标签、等宽区间及按编号筛选。集合对照核对了字符和数值、缺失、空集合、复合条件及序列、乘法与否定的优先顺序。两套 Python 环境各通过 148 项生存、有序公式、竞争风险与目录检查。 [R 对照脚本](../../validation/survival_formula/oracle.R)
