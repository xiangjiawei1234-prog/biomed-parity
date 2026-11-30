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
- 时间、事件、普通组、`strata` 和 `offset` 均可使用逐行表达式。支持算术、比较、逻辑 `&`、`|`、`!`，及 `I`、`log`、`log1p`、`exp`、`sqrt`、`round`、`is.na`、`ifelse` 等函数。`I(...)` 内按算术处理符号。用户函数可先生成数据列。 [R 模型公式](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/formula.html)
- 分组和分层支持 `factor`、`as.factor`、`ordered` 和 `as.ordered`。`levels=c(...)` 定义分组顺序，`labels=c(...)` 可重命名或合并组。`exclude=NULL` 可将缺失值作为一个水平保留。 [R 因子参数](https://stat.ethz.ch/R-manual/R-devel/library/base/html/factor.html)

```python
fit = survdiff_formula(
    "Surv(log1p(weeks), event == 1) ~ arm + strata(site)",
    records,
    subset="weeks >= 1 & !is.na(arm)",
)
```

R 4.5.3、survival 3.8-6 的公开函数验证了 27 组公式，涵盖命名和转换后的响应、逻辑子集、组合分组、因子重编码、公式项展开与删除、多列分层、反引号、`1/2` 状态编码和单样本概率偏移。对照实际组和层的标签及顺序、行号、样本量、观测和期望事件、协方差、卡方和 P 值。数组入口、公式和报表在主环境和最低依赖环境各通过 76 项测试。 [R 对照脚本](../../validation/survival_formula/oracle.R)
