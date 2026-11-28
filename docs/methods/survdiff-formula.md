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

- `Surv(time, event)` 接受逻辑值和数值事件编码。依据完整事件列判断 `1/2` 编码，再应用 `subset`。`Surv(time)` 将每行作为事件。主入口使用右删失时间，列名也可用反引号括起。
- 普通右侧列用 `+` 连接，联合组合确定组。可以同时写多个 `strata(...)` 或在同一个 `strata` 内用逗号分列。`shortlabel` 控制标签是否包含列名，`na.group=TRUE` 在该项中把缺失值保留为单独水平。`levels` 或数据表的分类列可指定顺序。普通字符列按 Python 字符顺序排列，依赖 R 区域排序的报告可显式传入 `levels`。 [R 分层规则](https://search.r-project.org/CRAN/refmans/survival/html/strata.html)
- `offset(probability)` 单独使用，检验给定各对象随访时点的预期生存概率。`subset` 接受布尔掩码或零基整数行号。`missing="raise"` 可要求所有入选行有效。公式只引用命名列，复杂转换可在传入数据表前完成。

R 4.5.3、survival 3.8-6 的公开函数验证了 7 组公式。其中包括排序因子、组合分组、两种多列分层写法、保留缺失层、反引号列名、`1/2` 事件编码、子集和单样本概率偏移。对照组和层的标签及顺序、行号、样本量、观测和期望事件、协方差、卡方和 P 值。原数组接口与公式入口合计通过 41 项测试，最低依赖环境通过 10 项公式专项测试。 [R 对照脚本](../../validation/survival_formula/oracle.R)
