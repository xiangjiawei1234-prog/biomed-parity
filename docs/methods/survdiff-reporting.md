# 生存曲线差异检验的文本报告

`format_survdiff` 将 `survdiff`、`survdiff_one_sample` 或 `survdiff_formula` 的结果整理为纯文本。分组报告按组汇总各层的加权观测和期望事件数，显示样本量、`(O-E)^2/E`、`(O-E)^2/V` 及总体卡方检验。公式结果带有模型样本量和缺失行数。`digits` 默认为 3，控制有效数字与定点或科学记数法的选择。 [公式接口及计算](survdiff.md) · [R 生存曲线差异检验手册](https://search.r-project.org/CRAN/refmans/survival/html/survdiff.html)

```python
from biomed_parity.survival_formula import survdiff_formula
from biomed_parity.survival_reporting import format_survdiff

fit = survdiff_formula("Surv(time, event) ~ group", {
    "time": [1, 2, 3, 4, 5, 6],
    "event": [1, 1, 0, 1, 0, 0],
    "group": ["A", "B", "A", "B", "A", "B"],
})
print(format_survdiff(fit))
```

单样本报告显示 `Observed`、`Expected`、`Z` 和 `p`。按 R `print.survdiff` 的显示约定，`Z` 使用原始期望减观测的符号和加权卡方统计量的平方根。对非零 `rho`，这个符号可能与加权得分的符号不同。结果对象保留了加权方差，`rho=0` 时方差等于期望累计风险，非零时按每人的生存概率计算 \(\sum_i (1-p_i^{2\rho})/(2\rho)\)。

在 R 4.5.3、survival 3.8-6 上对照了 10 组实际 `print.survdiff` 输出，覆盖公式遗漏、分层加权、多组、零期望、无事件、很小的 p 值以及单样本的符号和非有限值。对照取数值报告主体，去除 R 的调用表达式和行尾空格。 [R 对照脚本](../../validation/survival_reporting/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_survival_reporting.py
```
