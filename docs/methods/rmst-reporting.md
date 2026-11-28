# 两组限制平均生存时间的文本报告

`biomed_parity.rmst_reporting.format_rmst2` 把 `rmst2` 的拟合结果转为纯文本，可写入分析日志或报告。未调整结果按比较组和参照组的顺序显示 RMST、RMTL 和三个组间对比。协变量调整结果先显示组间对比，再显示三个模型的系数、标准误、检验量、P 值和置信区间，比值模型还显示指数化系数。 [分析方法](rmst2.md) · [survRM2 手册](https://search.r-project.org/CRAN/refmans/survRM2/html/rmst2.html)

```python
from biomed_parity.rmst import rmst2
from biomed_parity.rmst_reporting import format_rmst2

result = rmst2(
    [1, 2, 4, 6, 1, 3, 5, 7],
    [1, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 1, 1, 1, 1],
    tau=5,
)
print(format_rmst2(result, digits=3, tau_was_supplied=True))
```

`digits` 控制十进制舍入，拟合结果仍保留原精度。置信区间列头沿用 R 的整数百分数格式，精确水平可从 `1 - result.alpha` 获得。`tau_was_supplied` 用于标明显式或自动截断时间，省略时仅打印所用时间。调整模型可用 `covariate_names` 按输入顺序给协变量命名；默认名称为单列的 `covariates` 或多列的 `x1`、`x2` 等。

本地参照为 R 4.5.3 和 survRM2 1.0-4 的 `print.rmst2` 实际输出。18 份报告逐行核对章节标题、列名、行名和舍入后的数值，覆盖默认及指定截断、未调整及协变量调整、四种精度、定制列名，以及零时点、无穷和 `NaN`。比较允许 R 与 Python 的空格对齐及尾随零不同。 [R 对照脚本](../../validation/rmst_reporting/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_rmst_reporting.py
```
