# pROC 曲线绘图坐标

`roc_plot_data` 为二分类 ROC 准备绘图坐标。可直接传入二分类标签和数值评分，也可传入 `smooth_roc` 或 `smooth_parametric_roc` 的结果。返回的每行坐标依次是特异度、灵敏度，沿用输入曲线的比例或百分比尺度。经验曲线默认按两类评分的中位数确定方向，可用 `direction` 指定。 [pROC 绘图手册](https://search.r-project.org/CRAN/refmans/pROC/html/plot.roc.html)

```python
from biomed_parity.roc_plot import roc_plot_data

geometry = roc_plot_data(
    [0, 0, 0, 1, 1, 1], [0.1, 0.4, 0.6, 0.4, 0.8, 0.9],
    partial_auc=(0.4, 1.0), cutoffs="best", legacy_axes=True,
)
curve_x, curve_y = geometry.curve.T
tick_values = geometry.x_tick_values([1.0, 0.5, 0.0])
```

- `curve` 沿用 R 绘图时的排序，特异度升序、灵敏度降序，保留并列坐标。横轴范围 `xlim` 从最大特异度降到零。`legacy_axes=True` 显示 `1 - Specificity` 或 `100 - Specificity`，`x_tick_values` 把调用者选定的刻度位置转换成显示值。两种标签共用相同绘图坐标。
- `identity` 包含无区分能力对角线的两个端点。`auc_polygon` 和 `max_auc_polygon` 分别给出曲线下阴影和最大可能面积的顶点。指定 `partial_auc` 后按 `focus` 限定特异度或灵敏度区间，缺少端点时沿折线插值。端点可按任意顺序给出，沿用当前曲线的比例或百分比尺度。
- `markers` 和 `thresholds` 对应已选标记。经验曲线支持 `cutoffs="all"`、`"local maximas"`、`"best"` 或指定数值阈值，`True` 等价于 `"best"`。最优点可用 Youden 或加权左上角距离准则。平滑曲线支持最优标记，阈值用 `NaN` 表示。[阈值与最佳点](roc-thresholds.md)

本地使用 R 4.5.3 和 pROC 1.19.1 对照 12 组调用。参考脚本捕获安装版本的 `plot.roc` 传递给图形函数的实参。覆盖两种评分方向和横轴标签、经验曲线的并列、二正态及参数密度曲线、给定密度表、两种部分面积方向、零宽区间、面积顶点和阈值标记。曲线与面积顶点的最大绝对差为 `5.69e-14`。主环境和最低依赖环境各通过 14 项测试。适配器由调用者选择绘图库、刻度位置、样式和置信区间图层。 [R 对照脚本](../../validation/roc_plot/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_roc_plot.py
```
