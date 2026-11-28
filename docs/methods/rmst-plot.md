# 绘制两臂 RMST 与 RMTL

`biomed_parity.rmst_plot.plot_rmst2` 使用 Matplotlib 绘制已拟合的两臂 Kaplan–Meier 曲线。面板按臂 1、臂 0 排列，并标出各臂的 RMST。两种填色分别表示从 0 到 `tau` 的 RMST 和 RMTL 面积。默认两臂使用相同的时间和生存概率范围。 [数值接口](rmst-curves.md) · [R 绘图手册](https://search.r-project.org/CRAN/refmans/survRM2/html/plot.rmst2.html)

```python
from biomed_parity.rmst_curves import rmst_curve_data
from biomed_parity.rmst_plot import plot_rmst2

curves = rmst_curve_data(
    [1, 2, 4, 6, 1, 3, 5, 7],
    [1, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 1, 1, 1, 1],
    tau=5,
    pointwise_confidence_level=0.95,
)
figure, (intervention, control) = plot_rmst2(
    curves, arm_labels=("Intervention", "Control"), xlabel="Months", show_tau=True,
)
figure.savefig("rmst.svg")
```

- `axes` 接受同一张图中的两张现有坐标轴，仍按臂 1、臂 0 排列。也可通过轴标签、颜色和范围参数设置显示。默认创建共享坐标范围的双面板，返回图和两张坐标轴，可继续组合或保存。
- `show_tau=True` 加上截断时间的参考线。若计算曲线时指定了 `pointwise_confidence_level`，绘图默认叠加 Kaplan–Meier 逐点区间，可用 `show_confidence=False` 隐藏。RMST 和 RMTL 各自的估计区间仍在 `curves.summary`。
- 绘图需要 Matplotlib 3.8 或以上版本，调用绘图函数时加载该库。已有的 NumPy 和 SciPy 数值接口可单独使用。

14 组测试直接核对 Matplotlib 阶梯线和填色顶点与 R `plot.rmst2()` 的输出，覆盖 28 条臂曲线、并列时间、零截断和生存降至零等输入。另在无图形桌面的环境测试现有轴、坐标范围、颜色、参考线及 SVG 导出。绘图验证使用了 Matplotlib 3.11.2，以及最低数值依赖环境中的 Matplotlib 3.8.4 与 pyparsing 3.1.4。Matplotlib 3.8.4 配合 pyparsing 3.3 会在加载时发出弃用警告。 [R 对照脚本](../../validation/rmst_curves/oracle.R)

```sh
MPLBACKEND=Agg R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_rmst_plot.py
```
