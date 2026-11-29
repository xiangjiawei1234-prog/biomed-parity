# 二元 logistic 惩罚强度的连续选择

`optimize_logistic_penalty` 在有限的非负区间内，使用与惩罚网格相同的二元 logistic 拟合和得分定义。可以最大化 AIC、BIC 或 AICc 的似然比得分，也可以反解指定的斜率有效自由度。实现接受原始权重、权重归一化、固定偏移量、分类变量组与自定义半正定惩罚矩阵。 [网格选择](rms-penalty.md) · [二元 logistic 拟合](rms-logistic.md)

```python
import numpy as np

from biomed_parity.rms_penalty_optimization import optimize_logistic_penalty

rng = np.random.default_rng(11)
x = rng.normal(size=(90, 4))
p = 1 / (1 + np.exp(0.17 - 0.8 * x[:, 0] - 0.5 * x[:, 2]))
y = rng.binomial(1, p)

selected = optimize_logistic_penalty(x, y, 2, bounds=(0, 200), criterion="aicc")
print(selected.penalty, selected.effective_df, selected.objective)

matched = optimize_logistic_penalty(
    x, y, {"simple": 1, "nonlinear": 2},
    term_types=["simple", "nonlinear", "simple", "nonlinear"],
    bounds={"simple": (0, 80), "nonlinear": (0, 100)},
    target_df=1.7,
)
print(matched.penalty, matched.effective_df)
```

- 标量初始惩罚控制全部斜率。命名初值可分别控制不同类型的斜率，类型和继承规则沿用网格接口。命名强度默认按输入次序保持非递减。通过 `complex_more=False` 允许各强度在自己的上下限内自由变化。
- `target_df` 对应斜率的有效自由度之和。以一个目标自由度选择多种强度时，程序固定初值的比例，再求共同倍数。初值为零的类型沿该方向保持为零。搜索在给定范围内找满足容差的解，多个解时优先选对数变换后离初值最近的解。
- 标量路径先在 `log1p` 尺度上探测，随后细化已发现的得分峰值和自由度交点。独立命名强度从多个可行起点做有界局部搜索，并返回已找到的最高得分。复杂目标可能存在未被探测到的局部峰值。
- 返回值包含惩罚、自由度、准则得分、拟合结果、Gray 调整协方差和搜索次数。`at_boundary` 表示至少一个强度达到搜索上下界。默认以含相同偏移量的仅截距模型为似然比参考，设 `null_model="intercept_only"` 可用 `rms` 的无偏移参考。两种口径会给全部候选加上同一个常数。
- 本地 `rms` 8.2-1 的帮助页描述了连续优化。直接调用 `method="optimize"` 或 `target.df` 均返回运行错误，帮助页的示例也将这些调用留为未实现的例子。对照脚本以 R 的 `optimize`、`optim`、`constrOptim` 和 `uniroot` 搜索，由 `lrm.fit` 与独立 Hessian 计算目标，并在找到的强度上调用公开的 `pentrace` 网格接口复核。 [rms 参考手册](https://cran.r-project.org/web/packages/rms/refman/rms.html#pentrace) · [R 对照脚本](../../validation/rms_penalty_optimization/oracle.R)

六组合成案例覆盖标量内部解与边界解、权重与偏移量、自由及有序命名强度，以及标量和命名目标自由度。本机的准则得分最大绝对差低于 `1.6e-9`，自由度差低于 `2.8e-7`；不同 BLAS 与优化器构建的停止位置差异另按更宽的绝对容差验证。 [参考结果](../../validation/rms_penalty_optimization/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_rms_penalty_optimization.py
```
