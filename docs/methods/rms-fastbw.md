# 按变量组快速向后筛选

`biomed_parity.rms_fastbw.fast_backward` 用完整模型的系数和协方差筛选预测变量。为每个变量提供其零基系数位置。分类变量的指示列和同一变量的样条基列可以整组进退。未分组的系数始终保留，可用于截距。`force` 按变量名保留指定组。

```python
from biomed_parity.rms_fastbw import fast_backward

result = fast_backward(
    [0.5, 1.0, 0.03, -0.06],
    [[0.1, 0.01, 0.0, 0.0],
     [0.01, 0.12, 0.02, 0.0],
     [0.0, 0.02, 0.16, 0.03],
     [0.0, 0.0, 0.03, 0.15]],
    {"age": [1], "site": [2, 3]},
    force=["age"],
)
assert result.kept_terms == ("age",)
assert result.steps[0].term == "site"
```

对拟删除的系数集合 \(D\) 与保留集合 \(K\)，联合 Wald 量为 \(b_D^\top V_{DD}^{-1} b_D\)。保留系数按 \(b_K - V_{KD}V_{DD}^{-1} b_D\) 更新，保留协方差用 Schur 补计算。`rule="aic"` 优先删除 Wald 量减去 `k_aic` 倍自由度最小的组，`rule="p"` 优先删除 Wald 上尾概率最大的组。`type="residual"` 与 `type="total"` 检查累计删除项，`type="individual"` 检查当前单组。所有规则均返回单组和累计统计量。给出常规含截距、无权重 OLS 的完整 \(R^2\) 和残差自由度时，还返回每步约束拟合的 \(R^2\)。[方法论文](https://doi.org/10.2307/2530022) · [R 手册](https://search.r-project.org/CRAN/refmans/rms/html/fastbw.html)

R 4.5.3 与 rms 8.2-1 实测对照 8 组 `ols`、`lrm` 和 `cph` 拟合，比较 22 个筛选步骤，以及变量分组、保留索引、系数和协方差。9 个 OLS 步骤额外与直接 `lm.fit` 重拟合核对系数和 \(R^2\)。两套 Python 环境均通过 12 项专项测试。Cox 模型删除全部变量时，R 最后一行系数路径为 `NA`，Python 用全零行表示全部系数被约束为零，并返回空的保留系数和协方差。`force` 始终绑定原始变量组，已与 R 的 `individual` 模式核对。逻辑和 Cox 的输出是从完整似然作出的近似，筛选路径里的 P 值按 Wald 量计算。

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_rms_fastbw.py
```
