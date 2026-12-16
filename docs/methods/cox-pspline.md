# Cox 回归中的惩罚样条

[参考入口](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/pspline.html)为 `survival::pspline`。适用于一个连续协变量可能具有非线性效应的右删失 Cox 模型。可同时加入若干未惩罚的线性协变量，输入设计不含截距，须预先对齐完整记录。

```python
from biomed_parity.cox_pspline import fit_cox_pspline
from biomed_parity.cox_zph import cox_zph

fit = fit_cox_pspline(time, event, age, covariates=other, df=4)
lp, se = fit.predict(new_age, covariates=new_other)
k = other.shape[1]
terms = {f"x{i+1}": [i] for i in range(k)}
terms["age"] = list(range(k, len(fit.coefficients)))
check = cox_zph(time, event, fit.design, coefficients=fit.coefficients,
                penalty=fit.penalty, terms=terms)
```

## 设计与平滑

`pspline_basis` 在训练边界内放置等距节点，默认三次 B 样条。固定第一个系数为零，其余系数按二阶差分平方和惩罚。边界外沿端点切线延伸。预测应复用 `fit.basis` 或 `fit.predict`，避免重新确定训练边界。线性项在前，样条列在后。预测返回相对于零设计的对数相对风险及给定最终惩罚强度的标准误，不含选参不确定性。

| 设置 | 选择规则 | `history` 各列 |
| --- | --- | --- |
| `theta=.6` | 给定 0 与 1 之间的参数，惩罚倍数为 θ/(1−θ) | 实际 θ、样条有效自由度 |
| `df=4`（默认） | 在目标自由度附近插值或二分，默认容差 0.1。默认区间数为 2.5 倍目标自由度取整 | θ、样条有效自由度，前两行是搜索边界 |
| `df=0` | 15 个区间，最大化对数部分似然减样条有效自由度。加 `corrected=True` 使用基于事件数的小样本修正 | θ、对数部分似然、样条有效自由度、未修正及修正后的选择分数 |

信息准则路径记录的是越大越好的选择分数，默认相邻两次相对变化阈值为 1e-5。`fit.theta` 是最后一次拟合实际使用的参数。内层拟合用 `eps`，外层用 `tolerance`，超过 `max_steps` 未达到目标时抛出异常。

## 验收边界

[固定参数和目标自由度](../../validation/cox_pspline/oracle.R)覆盖二次和三次样条、Efron 与 Breslow、单项模型和外推，逐项核对基函数、搜索路径、惩罚、系数、有效自由度、新样本预测与标准误、[比例风险检验](cox-zph.md)。[信息准则对照](../../validation/cox_pspline/aic.R)含 6 组，覆盖明显非线性和接近线性解。当前仅实现一个惩罚样条项的自动选择，不含多项联合搜索、分层、延迟入组或抽样权重。
