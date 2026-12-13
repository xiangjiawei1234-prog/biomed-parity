# lifelines 样条比例风险模型的替代性核验

用 [survival 的肺癌队列](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/lung.html) 比较 [flexsurvspline](https://chjackson.github.io/flexsurv/reference/flexsurvspline.html)、[lifelines 0.30.3](https://pypi.org/project/lifelines/0.30.3/) 的 [CoxPHFitter](https://lifelines.readthedocs.io/en/latest/fitters/regression/CoxPHFitter.html) 和本仓库的原生拟合。全部 228 名受试者中有 165 例事件，时间以年计，年龄以 60 岁为中心、每十岁为一单位，女性指示取 1。两条预测曲线对应 60 岁女性和 68 岁男性，各取 6 个时点。这里只评估软件实现的一致性。

| 设置 | 结点的事件时间百分位数 | lifelines 参数数与协方差秩 | 对 R 最大系数绝对差 | 对 R 最大生存概率绝对差 | 转换前后最大生存概率绝对差 |
| --- | --- | --- | --- | --- | --- |
| 显式给定 | 0、20、40、60、80、100 | 9 / 8 | 4.75e-6 以内 | 1.51e-7 以内 | 2.50e-16 以内 |
| 自动选择 | 5、23、41、59、77、95 | 8 / 8 | 5.44e-6 以内 | 5.86e-7 以内 | 1.23e-15 以内 |

lifelines 在这两组无惩罚比例风险模型中能重现生存曲线。显式结点时返回 Hessian 不可逆警告，最后一个样条基恰好位于右边界，函数值恒为零。删除该项后两组协方差与 R 的相对 Frobenius 差均小于 7e-7。该结论限于此数据和配置，不能据此忽略其他拟合的奇异警告。辅助参数回归、混合删失、超额风险和多状态预测另见[原生模型](../../../docs/methods/royston-parmar-regression.md)。

## 导入已有拟合

```python
from biomed_parity.lifelines_spline import royston_parmar_from_lifelines

fit = royston_parmar_from_lifelines(fitted, columns=["decade", "female"])
prediction = fit.predict([.5, 1.0], design=[0., 1.])
```

`columns` 只写已经编码的协变量，不写截距。后续预测按这里的顺序传入设计矩阵。函数读取实际结点，在对数时间上重建样条，按截距、斜率、内部结点和协变量的顺序重排系数与完整协方差。只接受未分层、无惩罚模型。仅当多余末项的协方差行列均为零，且保留矩阵对称、满秩时才接受此冗余。自动结点读取依赖该版本的 `_model.knots` 属性。请保留原拟合时的变量编码规则。

## 复现

在项目根目录执行以下命令。R 环境需要 survival、flexsurv 和 jsonlite。候选包在独立环境中运行，Python 生产代码无需安装 lifelines。行级数据通过管道传递，仓库仅保留汇总估计。

```sh
Rscript --vanilla validation/adoption/lifelines/lung.R
PYTHONPATH=src uv run --no-project --with lifelines==0.30.3 python validation/adoption/lifelines/compare.py
BIOMED_R_PARITY=1 PYTHONPATH=src python -m pytest -q tests/test_lifelines_spline.py
```

[原生拟合测试](../../../tests/test_lifelines_spline.py) 分别核验两组显式初值、默认初值和自动分位点对应的共同结点。lifelines 使用原始时间结点，原生实现传入其对数。逐项比较似然、系数、协方差与生存曲线。[R 汇总](expected.json) · [候选包汇总](lifelines.json)
