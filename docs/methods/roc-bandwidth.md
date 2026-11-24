# 核密度 ROC 的自动带宽

`smooth_roc(method="density")` 支持按合并后的病例和对照分数选取一个共同带宽。可选 `"nrd0"`、`"nrd"`、`"ucv"`、`"bcv"`、`"SJ"`、`"SJ-ste"` 和 `"SJ-dpi"`，也可直接传入正数。`adjust` 乘在选出的带宽上，结果记录在 `bandwidth`。Bootstrap 每次在当次重抽样的合并分数上重算带宽。 [R 带宽手册](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/bandwidth.html) · [pROC 平滑手册](https://search.r-project.org/CRAN/refmans/pROC/html/smooth.html)

```python
from biomed_parity.roc_bandwidth import select_density_bandwidth
from biomed_parity.roc_smoothing import smooth_roc

labels = [0, 0, 0, 0, 1, 1, 1, 1]
scores = [0.34, 0.81, 1.46, 2.3, 0.61, 1.35, 2.13, 2.98]
curve = smooth_roc(labels, scores, method="density", bw="SJ-dpi", adjust=0.9)
print(curve.bandwidth, curve.auc)

chosen = select_density_bandwidth(scores, "SJ-ste", n_bins=1000, tolerance=1e-6)
print(chosen)
```

- UCV 和 BCV 分别最小化无偏和有偏交叉验证准则。若选出的值离搜索区间任一端不足指定容差，返回该值并发出 `RuntimeWarning`。进一步调整区间时，可单独调用 `select_density_bandwidth` 传入 `lower`、`upper` 和 `tolerance`，再将结果用作数值带宽。
- `"SJ"` 等价于 `"SJ-ste"`，求解由高阶密度导数估计构造的方程。默认区间由稳健尺度确定，必要时自动扩展。给齐两端时在指定区间内求解。`"SJ-dpi"` 用导数估计直接代入，采用 `n_bins` 的设置。 [Sheather 与 Jones 论文](https://doi.org/10.1111/j.2517-6161.1991.tb01857.x)
- 四种选择器使用近似的分箱成对距离。常数样本以及没有正稳健尺度的 Sheather–Jones 样本会报错。分箱以零点为基准，整体平移后可以得到略有变化的带宽。小样本采用整数箱位，在中心过大时改以样本最小值为起点。
- 默认网格包含 1,000 箱。小样本使用成对距离计数，观测数超过箱数一半时改用占用频数的离散自相关。同箱配对计入零距离并除去自身配对。R 4.5.3 个别极粗网格的最远成对距离可超出可用箱位，对照按该版本的有效箱位计数。

## 本地验证

用 R 4.5.3 的公开 `stats::bw.ucv`、`bw.bcv` 和 `bw.SJ` 校验 12 组输入，含近零单位、远离零点的分数、并列值、粗分箱、显式搜索界限和常数样本。用 pROC 1.19.1 比较 5 条曲线及 112 次固定重抽样的区间，含反向评分、百分制部分面积、多个核、带宽缩放和区间端点警告。pROC 的 `"SJ"`、`"ucv"` 与 `"bcv"` 直接走其公开选择器。显式 `"SJ-ste"`、`"SJ-dpi"` 的选择值同时用 `stats::density` 核对，再传给 pROC 计算曲线。

所列点估计的有限带宽最大相对差为 Sheather–Jones 小于 `5e-15`、两种交叉验证小于 `1.4e-10`。五条曲线的归一化坐标最大绝对差小于 `8e-16`。 [用例](../../validation/roc_bandwidth/cases.json) · [R 对照](../../validation/roc_bandwidth/oracle.R) · [参考快照](../../validation/roc_bandwidth/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 python -m pytest -q -W error tests/test_roc_bandwidth.py
```
