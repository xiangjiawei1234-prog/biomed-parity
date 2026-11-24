# 区间删失回归的群组 Bootstrap

`bootstrap_interval_regression(..., clusters=...)` 对同一受试者重复记录、中心或其他独立群组的区间删失模型做重抽样。可用于比例风险或比例优势半参数拟合，返回斜率的群组 Bootstrap 协方差、标准误、Wald 区间以及失败抽样的索引。 [icenReg::ir_clustBoot](https://search.r-project.org/CRAN/refmans/icenReg/html/ir_clustBoot.html)

```python
import json
from pathlib import Path

import numpy as np

from biomed_parity.interval_bootstrap import bootstrap_interval_regression

case = json.loads(Path("validation/interval_cluster_bootstrap/expected.json").read_text())
sample = case["results"]["unweighted_ph"]
right = [np.inf if value is None else value for value in sample["right"]]
result = bootstrap_interval_regression(
    sample["left"], right, sample["design"],
    clusters=sample["clusters"], bootstrap_indices=sample["bootstrap_indices"],
)
print(result.fit.coefficients)
print(result.standard_error)
```

每次抽样均匀、有放回地抽取与有效群数相同的群组。保留组内全部记录，记录原权重乘以所在组被抽中的次数。全零权重组不参与抽样，原零权重记录保持零。群组标签须为同类的字符串或有限数字。`bootstrap_indices` 的每个数是排序后 `cluster_levels` 中的零基索引，列数为正权重群数。也可传入 `n_resamples` 和 `seed` 生成抽样。群组模式默认 1,000 次，独立病例模式默认 200 次。

完整数据拟合报告工作独立模型的系数。群组相关性由重抽样传播到协方差。奇异或无法拟合的抽样保存在 `failed_replicates`，协方差按成功抽样计算。成功次数不足两次时，推断字段为 `NaN`。 [独立病例 Bootstrap](interval-bootstrap.md) · [生存概率 Bootstrap](interval-survival-bootstrap.md)

## 本地验证

R 4.5.3 与 icenReg 2.0.16 核对 2 组人工案例，共 18 次成功群组重拟合与 1 次故意失败。无权重 PH 直接对照公开 `ir_clustBoot`。分数权重 PO 含不等群大小和全零权重群，由展开抽样行并逐次调用公开 `ic_sp` 验证；直接调用该版本 `ir_clustBoot` 在该输入上报权重长度错误。两组重拟合斜率最大绝对差为 `3.17e-6`，协方差最大绝对差为 `5.81e-7`。 [R 参考脚本](../../validation/interval_cluster_bootstrap/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_interval_cluster_bootstrap.py
```
