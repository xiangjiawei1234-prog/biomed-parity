# 有序删失结局的自动支持区间

`encode_censored_ordinal` 从精确观测和删失区间构造有序回归的支持网格。返回各支持区间的下界、上界与概率质量，以及每行观测与之相容的零基闭区间编码。编码可直接传给 [有序回归](rms-ordinal.md)。 [rms Ocens2ord 手册](https://cran.r-project.org/web/packages/rms/rms.pdf)

~~~python
import numpy as np
from biomed_parity.ordinal_censoring import encode_censored_ordinal
from biomed_parity.rms_ordinal import fit_ordinal

support = encode_censored_ordinal(
    [0, 0, 10, 10, 16, 16, -np.inf, 12],
    [0, 0, 10, 10, 16, 16, 5, np.inf],
)
fit = fit_ordinal(None, support)
print(support.support_lower, support.support_upper, fit.predict_proba())
~~~

相等端点表示精确观测，两个有限端点表示闭区间。用负无穷或正无穷表示单侧删失，并排除有限端点。含小数的端点按 `precision` 指定的位数舍入，整数输入采用整数网格。默认从 Turnbull 最大交集估计概率质量，并用自洽条件识别可估计区间。将零质量区间并入邻近支持时，同时更新每行允许的区间编号。`consolidate=False` 可检查合并前的交集和概率。

全部为精确观测或右删失且有精确值时，使用 rms 8.2-1 的 Kaplan–Meier 分支。达到或超过最大精确观测值的右删失记录共用一个尾部类别。早于第一个精确值的右删失记录编码为覆盖整个支持范围，在似然中没有信息。没有精确观测的样本也可以用 Turnbull 路径估计支持区间。

传给 `fit_ordinal` 时，使用编码中的相容区间。`censoring_convention="rms_8.2-1"` 可再应用本地 rms 版本的单侧阈值规则。拟合的 `levels` 是支持区间下界，区间上界保存在编码对象。预测概率可以标注在区间上。在区间内的位置未由数据识别，需要数值评分时可把区间代表值传给 `predict_mean(scores=...)`。

R 4.5.3 和 rms 8.2-1 下核对六个合成场景，含小数并列、早期及尾部右删失、三种删失并存、零质量区间合并和无精确观测。无精确观测场景使用包内最大交集及非参数估计函数作为参照。区间与编码一致，非参数生存概率最大绝对差为 `4.44e-16`。两个混合删失场景另核对了回归结果，R 兼容口径与 `orm.fit` 的系数和阈值最大绝对差为 `7.23e-10`，开放端点口径与独立 R 似然拟合的最大绝对差为 `1.71e-8`。编码前需去除端点缺失的记录。

~~~bash
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_ordinal_censoring.py tests/test_rms_ordinal*.py
~~~
