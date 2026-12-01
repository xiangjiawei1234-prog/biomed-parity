# 延迟入组的区间删失比例优势样条

将 `regPOspline::po_fit` 列为 P1 生存方法。它估计基线失败优势的单调 I 样条，支持精确、左删失、区间删失及右删失记录的混合，以及每位受试者不同的延迟入组时间。Python 调研候选已覆盖比例风险样条及多种参数分布的比例优势回归。已核对的候选文档仍缺少 I 样条比例优势、混合删失和逐人延迟入组的完整组合。 [regPOspline](https://github.com/luwstat/regPOspline) · [方法论文](https://doi.org/10.1002/bimj.70132) · [lifelines CoxPHFitter](https://lifelines.readthedocs.io/en/latest/fitters/regression/CoxPHFitter.html) · [参数区间回归](interval-parametric.md)

## 迁移口径

令 $O_0(t)$ 为非负 I 样条系数的加权和，个体生存为 $S(t\mid x)=1/(1+O_0(t)\exp(x\beta))$。精确事件使用密度 $f(t)$，有限区间使用 $S(L)-S(R)$，右删失使用 $S(L)$。有延迟入组 $C$ 时，以 $S(C)$ 归一化，并取观测事件区间与 $T>C$ 的交集。回归参数表示失败优势的对数比。

先核对 M 样条及积分、结点约定和风险方向，再核对固定系数逐行似然、参数估计、信息准则和基线预测。混合删失对照覆盖 $L=C$、$R=\infty$、精确事件及有限区间。在相同结点和协变量下比较观测信息及其区间，并保留足够紧的似然对照以识别 EM 停止容差的影响。对仅由区间质量表示的半参数分布，另对照延迟入组下的似然与可识别范围。 [PH 条件似然](https://doi.org/10.1111/j.0006-341X.2002.00064.x) · [截断下 NPMLE 的存在条件](https://doi.org/10.1111/j.1467-9868.2005.00516.x) · [入组后的条件生存界](interval-censoring.md)

## 已运行的 R 参考

R 4.5.3、`regPOspline` 0.1.1（源码提交 `5c0dd4b`）及 `nleqslv` 3.3.7。上游 500 人合成数据有 96 个精确事件、98 个左删失、205 个有限区间和 101 个右删失。延迟入组拟合的两个系数为 1.026208 和 1.008647，AIC 为 1356.766。Python 样条拟合待迁移。 [上游固定版本](https://github.com/luwstat/regPOspline/tree/5c0dd4b374234f1c930006b6b96017a114369ad6) · [R 参考脚本](../../validation/regpo_reference/smoke.R) · [本地实测输出](../../validation/regpo_reference/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib/regpo-reference:$PWD/.r-lib" Rscript --vanilla validation/regpo_reference/smoke.R
```
