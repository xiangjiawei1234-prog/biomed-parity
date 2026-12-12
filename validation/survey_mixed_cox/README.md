# 复杂抽样混合 Cox 基准

基准从仓库的合成 Cox 随访生成两阶段抽样设计。432 行来自 24 个中心，抽样分三层。R `svycoxme` 1.0.0 运行两阶段 Taylor、含延迟入组的亚总体、附加病例权重、合并重复权重及非合并重复权重。比较固定系数、抽样协方差和残差自由度。Taylor 场景另核对模型协方差，重复权重场景核对逐列系数。 [R 参考脚本](oracle.R) · [参考输出](expected.json)

在模型使用独立基线风险层时，原版 Taylor 残差入口会将模型层变量纳入普通固定设计，测试中报列名维数错误。分层参考用 `coxme` 拟合相关随机截距，将随机预测量作为偏移交给 `survival::coxph`，在固定系数众数处取加权得分残差，再交给 `survey::svyrecvar` 计算抽样方差。另用 R 估计到的尺度比较影响量和抽样协方差。

原版 `svycoxme` 的 Taylor 得分使用 `coxme` 对象中仅含固定与随机效应的 `linear.predictor`。加入已知偏移的 Taylor 对照在 `survival::coxph` 中合并随机效应和已知偏移，再以 `svyrecvar` 验证抽样协方差。含偏移的合并重复权重使用原版 `svycoxme` 重拟合，在两边固定随机效应方差为 0.65 以核对各列系数和权重归一化。 [R 参考脚本](oracle.R)

显式随机设计场景有 14 个中心、5 个交叉实验室和 252 行，Taylor 亚总体保留 216 行。两个核共同编码中心截距、中心随机斜率和实验室效应，固定尺度分别为 1.15 和 0.70。Taylor 对照复算影响量及两阶段方差。重复权重每列删去两座中心的整簇记录，逐列与 `svycoxme` 的系数最大绝对差为 `3.6e-13`。 [显式设计 R 脚本](random-design.R) · [参考输出](expected-random-design.json)

非合并重复权重的基准使用 `rescale=TRUE`，方差尺度接近零。Python 和 R 的优化器停在不同的近零尺度，此时逐列系数与固定效应抽样协方差仍在测试容差内。

## 两相抽样

两个场景各使用 252 个第一相单位、两个有限总体层和一个分析亚总体。分层单位抽样场景的第二相有 169 人，域内 144 人，拟合随机截距。分层整簇抽样场景的第二相有 162 人，域内 139 人，每人有两条起止记录，拟合相关随机斜率与交叉实验室效应。两个场景都含已知风险偏移与基线分层。

R 用 `coxme` 拟合，`survival::coxph` 复算条件得分残差，并用 `survey::twophase2var` 对已按单位汇总的影响量估计两相方差。与 Python 比较，总方差与两相分量的最大绝对差小于 `4e-15`，影响量最大绝对差小于 `3e-14`。 [两相 R 脚本](two-phase.R) · [参考输出](expected-two-phase.json) · [R 两相方差](https://search.r-project.org/CRAN/refmans/survey/html/twophase.html)

## 无放回 PPS

两个层各从 7 个 PSU 中不等概率抽取 4 个。脚本在层内枚举全部可能样本，计算精确的一阶和联合纳入概率。模型数据共 144 条记录，分析域内 120 条，包含相关斜率、交叉效应和已知风险偏移。R 在 PSU 层用 `ppsmat` 与 `ppsvar` 计算 Horvitz–Thompson 和 Yates–Grundy 方差。Python 用相同概率复算两个估计，并用逆序矩阵检查 PSU 标记。

R 4.5 参考库中，直接将同一 PSU 的联合概率展开到逐患者矩阵会让患者级差分进入 Yates–Grundy 项。本例第一个系数的方差因此为 −0.243。按 PSU 汇总影响量后，R 与 Python 都得到 0.179。参考输出保留逐患者矩阵所得结果以便复核。 [PPS R 脚本](pps.R) · [参考输出](expected-pps.json) · [R PPS 设计](https://search.r-project.org/CRAN/refmans/survey/html/svydesign.html)

Brewer 基准在抽中的 8 个 PSU 内再抽样，产生 68 条记录，域内 57 条。R 使用 `svydesign(..., pps="brewer")` 与 `svyrecvar`。第一阶段与完整递归方差的最大绝对差均小于 `6e-15`，Python 用逆序记录验证逐 PSU 的抽样概率对齐。

```sh
export BIOMED_COXME_REFERENCE_LIB="$PWD/.r-lib/coxme-reference"
export BIOMED_SVYCOXME_REFERENCE_LIB="$PWD/.r-lib/svycoxme-reference"
R_LIBS_USER="$BIOMED_SVYCOXME_REFERENCE_LIB:$BIOMED_COXME_REFERENCE_LIB:$PWD/.r-lib" \
  Rscript --vanilla validation/survey_mixed_cox/oracle.R > /tmp/svycoxme-reference.json
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error \
  tests/test_survey_mixed_cox.py
```

[Python 方法说明](../../docs/methods/survey-mixed-cox.md) · [CRAN svycoxme 1.0.0](https://cran.r-project.org/web/packages/svycoxme/index.html)

同一单阶段样本还对照了 Overton、样本估计的 Hartley–Rao 和使用总体平方概率汇总量的 Hartley–Rao。每种近似分别用 HT 与 YG，核对回归系数、模型协方差、设计协方差、行影响量及条件与边际生存曲线标准误。总体汇总量由两层各 7 个 PSU 的真实边际概率计算。另用独立稠密矩阵核对概率和恰为 1 的单位对、单单位层及必入样单位。

[两相对照](two-phase.R) 另在患者编号为 13 的倍数时置空偏移，在编号为 7 的倍数时置空首段记录的第二个协变量。R 先构造完整抽样设计，再用 `complete.cases` 选取模型记录。每人一条记录时保留 112 人。分段随访时保留 127 人、233 条记录，包含只保留后段随访的患者。逐项对照纳入掩码、权重扰动所得曲线标准误、随机效应、逐人影响量及两相方差分量。
