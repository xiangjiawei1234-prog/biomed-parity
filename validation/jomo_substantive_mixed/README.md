# 与混合分析模型相容的 R 插补基准

`jomo.lmer` 2.7-6 对含 390 行和 29 个簇的合成数据运行六条独立链，每条保留 240 份插补。高斯分析模型含暴露的二次项、暴露与分类干预的交互，以及相关的簇随机截距和暴露随机斜率。进入随机斜率的暴露有缺失，分类干预和高斯结局也有缺失。脚本核对原观测和分类标签，并保存 8 项预测矩、用 lme4 重拟合所得的 6 个固定系数、残差方差和随机效应协方差的 3 个分量。蒙特卡洛标准误取批次估计与独立链估计中较大的一项。

```sh
R_LIBS_USER="$PWD/.r-lib" Rscript --vanilla \
  validation/jomo_substantive_mixed/oracle.R > /tmp/jomo-substantive-mixed.json
cmp /tmp/jomo-substantive-mixed.json validation/jomo_substantive_mixed/expected.json
```

## 开发约定

- R 联合协变量模型使用独立于分析模型的一套随机截距。两套随机效应各有自己的协方差。候选暴露同时改变分析模型的固定项和随机斜率设计，接受步骤需计算两者对条件结局似然的影响。
- 保存完整病例 REML 拟合所得的分析残差先验尺度与随机效应先验矩阵，以便在使用同一先验时先核对抽样过程。R 在矩阵条件数超过 `1e8` 时采用单位尺度。
- R 的分析随机效应协方差更新使用逆 Wishart，自由度为簇数加随机系数维度。分析残差更新的自由度为行数加 1。协变量随机效应协方差采用同样的簇数加维度规则。 [jomo 2.7-6 源包](https://cran.r-project.org/src/contrib/jomo_2.7-6.tar.gz)
- 参考脚本用数值簇 ID。以因子形式传给 `jomo.lmer` 时，原版一级分支先删簇列，再尝试从原分类维数数组中删除该列，实际在当前数据上报出维数缺失。数值 ID 在 R 内转换为分组因子，输出的 `clus` 列重命名为输入的 `site`。

## 条件正态提议

原版 R 对模型内缺失的协变量使用局部随机游走。带二次项的似然可能在候选暴露的两个区域都较高。提议补丁交替从协变量的条件正态分布取候选值，并加入正向和反向提议密度修正，保留目标分布。补丁也显式初始化源文件中的设计宽度累乘变量。早期 240 份插补基准单独应用初始化改动时，18 项均值与原版的最大绝对差小于 `9e-9`。 [提议补丁](conditional-proposal.patch)

`expected.json` 保存原版结果。`expected-conditional.json` 保存隔离构建的结果。缺失暴露均值在原版各链为 0.245–0.321，在条件正态提议各链为 0.322–0.335，Python 同一汇总为 0.329。Python 的 18 项指标与原版及隔离构建的合并差异分别在 2.91 和 2.09 个蒙特卡洛标准误内。

上述补丁可应用到 `jomo_2.7-6.tar.gz` 的隔离解包目录。`source_tar` 指向 CRAN 源包。

```sh
reference_dir="$PWD/validation/jomo_substantive_mixed"
build_dir=$(mktemp -d)
tar -xzf "$source_tar" -C "$build_dir"
patch -l -d "$build_dir/jomo" -p1 < "$reference_dir/conditional-proposal.patch"
mkdir "$build_dir/lib"
R_LIBS_USER="$PWD/.r-lib" R CMD INSTALL -l "$build_dir/lib" "$build_dir/jomo"
export BIOMED_JOMO_MIXED_PROPOSAL_LIB="$build_dir/lib"
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_jomo_substantive_mixed.py
```

## 二项 probit 混合模型

`probit.R` 用原版 `jomo.glmer` 与 `jomo.glmer.MCMCchain` 各运行四条独立链。第一组保存 9 项插补预测矩，第二组保存 6 个固定系数和 3 个随机协方差分量的后验均值。每组共保留 480 份抽样。验证同时涵盖二项标签、原始观测保留与固定为 1 的潜变量残差方差。R 的完整病例 logit 初始化出现最大标准化梯度约 0.0047 的警告。Python 的 Laplace 估计与 R 的随机效应先验矩阵各分量相对差均小于 0.2%。 [二项参考输出](expected-probit.json)

## 序数 probit 混合模型

`ordinal.R` 用原版 `jomo.clmm` 与 `jomo.clmm.MCMCchain` 各运行四条独立链，每组保留 480 份抽样。基准含四级结局、使用缺失暴露的随机斜率和非线性固定效应。对照包括 13 项预测矩以及 5 个固定系数、3 个阈值、3 个随机协方差分量。初始 Laplace 估计直接与 `ordinal::clmm` 的完整病例结果核对。 [序数参考输出](expected-ordinal.json)

## 簇特异协变量残差

`heterogeneous.R` 按簇改变暴露的残差标准差，并在分析模型中保留相关随机截距和缺失暴露的随机斜率。各构建使用四条独立链和 480 份插补。与共用协方差比较场景的 18 项统计量相同，另分别核对高、低方差组中缺失暴露的二阶矩，以及与已观测结局的乘积均值。相同数据和种子下两个 R 选项 `fixed`、`random` 逐值一致，可用 `--check-alias` 复验。

CRAN 2.7-6 在每次调用抽样例程时重新载入 `a.start`。补丁让下一段链继续使用前一段得到的自由度，保持 `a.prior` 单独存放。低方差组的缺失暴露二阶矩从原版 0.932 变为续传构建的 0.909，Python 估计为 0.894。两次原生链复验均观察到同一方向。Python 主链的 22 项统计量与两套 R 基准的合并标准误差异最大分别为 3.80 和 2.88。 [状态续传补丁](continue-residual-df.patch) · [CRAN 参考输出](expected-heterogeneous.json) · [续传参考输出](expected-df-continued.json)

隔离构建步骤与本页的条件提议补丁相同，改用 `continue-residual-df.patch`，并令 `BIOMED_JOMO_SMC_DF_LIB` 指向该构建的 R 库。运行实时测试时选择 `tests/test_jomo_substantive_mixed.py -k heterogeneous`。

## 簇级协变量

`cluster-covariates.R` 使用 `level` 声明一列连续簇级风险。42 个簇中有 9 个簇的该列完全缺失。脚本检查完成数据的簇内共享值和原始观测，保存 12 项预测矩及 11 项逐份重拟合量。分析模型包含缺失一级暴露的随机斜率、二次项和一级暴露与簇级风险的交互。 [连续簇级参考输出](expected-cluster-covariates.json)

`cluster-nominal.R` 同时插补连续风险和三类簇级变量。六个簇的分类变量整簇缺失，一级数据仍含连续及名义协变量的缺失。R 保留 360 份插补，Python 保留 288 份。19 项预测和重拟合量的最大合并蒙特卡洛标准误倍数约为 2.40。 [名义簇级参考输出](expected-cluster-nominal.json)

`cluster-probit.R` 与 `cluster-ordinal.R` 用公开的 `jomo.glmer`、`jomo.clmm` 及对应的 `MCMCchain` 接口分别比较预测和后验统计量。两个分析模型都包含缺失簇级风险、跨层交互和暴露随机斜率。二项保留 360 份、序数保留 320 份 R 插补和参数抽样。R 的二项完整病例 logit 初始化出现最大标准化梯度约 0.0037 的警告。序数分支使用单位残差方差，原版 `jomo2smcC` 在逐轮输出分支跳过这一固定参数，`collectvarY` 留为零。Python 始终返回模型使用的 1。 [二项簇级输出](expected-cluster-probit.json) · [序数簇级输出](expected-cluster-ordinal.json)

`cluster-covariates.R --parameters` 额外运行 `jomo.lmer.MCMCchain`，保存 384 份抽样的 14 项协变量模型统计量。它核对两个层级的系数、共用残差、联合随机协方差及随机截距与居中簇协变量的乘积。 [参数轨迹参考输出](expected-cluster-parameters.json)

## 簇级协变量与异质残差

`cluster-heterogeneous.R` 在 42 个簇的 probit 场景中，引入高低两组一级暴露残差，并保留缺失簇级风险、跨层交互和暴露随机斜率。二项场景核对 13 项预测量和 10 项后验量。R 完整病例 logit 初始化在两个构建中都报告最大标准化梯度约 0.0525。

原版短链共产生 360 份插补。长链把烧入从 4,500 增至 16,000 轮，抽样间隔从 70 增至 135 轮，共保留 600 份插补。长链缺失暴露的整体、高方差组和低方差组二阶矩分别为 1.517、1.918 和 1.132。交替加入条件正态提议并续传自由度后，对应估计为 1.485、1.899 和 1.089。进一步在边缘自由度更新之后以新自由度抽取尺度矩阵，估计为 1.383、1.735 和 1.046。Python 默认链的 288 份插补得到 1.402、1.776 和 1.042，与最后一个构建的 23 项差异最多为 3.77 个合并蒙特卡洛标准误。使用 Python 历史尺度顺序并重置自由度时，整体二阶矩为 12.88。这条链的方差较大，无法据此确认原版抽样分布等价。 [原版长链](expected-cluster-probit-heterogeneous-original.json) · [更新顺序的 R 构建](expected-cluster-probit-heterogeneous-corrected.json)

用 `--ordinal` 切换四级序数结局。原版 `jomo.clmm` 的 600 份长链插补核对 17 项预测量，差异最多为 3.75 个合并蒙特卡洛标准误。原版 `jomo.clmm.MCMCchain` 给簇特异残差矩阵套用共用矩阵的行名，导致输出报错。隔离构建按簇标记行，并返回 360 份插补和后验抽样。17 项预测量、6 个固定系数、3 个阈值和 3 个随机协方差分量的差异最多为 1.72 个合并蒙特卡洛标准误。 [序数原版长链](expected-cluster-ordinal-heterogeneous-original.json) · [序数隔离构建](expected-cluster-ordinal-heterogeneous-corrected.json)

使用本页的隔离构建步骤和 `level2-heterogeneous-sampler.patch`，将 `BIOMED_JOMO_LEVEL2_SMC_LIB` 指向该 R 库。运行实时测试时使用 `-k 'categorical_outcome_cluster and heterogeneous'`。对于未修改的 R 库，`--long` 重跑二项长链，`--ordinal --long --predictions-only` 重跑序数长链。 [隔离构建补丁](level2-heterogeneous-sampler.patch)

[Python 方法文档](../../docs/methods/jomo-substantive.md) · [jomo.lmer 文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.lmer) · [jomo.glmer 文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.glmer) · [jomo.clmm 文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.clmm)
