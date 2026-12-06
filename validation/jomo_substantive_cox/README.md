# 与 Cox 比例风险分析相容的插补基准

合成数据包含 244 行右删失随访。分析模型含连续暴露的二次项、暴露与分类干预的交互和连续调整项。连续暴露和干预有缺失，随访和事件指标完整。保存四条独立 R 链共 384 份插补的统计量，包括 7 项预测矩，以及用 `survival::coxph` 重拟合得到的 5 个系数和部分对数似然。蒙特卡洛标准误取批次估计和独立链估计中较大的一项。

原版 `jomo` 2.7-6 的 Cox 入口在本地中断。隔离 R 构建补全了共享抽样例程中的模型分支保护，使 Cox 路径仅读写其使用的模型状态，并初始化设计宽度累乘变量。保留原有部分似然和抽样步骤。 [状态保护补丁](cox-state-guard.patch) · [jomo 2.7-6 源包](https://cran.r-project.org/src/contrib/jomo_2.7-6.tar.gz)

`source_tar` 指向已下载的 CRAN 源包。实时测试选用单独安装的构建。

```sh
reference_dir="$PWD/validation/jomo_substantive_cox"
build_dir=$(mktemp -d)
tar -xzf "$source_tar" -C "$build_dir"
patch -l -d "$build_dir/jomo" -p1 < "$reference_dir/cox-state-guard.patch"
mkdir "$build_dir/lib"
R_LIBS_USER="$PWD/.r-lib" R CMD INSTALL -l "$build_dir/lib" "$build_dir/jomo"
export BIOMED_JOMO_COX_REFERENCE_LIB="$build_dir/lib"
R_LIBS_USER="$build_dir/lib:$PWD/.r-lib" Rscript --vanilla "$reference_dir/oracle.R" > /tmp/jomo-substantive-cox.json
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_jomo_substantive_cox.py
```

R 的逐行遍历会按输入行顺序缩减并列时间内的风险集。Python 默认使用 Breslow 的共同风险集，`ties="jomo-2.7-6"` 回放 R 的顺序规则。跨语言基准使用互异的随访时间。并列风险集另与逐个重建风险集所得的部分似然比核对。 [jomo.coxph 方法文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.coxph)

## 左进入和并列事件

`delayed-entry.R` 为 112 人生成不同的入组时间、78 个事件和 25 个缺失暴露。它直接构造每个事件的开放起点风险集，使用条件正态独立提议，每轮用 `survival::coxph` 重拟合系数，保留 400 份插补。Python 默认链使用局部提议和逐列系数更新，保留 288 份。6 项插补预测量、2 个回归系数和部分对数似然的差异最多为 2.63 个合并蒙特卡洛标准误。每份 Python 插补另用逐风险集求和复算保存的部分对数似然。验收涵盖入组时刻与事件并列、零风险集覆盖的记录，以及较大线性预测量下的更新。 [独立 R 抽样器](delayed-entry.R) · [参考输出](expected-delayed-entry.json) · [R Cox 接口](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/coxph.html)

`jomo.coxph` 的公开示例使用双列 `Surv(time, status)`。`smcfcs` 的普通 Cox 入口也规定双列响应，另有病例队列专用的三列 `Surv` 接口。这里的左进入验证使用普通队列设计。 [jomo 公开接口](https://search.r-project.org/CRAN/refmans/jomo/html/jomo.coxph.html) · [smcfcs 方法手册](https://cran.r-project.org/web/packages/smcfcs/refman/smcfcs.html)

## 时变协变量与共享基线插补

`delayed-entry.R --paths` 将同一批 112 人展开为 171 条起止记录。分析模型含已观测的状态变化、其与缺失基线暴露的交互以及暴露二次项。一些人的两条记录之间保留空档。R 独立抽样器为每个缺失参与者提出一个基线值，按该人的全部风险记录共同验收，并用 `survival::coxph` 重拟合。400 份 R 与 288 份 Python 插补的 11 项预测和拟合差异最多为 3.57 个合并蒙特卡洛标准误。测试还直接重算每份完成数据的部分似然，并核对整人接受、拒绝和并列起止边界。 [参考输出](expected-paths.json) · [R 计数过程 Cox](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/coxph.html)

加 `--efron` 以相同记录和种子核对 Efron 分母。到达同一事件时点的删失行保持完整风险权重，并列事件行在该时点各子分母处逐次扣除权重。11 项预测和拟合差异最多为 3.04 个合并蒙特卡洛标准误。 [Efron 参考输出](expected-paths-efron.json)
