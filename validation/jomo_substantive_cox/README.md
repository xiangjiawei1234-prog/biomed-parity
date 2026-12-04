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
