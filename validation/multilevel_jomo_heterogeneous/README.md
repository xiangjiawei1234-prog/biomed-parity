# jomo 簇特异残差协方差参考

同一组合成聚类数据用 `jomo` 2.7-6 的 `meth="fixed"` 和 `meth="random"` 各生成 240 份插补。模型包含两个连续响应和一个二分类响应。两组簇的连续残差方差和跨响应相关不同。各簇同时包含单个响应缺失及整行响应缺失。每种方法核对原始观测保留，并记录 14 项预测矩，各自以 12 个批次估计蒙特卡洛标准误。`expected.json` 来自 CRAN 原版，包含完整输入。

```sh
R_LIBS_USER="$PWD/.r-lib" Rscript --vanilla \
  validation/multilevel_jomo_heterogeneous/oracle.R > /tmp/jomo-heterogeneous-reference.json
cmp /tmp/jomo-heterogeneous-reference.json validation/multilevel_jomo_heterogeneous/expected.json
```

## 缺失模式缓存

`jomo1ranhrC.c` 与 `jomo2hrC.c` 在簇循环内查找缺失模式时，仅检查模式编号，因此从全表的首个匹配行读取协方差。补丁让查找同时匹配当前簇。没有二级响应时，对于高方差簇的第一项响应，固定协方差模型的整行缺失预测二阶矩从原版的 1.190 变为修正后的 3.863。随机协方差模型从 1.340 变为 2.293。两个 R 版本使用相同输入与种子。 [缓存修正](cluster-cache.patch) · [CRAN 2.7-6 源包](https://cran.r-project.org/src/contrib/jomo_2.7-6.tar.gz)

从 R 源包创建隔离参考库即可复验。`source_tar` 指向已下载的 `jomo_2.7-6.tar.gz`。归档 SHA-256 为 `3ffa2a5521d4969fe77b23cd3ab201afdf8db3f8f708b1276c33083c01d7e2da`。

```sh
reference_dir="$PWD/validation/multilevel_jomo_heterogeneous"
build_dir=$(mktemp -d)
tar -xzf "$source_tar" -C "$build_dir"
patch -d "$build_dir/jomo" -p1 < "$reference_dir/cluster-cache.patch"
mkdir "$build_dir/lib"
R_LIBS_USER="$PWD/.r-lib" R CMD INSTALL -l "$build_dir/lib" "$build_dir/jomo"
export BIOMED_JOMO_CLUSTER_CACHE_LIB="$build_dir/lib"
R_LIBS_USER="$build_dir/lib:$PWD/.r-lib" Rscript --vanilla "$reference_dir/oracle.R" --moments-only
R_LIBS_USER="$build_dir/lib:$PWD/.r-lib" Rscript --vanilla "$reference_dir/oracle.R" --moments-only --continuous
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_multilevel_jomo_heterogeneous.py
```

`expected-cluster-cache.json` 保存修正后的混合响应预测矩。`expected-continuous.json` 保存同一数据仅保留连续响应时的预测矩，含共用、固定及随机三种协方差。连续随机模型在 R 入口显式传入 `a = 响应数 + 50`。R 2.7-6 的高层入口会转发空的 `a`，本地运行该组合时原版和仅修正缓存的版本均崩溃。

Python 默认按簇分配缺失模式。`residual_missing_pattern="jomo-2.7-6"` 复现原版缓存规则，便于回放旧结果。 [Python 方法文档](../../docs/methods/multilevel-mixed-jomo.md#簇特异残差协方差)
