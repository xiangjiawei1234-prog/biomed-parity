# 高斯随机效应协方差核基准

117 条人工记录有 13 个中心和 7 个跨中心实验室。原版 `coxme` 2.2-22 的 `lmekin` 对照单核 ML、单核 REML 和固定相对尺度。先加入病例权重，再单独加入已知偏移，两个原版拟合的固定系数、方差、随机效应和似然均逐字段等于未加入时的结果。脚本读取模型对象的 `loglik` 字段。 [原版 R 接口](https://search.r-project.org/CRAN/refmans/coxme/html/lmekin.html)

使用显式随机设计时，原版以空分组矩阵的最大值设置稀疏维数，触发非法矩阵维数。隔离构建将该维数设为零。该构建核对相关中心截距与斜率、交叉实验室效应，以及同一结构下的权重与偏移。独立 R 对照将扣除偏移的结局、固定和随机设计都乘以精度权重的平方根，并转换回原始数据的似然和预测尺度。 [R 脚本](oracle.R) · [最小补丁](empty-grouping.patch) · [参考输出](expected.json)

`source_tar` 指向 CRAN 的 `coxme_2.2-22.tar.gz`。保留未修改的 `BIOMED_COXME_REFERENCE_LIB` 以复验原版。

```sh
reference_dir="$PWD/validation/lmekin"
build_dir=$(mktemp -d)
tar -xzf "$source_tar" -C "$build_dir"
patch -l -d "$build_dir/coxme" -p1 < "$reference_dir/empty-grouping.patch"
mkdir "$build_dir/lib"
R_LIBS_USER="$PWD/.r-lib" R CMD INSTALL -l "$build_dir/lib" "$build_dir/coxme"
export BIOMED_LMEKIN_REFERENCE_LIB="$build_dir/lib"
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_lmekin.py
```

候选实测使用独立 Python 环境。statsmodels 的交叉效应两例在本机数值库报告行列式警告，拟合返回有限结果并标记为已收敛。glimix-core 的 REML 原始对数似然比 R 高 6.523479，对固定设计行列式作调整后与 R 相差约 `4.7e-12`。 [候选脚本](compare_candidates.py) · [实际版本和差值](candidate-results.json)
