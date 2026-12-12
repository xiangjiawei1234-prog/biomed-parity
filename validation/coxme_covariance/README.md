# 混合效应 Cox 参考数据

基准含 432 条随访和 24 个中心。R 4.5.3 使用 `coxme` 2.2-22 和 `survival` 3.8-6。原生实现对照固定与估计的单核、两个同时估计的核、含延迟入组的 Efron 并列事件，以及分层和病例加权的组合。各组核对固定系数、固定协方差、尺度、随机效应众数、线性预测量和三种部分似然量。核心对照同时检查零模型、协方差核重排和时间原点平移。 [原始 R 参考](oracle.R)

含分层和左进入的偏移量场景另核对等量平移全部偏移量的性质。独立估计的尺度分别为 2.813119 和 2.813345，积分部分对数似然相差约 `2.9e-8`。固定在 R 尺度时，两边随机效应众数与线性预测量的最大绝对差均约 `2e-11`。 [参考输出](expected.json)

显式随机设计基准使用 252 条记录、14 个中心和与中心交叉的 5 个实验室。第一个核关联中心间的随机截距和斜率，第二个核用于实验室效应。R `coxmeMlist` 支持在 `(随机设计列 | 1)` 中传入编码列。两个核的相对尺度差最大为 `2.3e-4`，积分部分对数似然差为 `1.81e-7`。固定在相同尺度时，固定系数、协方差、随机众数、预测与部分似然的绝对差均小于 `3e-13`。Python 另将全部随机设计列和核倒序验证索引。 [显式设计 R 脚本](random-design.R) · [参考输出](expected-random-design.json)

分层加权场景中，两端最优尺度相差约 `1.16e-4`，积分部分对数似然相差约 `1.2e-8`。固定为 R 估计的尺度再比较条件拟合后，部分似然及惩罚部分似然分别相差小于 `1e-7`。单核、多核及指定尺度场景也使用这一对照方式，分别核验方差参数优化与条件估计。

```sh
export BIOMED_COXME_REFERENCE_LIB="$PWD/.r-lib/coxme-reference"
R_LIBS_USER="$BIOMED_COXME_REFERENCE_LIB:$PWD/.r-lib" Rscript --vanilla \
  validation/coxme_covariance/oracle.R > /tmp/coxme-reference.json
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error \
  tests/test_coxme_covariance.py
```

`BIOMED_COXME_REFERENCE_LIB` 指向安装了 CRAN `coxme` 2.2-22 的 R 库。候选工具在独立 Python 3.12 环境运行，版本和逐项误差写入 [candidate-results.json](candidate-results.json)。

```sh
OPENBLAS_NUM_THREADS=1 uv run --isolated --no-project --python 3.12 \
  --with surpyval==0.31 --with interlace-lme==0.3.2 \
  python validation/coxme_covariance/compare_candidates.py
```

[Python 方法说明](../../docs/methods/coxme-covariance.md) · [CRAN coxme 软件包](https://cran.r-project.org/web/packages/coxme/index.html)

[方差尺度区间脚本](profile.R) 读取 `expected.json`，对每个候选尺度调用固定方差的 `coxme`。双核模型用 `optimize` 单独估计另一尺度，以减少接近零时停止条件对端点的影响。[90% 区间](profile-expected.json) 的单核结果约为 [1.12835, 3.55942]，双核两个上限约为 2.50521 和 2.42881，两个下限在搜索范围内均未穿越阈值。
