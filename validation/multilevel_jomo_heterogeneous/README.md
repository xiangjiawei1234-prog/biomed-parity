# jomo 簇特异残差协方差参考

同一组合成聚类数据用 `jomo` 2.7-6 的 `meth="fixed"` 和 `meth="random"` 各生成 240 份插补。模型包含两个连续响应和一个二分类响应。两组簇的连续残差方差和跨响应相关不同。各簇同时包含单个响应缺失及整行响应缺失。每种方法核对原始观测保留，并记录 14 项预测矩，各自以 12 个批次估计蒙特卡洛标准误。

```sh
R_LIBS_USER="$PWD/.r-lib" Rscript --vanilla \
  validation/multilevel_jomo_heterogeneous/oracle.R > /tmp/jomo-heterogeneous-reference.json
cmp /tmp/jomo-heterogeneous-reference.json validation/multilevel_jomo_heterogeneous/expected.json
```

## 实现所需的模型差异

- 簇特异模型的固定效应更新需按各簇残差协方差加权。随机系数与缺失单元的条件抽样同样使用各自簇的残差协方差。
- `fixed` 对各簇的自由残差项分别执行受正定性约束的更新。对于混合响应，接受率取该簇残差似然。
- `random` 从共同逆 Wishart 分布为各簇残差协方差建立层级模型，混合响应的提议接受率计入逆 Wishart 尺度和自由度。R 2.7-6 的 C 实现进一步用 Wishart 抽取共同尺度，并对变换后的自由度采用 Student t 独立提议。`jomo1ranmixhr` 的 R 包装默认把自由度初始值设为潜在响应数加 50，把自由度的先验参数设为潜在响应数。
- 每簇的分类潜变量残差对角固定为 1。同一个多分类响应内部，非对角固定为 0.5。先对照参考分布，再增加样本量不平衡、整簇无观测和二级响应场景。

此目录记录 R 基准，Python 原生异质模型仍待实现。 [jomo 模型论文](https://journal.r-project.org/articles/RJ-2019-028/index.html) · [CRAN 2.7-6 源包](https://cran.r-project.org/src/contrib/jomo_2.7-6.tar.gz)
