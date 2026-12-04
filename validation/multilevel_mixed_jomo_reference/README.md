# 两层混合响应的 jomo 参考数据

这个基准使用 R 4.5.3 和 `jomo` 2.7-6 生成 480 份联合插补。合成数据包含两个连续响应、一个二分类响应和一个三分类响应。各响应都存在散发缺失，另有三个簇完全缺失。参考脚本核对所有观测单元保持原值，然后计算各类缺失下的连续响应均值、类别频率、连续响应二阶矩，以及同一行和同簇不同访视的四项跨响应乘积。参考误差由 12 个连续批次估计。

```sh
R_LIBS_USER="$PWD/.r-lib" Rscript --vanilla \
  validation/multilevel_mixed_jomo_reference/oracle.R > /tmp/jomo-mixed-reference.json
cmp /tmp/jomo-mixed-reference.json validation/multilevel_mixed_jomo_reference/expected.json
R_LIBS_USER="$PWD/.r-lib" Rscript --vanilla \
  validation/multilevel_mixed_jomo_reference/chain.R validation/multilevel_mixed_jomo_reference/expected.json
```

## 迁移验收

- 连续响应与各分类的潜变量进入同一个高斯响应块。每个分类内部的残差协方差固定为对角 1、非对角 0.5。跨分类、跨连续响应的残差项与随机效应协方差由数据估计。
- 部分观测行的分类潜变量需同时满足观测分类的约束，并以同一行的其他已观测响应为条件。整簇缺失使用组内共享的抽样随机效应。
- 比较存档中的 16 项预测矩及其蒙特卡洛误差。预测矩包含二元事件与同簇其他访视的三分类结果的联合概率，能检查单独拟合各响应会遗漏的依赖。
- `jomo` 2.7-6 的混合模型用正定约束下的逐元素 Metropolis 更新抽取自由残差协方差，并在该分支用残差似然计算接受率。全连续分支使用先验尺度和 Wishart 更新。迁移时以混合分支的实际行为为准。 [jomo 2.7-6 源包](https://cran.r-project.org/src/contrib/jomo_2.7-6.tar.gz)

Python 插补入口、误差口径和实时对照命令见[混合响应方法页](../../docs/methods/multilevel-mixed-jomo.md)。
