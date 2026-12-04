# 与混合分析模型相容的 R 插补基准

`jomo.lmer` 2.7-6 对含 29 个簇的合成数据生成 240 份插补。高斯分析模型含暴露的二次项、暴露与分类干预的交互，以及相关的簇随机截距和暴露随机斜率。进入随机斜率的暴露有缺失。数据也包含缺失的分类干预和高斯结局。脚本核对观测值及分类标签，并保存 8 项预测矩、每份插补的 6 个固定系数、残差方差和随机效应协方差的 3 个分量，经批次计算均值和蒙特卡洛标准误。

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

本目录为 R 基准，Python 混合分析模型相容插补仍待实现。 [jomo.lmer 文档](https://cran.r-project.org/web/packages/jomo/refman/jomo.html#jomo.lmer)
