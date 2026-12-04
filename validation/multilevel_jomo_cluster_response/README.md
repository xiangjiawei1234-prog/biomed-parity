# jomo 两个层级响应的 R 参考数据

`oracle.R` 使用 R 4.5.3 与 `jomo` 2.7-6。给定 58 个模拟簇，一级响应为连续指标及二分类事件，二级响应为连续指标及三分类。统计量包括各层缺失响应的预测均值、方差或类别概率，以及两个层级之间的乘积。R 输出中的簇级响应按患者逐行重复，脚本会检查同一簇各行的插补一致。Python 使用每簇一行的显式数据接口。

`expected.json` 对应 `jomo2com`。`expected-fixed.json` 与 `expected-random.json` 对应修正缺失模式缓存后的 `jomo2hr`，一级响应来自异质残差设计。`expected-cran-fixed.json` 和 `expected-cran-random.json` 保存原版 CRAN 在相同输入上的统计量。固定结构下，高方差簇中整行缺失的连续响应预测二阶矩从原版的 1.336 变为修正版的 3.329。随机结构下从 1.427 变为 1.942。

缓存修正同时覆盖 `jomo1ranhrC.c` 和 `jomo2hrC.c`。按联合插补参考目录的说明从源包构建隔离库，设置 `BIOMED_JOMO_CLUSTER_CACHE_LIB`，再运行以下命令。原版由 `R_LIBS_USER` 提供。 [补丁与构建说明](../multilevel_jomo_heterogeneous/README.md#缺失模式缓存)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 \
  .venv/bin/python -m pytest -q -W error tests/test_jomo_cluster_responses.py
```
