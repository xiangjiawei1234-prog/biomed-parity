# jmbayes 0.8.0 本机接口核查

用 `jmbayes` 0.8.0 的公开接口在 macOS arm64 CPU 上拟合 100 位人工受试者的连续和二元标志物与生存结局，共 453 条纵向记录。连续标志物来自仓库的 JM 人工案例，二元标志物由固定种子的 Bernoulli 模型生成。模型为两个标志物各自的随机截距、二阶样条基线和当前值关联。 [发布说明](https://pypi.org/project/jmbayes/0.8.0/) · [拟合与预测脚本](check.py) · [实测输出](observed.json)

- 两链各 1,200 次迭代、前 500 次舍弃的运行返回两类标志物系数、风险比及动态风险区间。地标 1.5 后的时点 2 和 3，默认累计风险分别为 0.2188 和 0.6082，`r_sampling=True` 分别为 0.2085 和 0.5909。传入的时点 4.5 超过最大随访 4.3249，接口省略该点。
- 二元标志物系数的最大 `Rhat` 为 1.728，连续标志物为 1.018。记录用于验证接口与诊断输出；两种预测模式的差值仅描述本次抽样。
- 各链 160 次迭代并使用 float64 的短运行在预测阶段抛出协方差非正定错误。两个设置均产生 NumPy 矩阵运算警告。此处保留输入、配置与输出，后续可在其他 BLAS 后端及更长抽样下复核。

现有候选适合优先验证有混合纵向测量、且可使用 PyTorch 的贝叶斯路径。待核验事项包括同先验、同基线及相同参数抽样下与 R 的逐项对照，以及竞争事件、区间删失与延迟进入组合。仓库的最大似然路径另以 R JM 验证。 [JM 方法文档](../../../docs/methods/joint-gaussian.md)

```sh
uv run --no-project --python 3.12 --with jmbayes==0.8.0 --with torch==2.15.0 \
  --with numpy==2.1.3 --with pandas==3.1.1 python validation/adoption/jmbayes/check.py
uv run --no-project --python 3.12 --with jmbayes==0.8.0 --with torch==2.15.0 \
  --with numpy==2.1.3 --with pandas==3.1.1 python validation/adoption/jmbayes/check.py --short
```
