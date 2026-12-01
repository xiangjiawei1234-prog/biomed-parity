# Antal–Tillé 倍半 Bootstrap 调查重复权重

`antal_tille_bootstrap_design` 对应 `svrep::make_doubled_half_bootstrap_weights` 的单阶段不放回抽样。支持分层简单随机抽样和不等概率抽样。一组共同的整数重复因子应用于整群内的记录，必入单位的因子恒为 1。 [原论文](https://doi.org/10.1007/s00180-014-0495-0) · [svrep 方法手册](https://cran.r-project.org/web/packages/svrep/refman/svrep.html#make_doubled_half_bootstrap_weights)

```python
from biomed_parity.survey_antal_tille import antal_tille_bootstrap_design

design = antal_tille_bootstrap_design(
    [0.4, 0.4, 0.55, 0.7, 1.0],
    unit_ids=["a", "a", "b", "c", "d"],
    replicates=1000, seed=42, mse=True,
)
result = design.total([5, 7, 3, 10, 4])
```

每个分层先按原设计入样概率独立进行 Bernoulli 保留。在未保留单位中随机抽取一半并赋因子 2，奇数时按论文规则补一个计数。仅漏一个单位时，等概率选择保留全样本或按最大熵概率选一个交换对。交换对的边际概率按 $(1-\pi)/\pi$ 分配并封顶。每个分层的因子和恒为该层入样单位数。方差系数为重复数的倒数，`mse=True` 使用完整样本估计作为中心。 [论文推导](https://doi.org/10.1007/s00180-014-0495-0) · [重复权重分析](survey-replicates.md)

默认基础权重为入样概率的倒数，也可传入已经调整的 `weights`。入样概率在 PSU 内必须一致。含抽样变异的层至少需要两个非必入单位，只有必入单位的层保持原权重。

R `svrep` 0.9.2 和 `sampling` 2.11 对照了偶数与奇数 SRS、两种不等概率抽样、封顶交换对和必入单位。最大熵二阶概率的最大绝对差为 `9.77e-7`。独立 R 穷举了重复因子的均值和协方差，Python 每组 24,000 轮模拟的最大绝对差分别为 `0.0068` 和 `0.0121`。另用 R 生成的 11 轮分层整群因子核对 `survey::svytotal`、`svymean` 的逐轮估计、设计自由度及协方差。 [R 对照](../../validation/survey_antal_tille/oracle.R) · [参考输出](../../validation/survey_antal_tille/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_survey_antal_tille.py
```
