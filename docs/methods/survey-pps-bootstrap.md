# 单阶段 PPS 不放回抽样的 Bootstrap

`pps_bootstrap_design` 为单阶段、可分层的按规模成比例不放回抽样生成 Rao–Wu–Yue–Beaumont 重复权重。它使用各初级抽样单位（PSU）的入样概率，可用于抽取医院或社区后观测组内记录的调查。返回的设计支持总量、均值、子总体分析及现有的重复权重模型。 [Beaumont 和 Émond（2022）](https://doi.org/10.3390/stats5020019) · [重复权重设计](survey-replicates.md)

```python
from biomed_parity.survey_pps_bootstrap import pps_bootstrap_design

design = pps_bootstrap_design(
    [0.35, 0.35, 0.65, 1, 0.5],
    psu=["A", "A", "B", "C", "D"],
    weights=[2.9, 2.6, 1.6, 1.0, 2.0],
    replicates=100,
    seed=42,
    mse=True,
)
result = design.mean([1, 0, 1, 0, 1])
print(result.estimate, result.standard_errors)
```

- `inclusion_probabilities` 每行给出一个 `(0, 1]` 的一阶入样概率。同一层内同一 PSU 的概率相同，组内各行共用重复因子。`weights` 是最终逐行分析权重，省略时使用入样概率的倒数。可省略 `psu` 以逐行抽样，或省略 `strata` 以使用单层设计。
- 每个含 `n` 个 PSU 的层为每次重复均匀、有放回地抽取 `n - 1` 个 PSU。原始重复因子按论文公式（21）由入样概率和抽中次数计算，再按公式（24）将非必入 PSU 的因子和校准为其数量。必入 PSU 的因子固定为 1。`allow_singletons=True` 沿用 `svrep` 的单 PSU 层处理，将其因子设为 1，设为 `False` 会拒绝非必入的单 PSU 层。 [svrep 权重接口](https://bschneidr.github.io/svrep/reference/make_rwyb_bootstrap_weights.html)
- `draws` 每项对应一次重复，按层在输入中的首次出现顺序提供各非单 PSU 层的抽样。使用每个抽中 PSU 的首行零基下标，允许重复下标。也可用 `replicates` 和 `seed` 生成抽样，默认生成 100 次。
- 方差比例为重复次数的倒数。默认以重复估计均值为中心，`mse=True` 以全样本估计为中心。PPS 不放回时该方法由一阶概率近似联合入样概率，其方差为近似估计。 [svrep 方差设计](https://bschneidr.github.io/svrep/reference/as_bootstrap_design.html)

## 本地验证

R 4.5.3、svrep 0.9.2 和 survey 4.5 共核对 20 次重复，覆盖个体抽样、分层群组、重复的跨层 PSU 标签、必入单位、单 PSU 层和调整后的权重。公开 `make_rwyb_bootstrap_weights` 提供因子对照，个体样例同时由公开 `as_bootstrap_design` 验证转换。因子最大绝对差为 `5.33e-15`，均值、总量、子总体均值及其重复估计、标准误和协方差的最大绝对差为 `4.41e-13`。 [R 对照脚本](../../validation/survey_pps_bootstrap/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_survey_pps_bootstrap.py
```
