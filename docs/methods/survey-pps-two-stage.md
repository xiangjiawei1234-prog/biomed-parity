# 两阶段 PPS 与简单随机抽样的重复权重

`pps_bootstrap_design` 支持首阶段不等概率不放回抽样（PPSWOR），以及在入选初级抽样单位（PSU）内的简单随机不放回抽样（SRSWOR）。`inclusion_probabilities` 给出每行所属 PSU 的一阶入样概率。`ssu_probabilities` 给出次级抽样单位在其 PSU 内的条件入样概率，同一个次级层内须相等。`ssu` 和 `ssu_strata` 可以在不同 PSU 中重复编码。省略 `ssu` 时每行视为一个次级单位。 [单阶段接口](survey-pps-bootstrap.md) · [svrep 两阶段算法](https://bschneidr.github.io/svrep/reference/make_rwyb_bootstrap_weights.html)

```python
from biomed_parity.survey_pps_bootstrap import pps_bootstrap_design

design = pps_bootstrap_design(
    [0.4, 0.4, 0.75, 0.75, 1, 1],
    psu=["A", "A", "B", "B", "C", "C"],
    ssu=[1, 2, 1, 2, 1, 2],
    ssu_probabilities=[0.4, 0.4, 1, 1, 0.5, 0.5],
    replicates=50,
    seed=42,
)
print(design.mean([1, 4, 2, 5, 3, 2]).standard_errors)
```

每阶段含 \(n\) 个已抽中单位的层，会对这些单位均匀、有放回地重抽 \(n-1\) 次。首阶段因子沿用 PPS 非必入单位校准。对重复抽样中被抽到 \(M\) 次的次级单位，次级因子为

$$
1+\sqrt{(1-f_2)\frac{\pi_1}{2-\pi_1}}\left(\frac{nM}{n-1}-1\right),
$$

其中 \(f_2\) 是次级条件入样概率，\(\pi_1\) 是其 PSU 的入样概率。两阶段因子相乘。必入 PSU 的首阶段因子为 1，内部次级抽样仍可产生方差。`allow_singletons=True` 将仅抽中一个非必入单位的次级层因子设为 1。非必入首阶段单 PSU 层无法从该层估计首阶段方差，按 R 规则拒绝。 [Beaumont 和 Émond 第 7 节及公式 20、21、24](https://doi.org/10.3390/stats5020019)

完整样本权重默认为 \(1/(\pi_1 f_2)\)，传入 `weights` 可指定调整后的逐行权重。同一次抽样中的同一个次级单位可以对应多行，其行共享重复因子。`draws` 按重复、阶段、层依次给出抽样方案，每一阶段的层按首次出现的顺序排列，跳过单单位层。每个抽中单位以其第一行的零基下标表示。方差比例为 `1 / replicates`，`mse=True` 时以完整样本估计为中心。

R 4.5.3、svrep 0.9.2、survey 4.5 的三个公开 R 对照共覆盖 21 次固定重复，含跨层重复编码、次级层、必入 PSU、次级普查及调整后的权重。重复因子最大绝对差为 `4.89e-15`，最终重复权重为 `4.45e-14`。总体及子总体均值、总量和协方差也通过对照。 [R 对照脚本](../../validation/survey_pps_two_stage/oracle.R)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_survey_pps_two_stage.py
```
