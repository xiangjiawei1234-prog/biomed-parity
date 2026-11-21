# 竞争风险的受试者与受试者对平均评分

`biomed_parity.risk_resampled.score_resampled_competing_risks` 接收同一组验证重抽样上的预测矩阵，按受试者平均 Brier 分数、按受试者对平均时间依赖 AUC。预测通常来自 `bootstrap_validate_competing_risks(..., keep_predictions=True)` 的袋外矩阵，或 `cross_validate_competing_risks` 的重复折外矩阵。对应 `riskRegression::Score(split.method="loob"` 或重复 `"cvK"`，`keep="splitindex"`）的汇总口径。删失权重支持边际 Kaplan–Meier 与反向 Cox。[R Score 手册](https://search.r-project.org/CRAN/refmans/riskRegression/html/Score.html) · [竞争风险评分口径](competing-risk-scores.md)

```python
from biomed_parity.risk_resampled import score_resampled_competing_risks
from biomed_parity.risk_bootstrap import bootstrap_validate_competing_risks

bag = bootstrap_validate_competing_risks(
    time, status, [30, 90, 180], models,
    n_resamples=50, seed=109, keep_predictions=True,
)
scores = score_resampled_competing_risks(
    time, status, [30, 90, 180], bag.predictions, cause=1, confidence_level=0.95,
)
print(scores.auc, scores.inference.auc.lower, scores.inference.auc.upper)
```

## 输入

`risks` 的形状为「重抽样 × 模型 × 受试者 × 时点」；单个模型可省略模型轴，传「重抽样 × 受试者 × 时点」。同一受试者的一次重抽样必须在所有模型和时点上同时为有效预测或同时缺失：有效值写成有限概率，离开验证集的行写 `numpy.nan`。全部缺失的重抽样行不参与该受试者的平均，`subject_validation_counts` 记录每位受试者的有效重抽样次数。`horizons` 须递增且落在随访范围内；状态 0 表示删失，正整数标记事件类型。

`censoring_covariates` 与 `censoring_strata` 的语义与 `score_competing_risks` 相同，对应反向 Cox 删失模型；缺省使用边际反向 Kaplan–Meier。预测概率须位于 [0, 1]。

## 估计量

- **Brier 分数**：每位受试者在其被留出的重抽样上取逆删失概率加权平方误差的平均，再按受试者等权平均。时点前或恰在时点发生目标事件者记为 1，其余（含竞争事件和时点后仍随访者）记为 0。
- **时间依赖 AUC**：对每个目标事件病例与对照对，按预测风险比较大小，同分计半；每次重抽样只使用两个受试者同时被留出的配对，并取逆删失权重加权平均。从未被同时留出的病例-对照对保留在权重分母中，同时计入 `unobserved_pairs`。缺少病例或对照时该时点返回 `NaN`。
- **积分 Brier**：按 riskRegression 左阶梯约定，从 0 开始在每个时点积分再除以时点。
- `auc_method="riskregression"` 复现 riskRegression 2026.03.11 的旧版汇总行为：竞争对照按事件编码顺序取第一/第二类，时点后受试者的权重取首个评估时点的参考权重。默认 `"cause"` 按请求的目标原因组成病例与对照。

结果 `auc`、`brier`、`integrated_brier` 形状为「模型 × 时点」，`subject_validation_counts` 长度为受试者数，`unobserved_pairs` 长度为时点数。Brier 分数按原始样本人数归一化，AUC 分母使用至少参加过一次验证的病例和对照权重。

## 区间与模型比较

`confidence_level` 触发 `inference`。AUC 由每位受试者参与配对的加权一致性贡献计算影响函数。Brier 以逐受试者的平均加权平方误差计算影响函数。区间使用正态近似并限制到概率范围。比较模型时先作逐受试者影响函数差，再计算差值的标准误、区间及双侧 p 值。影响函数保持输入行顺序，未获验证的受试者标记为缺失。

`conservative=True` 将估得的删失权重视为固定。全部受试者都获得验证时，默认计入估计删失模型的误差。兼容模式沿用 R 的两项约定。AUC 删失影响仍在各评估时点计算。若某时点存在未共同验证的病例–对照对，从该时点起用固定删失权重计算 AUC 区间。 [R 留对 AUC](https://github.com/tagteam/riskRegression/blob/master/R/crossvalPerf.loob.AUC.R) · [R 留一 Brier](https://github.com/tagteam/riskRegression/blob/master/R/crossvalPerf.loob.Brier.R)

## 本地验证

R 4.5.3、riskRegression 2026.03.11 和 prodlim 2026.03.11 的四个场景使用 42 名受试者与两个分层 Aalen–Johansen 模型，涵盖 15 次袋外重抽样、7 组重复折分、边际和 Cox 删失、两个目标原因以及固定权重推断。R 脚本先由 `Score` 导出实际分割，再逐次重拟合 `prodlim` 获取原始概率。Python 重拟合的概率误差低于 `2e-15`。评分使用保留 17 位有效数字的 R 概率核对精确并列及相邻浮点数，检验点估计、标准误、区间、模型差值和双侧 p 值。容差为相对 `2e-7`、绝对 `2e-8`。另有用例检查缺失配对及未验证受试者的影响函数。 [R 脚本](../../validation/risk_resampled/oracle.R) · [参考值](../../validation/risk_resampled/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_risk_resampled.py
```

模型重拟合由交叉验证和袋外验证入口提供。当前区间以验证预测为条件。重新重抽样以纳入模型训练方差、校准曲线和 ROC 坐标的汇总仍待扩展。
