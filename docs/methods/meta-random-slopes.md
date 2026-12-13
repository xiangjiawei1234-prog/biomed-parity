# 汇总分析的相关随机斜率

`meta_random_slopes` 对应 `metafor::rma.mv` 的 `GEN` 和 `GDIAG` 结构。每个随机斜率项独立定义分组和数值设计列。它向同组记录的边际协方差加入 $Z G Z^T$，不同项可使用嵌套或交叉分组。已知抽样协方差可包含跨研究元素。 [metafor 随机斜率说明](https://wviechtb.github.io/metafor/reference/rma.mv.html)

```python
from biomed_parity.meta_random_slopes import MetaRandomSlopeTerm, meta_random_slopes

result = meta_random_slopes(
    effects, sampling_covariance,
    {
        "study": MetaRandomSlopeTerm(study_id, followup, structure="GEN", variances=[None, 0.11]),
        "centre": MetaRandomSlopeTerm(centre_id, dose, structure="GDIAG"),
    },
    moderators=design,
    method="REML",
    profile={"study": [("variance", 0)]},
)
print(result.random_covariances["study"])
print(result.parameter_intervals["study"][("variance", 0)])
print(result.fit.inference.confidence_intervals)
```

`GEN` 估计随机系数的半正定协方差，`GDIAG` 估计对角方差。`intercept=False` 关闭该随机项的截距，固定效应截距由外层选项控制。分组内的预测列可以随时间或剂量变化。协方差按输入单位返回，`covariance` 可指定某个随机项的整块已知矩阵。多个待估随机项和可选的标量方差分量联合拟合。重合项导致方差分量不可识别时抛出异常。

通过 `variances` 和 `correlations` 可固定单个参数，`None` 或 `NaN` 表示待估。方差按随机设计列顺序输入，含截距时第一个元素对应随机截距。`GEN` 的成对相关按下三角逐列排列。`profile=True` 返回所有可估参数的剖面似然区间，也可按示例中的零起点索引选择。每次固定目标参数并重新拟合其余自由参数。方差的固定值、估计和区间端点均使用原始设计单位。 [metafor 区间说明](https://wviechtb.github.io/metafor/reference/confint.rma.html)

拟合同时包含分类结局和连续随机斜率时，可将同一组 `MetaRandomSlopeTerm` 交给 `meta_multivariate_terms` 的 `random_slopes`。 [联合拟合](meta-multivariate.md#联合拟合结局项与连续随机斜率)

## 参数等值约束

`variance_groups=[None, "paired", "paired"]` 让两列随机斜率在各自原始预测变量的单位上共用同一个方差。`GEN` 的 `correlation_groups` 按 `correlations` 的顺序分组。给出组内一个固定值即可固定整组，多个固定值取其均值。剖面区间固定整组参数。删除重估使用原始预测列，以便在重新缩放后仍保持组内约束。

两种似然均复用 GLS 与现有的系数推断。使用 `test="t", dfs="contain"` 时，按固定调节项在哪些随机分组内保持常数计算自由度。零方差随机系数的相关系数为 `NaN`。 [多层拟合](meta-multilevel.md) · [多结局协方差](meta-multivariate.md)

`meta_influence(result.fit, cluster=cluster)` 会按删除单元重估自由随机斜率协方差和额外方差。原样本预测列的单位在重拟合和留出诊断中保持一致。删后的协方差矩阵按随机项名保存在 `deleted_parameters` 中，用户可按删除单元索引读取。 [影响诊断](meta-influence.md)

四组 metafor 5.0-1 的直接对照覆盖相关随机截距与斜率、无随机截距的两个斜率、交叉 `GEN` 与 `GDIAG` 项、整块固定的协方差、抽样协方差中的跨研究相关及包含性自由度。随机协方差、固定效应系数及对数似然的最大绝对差分别为 `1.12e-7`、`6.40e-9` 和 `3.68e-12`。 [R 脚本](../../validation/meta_random_slopes/oracle.R) · [参考输出](../../validation/meta_random_slopes/expected.json)

三组 metafor 5.2-1 模型核对十二次按站点删除，覆盖联合估计两个斜率项、自由随机截距和整块固定的协方差。Cook 距离、DFBETAS 和学生化删除残差在本机主环境中的最大绝对偏差约为 `4.1e-7`。另验证预测列缩放对边际协方差和删除诊断的影响。 [删除对照](../../validation/meta_random_slopes/influence-expected.json)

三个场景核对五个 90% 剖面似然区间，涵盖固定单个方差、固定相关、交叉随机项和下限为零。区间端点与 metafor 5.2-1 的最大绝对差低于 `7.8e-9`。对角和共享方差在原方差尺度上优化，使零边界有可用于判断收敛的导数。预测列缩放测试同时核对了拟合、区间及删后固定方差。 [参数选择](../../validation/meta_random_slopes/profile-targets.json) · [R 区间基准](../../validation/meta_random_slopes/profile-expected.json)

另三个 metafor 5.2-1 场景对照 `GDIAG` 和 `GEN` 中方差、相关的等值约束，含固定值传播、一个 90% 共享方差区间及四次组删除。两列斜率的输入尺度约为 `2.3` 和 `0.54`。混合拟合入口接收同一个斜率项时，估计和区间也通过对照。固定方差和相关的场景中，Python 按实际估计维度计数，metafor 的参数总数少计两项。 [R 脚本](../../validation/meta_slope_parameter_groups/oracle.R) · [参考结果](../../validation/meta_slope_parameter_groups/expected.json)

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error \
    tests/test_meta_random_slopes.py tests/test_meta_slope_parameter_groups.py
```

## 稀疏拟合

`meta_random_slopes(..., sparse=True)` 可在 ML 和 REML 中使用稀疏矩阵。传入 SciPy 稀疏抽样协方差或额外协方差核也会启用该路径。组内任意两个效应量之间的协方差由两行随机设计和该组的随机系数协方差计算。组外元素无需分配。随机系数自身的低维协方差仍返回普通数组，`result.fit.marginal_covariance` 返回 SciPy 稀疏矩阵。

```python
from biomed_parity.meta_random_slopes import MetaRandomSlopeTerm, meta_random_slopes

result = meta_random_slopes(
    effects, sampling_variances, {"study": MetaRandomSlopeTerm(study, followup)},
    moderators=followup, sparse=True,
)
```

剖面似然每次重拟合时保留稀疏计算。删除诊断在剩余记录上重新估计参数，并按原始分组恢复协方差。大组或强交叉结构仍可能生成很多非零元素，稀疏分解的中间矩阵也可能比输入更密集。

[基准脚本](../../validation/meta_random_slopes/benchmark.py) 生成 3,000 个独立组，每组 4 条记录，核对模拟参数和稀疏存储规模。该场景的性能不能直接外推到单个大组。
