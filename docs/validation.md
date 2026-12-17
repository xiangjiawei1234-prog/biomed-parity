# 验证与复现

## 发布验证

| 版本 | 默认套件 | 实时 R 对照 |
| --- | --- | --- |
| [0.5.0](https://github.com/xiangjiawei1234-prog/biomed-parity/releases/tag/v0.5.0) | 2,488 项通过，184 项跳过。Linux CI 覆盖 Python 3.11、3.12 和 3.13。 | 2,672 项通过，含绘图测试。 |
| [0.4.0](https://github.com/xiangjiawei1234-prog/biomed-parity/releases/tag/v0.4.0) | 2,138 项通过，149 项实时测试按配置跳过。 | 2,259 项通过。28 项因本机参考包缺失或版本不同而跳过。 |

上述实时对照在 macOS arm64 上运行，主要环境为 Python 3.12.7、NumPy 2.1.3、SciPy 1.14.1 和 R 4.5.3，Python 警告按错误处理。两个版本均构建了 wheel 和源码包。`0.5.0` 另从 PyPI 安装验证并运行了 README 示例。[0.5.0 CI](https://github.com/xiangjiawei1234-prog/biomed-parity/actions/runs/46632088423) · [PyPI 发布记录](https://github.com/xiangjiawei1234-prog/biomed-parity/actions/runs/46632907439)

## 开发版验证记录

各次测试结果对应下文标出的 Git 提交。查看某次运行的源码时，可用 `git show <提交哈希>` 核对变更。

开发快照 `9dfb0c8` 的实时对照通过 2,765 项，跳过 24 项绘图测试。主要环境和最低依赖环境的默认套件各通过 2,590 项，跳过 199 项，wheel 和源码包均构建成功。独立环境由 wheel 安装后通过 7 项字符分类和收敛诊断检查。快照 `b6a515f` 的独立安装通过 7 项稀疏模型和随机斜率等值约束检查。快照 `f6954ee` 在独立 Matplotlib 3.11.2 环境中通过四个绘图模块共 35 项，含实时 R 对照。

含两层名义响应插补的开发快照 `8a432e1` 完成 2,771 项实时对照，跳过 24 项绘图测试。主要环境和最低依赖环境各通过 2,595 项默认测试，跳过 200 项。wheel 和源码包均构建成功。

含两层高斯链式联合块的开发快照 `70577c5` 完成 2,777 项实时对照，跳过 24 项绘图测试。主要环境和最低依赖环境各通过 2,600 项默认测试，跳过 201 项。wheel 和源码包均构建成功，独立安装后通过 4 项联合块工作流检查。

含分块对角模型和参数轨迹的开发快照 `65a2bb4` 完成 2,779 项实时对照，跳过 24 项绘图测试。主要环境和最低依赖环境各通过 2,602 项默认测试，跳过 201 项。wheel 和源码包均构建成功，独立安装后通过 7 项高斯联合插补检查。

含独立混合响应入口的开发快照 `03b7504` 完成 2,782 项实时对照，跳过 24 项绘图测试。主要环境和最低依赖环境各通过 2,604 项默认测试，跳过 202 项。wheel 和源码包均构建成功，独立安装后通过 2 项混合响应检查。

含混合命名块的开发快照 `24805f2` 完成 2,785 项实时对照，跳过 24 项绘图测试。主要环境和最低依赖环境各通过 2,606 项默认测试，跳过 203 项。wheel 和源码包均构建成功。独立安装通过 4 项 Python 混合响应检查及 2 项实时 R 检查。另在 Matplotlib 3.11.2 环境中通过 35 项绘图测试，覆盖实时套件跳过的绘图场景。

含簇特异残差结构的快照 `54d6f22` 完成 2,795 项实时对照，其中包括从 CRAN 原版和隔离缓存修正版实时重建的参考数据。跳过 24 项绘图测试。主要环境和最低依赖环境各通过 2,614 项默认测试，跳过 205 项。wheel 和源码包均构建成功。

含共用残差二级响应的快照 `6ef2768` 完成 2,798 项实时对照，跳过 24 项绘图测试。主要环境和最低依赖环境各通过 2,616 项默认测试，跳过 206 项。wheel 和源码包均构建成功，独立安装通过 3 项二级响应检查，含实时 R 对照。

含异质二级响应的快照 `02e8eb3` 完成 2,806 项实时对照，跳过 24 项绘图测试。主要环境和最低依赖环境各通过 2,622 项默认测试，跳过 208 项。wheel 和源码包均构建成功。

含二级响应链式块的快照 `0c7b119` 完成 2,811 项实时对照，跳过 24 项绘图测试。主要环境和最低依赖环境各通过 2,626 项默认测试，跳过 209 项。wheel 和源码包均构建成功，独立安装通过 5 项掩码与链式块检查，含实时 R 调用。

含高斯和二项 probit 分析模型的快照 `ae85b63` 完成 2,815 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,628 项默认测试，跳过 211 项。wheel 和源码包均已构建。

含序数 probit 分析模型的快照 `dd1cf0a` 完成 2,818 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,630 项默认测试，跳过 212 项。wheel 和源码包均已构建，独立安装通过 3 项序数检查。带 Matplotlib 3.11.2 的独立测试通过 35 项，覆盖基础环境跳过的绘图场景。

含高斯随机斜率分析模型的快照 `e80ce6b` 完成 2,824 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,634 项默认测试，跳过 214 项。wheel 和源码包均已构建，独立安装通过 4 项高斯混合检查。最低依赖环境另完成 6 项混合模型检查，包含两个实时 R 对照。

二项混合模型快照 `9e78626` 完成 2,827 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,636 项默认测试，跳过 215 项。wheel 和源码包均已构建。

Cox 快照 `da604d6` 完成 2,831 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,639 项默认测试，跳过 216 项。序数混合快照 `57f5611` 完成 2,834 项实时对照，跳过 24 项绘图测试。两套环境各通过 2,641 项默认测试，跳过 217 项。两个快照的 wheel 和源码包均已构建。

异质混合快照 `59100fe` 在两套环境各通过 5 项检查，包括 CRAN 原版和自由度续传构建的实时对照。相关随机截距 Cox 的两套环境各通过 8 项针对性检查，包含实时 `coxme` 对照。共享部分似然改动另通过 101 项 Cox 和多状态回归检查，含实时 R 对照。

含异质协变量残差和相关随机截距 Cox 的快照 `e52d1f3` 完成 2,847 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,651 项默认测试，跳过 220 项。wheel 和源码包均已构建，独立安装通过 8 项 `coxme` 检查。连续簇级协变量快照 `e49341e` 在两套环境各通过 3 项针对性检查，含实时 R 对照。

含连续与名义簇级协变量的快照 `0d63e25` 完成 2,852 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,654 项默认测试，跳过 222 项。wheel 和源码包均已构建。快照 `ce97c81` 在两套环境各通过 6 项簇级 probit 与参数轨迹检查，均含实时 R 对照。

复杂抽样混合 Cox 快照 `f3c3bf6` 完成 2,864 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,662 项默认测试，跳过 226 项。wheel 和源码包均构建成功。wheel 在最低依赖环境独立安装后通过 14 项 Cox 检查，包含两套混合效应 R 参考。附加病例权重快照 `62b7b84` 在两套环境各通过 7 项复杂抽样混合 Cox 检查，含实时 R 对照。

含异质簇级 probit 插补的快照 `727dc00` 完成 2,869 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,665 项默认测试，跳过 228 项。wheel 和源码包均已构建。

显式随机设计快照 `e6fedce` 完成 2,882 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,675 项默认测试，跳过 231 项。wheel 和源码包均已构建。wheel 在最低依赖环境独立安装后通过 32 项检查，含左进入 Cox 插补及两套混合 Cox 的实时 R 对照。修复实时随机设计测试使用的源数据路径后，临时目录中运行的独立检查也通过。

高斯协方差核快照 `d3d0496` 完成 2,900 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,688 项默认测试，跳过 236 项。wheel 和源码包均已构建。wheel 在最低依赖环境和仓库外工作目录独立安装后，通过 50 项 Cox 插补、混合 Cox 及 `lmekin` 检查，含实时 R 对照。

含 Efron 并列插补、Brewer 多阶段 PPS 与列线图绘图的快照 `f415f42` 完成 2,908 项实时对照，跳过 26 项可选绘图测试。主要与最低依赖环境各通过 2,695 项默认测试，跳过 239 项。14 项回归和构建任务全部退出为 0，wheel 和源码包均已构建。

含四种精确二项停止排序置信集合的快照 `3b282db` 完成 2,939 项实时对照，跳过 27 项测试。两套依赖环境各通过 2,724 项默认测试，跳过 242 项。14 项回归与构建任务全部通过。含新版 gsDesign 反演和中位数集合的快照 `e4c0995` 已构建 wheel 与源码包，wheel 在仓库外按最低依赖独立安装，通过 67 项精确二项检查，含实时 R。

含新版 gsDesign 精确二项反演的快照 `1d2b328` 完成 2,967 项实时对照，跳过 27 项。两套依赖环境各通过 2,749 项默认测试，跳过 245 项。14 项回归与构建任务全部通过。

含 MaxCombo 自动无效花费、有序回归公式和 `Ocens` 删失公式的快照 `12f4f14` 完成 2,989 项实时对照，跳过 27 项。两套依赖环境各通过 2,769 项默认测试，跳过 247 项。14 项回归与构建全部通过。

含有序簇公式、受限交互、混合 Cox 拉普拉斯诊断和条件生存的快照 `20b5ce6` 完成 3,006 项实时对照，跳过 27 项。两套依赖环境各通过 2,784 项默认测试，跳过 249 项。14 项回归与构建全部通过。

快照 `dfee98b` 的 14 项回归及构建通过。主环境及最低依赖环境各通过 3,288 项默认测试、跳过 284 项。实时 R 对照通过 3,539 项、跳过 33 项。使用 Matplotlib、statsmodels、lifelines 补跑全部涉及的 7 个测试文件，112 项通过，含上述 33 项。已核对 wheel 和源码包。此快照包含比例风险诊断，早于自动惩罚样条拟合和共享脆弱性模型。

快照 `c6d959c` 的 14 项回归及构建通过。默认及最低依赖环境各通过 3,206 项、跳过 278 项。实时 R 对照通过 3,452 项、跳过 32 项。使用相同快照在 Matplotlib 3.11.2、statsmodels 0.15.0、lifelines 0.30.3 环境补跑涉及的 6 个测试文件，58 项全部通过，覆盖这 32 项跳过。已核对 wheel 和源码包。该快照早于配对一致性第二种规则优化、二分类 NRI、IDI 和比例风险诊断。

快照 `c91b70c` 的 14 项回归及构建通过。两套环境各通过 3,118 项默认测试、跳过 274 项。实时 R 套件通过 3,361 项、跳过 31 项。已核对 wheel 和源码包。该快照早于混合模型合并、HARE 和 Hmisc 配对一致性。

快照 `e5f7f13` 的 14 项回归及构建通过。两套环境各通过 3,089 项默认测试、跳过 269 项。实时 R 套件通过 3,329 项、跳过 29 项。已核对 wheel 和源码包。该快照早于流式标准误、Markov 检验扩展及模型对象合并。

快照 `91dac7e` 的 14 项回归及构建通过。两套环境各通过 3,069 项默认测试、跳过 265 项。实时 R 套件通过 3,305 项、跳过 29 项。已核对 wheel 和源码包。该快照早于盲态更新和 Cox 删失权重。

快照 `f8326a7` 的 14 项回归及构建通过。两套环境各通过 3,028 项默认测试、跳过 263 项。实时 R 套件通过 3,262 项、跳过 29 项。已核对 wheel 和源码包。该快照早于两阶段重估及期中事件预测。

快照 `9ed8cb5` 的 14 项回归及构建通过。两套环境各通过 2,986 项默认测试、跳过 263 项。实时 R 套件通过 3,220 项、跳过 29 项。已核对 wheel 和源码包。

快照 `01ff4a0` 已包含 Fine–Gray 删失分组优化。14 项回归及构建通过，两套环境各通过 2,933 项默认测试、跳过 260 项。实时 R 套件通过 3,164 项、跳过 29 项。wheel 和源码包均已生成。

快照 `2ae32f9` 已包含二分类与有序回归重采样扩展。14 项回归及构建通过，两套依赖环境各通过 2,902 项默认测试、跳过 259 项，实时 R 套件通过 3,132 项、跳过 29 项。已构建 wheel 与源码包。

含原生 Fine–Gray 时变效应的快照 `bba7291` 启用实时 R 对照后通过 3,070 项，跳过 27 项。两套依赖环境各通过 2,843 项默认测试，跳过 254 项。14 项回归与构建全部通过，已生成 wheel 和源码包。

含稀疏 Gaussian 混合模型的快照 `75f9fd4` 启用实时 R 对照后通过 3,035 项，跳过 27 项。两套依赖环境各通过 2,813 项默认测试，跳过 249 项。14 项回归与构建全部通过，已生成 wheel 和源码包。

含混合 Cox 边际生存和条件生存区间的快照 `b9aa2b1` 启用实时 R 对照后通过 3,012 项，跳过 27 项。两套依赖环境各通过 2,790 项默认测试，跳过 249 项。14 项回归与构建全部通过，已生成 wheel 和源码包。

含两相抽样和精确 PPS 方差的快照 `71e988f` 完成 2,888 项实时对照，跳过 24 项绘图测试。主要和最低依赖环境各通过 2,679 项默认测试，跳过 233 项。wheel 和源码包均已构建。

将 CRAN 的 metafor 5.2-1 安装在独立 R 库后，八个 Meta 分析实时测试全部通过，涵盖抽样协方差、影响诊断、多层和多结局回归、预测、随机斜率、空间距离和区间。仓库内的原始参考快照保留记录的 metafor 5.0-1 版本。 [CRAN 版本](https://cran.r-project.org/web/packages/metafor/index.html)

## 方法对照

各方法的参考输入使用人工构造数据。版本、统计口径和容差见对应方法页。

| 统计入口 | R 参考 | 覆盖 |
| --- | --- | --- |
| [生存曲线比较](methods/survdiff.md) | survival 3.8-6 | 17 份固定输入及 100 组有种子的随机输入。含分层、近并列事件和单样本参照 |
| [生存曲线比较公式](methods/survdiff-formula.md) | survival 3.8-6 | 81 组公开公式调用，含九种分位数、秩、标准化、六类参考分布、极端尾概率、行政截尾、零事件、逐行极值、数值分段、序列及 NA 与 NaN 的分别匹配，核对命名参数、零计数层、边界、优先级、偏移及统计结果。两套环境各通过 163 项生存、有序公式、竞争风险与目录检查 |
| [生存曲线比较报告](methods/survdiff-reporting.md) | survival 3.8-6 | 10 组原生输出，含单样本、分层、无事件及缺失行 |
| [单评分与配对一致性](methods/hmisc-concordance.md) | Hmisc 5.3-1 | 11 组，核对 Dxy、标准误、配对方向、不确定对、并列和近似并列 |
| [连续 NRI 与 IDI](methods/hmisc-improvement.md) | Hmisc 5.3-1 | 7 组，含事件与非事件分解、零方差、单例组和正态区间 |
| [比例风险诊断](methods/cox-zph.md) | survival 3.8-6、coxme 2.2-22 | 9 组主对照、5 组冗余列、5 组惩罚、6 组固定方差混合模型、1 组独立估计双核方差、3 组估计非结构化协方差。另核对自然样条诊断曲线 |
| [Cox 惩罚样条](methods/cox-pspline.md) | survival 3.8-6 | 5 组固定参数及目标自由度、6 组信息准则、4 组多项联合搜索和预测 |
| [共享脆弱性](methods/cox-frailty.md) | survival 3.8-6 | 16 组固定方差、7 组自动估计、11 组目标自由度及信息准则。另核对重尾非单调算例选出的条件拟合 |
| [ROC DeLong](methods/roc-delong.md) | pROC 1.19.1 | 28 个 AUC、区间、配对及不配对场景 |
| [部分 AUC 与 Bootstrap](methods/roc-bootstrap.md) | pROC 1.19.1 | 41 个完整/部分面积场景，61 次指定分层重抽样，含配对 Bootstrap 检验 |
| [ROC 坐标与阈值区间](methods/roc-thresholds.md) | pROC 1.19.1 | 47 个坐标场景与 13 个固定重抽样区间场景；8214 行快照，坐标字段逐位一致 |
| [固定操作点 ROC 比较](methods/roc-point-test.md) | pROC 1.19.1、MASS 7.3-65、logcondens 2.1.9 | 9 个场景和 387 次抽样，核对经验与平滑曲线、配对与独立比较 |
| [Venkatraman 全曲线比较](methods/roc-venkatraman.md) | pROC 1.19.1 | 9 组、247 次 R 置换和 59 次合并比率复查，含六种并列秩方法 |
| [ROC 自定义密度](methods/roc-custom-density.md) | pROC 1.19.1、MASS 7.3-65 | 6 组点估计与 5 种 Bootstrap 路线，含似然参数、协方差和 135 次固定抽样 |
| [平滑 ROC 带宽选择](methods/roc-bandwidth.md) | R stats、pROC 1.19.1 | 12 组带宽、5 条曲线、4 个重采样设置和 112 次实际重拟合 |
| [平滑 ROC](methods/roc-smoothing.md) | pROC 1.19.1 | 41 个场景，含二正态、七种核密度、给定密度表、完整和部分 AUC，以及旧版网格 |
| [ROC 绘图](methods/roc-plot.md) | pROC 1.19.1、ggplot2 | 12 组基础图，以及两种尺度下的叠加曲线、部分 AUC 面积、逐点置信多边形与误差条 |
| [对数凹 ROC](methods/roc-smoothing.md#对数凹密度-roc) | pROC 1.19.1、logcondens 2.1.9 | 11 组，覆盖原估计和高斯卷积、完整与部分 AUC 及常数分数拒绝 |
| [参数分布平滑 ROC](methods/roc-parametric.md) | pROC 1.19.1、MASS 7.3-65 | 17 个场景，含正态、对数正态、指数及混用分布 |
| [平滑 ROC 的 Bootstrap 推断](methods/roc-smooth-bootstrap.md) | pROC 1.19.1、MASS 7.3-65 | 19 个场景，含 AUC 和指定特异度的灵敏度区间及旧网格 |
| [配对平滑 ROC 检验](methods/roc-smooth-bootstrap.md#配对平滑-auc-检验) | pROC 1.19.1 | 6 组与 283 次固定重抽样，核对完整与部分 AUC、标准误、检验与遗漏数 |
| [独立样本平滑 ROC 检验](methods/roc-smooth-bootstrap.md#独立样本平滑-auc-检验) | pROC 1.19.1、MASS 7.3-65 | 5 组与 215 对独立重抽样，核对标准误、三种备择和 22 次联合遗漏 |
| [对数凹平滑推断](methods/roc-smooth-bootstrap.md#对数凹密度推断) | pROC 1.19.1、logcondens 2.1.9 | 8 组、354 次固定抽样，含区间、两种样本设计和 38 次联合遗漏 |
| [多分类 AUC](methods/roc-multiclass.md) | pROC 1.19.1 | 23 个场景，核对总体平均、类别对、方向和类别特异评分 |
| [两臂 RMST](methods/rmst2.md) | survRM2 1.0-4 | 14 组未调整和协变量调整输入 |
| [两臂 RMST 文本报告](methods/rmst-reporting.md) | survRM2 1.0-4 | 18 份公开打印输出，核对表格、标签与舍入数值 |
| [RMST 曲线数据](methods/rmst-curves.md) | survRM2 1.0-4、survival 3.8-6 | 14 组阶梯、阴影坐标及 Kaplan–Meier 点态区间 |
| [RMST 双臂绘图](methods/rmst-plot.md) | survRM2 1.0-4 | 14 组、28 臂，核对 Matplotlib 阶梯和填色顶点，含无界面导出 |
| [组序贯设计](methods/group-sequential.md) | gsDesign 3.11.0 | 13 个边界案例，含对称双侧、约束性和非约束性无效边界、越界概率与条件把握度。极端花费及密集期中分析另核对积分误差 |
| [生存终点样本量与日历](methods/group-sequential-survival.md) | gsDesign 3.11.0、4.0.0 | 15 个固定和组序贯场景，含分层入组、不同脱落率、事件目标和日历反算。新增 6 个 6 型、8 型场景，核对无效与伤害花费、首次停止概率和精确二项转换 |
| [非比例风险加权 log-rank](methods/group-sequential-weighted-logrank.md) | gsDesign2 1.2.0、npsurvSS 1.1.0、mvtnorm | 5 个分层、非恒定风险或分段脱落的设计，独立核对得分矩、边界与越界概率 |
| [加权 log-rank 样本量反算](methods/group-sequential-weighted-logrank-design.md) | gsDesign2 1.2.0、独立 R 求根 | 5 组连续入组量设计，核对分析时间、事件数、越界概率及目标把握度 |
| [加权 log-rank 漂移变号](methods/group-sequential-weighted-logrank-design.md) | 独立 R 风险集与条件正态积分 | 3 个把握度目标，核对首次及末次达到目标的入组量、漏过倍增样点的窄可行区间、最小可行整数倍数及无解情形。两套环境各通过 53 项相关检查 |
| [加权 log-rank 无效界花费](methods/group-sequential-futility-spending.md) | gsDesign2 1.2.0 | 4 组自动边界及 1 组样本量反算，含两种花费假设、约束性、跳期和自定义累计花费 |
| [正态序贯伤害界](methods/group-sequential-harm.md) | gsDesign2 1.2.0、mvtnorm | 4 组固定及花费型伤害界，含单独监测和主试验分项概率 |
| [MaxCombo 越界与样本量](methods/group-sequential-maxcombo.md) 与 [固定日历反算](methods/group-sequential-maxcombo-design.md) | gsDesign2 1.2.0、独立 R 计算 | 5 个协方差和越界案例及 4 个固定日历反算案例，均含公开入口对照 |
| [混合符号漂移的 MaxCombo 反算](methods/group-sequential-maxcombo-design.md) | 独立 R 风险集及多元正态积分 | 3 个场景，覆盖不同期次启用不同权重、每期监测两个组件、同一期权重漂移符号相反、连续首个根与整数最小可行入组量。两套环境各通过 81 项相关检查 |
| [MaxCombo 自动无效花费](methods/group-sequential-maxcombo.md#效能与停止规则) | gsDesign2 1.2.0 与独立 R 风险集及联合正态积分 | 四组停止方案及公开接口的实际信息时钟。零假设和备择花费反算另核验约束、非约束和漂移变号，含连续与整数方案。两套环境各通过 54 项相关检查，含实时 R |
| [观察数据的 MaxCombo](methods/maxcombo-test.md) 与 [序贯检验](methods/maxcombo-sequential.md) | maxcombo 1.0、simtrial 1.1.0、独立 R | 6 组单期与 5 组序贯案例，含协方差、条件花费及界值 |
| [组序贯重复推断](methods/group-sequential-inference.md) | gsDesign 3.11.0 | 10 组重复及序贯 p 值与正态重复区间 |
| [组序贯预测把握度](methods/group-sequential-predictive.md) | gsDesign 3.11.0、独立 R | 6 组期中更新后的逐期概率，含极端 Z 值对数计算 |
| [精确二项组序贯](methods/group-sequential-binomial.md) | gsDesign 3.11.0 | 10 组越界、条件概率、伤害、整数疗效界和 SPRT |
| [精确二项疗效推断](methods/group-sequential-binomial-inference.md) | gsDesign 3.11.0、4.0.0 | 6 组重复和序贯 p 值及区间，5 组固定期次 Clopper–Pearson 区间 |
| [精确二项停止排序](methods/group-sequential-binomial-inference.md#停止后的精确推断) | 独立 R 全路径枚举 | 六组停止情形，四种排序 p 值、各期尾部概率与阶段排序区间。两套环境各通过 69 项精确二项检查，含实时 R |
| [精确二项置信集合](methods/group-sequential-binomial-inference.md#任意排序的置信集合) | 独立 R 增量枚举 | 九组停止情形，核对分离的得分及似然比区间、仅包含排序并列点的集合、单侧区间和零或全事件。两套环境各通过 89 项精确二项检查，含实时 R |
| [精确二项中位数估计](methods/group-sequential-binomial-inference.md#中位数估计) | gsDesign 4.0.0 源码 `7474926`、独立 R 枚举 | 七组重复与序贯中位数估计，包括零事件、重复计数、非单调拒绝、不同花费与报告尺度。六组另核对阶段排序的停止中位数。两套环境各通过 101 项精确二项检查，含实时 R |
| [精确二项停止中位数集合](methods/group-sequential-binomial-inference.md#中位数估计) | 独立 R 增量枚举与 Beta 分位数 | 四种排序的 0.5 尾部反演。R 覆盖得分排序单点和似然比排序分离区间。两套环境各通过 27 项置信集合测试 |
| [精确二项花费凸包反演](methods/group-sequential-binomial-inference.md#整数检验与反演) | gsDesign 4.0.0 源码 `7474926` | 四组区间和四组 p 值，含拒绝后重新接受、零事件、重复评审、镜像检验、自定义花费与预算耗尽。两套环境各通过 110 项精确二项检查及 1 项目录检查 |
| [精确二项花费与整数反算](methods/group-sequential-binomial-spending.md) | gsDesign 4.0.0 | 6 组第 1、4、6、8 类停止界及生存计划转换，26 个候选事件数含非单调把握度 |
| [逻辑回归验证](methods/logistic-validation.md) | rms 8.2-1 | 3 份数据及 R 选出的 53 次固定抽样。核对 11 个性能指标 |
| [病例加权逻辑回归验证](methods/logistic-validation.md#病例加权) | 独立 R `glm.fit`、rms 8.2-1 行为检查 | 2 组 18 次成功重拟合，11 个性能指标与区间 |
| [二分类校准曲线](methods/logistic-calibration-curve.md) | rms 8.2-1，Hmisc 5.3-1 | 5 组输入和 62 次重采样，含普通 Bootstrap、.632、交叉验证与随机化 |
| [限制性三次样条](methods/restricted-cubic-splines.md) | Hmisc 5.3-1，rms 8.2-1 | 19 组固定输入，并在 540 组随机输入上核对自动选结点 |
| [预测网格与置信带](methods/rms-prediction.md) | rms 8.2-1、multcomp 1.4-31 | 12 组数值与名义因子、样条、参考归零、Cox 定中心、点态与同时区间 |
| [列线图分值、刻度和绘图](methods/nomogram.md) | rms 8.2-1、R `pretty` | 4 组显式和自动刻度，10 个刻度范围，含样条、分类交互及代表性和逐行模型区间。两套 Matplotlib 环境各通过 10 项检查，含实时 R、区间、画布渲染和标签间距。绘图回归另通过 59 项 |
| [二元惩罚似然拟合](methods/rms-logistic.md) | rms 8.2-1 | 13 组系数、惩罚、协方差、有效自由度、加权和偏移量 |
| [有序累积概率回归](methods/rms-ordinal.md) | rms 8.2-1 | 7 组、五种链接及 511 阈值特例，含权重、偏移量、协方差和类别预测 |
| [列线图重采样区间](methods/nomogram.md#bootstrap-百分位区间) | rms 8.2-1 `bootcov`、R `quantile` | 两组各 59 次重拟合，核对各预测轴和线性预测轴分值、标准误与两级区间。绘图环境 14 项通过，最低依赖环境 9 项通过、5 项可选绘图跳过，均含实时 R |
| [列线图分页](methods/nomogram.md#分页绘图) | rms 8.2-1 `plot.nomogram` | 四组模型各两种分页方式，核对实际绘图的页数和纵坐标。Matplotlib 3.11.2 环境通过 12 项列线图及目录检查，含实时 R |
| [二分类与有序结局重采样](methods/logistic-validation.md#重采样方法) | rms 8.2-1 | 两类结局各 5 折、24 次 .632 和 12 次置换，另有 12 次分层有序结局抽样。核对有效次数、区间、校正值与筛选记录 |
| [删失结局内部验证](methods/rms-ordinal-validation.md#删失结局的内部验证) | rms 8.2-1 `validate.orm` | 右删失和混合删失共 20 次抽样，逐列核对五项指标，另以穷举配对核对并列时间与预测。两套环境各通过 113 项相关检查，含实时 R |
| [有序回归固定时点校准](methods/rms-ordinal-calibration.md) | rms 8.2-1 `calibrate.orm` | 14 组、122 次重拟合，覆盖完整与右删失结局、四种平滑设置（含 HARE）、筛选、自动网格和四折验证。逐行预测及 11 列输出绝对容差 1e-8 |
| [有序结局内部验证](methods/rms-ordinal-validation.md) | rms 8.2-1 `validate.orm` | 六组 72 次抽样，逐项核对筛选结果、六项指标、90% 区间和有效次数，最大绝对差小于 3e-11。两套环境各通过 110 项相关检查，含实时 R |
| [有序回归逐阈值拟合优度](methods/rms-ordinal.md#逐阈值拟合优度) | rms 8.2-1 `residuals.orm` | 十组普通公式、两组簇公式。固定 R 系数后，簇模型五个诊断字段绝对差均小于 2e-11。两套环境各通过 102 项相关检查，含实时 R |
| [有序回归公式与预测](methods/rms-ordinal.md#公式缺失行与预测) | rms 8.2-1 的 `orm`、`orm.fit` | 五组公式，核对设计与筛选行、系数、协方差和新数据概率。最大差分别为 `2.7e-15`、`1.5e-12`、`1.3e-10`、`2.6e-13`。两套环境各通过 105 项有序回归及公式相关检查 |
| [有序回归受限交互](methods/rms-ordinal.md#公式缺失行与预测) | rms 8.2-1 公开 `orm` | 三组 `%ia%` 设计，核对样条和因子编码、五列受限样条交互的顺序、系数、协方差与预测。两套环境各通过 116 项相关与目录检查 |
| [有序回归自定义变换](methods/rms-ordinal.md#自定义变换) | rms 8.2-1 的 `gTrans`、`orm` | 两组核对逻辑列、分段线性项、非线性受限交互、缺失行、拟合与预测。两套环境各通过 114 项有序回归、生存公式与目录检查 |
| [有序结局删失回归](methods/rms-ordinal.md#删失或只观察到区间的结局) | rms 8.2-1、独立 R 似然 | 3 组、两种单侧端点口径，含区间、权重、协方差及有序标签 |
| [有序删失公式](methods/rms-ordinal.md#删失或只观察到区间的结局) | rms 8.2-1 公开 `orm(Ocens(...))` | 两组，包括纯右删失与混合删失。核对自动支持、缺失行、拟合、协方差及新数据；两套环境各通过 36 项相关与目录检查 |
| [有序删失自动支持](methods/ordinal-censoring.md) | rms 8.2-1、独立 R 拟合 | 6 组支持编码，含右删失尾部、区间合并、无精确值及两种回归端点口径 |
| [有序模型簇随机效应](methods/rms-ordinal-mixed.md) | rms 8.2-1、独立 R 积分 | 7 组五链接边际拟合，含带符号混合尺度、权重、高方差、小簇与模型预测 |
| [有序簇模型公式](methods/rms-ordinal-mixed.md#公式接口) | rms 8.2-1 的 `orm`、R Gauss–Hermite 积分 | 普通随机截距和负第二尺度两组，核对遗漏行、带偏移的拟合和两类预测。两套环境各通过 112 项有序回归、公式和目录检查 |
| [惩罚网格及连续优化](methods/rms-penalty.md) 与 [连续选择](methods/rms-penalty-optimization.md) | rms 8.2-1、独立 R 优化 | 7 组 38 个网格点与 6 组连续案例，含权重、偏移量、目标自由度和 Gray 协方差 |
| [按变量组快速向后筛选](methods/rms-fastbw.md) | rms 8.2-1、R `lm.fit` | 8 组及 22 个筛选步骤，含 9 次 OLS 直接重拟合 |
| [偏移量与逻辑回归验证](methods/logistic-validation.md#已知偏移量) | rms 8.2-1 `fastbw` 和 R `glm.fit` | 八次加权重抽样，核对筛选与不筛选的 11 项指标，另测偏移平移和全部斜率移除。两套环境各通过 99 项相关检查，含实时 R |
| [重采样内的变量筛选](methods/rms-backward-validation.md) | rms 8.2-1 | 56 次重抽样，含不等簇、频数权重与仅截距模型，核对保留组、11 项指标和区间。两套环境各通过 96 项相关检查，含实时 R |
| [标量及多参数合并](methods/mi-pooling.md) | mice 3.19.0，mitml 0.4-5 | 11 组标量推断、8 组总协方差及 D1/D2、4 组 D3/D4 嵌套似然 |
| [链式插补](methods/chained-imputation.md) | mice 3.19.0、nnet 7.3-20、MASS 7.3-65 | 3 组确定性链逐值对照、5 组原条件模型分布及 6 组多分类概率 |
| [两层条件插补](methods/multilevel-imputation.md) | mice 3.19.0、pan 2.0 | 8 组设计逐项、6 组独立抽样分布矩，以及两种模型在完整链式入口的均值 |
| [两层二元插补](methods/multilevel-binary.md) | mice 3.19.0 与 3.20.0、lme4 2.0-1 | 8 组拟合，含相关随机斜率、秩亏协方差、显式截距与无截距，核对插补分布 |
| [两层名义分类插补](methods/multilevel-nominal.md) | jomo 2.7-6 | 三分类随机截距及四分类随机斜率，核对散发缺失、整簇缺失和同簇预测关联 |
| [两层多响应高斯联合插补](methods/multilevel-gaussian-block.md) | pan 2.0 | `pan` 与 `pan.bd` 三响应模型，各核对 15 项预测矩、固定系数和两套协方差参数的抽样均值 |
| [两层混合响应联合插补](methods/multilevel-mixed-jomo.md) | jomo 2.7-6 | 两个连续、一个二分类和一个三分类响应，核对散发与整簇缺失下 16 项预测矩 |
| [簇特异残差协方差](methods/multilevel-mixed-jomo.md#簇特异残差协方差) | jomo 2.7-6 原版与缓存修正版 | 固定及随机混合模型各 14 项预测矩，共用、固定及随机连续模型各 10 项。核对原版缺失模式缓存与按簇使用协方差的差异 |
| [行级与簇级响应联合插补](methods/jomo-cluster-responses.md) | jomo 2.7-6 `jomo2com` 与 `jomo2hr` | 58 簇，共用结构核对 11 项预测矩。固定与随机结构各核对 13 项预测矩，含原版及缓存修正版 |
| [与分析模型相容的联合插补](methods/jomo-substantive.md) | jomo 2.7-6 `jomo.lm`、`jomo.glm`、`jomo.polr`、`jomo.lmer`、`jomo.glmer`、`jomo.clmm` | 单层高斯、二项及序数 probit 分别核对 15、14 和 16 项指标。共用协方差混合模型另核对完整病例先验、缺失暴露随机斜率，以及高斯 18 项、二项 18 项和序数 24 项预测、重拟合或后验统计量 |
| [Cox 分析模型相容插补](methods/jomo-substantive.md#cox-比例风险分析模型) | jomo 2.7-6 `jomo.coxph` 的隔离状态保护构建 | 13 项插补及逐份重拟合量，另以逐个风险集核对 Breslow 与顺序并列规则 |
| [左进入的 Cox 相容插补](../validation/jomo_substantive_cox/README.md#左进入和并列事件) | survival 3.8-6 和独立 R 抽样器 | 9 项预测和拟合量，以及直接重建风险集。主要和最低依赖环境各通过 7 项 Cox 插补检查，包括实时对照 |
| [时变协变量和共享基线的 Cox 相容插补](../validation/jomo_substantive_cox/README.md#时变协变量与共享基线插补) | survival 3.8-6 和独立整人 R 抽样器 | 11 项预测和拟合量，以及逐风险集和整人更新。两套环境各通过 10 项 Cox 插补检查，含实时 R |
| [Efron 并列的 Cox 相容插补](../validation/jomo_substantive_cox/README.md#时变协变量与共享基线插补) | survival 3.8-6 和独立整人 R 抽样器 | 11 项预测和拟合量、并列死亡权重、左进入和整个参与者的候选更新。两套环境各通过 13 项 Cox 插补检查，含实时 R |
| [簇特异协变量残差的混合分析插补](methods/jomo-substantive.md#协变量的簇特异残差) | jomo 2.7-6 `jomo.lmer` 原版及自由度续传构建 | 22 项预测和重拟合统计量，含高低残差组，并核对两个 R 选项的同义行为 |
| [簇级协变量的混合分析插补](methods/jomo-substantive.md#簇级协变量) | jomo 2.7-6 `jomo.lmer` 的 `level` 参数 | 42 簇，连续场景 23 项、连续与名义联合场景 19 项预测和重拟合统计量，覆盖整簇缺失、共享值和跨层交互 |
| [簇级协变量的 probit 分析和抽样轨迹](methods/jomo-substantive.md#簇级协变量) | jomo 2.7-6 `jomo.glmer`、`jomo.clmm` 及 `MCMCchain` | 二项 21 项、序数 27 项预测和后验统计量，高斯协变量联合模型另核对 14 项抽样量 |
| [异质残差与簇级协变量的 probit](../validation/jomo_substantive_mixed/README.md#簇级协变量与异质残差) | jomo 2.7-6 `jomo.glmer`、`jomo.clmm` 原版长链和隔离构建 | 两套环境各通过 4 项保存和实时对照，核对二项 23 项、序数 29 项预测和后验量。另通过尺度更新顺序检查及 10 项原有异质插补实时回归 |
| [相关随机截距 Cox](methods/coxme-covariance.md) | coxme 2.2-22 | 单核、多核、固定和估计尺度，以及延迟入组、Efron 并列、分层和病例权重。另对照 SurPyval 的普通分组模型 |
| [混合 Cox 固定效应与整体检验](methods/coxme-covariance.md#固定效应与整体检验) | coxme 2.2-22 的 `summary`、`vcov` | 六组模型，每组核对三个固定对比和两种整体检验。另按相同核尺度核对有效自由度。两套环境各通过 30 项模型和目录检查 |
| [复杂抽样混合 Cox](methods/survey-mixed-cox.md) | svycoxme 1.0.0、coxme 2.2-22、survey 4.5 | 两阶段 Taylor、亚总体、附加病例权重、两类重复权重、分层模型影响量和相关随机截距。主要和最低依赖环境各通过 7 项检查，含实时 R |
| [混合 Cox 的已知偏移](methods/coxme-covariance.md) | coxme 2.2-22、survival 3.8-6、svycoxme 1.0.0、survey 4.5 | 两套环境各通过 19 项常规与复杂抽样混合 Cox 检查，含偏移的零模型、Taylor 与重复权重。共享风险集另通过 129 项 Cox 和多状态回归 |
| [混合 Cox 的显式随机设计](methods/coxme-covariance.md#相关斜率与交叉效应) | coxme 2.2-22 `coxmeMlist` | 相关中心随机截距及斜率、交叉实验室效应和核重排。两套环境各通过 22 项常规与复杂抽样混合 Cox 检查，含实时 R |
| [混合 Cox 的拉普拉斯积分误差](methods/coxme-covariance.md#拉普拉斯积分误差) | coxme 2.2-22 `refine.n` 与独立 R 一维积分 | 两种采样及标准误，覆盖 Breslow、加权 Efron、左进入、分层和偏移。两套环境各通过 94 项 Cox 与目录检查，含实时 R |
| [混合 Cox 的新数据条件生存](methods/coxme-covariance.md#新数据的条件生存) | survival 3.8-6 `coxph`、`survfit` | 两组，包括估计的分层基线、相关随机效应、偏移和给定入组后的条件曲线，另核对无事件层和极端风险分母。两套环境各通过 98 项 Cox 与目录检查 |
| [Fine–Gray 多时变项](methods/competing-risks.md#多个连续时变项的性能) | cmprsk 2.2-12 | [四组 24 个时变系数的对照](../validation/fine_gray/wide.R)，含无固定项、连续或并列时间及分组删失。3,600 人基准的拟合加速 2.21 至 6.11 倍。 |
| [Fine–Gray 连续时变效应](methods/competing-risks.md#时变效应) | cmprsk 2.2-12 | 360 行、22 个固定项与 2 个连续时变项，核对系数、协方差、信息、残差、基线跳跃、似然及预测。[性能脚本](../validation/fine_gray/benchmark.py) 参数 `2000 --continuous` 在主环境单线程测得 662 个事件时点、24 项拟合含方差用时 0.255 秒。参数 `3000 --grouped` 测得 80 个删失组、8 项拟合含方差 0.459 秒，进程峰值 36.4 MiB |
| [Fine–Gray 时变效应](methods/competing-risks.md#时变效应) | cmprsk 2.2-12 和 riskRegression 2026.03.11 | 七组时变模型及 FGR 公式预测，含无固定项、分组删失、并列和分段函数。另测 14 个系数与逐时点算法一致。两套环境各通过 101 项相关检查，含实时 R。单线程 20 万行、三列固定项与两列分段时变项，拟合含方差 1.061 秒，三时点全队列预测 0.050 秒，峰值 414.9 MiB |
| [Fine–Gray 公式](methods/competing-risks.md#公式与因子水平) | riskRegression 2026.03.11 `FGR`、cmprsk 2.2-12 | 主效应、因子交互、分组删失和新数据，含子集与缺失。两套环境各通过 85 项相关检查，含实时 R |
| [原生 Fine–Gray](methods/competing-risks.md#finegray-回归) | cmprsk 2.2-12 `crr` 和 `predict.crr` | 五组普通、分组、并列、无删失及浮点近邻事件。两套环境各通过 14 项相关检查，含实时 R。[性能脚本](../validation/fine_gray/benchmark.py) 在主环境单线程运行，三列、三组、20 万行、87,277 个事件时点，拟合及方差共 0.400 秒，三时点全队列预测 0.008 秒，进程峰值约 223 MiB |
| [混合 Cox 方差尺度区间](methods/coxme-covariance.md#方差尺度区间) | coxme 2.2-22 固定尺度复拟合、R `optimize` 与 `uniroot` | 单核与双核 90% 区间，含固定尺度排除、核单位变换和三参数二次型。两套环境各通过 80 项混合模型与目录检查，含实时 R |
| [混合 Cox 边际生存区间](methods/coxme-covariance.md#边际生存) | R 正态积分和中心差分 | 48 个时点组合，核对累计风险和生存标准误、90% 逐点上下限。另测入组前后风险增量相差约 22 个数量级的情形。两套环境各通过 76 项混合模型和目录检查，含实时 R |
| [混合 Cox 的边际生存](methods/coxme-covariance.md#边际生存) | R `integrate`、survival 3.8-6 基线 | 两组包括延迟入组与零方差，另以十组独立积分核对对数生存，含低至约 `-4859` 的对数概率与最高 `1e5` 的随机效应方差。两套环境各通过 101 项 Cox 与目录检查 |
| [混合 Cox 条件生存区间](methods/coxme-covariance.md#条件生存的逐点区间) | survival 3.8-6 `coxsurv.fit` 与独立 R 惩罚信息矩阵 | 两组、48 个档案时点，含相关截距、加权 Efron、分层、偏移和入组。标准误最大绝对差约 `3.5e-8`，区间端点最大差约 `1.3e-8`。两套环境各通过 104 项 Cox 与目录检查 |
| [高斯混合模型的已知协方差核](methods/lmekin.md) | coxme 2.2-22 `lmekin`，含隔离空矩阵构建 | 两套环境各通过 9 项检查，覆盖 ML、REML、固定相对尺度、权重、偏移、零方差和不可辨识分量。另实测两个 Python 候选 |
| [高斯混合预测区间](methods/lmekin.md#均值和新观测的逐点区间) | R 混合模型方程、白化后的 `lm` | 五组模型、每组四行、三种预测目标。固定相对尺度另核对 ML 与 REML 的 t 区间。两套环境各通过 10 项模型与目录检查 |
| [稀疏高斯混合模型](methods/lmekin.md#稀疏随机设计与协方差核) | coxme 2.2-22、独立 R 方程、平衡设计解析解 | 五组 R 对照，另核对 5,000 个独立中心、20,000 行的 REML 与所有行的预测及标准误。两套环境各通过 47 项高斯、混合 Cox 与目录检查 |
| [高斯混合模型公式](methods/lmekin.md#公式与分组预测) | coxme 2.2-22 及显式设计隔离构建 | 五组在相同核尺度下核对固定系数与随机效应，另检查去截距、因子交互、缺失筛选和新组。两套环境各通过 90 项相关与目录检查 |
| [高斯嵌套截距公式](methods/lmekin.md#公式与分组预测) | coxme 2.2-22 `lmekin` | 13 个中心各含 7 个实验室，核对标签、104 个随机效应、固定系数和 REML 似然。两套环境各通过 25 项模型与目录检查 |
| [高斯混合模型小样本推断](methods/lmekin.md#固定效应的小样本推断) | lmerTest 3.2-1 的 `contest1D` 和 `contestMD` | 三组不平衡 ML、REML，15 个单项检验和 9 个联合检验，包括非零假设和秩亏对比。稀疏及稠密实现均核对，两套环境各通过 27 项模型与目录检查 |
| [两相与 PPS 混合 Cox 生存区间](methods/survey-mixed-cox.md#taylor-生存区间) | coxme 2.2-22、survey 4.5 `twophase2var` 和 `ppsvar` | 按人或 PSU 扰动权重，含一人多条记录、两相整簇抽样和两种 PPS 估计量。两套环境各通过 512 项抽样、混合 Cox 与目录检查，含实时 R |
| [混合 Cox Taylor 生存区间](methods/survey-mixed-cox.md#taylor-生存区间) | coxme 2.2-22 逐行权重扰动与 survey 4.5 多阶段递归方差 | 固定核尺度、亚总体、延迟入组、条件与边际曲线。另测 Efron 并列、模型分层与权重归一化。两套环境各通过 42 项相关检查，含实时 R |
| [混合 Cox 重复权重生存区间](methods/survey-mixed-cox.md#重复权重生存区间) | coxme 2.2-22、survey 4.5 `svrVar`、R 正态积分 | 七次整簇剔除，核对条件与边际生存、两种方差中心、累计风险和生存标准误及 90% 区间。两套环境各通过 477 项抽样及目录检查，含实时 R |
| [显式随机设计的复杂抽样混合 Cox](methods/survey-mixed-cox.md) | coxme 2.2-22、svycoxme 1.0.0、survey 4.5 | 含相关中心随机斜率及交叉实验室效应的 Taylor 亚总体与整簇复制。两套环境各通过 25 项混合 Cox 检查，含实时 R |
| [两相抽样混合 Cox](methods/survey-mixed-cox.md#两相抽样) | coxme 2.2-22、survival 3.8-6、survey 4.5 | 两相方差分量与重复记录影响量，覆盖分层单位、整簇抽样、缺失记录与两级纳入掩码。两套环境各通过 123 项混合 Cox、调查加权 Cox 与目录检查，含实时 R |
| [PPS 混合 Cox](methods/survey-mixed-cox.md#无放回-pps) | coxme 2.2-22、survival 3.8-6、survey 4.5 | 精确联合纳入概率、聚合单位影响量、两种方差和 PSU 顺序。两套环境各通过 31 项混合 Cox 检查，含实时 R |
| [单阶段 PPS 方差近似](methods/survey-mixed-cox.md#单阶段边际概率近似) | survey 4.5 | Overton、样本或总体汇总的 Hartley–Rao 分别核验 HT 与 YG，含按 PSU 汇总的系数协方差和曲线标准误。两套环境各通过 117 项检查，含实时 R |
| [Brewer PPS 混合 Cox](methods/survey-mixed-cox.md#无放回-pps) | survey 4.5 `svydesign`、`svyrecvar` | 第一阶段和多阶段递归方差、逐单位纳入概率、亚总体与逆序记录。两套环境各通过 103 项抽样检查，含实时 R |
| [字符分类插补](methods/chained-imputation.md#字符分类变量) | mice 3.20.0 | 二分类和有序结局各 600 份插补，同时核对声明顺序、初始化和被动回调 |
| [插补链收敛诊断](methods/chained-imputation.md#收敛诊断) | mice 3.20.0、rstan 2.32.7 | 核对四条链在 13 轮的累积自相关和折叠分链 R-hat，含常量与缺失值 |
| [非随机缺失插补](methods/mnar-imputation.md) | mice 3.19.0 | 3 组连续和二元偏移，对照抽样均值及固定种子下偏移的作用 |
| [抽样加权 Cox](methods/survey-cox.md) | survey 4.5 | 16 个方案，核对加权似然、区间、调查域、多阶段 Taylor 方差、孤立 PSU 与起止时间风险集 |
| [调查加权 Cox 预测](methods/survey-cox-prediction.md) | survey 4.5、survival 3.8-6 | 7 个设计，含起止时间、公开曲线兼容口径及 R 权重扰动重拟合的生存和设计标准误 |
| [复制权重 Cox](methods/survey-cox-replicates.md) | survey 4.5、survival 3.8-6 | 3 个设计，各 9 次复制，含零权重、亚总体、起止记录和固定协变量曲线的联合协方差 |
| [时变调查 Cox 轨迹](methods/survey-cox-path.md) | survey 4.5、survival 3.8-6 | 四组 Taylor、两相和复制的风险层切换、空档与曲线协方差 |
| [两相抽样 Cox](methods/survey-cox-twophase.md) | survey 4.5、独立 R 权重扰动 | 7 个设计，含第二相整群及普查、调查域、多条起止时间记录和预测不确定性 |
| [两阶段调查](methods/survey-twophase.md) | survey 4.5 | 10 种设计的均值和总量，含交叉分层、两级整群与普查 |
| [重复权重调查设计](methods/survey-replicates.md) | survey 4.5 | 14 组均值、总量、复制估计、协方差、标准误和自由度 |
| [调查权重校准](methods/survey-calibration.md) | survey 4.5 | 15 组线性、raking 和 logit，有界、重复权重和一阶段校准总量 |
| [绝对校准权重界](methods/survey-absolute-calibration.md) | survey 4.5 | 4 组完整与复制权重、Taylor 总量与协方差，另核对 20,000 行设计 |
| [整群及多阶段校准](methods/survey-calibration-stages.md) | survey 4.5 | 8 组场景，含整群共同乘数、嵌套阶段基准及递归 Taylor 方差 |
| [调查 jackknife 权重生成](methods/survey-jackknife.md) | survey 4.5 | 13 组 JK1/JKn、有限总体修正、孤立 PSU、均值与总量 |
| [调查 BRR/Fay 权重生成](methods/survey-brr.md) | survey 4.5 | 17 组 PSU 配对、拆分、合并、权重与协方差，另对照 186 个 Hadamard 矩阵 |
| [调查 Bootstrap 权重生成](methods/survey-bootstrap.md) | survey 4.5 | 10 组方案、176 组抽样及 1,470 个因子，核对完整与调查域均值、总量与方差 |
| [不等概率抽样 Bootstrap](methods/survey-pps-bootstrap.md) | svrep 0.9.2、survey 4.5 | 20 次单阶段 PPS 不放回重抽样，含分层、整群和必入单位 |
| [两阶段 PPS 重复权重](methods/survey-pps-two-stage.md) | svrep 0.9.2、survey 4.5 | 两阶段 PPS 与 SRS 共 21 次固定重复，含次级层、必入 PSU、次级普查和调整权重 |
| [多阶段 Rao–Wu–Yue–Beaumont 重复权重](methods/survey-rwyb.md) | svrep 0.9.2、survey 4.5 | 6 个设计和 48 次固定重复，含同阶段分层混用、因子、分析权重及总量、均值和调查域推断 |
| [Antal–Tillé 倍半 Bootstrap](methods/survey-antal-tille.md) | svrep 0.9.2、sampling 2.11、survey 4.5 | 4 组重复因子分布、最大熵交换对及 11 轮分层整群总量和均值 |
| [调查 GLM 分布和链接](methods/survey-glm-standard.md) | survey 4.5、MASS | 27 组标准分布、内置准似然方差和固定形状负二项，核对 Taylor、重复权重、调查域与预测 |
| [重复权重 GLM](methods/survey-glm.md) | survey 4.5 | 7 组 Gaussian 和二元 quasibinomial，核对 17 个结果字段 |
| [重复权重 GLM 的分布扩展](methods/survey-glm-families.md) | survey 4.5 | 8 组，含 Poisson、准 Poisson、Gamma 与分组准二项 |
| [Gamma 恒等和倒数链接](methods/survey-gamma-links.md) | survey 4.5 | 8 组公开接口，含 Taylor、复制设计、偏移量与响应尺度协方差 |
| [多阶段调查 GLM](methods/survey-glm-taylor.md) | survey 4.5 | 11 组，含五种分布、阶段抽样、缺失或调查域、偏移量和设计预测 |
| [REML Meta 分析](methods/meta-reml.md) | metafor 5.0-1 | 19 个区间和假设检验场景，含 Knapp–Hartung 和异质性剖面似然 |
| [多层 Meta 分析](methods/meta-multilevel.md) | metafor 5.0-1，clubSandwich 0.7.0 | 8 个相关采样及多层场景，含方差剖面区间、CR2 和 HTZ |
| [相关效应的抽样协方差](methods/meta-covariance.md) | metafor 5.0-1 | 11 组含命名相关、重复时点、共用臂、正定修正及显式相关块 |
| [多层模型预测](methods/meta-prediction.md) | metafor 5.0-1 | 6 组平均效应和预测区间，含逐行自由度、Bonferroni 和新观测误差 |
| [多层模型影响诊断](methods/meta-influence.md) | metafor 5.0-1 | 4 组逐行或逐研究删除、Cook 距离、DFBETAS、残差与杠杆值 |
| [稀疏多结局模型](methods/meta-multivariate.md#稀疏多结局模型) | metafor 及平衡 REML 解析解 | 单项与联合协方差、交叉随机斜率、区间和删除重估。12,000 行平衡设计的边际协方差有 36,000 个非零元素。两套环境各通过 215 项非实时荟萃分析与目录检查 |
| [多结局随机效应协方差](methods/meta-multivariate.md) | metafor 5.0-1 | 12 组，共八种结构，核对随机协方差、额外随机截距、系数、似然和 Wald 推断 |
| [多个结局随机协方差项](methods/meta-multivariate.md#联合拟合与固定参数) | metafor 5.2-1 | 6 组交叉双项，含联合估计、选择性固定方差和成对相关、全部固定与 CAR |
| [多结局协方差参数区间](methods/meta-multivariate.md#剖面似然区间) | metafor 5.2-1 | 3 组交叉双项模型的 6 个似然比区间，含部分固定的 UN 相关与 CAR 单位时间相关 |
| [多结局删除重估](methods/meta-multivariate.md#删除重估) | metafor 5.2-1 | 3 组共 10 次删除，覆盖两个协方差项、整结局删除、固定相关、Cook 距离、DFBETAS 和删除残差 |
| [随机斜率稀疏拟合](methods/meta-random-slopes.md#稀疏拟合) | metafor | 4 组拟合、3 组剖面区间和 3 组删除诊断。12,000 行单线程 REML 用时 0.32 秒，边际协方差 48,000 个非零元素，进程峰值约 183 MiB |
| [汇总分析的随机斜率](methods/meta-random-slopes.md) | metafor 5.0-1 | 4 组 GEN/GDIAG，核对交叉协方差、固定整块、系数、对数似然与包含性自由度 |
| [随机斜率删除重估](methods/meta-random-slopes.md) | metafor 5.2-1 | 3 组共 12 次站点删除，含自由随机截距、两个斜率项与整块固定协方差 |
| [随机斜率参数约束和区间](methods/meta-random-slopes.md) | metafor 5.2-1 | 3 组、5 个似然比区间，含部分固定方差或相关、零边界和预测列单位换算 |
| [结局项与随机斜率混合拟合](methods/meta-multivariate.md#联合拟合结局项与连续随机斜率) | metafor 5.2-1 | 3 组交叉模型，核对共同似然、部分固定参数、已知斜率协方差、区间及删除重估 |
| [混合空间项](methods/meta-spatial.md#混合空间项) | metafor 5.2-1 | 4 组交叉模型，核对结局与空间、随机斜率与空间、双空间项、方差和距离区间及删除重估 |
| [多层与混合模型共享方差](methods/meta-multilevel.md#共享方差) | metafor 5.2-1 | 4 组模型，核对单独与结局协方差联合估计、固定值传播、90% 剖面区间和 8 次删除重估 |
| [结局方差和相关的等值约束](methods/meta-multivariate.md#结局方差和相关的等值约束) | metafor 5.2-1 | 5 组模型，核对 `DIAG`、`UN`、固定值传播、共享区间及 7 次删除 |
| [随机斜率参数等值约束](methods/meta-random-slopes.md#参数等值约束) | metafor 5.2-1 | 3 组模型，核对 `GEN`、`GDIAG`、原始单位、固定值、区间和 4 次删除 |
| [稀疏多层模型](methods/meta-multilevel.md#稀疏多层模型) | metafor 5.2-1 | 2 组稀疏 ML/REML 模型，本地另核对 12,000 行的闭式基准及诊断 |
| [比例风险生存整数排期](methods/group-sequential-survival.md#整数事件目标和入组日历) | gsDesign 3.11.0 | 4 组整数计划，核对事件目标、分配倍数、日历、Z 界和越界概率 |
| [加权 log-rank](methods/group-sequential-weighted-logrank-design.md)、[MaxCombo](methods/group-sequential-maxcombo-design.md) 的整数入组 | R 独立积分 | 4 组非比例风险计划，核对整数分配倍数、把握度和相邻倍数 |
| [稀疏空间荟萃分析](methods/meta-spatial.md#稀疏空间协方差) | metafor 及已知分组核 | 9 组核拟合、7 组距离和 4 组联合模型，另有 12,000 行稀疏存储检查。两套环境各通过 76 项检查，含实时 R |
| [空间 Meta 回归](methods/meta-spatial.md) | metafor 5.0-1 | 9 组五种空间核，核对距离、空间协方差、额外随机截距与 Wald 推断 |
| [空间距离与参数区间](methods/meta-spatial.md#本地验证) | metafor 5.0-1，sp 2.2-3 | 7 组最大距离、曼哈顿距离、WGS84、带名称距离矩阵和自定义距离，含 4 组空间方差、距离或额外方差分量的剖面似然区间 |
| [空间模型删除诊断](methods/meta-influence.md) | metafor 5.0-1，sp 2.2-3 | 2 组共 20 次逐组删除，核对重估的距离、方差分量、系数、Cook 距离、DFBETAS 与删除残差 |
| [Royston–Parmar 样条分布](methods/royston-parmar.md) | flexsurv 2.3.2 | 10 组分布与 9 组分位数，含三种链接、两种时间尺度与逐行参数 |
| [公开肺癌队列的样条拟合与转换](../validation/adoption/lifelines/README.md) | flexsurv 2.4.0、lifelines 0.30.3 | 228 人、165 个事件、4 个内部结点。核对原生多初值拟合及候选包系数、协方差和两条曲线。另核验近共线预测变量、辅助设计、初值及协方差还原。两套环境各通过 223 项样条、死亡率与目录测试，含实时 R |
| [Royston–Parmar 样条回归](methods/royston-parmar-regression.md) | flexsurv 2.3.2 | 10 组拟合与 7 组给定系数似然，含三种尺度、区间删失、左截断、权重与 ancillary |
| [自动选结点](methods/royston-parmar-regression.md#自动选结点) | flexsurv 2.3.2 | 4 组结点、系数及似然，含两种时间尺度、分数权重与不同删失形式 |
| [样条生存的边际标准化](methods/royston-parmar-standardization.md) | flexsurv 2.3.2 | 3 组、9 个估计量组合，核对加权生存、风险、RMST、分位数、对比与 delta 区间 |
| [样条边际标准化的参数 Bootstrap](methods/royston-parmar-bootstrap.md) | flexsurv 2.3.2、2.4.0 | 3 组、972 个逐次预测，含两种对比、标准误和 80%、90%、95% 区间 |
| [样条相对生存回归](methods/royston-parmar-relative.md) | flexsurv 2.4.0、独立 R 似然 | 2 组拟合加 1 组固定似然，含背景风险、延迟进入、区间删失和净生存 |
| [人群死亡率表](methods/population-mortality.md) | survival 3.8-6 | 128 个逐人逐时点组合，含年龄、历年和分层，以及区间背景死亡概率。另核验 8 组 Hakulinen 和条件队列预期生存与风险人数。另测美国生命表历年校正与旧式插值的 165 个合成值和 42 个公开表值。两套环境各通过 69 项相关检查，含实时 R |
| [相对模型的全因标准化](methods/royston-parmar-population.md) | flexsurv 2.4.0、独立 R 积分 | 2 个全因加权场景，核对四种估计量、对比、解析梯度和区间 |
| [多原因样条预测与驻留时间](methods/royston-parmar-competing.md) | flexsurv 2.3.2、2.4.0、独立 R | 3 组及 5 地标，含多个样条链接、背景死亡率与固定系数抽样 |
| [个体条件样条预测与区间](methods/royston-parmar-prediction.md) | flexsurv 2.3.2、2.4.0、独立 R | 114 个点估计及 1,368 个参数抽样结果，含风险、RMST 和分位数 |
| [替代自然样条基](methods/royston-parmar-splines2ns.md) | flexsurv 2.4.0、splines2 0.5.4 | 5 组模型及 3 组逐行参数，含双向基变换、分布及分位数 |
| [替代自然样条回归](methods/royston-parmar-splines2ns.md#回归拟合与不确定性) | flexsurv 2.4.0、独立 R Hessian | 3 组合成数据拟合，含多个辅助基、混合删失、延迟入组及协方差 |
| [可逆多状态样条预测](methods/royston-parmar-multistate.md) | flexsurv 2.3.2、2.4.0、R deSolve | 4 条转移、2 个起点和 10 个预测时点，含转移矩阵及条件停留时间 |
| [可逆多状态样条区间](methods/royston-parmar-multistate-bootstrap.md) | flexsurv 2.3.2、2.4.0、独立 R | 5 组对齐跨转移抽样及 10 个时点，核对逐次估计和区间 |
| [半 Markov 样条预测](methods/royston-parmar-semimarkov.md) | flexsurv 2.3.2、2.4.0、独立 R | 3 组固定随机数重放及 2 组公开路径模拟，含起始已停留时间 |
| [半 Markov 时变协变量](methods/royston-parmar-semimarkov.md#在入状态时更新协变量) | flexsurv 2.3.2、2.4.0、独立 R | 年龄随时间增长的公开模拟及三组重放，含非线性入状态编码、辅助效应与参数抽样。两套环境各通过 69 项检查，含实时 R |
| [半 Markov 参数区间](methods/royston-parmar-semimarkov-bootstrap.md) | flexsurv 2.3.2、2.4.0、独立 R | 3 组参数、四时点与 12 条共享路径，含公开 `pmatrix.simfs`/`totlos.simfs` 区间对照 |
| [高斯纵向–生存联合最大似然](methods/joint-gaussian.md) | JM 1.5-2、独立 R 积分和优化 | 3 组固定参数似然与 3 组拟合，含随机斜率、延迟进入、条件似然与协方差 |
| [联合模型地标风险](methods/joint-prediction.md) | JMbayes2 0.6-6、独立 R 积分 | 5 组独立风险场景及 1,200 组公开模型抽样，核对风险均值和逐次条件概率 |
| [地标 ROC、AUC 和 Brier](methods/joint-prediction-accuracy.md) | JMbayes2 0.6-6、survival 3.8-6 | 3 组及 12 套 1,001 点阈值网格，核对模型权重、IPCW、兼容模式和积分分数 |
| [时间依赖决策曲线](methods/joint-prediction-decisions.md) | JMbayes2 0.6-6 | 3 组两种删失权重和两套约定，核对净获益、损失和 Beta 加权损失 |
| [地标预测交叉熵](methods/joint-prediction-epce.md) | JMbayes2 0.6-6、独立 R | 3 组、两种短区间精度，含延迟进入与精确事件风险率 |
| [地标 Cox 校准](methods/joint-prediction-calibration.md) | JMbayes2 0.6-6、survival 3.8-6 | 4 组独立 R、3 组公开校准场景，含置信区间、ICI、E50、E90 |
| [区间删失非参数生存](methods/interval-censoring.md) | icenReg 2.0.16 | 8 组开闭端点、最大交集、质量和似然 |
| [基于区间质量的入组条件生存界](methods/interval-censoring.md#按入组时间查询现有分布) | 独立 R 穷举 | 20 组入组与查询组合，覆盖并列开闭端点、无界尾部和无法存活至入组 |
| [区间删失半参数回归](methods/interval-regression.md) | icenReg 2.0.16、独立 R 似然 | 6 组比例风险和比例优势及 3 组分层接口对照，核对权重、端点、共同系数、似然和分层基线 |
| [半参数区间删失延迟入组](methods/interval-regression.md#延迟入组) | survival、独立 R 条件似然 | 两组 PH/PO、一个 Kaplan–Meier 特例及三轮 PH 重抽样，核对分层系数、开闭端点、入组条件预测和整段同时带 |
| [区间删失病例 Bootstrap](methods/interval-bootstrap.md) | icenReg 2.0.16 | 2 组 26 次成功重拟合及 1 次失败，核对系数、协方差与 Wald 推断 |
| [区间删失整群 Bootstrap](methods/interval-cluster-bootstrap.md) | icenReg 2.0.16 | 两组 18 次重拟合及一次计划失败，核对不同群规模和保留组内权重 |
| [区间删失生存预测的 Bootstrap](methods/interval-survival-bootstrap.md) | icenReg 2.0.16、独立 R | 21 次原始及 10 次分层重拟合，含病例及整群抽样、逐点百分位区间、网格和整段时间同时带 |
| [参数化区间删失回归](methods/interval-parametric.md) | icenReg 2.0.16、flexsurv 2.3.2/2.4.0、独立 R | 22 组原始拟合及 8 组截断拟合，含六种分布、PH/PO/AFT、负形状广义 Gamma、混合删失、权重和条件预测 |
| [区间删失比例优势样条](methods/interval-odds-spline.md) | regPOspline 0.1.1、独立 R 似然 | 四种阶数的 I 和 M 样条、三组拟合、系数与观测信息、逐人延迟入组、条件预测与绘图 |
| [竞争风险评分](methods/competing-risk-scores.md) | riskRegression 2026.03.11 | 4 个边际 KM 和 5 个反向 Cox 方案。九组对照兼容模式的 AUC 区间与影响函数，包括两个非默认目标原因案例 |
| [竞争风险 ROC 与切点](methods/risk-roc.md) | riskRegression 2026.03.11、独立 R 扰动 | 15 条 ROC，含竞争原因、并列删失、逆 Cox 及切点预测值、标准误和逐人影响 |
| [逆 Cox Efron 删失权重导数](methods/censoring-cox-efron.md) | survival 3.8-6 | 4 个逐记录权重扰动方案，核对并列删失、分层与空删失风险 |
| [重抽样 ROC 汇总](methods/risk-resampled-roc.md) | riskRegression 2026.03.11、独立 R | 3 组每组 4 次分割的双方向插值，含真实袋外与重复折分 |
| [竞争风险交叉验证](methods/risk-cross-validation.md) | riskRegression 2026.03.11 | 3 折与 4 折真实重拟合，核对折外预测、评分和区间 |
| [竞争风险袋外验证](methods/risk-bootstrap.md) | riskRegression 2026.03.11 | 3 组、21 次重拟合，核对袋外预测、评分、差值和 Bootstrap 区间 |
| [竞争风险重抽样平均评分](methods/risk-resampled.md) | riskRegression 和 prodlim 2026.03.11 | 15 次袋外重抽样、7 组折分，核对留一 Brier、留对 AUC、区间和模型差 |
| [竞争风险校准](methods/competing-risk-calibration.md) | riskRegression 和 prodlim 2026.03.11、KernSmooth | 7 组固定分组和 6 组自动带宽，含局部风险和逐行伪值对照 |
| [竞争风险校准区间](methods/competing-calibration-bootstrap.md) | riskRegression 和 prodlim 2026.03.11 | 4 组、64 次固定病例重抽样，含逐点与同时区间及缺失抽样 |
| [竞争风险外部校准区间](methods/competing-calibration-external.md) | R lm、prodlim 2026.03.11 | 4 组、40 次开发及外部验证重抽样，含预测、观测风险与配对校准差 |
| [竞争风险双样本外部验证](methods/risk-external-bootstrap.md) | riskRegression 和 prodlim 2026.03.11 | 4 组、24 次抽样，含训练和外部验证变异、AUC/Brier/IBS 及配对差 |
| [同队列竞争风险 Bootstrap](methods/risk-apparent-bootstrap.md) | riskRegression 2026.03.11 | 两种 IPCW 模型、18 次重抽、表观及原队列评分、乐观度校正和联合协方差 |
| [重拟合近邻校准](methods/competing-calibration-refitted.md) | riskRegression 2026.03.11 | 36 次重抽，含同队列、双样本、局部累积发生率、伪值、自动带宽和同时带 |
| [多状态准备](methods/mstate-prep.md) 与 [转移风险](methods/mstate-fit.md) | mstate 0.3.3 | 6 组常规宽表转换和 7 组风险拟合，其中 3 组串联验证最终状态概率与标准误 |
| [转移特异协变量](methods/mstate-covariates.md) | mstate 0.3.3 | 5 组数值、分类或逻辑变量展开，含缺失值与短名 |
| [多状态 Markov 检验](methods/mstate-markov.md) | mstate 0.3.3、survival 3.8-6 | 3 组轨迹及最优权重、13 个 Cox 配置和[独立分层校验](../validation/mstate_markov/strata.R)，覆盖三种并列方法、公式、偏移量和区间更新 |
| [多状态占用概率](methods/multistate.md) | mstate 0.3.3 | 6 个前向和固定终点场景，含方差及对齐的协方差 |
| [零膨胀随机截距](methods/zip-random-intercept.md) | glmmTMB 1.1.14 | 3 组拟合与给定参数的 Laplace 似然对照。记录本机 TMB 构建版本警告 |
| [零膨胀 NB2 随机截距](methods/zinb2-random-intercept.md) | glmmTMB 1.1.14 | 2 组拟合、离散度回归、给定参数似然与独立混合特例 |
| [零膨胀计数的预测模拟](methods/count-predictions.md) | glmmTMB 1.1.14 | 2 组已知簇、总体及新簇预测，比较零比例、均值和模拟协方差 |
| [带权 Gaussian 随机截距](methods/dream.md) | variancePartition 1.40.2，lmerTest 3.2-1 | 3 组逐特征 REML 和 Satterthwaite 对照 |
| [负二项 LRT](methods/nbinom-lrt.md) | DESeq2 1.50.2 | 2 个嵌套矩阵设计。14 个可检验特征及两个全零特征 |
| [局部方差稳定化变换](methods/local-vst.md) | DESeq2 1.50.2 | 5 组已给定离散度趋势与归一化因子的变换，含零计数和 R 拟合曲线 |
| [正则化对数变换](methods/deseq2-rlog.md) | DESeq2 1.50.2 | 7 组固定离散度、拟合或冻结截距、固定或自动先验 |

## 现成 Python 候选

- [pycmprsk](../validation/adoption/pycmprsk/README.md) 与 cmprsk 的同一输入对照。两个小型数组适配把 68/82 提升到 82/82 项。
- [pAUC](methods/roc-delong.md) 与 pROC 对照发现并列分数的方差和 p 值差异，独立检验的参考分布也有差异。
- [PyMetaAnalysis](methods/meta-reml.md) 在所测场景中复现 REML 和 Knapp–Hartung。Q-profile 与 R 的剖面似然区间分开记录。
- [pimeta](methods/meta-multilevel.md) 复现所测嵌套、交叉拟合与单系数 CR2。固定方差、已知相关核、方差剖面区间与 HTZ 联合检验另有原生对照。
- [edgePython 与 InMoose](../validation/adoption/inmoose/README.md) 对照 edgeR，有效样本为两个 96 × 8 矩阵。edgePython 0.5.1 在 v4、legacy、固定和自动离散度场景的 4,032 个比较值通过。
- [pylimma、InMoose 与 edgePython](../validation/adoption/limma/README.md) 对照普通拟合、分块随机相关和质量权重。方阵权重的兼容做法单列。
- [PyDESeq2](methods/deseq2-adoption.md) 在 12 样本、240 匿名特征的合成矩阵上与 R 得到相同的两套 Wald 显著集合。报告另含 VST 的差异和 LRT 接口核对。
- [jmbayes 0.8.0](../validation/adoption/jmbayes/README.md) 在 100 位人工受试者的连续及二元标志物上运行了贝叶斯拟合和动态预测。保留两种预测模式、收敛诊断和预测异常的运行记录。

## 复现

以下命令在仓库根目录运行。复现某个发布版本时，请先检出对应标签。[版本记录](https://github.com/xiangjiawei1234-prog/biomed-parity/releases)

### Python 快照测试

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

需要绘图测试时，安装 `.[test,plot]`。需要复用已记录的 Python 3.12 依赖版本时，先安装 [依赖版本清单](../validation/requirements-python312.txt)。

### 单个方法的实时 R 对照

本机安装 R 后，按方法页安装相应的参考包。以生存曲线比较为例，所需包为 `survival` 和 `jsonlite`，记录的 `survival` 版本为 `3.8-6`。[生存曲线比较](methods/survdiff.md#本地对照)

```sh
mkdir -p .r-lib
R_LIBS_USER="$PWD/.r-lib" Rscript --vanilla - <<'RS'
packages <- c("survival", "jsonlite")
missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
    install.packages(missing, lib = Sys.getenv("R_LIBS_USER"), repos = "https://cloud.r-project.org")
}
RS
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error tests/test_survival.py
```

### 完整实时对照

先运行 `Rscript --vanilla validation/install_r.R` 补齐基础参考包并查看版本。脚本安装缺少的依赖，参考快照记录生成时使用的版本。将专项参考包安装到对应 R 库，并把下列表中的环境变量指向库目录。需要同时验证两个版本的同一 R 包时，用独立的库保留各个版本。

| 环境变量 | 专项参考 |
| --- | --- |
| `BIOMED_GSDESIGN_REFERENCE_LIB` | gsDesign 4.0.0。[精确二项花费](methods/group-sequential-binomial-spending.md) |
| `BIOMED_GSDESIGN_MEDIAN_REFERENCE_LIB` | gsDesign 4.0.0 源码 `7474926`。[精确二项中位数](methods/group-sequential-binomial-inference.md#中位数估计) |
| `BIOMED_WLR_REFERENCE_LIB` | gsDesign2 1.2.0、npsurvSS 1.1.0。[加权 log-rank](methods/group-sequential-weighted-logrank.md) |
| `BIOMED_MAXCOMBO_REFERENCE_LIB` | maxcombo 1.0、simtrial 1.1.0。[MaxCombo 检验](methods/maxcombo-test.md) |
| `BIOMED_FLEXSURV_REFERENCE_LIB` | flexsurv 2.4.0。[相对生存](methods/royston-parmar-relative.md) |
| `BIOMED_JMBAYES2_REFERENCE_LIB` | JMbayes2 0.6-6。[联合模型动态预测](methods/joint-prediction.md) |
| `BIOMED_REGPO_REFERENCE_LIB` | regPOspline 0.1.1。[比例优势 I 样条](methods/interval-odds-spline.md) |

设置好相应库路径后运行完整套件。核对参考包升级时，先运行受影响的方法并检查数值差异，再更新快照。

```sh
R_LIBS_USER="$PWD/.r-lib" BIOMED_R_PARITY=1 .venv/bin/python -m pytest -q -W error
```
