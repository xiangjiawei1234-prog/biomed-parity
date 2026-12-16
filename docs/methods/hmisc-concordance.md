# 右删失结局的单评分与配对一致性

用于比较同一批受试者的预后评分。输入分数越高，预期生存越久。若分数越高代表风险越高，调用前请将其取负。事件以 1 表示，右删失以 0 表示，省略事件数组表示全部观察到结局。

```python
from biomed_parity.hmisc_concordance import rcorr_cens, rcorrp_cens

time = [1, 2, 3, 4]
event = [1, 1, 0, 1]
x = [1, 2, 4, 3]
z = [1, 2, 3, 4]
single = rcorr_cens(x, time, event)
pair = rcorrp_cens(x, z, time, event, method=1)
```

## 计算约定

- 各次调用按所需变量删除缺失行，配对调用中的两个 C 指数共享同一批完整记录。
- 较早的时间须观察到事件。同一时点出现事件和删失时，以事件在前。两个同时事件不计入分母，也不算不确定。可比较对及不确定对按两个方向计数。
- [单评分](https://rdrr.io/cran/Hmisc/man/rcorr.cens.html)的并列得半分，`outx=True` 排除评分并列。返回的 `sd` 对应 Somers’ D，即 2C−1。C 的标准误为该值的一半。
- [配对比较](https://rdrr.io/cran/Hmisc/man/rcorrp.cens.html)只在两项评分都并列时按 `outx=True` 排除。将分差统一为较晚者减去较早者。`method=1` 比较两个分差的大小，评分尺度会影响结果。`method=2` 在第一项分差为正且第二项非正时记胜，第一项为负且第二项非负时记负。第一项为零时不记胜负。因此有并列时交换顺序可能改变绝对值。
- 配对 `dxy` 是胜率减负率。它与两个 C 指数直接相减的含义不同。无可比较对时估计值和标准误为 NaN。

对每行统计可比较伙伴数 $r_i$ 和胜负净数 $s_i$。估计量为 $D=\sum s_i / \sum r_i$，标准误为 $2\sqrt{\sum (s_i-D r_i)^2}/\sum r_i$。单评分在离散化分数上使用树状数组，按时间正反扫描，时间复杂度为 $O(n\log n)$。配对比较逐行计算，时间复杂度为 $O(n^2)$。两者额外空间均为 $O(n)$。

## 验收

[Hmisc 5.3-1 对照](../../validation/hmisc_concordance/oracle.R)覆盖 8 组数据，每组核对两种并列选项、单评分与两种配对统计的全部输出。另将第二个预测设为常数，用逐对结果检查树状数组在 80 组带并列的随机小样本上的结果。不含左截断、区间删失或时间依赖评分。
