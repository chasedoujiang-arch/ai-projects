# TMWF 表 7 的验证指标复核

论文来源：[Jin 等，Transformer-Based Model for Multi-Tab Website Fingerprinting Attack，ACM CCS 2023](https://doi.org/10.1145/3576915.3623107)。

在 TBB 数据划分上完成一次单种子实验。三个验证场景各有 5,000 条合成样本。6 标签页验证集也用于选取检查点，表中是验证结果。

| 标签页数量 | Basic Accuracy | Advanced Accuracy | 论文 Basic | 论文 Advanced |
| --- | ---: | ---: | ---: | ---: |
| 2 | 62.0% | 22.4% | 55.6% | 19.3% |
| 4 | 66.4% | 18.3% | 64.7% | 17.7% |
| 6 | 64.2% | 51.4% | 65.1% | 52.1% |

## 如何核对

在仓库根目录运行 `python tmwf/check_table.py`。脚本逐项比较 [导出的汇总指标](validation.json) 与 [表 7 对照表](table7.csv)，覆盖 3 个场景、Basic 和 Advanced 两种口径、Accuracy 和 Precision 及 Recall 三项指标。程序会检查缺行、重复键、越界数值、三位小数舍入以及相对论文的百分点差值。

举例来说，6 标签页 Basic Accuracy 的差值为 64.2% − 65.1% = −0.9 个百分点。

原实验还从保存的预测分数与标签重新评分，并与作者评分函数核对。公开脚本仅验证从汇总数值到对照表的计算，不包含原始样本、分数、标签或模型训练代码。一个随机种子的结果无法说明与论文统计等效。
