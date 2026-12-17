# AI 项目与实验记录

从手语识别到论文实验复核，这里收录三个项目的可运行代码、测试及汇总结果。

| 项目 | 主要工作 | 可以直接检查的内容 |
| --- | --- | --- |
| [SignBridge](signbridge/) | 从手部和身体关键点识别中文手语孤立词，优化视频处理时延 | 203 维特征、GRU 读出、帧处理队列、14 组计时 |
| [TMWF](tmwf/) | 对照论文表 7，核对三个场景下的验证指标 | 18 行指标的精度、舍入和百分点差值 |
| [STMWF](stmwf/) | 恢复 ARES 双标签页数据划分并检查行号 | 索引重复、越界、交集、遗漏等异常的检测 |

## 快速运行

在仓库根目录用 Python 3.10 或更新版本运行以下命令。三项检查仅依赖标准库。

```bash
python signbridge/benchmark.py
python tmwf/check_table.py
python -m unittest discover -s stmwf -v
```

运行完整的手语特征和模型测试需要 NumPy 与 PyTorch，详见 [SignBridge 说明](signbridge/README.md)。

## 代码范围

SignBridge 包含从实验工程中抽出的模型、特征和回归测试。TMWF 和 STMWF 收录为展示研究过程整理的核验工具，并分别标注论文来源。原始录像、真实流量、模型权重及第三方训练源码均未收录。
