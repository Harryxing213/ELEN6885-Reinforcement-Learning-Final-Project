# TD(0) 不同 frac_bits 的实验结果

本目录使用原始 `TD0.py` 执行实验。独立运行器只在内存中覆盖 `FRAC_BITS`，没有改写训练函数、策略更新、量化函数或原文件。原源码副本保存在 `source_snapshot/`，运行前后的 SHA-256 保存在 `manifest.json`。

## 实验设置

| 参数 | 设置 |
| --- | --- |
| 小数位数 | 2、3、4、6、8、10、12、16 |
| 每组训练回合 | 10,000 |
| 训练随机种子 | 6885，沿用原代码 |
| Critic 学习率 alpha | 0.1 |
| Actor 学习率 beta | 0.05 |
| 折扣因子 gamma | 1.0 |
| 初始化 | V、Vq、theta 全零 |
| 量化 | `np.rint(x * 2**frac_bits) / 2**frac_bits`，最近舍入，平局取偶 |

这是单个训练种子的精度扫描。末 1,000 回合均值是时间平均，不是多个训练种子的平均或置信区间。

## 本次结果

每组沿用同一个训练种子 6885。浮点最终 RMSE 为 0.00348823，浮点末 1,000 回合平均 RMSE 为 0.05423253。

| frac_bits | 最终 q_rmse | 末 1,000 回合平均 q_rmse |
| --- | --- | --- |
| 2 | 0.94643594 | 0.94447398 |
| 3 | 0.86357015 | 0.86142013 |
| 4 | 0.68620806 | 0.68350923 |
| 6 | 0.18168625 | 0.16468921 |
| 8 | 0.03743688 | 0.05023384 |
| 10 | 0.00732217 | 0.05095942 |
| 12 | 0.00298121 | 0.05351707 |
| 16 | 0.00346639 | 0.05420865 |

不同精度的 policy 历史与浮点价值历史已逐回合核对，完全相同。

12 位的最终误差略低于浮点结果是本种子、本检查点的观测，不代表普遍优于浮点。

![实验总览](comparison.png)

## 如何查看

- `comparison.png` / `comparison.pdf`：所有精度的学习曲线、最终价值、策略和精度—误差关系。
- `final_values_all_bits.csv`：所有精度、所有非终止状态的最终价值、真值和策略汇总。
- `final_policy.csv`：各组共享的最终策略。
- `summary.csv`：各组最终 RMSE、最终 q_rmse、末 1,000 回合平均误差及参数。
- `frac_bits_XX/metrics.csv`：原代码逐回合记录的 `rmse` 和 `q_rmse`。
- `frac_bits_XX/final_values_policy.csv`：状态 1～5 的最终 V、Vq、真实价值、theta、左右动作概率。
- `frac_bits_XX/final.json`：最终数组及实验参数。
- `frac_bits_XX/history.npz`：逐回合完整数值历史。
- `frac_bits_XX/rmse.png`、`q_rmse.png`：原代码两次 plot() 产生的图像。
- `frac_bits_XX/value_policy.png`：最终价值函数与策略图。
- `frac_bits_XX/stdout.txt`：原 main() 的终端输出。

## 误差与策略的含义

每回合结束后，原代码按照当时完整 theta 求解 Bellman 方程，得到该策略对应的真实价值，再计算：

```text
rmse   = sqrt(mean((V[1:6]  - true_values)**2))
q_rmse = sqrt(mean((Vq[1:6] - true_values)**2))
```

当前 Actor 由浮点 V 的 TD 误差更新。Vq 跟随相同经验进行量化学习，不影响 Actor。因此，各组的浮点 V、policy、真实价值和 rmse 应完全一致；扫描主要反映 q_rmse 与量化价值的变化。运行器会检查所有回合的这些一致性。

本实验保留原代码的数值实现：Vq 实际仍存储为 float64，只被限制在给定二进制小数网格上。这是量化误差仿真，不能据此直接推断实际存储或计算量节省。

## 读取完整历史

```python
import numpy as np

h = np.load("frac_bits_04/history.npz")
i = 9999  # 第 10,000 回合；数组索引从 0 开始
V = h["V_history"][i]                       # (7,)，状态 0～6
Vq = h["Vq_history"][i]                     # (7,)，状态 0～6
theta = h["theta_history"][i]               # (7,)，状态 0～6
true_values = h["true_value_history"][i]    # (5,)，状态 1～5
policy = h["policy_history"][i]             # (5, 2)，状态 1～5；列为 [left, right]
rmse = h["rmse"][i]
q_rmse = h["q_rmse"][i]
```

## 复现

使用 harry Python 环境执行独立运行器，输出到一个新目录：

```bash
/opt/anaconda3/envs/harry/bin/python run_sweep.py --output ../frac_bits_reproduction
```

运行器默认读取原始文件：

```text
/Users/kaziren/PycharmProjects/PythonProject/ELEN6885/Experiment/TD0.py
```

`--source` 可以指定同版本 TD0.py 的其他位置；其父目录的父目录需包含 `Environment/simple_line_environment.py`。复现前可以对照 `source_snapshot/` 与 `manifest.json` 确认源版本。已有结果目录不会被覆盖。
