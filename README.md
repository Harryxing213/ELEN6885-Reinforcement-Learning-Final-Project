# 有限精度 TD 学习：实验进度与运行说明

更新日期：2026 年 12 月 7 日。

本项目研究：当 TD 价值估计只能保留有限的二进制小数位时，价值误差、学习过程与策略评价会怎样变化，以及如何用较低精度获得接近浮点基准的结果。

目前已完成五状态随机游走环境中的 Actor–Critic 和精度扫描，并将实验迁移至 FrozenLake。下一阶段先检查 FrozenLake 的训练与评估设置、完成可复现的精度对照，再研究随机舍入、误差反馈或可学习量化尺度。

## 1. 当前进度

| 内容 | 状态 | 说明 |
| --- | --- | --- |
| 五状态随机游走环境 | 已完成 | 左右移动，两个终点，从中间状态开始 |
| TD(0) 浮点价值估计 | 已实现 | 每次转移更新一次 V |
| 简单环境 Actor–Critic | 已实现 | sigmoid Actor，TD(0) Critic |
| 定点网格量化对照 | 已实现 | 并行更新 V 与 Vq，采用最近舍入 |
| 当前策略真实价值 | 已实现并核对 | 冻结完整策略，求解 Bellman 线性方程 |
| 简单环境精度扫描 | 已完成初步实验 | 2、3、4、6、8、10、12、16 位小数；一个训练种子 |
| 简单环境结果归档 | 已完成 | 图像、逐回合历史、最终价值、策略、RMSE 和源码快照 |
| FrozenLake Actor–Critic | 已实现并运行检查 | 四动作 softmax Actor，浮点与量化 Critic |
| FrozenLake 真值与 RMSE | 已实现并核对 | 利用 env.P，按每回合结束时的策略计算 |
| FrozenLake 多精度扫描 | 待开展 | 先处理第 8 节列出的实验设置问题 |
| 多种子统计、独立策略测试 | 待开展 | 当前扫描不足以支持普遍性结论 |
| 随机舍入、误差反馈 | 已讨论，未实现 | 后续改善低精度更新的候选方法 |
| 尺度学习与 ML 尺度预测 | 已讨论，未实现 | 先建立校准和测试流程，再评价收益与成本 |

## 2. 目录结构

```text
ELEN6885/
├── README.md
├── Environment/
│   ├── __init__.py
│   └── simple_line_environment.py       # 五状态随机游走环境
├── Experiment/
│   ├── __init__.py
│   ├── TD0.py                          # 简单环境 Actor–Critic 与量化对照
│   ├── FrozenLake_Experiment.py         # FrozenLake Actor–Critic 与量化对照
│   └── results/
│       └── frac_bits_sweep_2026-12-07/   # 简单环境已保存的精度扫描
└── FrozenLake/
    ├── README.md
    ├── main.py                         # 原有课程实验入口
    ├── FrozenLake.ipynb                # 原有实验说明与输出
    ├── RLalgs/                         # PI、VI、Q-learning、SARSA 及工具
    └── docs/images/                    # 原有 README 的实验图
```

当前研究实验位于 `Experiment/`。`FrozenLake/` 保留原有课程实现，供算法理解与参考；其 `main.py` 还会执行 Bandit 等其他实验。

## 3. 运行环境

已在 Python 3.12.9 下检查模块导入及真值计算。当前环境中的依赖版本为：

| 依赖 | 版本 |
| --- | --- |
| NumPy | 2.3.5 |
| Matplotlib | 3.11.2 |
| Gymnasium | 1.4.0 |
| NetworkX | 3.4.2 |
| tqdm | 4.67.1 |

其中，NetworkX 是当前 `FrozenLake_Experiment.py` 顶部导入所需的依赖；tqdm 供原有课程算法使用。CPU 即可运行当前表格实验。

如需安装与当前环境一致的依赖：

```bash
python -m pip install "numpy==2.3.5" "matplotlib==3.11.2" "gymnasium==1.4.0" "networkx==3.4.2" "tqdm==4.67.1"
```

在项目根目录运行，以确保 `Environment`、`Experiment` 和 `FrozenLake` 可以正确导入：

```bash
# 简单随机游走环境演示
python -m Environment.simple_line_environment

# 简单环境的 Actor–Critic 与量化实验
python -m Experiment.TD0

# FrozenLake 实验
python -m Experiment.FrozenLake_Experiment
```

两份实验脚本目前都在 `main()` 中设置训练参数。运行后会打印价值结果并显示浮点、量化 RMSE 图；Matplotlib 窗口阻塞时，关闭第一张图后显示下一张。`PLOT_RMSE = False` 可关闭显示。

## 4. 简单环境与学习方法

### 4.1 环境

```text
左终点 0 ← 1 ↔ 2 ↔ 3 ↔ 4 ↔ 5 → 6 右终点
                   起点
```

每回合从状态 3 开始。动作 0 向左，动作 1 向右；进入右终点奖励为 1，其他转移奖励为 0。状态 0、6 终止，终止后的未来价值为 0。

当策略固定为左右各 50%、gamma 为 1 时，五个非终止状态的真实价值是：

```text
[1/6, 2/6, 3/6, 4/6, 5/6]
```

这组答案用于核对固定随机策略。当前 Actor 会改变动作概率，因此训练时需要重新计算当前策略的真实价值。

### 4.2 Critic 与 Actor

Critic 使用一步 TD 更新。终止转移只使用即时奖励，其他转移使用下一状态价值：

$$
\delta_t = r_{t+1} + \gamma (1-d_t)V(s_{t+1}) - V(s_t),
\qquad V(s_t) \leftarrow V(s_t)+\alpha\delta_t.
$$

其中，d 表示真正终止；当前实现中终止状态的价值始终为 0。

简单环境 Actor 为每个状态保存一个参数，向右概率为 sigmoid(theta)。右动作记为 1、左动作记为 0，其更新为：

$$
\theta(s_t) \leftarrow \theta(s_t)+\beta\delta_t\bigl(a_t-\pi(\text{right}\mid s_t)\bigr).
$$

同一次转移中的 Critic 和 Actor 使用更新前计算出的同一个 TD 误差。

### 4.3 量化模型

每次更新 Vq 后，将其投影到固定二进制小数网格：

$$
Q_F(x)=\frac{\operatorname{rint}(2^F x)}{2^F},\qquad \Delta=2^{-F}.
$$

F 对应代码中的 `frac_bits`，表示小数位数。`np.rint` 为最近舍入，恰好处于中点时取偶。

当前采用高精度中间运算，只在更新后的价值存储位置模拟量化。Vq 的 NumPy 数据类型仍为 float64；没有模拟完整字长、整数溢出或实际位打包。因此，这些结果反映量化网格误差，尚不能直接用于宣称实际内存、能耗或速度收益。

当前 Actor 使用浮点 V 产生的 TD 误差更新。Vq 跟随同一条经验轨迹学习，不反馈给 Actor。这是同一策略下的两个 Critic 对照；量化影响策略学习的独立闭环实验尚未开展。

## 5. 当前策略真值与 RMSE

真值函数计算当前冻结策略的 V^pi。先将动作概率与环境转移概率相乘，再构造：

$$
r_\pi(s)=\sum_a\pi(a\mid s)\sum_{s',r,d}p(s',r,d\mid s,a)r,
$$

$$
P_\pi(s,s')=\sum_a\pi(a\mid s)\sum_{r,d}p(s',r,d\mid s,a)(1-d).
$$

P_pi 只保留非终止转移，因此部分行的和可以小于 1，不需要重新归一化。终止转移的即时奖励保留在 r_pi 中。

随后通过 `np.linalg.solve` 求解：

$$
(I-\gamma P_\pi)V^\pi=r_\pi.
$$

简单环境手动构造这两个量；FrozenLake 使用 `env.unwrapped.P` 枚举转移。计算的是当前策略的价值，不是 VI/PI 得到的最优价值 V*。

每回合结束后，用当时的 theta 求真值，再与同一时刻的 V、Vq 比较：

$$
\mathrm{RMSE}=\sqrt{\frac{1}{|\mathcal S_{nt}|}\sum_{s\in\mathcal S_{nt}}(V(s)-V^\pi(s))^2}.
$$

`q_rmse` 将公式中的 V 换成 Vq。这里的 q 表示 quantized，并非 Q-learning 的动作价值 Q。

简单环境统计状态 1～5；默认 FrozenLake 统计 11 个非终止状态。洞和目标的恒零误差不参与平均。

当 gamma=1 时，线性方程能否唯一求解依赖策略的终止性质；若出现不能到达终点的封闭状态循环，需要单独分析。

## 6. 已完成的简单环境精度扫描

完整结果位于 [实验归档目录](Experiment/results/frac_bits_sweep_2026-12-07/README.md)。

实验沿用原始 TD0.py，每组 10,000 回合，种子 6885，alpha=0.1、beta=0.05、gamma=1。独立运行器仅在内存中覆盖 `FRAC_BITS`，扫描前后的源码哈希一致。归档中的源码快照与当前 TD0.py、简单环境文件也已核对一致。

所有组的浮点价值、policy、真实价值与浮点 RMSE 历史完全相同。浮点最终 RMSE 为 **0.00348823**，末 1,000 回合平均 RMSE 为 **0.05423253**。

| frac_bits | 最终 q_rmse | 末 1,000 回合平均 q_rmse |
| ---: | ---: | ---: |
| 2 | 0.94643594 | 0.94447398 |
| 3 | 0.86357015 | 0.86142013 |
| 4 | 0.68620806 | 0.68350923 |
| 6 | 0.18168625 | 0.16468921 |
| 8 | 0.03743688 | 0.05023384 |
| 10 | 0.00732217 | 0.05095942 |
| 12 | 0.00298121 | 0.05351707 |
| 16 | 0.00346639 | 0.05420865 |

![简单环境精度扫描总览](Experiment/results/frac_bits_sweep_2026-12-07/comparison.png)

本次观测中，2～4 位的量化价值误差很大；12、16 位的最终结果接近浮点基准。12 位在最终检查点的误差略低于浮点，不能据此认定它普遍优于浮点。尾段平均误差也没有随位数严格单调下降。

这是一个训练种子的结果。末 1,000 回合均值是时间平均，不是多个种子的统计平均，也不是置信区间。

归档包含：

- [summary.csv](Experiment/results/frac_bits_sweep_2026-12-07/summary.csv)：最终和尾段 RMSE 汇总。
- [final_values_all_bits.csv](Experiment/results/frac_bits_sweep_2026-12-07/final_values_all_bits.csv)：各精度最终 V、Vq、真值与策略。
- [final_policy.csv](Experiment/results/frac_bits_sweep_2026-12-07/final_policy.csv)：共享的最终策略。
- 各 `frac_bits_XX/` 目录：逐回合 `metrics.csv`、完整 `history.npz`、最终 JSON、终端输出及图像。
- [manifest.json](Experiment/results/frac_bits_sweep_2026-12-07/manifest.json)：参数、依赖版本、源码哈希与一致性检查。
- [run_sweep.py](Experiment/results/frac_bits_sweep_2026-12-07/run_sweep.py)：独立扫描与结果保存程序。

## 7. FrozenLake 当前实现

环境为默认滑动 4×4 FrozenLake：16 个状态、4 个动作。动作编号为左 0、下 1、右 2、上 3。到达目标奖励为 1，其他转移奖励为 0。

Critic 使用长度为 16 的 V、Vq；Actor 使用形状为 (16, 4) 的 theta，每行 softmax 得到四动作概率，更新为：

$$
\theta(s_t,:)\leftarrow\theta(s_t,:)+\beta\delta_t
\left[\operatorname{onehot}(a_t)-\pi(\cdot\mid s_t)\right].
$$

当前默认参数：10,000 回合，alpha=0.1、beta=0.1、gamma=1、frac_bits=8，动作生成器种子为 6885。

已接入的功能包括：

- 每回合重新设置 done，正常执行环境交互。
- 浮点与量化 Critic 同轨迹更新。
- 利用完整当前策略计算长度为 16 的真实价值。
- 每回合记录非终止状态的 rmse、q_rmse，并在结束后显示曲线。

真值函数已用随机策略、确定性非滑动策略和不同折扣因子核对。随机均匀策略、gamma=1 时，默认滑动地图的起点价值约为 **0.01393980**，可用于检查。端到端训练已运行检查，但还没有形成与简单环境扫描相同的正式 FrozenLake 多精度结果归档。

## 8. 正式 FrozenLake 对照前需要处理的问题

1. **环境随机数。** 当前每回合都调用 `env.reset(seed=6885)`，会重复重置环境随机数序列。后续应明确改为仅首回合设种子，并为动作、环境和随机舍入分别管理随机数。
2. **成功次数。** 当前 `success_count` 在 `terminated=True` 时增加，包含掉洞，不能作为成功次数或成功率。统计到达目标应依据目标奖励，并单独记录超时。
3. **时间上限与真值口径。** 真值函数使用基础环境的转移表，不包含 TimeLimit 的 100 步限制；当前 TD 在超时时仍 bootstrap。独立测试中的 100 步成功率应与基础环境的无限时域价值区分报告。
4. **训练和评价。** 增加冻结策略后的独立测试回合，并记录成功率、平均回报与步数。
5. **低精度反馈。** 当前量化 Critic 不影响 Actor。若研究量化对控制的影响，需要另设由量化 Critic 驱动 Actor 的实验，并允许策略与轨迹发生变化。
6. **统计与归档。** 将种子、位数和训练预算配置化，保存逐回合历史，先探索少量种子，再对关键比较增加训练种子并报告不确定性。

上述问题记录当前代码状态；本 README 的编写没有修改训练脚本。

## 9. 下一阶段计划

先完成 FrozenLake 的浮点基准检查和多精度结果归档，再按顺序开展：

1. 固定位数和学习率，比较最近舍入与随机舍入，记录更新丢失、偏差和 RMSE。
2. 选择代表性低精度设置，比较带明确残差位数预算的误差反馈。
3. 对固定编码位数学习共享量化尺度，分别验证重建误差和在线 TD 学习误差。
4. 在多个环境配置和训练轨迹上收集校准数据，探索小型 ML 模型预测尺度，并在未见配置上测试。

所有扩展都需要说明训练成本和部署成本；存储预算应包含价值编码、尺度、残差及任何持续运行的模型。尺度学习和 ML 模型目前只完成了方法讨论，尚无实现或实验结果。
