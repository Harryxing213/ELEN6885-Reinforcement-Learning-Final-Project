# 有限精度 TD(0) 与自适应量化精度实验

更新日期：2026 年 12 月 9 日。

> **2026 年 12 月 15 日更新：** 本文后续内容记录的是当时的实验状态。当前 1,200 个检查点的离线标签已完成，保存在 `actor_critic/labels_complete/`；离线精度选择对照见 `results/precision_selection.md`。在线精度切换和独立泛化测试仍未完成。旧课程作业及一次性历史扫描已移出当前项目并保留备份。

本项目研究表格强化学习中的价值量化：减少价值函数的小数位数后，TD(0) 的学习误差如何变化？能否根据训练状态，选择满足误差容限的较低精度？

实验从简单随机游走环境开始，已迁移到 FrozenLake。目前完成了 Actor–Critic、浮点与量化 Critic 对照、当前策略真值计算、多精度数据采集、离线标签生成和精度选择对照。

## 当前进度

| 工作 | 状态 |
| --- | --- |
| 简单随机游走环境、TD(0) 与 Actor–Critic | 已实现 |
| 简单环境不同 frac_bits 的初步对照 | 已开展，历史结果为单种子实验 |
| FrozenLake softmax Actor–Critic | 已实现 |
| 当前策略的真实价值与 RMSE | 已实现 |
| 先训练 Actor、再冻结策略采集数据 | 已实现 |
| 每窗口采集 12 个特征并保存检查点 | 已实现 |
| FrozenLake 6 种精度 × 4 个采样种子 | 已完成采集，共 1,200 个 collect 检查点 |
| 从检查点试验候选精度、生成参考标签 | 已完成 1,200 个检查点 |
| ML 精度预测、在线切换与独立测试 | 离线预测对照已完成；在线切换与独立测试待开展 |
| 可学习量化尺度、随机舍入、误差反馈 | 本 Actor–Critic 分支尚未实现；`fxtd/` 另有随机舍入 |

## 目录结构

~~~text
actor_critic/
├── README_zh.md
├── Environment/
│   ├── __init__.py
│   └── simple_line_environment.py       # 简单随机游走环境
├── Experiment/
│   ├── __init__.py
│   ├── TD0.py                          # 简单环境 Actor–Critic 与量化对照
│   ├── FrozenLake_Experiment.py         # Actor 训练、冻结策略和特征采集
│   ├── generate_labels.py              # 独立离线标签生成程序
│   └── results.zip                     # 采集数据及检查点
└── labels_complete/                    # 完整离线标签
~~~

当前研究入口位于 `actor_critic/Experiment/`。FrozenLake 环境由 Gymnasium 提供。小规模验证数据应与正式训练数据分开。

## 环境安装与运行

当前已使用 Python 3.12.9 和以下依赖运行实验，CPU 即可：

~~~bash
conda create -n rl-quantization python=3.12.9
conda activate rl-quantization
python -m pip install "numpy==2.3.5" "matplotlib==3.11.2" "gymnasium==1.4.0" "networkx==3.4.2" "tqdm==4.67.1"
~~~

在包含 `actor_critic/` 的项目根目录执行（以下是 macOS / Linux 命令）：

~~~bash
# 简单环境演示
PYTHONPATH=actor_critic python -m Environment.simple_line_environment

# 简单环境 Actor–Critic 与量化对照
PYTHONPATH=actor_critic python -m Experiment.TD0

# FrozenLake：先训练一次 Actor，再执行全部 24 组采集
PYTHONPATH=actor_critic python -m Experiment.FrozenLake_Experiment

# 查看标签程序的命令行参数
python -m actor_critic.Experiment.generate_labels --help
~~~

采集脚本的回合数、学习率和窗口大小在 main() 中设置；精度列表由 FRAC_BITS 设置，采样种子在脚本末尾设置。每次执行会创建新的 run 目录。当前 FrozenLake 的 PLOT_RMSE=False，保存数值结果但不自动导出图片；简单环境默认显示 RMSE 图。

## 环境与学习方法

### 简单随机游走

状态为 0～6，起点为 3。动作 0 向左、动作 1 向右；进入状态 6 奖励为 1，其他转移奖励为 0。状态 0 和 6 为终点。

固定左右各 50% 的策略、gamma=1 时，五个非终止状态的真实价值为：

~~~text
[1/6, 2/6, 3/6, 4/6, 5/6]
~~~

Actor 使用 sigmoid 参数化向右概率。策略学习后，真值随策略变化，不能继续使用上述随机策略答案作为训练基准。

### FrozenLake Actor–Critic

使用 Gymnasium FrozenLake-v1，默认 4×4 地图，is_slippery=True。共有 16 个状态，动作编号为左 0、下 1、右 2、上 3；到达目标奖励为 1。洞和目标是终止状态，RMSE 只统计其余 11 个状态。

Actor 参数 theta 的形状为 (16, 4)，每行经过 softmax 得到动作概率。浮点 Critic 保存 V，量化 Critic 保存 Vq，两者沿同一条经验轨迹更新。

TD(0) 更新为：

$$
\delta_t=r_{t+1}+\gamma(1-d_t)V(s_{t+1})-V(s_t),
\qquad V(s_t)\leftarrow V(s_t)+\alpha\delta_t.
$$

其中 d 表示环境真正终止。当前终止状态价值保持为 0；TimeLimit 截断结束回合，但仍保留 bootstrap。

训练 Actor 时，使用浮点 Critic 的 TD 误差更新：

$$
\theta(s_t,:)\leftarrow\theta(s_t,:)+\beta\delta_t
\left[\operatorname{onehot}(a_t)-\pi(\cdot\mid s_t)\right].
$$

量化 Critic 当前不反馈给 Actor，本阶段主要研究固定策略下的价值估计精度。

### 量化模型

每次更新量化 Critic 后应用最近舍入：

$$
V_q(s_t)\leftarrow Q_F\left(V_q(s_t)+\alpha\delta_t^q\right),
\qquad Q_F(x)=\frac{\operatorname{rint}(2^F x)}{2^F}.
$$

frac_bits 对应 F，网格间隔为 2^(-F)。np.rint 在恰好位于中点时取偶。若更新量过小，舍入后的值可能完全不变，造成有效更新丢失。

当前数组仍为 NumPy float64，只在更新后模拟价值存储时的量化网格。frac_bits 不是完整字长；尚未模拟整数范围、溢出、位打包或低精度算术。因此不能直接把当前结果解释为实际内存、速度或能耗收益。

## 当前策略真值与误差指标

calculate_true_values() 冻结当前完整策略，构造奖励向量和非终止转移矩阵：

$$
r_\pi(s)=\sum_a\pi(a\mid s)\sum_{s',r,d}p(s',r,d\mid s,a)r,
$$

$$
P_\pi(s,s')=\sum_a\pi(a\mid s)\sum_{r,d}p(s',r,d\mid s,a)(1-d).
$$

再使用 np.linalg.solve 求解：

$$
(I-\gamma P_\pi)V^\pi=r_\pi.
$$

FrozenLake 的模型来自 env.unwrapped.P。终止转移的即时奖励保留在奖励向量中，终止后的未来价值不进入矩阵。这计算的是当前策略的 Vπ，不是最优策略价值 V*。当 gamma=1 时，唯一解依赖策略及其终止性质。

对非终止状态集合计算：

$$
\mathrm{RMSE}=\sqrt{\frac{1}{|\mathcal S_{nt}|}
\sum_{s\in\mathcal S_{nt}}\left(V(s)-V^\pi(s)\right)^2}.
$$

q_rmse 使用同一公式，将 V 替换为 Vq；这里的 q 表示 quantized。真值基于基础环境模型，不包含 TimeLimit 的有限时域，不能直接视为 100 步内的成功率。

## 数据采集流程与当前规模

采集分为两个阶段：

1. **warmup：训练策略。** 从零初始化 Actor 和两个 Critic，运行 10,000 回合，保存 Actor 参数。浮点 Critic 驱动 Actor 更新。
2. **collect：冻结策略。** 加载 warmup 的 Actor 参数，重新从零初始化两个 Critic，在不同固定精度和采样种子下采集数据，Actor 不再变化。每 200 回合保存特征和检查点。

当前正式数据配置：

| 参数 | 数值 |
| --- | --- |
| 环境 | FrozenLake 4×4，滑动开启 |
| warmup | 1 组，种子 6885，量化分支 F=16 |
| collect 精度 | 4、6、8、10、12、16 |
| collect 动作与环境种子 | 6885、6886、6887、6888 |
| 每组回合数 | 10,000 |
| alpha / beta / gamma | 0.1 / 0.1 / 1 |
| 特征窗口 | 200 回合 |
| collect 组数 | 24 |
| 每组特征行及检查点数 | 50 |
| collect 总特征行及检查点数 | 1,200 |

已核对 24 组 collect 均保存了 10,000 行逐回合指标和最终结果。warmup 另有 50 个检查点，标签程序会跳过它们。

这些数据来自同一个训练后冻结策略、同一张地图。4 个种子是 Critic 采样种子，并非 4 次独立 Actor 训练。相同策略和种子下，不同精度共享经验轨迹。

### 12 个模型输入特征

| 特征 | 含义 |
| --- | --- |
| current_frac_bits | 当前量化小数位数 |
| alpha | Critic 学习率 |
| training_progress | 已完成回合数 / 总回合数 |
| mean_Vq | 窗口结束时非终止状态 Vq 的均值 |
| std_Vq | 窗口结束时非终止状态 Vq 的标准差 |
| mean_abs_td_error | 窗口内量化 Critic TD 误差的绝对值均值 |
| std_td_error | 窗口内带符号量化 TD 误差的标准差 |
| dropped_update_ratio | 非零理论更新中，量化后存储值未变化的比例 |
| mean_abs_rounding_error | 量化前候选值与量化后值的绝对差均值 |
| median_update_to_grid | 窗口内 abs(alpha × delta_q) / 2^(-F) 的中位数 |
| state_coverage | 窗口内访问过的非终止状态占全部 11 个非终止状态的比例 |
| time_since_switch | 距上次精度切换的回合数 |

当前采集全程使用固定精度，没有实际切换，time_since_switch 等于已完成回合数；alpha 也是常量。现有数据还不足以学习这些变量变化带来的影响。

features.csv 还包含 run、checkpoint、窗口范围、步数、非零更新数及历史尾段误差等元数据，共 21 列。历史或未来 RMSE 不属于上述 12 个模型输入。

### 每组采集文件

~~~text
feature_collection/<run_id>/
├── config.json
├── features.csv
├── metrics.csv
├── policy.npy
├── final_results.npz
└── checkpoints/
    ├── <run_id>_ep00200.npz
    ├── <run_id>_ep00400.npz
    └── ..._ep10000.npz
~~~

| 文件 | 内容 |
| --- | --- |
| config.json | 阶段、环境、种子、训练参数和标签默认参数 |
| features.csv | 每窗口一行的 12 个特征及元数据 |
| metrics.csv | 每回合一行：episode、rmse、q_rmse |
| policy.npy | Actor 参数 theta，形状 (16, 4)；需经过 softmax 才是动作概率 |
| final_results.npz | 最终 V、Vq、theta、true_values，以及完整 rmse、q_rmse 序列 |
| checkpoints/*.npz | 窗口结束时的 V、Vq、theta、真值、窗口访问次数、回合数、精度、alpha、gamma 和随机数状态 |

检查点中，V、Vq、true_values、visits 的形状为 (16,)，theta 为 (16, 4)。随机数状态以 JSON 字符串保存。

## 离线参考标签生成

generate_labels.py 为每个 collect 检查点试验候选精度，回答：**从当前量化价值继续学习，下一段训练中，哪些精度能满足相对浮点基准的误差容限？**

默认候选为 [4, 6, 8, 10, 12, 16]，每个检查点使用 3 个未来试验种子，每次继续训练 200 回合，以最后 50 回合的平均 RMSE 评分，额外误差容限为 0.01。

具体流程：

1. 读取检查点，冻结 Actor，计算该策略的真实价值。
2. 浮点分支从保存的 V 开始；所有候选量化分支从同一份保存的 Vq 开始，并立即量化到各自候选网格。
3. 每次未来试验中，浮点和全部量化分支使用完全相同的动作、转移和奖励。
4. 分别计算尾段平均误差，再对多个试验的误差差值取均值。
5. 在平均额外误差不超过容限的候选中，选择最小位数作为 best_next_frac_bits。

记平均额外误差为：

$$
\overline{\Delta E}(F)=\frac{1}{K}\sum_{k=1}^{K}
\left(\overline{E}_{q,k}(F)-\overline{E}_{float,k}\right).
$$

则标签规则为：

$$
F_{label}=\min\left\{F\in\mathcal F:
\overline{\Delta E}(F)\le\varepsilon\right\},
\qquad \varepsilon=0.01.
$$

其中每次试验的误差先对尾段 50 回合取均值。该规则限制相对浮点基准的额外误差，**不代表 q_rmse 本身必须小于 0.01**。程序逐个评价候选，不假设误差随位数严格单调下降。

增加精度不会从浮点 V 恢复过去丢失的信息；标签取决于当前 Vq 及其历史。当全部候选都不满足条件时，目标留空并保存 feasible=False，不会强行把最大位数标成合格。

未来试验使用由检查点 ID 和试验种子派生的新随机数流，同一检查点内各候选共享轨迹。当前标签程序不直接续接检查点保存的随机数状态。原始检查点不被改写。

### 运行方法

已有的 1,200 个标签可直接在 `actor_critic/labels_complete/` 查看。若需要重新生成，先将采集检查点从 `actor_critic/Experiment/results.zip` 解压到 `actor_critic/Experiment/`，使 `actor_critic/Experiment/results/feature_collection/` 存在，再在项目根目录执行：

~~~bash
# 小规模检查：仅处理前 3 个检查点
python -m actor_critic.Experiment.generate_labels --max-checkpoints 3

# 全量生成，默认跳过 warmup
python -m actor_critic.Experiment.generate_labels

# 自定义设置，写入一个尚不存在的新目录
python -m actor_critic.Experiment.generate_labels \
  --data-root actor_critic/Experiment/results/feature_collection \
  --output actor_critic/Experiment/results/labeled_data/custom_labels \
  --bits 4 6 8 10 12 16 \
  --trial-seeds 9001 9002 9003 \
  --trial-episodes 200 \
  --eval-tail 50 \
  --tolerance 0.01
~~~

默认结果保存到 `actor_critic/Experiment/results/labeled_data/labels_<随机ID>/`。指定的输出目录必须尚不存在。脚本逐检查点写出结果，但当前没有自动断点续跑选项。

全量默认任务包含 1,200 × 3 × 200 = **720,000 个额外环境回合**，每次转移同时更新 6 个量化分支。已有完整标签，无需为查看结果重复运行。

### 输出结构

| 文件 | 每行含义 | 全量默认行数 |
| --- | --- | ---: |
| candidate_results.csv | 一个检查点、一个候选精度、一次未来试验的结果 | 21,600 |
| candidate_summary.csv | 一个检查点、一个候选精度的跨试验统计 | 7,200 |
| labels.csv | 一个检查点的最终标签、可行性和误差余量 | 1,200 |
| training_data.csv | 一个检查点的特征、标签、容限和分组标识 | 1,200 |
| manifest.json | 参数、进度、输入及源码哈希、任务状态 | — |

表中是完整运行的预期行数，不代表当前任务已完成。应同时检查 manifest.json 中 status="complete"、完成数与预期数一致，以及输出行数。

training_data.csv 包含 19 列：4 个身份/分组字段、12 个特征、tolerance、best_next_frac_bits、feasible。policy_id 标识策略；split_group 将相同策略、地图和原始采样种子的相关数据归为一组。

## 标签可靠性与研究边界

这些是**有限未来试验生成的参考标签，不是绝对最优精度的真值**。策略价值可以通过已知模型求解，而精度标签还依赖候选集合、随机轨迹、评价窗口、当前价值状态和误差容限。

- 默认只有 3 次未来试验，存在抽样波动。当前按均值判定，没有置信区间保证，也不要求每次试验都满足容限。
- 评价范围是接下来的 200 回合，不能保证整个后续训练过程都合格。
- 只在已试验的 6 个候选中选择，没有覆盖所有整数位数。
- tolerance_margin 越接近 0，选择越接近阈值；candidate_summary.csv 的 std_rmse_gap 记录差值的跨试验样本标准差。二者可辅助发现需要复验的样本，但不是标签正确率证明。
- 当前同一策略、同一地图的数据主要用于建立流程，尚不能证明对新策略、新地图或真实在线切换的泛化能力。

对于临界标签或波动较大的候选，可增加独立未来试验复核。容限改变时，可以依据已保存的候选评分重新筛选标签；若改变未来训练时长或增加候选精度，需要对应的新试验。

## 下一阶段

1. 等待正式标签任务完成，检查完整性、类别分布、无可行候选比例和临界标签。
2. 用 12 个特征预测 best_next_frac_bits，比较简单规则与小型分类模型。feasible=False 的样本保留用于诊断或单独建模，不能把空标签当成有效位数。
3. 按 split_group 分组划分训练与测试集，避免将同一经验轨迹的不同精度、相邻窗口随机分到两边。当前只有 4 个采样分组，还需补充独立策略和种子。
4. 若训练时使用多个容限，将 tolerance 加入输入；容限固定时可保持 12 个输入。未来 RMSE、候选评分和标签结果不作为在线输入。
5. 接入精度预测器，补充实际切换产生的数据，并使用未参与标签生成的独立种子评价。
6. 对比固定高精度、固定低精度、规则控制器和 ML 控制器，报告平均精度、尾段 RMSE、容限违反率与模型开销，而非只报告分类准确率。

尺度学习属于后续可选扩展：它学习量化步长或范围，与当前选择离散 frac_bits 的任务不同，现阶段没有对应训练结果。
