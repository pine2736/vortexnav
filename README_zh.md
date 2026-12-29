<h1 align="center">VortexNav：涡流环境下基于局部感知的强化学习导航</h1>

<p align="center">Xuesong Zhong, Bozhen Lai, Jiaqiang Xia, Jialin Zou, Yingzheng Liu, Xin Wen<br>上海交通大学</p>

<p align="center">
  <a href="#方法">方法</a> · <a href="#结果">结果</a> · <a href="#策略与代码">策略与代码</a> · <a href="#致谢">致谢</a> · <a href="README.md">English</a>
</p>

<p align="center">
  <img src="docs/badges/paper.svg" alt="Paper: under review at JFM">
  <img src="docs/badges/pytorch.svg" alt="PyTorch + CUDA">
</p>

<p align="center"><img src="docs/teaser.gif" width="840" alt="训练好的策略在单、双、三圆柱尾流中逆流到达目标"></p>

<p align="center"><sub>训练好的策略在单、双、三圆柱尾流中逆流到达目标。黑点为起点，星号为目标，底色为涡量。</sub></p>

VortexNav 训练智能体（海洋航行器、四旋翼等载具的质点模型）在非定常涡流中**从任意起点到达任意目标**，来流速度等于它的最大航速。策略只感知目标的相对位移和所在处的流动（流速及其横向梯度），全部以自身为参照，由此控制航速和转向；它不知道自己的绝对位置、绝对朝向和时间。

- **能逆流。** 全部任务的成功率为 **83%–94%**，逆流任务为 **69%–88%**；用已发表的奖励、折扣和奖励中心化训练的基线分别为 50%–58% 和 0%–9%。
- **省能耗。** 策略随流动主动调速，在单、双圆柱尾流中顺流航行时，推进能耗比同一策略全速航行最多低约 **40%**。
- **训练快。** 把原来的 CPU 环境和 off-policy 算法 V-RACER 重写到 GPU 上（PyTorch 加自定义 CUDA 核函数），单卡同时训练 12 个随机种子，合计每秒 6200–8500 步；CPU 版单次训练约 430 步，总吞吐为其 **14–20 倍**。

## 方法

<p align="center"><img src="docs/method.png" width="900" alt="尾流环境与 V-RACER 智能体构成的闭环"></p>

**环境。** 雷诺数 400 的二维圆柱尾流，由开源流体求解器 IBAMR 计算。智能体的速度等于当地流速加自身航速。最大航速等于来流速度，因此正面顶流无法前进，只能利用尾流中较慢的流体。

**奖励。** 接近目标和到达目标得分，扣除推进能耗（与 *U*³ 成正比）和航行时间。到达奖励取单回合可能的最大代价，因此到达总是划算的。折扣因子取 1。

**算法。** V-RACER，一种带经验回放的 off-policy actor–critic 算法。策略和价值共用一个 128 × 128 网络。

## 结果

<p align="center"><img src="docs/results.png" width="800" alt="基线与能耗–时间策略的成功率（%）。单圆柱：全部任务 50.0 和 83.2，逆流 0.0 和 68.7，顺流 99.7 和 97.2。双圆柱：57.7 和 93.8，8.9 和 88.1，98.7 和 98.9。三圆柱：50.1 和 85.7，1.2 和 74.8，97.8 和 96.6。"></p>

<p align="center"><sub>每类尾流 960 个任务的成功率（%），12 个随机种子的均值 ± 标准差。基线采用 Jiao <i>et al.</i> (2025) 的奖励、折扣因子（0.995）和奖励中心化，观测、动作和训练量与本文相同。</sub></p>

<p align="center"><img src="docs/trajectories.png" width="760" alt="能耗–时间策略与基线在三类尾流中的路线"></p>

<p align="center"><sub>选取的任务，两种策略：能耗–时间策略（绿）到达目标；图中所有逆流和横穿任务，基线（虚线）都离开了流场区域。</sub></p>

策略确实依赖局部感知：去掉流速输入重新训练，单圆柱成功率由 83% 降到 8%。GPU 环境与 CPU 环境一致：11520 次评估的结局和步数完全相同。

## 策略与代码

论文在审。本仓库以介绍工作为主，附训练好的策略和部分代码：

- [`policies/`](policies)：每类尾流一个训练好的策略（12 个种子中的第一个），由 [`policy.py`](policy.py) 用 NumPy 运行。
- [`gpu/`](gpu)：GPU 环境中的流场查询，包括在自适应网格上批量采样非定常尾流的 [CUDA 核函数](gpu/wake.cu)、对应的[数据结构](gpu/wake.py)，以及在运行时编译核函数并作用于 PyTorch 张量的[调用工具](gpu/cuda.py)。

## 致谢

- 智能体环境和基线奖励建立在 [Jiao *et al.* (2025)](https://doi.org/10.1038/s41467-025-58125-6) 公开的代码之上，其任务参考 [Gunnarson *et al.* (2021)](https://doi.org/10.1038/s41467-021-27015-y)。我们加入了可调航速和任意起终点任务，并把环境重写到 GPU 上。
- 学习算法是我们参照 [smarties](https://github.com/cselab/smarties) 实现的 V-RACER（[Novati & Koumoutsakos, 2019](https://proceedings.mlr.press/v97/novati19a.html)）。
- 流场由 [IBAMR](https://ibamr.github.io) 计算，输入文件改自 Jiao *et al.*
