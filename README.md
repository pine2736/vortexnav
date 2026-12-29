<h1 align="center">VortexNav: Global Navigation from Local Flow Sensing via Reinforcement Learning</h1>

<p align="center">Xuesong Zhong, Bozhen Lai, Jiaqiang Xia, Jialin Zou, Yingzheng Liu, Xin Wen<br>Shanghai Jiao Tong University</p>

<p align="center">
  <a href="#method">Method</a> · <a href="#results">Results</a> · <a href="#policies-and-code">Policies and code</a> · <a href="#acknowledgements">Acknowledgements</a> · <a href="README_zh.md">中文</a>
</p>

<p align="center">
  <img src="docs/badges/paper.svg" alt="Paper: under review at JFM">
  <img src="docs/badges/pytorch.svg" alt="PyTorch + CUDA">
</p>

<p align="center"><img src="docs/teaser.gif" width="840" alt="Trained policies swimming upstream to a target behind one, two and three cylinders"></p>

<p align="center"><sub>Trained policies reach upstream targets behind one, two and three cylinders. Black dot: start; star: target; colour: vorticity.</sub></p>

VortexNav trains a swimmer, a point model of a vehicle such as a marine craft or a quadrotor, to travel between **arbitrary start and target points** in unsteady vortex wakes, in a current as fast as its own top speed. The policy sees only the displacement to the target and the flow at its body (velocity and transverse gradient), all in its body frame, and sets its speed and turning rate. It has no access to its absolute position, its absolute heading or the time.

- **Goes upstream.** The policies complete **83–94%** of all tasks and **69–88%** of the upstream ones. A baseline trained with the published reward, discount and reward centring completes 50–58% and 0–9%.
- **Saves energy.** The policy adjusts its speed to the flow. Going downstream behind one or two cylinders, it spends up to about **40%** less propulsion energy than the same policy forced to full speed.
- **Trains fast.** We rewrote the CPU environment and the off-policy learner V-RACER for the GPU, in PyTorch with custom CUDA kernels. Twelve seeds train together on one card at 6,200–8,500 steps per second in total, against about 430 for one run of our CPU version (**14–20×**).

## Method

<p align="center"><img src="docs/method.png" width="900" alt="Closed loop between the wake environment and the V-RACER agent"></p>

**Environment.** Two-dimensional wakes at Reynolds number 400, computed with the open-source flow solver IBAMR. The swimmer moves with the local flow plus its own velocity; its speed limit equals the free stream, so it cannot make headway against the undisturbed current and has to use the slower fluid inside the wake.

**Reward.** Progress towards the target and an arrival bonus, minus propulsion energy (∝ *U*³) and travel time. The bonus equals the largest cost an episode can incur, so arriving always pays off. The discount factor is 1.

**Learner.** V-RACER, an off-policy actor–critic method with experience replay. Actor and critic share one 128 × 128 network.

## Results

<p align="center"><img src="docs/results.png" width="800" alt="Success rates in per cent, baseline and energy–time policy. Single cylinder: all tasks 50.0 and 83.2, upstream 0.0 and 68.7, downstream 99.7 and 97.2. Twin cylinders: 57.7 and 93.8, 8.9 and 88.1, 98.7 and 98.9. Triple cylinders: 50.1 and 85.7, 1.2 and 74.8, 97.8 and 96.6."></p>

<p align="center"><sub>Success rate (%) on 960 tasks per wake, mean ± standard deviation of 12 seeds. The baseline uses the reward, discount factor (0.995) and reward centring of Jiao <i>et al.</i> (2025), with the same observations, actions and training budget.</sub></p>

<p align="center"><img src="docs/trajectories.png" width="760" alt="Paths of the energy-time policy and of the baseline in the three wakes"></p>

<p align="center"><sub>Selected tasks, two policies: the energy–time policy (green) reaches its targets, the baseline (dashed) leaves the domain on every upstream and crossing task shown.</sub></p>

The policy depends on what it senses: retrained without the flow inputs, its success rate behind one cylinder falls from 83% to 8%. The GPU environment reproduces the CPU environment: 11,520 evaluation episodes end with the same outcome after the same number of steps.

## Policies and code

The paper is under review. This repository presents the work, with the trained policies and selected parts of the code:

- [`policies/`](policies) holds one trained policy per wake, the first of the 12 seeds, and [`policy.py`](policy.py) runs them in NumPy.
- [`gpu/`](gpu) is the flow lookup of the GPU environment: a [CUDA kernel](gpu/wake.cu) that samples an unsteady wake on an adaptive mesh at many points at once, the [data structure](gpu/wake.py) behind it, and a [launcher](gpu/cuda.py) that compiles kernels at run time and calls them on PyTorch tensors.

## Acknowledgements

- The swimmer environment and the baseline reward build on the published code of [Jiao *et al.* (2025)](https://doi.org/10.1038/s41467-025-58125-6), whose task follows [Gunnarson *et al.* (2021)](https://doi.org/10.1038/s41467-021-27015-y). We added adjustable speed and arbitrary start and target points, and rewrote the environment for the GPU.
- The learner is our implementation of V-RACER ([Novati & Koumoutsakos, 2019](https://proceedings.mlr.press/v97/novati19a.html)), after the authors' [smarties](https://github.com/cselab/smarties).
- The wakes were computed with [IBAMR](https://ibamr.github.io), with an input file adapted from Jiao *et al.*
