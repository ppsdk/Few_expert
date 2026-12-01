# 基于动作草稿校正的两步 VLA 动作生成

2026-12-01 · 项目主文档 v7 · 研究候选，待实现和闭环验证

**研究目标**　把预训练 π₀.₅ 蒸馏成每个动作块只调用两次 Action Expert 的策略。第一步生成中间态，从第一步的更新外推得到完整动作草稿。第二步读取该草稿，对整块动作做一次残差校正。

## 开发底座

Few_expert 将 MagiclabRobotics/Inference 作为代码底座。上游源码固定在提交 [bb6934e](https://github.com/MagiclabRobotics/Inference/commit/bb6934e7a472ab2c991787c079b184f7c52342be)，收录在 [`vendor/magiclab-inference/`](vendor/magiclab-inference/) 下。普通克隆即可获取源码、依赖锁文件和测试。[上游 Apache-2.0 许可证](vendor/magiclab-inference/LICENSE)

- **模型和采样。** 从 [`Pi0.compute_loss` 和 `Pi0.sample_actions`](vendor/magiclab-inference/server/openpi/models/pi0.py) 接入首段蒸馏与第二步草稿校正，复用现有 Action Expert 和观测编码。
- **配置和服务。** 从 [训练配置](vendor/magiclab-inference/server/openpi/training/config.py) 注册研究配置，经 [Policy 封装](vendor/magiclab-inference/server/openpi/policies/policy.py) 接到现有推理服务。环境配置和启动说明见 [上游中文 README](vendor/magiclab-inference/README_zh-CN.md)。
- **基线与评测。** 保留 LIBERO 的任务判定和动作处理。论文的非均匀两步采样和联合训练仍需按 Algorithm 1 实现，作为独立基线。[论文 §3.4](https://arxiv.org/html/2609.39822v2#S3.SS4)

## 1. 问题与设定

两步生成只剩一次机会修正第一步。把中间态交给第二步后，常规更新会从这个仍带噪声的状态重新求剩余位移。我们把第一步已走出的方向利用起来，先用张量算术得到一个线性外推草稿，再让第二步学习草稿离多步教师终点还差多少。研究问题是在相同两次调用下，这个草稿能否帮助第二步提高闭环动作质量？ [Stage-Aware Two-Step §3.3](https://arxiv.org/html/2609.39822v2#S3.SS3)

首轮使用 OpenPI π₀.₅-LIBERO。策略从相机图像、机器人状态和指令生成 10 拍动作，客户端默认执行前 5 拍后重新观测。比较沿用原生动作变换、控制器、重规划频率和任务成功判定。 [OpenPI LIBERO 配置](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py) · [LIBERO 评测入口](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py)

## 2. 第一步学习有限区间更新

对每组观测条件 $c$ 和初始噪声 $z$，用冻结的 10 步教师完整生成一次，缓存中间状态 $x_\tau^T$ 和终点动作块 $a^T$。首版固定去噪时刻 $\tau=0.5$。训练第一步用一次 Action Expert 调用从 $z$ 到达教师中间态。沿用速度输出接口时，整段位移的目标除以带符号的区间步长 $\tau-1$。

预热完成后，固定第一步，用它生成并缓存学生实际中间态 $\hat x_\tau$。第二步的训练和推理都从这份预测构造草稿。

## 3. 第二步校正外推的完整动作草稿

把第一步的平均位移沿同一方向延伸到去噪终点，得到整块动作草稿 $b$。

$$
b=\hat x_\tau+\frac{\tau}{1-\tau}(\hat x_\tau-z).
$$

$\tau=0.5$ 时，$b=2\hat x_\tau-z$。对连接噪声与相应终点的直线轨迹，这个外推恰好到达终点。真实预测会受轨迹弯曲和第一步误差影响，第二步学习联合修正这些偏差。它读取同一观测、$\hat x_\tau$ 和 $b$，预测整块残差 $r$，输出 $\hat a=b+r$。

**监督用同噪声的原始教师终点。** 残差标签是 $a^T-b$。归一化动作空间只对有效控制维度计算平方误差，各维等权，执行前缀的时间权重在各方案间固定，剩余拍保留较低权重。所有动作维度依旧作为一个动作块联合生成。

**实现改动集中在第二步。** 在第二次 Action Expert 调用中，把每拍草稿通过一个零初始化线性投影加到现有动作 token 上。输出继续使用动作头，可将速度输出乘以 $-\tau$ 转成残差。部署顺序是第一步得到中间态，张量算术生成草稿，第二步输出并加上校正量。复用同一观测编码，整个动作块仍为两次 Action Expert 前向。

**主要风险是第一步误差被外推放大。** 相对教师中间态外推出的草稿，学生中间态的误差被乘上 $1/(1-\tau)$，首版为 2 倍。训练使用实际学生草稿，第二步有机会看到并修正这种误差。草稿到教师终点的距离和残差幅度可用缓存离线检查，最终用独立任务回合验收。

## 4. 首轮比较与成本

| 比较 | 在线 Action Expert 调用 | 用途 |
| --- | ---: | --- |
| 原生 π₀.₅，10 步及直接 2 步 Euler | 10、2 | 建立多步参考和直接缩步基线 |
| 两步蒸馏，从中间态预测终点 | 2 | 作为同预算的标准第二步 |
| 两步蒸馏，条件中加入草稿，从中间态更新 | 2 | 测量加入草稿信号的收益 |
| 两步蒸馏，条件中加入草稿，校正草稿残差 | 2 | 检验以草稿为校正基点的增量 |

三种蒸馏学生共享冻结的第一步、第二步专家初始化、去噪时刻、标签、损失和训练步数。两种输入草稿的方案使用相同的投影和参数量，区别在于残差加到中间态还是草稿上。首轮先做一个已接通的 LIBERO 任务，用同一批独立初始场景和配对随机种子评估闭环成功率，并记录实际调用次数和端到端时延。只有输入草稿有收益时，优先采用较简单的条件方案。两种草稿方案都没有稳定的闭环收益时，回到标准两步蒸馏。

每组观测和噪声约需 10 次冻结教师前向和 1 次固定后第一步前向。训练从缓存读取 $z$、$\hat x_\tau$ 和 $a^T$，每批只训练第二步。首轮更新第二步适配器及草稿投影，冻结视觉语言骨干和预训练底座。显存、吞吐和成功率均待实测。

## 5. 与相关方法的关系

- Stage-Aware 的第二步从中间态学习终段平均速度。APM 从学生访问态续跑教师。本方案用同一次采样的首段位移明确构造动作终点草稿，并用原始教师终点监督草稿残差。 [Stage-Aware §3.3–3.4](https://arxiv.org/html/2609.39822v2#S3.SS4) · [APM §3.2](https://arxiv.org/html/2611.22592v1#S3.SS2)
- FiST 可传递前一阶段的隐藏特征，Data-Space Iteration 反复使用初始噪声和自己的干净预测。利用前一步已有信息有明确先例。本方案具体检验的是，把既有的 Flow 区间位移线性外推，用它定义 VLA 第二步的输入及完整动作块残差，能否在两次调用下改善闭环表现。 [FiST §3.1](https://arxiv.org/html/2609.32376#S3.SS1) · [Data-Space Iteration §2.3–2.4](https://arxiv.org/html/2610.12102#S2.SS3)
