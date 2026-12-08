# Final Project 方案草案 v0（2026-10-14）

> 原文保留。算力预算一节已略去。这一版之后被放弃，原因见 [../01_journey.md](../01_journey.md) 阶段 0。

## 核心问题
在 VLA 的 RL 后训练中，把 RL 环境从仿真器换成学出来的 world model，到底损失了什么？为什么会损失？能不能用低成本的办法补回来？

## 受控设置（全部使用 RLinf 公开的资源，以降低风险）
- 任务：LIBERO-Object（可以只取部分任务）
- 策略：OpenVLA-OFT traj1 SFT + LoRA（RLinf 官方配置）；备选：π0.5（3B）
- 三个 RL 环境，用同一套 GRPO 配方：
  1. LIBERO 仿真器（上限 / ground truth）
  2. OpenSora world model（较小，RLinf-OpenSora-LIBERO-Object；官方结果 50.2→75.5）
  3. Wan2.2-5B world model（较大，RLinf-Wan-LIBERO-Object；官方结果 36.7→77.9）
- 裁判：所有 checkpoint 都在 LIBERO 里评测

## 四个研究问题
- RQ1 差距有多大：三种环境训练后的真实 LIBERO 成功率；按真实数据量、训练成本、每提升 1 个百分点的成本来对比
- RQ2 什么时候开始出问题：过度优化曲线（WM 里的想象成功率 vs LIBERO 真实成功率随训练步数的变化）；更强的 WM 能不能推迟分叉点
- RQ3 为什么：把想象 rollout 的动作在 LIBERO 里开环回放 → 混淆矩阵；RM 在仿真帧上的判断 vs ground truth = reward 误差；逐帧偏离的起始点 = 动力学误差；失败类型分类
- RQ4 能不能补：KIR / 缩短想象长度（MBPO 的思路）；用两个 WM（OpenSora vs Wan）的分歧作为幻觉过滤器

## 训练次数（单 seed，评测时用很多 trial + bootstrap 置信区间）
1. GRPO-LIBERO　2. GRPO-OpenSora　3. GRPO-Wan　4. 缓解实验（在 OpenSora 上）

## 预算
（略）

## 分层交付（从保底到加分）
- 保底：RQ3 只用公开权重做推理诊断 + 1 次 WM 里的 RL 训练
- 标准：RQ1–RQ3
- 加分：RQ4、关键对比加第 2 个 seed、π0.5

## 风险和备选
- 7B 太慢 → 缩小任务子集，或换 π0.5
- Wan 太慢 → 去掉 Wan，只保留 OpenSora + LIBERO
- WM 里的 RL 完全跑不起来 → 退回只做推理的诊断
