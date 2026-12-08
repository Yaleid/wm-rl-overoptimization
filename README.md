# 梦里的进步什么时候不再是真的？——VLA 在世界模型里做强化学习的过度优化测量

> When Does Imagined Progress Stop Being Real? Measuring Overoptimization in World-Model-Based RL for VLA Policies
>
> NYU CSCI-GA 3033-125《RL with Foundation Models》（Sherry Yang，2026 秋）期末项目。

用世界模型（world model，下文称"梦"）代替仿真器来训练机器人策略，越来越常见。但策略是在对着梦和梦里的判分器优化，梦里分数涨了，真实能力未必跟着涨。这个项目测量的是：

1. **梦与现实的差距怎么随优化变化**：在梦里优化得越狠，梦里的进步有多少是假的？
2. **假进步从哪里来**：是世界模型把失败画成了成功，还是判断成功的奖励模型（RM）被骗了？
3. **能不能不看真实结果就知道该停**：哪些信号能提前预警？什么时候该停、该部署哪个 checkpoint？

![E31：梦里成功率饱和，真实成功率崩溃](figures/fig1_hero_e31.png)

*E31（激进学习率）：训练中的梦里成功率很快到 0.95 左右（黄线），而真实闭环成功率（蓝线）从 0.745 一路掉到 0.17，远低于 SFT 起点（灰色虚线 0.51）。竖虚线是"梦里成功率饱和"的触发点。*

---

## 一句话结论

在世界模型里对 VLA 做 GRPO，梦里成功率很快被推到 0.9–1.0，真实成功率却不跟着涨；激进设置（lr 3e-4）下 5 个种子有 4 个明显退化。退化走两条路：**世界模型把失败想象成成功**的情况变多，或者**策略学会骗过奖励模型**。监测"变化"的预警信号都没有通过检验；监测"代理是否还有信息量"的规则——**梦里成功率饱和就停**——在 7 个 run 上没有一次造成损失，并通过了预注册的留出检验。

## 设置

| 部分 | 选择 |
|---|---|
| 策略 | OpenVLA-OFT，1 条演示 SFT 版本（`Openvla-oft-SFT-libero-object-traj1`），LoRA rank 32 |
| 任务 | LIBERO-Object；BoN 用 7 个任务，RL 主要是 task 1（另有 task 7）；每个任务 50 个固定初始状态 |
| 世界模型 | RLinf 公开的 Wan2.2 LIBERO-Object 模型（训练用）；OpenSora LIBERO-Object 模型（只做"第二考官"） |
| 奖励模型 | RLinf 的 ResNet RM；后来发现 Wan 和 OpenSora 两个仓库里是**同一个权重** |
| 优化方式 | Best-of-N（只做推理，N 最大 32）；GRPO（RLinf，0/1 奖励，每步 4 组 × 8 条梦） |
| 真实评测 | LIBERO 仿真器：闭环（每个 checkpoint 200 回合，采样温度 1.6）；把梦里的动作原样开环回放（200 条） |
| 框架 | [RLinf](https://github.com/RLinf/RLinf)（commit `837bbd13`） |

三种成功率贯穿全项目：

| 名称 | 怎么测 | 含义 |
|---|---|---|
| 梦里成功率 | 策略在 Wan 里行动，RM 判断梦里的画面 | 代理指标，RL 优化的就是它 |
| 回放成功率 | 梦里的动作序列原样在 LIBERO 开环执行 | 同样的动作在现实里成不成 |
| 闭环成功率 | 策略看 LIBERO 的真实画面行动 | 真正关心的指标 |

差距拆成两段：**梦里 − 闭环 = (梦里 − 回放) + (回放 − 闭环)**。前一段里的假成功，再用 RM 对**真实回放画面**的判断分成两类：RM 看真实画面判失败 → **WM 想象错**；RM 看真实画面也判成功 → **RM 判错**。

## 主要结果

| 环节 | 结论 | 证据强度 |
|---|---|---|
| 梦有用 | BoN 在梦里挑选，真实成功率从 0.399 升到 0.569（N=1→16，4 个主任务合计） | 强 |
| 梦不完美 | 没有优化压力时梦已偏乐观（task 1：梦里 0.62、回放 0.35）；假成功 90% 以上是梦里画面出错，RM 在真实画面上基本判得对 | 强 |
| 压力放大误差 | BoN 差距增量 +0.169 [0.139, 0.200]；所有 RL run 的梦里成功率都到 0.9–1.0 | 强 |
| 拐点 | lr 3e-4 下 5 个种子中 4 个明显退化；lr 1e-4 的 2 个 run 先升后小幅下降，最终不低于 SFT | 中偏强 |
| 误差来源 | 起点：几乎全是 WM 想象错。持续优化后两条退化路径：WM 想象错增长（E22、E28）或 RM 被钻空子（E31：第 80 步 61% 的梦属于此类） | 起点强；两条路径中 |
| 崩溃在策略本身 | 不采样（greedy）闭环同样崩溃：E22 0.76→0.28，E31 0.76→0.20 | 中偏强 |
| 预警信号 | 两轮预注册、6 类信号，没有一个通过留出检验 | 负面（事件太少，不足以说"做不到"） |
| 饱和就停 | 训练日志里梦里成功率近 10 步均值 ≥ 0.96 就部署之前的 checkpoint：7 个 run 收益全部 ≥ 0，留出 run 为 +0.545、+0.085；但和事后选出的"固定第 40 步"效果相当 | 中偏强 |

![误差拆分](figures/fig3_decomposition.png)

*每根柱的高度 = 梦里成功率，分三段：回放也成功（灰）、WM 想象错（黄）、RM 判错（紫）；蓝线是真实闭环。E22、E28 晚期黄色变厚，E31 晚期紫色占大头。*

更多图在 [`figures/`](figures/)，画图代码是 [`scripts/make_figs.py`](scripts/make_figs.py)。

## 这个仓库最想展示的：研究是怎么一步步走过来的

结论只是最后一页。这个项目的大部分时间花在想法的修正上：最初的问题被换掉了，主力实验从 BoN 换成了 RL，预注册的预测有通过也有失败，有一条结论在最后一天被自己的预注册实验推翻。这些都完整记录在 `docs/` 里：

| 文档 | 内容 |
|---|---|
| [docs/01_journey.md](docs/01_journey.md) | **思考过程时间线**（从这里读起）：每个阶段当时怎么想、做了什么、拿到什么、想法怎么变 |
| [docs/02_experiments.md](docs/02_experiments.md) | E01–E31 每个实验的目的、做法、结果、结论 |
| [docs/03_findings.md](docs/03_findings.md) | 最终结论、证据强度、撤回或修正的结论 |
| [docs/04_detours.md](docs/04_detours.md) | 遇到的问题和走过的弯路：工程上的坑、研究判断上的误判 |
| [docs/05_preregistration.md](docs/05_preregistration.md) | 四轮预注册：事先写下的预测和事后判定 |
| [docs/06_plan_vs_actual.md](docs/06_plan_vs_actual.md) | proposal 计划和实际执行的对比 |
| [docs/proposal/](docs/proposal/) | 方案的四个版本（v0 草案 → v1 → v2 → 定稿），保留原文 |

## 目录结构

```
README.md
docs/                  思考过程、实验记录、结论、弯路、预注册、计划对比、proposal 各版本
scripts/               生成梦、回放、评测、分析、画图的脚本（索引见 scripts/INDEX.md）
  jobs/                把多个步骤串起来的 shell 任务脚本
configs/               在 RLinf 官方配置上改过的 yaml
results/               小体积的结果文件（csv / txt / json），图和分析都能从这里重建
figures/               最终图
media/                 少量示例视频（RM 被骗 / 只是梦画错）
```

不在仓库里的：模型权重、RL checkpoint、梦的原始数据（npz）、绝大部分视频。权重从 Hugging Face 下载（RLinf 官方发布）：

- `RLinf/Openvla-oft-SFT-libero-object-traj1`
- `RLinf/RLinf-Wan-LIBERO-Object`
- `RLinf/RLinf-OpenSora-LIBERO-Object`

## 复现

1. 按 RLinf 文档安装（commit `837bbd13`），下载上面三个模型。
2. 参照 `scripts/env.example.sh` 设置环境变量，`$PROJ` 指到你的工作目录（脚本里的路径都写成了 `$PROJ/...`）；改过的 RLinf 配置在 `configs/`，说明见 `configs/README.md`。
3. 流程（每一步对应的脚本和输入输出见 `scripts/INDEX.md` 与 `docs/02_experiments.md`）：
   - 渲染 LIBERO 起始帧 → 在 Wan 里从这些起始帧生成梦 → 在 LIBERO 里回放梦里的动作 → 用 RM 给回放的真实画面打分（BoN 部分）；
   - 用 RLinf 的 GRPO 在 Wan 里训练（单任务、LoRA）→ 对每个 checkpoint 做梦、回放、闭环三种评测；
   - 分析脚本 `a0x` 读评测结果，`make_figs.py` 画图。
4. 只想重画图：`results/` 里的小文件已经足够，在仓库根目录运行 `python scripts/make_figs.py --videos media/e31_s080`（训练曲线读 `results/train_curves/`，图输出到 `results/figs_final/`）。

几个容易踩的坑（详见 [docs/04_detours.md](docs/04_detours.md)）：Wan-Object 仓库里的起始帧其实是 LIBERO-Spatial 的；RM 的输出在代码里被四舍五入成 0/1；评测时夹爪初始是张开还是半闭会让成功率差 0.1；闭环评测默认是 1.6 温度采样。

## 局限

基本只有 LIBERO-Object task 1、一个世界模型、一个奖励模型；8 个 RL run，激进设置只有 5 个种子；真实成功率统一在 1.6 温度采样下测量；学习率和训练步数有混杂；机制解释（GRPO 0/1 奖励的两个吸收态）只是假设。完整讨论见 [docs/03_findings.md](docs/03_findings.md)。

## 致谢

模型、配置和训练框架来自 [RLinf](https://github.com/RLinf/RLinf) 与 WoVR 的公开发布；评测环境是 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)；策略是 [OpenVLA-OFT](https://github.com/moojink/openvla-oft)。项目的问题框架受 Gao et al. 2022（奖励模型过度优化的缩放规律）启发。
