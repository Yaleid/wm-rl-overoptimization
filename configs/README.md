# 配置说明

这些都是在 RLinf（commit `837bbd13`）官方配置上复制出来的副本。

| 文件 | 来源 | 改了什么 |
|---|---|---|
| `wan_object_rl*.yaml`、`wan_object_job*.yaml`、`wan_object_pilot4.yaml` | `examples/embodiment/config/wan_libero_object_grpo_openvlaoft.yaml` | 几个文件之间只差设备编号那一行（`actor,env,rollout`），方便同时排多个任务。真正的实验设置——单任务起始帧、LoRA r32、学习率（3e-4 / 1e-4）、关闭 KIR、并行环境数、最大步数、保存间隔——都由 `scripts/jobs/job_rl1*.sh`、`q_rl*.sh` 在命令行上覆盖 |
| `libero_object_openvlaoft_eval_g*.yaml`、`_job.yaml` | `evaluations/libero/libero_object_openvlaoft_eval.yaml` | 闭环评测：256 步、夹爪张开、温度 1.6 采样（RLinf 默认），只差设备编号 |
| `libero_object_openvlaoft_eval_greedy*.yaml` | 同上 | `do_sample: False`，用于不采样（greedy）闭环 |

注意：配置里的 `temperature_eval: 1.6`、`do_sample: True` 是 RLinf 的默认值，项目里所有"真实闭环成功率"都是在这个设置下测的（见 `docs/04_detours.md` 第 4 条）。
