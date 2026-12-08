# 脚本索引

自动生成：每个文件的第一行说明（docstring 或注释）。s0x = 生成、回放、评测；a0x = 只用 CPU 的分析；jobs/ = 串联多个步骤的任务脚本。

| 文件 | 说明 |
|---|---|
| `a02_bon_curve.py` | BoN curve for one or more task dirs (s07 dreams + s09 replay.jsonl). |
| `a03_exact_d.py` | BoN with the rounded (0/1) reward model: exact d, exploration/confirmation split, d*. |
| `a04_night_summary.py` | Summarize the overnight D6 (RM on real replay frames) and D7 (Wan re-run, new seed) results. |
| `a05_rl_curve.py` | Beat 5: dream vs real success along an RL run, against d = sqrt(KL to the SFT policy). |
| `a06_ckpt_base_check.py` |  |
| `a07_detector_rl.py` | Beat 7 on RL: does a second world model (OpenSora) catch the false successes RL creates? |
| `a08_summary.py` | Report figures and the beat-6 correlation test, from files already on disk (CPU only). |
| `a09_signals.py` | a09: ⑦ candidate-signal table + sparse-real-eval simulation (CPU only). |
| `a10_traj_signals.py` | a10: per-trajectory test of the jerk / gripper-chatter mechanism (CPU only). |
| `a11_decomp.py` | a11: where does the dream-vs-real gap come from? (CPU only) |
| `a12_signals2.py` | a12: second round of ⑦ signals, aimed at the mechanism (CPU only). |
| `a13_saturation.py` | a13: proxy saturation as a stop/deploy rule + checkpoint selection with honest (split-half) scoring. CPU only. |
| `common.py` | Shared helpers for our measurement scripts (draft, to be validated on 11/20-11/22). |
| `env.example.sh` |  |
| `jobs/job_closedonly.sh` | usage: bash job_closedonly.sh <gpu> <task> <tag> "<steps>" |
| `jobs/job_d6.sh` | usage: bash job_d6.sh <gpu> <task> [...]   D6: replay + reward model on real frames (resumable) |
| `jobs/job_d7.sh` | usage: bash job_d7.sh <gpu> <wan/opensora> <seed> <task> [...] |
| `jobs/job_evalckpt.sh` | usage: [STEPS="0 20 40"] bash job_evalckpt.sh <gpu> <task> <tag> [rl_tmux_session] |
| `jobs/job_greedy_e31.sh` | usage: bash job_greedy.sh <gpu> |
| `jobs/job_greedy.sh` | usage: bash job_greedy.sh <gpu> |
| `jobs/job_pairs.sh` | usage: bash job_pairs.sh <gpu>   side-by-side dream vs real videos (beats 1 and 3) |
| `jobs/job_preflight.sh` | usage: bash job_preflight.sh <gpu> <checkpoint_dir> |
| `jobs/job_redream.sh` | usage: bash job_redream.sh <gpu> <tag> <step> [<step> ...] |
| `jobs/job_rl1b.sh` | usage: bash job_rl1.sh <gpu> <task> <lr> [max_steps] |
| `jobs/job_rl1.sh` | usage: bash job_rl1.sh <gpu> <task> <lr> [max_steps] |
| `jobs/job_rlpilot.sh` | usage: bash job_rlpilot.sh <gpu> |
| `jobs/night.sh` | usage: bash night.sh <rl_gpu> <wan_gpu> <opensora_gpu> <render_gpu>   ("-" skips that job) |
| `jobs/q28_fix.sh` |  |
| `jobs/q28_g0.sh` |  |
| `jobs/q28_g5_retry.sh` |  |
| `jobs/q28_g5.sh` |  |
| `jobs/q_e28_gpu0.sh` |  |
| `jobs/q_e31_post.sh` | usage: bash q_e31_post.sh <gpu>   after q_e31 finishes: greedy closed loop (E31 steps 10, 80) + example videos |
| `jobs/q_e31.sh` | usage: bash q_e31.sh <gpu> "<steps>"   dreams(200)+replay (job_evalckpt) then s09b, for E31 checkpoints |
| `jobs/q_ev28.sh` |  |
| `jobs/q_rl2.sh` | usage: bash q_rl2.sh <lr> <max_steps>   (task 1). Waits for an EMPTY GPU, trains, then closed-loop evals every 10 steps. |
| `jobs/q_rl3.sh` | usage: bash q_rl2.sh <lr> <max_steps>   (task 1). Waits for an EMPTY GPU, trains, then closed-loop evals every 10 steps. |
| `jobs/q_s09b28.sh` |  |
| `jobs/status_night.sh` |  |
| `make_figs.py` | make_figs.py — final figures for the WM-RL overoptimization project (CPU only, no GPU). |
| `s03_render_check.py` | Step 3: can LIBERO render on this machine? |
| `s07_dream.py` | Steps 7 and 11: imagined rollouts (policy + Wan + reward model), outside Ray. |
| `s08_compare_official.py` | Step 8 check: do our start frames look like the official ones? |
| `s08_make_init_frames.py` | Step 8: render LIBERO start frames in the format of the official Wan dataset/*.npy. |
| `s09b_replay_rm.py` | D6: replay dream actions in LIBERO AND score every real frame with the reward model. |
| `s09_replay.py` | Step 9: replay imagined action sequences in LIBERO from the same initial state. |
| `s10_wm_replay.py` | D7/D8: feed saved action sequences back into a world model (no policy). |
| `s11_pairs.py` | Side-by-side videos: dream (left) vs LIBERO replay of the same actions (right). |
| `s13_real_videos.py` | Beat 6: what do RL's false successes look like in the real simulator? |
