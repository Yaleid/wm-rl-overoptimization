#!/bin/bash
# usage: bash q_e31_post.sh <gpu>   after q_e31 finishes: greedy closed loop (E31 steps 10, 80) + example videos
cd $PROJ
G=$1; TAG=rl_t01_lr3.0000e-4; EV=results/rl_eval/$TAG
while pgrep -f "q_e31.sh" >/dev/null; do sleep 300; done
echo "[$(date)] greedy E31"
sed -e 's/rl_t01_lr3e-4/rl_t01_lr3.0000e-4/g' -e 's/for S in 0 20 60; do/for S in 10 80; do/' -e 's/E22 greedy/E31 greedy/' \
    scripts_v5/jobs/job_greedy.sh > scripts_v5/jobs/job_greedy_e31.sh
bash scripts_v5/jobs/job_greedy_e31.sh $G
source env.sh; cd $PROJ/RLinf && source .venv/bin/activate; cd $PROJ
for s in 080 010; do d=$EV/step$s/dream; [ -f $d/replay_rm.jsonl ] || continue
  out=results/videos_rl/e31_s$s
  echo "[$(date)] real videos $out"
  CUDA_VISIBLE_DEVICES=$G python scripts_v5/s13_real_videos.py --dream-dir $d --out $out --n-fooled 3 --n-wm 4 --n-true 2
  ls $out/*.mp4 2>/dev/null | sed -E 's#.*/(rm_fooled|wm_error|true)_##; s#\.mp4$##; s#\.npz$##; s#$#.npz#' > $out/names.txt
  echo "[$(date)] dream videos for $(wc -l < $out/names.txt) sequences"
  CUDA_VISIBLE_DEVICES=$G python scripts_v5/s10_wm_replay.py --src $d --wm wan --seed 7 --only-files $out/names.txt --video --out $out/dream
done
echo "[$(date)] q_e31_post done"
