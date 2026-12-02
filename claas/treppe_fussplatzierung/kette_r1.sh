#!/bin/bash
# R1 Strafe fuer Sohlenpunkte ohne Stuetze (Claas, 02.12.2026):
#   Smoke-Test -> 4000 It. ab L3 -> Videos (L3-Play-Tasks) -> M0-Messung auf dem R1-Checkpoint.
# Eine Variable gegenueber L3: Reward-Term sohle_ohne_stuetze (Gewicht -1,0), siehe r1_cfg.py.
#   bash /bigwork/nhkbrc2a/isaac/claas/treppe_fussplatzierung/kette_r1.sh
set -eu
BASE=/bigwork/nhkbrc2a/isaac
cd $BASE
G="-p gpu,tnt,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
GT="-p gpu,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
R="--reservation=imes.gpu"   # Videos brauchen RT-Kerne (wie P1)
L3CK=${L3CK:-$BASE/runs/logs/rsl_rl/unitree_g1_claas_23_teachereds/2026-11-23_18-39-15/model_19995.pt}
ITER=${ITER:-4000}
[ -f "$L3CK" ] || { echo "FEHLER: L3-Checkpoint fehlt: $L3CK"; exit 2; }
D=claas/treppe_fussplatzierung
mkdir -p $D/ergebnisse
J=$D/ergebnisse/r1_jobs.env
echo "# --- R1 Sohle ohne Stuetze $(date -Iseconds), Start L3 = $L3CK ---" >> $J
T=Unitree-G1-Claas-23-R1-Stuetze
P=Unitree-G1-Claas-23-TeacherEds-Play

S=$(sbatch --parsable $G -J r1_smoke_claas --time=00:30:00 \
    --export=ALL,TASK=$T,INIT_CKPT=$L3CK,NUM_ENVS=64,MAX_ITER=5,VIDEO=0 claas/ms_train.sh)
echo "R1_SMOKE=$S" | tee -a $J
X=$(sbatch --parsable $GT --dependency=afterok:$S -J r1_train_claas --time=08:00:00 \
    --export="ALL,TASK=$T,INIT_CKPT=$L3CK,MAX_ITER=$ITER,VIDEO=0" claas/ms_train.sh)
echo "R1=$X" | tee -a $J
V=$(sbatch --parsable $R --dependency=afterok:$X -J r1_video_claas \
    --export="ALL,TRAIN_JOB=$X,TAG=r1_$X,SCENARIOS=$P-StairsEasy $P-StairsMid $P-FlatPush" claas/ms_play.sh)
echo "VR1=$V" | tee -a $J
M=$(sbatch --parsable --dependency=afterok:$X -J r1_m0_claas \
    --export="ALL,TRAIN_JOB=$X,POLICIES=L3" $D/submit_m0_fussplatzierung_messen.sh)
echo "M0R1=$M" | tee -a $J
echo KETTE_R1 OK
