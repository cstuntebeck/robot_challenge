#!/bin/bash
# P1 Critic mit privilegierten Infos (Claas, 01.12.2026): Smoke-Test -> 4000 It. ab L3 -> Videos.
# Eine Variable gegenueber L3: Critic sieht zusaetzlich Reibung je Fuss, Zusatzmasse, Fuss-Kontaktkraefte.
#   bash /bigwork/nhkbrc2a/isaac/claas/critic_privilegiert/kette_critic_priv.sh
set -eu
BASE=/bigwork/nhkbrc2a/isaac
cd $BASE
G="-p gpu,tnt,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
GT="-p gpu,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
R="--reservation=imes.gpu"   # Videos brauchen RT-Kerne (wie VH6 in kette_hm2.sh)
L3CK=${L3CK:-$BASE/runs/logs/rsl_rl/unitree_g1_claas_23_teachereds/2026-11-23_18-39-15/model_19995.pt}
ITER=${ITER:-4000}
[ -f "$L3CK" ] || { echo "FEHLER: L3-Checkpoint fehlt: $L3CK"; exit 2; }
mkdir -p claas/critic_privilegiert/ergebnisse
J=claas/critic_privilegiert/ergebnisse/p1_jobs.env
echo "# --- P1 Critic privilegiert $(date -Iseconds), Start L3 = $L3CK ---" >> $J
T=Unitree-G1-Claas-23-CriticPriv

S=$(sbatch --parsable $G -J p1_smoke_claas --time=00:30:00 \
    --export=ALL,TASK=$T,INIT_CKPT=$L3CK,NUM_ENVS=64,MAX_ITER=5,VIDEO=0 claas/ms_train.sh)
echo "P1_SMOKE=$S" | tee -a $J
X=$(sbatch --parsable $GT --dependency=afterok:$S -J p1_train_claas --time=08:00:00 \
    --export="ALL,TASK=$T,INIT_CKPT=$L3CK,MAX_ITER=$ITER,VIDEO=0" claas/ms_train.sh)
echo "P1=$X" | tee -a $J
V=$(sbatch --parsable $R --dependency=afterany:$X -J p1_video_claas \
    --export="ALL,TRAIN_JOB=$X,TAG=p1_$X,SCENARIOS=$T-Play-StairsEasy $T-Play-StairsMid $T-Play-FlatPush" claas/ms_play.sh)
echo "VP1=$V" | tee -a $J
echo KETTE_P1 OK
