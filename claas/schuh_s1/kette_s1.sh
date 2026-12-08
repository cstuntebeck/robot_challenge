#!/bin/bash
# S1 Schuh (Claas, 08.12.2026): G1 mit Schuh-Kollisionsform + 0,22 kg je Fuss, Training ab L3.
#   Smoke-Test (64 Roboter, 5 It.) -> 4000 It. ab L3 -> Videos MIT Schuh (StairsEasy/Mid/FlatPush).
# Eine Variable gegenueber L3: der Schuh, siehe s1_schuh_cfg.py und schuh_geometrie.py.
#   bash /bigwork/nhkbrc2a/isaac/claas/schuh_s1/kette_s1.sh             # ganze Kette
#   NUR_SMOKE=1 bash /bigwork/nhkbrc2a/isaac/claas/schuh_s1/kette_s1.sh # nur der kurze Testlauf
set -eu
BASE=/bigwork/nhkbrc2a/isaac
cd $BASE
G="-p gpu,tnt,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
GT="-p gpu,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
R="--reservation=imes.gpu"   # Videos brauchen RT-Kerne (wie R1/P1)
L3CK=${L3CK:-$BASE/runs/logs/rsl_rl/unitree_g1_claas_23_teachereds/2026-11-23_18-39-15/model_19995.pt}
ITER=${ITER:-4000}
[ -f "$L3CK" ] || { echo "FEHLER: L3-Checkpoint fehlt: $L3CK"; exit 2; }
D=claas/schuh_s1
mkdir -p $D/ergebnisse
J=$D/ergebnisse/s1_jobs.env
echo "# --- S1 Schuh $(date -Iseconds), Start L3 = $L3CK ---" >> $J
T=Unitree-G1-Claas-23-S1-Schuh
P=Unitree-G1-Claas-23-S1-Schuh-Play

S=$(sbatch --parsable $G -J s1_smoke_claas --time=00:30:00 \
    --export=ALL,TASK=$T,INIT_CKPT=$L3CK,NUM_ENVS=64,MAX_ITER=5,VIDEO=0 claas/ms_train.sh)
echo "S1_SMOKE=$S" | tee -a $J
if [ "${NUR_SMOKE:-0}" = "1" ]; then echo "KETTE_S1 nur Smoke OK (Log logs/slurm_claas_ms_$S.out)"; exit 0; fi
X=$(sbatch --parsable $GT --dependency=afterok:$S -J s1_train_claas --time=08:00:00 \
    --export="ALL,TASK=$T,INIT_CKPT=$L3CK,MAX_ITER=$ITER,VIDEO=0" claas/ms_train.sh)
echo "S1=$X" | tee -a $J
V=$(sbatch --parsable $R --dependency=afterok:$X -J s1_video_claas \
    --export="ALL,TRAIN_JOB=$X,TAG=s1_$X,SCENARIOS=$P-StairsEasy $P-StairsMid $P-FlatPush" claas/ms_play.sh)
echo "VS1=$V" | tee -a $J
echo KETTE_S1 OK
