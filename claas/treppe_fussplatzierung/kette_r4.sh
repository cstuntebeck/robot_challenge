#!/bin/bash
# R4 Strafe fuer Anstossen (Claas, 03.12.2026), Start R1:
#   Smoke-Test -> 4000 It. ab R1 -> Videos (L3-Play-Tasks) -> M0-Messung auf dem R4-Checkpoint.
# Eine Variable gegenueber R1: Reward-Term fuss_anstossen (Gewicht -1,0), siehe r4_cfg.py.
#   bash /bigwork/nhkbrc2a/isaac/claas/treppe_fussplatzierung/kette_r4.sh
set -eu
BASE=/bigwork/nhkbrc2a/isaac
cd $BASE
G="-p gpu,tnt,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
GT="-p gpu,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
R="--reservation=imes.gpu"   # Videos brauchen RT-Kerne (wie P1)
# Start = letzter Checkpoint des R1-Trainings (Job 9609395)
source "$BASE/scripts/job_result.sh"
R1_JOB=${R1_JOB:-9609395}
STARTCK=${STARTCK:-$(job_last_checkpoint "$(job_run_dir "$BASE/logs/slurm_claas_ms_${R1_JOB}.out")")}
ITER=${ITER:-4000}
[ -f "$STARTCK" ] || { echo "FEHLER: R1-Checkpoint fehlt: $STARTCK"; exit 2; }
D=claas/treppe_fussplatzierung
mkdir -p $D/ergebnisse
J=$D/ergebnisse/r4_jobs.env
echo "# --- R4 Anstossen $(date -Iseconds), Start R1 = $STARTCK ---" >> $J
T=Unitree-G1-Claas-23-R4-Anstossen
P=Unitree-G1-Claas-23-TeacherEds-Play

S=$(sbatch --parsable $G -J r4_smoke_claas --time=00:30:00 \
    --export=ALL,TASK=$T,INIT_CKPT=$STARTCK,NUM_ENVS=64,MAX_ITER=5,VIDEO=0 claas/ms_train.sh)
echo "R4_SMOKE=$S" | tee -a $J
X=$(sbatch --parsable $GT --dependency=afterok:$S -J r4_train_claas --time=08:00:00 \
    --export="ALL,TASK=$T,INIT_CKPT=$STARTCK,MAX_ITER=$ITER,VIDEO=0" claas/ms_train.sh)
echo "R4=$X" | tee -a $J
V=$(sbatch --parsable $R --dependency=afterok:$X -J r4_video_claas \
    --export="ALL,TRAIN_JOB=$X,TAG=r4_$X,SCENARIOS=$P-StairsEasy $P-StairsMid $P-FlatPush" claas/ms_play.sh)
echo "VR4=$V" | tee -a $J
M=$(sbatch --parsable --dependency=afterok:$X -J r4_m0_claas \
    --export="ALL,TRAIN_JOB=$X,POLICIES=L3" $D/submit_m0_fussplatzierung_messen.sh)
echo "M0R4=$M" | tee -a $J
echo KETTE_R4 OK
