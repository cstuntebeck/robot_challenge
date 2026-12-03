#!/bin/bash
# Kette 3 (Claas, 03.12.2026): H8 = H6 weitertrainiert mit staerkerem Kamera-Fehlermodell
# (HM_ERR_PROFIL=robust: Montagefehler 2 cm / 3 Grad statt 1 cm / 1 Grad, IMU-Lage 0,6 Grad,
# 2 Bilder Latenz). Grund: Sim2Sim v3 - der Montagefehler laesst H6 auf Treppen wegdrehen.
# Danach Video/Export (Play) fuer das Sim2Sim (s2s_hm_v5.sh).
#   bash /bigwork/nhkbrc2a/isaac/claas/heightmap/kette_hm3.sh
set -eu
BASE=/bigwork/nhkbrc2a/isaac
cd $BASE
source scripts/job_result.sh
GT="-p gpu,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
R="--reservation=imes.gpu"
H6=${H6:-9595958}
RD=$(job_run_dir logs/slurm_claas_ms_$H6.out)
CK=${CK:-$(ls -v $RD/model_*.pt | tail -1)}
ITER=${ITER:-3000}
[ -f "$CK" ] || { echo "FEHLER: H6-Checkpoint fehlt: $CK"; exit 2; }
J=claas/heightmap/ergebnisse/hm_jobs.env
echo "# --- Kette 3 (H8 robust ab H6) $(date -Iseconds), Start $CK ---" >> $J
T=Unitree-G1-Claas-23
H8=$(sbatch --parsable $GT -J hm_H8 --time=08:00:00 \
     --export="ALL,TASK=$T-HmCamReal,INIT_CKPT=$CK,MAX_ITER=$ITER,VIDEO=0,HM_ERR_PROFIL=robust" claas/ms_train.sh)
echo "H8=$H8" | tee -a $J
V=$(sbatch --parsable $R --dependency=afterany:$H8 -J hm_VH8 \
    --export="ALL,TRAIN_JOB=$H8,TAG=hm_H8_$H8,SCENARIOS=$T-HmCamReal-Play-StairsMid,HM_ERR_PROFIL=robust" claas/ms_play.sh)
echo "VH8=$V" | tee -a $J
echo KETTE_HM3 OK
