#!/bin/bash
# Kette 2 Kamera-Hoehenkarte (Claas, 01.12.2026 abends): wiederholt die Kamera-Laeufe von kette_hm.sh
# mit (1) Kamera-Lage aus der STL der Halterung und (2) Luecken = Boden unter den Fuessen statt -1.
# Grund: In H1 stuerzte L3 mit Kamera-Karte nach 0,3 s (Luecke -1 = "Wand ueber der Brust"),
# H3 ist daran kollabiert. Exakt/Eds aus H1 bleiben gueltig und werden nicht wiederholt.
#   bash /bigwork/nhkbrc2a/isaac/claas/heightmap/kette_hm2.sh
set -eu
BASE=/bigwork/nhkbrc2a/isaac
cd $BASE
G="-p gpu,tnt,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
GT="-p gpu,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"
R="--reservation=imes.gpu"
L3CK=${L3CK:-$BASE/runs/logs/rsl_rl/unitree_g1_claas_23_teachereds/2026-11-23_18-39-15/model_19995.pt}
ITER=${ITER:-4000}
[ -f "$L3CK" ] || { echo "FEHLER: L3-Checkpoint fehlt: $L3CK"; exit 2; }
J=claas/heightmap/ergebnisse/hm_jobs.env
echo "# --- Kette 2 (STL-Lage, Luecken = Fussboden) $(date -Iseconds), Start L3 = $L3CK ---" >> $J
T=Unitree-G1-Claas-23

H0=$(sbatch --parsable $G -J hm_H0b_test claas/heightmap/submit_camera_heightmap.sh)
echo "H0b_TEST=$H0" | tee -a $J

for V in CamIdeal CamReal; do
  X=$(sbatch --parsable $G --dependency=afterok:$H0 -J hm_H1b_$V --time=01:00:00 \
      --export=ALL,TASK=$T-HmEval-$V,INIT_CKPT=$L3CK,MAX_ITER=150,VIDEO=0 claas/ms_train.sh)
  echo "H1b_$V=$X" | tee -a $J
done

# H6 = H2 neu (Kamera realistisch), H7 = H3 neu (Kamera ideal)
for P in H6:HmCamReal H7:HmCamIdeal; do
  N=${P%%:*}; TK=${P#*:}
  X=$(sbatch --parsable $GT --dependency=afterok:$H0 -J hm_${N} --time=08:00:00 \
      --export="ALL,TASK=$T-$TK,INIT_CKPT=$L3CK,MAX_ITER=$ITER,VIDEO=0" claas/ms_train.sh)
  echo "${N}=$X" | tee -a $J
  [ "$N" = "H6" ] && H6=$X
done

V=$(sbatch --parsable $R --dependency=afterany:$H6 -J hm_VH6 \
    --export="ALL,TRAIN_JOB=$H6,TAG=hm_H6_$H6,SCENARIOS=$T-HmCamReal-Play-StairsMid" claas/ms_play.sh)
echo "VH6=$V" | tee -a $J
echo KETTE_HM2 OK
