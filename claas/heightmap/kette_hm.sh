#!/bin/bash
# Kette Kamera-Hoehenkarte (Claas, 01.12.2026): Test H0 -> Eval H1 -> Smoke -> Training H2-H5 -> Video.
# Aufruf auf dem Login-Knoten (schickt nur Jobs ab):
#   bash /bigwork/nhkbrc2a/isaac/claas/heightmap/kette_hm.sh
# Alle Laeufe starten ab L3 (EDS-Lehrer, model_19995.pt vom 23.11.) und aendern nur die
# Hoehenkarte der Policy, siehe hm_policy_cfg.py. Job-IDs: claas/heightmap/ergebnisse/hm_jobs.env
set -eu
BASE=/bigwork/nhkbrc2a/isaac
cd $BASE
# Mehrere Partitionen: Slurm nimmt die, die zuerst frei ist (Hinweis Claas 01.12.: imes, tnt und
# weitere GPUs duerfen genutzt werden; tagsueber teils gesperrt, dann wartet der Job dort).
G="-p gpu,tnt,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"   # kleine Jobs (Test, Eval, Smoke)
GT="-p gpu,phdgpu,imes.gpu --exclude=gpu-20-n[005-008]"      # Training 4096 Roboter: ohne tnt (RTX 3090, 24 GB knapp)
R="--reservation=imes.gpu"                      # Videos brauchen RT-Kerne (L40S)
L3CK=${L3CK:-$BASE/runs/logs/rsl_rl/unitree_g1_claas_23_teachereds/2026-11-23_18-39-15/model_19995.pt}
ITER=${ITER:-4000}
[ -f "$L3CK" ] || { echo "FEHLER: L3-Checkpoint fehlt: $L3CK"; exit 2; }
mkdir -p claas/heightmap/ergebnisse
J=claas/heightmap/ergebnisse/hm_jobs.env
echo "# --- Kette Kamera-Hoehenkarte $(date -Iseconds), Start L3 = $L3CK ---" >> $J
T=Unitree-G1-Claas-23

# H0: Modul in Isaac pruefen (16 Roboter, Lehrer L1 auf Treppen)
H0=$(sbatch --parsable $G -J hm_H0_test claas/heightmap/submit_camera_heightmap.sh)
echo "H0_TEST=$H0" | tee -a $J

# H1: Eval ohne Policy-Update, Treppen auf allen Stufen, 150 Iterationen x 4096 Roboter
for V in Exakt Eds CamIdeal CamReal; do
  DEP=""; case $V in Cam*) DEP="--dependency=afterok:$H0";; esac
  X=$(sbatch --parsable $G $DEP -J hm_H1_$V --time=01:00:00 \
      --export=ALL,TASK=$T-HmEval-$V,INIT_CKPT=$L3CK,MAX_ITER=150,VIDEO=0 claas/ms_train.sh)
  echo "H1_$V=$X" | tee -a $J
done

# Smoke: 64 Roboter, 5 Iterationen
S=$(sbatch --parsable $G --dependency=afterok:$H0 -J hm_smoke --time=00:30:00 \
    --export=ALL,TASK=$T-HmCamReal,INIT_CKPT=$L3CK,NUM_ENVS=64,MAX_ITER=5,VIDEO=0 claas/ms_train.sh)
echo "HM_SMOKE=$S" | tee -a $J

# H2-H5: Training ab L3
for P in H2:HmCamReal: H3:HmCamIdeal: H4:HmCamDoppelt: H5:HmCamReal:--seed=2; do
  N=${P%%:*}; REST=${P#*:}; TK=${REST%%:*}; EX=${REST#*:}
  X=$(sbatch --parsable $GT --dependency=afterok:$S -J hm_${N} --time=08:00:00 \
      --export="ALL,TASK=$T-$TK,INIT_CKPT=$L3CK,MAX_ITER=$ITER,VIDEO=0,EXTRA_ARGS=${EX/=/ }" claas/ms_train.sh)
  echo "${N}=$X" | tee -a $J
  [ "$N" = "H2" ] && H2=$X
done

# Video von H2 auf mittleren Treppen (RT-Kerne)
V=$(sbatch --parsable $R --dependency=afterany:$H2 -J hm_VH2 \
    --export="ALL,TRAIN_JOB=$H2,TAG=hm_H2_$H2,SCENARIOS=$T-HmCamReal-Play-StairsMid" claas/ms_play.sh)
echo "VH2=$V" | tee -a $J
echo KETTE_HM OK
