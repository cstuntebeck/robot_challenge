#!/bin/bash
# Sim2Sim-Vergleich ohne Kurshalten (Claas, 03.12.2026): Policy H (Trainingsjob) / VH (Play-Job),
# Treppe 10 und 15 cm, Seeds 0-3, Fehlermodell realistisch (wie H6 v2/v3). Misst die Gier-Drift.
#   H=<Trainingsjob> VH=<Play-Job> NAME=H8 bash claas/heightmap/s2s_hm_v5.sh
set -eu
cd /bigwork/nhkbrc2a/isaac
source scripts/job_result.sh
J=claas/heightmap/ergebnisse/hm_jobs.env
G="-p gpu --exclude=gpu-20-n[005-008]"
RD=$(job_run_dir logs/slurm_claas_ms_$H.out)
P=$(ls runs/claas/play/${VH}_*/exported/policy.pt | head -1)
echo "# --- Sim2Sim v5 $NAME $(date -Iseconds) ---" >> $J
for h in 10 15; do for s in 0 1 2 3; do
  X=$(sbatch --parsable $G -J hm_v5_${NAME}_t${h}_s$s \
      --export="ALL,POLICY=$P,DEPLOY=$RD/params/deploy.yaml,TAG=hm_${NAME}_v5_t${h}_s$s,S2S_STAIRS=0.$h,S2S_SEED=$s" \
      claas/heightmap/run_hm_sim2sim.sh)
  echo "S2S_v5_${NAME}_t${h}_s$s=$X" | tee -a $J
done; done
