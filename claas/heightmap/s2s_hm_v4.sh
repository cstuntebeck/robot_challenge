#!/bin/bash
# Sim-to-Sim-Reihe v4 (Claas, 03.12.2026): H6 auf der 10-cm-Treppe mit Kurshalten (S2S_HEADING=1),
# wie ein Bediener mit Joystick. Seeds 0-3 des Fehlermodells, dazu 15 cm.
#   bash claas/heightmap/s2s_hm_v4.sh
set -eu
cd /bigwork/nhkbrc2a/isaac
source scripts/job_result.sh
J=claas/heightmap/ergebnisse/hm_jobs.env
echo "# --- Sim2Sim v4 Kurshalten $(date -Iseconds) ---" >> $J
G="-p gpu --exclude=gpu-20-n[005-008]"
H6=${H6:-9595958}; VH6=${VH6:-9595960}
RD=$(job_run_dir logs/slurm_claas_ms_$H6.out)
P=$(ls runs/claas/play/${VH6}_*/exported/policy.pt | head -1)
run() {  # Tag Extra-Export
  local X; X=$(sbatch --parsable $G -J hm_v4_$1 \
    --export="ALL,POLICY=$P,DEPLOY=$RD/params/deploy.yaml,TAG=hm_H6_v4_$1,S2S_HEADING=1.0$2" \
    claas/heightmap/run_hm_sim2sim.sh)
  echo "S2S_v4_$1=$X" | tee -a $J
}
for s in 0 1 2 3; do run t10_seed$s ",S2S_STAIRS=0.10,S2S_SEED=$s"; done
for s in 0 1; do run t15_seed$s ",S2S_STAIRS=0.15,S2S_SEED=$s"; done
