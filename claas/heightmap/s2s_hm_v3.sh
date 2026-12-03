#!/bin/bash
# Sim-to-Sim-Reihe v3 (Claas, 03.12.2026): Warum driftet H6 mit realistischer Kamera auf der Treppe weg?
#   bash claas/heightmap/s2s_hm_v3.sh
# Treppe 10 cm, H6. Andere Seeds des Fehlermodells, je eine Fehlerquelle aus, breitere Treppe.
set -eu
cd /bigwork/nhkbrc2a/isaac
source scripts/job_result.sh
J=claas/heightmap/ergebnisse/hm_jobs.env
echo "# --- Sim2Sim v3 Fehlerquellen $(date -Iseconds) ---" >> $J
G="-p gpu --exclude=gpu-20-n[005-008]"
H6=${H6:-9595958}; VH6=${VH6:-9595960}
RD=$(job_run_dir logs/slurm_claas_ms_$H6.out)
P=$(ls runs/claas/play/${VH6}_*/exported/policy.pt | head -1)
run() {  # Tag Extra-Export
  local X; X=$(sbatch --parsable $G -J hm_v3_$1 \
    --export="ALL,POLICY=$P,DEPLOY=$RD/params/deploy.yaml,TAG=hm_H6_v3_$1,S2S_STAIRS=0.10$2" \
    claas/heightmap/run_hm_sim2sim.sh)
  echo "S2S_v3_$1=$X" | tee -a $J
}
for s in 1 2 3; do run seed$s ",S2S_SEED=$s"; done
for q in montage odometrie zversatz lage fliegend skala; do run ohne_$q ",S2S_HM_OFF=$q"; done
run breit ",S2S_STAIRS_W=3.0"
