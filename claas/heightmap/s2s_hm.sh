#!/bin/bash
# Sim-to-Sim-Reihe fuer die Kamera-Policies (Claas, 01.12.2026), auf dem Login-Knoten:
#   bash claas/heightmap/s2s_hm.sh
# H6 (Kamera realistisch, STL-Lage) im 30-s-Standardablauf und auf Treppen (10/15 cm),
# dazu H6 mit idealer Kamera und H7 (ideal trainiert). Ergebnisse runs/sim2sim/hm_*.json.
set -eu
cd /bigwork/nhkbrc2a/isaac
source scripts/job_result.sh
J=claas/heightmap/ergebnisse/hm_jobs.env
echo "# --- Sim2Sim Kamera-Policies $(date -Iseconds) ---" >> $J
G="-p gpu --exclude=gpu-20-n[005-008]"
pol() { ls runs/claas/play/$1_*/exported/policy.pt 2>/dev/null | head -1; }
run() {  # Name Trainingsjob Play-Job Extra-Export
  local RD; RD=$(job_run_dir logs/slurm_claas_ms_$2.out)
  local P; P=$(pol $3)
  [ -n "$P" ] || { echo "FEHLER: keine exportierte Policy fuer Play-Job $3"; return 1; }
  local X; X=$(sbatch --parsable $G -J hm_s2s_$1 --export="ALL,POLICY=$P,DEPLOY=$RD/params/deploy.yaml,TAG=hm_$1$4" \
               claas/heightmap/run_hm_sim2sim.sh)
  echo "S2S_$1=$X" | tee -a $J
}
H6=${H6:-9595958}; VH6=${VH6:-9595960}
run H6_eben       $H6 $VH6 ""
run H6_eben_ideal $H6 $VH6 ",S2S_HM_ERR=ideal"
run H6_treppe10   $H6 $VH6 ",S2S_STAIRS=0.10"
run H6_treppe15   $H6 $VH6 ",S2S_STAIRS=0.15"
