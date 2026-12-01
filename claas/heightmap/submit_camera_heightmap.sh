#!/bin/bash
#SBATCH --job-name=claas_hm_test
#SBATCH --partition=gpu
#SBATCH --exclude=gpu-20-n[005-008]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/bigwork/nhkbrc2a/isaac/logs/slurm_claas_hm_%j.out
# Kamera-Hoehenkarte testen (Claas, 01.12.2026): Lehrer L1 laeuft Treppen, die Karte aus den
# beiden D435 an der Brust wird gegen die exakte Hoehe von oben verglichen.
# Keine RT-Kerne noetig (RayCaster statt Kamera-Rendering), daher normale GPU-Partition
# (V100-Knoten ausgeschlossen, laufen nicht mit dem Container).
#
#   sbatch $BIGWORK/isaac/claas/heightmap/submit_camera_heightmap.sh
#   TASK=Unitree-G1-Claas-23-Teacher-Play-StairsEasy SECONDS_SIM=30 sbatch ...
#
# Parameter (Umgebungsvariablen vor sbatch):
#   TASK         Play-Task des Lehrers   (Default Unitree-G1-Claas-23-Teacher-Play-StairsMid)
#   CKPT         Checkpoint              (Default L1, model_9998.pt vom 19.11.)
#   NUM_ENVS     Roboter                 (Default 16)
#   SECONDS_SIM  simulierte Zeit [s]     (Default 20)
#   RAYS         Strahlen je Kamera WxH  (Default 96x54)
# Ergebnis: claas/heightmap/ergebnisse/<jobid>/ (ergebnis.json, karte_t*.png, schnappschuesse.npz)
# Erfolgreich nur, wenn ergebnis.json existiert (Exit-Code von Isaac Sim beweist nichts).
set -u
BASE=/bigwork/nhkbrc2a/isaac
RUNS=$BASE/runs
TASK=${TASK:-Unitree-G1-Claas-23-Teacher-Play-StairsMid}
CKPT=${CKPT:-$RUNS/logs/rsl_rl/unitree_g1_claas_23_teacher/2026-11-19_22-45-10/model_9998.pt}
NUM_ENVS=${NUM_ENVS:-16}
SECONDS_SIM=${SECONDS_SIM:-20}
RAYS=${RAYS:-96x54}
OUT=$BASE/claas/heightmap/ergebnisse/$SLURM_JOB_ID
[ -f "$CKPT" ] || { echo "FEHLER: Checkpoint fehlt: $CKPT"; exit 2; }
echo "=== node: $(hostname) | task=$TASK | ckpt=$CKPT | envs=$NUM_ENVS | s=$SECONDS_SIM | rays=$RAYS"
nvidia-smi -L

UNITREE=$BASE/vendor/unitree_rl_lab
export APPTAINERENV_UNITREE_RL_LAB=$UNITREE
export APPTAINERENV_PYTHONPATH=$BASE:$UNITREE/source/unitree_rl_lab:$BASE/vendor/pylib
RUN=$BASE/scripts/run_isaaclab.sh
ASSET_ROOT=$(dirname "$(find "$BASE/assets" -maxdepth 4 -type d -name NVIDIA | head -1)")
KIT_ARGS="--/persistent/isaac/asset_root/default=$ASSET_ROOT --/persistent/isaac/asset_root/cloud=$ASSET_ROOT --/persistent/isaac/asset_root/nvidia=$ASSET_ROOT"
mkdir -p "$OUT"
cd "$RUNS" || exit 2   # nie unter $HOME (run_isaaclab.sh)

for attempt in 1 2 3; do
  t0=$SECONDS
  bash "$RUN" /isaac-sim/python.sh "$BASE/claas/unitree_run.py" script "$BASE/claas/heightmap/test_camera_heightmap.py" \
    --task "$TASK" --checkpoint "$CKPT" --out "$OUT" --num_envs "$NUM_ENVS" --seconds "$SECONDS_SIM" \
    --rays "$RAYS" --kit_args "$KIT_ARGS"
  rc=$?
  dt=$((SECONDS - t0))
  echo "HM_TEST attempt $attempt exit=$rc after ${dt}s"
  [ -f "$OUT/ergebnis.json" ] && break
  [ $dt -ge 180 ] && break        # nur den Start-Segfault wiederholen
  sleep 10
done
if [ -f "$OUT/ergebnis.json" ]; then
  echo "HM_TEST_OK: $OUT"; exit 0
fi
echo "FEHLER: kein ergebnis.json in $OUT"; exit 3
