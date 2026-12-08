# S1: G1 mit Schuh (`claas/schuh_s1/`)

Der echte G1 trägt Kinder-Turnschuhe Gr. 35. Bisher rechnete die Simulation mit dem nackten Fuß (4 kleine Kugeln unter jedem `ankle_roll_link`). Hier bekommt das Robotermodell eine Kollisionsform, die dem Schuh entspricht, damit wir mit Schuh trainieren können. Schritt **S1** aus [docs/IDEEN_FUSSPLATZIERUNG.md](../../docs/IDEEN_FUSSPLATZIERUNG.md).

| Datei | Inhalt |
| --- | --- |
| `schuh_geometrie.py` | Schuhmaße, Kollisionsquader, Sohlenpunkte, erzeugt die URDF mit Schuh (nur Python-Standardbibliothek) |
| `s1_schuh_cfg.py` | Roboter-Config `G1_23DOF_SCHUH_CFG`, Task-Configs für Training (ab L3) und Videos mit Schuh |
| `kette_s1.sh` | Slurm-Kette: Smoke-Test → 4000 It. ab L3 → Videos mit Schuh |
| `modell/`, `usd/` | auf dem Cluster erzeugt (URDF, Link auf die Meshes, USD-Cache), nicht im Git |

## Das Modell

Koordinaten im `ankle_roll_link` (Knöchel), x nach vorn. Werte wie die Voreinstellung `--schuh_*` in M0.

| Teil | x von … bis | Breite | Unterkante | Neigung |
| --- | --- | --- | --- | --- |
| Ferse | −9,7 … −2,8 cm | 7,2 cm | −5,6 cm | 1,5° |
| Mittelfuß | −3,2 … 4,2 cm | 8,0 cm | −5,4 cm | 1,5° |
| Ballen | 3,8 … 11,0 cm | 9,8 cm | −5,3 cm | 1,5° |
| Spitze | 10,8 … 14,2 cm | 7,4 cm | −5,1 cm, vorn 1 cm hoch | 17,7° |

- Nackte Sohle zum Vergleich: x −5,5 … 12,5 cm, Unterkante −3,5 cm.
- Sohlendicke Ferse 2,1 cm, Ballen 1,6 cm, also 1,5° Sprengung. Steht der Schuh flach, ist der Fuß darin 1,5° nach vorn geneigt.
- Die Spitze ist 1 cm aufgebogen, flach liegen ~20,7 cm auf (Foto: ~20 cm).
- Jeder Quader ist 2 cm hoch und auch als weiße Sohle im Video sichtbar.
- Masse: +0,22 kg je Fuß (**Annahme**, nicht gewogen), Schwerpunkt und Trägheit neu berechnet (Schuh als Quader). Fußmasse 0,608 → 0,828 kg.

Die URDF wird beim Import von `s1_schuh_cfg.py` aus der Original-URDF (`claas/ext/unitree_ros/.../g1_23dof_rev_1_0.urdf`) erzeugt: `modell/g1_23dof_schuh_v1.urdf`. Den USD baut der Isaac-Lab-Importer beim ersten Start (`usd/g1_23dof_schuh_v1.usd`). Bei Änderungen an den Maßen `VERSION` in `schuh_geometrie.py` hochzählen, dann entsteht eine neue Datei statt eines veralteten Caches.

Ohne Cluster prüfen:

```bash
python claas/schuh_s1/schuh_geometrie.py --urdf <pfad>/g1_23dof_rev_1_0.urdf --ziel /tmp/schuh_test
```

## S1-Training (eine Variable gegenüber L3: der Schuh)

- Task `Unitree-G1-Claas-23-S1-Schuh`, Start L3 `model_19995.pt`, 4000 Iterationen, 4096 Roboter. Actor und Critic wie L3, der Checkpoint lädt 1:1.
- Damit die Haltung wie bei L3 bleibt, steigen Starthöhe und Ziel des `base_height`-Rewards um die mittlere Sohlendicke (1,85 cm, also 0,78 → 0,7985 m). Sonst würde die Policy 2 cm tiefer in die Knie gehen.
- Bewusst nicht geändert: `feet_clearance` (bezieht sich auf den Knöchel, die Schuhsohle hebt damit ~2 cm weniger an), Reibung und weicher Kontakt (das ist S2).
- Videos **mit Schuh**: `Unitree-G1-Claas-23-S1-Schuh-Play-StairsEasy`, `-StairsMid`, `-FlatPush`. Die L3-Play-Tasks zeigen den nackten Fuß.
- Vorbereitet, noch nicht gestartet: `Unitree-G1-Claas-23-S1R1-Schuh-Stuetze` = S1 + R1-Reward mit 9 Sohlenpunkten des Schuhs (x −8,7 / 0,65 / 10,5 cm, y ±3 cm, auf der Schuhsohle).

Starten auf dem Cluster (nach `git pull --ff-only origin main`):

```bash
cd /bigwork/nhkbrc2a/isaac
NUR_SMOKE=1 bash claas/schuh_s1/kette_s1.sh   # nur Kurztest: 64 Roboter, 5 It., ~10 min
bash claas/schuh_s1/kette_s1.sh               # ganze Kette
```

Job-IDs: `claas/schuh_s1/ergebnisse/s1_jobs.env`, Log `logs/slurm_claas_ms_<jobid>.out`.

## Offen

- Schuh wiegen und Abstand Schuhferse–Knöchelachse direkt messen (bisher aus Foto 9,7 ± 1,5 cm).
- M0 auf dem S1-Checkpoint braucht ein Messgelände mit Schuh-Roboter (`m0_messgelaende.py` nutzt den nackten Fuß).
- Dasselbe im MuJoCo-Modell für Sim-to-Sim (`claas/sim2sim`).
- S2: weicher Kontakt (Dämpfung der Sohle) und Masse randomisieren.
