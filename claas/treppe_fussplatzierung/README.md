# Fußplatzierung auf Treppen (`claas/treppe_fussplatzierung/`)

Ziel: Die Policy setzt den Fuß auf Treppen mittig und flach auf. Die Ideen und Experimente stehen in [docs/IDEEN_FUSSPLATZIERUNG.md](../../docs/IDEEN_FUSSPLATZIERUNG.md).

| Datei | Inhalt |
| --- | --- |
| `m0_messgelaende.py` | Messgelände: 24 Spalten = auf/ab × Stufenhöhe 8/12/15/18 cm × Stufentiefe 26/30/35 cm. Configs für L3 und L1 (0,5 m/s geradeaus, keine Stöße) |
| `m0_fussplatzierung_messen.py` | M0: Policy laufen lassen ohne Training, Kennzahlen zur Fußplatzierung je Spalte messen, Ergebnis als JSON |
| `submit_m0_fussplatzierung_messen.sh` | Slurm-Job für M0 (L3 und L1 nacheinander, ~1 h, keine RT-Kerne nötig) |

## M0 starten

Auf dem Cluster, nachdem der Stand mit `git pull --ff-only origin main` geholt wurde:

```bash
cd /bigwork/nhkbrc2a/isaac
sbatch claas/treppe_fussplatzierung/submit_m0_fussplatzierung_messen.sh
```

- Log: `logs/slurm_claas_m0_fussplatzierung_<jobid>.out` (am Ende eine Tabelle je Spalte)
- Ergebnis: `runs/claas/treppe_fussplatzierung/<jobid>/m0_L3.json` und `m0_L1.json`
- Andere Checkpoints: `sbatch --export=ALL,CKPT_L3=<pfad>,POLICIES=L3 claas/treppe_fussplatzierung/submit_m0_fussplatzierung_messen.sh`

## Kennzahlen

| Kennzahl | Bedeutung |
| --- | --- |
| `sturzrate_pct` | Anteil beendeter Episoden mit Sturz |
| `treppenerfolg_pct` | Anteil Episoden mit ≥ 6 Stufen ohne Sturz |
| `randueberstand_pct` (+ `_p95`) | Anteil der 9 Sohlenpunkte ohne Stütze, 0,1 s nach dem Aufsetzen |
| `mittenabweichung_cm` (+ `_p95`) | Abstand Sohlenmitte zu Trittmitte beim Aufsetzen |
| `mitte_signiert_cm` | dto. mit Vorzeichen: + = Sohle näher an der nächsten Stufe |
| `anstoesse_pro_m` | Fußstöße (waagerechte Kraft > 2 × senkrechte) je Meter |
| `fussneigung_grad` | Neigung der Sohle 0,1 s nach dem Aufsetzen |
| `aufsetzkraft_xG` | Kraftspitze in den ersten 0,1 s / Gewichtskraft |

## Stand

01.12.2026: geschrieben, **noch nicht auf dem Cluster getestet**. Erste Ausführung zuerst mit `--export=ALL,SIM_SECONDS=10,POLICIES=L3` prüfen.
