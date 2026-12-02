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
| `randueberstand_schuh_pct` | wie Randüberstand, aber für einen Schuh-Umriss (echter G1 trägt Kinderschuhe Gr. 35) |
| `schuh_anstoesse_pro_m` | Schwungphase: Schuhspitze läge im Gelände (rein geometrisch) |

Schuhmaße aus dem Umriss auf A4 (01.12.): Länge ~23,9 cm, Breite Ballen ~9,8 cm, Mittelfuß ~7,9 cm, Ferse ~7,3 cm (Bleistiftlinie ~0,5 cm abgezogen). Voreinstellung: `--schuh_vorne 0.142 --schuh_hinten 0.097 --schuh_halbbreite_vorne 0.049 --schuh_halbbreite_mitte 0.040 --schuh_halbbreite_hinten 0.036` (Meter ab `ankle_roll_link`). Sohle laut Seitenfoto: Ferse 2,1 cm, Ballen 1,6 cm, Spitze auch angezogen ~1 cm aufgebogen (`--schuh_spitze_hoch 0.010`). Sitz im Schuh aus dem Foto am Roboter: Unterschenkelachse ~9,7 cm vor der Schuhferse (±1,5 cm), genauer nachmessen. Masse: Annahme ~0,22 kg je Schuh (typischer Kinderturnschuh Gr. 35, nicht gewogen), `--schuh_masse 0.22`; M0 rechnet rein geometrisch und schreibt den Wert nur ins JSON. Ändern über `EXTRA="--schuh_vorne ..."`.

## Stand

02.12.2026: auf dem Cluster gelaufen (Kurztest 9599154, voll 9604502, 10 min für L3 + L1). Ergebnis in [docs/EXPERIMENTE.md](../../docs/EXPERIMENTE.md), Abschnitt M0. Hinweis: Mit `--seconds 10` endet noch keine Episode, Sturzrate und Treppenerfolg bleiben dann leer.
