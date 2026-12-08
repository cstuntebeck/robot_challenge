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

## R1: Strafe für Sohlenpunkte ohne Stütze (02.12.)

Erstes Training aus dem Ideenpapier. **Eine Variable gegenüber L3:** neuer Reward-Term `sohle_ohne_stuetze` (Gewicht −1,0) in [`r1_cfg.py`](r1_cfg.py). Er zählt je Fuß mit Bodenkontakt (> 10 N) den Anteil der 9 Sohlenpunkte, unter denen der Boden mehr als 1,5 cm tiefer liegt (dieselbe Definition wie der Randüberstand in M0). Die Bodenhöhe kommt per Raycast aus dem echten Gelände, ist also privilegiert. Die Policy sieht nichts Neues.

- Task: `Unitree-G1-Claas-23-R1-Stuetze`. Actor und Critic sind so groß wie bei L3: Der L3-Checkpoint lädt 1:1, und die L3-Play-Tasks (`Unitree-G1-Claas-23-TeacherEds-Play-*`) passen auch für R1-Checkpoints.
- Start: L3 `model_19995.pt`, 4000 Iterationen, 4096 Roboter.
- Kette: `bash /bigwork/nhkbrc2a/isaac/claas/treppe_fussplatzierung/kette_r1.sh` = Smoke-Test (64 Roboter, 5 It.) → Training → Videos StairsEasy/Mid/FlatPush → M0 auf dem letzten R1-Checkpoint (`TRAIN_JOB=<id>`). Job-IDs in `ergebnisse/r1_jobs.env`.
- Vergleich: M0 von R1 gegen M0 von L3 (Job 9604502). Erwartung: weniger Randüberstand vor allem beim Abstieg, Sturzrate und Treppenerfolg nicht schlechter. Im Trainingslog zusätzlich `Episode_Reward/sohle_ohne_stuetze`.

## R4: Strafe fürs Anstoßen (03.12.)

Start ist **R1** (Job 9609395, letzter Checkpoint), weil R1 die Platzierung verbessert hat, aber beim Aufstieg mehr anstößt. **Eine Variable gegenüber R1:** Reward-Term `fuss_anstossen` (Gewicht −1,0) in [`r4_cfg.py`](r4_cfg.py). Ein Fuß zählt als angestoßen, wenn die waagerechte Kontaktkraft mehr als doppelt so groß ist wie die senkrechte und über 20 N liegt (wie `feet_stumble` in legged_gym und wie die Kennzahl „Anstöße“ in M0).

- Task: `Unitree-G1-Claas-23-R4-Anstossen`, Kette: `bash /bigwork/nhkbrc2a/isaac/claas/treppe_fussplatzierung/kette_r4.sh` (Smoke → 4000 It. → Videos → M0). Job-IDs in `ergebnisse/r4_jobs.env`.
- Erwartung: weniger Anstöße beim Aufstieg und mehr Treppenerfolg bei 15–18 cm als R1, Randüberstand bleibt auf R1-Niveau.
- **Ergebnis (Training 9620030, M0 9620032):** Anstöße beim Aufstieg −40 %, aber Treppenerfolg beim Aufstieg schlechter (12 cm 99 → 68 %, 15 cm 42 → 3 %). R4 wird nicht übernommen, R1 bleibt Basis. Details in [docs/EXPERIMENTE.md](../../docs/EXPERIMENTE.md), Abschnitt R4.

## R5: Fußfreiheit vor der Stufe (08.12.)

Start ist wieder **R1** (Job 9609395), nicht R4. R4 hat gezeigt: Eine Strafe auf die Kontaktkraft beim Anstoßen bremst den Aufstieg. R5 setzt deshalb vor dem Kontakt an. **Eine Variable gegenüber R1:** Reward-Term `fussfreiheit_vorn` (Gewicht −5,0) in [`r5_cfg.py`](r5_cfg.py). Je Fuß in der Luft wird der Boden an 3 Punkten von der Fußspitze bis 10 cm davor abgetastet (Raycast, privilegiert). Strafe = wie viele Meter die Sohlenspitze unter „höchster Boden + 3 cm“ liegt (gekappt bei 10 cm), nur wenn der Fuß nach vorn schwingt. Auf ebenem Boden ist der Term 0, sobald der Fuß 3 cm hoch ist.

- Task: `Unitree-G1-Claas-23-R5-Freiheit`, Kette: `bash /bigwork/nhkbrc2a/isaac/claas/treppe_fussplatzierung/kette_r5.sh` (Smoke → 4000 It. → Videos → M0). Job-IDs in `ergebnisse/r5_jobs.env`.
- Erwartung: weniger Anstöße beim Aufstieg als R1 (wie R4), aber Treppenerfolg bei 12–15 cm mindestens auf R1-Niveau, Randüberstand bleibt auf R1-Niveau.
