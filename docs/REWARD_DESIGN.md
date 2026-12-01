# Reward-Design je Lauf

Welche Reward- und Strafterme mit welchen Gewichten in welchem Trainingslauf aktiv waren, rückwirkend für alle Läufe seit der Baseline. Stand: 01.12.2026.

Die gleiche Übersicht, mit allen Termen als Spalten und filterbar, liegt in Notion: Teamspace RobotChallenge → Seite „Reward-Design je Lauf“. In der Notion-Datenbank „Experimente“ verlinkt jeder Lauf über die Spalte **Reward-Design** direkt dorthin. Ergebnisse und Hintergründe der Läufe stehen in [EXPERIMENTE.md](EXPERIMENTE.md), die übrigen Parameter in [PARAMETER.md](PARAMETER.md).

## So liest man die Tabelle

- Positive Gewichte sind Belohnungen, negative Strafen. Die Gewichte gelten pro Sekunde, Isaac Lab multipliziert sie intern mit dt.
- **Fett** = gegenüber dem Vorgänger geändert. „–“ = Term nicht aktiv.
- **Höhe** sagt, wie `base_height` und `feet_clearance` gemessen werden:
  - *Welt*: gegen Welt-z = 0 (ebener Boden)
  - *rel.*: relativ zum Boden unter dem Roboter (Höhenscanner)
  - *rel. ✓*: wie *rel.*, aber abgesichert mit `base_height_l2_safe` (nur gültige Strahlen, Strafe ≤ 1,0). Das ist der Fix vom 19.11. gegen die NaN-Abstürze.
- Seit 20.11. gilt in allen Läufen zusätzlich der Reward-Schutz (Reward pro Schritt auf [−10, 10] begrenzt, `nan/inf` ersetzt, siehe PARAMETER.md Abschnitt 11). Das ändert keine Gewichte.

## Terme, die in keinem Lauf verändert wurden

Diese Terme haben in allen Läufen Unitrees Standardgewicht:

| Term | Was er misst | Gewicht |
| --- | --- | --- |
| `alive` | konstant pro Schritt, solange nicht gestürzt | 0,15 |
| `base_linear_velocity` | v_z² (Hüpfen) | −2,0 |
| `base_angular_velocity` | ω_x² + ω_y² (Wackeln) | −0,05 |
| `flat_orientation_l2` | Neigung des Beckens | −5,0 |
| `base_height` | (h − 0,78 m)² | −10 |
| `joint_deviation_waists` | L1-Abstand zur Startpose, Taille | −1,0 |
| `joint_deviation_legs` | L1-Abstand, Hüfte roll/yaw | −1,0 |
| `undesired_contacts` | Kontakt außer Füßen (> 1 N) | −1,0 |
| `action_rate` | ‖a_t − a_(t−1)‖² | −0,05 |
| `joint_vel` | ‖q̇‖² | −0,001 |
| `joint_acc` | ‖q̈‖² | −2,5·10⁻⁷ |
| `energy` | Σ\|τ·q̇\| | −2·10⁻⁵ |
| `dof_pos_limits` | Annäherung an Gelenkgrenzen | −5,0 |

## Terme, die sich zwischen den Läufen ändern

| Term | Was er misst | Unitree-Standard |
| --- | --- | --- |
| `track_lin_vel_xy` (lin) | exp(−‖v_xy − v_cmd‖² / 0,25): Geschwindigkeitsbefehl folgen | 1,0 |
| `track_ang_vel_z` (ang) | exp(−(ω_z − ω_cmd)² / 0,25): Drehbefehl folgen | 0,5 |
| `gait` | abwechselnder Bodenkontakt im 0,8-s-Takt, Phasenversatz 0,5 | 0,5 |
| `feet_clearance` (clear) | Fußhöhe ~10 cm in der Schwungphase | 1,0 |
| `feet_slide` (slide) | Fußgeschwindigkeit bei Bodenkontakt (Schleifen) | −0,2 |
| `feet_air_time` (air) | Schwungdauer > 0,4 s | nicht aktiv |
| `joint_deviation_arms` (arms) | L1-Abstand zur Startpose, Arme | −0,1 |
| `forward_progress` (prog) | Geschwindigkeit in Befehlsrichtung, auf Befehl normiert, ≤ 1 | nicht aktiv |

## Alle Läufe

| # | Lauf | Start | lin | ang | gait | clear | slide | air | arms | prog | Höhe | Was ist neu (Reward) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Baseline 1000/3000 It. | null (Unitree-Standard) | 1,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | Welt | Unitrees Standard-RewardsCfg, unverändert |
| 2 | Lauf A – CD1 Treppen + DR | Baseline (Rezept) | 1,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. | Gewichte unverändert. base_height und feet_clearance relativ zum Boden (Höhenscanner) statt gegen Welt-z |
| 3 | B1 | Baseline 3000 | 1,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. | Rewards wie Lauf A (Unitree-Gewichte, Höhen relativ zum Boden), Curricula V1 |
| 4 | B2 | B1 (Rezept) | **2,0** | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. | track_lin_vel_xy 1,0 → 2,0 (gegen Auf-der-Stelle-Treten) |
| 5 | B3 | Baseline 3000 | 1,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | Welt | Unitree-Gewichte, ebener Boden, adaptive DR |
| 6 | B4 | B1 (Rezept) | 1,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. | Rewards wie B1, nur Curricula V2 |
| 7 | B5 | B4 (Rezept) | **2,0** | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. | track_lin_vel_xy 1,0 → 2,0 |
| 8 | A1 | null | 1,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | Welt | Unitree-Gewichte, 23 DoF ab null |
| 9 | A2 | A1 (Rezept), ab null | **2,0** | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | Welt | track_lin_vel_xy 1,0 → 2,0 |
| 10 | A3 | A2 (Rezept), ab null | 2,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. | wie A2, aber Treppen: Höhen relativ zum Boden (noch ungesichert) |
| 11 | T1 / T2 | A2 | **1,0** | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. | track_lin_vel_xy 2,0 → 1,0 (Test, ob Gewicht 2,0 die NaN verursacht); Höhen relativ zum Boden |
| 12 | T2b | T2 | 1,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. ✓ | wie T2, base_height jetzt abgesichert (base_height_l2_safe) |
| 13 | T3 | A2 | 2,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. | B5-Rezept: track_lin_vel_xy 2,0, Höhen relativ zum Boden (ungesichert) |
| 14 | T3b | T3 | 2,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. ✓ | wie T3, base_height abgesichert |
| 15 | L1 (Lehrer) | A2 | 2,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. ✓ | Rewards wie T3b; neu ist nur das exakte Höhenraster in der Beobachtung |
| 16 | A4 | A2 | 2,0 | 0,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | Welt | Rewards wie A2; neu sind Latenz, Motorstärke, Drehbefehle bis ±1,0 |
| 17 | A5 (Kandidat) | A4 | 2,0 | **1,5** | 0,5 | 1,0 | −0,2 | – | −0,1 | – | Welt | track_ang_vel_z 0,5 → 1,5 (Drehen lernen), Aufstiegsschwelle Drehbefehle 50 → 40 % |
| 18 | A6 Gangbild | A4 (Rezept A5) | 2,0 | 1,5 | **1,5** | **2,0** | **−0,5** | **1,0** | **−0,05** | – | Welt | gegenüber A5: gait 0,5 → 1,5; feet_clearance 1,0 → 2,0; feet_slide −0,2 → −0,5; joint_deviation_arms −0,1 → −0,05; feet_air_time neu +1,0 (> 0,4 s) |
| 19 | T4 | T3b ck6500 | 2,0 | **1,5** | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. ✓ | track_ang_vel_z 0,5 → 1,5 (wie A5), plus Latenz/Motorstärke |
| 20 | L2 (Lehrer robust) | L1 | 2,0 | **1,5** | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. ✓ | track_ang_vel_z 0,5 → 1,5 (wie A5), plus Latenz/Motorstärke |
| 21 | A7 Symmetrie + Gangbild | A5 | 2,0 | 1,5 | **1,0** | **1,5** | **−0,3** | – | −0,1 | – | Welt | gait 0,5 → 1,0; feet_clearance 1,0 → 1,5; feet_slide −0,2 → −0,3; dazu Links/Rechts-Symmetrie (kein Reward) |
| 22 | A7b nur Symmetrie | A5 | 2,0 | 1,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | Welt | Rewards wie A5; nur Symmetrie-Augmentierung |
| 23 | A7c nur Gangbild | A5 | 2,0 | 1,5 | **1,0** | **1,5** | **−0,3** | – | −0,1 | – | Welt | gait 0,5 → 1,0; feet_clearance 1,0 → 1,5; feet_slide −0,2 → −0,3 (ohne Symmetrie) |
| 24 | A8 uneben (Kandidat) | A5 | 2,0 | 1,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. ✓ | Gewichte wie A5; unebener Boden, daher Höhen relativ zum Boden (abgesichert) |
| 25 | A9 glatter Boden | A5 | 2,0 | 1,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | Welt | Rewards wie A5; nur Reibung 0,15–1,25 |
| 26 | L3 / L3x (Lehrer EDS) | A8 | 2,0 | 1,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. ✓ | Rewards wie L2; neu ist das EDS-Höhenraster (165 Punkte) |
| 27 | A10 (A8 + Treppen) | A8 | 2,0 | 1,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. ✓ | Gewichte wie A8; blinde Treppen-Mischung |
| 28 | A11 (A8 + glatt) | A8 | 2,0 | 1,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | – | rel. ✓ | Rewards wie A8; nur Reibung 0,1–0,9 |
| 29 | L4 (L3 + Vorankommen) | L3 | 2,0 | 1,5 | 0,5 | 1,0 | −0,2 | – | −0,1 | **1,0** | rel. ✓ | neu: forward_progress +1,0 (Geschwindigkeit in Befehlsrichtung, auf Befehl normiert, ≤ 1) |

## Kurzfassung: was sich im Reward-Design bewegt hat

1. **Tracking 1,0 → 2,0** (B2/B5, ab A2 Standard): gegen das „Auf-der-Stelle-Treten“ aus Lauf A. Der Geschwindigkeitsfehler hat sich etwa halbiert.
2. **Höhen relativ zum Boden** (ab Lauf A auf Treppen/unebenem Boden), **abgesichert** ab T2b/T3b (19.11.): behebt die NaN-Abstürze.
3. **Drehen 0,5 → 1,5** (A5, danach Standard): A4 hatte Drehen nicht gelernt.
4. **Gangbild stärker** (A6, A7, A7c): Der Gangbild-Reward steigt, kostet aber Drehen und Tempo. Nicht übernommen.
5. **`forward_progress` 1,0** (L4): gegen das Stehenbleiben vor höheren Stufen. Auswertung offen.

## Quellen und Prüfung

- Configs: `cpr/claas_milestone.py`, `cpr/claas_g1_23dof.py`, `cpr/claas_g1_23dof_teacher.py`, `cpr/claas_g1_23dof_eds.py`, `cpr/cd1_robust.py`.
- Gegengeprüft mit den beim Training gespeicherten `env.yaml` der Deploy-Pakete A2, A4, A5, A5s2, A6, A8 (`claas/deploy/`): Alle Gewichte stimmen überein.
- L4 (`forward_progress`) liegt nur auf dem Cluster. Die Angaben stammen aus dem Notion-Eintrag zu L4.
- Annahme: Die 29-DoF-Läufe (Baseline, Lauf A, B1–B5) nutzen dieselben Unitree-Standardgewichte wie die 23-DoF-Läufe. Für 29 DoF liegt keine gespeicherte `env.yaml` im Repo.
- A5s1b und A5s2 (andere Seeds) haben dieselben Gewichte wie A5 und stehen deshalb nicht einzeln in der Tabelle.

## Neuen Lauf eintragen

1. In Notion die Zeile des Vorgängers in „Reward-Design je Lauf“ duplizieren, nur die geänderten Gewichte anpassen, „Geänderte Terme“ und „Änderung“ ausfüllen und das Experiment verknüpfen.
2. Hier in der Tabelle eine Zeile ergänzen, geänderte Werte **fett**.
