# Experimente: welche Läufe, warum, mit welchem Ergebnis

Dieses Dokument ist das Laborbuch in verdichteter Form. Zu jedem Lauf steht:

- die **Frage** oder Hypothese
- die **Änderung** gegenüber dem Vorgänger, möglichst genau eine Variable
- der **Start** (ab null oder ab welchem Checkpoint)
- das **Ergebnis** und die **Schlussfolgerung**

Die vollständigen Einträge mit Job-IDs, Logs und Videos stehen in der Notion-Datenbank „Experimente“ (Teamspace RobotChallenge). Die Parameter selbst stehen in [PARAMETER.md](PARAMETER.md). Welche Reward-Gewichte in welchem Lauf aktiv waren, steht in [REWARD_DESIGN.md](REWARD_DESIGN.md).

## Methodik und Kennzahlen

| Kennzahl | Definition | Quelle im Log |
| --- | --- | --- |
| Sturzrate | Anteil beendeter Episoden mit `bad_orientation` oder `base_height` | `Episode_Termination/*` |
| Geschw.-Fehler [m/s] | mittlerer Betrag ‖v_xy − v_cmd‖ | `Metrics/base_velocity/error_vel_xy` |
| Dreh-Fehler [rad/s] | mittlerer Betrag \|ω_z − ω_cmd\| | `Metrics/base_velocity/error_vel_yaw` |
| Gelände-Stufe | mittlere Curriculum-Stufe (0–9) | `Curriculum/terrain_levels` |
| Episodenlänge | Mittel, max. 1000 | `Mean episode length` |

**Mittelung:**
- **Trainingswerte:** Mittel der letzten 100 Iterationen (Meilenstein 18./19.11.) oder letzte Iteration (ab 20.11.), jeweils über 4096 Umgebungen.
- **Robustheitstest:** Mittel der letzten 30 von 60 Iterationen ohne Policy-Update.
- **MuJoCo (Sim-to-Sim):** fester 30-s-Ablauf mit Befehlsfolge vorwärts 0,5/1,0, seitlich 0,3, rückwärts 0,4, Kurve, Drehen 0,8 rad/s und zwei seitlichen Stößen. Gemessen wird die tatsächlich erreichte Geschwindigkeit.

**Grenzen der Vergleichbarkeit:**
1. Trainingswerte entstehen unter dem Curriculum. Zwei Läufe sind nur vergleichbar, wenn beide auf der Maximalstufe von Befehlen und DR enden. Bei Gelände-Läufen muss zusätzlich die Gelände-Stufe gleich sein.
2. Der Reward ist nur innerhalb gleicher Reward-Gewichte vergleichbar.
3. Bis auf A5 (drei Seeds) gibt es je Konfiguration nur einen Seed. Unterschiede unter ~0,5 % Sturzrate oder ~0,05 m/s Fehler sind deshalb nicht als belastbar zu werten.
4. MuJoCo-Ergebnisse sind Einzelabläufe, also eine Stichprobe von 1.

## Stammbaum der Checkpoints

```mermaid
graph LR
  Z((null)) --> A1
  Z --> A2
  Z --> A3
  A2 --> T1 --> T2[T2/T2b]
  A2 --> T3[T3/T3b]
  T3 -->|ck 6500| T4
  A2 --> L1 --> L2
  A2 --> A4 --> A5
  A4 --> A5s1
  A4 --> A5s2
  A4 --> A6
  A5 --> A7
  A5 --> A8
  A5 --> A9
  A8 --> A10
  A8 --> A11
  A8 --> L3[L3 / EDS, CD2]
  style A5 fill:#d4edda
  style A8 fill:#d4edda
  style A11 fill:#a8d5b5
  style L2 fill:#d1ecf1
```

Grün sind die Kandidaten für den echten Roboter (dunkelgrün: Hauptkandidat A11), blau ist die Vorlage für den Schüler (CD2). A7b und A7c sind Ablationen zu A7 und im Bild nicht eingezeichnet.

---

## Phase 0: Infrastruktur und Baseline (10.–17.11.)

| Lauf | Frage | Ergebnis | Schluss |
| --- | --- | --- | --- |
| Setup | Läuft Isaac Sim 5.1 / Isaac Lab 2.3.2 offline im Container auf dem Cluster? | Ja (Smoke-Test, 2 Iterationen) | Infrastruktur steht |
| Baseline 1000 It. (29 DoF) | Wie weit kommt Unitrees Standard-Task? | 97,7 % Stürze, Befehl 0,1 m/s | zu kurz trainiert |
| **Baseline 3000 It. (29 DoF)** | dto., länger | 28,4 % Stürze, Reward 24,9 (steigt noch), Befehl bleibt bei 0,3 m/s | Unitrees Befehls-Curriculum (Schwelle 80 %) bremst. Referenz für alles Weitere |
| Lauf A „CD1 Treppen + DR“ | Lernt die Policy Treppen, wenn Gelände, DR und Befehle sofort voll schwer sind? | 59 % Stürze, Gelände-Stufe 0,05, im Video nur Wackeln | **Einstieg zu schwer.** Daraus folgen adaptive Curricula und Weitertrainieren ab Baseline |

## Phase 1: Meilenstein 18./19.11. (29 DoF, adaptive Curricula)

Alle Läufe starten ab Baseline 3000. Die Auswertung kam per automatischer Slurm-Kette über Nacht.

| Lauf | Änderung | Stürze | Gelände | Geschw.-Fehler | Ergebnis |
| --- | --- | --- | --- | --- | --- |
| B1 | Treppen, Curricula V1 | 14 % | 1,5 | 0,73 | fertig |
| B2 | B1 + Tracking-Gewicht 2,0 | 39 % | 3,6 | 0,38 | NaN-Absturz bei It. 4362 |
| B3 | eben, adaptive DR | 1 % | – | 0,41 | fertig |
| B4 | Treppen, **Curricula V2** | 24 % | 2,3 | 0,59 | fertig |
| B5 | B4 + Tracking-Gewicht 2,0 | 38 % | 3,1 | 0,37 | NaN-Absturz |

**Erkenntnisse:**
- V1 steigert DR und Befehle zu früh, weil Stürze oft spät in der Episode kommen und die Episodenlänge deshalb ein zu gutmütiges Kriterium ist. **V2** steuert über die Sturzrate und funktioniert.
- Tracking-Gewicht 2,0 behebt das „Treten auf der Stelle“ (Geschw.-Fehler halbiert) und bringt die Policy höher ins Gelände.

## Phase 2: Umstellung auf 23 DoF (18./19.11.)

Der Betreuer hat am 17.11. darauf hingewiesen, dass in der Challenge der 23-DoF-G1 eingesetzt wird. Alle 23-DoF-Läufe verwenden Curricula V2.

| Lauf | Start | Änderung | Stürze | Geschw.-Fehler | Gelände | Ergebnis |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | null | eben, Unitree-Rewards | 0,7 % | 0,38 | – | fertig, DR und Befehle auf Maximum |
| **A2** | null | A1 + Tracking 2,0 | 0,2 %¹ | 0,33 | – | **bester ebener Lauf, Basis aller weiteren** |
| A3 | null | Treppen + Tracking 2,0 | 35 % | 0,42 | 2,7 | NaN-Absturz nach 1879 It. |

¹ Mittel der letzten 100 Iterationen. Die Notion-Seite von A2 nennt 0,4 % für die letzte Iteration.

Training dauert ~1,5 h pro 4000 Iterationen auf einer H200. V100-Knoten laufen mit dem Container nicht.

## Phase 3: Blinde Treppen und die NaN-Abstürze (19.11.)

| Lauf | Start | Änderung | Ergebnis |
| --- | --- | --- | --- |
| T1 | A2 | Treppen, Tracking 1,0 | NaN-Absturz nach ~450 It. Bester Zwischenstand It. 4200: Stufe 2,3, 6 % Stürze |
| T2 / T2b | A2 | wie T1, T2b mit `base_height_l2_safe` | T2: NaN ab It. 5040. T2b intakt bis It. 7670 (13,5 % Stürze, Stufe 4,9, Geschw.-Fehler 0,63), dann Value Loss → ∞ |
| T3 / T3b | A2 | B5-Rezept (Tracking 2,0) | T3: NaN ab It. 4377. **T3b** intakt bis It. 6582 (15,1 % Stürze, Stufe 5,6, Geschw.-Fehler 0,55), bester blinder Treppenlauf |

**Ursachenanalyse der Abstürze**, vier Läufe mit identischem Fehler `normal expects all elements of std >= 0.0`:

1. **Erste Hypothese** (19.11. abends): Tracking-Gewicht 2,0 + Treppen ist instabil. **Widerlegt** durch T1, das mit Gewicht 1,0 genauso abstürzte.
2. **Zweite Hypothese:** Gelände-Curriculum zu schnell + wachsende Policy-Std (bei T1 0,45 → 0,60). Diese Hypothese passt zum Verlauf, war aber nicht die Ursache des Absturzes.
3. **Befund** (Diagnose 19.11.): Strahlen des Höhenscanners ohne Treffer liefern `inf`. Der relative `base_height`-Reward wird dadurch `−inf`, und der Gradient macht die Std zu `NaN`. **Fix:** `base_height_l2_safe`. Danach blieben noch seltene, endliche Ausreißer (T2b/T3b, Value Loss → ∞). **Zweiter Fix:** Reward-/Beobachtungsschutz und Std-Begrenzung, siehe PARAMETER.md, Abschnitt 11. Seit dem 20.11. ist kein Lauf mehr abgestürzt.

**Inhaltlicher Befund (bleibt gültig):** Eine blinde Policy „stolpert“ Treppen hinunter, weil sie die Kante nicht sehen kann. Das Curriculum schiebt sie auf Stufen bis 18 cm. Dort fällt sie häufig, wird vorsichtiger und verliert andere Fähigkeiten (T4, A10).

## Phase 4: Sim-to-Sim und Robustheit für den echten Roboter (19.–20.11.)

| Lauf | Start | Hypothese / Änderung | Isaac | MuJoCo | Schluss |
| --- | --- | --- | --- | --- | --- |
| Sim-to-Sim A2 | – | Überträgt A2 nach MuJoCo (`g1_23dof_rev_1_0.xml`)? | – | 27 s ohne Sturz; vor 0,5 → 0,52, 1,0 → 1,02; seitl. 0,3 → 0,26; rückw. 0,4 → 0,33; Drehen 0,2 → **0,04** | überträgt, aber **dreht nicht**. Armature 0,01 im MJCF nötig |
| Checkpoint-Vergleich A2 | – | Überangepasst an Isaac? | – | MuJoCo wird bis ~3000 It. besser, dann konstant | keine Überanpassung. Die Drehschwäche ist eine Trainingslücke (A2 kannte nur ±0,2 rad/s) |
| A4 | A2 | Latenz 0–20 ms, Motorstärke ±10 %, Drehbefehle bis ±1,0 | 0,4 % Stürze | kein Sturz; Drehen 0,8 → **0,06** | robust, aber Drehen nicht gelernt: Curriculum hängt bei ±0,5. Ursache ist das Gewichtsverhältnis Drehen 0,5 zu Geschwindigkeit 2,0 |
| **A5** | A4 | Dreh-Gewicht 0,5 → **1,5**, Aufstiegsschwelle 50 → 40 % | **0,1 %**, Dreh-Fehler 0,83, Geschw.-Fehler 0,29 | kein Sturz; vor 1,0 → 1,05; Drehen 0,8 → **0,71**; Kurve 0,2 → 0,17; Stöße abgefangen | **Kandidat für den echten Roboter** |
| A6 | A4 | A5 + Gangbild (gait 1,5, Fußhöhe 2,0, Schleifen −0,5, Armschwung, air time) | 0,6 %, Dreh-Fehler 1,54 | Drehen 0,8 → 0,50; vor 1,0 → 0,93 | Gangbild-Reward steigt (1,58 statt 0,51), kostet aber Drehen und Tempo |
| T4 | T3b ck6500 | blinde Treppen + A4/A5-Robustheit + Drehen | 25,6 % Stürze, Drehen hängt bei ±0,2 | – | blind + Treppen + Latenz + Drehen ist zu viel |
| L1 (Lehrer) | A2 | T3-Rezept + **exaktes Höhenraster** für Policy und Critic | **0,4 %** Stürze bei Stufe 5,2, Geschw.-Fehler 0,37 | – | blinde Läufe auf gleicher Stufe: 13–15 % Stürze. **Wahrnehmung ist der entscheidende Faktor auf Treppen** |
| L2 (Lehrer robust) | L1 | L1 + Latenz, Motorstärke, Drehen | 0,7 %, Stufe 4,4, Dreh-Fehler 1,06 | – | Vorlage für den Schüler (CD2) |

## Phase 5: Robustheitstest, Reproduzierbarkeit, Ablationen (22.–24.11.)

### Robustheitstest (keine Policy-Updates, 4096 Roboter)

Sturzraten:

| Szenario | A5 | A5s2 | A8 | A9 | **A11** |
| --- | --- | --- | --- | --- | --- |
| E0 nominal | 0,3 % | 0,2 % | 0,05 % | 0,06 % | 0,05 % |
| E1 glatt (μ 0,15–0,3) | 44 % | 55 % | 39 % | 47 % | **9,6 %** |
| E2 Stöße 1,5 m/s alle 2–4 s | 7 % | 7,3 % | 2,7 % | 6,8 % | **1,7 %** |
| E3 Latenz 30–40 ms | 0,5 % | 0,4 % | 0,2 % | | 0,07 % |
| E4 Last +4–6 kg | 0,2 % | 0,5 % | 0,1 % | | 0,04 % |
| E5 Motor 70–80 % | 0,4 % | 0,7 % | 0,15 % | | 0,09 % |
| E6 kombiniert | 21 % | 23 % | 10 % | 14 % | **1,5 %** |

A11 (Test 24.11., Jobs 9441100–06) senkt die Stürze auf glattem Boden von 39 % (A8) auf 9,6 % und kombiniert von 10 % auf 1,5 %. Dafür folgt er den Befehlen etwas ungenauer (Dreh-Fehler 1,0–1,2 statt 0,85, Geschw.-Fehler 0,32–0,35 statt 0,30).

A5 hält deutlich mehr aus als trainiert: Latenz bis 40 ms, +6 kg, 70 % Motorstärke. **Einzige klare Schwäche: Reibung unter 0,3.** In MuJoCo stürzt A5 in keinem Szenario (Reibung 0,3, +5 kg, Latenz 30/40 ms, Stöße 1,0/1,5 m/s, kombiniert).

### Trainingsläufe dieser Phase

| Lauf | Start | Frage / Änderung | Ergebnis | Schluss |
| --- | --- | --- | --- | --- |
| A5s1b, A5s2 | A4 | **Reproduzierbarkeit:** A5-Rezept mit Seed 1 und 2 | 0,3 % / 0,3 %, Dreh-Fehler 0,83 / 0,84; MuJoCo Drehen 0,78 / 0,80 | **A5-Rezept reproduzierbar**, kein Glückstreffer |
| A7 | A5 | Links/Rechts-Symmetrie (Daten-Augmentierung) + Gangbild moderat | Dreh-Fehler **2,13**; MuJoCo Drehen 0,05 | dreht nicht mehr |
| A7b | – | Ablation: nur Symmetrie | Dreh-Fehler 1,69; MuJoCo Drehen 0,11 | **die Symmetrie verhindert das Drehen** |
| A7c | – | Ablation: nur Gangbild | Dreh-Fehler 1,04; MuJoCo Drehen 0,55 | Gangbild kostet etwas (wie A6) |
| **A8** | A5 | unebener Boden (Rauheit ≤ 6 cm, Rampen ≤ 0,3 rad, Kanten ≤ 5 cm) | 0,6 %, Stufe 4,2, Dreh-Fehler 0,91; MuJoCo-Treppe 5 cm ganz überquert | **in jedem Testszenario robuster als A5** |
| A9 | A5 | glatter Boden: μ 0,15–1,25 | 0,67 %, Dreh-Fehler 0,86; E1 47 % | **Ziel verfehlt:** μ < 0,3 kommt bei Gleichverteilung nur in ~13 % der Fälle vor |
| A10 | A8 | A8 + blinde Treppen-Mischung | **21 %** Stürze, Dreh-Fehler 2,25; MuJoCo-Treppe 5 cm: Sturz | gescheitert (wie T4). Blind sind > ~10 cm nicht sinnvoll lernbar |
| **A11** | A8 | A8 + μ 0,1–0,9 | 1,45 %, Dreh-Fehler 1,05; MuJoCo kein Sturz, vor 1,0 → 1,08, Drehen 0,72 | **in jedem Testszenario robuster als A8, neuer Hauptkandidat** (Robustheitstest siehe oben) |

**Zu A7/A7b:** Die Spiegelfunktion wurde geprüft und ist formal korrekt: Gelenk-Permutation und Vorzeichen, Drehrate (−x, y, −z), Befehl (vx, −vy, −ωz), Historien-Aufbau. Die wahrscheinliche Ursache ist der `gait`-Reward. Er hängt an einer festen Uhr (linker Fuß zuerst), die die Policy nicht beobachtet und die beim Spiegeln nicht mitgespiegelt wird. Die gespiegelten Daten widersprechen damit dem Reward. Für CD1 wird die Symmetrie nicht weiter verfolgt.

### MuJoCo-Treppe (6 Stufen hoch, Podest, 5 runter)

| Modell | 5 cm | 8 cm | 10 cm |
| --- | --- | --- | --- |
| A8 | kein Sturz (9,2 m) | Sturz nach 6 s | – |
| T3b ck6500 | kein Sturz (8,1 m) | Sturz nach 0,5 m | – |
| A10 | Sturz nach 4,4 m | Sturz nach 3,4 m | Sturz nach 1,9 m |

## Phase 6: CD2 Wahrnehmung (ab 23.11., läuft)

Das Vorgehen folgt der Vorlesung RL_v2: Policy (Höhenkarte + Propriozeption → Aktionen) und EDS (Kamera/LiDAR/IMU → Höhenkarte) werden getrennt trainiert, beide im 165-Punkte-Raster.

- **L3:** Lehrer ab A8 mit einer EDS-artigen, gestörten Höhenkarte in der Policy und der exakten Karte im Critic.
- **EDS:** Datensatz und Autoencoder/Decoder für Tiefe, LiDAR und Fusion.

Ergebnisse folgen.

### Kamera-Höhenkarte H0–H5 (01.12., Claas)

- **Frage:** Wie gut ist eine Höhenkarte aus der D435 vor der Brust (Vorgabe: eine Kamera) im Vergleich zum perfekten Raster von oben, und wo fehlen Daten?
- **Änderung:** neues Modul [`claas/heightmap/`](../claas/heightmap/README.md). Die Kamera wird als Strahlen eines RayCasters simuliert (keine RT-Kerne nötig). Dazu ein Fehlermodell (Rauschen ∝ z², fliegende Pixel, Ausfälle, Eigenverdeckung, Montage- und Lagefehler, Latenz, Odometrie-Drift) und ein Raster im Format von Katyas `k8_local_map` (2 cm, 71 × 21).
- **Start:** keine Policy-Änderung. Test mit Lehrer L1 (`model_9998.pt`) auf Treppen.
- **Ergebnis Selbsttest (CPU, synthetische Treppe):** ideal RMSE 1,8 cm (nur Stufenkanten), realistisch RMSE 3,4 cm bei 77 % Abdeckung. Den Bereich hinter `torso_link` sieht die Kamera nicht (nur über Persistenz).
- **Läufe** (Start L3, nur die Höhenkarte der Policy wird getauscht, Critic exakt; Kette `claas/heightmap/kette_hm.sh`):
  - H0: Isaac-Test der Karte (16 Roboter, Lehrer L1 auf Treppen)
  - H1: Eval ohne Update, L3 mit Karte exakt / EDS-artig / Kamera ideal / Kamera realistisch
  - H2: Training mit Kamera realistisch · H3: Kamera ideal · H4: doppelte Fehler · H5: H2 mit Seed 2
- **Ergebnis H0 (Isaac, Job 9590212):** Karte funktioniert. Ideal RMSE 0,9 cm, realistisch 3,2 cm, Bias < 1 mm, 0–1 m vor dem Rumpf 96–100 % gefüllt. 3 % der Pixel von Beinen/Armen verdeckt.
- **Ergebnis H1 (150 It. × 4096, keine Updates):** exakt 98,5 % time_out, EDS-artig 98,3 %, **Kamera ideal 0 %, Kamera realistisch 0 %** (Sturz nach 12–20 Schritten).
  - Ursache: Lücken der Kamera-Karte wurden mit −1 gefüllt. Für L3 heißt das „Boden 0,5 m über der Brust“. Direkt nach dem Reset ist die Karte leer, also sieht L3 überall eine Wand.
  - Folgen: H3 (Kamera ideal) ist daran kollabiert (Episoden 4 Schritte, abgebrochen). H2, H4, H5 haben sich nach einigen hundert Iterationen erholt (99 % time_out, Geländestufe 4,6–5,9), laufen aber noch mit alter Lage und altem Füllwert.
  - Fix: Lücken = Boden unter dem tieferen Fuß (Kinematik), Karte beim Reset sofort verwerfen.
- **STL der Halterung (01.12. abends):** Neigung 62,44° bestätigt. Tiefen-Ursprung auf der Mittellinie (y = 0) und **6,6 cm höher** als angenommen: (0,141, 0, 0,226) m im `torso_link`-Rahmen. Annahme: STL im Rahmen von `torso_link.STL`, daher +10 mm gegenüber unserem rev-1.0-Modell.
- **Kette 2** (`kette_hm2.sh`, STL-Lage + neuer Füllwert): H0b Test, H1b Eval Kamera ideal/realistisch, H6 = H2 neu, H7 = H3 neu, Video VH6.
- **Ergebnis Kette 2:**

  | Lauf | Karte der Policy | Training | time_out | Geländestufe |
  | --- | --- | --- | --- | --- |
  | H1 Exakt / Eds | exakt / EDS-artig | keins | 98,5 / 98,3 % | – |
  | H1b CamIdeal / CamReal | Kamera ideal / realistisch | keins | 94,1 / 93,5 % | – |
  | H2 / H5 | Kamera realistisch (alt) | 4000 It. | 98,2 / 98,4 % | 4,6 / 4,6 |
  | H4 | doppelte Fehler (alt) | 4000 It. | 98,1 % | 4,8 |
  | **H6** | Kamera realistisch, STL-Lage | 4000 It. | **99,0 %** | 4,5 |
  | **H7** | Kamera ideal, STL-Lage | 4000 It. | **99,3 %** | 4,4 |

  - H0b (Karte mit STL-Lage): ideal RMSE 0,9 cm, realistisch 3,4 cm. Kamera 1,02 m über Grund.
  - Ohne Nachtraining kostet die Kamera L3 etwa 5 Punkte; nach 4000 Iterationen ist der Abstand weg.
  - Videos (Treppe mittel): `runs/videos/hm_H2_9590218_StairsMid.mp4`, `runs/videos/hm_H6_9595958_StairsMid.mp4`.
- **Sim-to-Sim H6 (MuJoCo, 02.12.):** `claas/heightmap/hm_sim2sim.py`, Kamera-Strahlen per `mj_ray` (`mj_multiRay` liefert in MuJoCo 3.3.7 falsche Abstände; erste Treppenläufe damit ungültig). Sturz = Becken weniger als 0,35 m über dem tieferen Fuß oder stark gekippt.

  | Lauf | Job | Ergebnis | Karte gegen Wahrheit (Bias / RMSE) |
  |---|---|---|---|
  | eben, 30-s-Ablauf, realistisch | 9609265 | kein Sturz, 7,8 m, Befehle gut gefolgt | −2,2 / 2,3 cm |
  | Treppe 6×10 cm, ideal | 9609264 | kein Sturz, geradeaus 8,4 m, ganz hoch und wieder runter | 0,2 / 1,0 cm |
  | Treppe 6×10 cm, realistisch | 9609262 | hoch bis ca. 5. Stufe, dreht dabei bis 48° weg, **Sturz bei 15,8 s** | 0 / 5,0 cm (auf der Treppe 10–17 cm) |
  | Treppe 6×15 cm, realistisch | 9609263 | kein Sturz, kommt auf ca. 50 cm, dreht dann 100° weg und läuft an der Treppe entlang | −0,6 / 3,6 cm (auf der Treppe 15–19 cm) |

  - Mit idealer Kamera überträgt H6 auch auf der Treppe. Mit realistischen Fehlern ist die Karte auf den Stufen kaum verschoben (Bias ≈ 0), aber verrauscht (RMSE 10–19 cm, Stufenkanten verschmiert). Die Policy driftet dann seitlich weg.
  - **Fehlermodell geprüft (03.12.):** Roboter ohne Policy die Treppe hochgeschoben (`s2s_fehlerquellen.py`): Karte 2,5 cm RMSE auf 10-cm-Stufen, 3,2 cm auf 15 cm, ideal 1,4 cm. Also wie in Isaac. Die 10–19 cm oben entstehen erst, wenn der Roboter weggedreht ist und die Karte über der Seitenkante der nur 3 m breiten Treppe liegt (50-cm-Absatz). Zu Beginn der Drift lag der Kartenfehler bei 2 cm.
  - **Reihe v3 (Treppe 10 cm, je eine Fehlerquelle aus, Jobs 9620040–49):**

    | Lauf | Sturz | Gier max. | Ergebnis |
    |---|---|---|---|
    | Seed 0 (v2) | 15,8 s | 48° | an der Seitenkante gestürzt |
    | Seed 1 / 2 / 3 | nein | −23° / −9° / 29° | hoch und wieder runter, 7,1–8,4 m |
    | ohne Montagefehler | nein | 7° | sauber hoch und runter, 8,4 m |
    | ohne Skalenfehler | nein | 40° | oben stecken, 4,4 m |
    | ohne Odometrie / z-Versatz | nein | 7° / 10° | sauber, 8,6 / 8,3 m |
    | ohne IMU-Lage / fliegende Pixel | nein | 29° / 29° | oben stecken, 5,9 / 5,7 m |
    | Treppe 6 m breit | nein | 56° | oben stecken, 4,8 m |

  - Montage- und Skalenfehler ändern den Zufallsstrom nicht (werden immer gezogen). Ohne Montagefehler ist die Drift weg, ohne Skalenfehler bleibt sie. Odometrie, z-Versatz, Lage und fliegende Pixel ändern beim Abschalten den Zufallsstrom und sind deshalb nicht eindeutig. **Befund:** Der pro Episode gezogene Montagefehler der Kamera (bis ca. 2°, 1 cm) lässt H6 auf der Treppe langsam wegdrehen (Richtung je nach Seed). Sturz nur, wenn es dabei über die Seitenkante geht.
  - **Gegenprobe v4 mit Kurshalten** wie ein Bediener (`S2S_HEADING=1`: bei Befehl Drehen = 0 wird wz = −1 · Gier gegeben, höchstens 0,5 rad/s; Reihe `s2s_hm_v4.sh`, Jobs 9620330–35, alle Fehler an): **6 von 6 ohne Sturz, jeweils ganz hoch und wieder runter.** 10 cm, Seeds 0–3: Gier höchstens 4°, 8,2–8,4 m, Karte 1,6–2,5 cm RMSE. 15 cm, Seeds 0–1: Gier höchstens 14° (kurz an den Kanten), 7,7–8,1 m, Karte 2,8–3,0 cm.
  - **Fazit:** H6 mit realistischer Kamera überträgt nach MuJoCo, auch auf 15-cm-Treppen. Die Drift durch den Montagefehler ist langsam und lässt sich mit Kurskorrektur (Joystick oder Kursregler) ausgleichen. Auf dem echten Roboter die Kamera-Lage kalibrieren und einen Kursregler vorsehen.
- **H8 (03.12.): H6 mit stärkerem Kamera-Fehlermodell weitertrainiert.** `HM_ERR_PROFIL=robust`: Montagefehler 2 cm / 3° (statt 1 cm / 1°), IMU-Lage 0,6°, 2 Bilder Latenz, sonst wie H6. 3000 It. ab H6 (`model_23994.pt`), Job 9622511, Video 9622512 (`runs/videos/hm_H8_9622511_StairsMid.mp4`). Training: time_out 98,7 %, Geländestufe 4,5 (H6: 99,0 % / 4,5).
  - **MuJoCo ohne Kurskorrektur** (`s2s_hm_v5.sh`, Fehlermodell realistisch wie H6, Treppe 6 Stufen, Seeds 0–3; H6 Jobs 9622514–21, H8 Jobs 9627459–66):

    | Treppe | Policy | ganz oben | Gier max. | Sturz |
    |---|---|---|---|---|
    | 10 cm | H6 | 4/4 | 98 / 22 / 13 / 31° | 0/4 |
    | 10 cm | H8 | 4/4 | 90 / 15 / 15 / 9° | 1/4 (Seed 0 bei 15 s, nach 90° Drehung) |
    | 15 cm | H6 | **0/4** | 100 / 75 / 159 / 85° | 0/4 |
    | 15 cm | H8 | **4/4** | 30 / 15 / 12 / 34° | 0/4 |

  - H8 dreht deutlich weniger weg und schafft die 15-cm-Treppe ohne Kurskorrektur in allen 4 Fahrten (H6: keine). Seed 0 (ungünstigster Montagefehler) dreht bei 10 cm weiter weg; H8 stürzt dort, H6 nicht. Ein Kursregler bleibt sinnvoll.

### P1: Critic mit privilegierten Infos (01.12., Claas)

- **Frage:** Lernt der Lehrer besser, wenn der Critic zusätzlich Reibung, Masse und Fuß-Kontaktkräfte sieht (Vorlesung RL_v2, Folie 12)?
- **Änderung (eine Variable):** nur die Critic-Beobachtung von L3 wächst um 9 Werte: Haftreibung je Fuß, Zusatzmasse, Kontaktkraft je Fuß (x, y, z). Policy, Rewards, Gelände und DR wie L3. Code: [`claas/critic_privilegiert/`](../claas/critic_privilegiert/README.md).
- **Start:** L3 (`model_19995.pt`). Actor wird 1:1 geladen. Die neuen Critic-Eingänge werden mit Gewicht 0 angehängt, der Critic startet also mit der L3-Wertfunktion.
- **Lauf:** Smoke-Test 9599212 (Laden geprüft: `critic.0.weight (512, 570) -> (512, 579)`), Training 9599213 (4000 It., 4,2 h auf phdgpu), Videos 9599214 (`runs/videos/p1_9599213_{StairsEasy,StairsMid,FlatPush}.mp4`).
- **Ergebnis** (Mittel der letzten 100 Iterationen, beide auf Maximalstufe von DR und Befehlen):

  | Kennzahl | L3 (It. 19995) | P1 (It. 23994) |
  | --- | --- | --- |
  | Sturzrate | 0,90 % | 0,71 % |
  | Geschw.-Fehler [m/s] | 0,352 | 0,348 |
  | Dreh-Fehler [rad/s] | 1,06 | 1,03 |
  | Geländestufe | 4,47 | 4,49 |
  | Value Loss | 0,026 | 0,023 |

  Die frühe Phase ist nicht vergleichbar: L3 startete ab A8 (ohne Treppenerfahrung), P1 ab dem fertigen L3.
- **Schluss:** Kein belastbarer Gewinn. Alle Unterschiede liegen unter der Schwelle von ~0,5 % Sturzrate bzw. ~0,05 m/s (ein Seed). Außerdem hatte P1 4000 Iterationen mehr. Die Wertfunktion war mit der exakten Höhenkarte offenbar schon gut genug. Reibung, Masse und Kontaktkräfte verbessern sie nur wenig (Value Loss −10 %). Für den Schüler ändert sich nichts, weil die Policy gleich bleibt. **Empfehlung:** L3 bleibt die Wahrnehmungs-Referenz. Ein privilegierter Critic lohnt sich eher bei stärkerer DR (z. B. Reibung < 0,3 wie bei A11), da dort die Reibung mehr erklärt.

### M0: Fußplatzierung messen (02.12., Claas)

- **Frage:** Wo setzen L3 und L1 auf Treppen heute die Füße hin, bevor wir Rewards für mittiges und flaches Aufsetzen testen? Plan und Ideen: [IDEEN_FUSSPLATZIERUNG.md](IDEEN_FUSSPLATZIERUNG.md).
- **Änderung:** keine Policy-Änderung, nur Auswertung. Messgelände mit 24 Treppen: auf/ab × Stufenhöhe 8/12/15/18 cm × Stufentiefe 26/30/35 cm. vx 0,5 m/s, Curriculum, Schubsen und Gain-DR aus. Code: [`claas/treppe_fussplatzierung/`](../claas/treppe_fussplatzierung/README.md).
- **Lauf:** Kurztest 9599154 (L3, 10 s), voll 9604502 (L3 und L1, 96 Roboter, 120 s, 10 min). Je Treppe 24 Episoden. Ergebnisse: `runs/claas/treppe_fussplatzierung/9604502/m0_{L3,L1}.json`.
- **Ergebnis L3** (Mittel über die Stufentiefen):

  | Richtung, Höhe | Erfolg (≥ 6 Stufen) | Randüberstand | mit Schuh | Mittenabw. | Anstöße/m | Neigung |
  | --- | --- | --- | --- | --- | --- | --- |
  | auf 8 cm | 100 % | 6,7 % | 9,5 % | 6,8 cm | 2,3 | 2,9° |
  | auf 12 cm | 97 % | 14,1 % | 17,9 % | 6,7 cm | 2,8 | 5,0° |
  | auf 15 cm | 67 % | 15,6 % | 19,6 % | 6,8 cm | 2,6 | 5,3° |
  | auf 18 cm | 3 % | 16,0 % | 20,1 % | 6,3 cm | 2,3 | 5,4° |
  | ab 8 cm | 100 % | 12,4 % | 19,1 % | 9,2 cm | 0,1 | 7,3° |
  | ab 12 cm | 100 % | 17,1 % | 25,7 % | 9,0 cm | 0,1 | 8,3° |
  | ab 15 cm | 100 % | 19,3 % | 28,5 % | 8,9 cm | 0,2 | 9,2° |
  | ab 18 cm | 100 % | 20,7 % | 30,3 % | 8,3 cm | 0,4 | 10,0° |

  Randüberstand = Anteil der 9 Sohlenpunkte ohne Stütze (Boden > 1,5 cm tiefer) bei Kontakt. „Mit Schuh“ = derselbe Wert für den Umriss des Kinderschuhs Gr. 35, rein geometrisch.
- **Schluss:**
  - **Keine Stürze** in allen 24 Treppen bei L3 und L1 (alle Episoden enden mit time_out). Der Engpass beim Aufstieg ist nicht Sturz, sondern Vorankommen: Ab 15 cm bleibt L3 oft stehen, bei 18 cm schafft es fast nie 6 Stufen.
  - **Der Fuß steht nicht mittig.** Die Sohlenmitte liegt im Mittel 6–7 cm (auf) bzw. 8–10 cm (ab) neben der Trittmitte. Der Spielraum bei voller Auflage ist nur ±4,6 cm (30 cm Stufe). Ein Ziel für R1/R2 gibt es also.
  - **Abstieg ist das größere Problem für die Platzierung:** bis 21 % der Sohle (mit Schuh 30 %) hängt über der Kante, Fußneigung 7–10°. Beim Aufstieg gibt es dafür mehr Anstöße (2–3 pro Meter, ab nur 0,1–0,4).
  - Tiefe Stufen (35 cm) helfen etwas: weniger Randüberstand (auf 11,5 statt 15,0 %, ab 15,1 statt 18,8 %).
  - Der Schuh erhöht den Randüberstand um 3–4 Punkte (auf) und 7–10 Punkte (ab), wie erwartet vor allem durch die längere Ferse beim Abstieg.
  - **Auffällig, noch ungeklärt:** L1 schafft beim Aufstieg auf keiner Höhe 6 Stufen (0 %), abwärts überall 100 %, ohne Stürze. Bei 15–18 cm hat L1 kaum Randüberstand und Anstöße, bleibt also wohl vor der ersten Stufe stehen. Vor einem Vergleich L1 gegen L3 per Video prüfen.
- **Nächster Schritt laut Plan:** R1 (Strafe für Sohlenpunkte ohne Stütze) ab L3. M0 ist die Vergleichsbasis.

### R1: Strafe für Sohlenpunkte ohne Stütze (02./03.12., Claas)

- **Frage:** Setzt L3 den Fuß sauberer auf die Stufe, wenn Sohlenpunkte ohne Stütze bestraft werden?
- **Änderung (eine Variable):** neuer Reward-Term `sohle_ohne_stuetze`, Gewicht −1,0. Er misst je Fuß mit Kontakt den Anteil der 9 Sohlenpunkte, unter denen der Boden mehr als 1,5 cm tiefer liegt. Das ist dieselbe Definition wie der Randüberstand in M0. Code: [`claas/treppe_fussplatzierung/r1_cfg.py`](../claas/treppe_fussplatzierung/r1_cfg.py).
- **Start:** L3 (`model_19995.pt`), 4000 Iterationen, 4096 Roboter, 3:49 h. Jobs: Smoke 9609394, Training 9609395, M0 9609397, Video 9620014 (der erste Videojob 9609396 brach mit NODE_FAIL ab).
- **Training** (Mittel der letzten 100 Iterationen):

  | Kennzahl | L3 (It. 19995) | R1 (It. 23994) |
  | --- | --- | --- |
  | Sturzrate | 0,90 % | 0,91 % |
  | Geschw.-Fehler [m/s] | 0,352 | 0,352 |
  | Dreh-Fehler [rad/s] | 1,06 | 1,08 |
  | Geländestufe | 4,47 | 4,50 |
  | `sohle_ohne_stuetze` (je Schritt, gewichtet) | – | −0,12 am Anfang → −0,08 |

- **M0 auf R1 gegen M0 auf L3** (Mittel über die Stufentiefen):

  | Richtung, Höhe | Erfolg L3 → R1 | Randüberstand L3 → R1 | mit Schuh L3 → R1 | Mittenabw. L3 → R1 | Neigung L3 → R1 | Anstöße/m L3 → R1 |
  | --- | --- | --- | --- | --- | --- | --- |
  | auf 8 cm | 100 → 100 % | 6,7 → 5,4 % | 9,5 → 7,0 % | 6,8 → 6,5 cm | 2,9 → 2,3° | 2,3 → 2,4 |
  | auf 12 cm | 97 → 99 % | 14,1 → 7,3 % | 17,9 → 9,3 % | 6,7 → 6,5 cm | 5,0 → 2,8° | 2,8 → 3,1 |
  | auf 15 cm | 67 → 42 % | 15,6 → 8,1 % | 19,6 → 10,1 % | 6,8 → 6,4 cm | 5,3 → 2,9° | 2,6 → 3,3 |
  | auf 18 cm | 3 → 0 % | 16,0 → 9,1 % | 20,1 → 11,1 % | 6,3 → 6,0 cm | 5,4 → 3,1° | 2,3 → 3,4 |
  | ab 8 cm | 100 → 100 % | 12,4 → 7,8 % | 19,1 → 14,4 % | 9,2 → 8,2 cm | 7,3 → 7,7° | 0,1 → 0,1 |
  | ab 12 cm | 100 → 100 % | 17,1 → 14,3 % | 25,7 → 22,3 % | 9,0 → 7,7 cm | 8,3 → 8,7° | 0,1 → 0,4 |
  | ab 15 cm | 100 → 100 % | 19,3 → 15,6 % | 28,5 → 23,4 % | 8,9 → 7,6 cm | 9,2 → 9,7° | 0,2 → 0,6 |
  | ab 18 cm | 100 → 90 % | 20,7 → 17,3 % | 30,3 → 25,1 % | 8,3 → 7,6 cm | 10,0 → 9,2° | 0,4 → 0,7 |

  Weiter keine Stürze in M0. Die Aufsetzkraft steigt von 1,3 auf 1,5–1,6 Gewichtskräfte.
- **Schluss:**
  - **R1 wirkt auf die Platzierung.** Beim Aufstieg halbiert sich der Randüberstand fast (13,1 → 7,5 %, mit Schuh 16,8 → 9,4 %), der Fuß liegt flacher (4,7 → 2,8°). Beim Abstieg sinkt er um ein Fünftel (17,4 → 13,7 %, mit Schuh 25,9 → 21,3 %). Die Mittenabweichung wird nur wenig kleiner (ab 8,9 → 7,8 cm).
  - **Preis:** Bei 15 cm kommt R1 seltener 6 Stufen hoch (67 → 42 %), bei 18 cm abwärts bleibt es manchmal stehen (100 → 90 %). Etwas mehr Anstöße und härteres Aufsetzen. Die Trainingskennzahlen (Sturzrate, Tracking, Geländestufe) bleiben gleich.
  - Ein Seed. L3 hätte in 4000 weiteren Iterationen auch ohne R1 weitergelernt. Der Effekt beim Randüberstand ist aber groß genug, dass ein Kontrolllauf nur bei Bedarf nötig ist.
  - **Empfehlung:** R1 als neuen Startpunkt für R4 (Anstoßen) nehmen. R4 zielt genau auf die gestiegenen Anstöße und das Hängenbleiben an der Setzstufe.

### R4: Strafe fürs Anstoßen (03.12., Claas)

- **Frage:** Stößt die Policy beim Aufstieg seltener an der Setzstufe an und kommt sie dadurch bei 15–18 cm öfter hoch?
- **Änderung (eine Variable gegenüber R1):** neuer Reward-Term `fuss_anstossen`, Gewicht −1,0. Er zählt je Schritt die Füße, deren waagerechte Kontaktkraft mehr als doppelt so groß ist wie die senkrechte und über 20 N liegt (wie `feet_stumble` in legged_gym und wie die Kennzahl „Anstöße“ in M0). Code: [`claas/treppe_fussplatzierung/r4_cfg.py`](../claas/treppe_fussplatzierung/r4_cfg.py).
- **Start:** R1 (Job 9609395, `model_23994.pt`), 4000 Iterationen, 4096 Roboter, 4:07 h. Jobs: Smoke 9620029, Training 9620030, Video 9620031, M0 9620032. Videos: `runs/videos/r4_9620030_{StairsEasy,StairsMid,FlatPush}.mp4`.
- **Training** (Mittel der letzten 100 Iterationen):

  | Kennzahl | R1 | R4 |
  | --- | --- | --- |
  | Sturzrate (bad_orientation + base_height) | 1,0 % | 1,4 % |
  | Geschw.-Fehler [m/s] | 0,349 | 0,359 |
  | Dreh-Fehler [rad/s] | 1,08 | 1,08 |
  | Geländestufe | 4,50 | 4,49 |
  | `sohle_ohne_stuetze` (gewichtet) | −0,08 | −0,09 |
  | `fuss_anstossen` (gewichtet) | – | −0,012 |

- **M0 auf R4 gegen M0 auf R1** (Mittel über die Stufentiefen):

  | Richtung, Höhe | Erfolg R1 → R4 | Randüberstand | mit Schuh | Anstöße/m | Schuh-Anstöße/m | Neigung | Aufsetzkraft |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | auf 8 cm | 100 → 100 % | 5,4 → 8,4 % | 7,0 → 11,4 % | 2,4 → 2,0 | 2,7 → 2,5 | 2,3 → 4,2° | 1,35 → 1,42 |
  | auf 12 cm | 99 → 68 % | 7,3 → 8,8 % | 9,3 → 10,8 % | 3,1 → 1,8 | 2,9 → 2,0 | 2,8 → 3,5° | 1,53 → 1,47 |
  | auf 15 cm | 42 → 3 % | 8,1 → 8,1 % | 10,1 → 10,1 % | 3,3 → 1,6 | 2,8 → 1,8 | 2,9 → 3,2° | 1,63 → 1,46 |
  | auf 18 cm | 0 → 1 % | 9,1 → 8,4 % | 11,1 → 10,7 % | 3,4 → 1,9 | 3,5 → 2,3 | 3,1 → 3,0° | 1,64 → 1,55 |
  | ab 8 cm | 100 → 100 % | 7,8 → 8,0 % | 14,4 → 13,9 % | 0,1 → 0,1 | 0,0 → 0,0 | 7,7 → 7,8° | 1,41 → 1,40 |
  | ab 12 cm | 100 → 100 % | 14,3 → 12,9 % | 22,3 → 19,8 % | 0,4 → 0,1 | 0,3 → 0,0 | 8,7 → 9,2° | 1,56 → 1,55 |
  | ab 15 cm | 100 → 100 % | 15,6 → 13,7 % | 23,4 → 20,3 % | 0,6 → 0,3 | 0,3 → 0,2 | 9,7 → 9,6° | 1,61 → 1,60 |
  | ab 18 cm | 90 → 100 % | 17,3 → 18,5 % | 25,1 → 26,8 % | 0,7 → 0,5 | 0,2 → 0,3 | 9,2 → 10,9° | 1,63 → 1,70 |

  Keine Stürze in M0.
- **Schluss:**
  - **R4 senkt die Anstöße beim Aufstieg um 40 %** (3,0 → 1,8 je Meter), der Fuß setzt etwas weicher auf. Beim Abstieg halbieren sich die Anstöße, und bei 18 cm ab kommt R4 wieder immer runter (90 → 100 %).
  - **Aber R4 kommt beim Aufstieg schlechter hoch:** 12 cm 99 → 68 %, 15 cm 42 → 3 %. Vermutung: Die Strafe trifft auch den gewollten Kontakt mit der Setzstufe beim Hochsteigen (Fußspitze drückt waagerecht gegen die Stufe). Die Policy vermeidet das, indem sie zögert, statt den Fuß höher zu heben. Bei Video und Kennzahlen prüfen, ob sie vor der Stufe stehen bleibt.
  - Der Randüberstand beim Aufstieg bei 8–12 cm wird wieder etwas größer (5,4 → 8,4 % bei 8 cm), beim Abstieg bleibt er gleich. Die Sturzrate im Training steigt leicht (1,0 → 1,4 %).
  - Ein Seed.
  - **Empfehlung:** R4 nicht als Startpunkt nehmen, **R1 bleibt Basis.** Das Anstoßen besser über die Fußhöhe vor der Stufe angehen (Idee R5: Fußfreiheit relativ zum höchsten Boden vor der Fußspitze) statt über die Kontaktkraft.

### S1: Robotermodell mit Schuh (08.12., Claas)

- **Frage:** Ändert sich das Laufen auf Treppen, wenn die Simulation den Schuh des echten G1 kennt (Kinder-Turnschuh Gr. 35)? Bisher rechnete jede Policy mit dem nackten, starren Fuß.
- **Änderung (eine Variable gegenüber L3: der Schuh):**
  - Kollisionsform jedes Fußes: 4 Quader nach dem Schuh-Umriss statt 4 kleiner Kugeln. Länge 23,9 cm (9,7 cm hinter, 14,2 cm vor dem Knöchel), Breite Ferse/Mitte/Ballen 7,2/8,0/9,8 cm, Sohle Ferse 2,1 cm, Ballen 1,6 cm, Spitze 1 cm aufgebogen.
  - Fußmasse +0,22 kg je Seite (Annahme, nicht gewogen).
  - Folgeanpassung, damit die Haltung wie bei L3 bleibt: Starthöhe und `base_height`-Ziel + 1,85 cm (mittlere Sohlendicke).
  - Code: [`claas/schuh_s1/`](../claas/schuh_s1/README.md). Eigene URDF-Kopie, wird auf dem Cluster aus der Original-URDF erzeugt.
- **Tasks:** Training `Unitree-G1-Claas-23-S1-Schuh` (ab L3 `model_19995.pt`, 4000 It.), Videos mit Schuh `Unitree-G1-Claas-23-S1-Schuh-Play-*`. Vorbereitet: `Unitree-G1-Claas-23-S1R1-Schuh-Stuetze` (R1-Reward mit Sohlenpunkten des Schuhs).
- **Start:** `NUR_SMOKE=1 bash claas/schuh_s1/kette_s1.sh` (Kurztest), danach `bash claas/schuh_s1/kette_s1.sh`.
- **Stand:** Code fertig, Kurztest auf dem Cluster steht noch aus.

---

## Phase 7: Erster Realtest auf dem G1 (08.12., Claas)

### R0: A11 blind am echten Roboter, Steuerung per Tastatur vom Windows-PC

- **Frage:** Läuft der Hauptkandidat A11 ohne Anpassung auf dem echten G1 (Sim-to-Real)?
- **Aufbau:** Windows-Laptop per Ethernet (DDS) am Roboter, Policy läuft auf dem PC (`g1_sim2real/g23_real_keyboard_win.py`, Setup nach der Anleitung `G1_Windows_Setup` im Obsidian-Vault). Policy `A11_glatt/policy.onnx` (sha256 `d9bb2af6…0784`, Eingang 390 = 78 Werte × Historie 5, Ausgang 23 Aktionen). LowState 1048 Hz. Roboter am Kran, Debug-Modus, Fernbedienung L2+B als Not-Aus. Befehlsgrenzen des Skripts (Standard): vx 0,3 / rückwärts 0,2 / vy 0,2 m/s, **wz 0,3 rad/s**.
- **Ergebnis (Beobachtung Claas):**
  - Gehen mit W/A/S/D **funktioniert**.
  - Beim Ausgleichen (Stand, Abfangen) **kippt er immer leicht nach hinten**.
  - **Drehen (Q/E) geht nicht:** Er dreht nur die Hüfte ein, ohne mit den Füßen nachzusetzen.
  - Die **Füße stehen relativ nah beieinander**.
  - **Wegtreten** (Ausfallschritt bei Störung) klappt gut.

**Log-Auswertung** (`real_logs/real_20261208_142050.npz` auf Claas' PC, 280,7 s im Zustand RUN, davon 217 s Stand, 41 s Gehen, 28 s Drehen; ein Not-Aus nur zum Beenden):

| Größe | Ausgangsstellung | Stand (Mittel) | Gehen / Drehen |
| --- | --- | --- | --- |
| hip_pitch L/R [rad] | −0,10 | −0,47 / −0,46 | praktisch gleich |
| knee L/R [rad] | +0,30 | +0,76 / +0,74 | praktisch gleich |
| ankle_pitch L/R [rad] | −0,20 | −0,32 / −0,31 | praktisch gleich |
| Fußabstand seitlich (Knöchel, FK) [m] | 0,237 | 0,221 (0,125–0,371) | 0,229 / 0,226 |
| Neigung (Betrag aus grav_z) | – | 3,0° (max. 11,8°) | 2,8° / 2,5° |
| hip_yaw / waist_yaw bei Q/E | – | – | Schwankung nur 0,06–0,09 / 0,07 rad |

- **Hauptbefund: A11 steht dauerhaft in tiefer Hocke.** Knie +0,45 rad, Hüfte −0,36 rad, Knöchel −0,12 rad gegenüber der Ausgangsstellung. Eine tiefe Hocke mit gebeugter Hüfte verlagert das Becken nach hinten und passt zum beobachteten Kippen nach hinten.
- **Fußabstand** ist nur ~1,5 cm enger als in der Ausgangsstellung. Dass die Füße „nah“ wirken, liegt eher an der Hocke als an einer zu schmalen Spur.
- **Drehen:** Kaum Gierbewegung in Hüft- und Taillengelenken bei wz ≤ 0,3 rad/s.
- **Lücke im Log:** Nur grav_z wird geloggt, die Richtung (vorne/hinten) ist nicht bestimmbar. Für den nächsten Test Quaternion bzw. projizierte Gravitation (x, y) mitloggen.

**Einordnung und mögliche Ursachen**

| Beobachtung | Mögliche Ursachen | Nächster Schritt |
| --- | --- | --- |
| Drehen nur über die Hüfte | (1) Skript begrenzt auf **wz = 0,3 rad/s**, trainiert wurde bis 1,0. Bei kleinem Befehl reicht dem Netz die Gelenkverdrehung, es setzt keinen Schritt. (2) Drehen war schon in der Sim die Schwäche von A11 (Dreh-Fehler ≈ 1,05 rad/s, Phase 5; MuJoCo 0,72 bei 0,8 befohlen). (3) Reibung der Schuhe am Boden höher als in der Sim (μ 0,1–0,9), Füße bleiben „kleben“. | Am Kran mit `--wz 0.6`, dann `0.8` testen. Im Log `wz` (Gyro) gegen Befehl auftragen. Falls weiter schwach: Drehen im Training stärker gewichten (`track_ang_vel_z`) bzw. A5 als Vergleich (dreht besser). |
| Leichtes Kippen nach hinten | (0) **Tiefe Hocke** (siehe Log): Becken sitzt hinten, Knöchel kaum nachgeführt. Offen ist, ob A11 in der Sim genauso tief steht (MuJoCo-/Isaac-Log vergleichen) oder ob erst am echten Roboter (niedrigere effektive Steifigkeit, Schuhe, Masse) die Hocke entsteht. (1) **Schuhe** nicht in der Sim: Ferse ragt ~3,7 cm weiter nach hinten, Sohle 1,6–2,1 cm, ~0,22 kg je Fuß (siehe Wissen/Hardware Schuhe am G1) verschieben Stützfläche und Knöchel-Hebel. (2) Masse/Schwerpunkt des echten Rumpfs (Kabel, Akku) weicht vom URDF ab. (3) Kleiner IMU-Montagefehler oder Offset der Knöchel-Pitch-Gelenke. (4) Motorstärke/kp am echten Roboter niedriger als in der Sim. | Aus dem Log mittleren Pitch (projizierte Gravitation x) im Stand und Knöchel-Pitch gegen `default_joint_pos` vergleichen. Kurztest barfuß gegen mit Schuhen. Im Training Schwerpunkt-DR (z. B. ±3 cm in x) und Schuhgeometrie/-masse ergänzen. |
| Füße nah beieinander | Laut Log nur 1,5 cm enger als die Ausgangsstellung, der Eindruck kommt vermutlich von der Hocke. Sonst: `default_joint_pos` hat Hüft-Roll 0, die Policy lernt eine schmale Spur, weil kein Reward die Spurbreite fordert. In der Sim fällt das ohne Schuhe weniger auf; die breitere Schuhsohle (9,8 cm Ballen) macht Kollisionen der Füße wahrscheinlicher. | Fußabstand im Log per Vorwärtskinematik messen und mit der Sim vergleichen. Falls zu schmal: Reward für Mindestabstand der Füße (z. B. `feet_distance` ≥ 0,2 m) oder Hüft-Roll-Ausgangsstellung leicht nach außen. |
| Wegtreten gut | Push-DR und A8-Basis (uneben) wirken wie gewünscht. | Beibehalten. |

**Technischer Befund (Setup):** Unter Windows hat das Unitree-SDK ohne Adapternamen die `CYCLONEDDS_URI` der Skripte ignoriert und auf einem Laptop mit mehreren Adaptern (WLAN, Tailscale, Hyper-V, VirtualBox) den falschen gewählt: 0 Hz Empfang. In `check_state.py` und `g23_real_keyboard_win.py` behoben (Konfiguration direkt über `unitree_sdk2py.core.channel.ChannelConfigAutoDetermine` setzen): vorher 0 Hz, danach 1048 Hz. Außerdem blockiert Windows Smart App Control neuere mujoco-Versionen, `mujoco==3.3.7` läuft.

**Schluss:** A11 überträgt sich grundsätzlich (Gehen und Abfangen gehen), steht aber in deutlich tieferer Hocke als in der Ausgangsstellung. Nächste Schritte: (1) Gelenkwinkel im Stand in MuJoCo/Isaac mit dem Realtest vergleichen, um Sim-Eigenschaft und Sim-to-Real-Lücke zu trennen. (2) Drehen mit `--wz 0.6/0.8` am Kran. (3) Quaternion mitloggen. (4) Falls die Hocke nur real auftritt: Schuhe und Schwerpunkt-DR im Training ergänzen, ggf. Reward für Beckenhöhe (vgl. ToDo K3 Natural Posture).

## Stand der Empfehlung (01.12., Auswertung A11 vom 24.11.)

Es gibt zwei Referenzen (Maßstab), je nach Aufgabe. Übersicht als Explosionsansicht: Notion-Seite „Referenz-Policies (Maßstab)“ im Teamspace RobotChallenge.

1. **Realtest-Hauptkandidat (blind): A11** = A8 + Reibung 0,1–0,9. In jedem Robustheitsszenario besser als A8, auf glattem Boden 4-mal, kombiniert fast 7-mal weniger Stürze. Dreht in MuJoCo ausreichend (0,72 rad/s bei 0,8 befohlen). Deploy-Paket `claas/deploy/A11_glatt/`.
2. **Reihenfolge im Realtest: A11 → A8 → A5** (A5 bzw. A5s2 als Rückfall).
3. Glatter Boden (μ < 0,3) bleibt die schwächste Stelle (A11: 9,6 % Stürze). Für den ersten Test trotzdem Teppich oder Gummimatte verwenden.
4. **Treppen über 5 cm nur mit Wahrnehmung. Referenz dafür ist L3** (Lehrer mit EDS-Höhenkarte, 0,94 % Stürze bei Geländestufe 4,45). Die Kamera-Läufe H2–H7 starten von L3. L4 (L3 + Vorankommen) läuft, Ergebnis steht noch aus.
5. Nicht verwenden: A7/A7b/A7c (Drehen), T4 und A10 (Sturzrate), A9 (Ziel verfehlt).

## Offene Punkte

- Fußplatzierung auf Treppen (CD2): M0, R1 und R4 fertig (siehe oben). R1 bleibt Basis; R4 kostet zu viel Aufstieg. Als Nächstes R5 (Fußfreiheit vor der Stufe) ab R1 oder O1. Plan: [IDEEN_FUSSPLATZIERUNG.md](IDEEN_FUSSPLATZIERUNG.md).
- L1 kommt in M0 beim Aufstieg keine 6 Stufen hoch: per Video prüfen.
- ONNX-gegen-TorchScript-Vergleich der Deploy-Pakete (im Container fehlt `onnxruntime`).
- Mehr Seeds für A11 und A8 (bisher je nur einer).
- Realtest R0 (08.12.): tiefe Hocke real vs. Sim klären, Drehen mit `--wz 0.6/0.8` prüfen, Quaternion loggen, Schuhe in der Sim abbilden.
- Gleichverteilung der Reibung ersetzen, z. B. 30 % der Roboter fest auf μ < 0,3, statt nur den Bereich zu erweitern (Lehre aus A9).
- Raster der Höhenkarte (L3/EDS) mit dem Betreuer abgleichen.
