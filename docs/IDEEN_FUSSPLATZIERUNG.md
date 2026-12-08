# Ideen: Fußplatzierung auf Treppen (G1 23 DoF, Kamera-Heightmap)

Stand: 01.12.2026 · Status: **geplant, noch kein Lauf gestartet** · Ziel: CD2 (12.01.2027)

Dieses Dokument sammelt testbare Ideen, damit die Policy den Fuß auf Treppen mittig und flach aufsetzt. Jede Idee ist ein eigener Lauf mit genau einer Änderung. Ergebnisse kommen später in [EXPERIMENTE.md](EXPERIMENTE.md) und in Notion „Experimente“.

## Kurzfassung

- Zuerst messen, wo L3 den Fuß heute hinsetzt (M0, nur Auswertung).
- Dann zuerst **R1** (Reward für tragende Sohlenfläche) und **O1** (feineres Höhenraster vor den Füßen).
- Aufsetzen mit dem Ballen wie beim Menschen nur als kurze Aufsetzphase beim **Abstieg** (B1), nicht zum Stehen.

## Ausgangslage

- **Wahrnehmung entscheidet:** L1/L2 mit exakter Karte: 0,4–0,7 % Stürze auf Stufe 4–5. Blind: 13–15 %. Blind sind Stufen über ~5–8 cm nicht lösbar (T4, A10).
- **L3** (ab A8, EDS-artige Karte mit 2,5 cm Rauschen und 2 cm Drift): Show-Treppe mittel ohne Sturz, aber 6,3 m statt 8,1 m Strecke (exakte Karte).
- **Fußplatzierung wird bisher nicht belohnt.** Es gibt nur `feet_clearance` (bodenrelativ), `feet_slide` und `gait`. Bei 8 cm stoßen die Fußspitzen teils an die Kanten (Notion, K1).
- **Katyas K8** (`katya/k8_*.py`) ist schon hierarchisch: Planer mit voller Sohlenauflage und 2 cm Rand (`k8_footstep_planner_v3`), Zustandsautomat PREPARE → SWING → STABILIZE (`k8_step_controller`), 24 Zielwerte als Beobachtung (`step_observation`), Rewards `trajectory_cost`, `support_cost`, `orientation_cost`, `stance_loss`. Auf Treppen vx ≤ 0,25 m/s, `gait` aus.

## Was „mittig und flach“ konkret heißt

Auf einer 30-cm-Stufe hat die Sohle nur **±4,6 cm** Spielraum. Das Höhenraster der Policy ist gröber (7,1 cm bei L3, 10 cm bei L1/L2).

| Größe | Wert | Quelle |
| --- | --- | --- |
| Sohlenlänge | 20,8 cm (−6,0 … +13,5 cm um das Knöchelgelenk) | `k8_footstep_planner_v3`, Notion K1 |
| Sohlenmitte | 3,8 cm vor `ankle_roll_link` | `k8_support_state` |
| Stufentiefe im Training | fest 30 cm | `cpr/cd1_robust.py` |
| Spielraum bei voller Auflage, 30 cm | ±4,6 cm | gerechnet |
| Spielraum bei 26 cm Auftritt | ±2,6 cm | gerechnet |
| Kartenfehler L3 | 2,5 cm Rauschen + 2 cm Drift, gemessen 2,6 cm | `cpr/claas_g1_23dof_eds.py`, Notion L3 |
| Raster Policy L3 / Katyas Planerkarte | 7,1 cm / 2 cm | `claas_g1_23dof_eds.py`, `k8_local_map.py` |

**Ballen:** Menschen setzen beim Absteigen den Vorfuß zuerst auf. Der G1 hat kein Zehengelenk, und der Knöchel hat in der Simulation 25 Nm (PARAMETER.md). Mit dem ganzen Gewicht (grob 35 kg) etwa 10 cm vor dem Knöchel bräuchte er rund 34 Nm. Deshalb nur kurz beim Aufsetzen im Abstieg testen. Echte Knöchelmomente noch prüfen.

## Experimente

Start für alle Läufe: L3 mit L3-Rezept, 4000 Iterationen (~1,5 h H200). Neue Rewards sind privilegiert (echtes Gelände). Neue Beobachtungen kommen aus der gestörten Karte, später aus der Kamera-Heightmap (`claas/heightmap/`). Code im Ordner `claas/treppe_fussplatzierung/`, Configs erben von der L3-Config in `cpr/claas_g1_23dof_eds.py`. Katyas Dateien werden nur importiert.

### M0: Basis messen (kein Training)

L3 und L1 im Auswertemodus wie E0–E6, mit den neuen Kennzahlen unten. Skript: `claas/treppe_fussplatzierung/m0_fussplatzierung_messen.py`, Start siehe [README dort](../claas/treppe_fussplatzierung/README.md). Treppen 8/12/15/18 cm hoch, 26/30/35 cm tief, auf und ab getrennt.

### Rewards

| ID | Einzige Änderung | Hypothese | Umsetzung | Hauptkennzahl |
| --- | --- | --- | --- | --- |
| R1 | Strafe für Sohlenpunkte ohne Stütze bei Kontakt (9 Sohlenpunkte aus K1, Boden > 1,5 cm tiefer), Gewicht −1,0 | Weniger Abrutschen an der Kante, weniger Stürze ab Stufe 6 | Raycast an den Sohlenpunkten wie `k7_stair_rewards.plan_step` | Randüberstand, Sturzrate Stufe 6–9 |
| R2 | Mittigkeit beim Aufsetzen: exp(−d²/σ²), d = Sohlenmitte zu Trittmitte, σ = 5 cm | Mehr Sicherheitsabstand zum Kartenfehler, kostet evtl. Tempo | Trittmitte aus `k8_terrain_analysis.detect_edges` auf exakter Karte | Mittenabweichung, `error_vel_xy` |
| R3 | Flach aufsetzen: Strafe (1 − n_z) der Sohlennormale bei Kontakt, Gewicht −0,5 | Mehr Auflagefläche, weniger Kippen | Wie Katyas `orientation_cost`, aber für den Standfuß | Fußneigung, Sturzrate |
| R4 | Anstoßen: waagerechte Fußkraft > 2 × senkrechte (wie `feet_stumble` in legged_gym), Gewicht −1,0 | Behebt Anstoßen der Fußspitzen bei 8 cm | Kontaktsensor `ankle_roll` | Anstöße pro Meter |
| R5 | Fußfreiheit relativ zum höchsten Boden bis 10 cm vor der Fußspitze | Fuß hebt vor der Setzstufe früher an | Variante von `foot_clearance_reward_rel` | Anstöße pro Meter, Terrain-Level |
| B1 | Nur Abstieg: Spitze beim ersten Kontakt 5–15° nach unten, nach 0,1 s flach | Weicheres Aufsetzen; Risiko mehr Stürze | Aufsetzwinkel aus `body_link_quat_w` | Aufsetzkraft-Spitze, Sturzrate abwärts |

### Beobachtungen

| ID | Einzige Änderung | Hypothese | Umsetzung | Hauptkennzahl |
| --- | --- | --- | --- | --- |
| O1 | Raster 3,5 cm statt 7,1 cm im Bereich 0–0,5 m vor dem Becken | Kante wird genauer als ±4,6 cm sichtbar | Zweiter Scanner, neue Eingänge mit 0 angehängt (Resume-Patch aus L1) | Randüberstand, Strecke Show-Treppe |
| O2 | Je Fuß 5 × 3 Höhenproben (4 cm Abstand) relativ zur Sohle | Policy sieht direkt, wo der Fuß landet | Karte am Fußort lesen | Mittenabweichung |
| O3 | Kantenmerkmale: Abstand jeder Fußspitze zur nächsten Kante + Höhe der nächsten Stufe (4 Werte) | Wenige rauschfeste Werte reichen, leichter für Sim-to-Real | `detect_edges` auf gestörter Karte | Sturzrate bei 2,5 cm Rauschen |

### Curriculum

| ID | Einzige Änderung | Hypothese | Umsetzung | Hauptkennzahl |
| --- | --- | --- | --- | --- |
| C1 | Stufentiefe zufällig 0,25–0,40 m statt fest 0,30 m | Ohne C1 passt die Schrittlänge nur zu 30 cm | Eigenes Treppen-Gelände mit mehreren `step_width` | Sturzrate bei 26/35 cm in M0 |
| C2 | Geländeaufstieg nur bei Randüberstand < 10 % | Kein Aufstieg mit unsauberen Schritten (Lehre aus T3b) | Variante von `terrain_levels_adaptive` | Terrain-Level, Randüberstand |

### Hierarchie mit Katyas Planer

| ID | Einzige Änderung | Hypothese | Umsetzung | Hauptkennzahl |
| --- | --- | --- | --- | --- |
| H1 | Planer nur im Reward: exp(−‖Fuß − Planziel‖²/(5 cm)²) beim Aufsetzen, Policy sieht Ziel nicht | Policy lernt Platzierung aus der Karte, am Roboter kein Planer nötig | `k8_batch_planner.plan` nur im Reward | Mittenabweichung, Sturzrate |
| H2 | K8 mit Zielfuß + Phase als Beobachtung, ohne Bahnvorgabe (`trajectory_cost` aus) | Freieres, schnelleres Schwingen | Kopie von `step_observation` ohne die 6 Bahnwerte | Strecke, `error_vel_xy` |
| H3 | Planer als Sicherheitsfilter nur in der Auswertung: kein sicherer Tritt → vx = 0 | Weniger Stürze ohne Training, weniger Strecke | Wrapper um den Befehl, L3 unverändert | Sturzrate, Strecke |

## Neue Kennzahlen

| Kennzahl | Definition | Einheit |
| --- | --- | --- |
| Randüberstand | Anteil der 9 Sohlenpunkte ohne Stütze (Boden > 1,5 cm tiefer), Mittel über Kontaktschritte + 95-Perzentil | % |
| Mittenabweichung | Abstand Sohlenmitte zu Trittmitte beim Aufsetzen | cm |
| Anstöße | Ereignisse mit waagerechter Fußkraft > 2 × senkrechter, je Meter | 1/m |
| Fußneigung | Winkel Sohlennormale zur Senkrechten, 0,1 s nach Aufsetzen | ° |
| Aufsetzkraft-Spitze | höchste senkrechte Kraft in den ersten 0,1 s / Gewichtskraft | – |
| Treppenerfolg | Anteil Episoden, die 6 Stufen ohne Sturz schaffen, nach auf/ab, Höhe, Tiefe | % |

Dazu wie bisher Sturzrate, `error_vel_xy`, `error_vel_yaw`, Terrain-Level. MuJoCo-Treppe mit 5/8/10/15 cm, sobald die Heightmap dort läuft.

## Reihenfolge bis CD2

1. **M0** Basis L3 und L1 messen (ein Auswertejob). **Erledigt 02.12., Job 9604502**, Ergebnis in [EXPERIMENTE.md](EXPERIMENTE.md).
2. **R1** Stützanteil. **Erledigt 03.12., Job 9609395:** Randüberstand auf −43 %, ab −21 %, aber weniger Vorankommen bei 15–18 cm. Neuer Startpunkt für R4. Details in [EXPERIMENTE.md](EXPERIMENTE.md).
3. **R4** Anstoßen. **Ausgewertet 08.12., Job 9620030:** Anstöße beim Aufstieg −40 %, aber Treppenerfolg auf 12/15 cm bricht ein (99 → 68 %, 42 → 3 %). Nicht übernehmen, R1 bleibt Basis. Nächster Versuch gegen das Anstoßen: R5. Details in [EXPERIMENTE.md](EXPERIMENTE.md).
4. **R5** Fußfreiheit vor der Stufe ab R1 (statt R4). **Läuft ab 08.12.**
5. **O1** feineres Raster (Ergebnis auch für die Kamera-Heightmap relevant).
6. **C1** Stufentiefe zufällig (Pflicht vor dem Realtest).
7. **H1** Planer als Lehrer im Reward; danach H1 oder volles K8 (H2) weiterverfolgen.
8. **B1** Ballen beim Abstieg, nur wenn R3/R4 stabil sind.

R2, R3, O2, O3, C2, H3 sind Alternativen, falls ein Schritt nicht wirkt. H3 braucht kein Training.

## Nachtrag: Schuhe am echten G1 (01.12.)

Der echte G1 trägt Kinder-Turnschuhe Größe 35 zur Dämpfung und zum Schutz (Foto von Claas). Die Simulation kennt keinen Schuh, sie rechnet mit dem nackten, starren Fuß. Umriss am 01.12. auf A4-Karopapier abgezeichnet (5-mm-Raster, Geodreieck als Maßstab). Daraus, nach Abzug von ~0,5 cm für die Bleistiftlinie: **Länge ~23,9 cm, Breite Ballen ~9,8 cm, Mittelfuß ~7,9 cm, Ferse ~7,3 cm**. Der Umriss zeigt die größte Ausdehnung des Schuhs; die Fläche, die wirklich den Boden berührt, ist wegen der aufgebogenen Spitze etwas kürzer. Seitenfoto (Geodreieck, perspektivisch auf die Schuhlänge korrigiert): **Sohle Ferse ~2,1 cm, Ballen ~1,6 cm** (Sprengung ~0,5 cm), **Spitze unbelastet ~1 cm aufgebogen**, angezogen biegt sie sich laut Claas wieder etwas zurück. Unbelastet liegen etwa 20 cm der Sohle flach auf. Die weiße Sohle entspricht laut Claas fast genau der echten Standhöhe. Foto am Roboter: Spitze auch angezogen ~1 cm aufgebogen; die Unterschenkelachse liegt ~9,7 cm vor der Schuhferse (±1,5 cm), die Schuhspitze damit nur ~14,2 cm vor dem Knöchel. Der Roboterfuß sitzt also eher vorn im Schuh, hinten bleiben ~3–4 cm leerer Schuh. Masse: Annahme ~0,22 kg je Schuh (typischer Kinderturnschuh Gr. 35, nicht gewogen).

| Thema | Sim heute | Mit Schuh (geschätzt) | Folge |
| --- | --- | --- | --- |
| Länge Kontaktfläche | 20,8 cm | 23,9 cm (Umriss) | weniger Spielraum auf der Stufe |
| Spielraum auf 30-cm-Stufe | ±4,6 cm | ±3,0 cm | mittig Aufsetzen wird noch wichtiger |
| Spielraum auf 26-cm-Stufe | ±2,6 cm | ±1,0 cm | praktisch kein Spielraum, C1 (Stufentiefe) wird Pflicht |
| Spitze vor dem Knöchel | 13,5 cm | ~14,2 cm | kaum mehr Anstoßen vorn als barfuß |
| Ferse hinter dem Knöchel | 6,0 cm | ~9,7 cm | Ferse ragt beim Abstieg über die Kante, Ferse stößt beim Aufstieg an die Stufe dahinter |
| Sohlendicke | 0 | Ferse 2,1 cm, Ballen 1,6 cm, weich | Bein effektiv ~2 cm länger, Fuß ~1,5° nach vorn geneigt |
| Kontakt | starr | gedämpft, Spitze/Ferse aufgebogen | weichere Landung, evtl. Nachschwingen; B1 (Ballen) weniger nötig |
| Reibung | 0,3–1,25 zufällig | Gummisohle, eher hoch | Schwäche bei μ < 0,3 auf trockenem Boden weniger kritisch |
| Masse | – | ~+0,22 kg je Fuß (Annahme, nicht gewogen) | gering |

**Vorschläge (je eine Variable):**

- **S0 Schuh vermessen:** Umriss, Sohle und Sitz (grob) erledigt. Masse als Annahme gesetzt (0,22 kg). Es fehlt noch eine direkte Messung Schuhferse bis Knöchelachse.
- **M0 misst den Schuh schon mit:** `randueberstand_schuh_pct` und `schuh_anstoesse_pro_m` prüfen geometrisch einen Schuh-Umriss (Umriss aus der Messung, Parameter `--schuh_*`). Die Sim-Physik ändert sich dadurch nicht.
- **S1 Kollisionsform des Fußes an den Schuh anpassen** (Umriss + 2 cm Sohle), neuer Lauf ab L3. Umsetzung als eigene Kopie der Roboterbeschreibung unter `claas/`, nicht in `vendor/`. Dasselbe im MuJoCo-Modell für Sim-to-Sim. **Stand 08.12.:** Isaac-Modell und Task-Configs fertig in [`claas/schuh_s1/`](../claas/schuh_s1/README.md), MuJoCo noch offen.
- **S2 Nachgiebigen Kontakt am Fuß** einstellen bzw. randomisieren (PhysX „compliant contact“: Steifigkeit und Dämpfung im Fußmaterial) plus Fußmasse +0–0,3 kg (um die Annahme 0,22 kg). Ob sich das pro Reset randomisieren lässt oder nur pro Lauf, muss in Isaac Lab 2.3 geprüft werden.

Reihenfolge: S0 → M0 (mit Schuh-Umriss) → S1 vor dem nächsten Realtest, S2 danach.

## Offene Fragen

- Schuh: Masse nur angenommen (0,22 kg), bei Gelegenheit wiegen; Abstand Schuhferse bis Knöchelachse direkt nachmessen (Foto ergibt ~9,7 ± 1,5 cm).
- Knöchelmomente am echten G1 (Parallelgetriebe) prüfen; davon hängt B1 ab.
- Welche Treppe beim Realtest (Höhe, Tiefe)? Danach richten sich C1 und M0.
- Mit Katya klären, ob H1 `k8_batch_planner` ohne Zustandsautomat nutzen kann.
