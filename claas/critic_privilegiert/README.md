# P1: Critic mit privilegierten Infos

**Frage:** Lernt der Lehrer L3 besser (weniger Stürze, genaueres Tracking, höhere Geländestufe), wenn der Critic zusätzlich Größen sieht, die der echte Roboter nicht messen kann?

Grundlage ist die Vorlesung RL_v2 (Dennis Bank), Folie 12: Der Critic wird nur im Training gebraucht. Er darf deshalb privilegierte Infos bekommen, zum Beispiel Reibung, Masse und Kontaktkräfte. Eine bessere Wertschätzung gibt der Policy ein genaueres Lernsignal, ohne dass sich die Policy selbst ändert.

## Änderung gegenüber L3 (genau eine Variable)

Nur die Beobachtung des Critics wird erweitert. Policy, Rewards, Gelände, DR und Curricula sind identisch mit L3 (`G23TeacherEdsEnvCfg`).

| Neuer Critic-Eingang | Werte | Bedeutung |
| --- | --- | --- |
| `friction_feet` | 2 | Haftreibung je Fuß (`ankle_roll_link`), wie von der DR gezogen (0,3–1,0) |
| `mass_delta` | 1 | Zusatzmasse gegenüber dem Nominalmodell in kg, geteilt durch 3 (DR −1…+3 kg am Rumpf) |
| `contact_feet` | 6 | Kontaktkraft je Fuß (x, y, z) im Gierrahmen des Rumpfs, geteilt durch die Gewichtskraft |

## Start ab L3

- Checkpoint: `runs/logs/rsl_rl/unitree_g1_claas_23_teachereds/2026-11-23_18-39-15/model_19995.pt`
- Der Actor ist unverändert und wird 1:1 geladen.
- Der Critic hat 9 Eingänge mehr. Sie stehen **hinter** den alten Eingängen. Der Resume-Patch aus `cpr/claas_g1_23dof_teacher.py` füllt die neuen Spalten der ersten Critic-Schicht mit 0 auf. Der Critic startet also mit genau der L3-Wertfunktion und lernt die neuen Gewichte ab 0. Eine Neu-Initialisierung ist nicht nötig.
- Keine Beobachtungs-Normalisierung (`empirical_normalization=False`), also nichts weiter anzupassen. Der Optimizer startet neu (wie bei L3).
- Im Smoke-Test-Log muss die Zeile `[claas_teacher] critic.0.weight: (512, N) -> (512, N+9)` stehen.

## Ablauf

```bash
bash /bigwork/nhkbrc2a/isaac/claas/critic_privilegiert/kette_critic_priv.sh
```

1. Smoke-Test: 64 Roboter, 5 Iterationen
2. Training: 4000 Iterationen, 4096 Roboter (nur wenn der Smoke-Test klappt)
3. Videos StairsEasy, StairsMid, FlatPush mit dem letzten Checkpoint

Die Job-IDs landen in `ergebnisse/p1_jobs.env`.

## Vergleich mit L3

Sturzrate, `error_vel_xy`, `error_vel_yaw`, Geländestufe (letzte Iteration). Zum fairen Vergleich zählt der L3-Stand bei Iteration 19995 und P1 nach weiteren 4000 Iterationen. Achtung: L3 hätte in diesen 4000 Iterationen auch ohne Änderung weitergelernt. Ein sauberer Vergleich wäre ein L3-Weiterlauf mit gleichem Start (Kontrolllauf), falls das Ergebnis knapp ausfällt.

## Abspielen

Weil der Checkpoint den größeren Critic enthält, braucht auch das Abspielen die P1-Tasks: `Unitree-G1-Claas-23-CriticPriv-Play-StairsEasy`, `-StairsMid`, `-FlatPush`.
