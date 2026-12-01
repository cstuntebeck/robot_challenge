# Kamera-Höhenkarte: zwei D435 an der Brust des G1

Stand: 01.12.2026 · Claas · Ziel CD2/CD3

Bisher sehen unsere Lehrer-Policies (L1–L3) und Katyas Fußplaner ein **perfektes Höhenraster senkrecht von oben**. Der echte Roboter hat stattdessen zwei RealSense D435 auf einer gedruckten Halterung vor der Brust. Dieser Ordner simuliert, was diese Kameras tatsächlich liefern, und macht daraus eine Höhenkarte mit realistischen Fehlern. Die Karte hat dasselbe Format wie Katyas `k8_local_map`.

## Dateien

| Datei | Inhalt |
| --- | --- |
| `camera_heightmap.py` | das Modul: Geometrie, Strahlmuster, Fehlermodell, Raster, Anbindung an Isaac Lab |
| `selftest_cpu.py` | Selbsttest ohne Isaac Lab (CPU, ~1 min) an einer synthetischen Treppe |
| `test_camera_heightmap.py` | Test in Isaac Lab: Lehrer L1 läuft Treppen, Karte gegen exakte Höhe |
| `submit_camera_heightmap.sh` | Slurm-Job für den Test, Ergebnisse nach `ergebnisse/<jobid>/` |

## So funktioniert es

```
2× D435 (Strahlen, ein Strahl je Pixel)      RayCaster an torso_link, volle Lage ("base")
        │  Treffer auf dem Gelände            läuft ohne RT-Kerne, 4096 Roboter möglich
        ▼
Tiefenbild je Kamera  ── Fehlermodell ──►  Punktwolke  ──►  Raster 2 cm (wie Katya)
                         (siehe unten)                       Mittelwert je Zelle,
                                                             Lücken bis 0,6 s aus älteren Bildern
```

- **Ein Sensor für beide Kameras:** ein Isaac-Lab-`RayCaster` mit eigenem Strahlmuster (`DualD435PatternCfg`). Standard sind 96 × 54 Strahlen je Kamera. Die echte D435 hat 848 × 480 Pixel, für ein 2-cm-Raster reicht die gröbere Auflösung aber aus (siehe Selbsttest).
- **Raster:** 2 cm, 1,4 × 0,4 m, Mitte 0,30 m vor `torso_link`, mit dem Gierwinkel ausgerichtet. Das sind 71 × 21 = 1491 Zellen in derselben Reihenfolge wie `katya/k8_local_map.py`.
- **Takt:** 10 Hz (alle 5 Policy-Schritte), wie die Höhenkarte in der Vorlesung.

## Geometrie der Halterung

Die STL der Halterung liegt nicht vor; laut `KAMERA_D435.md` gibt es sie bei den Betreuern „auf Nachfrage“. Bis dahin gelten diese Annahmen, alle in `MountParams`:

| Größe | Wert | Herkunft |
| --- | --- | --- |
| Montage | `torso_link` (Brust), beide Kameras | KAMERA_D435.md, Druckversion nur für die Brust |
| Neigung untere / obere Kamera | 62,44° / 9,32° nach unten | `sensor_view.layout()`: unterer Bildrand senkrecht, 2° Überlappung |
| Sichtfeld, Tiefenbereich | 87° × 55,1°, 0,3–3,0 m | KAMERA_D435.md |
| Brust-Vorderkante | 0,084 m vor `torso_link` | **gemessen** am Unitree-Mesh `torso_link_23dof_rev_1_0.STL` (Ersatzwert in sensor_view.py war 0,15 m) |
| Kamerafront vor dem Körper | 51,7 mm (2 cm Luft + 5 mm Platte + Gehäuse) | sensor_view.py |
| Höhe untere Kamera | 0,156 m über `torso_link` | wie `claas/eds/eds_collect.py`, **TODO STL** |
| obere Kamera | 50,3 mm + 5 mm höher als die untere | sensor_view.py + Druckversion |
| Tiefen-Ursprung | linker Bildsensor: 17,5 mm seitlich (+y), 4,2 mm hinter der Scheibe | KAMERA_D435.md, Intel-Datenblatt. **TODO**: Vorzeichen prüfen |

Ergebnis im `torso_link`-Rahmen (x vor, y links, z oben):

| Kamera | Neigung | Tiefen-Ursprung [m] |
| --- | --- | --- |
| unten | 62,44° | (0,134, 0,018, 0,160) |
| oben | 9,32° | (0,132, 0,018, 0,212) |

## Fehlermodell

Alle Werte stehen in `ErrorParams` und werden je Roboter und Episode neu gezogen. `ErrorParams.ideal()` schaltet alles außer Messbereich und Eigenverdeckung ab.

| Fehler | Standard | Warum |
| --- | --- | --- |
| Messbereich | 0,3–3,0 m Tiefe | D435 |
| Eigenverdeckung | Kapseln um Beine, Füße, Arme, Hände | Knie und Hände stehen im Bild der unteren Kamera |
| fliegende Pixel | 50 % der Pixel an Tiefensprüngen | Stereo mischt Vorder- und Hintergrund an Treppenkanten |
| Tiefenrauschen | σ = 2 mm + k·z², k = 0,002–0,008 1/m | Stereo-Gesetz: Fehler wächst mit z² |
| Skalenfehler | 1 % | Kalibrierung |
| Ausfälle | 0–5 % der Pixel | Reflexe, wenig Textur |
| Montagefehler | 1 cm, 1° je Kamera | Druck und Montage |
| Lagerauschen | 0,3° Roll/Nick je Bild | IMU |
| Latenz | 1 Bild (0,1 s) | Verarbeitung |
| Odometrie-Drift | 2 cm/√s in x, y; 1°/√s im Gierwinkel | alte Zellen verrutschen gegen den Roboter |
| z-Versatz | 2 cm, langsam veränderlich | wie Katyas `MAP_DRIFT` |
| Persistenz | 0,6 s | überbrückt den toten Winkel unter und hinter den Füßen |

Eigenverdeckte Pixel liefern keinen Bodenpunkt. Das entspricht einem Selbstfilter, der Punkte auf dem Roboter verwirft. Der RayCaster selbst trifft nur das Gelände, deshalb ist der Körper durch Kapseln angenähert.

## Benutzung

In einer Env-Config **nach** `super().__post_init__()`:

```python
from claas.heightmap import camera_heightmap as chm

chm.configure_camera_heightmap(self)        # Sensor + Karte "hm_cam"
chm.configure_truth_scanner(self)           # Referenz "hm_truth" (senkrecht von oben)
```

Zur Laufzeit:

```python
points_w, valid = chm.read_camera_map(env)  # Ersatz für read_local_map(env) aus katya/k8_local_map.py
stats = chm.camera_map_stats(env)           # Abdeckung, Bias, RMSE gegen die Referenz
ObsTerm(func=chm.camera_height_scan)        # als Beobachtung (1491 Werte, Lücken = -1)
```

`points_w` hat die Form (N, 1491, 3): x und y sind die Zellmitten in Weltkoordinaten, z ist die gemessene Höhe oder `nan`.

## Testen

```bash
# lokal, ohne Isaac Lab (braucht nur torch)
python3 claas/heightmap/selftest_cpu.py --out /tmp/hm

# auf dem Cluster (GPU-Partition, keine RT-Kerne nötig)
sbatch $BIGWORK/isaac/claas/heightmap/submit_camera_heightmap.sh
```

Der Cluster-Test schreibt nach `claas/heightmap/ergebnisse/<jobid>/`:
- `ergebnis.json`: Mittelwerte und Werte je x-Band für die ideale und die realistische Kamera
- `karte_t*.png`: Referenz, ideal, realistisch, Fehler für Roboter 0
- `schnappschuesse.npz`: dieselben Karten für vier Roboter

Das Log steht in `logs/slurm_claas_hm_<jobid>.out`.

## Ergebnisse

**Selbsttest (CPU, synthetische Treppe 15 cm, Roboter geht mit 0,6 m/s, ohne Beine):**

| | Abdeckung | Bias | RMSE | MAE | Ausreißer > 5 cm |
| --- | --- | --- | --- | --- | --- |
| ideal | 87 % | −0,1 cm | 1,8 cm | 0,4 cm | 4,5 % |
| realistisch | 91 % | +0,9 cm | 3,7 cm | 2,7 cm | 8,0 % |

- Die ideale Kamera trifft die Höhe bis auf die Zellen an den Stufenkanten exakt. Dort mittelt eine 2-cm-Zelle über die Kante; daher kommen die Ausreißer.
- Von 0 bis 1 m vor `torso_link` ist das Raster voll abgedeckt. Den Bereich 0,2–0,4 m hinter dem Glied sehen die Kameras nicht; er wird nur durch die Persistenz teilweise gefüllt (10 bzw. 30 %).
- Die obere Kamera trägt im Raster bis 1 m kaum bei. Bei 9° Neigung trifft ihr unterster Strahl den ebenen Boden erst ~1,3 m vor dem Roboter. Auf Treppen aufwärts sieht sie die Stufen früher.

**Isaac-Test:** steht noch aus.

## Offene Punkte

1. STL der Halterung bei den Betreuern anfragen. Damit `z_lower`, die 5 mm und das Vorzeichen von `imager_y` prüfen.
2. Isaac-Test laufen lassen, Ergebnis hier und in Notion eintragen.
3. An Katya übergeben: in einer Kopie der k8-Dateien `read_local_map` durch `read_camera_map` ersetzen.
4. Für die Policy (CD2): das 165er-EDS-Raster aus dieser Karte ableiten oder die Karte direkt als Beobachtung nutzen.
