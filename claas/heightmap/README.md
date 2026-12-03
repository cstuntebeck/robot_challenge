# Kamera-Höhenkarte: eine D435 vor der Brust des G1

Stand: 01.12.2026 · Claas · Ziel CD2/CD3

Bisher sehen unsere Lehrer-Policies (L1–L3) und Katyas Fußplaner ein **perfektes Höhenraster senkrecht von oben**. Der echte Roboter hat stattdessen **eine RealSense D435 vor der Brust** (Vorgabe). Dieser Ordner simuliert, was diese Kamera tatsächlich liefert, und macht daraus eine Höhenkarte mit realistischen Fehlern. Die Karte hat dasselbe Format wie Katyas `k8_local_map`.

## Dateien

| Datei | Inhalt |
| --- | --- |
| `camera_heightmap.py` | das Modul: Geometrie, Strahlmuster, Fehlermodell, Raster, Anbindung an Isaac Lab |
| `selftest_cpu.py` | Selbsttest ohne Isaac Lab (CPU, ~1 min) an einer synthetischen Treppe |
| `test_camera_heightmap.py` | Test in Isaac Lab: Lehrer L1 läuft Treppen, Karte gegen exakte Höhe |
| `submit_camera_heightmap.sh` | Slurm-Job für den Test, Ergebnisse nach `ergebnisse/<jobid>/` |
| `hm_policy_cfg.py` | Env-Configs: L3 mit Kamera-Karte als Policy-Beobachtung (H1–H7) |
| `kette_hm.sh`, `kette_hm2.sh`, `kette_hm3.sh` | Job-Ketten H0–H5, (korrigiert) H0b, H1b, H6, H7 und H8 (H6 mit stärkerem Kamera-Fehler, `HM_ERR_PROFIL=robust`) |
| `s2s_hm_v5.sh` | Sim2Sim einer Policy auf Treppe 10/15 cm, Seeds 0–3, ohne Kurshalten (Gier-Drift messen) |
| `hm_sim2sim.py`, `run_hm_sim2sim.sh`, `s2s_hm.sh` | Sim-to-Sim in MuJoCo mit Kamera-Karte: Strahlen per `mj_ray` (nicht `mj_multiRay`: in MuJoCo 3.3.7 fehlerhaft), Treffer auf dem Roboter = verdeckt, sonst derselbe Rechenteil wie in Isaac |

## So funktioniert es

```
D435 (Strahlen, ein Strahl je Pixel)         RayCaster an torso_link, volle Lage ("base")
        │  Treffer auf dem Gelände            läuft ohne RT-Kerne, 4096 Roboter möglich
        ▼
Tiefenbild           ── Fehlermodell ──►  Punktwolke  ──►  Raster 2 cm (wie Katya)
                         (siehe unten)                       Mittelwert je Zelle,
                                                             Lücken bis 0,6 s aus älteren Bildern
```

- **Kamera als Strahlen:** ein Isaac-Lab-`RayCaster` mit eigenem Strahlmuster (`DualD435PatternCfg`, ein Strahl je Pixel). Standard sind 96 × 54 Strahlen. Eine zweite Kamera (die obere der Halterung) lässt sich über `MountParams(cameras=("unten", "oben"))` zuschalten, ist aber nicht Standard. Die echte D435 hat 848 × 480 Pixel, für ein 2-cm-Raster reicht die gröbere Auflösung aber aus (siehe Selbsttest).
- **Raster:** 2 cm, 1,4 × 0,4 m, Mitte 0,30 m vor `torso_link`, mit dem Gierwinkel ausgerichtet. Das sind 71 × 21 = 1491 Zellen in derselben Reihenfolge wie `katya/k8_local_map.py`.
- **Takt:** 10 Hz (alle 5 Policy-Schritte), wie die Höhenkarte in der Vorlesung.

## Geometrie der Halterung

Gemessen an der STL der Halterung (`halterung_d435.stl`, von Claas am 01.12. bereitgestellt; liegt nicht im Repo). Die Werte stehen in `MountParams.stl_origin` / `stl_front`.

| Größe | Wert | Herkunft |
| --- | --- | --- |
| Montage | `torso_link` (Brust), **eine** Kamera im unteren Sitz | Vorgabe; die Halterung hat zwei Sitze |
| Neigung unterer Sitz | **62,44°** nach unten | Sitzfläche der STL (flächengewichtete Normale). Stimmt exakt mit der Rechnung „unterer Bildrand senkrecht“ überein |
| Neigung oberer Sitz | 9,32° | STL, ebenfalls wie gerechnet (wird nicht benutzt) |
| Kamera seitlich | Gehäusemitte 17,5 mm rechts (−y), **Tiefen-Ursprung (linker Imager) genau auf der Mittellinie** | STL: Sitz bei y = −17,5 mm, 80 mm breit. Beide Sitze sind so versetzt, dass der Tiefen-Ursprung bei y = 0 liegt |
| Tiefen-Ursprung | 4,2 mm hinter der Scheibe | Intel-Datenblatt D435 |
| Bezugsrahmen der STL | passt an `torso_link.STL` (Rumpf-Ursprung 54 mm über dem Becken). Unser Modell `g1_23dof_rev_1_0` hat den Rumpf-Ursprung 44 mm über dem Becken, daher **z der STL + 10 mm** | Rückseite der Halterung liegt bei x = 53–56 mm genau an der Brust von `torso_link.STL` an; am rev-1.0-Mesh würde sie 1,5 cm eindringen. **Annahme**, bitte mit dem Betreuer bestätigen |
| Sichtfeld, Tiefenbereich | 87° × 55,1°, 0,3–3,0 m | KAMERA_D435.md |

Ergebnis im `torso_link`-Rahmen (x vor, y links, z oben):

| | Neigung | Mitte Scheibe [m] | Tiefen-Ursprung [m] |
| --- | --- | --- | --- |
| D435 (unterer Sitz) | 62,44° | (0,143, −0,018, 0,222) | **(0,141, 0,000, 0,226)** |
| vorher angenommen | 62,44° | | (0,134, 0,018, 0,160) |

Die Kamera sitzt also **6,6 cm höher** als bisher angenommen und mittig. Die Neigung war schon richtig. `MountParams(stl_origin=None)` schaltet auf die alte Rechnung zurück.

## Fehlermodell

Alle Werte stehen in `ErrorParams` und werden je Roboter und Episode neu gezogen. `ErrorParams.ideal()` schaltet alles außer Messbereich und Eigenverdeckung ab.

| Fehler | Standard | Warum |
| --- | --- | --- |
| Messbereich | 0,3–3,0 m Tiefe | D435 |
| Eigenverdeckung | Kapseln um Beine, Füße, Arme, Hände | Knie und Hände stehen im Bild |
| fliegende Pixel | 50 % der Pixel an Tiefensprüngen | Stereo mischt Vorder- und Hintergrund an Treppenkanten |
| Tiefenrauschen | σ = 2 mm + k·z², k = 0,002–0,008 1/m | Stereo-Gesetz: Fehler wächst mit z² |
| Skalenfehler | 1 % | Kalibrierung |
| Ausfälle | 0–5 % der Pixel | Reflexe, wenig Textur |
| Montagefehler | 1 cm, 1° | Druck und Montage |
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

**Selbsttest (CPU, eine D435, synthetische Treppe 15 cm, Roboter geht mit 0,6 m/s, ohne Beine), Mittel über 3 s:**

| | Abdeckung | Bias | RMSE | MAE | Ausreißer > 5 cm |
| --- | --- | --- | --- | --- | --- |
| ideal, Lage aus STL | 81 % | −0,1 cm | 1,6 cm | 0,4 cm | 4,6 % |
| realistisch, Lage aus STL | 81 % | +0,5 cm | 3,4 cm | 2,6 cm | 5,8 % |
| ideal, alte Lage | 77 % | −0,1 cm | 1,9 cm | 0,4 cm | 5,0 % |
| realistisch, alte Lage | 77 % | +0,5 cm | 3,4 cm | 2,6 cm | 6,1 % |

- Die ideale Kamera trifft die Höhe bis auf die Zellen an den Stufenkanten exakt. Dort mittelt eine 2-cm-Zelle über die Kante; daher kommen die Ausreißer.
- Von 0 bis 1 m vor `torso_link` ist das Raster voll abgedeckt. Den Bereich 0,2–0,4 m hinter dem Glied sehen die Kameras nicht; er wird nur durch die Persistenz teilweise gefüllt (10 bzw. 30 %).
- Eine zweite, flacher geneigte Kamera würde im Raster bis 1 m kaum beitragen: Bei 9° Neigung trifft ihr unterster Strahl den ebenen Boden erst ~1,3 m vor dem Roboter.

**Isaac-Test H0 (Job 9590212, alte Lage, 16 Roboter, Lehrer L1 auf Treppen, 20 s):**

| | Abdeckung | Bias | RMSE | MAE | Ausreißer > 5 cm |
| --- | --- | --- | --- | --- | --- |
| ideal | 78 % | +0,05 cm | 0,9 cm | 0,1 cm | 0,9 % |
| realistisch | 83 % | +0,05 cm | 3,2 cm | 2,0 cm | 10 % |

- 0–1 m vor `torso_link` sind 96–100 % der Zellen gefüllt, −0,2..0 m 53 % (ideal), hinter −0,2 m fast nichts.
- 3 % der Pixel sind durch Beine/Arme verdeckt, 2 % fliegende Pixel. Karte 18 ms je Aktualisierung (16 Roboter).
- Die realistische Karte deckt mehr ab als die ideale, weil Odometrie-Drift und Montagefehler Punkte in Nachbarzellen verschmieren.

**Wichtig für Policies (H1, 01.12.):** Lücken dürfen nicht mit −1 gefüllt werden. Für eine L3-Policy heißt −1 „Boden 0,5 m über der Brust“; mit diesem Füllwert stürzte L3 nach 0,3 s. `camera_height_scan` füllt Lücken jetzt mit dem Boden unter dem tieferen Fuß (Kinematik, `FOOT_SOLE` = 35 mm) und verwirft die Karte sofort beim Episoden-Reset.

## Offene Punkte

1. Bezugsrahmen der STL (torso_link.STL vs. rev 1.0, ±10 mm in z) mit dem Betreuer bestätigen.
2. Kette 2 (`kette_hm2.sh`: H0b, H1b, H6, H7) mit STL-Lage und neuem Lückenwert auswerten.
3. An Katya übergeben: in einer Kopie der k8-Dateien `read_local_map` durch `read_camera_map` ersetzen.
4. Für die Policy (CD2): das 165er-EDS-Raster aus dieser Karte ableiten oder die Karte direkt als Beobachtung nutzen.
