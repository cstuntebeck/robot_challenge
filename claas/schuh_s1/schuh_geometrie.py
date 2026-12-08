"""S1: Schuh-Geometrie fuer den G1 (23 DoF) und Erzeugen der Roboterbeschreibung mit Schuh (Claas, 08.12.2026).

Ideenpapier docs/IDEEN_FUSSPLATZIERUNG.md, Schritt S1 ("Kollisionsform des Fusses an den Schuh anpassen").
Der echte G1 traegt Kinder-Turnschuhe Gr. 35. Masse aus Umriss auf A4 und Fotos vom 01.12. (Abschnitt
"Nachtrag: Schuhe am echten G1"), dieselben Werte wie die Voreinstellung --schuh_* in
claas/treppe_fussplatzierung/m0_fussplatzierung_messen.py.

Diese Datei braucht kein Isaac Lab (nur Python-Standardbibliothek). Sie
  1. beschreibt den Schuh als 4 Quader unter dem ankle_roll_link (Ferse, Mittelfuss, Ballen, Spitze),
  2. schreibt eine Kopie der offiziellen URDF g1_23dof_rev_1_0.urdf, in der die 4 kleinen Kugeln unter
     jedem Fuss (nackte Sohle, z = -0,035 m) durch diese Quader ersetzt sind, plus Schuhmasse,
  3. liefert Sohlenpunkte des Schuhs (fuer R1-artige Rewards mit Schuh).

Koordinaten: ankle_roll_link, x nach vorn, y nach links, z nach oben, Meter.

Pruefen ohne Cluster:
    python claas/schuh_s1/schuh_geometrie.py --urdf <pfad>/g1_23dof_rev_1_0.urdf --ziel /tmp/schuh_test
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET

VERSION = "v1"  # bei jeder Aenderung der Masse hochzaehlen -> neuer URDF/USD-Dateiname, kein alter Cache

# --- Masse des Schuhs (Meter, kg) --------------------------------------------------------------
SOHLE_NACKT_Z = -0.035      # Unterkante der nackten Sohle (Kugelmitte -0,03, Radius 0,005) in der Original-URDF
SCHUH_VORNE = 0.142         # Spitze vor dem Knoechel (ankle_roll_link)
SCHUH_HINTEN = 0.097        # Ferse hinter dem Knoechel
HALBBREITE_HINTEN = 0.036   # Ferse (Breite 7,3 cm)
HALBBREITE_MITTE = 0.040    # Mittelfuss (7,9 cm)
HALBBREITE_VORNE = 0.049    # Ballen (9,8 cm)
SOHLE_FERSE = 0.021         # Sohlendicke Ferse
SOHLE_BALLEN = 0.016        # Sohlendicke Ballen
X_BALLEN = 0.100            # wo die Ballendicke gemessen gilt
SPITZE_HOCH = 0.010         # Spitze ist auch angezogen ~1 cm aufgebogen
FLACH_BIS = 0.110           # bis hier liegt die Sohle flach auf (Ferse bis hier ~20,7 cm, Foto: ~20 cm)
X_FERSE_ENDE = -0.030       # Grenze Ferse/Mittelfuss
X_MITTE_ENDE = 0.040        # Grenze Mittelfuss/Ballen
QUADER_DICKE = 0.020        # Hoehe der Kollisionsquader (nur die Unterseite beruehrt den Boden)
UEBERLAPP = 0.002           # Quader ueberlappen sich etwas, damit keine Fugen entstehen
SCHUH_MASSE = 0.22          # kg je Schuh, ANNAHME (typischer Kinderturnschuh Gr. 35, nicht gewogen)

SOHLE_MITTEL = 0.5 * (SOHLE_FERSE + SOHLE_BALLEN)  # ~1,85 cm: so viel steht der Roboter hoeher


def sohle_z(x: float) -> float:
    """Unterkante der Schuhsohle (flacher Teil) bei x. Ferse 2,1 cm, Ballen 1,6 cm unter der nackten Sohle."""
    steigung = (SOHLE_FERSE - SOHLE_BALLEN) / (X_BALLEN + SCHUH_HINTEN)
    return SOHLE_NACKT_Z - SOHLE_FERSE + (x + SCHUH_HINTEN) * steigung


def quader() -> list[dict]:
    """Kollisionsquader: name, mitte (x,y,z), pitch (rad, URDF-rpy), groesse (lx,ly,lz)."""
    teile = [
        # name, x0, x1, halbbreite, z-Unterkante bei x0, bei x1
        ("ferse", -SCHUH_HINTEN, X_FERSE_ENDE + UEBERLAPP, HALBBREITE_HINTEN),
        ("mittelfuss", X_FERSE_ENDE - UEBERLAPP, X_MITTE_ENDE + UEBERLAPP, HALBBREITE_MITTE),
        ("ballen", X_MITTE_ENDE - UEBERLAPP, FLACH_BIS, HALBBREITE_VORNE),
        ("spitze", FLACH_BIS - UEBERLAPP, SCHUH_VORNE, 0.75 * HALBBREITE_VORNE),
    ]
    out = []
    for name, x0, x1, hb in teile:
        z0 = sohle_z(x0)
        z1 = sohle_z(x1) + (SPITZE_HOCH if name == "spitze" else 0.0)
        a = math.atan2(z1 - z0, x1 - x0)          # Steigung der Unterkante
        laenge = math.hypot(x1 - x0, z1 - z0)
        mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)  # Mitte der Unterkante
        nx, nz = -math.sin(a), math.cos(a)        # Normale nach oben
        out.append({"name": name,
                    "mitte": (mx + nx * QUADER_DICKE / 2, 0.0, mz + nz * QUADER_DICKE / 2),
                    "pitch": -a,  # URDF: Drehung um y um p bildet x auf (cos p, 0, -sin p) ab
                    "groesse": (laenge, 2 * hb, QUADER_DICKE)})
    return out


def sohlenpunkte_schuh() -> list[tuple[float, float, float]]:
    """9 Sohlenpunkte des Schuhs (3 x 3) auf der Sohlenunterkante, wie die 9 Punkte der nackten Sohle in R1/M0."""
    xs = (-SCHUH_HINTEN + 0.010, 0.5 * (FLACH_BIS - SCHUH_HINTEN), FLACH_BIS - 0.005)
    return [(round(x, 4), y, round(sohle_z(x), 4)) for x in xs for y in (-0.030, 0.0, 0.030)]


def _traegheit_kombinieren(m1, c1, i1, m2, c2, i2):
    """Masse, Schwerpunkt und Traegheitstensor (3x3, je um den eigenen Schwerpunkt) zweier Koerper zusammenfassen."""
    m = m1 + m2
    c = [(m1 * c1[k] + m2 * c2[k]) / m for k in range(3)]

    def verschoben(mi, ci, ii):
        d = [ci[k] - c[k] for k in range(3)]
        dd = sum(v * v for v in d)
        return [[ii[r][s] + mi * ((dd if r == s else 0.0) - d[r] * d[s]) for s in range(3)] for r in range(3)]

    a, b = verschoben(m1, c1, i1), verschoben(m2, c2, i2)
    return m, c, [[a[r][s] + b[r][s] for s in range(3)] for r in range(3)]


def schuh_traegheit():
    """Schuh als homogener Quader (Laenge x Ballenbreite x 6 cm), Schwerpunkt auf Hoehe der nackten Sohle."""
    lx, ly, lz = SCHUH_VORNE + SCHUH_HINTEN, 2 * HALBBREITE_VORNE * 0.87, 0.06
    c = ((SCHUH_VORNE - SCHUH_HINTEN) / 2, 0.0, SOHLE_NACKT_Z)
    m = SCHUH_MASSE
    i = [[m / 12 * (ly**2 + lz**2), 0, 0], [0, m / 12 * (lx**2 + lz**2), 0], [0, 0, m / 12 * (lx**2 + ly**2)]]
    return m, c, i


def _fuss_umbauen(link: ET.Element, mit_masse: bool) -> None:
    for col in link.findall("collision"):
        link.remove(col)
    for q in quader():
        for tag in ("collision", "visual"):
            el = ET.SubElement(link, tag, {"name": f"schuh_{q['name']}"})
            ET.SubElement(el, "origin", {"xyz": " ".join(f"{v:.5f}" for v in q["mitte"]),
                                         "rpy": f"0 {q['pitch']:.5f} 0"})
            geo = ET.SubElement(el, "geometry")
            ET.SubElement(geo, "box", {"size": " ".join(f"{v:.5f}" for v in q["groesse"])})
            if tag == "visual":
                ET.SubElement(el, "material", {"name": "white"})
    if not mit_masse:
        return
    ine = link.find("inertial")
    o = ine.find("origin")
    c1 = [float(v) for v in o.get("xyz").split()]
    if any(abs(float(v)) > 1e-9 for v in (o.get("rpy") or "0 0 0").split()):
        raise ValueError(f"{link.get('name')}: gedrehter Traegheitsrahmen wird nicht unterstuetzt")
    m1 = float(ine.find("mass").get("value"))
    t = ine.find("inertia").attrib
    i1 = [[float(t["ixx"]), float(t["ixy"]), float(t["ixz"])],
          [float(t["ixy"]), float(t["iyy"]), float(t["iyz"])],
          [float(t["ixz"]), float(t["iyz"]), float(t["izz"])]]
    m, c, i = _traegheit_kombinieren(m1, c1, i1, *schuh_traegheit())
    o.set("xyz", " ".join(f"{v:.6f}" for v in c))
    ine.find("mass").set("value", f"{m:.4f}")
    ine.find("inertia").attrib.update({"ixx": f"{i[0][0]:.7g}", "ixy": f"{i[0][1]:.7g}", "ixz": f"{i[0][2]:.7g}",
                                       "iyy": f"{i[1][1]:.7g}", "iyz": f"{i[1][2]:.7g}", "izz": f"{i[2][2]:.7g}"})


def urdf_text(original_urdf: str, mit_masse: bool = True) -> str:
    """URDF-Text mit Schuh an beiden ankle_roll_links."""
    baum = ET.parse(original_urdf)
    wurzel = baum.getroot()
    wurzel.set("name", f"{wurzel.get('name')}_schuh_{VERSION}")
    gefunden = 0
    for link in wurzel.findall("link"):
        if link.get("name") in ("left_ankle_roll_link", "right_ankle_roll_link"):
            _fuss_umbauen(link, mit_masse)
            gefunden += 1
    if gefunden != 2:
        raise ValueError(f"{original_urdf}: {gefunden} statt 2 ankle_roll_links gefunden")
    ET.indent(baum)
    kopf = (f"<!-- G1 23 DoF mit Kinder-Turnschuh Gr. 35 (S1, {VERSION}), erzeugt von claas/schuh_s1/schuh_geometrie.py "
            f"aus {os.path.basename(original_urdf)}. Nicht von Hand aendern. -->\n")
    return '<?xml version="1.0"?>\n' + kopf + ET.tostring(wurzel, encoding="unicode") + "\n"


def urdf_erzeugen(original_urdf: str, ziel_dir: str, mit_masse: bool = True) -> str:
    """Schreibt <ziel_dir>/g1_23dof_schuh_<VERSION>.urdf (nur wenn sich der Inhalt aendert) und verlinkt
    <ziel_dir>/meshes auf die Meshes der Original-URDF. Gibt den URDF-Pfad zurueck."""
    os.makedirs(ziel_dir, exist_ok=True)
    meshes = os.path.join(ziel_dir, "meshes")
    quelle = os.path.join(os.path.dirname(os.path.abspath(original_urdf)), "meshes")
    if not os.path.lexists(meshes):
        try:
            os.symlink(quelle, meshes)
        except FileExistsError:  # paralleler Job war schneller
            pass
    name = f"g1_23dof_schuh_{VERSION}{'' if mit_masse else '_ohne_masse'}.urdf"
    pfad = os.path.join(ziel_dir, name)
    text = urdf_text(original_urdf, mit_masse)
    if not os.path.exists(pfad) or open(pfad).read() != text:
        tmp = f"{pfad}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, pfad)  # atomar, falls mehrere Jobs gleichzeitig starten
    return pfad


def zusammenfassung() -> str:
    zeilen = [f"Schuh {VERSION}: Laenge {100 * (SCHUH_VORNE + SCHUH_HINTEN):.1f} cm "
              f"({100 * SCHUH_HINTEN:.1f} hinter / {100 * SCHUH_VORNE:.1f} vor dem Knoechel), "
              f"Sohle Ferse {100 * SOHLE_FERSE:.1f} cm, Ballen {100 * SOHLE_BALLEN:.1f} cm, "
              f"Spitze +{100 * SPITZE_HOCH:.1f} cm, Masse {SCHUH_MASSE} kg (Annahme)",
              f"{'Quader':<11} {'x von':>7} {'x bis':>7} {'Breite':>7} {'z unten':>8} {'Neigung':>8}"]
    for q in quader():
        lx = q["groesse"][0]
        a = -q["pitch"]
        x0 = q["mitte"][0] + math.sin(a) * QUADER_DICKE / 2 - math.cos(a) * lx / 2
        x1 = x0 + math.cos(a) * lx
        zeilen.append(f"{q['name']:<11} {100 * x0:7.1f} {100 * x1:7.1f} {100 * q['groesse'][1]:7.1f} "
                      f"{100 * sohle_z(x0):8.2f} {math.degrees(a):7.1f}°")
    zeilen.append("(cm im ankle_roll_link; nackte Sohle: x -5,5 bis 12,5 cm, z -3,5 cm)")
    return "\n".join(zeilen)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--urdf", required=True, help="Original g1_23dof_rev_1_0.urdf")
    p.add_argument("--ziel", required=True, help="Zielordner")
    p.add_argument("--ohne_masse", action="store_true")
    a = p.parse_args()
    print(zusammenfassung())
    print("geschrieben:", urdf_erzeugen(a.urdf, a.ziel, mit_masse=not a.ohne_masse))
