"""Hoehenkarte aus der RealSense D435 an der Brust des G1, mit realistischen Fehlern.

Vorgabe: EINE Kamera vor der Brust, die untere der Halterung (62,4 Grad nach unten, unterer
Bildrand senkrecht). Die zweite (obere) Kamera laesst sich ueber MountParams.cameras
zuschalten, ist aber nicht Standard.

Claas, 01.12.2026 (CD2/CD3). Alles hier ist neu und liegt nur in claas/heightmap/.

Idee
----
Statt eines perfekten Hoehenscanners senkrecht von oben (Unitrees `height_scanner`,
Katyas `k8_local_map`) werden die Tiefenbilder der beiden D435 als Strahlen simuliert:
ein `RayCaster` mit eigenem Strahlmuster (ein Strahl je Pixel, beide Kameras in einem
Sensor), befestigt an `torso_link` mit voller Lage (`ray_alignment="base"`). Das laeuft
ohne RT-Kerne und mit vielen Robotern parallel (kein `--enable_cameras`).

Aus den Treffern wird ein Punktwolken-Bild gerechnet und darauf das Fehlermodell
angewandt (`ErrorParams`). Die Punkte werden in ein Raster eingetragen, das genau dem
von Katyas `k8_local_map` entspricht (`MapParams`: 2 cm, 1,4 x 0,4 m, Mitte 0,30 m vor
`torso_link`, mit dem Gierwinkel ausgerichtet, 71 x 21 = 1491 Zellen, gleiche
Reihenfolge wie Isaac Labs `GridPattern`). `read_camera_map(env)` liefert dasselbe
Format wie `read_local_map(env)`: `(points_w, valid)`.

Geometrie (Stand ohne STL, alle Annahmen in `MountParams`)
---------------------------------------------------------
- Lage der Halterung wie `scripts/sensor_view.py` (`layout()`), Brustmontage.
- Brust-Vorderkante `front_x = 0,084 m` vor `torso_link`: gemessen am Unitree-Mesh
  `torso_link_23dof_rev_1_0.STL` (Hoehe 0,15-0,20 m ueber dem Glied, |y| < 6 cm),
  NICHT der Ersatzwert 0,15 m aus sensor_view.py.
- Hoehe der unteren Kamera `z_lower = 0,156 m` ueber `torso_link` wie in
  claas/eds/eds_collect.py (CAM_POS). TODO(STL).
- Druckversion: obere Kamera 5 mm hoeher (KAMERA_D435.md).
- Tiefen-Ursprung der D435: linker Bildsensor, 17,5 mm seitlich der Gehaeusemitte
  (KAMERA_D435.md), 4,2 mm hinter der Frontscheibe (Intel-Datenblatt, "depth start
  point"). Vorzeichen: +y = links in Blickrichtung. TODO(STL/Datenblatt pruefen).

Fehlermodell (`ErrorParams`, alles je Roboter, je Episode neu gezogen)
--------------------------------------------------------------------
1. Messbereich 0,3-3,0 m (Tiefe entlang der optischen Achse).
2. Eigenverdeckung: Kapseln um Oberschenkel, Unterschenkel, Fuesse, Ober-/Unterarme und
   Haende (Lage aus der Simulation). Verdeckte Pixel liefern keinen Bodenpunkt
   (entspricht einem Selbstfilter, der Roboterpunkte verwirft).
3. Fliegende Pixel an Tiefenspruengen (Treppenkanten): Tiefe zwischen Vorder- und
   Hintergrund gemischt.
4. Tiefenrauschen sigma = sigma0 + k * z^2 (Stereo-Gesetz), k je Episode.
5. Tiefen-Skalenfehler (Kalibrierung), je Episode.
6. Pixel-Ausfaelle (0-5 %, je Episode).
7. Montagefehler je Kamera (Lage 1 cm, Winkel 1 Grad): Strahlen kommen aus der echten
   Lage, die Karte rechnet mit der Soll-Lage.
8. Lagerauschen der IMU (Roll/Nick, 0,3 Grad je Bild).
9. Latenz: die Karte nutzt das Bild von vor `latency_frames` Aktualisierungen.
10. Odometrie-Drift (x, y, Gier als Zufallsbewegung): alte Zellen verrutschen gegen
    den Roboter. Dazu ein langsamer z-Versatz wie bei Katya (MAP_DRIFT).
11. Persistenz: Zellen, die gerade nicht gesehen werden (unter/hinter den Fuessen,
    verdeckt), werden bis `persist_s` (0,6 s) aus aelteren Bildern weitergefuehrt.

Benutzung
---------
In der Env-Config NACH `super().__post_init__()`:

    from claas.heightmap import camera_heightmap as chm
    chm.configure_camera_heightmap(self)      # Sensor "hm_cam" + Karte "hm_cam"
    chm.configure_truth_scanner(self)         # Referenz "hm_truth" (senkrecht von oben)

Zur Laufzeit:

    points_w, valid = chm.read_camera_map(env)        # wie katya.k8_local_map.read_local_map
    stats = chm.camera_map_stats(env)                 # Fehler gegen die Referenz
    ObsTerm(func=chm.camera_height_scan)              # als Beobachtung (1491 Werte)

Der rein rechnerische Teil (Geometrie, Fehler, Raster) braucht kein Isaac Lab und wird
in `selftest_cpu.py` an einer synthetischen Treppe geprueft.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace

import torch

try:  # Isaac Lab nur im Container; der Rechenteil laeuft auch ohne (selftest_cpu.py)
    from isaaclab.sensors.ray_caster import RayCasterCfg, patterns
    from isaaclab.utils import configclass

    HAVE_ISAACLAB = True
except ImportError:  # pragma: no cover
    HAVE_ISAACLAB = False


# =============================================================================
# Parameter
# =============================================================================

@dataclass
class MountParams:
    """Lage der beiden D435 am Montage-Glied. Alle Laengen in m, Winkel in Grad."""

    link: str = "torso_link"
    # Gemessen an der STL der Halterung (halterung_d435.stl, 01.12.): Tiefen-Ursprung beider
    # Kameras im torso_link-Rahmen [m]. None = alte Rechnung aus front_x/z_lower (sensor_view.py).
    # Die STL passt an torso_link.STL (Rumpf-Ursprung 54 mm ueber dem Becken); unser Modell
    # g1_23dof_rev_1_0 hat den Rumpf-Ursprung 44 mm ueber dem Becken -> z der STL + 10 mm.
    stl_origin: dict | None = field(default_factory=lambda: {"unten": (0.1413, 0.0, 0.2260),
                                                             "oben": (0.1413, 0.0, 0.2813)})
    stl_front: dict | None = field(default_factory=lambda: {"unten": (0.1432, -0.0175, 0.2223),
                                                            "oben": (0.1454, -0.0175, 0.2806)})
    front_x: float = 0.084          # Brust-Vorderkante, gemessen am 23-DoF-Torso-Mesh (nur ohne STL)
    z_lower: float = 0.156          # optisches Zentrum untere Kamera ueber dem Glied (nur ohne STL)
    clearance: float = 0.02         # Luft Koerper -> Platte (sensor_view.py)
    plate: float = 0.005            # Plattenstaerke (sensor_view.py)
    gap: float = 0.010              # Luft zwischen den Gehaeusen (sensor_view.py)
    upper_extra_z: float = 0.005    # Druckversion: obere Kamera 5 mm hoeher (KAMERA_D435.md)
    imager_y: float = 0.0175        # Tiefen-Ursprung im linken Imager, 17,5 mm links (+y) der Gehaeusemitte
    origin_behind_glass: float = 0.0042   # Intel-Datenblatt D435, depth start point
    hfov_deg: float = 87.0
    vfov_deg: float = 55.12         # wie sensor_view.py (320 x 176 Pixel, quadratisch)
    overlap_deg: float = 2.0
    cam_depth: float = 0.025        # Gehaeuse 90 x 25 x 25 mm
    cam_height: float = 0.025
    cameras: tuple = ("unten",)     # Vorgabe (Claas, 01.12.): nur EINE D435 vor der Brust. ("unten", "oben") = Halterung mit zwei
    rays_w: int = 96                # Strahlen je Kamera (Spalten). Echte D435: 848
    rays_h: int = 54                # Strahlen je Kamera (Zeilen). Echte D435: 480


@dataclass
class ErrorParams:
    """Fehlermodell. `ErrorParams.ideal()` = nur Messbereich und Verdeckung."""

    d_min: float = 0.3
    d_max: float = 3.0
    occlusion: bool = True
    sigma0: float = 0.002                       # m
    k_range: tuple = (0.002, 0.008)             # 1/m, sigma = sigma0 + k z^2
    scale_sigma: float = 0.01                   # relativer Tiefen-Skalenfehler
    dropout_range: tuple = (0.0, 0.05)          # Anteil ausgefallener Pixel
    flying_prob: float = 0.5                    # Anteil der Kantenpixel, die "fliegen"
    flying_thresh_abs: float = 0.03             # m, Tiefensprung ab dem eine Kante zaehlt
    flying_thresh_rel: float = 0.03             # zusaetzlich relativ zur Tiefe
    mount_pos_sigma: float = 0.01               # m je Achse
    mount_rot_sigma_deg: float = 1.0            # Grad je Achse
    attitude_sigma_deg: float = 0.3             # Grad je Bild (Roll/Nick)
    latency_frames: int = 1
    odom_xy_rw: float = 0.02                    # m / sqrt(s)
    odom_yaw_rw_deg: float = 1.0                # Grad / sqrt(s)
    z_bias_sigma: float = 0.02                  # m, wie Katyas MAP_DRIFT
    z_bias_decay: float = 0.98                  # je Kartenaktualisierung (wie Katya)
    z_bias_rw: float = 0.10                     # Anteil von z_bias_sigma je Aktualisierung (wie Katya)

    @staticmethod
    def ideal() -> "ErrorParams":
        return ErrorParams(sigma0=0.0, k_range=(0.0, 0.0), scale_sigma=0.0, dropout_range=(0.0, 0.0),
                           flying_prob=0.0, mount_pos_sigma=0.0, mount_rot_sigma_deg=0.0,
                           attitude_sigma_deg=0.0, latency_frames=0, odom_xy_rw=0.0, odom_yaw_rw_deg=0.0,
                           z_bias_sigma=0.0, z_bias_rw=0.0)


@dataclass
class MapParams:
    """Raster wie katya/k8_local_map.py (LOCAL_RES, LOCAL_SIZE, LOCAL_CENTER_X, MAP_PERIOD)."""

    res: float = 0.02
    size: tuple = (1.4, 0.4)
    center_x: float = 0.30
    period_steps: int = 5           # 50 Hz Policy -> 10 Hz Karte
    persist_s: float = 0.6


# Eigenverdeckung: Kapseln (Glied A + Versatz, Glied B + Versatz, Radius). Versatz im
# Rahmen des jeweiligen Glieds. Fehlt ein Glied (anderes Modell), wird die Kapsel
# uebersprungen. Namen fuer den 23-DoF-G1 (g1_23dof_rev_1_0.urdf), Alternativen fuer 29 DoF.
_O = (0.0, 0.0, 0.0)
CAPSULES = [
    # (Glied A, Versatz A, Glied B, Versatz B, Radius)
    (("{s}_hip_roll_link",), _O, ("{s}_knee_link",), _O, 0.06),                  # Oberschenkel
    (("{s}_knee_link",), _O, ("{s}_ankle_roll_link",), _O, 0.045),               # Unterschenkel
    (("{s}_ankle_roll_link",), (-0.05, 0.0, -0.02), ("{s}_ankle_roll_link",), (0.12, 0.0, -0.02), 0.035),  # Fuss
    (("{s}_shoulder_roll_link",), _O, ("{s}_elbow_link",), _O, 0.045),           # Oberarm
    (("{s}_elbow_link",), _O, ("{s}_wrist_roll_rubber_hand", "{s}_wrist_roll_link", "{s}_wrist_yaw_link"),
     _O, 0.035),                                                                 # Unterarm
    (("{s}_wrist_roll_rubber_hand", "{s}_wrist_yaw_link", "{s}_wrist_roll_link"), _O,
     ("{s}_wrist_roll_rubber_hand", "{s}_wrist_yaw_link", "{s}_wrist_roll_link"), (0.08, 0.0, 0.0), 0.045),  # Hand
]


# =============================================================================
# Geometrie (ohne Isaac Lab)
# =============================================================================

def _box_corners(cx, cz, pitch_deg, depth, height):
    p = math.radians(pitch_deg)
    ax = (math.cos(p), -math.sin(p))
    up = (math.sin(p), math.cos(p))
    return [(cx - back * ax[0] + s * height * up[0], cz - back * ax[1] + s * height * up[1])
            for back in (0.0, depth) for s in (-0.5, 0.5)]


def camera_layout(m: MountParams) -> dict:
    """Lage beider Kameras im Rahmen von `m.link` (Rechnung wie sensor_view.layout()).

    Liefert je Kamera: Neigung [Grad], Mitte der Gehaeusefront, Tiefen-Ursprung (Strahlstart).
    """
    lower_p = 90.0 - m.vfov_deg / 2
    upper_p = lower_p - m.vfov_deg + m.overlap_deg
    lo = _box_corners(0.0, 0.0, lower_p, m.cam_depth, m.cam_height)
    up0 = _box_corners(0.0, 0.0, upper_p, m.cam_depth, m.cam_height)
    dz = max(z for _, z in lo) - min(z for _, z in up0) + m.gap
    up = _box_corners(0.0, dz, upper_p, m.cam_depth, m.cam_height)
    rear = min(x for x, _ in lo + up)
    shift = m.front_x + m.clearance + m.plate - rear
    out = {}
    for name, pitch, z in (("unten", lower_p, m.z_lower), ("oben", upper_p, m.z_lower + dz + m.upper_extra_z)):
        p = math.radians(pitch)
        front = (shift, 0.0, z)
        # Tiefen-Ursprung: hinter der Scheibe entlang der optischen Achse, seitlich im linken Imager
        origin = (shift - m.origin_behind_glass * math.cos(p), m.imager_y, z + m.origin_behind_glass * math.sin(p))
        if m.stl_origin:                 # Lage aus der STL (Neigungen stimmen mit der Rechnung ueberein)
            front, origin = tuple(m.stl_front[name]), tuple(m.stl_origin[name])
        out[name] = {"pitch_deg": pitch, "front": front, "origin": origin}
    out["abstand_optische_zentren_mm"] = round(1000 * (dz + m.upper_extra_z), 1)
    out["abstand_front_zu_koerper_mm"] = None if m.stl_origin else round(1000 * (shift - m.front_x), 1)
    return out


def camera_rays(m: MountParams, device="cpu"):
    """Strahlen beider Kameras im Rahmen von `m.link`.

    Rueckgabe (R = Anzahl Kameras * rays_h * rays_w; Reihenfolge Kamera, Zeile, Spalte):
      starts (R, 3), dirs (R, 3) Einheitsvektoren, cos_axis (R,) = cos(Winkel zur optischen
      Achse) (Tiefe = Strahllaenge * cos_axis), cam_id (R,) long.
    Kamerarahmen: x Blickrichtung, y links, z oben; Zeile 0 = oberer Bildrand.
    """
    lay = camera_layout(m)
    tw = math.tan(math.radians(m.hfov_deg) / 2)
    th = math.tan(math.radians(m.vfov_deg) / 2)
    cols = (torch.arange(m.rays_w, device=device, dtype=torch.float32) + 0.5) / m.rays_w
    rows = (torch.arange(m.rays_h, device=device, dtype=torch.float32) + 0.5) / m.rays_h
    ty = tw * (1.0 - 2.0 * cols)                 # links positiv
    tz = th * (1.0 - 2.0 * rows)                 # oben positiv
    gz, gy = torch.meshgrid(tz, ty, indexing="ij")   # (H, W)
    d = torch.stack([torch.ones_like(gy), gy, gz], dim=-1).reshape(-1, 3)
    norm = torch.linalg.norm(d, dim=-1, keepdim=True)
    d = d / norm
    cos_axis = (1.0 / norm[:, 0])
    starts, dirs, coss, ids = [], [], [], []
    for i, name in enumerate(m.cameras):
        c = lay[name]
        p = math.radians(c["pitch_deg"])
        # Drehung um +y um p: positiv = Blick nach unten
        rot = torch.tensor([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]],
                           device=device, dtype=torch.float32)
        dirs.append(d @ rot.T)
        starts.append(torch.tensor(c["origin"], device=device, dtype=torch.float32).expand(d.shape[0], 3).clone())
        coss.append(cos_axis)
        ids.append(torch.full((d.shape[0],), i, device=device, dtype=torch.long))
    return torch.cat(starts), torch.cat(dirs), torch.cat(coss), torch.cat(ids)


def grid_cells(mp: MapParams, device="cpu"):
    """Zellmitten (G, 2) im gierausgerichteten Rahmen des Glieds, wie Isaac Labs grid_pattern
    (ordering "xy": x laeuft am schnellsten) plus Versatz center_x. Dazu (x0, y0, nx, ny)."""
    x = torch.arange(start=-mp.size[0] / 2, end=mp.size[0] / 2 + 1.0e-9, step=mp.res, device=device)
    y = torch.arange(start=-mp.size[1] / 2, end=mp.size[1] / 2 + 1.0e-9, step=mp.res, device=device)
    gx, gy = torch.meshgrid(x, y, indexing="xy")
    cells = torch.stack([gx.flatten() + mp.center_x, gy.flatten()], dim=-1)
    return cells, (float(x[0]) + mp.center_x, float(y[0]), len(x), len(y))


# =============================================================================
# Hilfsfunktionen Mathematik (wxyz-Quaternionen wie Isaac Lab)
# =============================================================================

def _quat_apply(q, v):
    """q (..., 4) wxyz, v (..., 3) -> gedrehtes v. Broadcast ueber fuehrende Achsen."""
    shape = torch.broadcast_shapes(q.shape[:-1], v.shape[:-1])
    q = q.expand(*shape, 4)
    v = v.expand(*shape, 3)
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _quat_conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def _yaw(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotvec_to_mat(r):
    """Achse-Winkel (..., 3) -> Drehmatrix (..., 3, 3) (Rodrigues)."""
    th = torch.linalg.norm(r, dim=-1, keepdim=True).clamp_min(1e-12)
    k = r / th
    kx, ky, kz = k.unbind(-1)
    z = torch.zeros_like(kx)
    K = torch.stack([z, -kz, ky, kz, z, -kx, -ky, kx, z], dim=-1).reshape(*r.shape[:-1], 3, 3)
    eye = torch.eye(3, device=r.device, dtype=r.dtype).expand_as(K)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return eye + s * K + (1 - c) * (K @ K)


def _rotvec_to_quat(r):
    th = torch.linalg.norm(r, dim=-1, keepdim=True)
    k = r / th.clamp_min(1e-12)
    return torch.cat([torch.cos(th / 2), k * torch.sin(th / 2)], dim=-1)


def _rot_z(v, yaw):
    """v (N, ..., 3) um z drehen, yaw (N,)."""
    c = torch.cos(yaw).view(-1, *([1] * (v.dim() - 2)))
    s = torch.sin(yaw).view(-1, *([1] * (v.dim() - 2)))
    x, y = v[..., 0], v[..., 1]
    return torch.stack([c * x - s * y, s * x + c * y, v[..., 2]], dim=-1)


def segment_distance(p1, d1, p2, d2):
    """Kleinster Abstand zwischen Strecken p1 + s d1 und p2 + t d2 (s, t in [0, 1]).

    Ericson, Real-Time Collision Detection, 5.1.9; vektorisiert, Broadcast ueber alle Achsen.
    """
    r = p1 - p2
    a = (d1 * d1).sum(-1).clamp_min(1e-12)
    e = (d2 * d2).sum(-1).clamp_min(1e-12)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    den = a * e - b * b
    s = torch.where(den > 1e-12, ((b * f - c * e) / den.clamp_min(1e-12)).clamp(0, 1), torch.zeros_like(den))
    t = (b * s + f) / e
    s = torch.where(t < 0, (-c / a).clamp(0, 1), torch.where(t > 1, ((b - c) / a).clamp(0, 1), s))
    t = t.clamp(0, 1)
    q1 = p1 + s.unsqueeze(-1) * d1
    q2 = p2 + t.unsqueeze(-1) * d2
    return torch.linalg.norm(q1 - q2, dim=-1)


def _flying_pixels(depth, h, w, prob, thr_abs, thr_rel, gen=None):
    """Fliegende Pixel: an Tiefenspruengen die Tiefe zwischen Pixel und Nachbar mischen.

    Eine Kante ist ein Sprung, kein gleichmaessiger Anstieg (schraeg gesehener Boden):
    gezaehlt wird die zweite Differenz |d(-1) - 2 d + d(+1)| je Bildachse.
    depth (N, C*h*w) mit nan fuer ungueltig. Rueckgabe: neue Tiefe, Maske der fliegenden Pixel.
    """
    n = depth.shape[0]
    D = depth.view(n, -1, h, w)
    pad = torch.nn.functional.pad(D, (1, 1, 1, 1), value=float("nan"))
    left, right = pad[..., 1:-1, :-2], pad[..., 1:-1, 2:]
    up, down = pad[..., :-2, 1:-1], pad[..., 2:, 1:-1]
    thr = thr_abs + thr_rel * torch.nan_to_num(D, nan=0.0)
    # Sprung, wenn ein Nachbar fehlt (Rand des Gueltigen) oder die zweite Differenz gross ist
    sec_h = torch.nan_to_num((left - 2 * D + right).abs(), nan=0.0)
    sec_v = torch.nan_to_num((up - 2 * D + down).abs(), nan=0.0)
    nbs = torch.stack([left, right, up, down])
    diff = torch.nan_to_num((nbs - D.unsqueeze(0)).abs(), nan=-1.0)
    best, idx = diff.max(dim=0)
    edge = ((sec_h > thr) | (sec_v > thr)) & (best > thr)
    nb = torch.gather(nbs, 0, idx.unsqueeze(0)).squeeze(0)
    u = torch.rand(D.shape, device=D.device, generator=gen)
    fly = edge & (torch.rand(D.shape, device=D.device, generator=gen) < prob)
    D2 = torch.where(fly, D + u * (nb - D), D)
    return D2.reshape(n, -1), fly.reshape(n, -1)


# =============================================================================
# Kern: Bild -> Punkte -> Raster (ohne Isaac Lab; Eingaben als Tensoren)
# =============================================================================

class CameraHeightMap:
    """Zustand und Rechnung einer Kamera-Hoehenkarte fuer N Roboter.

    Unabhaengig von Isaac Lab: `capture()` bekommt Strahltreffer und Lagen als Tensoren,
    `build()` rechnet die Karte. Die Isaac-Lab-Anbindung (unten) fuettert nur die Tensoren.
    """

    def __init__(self, n, mount: MountParams, err: ErrorParams, mp: MapParams, step_dt: float,
                 device="cpu", seed: int | None = None):
        self.n, self.m, self.err, self.mp, self.dev = n, mount, err, mp, device
        self.step_dt = step_dt
        self.gen = None
        if seed is not None:
            self.gen = torch.Generator(device=device)
            self.gen.manual_seed(seed)
        self.starts, self.dirs, self.cos_axis, self.cam_id = camera_rays(mount, device)
        self.num_rays = self.starts.shape[0]
        self.num_cams = len(mount.cameras)
        lay = camera_layout(mount)
        self.cam_origin = torch.tensor([lay[c]["origin"] for c in mount.cameras], device=device)
        self.cells, (self.x0, self.y0, self.nx, self.ny) = grid_cells(mp, device)
        self.num_cells = self.cells.shape[0]
        # je Episode gezogene Parameter
        z = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
        self.k = z(n, 1)
        self.scale = z(n, 1)
        self.dropout = z(n, 1)
        self.mount_R = torch.eye(3, device=device).repeat(n, self.num_cams, 1, 1)
        self.mount_t = z(n, self.num_cams, 3)
        # Odometrie: geglaubte Lage = D * wahre Lage, D = (Gier yaw_d, Verschiebung t_d)
        self.odom_yaw = z(n)
        self.odom_t = z(n, 3)
        self.z_bias = z(n, 1)
        # Bildpuffer: Liste von (Punkte im Odometrie-Rahmen (N, R, 3) mit nan, Zeit [s])
        self.frames: list[tuple[torch.Tensor, float]] = []
        self.frame_reset = []          # je Bild: Maske der Roboter, deren Daten nach Reset ungueltig sind
        self.time = 0.0
        self.height = torch.full((n, self.num_cells), float("nan"), device=device)
        self.last_info = {}
        self.reset(torch.arange(n, device=device))

    # --- Zufall --------------------------------------------------------------
    def _randn(self, *s):
        return torch.randn(*s, device=self.dev, generator=self.gen)

    def _rand(self, *s):
        return torch.rand(*s, device=self.dev, generator=self.gen)

    def reset(self, ids):
        """Neue Episode fuer Roboter `ids`: Fehlerparameter neu ziehen, Karte leeren."""
        if ids is None or len(ids) == 0:
            return
        e, k = self.err, len(ids)
        self.k[ids] = e.k_range[0] + (e.k_range[1] - e.k_range[0]) * self._rand(k, 1)
        self.scale[ids] = self._randn(k, 1) * e.scale_sigma
        self.dropout[ids] = e.dropout_range[0] + (e.dropout_range[1] - e.dropout_range[0]) * self._rand(k, 1)
        rv = self._randn(k, self.num_cams, 3) * math.radians(e.mount_rot_sigma_deg)
        self.mount_R[ids] = _rotvec_to_mat(rv) if e.mount_rot_sigma_deg > 0 else torch.eye(3, device=self.dev)
        self.mount_t[ids] = self._randn(k, self.num_cams, 3) * e.mount_pos_sigma
        self.odom_yaw[ids] = 0.0
        self.odom_t[ids] = 0.0
        self.z_bias[ids] = self._randn(k, 1) * e.z_bias_sigma
        for f, _ in self.frames:
            f[ids] = float("nan")
        self.height[ids] = float("nan")

    # --- ein Bild aufnehmen ----------------------------------------------------
    def capture(self, link_pos, link_quat, hit_dist, capsules=None, dt=None):
        """Ein Tiefenbild beider Kameras verarbeiten und in den Puffer legen.

        link_pos (N, 3), link_quat (N, 4) wxyz: WAHRE Lage des Montage-Glieds bei der Aufnahme.
        hit_dist (N, R): Strahllaenge bis zum Gelaende (inf = kein Treffer), Strahlen aus
            `self.starts/self.dirs` (Glied-Rahmen), also mit der echten Kameralage gerechnet.
        capsules: optional (N, K, 2, 3) Endpunkte und (K,) Radien als Tupel, Weltrahmen.
        dt: Zeit seit dem letzten Bild [s].
        """
        e = self.err
        n, R = hit_dist.shape
        dt = self.mp.period_steps * self.step_dt if dt is None else dt
        self.time += dt
        # Odometrie-Drift und z-Versatz fortschreiben
        if e.odom_xy_rw > 0:
            self.odom_t[:, :2] += self._randn(n, 2) * e.odom_xy_rw * math.sqrt(dt)
        if e.odom_yaw_rw_deg > 0:
            self.odom_yaw += self._randn(n) * math.radians(e.odom_yaw_rw_deg) * math.sqrt(dt)
        if e.z_bias_sigma > 0:
            self.z_bias = e.z_bias_decay * self.z_bias + e.z_bias_rw * self._randn(n, 1) * e.z_bias_sigma

        cos = self.cos_axis.unsqueeze(0)
        depth = hit_dist * cos                                   # Tiefe entlang der optischen Achse
        valid = torch.isfinite(depth) & (depth >= e.d_min) & (depth <= e.d_max)
        info = {"rays": R, "in_range": valid.float().mean().item()}

        # Eigenverdeckung (in Weltkoordinaten, mit der wahren Lage)
        if e.occlusion and capsules is not None:
            ends, radii = capsules
            p1 = link_pos.unsqueeze(1) + _quat_apply(link_quat.unsqueeze(1), self.starts.unsqueeze(0))
            dw = _quat_apply(link_quat.unsqueeze(1), self.dirs.unsqueeze(0))
            seg = torch.where(torch.isfinite(hit_dist), hit_dist, e.d_max / cos).clamp(max=e.d_max / cos)
            d1 = dw * seg.unsqueeze(-1)
            occ = torch.zeros_like(valid)
            for kk in range(ends.shape[1]):
                a = ends[:, kk, 0].unsqueeze(1)
                b = ends[:, kk, 1].unsqueeze(1)
                occ |= segment_distance(p1, d1, a, b - a) < radii[kk]
            info["occluded"] = (occ & valid).float().mean().item()
            valid &= ~occ
        depth = torch.where(valid, depth, torch.full_like(depth, float("nan")))

        # fliegende Pixel an Tiefenspruengen
        if e.flying_prob > 0:
            depth, fly = _flying_pixels(depth, self.m.rays_h, self.m.rays_w, e.flying_prob,
                                        e.flying_thresh_abs, e.flying_thresh_rel, self.gen)
            info["flying"] = fly.float().mean().item()
        # Skalenfehler + Rauschen (Stereo: sigma waechst mit z^2)
        depth = depth * (1.0 + self.scale) + self._randn(n, R) * (e.sigma0 + self.k * depth * depth)
        # Ausfaelle
        drop = self._rand(n, R) < self.dropout
        valid = torch.isfinite(depth) & ~drop & (depth > 0)
        info["valid"] = valid.float().mean().item()

        # Punkt im Glied-Rahmen, wie die Kamera ihn misst (echte Strahlen, gemessene Tiefe) ...
        rng = depth / cos
        p = self.starts.unsqueeze(0) + self.dirs.unsqueeze(0) * rng.unsqueeze(-1)
        # ... und mit der SOLL-Lage der Kamera umgerechnet: Montagefehler je Kamera
        if self.err.mount_rot_sigma_deg > 0 or self.err.mount_pos_sigma > 0:
            per_cam = R // self.num_cams
            for c in range(self.num_cams):
                sl = slice(c * per_cam, (c + 1) * per_cam)
                o = self.cam_origin[c]
                p[:, sl] = torch.einsum("nij,nrj->nri", self.mount_R[:, c], p[:, sl] - o) + o \
                    + self.mount_t[:, c].unsqueeze(1)
        # geglaubte Lage des Glieds: Roll/Nick-Rauschen der IMU
        q = link_quat
        if e.attitude_sigma_deg > 0:
            rv = self._randn(n, 3) * math.radians(e.attitude_sigma_deg)
            rv[:, 2] = 0.0
            q = _quat_mul(_rotvec_to_quat(rv), link_quat)
        pw = link_pos.unsqueeze(1) + _quat_apply(q.unsqueeze(1), p)
        # in den Odometrie-Rahmen: D * p
        po = _rot_z(pw, self.odom_yaw) + self.odom_t.unsqueeze(1)
        po = torch.where(valid.unsqueeze(-1), po, torch.full_like(po, float("nan")))
        self.frames.append((po, self.time))
        keep = self.mp.persist_s + e.latency_frames * dt + 1e-6
        self.frames = [(f, t) for f, t in self.frames if self.time - t <= keep]
        self.last_info = info
        self.last_points_w = pw.detach()      # fuer Bilder/Fehlersuche (Weltrahmen, geglaubt)
        self.last_valid = valid
        return info

    # --- Karte bauen -----------------------------------------------------------
    def build(self, link_pos, link_quat):
        """Raster um die AKTUELLE wahre Lage bauen. Rueckgabe: points_w (N, G, 3) mit nan, valid (N, G)."""
        e, n, G = self.err, self.n, self.num_cells
        yaw = _yaw(link_quat)
        usable = self.frames[: len(self.frames) - e.latency_frames] if e.latency_frames > 0 else self.frames
        height = torch.full((n, G), float("nan"), device=self.dev)
        filled = torch.zeros(n, G, dtype=torch.bool, device=self.dev)
        env_off = (torch.arange(n, device=self.dev) * G).unsqueeze(1)
        for po, _ in reversed(usable):                       # neuestes Bild zuerst
            # zurueck in den Weltrahmen mit der heutigen Odometrie: D_now^-1 * p
            pr = _rot_z(po - self.odom_t.unsqueeze(1), -self.odom_yaw)
            loc = _rot_z(pr - link_pos.unsqueeze(1), -yaw)
            ix = torch.round((loc[..., 0] - self.x0) / self.mp.res)
            iy = torch.round((loc[..., 1] - self.y0) / self.mp.res)
            ok = torch.isfinite(loc).all(-1) & (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
            idx = (iy * self.nx + ix).long().clamp(0, G - 1) + env_off
            zz = torch.where(ok, pr[..., 2], torch.zeros_like(pr[..., 2]))
            s = torch.zeros(n * G, device=self.dev).index_add_(0, idx.flatten(), zz.flatten())
            c = torch.zeros(n * G, device=self.dev).index_add_(0, idx.flatten(), ok.float().flatten())
            s, c = s.view(n, G), c.view(n, G)
            new = (c > 0) & ~filled
            height = torch.where(new, s / c.clamp_min(1), height)
            filled |= new
        height = height + self.z_bias
        self.height = height
        xy = _rot_z(torch.cat([self.cells, torch.zeros(G, 1, device=self.dev)], -1).unsqueeze(0).expand(n, G, 3),
                    yaw) + link_pos.unsqueeze(1)
        pts = torch.cat([xy[..., :2], height.unsqueeze(-1)], dim=-1)
        return pts, filled


def _quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], dim=-1)


# =============================================================================
# Isaac-Lab-Anbindung
# =============================================================================

# Name der Karte -> (Sensorname, MountParams, ErrorParams, MapParams). Gefuellt von configure_*,
# gelesen beim ersten read_camera_map (gleicher Prozess).
_REGISTRY: dict[str, tuple] = {}


def dual_d435_pattern(cfg, device):
    """Strahlmuster beider D435 im Glied-Rahmen (Schnittstelle von Isaac Labs RayCaster)."""
    m = MountParams(**dict(cfg.mount))
    starts, dirs, _, _ = camera_rays(m, device)
    return starts, dirs


if HAVE_ISAACLAB:
    from collections.abc import Callable

    @configclass
    class DualD435PatternCfg(patterns.PatternBaseCfg):
        """Strahlmuster: ein Strahl je Pixel beider D435 (Reihenfolge Kamera, Zeile, Spalte)."""

        func: Callable = dual_d435_pattern
        mount: dict = {}


def _mount_dict(m: MountParams) -> dict:
    d = dict(vars(m))
    d["cameras"] = tuple(d["cameras"])
    return d


def configure_camera_heightmap(cfg, name: str = "hm_cam", mount: MountParams | None = None,
                               err: ErrorParams | None = None, mp: MapParams | None = None,
                               sensor_name: str | None = None):
    """RayCaster fuer beide D435 an `mount.link` anlegen und die Karte `name` registrieren.

    Nach `super().__post_init__()` der Env-Config aufrufen. Mehrere Karten koennen sich einen
    Sensor teilen (z. B. eine ideale und eine realistische): `sensor_name` angeben.
    """
    mount = mount or MountParams()
    err = err or ErrorParams()
    mp = mp or MapParams()
    sensor_name = sensor_name or name
    if getattr(cfg.scene, sensor_name, None) is None:
        ground = ["/World/ground"]
        hs = getattr(cfg.scene, "height_scanner", None)
        if hs is not None and getattr(hs, "mesh_prim_paths", None):
            ground = list(hs.mesh_prim_paths)
        sc = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/" + mount.link,
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
            ray_alignment="base",
            pattern_cfg=DualD435PatternCfg(mount=_mount_dict(mount)),
            mesh_prim_paths=ground,
            max_distance=2.0 * err.d_max,
            # 0: wird nur gerechnet, wenn die Daten gelesen werden (lazy_sensor_update), also im Takt der Karte
            update_period=0.0,
            debug_vis=False,
        )
        setattr(cfg.scene, sensor_name, sc)
    _REGISTRY[name] = (sensor_name, mount, err, mp)


def configure_truth_scanner(cfg, name: str = "hm_truth", mp: MapParams | None = None):
    """Referenz: senkrecht von oben im selben Raster wie die Kamerakarte (wie Katyas Scanner)."""
    mp = mp or MapParams()
    sc = copy.deepcopy(cfg.scene.height_scanner)
    sc.offset.pos = (mp.center_x, 0.0, 20.0)
    sc.pattern_cfg = patterns.GridPatternCfg(resolution=mp.res, size=mp.size)
    sc.update_period = 0.0
    sc.debug_vis = False
    setattr(cfg.scene, name, sc)


def _capsules(env, st):
    rob = env.scene["robot"]
    if "caps_ids" not in st:
        names = rob.body_names
        caps = []
        for a_names, a_off, b_names, b_off, rad in CAPSULES:
            for side in ("left", "right"):
                a = next((names.index(x.format(s=side)) for x in a_names if x.format(s=side) in names), None)
                b = next((names.index(x.format(s=side)) for x in b_names if x.format(s=side) in names), None)
                if a is not None and b is not None:
                    caps.append((a, a_off, b, b_off, rad))
        st["caps_ids"] = caps
        st["caps_r"] = torch.tensor([c[4] for c in caps], device=env.device)
        st["caps_a_off"] = torch.tensor([c[1] for c in caps], device=env.device)
        st["caps_b_off"] = torch.tensor([c[3] for c in caps], device=env.device)
        print(f"[camera_heightmap] Eigenverdeckung: {len(caps)} Kapseln", flush=True)
    caps = st["caps_ids"]
    if not caps:
        return None
    ia = [c[0] for c in caps]
    ib = [c[2] for c in caps]
    pa = rob.data.body_pos_w[:, ia] + _quat_apply(rob.data.body_quat_w[:, ia], st["caps_a_off"].unsqueeze(0))
    pb = rob.data.body_pos_w[:, ib] + _quat_apply(rob.data.body_quat_w[:, ib], st["caps_b_off"].unsqueeze(0))
    return torch.stack([pa, pb], dim=2), st["caps_r"]


def _state(env, name):
    store = env.__dict__.setdefault("_claas_hm", {})
    if name not in store:
        sensor_name, mount, err, mp = _REGISTRY[name]
        sensor = env.scene[sensor_name]
        hm = CameraHeightMap(env.num_envs, mount, err, mp, env.step_dt, device=env.device)
        if sensor.num_rays != hm.num_rays:
            raise RuntimeError(f"Sensor {sensor_name}: {sensor.num_rays} Strahlen, Karte erwartet {hm.num_rays}")
        rob = env.scene["robot"]
        store[name] = {"hm": hm, "sensor": sensor_name, "link_id": rob.find_bodies(mount.link)[0][0],
                       "step": None, "ep_len": None, "out": None}
    return store[name]


def update_camera_map(env, name: str = "hm_cam", force: bool = False):
    """Karte aktualisieren, wenn `period_steps` vergangen sind. Erkennt Episoden-Resets selbst.

    Alles im inference_mode: der Zustand wird an Ort und Stelle fortgeschrieben, und die
    Rollouts von rsl_rl laufen ohnehin im inference_mode (sonst Fehler "Inplace update to
    inference tensor outside InferenceMode").
    """
    with torch.inference_mode():
        return _update_camera_map(env, name, force)


def _update_camera_map(env, name, force):
    st = _state(env, name)
    hm: CameraHeightMap = st["hm"]
    step = int(env.common_step_counter)
    ep_len = env.episode_length_buf.clone()
    if st["step"] is not None and not force and step - st["step"] < hm.mp.period_steps and st["out"] is not None:
        # Zwischen zwei Bildern zurueckgesetzte Roboter: alte Karte gehoert zur alten Episode
        # (anderer Ort) -> sofort verwerfen, bis zum naechsten Bild gilt die Karte als leer.
        expected = st["ep_len"] + (step - st["step"])
        reset = (ep_len != expected).nonzero().flatten()
        if reset.numel():
            hm.reset(reset)
            pts, valid = st["out"]
            valid = valid.clone()
            valid[reset] = False
            st["out"] = (pts, valid)
            st["ep_len"][reset] = ep_len[reset] - (step - st["step"])
        return st
    # Reset seit der letzten Aktualisierung? Dann waere ep_len kleiner als erwartet.
    if st["step"] is not None:
        expected = st["ep_len"] + (step - st["step"])
        reset = (ep_len != expected).nonzero().flatten()
        hm.reset(reset)
    dt = hm.mp.period_steps * env.step_dt if st["step"] is None else max(step - st["step"], 1) * env.step_dt
    sensor = env.scene[st["sensor"]]
    data = sensor.data
    rob = env.scene["robot"]
    lp = rob.data.body_pos_w[:, st["link_id"]]
    lq = rob.data.body_quat_w[:, st["link_id"]]
    # Strahllaenge aus den Treffern (inf = kein Treffer). Die Strahlen des Sensors sind dieselben
    # wie hm.starts/hm.dirs, die Lage ist data.pos_w/quat_w (= Glied, Versatz 0).
    starts_w = data.pos_w.unsqueeze(1) + _quat_apply(data.quat_w.unsqueeze(1), hm.starts.unsqueeze(0))
    dirs_w = _quat_apply(data.quat_w.unsqueeze(1), hm.dirs.unsqueeze(0))
    hits = data.ray_hits_w
    dist = ((hits - starts_w) * dirs_w).sum(-1)
    dist = torch.where(torch.isfinite(hits).all(-1), dist, torch.full_like(dist, float("inf")))
    caps = _capsules(env, st) if hm.err.occlusion else None
    hm.capture(data.pos_w, data.quat_w, dist, caps, dt=dt)
    st["out"] = hm.build(lp, lq)
    st["step"], st["ep_len"] = step, ep_len
    return st


def read_camera_map(env, name: str = "hm_cam"):
    """Ersatz fuer katya/k8_local_map.read_local_map: (points_w (N, 1491, 3), valid (N, 1491)).

    z ist nan, wo nichts gemessen wurde. x, y sind die Zellmitten um die aktuelle Lage.
    """
    st = update_camera_map(env, name)
    return st["out"]


FOOT_SOLE = 0.035      # ankle_roll_link -> Sohle (Kollisionskugeln z = -0,03, r = 5 mm, g1_23dof_rev_1_0.urdf)


def camera_height_scan(env, name: str = "hm_cam", offset: float = 0.5, fill: float | None = None):
    """Beobachtungsterm wie mdp.height_scan: Glied-Hoehe - Boden - offset.

    Luecken (nicht gesehen, nach Reset noch leer): Boden unter dem tieferen Fuss aus der
    Kinematik (geht auch am echten Roboter). Der fruehere Fuellwert -1 bedeutet fuer eine
    L3-Policy "Wand 0,5 m ueber der Brust" und liess sie in 0,3 s stuerzen (H1, 01.12.).
    fill=Zahl erzwingt den alten Festwert.
    """
    st = update_camera_map(env, name)
    pts, valid = st["out"]
    rob = env.scene["robot"]
    z = rob.data.body_pos_w[:, st["link_id"], 2].unsqueeze(1)
    h = z - pts[..., 2] - offset
    if fill is None:
        if "feet_ids" not in st:
            st["feet_ids"] = rob.find_bodies(".*_ankle_roll_link")[0]
        ground = rob.data.body_pos_w[:, st["feet_ids"], 2].min(dim=1, keepdim=True).values - FOOT_SOLE
        gap = (z - ground - offset).expand_as(h)
    else:
        gap = torch.full_like(h, fill)
    ok = valid & torch.isfinite(h)
    return torch.where(ok, h, gap).clamp(-1.0, 1.0)


def map_error_stats(est, est_valid, truth, region_x=None, edge_bins=None):
    """Fehler der Kartenhoehe gegen die Referenz (beide (N, G)). Rueckgabe: dict mit floats."""
    t_ok = torch.isfinite(truth)
    m = est_valid & t_ok & torch.isfinite(est)
    err = (est - truth)[m]
    out = {"abdeckung": (m.float().sum() / t_ok.float().sum().clamp_min(1)).item(), "n": int(m.sum())}
    if err.numel():
        a = err.abs()
        out.update({"bias_m": err.mean().item(), "rmse_m": err.pow(2).mean().sqrt().item(),
                    "mae_m": a.mean().item(), "p95_m": a.quantile(0.95).item() if a.numel() < 16_000_000 else None,
                    "ausreisser_5cm": (a > 0.05).float().mean().item()})
    return out


def camera_map_stats(env, name: str = "hm_cam", truth_name: str = "hm_truth"):
    """Fehlerstatistik der Kamerakarte gegen die Referenz von oben (gleiches Raster)."""
    st = update_camera_map(env, name)
    pts, valid = st["out"]
    truth = env.scene[truth_name].data.ray_hits_w[..., 2]
    return map_error_stats(pts[..., 2], valid, truth)
