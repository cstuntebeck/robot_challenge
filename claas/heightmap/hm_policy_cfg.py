"""Policy-Configs mit der Kamera-Hoehenkarte (Laeufe H1-H5), Claas 01.12.2026.

Grundlage ist L3 (cpr/claas_g1_23dof_eds.py, G23TeacherEdsEnvCfg): Die Policy sieht eine
Hoehenkarte im EDS-Raster (11 x 15 = 165 Werte, 1/14 m, -0,3..+0,7 m vor torso_link),
der Critic die exakte Karte. Hier wird NUR der Beobachtungsterm `height_scan` der Policy
ausgetauscht: statt der kuenstlich verrauschten Karte (height_scan_eds_est) kommt die Karte
aus der D435 vor der Brust (camera_heightmap.py), im selben Raster. Netzgroesse und
Reihenfolge der Eingaenge bleiben gleich -> Weitertraining direkt ab dem L3-Checkpoint.

Laeufe (je eine Variable gegenueber L3):
  H1   Eval ohne Policy-Update, Treppen, alle Gelaendestufen: L3 mit vier Karten
       (exakt | EDS-artig wie im Training | Kamera ideal | Kamera realistisch)
  H2   L3 weitertrainiert mit Kamera realistisch
  H3   wie H2 mit Kamera ideal (nur Sichtfeld + Verdeckung)
  H4   wie H2 mit doppelten Fehlern (Robustheitsreserve fuer den echten Roboter)
  H5   = H2, anderer Seed (in der Kette ueber --seed)
"""

import os

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from claas.heightmap import camera_heightmap as chm
from cpr import claas_g1_23dof as g23
from cpr import claas_g1_23dof_eds as eds

# Kamera-Karte im EDS-Raster (identische Formel wie eds._eds_scanner -> gleiche 165 Zellen)
EDS_MAP = chm.MapParams(res=eds.EDS_RES, size=eds.EDS_SIZE, center_x=eds.EDS_CENTER_X, period_steps=eds.HM_PERIOD)
# 7-cm-Zellen brauchen weniger Strahlen als das 2-cm-Raster; spart Speicher bei 4096 Robotern
MOUNT = chm.MountParams(rays_w=64, rays_h=36)
ERR_DOPPELT = chm.ErrorParams(
    sigma0=0.004, k_range=(0.004, 0.016), scale_sigma=0.02, dropout_range=(0.0, 0.10),
    mount_pos_sigma=0.02, mount_rot_sigma_deg=2.0, attitude_sigma_deg=0.6, latency_frames=2,
    odom_xy_rw=0.04, odom_yaw_rw_deg=2.0, z_bias_sigma=0.04)

# Staerkere Kamera-Robustheit (H8, 03.12.): Sim2Sim zeigte Gier-Drift auf Treppen durch den
# Montagefehler (1 cm / 1 Grad). H8 trainiert mit 2 cm / 3 Grad, IMU-Lage 0,6 Grad, 2 Bilder Latenz.
ERR_ROBUST = chm.ErrorParams(mount_pos_sigma=0.02, mount_rot_sigma_deg=3.0, attitude_sigma_deg=0.6,
                             latency_frames=2)
ERR_PROFILE = {"real": chm.ErrorParams, "robust": lambda: ERR_ROBUST, "doppelt": lambda: ERR_DOPPELT}


def _err_real() -> chm.ErrorParams:
    """Fehlermodell der HmCamReal-Tasks. Umgebungsvariable HM_ERR_PROFIL=real|robust|doppelt
    (Standard real = wie H6), damit ohne neuen Task-Namen andere Fehlerstaerken trainiert werden."""
    name = os.environ.get("HM_ERR_PROFIL", "real")
    print(f"[hm_policy_cfg] Kamera-Fehlermodell: {name}")
    return ERR_PROFILE[name]()


def _camera_policy(cfg, err: chm.ErrorParams, name="hm_cam_eds"):
    """Policy-Beobachtung height_scan durch die Kamera-Karte ersetzen (Critic bleibt exakt)."""
    chm.configure_camera_heightmap(cfg, name, mount=MOUNT, err=err, mp=EDS_MAP)
    # gleicher Platz im Beobachtungsvektor (Attribut wird ersetzt, nicht neu angehaengt)
    cfg.observations.policy.height_scan = ObsTerm(func=chm.camera_height_scan, params={"name": name})


def _eval(cfg):
    """Wie der Robustheitstest E0 (keine Updates, volle Befehle), aber Treppen auf allen Stufen."""
    g23._eval_base(cfg)
    cfg.scene.terrain.max_init_terrain_level = None      # Roboter gleichmaessig auf alle Stufen


# --- Training --------------------------------------------------------------------------

@configclass
class HmCamRealEnvCfg(eds.G23TeacherEdsEnvCfg):
    """H2: L3 + Kamera-Karte realistisch."""

    def __post_init__(self):
        super().__post_init__()
        _camera_policy(self, _err_real())


@configclass
class HmCamIdealEnvCfg(eds.G23TeacherEdsEnvCfg):
    """H3: L3 + Kamera-Karte ideal (nur Sichtfeld und Eigenverdeckung)."""

    def __post_init__(self):
        super().__post_init__()
        _camera_policy(self, chm.ErrorParams.ideal())


@configclass
class HmCamDoppeltEnvCfg(eds.G23TeacherEdsEnvCfg):
    """H4: L3 + Kamera-Karte mit doppelten Fehlern."""

    def __post_init__(self):
        super().__post_init__()
        _camera_policy(self, ERR_DOPPELT)


# --- Eval H1 (keine Policy-Updates) ------------------------------------------------------

@configclass
class HmEvalExaktCfg(eds.G23TeacherEdsExactEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _eval(self)


@configclass
class HmEvalEdsCfg(eds.G23TeacherEdsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _eval(self)


@configclass
class HmEvalCamIdealCfg(HmCamIdealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _eval(self)


@configclass
class HmEvalCamRealCfg(HmCamRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _eval(self)


# --- Abspielen (Videos) --------------------------------------------------------------------

@configclass
class HmCamRealPlayStairsMidCfg(g23.G23PlayStairsMidCfg):
    def __post_init__(self):
        super().__post_init__()
        eds._eds(self)
        _camera_policy(self, _err_real())


# Task-Namen stehen in claas/unitree_run.py (dort nur als Text, weil Isaac Lab erst nach dem
# App-Start importiert werden darf): Unitree-G1-Claas-23-HmCam* und Unitree-G1-Claas-23-HmEval-*.
