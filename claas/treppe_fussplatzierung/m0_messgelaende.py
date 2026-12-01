"""M0 Fussplatzierung: Messgelaende und Play-Configs fuer L3 und L1 (Claas, 01.12.2026).

Nur fuer die Auswertung, kein Training. Gelaende: 24 Spalten, je eine Kombination aus
Richtung (auf/ab) x Stufenhoehe (8/12/15/18 cm) x Stufentiefe (26/30/35 cm), eine Reihe.
Jeder Roboter startet in der Mitte seiner Kachel mit Blick nach +x und laeuft mit 0,5 m/s
geradeaus. Bei gleichen Anteilen bekommt Spalte i genau Untergelaende i (Isaac Labs
_generate_curriculum_terrains), Roboter i landet in Spalte floor(i * 24 / num_envs).

Erst nach dem App-Start importieren.
"""

import isaaclab.terrains as terrain_gen
from isaaclab.utils import configclass

from cpr import claas_g1_23dof_eds as eds  # L3
from cpr import claas_g1_23dof_teacher as teach  # L1
from cpr.cd1_robust import STAIRS_TERRAINS_CFG

RICHTUNGEN = ("auf", "ab")
HOEHEN = (0.08, 0.12, 0.15, 0.18)
TIEFEN = (0.26, 0.30, 0.35)
GESCHWINDIGKEIT = 0.5  # m/s geradeaus
PLATTFORM = 2.0  # m, Startflaeche in der Kachelmitte


def spalten():
    """Liste (Name, Richtung, Hoehe, Tiefe) in Spaltenreihenfolge."""
    out = []
    for r in RICHTUNGEN:
        for h in HOEHEN:
            for w in TIEFEN:
                out.append((f"{r}_h{round(h * 100):02d}_t{round(w * 100):02d}", r, h, w))
    return out


def _untergelaende():
    sub = {}
    n = len(spalten())
    for name, r, h, w in spalten():
        # Pyramide: Mitte oben, Roboter laeuft hinunter. Grube (inverted): Mitte unten, Roboter laeuft hinauf.
        klasse = (terrain_gen.MeshInvertedPyramidStairsTerrainCfg if r == "auf"
                  else terrain_gen.MeshPyramidStairsTerrainCfg)
        sub[name] = klasse(proportion=1.0 / n, step_height_range=(h, h), step_width=w,
                           platform_width=PLATTFORM, border_width=0.0, holes=False)
    return sub


def messgelaende(cfg, num_envs=96):
    gen = STAIRS_TERRAINS_CFG.replace(num_rows=1, num_cols=len(spalten()), curriculum=True,
                                      difficulty_range=(0.0, 1.0), sub_terrains=_untergelaende())
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.scene.num_envs = num_envs
    for name in ("terrain_levels", "lin_vel_cmd_levels", "ang_vel_cmd_levels", "dr_level"):
        if hasattr(cfg.curriculum, name):
            setattr(cfg.curriculum, name, None)
    cmd = cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (GESCHWINDIGKEIT, GESCHWINDIGKEIT)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (1e6, 1e6)
    cmd.debug_vis = False
    cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    for name in ("push_robot", "actuator_gains"):
        if hasattr(cfg.events, name):
            setattr(cfg.events, name, None)


@configclass
class M0MessungL3Cfg(eds.G23TeacherEdsPlayStairsEasyCfg):
    """L3: Policy sieht die gestoerte EDS-Karte (wie im Training)."""

    def __post_init__(self):
        super().__post_init__()
        messgelaende(self)


@configclass
class M0MessungL1Cfg(teach.G23TeacherPlayStairsEasyCfg):
    """L1: Policy sieht das exakte 187er-Hoehenraster (Vergleich: perfekte Wahrnehmung)."""

    def __post_init__(self):
        super().__post_init__()
        messgelaende(self)
