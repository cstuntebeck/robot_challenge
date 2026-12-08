"""S1: G1 (23 DoF) mit Schuh-Kollisionsform, Training ab L3 (Claas, 08.12.2026).

Ideenpapier docs/IDEEN_FUSSPLATZIERUNG.md, Schritt S1. Geometrie und URDF-Erzeugung: schuh_geometrie.py.

Genau EINE Variable gegenueber L3 (cpr/claas_g1_23dof_eds.py, G23TeacherEdsEnvCfg): der Schuh.
  - Kollisionsform jedes Fusses: 4 Quader (Umriss 23,9 cm, Sohle Ferse 2,1 / Ballen 1,6 cm, Spitze 1 cm
    aufgebogen) statt der 4 kleinen Kugeln der nackten Sohle. Im Video als weisse Sohle sichtbar.
  - Fussmasse +0,22 kg je Seite (Annahme, nicht gewogen).
  - Folgeanpassungen, damit die Haltung wie bei L3 bleibt: Starthoehe und Ziel des base_height-Rewards
    jeweils + mittlere Sohlendicke (1,85 cm). Ohne das wuerde die Policy 2 cm tiefer in die Knie gehen.
Beobachtungen, Gelaende, DR, Curricula, Netze wie L3: der L3-Checkpoint laedt 1:1.

Nicht geaendert (bewusst): feet_clearance-Ziel (bezieht sich auf den ankle_roll_link; die Schuhsohle hebt
dadurch ~2 cm weniger an als die nackte Sohle), Reibung und Kontaktsteifigkeit (S2).

Tasks (claas/unitree_run.py):
  Unitree-G1-Claas-23-S1-Schuh                 Training ab L3
  Unitree-G1-Claas-23-S1-Schuh-Play-StairsEasy / -StairsMid / -FlatPush   Videos MIT Schuh
  Unitree-G1-Claas-23-S1R1-Schuh-Stuetze       vorbereitet: S1 + R1-Reward mit Sohlenpunkten des Schuhs
"""

import os

import torch

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from claas.schuh_s1 import schuh_geometrie as sg
from cpr import claas_g1_23dof as g23
from cpr import claas_g1_23dof_eds as eds

HIER = os.path.dirname(os.path.abspath(__file__))
MODELL_DIR = os.path.join(HIER, "modell")        # erzeugte URDF + Link auf die Meshes (nicht im Git)
USD_DIR = os.path.join(HIER, "usd")              # USD-Cache des Importers (nicht im Git)

URDF_SCHUH = sg.urdf_erzeugen(g23.URDF, MODELL_DIR)

_x, _y, _z = g23.G1_23DOF_CFG.init_state.pos
G1_23DOF_SCHUH_CFG = g23.G1_23DOF_CFG.replace(
    spawn=g23.G1_23DOF_CFG.spawn.replace(
        asset_path=URDF_SCHUH, usd_dir=USD_DIR, usd_file_name=f"g1_23dof_schuh_{sg.VERSION}.usd"),
    init_state=g23.G1_23DOF_CFG.init_state.replace(pos=(_x, _y, _z + sg.SOHLE_MITTEL)),
)


def _schuh(cfg):
    """Roboter mit Schuh einsetzen; base_height-Ziel um die Sohlendicke anheben."""
    cfg.scene.robot = G1_23DOF_SCHUH_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    bh = getattr(cfg.rewards, "base_height", None)
    if bh is not None and "target_height" in bh.params:
        bh.params["target_height"] = bh.params["target_height"] + sg.SOHLE_MITTEL


@configclass
class S1SchuhEnvCfg(eds.G23TeacherEdsEnvCfg):
    """S1: L3 + Schuh (Kollisionsform, Masse). Start: L3-Checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        _schuh(self)


@configclass
class S1SchuhPlayStairsEasyCfg(eds.G23TeacherEdsPlayStairsEasyCfg):
    def __post_init__(self):
        super().__post_init__()
        _schuh(self)


@configclass
class S1SchuhPlayStairsMidCfg(eds.G23TeacherEdsPlayStairsMidCfg):
    def __post_init__(self):
        super().__post_init__()
        _schuh(self)


@configclass
class S1SchuhPlayFlatPushCfg(eds.G23TeacherEdsPlayFlatPushCfg):
    def __post_init__(self):
        super().__post_init__()
        _schuh(self)


# --- vorbereitet, noch nicht gestartet: R1 mit Sohlenpunkten des Schuhs -------------------------------

SOHLE_SCHUH = sg.sohlenpunkte_schuh()


def sohle_ohne_stuetze_schuh(env, asset_cfg=None, sensor_cfg=None, scanner_name: str = "height_scanner",
                             tiefe: float = 0.015, kontakt_n: float = 10.0):
    """Wie r1_cfg.sohle_ohne_stuetze, aber mit den 9 Sohlenpunkten des Schuhs statt der nackten Sohle."""
    from claas.treppe_fussplatzierung import r1_cfg  # erst hier, r1_cfg wird im Nachbar-Thread weiterentwickelt

    st = env.__dict__.setdefault("_claas_r1", {})
    if "sohle" not in st:
        scanner = env.scene[scanner_name]
        st["mesh"] = scanner.meshes[scanner.cfg.mesh_prim_paths[0]]
        st["sohle"] = torch.tensor(SOHLE_SCHUH, device=env.device)
    return r1_cfg.sohle_ohne_stuetze(env, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg, scanner_name=scanner_name,
                                     tiefe=tiefe, kontakt_n=kontakt_n)


@configclass
class S1R1SchuhStuetzeEnvCfg(S1SchuhEnvCfg):
    """S1 + R1 (Gewicht -1,0) mit Sohlenpunkten des Schuhs. Start: S1-Checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        fuesse = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.rewards.sohle_ohne_stuetze = RewTerm(func=sohle_ohne_stuetze_schuh, weight=-1.0, params={
            "asset_cfg": SceneEntityCfg("robot", body_names=fuesse, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=fuesse, preserve_order=True)})
