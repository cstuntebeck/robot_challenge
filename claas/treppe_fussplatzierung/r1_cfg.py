"""R1: Strafe fuer Sohlenpunkte ohne Stuetze (Claas, 02.12.2026).

Ideenpapier docs/IDEEN_FUSSPLATZIERUNG.md, Experiment R1. Grundlage M0 (Job 9604502): L3 setzt den Fuss
6-10 cm neben die Trittmitte, beim Abstieg haengen bis 21 % der Sohle ueber der Kante.

Genau EINE Variable gegenueber L3 (cpr/claas_g1_23dof_eds.py, G23TeacherEdsEnvCfg): ein neuer Reward-Term
  sohle_ohne_stuetze   Gewicht -1,0
Er zaehlt je Fuss mit Bodenkontakt (Kontaktkraft z > 10 N) den Anteil der 9 Sohlenpunkte (wie M0 und K1:
x -0,060/0,0375/0,135, y -0,03/0/0,03, z -0,035 m im ankle_roll_link), unter denen der Boden mehr als
1,5 cm tiefer liegt. Summe ueber beide Fuesse, also 0 (alles gestuetzt) bis 2. Privilegiert: Bodenhoehe per
Raycast auf das echte Gelaende-Mesh, die Policy sieht davon nichts zusaetzlich.

Beobachtungen, Gelaende, DR und Curricula wie L3. Actor und Critic haben dieselbe Groesse wie L3, der
L3-Checkpoint laedt also 1:1 und die L3-Play-Tasks (TeacherEds-Play-*) passen auch fuer R1-Checkpoints.
"""

import torch

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply
from isaaclab.utils.warp import raycast_mesh

from cpr import claas_g1_23dof_eds as eds

FUESSE = ["left_ankle_roll_link", "right_ankle_roll_link"]  # feste Reihenfolge fuer Roboter und Kontaktsensor
SOHLE = [(x, y, -0.035) for x in (-0.060, 0.0375, 0.135) for y in (-0.030, 0.0, 0.030)]
OHNE_STUETZE = 0.015  # m: Boden so viel tiefer als der Sohlenpunkt = keine Stuetze
KONTAKT_N = 10.0
GEWICHT = -1.0


def sohle_ohne_stuetze(env, asset_cfg=SceneEntityCfg("robot", body_names=FUESSE, preserve_order=True),
                       sensor_cfg=SceneEntityCfg("contact_forces", body_names=FUESSE, preserve_order=True),
                       scanner_name: str = "height_scanner", tiefe: float = OHNE_STUETZE,
                       kontakt_n: float = KONTAKT_N):
    """Anteil der Sohlenpunkte ohne Stuetze, je Fuss mit Kontakt, summiert ueber beide Fuesse (0..2)."""
    st = env.__dict__.setdefault("_claas_r1", {})
    if "sohle" not in st:
        scanner = env.scene[scanner_name]
        st["mesh"] = scanner.meshes[scanner.cfg.mesh_prim_paths[0]]
        st["sohle"] = torch.tensor(SOHLE, device=env.device)
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids]  # (n,2,3)
    q = asset.data.body_link_quat_w[:, asset_cfg.body_ids]  # (n,2,4)
    n, f = pos.shape[:2]
    k = st["sohle"].shape[0]
    pts = pos[:, :, None] + quat_apply(q[:, :, None].expand(n, f, k, 4).reshape(-1, 4),
                                       st["sohle"].expand(n, f, k, 3).reshape(-1, 3)).reshape(n, f, k, 3)
    start = pts.reshape(-1, 3).clone()
    start[:, 2] = 50.0
    rich = torch.zeros_like(start)
    rich[:, 2] = -1.0
    hits = raycast_mesh(start[None].contiguous(), rich[None].contiguous(), mesh=st["mesh"])[0][0]
    boden = torch.nan_to_num(hits[:, 2], nan=-1e3, posinf=-1e3, neginf=-1e3).reshape(n, f, k)
    ohne = (boden < pts[..., 2] - tiefe).float().mean(-1)  # (n,2)
    kontakt = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > kontakt_n
    return torch.nan_to_num(ohne * kontakt.float()).sum(dim=1)


def _r1(cfg, gewicht=GEWICHT):
    # SceneEntityCfg muss in params stehen, sonst loest der RewardManager body_ids nicht auf
    cfg.rewards.sohle_ohne_stuetze = RewTerm(func=sohle_ohne_stuetze, weight=gewicht, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=FUESSE, preserve_order=True),
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FUESSE, preserve_order=True)})


@configclass
class R1StuetzeEnvCfg(eds.G23TeacherEdsEnvCfg):
    """R1: L3 + Strafe fuer Sohlenpunkte ohne Stuetze (Gewicht -1,0). Start: L3-Checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        _r1(self)
