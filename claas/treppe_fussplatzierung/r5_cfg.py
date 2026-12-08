"""R5: Fussfreiheit vor der Stufe (Claas, 08.12.2026).

Ideenpapier docs/IDEEN_FUSSPLATZIERUNG.md, Experiment R5. Grundlage R4 (Job 9620030): Eine Strafe auf die
Kontaktkraft beim Anstossen senkte die Anstoesse um 40 %, bremste aber den Aufstieg (15 cm 42 -> 3 %).
R5 setzt deshalb vor dem Kontakt an: Der schwingende Fuss soll vor der Setzstufe hoch genug sein.

Genau EINE Variable gegenueber R1 (r1_cfg.R1StuetzeEnvCfg, NICHT R4): ein neuer Reward-Term
  fussfreiheit_vorn   Gewicht -5,0
Je Fuss ohne Bodenkontakt (Kontaktkraft z < 10 N): Bodenhoehe per Raycast an 3 Punkten von der Fussspitze bis
10 cm davor (in Blickrichtung des Fusses, waagerecht). Fehlbetrag = max(0, hoechster Boden + 3 cm - Hoehe der
Sohlenspitze), gekappt bei 10 cm, mal tanh(5 x waagerechte Fussgeschwindigkeit) (nur wenn der Fuss nach vorn
schwingt, wie Unitrees foot_clearance_reward). Summe ueber beide Fuesse in Metern.
Auf ebenem Boden ist der Term 0, sobald der Fuss 3 cm hoch ist; die bestehende Fussfreiheit bleibt unveraendert.

Privilegiert (Raycast auf das echte Gelaende), die Policy sieht nichts Neues. Actor und Critic wie L3/R1,
der R1-Checkpoint laedt 1:1, die L3-Play-Tasks passen.
"""

import torch

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply
from isaaclab.utils.warp import raycast_mesh

from claas.treppe_fussplatzierung import r1_cfg

FUESSE = r1_cfg.FUESSE
SPITZE = (0.135, 0.0, -0.035)  # vorderste Sohlenpunkte wie in R1/M0, Mitte
VORAUS = (0.0, 0.05, 0.10)  # m vor der Spitze, waagerecht in Fussrichtung
ABSTAND = 0.03  # m Sicherheitsabstand ueber dem hoechsten Boden
KAPPE = 0.10  # m
KONTAKT_N = r1_cfg.KONTAKT_N
GEWICHT = -5.0


def fussfreiheit_vorn(env, asset_cfg=SceneEntityCfg("robot", body_names=FUESSE, preserve_order=True),
                      sensor_cfg=SceneEntityCfg("contact_forces", body_names=FUESSE, preserve_order=True),
                      scanner_name: str = "height_scanner", abstand: float = ABSTAND, kappe: float = KAPPE,
                      kontakt_n: float = KONTAKT_N, tanh_mult: float = 5.0):
    """Fehlbetrag der Sohlenspitze unter (hoechster Boden bis 10 cm voraus + abstand), je schwingendem Fuss, in m."""
    st = env.__dict__.setdefault("_claas_r5", {})
    if "mesh" not in st:
        scanner = env.scene[scanner_name]
        st["mesh"] = scanner.meshes[scanner.cfg.mesh_prim_paths[0]]
        st["spitze"] = torch.tensor(SPITZE, device=env.device)
        st["voraus"] = torch.tensor(VORAUS, device=env.device)
        st["ex"] = torch.tensor((1.0, 0.0, 0.0), device=env.device)
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids]  # (n,2,3)
    q = asset.data.body_link_quat_w[:, asset_cfg.body_ids]  # (n,2,4)
    n, f = pos.shape[:2]
    qf = q.reshape(-1, 4)
    spitze = (pos.reshape(-1, 3) + quat_apply(qf, st["spitze"].expand(n * f, 3))).reshape(n, f, 3)
    vor = quat_apply(qf, st["ex"].expand(n * f, 3)).reshape(n, f, 3)
    vor[..., 2] = 0.0
    vor = vor / vor.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    k = st["voraus"].shape[0]
    pts = spitze[:, :, None] + vor[:, :, None] * st["voraus"][None, None, :, None]  # (n,2,k,3)
    start = pts.reshape(-1, 3).clone()
    start[:, 2] = 50.0
    rich = torch.zeros_like(start)
    rich[:, 2] = -1.0
    hits = raycast_mesh(start[None].contiguous(), rich[None].contiguous(), mesh=st["mesh"])[0][0]
    boden = torch.nan_to_num(hits[:, 2], nan=-1e3, posinf=-1e3, neginf=-1e3).reshape(n, f, k).amax(-1)
    fehl = (boden + abstand - spitze[..., 2]).clamp(0.0, kappe)  # (n,2)
    schwung = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] < kontakt_n
    v = torch.tanh(tanh_mult * asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1))
    return torch.nan_to_num(fehl * v * schwung.float()).sum(dim=1)


@configclass
class R5FreiheitEnvCfg(r1_cfg.R1StuetzeEnvCfg):
    """R5: R1 + Strafe fuer zu tiefe Fussspitze vor der Stufe (Gewicht -5,0). Start: letzter R1-Checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        # SceneEntityCfg muss in params stehen, sonst loest der RewardManager body_ids nicht auf
        self.rewards.fussfreiheit_vorn = RewTerm(func=fussfreiheit_vorn, weight=GEWICHT, params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FUESSE, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FUESSE, preserve_order=True)})
