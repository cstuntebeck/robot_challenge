"""R4: Strafe fuer Anstossen an der Stufenkante (Claas, 03.12.2026).

Ideenpapier docs/IDEEN_FUSSPLATZIERUNG.md, Experiment R4. Start ist R1 (Job 9609395), weil R1 die
Platzierung verbessert hat, aber mehr Anstoesse beim Aufstieg (2,5 -> 3,0 pro Meter) und weniger
Vorankommen bei 15-18 cm zeigte (M0, Job 9609397).

Genau EINE Variable gegenueber R1 (r1_cfg.R1StuetzeEnvCfg): ein neuer Reward-Term
  fuss_anstossen   Gewicht -1,0
Wie feet_stumble aus legged_gym: Fuss zaehlt als angestossen, wenn die waagerechte Kontaktkraft mehr als
doppelt so gross ist wie die senkrechte. Wert = Anzahl angestossener Fuesse (0..2). Dieselbe Definition wie
die Kennzahl "Anstoesse" in M0 (dort zusaetzlich > 20 N, hier ebenfalls, damit Rauschen nicht zaehlt).

Actor und Critic wie L3/R1, der R1-Checkpoint laedt 1:1, die L3-Play-Tasks passen.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from claas.treppe_fussplatzierung import r1_cfg

FUESSE = r1_cfg.FUESSE
GEWICHT = -1.0
MIN_N = 20.0  # N: kleinere waagerechte Kraefte sind Rauschen


def fuss_anstossen(env, sensor_cfg=SceneEntityCfg("contact_forces", body_names=FUESSE), faktor: float = 2.0,
                   min_n: float = MIN_N):
    """Anzahl Fuesse, deren waagerechte Kontaktkraft > faktor x senkrechte (und > min_n) ist."""
    f = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    fxy = f[..., :2].norm(dim=-1)
    return ((fxy > faktor * f[..., 2].abs()) & (fxy > min_n)).float().sum(dim=1)


@configclass
class R4AnstossenEnvCfg(r1_cfg.R1StuetzeEnvCfg):
    """R4: R1 + Strafe fuer Anstossen (Gewicht -1,0). Start: letzter R1-Checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.fuss_anstossen = RewTerm(func=fuss_anstossen, weight=GEWICHT, params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FUESSE, preserve_order=True)})
