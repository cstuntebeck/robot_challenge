"""P1: Critic mit privilegierten Infos (Claas, 01.12.2026).

Vorlesung RL_v2 (Dennis Bank), Folie 12: Der Critic laeuft nur im Training und darf deshalb
Groessen sehen, die der echte Roboter nicht messen kann. Bisher (L3) sieht er dieselbe
Propriozeption wie die Policy plus die exakte Hoehenkarte. Hier bekommt er zusaetzlich:

  friction_feet     2  Haftreibung je Fuss (ankle_roll_link), wie von der DR gezogen
  mass_delta        1  zusaetzliche Masse gegenueber dem Nominalmodell [kg] / 3
  contact_feet      6  Kontaktkraft je Fuss (x, y, z) im Rumpf-Gierrahmen / Gewichtskraft

Nur EINE Variable gegenueber L3 (cpr/claas_g1_23dof_eds.py, G23TeacherEdsEnvCfg):
die Critic-Beobachtung. Policy, Rewards, Gelaende, DR, Curricula bleiben gleich.

Laden ab L3: Die neuen 9 Eingaenge haengen HINTER den bisherigen Critic-Eingaengen. Der
Resume-Patch aus cpr/claas_g1_23dof_teacher.py fuellt die zusaetzlichen Spalten der ersten
Critic-Schicht (critic.0.weight) mit 0 auf. Der Critic startet also mit genau der L3-Wertfunktion
und lernt die Gewichte der neuen Eingaenge von 0 aus. Der Actor ist unveraendert. Keine
Beobachtungs-Normalisierung (empirical_normalization=False), also nichts weiter anzupassen.
Wie bei L3 startet der Optimizer neu.
"""

import torch

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from cpr import claas_g1_23dof_eds as eds
from cpr.unitree_g1_perceptive import _history_per_term  # nur gelesen

ROBOT = SceneEntityCfg("robot")
FEET = SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*")
FOOT_BODIES = ".*ankle_roll.*"
G = 9.81
PRIV_TERMS = ("friction_feet", "mass_delta", "contact_feet")


def _static_cache(env, key):
    """Reibung und Masse werden von der DR einmal beim Start ('startup') gezogen. Isaac Lab ruft die
    Beobachtungen aber schon VOR den Startup-Events einmal auf (Dimensionen bestimmen). Darum in den
    ersten Schritten neu lesen, danach aus dem Cache. Steht das Event nicht auf 'startup', immer neu."""
    st = env.__dict__.setdefault("_claas_priv", {})
    ev = getattr(env.cfg.events, {"friction": "physics_material", "mass": "add_base_mass"}[key], None)
    static = ev is None or getattr(ev, "mode", "startup") == "startup"
    if key in st and static and env.common_step_counter > 2:
        return st, True
    return st, False


def _shape_slices(asset):
    """Index-Bereiche der Kollisionsformen je Koerper (wie in Isaac Labs randomize_rigid_body_material)."""
    counts = []
    for link_path in asset.root_physx_view.link_paths[0]:
        view = asset._physics_sim_view.create_rigid_body_view(link_path)
        counts.append(view.max_shapes)
    starts = [sum(counts[:i]) for i in range(len(counts))]
    return [(s, s + c) for s, c in zip(starts, counts)]


def friction_feet(env, asset_cfg=ROBOT, body_names=FOOT_BODIES):
    """Haftreibungszahl je Fuss (Mittel ueber dessen Kollisionsformen). Fallback: Mittel aller Formen."""
    st, hit = _static_cache(env, "friction")
    if not hit:
        asset = env.scene[asset_cfg.name]
        mat = asset.root_physx_view.get_material_properties()  # (N, Formen, 3) auf CPU: static, dynamic, restitution
        try:
            if "shape_slices" not in st:
                st["shape_slices"] = _shape_slices(asset)
            ids, _ = asset.find_bodies(body_names)
            vals = [mat[:, a:b, 0].mean(dim=1) for a, b in (st["shape_slices"][i] for i in ids)]
            fr = torch.stack(vals, dim=1)
        except Exception as e:  # noqa: BLE001
            if not st.get("warned"):
                print("[critic_privilegiert] Reibung je Fuss nicht lesbar, nehme Mittel aller Formen:", repr(e))
                st["warned"] = True
            fr = mat[:, :, 0].mean(dim=1, keepdim=True).repeat(1, 2)
        st["friction"] = fr.to(env.device).float()
    return torch.nan_to_num(st["friction"]).clamp(0.0, 2.0)


def mass_delta(env, asset_cfg=ROBOT, scale: float = 1.0 / 3.0):
    """Zusatzmasse des ganzen Roboters gegenueber dem Nominalmodell (DR add_base_mass) in kg, skaliert."""
    st, hit = _static_cache(env, "mass")
    if not hit:
        asset = env.scene[asset_cfg.name]
        m = asset.root_physx_view.get_masses()  # (N, Koerper) auf CPU
        m0 = asset.data.default_mass.to(m.device)
        st["mass"] = (m - m0).sum(dim=1, keepdim=True).to(env.device).float()
        st["weight"] = float(m0[0].sum()) * G
    return torch.nan_to_num(st["mass"] * scale).clamp(-3.0, 3.0)


def _yaw_inv_rotate(quat_wxyz, vec):
    """Vektoren (N, K, 3) aus der Welt in den Gierrahmen des Rumpfs drehen (nur um z)."""
    w, x, y, z = quat_wxyz.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
    vx, vy, vz = vec.unbind(-1)
    return torch.stack((c * vx + s * vy, -s * vx + c * vy, vz), dim=-1)


def contact_feet(env, sensor_cfg=FEET, asset_cfg=ROBOT):
    """Kontaktkraft je Fuss (x, y, z) im Gierrahmen, geteilt durch die Gewichtskraft (Standbein ~ 1)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    f = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]  # (N, 2, 3)
    asset = env.scene[asset_cfg.name]
    f = _yaw_inv_rotate(asset.data.root_quat_w, f)
    st = env.__dict__.setdefault("_claas_priv", {})
    weight = st.get("weight") or float(asset.data.default_mass[0].sum()) * G
    st["weight"] = weight
    return torch.nan_to_num(f / weight).clamp(-3.0, 3.0).reshape(f.shape[0], -1)


@configclass
class PrivCriticCfg(eds.EdsCriticCfg):
    """Critic von L3 + privilegierte Groessen. Neue Terme stehen am ENDE (wichtig fuer das Laden)."""

    friction_feet = ObsTerm(func=friction_feet)
    mass_delta = ObsTerm(func=mass_delta)
    contact_feet = ObsTerm(func=contact_feet, params={"sensor_cfg": FEET})


def _priv_critic(cfg):
    cfg.observations.critic = PrivCriticCfg()
    # Historie wie bei L3 fuer die alten Terme; Hoehenkarte und die neuen Terme ohne Historie
    _history_per_term(cfg.observations.critic, skip=("height_scan",) + PRIV_TERMS)


@configclass
class CriticPrivEnvCfg(eds.G23TeacherEdsEnvCfg):
    """P1: L3 + privilegierter Critic (Reibung, Masse, Fuss-Kontaktkraefte). Start: L3-Checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        _priv_critic(self)


# Abspielen: Der Checkpoint hat den groesseren Critic, deshalb braucht auch das Video die P1-Critic-
# Beobachtung (sonst passt critic.0.weight beim Laden nicht). Policy und Szenen wie bei L3.
@configclass
class CriticPrivPlayStairsEasyCfg(eds.G23TeacherEdsPlayStairsEasyCfg):
    def __post_init__(self):
        super().__post_init__()
        _priv_critic(self)


@configclass
class CriticPrivPlayStairsMidCfg(eds.G23TeacherEdsPlayStairsMidCfg):
    def __post_init__(self):
        super().__post_init__()
        _priv_critic(self)


@configclass
class CriticPrivPlayFlatPushCfg(eds.G23TeacherEdsPlayFlatPushCfg):
    def __post_init__(self):
        super().__post_init__()
        _priv_critic(self)
