"""Stufenweises Flat-Terrain-Curriculum fuer den Unitree G1 mit 23 DoF (Marc).

Task-Namen (Registrierung in train/unitree_run.py):
    Unitree-G1-Marc-23-FlatCurriculum        Training
    Unitree-G1-Marc-23-FlatCurriculum-Play   Video/Export: vorwaerts
    Unitree-G1-Marc-23-FlatCurriculum-Play-Turn   Video: vorwaerts + drehen
    Unitree-G1-Marc-23-FlatCurriculum-Play-Side   Video: seitwaerts

Die Baseline cpr/claas_g1_23dof.py bleibt unveraendert; diese Datei erbt von A2
(G23FlatTrackEnvCfg: eben, ab null, adaptive Stoesse/PD-Streuung, Tracking-Gewicht 2,0).

Phasen (in rsl_rl-ITERATIONEN, nicht in Simulationsschritten):
    0  Stehen                              Befehle = 0
    1  Stehen + Vor-/Rueckwaerts           x waechst auf +-0,5 m/s
    2  + Drehen                            yaw waechst auf +-0,5 rad/s
    3  + Seitwaerts                        y waechst auf +-0,3 m/s   (bleibt bis Trainingsende)

Gangbild (Rewards, siehe _add_gait_rewards):
    - Oberkoerper aufrecht      flat_orientation_l2 staerker, Taille bleibt nahe 0
    - Arme schwingen leicht mit Gegenschwung zum gegenueberliegenden Bein (arm_swing)
    - Fuesse abwechselnd        gait (Unitree-Takt) + feet_air_time + feet_clearance
    - Knie beim Gehen gebeugt, im Stand fast gestreckt   knee_walk_bend / knee_stand_straight
    - Fuesse gerade aufsetzen   feet_flat (kein Kippen) + feet_yaw_straight (kein Ein-/Auswaertsdrehen)
"""

import os

import torch

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp as vmdp

from cpr import claas_g1_23dof as base
from cpr import claas_milestone as ms

# --------------------------------------------------------------------------------------
# Curriculum-Parameter (hier anpassen)
# --------------------------------------------------------------------------------------
# env.common_step_counter zaehlt Umgebungsschritte, nicht Iterationen:
# 1 rsl_rl-Iteration = num_steps_per_env Schritte (24, siehe agent.yaml).
STEPS_PER_ITER = 24

# Dauer der Phasen in Iterationen. Phase 3 laeuft bis zum Trainingsende.
STAND_ITERS = 300  # Phase 0: nur stehen
FWD_BACK_ITERS = 1200  # Phase 1: vor/zurueck
TURN_ITERS = 1000  # Phase 2: + drehen

# Wie schnell die neue Achse in ihrer Phase auf den Endwert waechst (Iterationen).
# 0 = sofort voller Bereich (harte Stufe), kleiner Wert = steilerer Anstieg.
RAMP_ITERS = {"x": 800, "yaw": 600, "y": 600}
RAMP_START = 0.2  # Anteil des Endwerts zu Beginn der Phase (0,2 * 0,5 = 0,1 m/s wie bei Unitree)

# Endwerte der Befehlsbereiche (symmetrisch +-)
FINAL = {"x": 0.5, "yaw": 0.5, "y": 0.3}

# Anteil Roboter, die in Phase >= 1 weiter still stehen sollen (Unitree-Standard: 0,02)
REL_STANDING = 0.2

# Wiedereinstieg: beim Weitertrainieren aus einem Checkpoint beginnt common_step_counter
# wieder bei 0. Mit G23_CURR_OFFSET=<Iterationen> (Umgebungsvariable) startet das
# Curriculum bei dieser Iteration, z. B. 1500 = direkt in Phase 2.
_OFFSET_ENV = "G23_CURR_OFFSET"

# Gangbild-Parameter
KNEE_WALK_MIN = 0.45  # rad, mittlere Kniebeugung beim Gehen mindestens
KNEE_STAND_TARGET = 0.15  # rad, Kniebeugung im Stand ("relativ gestreckt", nicht 0 wegen Singularitaet)
ARM_SWING_SCALE = 0.04  # m^2, Gegenschwung-Produkt, ab dem der Reward saturiert (kleiner Armschwung)
MOVING_CMD_THRESHOLD = 0.1  # wie Unitrees feet_gait: |v_xy| + |w_z| > 0,1 gilt als "gehen"

_LEFT_FOOT, _RIGHT_FOOT = "left_ankle_roll_link", "right_ankle_roll_link"
_LEFT_HAND, _RIGHT_HAND = "left_wrist_roll_rubber_hand", "right_wrist_roll_rubber_hand"


# --------------------------------------------------------------------------------------
# Curriculum-Funktion
# --------------------------------------------------------------------------------------
def _ramp(it, start, length):
    """0..1: Anteil des Anstiegs, der ab Iteration `start` ueber `length` Iterationen geschafft ist."""
    if length <= 0:
        return 1.0 if it >= start else 0.0
    return min(max((it - start) / length, 0.0), 1.0)


def _amp(it, start, length, final):
    """Betrag des Befehlsbereichs: 0 vor `start`, dann von RAMP_START*final auf final."""
    if it < start:
        return 0.0
    return final * (RAMP_START + (1.0 - RAMP_START) * _ramp(it, start, length))


def _flat_velocity_stages(env, env_ids):
    """Setzt die Befehlsbereiche abhaengig von der Trainings-Iteration."""
    cmd = env.command_manager.get_term("base_velocity").cfg
    offset = float(os.environ.get(_OFFSET_ENV, "0") or 0)
    it = env.common_step_counter / STEPS_PER_ITER + offset

    t1 = STAND_ITERS
    t2 = t1 + FWD_BACK_ITERS
    t3 = t2 + TURN_ITERS
    x = _amp(it, t1, RAMP_ITERS["x"], FINAL["x"])
    yaw = _amp(it, t2, RAMP_ITERS["yaw"], FINAL["yaw"])
    y = _amp(it, t3, RAMP_ITERS["y"], FINAL["y"])
    stage = 0 if it < t1 else 1 if it < t2 else 2 if it < t3 else 3

    cmd.ranges.lin_vel_x = (-x, x)
    cmd.ranges.lin_vel_y = (-y, y)
    cmd.ranges.ang_vel_z = (-yaw, yaw)
    cmd.rel_standing_envs = 0.02 if stage == 0 else REL_STANDING

    st = env.__dict__.setdefault("_marc_curr", {"stage": -1})
    if st["stage"] != stage:
        st["stage"] = stage
        print(f"[marc_curriculum] Iteration ~{it:.0f}: Phase {stage} "
              f"(x +-{x:.2f}, y +-{y:.2f}, yaw +-{yaw:.2f})")
    return torch.tensor(float(stage), device=env.device)


# --------------------------------------------------------------------------------------
# Eigene Reward-Terme
# --------------------------------------------------------------------------------------
def _moving(env, command_name):
    cmd = env.command_manager.get_command(command_name)
    return (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) > MOVING_CMD_THRESHOLD


def _contact(env, sensor_cfg, threshold=1.0):
    """(N, Fuesse) bool: Fuss hat Bodenkontakt (wie Isaac Labs feet_slide)."""
    cs = env.scene.sensors[sensor_cfg.name]
    f = cs.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    return f > threshold


def _heading_xy(quat_wxyz):
    """Horizontale Blickrichtung (x-Achse des Koerpers) aus Quaternion (w, x, y, z)."""
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)), dim=-1)


def knee_walk_bend(env, command_name, min_flex, asset_cfg=SceneEntityCfg("robot")):
    """Strafe, wenn die mittlere Kniebeugung beim GEHEN unter min_flex liegt (aufrechter Stelzgang)."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    short = torch.clamp(min_flex - q.mean(dim=1), min=0.0)
    return torch.square(short) * _moving(env, command_name)


def knee_stand_straight(env, command_name, target, asset_cfg=SceneEntityCfg("robot")):
    """Strafe fuer Abweichung der Knie vom (fast gestreckten) Zielwinkel im STAND."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(q - target), dim=1) * (~_moving(env, command_name))


def feet_flat(env, sensor_cfg, asset_cfg):
    """Strafe fuer gekippte Fuesse (Roll/Pitch) waehrend des Bodenkontakts: sin^2 der Kippung."""
    q = env.scene[asset_cfg.name].data.body_quat_w[:, asset_cfg.body_ids]
    _, x, y, _ = q.unbind(-1)
    tilt = 1.0 - torch.square(1.0 - 2.0 * (x * x + y * y))
    return torch.sum(tilt * _contact(env, sensor_cfg), dim=1)


def feet_yaw_straight(env, sensor_cfg, asset_cfg):
    """Strafe fuer Ein-/Auswaertsdrehen: Fuss-Gierwinkel relativ zur Becken-Blickrichtung, bei Kontakt."""
    asset = env.scene[asset_cfg.name]
    foot = _heading_xy(asset.data.body_quat_w[:, asset_cfg.body_ids])
    root = _heading_xy(asset.data.root_quat_w)[:, None, :]
    d = torch.atan2(foot[..., 1], foot[..., 0]) - torch.atan2(root[..., 1], root[..., 0])
    d = torch.atan2(torch.sin(d), torch.cos(d))
    return torch.sum(torch.square(d) * _contact(env, sensor_cfg), dim=1)


def arm_swing(env, command_name, feet_cfg, hands_cfg, scale):
    """Gegenschwung: linke Hand vor, wenn rechter Fuss vor ist (und umgekehrt), nur beim Gehen.

    Positionen werden entlang der Becken-Blickrichtung gemessen; die Differenz links-rechts
    hebt den konstanten Versatz der angewinkelten Arme auf. Das Produkt wird auf [-1, 1]
    begrenzt -> der Reward belohnt einen kleinen Schwung, aber keinen immer groesseren.
    """
    asset = env.scene[feet_cfg.name]
    fwd = _heading_xy(asset.data.root_quat_w)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    root = asset.data.root_pos_w[:, :2]

    def along(ids):  # (N, 2) [links, rechts]: Abstand zum Becken in Blickrichtung
        p = asset.data.body_pos_w[:, ids, :2] - root[:, None, :]
        return (p * fwd[:, None, :]).sum(dim=-1)

    foot, hand = along(feet_cfg.body_ids), along(hands_cfg.body_ids)
    arm = hand[:, 0] - hand[:, 1]  # >0: linke Hand weiter vorn
    leg = foot[:, 1] - foot[:, 0]  # >0: rechter Fuss weiter vorn
    return torch.clamp(arm * leg / scale, -1.0, 1.0) * _moving(env, command_name)


# --------------------------------------------------------------------------------------
# Konfiguration
# --------------------------------------------------------------------------------------
def _feet_cfg():
    return SceneEntityCfg("robot", body_names=[_LEFT_FOOT, _RIGHT_FOOT], preserve_order=True)


def _feet_sensor_cfg():
    return SceneEntityCfg("contact_forces", body_names=[_LEFT_FOOT, _RIGHT_FOOT], preserve_order=True)


def _hands_cfg():
    return SceneEntityCfg("robot", body_names=[_LEFT_HAND, _RIGHT_HAND], preserve_order=True)


def _set_weight(rewards, name, weight):
    term = getattr(rewards, name, None)
    if term is None:
        print(f"[marc_curriculum] WARNUNG: Reward '{name}' existiert nicht - uebersprungen")
        return
    term.weight = weight


def _ensure_flat_terrain(cfg):
    """Unitrees Gelaende besteht bei A2 nur aus 'flat'. Falls dort etwas anderes steht: Ebene."""
    terrain = cfg.scene.terrain
    gen = getattr(terrain, "terrain_generator", None)
    if gen is not None and set(gen.sub_terrains.keys()) != {"flat"}:
        print("[marc_curriculum] Gelaende enthielt mehr als 'flat' -> Ebene erzwungen")
        terrain.terrain_type = "plane"
        terrain.terrain_generator = None


def _add_gait_rewards(cfg):
    r = cfg.rewards
    # vorhandene Unitree-Terme (Namen siehe deploy/*/env.yaml)
    _set_weight(r, "track_lin_vel_xy", 2.0)  # wie A2
    _set_weight(r, "track_ang_vel_z", 1.5)  # wie A5 (0,5 war zu schwach zum Drehenlernen)
    _set_weight(r, "flat_orientation_l2", -8.0)  # Oberkoerper aufrecht (Unitree: -5, nicht abschwaechen!)
    _set_weight(r, "gait", 1.5)  # abwechselnder Bodenkontakt, 0,8-s-Takt
    _set_weight(r, "feet_clearance", 2.0)  # Schwungfuss ~10 cm anheben
    _set_weight(r, "feet_slide", -0.5)  # nicht schleifen
    _set_weight(r, "joint_deviation_arms", -0.02)  # Armschwung nicht blockieren

    # neue Terme
    r.feet_air_time = RewTerm(
        func=vmdp.feet_air_time_positive_biped,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "threshold": 0.4,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    r.knee_walk_bend = RewTerm(
        func=knee_walk_bend,
        weight=-10.0,
        params={
            "command_name": "base_velocity",
            "min_flex": KNEE_WALK_MIN,
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_knee_joint"),
        },
    )
    r.knee_stand_straight = RewTerm(
        func=knee_stand_straight,
        weight=-10.0,
        params={
            "command_name": "base_velocity",
            "target": KNEE_STAND_TARGET,
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_knee_joint"),
        },
    )
    r.feet_flat = RewTerm(
        func=feet_flat,
        weight=-10.0,
        params={"sensor_cfg": _feet_sensor_cfg(), "asset_cfg": _feet_cfg()},
    )
    r.feet_yaw_straight = RewTerm(
        func=feet_yaw_straight,
        weight=-3.0,
        params={"sensor_cfg": _feet_sensor_cfg(), "asset_cfg": _feet_cfg()},
    )
    r.arm_swing = RewTerm(
        func=arm_swing,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "feet_cfg": _feet_cfg(),
            "hands_cfg": _hands_cfg(),
            "scale": ARM_SWING_SCALE,
        },
    )


@configclass
class G23FlatCurriculumEnvCfg(base.G23FlatTrackEnvCfg):
    """Stand -> Vor-/Rueckwaerts -> Drehen -> Seitwaerts, ausschliesslich flach."""

    def __post_init__(self):
        super().__post_init__()

        # Kommando- und Gelaende-Curricula der Baseline abschalten, damit nur die
        # Phasensteuerung die Befehlsbereiche schreibt. dr_level (Stoesse/PD-Streuung
        # ueber die Sturzrate) bleibt aktiv.
        for name in ("lin_vel_cmd_levels", "ang_vel_cmd_levels", "terrain_levels"):
            if hasattr(self.curriculum, name):
                setattr(self.curriculum, name, None)
        _ensure_flat_terrain(self)

        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (0.0, 0.0)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (0.0, 0.0)
        # obere Grenzen muessen die Endwerte zulassen
        for axis, key in (("lin_vel_x", "x"), ("lin_vel_y", "y"), ("ang_vel_z", "yaw")):
            lo, hi = getattr(cmd.limit_ranges, axis)
            setattr(cmd.limit_ranges, axis, (min(lo, -FINAL[key]), max(hi, FINAL[key])))

        _add_gait_rewards(self)
        self.curriculum.flat_velocity_stages = CurrTerm(func=_flat_velocity_stages)


# --- Video / Export: feste Befehle, keine Stoesse, 9 Roboter ------------------------------


def _play(cfg, x, y, yaw):
    ms._video_base(cfg, speed=x)  # setzt u. a. num_envs=9, Curricula/Stoesse aus, feste Befehle
    cfg.curriculum.flat_velocity_stages = None
    c = cfg.commands.base_velocity
    c.ranges.lin_vel_x, c.ranges.lin_vel_y, c.ranges.ang_vel_z = (x, x), (y, y), (yaw, yaw)


@configclass
class G23FlatCurriculumPlayCfg(G23FlatCurriculumEnvCfg):
    """Video: 0,4 m/s geradeaus."""

    def __post_init__(self):
        super().__post_init__()
        _play(self, 0.4, 0.0, 0.0)


@configclass
class G23FlatCurriculumPlayTurnCfg(G23FlatCurriculumEnvCfg):
    """Video: 0,2 m/s vorwaerts und mit 0,5 rad/s drehen."""

    def __post_init__(self):
        super().__post_init__()
        _play(self, 0.2, 0.0, 0.5)


@configclass
class G23FlatCurriculumPlaySideCfg(G23FlatCurriculumEnvCfg):
    """Video: seitwaerts mit 0,25 m/s."""

    def __post_init__(self):
        super().__post_init__()
        _play(self, 0.0, 0.25, 0.0)