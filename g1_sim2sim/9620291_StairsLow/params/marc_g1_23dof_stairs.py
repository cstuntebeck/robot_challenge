"""Curriculum 2 (Marc): Stoesse + Domain Randomization in allen Phasen, danach Treppen.

Baut auf cpr/marc_g1_23dof_curriculum.py auf (gleiche Gangbild-Rewards, gleiche Beobachtungen
und Aktionen -> Checkpoints beider Konfigurationen sind austauschbar).

Task-Namen (Registrierung in train/unitree_run.py):
    Unitree-G1-Marc-23-StairsCurriculum              Training
    Unitree-G1-Marc-23-StairsCurriculum-Play-Flat    Video: eben, Stoesse alle 3 s
    Unitree-G1-Marc-23-StairsCurriculum-Play-StairsLow   Video: Treppe niedrig, lange Stufen
    Unitree-G1-Marc-23-StairsCurriculum-Play-StairsMid   Video: Treppe mittel
    Unitree-G1-Marc-23-StairsCurriculum-Play-StairsHigh  Video: Treppe hoch, kurze Stufen

Phasen (Iterationen, siehe PHASES; die letzte Phase laeuft bis zum Trainingsende):
    0 stand        Stehen                                          (0 - 400)
    1 fwd_back     + Vor/Rueckwaerts                               (bis 2400)
    2 turn         + Drehen                                        (bis 3900)
    3 side         + Seitwaerts                                    (bis 5400, Ende "eben")
    4 stairs_low   Treppen 3-6 cm,  Trittiefe 36 cm  (60 % der Roboter, Rest eben)   (bis 6900)
    5 stairs_mid   Treppen 4-8 cm,  Trittiefe 36/30 cm (70 %)                        (bis 8700)
    6 stairs_high  Treppen 7-12 cm, Trittiefe 30/26 cm (80 %)                        (ab 8700)
    Empfohlen: 12000 Iterationen (Phase 6 bekommt dann ~3300).

Stoesse (Phase = Obergrenze, Sturzrate = aktueller Anteil davon):
    Jede Phase legt eine maximale Stossgeschwindigkeit fest (PHASES[..]["push"]). Innerhalb der
    Grenze waechst der Stoss adaptiv in 8 Stufen (25 % ... 100 %), solange weniger als 30 % der
    Episoden mit Sturz enden, und sinkt bei mehr als 50 % Stuerzen (wie ms.dr_adaptive_falls).

Domain Randomization:
    Reibung 0,2-1,25 | Rumpfmasse -1..+3 kg | Schwerpunkt +-4 cm        (beim Start gezogen)
    PD-Gains +-5 % ... +-20 %   (adaptiv, gleiche Stufe wie die Stoesse)
    Motorstaerke +-3 % ... +-10 %   (nach Phase und Stufe)
    Aktionslatenz 0 ... 20 ms       (nach Phase)
    Sensorrauschen: bereits in Unitrees Beobachtungen (enable_corruption)

Treppen: ein Gelaende mit 14 Spalten (eben + Treppe auf/ab in 3 Trittiefen) und 10 Zeilen
(Stufenhoehe 2-16 cm). Die Phasenfunktion setzt bei jedem Reset, welche Spalte (Trittiefe)
und Zeile (Hoehe) ein Roboter bekommt. Koerperhoehe, Abbruch und Fussfreiheit werden auf den
Boden unter dem Roboter bezogen (auf ebenem Boden identisch zu Unitree).
"""

import os

import torch

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from cpr import claas_g1_23dof as base
from cpr import claas_milestone as ms
from cpr import marc_g1_23dof_curriculum as flat
from cpr.unitree_g1_perceptive import foot_clearance_reward_rel, root_height_below_minimum_rel

# --------------------------------------------------------------------------------------
# Parameter (hier anpassen)
# --------------------------------------------------------------------------------------
# push  : maximale Stossgeschwindigkeit der Phase [m/s]
# delay : maximale Aktionslatenz [Physikschritte a 5 ms]
# motor : maximale Abweichung der Motorstaerke [+-Anteil]
# stairs: Anteil der Roboter auf Treppen (Rest eben)
# rows  : Zeilen = Stufenhoehe, (von, bis) inklusive; Zeile k ~ 2 cm + 14 cm * (k + 0,5) / 10
# depths: erlaubte Trittiefen
PHASES = (
    dict(name="stand", iters=400, push=0.4, delay=0, motor=0.03, stairs=0.0),
    dict(name="fwd_back", iters=2000, push=0.5, delay=1, motor=0.05, stairs=0.0),
    dict(name="turn", iters=1500, push=0.7, delay=2, motor=0.08, stairs=0.0),
    dict(name="side", iters=1500, push=0.8, delay=4, motor=0.10, stairs=0.0),
    dict(name="stairs_low", iters=1500, push=0.5, delay=4, motor=0.10, stairs=0.6,
         rows=(0, 2), depths=("d36",)),
    dict(name="stairs_mid", iters=1800, push=0.6, delay=4, motor=0.10, stairs=0.7,
         rows=(1, 4), depths=("d36", "d30")),
    dict(name="stairs_high", iters=None, push=0.7, delay=4, motor=0.10, stairs=0.8,
         rows=(3, 7), depths=("d30", "d26")),
)
FIRST_STAIRS_PHASE = 4

# Die obere Zeilengrenze waechst am Anfang jeder Treppenphase ueber so viele Iterationen
STAIRS_RAMP_ITERS = 600

# Befehle auf Treppen (vorwaerts betont)
STAIRS_CMD = dict(x=(-0.3, 0.5), y=(-0.2, 0.2), yaw=(-0.5, 0.5), rel_standing=0.1)

GAIN_MAX = 0.20  # PD-Gains +-20 % bei voller Stufe
N_LEVELS = 8  # adaptive Stufen der Stoesse/Gains

# Treppen-Gelaende
STEP_HEIGHT = (0.02, 0.16)  # Zeile 0 ... Zeile 9
TREADS = {"d36": 0.36, "d30": 0.30, "d26": 0.26}  # Trittiefe in m (G1-Fuss ~22 cm)


def _stairs_sub(kind, width):
    # wie cd1_robust: "down" = Pyramide (Start oben, Roboter geht runter), "up" = Grube (Start unten)
    cls = (terrain_gen.MeshInvertedPyramidStairsTerrainCfg if kind == "up"
           else terrain_gen.MeshPyramidStairsTerrainCfg)
    return cls(proportion=1.0, step_height_range=STEP_HEIGHT, step_width=width,
               platform_width=3.0, border_width=1.0, holes=False)


def _sub_terrains():
    subs = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}
    for key, width in TREADS.items():
        subs[f"stairs_up_{key}"] = _stairs_sub("up", width)
        subs[f"stairs_down_{key}"] = _stairs_sub("down", width)
    return subs


# Gleiche Proportionen -> jede Sorte belegt gleich viele Spalten, in der Reihenfolge des dict.
# 7 Sorten x 2 Spalten = 14 Spalten; die Phasenfunktion kennt die Zuordnung deshalb exakt.
STAIRS_FLAT_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=14,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,  # Zeile = Schwierigkeit (Stufenhoehe)
    sub_terrains=_sub_terrains(),
)

_OFFSET_ENV = flat._OFFSET_ENV


# --------------------------------------------------------------------------------------
# Phasenlogik
# --------------------------------------------------------------------------------------
def _starts():
    t, out = 0, []
    for ph in PHASES:
        out.append(t)
        t += ph["iters"] if ph["iters"] is not None else 10**9
    return out


START = _starts()  # Startiteration jeder Phase
STAIRS_START_ITER = START[FIRST_STAIRS_PHASE]  # z. B. fuer CURR_OFFSET beim Einstieg aus Curriculum 1


def _iteration(env):
    offset = float(os.environ.get(_OFFSET_ENV, "0") or 0)
    return env.common_step_counter / flat.STEPS_PER_ITER + offset


def _phase_idx(it):
    idx = 0
    for i, s in enumerate(START):
        if it >= s:
            idx = i
    return idx


def _announce(env, key, text):
    st = env.__dict__.setdefault("_marc_announce", {})
    if st.get(key) != text:
        st[key] = text
        print(f"[marc_stairs] {text}")


# --------------------------------------------------------------------------------------
# Curriculum-Funktionen
# --------------------------------------------------------------------------------------
def _phase_commands(env, env_ids):
    """Befehlsbereiche nach Phase: Stehen -> Vor/Rueck -> Drehen -> Seitwaerts -> Treppenbefehle."""
    cmd = env.command_manager.get_term("base_velocity").cfg
    it = _iteration(env)
    idx = _phase_idx(it)
    if idx < FIRST_STAIRS_PHASE:
        x = flat._amp(it, START[1], flat.RAMP_ITERS["x"], flat.FINAL["x"])
        yaw = flat._amp(it, START[2], flat.RAMP_ITERS["yaw"], flat.FINAL["yaw"])
        y = flat._amp(it, START[3], flat.RAMP_ITERS["y"], flat.FINAL["y"])
        cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = (-x, x), (-y, y), (-yaw, yaw)
        cmd.rel_standing_envs = 0.02 if idx == 0 else flat.REL_STANDING
    else:
        cmd.ranges.lin_vel_x = STAIRS_CMD["x"]
        cmd.ranges.lin_vel_y = STAIRS_CMD["y"]
        cmd.ranges.ang_vel_z = STAIRS_CMD["yaw"]
        cmd.rel_standing_envs = STAIRS_CMD["rel_standing"]
    _announce(env, "cmd", f"Iteration ~{it:.0f}: Phase {idx} ({PHASES[idx]['name']})")
    return torch.tensor(float(idx), device=env.device)


def _dr_frac(level):
    return 0.25 + 0.75 * level / (N_LEVELS - 1)


def _phase_dr(env, env_ids):
    """Stoesse, PD-Gains, Motorstaerke und Latenz: Phase gibt die Grenze, Sturzrate die Stufe."""
    it = _iteration(env)
    ph = PHASES[_phase_idx(it)]
    st = env.__dict__.setdefault("_marc_dr2", {"lvl": 0, "ema": 1.0, "last": 0})
    if len(env_ids) > 0:
        tm = env.termination_manager
        fell = tm.get_term("bad_orientation")[env_ids] | tm.get_term("base_height")[env_ids]
        st["ema"] = 0.98 * st["ema"] + 0.02 * fell.float().mean().item()
    if env.common_step_counter - st["last"] >= env.max_episode_length:
        st["last"] = env.common_step_counter
        if st["ema"] < ms.FALL_UP and st["lvl"] < N_LEVELS - 1:
            st["lvl"] += 1
        elif st["ema"] > ms.FALL_DOWN and st["lvl"] > 0:
            st["lvl"] -= 1
    frac = _dr_frac(st["lvl"])

    em = env.event_manager
    v = ph["push"] * frac
    if "push_robot" in em.active_terms.get("interval", []):
        em.get_term_cfg("push_robot").params["velocity_range"] = {"x": (-v, v), "y": (-v, v)}
    if "actuator_gains" in em.active_terms.get("reset", []):
        s = GAIN_MAX * frac
        p = em.get_term_cfg("actuator_gains").params
        p["stiffness_distribution_params"] = (1.0 - s, 1.0 + s)
        p["damping_distribution_params"] = (1.0 - s, 1.0 + s)
    m = ph["motor"] * frac
    if "motor_strength" in em.active_terms.get("reset", []):
        em.get_term_cfg("motor_strength").params["scale_range"] = (1.0 - m, 1.0 + m)
    try:  # Latenz: neue Verzoegerung wird beim naechsten Reset gezogen
        env.action_manager.get_term("JointPositionAction").cfg.delay_max = int(ph["delay"])
    except Exception as e:  # noqa: BLE001
        _announce(env, "delay_err", f"WARNUNG: Latenz nicht gesetzt ({e!r})")
    _announce(env, "dr", f"Phase {ph['name']}: Stoss max {ph['push']:.2f} m/s, Latenz max {ph['delay'] * 5} ms, "
                         f"Motor +-{ph['motor'] * 100:.0f} %")
    return torch.tensor(v, device=env.device)


def _columns(env):
    """Spaltenindizes je Gelaendesorte (gleiche Proportionen -> gleich grosse Bloecke in dict-Reihenfolge)."""
    cached = env.__dict__.get("_marc_cols")
    if cached is not None:
        return cached
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    names = list(gen.sub_terrains.keys())
    if gen.num_cols % len(names) != 0:
        raise RuntimeError(f"[marc_stairs] num_cols={gen.num_cols} nicht durch {len(names)} Sorten teilbar")
    m = gen.num_cols // len(names)
    cols = {n: torch.arange(i * m, (i + 1) * m, device=env.device) for i, n in enumerate(names)}
    mid = gen.num_rows // 2
    z = {n: round(float(terrain.terrain_origins[mid, c[0], 2]), 2) for n, c in cols.items()}
    print(f"[marc_stairs] Spalten: { {n: c.tolist() for n, c in cols.items()} }")
    print(f"[marc_stairs] Ursprungshoehe z (Zeile {mid}) je Sorte: {z}  (eben muss 0.0 sein)")
    env.__dict__["_marc_cols"] = cols
    return cols


def _phase_terrain(env, env_ids):
    """Weist beim Reset Spalte (Treppe/Trittiefe) und Zeile (Stufenhoehe) nach Phase zu."""
    terrain = env.scene.terrain
    if getattr(terrain, "terrain_origins", None) is None:
        return torch.tensor(0.0, device=env.device)
    env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    it = _iteration(env)
    idx = _phase_idx(it)
    ph = PHASES[idx]
    cols = _columns(env)
    n = len(env_ids)
    rows_total = terrain.terrain_origins.shape[0]

    flat_cols = cols["flat"]
    types = flat_cols[torch.randint(0, len(flat_cols), (n,), device=env.device)]
    levels = torch.randint(0, rows_total, (n,), device=env.device)  # eben: Zeile egal

    if ph["stairs"] > 0.0:
        lo, hi = ph["rows"]
        ramp = min(max((it - START[idx]) / max(STAIRS_RAMP_ITERS, 1), 0.0), 1.0)
        hi_eff = lo + int(round((hi - lo) * ramp))
        cand = torch.cat([cols[f"stairs_{k}_{d}"] for k in ("up", "down") for d in ph["depths"]])
        use = torch.rand(n, device=env.device) < ph["stairs"]
        s_types = cand[torch.randint(0, len(cand), (n,), device=env.device)]
        s_levels = torch.randint(lo, hi_eff + 1, (n,), device=env.device)
        types = torch.where(use, s_types, types)
        levels = torch.where(use, s_levels, levels)
        h_lo = STEP_HEIGHT[0] + (STEP_HEIGHT[1] - STEP_HEIGHT[0]) * (lo + 0.5) / rows_total
        h_hi = STEP_HEIGHT[0] + (STEP_HEIGHT[1] - STEP_HEIGHT[0]) * (hi_eff + 0.5) / rows_total
        _announce(env, "terrain", f"Phase {ph['name']}: {ph['stairs'] * 100:.0f} % Treppen, Stufenhoehe "
                                  f"{h_lo * 100:.0f}-{h_hi * 100:.0f} cm, Trittiefe "
                                  f"{'/'.join(str(int(TREADS[d] * 100)) for d in ph['depths'])} cm")
    else:
        _announce(env, "terrain", f"Phase {ph['name']}: eben")

    terrain.terrain_levels[env_ids] = levels
    terrain.terrain_types[env_ids] = types
    terrain.env_origins[env_ids] = terrain.terrain_origins[levels, types]
    return torch.tensor(float(ph["stairs"]), device=env.device)


# --------------------------------------------------------------------------------------
# Konfiguration
# --------------------------------------------------------------------------------------
def _domain_randomization(cfg):
    ev = cfg.events
    ev.physics_material.params["static_friction_range"] = (0.2, 1.25)
    ev.physics_material.params["dynamic_friction_range"] = (0.2, 1.2)
    ev.add_base_mass.params["mass_distribution_params"] = (-1.0, 3.0)
    if getattr(ev, "base_com", None) is not None:
        ev.base_com.params["com_range"] = {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "z": (-0.04, 0.04)}
    # Stoesse: Bereich setzt _phase_dr, hier nur Takt und Startwert
    ev.push_robot.interval_range_s = (5.0, 12.0)
    ev.push_robot.params["velocity_range"] = {"x": (-0.1, 0.1), "y": (-0.1, 0.1)}


def _ground_relative(cfg):
    """Auf Treppen muessen Koerperhoehe, Abbruch und Fussfreiheit auf den Boden unter dem Roboter zeigen."""
    cfg.rewards.base_height.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
    cfg.rewards.base_height.func = ms.base_height_l2_safe
    cfg.rewards.feet_clearance.func = foot_clearance_reward_rel
    cfg.terminations.base_height.func = root_height_below_minimum_rel


def _stairs_terrain(cfg):
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = STAIRS_FLAT_TERRAINS_CFG.copy()
    cfg.scene.terrain.max_init_terrain_level = 0


def _clear_other_curricula(cfg):
    for name in ("lin_vel_cmd_levels", "ang_vel_cmd_levels", "terrain_levels", "dr_level",
                 "flat_velocity_stages"):
        if hasattr(cfg.curriculum, name):
            setattr(cfg.curriculum, name, None)
    cmd = cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (0.0, 0.0)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)


@configclass
class G23StairsCurriculumEnvCfg(flat.G23FlatCurriculumEnvCfg):
    """Curriculum 1 (eben) + Stoesse/DR/Latenz je Phase + Treppen in den hoeheren Phasen."""

    def __post_init__(self):
        super().__post_init__()
        base._robust(self)  # Aktionslatenz + Motorstaerke-Event (setzt auch Befehle/Curricula -> unten aufgeraeumt)
        _clear_other_curricula(self)
        _domain_randomization(self)
        _stairs_terrain(self)
        _ground_relative(self)

        self.curriculum.phase_commands = CurrTerm(func=_phase_commands)
        self.curriculum.phase_dr = CurrTerm(func=_phase_dr)
        self.curriculum.phase_terrain = CurrTerm(func=_phase_terrain)


# --- Video / Export -------------------------------------------------------------------


def _play_common(cfg, speed):
    ms._video_base(cfg, speed=speed)  # 9 Roboter, feste Befehle, keine Stoesse/Gain-Streuung
    for name in ("phase_commands", "phase_dr", "phase_terrain"):
        setattr(cfg.curriculum, name, None)


def _play_terrain(cfg, difficulty, depth_key):
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = STAIRS_FLAT_TERRAINS_CFG.replace(
        num_rows=3,
        num_cols=4,
        curriculum=False,
        difficulty_range=difficulty,
        sub_terrains={
            "stairs_down": _stairs_sub("down", TREADS[depth_key]),
            "stairs_up": _stairs_sub("up", TREADS[depth_key]),
        },
    )
    cfg.scene.terrain.max_init_terrain_level = None


@configclass
class G23StairsCurriculumPlayStairsLowCfg(G23StairsCurriculumEnvCfg):
    """Video: Treppen ca. 2-6 cm, Trittiefe 36 cm, 0,5 m/s geradeaus."""

    def __post_init__(self):
        super().__post_init__()
        _play_common(self, 0.5)
        _play_terrain(self, (0.0, 0.3), "d36")


@configclass
class G23StairsCurriculumPlayStairsMidCfg(G23StairsCurriculumEnvCfg):
    """Video: Treppen ca. 6-10 cm, Trittiefe 30 cm, 0,5 m/s geradeaus."""

    def __post_init__(self):
        super().__post_init__()
        _play_common(self, 0.5)
        _play_terrain(self, (0.3, 0.6), "d30")


@configclass
class G23StairsCurriculumPlayStairsHighCfg(G23StairsCurriculumEnvCfg):
    """Video: Treppen ca. 9-13 cm, Trittiefe 26 cm, 0,4 m/s geradeaus."""

    def __post_init__(self):
        super().__post_init__()
        _play_common(self, 0.4)
        _play_terrain(self, (0.5, 0.8), "d26")


@configclass
class G23StairsCurriculumPlayFlatCfg(G23StairsCurriculumEnvCfg):
    """Video: eben, 0,5 m/s, Stoesse bis 0,8 m/s alle 3 s (Robustheit)."""

    def __post_init__(self):
        super().__post_init__()
        _play_common(self, 0.5)
        self.scene.terrain.terrain_generator = STAIRS_FLAT_TERRAINS_CFG.replace(
            num_rows=2, num_cols=5, curriculum=False,
            sub_terrains={"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)},
        )
        self.scene.terrain.max_init_terrain_level = None
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(3.0, 3.0),
            params={"velocity_range": {"x": (-0.8, 0.8), "y": (-0.8, 0.8)}},
        )