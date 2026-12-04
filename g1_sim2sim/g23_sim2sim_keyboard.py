"""Sim-to-Sim: in Isaac Lab trainierte 23-DoF-Policy in MuJoCo mit Tastatursteuerung.

Basiert auf claas/sim2sim/g23_sim2sim.py (gleiche Beobachtungen, PD-Regler, Armature, Startpose),
laeuft aber auf Windows/Linux ohne Container und ohne torch (ONNX-Policy).

Benoetigt im Ordner (oder per Pfad):
    policy.onnx     aus play/_work/<job>_<Szenario>/exported/   (oder policy.pt mit installiertem torch)
    deploy.yaml     aus play/_work/<job>_<Szenario>/params/     (gleicher Lauf wie die Policy!)
    g1_description/ aus ext/unitree_ros/robots/ (g1_23dof_rev_1_0.xml + meshes/)

Start:
    python g23_sim2sim_keyboard.py --policy policy.onnx --deploy deploy.yaml
    python g23_sim2sim_keyboard.py --policy policy.onnx --deploy deploy.yaml --selftest   (ohne Fenster)

Tasten (gedrueckt halten, loslassen = stoppen):
    W / S   vorwaerts / rueckwaerts          A / D   nach links / rechts seitwaerts
    Q / E   nach links / rechts drehen       0       alle Befehle auf 0
    R       Roboter zuruecksetzen            Fenster schliessen oder Strg+C beendet
Die Tasten werden global mit pynput gelesen (pip install pynput). Ohne pynput gilt der Notbehelf
"Tippen": jeder Tastendruck im MuJoCo-Fenster aendert den Befehl um einen Schritt.
"""

import argparse
import glob
import math
import os
import sys
import threading
import time

import mujoco
import numpy as np
import yaml

# Unitree-SDK-Reihenfolge (29 Plaetze; beim 23-DoF-Roboter bleiben 13/14, 20/21, 27/28 leer)
SDK_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "", "",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "", "",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "", "",
]


def effort_limit(name):
    if any(k in name for k in ("hip_pitch", "hip_yaw", "waist_yaw")):
        return 88.0
    if any(k in name for k in ("hip_roll", "knee")):
        return 139.0
    return 25.0


def quat_rotate_inverse(q_wxyz, v):
    w, x, y, z = q_wxyz
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return R.T @ v


# --------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------
class Sim:
    def __init__(self, a):
        cfg = yaml.safe_load(open(a.deploy))
        ids_map = cfg["joint_ids_map"]
        self.names = [SDK_NAMES[i] for i in ids_map]  # Isaac-Reihenfolge
        self.n = len(self.names)
        self.kp = np.array([cfg["stiffness"][i] for i in ids_map])
        self.kd = np.array([cfg["damping"][i] for i in ids_map])
        self.q0 = np.array(cfg["default_joint_pos"])
        act = cfg["actions"]["JointPositionAction"]
        self.a_scale = np.array(act["scale"])
        self.a_offset = np.array(act["offset"])
        self.tau_max = np.array([effort_limit(nm) for nm in self.names])
        self.step_dt = cfg["step_dt"]
        obs_cfg = cfg["observations"]
        self.order = list(obs_cfg.keys())
        self.hist = {k: obs_cfg[k].get("history_length", 1) or 1 for k in self.order}
        self.scale = {k: np.array(obs_cfg[k]["scale"]) for k in self.order}
        self.cmd_ranges = cfg.get("commands", {}).get("base_velocity", {}).get("ranges", {})

        self.model = mujoco.MjModel.from_xml_path(a.xml)
        self.model.opt.timestep = a.dt
        self.decim = int(round(self.step_dt / a.dt))
        self.data = mujoco.MjData(self.model)
        self.qadr = np.array([self.model.jnt_qposadr[self.model.joint(nm).id] for nm in self.names])
        self.vadr = np.array([self.model.jnt_dofadr[self.model.joint(nm).id] for nm in self.names])
        self.act_id = np.array([self.model.actuator(nm).id for nm in self.names])
        # Isaac nutzt armature=0.01; das MJCF von unitree_ros hat 0 -> sonst faellt der Roboter sofort um
        if a.armature > 0:
            self.model.dof_armature[self.vadr] = a.armature
        if a.friction > 0:
            self.model.geom_friction[:, 0] = a.friction
        if a.mass != 0:
            self.model.body_mass[self.model.body("torso_link").id] += a.mass
        self.delay = a.delay  # Aktionslatenz in Physikschritten (nur fuer Policies mit Latenz-Training)
        print(f"MuJoCo {mujoco.__version__} | dt={a.dt} s, Decimation {self.decim}, "
              f"Policy-Takt {1 / self.step_dt:.0f} Hz | Gelenke: {self.n}")

        self.policy_path = a.policy
        if a.policy.lower().endswith(".onnx"):
            import onnxruntime as ort

            self._sess = ort.InferenceSession(a.policy, providers=["CPUExecutionProvider"])
            self._in = self._sess.get_inputs()[0].name
            self.infer = lambda obs: self._sess.run(None, {self._in: obs[None]})[0][0]
        else:
            import torch

            pol = torch.jit.load(a.policy, map_location="cpu").eval()

            def infer(obs):
                with torch.no_grad():
                    return pol(torch.from_numpy(obs)[None])[0].numpy()

            self.infer = infer
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = 0.80
        self.data.qpos[self.qadr] = self.q0
        mujoco.mj_forward(self.model, self.data)
        self.buffers = {k: None for k in self.order}
        self.last_action = np.zeros(self.n)
        self.targets = [self.q0.copy()] * 4
        self.t = 0.0

    def _term(self, k, cmd):
        d = self.data
        if k == "base_ang_vel":
            return d.qvel[3:6].copy()
        if k == "projected_gravity":
            return quat_rotate_inverse(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        if k == "velocity_commands":
            return np.array(cmd)
        if k == "joint_pos_rel":
            return d.qpos[self.qadr] - self.q0
        if k == "joint_vel_rel":
            return d.qvel[self.vadr].copy()
        if k == "last_action":
            return self.last_action.copy()
        raise KeyError(f"Beobachtung {k} nicht implementiert")

    def _build_obs(self, cmd):
        parts = []
        for k in self.order:
            v = self._term(k, cmd) * self.scale[k]
            if self.buffers[k] is None:  # Isaac Lab fuellt die Historie beim Reset mit dem ersten Wert
                self.buffers[k] = [v] * self.hist[k]
            else:
                self.buffers[k] = self.buffers[k][1:] + [v]
            parts.append(np.concatenate(self.buffers[k]))  # aelteste zuerst
        return np.concatenate(parts).astype(np.float32)

    def step(self, cmd):
        """Ein Policy-Schritt (20 ms): Beobachtung -> Aktion -> decim Physikschritte."""
        a = self.infer(self._build_obs(cmd))
        self.last_action = a.copy()
        self.targets = self.targets[1:] + [self.a_offset + self.a_scale * a]
        ds, dsub = divmod(self.delay, self.decim)
        d, m = self.data, self.model
        for sub in range(self.decim):
            q_tgt = self.targets[-1 - ds] if sub >= dsub else self.targets[-2 - ds]
            tau = self.kp * (q_tgt - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr]
            d.ctrl[self.act_id] = np.clip(tau, -self.tau_max, self.tau_max)
            mujoco.mj_step(m, d)
        self.t += self.step_dt

    def fell(self):
        grav_z = quat_rotate_inverse(self.data.qpos[3:7], np.array([0.0, 0.0, -1.0]))[2]
        return self.data.qpos[2] < 0.45 or grav_z > -0.6

    def body_velocity(self):
        v = quat_rotate_inverse(self.data.qpos[3:7], self.data.qvel[0:3])
        return float(v[0]), float(v[1]), float(self.data.qvel[5])


# --------------------------------------------------------------------------------------
# Tastatur
# --------------------------------------------------------------------------------------
class Keyboard:
    """Haelt gedrueckte Tasten (pynput, global). Ohne pynput: Einzeldruecke aus dem Viewer-Callback."""

    def __init__(self):
        self.held, self.once = set(), []
        self.lock = threading.Lock()
        self.mode = "hold"
        try:
            from pynput import keyboard

            self._listener = keyboard.Listener(on_press=self._press, on_release=self._release)
            self._listener.daemon = True
            self._listener.start()
        except Exception as e:  # noqa: BLE001
            print(f"pynput nicht verfuegbar ({e!r}) -> Notbehelf: Tippen im MuJoCo-Fenster. "
                  "Besser: pip install pynput")
            self.mode = "tap"

    @staticmethod
    def _name(key):
        ch = getattr(key, "char", None)
        return ch.lower() if isinstance(ch, str) and len(ch) == 1 else None

    def _press(self, key):
        ch = self._name(key)
        if ch:
            with self.lock:
                if ch not in self.held and ch in ("r", "0"):
                    self.once.append(ch)
                self.held.add(ch)

    def _release(self, key):
        ch = self._name(key)
        if ch:
            with self.lock:
                self.held.discard(ch)

    def viewer_key(self, keycode):  # key_callback des MuJoCo-Viewers (nur im Modus "tap")
        if 32 <= keycode < 127:
            with self.lock:
                self.once.append(chr(keycode).lower())

    def snapshot(self):
        with self.lock:
            held, once = set(self.held), self.once
            self.once = []
        return held, once


class Command:
    """Befehl (vx, vy, wz) aus den Tasten, mit Rampe gegen Spruenge."""

    def __init__(self, vx_fwd, vx_back, vy, wz, accel):
        self.lim = dict(fwd=vx_fwd, back=vx_back, y=vy, w=wz)
        self.accel = np.array([accel, accel, 2.0 * accel])
        self.target = np.zeros(3)
        self.value = np.zeros(3)
        self.step_size = np.array([0.1, 0.1, 0.1])

    def update(self, held, once, mode, dt):
        if mode == "hold":
            t = np.zeros(3)
            if "w" in held: t[0] += self.lim["fwd"]
            if "s" in held: t[0] -= self.lim["back"]
            if "a" in held: t[1] += self.lim["y"]
            if "d" in held: t[1] -= self.lim["y"]
            if "q" in held: t[2] += self.lim["w"]
            if "e" in held: t[2] -= self.lim["w"]
            self.target = t
        for ch in once:
            if ch == "0":
                self.target[:] = 0.0
            elif mode == "tap":
                i, sgn = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "q": (2, 1), "e": (2, -1)}.get(ch, (None, 0))
                if i is not None:
                    self.target[i] += sgn * self.step_size[i]
        if mode == "tap":
            self.target = np.clip(self.target, [-self.lim["back"], -self.lim["y"], -self.lim["w"]],
                                  [self.lim["fwd"], self.lim["y"], self.lim["w"]])
        step = self.accel * dt
        self.value += np.clip(self.target - self.value, -step, step)
        return tuple(self.value)

    def zero(self):
        self.target[:] = 0.0
        self.value[:] = 0.0


# --------------------------------------------------------------------------------------
# Betriebsarten
# --------------------------------------------------------------------------------------
def run_viewer(sim, kb, cmd):
    import mujoco.viewer

    cb = kb.viewer_key if kb.mode == "tap" else None
    print("Tasten: W/S vor/zurueck | A/D seitwaerts | Q/E drehen | 0 Stopp | R Reset")
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=cb) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = sim.model.body("pelvis").id
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.0, -15.0, 135.0

        # w/a/s/d/q/e sind im Viewer auch Darstellungs-Hotkeys (Static, Auto-Connect, Camera, Select):
        # diese Flags werden festgehalten, damit die Szene beim Steuern nicht flackert.
        guard = {}
        for nm in ("mjVIS_STATIC", "mjVIS_CAMERA", "mjVIS_AUTOCONNECT", "mjVIS_SELECT"):
            f = getattr(mujoco.mjtVisFlag, nm, None)
            if f is not None:
                guard[int(f)] = int(v.opt.flags[int(f)])

        next_t = time.perf_counter()
        last_print = 0.0
        fell_since = None
        dt = sim.step_dt
        while v.is_running():
            held, once = kb.snapshot()
            if "r" in once:
                with v.lock():
                    sim.reset()
                cmd.zero()
                fell_since = None
            c = cmd.update(held, once, kb.mode, dt)
            with v.lock():
                sim.step(c)
                for f, val in guard.items():
                    if int(v.opt.flags[f]) != val:
                        v.opt.flags[f] = val
            v.sync()

            if sim.fell():
                fell_since = fell_since or time.perf_counter()
                if time.perf_counter() - fell_since > 1.0:
                    print("\nRoboter gefallen -> Reset")
                    with v.lock():
                        sim.reset()
                    cmd.zero()
                    fell_since = None
            else:
                fell_since = None

            now = time.perf_counter()
            if now - last_print > 0.5:
                last_print = now
                vx, vy, wz = sim.body_velocity()
                print(f"\rBefehl vx={c[0]:+.2f} vy={c[1]:+.2f} wz={c[2]:+.2f} | gemessen "
                      f"vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f} | Hoehe {sim.data.qpos[2]:.2f} m   ", end="", flush=True)

            next_t += dt
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()  # langsamer als Echtzeit: nicht aufholen
    print()


def run_selftest(sim):
    """Ohne Fenster: festen Ablauf fahren und Kennzahlen drucken (prueft Policy, deploy.yaml und Modell)."""
    scenario = [(2.0, 0.0, 0.0, 0.0, "stehen"), (5.0, 0.4, 0.0, 0.0, "vor 0,4"),
                (3.0, -0.3, 0.0, 0.0, "rueck 0,3"), (3.0, 0.0, 0.25, 0.0, "seitlich 0,25"),
                (3.0, 0.0, 0.0, 0.5, "drehen 0,5"), (2.0, 0.0, 0.0, 0.0, "stehen")]
    fell_at = None
    for dur, vx, vy, wz, label in scenario:
        vm, wm, hm = [], [], []
        for _ in range(int(round(dur / sim.step_dt))):
            sim.step((vx, vy, wz))
            bx, by, bw = sim.body_velocity()
            vm.append((bx, by))
            wm.append(bw)
            hm.append(sim.data.qpos[2])
            if fell_at is None and sim.fell():
                fell_at = round(sim.t, 2)
        h = len(vm) // 2
        vm = np.array(vm)
        print(f"{label:14s} befohlen ({vx:+.2f},{vy:+.2f},{wz:+.2f}) -> gemessen "
              f"({vm[h:, 0].mean():+.2f},{vm[h:, 1].mean():+.2f},{np.mean(wm[h:]):+.2f}) | Hoehe min {min(hm):.2f}")
    print("ERGEBNIS:", "kein Sturz" if fell_at is None else f"gestuerzt bei {fell_at} s")


def find_xml(given):
    if given:
        return given
    here = os.path.dirname(os.path.abspath(__file__))
    hits = glob.glob(os.path.join(here, "**", "g1_23dof_rev_1_0.xml"), recursive=True)
    if not hits:
        sys.exit("g1_23dof_rev_1_0.xml nicht gefunden: --xml <pfad> angeben "
                 "(Ordner g1_description aus ext/unitree_ros/robots/ mit meshes/ kopieren)")
    return hits[0]


def main():
    p = argparse.ArgumentParser(description="MuJoCo Sim-to-Sim mit Tastatursteuerung (G1 23 DoF)")
    p.add_argument("--policy", required=True, help="policy.onnx (oder policy.pt)")
    p.add_argument("--deploy", required=True, help="deploy.yaml des Trainingslaufs")
    p.add_argument("--xml", default=None, help="g1_23dof_rev_1_0.xml (Standard: im Skriptordner suchen)")
    p.add_argument("--vx", type=float, default=0.5, help="max. Vorwaertsgeschwindigkeit m/s (trainiert: 0,5)")
    p.add_argument("--vx-back", type=float, default=0.4, help="max. Rueckwaertsgeschwindigkeit m/s")
    p.add_argument("--vy", type=float, default=0.3, help="max. Seitwaertsgeschwindigkeit m/s (trainiert: 0,3)")
    p.add_argument("--wz", type=float, default=0.5, help="max. Drehrate rad/s (trainiert: 0,5)")
    p.add_argument("--accel", type=float, default=1.0, help="Rampe der Befehle in m/s^2 (Drehen: doppelt)")
    p.add_argument("--dt", type=float, default=0.002, help="MuJoCo-Zeitschritt")
    p.add_argument("--armature", type=float, default=0.01)
    p.add_argument("--delay", type=int, default=0, help="Aktionslatenz in Physikschritten (nur Latenz-Policies)")
    p.add_argument("--friction", type=float, default=0.0, help="Bodenreibung ueberschreiben (0 = Modell)")
    p.add_argument("--mass", type=float, default=0.0, help="Zusatzmasse am Torso in kg")
    p.add_argument("--selftest", action="store_true", help="ohne Fenster: festen Ablauf fahren")
    a = p.parse_args()
    a.xml = find_xml(a.xml)

    sim = Sim(a)
    if a.selftest:
        run_selftest(sim)
        return
    kb = Keyboard()
    cmd = Command(a.vx, a.vx_back, a.vy, a.wz, a.accel)
    try:
        run_viewer(sim, kb, cmd)
    except KeyboardInterrupt:
        print("\nBeendet.")


if __name__ == "__main__":
    main()
