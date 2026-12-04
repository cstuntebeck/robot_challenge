#!/usr/bin/env python3
"""Sim-to-Real: G1 (23 DoF) vom eigenen Rechner steuern - Policy laeuft auf dem PC, nur Motorbefehle gehen per Ethernet (DDS).

ACHTUNG - dieses Skript steuert einen echten Roboter. Es wurde nicht an Hardware getestet.
Erste Laeufe nur: Roboter am Kran/Gestell haengend, Fernbedienung in der Hand (L2+B = Daempfung),
freier Raum, zweite Person. Der Software-Not-Aus ersetzt KEINEN Hardware-Not-Aus.

Ablauf (Zustandsautomat):
    DAMP    Gelenke gedaempft (kp=0). Warten auf  m
    MOVING  Gelenke fahren weich in die Ausgangsstellung (default_joint_pos aus deploy.yaml)
    HOLD    Stellung halten. Kran langsam absenken. Warten auf  g   (Pruefung: aufrecht + in Ausgangsstellung)
    RUN     Policy laeuft, Tastatur steuert. Beginn mit sanfter Einblendung der Policy-Aktionen
    ESTOP   Daempfung (kp=0, kd erhoeht). Beenden mit Strg+C

Tasten (Terminal muss den Fokus haben; Taste halten, Loslassen stoppt nach --key-hold Sekunden):
    W/S vor/zurueck   A/D seitwaerts   Q/E drehen   0 Befehle auf 0
    m Ausgangsstellung anfahren   g Policy starten   LEERTASTE oder x = NOT-AUS

Automatischer Not-Aus bei: Kippwinkel, veraltetem Zustand (>0,1 s), NaN, zu hoher Gelenkgeschwindigkeit,
Gelenkgrenzen, Zeitueberschreitung der Regelschleife, Strg+C/Absturz (Daempfung wird noch gesendet).

Start:
    python g23_real_keyboard.py --net enp3s0 --policy policy.onnx --deploy deploy.yaml --xml g1_description/g1_23dof_rev_1_0.xml
    python g23_real_keyboard.py --selftest all --deploy deploy.yaml        (ohne Roboter, ohne DDS)
    Test gegen Unitrees MuJoCo-Simulator (falls eingesetzt): --net lo --domain 1
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import yaml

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

# ---- Sicherheitsgrenzen (bewusst konservativ) ----
TILT_GRAV_Z = -0.70      # projizierte Gravitation z; > -0,70 entspricht > ~45 Grad Neigung
STALE_S = 0.10           # Zustand aelter als 0,1 s -> Not-Aus
MAX_DQ = 30.0            # rad/s
LIMIT_TOL = 0.15         # rad ausserhalb der Gelenkgrenzen -> Not-Aus
OVERRUN_S = 0.15         # Regelschleife haengt > 0,15 s -> Not-Aus
RUN_UPRIGHT_Z = -0.90    # zum Start der Policy: Neigung < ~25 Grad
DAMP_KD_SCALE = 2.0      # Daempfung = 2 x kd der Policy (kp = 0)
DAMP_KD_MIN = 1.0


def quat_rotate_inverse(q_wxyz, v):
    w, x, y, z = q_wxyz
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return R.T @ np.asarray(v, float)


class State:
    __slots__ = ("q", "dq", "quat", "gyro", "mode_machine", "t_rx")

    def __init__(self, q, dq, quat, gyro, mode_machine, t_rx):
        self.q, self.dq, self.quat, self.gyro = q, dq, quat, gyro
        self.mode_machine, self.t_rx = mode_machine, t_rx


# --------------------------------------------------------------------------------------
# Roboter-Schnittstellen: echt (DDS) und simuliert (Selbsttest)
# --------------------------------------------------------------------------------------
class DdsIO:
    """Unitree-SDK2 (Python): LowState lesen, LowCmd schreiben. Nur Linux offiziell unterstuetzt."""

    def __init__(self, net, domain, motor_ids, dt, release_mode=False):
        import threading

        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmdHG
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as LowStateHG
        from unitree_sdk2py.utils.crc import CRC

        self.ids, self.dt = list(motor_ids), dt
        self._lock = threading.Lock()
        self._latest = None
        self._mode_machine = None
        ChannelFactoryInitialize(domain, net)
        if release_mode:  # nur falls der Debug-Modus nicht per Fernbedienung (L2+R2) aktiviert wurde
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

            msc = MotionSwitcherClient()
            msc.SetTimeout(5.0)
            msc.Init()
            _, result = msc.CheckMode()
            while result and result.get("name"):
                msc.ReleaseMode()
                time.sleep(1.0)
                _, result = msc.CheckMode()
        self._cmd = unitree_hg_msg_dds__LowCmd_()
        self._crc = CRC()
        self._pub = ChannelPublisher("rt/lowcmd", LowCmdHG)
        self._pub.Init()
        self._sub = ChannelSubscriber("rt/lowstate", LowStateHG)
        self._sub.Init(self._on_state, 10)
        self._next = time.perf_counter()

    def _on_state(self, msg):
        s = State(
            q=np.array([msg.motor_state[i].q for i in self.ids], float),
            dq=np.array([msg.motor_state[i].dq for i in self.ids], float),
            quat=np.array(msg.imu_state.quaternion, float),
            gyro=np.array(msg.imu_state.gyroscope, float),
            mode_machine=msg.mode_machine,
            t_rx=time.perf_counter(),
        )
        with self._lock:
            self._latest = s
            self._mode_machine = msg.mode_machine

    def now(self):
        return time.perf_counter()

    def read(self):
        with self._lock:
            return self._latest

    def wait_state(self, timeout=5.0):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if self.read() is not None:
                return True
            time.sleep(0.01)
        return False

    def send(self, q_tgt, kp, kd):
        c = self._cmd
        c.mode_pr = 0  # PR-Modus (Pitch/Roll) fuer Knoechel - wie unitree_rl_gym
        c.mode_machine = self._mode_machine if self._mode_machine is not None else 0
        for m in c.motor_cmd:
            m.mode = 0  # nicht benutzte Plaetze (z. B. fehlende 23-DoF-Gelenke) abgeschaltet
            m.kp = m.kd = m.q = m.dq = m.tau = 0.0
        for j, mid in enumerate(self.ids):
            m = c.motor_cmd[mid]
            m.mode = 1
            m.q, m.dq, m.tau = float(q_tgt[j]), 0.0, 0.0
            m.kp, m.kd = float(kp[j]), float(kd[j])
        c.crc = self._crc.Crc(c)
        self._pub.Write(c)

    def wait_next(self):
        self._next += self.dt
        d = self._next - time.perf_counter()
        if d > 0:
            time.sleep(d)
        else:
            self._next = time.perf_counter()


class FakeIO:
    """Einfacher simulierter Roboter (PD-Gelenke, Traegheit) fuer den Selbsttest. Virtuelle Zeit."""

    def __init__(self, q_init, dt, mode_machine=5):
        self.q, self.dq = q_init.copy(), np.zeros_like(q_init)
        self.dt, self.t = dt, 0.0
        self.tilt = 0.0
        self.frozen = False
        self._frozen_state = None
        self.mode_machine = mode_machine
        self.last_cmd = None

    def now(self):
        return self.t

    def wait_state(self, timeout=5.0):
        return True

    def read(self):
        if self.frozen:
            return self._frozen_state
        quat = np.array([math.cos(self.tilt / 2), math.sin(self.tilt / 2), 0.0, 0.0])
        s = State(self.q.copy(), self.dq.copy(), quat, np.zeros(3), self.mode_machine, self.t)
        self._frozen_state = s
        return s

    def send(self, q_tgt, kp, kd):
        self.last_cmd = (q_tgt.copy(), kp.copy(), kd.copy())
        sub = 10
        h = self.dt / sub
        for _ in range(sub):
            tau = np.clip(kp * (q_tgt - self.q) - kd * self.dq, -88, 88)
            self.dq += (tau / 0.4 - 0.05 * self.dq) * h
            self.q += self.dq * h
        self.t += self.dt

    def wait_next(self):
        pass


# --------------------------------------------------------------------------------------
# Tastatur (Terminal) mit Totmann-Verhalten
# --------------------------------------------------------------------------------------
class TerminalKeys:
    """Liest Tasten aus dem Terminal. Eine Taste gilt `hold` Sekunden lang; Autorepeat haelt sie am Leben."""

    def __init__(self, hold):
        self.hold, self.last = hold, {}
        self._win = os.name == "nt"
        if not self._win:
            import termios
            import tty

            self._termios = termios
            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)  # Strg+C bleibt aktiv

    def _read_chars(self):
        out = []
        if self._win:
            import msvcrt

            while msvcrt.kbhit():
                out.append(msvcrt.getwch())
        else:
            import select

            while select.select([sys.stdin], [], [], 0)[0]:
                ch = sys.stdin.read(1)
                if not ch:
                    break
                out.append(ch)
        return out

    def poll(self, now):
        new = [c.lower() for c in self._read_chars()]
        for c in new:
            self.last[c] = now
        held = {c for c, t in self.last.items() if now - t < self.hold}
        return new, held

    def finished(self):
        return False

    def close(self):
        if not self._win:
            self._termios.tcsetattr(self._fd, self._termios.TCSADRAIN, self._old)


class ScriptedKeys:
    """Tasten nach Drehbuch (Selbsttest): one-shots [(t, ch)], holds [(t0, t1, ch)], hooks [(t, fn)], Ende bei `end`."""

    def __init__(self, oneshots=(), holds=(), hooks=(), end=10.0):
        self.oneshots, self.holds, self.hooks, self.end = list(oneshots), list(holds), list(hooks), end
        self._done = set()
        self._t = 0.0

    def poll(self, now):
        self._t = now
        new = []
        for i, (t, ch) in enumerate(self.oneshots):
            if now >= t and ("o", i) not in self._done:
                self._done.add(("o", i))
                new.append(ch)
        for i, (t, fn) in enumerate(self.hooks):
            if now >= t and ("h", i) not in self._done:
                self._done.add(("h", i))
                fn()
        held = {ch for (t0, t1, ch) in self.holds if t0 <= now < t1}
        return new, held

    def finished(self):
        return self._t >= self.end

    def close(self):
        pass


class Command:
    """Befehl (vx, vy, wz) aus gehaltenen Tasten; Rampe hoch (accel) und schneller runter (decel)."""

    def __init__(self, vx_fwd, vx_back, vy, wz, accel, decel):
        self.lim = (vx_fwd, vx_back, vy, wz)
        self.acc, self.dec = accel, decel
        self.value = np.zeros(3)
        self.target = np.zeros(3)

    def update(self, held, dt):
        vf, vb, vy, wz = self.lim
        t = np.zeros(3)
        t[0] = (vf if "w" in held else 0.0) - (vb if "s" in held else 0.0)
        t[1] = (vy if "a" in held else 0.0) - (vy if "d" in held else 0.0)
        t[2] = (wz if "q" in held else 0.0) - (wz if "e" in held else 0.0)
        if "0" in held:
            t[:] = 0.0
        self.target = t
        for i in range(3):
            rate = (self.acc if abs(t[i]) > abs(self.value[i]) else self.dec) * (2.0 if i == 2 else 1.0)
            step = rate * dt
            self.value[i] += float(np.clip(t[i] - self.value[i], -step, step))
        return self.value.copy()

    def zero(self):
        self.value[:] = 0.0
        self.target[:] = 0.0


# --------------------------------------------------------------------------------------
# Regler / Zustandsautomat
# --------------------------------------------------------------------------------------
class Controller:
    def __init__(self, io, cfg, policy, keys, cmd, args, lo, hi):
        ids = cfg["joint_ids_map"]
        self.ids = ids
        self.names = [SDK_NAMES[i] for i in ids]
        self.n = len(ids)
        self.kp = np.array([cfg["stiffness"][i] for i in ids], float)
        self.kd = np.array([cfg["damping"][i] for i in ids], float)
        self.kd_damp = np.maximum(self.kd * DAMP_KD_SCALE, DAMP_KD_MIN)
        self.q0 = np.array(cfg["default_joint_pos"], float)
        act = cfg["actions"]["JointPositionAction"]
        self.a_scale, self.a_offset = np.array(act["scale"], float), np.array(act["offset"], float)
        self.dt = float(cfg["step_dt"])
        obs_cfg = cfg["observations"]
        self.order = list(obs_cfg.keys())
        self.hist = {k: obs_cfg[k].get("history_length", 1) or 1 for k in self.order}
        self.scale = {k: np.array(obs_cfg[k]["scale"], float) for k in self.order}
        self.io, self.policy, self.keys, self.cmd, self.args = io, policy, keys, cmd, args
        self.lo, self.hi = lo, hi
        self.state, self.reason = "DAMP", ""
        self.t_state = io.now()
        self.buffers = {k: None for k in self.order}
        self.last_action = np.zeros(self.n)
        self.prev_tgt = self.q0.copy()
        self.q_start = self.q0.copy()
        self.last_now = io.now()
        self.last_print = -1.0
        self.log = {k: [] for k in ("t", "state", "cmd", "grav_z", "q", "dq", "action", "q_tgt")}
        self.history = []

    # ---- Hilfen ----
    def say(self, text):
        print(f"\n[{self.io.now():7.2f}s] {text}", flush=True)
        self.history.append((self.io.now(), text))

    def grav_z(self, s):
        return float(quat_rotate_inverse(s.quat, [0.0, 0.0, -1.0])[2])

    def set_state(self, name):
        self.state, self.t_state = name, self.io.now()

    def trigger(self, reason):
        if self.state != "ESTOP":
            self.reason = reason
            self.set_state("ESTOP")
            self.say(f"*** NOT-AUS: {reason} *** Gelenke gedaempft. Beenden mit Strg+C.")

    def safety(self, s, now):
        if s is None:
            return "keine Zustandsdaten empfangen"
        if now - s.t_rx > STALE_S:
            return f"Zustand veraltet ({now - s.t_rx:.2f} s)"
        if not (np.all(np.isfinite(s.q)) and np.all(np.isfinite(s.dq)) and np.all(np.isfinite(s.quat))):
            return "NaN/Inf im Zustand"
        if np.max(np.abs(s.dq)) > MAX_DQ:
            return f"Gelenkgeschwindigkeit {np.max(np.abs(s.dq)):.1f} rad/s"
        if self.state in ("MOVING", "HOLD", "RUN"):
            if self.grav_z(s) > TILT_GRAV_Z:
                return f"Kippwinkel (gz={self.grav_z(s):.2f})"
            if np.any(s.q < self.lo - LIMIT_TOL) or np.any(s.q > self.hi + LIMIT_TOL):
                return "Gelenkgrenze ueberschritten"
        return None

    # ---- Beobachtung / Policy ----
    def _term(self, k, s, cmd):
        if k == "base_ang_vel":
            return s.gyro.copy()
        if k == "projected_gravity":
            return quat_rotate_inverse(s.quat, [0.0, 0.0, -1.0])
        if k == "velocity_commands":
            return np.array(cmd)
        if k == "joint_pos_rel":
            return s.q - self.q0
        if k == "joint_vel_rel":
            return s.dq.copy()
        if k == "last_action":
            return self.last_action.copy()
        raise KeyError(f"Beobachtung {k} nicht implementiert")

    def build_obs(self, s, cmd):
        parts = []
        for k in self.order:
            v = self._term(k, s, cmd) * self.scale[k]
            if self.buffers[k] is None:
                self.buffers[k] = [v] * self.hist[k]
            else:
                self.buffers[k] = self.buffers[k][1:] + [v]
            parts.append(np.concatenate(self.buffers[k]))
        return np.concatenate(parts).astype(np.float32)

    # ---- ein Regelschritt ----
    def step(self):
        io, a = self.io, self.args
        now = io.now()
        loop_dt = now - self.last_now
        self.last_now = now
        s = io.read()
        new, held = self.keys.poll(now)

        if self.state != "ESTOP":
            reason = self.safety(s, now)
            if reason is None and self.state in ("MOVING", "RUN") and loop_dt > OVERRUN_S:
                reason = f"Regelschleife zu langsam ({loop_dt * 1000:.0f} ms)"
            if reason is None and any(k in new for k in (" ", "x")):
                reason = "Not-Aus-Taste"
            if reason:
                self.trigger(reason)

        q_tgt, kp, kd = self.q0, np.zeros(self.n), self.kd_damp  # Standard: Daempfung
        c = self.cmd.update(held if self.state == "RUN" else set(), self.dt)
        action = np.zeros(self.n)

        if self.state == "DAMP":
            if "m" in new:
                dev = float(np.max(np.abs(s.q - self.q0)))
                if dev > a.max_start_dev:
                    self.say(f"Start verweigert: Gelenke weichen bis {dev:.2f} rad von der Ausgangsstellung ab "
                             f"(max {a.max_start_dev}). Haengt der Roboter frei und ist er im Debug-Modus?")
                else:
                    self.q_start = s.q.copy()
                    self.set_state("MOVING")
                    self.say(f"Fahre in Ausgangsstellung ({a.move_time:.1f} s, max. Abweichung {dev:.2f} rad)")
        elif self.state == "MOVING":
            u = min(1.0, (now - self.t_state) / a.move_time)
            sm = u * u * (3 - 2 * u)
            q_tgt = self.q_start + sm * (self.q0 - self.q_start)
            kp = self.kp * min(1.0, (now - self.t_state) / 1.0)
            kd = self.kd
            if u >= 1.0:
                self.set_state("HOLD")
                self.say("Ausgangsstellung erreicht. Kran jetzt langsam absenken, dann  g  fuer Policy-Start.")
        elif self.state == "HOLD":
            q_tgt, kp, kd = self.q0, self.kp, self.kd
            if "g" in new:
                dev = float(np.max(np.abs(s.q - self.q0)))
                if self.grav_z(s) > RUN_UPRIGHT_Z:
                    self.say(f"Start verweigert: Roboter nicht aufrecht (gz={self.grav_z(s):.2f})")
                elif dev > a.max_hold_dev:
                    self.say(f"Start verweigert: Gelenke {dev:.2f} rad von der Ausgangsstellung entfernt "
                             f"(max {a.max_hold_dev})")
                else:
                    self.buffers = {k: None for k in self.order}
                    self.last_action[:] = 0.0
                    self.prev_tgt = s.q.copy()
                    self.cmd.zero()
                    self.set_state("RUN")
                    self.say("Policy gestartet. W/S A/D Q/E steuern, LEERTASTE oder x = NOT-AUS.")
        elif self.state == "RUN":
            try:
                obs = self.build_obs(s, c)
                act = np.asarray(self.policy(obs), float).reshape(-1)
                if act.shape[0] != self.n or not np.all(np.isfinite(act)):
                    raise ValueError("ungueltige Aktion")
            except Exception as e:  # noqa: BLE001
                self.trigger(f"Policy-Fehler: {e!r}")
                act = None
            if act is not None:
                act = np.clip(act, -a.action_clip, a.action_clip)
                action = act
                self.last_action = act.copy()
                blend = min(1.0, (now - self.t_state) / a.blend_time)
                tgt = self.a_offset + blend * self.a_scale * act
                tgt = self.prev_tgt + np.clip(tgt - self.prev_tgt, -a.max_target_step, a.max_target_step)
                tgt = np.clip(tgt, self.lo + 0.05, self.hi - 0.05)
                self.prev_tgt = tgt
                q_tgt, kp, kd = tgt, self.kp, self.kd

        io.send(q_tgt, kp, kd)

        if s is not None:
            for k, v in (("t", now), ("state", self.state), ("cmd", c.copy()), ("grav_z", self.grav_z(s)),
                         ("q", s.q.copy()), ("dq", s.dq.copy()), ("action", action.copy()), ("q_tgt", np.asarray(q_tgt).copy())):
                self.log[k].append(v)
        if now - self.last_print > 0.5 and not isinstance(io, FakeIO):
            self.last_print = now
            gz = self.grav_z(s) if s is not None else float("nan")
            print(f"\r{self.state:6s} cmd=({c[0]:+.2f},{c[1]:+.2f},{c[2]:+.2f}) gz={gz:+.2f} "
                  f"max|dq|={np.max(np.abs(s.dq)) if s is not None else float('nan'):5.1f} "
                  f"{'  ' + self.reason if self.reason else ''}      ", end="", flush=True)

    def run(self):
        io = self.io
        try:
            if not io.wait_state(5.0):
                print("Keine LowState-Daten empfangen. Netzwerk/Interface/Debug-Modus pruefen.")
                return
            s = io.read()
            self.say(f"Verbunden. mode_machine={s.mode_machine}, Gelenkfehler zur Ausgangsstellung "
                     f"max {np.max(np.abs(s.q - self.q0)):.2f} rad. Taste  m  = Ausgangsstellung anfahren.")
            while not self.keys.finished():
                self.step()
                io.wait_next()
        except KeyboardInterrupt:
            self.say("Abbruch durch Benutzer (Strg+C)")
        finally:
            for _ in range(int(1.0 / self.dt)):  # Daempfung zum Schluss, egal was passiert
                try:
                    io.send(self.q0, np.zeros(self.n), self.kd_damp)
                    io.wait_next()
                except Exception:  # noqa: BLE001
                    break
            self.keys.close()

    def save_log(self, path):
        if not self.log["t"]:
            return
        np.savez(path, **{k: np.array(v) for k, v in self.log.items()}, joints=np.array(self.names))
        print(f"\nLog gespeichert: {path}")


# --------------------------------------------------------------------------------------
# Hilfsfunktionen / Main
# --------------------------------------------------------------------------------------
def load_policy(path):
    if path is None:
        return lambda obs: np.zeros(23)
    if path.lower().endswith(".onnx"):
        import onnxruntime as ort

        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return lambda obs: sess.run(None, {name: obs[None]})[0][0]
    import torch

    pol = torch.jit.load(path, map_location="cpu").eval()

    def f(obs):
        with torch.no_grad():
            return pol(torch.from_numpy(obs)[None])[0].numpy()

    return f


def load_limits(xml, names):
    import mujoco

    m = mujoco.MjModel.from_xml_path(xml)
    lo, hi = [], []
    for nm in names:
        r = m.joint(nm).range
        if not r[0] < r[1]:
            sys.exit(f"Gelenk {nm} hat keine Grenzen im MJCF - Abbruch.")
        lo.append(r[0])
        hi.append(r[1])
    return np.array(lo), np.array(hi)


def build_args():
    p = argparse.ArgumentParser(description="G1 23DoF Sim-to-Real (Policy auf PC, Befehle per DDS)")
    p.add_argument("--net", help="Netzwerkschnittstelle zum Roboter (Linux: z. B. enp3s0, siehe 'ip a')")
    p.add_argument("--domain", type=int, default=0, help="DDS-Domain (Roboter 0; unitree_mujoco meist 1)")
    p.add_argument("--policy", help="policy.onnx (oder policy.pt)")
    p.add_argument("--deploy", required=True, help="deploy.yaml des Trainingslaufs")
    p.add_argument("--xml", help="g1_23dof_rev_1_0.xml - liefert die Gelenkgrenzen (Pflicht am echten Roboter)")
    p.add_argument("--vx", type=float, default=0.3, help="max. vorwaerts m/s (Training 0,5)")
    p.add_argument("--vx-back", type=float, default=0.2, help="max. rueckwaerts m/s")
    p.add_argument("--vy", type=float, default=0.2, help="max. seitwaerts m/s")
    p.add_argument("--wz", type=float, default=0.3, help="max. Drehrate rad/s")
    p.add_argument("--accel", type=float, default=0.5, help="Rampe hoch (m/s^2)")
    p.add_argument("--decel", type=float, default=1.5, help="Rampe runter (m/s^2)")
    p.add_argument("--key-hold", type=float, default=0.8, help="Sekunden, die eine Taste ohne Autorepeat gilt")
    p.add_argument("--move-time", type=float, default=5.0, help="Dauer der Fahrt in die Ausgangsstellung")
    p.add_argument("--max-start-dev", type=float, default=1.5, help="max. Abweichung (rad) beim Start der Fahrt")
    p.add_argument("--max-hold-dev", type=float, default=0.30, help="max. Abweichung (rad) beim Policy-Start")
    p.add_argument("--blend-time", type=float, default=1.0, help="Einblendung der Policy in s")
    p.add_argument("--action-clip", type=float, default=10.0)
    p.add_argument("--max-target-step", type=float, default=0.35, help="max. Aenderung des Sollwinkels je Schritt (rad)")
    p.add_argument("--release-mode", action="store_true", help="Motion-Service per SDK freigeben (sonst Debug-Modus per L2+R2)")
    p.add_argument("--log-dir", default="real_logs")
    p.add_argument("--selftest", choices=["all", "normal", "tilt", "estopkey", "stale", "refuse"],
                   help="ohne Roboter: Zustandsautomat und Not-Aus pruefen")
    return p.parse_args()


def make_controller(args, io, cfg, keys, policy, lo=None, hi=None):
    ids = cfg["joint_ids_map"]
    names = [SDK_NAMES[i] for i in ids]
    if lo is None:
        lo, hi = load_limits(args.xml, names)
    cmd = Command(args.vx, args.vx_back, args.vy, args.wz, args.accel, args.decel)
    return Controller(io, cfg, policy, keys, cmd, args, lo, hi)


def selftest(args, cfg, which):
    ids = cfg["joint_ids_map"]
    q0 = np.array(cfg["default_joint_pos"], float)
    dt = float(cfg["step_dt"])
    results = {}
    scenarios = ["normal", "tilt", "estopkey", "stale", "refuse"] if which == "all" else [which]
    args.move_time = 3.0
    for sc in scenarios:
        rng = np.random.default_rng(0)
        q_init = q0 + rng.uniform(-0.3, 0.3, q0.shape)
        if sc == "refuse":
            q_init = q0 + 2.5
        io = FakeIO(q_init, dt)
        base = dict(oneshots=[(0.5, "m"), (5.0, "g")], holds=[(7.0, 9.0, "w")], end=12.0)
        if sc == "tilt":
            base["hooks"] = [(9.5, lambda io=io: setattr(io, "tilt", 0.9))]
        if sc == "estopkey":
            base["oneshots"].append((9.5, " "))
        if sc == "stale":
            base["hooks"] = [(9.5, lambda io=io: setattr(io, "frozen", True))]
        keys = ScriptedKeys(**base)
        lo, hi = q0 - 3.0, q0 + 3.0
        ctrl = make_controller(args, io, cfg, keys, load_policy(None), lo, hi)
        ctrl.run()
        ok = {
            "normal": ctrl.state == "RUN" and float(np.abs(ctrl.cmd.value[0] - 0.0)) <= args.vx + 1e-6,
            "tilt": ctrl.state == "ESTOP" and "Kipp" in ctrl.reason,
            "estopkey": ctrl.state == "ESTOP" and "Taste" in ctrl.reason,
            "stale": ctrl.state == "ESTOP" and "veraltet" in ctrl.reason,
            "refuse": ctrl.state == "DAMP",
        }[sc]
        reached_run = any(h[1].startswith("Policy gestartet") for h in ctrl.history)
        if sc == "normal":
            ok = ok and reached_run
        extra = ""
        if sc == "normal":
            vmax = max(float(c[0]) for c in ctrl.log["cmd"])
            extra = f" | max. Befehl vx={vmax:.2f} (Grenze {args.vx})"
        print(f"\nSELFTEST {sc:9s}: {'PASS' if ok else 'FAIL'} (Endzustand {ctrl.state}, Grund: {ctrl.reason or '-'}){extra}")
        results[sc] = ok
    print("\nGESAMT:", "ALLE BESTANDEN" if all(results.values()) else "FEHLER")
    return all(results.values())


def main():
    args = build_args()
    cfg = yaml.safe_load(open(args.deploy))
    if args.selftest:
        sys.exit(0 if selftest(args, cfg, args.selftest) else 1)
    if not args.net or not args.policy or not args.xml:
        sys.exit("Am echten Roboter sind --net, --policy und --xml Pflicht.")

    print(__doc__)
    ans = input("Roboter haengt am Kran/Gestell, Fernbedienung (L2+B) in der Hand, Raum frei, "
                "Roboter im Debug-Modus (L2+R2)?  Zum Fortfahren  JA  eintippen: ")
    if ans.strip() != "JA":
        sys.exit("Abgebrochen.")

    ids = cfg["joint_ids_map"]
    io = DdsIO(args.net, args.domain, ids, float(cfg["step_dt"]), args.release_mode)
    policy = load_policy(args.policy)
    keys = TerminalKeys(args.key_hold)
    ctrl = make_controller(args, io, cfg, keys, policy)
    try:
        ctrl.run()
    finally:
        os.makedirs(args.log_dir, exist_ok=True)
        ctrl.save_log(os.path.join(args.log_dir, time.strftime("real_%Y%m%d_%H%M%S.npz")))


if __name__ == "__main__":
    main()
