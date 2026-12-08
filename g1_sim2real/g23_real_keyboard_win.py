#!/usr/bin/env python3
"""Sim-to-Real (WINDOWS-Variante): G1 (23 DoF) vom eigenen Rechner steuern - Policy laeuft auf dem PC,
nur Motorbefehle gehen per Ethernet (DDS).

ACHTUNG - dieses Skript steuert einen echten Roboter. Es wurde nicht an Hardware getestet.
Erste Laeufe nur: Roboter am Kran/Gestell haengend, Fernbedienung in der Hand (L2+B = Daempfung),
freier Raum, zweite Person. Der Software-Not-Aus ersetzt KEINEN Hardware-Not-Aus.

Zustandsautomat, Sicherheitslogik und Policy-Anbindung sind identisch zu g23_real_keyboard.py (Linux).
Windows-spezifisch:
    - Netzwerk: --net nimmt "auto" (Standard, sucht den Adapter mit 192.168.123.x), die IPv4 des PCs oder einen
      Adapternamen. Die IP-Variante ist unter Windows die zuverlaessigste.
    - Tastatur: echter Totmann (GetAsyncKeyState): Loslassen stoppt sofort. Fahrtasten wirken nur, solange das
      Terminalfenster den Fokus hat. NOT-AUS (Leertaste, x, Esc) wirkt GLOBAL, auch in anderen Fenstern.
    - Timing: 1-ms-Timer, hybrides Warten, hoehere Prioritaet, Garbage Collector aus, Policy-Warmup mit Zeitmessung.
    - Konsole: QuickEdit aus (ein Klick ins Fenster friert sonst das Programm ein). Fenster schliessen
      oder Abmelden sendet noch Daempfung.
    - Beim Start: Test der CRC-Berechnung und Messung der LowState-Rate (erkennt Firewall-/Netzwerkprobleme).

Ablauf (Zustandsautomat):
    DAMP    Gelenke gedaempft (kp=0). Warten auf  m
    MOVING  Gelenke fahren weich in die Ausgangsstellung (default_joint_pos aus deploy.yaml)
    HOLD    Stellung halten. Kran langsam absenken. Warten auf  g   (Pruefung: aufrecht + in Ausgangsstellung)
    RUN     Policy laeuft, Tastatur steuert. Beginn mit sanfter Einblendung der Policy-Aktionen
    ESTOP   Daempfung (kp=0, kd erhoeht). Beenden mit Strg+C

Tasten (Taste gedrueckt halten, Loslassen stoppt):
    W/S vor/zurueck   A/D seitwaerts   Q/E drehen   0 Befehle auf 0
    m Ausgangsstellung anfahren   g Policy starten   LEERTASTE, x oder Esc = NOT-AUS

Automatischer Not-Aus bei: Kippwinkel, veraltetem Zustand (>0,1 s), NaN, zu hoher Gelenkgeschwindigkeit,
Gelenkgrenzen, Zeitueberschreitung der Regelschleife, Strg+C/Absturz/Fenster schliessen (Daempfung wird gesendet).

Start (PowerShell / Eingabeaufforderung):
    python g23_real_keyboard_win.py --policy policy.onnx --deploy deploy.yaml --xml g1_description/g1_23dof_rev_1_0.xml
    python g23_real_keyboard_win.py --list-interfaces                      (zeigt die erkannten IPv4-Adressen)
    python g23_real_keyboard_win.py --selftest all --deploy deploy.yaml    (ohne Roboter, ohne DDS)
"""

import argparse
import ctypes
import gc
import math
import os
import re
import socket
import subprocess
import sys
import threading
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


# --------------------------------------------------------------------------------------
# Windows-Hilfen: Netzwerk-Erkennung und Systemeinstellungen
# --------------------------------------------------------------------------------------
IPV4_RE = re.compile(r"\d{1,3}(\.\d{1,3}){3}")


def local_ipv4s():
    """IPv4-Adressen dieses PCs (Hostname-Aufloesung + ipconfig als Ergaenzung)."""
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    if os.name == "nt":
        try:
            out = subprocess.run(["ipconfig"], capture_output=True, text=True, errors="ignore", timeout=5).stdout
            ips.update(re.findall(r"IPv4[^\r\n:]*:\s*(\d+\.\d+\.\d+\.\d+)", out))
        except Exception:  # noqa: BLE001
            pass
    return sorted(ips)


def find_robot_ip(prefix="192.168.123."):
    cand = [ip for ip in local_ipv4s() if ip.startswith(prefix)]
    return cand[0] if cand else None


def resolve_net(net):
    """-> (interface_name, ip). Genau eines von beiden ist gesetzt."""
    if net is None or net.lower() == "auto":
        ip = find_robot_ip()
        if ip is None:
            sys.exit("Kein Netzwerkadapter mit 192.168.123.x gefunden. Adapter fuer das Roboterkabel auf eine feste IP "
                     "stellen (z. B. 192.168.123.99 / 255.255.255.0, kein Gateway) oder --net <IP-des-PCs> angeben. "
                     "Erkannt: " + (", ".join(local_ipv4s()) or "nichts"))
        return None, ip
    if IPV4_RE.fullmatch(net):
        return None, net
    return net, None


def win_setup():
    """Windows-Feinschliff fuer saubere Regelzeiten. Gibt eine Funktion zurueck, die alles zuruecksetzt."""
    try:  # Konsolenausgabe darf nie wegen Sonderzeichen abstuerzen
        sys.stdout.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
    if os.name != "nt":
        return lambda: None
    undo = []
    k32 = ctypes.windll.kernel32
    try:  # Timer-Aufloesung 1 ms (Standard ~15,6 ms) - sonst wackelt der 50-Hz-Takt
        ctypes.windll.winmm.timeBeginPeriod(1)
        undo.append(lambda: ctypes.windll.winmm.timeEndPeriod(1))
    except Exception:  # noqa: BLE001
        print("Hinweis: 1-ms-Timer nicht verfuegbar.")
    try:  # QuickEdit aus: Ein Klick ins Konsolenfenster pausiert sonst den Prozess (Regelschleife steht!)
        k32.GetStdHandle.restype = ctypes.c_void_p
        k32.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        k32.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        h = k32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            old = mode.value
            k32.SetConsoleMode(h, (old | 0x0080) & ~0x0040)  # EXTENDED_FLAGS an, QUICK_EDIT aus
            undo.append(lambda: k32.SetConsoleMode(h, old))
    except Exception:  # noqa: BLE001
        print("Hinweis: QuickEdit konnte nicht abgeschaltet werden - NICHT ins Konsolenfenster klicken/markieren!")
    try:  # Prozess-Prioritaet "Ueber normal"
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00008000)
    except Exception:  # noqa: BLE001
        pass

    def cleanup():
        for f in reversed(undo):
            try:
                f()
            except Exception:  # noqa: BLE001
                pass

    return cleanup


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
    """Unitree-SDK2 (Python): LowState lesen, LowCmd schreiben. Windows ist vom SDK nicht offiziell unterstuetzt."""

    def __init__(self, net, domain, motor_ids, dt, release_mode=False):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmdHG
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as LowStateHG
        from unitree_sdk2py.utils.crc import CRC

        self.ids, self.dt = list(motor_ids), dt
        self._lock = threading.Lock()
        self._latest = None
        self._mode_machine = None
        self._n_rx = 0
        iface, ip = resolve_net(net)
        if ip:  # Adapter ueber seine IP waehlen (unter Windows robuster als Adaptername)
            cfg_xml = (
                '<CycloneDDS><Domain Id="any"><General><Interfaces>'
                f'<NetworkInterface address="{ip}" priority="default" multicast="default" />'
                "</Interfaces></General></Domain></CycloneDDS>"
            )
            os.environ["CYCLONEDDS_URI"] = cfg_xml
            # Das SDK uebergibt ohne Adapternamen seine eigene "autodetermine"-Konfiguration an Domain()
            # und ignoriert damit CYCLONEDDS_URI. Mit mehreren aktiven Adaptern (WLAN, VPN, Hyper-V)
            # landet DDS dann am falschen Adapter (0 Hz). Deshalb die Konfiguration direkt im SDK setzen.
            import unitree_sdk2py.core.channel as _ch
            _ch.ChannelConfigAutoDetermine = cfg_xml
            print(f"DDS ueber Netzwerkadapter mit IP {ip}")
            ChannelFactoryInitialize(domain)
        else:
            print(f"DDS ueber Netzwerkadapter '{iface}'")
            ChannelFactoryInitialize(domain, iface)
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
        try:  # CRC-Selbsttest: unter Windows nicht selbstverstaendlich (SDK nutzt unter Linux eine C-Bibliothek)
            t0 = time.perf_counter()
            for _ in range(20):
                self._crc.Crc(self._cmd)
            ms = (time.perf_counter() - t0) / 20 * 1000
        except Exception as e:  # noqa: BLE001
            sys.exit(f"CRC-Berechnung des Unitree-SDK schlaegt fehl ({e!r}). Ohne gueltige CRC ignoriert der Roboter alle Befehle.")
        print(f"CRC-Berechnung: {ms:.2f} ms je Nachricht" + ("   <-- ZU LANGSAM fuer den Regeltakt" if ms > 0.4 * dt * 1000 else ""))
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
            self._n_rx += 1

    def measure_rate(self, dur=1.0):
        n0, t0 = self._n_rx, time.perf_counter()
        time.sleep(dur)
        return (self._n_rx - n0) / (time.perf_counter() - t0)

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
        if d <= 0:  # Schritt zu spaet fertig -> Takt neu starten
            self._next = time.perf_counter()
            return
        if d > 0.003:  # grob schlafen, die letzten ~2 ms aktiv warten (Windows-Sleep ist ungenau)
            time.sleep(d - 0.002)
        while time.perf_counter() < self._next:
            pass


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
    """Nur Linux/macOS: liest Tasten aus dem Terminal. Eine Taste gilt `hold` Sekunden; Autorepeat haelt sie am Leben."""

    def __init__(self, hold):
        import termios
        import tty

        self.hold, self.last = hold, {}
        self._termios = termios
        self._fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)  # Strg+C bleibt aktiv

    def _read_chars(self):
        import select

        out = []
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
        self._termios.tcsetattr(self._fd, self._termios.TCSADRAIN, self._old)


class WinKeys:
    """Windows-Tastatur mit echtem Totmann.

    - Fahrtasten (W A S D Q E 0) zaehlen nur, solange sie PHYSISCH gedrueckt sind (GetAsyncKeyState) UND das Fenster
      den Fokus hat, das beim Start aktiv war. Zusaetzlich muss die Taste einmal als Zeichen im Terminal angekommen
      sein - so loesen Tasten, die in einem anderen Tab/Fenster gedrueckt werden, nie einen Befehl aus.
    - m / g kommen als Zeichen aus dem Terminal (brauchen Fokus).
    - NOT-AUS (Leertaste, x, Esc) wird GLOBAL erkannt, auch wenn ein anderes Fenster den Fokus hat.
    - Strg+C kommt hier als Steuerzeichen 0x03 an und wird in KeyboardInterrupt umgewandelt.
    - Fenster schliessen / Abmelden / Herunterfahren: Die Hauptschleife beendet sich und sendet noch Daempfung.
    """

    VK = {"w": (0x57,), "a": (0x41,), "s": (0x53,), "d": (0x44,), "q": (0x51,), "e": (0x45,), "0": (0x30, 0x60)}
    ESTOP_VK = (0x20, 0x58, 0x1B)  # Leertaste, X, Esc

    def __init__(self):
        import msvcrt

        self._m = msvcrt
        self._u32 = ctypes.windll.user32
        self._u32.GetForegroundWindow.restype = ctypes.c_void_p
        self._u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self._u32.GetAsyncKeyState.restype = ctypes.c_short
        self.hwnd = self._u32.GetForegroundWindow()  # = Terminalfenster (dort wurde gerade JA getippt)
        if not self.hwnd:
            print("Warnung: Vordergrundfenster nicht ermittelbar - Fokuspruefung der Fahrtasten ist aus.")
        self.armed = set()
        self._prev_estop = False
        self._stop = threading.Event()
        self._done = threading.Event()
        while self._m.kbhit():  # Tastaturpuffer leeren (z. B. Enter vom JA)
            self._m.getwch()
        HandlerRoutine = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)

        def handler(ev):
            if ev in (0, 1):  # Strg+C / Strg+Break: Python behandelt das selbst
                return 0
            self._stop.set()  # Fenster schliessen / Abmelden / Herunterfahren
            self._done.wait(4.0)  # Hauptschleife sendet noch Daempfung; Windows beendet den Prozess nach ca. 5 s
            return 1

        self._handler = HandlerRoutine(handler)  # Referenz halten, sonst raeumt der GC den Callback weg
        ctypes.windll.kernel32.SetConsoleCtrlHandler(self._handler, True)

    def _down(self, vks):
        return any(self._u32.GetAsyncKeyState(v) & 0x8000 for v in vks)

    def _read_chars(self):
        out = []
        while self._m.kbhit():
            ch = self._m.getwch()
            if ch in ("\x00", "\xe0"):  # Sondertaste (Pfeile, F-Tasten): zweites Zeichen verwerfen
                if self._m.kbhit():
                    self._m.getwch()
                continue
            if ch == "\x03":
                raise KeyboardInterrupt
            out.append(ch)
        return out

    def poll(self, now):
        new = [c.lower() for c in self._read_chars()]
        focused = (not self.hwnd) or self._u32.GetForegroundWindow() == self.hwnd
        if focused:
            for c in new:
                if c in self.VK:
                    self.armed.add(c)
        held = set()
        for c in list(self.armed):
            if focused and self._down(self.VK[c]):
                held.add(c)
            else:
                self.armed.discard(c)  # losgelassen oder Fokus weg -> sofort aus
        estop = self._down(self.ESTOP_VK)
        if estop and not self._prev_estop:
            new.append(" ")  # Controller wertet " " als Not-Aus-Taste
        self._prev_estop = estop
        return new, held

    def finished(self):
        return self._stop.is_set()

    def close(self):
        pass

    def finish(self):
        """Ganz am Ende aufrufen (nach Log-Speicherung): gibt ein wartendes Fenster-schliessen-Ereignis frei."""
        self._done.set()


def make_keys(args):
    if os.name == "nt":
        return WinKeys()
    return TerminalKeys(args.key_hold if args.key_hold is not None else 0.8)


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

    def warmup(self, n=30):
        """Policy vorwaermen und Rechenzeit messen (die erste Inferenz ist langsam und koennte sonst den Zeitwaechter ausloesen)."""
        dim = int(sum(np.atleast_1d(self.scale[k]).size * self.hist[k] for k in self.order))
        x, ts = np.zeros(dim, np.float32), []
        try:
            for _ in range(n):
                t0 = time.perf_counter()
                self.policy(x)
                ts.append((time.perf_counter() - t0) * 1000)
        except Exception as e:  # noqa: BLE001
            self.say(f"WARNUNG: Policy-Warmup fehlgeschlagen ({e!r}). Beobachtungsdimension laut deploy.yaml: {dim} - "
                     "passt sie zur Policy?")
            return
        ts = np.array(ts[5:] if len(ts) > 8 else ts)
        self.say(f"Policy-Inferenz: Mittel {ts.mean():.2f} ms, max {ts.max():.2f} ms (Regeltakt {self.dt * 1000:.0f} ms)")
        if ts.max() > 0.5 * self.dt * 1000:
            self.say("WARNUNG: Inferenz belegt mehr als die Haelfte des Regeltakts - andere Programme schliessen.")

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
            if hasattr(io, "measure_rate"):
                rate = io.measure_rate(1.0)
                self.say(f"LowState-Rate: {rate:.0f} Hz" + ("" if rate >= 2.0 / self.dt else
                         "   <-- ZU NIEDRIG! Windows-Firewall (Netzwerkprofil 'Privat', Python freigeben), Adapter und IP pruefen."))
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

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1  # kleine MLP-Policy: ein Thread ist schneller und ruhiger (weniger Jitter)
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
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
    p.add_argument("--net", default="auto",
                   help="'auto' (Adapter mit 192.168.123.x), IPv4 des PCs (z. B. 192.168.123.99) oder Adaptername")
    p.add_argument("--domain", type=int, default=0, help="DDS-Domain (Roboter 0; unitree_mujoco meist 1)")
    p.add_argument("--policy", help="policy.onnx (oder policy.pt)")
    p.add_argument("--list-interfaces", action="store_true", help="erkannte IPv4-Adressen des PCs anzeigen und beenden")
    p.add_argument("--deploy", help="deploy.yaml des Trainingslaufs")
    p.add_argument("--xml", help="g1_23dof_rev_1_0.xml - liefert die Gelenkgrenzen (Pflicht am echten Roboter)")
    p.add_argument("--vx", type=float, default=0.3, help="max. vorwaerts m/s (Training 0,5)")
    p.add_argument("--vx-back", type=float, default=0.2, help="max. rueckwaerts m/s")
    p.add_argument("--vy", type=float, default=0.2, help="max. seitwaerts m/s")
    p.add_argument("--wz", type=float, default=0.3, help="max. Drehrate rad/s")
    p.add_argument("--accel", type=float, default=0.5, help="Rampe hoch (m/s^2)")
    p.add_argument("--decel", type=float, default=1.5, help="Rampe runter (m/s^2)")
    p.add_argument("--key-hold", type=float, default=None, help="nur Linux/macOS: Sekunden, die eine Taste ohne Autorepeat gilt")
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
    if args.list_interfaces:
        print("Erkannte IPv4-Adressen:", ", ".join(local_ipv4s()) or "keine")
        print("Roboter-Adapter (192.168.123.x):", find_robot_ip() or "NICHT gefunden - feste IP am Ethernet-Adapter setzen")
        return
    if not args.deploy:
        sys.exit("--deploy (deploy.yaml) ist Pflicht.")
    with open(args.deploy, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.selftest:
        sys.exit(0 if selftest(args, cfg, args.selftest) else 1)
    if not args.policy or not args.xml:
        sys.exit("Am echten Roboter sind --policy und --xml Pflicht.")

    cleanup = win_setup()
    keys = ctrl = None
    try:
        print(__doc__)
        ans = input("Roboter haengt am Kran/Gestell, Fernbedienung (L2+B) in der Hand, Raum frei, "
                    "Roboter im Debug-Modus (L2+R2)?  Zum Fortfahren  JA  eintippen: ")
        if ans.strip() != "JA":
            sys.exit("Abgebrochen.")
        keys = make_keys(args)  # merkt sich das aktive Fenster = dieses Terminal
        ids = cfg["joint_ids_map"]
        policy = load_policy(args.policy)
        io = DdsIO(args.net, args.domain, ids, float(cfg["step_dt"]), args.release_mode)
        ctrl = make_controller(args, io, cfg, keys, policy)
        ctrl.warmup()
        gc.collect()
        gc.disable()  # keine GC-Pausen mitten im Regeltakt (Sitzung ist kurz)
        ctrl.run()
    finally:
        gc.enable()
        if ctrl is not None:
            os.makedirs(args.log_dir, exist_ok=True)
            ctrl.save_log(os.path.join(args.log_dir, time.strftime("real_%Y%m%d_%H%M%S.npz")))
        if keys is not None:
            getattr(keys, "finish", lambda: None)()
        cleanup()


if __name__ == "__main__":
    main()
