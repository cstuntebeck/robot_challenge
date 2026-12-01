"""Sim-to-Sim (MuJoCo) fuer Policies mit Kamera-Hoehenkarte (H2-H7), Claas 01.12.2026.

Wie claas/sim2sim/g23_sim2sim.py (gleicher Testablauf, Armature 0,01, PD-Regler und
Beobachtungen aus der deploy.yaml), zusaetzlich die Beobachtung `height_scan`:
  - D435 an torso_link, Lage und Strahlen aus camera_heightmap.MountParams (STL-Lage)
  - Strahlen werden in MuJoCo geschnitten (mj_multiRay). Treffer auf dem Roboter selbst
    zaehlen als verdeckt (echte Eigenverdeckung statt der Kapseln aus Isaac)
  - Fehlermodell und Raster: genau der Code aus der Simulation (CameraHeightMap)
  - EDS-Raster 11 x 15, 10 Hz, Luecken = Boden unter dem tieferen Fuss (wie camera_height_scan)

    bash claas/heightmap/run_hm_sim2sim.sh <policy.pt> <deploy.yaml> <tag>
    Umgebung: S2S_STAIRS=<Stufenhoehe m> (Treppe), S2S_HM_ERR=ideal|real (Standard real),
              S2S_XML=<MJCF> (sonst unitree_ros auf dem Cluster)
Ausgabe: runs/sim2sim/<tag>.json, runs/videos/sim2sim_<tag>.mp4
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from claas.heightmap import camera_heightmap as chm  # noqa: E402
from claas.sim2sim import g23_sim2sim as s2s  # noqa: E402

BASE = os.environ.get("S2S_BASE", s2s.BASE)
XML = os.environ.get("S2S_XML", s2s.XML)
# Raster wie cpr/claas_g1_23dof_eds.py (EDS_RES, EDS_SIZE, EDS_CENTER_X, HM_PERIOD) und
# claas/heightmap/hm_policy_cfg.py (EDS_MAP, MOUNT). Hier ohne Isaac-Import nachgebaut.
EDS_MAP = chm.MapParams(res=1.0 / 14.0, size=(1.0, 10.0 / 14.0), center_x=0.2, period_steps=5)
MOUNT = chm.MountParams(rays_w=64, rays_h=36)
OFFSET = 0.5


def multi_ray(model, data, pnt, vecs):
    """Alle Strahlen ab einem Punkt. Rueckgabe dist (inf = kein Treffer), geomid."""
    n = vecs.shape[0]
    geomid = np.zeros(n, dtype=np.int32)
    dist = np.zeros(n, dtype=np.float64)
    flat = np.ascontiguousarray(vecs.reshape(-1), dtype=np.float64)
    p = np.ascontiguousarray(pnt, dtype=np.float64)
    try:  # mujoco >= 3.3: mit normal
        mujoco.mj_multiRay(model, data, p, flat, None, 1, -1, geomid, dist, None, n, 10.0)
    except TypeError:
        mujoco.mj_multiRay(model, data, p, flat, None, 1, -1, geomid, dist, n, 10.0)
    dist[geomid < 0] = np.inf
    return dist, geomid


def main():
    policy_path, deploy_path = sys.argv[1], sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else "hm_test"
    err = chm.ErrorParams.ideal() if os.environ.get("S2S_HM_ERR", "real") == "ideal" else chm.ErrorParams()
    cfg = yaml.safe_load(open(deploy_path))

    ids_map = cfg["joint_ids_map"]
    names = [s2s.SDK_NAMES[i] for i in ids_map]
    n = len(names)
    kp = np.array([cfg["stiffness"][i] for i in ids_map])
    kd = np.array([cfg["damping"][i] for i in ids_map])
    q0 = np.array(cfg["default_joint_pos"])
    act_cfg = cfg["actions"]["JointPositionAction"]
    a_scale = np.array(act_cfg["scale"])
    a_offset = np.array(act_cfg["offset"])
    tau_max = np.array([s2s.effort_limit(nm) for nm in names])
    step_dt = cfg["step_dt"]
    obs_cfg = cfg["observations"]
    order = list(obs_cfg.keys())
    hist = {k: obs_cfg[k].get("history_length", 1) or 1 for k in order}
    scale = {k: np.array(obs_cfg[k]["scale"]) for k in order}
    if "height_scan" not in order:
        raise SystemExit("deploy.yaml hat keine height_scan-Beobachtung (falsche Policy?)")

    stairs_h = s2s.STAIRS_H
    scenario = s2s.SCENARIO
    if stairs_h > 0:
        spec = mujoco.MjSpec.from_file(XML)
        n_st, tread, x0, plat = 6, 0.30, 1.5, 1.5

        def box(xc, top, lx):
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[lx / 2, 1.5, top / 2],
                                    pos=[xc, 0.0, top / 2], rgba=[0.55, 0.6, 0.68, 1.0])

        for i in range(n_st):
            box(x0 + (i + 0.5) * tread, (i + 1) * stairs_h, tread)
        top = n_st * stairs_h
        xp = x0 + n_st * tread
        box(xp + plat / 2, top, plat)
        xd = xp + plat
        for i in range(n_st - 1):
            box(xd + (i + 0.5) * tread, top - (i + 1) * stairs_h, tread)
        model = spec.compile()
        print(f"Treppe: {n_st} Stufen je {stairs_h * 100:.0f} cm, Auftritt {tread} m, Podest {plat} m")
    else:
        model = mujoco.MjModel.from_xml_path(XML)
    model.opt.timestep = 0.002
    decim = int(round(step_dt / model.opt.timestep))
    data = mujoco.MjData(model)

    qadr = np.array([model.jnt_qposadr[model.joint(nm).id] for nm in names])
    vadr = np.array([model.jnt_dofadr[model.joint(nm).id] for nm in names])
    act_id = np.array([model.actuator(nm).id for nm in names])
    model.dof_armature[vadr] = float(os.environ.get("S2S_ARMATURE", "0.01"))  # wie Isaac (siehe g23_sim2sim)

    torso = model.body(MOUNT.link).id
    feet = [model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]

    # Kamera-Karte: derselbe Rechenteil wie in Isaac, 1 Roboter auf der CPU
    hm = chm.CameraHeightMap(1, MOUNT, err, EDS_MAP, step_dt, seed=int(os.environ.get("S2S_SEED", "0")))
    starts_l = hm.starts.numpy().astype(np.float64)
    dirs_l = hm.dirs.numpy().astype(np.float64)
    origin_l = starts_l[0]                       # eine Kamera -> alle Strahlen ab einem Punkt
    assert np.allclose(starts_l, origin_l), "hm_sim2sim erwartet genau eine Kamera"
    print(f"Kamera: {hm.num_rays} Strahlen, Ursprung im torso_link {np.round(origin_l, 4).tolist()},"
          f" Fehlermodell {'ideal' if err.flying_prob == 0 else 'realistisch'}")

    data.qpos[2] = 0.80
    data.qpos[qadr] = q0
    mujoco.mj_forward(model, data)

    policy = torch.jit.load(policy_path, map_location="cpu")
    policy.eval()

    buffers = {k: None for k in order}
    last_action = np.zeros(n)
    hm_state = {"pts": None, "valid": None, "k": -1, "info": []}

    def torso_pose():
        return data.xpos[torso].copy(), data.xquat[torso].copy()   # xquat: wxyz wie Isaac

    def update_map(k):
        p, q = torso_pose()
        R = data.xmat[torso].reshape(3, 3)
        dist, gid = multi_ray(model, data, p + R @ origin_l, dirs_l @ R.T)
        on_robot = np.isfinite(dist) & (model.geom_bodyid[np.maximum(gid, 0)] != 0)
        dist[on_robot] = np.inf                  # Eigenverdeckung: kein Bodenpunkt
        pt, qt = torch.tensor(p, dtype=torch.float32)[None], torch.tensor(q, dtype=torch.float32)[None]
        info = hm.capture(pt, qt, torch.tensor(dist, dtype=torch.float32)[None], None,
                          dt=EDS_MAP.period_steps * step_dt)
        info["verdeckt_roboter"] = float(on_robot.mean())
        hm_state["info"].append(info)
        pts, valid = hm.build(pt, qt)
        hm_state["pts"], hm_state["valid"] = pts[0].numpy(), valid[0].numpy()

    def height_scan():
        z = data.xpos[torso][2]
        h = z - hm_state["pts"][:, 2] - OFFSET
        ground = min(data.xpos[f][2] for f in feet) - chm.FOOT_SOLE
        ok = hm_state["valid"] & np.isfinite(h)
        return np.clip(np.where(ok, h, z - ground - OFFSET), -1.0, 1.0)

    def term(k, cmd):
        quat = data.qpos[3:7]
        if k == "base_ang_vel":
            return data.qvel[3:6].copy()
        if k == "projected_gravity":
            return s2s.quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
        if k == "velocity_commands":
            return np.array(cmd)
        if k == "joint_pos_rel":
            return data.qpos[qadr] - q0
        if k == "joint_vel_rel":
            return data.qvel[vadr].copy()
        if k == "last_action":
            return last_action.copy()
        if k == "height_scan":
            return height_scan()
        raise KeyError(f"Beobachtung {k} nicht implementiert")

    def build_obs(cmd):
        parts = []
        for k in order:
            v = term(k, cmd) * scale[k]
            if buffers[k] is None:
                buffers[k] = [v] * hist[k]
            else:
                buffers[k] = buffers[k][1:] + [v]
            parts.append(np.concatenate(buffers[k]))
        return np.concatenate(parts).astype(np.float32)

    renderer, frames = None, []
    try:
        W, H = (1280, 720) if stairs_h > 0 else (640, 480)
        model.vis.global_.offwidth, model.vis.global_.offheight = max(W, 640), max(H, 480)
        renderer = mujoco.Renderer(model, H, W)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = model.body("pelvis").id
        cam.distance, cam.elevation, cam.azimuth = (3.2, -12.0, 90.0) if stairs_h > 0 else (3.0, -15.0, 135.0)
    except Exception as e:  # noqa: BLE001
        print("Rendern nicht moeglich:", repr(e))
        renderer = None

    targets = [q0.copy()] * 4
    results, scan_log = [], []
    t, k_step, fell_at = 0.0, 0, None
    pushes = [] if stairs_h > 0 else list(s2s.PUSH_TIMES)
    t_start = time.time()
    for dur, vx, vy, wz, label in scenario:
        cmd = (vx, vy, wz)
        v_meas, wz_meas, heights = [], [], []
        for _ in range(int(round(dur / step_dt))):
            if k_step % EDS_MAP.period_steps == 0:
                update_map(k_step)
            obs = build_obs(cmd)
            if k_step == 0:
                print(f"Beobachtung {obs.shape[0]} Werte")
            with torch.no_grad():
                a = policy(torch.from_numpy(obs)[None])[0].numpy()
            last_action = a.copy()
            targets = targets[1:] + [a_offset + a_scale * a]
            for _sub in range(decim):
                tau = kp * (targets[-1] - data.qpos[qadr]) - kd * data.qvel[vadr]
                data.ctrl[act_id] = np.clip(tau, -tau_max, tau_max)
                mujoco.mj_step(model, data)
            t += step_dt
            k_step += 1
            if pushes and t >= pushes[0]:
                pushes.pop(0)
                quat = data.qpos[3:7]
                yaw = math.atan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
                data.qvel[0] += -math.sin(yaw) * s2s.PUSH_VEL
                data.qvel[1] += math.cos(yaw) * s2s.PUSH_VEL
            lin_b = s2s.quat_rotate_inverse(data.qpos[3:7], data.qvel[0:3])
            v_meas.append(lin_b[:2].copy())
            wz_meas.append(data.qvel[5])
            heights.append(data.qpos[2])
            grav_z = s2s.quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))[2]
            if fell_at is None and (data.qpos[2] - _ground_under(data, stairs_h) < 0.45 or grav_z > -0.6):
                fell_at = round(t, 2)
            if k_step % 25 == 0:
                scan_log.append({"t": round(t, 2), "abdeckung": round(float(hm_state["valid"].mean()), 3)})
            if renderer is not None and len(frames) < 60 * 30 and k_step % 2 == 0:
                renderer.update_scene(data, camera=cam)
                frames.append(renderer.render())
        vm = np.array(v_meas)
        half = len(vm) // 2
        results.append({"abschnitt": label, "befehl": [vx, vy, wz],
                        "gemessen_vx": round(float(vm[half:, 0].mean()), 3),
                        "gemessen_vy": round(float(vm[half:, 1].mean()), 3),
                        "gemessen_wz": round(float(np.mean(wz_meas[half:])), 3),
                        "hoehe_min": round(float(np.min(heights)), 3)})
        print(results[-1], flush=True)

    infos = hm_state["info"]
    bild = {key: round(float(np.mean([i[key] for i in infos if key in i])), 4)
            for key in infos[-1] if key != "rays"} if infos else {}
    out = {"tag": tag, "policy": policy_path, "deploy": deploy_path, "mujoco": mujoco.__version__,
           "kamera_fehler": "ideal" if err.flying_prob == 0 else "realistisch",
           "kamera_ursprung_torso_m": np.round(origin_l, 4).tolist(),
           "gestuerzt_bei_s": fell_at, "dauer_s": round(t, 2), "abschnitte": results,
           "treppe_m": stairs_h, "x_ende_m": round(float(data.qpos[0]), 2),
           "bild_mittel": bild,
           "karte_abdeckung_mittel": round(float(np.mean([s["abdeckung"] for s in scan_log])), 3) if scan_log else None,
           "rechenzeit_s": round(time.time() - t_start, 1)}
    os.makedirs(f"{BASE}/runs/sim2sim", exist_ok=True)
    json.dump(out, open(f"{BASE}/runs/sim2sim/{tag}.json", "w"), indent=2, ensure_ascii=False)
    print("ERGEBNIS", json.dumps({k: out[k] for k in ("gestuerzt_bei_s", "dauer_s", "x_ende_m",
                                                     "karte_abdeckung_mittel", "bild_mittel")}), flush=True)
    if frames:
        try:
            import imageio.v2 as imageio

            path = f"{BASE}/runs/videos/sim2sim_{tag}.mp4"
            os.makedirs(os.path.dirname(path), exist_ok=True)
            imageio.mimsave(path, frames, fps=25)
            print("VIDEO_OK", path)
        except Exception as e:  # noqa: BLE001
            print("Video konnte nicht geschrieben werden:", repr(e))


def _ground_under(data, stairs_h):
    """Bodenhoehe unter dem Becken (Treppe), damit "gestuerzt" auch oben auf dem Podest stimmt."""
    if stairs_h <= 0:
        return 0.0
    x = data.qpos[0]
    n_st, tread, x0, plat = 6, 0.30, 1.5, 1.5
    if x < x0:
        return 0.0
    if x < x0 + n_st * tread:
        return (int((x - x0) / tread) + 1) * stairs_h
    xd = x0 + n_st * tread + plat
    if x < xd:
        return n_st * stairs_h
    i = int((x - xd) / tread) + 1
    return max(0.0, (n_st - i) * stairs_h) if i < n_st else 0.0


if __name__ == "__main__":
    main()
