"""Test der Kamera-Hoehenkarte in Isaac Lab: Lehrer L1 laeuft Treppen, die Karte wird gemessen.

Claas, 01.12.2026. Laeuft ueber claas/unitree_run.py (Modus "script"), siehe
submit_camera_heightmap.sh. Braucht KEINE RT-Kerne (kein --enable_cameras): die D435
ist als Strahlen eines RayCasters simuliert.

Je Kartenaktualisierung (10 Hz) wird verglichen:
  - Referenz "hm_truth": exakte Hoehe senkrecht von oben im selben Raster
  - "hm_cam_ideal": dieselben Kamerastrahlen, nur Messbereich + Eigenverdeckung
  - "hm_cam": realistisches Fehlermodell (ErrorParams-Standard)
Ausgabe in --out:
  ergebnis.json      Mittelwerte (Abdeckung, Bias, RMSE, MAE, Ausreisser > 5 cm),
                     Abdeckung und RMSE je x-Band, Anteil verdeckter/fliegender Pixel, Laufzeit
  karte_tXXs.png     Roboter 0: Referenz | ideal | realistisch | Fehler (realistisch - Referenz)
  schnappschuesse.npz  dieselben Karten fuer die ersten 4 Roboter (zum Nachrechnen)
"""

import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

import cli_args  # isort: skip  (aus Unitrees scripts/rsl_rl, Pfad setzt unitree_run.py)

parser = argparse.ArgumentParser(description="Kamera-Hoehenkarte testen")
parser.add_argument("--task", default="Unitree-G1-Claas-23-Teacher-Play-StairsMid")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--out", required=True)
parser.add_argument("--rays", default="96x54", help="Strahlen je Kamera, Breite x Hoehe")
parser.add_argument("--stills", default="2,6,10,14")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg  # noqa: E402

from claas.heightmap import camera_heightmap as chm  # noqa: E402

BANDS = [(-0.4, -0.2), (-0.2, 0.0), (0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]


def colorize(v, lo, hi):
    t = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = np.stack([t * 255, 80 + 100 * (1 - np.abs(2 * t - 1)), (1 - t) * 255], -1)
    rgb = np.nan_to_num(rgb, nan=0.0).astype(np.uint8)
    rgb[~np.isfinite(v)] = (40, 40, 40)
    return rgb


def panel(path, rows, ny, nx, title):
    """rows: [(Name, (G,) Werte, lo, hi)] -> PNG, x nach rechts = vorwaerts, links = oben."""
    from PIL import Image, ImageDraw

    s = 6
    blocks = []
    for name, v, lo, hi in rows:
        img = colorize(v.reshape(ny, nx)[::-1], lo, hi)          # y links oben
        img = np.kron(img, np.ones((s, s, 1), dtype=np.uint8))
        bar = np.full((16, img.shape[1], 3), 30, dtype=np.uint8)
        im = Image.fromarray(bar)
        ImageDraw.Draw(im).text((3, 2), f"{name}  [{lo:+.2f} .. {hi:+.2f}]", fill=(255, 255, 255))
        blocks += [np.asarray(im), img]
    top = Image.fromarray(np.full((16, blocks[0].shape[1], 3), 0, dtype=np.uint8))
    ImageDraw.Draw(top).text((3, 2), title, fill=(255, 255, 0))
    Image.fromarray(np.concatenate([np.asarray(top)] + blocks, 0)).save(path)


def main():
    out = os.path.abspath(args_cli.out)
    os.makedirs(out, exist_ok=True)
    w, h = (int(x) for x in args_cli.rays.split("x"))
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
                            use_fabric=True, entry_point_key="play_env_cfg_entry_point")
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    mount = chm.MountParams(rays_w=w, rays_h=h)
    chm.configure_camera_heightmap(env_cfg, "hm_cam", mount=mount)
    chm.configure_camera_heightmap(env_cfg, "hm_cam_ideal", mount=mount, err=chm.ErrorParams.ideal(),
                                   sensor_name="hm_cam")
    chm.configure_truth_scanner(env_cfg, "hm_truth")
    env_cfg.commands.base_velocity.debug_vis = False

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(retrieve_file_path(args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    scene = u.scene
    rob = scene["robot"]
    mp = chm.MapParams()
    period = mp.period_steps
    steps = int(args_cli.seconds / u.step_dt)
    stills = {int(float(s) / u.step_dt) for s in args_cli.stills.split(",") if s}
    print("[hm_test]", scene["hm_cam"], flush=True)

    acc = {k: [] for k in ("hm_cam", "hm_cam_ideal")}
    band_acc = {k: {b: [] for b in BANDS} for k in acc}
    frame_info = []
    cam_h = []
    t_map = []
    snaps = {}
    falls = 0
    obs = env.get_observations()
    for k in range(steps):
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        falls += int(dones.sum())
        if k % period:
            continue
        with torch.inference_mode():
            t0 = time.time()
            real_pts, real_ok = chm.read_camera_map(u, "hm_cam")
            torch.cuda.synchronize()
            t_map.append(time.time() - t0)
            ideal_pts, ideal_ok = chm.read_camera_map(u, "hm_cam_ideal")
            truth = scene["hm_truth"].data.ray_hits_w[..., 2]
            if k < 50:                        # erste Sekunde: Absetzen, Karte fuellt sich
                continue
            st = u._claas_hm["hm_cam"]
            hm = st["hm"]
            frame_info.append(hm.last_info)
            lay = chm.camera_layout(hm.m)
            # Hoehe der unteren Kamera ueber der Referenz-Bodenmitte
            lp = rob.data.body_pos_w[:, st["link_id"]]
            cam_h.append(float((lp[:, 2] + lay["unten"]["origin"][2]
                                - torch.nan_to_num(truth, nan=0.0).median(dim=1).values).mean()))
            for name, (pts, ok) in (("hm_cam", (real_pts, real_ok)), ("hm_cam_ideal", (ideal_pts, ideal_ok))):
                acc[name].append(chm.map_error_stats(pts[..., 2], ok, truth))
                cx = hm.cells[:, 0]
                for b in BANDS:
                    sel = (cx >= b[0]) & (cx < b[1])
                    band_acc[name][b].append(chm.map_error_stats(pts[:, sel, 2], ok[:, sel], truth[:, sel]))
            if any(abs(k - s) < period for s in stills) and len(snaps) < len(stills):
                tag = f"t{k * u.step_dt:04.1f}s".replace(".", "_")
                tr = truth[0].cpu().numpy()
                re = torch.where(real_ok, real_pts[..., 2], torch.nan)[0].cpu().numpy()
                idl = torch.where(ideal_ok, ideal_pts[..., 2], torch.nan)[0].cpu().numpy()
                lo, hi = float(np.nanmin(tr)), float(np.nanmax(tr)) + 1e-3
                panel(os.path.join(out, f"karte_{tag}.png"),
                      [("Referenz (von oben)", tr, lo, hi), ("Kamera ideal", idl, lo, hi),
                       ("Kamera realistisch", re, lo, hi), ("Fehler realistisch - Referenz [m]", re - tr, -0.08, 0.08)],
                      hm.ny, hm.nx, f"{args_cli.task}  Roboter 0  t={k * u.step_dt:.1f} s  "
                                    f"(x nach rechts = vorwaerts, 2 cm Raster)")
                snaps[tag] = {"truth": truth[:4].cpu().numpy(),
                              "ideal": torch.where(ideal_ok, ideal_pts[..., 2], torch.nan)[:4].cpu().numpy(),
                              "real": torch.where(real_ok, real_pts[..., 2], torch.nan)[:4].cpu().numpy(),
                              "cells_xy": hm.cells.cpu().numpy()}

    def mean_of(lst):
        keys = [k for k in lst[0] if k != "n"] if lst else []
        return {k: round(float(np.mean([d[k] for d in lst if d.get(k) is not None])), 4) for k in keys}

    res = {
        "task": args_cli.task, "checkpoint": args_cli.checkpoint, "num_envs": u.num_envs,
        "sekunden": args_cli.seconds, "resets": falls, "strahlen_je_kamera": [w, h],
        "layout": chm.camera_layout(mount), "mount": vars(mount),
        "fehlermodell": vars(chm.ErrorParams()), "raster": vars(mp),
        "kamera_unten_hoehe_ueber_boden_m": round(float(np.mean(cam_h)), 3) if cam_h else None,
        "bild": mean_of(frame_info),
        "karte": {k: mean_of(v) for k, v in acc.items()},
        "karte_je_x_band": {k: {f"{b[0]:+.1f}..{b[1]:+.1f}": mean_of(v) for b, v in bands.items()}
                            for k, bands in band_acc.items()},
        "laufzeit_karte_ms": round(1000 * float(np.median(t_map)), 2) if t_map else None,
    }
    with open(os.path.join(out, "ergebnis.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    if snaps:
        np.savez_compressed(os.path.join(out, "schnappschuesse.npz"),
                            **{f"{t}_{k}": v for t, d in snaps.items() for k, v in d.items()})
    print("[hm_test] ERGEBNIS", json.dumps({k: res[k] for k in ("karte", "bild", "resets", "laufzeit_karte_ms",
                                                                "kamera_unten_hoehe_ueber_boden_m")}), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
