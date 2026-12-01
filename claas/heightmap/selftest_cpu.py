"""Selbsttest des Rechenteils von camera_heightmap.py, ohne Isaac Lab (CPU, ein paar Sekunden).

    python3 claas/heightmap/selftest_cpu.py [--out ordner]

Ein gedachter Roboter geht mit 0,6 m/s auf eine Treppe zu (Stufen 15 cm hoch, 30 cm tief).
Die Strahlen der beiden D435 werden analytisch gegen dieses Gelaende geschnitten (statt
Isaac Labs RayCaster), danach laeuft genau der Code, der auch in der Simulation laeuft:
Fehlermodell -> Punkte -> Raster. Verglichen wird mit der exakten Hoehe je Zelle.

Prueft: Geometrie (welche Zellen die Kameras ueberhaupt sehen), Rastereinteilung, dass die
ideale Kamera die Hoehe exakt trifft, und Groessenordnung der Fehler der realistischen Kamera.
Keine Eigenverdeckung (keine Beine in diesem Test).
"""

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_heightmap as chm  # noqa: E402

STEP_H, STEP_D, STAIR_X0 = 0.15, 0.30, 0.9     # erste Kante 0,9 m vor dem Start
TORSO_Z = 0.76                                 # torso_link ueber Grund -> untere Kamera ~0,92 m


def terrain(x, y):
    k = torch.floor((x - STAIR_X0) / STEP_D) + 1
    return STEP_H * k.clamp(0, 6)


def cast(starts_w, dirs_w, dmax=6.0, step=0.005):
    """Erster Schnitt Strahl/Gelaende durch Abtasten + Halbierung. inf = kein Treffer."""
    n, r, _ = starts_w.shape
    t = torch.arange(0.0, dmax, step)
    hit = torch.full((n, r), float("inf"))
    chunk = 200
    for i in range(0, len(t), chunk):
        tt = t[i:i + chunk]
        p = starts_w.unsqueeze(2) + dirs_w.unsqueeze(2) * tt.view(1, 1, -1, 1)
        below = p[..., 2] <= terrain(p[..., 0], p[..., 1])
        any_b = below.any(-1)
        first = torch.argmax(below.int(), dim=-1)
        cand = tt[first]
        new = any_b & ~torch.isfinite(hit)
        hit = torch.where(new, cand, hit)
        if torch.isfinite(hit).all():
            break
    # verfeinern (Halbierung im letzten Intervall)
    lo = (hit - step).clamp_min(0)
    hi = hit.clone()
    fin = torch.isfinite(hit)
    lo, hi = torch.where(fin, lo, torch.zeros_like(lo)), torch.where(fin, hi, torch.zeros_like(hi))
    for _ in range(12):
        mid = (lo + hi) / 2
        p = starts_w + dirs_w * mid.unsqueeze(-1)
        b = p[..., 2] <= terrain(p[..., 0], p[..., 1])
        hi = torch.where(b, mid, hi)
        lo = torch.where(b, lo, mid)
    return torch.where(fin, hi, hit)


def run(err, n=4, steps=40, seed=0, speed=0.6, pitch_amp_deg=2.0):
    m, mp = chm.MountParams(), chm.MapParams()
    hm = chm.CameraHeightMap(n, m, err, mp, step_dt=0.02, seed=seed)
    dt = mp.period_steps * 0.02
    stats = []
    for k in range(steps):
        x = speed * dt * k
        # leichtes Nicken/Schwanken wie beim Gehen
        pitch = math.radians(pitch_amp_deg) * math.sin(2 * math.pi * 1.8 * dt * k)
        q = torch.tensor([math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]).repeat(n, 1)
        ground = terrain(torch.tensor(x + 0.0), torch.tensor(0.0))
        pos = torch.tensor([x, 0.0, TORSO_Z + float(ground)]).repeat(n, 1)
        sw = pos.unsqueeze(1) + chm._quat_apply(q.unsqueeze(1), hm.starts.unsqueeze(0))
        dw = chm._quat_apply(q.unsqueeze(1), hm.dirs.unsqueeze(0))
        dist = cast(sw, dw)
        info = hm.capture(pos, q, dist, None, dt=dt)
        pts, valid = hm.build(pos, q)
        truth = terrain(pts[..., 0], pts[..., 1])
        s = chm.map_error_stats(pts[..., 2], valid, truth)
        s.update({"t": round(dt * k, 2), **{f"bild_{a}": round(b, 4) for a, b in info.items() if a != "rays"}})
        stats.append(s)
    return hm, stats, pts, valid, truth


def save_png(path, pts, valid, truth, nx, ny):
    try:
        from PIL import Image
    except ImportError:
        return
    import numpy as np

    def col(v, lo, hi, nan_rgb=(40, 40, 40)):
        v = v.numpy()
        t = np.clip((v - lo) / (hi - lo), 0, 1)
        rgb = np.stack([t * 255, 80 + 100 * (1 - abs(2 * t - 1)), (1 - t) * 255], -1).astype(np.uint8)
        rgb[~np.isfinite(v)] = nan_rgb
        return rgb

    z = torch.where(valid, pts[..., 2], torch.full_like(pts[..., 2], float("nan")))[0].view(ny, nx)
    tr = truth[0].view(ny, nx)
    e = (z - tr)
    lo, hi = float(tr.min()), float(tr.max()) + 1e-3
    rows = [col(tr, lo, hi), col(z, lo, hi), col(e, -0.05, 0.05)]
    img = np.concatenate([np.pad(r, ((0, 2), (0, 0), (0, 0))) for r in rows], 0)
    # x nach rechts = vorwaerts; Raster ist (y, x): y nach unten -> umdrehen, damit links oben liegt
    img = img[:, :, :]
    Image.fromarray(img).resize((img.shape[1] * 8, img.shape[0] * 8), Image.NEAREST).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    m = chm.MountParams()
    lay = chm.camera_layout(m)
    print("Kameralage im torso_link-Rahmen:")
    for c in m.cameras:
        print(f"  {c}: Neigung {lay[c]['pitch_deg']:.2f} Grad, Front {tuple(round(v, 4) for v in lay[c]['front'])},"
              f" Tiefen-Ursprung {tuple(round(v, 4) for v in lay[c]['origin'])}")
    print(f"  Abstand optische Zentren {lay['abstand_optische_zentren_mm']} mm,"
          f" Front vor Koerper {lay['abstand_front_zu_koerper_mm']} mm")

    res = {"layout": lay}
    ok = True
    for label, err in (("ideal", chm.ErrorParams.ideal()), ("realistisch", chm.ErrorParams())):
        hm, stats, pts, valid, truth = run(err)
        last = stats[-1]
        mean = {k: sum(s[k] for s in stats[10:] if s.get(k) is not None) / max(1, len(stats[10:]))
                for k in ("abdeckung", "bias_m", "rmse_m", "mae_m", "ausreisser_5cm") if k in last}
        print(f"\n[{label}] Mittel ab t=1 s: " + ", ".join(f"{k} {v:.4f}" for k, v in mean.items()))
        print(f"[{label}] letztes Bild: {json.dumps(last)}")
        # Abdeckung je x-Band (vor/unter dem Roboter)
        cx = hm.cells[:, 0]
        bands = {}
        for x0 in torch.arange(-0.4, 1.0, 0.2):
            sel = (cx >= x0) & (cx < x0 + 0.2)
            bands[f"{float(x0):+.1f}..{float(x0) + 0.2:+.1f}"] = round(float(valid[:, sel].float().mean()), 3)
        print(f"[{label}] Abdeckung je x-Band (m vor torso_link): {bands}")
        res[label] = {"mittel": mean, "letztes": last, "abdeckung_x": bands}
        if label == "ideal":
            ok &= mean["rmse_m"] < 0.02 and abs(mean["bias_m"]) < 0.005
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            save_png(os.path.join(a.out, f"selftest_{label}.png"), pts, valid, truth, hm.nx, hm.ny)
    if a.out:
        with open(os.path.join(a.out, "selftest.json"), "w") as fh:
            json.dump(res, fh, indent=1)
    print("\nSELFTEST", "OK" if ok else "FEHLER")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
