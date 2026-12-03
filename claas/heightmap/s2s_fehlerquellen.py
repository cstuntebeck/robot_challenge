"""Kartenfehler je Fehlerquelle auf der MuJoCo-Treppe, Roboter kinematisch ohne Policy (Claas, 03.12.2026).

Der Roboter wird mit 0,5 m/s geradeaus die Treppe hochgeschoben (Pose fest, Bild alle 0,1 s), die
Karte wird mit derselben Rechnung wie in hm_sim2sim.py gebaut und gegen die exakte Hoehe verglichen.
Zeigt, welche Fehlerquelle wie viel kostet, ohne dass das Verhalten der Policy hineinspielt.

    python claas/heightmap/s2s_fehlerquellen.py <g1_23dof_rev_1_0.xml> <Stufenhoehe m> [Gier Grad] [kurz]
Ausgabe: RMSE / Bias / 95-%-Betrag in cm, Mittel ueber 3 Seeds.
"""
import sys, math, dataclasses, numpy as np, torch, mujoco
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))))
from claas.heightmap import camera_heightmap as chm
XML = sys.argv[1]; H = float(sys.argv[2]); YAW = math.radians(float(sys.argv[3]) if len(sys.argv) > 3 else 0)
EDS = chm.MapParams(res=1/14, size=(1.0, 10/14), center_x=0.2, period_steps=5)
MOUNT = chm.MountParams(rays_w=64, rays_h=36)
spec = mujoco.MjSpec.from_file(XML)
n_st, tread, x0, plat = 6, 0.30, 1.5, 1.5
def box(xc, top, lx):
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[lx/2, 1.5, top/2], pos=[xc, 0, top/2])
for i in range(n_st): box(x0+(i+.5)*tread, (i+1)*H, tread)
xp = x0+n_st*tread; box(xp+plat/2, n_st*H, plat)
model = spec.compile(); data = mujoco.MjData(model)
torso = model.body("torso_link").id
def ground(x):
    if x < x0: return 0.0
    if x < xp: return (int((x-x0)/tread)+1)*H
    return n_st*H
def ray(p, v, g=np.zeros(1, np.int32)):
    d = mujoco.mj_ray(model, data, p, v, None, 1, -1, g); return d, g[0]
def truth(c):
    out = np.full(len(c), np.nan); g = np.zeros(1, np.int32)
    for i,(x,y) in enumerate(c):
        z0 = 5.0
        for _ in range(4):
            d = mujoco.mj_ray(model, data, np.array([x,y,z0]), np.array([0,0,-1.]), None, 1, -1, g)
            if d < 0: break
            if model.geom_bodyid[g[0]] == 0: out[i] = z0-d; break
            z0 -= d+1e-3
    return out
def run(err, seed=0):
    hm = chm.CameraHeightMap(1, MOUNT, err, EDS, 0.02, seed=seed)
    o = hm.starts.numpy()[0].astype(float); dl = hm.dirs.numpy().astype(float)
    errs, edge = [], []
    for k in range(int(4.5/0.1)):
        x = 0.3 + 0.05*k                       # 0,5 m/s, Bild alle 0,1 s
        data.qpos[:] = 0; data.qpos[0] = x; data.qpos[2] = ground(x+0.0)+0.78
        data.qpos[3:7] = [math.cos(YAW/2), 0, 0, math.sin(YAW/2)]
        mujoco.mj_forward(model, data)
        p = data.xpos[torso].copy(); q = data.xquat[torso].copy(); R = data.xmat[torso].reshape(3,3)
        P = p + R@o; V = dl@R.T
        dist = np.full(len(V), np.inf)
        for i in range(len(V)):
            d, g = ray(P, np.ascontiguousarray(V[i]))
            if d >= 0 and model.geom_bodyid[g] == 0: dist[i] = d
        pt = torch.tensor(p, dtype=torch.float32)[None]; qt = torch.tensor(q, dtype=torch.float32)[None]
        hm.capture(pt, qt, torch.tensor(dist, dtype=torch.float32)[None], None, dt=0.1)
        pts, ok = hm.build(pt, qt); pts, ok = pts[0].numpy(), ok[0].numpy()
        if k < 8: continue
        tr = truth(pts[:, :2]); m = ok & np.isfinite(tr)
        errs.append(pts[m, 2]-tr[m])
    e = np.concatenate(errs)
    return np.sqrt((e**2).mean()), e.mean(), np.percentile(np.abs(e), 95)
R = chm.ErrorParams(); I = chm.ErrorParams.ideal()
print(f"Treppe {H*100:.0f} cm, Gier {math.degrees(YAW):.0f} Grad: RMSE / Bias / 95%-Betrag [cm]")
def show(name, e):
    r = [run(e, s) for s in range(3)]; a = np.mean(r, 0)*100
    print(f"{name:28s} {a[0]:6.1f} {a[1]:6.1f} {a[2]:6.1f}", flush=True)
show("ideal", I); show("realistisch", R)
if len(sys.argv) > 4: sys.exit()
off = {"Rauschen": dict(sigma0=0, k_range=(0,0)), "Skala": dict(scale_sigma=0), "Ausfaelle": dict(dropout_range=(0,0)),
       "fliegende Pixel": dict(flying_prob=0), "Montage": dict(mount_pos_sigma=0, mount_rot_sigma_deg=0),
       "Lage IMU": dict(attitude_sigma_deg=0), "Latenz": dict(latency_frames=0),
       "Odometrie": dict(odom_xy_rw=0, odom_yaw_rw_deg=0), "z-Versatz": dict(z_bias_sigma=0, z_bias_rw=0)}
for k, v in off.items(): show("real ohne " + k, dataclasses.replace(R, **v))
for k, v in off.items():
    only = dataclasses.replace(I, **{kk: getattr(R, kk) for kk in v})
    show("ideal + nur " + k, only)
