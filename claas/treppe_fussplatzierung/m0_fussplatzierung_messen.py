"""M0 Fussplatzierung: messen, wo eine fertige Policy auf Treppen die Fuesse hinsetzt (Claas, 01.12.2026).

Kein Training, keine Policy-Updates. Die Policy laeuft im Messgelaende (m0_messgelaende.py) und
dieses Skript zaehlt je Spalte (Richtung x Stufenhoehe x Stufentiefe):

  sturzrate_pct          Anteil beendeter Episoden mit Sturz (nicht time_out)
  treppenerfolg_pct      Anteil Episoden, die >= 6 Stufen ohne Sturz geschafft haben
  randueberstand_pct     Anteil der 9 Sohlenpunkte ohne Stuetze (Boden > 1,5 cm unter dem Punkt),
                         0,1 s nach dem Aufsetzen; Mittel und 95-Perzentil
  mittenabweichung_cm    |Sohlenmitte - Trittmitte| beim Aufsetzen (Trittmitte aus den beiden naechsten Kanten)
  anstoesse_pro_m        Ereignisse mit waagerechter Fusskraft > 2 x senkrechter (und > 20 N), je Meter
  fussneigung_grad       Winkel der Sohlennormale zur Senkrechten, 0,1 s nach dem Aufsetzen
  aufsetzkraft_xG        hoechste senkrechte Fusskraft in den ersten 0,1 s / Gewichtskraft
  randueberstand_schuh_pct  wie randueberstand, aber fuer den Umriss eines Schuhs (--schuh_*), gleiche Sohlenhoehe
  schuh_anstoesse_pro_m  Schwungphase: Schuhspitze laege im Gelaende (Boden > Spitze + 5 mm), je Meter.
                         Rein geometrisch; die Sim simuliert keinen Schuh.

Sohlenpunkte wie Katyas K1 (Notion): x = -0,060 / 0,0375 / 0,135 m, y = -0,03 / 0 / 0,03 m,
z = -0,035 m relativ zu ankle_roll_link. Bodenhoehen per Raycast auf das Gelaende-Mesh (wie k7_stair_rewards).

Aufruf (im Container, ueber claas/unitree_run.py):
  claas/unitree_run.py script claas/treppe_fussplatzierung/m0_fussplatzierung_messen.py \
      --policy L3 --checkpoint <model.pt> --out <ordner> [--num_envs 96] [--seconds 120]
"""

import argparse
import json
import math
import os

from isaaclab.app import AppLauncher

import cli_args  # isort: skip  (aus Unitrees scripts/rsl_rl, Pfad setzt unitree_run.py)

parser = argparse.ArgumentParser(description="M0: Fussplatzierung auf Treppen messen")
parser.add_argument("--policy", choices=("L3", "L1"), required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--num_envs", type=int, default=96)
parser.add_argument("--seconds", type=float, default=120.0, help="simulierte Zeit")
# Echter G1 traegt Kinder-Turnschuhe Gr. 35 (Claas, 01.12.). Die Sim kennt keinen Schuh; hier wird nur
# geometrisch geprueft, was der Schuh bedeutet. Masse aus dem Umriss auf A4 (01.12.): Laenge ~23,9 cm,
# Ballen ~9,8 cm, Mittelfuss ~7,9 cm, Ferse ~7,3 cm breit (Bleistiftlinie ~0,5 cm abgezogen).
# Sitz im Schuh aus Foto am Roboter (01.12.): Unterschenkelachse ~9,7 cm vor der Schuhferse (+-1,5 cm).
parser.add_argument("--schuh_vorne", type=float, default=0.142, help="m vor ankle_roll_link bis Schuhspitze")
parser.add_argument("--schuh_hinten", type=float, default=0.097, help="m hinter ankle_roll_link bis Ferse")
parser.add_argument("--schuh_halbbreite_vorne", type=float, default=0.049, help="m, Ballen")
parser.add_argument("--schuh_halbbreite_mitte", type=float, default=0.040, help="m, Mittelfuss")
parser.add_argument("--schuh_halbbreite_hinten", type=float, default=0.036, help="m, Ferse")
# Seitenfotos (01.12.): Sohle Ferse ~2,1 cm, Ballen ~1,6 cm, Spitze ~1 cm aufgebogen (auch angezogen am Roboter).
# Die Schuhunterseite bewegt sich am echten Roboter wie die Sim-Sohle (alles ~2 cm hoeher), daher bleibt
# z = Sim-Sohle; nur die Spitze liegt um die Aufbiegung hoeher.
parser.add_argument("--schuh_masse", type=float, default=0.22,
                    help="kg je Schuh, ANNAHME (nicht gewogen); M0 misst geometrisch, Wert wird nur ins JSON geschrieben")
parser.add_argument("--schuh_spitze_hoch", type=float, default=0.010, help="m Aufbiegung der Spitze, angezogen")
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
from isaaclab.utils.math import quat_apply  # noqa: E402
from isaaclab.utils.warp import raycast_mesh  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg  # noqa: E402

from claas.treppe_fussplatzierung import m0_messgelaende as mg  # noqa: E402

AGENT = "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg"
TASKS = {
    "L3": "Unitree-G1-Claas-23-M0-Fussplatzierung-L3",
    "L1": "Unitree-G1-Claas-23-M0-Fussplatzierung-L1",
}
CFGS = {"L3": "claas.treppe_fussplatzierung.m0_messgelaende:M0MessungL3Cfg",
        "L1": "claas.treppe_fussplatzierung.m0_messgelaende:M0MessungL1Cfg"}
for key, task in TASKS.items():
    if task not in gym.registry:
        gym.register(id=task, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": CFGS[key], "play_env_cfg_entry_point": CFGS[key],
                             "rsl_rl_cfg_entry_point": AGENT})

FUESSE = ["left_ankle_roll_link", "right_ankle_roll_link"]
SOHLE = [(x, y, -0.035) for x in (-0.060, 0.0375, 0.135) for y in (-0.030, 0.0, 0.030)]
SOHLENMITTE = (0.0375, 0.0, -0.035)
# Umriss: hinten (Ferse), Mitte, Ballen (2 cm hinter der Spitze), Spitze (abgerundet: halbe Ballenbreite)
_SV, _SH = args_cli.schuh_vorne, args_cli.schuh_hinten
_HB = {"hinten": args_cli.schuh_halbbreite_hinten, "mitte": args_cli.schuh_halbbreite_mitte,
       "vorne": args_cli.schuh_halbbreite_vorne}
SCHUH = ([(-_SH, y, -0.035) for y in (-_HB["hinten"], 0.0, _HB["hinten"])]
         + [((_SV - _SH) / 2, y, -0.035) for y in (-_HB["mitte"], 0.0, _HB["mitte"])]
         + [(_SV - 0.02, y, -0.035) for y in (-_HB["vorne"], 0.0, _HB["vorne"])]
         + [(_SV, y, -0.035 + args_cli.schuh_spitze_hoch) for y in (-_HB["vorne"] / 2, 0.0, _HB["vorne"] / 2)])
SCHUHSPITZE = [(_SV, y, -0.035 + args_cli.schuh_spitze_hoch) for y in (-_HB["vorne"] / 2, 0.0, _HB["vorne"] / 2)]
OHNE_STUETZE = 0.015  # m: Boden so weit unter dem Sohlenpunkt = keine Stuetze
KONTAKT_N = 10.0
NACH_AUFSETZEN = 5  # Policy-Schritte = 0,1 s
PROFIL = torch.linspace(-0.30, 0.30, 61)  # m, Abtastung entlang der Laufachse um die Sohlenmitte
KANTE = 0.02  # m Hoehensprung = Kante
STUFEN_FUER_ERFOLG = 6
EINLAUF = 25  # Policy-Schritte nach dem Reset, in denen kein Aufsetzen gezaehlt wird (0,5 s)


def main():
    out = os.path.abspath(args_cli.out)
    os.makedirs(out, exist_ok=True)
    task = TASKS[args_cli.policy]
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=True,
                            entry_point_key="play_env_cfg_entry_point")
    agent_cfg = cli_args.parse_rsl_rl_cfg(task, args_cli)
    env = gym.make(task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(retrieve_file_path(args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    dev, n, dt = u.device, u.num_envs, u.step_dt
    rob = u.scene["robot"]
    kontakt = u.scene.sensors["contact_forces"]
    scanner = u.scene["height_scanner"]
    mesh = scanner.meshes[scanner.cfg.mesh_prim_paths[0]]
    bids = rob.find_bodies(FUESSE, preserve_order=True)[0]
    cids = kontakt.find_bodies(FUESSE, preserve_order=True)[0]
    sohle = torch.tensor(SOHLE, device=dev)
    schuh = torch.tensor(SCHUH, device=dev)
    spitze_pts = torch.tensor(SCHUHSPITZE, device=dev)
    mitte = torch.tensor(SOHLENMITTE, device=dev)
    profil = PROFIL.to(dev)
    gewicht = float(rob.data.default_mass[0].sum()) * 9.81

    sp = mg.spalten()
    n_sp = len(sp)
    spalte = u.scene.terrain.terrain_types.long().clone()  # (n,)
    hoehe = torch.tensor([s[2] for s in sp], device=dev)[spalte]
    origin = u.scene.terrain.env_origins[:, :2].clone()

    def boden(xy):
        """Bodenhoehe unter Punkten xy (..., 2) per Raycast von oben."""
        shp = xy.shape[:-1]
        flat = xy.reshape(-1, 2)
        start = torch.cat([flat, torch.full_like(flat[:, :1], 50.0)], dim=-1)
        rich = torch.zeros_like(start)
        rich[:, 2] = -1.0
        hits = raycast_mesh(start[None].contiguous(), rich[None].contiguous(), mesh=mesh)[0][0]
        z = torch.nan_to_num(hits[:, 2], nan=-1e3, posinf=-1e3, neginf=-1e3)
        return z.reshape(shp)

    def punkte(off):
        pos = rob.data.body_link_pos_w[:, bids]  # (n,2,3)
        q = rob.data.body_link_quat_w[:, bids]  # (n,2,4)
        k = off.shape[0]
        return pos[:, :, None] + quat_apply(q[:, :, None].expand(-1, -1, k, -1).reshape(-1, 4),
                                            off.expand(n, 2, k, 3).reshape(-1, 3)).reshape(n, 2, k, 3)

    def sohlenpunkte():
        q = rob.data.body_link_quat_w[:, bids]
        return punkte(sohle), punkte(mitte[None])[:, :, 0], q

    # Zustand
    vorher_kontakt = torch.ones(n, 2, dtype=torch.bool, device=dev)
    vorher_stoss = torch.zeros(n, 2, dtype=torch.bool, device=dev)
    vorher_schuhstoss = torch.zeros(n, 2, dtype=torch.bool, device=dev)
    seit_aufsetzen = torch.full((n, 2), -1, dtype=torch.long, device=dev)
    spitze = torch.zeros(n, 2, device=dev)
    z0 = torch.zeros(n, device=dev)
    z0_fehlt = torch.ones(n, dtype=torch.bool, device=dev)
    erfolg_ep = torch.zeros(n, dtype=torch.bool, device=dev)

    zaehler = {k: torch.zeros(n_sp, device=dev) for k in
               ("episoden", "stuerze", "erfolge", "strecke_m", "anstoesse", "schuh_anstoesse")}
    proben = {k: [] for k in ("randueberstand", "randueberstand_schuh", "mittenabweichung", "mitte_signiert", "neigung",
                                "aufsetzkraft")}

    def probe(name, idx, werte):
        proben[name].append(torch.stack([spalte[idx].float(), werte.float()], dim=-1).cpu())

    obs = env.get_observations()
    schritte = int(args_cli.seconds / dt)
    for k in range(schritte):
        with torch.inference_mode():
            obs, _, dones, extras = env.step(policy(obs))
            dones = dones.bool()
            timeout = extras.get("time_outs", torch.zeros_like(dones)).bool()
            ep_len = u.episode_length_buf

            # --- Episoden, Stuerze, Treppenerfolg ---
            root = rob.data.root_pos_w
            g_root = boden(root[:, :2])
            setz = z0_fehlt & ~dones
            z0[setz] = g_root[setz]
            z0_fehlt[setz] = False
            stufen = (g_root - z0).abs() / hoehe
            neu = (~erfolg_ep) & (~z0_fehlt) & (stufen >= STUFEN_FUER_ERFOLG - 0.3) & ~dones
            erfolg_ep |= neu
            sturz = dones & ~timeout
            zaehler["episoden"].index_add_(0, spalte, dones.float())
            zaehler["stuerze"].index_add_(0, spalte, (sturz & ~erfolg_ep).float())
            zaehler["erfolge"].index_add_(0, spalte, (dones & erfolg_ep).float())
            lauf = ~dones & (ep_len > 1)
            zaehler["strecke_m"].index_add_(0, spalte, rob.data.root_lin_vel_w[:, :2].norm(dim=-1) * dt * lauf)

            # --- Fusskraefte ---
            f = kontakt.data.net_forces_w[:, cids]  # (n,2,3)
            fz = f[..., 2]
            fxy = f[..., :2].norm(dim=-1)
            im_kontakt = fz > KONTAKT_N
            stoss = (fxy > 2.0 * fz.abs()) & (fxy > 20.0)
            zaehler["anstoesse"].index_add_(0, spalte, ((stoss & ~vorher_stoss).sum(1) * lauf).float())

            # Schuhspitze (geometrisch) in der Schwungphase im Gelaende?
            sp_pts = punkte(spitze_pts)  # (n,2,3,3)
            sp_g = boden(sp_pts[..., :2])
            schuhstoss = ((sp_g > sp_pts[..., 2] + 0.005).any(-1)) & ~im_kontakt
            zaehler["schuh_anstoesse"].index_add_(0, spalte, ((schuhstoss & ~vorher_schuhstoss).sum(1) * lauf).float())
            vorher_schuhstoss = schuhstoss.clone()

            aufsetzen = im_kontakt & ~vorher_kontakt & (ep_len > EINLAUF)[:, None] & lauf[:, None]
            pts, sm, q = sohlenpunkte()

            # Mittenabweichung beim Aufsetzen
            idx = aufsetzen.nonzero(as_tuple=False)
            if len(idx):
                e, fu = idx[:, 0], idx[:, 1]
                c = sm[e, fu, :2]
                d = c - origin[e]
                xachse = d[:, 0].abs() >= d[:, 1].abs()
                vz = torch.where(xachse, d[:, 0].sign(), d[:, 1].sign())
                richt = torch.stack([torch.where(xachse, vz, torch.zeros_like(vz)),
                                     torch.where(xachse, torch.zeros_like(vz), vz)], dim=-1)
                xy = c[:, None] + profil[None, :, None] * richt[:, None]
                g = boden(xy)
                sprung = (g[:, 1:] - g[:, :-1]).abs() > KANTE
                smid = (profil[1:] + profil[:-1]) / 2
                hinten = torch.where(sprung & (smid < 0), smid, torch.full_like(g[:, 1:], -math.inf)).amax(-1)
                vorne = torch.where(sprung & (smid > 0), smid, torch.full_like(g[:, 1:], math.inf)).amin(-1)
                tritt = vorne - hinten
                ok = torch.isfinite(tritt) & (tritt > 0.15) & (tritt < 0.6)
                zentrum = (vorne + hinten) / 2
                if ok.any():
                    probe("mittenabweichung", e[ok], zentrum[ok].abs() * 100)
                    probe("mitte_signiert", e[ok], -zentrum[ok] * 100)  # + = Sohle weiter Richtung naechster Stufe

            seit_aufsetzen[aufsetzen] = 0
            spitze[aufsetzen] = 0.0
            aktiv = seit_aufsetzen >= 0
            spitze = torch.where(aktiv, torch.maximum(spitze, fz), spitze)

            # 0,1 s nach dem Aufsetzen: Randueberstand, Neigung, Kraftspitze
            fertig = (seit_aufsetzen == NACH_AUFSETZEN) & im_kontakt
            idx = fertig.nonzero(as_tuple=False)
            if len(idx):
                e, fu = idx[:, 0], idx[:, 1]
                p = pts[e, fu]  # (m,9,3)
                g = boden(p[..., :2])
                ohne = (g < p[..., 2] - OHNE_STUETZE).float().mean(-1)
                probe("randueberstand", e, ohne * 100)
                ps = punkte(schuh)[e, fu]
                gs = boden(ps[..., :2])
                probe("randueberstand_schuh", e, (gs < ps[..., 2] - OHNE_STUETZE).float().mean(-1) * 100)
                nz = quat_apply(q[e, fu], torch.tensor([0.0, 0.0, 1.0], device=dev).expand(len(e), 3))[:, 2]
                probe("neigung", e, torch.rad2deg(torch.acos(nz.clamp(-1, 1))))
                probe("aufsetzkraft", e, spitze[e, fu] / gewicht)
            seit_aufsetzen = torch.where(aktiv & im_kontakt & (seit_aufsetzen < NACH_AUFSETZEN + 1),
                                         seit_aufsetzen + 1, torch.full_like(seit_aufsetzen, -1))

            # Reset-Behandlung
            vorher_kontakt = im_kontakt.clone()
            vorher_stoss = stoss.clone()
            vorher_kontakt[dones] = True
            seit_aufsetzen[dones] = -1
            z0_fehlt |= dones
            erfolg_ep &= ~dones
        if k % 500 == 0:
            print(f"[M0] Schritt {k}/{schritte}, Episoden bisher {int(zaehler['episoden'].sum())}", flush=True)

    # --- Auswertung ---
    pr = {name: (torch.cat(v) if v else torch.zeros(0, 2)).numpy() for name, v in proben.items()}
    z = {k: v.cpu().numpy() for k, v in zaehler.items()}

    def kennzahlen(maske_spalten):
        sel = np.array(maske_spalten, dtype=bool)
        ep = z["episoden"][sel].sum()
        strecke = z["strecke_m"][sel].sum()
        res = {"episoden": int(ep), "strecke_m": round(float(strecke), 1),
               "sturzrate_pct": round(100 * z["stuerze"][sel].sum() / ep, 2) if ep else None,
               "treppenerfolg_pct": round(100 * z["erfolge"][sel].sum() / ep, 2) if ep else None,
               "anstoesse_pro_m": round(float(z["anstoesse"][sel].sum() / strecke), 3) if strecke else None,
               "schuh_anstoesse_pro_m": round(float(z["schuh_anstoesse"][sel].sum() / strecke), 3) if strecke else None}
        cols = np.nonzero(sel)[0]
        for name, einheit in (("randueberstand", "pct"), ("randueberstand_schuh", "pct"), ("mittenabweichung", "cm"), ("mitte_signiert", "cm"),
                              ("neigung", "grad"), ("aufsetzkraft", "xG")):
            a = pr[name]
            v = a[np.isin(a[:, 0].astype(int), cols), 1] if len(a) else np.zeros(0)
            key = {"neigung": "fussneigung_grad", "aufsetzkraft": "aufsetzkraft_xG"}.get(name, f"{name}_{einheit}")
            res[key] = round(float(v.mean()), 3) if len(v) else None
            if name in ("randueberstand", "randueberstand_schuh", "mittenabweichung"):
                res[key + "_p95"] = round(float(np.percentile(v, 95)), 3) if len(v) else None
            res[f"n_{name}"] = int(len(v))
        return res

    ergebnis = {"policy": args_cli.policy, "checkpoint": args_cli.checkpoint, "num_envs": n,
                "simulierte_zeit_s": args_cli.seconds,
                "schuh_annahme_m": {"vorne": _SV, "hinten": _SH, "halbbreiten": _HB,
                                    "spitze_hoch": args_cli.schuh_spitze_hoch,
                                    "masse_kg_annahme": args_cli.schuh_masse}, "geschwindigkeit_m_s": mg.GESCHWINDIGKEIT,
                "je_spalte": {}, "je_richtung_hoehe": {}, "je_richtung_tiefe": {}, "gesamt": {}}
    for i, (name, r, h, w) in enumerate(sp):
        ergebnis["je_spalte"][name] = kennzahlen([j == i for j in range(n_sp)])
    for r in mg.RICHTUNGEN:
        for h in mg.HOEHEN:
            ergebnis["je_richtung_hoehe"][f"{r}_h{round(h * 100):02d}"] = kennzahlen([s[1] == r and s[2] == h for s in sp])
        for w in mg.TIEFEN:
            ergebnis["je_richtung_tiefe"][f"{r}_t{round(w * 100):02d}"] = kennzahlen([s[1] == r and s[3] == w for s in sp])
        ergebnis["gesamt"][r] = kennzahlen([s[1] == r for s in sp])
    pfad = os.path.join(out, f"m0_{args_cli.policy}.json")
    with open(pfad, "w") as fh:
        json.dump(ergebnis, fh, indent=1, ensure_ascii=False)
    # Kurztabelle fuer das Log
    print(f"[M0] {args_cli.policy}: {pfad}")
    print("[M0] Spalte              Ep  Sturz%  Erfolg%  Rand%  Mitte_cm  Anst/m  Neig°  Kraft  RandSchuh%  SchuhAnst/m")
    for name, m in ergebnis["je_spalte"].items():
        print(f"[M0] {name:18s} {m['episoden']:4d} {m['sturzrate_pct']!s:>7} {m['treppenerfolg_pct']!s:>8} "
              f"{m['randueberstand_pct']!s:>6} {m['mittenabweichung_cm']!s:>9} {m['anstoesse_pro_m']!s:>7} "
              f"{m['fussneigung_grad']!s:>6} {m['aufsetzkraft_xG']!s:>6} {m['randueberstand_schuh_pct']!s:>10} "
              f"{m['schuh_anstoesse_pro_m']!s:>11}", flush=True)
    print("[M0] FERTIG", flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
