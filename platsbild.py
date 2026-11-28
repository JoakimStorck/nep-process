# platsbild.py
"""
Stillbild av landskapet från en vald kameraposition — ett mätinstrument.

Bilden visar bara modellens egna storheter: terrängens höjd, vattnet,
markens fukt och förna, plantorna en och en och djuren. Det modellen inte
har ritas efter en uttalad konvention som står i `vaxtgeometri` och i
`docs/bilden.md`, och bildens textrad säger vilka konventioner som gällde.
Syftet är att se om floran ser ut som en flora: om en gräsmark ser ut som en
gräsmark, var buskarna står och hur betet syns.

Två steg, så att samma tillstånd kan fotograferas från flera håll utan att
köras om:

    # 1. kör scenariot och spara underlaget
    python platsbild.py --scenario scenarios/f6-256.yaml --seed 1 \\
        --ticks 4566 --underlag runs/bild/u.npz

    # 2. rita från en eller flera kameror
    python platsbild.py --underlag runs/bild/u.npz \\
        --kamera 120 80 1.7 45 -5 --out runs/bild/vy.png

Kameran ges som `cellrad cellkolumn ögonhöjd_m riktning_grader lutning_grader`.
Riktningen är kompassgrader i världens rutnät (0 = mot ökande rad, 90 = mot
ökande kolumn), lutningen grader över horisonten. `--kamera` kan upprepas;
bilderna numreras då.

Instrumentet läser simuleringen men skriver inget i den: banan är densamma
med eller utan bilden.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

# Längdenheten är 10 m och cellarean 100 m² (docs/varldens-skala.md 1).
METER_PER_ENHET = 10.0
CELLAREA_M2 = 100.0


# ---------------------------------------------------------------------------
# Underlaget
# ---------------------------------------------------------------------------

def spara_underlag(pop, path: str) -> None:
    """Allt bilden behöver, utan att peka tillbaka in i simuleringen."""
    from viewframe import _terrain_fields

    w = pop.world
    g = pop.grid
    st = pop.store
    nc = int(g.n_cells)
    elev01, wet, soil01, lo, hi, has_t = _terrain_fields(w, nc)
    elev = np.asarray(w.elevation, dtype=np.float64)
    if elev.ndim == 0:
        elev = np.full(nc, float(elev))

    n = int(st.n)
    fl = np.flatnonzero(st.alive[:n] & (st.kind[:n] == 1))
    ag = list(pop.agents)

    np.savez_compressed(
        path,
        width=int(g.width), height=int(g.height),
        t=float(pop.t), year_len=float(w.WP.year_len),
        season_lag=float(getattr(w, "season_lag", 0.0)),
        B_K=float(w.WP.B_K),
        leaf_area_per_kg=float(w.WP.leaf_area_per_kg),
        light_extinction=float(w.WP.light_extinction),
        temperatur=np.asarray(getattr(w, "temperature", np.zeros(nc)), dtype=np.float32)
        if np.ndim(getattr(w, "temperature", 0.0)) == 1 else np.zeros(nc, np.float32),
        elevation=elev.astype(np.float32),
        water=np.asarray(w.water, dtype=np.float32),
        wet=wet, soil01=soil01,
        detritus=np.asarray(w.detritus, dtype=np.float32),
        fl_id=st.id[fl].astype(np.int64),
        fl_cell=st.cell_idx[fl].astype(np.int32),
        fl_mass=st.mass[fl].astype(np.float32),
        fl_root=st.flora_root_mass[fl].astype(np.float32),
        fl_struct=st.structure[fl].astype(np.float32),
        fl_deficit=st.flora_leaf_deficit[fl].astype(np.float32),
        fa_x=np.array([a.x for a in ag], dtype=np.float32),
        fa_y=np.array([a.y for a in ag], dtype=np.float32),
        fa_mass=np.array([a.body.M_wet() for a in ag], dtype=np.float32),
    )


def kor_och_spara(scenario: str, seed: int, ticks: int, path: str) -> None:
    import run_headless as rh

    argv = sys.argv
    try:
        sys.argv = ["run_headless", "--scenario", scenario, "--seed", str(seed),
                    "--ticks", str(ticks), "--quiet"]
        a = rh.parse_args()
    finally:
        sys.argv = argv
    rh.apply_scenario(a)
    pop = rh.build_population(a, int(seed))
    for k in range(int(ticks)):
        pop.step()
        if (k + 1) % 500 == 0:
            print(f"  tick {k + 1}/{ticks}, {len(pop.agents)} djur", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    spara_underlag(pop, path)
    print(f"underlag: {path} (t = {pop.t:.1f} månader)", flush=True)


# ---------------------------------------------------------------------------
# Plantans geometri — ritkonventioner tills steg 4 och 6 finns
# ---------------------------------------------------------------------------
#
# Modellen har i dag ingen höjd i meter, ingen krona och ingen plats inom
# cellen. Det som ritas är därför:
#
#   höjd     L = 2,58 · M^0,264 m, Niklas & Enquist 2001 (refs/niklas-2001.pdf,
#            alla växter), med M = plantans massa i kg. Konvention: modellens
#            egen höjd (m · s, ljuspasset) har ingen längdenhet.
#   täckning cellens täckta yta är 1 − exp(−k Λ) av cellen, med Λ och k ur
#            modellens ljuspass; varje planta får sin bladandel av den. Det är
#            modellens egen storhet: andelen ljus som inte når marken.
#   form     styv (s ≥ STYV_RITGRANS) ritas som buske med blad från marken,
#            böjlig som tuva. Gränsen styr bara ritningen (docs/bilden.md);
#            kronans bas är noll tills kronan ur ljuset finns.
#   plats    utströdd i cellen ur organismens id, alltså stabil mellan bilder.

STYV_RITGRANS = 0.5
NIKLAS_A = 2.58
NIKLAS_B = 0.264


def vaxtgeometri(mass, root, struct, deficit, cell, n_cells, sla, B_K, k):
    """Höjd (m), kronradie (m) och bladandel per planta, se kommentaren ovan."""
    m = np.maximum(1e-9, mass.astype(np.float64))
    shoot = np.maximum(0.0, m - root)
    blad = np.maximum(0.0, shoot * (1.0 - struct) - deficit)
    lam_p = sla * blad / B_K                       # cellareor, som i ljuspasset
    lam_c = np.bincount(cell, weights=lam_p, minlength=n_cells)
    tack_c = 1.0 - np.exp(-k * lam_c)
    andel = np.where(lam_c[cell] > 0, lam_p / np.maximum(lam_c[cell], 1e-30), 0.0)
    yta = tack_c[cell] * andel * CELLAREA_M2
    L = NIKLAS_A * m ** NIKLAS_B
    r = np.sqrt(yta / math.pi)
    full = shoot * (1.0 - struct)
    bladfrac = np.where(full > 0, blad / np.maximum(full, 1e-30), 0.0)
    return L, r, bladfrac, tack_c


def _hash01(ids, salt):
    x = (ids.astype(np.uint64) + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


# ---------------------------------------------------------------------------
# Ritningen
# ---------------------------------------------------------------------------

HIMMEL_TOPP = np.array([105, 155, 212.0])
HIMMEL_HORISONT = np.array([208, 222, 236.0])
DIS = np.array([200, 214, 230.0])
DIS_SKALA_M = 2500.0
JORD_TORR = np.array([168, 140, 102.0])
JORD_BLOT = np.array([98, 84, 64.0])
FORNA = np.array([118, 92, 58.0])
GRONT = np.array([78, 122, 46.0])
VATTEN = np.array([62, 104, 142.0])
HAV = np.array([44, 78, 118.0])
SOL = np.array([-0.35, -0.55, 0.76])     # konvention: solen från rad −y, 50° högt
SOL = SOL / np.linalg.norm(SOL)


class Kamera:
    def __init__(self, pos, yaw_deg, pitch_deg, fov_deg, W, H):
        self.p = np.asarray(pos, dtype=np.float64)
        y, pi = math.radians(yaw_deg), math.radians(pitch_deg)
        self.f = np.array([math.sin(y) * math.cos(pi), math.cos(y) * math.cos(pi), math.sin(pi)])
        self.r = np.array([math.cos(y), -math.sin(y), 0.0])
        self.u = np.cross(self.r, self.f)
        self.W, self.H = W, H
        self.fpx = (W / 2) / math.tan(math.radians(fov_deg) / 2)

    def proj(self, X, Y, Z):
        d = np.stack([X - self.p[0], Y - self.p[1], Z - self.p[2]], axis=-1)
        xc, yc, zc = d @ self.r, d @ self.u, d @ self.f
        zs = np.maximum(zc, 1e-6)
        return self.W / 2 + self.fpx * xc / zs, self.H / 2 - self.fpx * yc / zs, zc


def _dis(rgb, dist_m):
    f = 1.0 - np.exp(-np.asarray(dist_m) / DIS_SKALA_M)
    return rgb * (1 - f)[..., None] + DIS * f[..., None]


def _klipp_narplan(pts, near):
    """Sutherland–Hodgman mot planet zc = near; pts är (n, 4): X, Y, Z, zc."""
    ut = []
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        ina, inb = a[3] >= near, b[3] >= near
        if ina:
            ut.append(a)
        if ina != inb:
            s = (near - a[3]) / (b[3] - a[3])
            ut.append(a + s * (b - a))
    return ut


def rita(d, rad, kol, oga_m, yaw, pitch, fov, W, H, sla_m2=None):
    from scipy.spatial import Delaunay
    from PIL import Image, ImageDraw
    from grid import Grid

    g = Grid(width=int(d["width"]), height=int(d["height"]))
    nc = g.n_cells
    ex, ey = g.extent_x, g.extent_y
    B_K = float(d["B_K"])
    k = float(d["light_extinction"])
    sla = float(d["leaf_area_per_kg"]) if sla_m2 is None else float(sla_m2) * B_K / CELLAREA_M2
    sla_m2_ritad = sla * CELLAREA_M2 / B_K

    elev = d["elevation"].astype(np.float64)
    water = d["water"].astype(np.float64)
    wet = d["wet"]
    yta_z = np.where(wet > 0, elev + water, elev) * METER_PER_ENHET

    fl_cell = d["fl_cell"].astype(np.int64)
    L, r, bladfrac, tack_c = vaxtgeometri(
        d["fl_mass"], d["fl_root"].astype(np.float64), d["fl_struct"].astype(np.float64),
        d["fl_deficit"].astype(np.float64), fl_cell, nc, sla, B_K, k)

    c0 = g.cell_from_rowcol(int(rad), int(kol))
    cx0, cy0 = float(g.cell_center_x[c0]), float(g.cell_center_y[c0])

    def lokal(x, y):
        dx = (np.asarray(x, np.float64) - cx0 + ex / 2) % ex - ex / 2
        dy = (np.asarray(y, np.float64) - cy0 + ey / 2) % ey - ey / 2
        return dx * METER_PER_ENHET, dy * METER_PER_ENHET

    R = 0.48 * min(ex, ey) * METER_PER_ENHET
    X, Y = lokal(g.cell_center_x, g.cell_center_y)
    inom = np.flatnonzero(X * X + Y * Y <= R * R)
    tri = Delaunay(np.column_stack([X[inom], Y[inom]]))

    def mark_z(px, py):
        s = tri.find_simplex(np.column_stack([px, py]))
        s = np.where(s < 0, 0, s)
        T = tri.transform[s]
        b = np.einsum("nij,nj->ni", T[:, :2, :], np.column_stack([px, py]) - T[:, 2, :])
        bc = np.column_stack([b, 1 - b.sum(1)])
        return (yta_z[inom][tri.simplices[s]] * bc).sum(1)

    z0 = float(mark_z(np.array([0.0]), np.array([0.0]))[0])
    kam = Kamera((0.0, 0.0, z0 + oga_m), yaw, pitch, fov, W, H)

    # Markens färg per cell: jord efter fukt, förna, och täckningen på avstånd.
    soil = d["soil01"].astype(np.float64)
    jord = JORD_TORR * (1 - soil)[:, None] + JORD_BLOT * soil[:, None]
    fa = 1.0 - np.exp(-d["detritus"].astype(np.float64) / 20.0)
    jord = jord * (1 - fa)[:, None] + FORNA * fa[:, None]
    farg_mark = jord
    farg_vatten = np.where((wet == 3)[:, None], HAV, VATTEN)

    sx, sy, zc = kam.proj(X[inom], Y[inom], yta_z[inom])
    S = tri.simplices
    zt = zc[S]
    syns = zt.max(1) > 0.3
    bx, by = sx[S], sy[S]
    syns &= (bx.max(1) > -W) & (bx.min(1) < 2 * W) & (by.min(1) < 2 * H) & (by.max(1) > -H)

    # Plantornas närområde: där ritas de en och en, och marken under visar jord.
    R_PLANTA = 160.0
    pid = d["fl_id"]
    ux, uy = _hash01(pid, 1), _hash01(pid, 2)
    rr = 0.53 * np.sqrt(ux)
    th = 2 * math.pi * uy
    px_e = g.cell_center_x[fl_cell] + rr * np.cos(th)
    py_e = g.cell_center_y[fl_cell] + rr * np.sin(th)
    PX, PY = lokal(px_e, py_e)
    dist_p = np.hypot(PX, PY)
    nara = np.flatnonzero(dist_p < R_PLANTA)
    # En planta vars krona omsluter ögat skulle täcka hela bilden; den hoppas
    # över och räknas i bildtexten.
    omsluter = dist_p[nara] < r[nara] + 0.5
    n_omsluter = int(omsluter.sum())
    nara = nara[~omsluter]

    poster = []   # (djup, typ, data)
    cid = inom[S]
    for ti in np.flatnonzero(syns):
        v = cid[ti]
        Xv, Yv, Zv = X[v], Y[v], yta_z[v]
        dist = np.hypot(Xv, Yv)
        nvat = int((wet[v] > 0).sum())
        if nvat >= 2:
            col = farg_vatten[v].mean(0)
            nrm = np.array([0, 0, 1.0])
        else:
            fn = np.clip((dist - 0.6 * R_PLANTA) / (0.4 * R_PLANTA), 0, 1)
            gron = (tack_c[v] * fn)[:, None]
            col = (farg_mark[v] * (1 - gron) + GRONT * gron).mean(0)
            e1 = np.array([Xv[1] - Xv[0], Yv[1] - Yv[0], Zv[1] - Zv[0]])
            e2 = np.array([Xv[2] - Xv[0], Yv[2] - Yv[0], Zv[2] - Zv[0]])
            nrm = np.cross(e1, e2)
            nrm = nrm / max(1e-9, np.linalg.norm(nrm)) * (1 if nrm[2] >= 0 else -1)
        ljus = 0.55 + 0.45 * max(0.0, float(nrm @ SOL))
        col = _dis(col * ljus, dist.mean())
        # Nära triangler delas, så att målarordningen går att lita på mot plantorna.
        n_del = 1 if dist.min() > 2 * R_PLANTA else (8 if dist.min() < 30 else 3)
        P = np.column_stack([Xv, Yv, Zv])
        for i in range(n_del):
            for j in range(n_del - i):
                for flip in (0, 1):
                    if flip and i + j >= n_del - 1:
                        continue
                    if not flip:
                        bs = [(i, j), (i + 1, j), (i, j + 1)]
                    else:
                        bs = [(i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    Q = np.array([P[0] + (a / n_del) * (P[1] - P[0]) + (b / n_del) * (P[2] - P[0])
                                  for a, b in bs])
                    qx, qy, qz = kam.proj(Q[:, 0], Q[:, 1], Q[:, 2])
                    if qz.max() <= 0.3:
                        continue
                    if qz.min() < 0.3:
                        dd = Q - kam.p
                        pts = np.column_stack([Q, dd @ kam.f])
                        kl = _klipp_narplan(list(pts), 0.3)
                        if len(kl) < 3:
                            continue
                        kl = np.array(kl)
                        qx, qy, qz = kam.proj(kl[:, 0], kl[:, 1], kl[:, 2])
                    poster.append((float(qz.max()), 0, (list(zip(qx, qy)), tuple(int(c) for c in col))))

    # Plantorna
    pz = mark_z(PX[nara], PY[nara])
    bx_, by_, bz_ = kam.proj(PX[nara], PY[nara], pz)
    tx_, ty_, tz_ = kam.proj(PX[nara], PY[nara], pz + L[nara])
    st = d["fl_struct"][nara]
    for ii in np.flatnonzero(bz_ > 0.5):
        i = nara[ii]
        sc = kam.fpx / bz_[ii]
        bredd = max(1.0, 2 * r[i] * sc)
        hojd = max(1.0, by_[ii] - ty_[ii])
        styv = st[ii] >= STYV_RITGRANS
        bas = np.array([52, 96, 38.0]) if styv else np.array([112, 150, 60.0])
        bas = bas * (0.8 + 0.4 * _hash01(pid[i:i + 1], 3)[0])
        if bladfrac[i] < 0.999:
            bas = bas * bladfrac[i] + np.array([150, 130, 80.0]) * (1 - bladfrac[i])
        col = tuple(int(c) for c in _dis(bas, dist_p[i]))
        poster.append((float(bz_[ii]), 1 if styv else 2,
                       (float(bx_[ii]), float(by_[ii]), bredd, hojd, col, float(sc),
                        float(_hash01(pid[i:i + 1], 4)[0]), float(bladfrac[i]))))

    # Djuren: kropp som ellips, längd 0,33 · M^(1/3) m (konvention).
    if len(d["fa_x"]):
        AX, AY = lokal(d["fa_x"], d["fa_y"])
        az = mark_z(AX, AY)
        lang = 0.33 * np.cbrt(np.maximum(0.01, d["fa_mass"].astype(np.float64)))
        qx, qy, qz = kam.proj(AX, AY, az + 0.25 * lang)
        for j in np.flatnonzero(qz > 0.5):
            sc = kam.fpx / qz[j]
            poster.append((float(qz[j]), 3, (float(qx[j]), float(qy[j]), lang[j] * sc,
                                              tuple(int(c) for c in _dis(np.array([92, 64, 40.0]),
                                                                         math.hypot(AX[j], AY[j]))))))

    # Himlen
    img = Image.new("RGB", (W, H))
    yy = np.arange(H, dtype=np.float64)
    hor = H / 2 + kam.fpx * math.tan(math.radians(pitch))
    tt = np.clip((hor - yy) / max(1.0, hor), 0, 1)[:, None] ** 0.6
    himmel = HIMMEL_HORISONT * (1 - tt) + HIMMEL_TOPP * tt
    img.paste(Image.fromarray(np.repeat(himmel[:, None, :], W, 1).astype(np.uint8)))
    dr = ImageDraw.Draw(img)

    poster.sort(key=lambda p: -p[0])
    for _, typ, data in poster:
        if typ == 0:
            pts, col = data
            dr.polygon(pts, fill=col)
        elif typ == 1:      # buske: krona från marken
            x0, y0, b, h, col, sc, u, bf = data
            stam = tuple(int(c * 0.6) for c in col)
            dr.line([(x0, y0), (x0, y0 - 0.5 * h)], fill=(96, 74, 50), width=max(1, int(0.04 * sc)))
            if bf > 0.02:
                bb = b * math.sqrt(bf) if bf < 1 else b
                dr.ellipse([x0 - bb / 2, y0 - h, x0 + bb / 2, y0 - 0.05 * h], fill=col, outline=stam)
        elif typ == 2:      # tuva: strån från basen
            x0, y0, b, h, col, sc, u, bf = data
            n_str = 9
            hh = h * (0.35 + 0.65 * bf)
            lw = max(1, int(0.012 * sc))
            for s_ in range(n_str):
                fr = (s_ / (n_str - 1) - 0.5)
                ux_ = x0 + fr * b * (0.8 + 0.4 * u)
                uy_ = y0 - hh * (0.75 + 0.25 * math.cos(fr * 2.5 + u * 6))
                dr.line([(x0 + fr * 0.15 * b, y0), (ux_, uy_)], fill=col, width=lw)
        else:               # djur
            x0, y0, l, col = data
            dr.ellipse([x0 - l / 2, y0 - 0.22 * l, x0 + l / 2, y0 + 0.22 * l], fill=col)
    return img, dict(sla_m2=sla_m2_ritad, n_plantor=int(len(nara)), z0=z0,
                     tack_kam=float(tack_c[c0]), R=R,
                     n_omsluter=n_omsluter)


def _karta(d, rad, kol, yaw, storlek=220):
    """Liten karta ovanifrån med kamerans plats och riktning."""
    from PIL import Image, ImageDraw
    w, h = int(d["width"]), int(d["height"])
    e = d["elevation"].reshape(h, w).astype(np.float64)
    e01 = (e - e.min()) / max(1e-9, e.max() - e.min())
    rgb = np.stack([90 + 120 * e01, 120 + 90 * e01, 70 + 80 * e01], -1)
    vat = (d["wet"] > 0).reshape(h, w)
    rgb[vat] = VATTEN
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)[::-1]).resize((storlek, storlek))
    dr = ImageDraw.Draw(img)
    x = (kol + 0.5) / w * storlek
    y = storlek - (rad + 0.5) / h * storlek
    yr = math.radians(yaw)
    dr.line([(x, y), (x + 18 * math.sin(yr), y - 18 * math.cos(yr))], fill=(220, 30, 30), width=3)
    dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(220, 30, 30))
    return img


def _typsnitt(storlek=13):
    from PIL import ImageFont
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, storlek)
        except OSError:
            pass
    return ImageFont.load_default()


def rita_alla(a) -> None:
    from PIL import Image, ImageDraw
    d = dict(np.load(a.underlag))
    SS = 2
    for n, (rad, kol, oga, yaw, pitch) in enumerate(a.kamera):
        img, info = rita(d, rad, kol, oga, yaw, pitch, a.fov, a.bredd * SS, a.hojd * SS,
                         sla_m2=a.sla_m2)
        img = img.resize((a.bredd, a.hojd), Image.LANCZOS)
        img.paste(_karta(d, rad, kol, yaw), (a.bredd - 230, 10))
        manad = float(d["t"])
        txt = (f"t = {manad:.0f} mån (månad {manad % 12:.1f} av året)   kamera rad {rad:.0f} kol {kol:.0f}, "
               f"ögat {oga:g} m över marken, riktning {yaw:g}°, lutning {pitch:g}°   "
               f"SLA {info['sla_m2']:.0f} m²/kg   täckning här {info['tack_kam']:.2f}   "
               f"{info['n_plantor']} plantor ritade inom 160 m"
               + (f", {info['n_omsluter']} kring ögat utelämnade" if info['n_omsluter'] else ""))
        txt2 = ("Konventioner: höjd ur Niklas & Enquist 2001 (modellen har ingen höjd), "
                "täckning 1−exp(−kΛ) ur ljuspasset, buske om s ≥ 0,5 annars tuva, "
                "plats i cellen ur id, solen fast")
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, a.hojd - 40, a.bredd, a.hojd], fill=(20, 20, 20))
        dr.text((8, a.hojd - 37), txt, fill=(235, 235, 235), font=_typsnitt())
        dr.text((8, a.hojd - 19), txt2, fill=(180, 180, 180), font=_typsnitt())
        out = a.out
        if len(a.kamera) > 1:
            base, ext = os.path.splitext(a.out)
            out = f"{base}-{n + 1}{ext}"
        img.save(out)
        print(f"{out}: {info}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stillbild av landskapet från en vald plats.")
    ap.add_argument("--scenario", type=str, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ticks", type=int, default=0)
    ap.add_argument("--underlag", type=str, required=True)
    ap.add_argument("--kamera", type=float, nargs=5, action="append", default=None,
                    metavar=("RAD", "KOL", "OGA_M", "RIKTNING", "LUTNING"))
    ap.add_argument("--out", type=str, default="vy.png")
    ap.add_argument("--bredd", type=int, default=1600, help="bildens bredd i pixlar")
    ap.add_argument("--hojd", type=int, default=900, help="bildens höjd i pixlar")
    ap.add_argument("--fov", type=float, default=70.0, help="vågrät bildvinkel i grader")
    ap.add_argument("--sla-m2", type=float, default=None,
                    help="rita med en annan specifik bladarea, m² per kg blad "
                         "(förval: modellens egen)")
    a = ap.parse_args()

    if a.ticks > 0:
        if not a.scenario:
            ap.error("--ticks kräver --scenario")
        kor_och_spara(a.scenario, a.seed, a.ticks, a.underlag)
    if a.kamera:
        rita_alla(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
