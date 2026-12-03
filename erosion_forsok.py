"""
Försök: formar en erosionshistoria planetens landskap så att det blir utskuret
av vattnet? (P10 3c, `docs/geologin-och-vattnet.md` 2.2, beslut 0330.)

Ingenting här är inbyggt i modellen. Skriptet tar planetens höjd (skorpan
plus det fraktala fältet) i ett utsnitt om 2048² punkter à 30 m, låter det
eroderas och mäter samma storheter som `topografi_analys.py` mätte i
verkligheten: slutna sänkor, spektrum och relief.

**Strömkraftslagen**, dh/dt = −K · A^m · S^n med n = 1, löst implicit i
flödesordningen (Braun & Willett 2013, Geomorphology 180–181: 170–179):
h_i ← (h_i + F · h_r) / (1 + F), F = K · Δt · A_i^m / L_ir, där r är
mottagaren och A uppströmsarean i m². Lösningen är ovillkorligt stabil.
En sjös yta (den fyllda höjden) är basnivå för strömmen som rinner ut i
den, och under ytan eroderar ingenting.
Mottagarna tas på den fyllda ytan ur en prioritetsflod mot utsnittets kant,
så vatten passerar sänkorna. En cell under sin mottagare höjs mot den av
samma formel om FYLL = 1, vilket motsvarar att sänkan fylls med sediment
(massan bokförs inte, eftersom det här är ett försök). Med FYLL = 0
eroderar lagen bara: en sänka töms enbart genom att tröskeln skärs ned.

**Sluttningarnas diffusion**, dh/dt = D · ∇²h, explicit. Kanten är fast
basnivå.

Raster med åtta grannar, inte modellens hexgitter i 10 m: försöket prövar
mekanismen, inte implementationen.

Körs: `python erosion_forsok.py LAT LON K [D [FYLL [LYFT]]]`; skriver till
`runs/erosion/`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from numba import njit

sys.path.insert(0, ".")
import topografi_analys as ta  # noqa: E402
from terrain import TerrainParams, hojd_klot, klot_punkter, skorpans_hojd  # noqa: E402

UT = os.path.join("runs", "erosion")
N = 2048
DX = 30.0                         # m
M_EXP = 0.5                       # strömkraftslagens m (n = 1)
DT = 20_000.0                     # år per steg
TIDER = (200_000.0, 500_000.0, 1_000_000.0, 2_000_000.0)

DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1])


@njit(cache=True)
def _push(k, i, hk, hi, m):
    j = m
    hk[j] = k
    hi[j] = i
    while j > 0:
        p = (j - 1) // 2
        if hk[p] < hk[j] or (hk[p] == hk[j] and hi[p] <= hi[j]):
            break
        hk[p], hk[j] = hk[j], hk[p]
        hi[p], hi[j] = hi[j], hi[p]
        j = p
    return m + 1


@njit(cache=True)
def flod_mottagare(z, fast, dr, dc, dx):
    """Fylld yta, mottagare (−1 vid basnivån) och flödesordning från basnivån."""
    ny, nx = z.shape
    n = ny * nx
    zr = z.ravel()
    fylld = np.empty(n)
    sedd = np.zeros(n, dtype=np.bool_)
    foralder = np.full(n, -1, dtype=np.int64)
    ordn = np.empty(n, dtype=np.int64)
    hk = np.empty(n)
    hi = np.empty(n, dtype=np.int64)
    m = 0
    for i in range(n):
        if fast[i]:
            sedd[i] = True
            fylld[i] = zr[i]
            m = _push(zr[i], i, hk, hi, m)
    no = 0
    while m > 0:
        k = hk[0]
        c = hi[0]
        m -= 1
        hk[0] = hk[m]
        hi[0] = hi[m]
        j = 0
        while True:
            a = 2 * j + 1
            if a >= m:
                break
            b = a + 1
            s = a
            if b < m and (hk[b] < hk[a] or (hk[b] == hk[a] and hi[b] < hi[a])):
                s = b
            if hk[j] < hk[s] or (hk[j] == hk[s] and hi[j] <= hi[s]):
                break
            hk[j], hk[s] = hk[s], hk[j]
            hi[j], hi[s] = hi[s], hi[j]
            j = s
        ordn[no] = c
        no += 1
        r0 = c // nx
        c0 = c % nx
        for q in range(8):
            r1 = r0 + dr[q]
            c1 = c0 + dc[q]
            if r1 < 0 or r1 >= ny or c1 < 0 or c1 >= nx:
                continue
            nb = r1 * nx + c1
            if sedd[nb]:
                continue
            sedd[nb] = True
            v = zr[nb]
            fylld[nb] = k if v < k else v
            foralder[nb] = c
            m = _push(fylld[nb], nb, hk, hi, m)
    mott = np.full(n, -1, dtype=np.int64)
    avst = np.ones(n)
    for i in range(n):
        if fast[i]:
            continue
        r0 = i // nx
        c0 = i % nx
        best = -1
        bests = 0.0
        bestd = 1.0
        for q in range(8):
            r1 = r0 + dr[q]
            c1 = c0 + dc[q]
            if r1 < 0 or r1 >= ny or c1 < 0 or c1 >= nx:
                continue
            nb = r1 * nx + c1
            d = dx * (1.4142135623730951 if dr[q] != 0 and dc[q] != 0 else 1.0)
            s = (fylld[i] - fylld[nb]) / d
            if s > bests:
                bests = s
                best = nb
                bestd = d
        if best < 0:
            best = foralder[i]
            p = foralder[i]
            bestd = dx * (1.4142135623730951 if (p // nx != r0 and p % nx != c0) else 1.0)
        mott[i] = best
        avst[i] = bestd
    return fylld, mott, avst, ordn


@njit(cache=True)
def erosionssteg(h, fylld, mott, avst, ordn, K, m_exp, dt, cellarea, fyll):
    n = h.shape[0]
    A = np.full(n, cellarea)
    # Under vatten vid stegets början: en sjös yta är basnivån för den som
    # rinner ut i den, och under ytan eroderar ingen ström.
    under = h < fylld - 1e-9
    for t in range(n - 1, -1, -1):
        c = ordn[t]
        r = mott[c]
        if r >= 0:
            A[r] += A[c]
    for t in range(n):
        c = ordn[t]
        r = mott[c]
        if r < 0:
            continue
        bas = fylld[r] if under[r] else h[r]
        if fyll == 0 and (under[c] or h[c] <= bas):
            continue
        F = K * dt * A[c] ** m_exp / avst[c]
        h[c] = (h[c] + F * bas) / (1.0 + F)
    return A


def diffusion(z, D, dt, dx):
    lap = np.zeros_like(z)
    lap[1:-1, 1:-1] = (z[2:, 1:-1] + z[:-2, 1:-1] + z[1:-1, 2:] + z[1:-1, :-2]
                       - 4.0 * z[1:-1, 1:-1]) / (dx * dx)
    z += D * dt * lap


def planetens_hojd(lat, lon, fro=1):
    tp = TerrainParams(seed=fro, lambda_min=3.0, lambda_max=100_000.0, beta=1.4, beta_kort=1.85,
                       lambda_bryt=100.0, max_modes=8192, sd_ref=0.443, latitud=lat, longitud=lon)
    steg = DX / 10.0
    yy, xx = np.mgrid[0:N, 0:N]
    x = (xx * steg).ravel().astype(np.float64) - N * steg / 2
    y = (yy * steg).ravel().astype(np.float64) - N * steg / 2
    px, py, pz = klot_punkter(x, y, tp)
    return (hojd_klot(x, y, tp) * 10.0).reshape(N, N), (skorpans_hojd(px, py, pz, tp) * 10.0).reshape(N, N)


def matt(z) -> dict:
    hav = z < 0
    lam, P = ta.spektrum(z, DX, DX)
    return {
        "sankor_1m": ta.sankor(z, hav, 1.0),
        "sankor_01m": ta.sankor(z, hav, 0.1),
        "gamma": [ta.lutning(lam, P, lo, hi) for lo, hi in ta.BAND],
        "relief": [ta.relief(z, DX, DX, L)[0] for L in (1_000.0, 10_000.0)],
        "medel": float(z.mean()),
        "spektrum": {"lam": lam.tolist(), "P": P.tolist()},
    }


def main():
    lat, lon, K = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    D = float(sys.argv[4]) if len(sys.argv) > 4 else 0.005
    fyll = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    # LYFT > 0: det fraktala fältet är tektoniken. Höjden börjar som skorpan,
    # och fältet gånger LYFT lyfts in per miljon år under hela körningen,
    # medan erosionen verkar. LYFT = 0: fältet finns från början och nöts ned.
    lyft = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    os.makedirs(UT, exist_ok=True)
    namn = f"{lat:g}_{lon:g}_K{K:g}_D{D:g}_F{fyll}_L{lyft:g}"
    falt, skorpa = planetens_hojd(lat, lon)
    z = falt + skorpa
    fast = np.zeros((N, N), dtype=bool)
    fast[0, :] = fast[-1, :] = fast[:, 0] = fast[:, -1] = True
    fast |= z < 0                      # havet är basnivå
    fast = fast.ravel()
    res = {"0": matt(z)}
    if lyft > 0:
        # Kanten lyfts med tektoniken (den eroderas inte men följer omgivningen);
        # bara havet ligger stilla.
        U = np.where((z < 0).ravel(), 0.0, falt.ravel() * lyft / 1e6)   # m/år
        z = skorpa.copy()
    np.save(os.path.join(UT, f"{namn}_t0.npy"), z.astype(np.float32))
    r = res["0"]
    print(f"{namn} t=0: sänkor >1 m {r['sankor_1m']*100:.2f} %, γ {r['gamma'][0]:.2f}/{r['gamma'][1]:.2f}/{r['gamma'][2]:.2f}, "
          f"relief {r['relief'][0]:.1f}/{r['relief'][1]:.1f} m, medel {r['medel']:.0f} m", flush=True)
    h = z.ravel().copy()
    t = 0.0
    t0 = time.time()
    for T in TIDER:
        while t < T - 1e-6:
            if lyft > 0:
                h += U * DT
            fylld, mott, avst, ordn = flod_mottagare(h.reshape(N, N), fast, DR, DC, DX)
            erosionssteg(h, fylld, mott, avst, ordn, K, M_EXP, DT, DX * DX, fyll)
            hz = h.reshape(N, N)
            diffusion(hz, D, DT, DX)
            t += DT
        zt = h.reshape(N, N).copy()
        r = matt(zt)
        res[f"{T:g}"] = r
        np.save(os.path.join(UT, f"{namn}_t{T/1e6:g}Ma.npy"), zt.astype(np.float32))
        print(f"{namn} t={T/1e6:g} Ma: sänkor >1 m {r['sankor_1m']*100:.2f} % (>0,1 m {r['sankor_01m']*100:.2f} %), "
              f"γ {r['gamma'][0]:.2f}/{r['gamma'][1]:.2f}/{r['gamma'][2]:.2f}, "
              f"relief {r['relief'][0]:.1f}/{r['relief'][1]:.1f} m, medel {r['medel']:.0f} m  ({time.time()-t0:.0f} s)",
              flush=True)
    with open(os.path.join(UT, f"{namn}.json"), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
