"""
Topografins statistik ur en verklig höjdmodell, och samma mått på modellens
fält (P10 3c, `docs/geologin-och-vattnet.md` 2.2).

Data: Copernicus DEM GLO-30 och GLO-90, fritt på AWS i rutor om 1°×1°
(`refs/README.md` 12). Varje ruta hämtas en gång till `runs/topografi/data/`.
Vattenmasken (WBM) följer med: 0 land, 1 hav, 2 sjö, 3 vattendrag.

Måtten per ruta:

**Spektrum.** Effektspektrum i två dimensioner enligt Perron m.fl. 2008
(`refs/perron-2008.pdf`, avsnitt 2): planet dras av, en Hann-fönstring och
normering så att spektrumets integral är variansen. Medel över ringar i
|k| med logaritmiska fack. Lutningen γ (P ∝ k^−γ) anpassas i tre band.
Omräkning: modellens amplitudexponent `beta` (amplituden per mod ∝ λ^beta i
`terrain.py`) är γ/2; Hurstexponenten H = γ/2 − 1; Gagnons endimensionella
spektralexponent är γ − 1 (`refs/gagnon-2006.pdf`, ekv. för β = 1 + 2H − K(2)).

**Relief mot skala.** Standardavvikelsen i kvadratiska fönster med sidan L,
efter att fönstrets plan dragits av, i medel över fönstren. Lutningen i
log-log är H direkt (jämför tabellen vid `hurst` i `terrain.py`).

**Multifraktalitet.** Strukturfunktionen S_q(r) = ⟨|h(x + r) − h(x)|^q⟩ längs
rader och kolumner, med ξ(q) ur lutningen över 100 m – 5 km. Ett monofraktalt
(gaussiskt) fält har ξ(q) = qH, alltså ξ(q)/q konstant; ξ(q)/q som faller med q
är multifraktalitet, alltså en amplitud som varierar från plats till plats.
Variationskoefficienten för reliefen i fönster om 1 km är samma sak sedd
direkt.

**Vatten.** Sjöandelen ur vattenmasken, och andelen av ytan i slutna sänkor
djupare än 1 m när höjdmodellen fylls mot rutans kant (prioritetsflod, åtta
grannar). Sjöarna är plana i höjdmodellen och fylls därför inte; sänkorna är
det som återstår.

Körs: `python topografi_analys.py typ` (de fyra typlandskapen i 30 m),
`python topografi_analys.py slump N` (N slumpvisa landrutor i 90 m),
`python topografi_analys.py modell` (modellens fält med samma mått).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import urllib.request

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*a, **k):
        def d(f):
            return f
        return d

R_JORD = 6_371_000.0            # m, jordens medelradie
KATALOG = os.path.join("runs", "topografi")
DATA = os.path.join(KATALOG, "data")
BAS = {30: "https://copernicus-dem-30m.s3.amazonaws.com",
       90: "https://copernicus-dem-90m.s3.amazonaws.com"}
KOD = {30: "10", 90: "30"}

# Typlandskapen: en ruta om 1°×1° vardera, vald för att spänna upp variationen
# (geologin 2.2). Ingen av dem har hav i rutan.
TYPER = {
    "urberg, nedisat (Bergslagen)": (59, 15),
    "aktivt bergsområde (Berner Oberland, Valais)": (46, 7),
    "nednött bergland, ej nedisat (Appalacherna, W Virginia)": (37, -81),
    "sedimentslätt (High Plains, Kansas)": (38, -100),
}

# Banden för lutningen, i meter våglängd.
BAND = [(100.0, 1_000.0), (1_000.0, 10_000.0), (10_000.0, 50_000.0)]


# --------------------------------------------------------------------------
# Hämtning och läsning

def rutnamn(lat: int, lon: int, res: int) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"Copernicus_DSM_COG_{KOD[res]}_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def _hamta(url: str, fil: str) -> bool:
    if os.path.exists(fil) and os.path.getsize(fil) > 0:
        return True
    tmp = fil + ".del"
    try:
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
            f.write(r.read())
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        return False
    os.replace(tmp, fil)
    return True


def las_ruta(lat: int, lon: int, res: int):
    """Höjd (float64, m) och vattenmask (uint8) för rutan, eller None."""
    from PIL import Image
    os.makedirs(DATA, exist_ok=True)
    namn = rutnamn(lat, lon, res)
    bas = os.path.join(DATA, f"{namn}")
    dem_f, wbm_f = bas + "_dem.tif", bas + "_wbm.tif"
    wbm_namn = namn.replace("_DEM", "_WBM")
    if not _hamta(f"{BAS[res]}/{namn}/{namn}.tif", dem_f):
        return None
    if not _hamta(f"{BAS[res]}/{namn}/AUXFILES/{wbm_namn}.tif", wbm_f):
        return None
    z = np.asarray(Image.open(dem_f), dtype=np.float64)
    w = np.asarray(Image.open(wbm_f), dtype=np.uint8)
    return z, w


def pixelsteg(lat: int, shape) -> tuple[float, float]:
    """Pixelns storlek i meter (dx österut, dy norrut) vid rutans mitt."""
    ny, nx = shape
    phi = math.radians(lat + 0.5)
    dy = R_JORD * math.radians(1.0 / ny)
    dx = R_JORD * math.cos(phi) * math.radians(1.0 / nx)
    return dx, dy


# --------------------------------------------------------------------------
# Måtten

def _plan_bort(z: np.ndarray) -> np.ndarray:
    ny, nx = z.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    A = np.column_stack([np.ones(z.size), xx.ravel(), yy.ravel()])
    c, *_ = np.linalg.lstsq(A, z.ravel(), rcond=None)
    return z - (A @ c).reshape(z.shape)


def spektrum(z: np.ndarray, dx: float, dy: float, n_fack: int = 40):
    """Radiellt medelvärde av effektspektrumet; (våglängd m, P m²·m²)."""
    ny, nx = z.shape
    h = _plan_bort(z)
    w = np.outer(np.hanning(ny), np.hanning(nx))
    F = np.fft.fft2(h * w)
    # Normering: Σ P · dk_x · dk_y = variansen (Perron 2008, ekv. 2–4).
    P = (np.abs(F) ** 2) * dx * dy / float((w ** 2).sum())
    kx = np.fft.fftfreq(nx, dx)
    ky = np.fft.fftfreq(ny, dy)
    K = np.hypot(*np.meshgrid(kx, ky))
    kmin = 1.0 / min(nx * dx, ny * dy)
    kmax = 0.5 / max(dx, dy)
    kanter = np.exp(np.linspace(math.log(kmin), math.log(kmax), n_fack + 1))
    idx = np.digitize(K.ravel(), kanter) - 1
    ok = (idx >= 0) & (idx < n_fack)
    s = np.bincount(idx[ok], weights=P.ravel()[ok], minlength=n_fack)
    n = np.bincount(idx[ok], minlength=n_fack)
    km = np.sqrt(kanter[:-1] * kanter[1:])
    m = n > 0
    return 1.0 / km[m], s[m] / n[m]


def lutning(lam: np.ndarray, P: np.ndarray, lo: float, hi: float) -> float:
    m = (lam >= lo) & (lam <= hi)
    if m.sum() < 3:
        return float("nan")
    g, _ = np.polyfit(np.log(1.0 / lam[m]), np.log(P[m]), 1)
    return float(-g)


def relief(z: np.ndarray, dx: float, dy: float, L: float):
    """Medel och variationskoefficient av fönstrens standardavvikelse."""
    px = max(2, int(round(L / dx)))
    py = max(2, int(round(L / dy)))
    ny, nx = z.shape
    sd = []
    yy, xx = np.mgrid[0:py, 0:px]
    A = np.column_stack([np.ones(px * py), xx.ravel(), yy.ravel()])
    pinv = np.linalg.pinv(A)
    for r in range(0, ny - py + 1, py):
        blk = z[r:r + py, : (nx // px) * px].reshape(py, nx // px, px).transpose(1, 0, 2)
        for b in blk:
            v = b.ravel()
            res = v - A @ (pinv @ v)
            sd.append(res.std())
    sd = np.asarray(sd)
    return float(sd.mean()), float(sd.std() / max(sd.mean(), 1e-12))


def strukturfunktion(z: np.ndarray, dx: float, dy: float, qs=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
                     lo: float = 100.0, hi: float = 5_000.0):
    """ξ(q) ur S_q(r) längs rader och kolumner."""
    out = {}
    lags = []
    r = 1
    while r < min(z.shape) // 4:
        lags.append(r)
        r *= 2
    rows = {q: [] for q in qs}
    rs = []
    for lag in lags:
        d_x = np.abs(z[:, lag:] - z[:, :-lag]).ravel()
        d_y = np.abs(z[lag:, :] - z[:-lag, :]).ravel()
        for q in qs:
            rows[q].append((np.mean(d_x ** q), np.mean(d_y ** q)))
        rs.append((lag * dx, lag * dy))
    rs = np.asarray(rs)
    for q in qs:
        S = np.asarray(rows[q])
        lutn = []
        for j in range(2):
            m = (rs[:, j] >= lo) & (rs[:, j] <= hi)
            if m.sum() >= 3:
                lutn.append(np.polyfit(np.log(rs[m, j]), np.log(S[m, j]), 1)[0])
        out[q] = float(np.mean(lutn)) if lutn else float("nan")
    return out


@njit(cache=True)
def _flod8(z, utlopp):
    """Prioritetsflod med åtta grannar från utloppen; fylld höjd."""
    ny, nx = z.shape
    n = ny * nx
    fylld = np.full(n, np.inf)
    sedd = np.zeros(n, dtype=np.bool_)
    hk = np.empty(n, dtype=np.float64)
    hi = np.empty(n, dtype=np.int64)
    m = 0

    def push(k, i, hk, hi, m):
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

    for i in range(n):
        if utlopp[i]:
            sedd[i] = True
            fylld[i] = z.ravel()[i]
            m = push(fylld[i], i, hk, hi, m)
    zr = z.ravel()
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
        r0 = c // nx
        c0 = c % nx
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                r1 = r0 + dr
                c1 = c0 + dc
                if r1 < 0 or r1 >= ny or c1 < 0 or c1 >= nx:
                    continue
                nb = r1 * nx + c1
                if sedd[nb]:
                    continue
                sedd[nb] = True
                v = zr[nb]
                fylld[nb] = k if v < k else v
                m = push(fylld[nb], nb, hk, hi, m)
    return fylld.reshape(ny, nx)


def sankor(z: np.ndarray, hav: np.ndarray, djup: float = 1.0) -> float:
    """Andel av ytan som ligger mer än `djup` under den fyllda höjden."""
    ut = np.zeros(z.shape, dtype=bool)
    ut[0, :] = ut[-1, :] = ut[:, 0] = ut[:, -1] = True
    ut |= hav
    f = _flod8(np.ascontiguousarray(z), ut.ravel())
    return float(((f - z) > djup).mean())


def matt(z, w, dx, dy) -> dict:
    lam, P = spektrum(z, dx, dy)
    g = {f"{int(lo)}–{int(hi)} m": lutning(lam, P, lo, hi) for lo, hi in BAND}
    rel = {L: relief(z, dx, dy, L) for L in (300.0, 1_000.0, 3_000.0, 10_000.0, 30_000.0)}
    Ls = np.array([L for L in rel if rel[L][0] > 0])
    H_rel = float(np.polyfit(np.log(Ls), np.log([rel[L][0] for L in Ls]), 1)[0])
    xi = strukturfunktion(z, dx, dy)
    return {
        "dx": dx, "dy": dy,
        "gamma": g,
        "relief_m": {f"{L/1000:g} km": rel[L][0] for L in rel},
        "relief_cv_1km": rel[1_000.0][1],
        "H_relief": H_rel,
        "xi": {f"{q:g}": v for q, v in xi.items()},
        "sjo": float((w == 2).mean()),
        "hav": float((w == 1).mean()),
        "vattendrag": float((w == 3).mean()),
        "sankor_1m": sankor(z, w == 1, 1.0),
        "spektrum": {"lam": lam.tolist(), "P": P.tolist()},
    }


def rad(namn: str, r: dict) -> str:
    g = list(r["gamma"].values())
    xi = r["xi"]
    return (f"{namn}\n"
            f"    γ i banden 0,1–1 / 1–10 / 10–50 km: {g[0]:.2f} / {g[1]:.2f} / {g[2]:.2f}"
            f"   (modellens beta = γ/2: {g[0]/2:.2f} / {g[1]/2:.2f} / {g[2]/2:.2f};"
            f" H = γ/2−1: {g[0]/2-1:.2f} / {g[1]/2-1:.2f} / {g[2]/2-1:.2f})\n"
            f"    relief 0,3/1/3/10/30 km: "
            + " / ".join(f"{v:.0f}" for v in r["relief_m"].values())
            + f" m   H ur relief {r['H_relief']:.2f}   variationskoeff. 1 km {r['relief_cv_1km']:.2f}\n"
            f"    ξ(q)/q för q = 0,5 1 2 3: {xi['0.5']/0.5:.2f} {xi['1']:.2f} {xi['2']/2:.2f} {xi['3']/3:.2f}\n"
            f"    sjö {r['sjo']*100:.1f} %  vattendrag {r['vattendrag']*100:.1f} %  hav {r['hav']*100:.1f} %"
            f"  slutna sänkor > 1 m {r['sankor_1m']*100:.2f} %")


# --------------------------------------------------------------------------
# Körningarna

def kor_typ():
    res = {}
    for namn, (lat, lon) in TYPER.items():
        t0 = time.time()
        zw = las_ruta(lat, lon, 30)
        if zw is None:
            print(f"{namn}: rutan saknas", flush=True)
            continue
        z, w = zw
        dx, dy = pixelsteg(lat, z.shape)
        r = matt(z, w, dx, dy)
        r["lat"], r["lon"] = lat, lon
        res[namn] = r
        print(rad(f"{namn} [{lat},{lon}], {dx:.0f}×{dy:.0f} m, {time.time()-t0:.0f} s", r), flush=True)
    with open(os.path.join(KATALOG, "typ.json"), "w") as f:
        json.dump(res, f)


def kor_slump(N: int, fro: int = 1):
    with urllib.request.urlopen(f"{BAS[90]}/tileList.txt", timeout=60) as r:
        rutor = r.read().decode().split()
    rng = np.random.default_rng(fro)
    rng.shuffle(rutor)
    res = {}
    for namn in rutor:
        if len(res) >= N:
            break
        d = namn.split("_")
        # Copernicus_DSM_COG_30_N59_00_E015_00_DEM
        lat = int(d[4][1:]) * (1 if d[4][0] == "N" else -1)
        lon = int(d[6][1:]) * (1 if d[6][0] == "E" else -1)
        # Isarna och de minsta rutorna utesluts: Antarktis, Grönland, över 70°.
        if lat < -56 or lat >= 70 or (lat >= 59 and -75 <= lon <= -10):
            continue
        zw = las_ruta(lat, lon, 90)
        if zw is None:
            continue
        z, w = zw
        if (w == 1).mean() > 0.01 or not np.isfinite(z).all() or z.min() < -500:
            continue
        dx, dy = pixelsteg(lat, z.shape)
        r = matt(z, w, dx, dy)
        r["lat"], r["lon"] = lat, lon
        res[f"{lat},{lon}"] = r
        g = list(r["gamma"].values())
        print(f"{len(res):3d} [{lat:4d},{lon:5d}] γ {g[0]:.2f}/{g[1]:.2f}/{g[2]:.2f}  relief 1 km "
              f"{r['relief_m']['1 km']:6.1f} m  10 km {r['relief_m']['10 km']:6.1f} m  "
              f"H {r['H_relief']:.2f}  cv {r['relief_cv_1km']:.2f}  ξ(3)/3 {r['xi']['3']/3:.2f} "
              f"ξ(1) {r['xi']['1']:.2f}  sjö {r['sjo']*100:4.1f} %  sänkor {r['sankor_1m']*100:5.2f} %",
              flush=True)
    with open(os.path.join(KATALOG, f"slump-{N}-{fro}.json"), "w") as f:
        json.dump(res, f)


def kor_modell(variant: str = "klot"):
    """
    Modellens fält på klotet, samplat var tredje cell (30 m) i 2048² kring
    tangentpunkten. `klot` är 3c:s spektrum ur 0328; `0327` är fältet som det
    mättes i 0326–0327 (bandet till 5 km, beta 2,4 över 240 m, 1,4 under,
    med samma normering i bandet 200 m – 1 km som Hurstkurvan gav).
    """
    sys.path.insert(0, ".")
    from terrain import TerrainParams, hojd_klot
    from phenotype import LENGTH_UNIT_M
    if variant == "klot":
        tp = TerrainParams(seed=1, lambda_min=3.0, lambda_max=100_000.0, beta=1.4,
                           beta_kort=1.85, lambda_bryt=100.0, max_modes=8192,
                           sd_ref=0.443, latitud=60.0, longitud=15.0)
        text = ("fältet på klotet: 30 m – 1000 km, beta 1,4 över 1 km och 1,85 under, "
                "sd 4,4 m i 200 m – 1 km")
    else:
        tp = TerrainParams(seed=1, lambda_min=3.0, lambda_max=500.0, beta=2.4,
                           sd_ref=0.045, latitud=60.0, longitud=15.0)
        text = "som 0327: 30 m – 5 km, beta 2,4 över 240 m och 1,4 under"
    n = 2048
    steg = 3.0                                     # längdenheter (10 m) mellan punkterna
    yy, xx = np.mgrid[0:n, 0:n]
    x = (xx * steg).ravel().astype(np.float64) - n * steg / 2
    y = (yy * steg).ravel().astype(np.float64) - n * steg / 2
    t0 = time.time()
    z = hojd_klot(x, y, tp).reshape(n, n) * float(LENGTH_UNIT_M)
    t = time.time() - t0
    w = np.zeros(z.shape, dtype=np.uint8)
    d = steg * float(LENGTH_UNIT_M)
    r = matt(z, w, d, d)
    print(rad(f"modellen, {text}, {n}² à {d:.0f} m ({t:.0f} s)", r))
    with open(os.path.join(KATALOG, f"modell-{variant}.json"), "w") as f:
        json.dump(r, f)


def kor_hypsometri():
    """
    Jordens hypsografiska kurva ur ETOPO 2022 (60 bågsekunder, ytan med
    isarna), med cellernas area (∝ cos latitud) som vikt. Skriver
    `data/hypsometri-etopo2022.csv`: andel av ytan under höjden, höjden i m,
    vid 2 001 jämnt fördelade andelar. Det är tabellen skorpan avbildas på
    (`terrain.skorpans_hojd`).
    """
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    fil = os.path.join(KATALOG, "etopo", "ETOPO_2022_v1_60s_surface.tif")
    z = np.asarray(Image.open(fil), dtype=np.float32)
    ny, nx = z.shape
    lat = 90.0 - (np.arange(ny) + 0.5) * 180.0 / ny
    w_rad = np.cos(np.radians(lat))
    # Sortera höjderna och ackumulera arean.
    zs = z.ravel()
    w = np.repeat(w_rad, nx)
    ordn = np.argsort(zs, kind="stable")
    zs = zs[ordn].astype(np.float64)
    cw = np.cumsum(w[ordn])
    cw /= cw[-1]
    q = np.linspace(0.0, 1.0, 2001)
    zq = np.interp(q, cw, zs)
    zq[0], zq[-1] = zs[0], zs[-1]
    land = float(1.0 - np.interp(0.0, zs, cw))
    medel_land = float((zs[zs > 0] * np.diff(np.concatenate(([0.0], cw)))[zs > 0]).sum()
                       / max(1e-12, np.diff(np.concatenate(([0.0], cw)))[zs > 0].sum()))
    os.makedirs("data", exist_ok=True)
    with open(os.path.join("data", "hypsometri-etopo2022.csv"), "w") as f:
        f.write("# Jordens hypsografiska kurva ur ETOPO 2022, 60 bågsekunder, ytan med isarna\n"
                "# (NOAA NCEI; Eakins & Sharman 2012 för metoden, refs/eakins-2012.pdf).\n"
                "# Cellernas area ∝ cos(latitud). Skapad av topografi_analys.py hypsometri.\n"
                f"# {ny}x{nx} celler; land {land*100:.2f} % av ytan; landets medelhöjd {medel_land:.0f} m.\n"
                "# andel_under,hojd_m\n")
        for a, b in zip(q, zq):
            f.write(f"{a:.5f},{b:.1f}\n")
    print(f"ETOPO 2022 {ny}x{nx}: land {land*100:.2f} %, landets medelhöjd {medel_land:.0f} m, "
          f"median {np.interp(0.5, cw, zs):.0f} m; kvantiler 1/10/50/71/90/99 %: "
          + " ".join(f"{np.interp(p, cw, zs):.0f}" for p in (0.01, 0.1, 0.5, 0.71, 0.9, 0.99)))


if __name__ == "__main__":
    os.makedirs(KATALOG, exist_ok=True)
    vad = sys.argv[1] if len(sys.argv) > 1 else "typ"
    if vad == "typ":
        kor_typ()
    elif vad == "slump":
        kor_slump(int(sys.argv[2]) if len(sys.argv) > 2 else 40,
                  int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    elif vad == "hypsometri":
        kor_hypsometri()
    elif vad == "modell":
        kor_modell(sys.argv[2] if len(sys.argv) > 2 else "klot")
