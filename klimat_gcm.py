"""
Planetens klimat ur en GCM, räknat en gång per frö (`docs/geologin-och-vattnet.md` 3.1,
0522). Verktyg, inte en del av körningen: simuleringen läser bara filen det skriver
(`klimat_planet.las`).

    python klimat_gcm.py scenarios/oppen6.yaml [--ncpu 8] [--arbete runs/klimat-gcm]

1. **Kartan.** Planetens land och höjd på GCM:ens rutnät (T21, 32 Gauss-latituder ×
   64 longituder), ur skorpan (`terrain.skorpans_hojd`) för scenariots frö. Varje
   ruta provas i 8 × 8 delpunkter, likformigt i sin(latitud) och longitud. Rutan är
   land om mer än hälften av punkterna är det, och geopotentialen är g gånger
   medelhöjden över rutans land. Det fraktala fältet tas inte med, eftersom det ger
   meter på 600 km.
2. **GCM:en.** ExoPlaSim (Paradise m.fl. 2022, `refs/paradise-2022.pdf`) med bara
   land och höjd. ExoPlaSim tar då bort jordens övriga randfält. Slabhavet är 50 m
   utan flödeskorrektion, och körningen går 60 år. ExoPlaSim ligger i en egen venv
   (miljövariabeln `NEP_GCM_PYTHON`, förval `runs/p14-gcm/venv/bin/python`) och
   kräver gfortran och OpenMPI. En körning tar omkring 35 minuter på 8 trådar.
3. **Klimatologin.** GCM:ens år är 12 × 30 dygn mot banans 365,25, så månaderna
   glider omkring 5 dygn per år mot kalendern. Varje år fasas mot sin egen
   deklination (FAO-56 ekv. 24, `refs/allen-1998.pdf`) och interpoleras periodiskt
   till kalendermånadernas mitt. Därefter medlas år 40–59. Filen sparar fälten som
   `klimat_planet` läser: nederbörden (mm per månad), temperaturen vid GCM:ens yta
   (°C), den relativa fuktigheten på nedersta nivån (%), GCM:ens ythöjd (m) och
   landmasken, plus nyckeln.

Det interna läget `--gcm ARBETE AR NCPU` körs av GCM:ens venv och importerar bara
exoplasim.
"""

from __future__ import annotations

import glob
import json
import math
import os
import subprocess
import sys

import numpy as np

ROT = os.path.dirname(os.path.abspath(__file__))
NLAT, NLON = 32, 64


def _gcm_lage(arbete: str, ar: int, ncpu: int) -> None:
    """Körs i GCM:ens venv: ExoPlaSim med kartan i `arbete`."""
    import exoplasim as exo
    m = exo.Model(resolution="T21", layers=10, ncpus=ncpu, precision=8,
                  workdir=os.path.join(arbete, "gcm"), modelname="gcm", outputtype=".npz")
    m.configure(landmap=os.path.join(arbete, "karta_surf_0172.sra"),
                topomap=os.path.join(arbete, "karta_surf_0129.sra"), mldepth=50.0)
    m.run(years=ar, crashifbroken=True)
    m.finalize(os.path.join(arbete, "ut"), allyears=True, keeprestarts=False)


def _skriv_sra(namn: str, kod: int, falt: np.ndarray) -> None:
    """PlaSims textformat: ett huvud om åtta heltal, sedan åtta tal per rad
    (som `exoplasim.randomcontinents.writeSRA`)."""
    huvud = "".join(" %11d" % h for h in [kod, 0, 20170927, 0, NLON, NLAT, 0, 0])
    rader = falt.reshape((NLAT * NLON // 8, 8))
    with open(f"{namn}_surf_{kod:04d}.sra", "w") as fh:
        fh.write(huvud + "\n" + "\n".join("".join(" %9.3f" % v for v in r) for r in rader) + "\n")


def gauss_latituder() -> np.ndarray:
    """T21:s 32 Gauss-latituder i grader, nord till syd."""
    x, _ = np.polynomial.legendre.leggauss(NLAT)
    return np.degrees(np.arcsin(x))[::-1].copy()


def karta(tp, n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Landmask (0/1) och medelhöjd över land (m) per T21-ruta ur skorpan."""
    import terrain
    lat = gauss_latituder()
    lon = np.arange(NLON) * 360.0 / NLON
    latb = np.r_[90.0, 0.5 * (lat[:-1] + lat[1:]), -90.0]
    R = terrain.KLOTETS_RADIE
    land = np.zeros((NLAT, NLON))
    hojd = np.zeros((NLAT, NLON))
    for i in range(NLAT):
        s = np.linspace(math.sin(math.radians(latb[i + 1])), math.sin(math.radians(latb[i])), n + 1)
        sl = np.degrees(np.arcsin(0.5 * (s[:-1] + s[1:])))
        for j in range(NLON):
            lo = lon[j] - 180.0 / NLON + (360.0 / NLON) * (np.arange(n) + 0.5) / n
            LA, LO = np.meshgrid(sl, lo, indexing="ij")
            f, l = np.radians(LA.ravel()), np.radians(LO.ravel())
            z = terrain.skorpans_hojd(R * np.cos(f) * np.cos(l), R * np.cos(f) * np.sin(l),
                                      R * np.sin(f), tp) * 10.0   # längdenheter om 10 m
            land[i, j] = 1.0 if np.mean(z > 0.0) > 0.5 else 0.0
            hojd[i, j] = float(z[z > 0.0].mean()) if (z > 0.0).any() else 0.0
    return land, hojd


def _fao_deklination(J):
    return np.degrees(0.409 * np.sin(2.0 * np.pi * np.asarray(J) / 365.0 - 1.39))


_MANADENS_DYGN = np.array([31.0, 28.25, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0])
_KALENDERMITT = np.cumsum(_MANADENS_DYGN) - _MANADENS_DYGN / 2.0


def _fas(zdec: np.ndarray) -> float:
    """Kalenderdagen då GCM-årets första månad börjar, ur dess deklination."""
    kand = np.arange(0.0, 365.0, 0.25)
    m = 15.0 + 30.4167 * np.arange(12)
    fel = [float(((_fao_deklination(s + m) - zdec) ** 2).sum()) for s in kand]
    return float(kand[int(np.argmin(fel))])


def _till_kalender(X: np.ndarray, s0: float) -> np.ndarray:
    """GCM-årets tolv månader (första dimensionen) till kalendermånadernas mitt."""
    gdag = (s0 + 15.0 + 30.4167 * np.arange(12)) % 365.0
    o = np.argsort(gdag)
    g = gdag[o]
    Xo = X[o]
    gg = np.r_[g[-1] - 365.0, g, g[0] + 365.0]
    XX = np.concatenate([Xo[-1:], Xo, Xo[:1]])
    ut = np.empty((12,) + X.shape[1:])
    for m, dg in enumerate(_KALENDERMITT):
        k = int(np.searchsorted(gg, dg))
        w = (dg - gg[k - 1]) / (gg[k] - gg[k - 1])
        ut[m] = (1.0 - w) * XX[k - 1] + w * XX[k]
    return ut


def klimatologi(filer: list[str]) -> dict:
    """Kalendermånadernas medel över årsfilerna, varje år fasat för sig."""
    s = {}
    for f in filer:
        d = np.load(f)
        s0 = _fas(d["zdec"])
        falt = {
            "pr_mm": d["pr"] * 1000.0 * 86400.0,          # m/s -> mm/dygn; månaden nedan
            "tas_c": d["tas"] - 273.15,
            "hur_procent": d["hur"][:, -1],
        }
        for k, v in falt.items():
            s[k] = s.get(k, 0.0) + _till_kalender(np.asarray(v, dtype=np.float64), s0)
    n = len(filer)
    ut = {k: v / n for k, v in s.items()}
    ut["pr_mm"] = ut["pr_mm"] * _MANADENS_DYGN[:, None, None]
    d = np.load(filer[-1])
    ut["hojd_m"] = np.asarray(d["sg"][0], dtype=np.float64) / 9.80665
    ut["land"] = np.asarray(d["lsm"][0], dtype=np.float64)
    ut["lat"] = np.asarray(d["lat"], dtype=np.float64)
    ut["lon"] = np.asarray(d["lon"], dtype=np.float64)
    return ut


def main(argv: list[str]) -> None:
    if argv and argv[0] == "--gcm":
        _gcm_lage(argv[1], int(argv[2]), int(argv[3]))
        return
    import argparse
    sys.path.insert(0, ROT)
    import klimat_planet
    from scenario import Scenario
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario")
    ap.add_argument("--ncpu", type=int, default=8)
    ap.add_argument("--arbete", default=os.path.join(ROT, "runs", "klimat-gcm"))
    a = ap.parse_args(argv)
    tp = Scenario.load(a.scenario).terrain
    ut_fil = klimat_planet.filnamn(tp)
    arbete = os.path.join(a.arbete, os.path.basename(ut_fil)[:-4])
    os.makedirs(arbete, exist_ok=True)
    land, hojd = karta(tp)
    _skriv_sra(os.path.join(arbete, "karta"), 172, land)
    _skriv_sra(os.path.join(arbete, "karta"), 129, np.where(land > 0, 9.80665 * np.maximum(hojd, 0.0), 0.0))
    gcm_py = os.environ.get("NEP_GCM_PYTHON", os.path.join(ROT, "runs", "p14-gcm", "venv", "bin", "python"))
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(gcm_py) + os.pathsep + env.get("PATH", "")
    ar = int(klimat_planet.GCM["ar"])
    print(f"GCM: {ar} år på {a.ncpu} trådar i {arbete}", flush=True)
    subprocess.run([gcm_py, os.path.abspath(__file__), "--gcm", arbete, str(ar), str(a.ncpu)],
                   env=env, check=True, cwd=arbete)
    filer = sorted(f for f in glob.glob(os.path.join(arbete, "ut", "gcm", "MOST.*.npz"))
                   if "metadata" not in f and "SNAP" not in f)
    a0, a1 = klimat_planet.GCM["medel_ar"]
    if len(filer) < a1 + 1:
        raise RuntimeError(f"GCM:en gav {len(filer)} år, behöver {a1 + 1}")
    k = klimatologi(filer[a0:a1 + 1])
    os.makedirs(os.path.dirname(ut_fil), exist_ok=True)
    np.savez_compressed(ut_fil, nyckel=json.dumps(klimat_planet.nyckel(tp), sort_keys=True),
                        **{n: (v.astype(np.float32) if n not in ("lat", "lon") else v) for n, v in k.items()})
    print(f"skrev {ut_fil}")


if __name__ == "__main__":
    main(sys.argv[1:])
