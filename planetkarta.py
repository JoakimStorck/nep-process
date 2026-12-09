"""
Planetens karta för bilden: hela klotets höjd och klimat i ett rutnät efter latitud
och longitud (`docs/bilden.md` 19, 0526). Verktyg för visningen, inte en del av
körningen. Simuleringen läser ingenting härifrån, och inget här ändrar det den läser.

**Höjden** är skorpans (`terrain.skorpans_hojd`), i meter, i rutans mittpunkt. Det
fraktala fältet tas inte med. På kartans skala, 20 km per ruta vid 1 024 rader, ger
det meter (samma skäl som i `klimat_gcm.karta`), och det är regionens terräng, inte
planetens.

**Klimatet** är det som en region på platsen skulle få:
`klimat_planet.klimat_for_plats` anropas i varje T21-nod. Årsregnet är före orografin,
och temperaturen är årsmedlet vid havsnivå. Rättelsen är anpassad på jordens land.
Över havet är talen GCM:ens med landets rättelse och visas inte som data. Mellan
noderna interpoleras de rättade talen linjärt. Platsens egen väg är den omvända
ordningen: först interpoleras prediktorerna, sedan rättas de. Skillnaden är bara
visningens, och en plats läses alltid ur `klimat_for_plats`.

    python planetkarta.py scenarios/oppen6.yaml [--rader 512]   # en sammanfattning

`webbpaket` packar kartan för webbklienten (`/planet.bin`, `web/js/planet.js`), och
bokens kartfigurer läser `hojdkarta` och `klimatkarta` direkt.
"""

from __future__ import annotations

import json
import math
import struct

import numpy as np


def rutnat(rader: int) -> tuple[np.ndarray, np.ndarray]:
    """Rutornas mittpunkter i grader: latituden fallande från norr, longituden
    stigande österut från 0. Rutorna är lika stora i grader, `2 · rader` kolumner."""
    lat = 90.0 - (np.arange(rader) + 0.5) * 180.0 / rader
    lon = (np.arange(2 * rader) + 0.5) * 180.0 / rader
    return lat, lon


def hojdkarta(tp, rader: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lat, lon, höjd i m) för skorpan; höjden float32 (rader, 2 · rader)."""
    import terrain
    lat, lon = rutnat(rader)
    LA, LO = np.meshgrid(np.radians(lat), np.radians(lon), indexing="ij")
    R = terrain.KLOTETS_RADIE
    z = terrain.skorpans_hojd((R * np.cos(LA) * np.cos(LO)).ravel(),
                              (R * np.cos(LA) * np.sin(LO)).ravel(),
                              (R * np.sin(LA)).ravel(), tp) * 10.0   # längdenheter om 10 m
    return lat, lon, z.reshape(LA.shape).astype(np.float32)


def klimatkarta(tp) -> dict:
    """
    Det rättade klimatet i T21-noderna, för en region i varje nod:
    `regn_mm_ar` (före orografin), `t_hav_c` (årsmedel vid havsnivå),
    `t_amp_c` (halva skillnaden mellan varmaste och kallaste månad),
    `regnets_topp` (månaden med störst andel, 0–11), samt `lat` (Gauss, fallande),
    `lon` och GCM:ens `land`.
    """
    import klimat_planet
    d = klimat_planet.las(tp)
    lat, lon = d["lat"], d["lon"]
    form = (lat.shape[0], lon.shape[0])
    regn = np.empty(form)
    t = np.empty(form)
    amp = np.empty(form)
    topp = np.empty(form)
    for i, la in enumerate(lat):
        for j, lo in enumerate(lon):
            k = klimat_planet.klimat_for_plats(tp, float(la), float(lo))
            tm = np.asarray(k["temperatur_manad"])
            regn[i, j] = k["nederbord_mm_ar"]
            t[i, j] = float(tm.mean())
            amp[i, j] = 0.5 * float(tm.max() - tm.min())
            topp[i, j] = float(np.argmax(k["nederbord_manadsandel"]))
    return {"lat": lat, "lon": lon, "land": d["land"], "regn_mm_ar": regn,
            "t_hav_c": t, "t_amp_c": amp, "regnets_topp": topp}


def till_rutnat(falt: np.ndarray, lat_g: np.ndarray, lon_g: np.ndarray,
                lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """
    Ett fält i noderna (`lat_g` fallande, `lon_g` jämnt från 0) linjärt till
    punkterna `lat` × `lon`. Periodiskt i longitud; utanför den nordligaste och
    sydligaste noden hålls värdet.
    """
    nlon = lon_g.shape[0]
    d = 360.0 / nlon
    x = ((np.asarray(lon) - lon_g[0]) % 360.0) / d
    j0 = np.floor(x).astype(np.int64) % nlon
    fx = x - np.floor(x)
    j1 = (j0 + 1) % nlon
    rad = (1.0 - fx)[None, :] * falt[:, j0] + fx[None, :] * falt[:, j1]
    # np.interp vill ha stigande x: vänd de fallande latituderna.
    ut = np.empty((len(lat), len(lon)))
    for k in range(len(lon)):
        ut[:, k] = np.interp(lat, lat_g[::-1], rad[::-1, k])
    return ut


def webbpaket(tp, latitud: float, longitud: float, rader: int = 1024,
              klimatrader: int = 64) -> bytes:
    """
    Kartan för webbklienten. Formatet: fyra byte med huvudets längd (little
    endian), huvudet som JSON, utfyllnad till en multipel av fyra, och sedan
    arrayerna i huvudets ordning. Höjden är int16 i meter, klimatets fält
    float32 i ett likformigt rutnät med `klimatrader` rader.
    """
    lat, lon, z = hojdkarta(tp, rader)
    k = klimatkarta(tp)
    klat, klon = rutnat(klimatrader)
    regn = till_rutnat(k["regn_mm_ar"], k["lat"], k["lon"], klat, klon)
    temp = till_rutnat(k["t_hav_c"], k["lat"], k["lon"], klat, klon)
    arrayer = [
        ("hojd_m", np.clip(np.rint(z), -32768, 32767).astype("<i2")),
        ("regn_mm_ar", regn.astype("<f4")),
        ("t_hav_c", temp.astype("<f4")),
    ]
    huvud = {
        "frö": int(tp.seed),
        "radie_km": 6371.0,
        "region": {"latitud": float(latitud), "longitud": float(longitud)},
        "lapse_c_per_m": 6.5e-3,
        "kalla": "skorpan (terrain.skorpans_hojd); klimatet ur klimat_planet.klimat_for_plats i T21-noderna",
        "arrayer": [],
    }
    off = 0
    for namn, a in arrayer:
        huvud["arrayer"].append({"namn": namn, "dtype": a.dtype.str, "form": list(a.shape),
                                 "offset": off})
        off += a.nbytes
    hj = json.dumps(huvud, ensure_ascii=False).encode("utf-8")
    hj += b" " * ((-(4 + len(hj))) % 4)
    return struct.pack("<I", len(hj)) + hj + b"".join(a.tobytes() for _, a in arrayer)


def _main() -> None:
    import argparse
    import time
    from scenario import Scenario
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario")
    ap.add_argument("--rader", type=int, default=512)
    a = ap.parse_args()
    sc = Scenario.load(a.scenario)
    t0 = time.perf_counter()
    lat, lon, z = hojdkarta(sc.terrain, a.rader)
    w = np.cos(np.radians(lat))[:, None] * np.ones_like(z)
    print(f"höjden {z.shape}: land {100 * float((w * (z > 0)).sum() / w.sum()):.1f} % av ytan, "
          f"{z.min():.0f}..{z.max():.0f} m, {time.perf_counter() - t0:.1f} s")
    t0 = time.perf_counter()
    k = klimatkarta(sc.terrain)
    print(f"klimatet i {k['regn_mm_ar'].shape} noder: {time.perf_counter() - t0:.1f} s")
    print(f"regionen {sc.varld.latitud:.1f}° {sc.varld.longitud:.1f}°")


if __name__ == "__main__":
    _main()
