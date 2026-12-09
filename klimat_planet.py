"""
Klimatet ur planetens egen geografi (`docs/geologin-och-vattnet.md` 3.1, 0520–0522).

**Det här är fysiklager, inte världslager.** Modulen äger inget tillstånd. Den läser
planetens klimatologi, som en GCM räknat en gång för fröet (`klimat_gcm.py`), och
ger världens klimattal för en position på planeten: regnets årssumma och årstid,
regndagarna per månad, fuktigheten per månad, temperaturen per månad vid havsnivå
och kontinentaliteten. Världen tillämpar dem en gång vid tillkomsten.

**Varför en GCM.** Temperaturen följer platsen: latituden ensam förklarar 87 % av
årsmedlet på en kontinent som anpassningen inte sett. Regnet gör det inte. Nio
lokala faktorer ur landmask och höjd ger negativt R² för regnets årssumma, årstid
och regndagar när en kontinent hålls utanför (0520). Regnet följer cirkulationen,
och den beror på hela planetens land och hav. ExoPlaSim vid T21 med bara jordens
mask och höjd ger log årsregn r 0,71 och regnets månadsprofil median r 0,74 mot
CRU (0520; `rapporter/2026-12-09-klimatet-ur-planeten.md`).

**Vad som är kalibrerat.** GCM:ens nivåer är fel (tropikerna för torra,
mellanbredderna för våta, temperaturen 3 °C för kall och amplituden 4 °C för
stor). Rättelsen nedan är **linjära samband från GCM:ens egen utdata till CRU CL 2.0**
(New m.fl. 2002, `refs/new-2002.pdf`). De är anpassade på jordens 498 landrutor i
T21, ExoPlaSim 3.4.2 med bara mask och höjd, år 40–59 (`runs/p14-gcm/rattelse.py`,
0521). Rättelsen läser modellens tillstånd, inte jordens geografi. Prövad med en
kontinent i taget utanför ger den:

- temperaturen per månad R² 0,94,
- log årsregn 0,58,
- log månadsregn 0,40,
- fuktigheten 0,26.

Det är regressioner, inte fysik.

**Vad som inte kommer härifrån.**

- Dygnsspannet och solskenskvoten ger R² 0,02 respektive 0,18 ur GCM:en. De räknas
  i stället av `klimat.py` ur latituden och kontinentaliteten, och
  kontinentaliteten härleds här ur GCM:ens rättade amplitud (0521).
- Vinden ger R² −0,14 och står kvar som världens förval.
- Regndagarna tas inte ur GCM:ens dygn, eftersom GCM:er regnar lätt för ofta (Sun
  m.fl. 2006, `refs/sun-2006.pdf`, s. 916). De räknas ur månadssumman med ett
  samband ur CRU.

**Från rutnätet till regionen.** Bilinjär interpolation i latitud och longitud mellan
T21-rutornas mitt (beslut 9 december). Regionen är km till tiotals km och rutan
omkring 600 km. Interpolationen sker i rättelsens prediktorer (log regn,
temperatur), och rättelsen tillämpas efteråt.
"""

from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

import klimat

KLIMAT_KATALOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "klimat")

# GCM:ens uppställning. Ingår i nyckeln: en annan uppställning är ett annat klimat.
GCM = {
    "modell": "ExoPlaSim 3.4.2",
    "upplosning": "T21",
    "lager": 10,
    "blandskikt_m": 50.0,
    "flodeskorrektion": False,
    "ar": 60,
    "medel_ar": [40, 59],
    "axellutning_grader": 23.441,   # ExoPlaSims förval, jordens
    "solkonstant_w_m2": 1367.0,
}

# Temperaturens höjdgradient vid reduktion till havsnivå, °C per m. Samma 6,5 °C/km
# som världens `lapse_rate` och anpassningen i `klimat.py`.
LAPSE_C_PER_M = 6.5e-3
TYNGD = 9.80665

# --- Rättelsen: kalibrerad mot CRU CL 2.0 via ExoPlaSim T21 (jorden, mask och höjd,
# år 40–59), runs/p14-gcm/rattelse.py, 0521. Avrundad till fem decimaler. ---
# Årsmedeltemperatur vid havsnivå: T = a + b · T_GCM (båda reducerade med 6,5 °C/km).
_T_MEDEL = (5.85754, 0.75619)
# Årsamplitud, halva skillnaden mellan varmaste och kallaste månad: A = a + b · A_GCM.
_T_AMP = (1.59058, 0.66346)
# Årsregn: log(P + 10) = a + b · log(P_GCM + 10) + c · T_GCM (T vid GCM:ens yta).
_P_AR = (2.51771, 0.58472, 0.01636)
# Månadsregn: log(P + 3) = a + b · log(P_GCM + 3). Ger bara årstiden; summan är årets.
_P_MANAD = (1.55137, 0.57155)
# Relativ fuktighet, %: RF = a + b · RF_GCM (modellens nedersta nivå, σ 0,983).
_RF = (41.10118, 0.42892)
# Regndagar ur månadssumman, CRU CL 2.0 `rd0` mot `pre` i 10′-rutnätet (0521):
# log((rd + 0,5) / n) = a + b · log(P + 1), n månadens dygn, P månadens mm.
_REGNDAGAR = (-3.12319, 0.52026)

# Kalendermånadernas längd i dygn; februari bär skottdygnets kvarts.
MANADENS_DYGN = (31.0, 28.25, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0)

# Kontinentaliteten inverteras ur amplituden, A = (A0 + A1 · k) · sin|φ|. Nära
# ekvatorn bär amplituden ingen information om k. Latituden hålls därför vid 15°,
# samma gräns som solskenets och dygnsspannets anpassningar i `klimat.py` håller
# sin latitud vid, eftersom det är dem k driver.
_K_LATITUD_MIN = 15.0


def nyckel(tp) -> dict:
    """Allt som formar planetens klimat: skorpans fält, hypsometrin och GCM:en."""
    import terrain
    with open(terrain.HYPSOMETRI_FIL, "rb") as fh:
        hyps = hashlib.sha256(fh.read()).hexdigest()[:16]
    return {
        "seed": int(tp.seed),
        "skorpa_lam_min": float(tp.skorpa_lam_min),
        "skorpa_lam_max": float(tp.skorpa_lam_max),
        "skorpa_beta": float(tp.skorpa_beta),
        "skorpa_moder": int(tp.skorpa_moder),
        "skorpa_prov": int(tp.skorpa_prov),
        "hypsometri_sha256": hyps,
        "gcm": GCM,
    }


def filnamn(tp) -> str:
    """Klimatfilen för planeten, namngiven efter fröet och nyckelns hash."""
    n = nyckel(tp)
    h = hashlib.sha256(json.dumps(n, sort_keys=True).encode()).hexdigest()[:12]
    return os.path.join(KLIMAT_KATALOG, f"planet-fro{int(tp.seed)}-{h}.npz")


def las(tp) -> dict:
    """Planetens klimatologi. Saknas filen är körningen ogiltig (geologin 3.1)."""
    fil = filnamn(tp)
    if not os.path.exists(fil):
        raise FileNotFoundError(
            f"planetens klimat saknas: {fil}. Räkna det med "
            f"`python klimat_gcm.py <scenario.yaml>` (geologin 3.1).")
    d = np.load(fil)
    lagrad = json.loads(str(d["nyckel"]))
    if lagrad != json.loads(json.dumps(nyckel(tp), sort_keys=True)):
        raise ValueError(f"klimatfilen {fil} hör till en annan planet eller GCM")
    return {k: np.asarray(d[k], dtype=np.float64) for k in d.files if k != "nyckel"}


def _bilinjar(falt: np.ndarray, lat_g: np.ndarray, lon_g: np.ndarray,
              latitud: float, longitud: float) -> np.ndarray:
    """
    Bilinjär interpolation av `falt` (..., nlat, nlon) till en punkt. Latituderna är
    fallande (Gauss, nord till syd) och longituderna jämnt fördelade från 0. Utanför
    den nordligaste och sydligaste raden hålls värdet vid raden.
    """
    la = float(latitud)
    lo = float(longitud) % 360.0
    nlon = lon_g.shape[0]
    dlon = 360.0 / nlon
    j0 = int(math.floor((lo - float(lon_g[0])) / dlon)) % nlon
    j1 = (j0 + 1) % nlon
    fx = ((lo - float(lon_g[j0])) % 360.0) / dlon
    if la >= float(lat_g[0]):
        i0 = i1 = 0
        fy = 0.0
    elif la <= float(lat_g[-1]):
        i0 = i1 = lat_g.shape[0] - 1
        fy = 0.0
    else:
        i0 = int(np.searchsorted(-lat_g, -la) - 1)
        i1 = i0 + 1
        fy = (float(lat_g[i0]) - la) / (float(lat_g[i0]) - float(lat_g[i1]))
    v0 = (1.0 - fx) * falt[..., i0, j0] + fx * falt[..., i0, j1]
    v1 = (1.0 - fx) * falt[..., i1, j0] + fx * falt[..., i1, j1]
    return (1.0 - fy) * v0 + fy * v1


def kontinentalitet_ur_amplitud(latitud: float, amplitud: float) -> float:
    """`klimat.arsamplitud` inverterad: k ur årsamplituden (°C), klämd till 0–1."""
    s = math.sin(math.radians(max(abs(float(latitud)), _K_LATITUD_MIN)))
    k = (float(amplitud) / s - klimat._T_AMP_A0) / klimat._T_AMP_A1
    return min(1.0, max(0.0, k))


def klimat_for_plats(tp, latitud: float, longitud: float) -> dict:
    """
    Världens klimattal på positionen (grader) ur planetens klimatologi och rättelsen.
    Nycklarna är `WorldParams`-fält:

    - `nederbord_mm_ar`: mm per år, före orografi;
    - `nederbord_manadsandel`: tolv andelar, medel 1;
    - `regndagar_manad`: regndagar per kalendermånad;
    - `luftfuktighet_manad`: %, per månad;
    - `temperatur_manad`: °C vid havsnivå, per månad;
    - `kontinentalitet`: härledd ur amplituden, inte fri.
    """
    d = las(tp)
    lat_g, lon_g = d["lat"], d["lon"]
    z = np.maximum(d["hojd_m"], 0.0)
    def ip(f):
        return np.asarray(_bilinjar(f, lat_g, lon_g, latitud, longitud), dtype=np.float64)
    # Prediktorerna interpoleras; rättelsen tillämpas efteråt.
    log_p_m = ip(np.log(d["pr_mm"] + 3.0))                       # (12,)
    log_p_ar = float(ip(np.log(d["pr_mm"].sum(axis=0) + 10.0)))
    t_yta = ip(d["tas_c"])                                       # vid GCM:ens yta
    t_hav = ip(d["tas_c"] + LAPSE_C_PER_M * z[None])             # reducerad till havsnivå
    rf = ip(d["hur_procent"])

    p_ar = math.exp(_P_AR[0] + _P_AR[1] * log_p_ar + _P_AR[2] * float(t_yta.mean())) - 10.0
    p_ar = max(0.0, p_ar)
    p_m = np.maximum(np.exp(_P_MANAD[0] + _P_MANAD[1] * log_p_m) - 3.0, 0.0)
    andel = p_m / p_m.mean() if p_m.mean() > 0.0 else np.ones(12)
    n = np.asarray(MANADENS_DYGN)
    p_manad_mm = p_ar * p_m / p_m.sum() if p_m.sum() > 0.0 else p_ar * n / n.sum()
    rd = n * np.clip(np.exp(_REGNDAGAR[0] + _REGNDAGAR[1] * np.log(p_manad_mm + 1.0)) - 0.5 / n,
                     0.0, 1.0)

    a_gcm = 0.5 * (float(t_hav.max()) - float(t_hav.min()))
    t_medel = _T_MEDEL[0] + _T_MEDEL[1] * float(t_hav.mean())
    t_amp = _T_AMP[0] + _T_AMP[1] * a_gcm
    if a_gcm > 1e-9:
        t_m = t_medel + (t_hav - float(t_hav.mean())) / a_gcm * t_amp
    else:
        t_m = np.full(12, t_medel)
    rf_m = np.clip(_RF[0] + _RF[1] * rf, 0.0, 100.0)

    return {
        "nederbord_mm_ar": float(p_ar),
        "nederbord_manadsandel": tuple(float(x) for x in andel),
        "regndagar_manad": tuple(float(x) for x in rd),
        "luftfuktighet_manad": tuple(float(x) for x in rf_m),
        "temperatur_manad": tuple(float(x) for x in t_m),
        "kontinentalitet": kontinentalitet_ur_amplitud(latitud, t_amp),
    }
