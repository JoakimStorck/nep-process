"""
Jämvikten: drivarna per cell och utfallet, som träningsdata åt en modell
för jämvikten (docs/vaxternas-livscykel.md 10.4, TODO.md P1).

Starten ska räknas fram av en egen modell som skattar jämvikten per cell ur
cellens drivare, alltså det en plats får av ljus, vatten och kväve, med några
få parametrar gemensamma för alla celler och alla världar. Parametrarna lärs
ur tidigare körningars utfall. Den här modulen är första steget: ett
instrument som sparar drivarna och utfallet. Det läser bara simuleringen och
drar inga slumptal, så banan är bitidentisk.

Två delar:

  `drivare(world)` räknar ur världen, innan den körs, vad varje cell får.
      Markvattnet utan växter räknas genom att temperatur- och vattenpassen
      körs på en kopia av världen i `VATTEN_INLOPP_MAN` månader, med medlet
      över det sista året. Kopian har inga växter, så ingen transpiration,
      och simuleringens egen värld rörs inte.

  `JamviktsLogg` samlar cellernas tillstånd vid varje månadsskifte i ett
      slutfönster och sparar tidsmedlen med drivarna i en npz-fil. Utfallet
      är alltså ett årsmedel och ingen ögonblicksbild, så att årstiden inte
      blir brus i träningsdatat.

Utfallet sparas som träningsdata, aldrig som startvärde.

Tredje delen (0272): `skatta(drivare, parametrar)` ger väntevärdena per cell
ur de anpassade parametrarna i `jamvikt_parametrar.yaml`, och
`Population._seed_flora_jamvikt` drar starten slumpvis kring dem.
"""

from __future__ import annotations

import dataclasses
import math
import subprocess

import numpy as np

from phenotype import LENGTH_UNIT_M

# Hur länge vattnet körs in utan växter, och hur mycket av slutet som
# medelvärdesbildas. Två år räcker för markvattnets minne i dagens hydrologi;
# det är en mätparameter och inte modellens.
VATTEN_INLOPP_MAN = 24.0
VATTEN_MEDEL_MAN = 12.0


def drivare(world) -> dict:
    """Varje cells drivare, räknade ur världen innan den körs."""
    from klimat import par_dygn

    WP = world.WP
    g = world.grid
    nc = int(g.n_cells)
    dr = world.drainage
    dt = float(WP.dt)
    yl = float(WP.year_len) if float(WP.year_len) > 1e-9 else 12.0
    cell_m2 = float(LENGTH_UNIT_M) ** 2

    ut: dict = {}
    # Ljuset: PAR över ett år, MJ per m². Samma i varje cell i dag (latituden
    # är en skalär), men lagrad per cell så att modellen inte antar det.
    n_dygn = int(round(yl / _dygn()))
    par_ar = sum(par_dygn(float(WP.latitud), float(WP.kontinentalitet),
                          k * yl / n_dygn, yl) for k in range(n_dygn))
    ut["par_ar_MJ_m2"] = np.full(nc, par_ar, dtype=np.float64)

    # Terrängen.
    ut["hojd_m"] = np.asarray(world.elevation, dtype=np.float64) * float(LENGTH_UNIT_M) \
        if np.ndim(world.elevation) else np.zeros(nc)
    if dr is not None:
        ut["lutning"] = np.asarray(dr.slope, dtype=np.float64)
        ut["uppstrom_celler"] = np.asarray(dr.upslope, dtype=np.float64)
        ut["hav"] = np.asarray(dr.sea, dtype=bool)
        ut["sjo"] = np.asarray(dr.lake_id) >= 0
    else:
        ut["lutning"] = np.zeros(nc)
        ut["uppstrom_celler"] = np.ones(nc)
        ut["hav"] = np.zeros(nc, dtype=bool)
        ut["sjo"] = np.zeros(nc, dtype=bool)
    oro = getattr(world, "_oro", None)
    ut["orografi"] = np.asarray(oro, dtype=np.float64) if oro is not None else np.ones(nc)
    T_off = getattr(world, "_T_offset_arr", None)
    ut["T_avdrag"] = np.asarray(T_off, dtype=np.float64) if T_off is not None else np.zeros(nc)

    # Kvävet: tillförsel per cell och år, kg. Vittringen med sin vikt plus
    # kvävet ur luften på varje cell som inte är hav.
    w = getattr(world, "_weathering", None)
    vitt = float(WP.nutrient_input) * yl * (np.asarray(w, dtype=np.float64) if w is not None
                                            else np.ones(nc))
    luft = float(WP.kvave_ur_luften) * cell_m2 / 1000.0 * (~ut["hav"]).astype(np.float64)
    ut["kvave_vittring_kg_ar"] = vitt
    ut["kvave_luft_kg_ar"] = luft

    # Vattnet utan växter: temperatur- och vattenpassen på en kopia.
    ut["markvatten_utan_vaxter"] = _markvatten_utan_vaxter(world)
    return ut


def _dygn() -> float:
    from world import DYGN
    return float(DYGN)


def _markvatten_utan_vaxter(world) -> np.ndarray:
    """
    Markvattnets årsmedel när bara klimatet och terrängen verkar.

    En ny värld byggs ur samma parametrar. Den delar inget tillstånd med
    simuleringen (en kopia av hela världen går inte, eftersom världen bär
    krokar in i populationen). Terrängen och dräneringsnätet kopieras ur
    simuleringens värld i stället för att genereras om (0301); de är statiska,
    och en ny generering ur samma parametrar gav samma terräng.
    """
    from world import World
    w = World(dataclasses.replace(world.WP), terrang_fran=world)
    dt = float(w.WP.dt)
    n = int(round(VATTEN_INLOPP_MAN / dt))
    n_medel = int(round(VATTEN_MEDEL_MAN / dt))
    acc = np.zeros(int(w.grid.n_cells), dtype=np.float64)
    for k in range(n):
        w.temperature_pass()
        w.hydro_pass()
        w.t += dt
        if k >= n - n_medel:
            acc += np.asarray(w.soil_water, dtype=np.float64)
    return acc / max(1, n_medel)


class JamviktsLogg:
    """
    Tidsmedel av cellernas tillstånd i ett slutfönster, med drivarna.

    Skapas före första ticken, så att drivarna räknas ur världen som den var
    vid start. `efter_tick(pop)` anropas efter varje tick och samlar vid
    varje månadsskifte inom fönstret. `spara(sökväg)` skriver npz-filen.
    """

    def __init__(self, pop, slut_man: float, fonster_man: float = 12.0, meta: dict | None = None):
        self.drivare = drivare(pop.world)
        self.slut = float(slut_man)
        self.start = self.slut - float(fonster_man)
        self.meta = dict(meta or {})
        self.n = 0
        nc = int(pop.grid.n_cells)
        self.acc = {k: np.zeros(nc) for k in (
            "massa_kg", "plantor", "rotmassa_kg", "bladarea", "struktur_massa",
            "kvave_flora_kg", "forna_kg", "forna_struktur_massa", "fri_naring_kg",
            "markvatten")}
        self.massa_median = None
        self._nasta = math.floor(self.start) + 1.0

    def efter_tick(self, pop) -> None:
        t = float(pop.t)
        if t + 1e-9 < self._nasta or self._nasta > self.slut + 1e-9:
            return
        while self._nasta <= t + 1e-9:
            self._nasta += 1.0
        self._samla(pop)

    def _samla(self, pop) -> None:
        st = pop.store
        w = pop.world
        nc = int(pop.grid.n_cells)
        n = int(st.n)
        fl = np.flatnonzero(st.alive[:n] & (st.kind[:n] == 1))
        c = st.cell_idx[fl].astype(np.int64)
        ok = c >= 0
        c = c[ok]; fl = fl[ok]
        m = st.mass[fl].astype(np.float64)
        r = np.minimum(st.flora_root_mass[fl].astype(np.float64), m)
        s = np.clip(st.structure[fl].astype(np.float64), 0.0, 1.0)
        D = st.flora_leaf_deficit[fl].astype(np.float64)
        sla = float(w.WP.leaf_area_per_kg); BK = float(w.WP.B_K)
        blad = np.maximum(0.0, sla * (m - r) * (1.0 - s) / BK - sla * D / BK)
        nk = m * (s * _NS() + (1.0 - s) * _NL())      # som phenotype.nutrient_content
        b = lambda v: np.bincount(c, weights=v, minlength=nc)[:nc]
        A = self.acc
        A["massa_kg"] += b(m)
        A["plantor"] += np.bincount(c, minlength=nc)[:nc]
        A["rotmassa_kg"] += b(r)
        A["bladarea"] += b(blad)
        A["struktur_massa"] += b(s * m)
        A["kvave_flora_kg"] += b(nk)
        det = np.asarray(w.detritus, dtype=np.float64)
        A["forna_kg"] += det
        A["forna_struktur_massa"] += det * np.asarray(w.detritus_structure, dtype=np.float64)
        A["fri_naring_kg"] += np.asarray(w.nutrient, dtype=np.float64)
        A["markvatten"] += np.asarray(w.soil_water, dtype=np.float64)
        self.n += 1
        # Plantornas storlek i den sista bilden: median per cell.
        if m.size:
            o = np.lexsort((m, c))
            cs, ms = c[o], m[o]
            grans = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
            antal = np.diff(np.r_[grans, cs.size])
            med = np.full(nc, np.nan)
            med[cs[grans]] = ms[grans + antal // 2]
            self.massa_median = med

    def spara(self, sokvag: str) -> None:
        if self.n == 0:
            print(f"[jämvikt] inget samlat (fönster {self.start:g}–{self.slut:g} mån); ingen fil",
                  flush=True)
            return
        ut = {f"utfall_{k}": v / self.n for k, v in self.acc.items()}
        ut.update({f"drivare_{k}": v for k, v in self.drivare.items()})
        if self.massa_median is not None:
            ut["utfall_massa_median_kg"] = self.massa_median
        try:
            rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                 text=True, timeout=5).stdout.strip()
        except Exception:
            rev = ""
        meta = dict(self.meta, fonster=[self.start, self.slut], prov=self.n, git=rev)
        ut["meta"] = np.array(repr(meta))
        np.savez_compressed(sokvag, **ut)
        print(f"[jämvikt] {sokvag}: {self.n} månadsprov, fönster {self.start:g}–{self.slut:g} mån",
              flush=True)


def _NL() -> float:
    from phenotype import NUTRIENT_PER_KG_LABILE
    return float(NUTRIENT_PER_KG_LABILE)


def _NS() -> float:
    from phenotype import NUTRIENT_PER_KG_STRUCT
    return float(NUTRIENT_PER_KG_STRUCT)


# ---------------------------------------------------------------------------
# Skattningen (0272)
# ---------------------------------------------------------------------------

PARAMETRAR_FIL = "jamvikt_parametrar.yaml"


def las_parametrar(sokvag: str | None = None) -> dict:
    """Läs de anpassade parametrarna (jamvikt_parametrar.yaml vid repots rot)."""
    import os
    import yaml
    if sokvag is None:
        sokvag = os.path.join(os.path.dirname(os.path.abspath(__file__)), PARAMETRAR_FIL)
    with open(sokvag, encoding="utf-8") as f:
        return yaml.safe_load(f)


def skatta(dv: dict, par: dict) -> dict:
    """
    Väntevärdena per cell ur drivarna. Celler som är hav eller sjö får inga
    plantor; deras förråd lämnas åt världens startvärden (`land` är masken).
    """
    # Parametrarna kan vara anpassade i en äldre vattenenhet; `W_mm_per_enhet`
    # räknar om markvattnet i mm (0275) till den.
    W = np.asarray(dv["markvatten_utan_vaxter"], dtype=np.float64) / float(par.get("W_mm_per_enhet", 1.0))
    land = ~np.asarray(dv["hav"], bool) & ~np.asarray(dv["sjo"], bool)
    lo, hi = (float(x) for x in par.get("W_intervall", [-np.inf, np.inf]))
    utanfor = float(np.mean((W[land] < lo) | (W[land] > hi))) if land.any() else 0.0
    if utanfor > 0.05:
        print(f"[jämvikt] VARNING: {100 * utanfor:.0f} % av landcellerna har W utanför "
              f"träningens {lo:g}–{hi:g} (median {np.median(W[land]):.3f}); skattningen "
              f"klämmer W och gäller inte för den här världen", flush=True)
    W = np.clip(W, lo, hi)
    pm = par["massa"]
    massa = float(pm["a"]) * np.maximum(W - float(pm["w_c"]), 0.0) ** float(pm["b"])
    pp = par["plantor"]
    plantor = np.maximum(0.0, float(pp["c1"]) * W + float(pp["c0"]))
    pn = par["fri_naring"]
    fri = np.maximum(0.0, float(pn["p2"]) * W * W + float(pn["p1"]) * W + float(pn["p0"]))
    pf = par["forna"]
    forna = np.maximum(0.0, float(pf["f1"]) * W + float(pf["f0"]))
    return dict(land=land, massa=np.where(land, massa, 0.0), plantor=np.where(land, plantor, 0.0),
                fri_naring=fri, forna=forna, forna_struktur=float(pf["struktur"]),
                plantmassa_kvantiler=np.asarray(par["plantmassa_kvantiler"], dtype=np.float64))
