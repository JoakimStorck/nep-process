"""
Florans tillväxtpass som kompilerad kärna.

Passet är över hälften av takten vid flora i storleksordningen 300 000
individer, och profileringen i 0113 visade att den tiden ligger i passets egen
aritmetik snarare än i minnestrafiken: ett float32-experiment som halverade
varje temporär gav bara sex procent. Kvar stod alltså själva räknandet, och det
räknas elementvis över tolv numpy-uttryck som var för sig läser och skriver
hela floravektorn.

Kärnan här gör samma sak i ett svep per beroendesteg. Den tar bara arrayer och
skalärer — ingen store, ingen värld, inget grid — vilket är villkoret för att
den ska kunna kompileras. Anropande skal och
efterspel ligger kvar i `Population._growth_system_flora`, som också behåller
numpy-vägen bakom en flagga så att de två går att jämföra elementvis på samma
tillstånd.

**Vad som inte flyttat in.** Två världsanrop måste ligga utanför:
`world.temperature_of_cells()` läser temperaturen via bandindex och hissas till
skalet, och `world.excrete_cells()` deponerar förna och kadaver i detritus och
sker i efterspelet. Det senare är säkert eftersom passet aldrig läser
`detritus` — bara `nutrient`, som kärnan i stället muterar på plats i den
ordning numpy-vägen gör det.

**Ordningen är bevarad, inte omtolkad.** Näringen som frigörs när en planta dör
återförs till cellen *inuti* kärnan, före anspråksberäkningen, eftersom
numpy-vägen gör det i den ordningen och grannarna alltså kan ta upp den samma
tick. Reduktionerna ackumuleras i radordning, precis som `np.bincount` gör, så
avrundningen följer med.

Skillnaderna mot numpy-vägen är därmed begränsade till bibliotekens sista bit i
`exp` och `pow`, plus summeringsordningen i de tre returnerade skalärerna.
Uppmätt relativ avvikelse ligger kring 1e-16 per element.
"""

from __future__ import annotations


import numpy as np

# Numba är valfri, som i organism_store.py. Saknas den faller passet tillbaka
# på numpy-vägen; kärnan här körs aldrig otolkad, eftersom en Python-loop över
# 300 000 plantor vore hundra gånger långsammare än den numpy-väg den ersätter.
try:
    from numba import njit as _njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - beror på miljön
    HAVE_NUMBA = False

    def _njit(*a, **k):  # type: ignore[misc]
        def deco(f):
            return f

        return deco

def available_backends() -> tuple[str, ...]:
    """Vägar som går att välja i den här miljön, i stigande förväntad fart."""
    out = ["numpy"]
    if HAVE_NUMBA:
        out.append("numba")
    return tuple(out)


from phenotype import (
    ROT_RISK_VED_PER_AR,
    ROT_S_VED,
    DECAY_SCALE_LABILE,
    DECAY_SCALE_STRUCT,
    FLORA_TURNOVER_LABILE,
    FLORA_TURNOVER_STRUCT,
    NUTRIENT_PER_KG_LABILE,
    NUTRIENT_PER_KG_STRUCT,
)

# Skottets höjd (0344) läses ur `phenotype.skott_tabell()`, som skalet skickar
# in som arrayer (`skott_s`, `skott_ln_h`, `skott_ln_m`). Tabellen bär alla
# konstanter i skottets mekanik, så inget av dem bakas in i numba-cachen.
# Golv för höjden i ljusets skikt, som `population.LJUS_HOJD_MIN`.
_LJUS_HOJD_MIN = 1e-9

# Hjälpfunktionerna är enkla uttryck över strukturandelen och inlinas som
# njit-funktioner. Konstanterna hämtas från phenotype.py, som äger
# traitsemantiken — de dupliceras inte här.
_ROT_VED_DEK = (DECAY_SCALE_LABILE * (1.0 - ROT_S_VED) + DECAY_SCALE_STRUCT * ROT_S_VED)


@_njit(cache=True, nogil=True, inline="always")
def _nutrient_content(s: float) -> float:
    """`phenotype.nutrient_content`, skalärt."""
    return NUTRIENT_PER_KG_LABILE * (1.0 - s) + NUTRIENT_PER_KG_STRUCT * s


@_njit(cache=True, nogil=True, inline="always")
def _turnover_rate(s: float) -> float:
    """`phenotype.flora_turnover_rate`, skalärt."""
    return FLORA_TURNOVER_LABILE * (1.0 - s) + FLORA_TURNOVER_STRUCT * s


@_njit(cache=True, nogil=True, inline="always")
def _lifespan(s: float) -> float:
    """`phenotype.flora_lifespan`, skalärt (0295)."""
    dek = DECAY_SCALE_LABILE * (1.0 - s) + DECAY_SCALE_STRUCT * s
    risk = ROT_RISK_VED_PER_AR * dek / _ROT_VED_DEK
    if risk < 1e-12:
        risk = 1e-12
    return 12.0 / risk


def lifespan_of_stored(structure32) -> float:
    """
    Livslängden för en planta med den lagrade strukturandelen, som kärnan
    läser ur `store.flora_lifespan` (0209).

    Samma uttryck som kärnan räknade per tick: strukturandelen som float64,
    klippt till [0, 1], genom `_lifespan`. Att anropa samma njit-hjälpare är
    det som gör värdet bitidentiskt med det kärnan tidigare räknade själv —
    `pow` i Python och i numba behöver inte ge samma sista bit. Utan numba
    används numpy-vägen, som räknar livslängden själv.
    """
    s = float(np.float64(structure32))
    if s < 0.0:
        s = 0.0
    elif s > 1.0:
        s = 1.0
    return float(_lifespan(s))


@_njit(cache=True, nogil=True)
def _lifespan_of_stored_many(structure32, out):
    for i in range(structure32.shape[0]):
        s = np.float64(structure32[i])
        if s < 0.0:
            s = 0.0
        elif s > 1.0:
            s = 1.0
        out[i] = _lifespan(s)


def lifespan_of_stored_array(structure32) -> np.ndarray:
    """
    `lifespan_of_stored` för många plantor (0300), genom samma njit-hjälpare
    och därmed med samma sista bit. Utan numba blir loopen ren Python: rätt,
    men långsam.
    """
    s = np.ascontiguousarray(structure32, dtype=np.float32)
    out = np.empty(s.shape[0], dtype=np.float64)
    _lifespan_of_stored_many(s, out)
    return out


@_njit(cache=True, nogil=True, inline="always")
def _store_down(x: float) -> float:
    """
    Runda till float32 nedåt och ge tillbaka det lagrade värdet som float64.

    Massan lagras i float32. Rundas den uppåt binder plantan mer näring än som
    betalats, och cellen är ofta redan tömd av just det upptaget — nedåt är
    felet i stället alltid ett överskott som kan återföras. Samma resonemang
    som i numpy-vägen, se `docs/vaxternas-livscykel.md`.
    """
    v = np.float32(x)
    if np.float64(v) > x:
        v = np.nextafter(v, np.float32(0.0))
    return np.float64(v)


@_njit(cache=True, nogil=True, inline="always")
def _interp1(x, xp, fp):
    """
    `np.interp` för ett tal, med samma aritmetik som numbas implementation
    (`numba.np.arraymath.np_interp_impl_inner`) och därmed bitlikt med den
    (0386). Numbas väg för ett tal gör om det till en array, allokerar
    resultatet och räknar lutningen per anrop; vid 260 000 plantor och två
    anrop per planta var det 43 av dygnskärnans 62 ms.

    Kräver att `xp` växer strikt, vilket skottets tabell gör (assert i
    `phenotype.skott_tabell`); då är intervallet `xp[j] <= x < xp[j + 1]`
    entydigt, och bisektionen här ger samma j som numbas sökning med gissning.
    Sökningen är förgreningsfri, eftersom plantornas tal kommer i slumpvis
    ordning och en förgrening per steg då gissas fel varannan gång.
    """
    if np.isnan(x):
        return x
    n = xp.shape[0]
    if x > xp[n - 1]:
        return fp[n - 1]
    if x < xp[0]:
        return fp[0]
    # Förgreningsfri bisektion: största j med xp[j] <= x. Här gäller
    # xp[0] <= x <= xp[n - 1], så j finns och är entydigt.
    j = 0
    m = n
    while m > 1:
        h = m >> 1
        j = j + h if xp[j + h] <= x else j
        m -= h
    if j == n - 1:
        return fp[j]
    if xp[j] == x:
        return fp[j]
    slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
    r = slope * (x - xp[j]) + fp[j]
    if np.isnan(r):
        r = slope * (x - xp[j + 1]) + fp[j + 1]
        if np.isnan(r) and fp[j] == fp[j + 1]:
            r = fp[j]
    return r


@_njit(cache=True, nogil=True, inline="always")
def _skott_hojd(shoot, su, skott_s, skott_ln_h, skott_ln_m):
    """Plantans höjd i meter (0344), som `phenotype.skott_hojd`."""
    m = shoot if shoot > 1e-30 else 1e-30
    a = _interp1(su, skott_s, skott_ln_h)
    b = _interp1(np.log(m), skott_ln_m, skott_ln_h)
    return np.exp(a if a < b else b)


def _tillvaxt_kernel_impl(
    # --- store:ns arrayer, lästa och skrivna via slotindex --------------
    fl,
    mass, structure, adult_mass, root_mass, leaf_deficit, seed_mass, energy,
    repro_alloc, repro_cap, root_alloc,
    reserve, pool, carbon, lifespan, kol,
    # --- per planta, i `fl`-ordning ---------------------------------------
    cells, draws, rot_klimat,
    # --- värld -----------------------------------------------------------
    nutrient,
    # --- skalärer --------------------------------------------------------
    dt, m_floor_abs, seedling_floor, seed_cap_mult, e_labile, root_dieback,
    resorb, kol_tak,
    # --- utdata per planta, i `fl`-ordning -------------------------------
    shed_out, dying_out, dm_out, grow_out, dshed_out, resorb_out, svalt_out,
):
    """
    Florans långsamma pass (0385, `docs/varldens-skala.md` 2.3): förnafall,
    kolskulden, åldrande och svält, och allokeringen ur kolförrådet till
    kolpoolen och kroppen. Går i `flora_takt_dygn` (förval en vecka);
    inkomsten till förrådet räknas av `inkomst_kernel` i sin egen takt.

    Semantiken är oförändrad mot `Population._tillvaxt_flora_numpy`; se dess
    docstring för biologin.

    **Store:n läses och skrivs på plats (0206).** Kärnan tar `fl` och
    store:ns arrayer och indexerar via `s = fl[i]`. Varje planta läser sina
    indata innan dess utdata skrivs på samma index.

    **Livslängden läses ur store:n (0209)**, räknad en gång i
    `_init_flora_slot`.

    **Formen är delad efter vad som ackumulerar och vad som inte gör det.**
    Looparna per planta skriver bara egna index; summor, räknare och
    näringen som återförs ligger i seriella svep i slotordning, så att
    avrundningen följer numpy-vägen.

    Returnerar `(shed_total, n_age, n_starve, produced, taken, died, n_grow,
    n_kol)`, där `n_grow` är plantorna som kunde växa och `n_kol` de av dem
    som kolet band.
    """
    n = fl.shape[0]
    n_cells = nutrient.shape[0]

    m = np.empty(n, np.float64)
    cost = np.empty(n, np.float64)
    holds = np.zeros(n, np.bool_)

    # --- 1. förnafall, kolskuld, åldrande och svält, per planta ----------
    for i in range(n):
        # Strukturandelen används i två former, precis som i numpy-vägen:
        # klippt i näringsinnehåll, omsättning och livslängd, oklippt i
        # energitätheten.
        sl = fl[i]
        su = np.float64(structure[sl])
        s = su
        if s < 0.0:
            s = 0.0
        elif s > 1.0:
            s = 1.0
        cost[i] = _nutrient_content(s)

        m0 = np.float64(mass[sl])
        root0 = np.float64(root_mass[sl])
        shed_want = _turnover_rate(s) * dt * m0
        if shed_want > m0:
            shed_want = m0
        m_after = m0 - shed_want

        # Förnafallet fäller proportionellt ur båda facken.
        keep = m_after / m0 if m0 > 0.0 else 1.0
        root_t = np.float64(root_mass[sl]) * keep
        # Bladunderskottet följer förnafallet i proportion (0261).
        _d0 = np.float64(leaf_deficit[sl])
        leaf_deficit[sl] = np.float32(_d0 * keep)
        dshed_out[i] = _d0 - np.float64(leaf_deficit[sl])
        # Kväveåtertagning vid bladens förnafall (0291).
        sh0 = m0 - root0
        if sh0 < 0.0:
            sh0 = 0.0
        blad_lab = (shed_want * (sh0 / m0) * (1.0 - s) if m0 > 0.0 else 0.0) - dshed_out[i]
        if blad_lab < 0.0:
            blad_lab = 0.0
        rz = resorb * blad_lab * NUTRIENT_PER_KG_LABILE
        resorb_out[i] = rz
        reserve[sl] = reserve[sl] + rz

        # Rotens återgång mot plantans egen `flora_root_alloc`.
        rho = np.float64(root_alloc[sl])
        if rho < 0.0:
            rho = 0.0
        elif rho > 1.0:
            rho = 1.0
        excess = root_t - rho * m_after
        die = 0.0
        if excess > 0.0:
            die = excess / (1.0 - rho if (1.0 - rho) > 1e-6 else 1e-6)
            cap = root_dieback * dt * root_t
            if cap < die:
                die = cap

        left = _store_down(m_after - die if m_after > die else 0.0)
        shed_out[i] = m0 - left
        mass[sl] = np.float32(left)
        m[i] = left

        # Det som faktiskt lämnade plantan efter rundningen dras ur rotfacket.
        rm = root_t - (m_after - left)
        if rm < 0.0:
            rm = 0.0
        root_mass[sl] = np.float32(rm)

        # Kolskulden (0385): det inkomstpassen andades mer än ljuset gav, och
        # som förrådet inte räckte till, betalas med vävnad som svälten i
        # 0294: plantan krymper proportionellt i alla fack, strukturandelen
        # står kvar, och den förbrukade vävnadens kväve går till reserven.
        # Samma uttryck som numpy-vägen.
        kk = kol[sl]
        svalt_out[i] = 0.0
        if kk < 0.0:
            if left > 0.0:
                ny = _store_down(left + kk if left + kk > 0.0 else 0.0)
                f = (left - ny) / left
                Dk = np.float64(leaf_deficit[sl])
                n_vav = left * cost[i] - Dk * (NUTRIENT_PER_KG_LABILE - NUTRIENT_PER_KG_STRUCT)
                if n_vav < 0.0:
                    n_vav = 0.0
                reserve[sl] = reserve[sl] + f * n_vav
                root_mass[sl] = np.float32(np.float64(root_mass[sl]) * (1.0 - f))
                leaf_deficit[sl] = np.float32(Dk * (1.0 - f))
                mass[sl] = np.float32(ny)
                energy[sl] = np.float32(ny * e_labile * (1.0 - su))
                svalt_out[i] = left - ny
                left = ny
                m[i] = ny
            kol[sl] = 0.0

        floor = seedling_floor * np.float64(seed_mass[sl])
        if floor < m_floor_abs:
            floor = m_floor_abs
        ls = lifespan[sl]
        if ls < 1e-6:
            ls = 1e-6

        # Röterisken (0295): referensrisken gånger klimatfaktorn i plantans
        # cell, samma som förnans nedbrytning.
        if draws[i] < dt / ls * rot_klimat[i]:
            dying_out[i] = 1          # åldrande
        elif left <= floor:
            dying_out[i] = 2          # svält
        else:
            dying_out[i] = 0
            if cells[i] >= 0 and left > 0.0:
                holds[i] = True

    # Seriellt: räknare, summa och näringen som återförs när en planta dör,
    # i stigande slotindex som numpy-vägens loop över `fl[dying]`. Näringen
    # ska hinna bli tillgänglig för grannarna samma tick, i inkomstpasset som
    # följer.
    shed_total = 0.0
    n_age = 0
    n_starve = 0
    for i in range(n):
        shed_total += shed_out[i]
        d = dying_out[i]
        if d != 0:
            if d == 1:
                n_age += 1
            else:
                n_starve += 1
            sl = fl[i]
            held = reserve[sl] + pool[sl]
            c = cells[i]
            if c >= 0 and c < n_cells and held > 0.0 and np.isfinite(held):
                nutrient[c] += held
            reserve[sl] = 0.0
            pool[sl] = 0.0
            carbon[sl] = 0.0
            kol[sl] = 0.0

    # --- 2. allokeringen ur kolförrådet ----------------------------------
    for i in range(n):
        dm_out[i] = 0.0
        grow_out[i] = 0
        if not holds[i]:
            continue
        sl = fl[i]
        al = np.float64(repro_alloc[sl]) * np.float64(repro_cap[sl])
        if al < 0.0:
            al = 0.0
        elif al > 1.0:
            al = 1.0
        C = kol[sl]
        if C < 0.0:
            C = 0.0
        c_cap = seed_cap_mult * np.float64(seed_mass[sl])
        head_c = c_cap - carbon[sl]
        if head_c < 0.0:
            head_c = 0.0
        to_carbon = C * al
        if to_carbon > head_c:
            to_carbon = head_c
        carbon[sl] = carbon[sl] + to_carbon
        kol_vaxt = C - to_carbon
        kvar = kol_vaxt

        res = reserve[sl]
        adult = np.float64(adult_mass[sl])
        if adult < 1e-12:
            adult = 1e-12
        if m[i] < adult and res > 0.0 and kol_vaxt > 0.0:
            cst = cost[i]
            # Återväxten går till bladen först (0262).
            Di = np.float64(leaf_deficit[sl])
            rho_g = np.float64(root_alloc[sl])
            if rho_g < 0.0:
                rho_g = 0.0
            elif rho_g > 1.0:
                rho_g = 1.0
            s_g = np.float64(structure[sl])
            if Di > 0.0:
                cst = cst + (1.0 - rho_g) * s_g * (NUTRIENT_PER_KG_LABILE - NUTRIENT_PER_KG_STRUCT)
            if cst < 1e-12:
                cst = 1e-12
            dm_nutrient = res / cst
            # Vem som band: 1 näring, 2 kolet.
            if kol_vaxt < dm_nutrient:
                grow_out[i] = 2
            else:
                grow_out[i] = 1
            want = adult - m[i]
            if dm_nutrient < want:
                want = dm_nutrient
            if kol_vaxt < want:
                want = kol_vaxt
            stored = _store_down(m[i] + want)
            dm = stored - m[i]
            if dm > 0.0:
                dm_out[i] = dm
                kvar = kol_vaxt - dm
                dD = (1.0 - rho_g) * dm * s_g
                if dD > Di:
                    dD = Di
                Dn = Di - dD
                Dn32 = np.float32(Dn)
                if np.float64(Dn32) < Dn:
                    Dn32 = np.nextafter(Dn32, np.float32(np.inf))
                leaf_deficit[sl] = Dn32
                reserve[sl] = (res - dm * cost[i]
                               - (Di - np.float64(Dn32))
                               * (NUTRIENT_PER_KG_LABILE - NUTRIENT_PER_KG_STRUCT))
                rm = np.float64(root_mass[sl])
                if rm > m[i]:
                    rm = m[i]
                root_mass[sl] = np.float32(rm + np.float64(root_alloc[sl]) * dm)
                mass[sl] = np.float32(stored)
                energy[sl] = np.float32(
                    stored * e_labile * (1.0 - np.float64(structure[sl]))
                )
                m[i] = stored
        # Förrådets tak följer massan (0385).
        kt = kol_tak * m[i]
        kol[sl] = kvar if kvar < kt else kt

    # --- 3. summorna, seriellt och i slotordning -------------------------
    produced = 0.0
    taken = 0.0
    died = 0.0
    n_grow = 0
    n_kol = 0
    for i in range(n):
        produced += dm_out[i]
        taken += dm_out[i] * cost[i]
        g = grow_out[i]
        if g != 0:
            n_grow += 1
            if g == 2:
                n_kol += 1
        if dying_out[i] != 0:
            dv = np.float64(mass[fl[i]])
            if dv > 0.0:
                died += dv
    return (shed_total, n_age, n_starve, produced, taken, died, n_grow, n_kol)


tillvaxt_kernel = _njit(cache=True, nogil=True)(_tillvaxt_kernel_impl)


def _inkomst_kernel_impl(
    # --- store:ns arrayer, lästa och skrivna via slotindex --------------
    fl,
    mass, structure, adult_mass, root_mass, leaf_deficit,
    temp_opt, temp_width, uptake_cap, repro_alloc, repro_cap,
    reserve, pool, kol,
    # --- per planta, i `fl`-ordning ---------------------------------------
    cells, temp,
    # --- värld -----------------------------------------------------------
    nutrient, neighbor_idx, soil_water,
    # --- skalärer (utom `ks_taw`, per cell sedan P13 J1) ------------------
    dt, BK, u_area, sra, sla, k_ext, L_cell,
    w_per_kg, tr_full, ks_taw, rm_blad_dt, rm_rot_dt, rm_rot_q10, npp_frac,
    kol_tak,
    # --- skrivbuffertar med längd n_cells --------------------------------
    claimed, lam, cellacc,
    # --- skottets tabell (0344, `phenotype.skott_tabell`) ----------------
    skott_s, skott_ln_h, skott_ln_m,
):
    """
    Florans snabba pass (0385, `docs/varldens-skala.md` 2.3): anspråken,
    näringsupptaget, ljuset, vattnet och underhållsrespirationen. Kolet går
    till förrådet `kol`; vävnaden ändras inte här, utan i `tillvaxt_kernel`.
    Går i `flora_inkomst_takt_dygn`, förval en vecka som tillväxtpasset.

    Semantiken är oförändrad mot `Population._inkomst_flora_numpy`. Ordningen
    i summorna följer numpy-vägen som i 0206.

    Returnerar `(transpired, n_pos, n_vatten, row_plant, row_cell,
    row_share, leaf, height)`; `n_pos` är plantorna med kolinkomst och
    `n_vatten` de av dem vars inkomst vattnet satte.
    """
    n = fl.shape[0]
    n_cells = nutrient.shape[0]
    k_nb = neighbor_idx.shape[1]

    m = np.empty(n, np.float64)
    cost = np.empty(n, np.float64)
    a_root = np.zeros(n, np.float64)
    gate = np.zeros(n, np.float64)
    leaf = np.zeros(n, np.float64)
    height = np.zeros(n, np.float64)
    access = np.zeros(n, np.float64)
    w_avail = np.zeros(n, np.float64)
    resp = np.zeros(n, np.float64)
    take = np.empty(n, np.float64)
    eff = np.empty(n, np.float64)
    wc_out = np.zeros(n, np.float64)
    alloc = np.empty(n, np.float64)
    holds = np.zeros(n, np.bool_)

    # --- 1. kroppen som den står, per planta -----------------------------
    n_holds = 0
    n_big = 0
    for i in range(n):
        sl = fl[i]
        su = np.float64(structure[sl])
        s = su
        if s < 0.0:
            s = 0.0
        elif s > 1.0:
            s = 1.0
        cost[i] = _nutrient_content(s)
        mi = np.float64(mass[sl])
        m[i] = mi
        if cells[i] >= 0 and mi > 0.0:
            holds[i] = True
            n_holds += 1
            g = np.float64(temp[i]) - np.float64(temp_opt[sl])
            w = np.float64(temp_width[sl])
            if w < 1e-6:
                w = 1e-6
            gate[i] = np.exp(-0.5 * (g / w) * (g / w))
            rm = np.float64(root_mass[sl])
            if rm > mi:
                rm = mi
            shoot = mi - rm
            if shoot < 0.0:
                shoot = 0.0
            # Underhållsrespirationen (0293, MOD17): bladen och de fina
            # rötterna, med var sin Q10. Samma uttryck som numpy-vägen.
            bm = shoot * (1.0 - su) - np.float64(leaf_deficit[sl])
            if bm < 0.0:
                bm = 0.0
            Ti = np.float64(temp[i])
            ql = 3.22 - 0.046 * Ti
            if ql < 1.0:
                ql = 1.0
            resp[i] = (bm * rm_blad_dt * ql ** ((Ti - 20.0) / 10.0)
                       + rm * (1.0 - su) * rm_rot_dt * rm_rot_q10 ** ((Ti - 20.0) / 10.0))
            a_root[i] = sra * rm * (1.0 - su) / BK
            if a_root[i] > 1.0:
                n_big += 1
            lf = (sla * shoot * (1.0 - su) / BK
                  - sla * np.float64(leaf_deficit[sl]) / BK)
            leaf[i] = lf if lf > 0.0 else 0.0
            height[i] = _skott_hojd(shoot, su, skott_s, skott_ln_h, skott_ln_m)

    if n_holds == 0:
        return (0.0, 0, 0, np.empty(0, np.int32), np.empty(0, np.int32),
                np.empty(0, np.float64), leaf, height)

    # --- 2. anspråk: en rad per planta och berörd cell --------------------
    n_rows = n_holds + n_big * k_nb
    row_plant = np.empty(n_rows, np.int32)
    row_cell = np.empty(n_rows, np.int32)
    row_claim = np.empty(n_rows, np.float64)

    r = 0
    for i in range(n):
        if holds[i]:
            row_plant[r] = i
            row_cell[r] = cells[i]
            a = a_root[i]
            row_claim[r] = a if a < 1.0 else 1.0
            r += 1
    # Överskjutande area fördelas jämnt över grannarna, efter samtliga egna
    # celler, som concatenate gör i numpy-vägen.
    for i in range(n):
        if holds[i] and a_root[i] > 1.0:
            per = (a_root[i] - 1.0) / np.float64(k_nb)
            if per > 1.0:
                per = 1.0
            c = cells[i]
            for j in range(k_nb):
                row_plant[r] = i
                row_cell[r] = neighbor_idx[c, j]
                row_claim[r] = per
                r += 1

    for c in range(n_cells):
        claimed[c] = 0.0
    for t in range(n_rows):
        claimed[row_cell[t]] += row_claim[t]

    row_share = np.empty(n_rows, np.float64)
    row_avail = np.empty(n_rows, np.float64)
    for t in range(n_rows):
        c = row_cell[t]
        d = claimed[c]
        if d < 1.0:
            d = 1.0
        sh = row_claim[t] / d * (1.0 - 1e-12)
        row_share[t] = sh
        av = sh * nutrient[c]
        row_avail[t] = av
        access[row_plant[t]] += av

    # --- 3. inkomst -------------------------------------------------------
    for i in range(n):
        if holds[i] and gate[i] > 1e-6:
            sl = fl[i]
            adult = np.float64(adult_mass[sl])
            if adult < 1e-12:
                adult = 1e-12
            head = (adult - m[i]) * cost[i] - reserve[sl]
            if head < 0.0:
                head = 0.0
            uc = np.float64(uptake_cap[sl])
            if uc < 0.0:
                uc = 0.0
            cap = uc * u_area * a_root[i] * gate[i] * dt
            t_i = cap if cap < access[i] else access[i]
            if head < t_i:
                t_i = head
            take[i] = t_i
        else:
            take[i] = 0.0

    any_take = False
    for i in range(n):
        if take[i] > 0.0:
            any_take = True
            break
    if any_take:
        for c in range(n_cells):
            cellacc[c] = 0.0
        for t in range(n_rows):
            i = row_plant[t]
            a = access[i]
            if a > 0.0:
                fr = take[i] / a
                if fr > 1.0:
                    fr = 1.0
            else:
                fr = 0.0
            cellacc[row_cell[t]] += fr * row_avail[t]
        for c in range(n_cells):
            nutrient[c] -= cellacc[c]

    # --- 4. bladarean per cell och ljuset i skikt (0342) ------------------
    for c in range(n_cells):
        lam[c] = 0.0
    start = np.zeros(n_cells + 1, np.int64)
    for i in range(n):
        if holds[i]:
            c = cells[i]
            lam[c] += leaf[i]
            start[c + 1] += 1
    for c in range(n_cells):
        start[c + 1] += start[c]
    order = np.empty(start[n_cells], np.int64)
    fill = start[:n_cells].copy()
    for i in range(n):
        if holds[i]:
            c = cells[i]
            order[fill[c]] = i
            fill[c] += 1
    hh = np.empty(n, np.float64)
    for i in range(n):
        h = height[i]
        hh[i] = h if h > _LJUS_HOJD_MIN else _LJUS_HOJD_MIN
        eff[i] = 0.0
    gp = np.empty(start[n_cells], np.float64)
    for c in range(n_cells):
        a0 = start[c]
        a1 = start[c + 1]
        if a1 <= a0:
            continue
        for p in range(a0 + 1, a1):
            x = order[p]
            hx = hh[x]
            q = p - 1
            while q >= a0 and hh[order[q]] < hx:
                order[q + 1] = order[q]
                q -= 1
            order[q + 1] = x
        D = 0.0
        B = 0.0
        for p in range(a0, a1):
            i = order[p]
            lt = B - hh[i] * D
            if lt < 0.0:
                lt = 0.0
            D += leaf[i] / hh[i]
            B += leaf[i]
            hn = hh[order[p + 1]] if p + 1 < a1 else 0.0
            dh = hh[i] - hn
            if D > 0.0:
                gp[p] = np.exp(-k_ext * lt) * (-np.expm1(-k_ext * D * dh)) / D
            else:
                gp[p] = 0.0
        S = 0.0
        for p in range(a1 - 1, a0 - 1, -1):
            i = order[p]
            S += gp[p]
            eff[i] = leaf[i] / hh[i] * S

    # --- 5. inkomstens delning: näringen till reserven och poolen --------
    for i in range(n):
        sl = fl[i]
        al = np.float64(repro_alloc[sl]) * np.float64(repro_cap[sl])
        if al < 0.0:
            al = 0.0
        elif al > 1.0:
            al = 1.0
        alloc[i] = al
        tp = take[i] * al
        reserve[sl] = reserve[sl] + (take[i] - tp)
        pool[sl] = pool[sl] + tp

    # `cellacc` återanvänds som summan av plantornas ljusandelar (0342).
    for c in range(n_cells):
        cellacc[c] = 0.0
    for i in range(n):
        if holds[i]:
            cellacc[cells[i]] += eff[i]

    # Transpirationen per cell (0285, FAO-56 dubbla Kc och AquaCrop).
    tr_c = np.zeros(n_cells, np.float64)
    if w_per_kg > 0.0:
        for c in range(n_cells):
            if cellacc[c] > 0.0:
                sw = soil_water[c]
                if sw < 0.0:
                    sw = 0.0
                ks = sw / ks_taw[c] if ks_taw[c] > 0.0 else 1.0
                if ks > 1.0:
                    ks = 1.0
                tp = tr_full * (1.0 - np.exp(-k_ext * lam[c])) * ks
                tr_c[c] = tp if tp < sw else sw

    # --- 6. ljuset och vattnet till kolförrådet --------------------------
    n_pos = 0
    n_vatten = 0
    for i in range(n):
        if not holds[i]:
            continue
        sl = fl[i]
        c = cells[i]
        # Ljuset ur instrålningen (0267), delat efter blad · skugga.
        d = cellacc[c]
        if d > 0.0:
            light = L_cell * (1.0 - np.exp(-k_ext * lam[c])) * eff[i] / d * (1.0 - 1e-12)
        else:
            light = 0.0
        # Vattnet begränsar kolets inkomst (0270), och transpireras oavsett
        # om plantan växer (0285).
        if w_per_kg > 0.0:
            if d > 0.0:
                wa = tr_c[c] * eff[i] / d * (1.0 - 1e-12)
            else:
                wa = 0.0
            w_avail[i] = wa
            w_cap = wa / w_per_kg
            if wa > 0.0:
                soil_water[c] -= wa
                wc_out[i] = wa
        else:
            w_cap = 1e300
        # Nettot (0293) till förrådet (0385). Ett underskott dras ur förrådet
        # och kan göra det negativt: skulden betalas med vävnad i tillväxtpasset.
        netto = light - resp[i]
        if netto < 0.0:
            kol[sl] = kol[sl] + netto
            continue
        netto = netto * npp_frac
        vatten_satte = w_cap < netto
        kol_in = w_cap if vatten_satte else netto
        if netto > 0.0:
            n_pos += 1
            if vatten_satte:
                n_vatten += 1
        k0 = kol[sl]
        ny = k0 + kol_in
        kt = kol_tak * m[i]
        if ny > kt:
            ny = kt if kt > k0 else k0
        kol[sl] = ny

    transpired = 0.0
    if w_per_kg > 0.0:
        for i in range(n):
            transpired += wc_out[i]
    return (transpired, n_pos, n_vatten, row_plant, row_cell, row_share, leaf, height)


inkomst_kernel = _njit(cache=True, nogil=True)(_inkomst_kernel_impl)


# ---------------------------------------------------------------------------
# Spridningspassets svep över hela floran (0208)
# ---------------------------------------------------------------------------
# `Population._dispersal_system_flora` avgör vilka plantor som kan sätta frö
# och bygger trängselfältet, båda över alla plantor, medan resten av passet
# bara rör de fåtal mödrar som faktiskt sår. De två kärnorna nedan gör
# helsvepen utan mellanliggande arrayer. Numpys semantik följs exakt:
# `np.maximum(a, b)` är `a if a >= b else b` (NaN i `b` släpps igenom), och
# `np.bincount` summerar vikterna i indataordning från noll. Utan numba
# använder passet sin numpy-väg, som ger samma resultat.


@_njit(cache=True, nogil=True)
def dispersal_gates(fl, alive, mass, adult_mass, seed_mass, maturity,
                    repro_pool, carbon_pool, seed_nut_per_kg, repro_mass_mult):
    """
    Frögrindarna per planta i ett svep.

    Returnerar (index i `fl` för plantor som passerar alla grindar,
    räknarna (levande, näring, kol, storlek, alla)) — samma tal som
    grindredovisningen i numpy-vägen.
    """
    n = fl.shape[0]
    chosen = np.empty(n, np.int64)
    k = 0
    g_alive = 0
    g_nut = 0
    g_carbon = 0
    g_size = 0
    for i in range(n):
        s = fl[i]
        if not alive[s]:
            continue
        g_alive += 1
        seed = np.float64(seed_mass[s])
        if 1e-9 >= seed:
            seed = 1e-9
        cap = np.float64(adult_mass[s])
        if 1e-12 >= cap:
            cap = 1e-12
        nut_ok = repro_pool[s] >= seed * seed_nut_per_kg
        carb_ok = carbon_pool[s] >= seed
        a = repro_mass_mult * seed
        b = np.float64(maturity[s]) * cap
        thr = a if (a >= b or a != a) else b
        size_ok = np.float64(mass[s]) >= thr
        if nut_ok:
            g_nut += 1
        if carb_ok:
            g_carbon += 1
        if size_ok:
            g_size += 1
        if nut_ok and carb_ok and size_ok:
            chosen[k] = i
            k += 1
    return chosen[:k], np.array([g_alive, g_nut, g_carbon, g_size, k], np.int64)


@_njit(cache=True, nogil=True)
def flora_crowd(alive, kind, cell_idx, mass, BK, n_cells):
    """
    Anspråkad area per cell för etableringens trängselterm:
    `min(1, massa / B_K)` summerat per cell över levande flora, i slotordning.
    """
    crowd = np.zeros(n_cells, np.float64)
    for s in range(alive.shape[0]):
        if alive[s] and kind[s] == 1:
            c = cell_idx[s]
            if c >= 0:
                w = np.float64(mass[s]) / BK
                if 1.0 <= w:
                    w = 1.0
                crowd[c] += w
    return crowd


@_njit(cache=True, nogil=True)
def fro_platser(kidx, n_seed, L_m, fc, pos_x, pos_y, Ep, cth, sth):
    """
    Fröets landningspunkt (0486): `d = L · E^(1/0,7)` och moderns plats plus
    `d · (cos θ, sin θ)`, frö för frö i moderordning. Potensen, cosinus och
    sinus räknas i numpy före anropet (`Ep`, `cth`, `sth`): numpys `power`
    går genom AVX-512 och skiljer i sista biten från libm. Här görs bara
    multiplikationer och additioner, i samma ordning som numpy-vägen.

    `kidx` är de behörigas index med minst ett frö, `n_seed` deras antal, och
    `L_m`, `fc` indexeras med behörigindex. Returnerar (`mc`, `px`, `py`) som
    numpy-vägens `np.repeat`.
    """
    n = Ep.shape[0]
    mc = np.empty(n, np.int64)
    px = np.empty(n, np.float64)
    py = np.empty(n, np.float64)
    i = 0
    for q in range(kidx.shape[0]):
        m = kidx[q]
        s = fc[m]
        x0 = np.float64(pos_x[s])
        y0 = np.float64(pos_y[s])
        L = L_m[m]
        for _ in range(n_seed[q]):
            d = L * Ep[i]
            mc[i] = m
            px[i] = x0 + d * cth[i]
            py[i] = y0 + d * sth[i]
            i += 1
    return mc, px, py


@_njit(cache=True, nogil=True)
def fro_utfall(mc, targets, seed_c, appar_c, halv, U, s_fro, n_lab, n_str, n_cells):
    """
    Etableringen och förnan ur de bortfallna fröna (0486), frö för frö.

    `pr = p² / (p² + h²)` med `p = max(0, frö · (1 − apparat))` och `h` ur
    målcellen (`phenotype.establish_p_ur_halv`); fröet vinner om `U < pr`.
    Ett frö som inte vinner blir förna i målcellen: massan, massan gånger
    fröets strukturandel och kvävet summeras per cell i fröordning från noll,
    precis som `np.bincount` i `World.excrete_cells`, och med samma filter.
    Kvävehalten `n_lab · (1 − s) + n_str · s` skickas in som tal (fällan med
    importerade konstanter i numbacachen).
    """
    n = mc.shape[0]
    wins = np.empty(n, np.bool_)
    add = np.zeros(n_cells, np.float64)
    addw = np.zeros(n_cells, np.float64)
    addn = np.zeros(n_cells, np.float64)
    k_n = n_lab * (1.0 - s_fro) + n_str * s_fro
    for i in range(n):
        m = mc[i]
        prov = seed_c[m] * (1.0 - appar_c[m])
        p = 0.0 if 0.0 > prov else prov
        c = targets[i]
        h = halv[c]
        pr = (p * p) / (p * p + h * h)
        w = U[i] < pr
        wins[i] = w
        if not w:
            a = seed_c[m]
            if np.isfinite(a) and a > 0.0 and c >= 0 and c < n_cells:
                add[c] += a
                addw[c] += a * s_fro
                addn[c] += a * k_n
    return wins, add, addw, addn

