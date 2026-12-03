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

import math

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
    STJALK_GREENHILL_C,
    STJALK_STYVHET_LOG_BETA,
    STJALK_STYVHET_EXP,
    STJALK_SAKERHET,
    STJALK_TORRDENSITET,
)

# Stjälkens höjd (0341), samma uttryck och samma ordning som
# `phenotype.stjalk_hojd`. Faktorerna räknas i Python som där.
# Säkerhetsfaktorn är 1 sedan 0343 (skälet står vid `STJALK_SAKERHET` i
# phenotype.py). Numba-cachen bakar in `_STJ_DEN`: ändras en STJALK-konstant
# måste den här filen ändras eller cachen rensas (CLAUDE.md).
_STJ_A = 4.0 * STJALK_GREENHILL_C ** 3
_STJ_BETA = 10.0 ** STJALK_STYVHET_LOG_BETA
_STJ_DEN = math.pi * STJALK_SAKERHET ** 3 * STJALK_TORRDENSITET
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
def _stjalk_hojd(shoot, su):
    """Stjälkens höjd i meter (0341), som `phenotype.stjalk_hojd`."""
    s = su
    if s < 0.0:
        s = 0.0
    elif s > 1.0:
        s = 1.0
    st = s if s > 1e-6 else 1e-6
    e = _STJ_BETA * (100.0 * st) ** STJALK_STYVHET_EXP
    m = (shoot if shoot > 0.0 else 0.0) * s
    return (_STJ_A * e * m / _STJ_DEN) ** 0.25


def _growth_kernel_impl(
    # --- store:ns arrayer, lästa och skrivna via slotindex --------------
    fl,
    mass, structure, adult_mass, root_mass, leaf_deficit, seed_mass, energy,
    temp_opt, temp_width, uptake_cap, repro_alloc, repro_cap, root_alloc,
    reserve, pool, carbon, lifespan,
    # --- per planta, i `fl`-ordning ---------------------------------------
    cells, temp, draws, rot_klimat,
    # --- värld -----------------------------------------------------------
    nutrient, neighbor_idx, soil_water,
    # --- skalärer --------------------------------------------------------
    dt, BK, u_area, sra, sla, k_ext, L_cell,
    w_per_kg, tr_full, ks_taw, rm_blad_dt, rm_rot_dt, rm_rot_q10, npp_frac,
    m_floor_abs, seedling_floor, seed_cap_mult, e_labile, root_dieback,
    resorb,
    # --- utdata per planta, i `fl`-ordning -------------------------------
    shed_out, dying_out, dm_out, grow_out, dshed_out, resorb_out, svalt_out,
    # --- skrivbuffertar med längd n_cells --------------------------------
    claimed, lam, cellacc,
):
    """
    Florans livscykel per planta: förnafall, död, anspråk, upptag, allokering,
    ljus, tillväxt.

    Semantiken är oförändrad mot `Population._growth_system_flora_numpy`; se
    dess docstring för biologin.

    **Store:n läses och skrivs på plats (0206).** Kärnan fick tidigare femton
    arrayer gathrade ur store:n och sex utdata som skalet strödde tillbaka,
    alltså 21 svep över floran utöver kärnans egna. Nu tar den `fl` och
    store:ns arrayer och indexerar via `s = fl[i]`. Det är säkert eftersom
    varje planta läser sina indata i svep 1 innan dess utdata skrivs på samma
    index, och de senare svepen läste redan utdata; för döende plantor läses
    reserven och poolen i det seriella svepet innan de nollas, som förut.
    Aritmetiken är densamma, så resultatet är bitidentiskt.

    **Livslängden läses ur store:n (0209).** `pow` i `_lifespan` kostade
    1,4 av 15 ms vid 214 000 plantor, fast strukturandelen den beror på är
    fast under plantans liv. Den räknas nu en gång i `_init_flora_slot`, med
    samma hjälpare, och läses här.

    **Formen är delad efter vad som ackumulerar och vad som inte gör det.** De
    stora loopar som räknar per planta skriver bara egna index; summor, räknare
    och de utströdda additionerna till cellfälten ligger i korta svep emellan.
    Uppdelningen kom till för en parallellisering som visade sig inte löna sig
    (se `TODO.md`, 0119), men den är behållen på egna meriter: reduktionerna
    har en fast ordning, så `np.bincount`-avrundningen följer med och den
    elementvisa jämförelsen mot numpy-vägen står kvar.

    Returnerar `(shed_total, n_age, n_starve, produced, taken, died,
    light_limited, water_limited, transpired, row_plant, row_cell, row_share)`.
    """
    n = fl.shape[0]
    n_cells = nutrient.shape[0]
    k_nb = neighbor_idx.shape[1]

    m = np.empty(n, np.float64)
    cost = np.empty(n, np.float64)
    a_root = np.empty(n, np.float64)
    gate = np.empty(n, np.float64)
    leaf = np.empty(n, np.float64)
    height = np.empty(n, np.float64)
    access = np.zeros(n, np.float64)
    w_avail = np.zeros(n, np.float64)
    resp = np.zeros(n, np.float64)
    take = np.empty(n, np.float64)
    eff = np.empty(n, np.float64)
    # Kolet som gick till kolpoolen per planta, för transpirationens summa (0270).
    wc_out = np.zeros(n, np.float64)
    alloc = np.empty(n, np.float64)
    holds = np.zeros(n, np.bool_)

    # --- 1. förnafall, åldrande och svält, per planta ---------------------
    for i in range(n):
        # Strukturandelen används i två former, precis som i numpy-vägen:
        # klippt i näringsinnehåll, omsättning och livslängd, oklippt i
        # areorna och i energitätheten.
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
        # Bladunderskottet följer förnafallet i proportion (0261). Samma
        # uttryck som numpy-vägen; förnans sammansättning räknas i skalet.
        _d0 = np.float64(leaf_deficit[sl])
        leaf_deficit[sl] = np.float32(_d0 * keep)
        # Det förnafallet tog av underskottet; skalet ger förnan dess
        # sammansättning (0262: tillväxten minskar D senare i kärnan).
        dshed_out[i] = _d0 - np.float64(leaf_deficit[sl])
        # Kväveåtertagning vid bladens förnafall (0291): andelen `resorb` av
        # bladens labila kväve går till reserven. Bladdelen är skottets andel
        # av det proportionella förnafallet, minus det bladunderskott som
        # följde med. Samma uttryck som numpy-vägen.
        sh0 = m0 - root0
        if sh0 < 0.0:
            sh0 = 0.0
        blad_lab = (shed_want * (sh0 / m0) * (1.0 - s) if m0 > 0.0 else 0.0) - dshed_out[i]
        if blad_lab < 0.0:
            blad_lab = 0.0
        rz = resorb * blad_lab * NUTRIENT_PER_KG_LABILE
        resorb_out[i] = rz
        reserve[sl] = reserve[sl] + rz

        # Rotens återgång mot plantans egen `flora_root_alloc`. Utan den
        # behåller en nedbetad planta hela sitt anspråk, eftersom anspråket
        # räknas ur rotmassan och betningen inte rör roten. Den exakta
        # återställningen är (rot - rho*m)/(1 - rho), vilket för en hårt betad
        # planta är merparten av den, så takten begränsar steget.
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
        rm = np.float64(np.float32(rm))
        root_mass[sl] = np.float32(rm)

        floor = seedling_floor * np.float64(seed_mass[sl])
        if floor < m_floor_abs:
            floor = m_floor_abs
        ls = lifespan[sl]
        if ls < 1e-6:
            ls = 1e-6

        gate[i] = 0.0
        a_root[i] = 0.0
        leaf[i] = 0.0
        height[i] = 0.0
        # Röterisken (0295): referensrisken gånger klimatfaktorn i plantans
        # cell, samma som förnans nedbrytning.
        if draws[i] < dt / ls * rot_klimat[i]:
            dying_out[i] = 1          # åldrande
        elif left <= floor:
            dying_out[i] = 2          # svält
        else:
            dying_out[i] = 0
            g = np.float64(temp[i]) - np.float64(temp_opt[sl])
            w = np.float64(temp_width[sl])
            if w < 1e-6:
                w = 1e-6
            gate[i] = np.exp(-0.5 * (g / w) * (g / w))
            if cells[i] >= 0 and left > 0.0:
                holds[i] = True
                if rm > left:
                    rm = left
                shoot = left - rm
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
                lf = (sla * shoot * (1.0 - su) / BK
                      - sla * np.float64(leaf_deficit[sl]) / BK)
                leaf[i] = lf if lf > 0.0 else 0.0
                height[i] = _stjalk_hojd(shoot, su)

    # Seriellt: räknare, summa och näringen som återförs när en planta dör.
    # Ordningen är stigande slotindex, alltså densamma som numpy-vägens loop
    # över `fl[dying]` — näringen ska hinna bli tillgänglig för grannarna
    # samma tick, så detta måste ske före anspråken.
    shed_total = 0.0
    n_age = 0
    n_starve = 0
    n_holds = 0
    n_big = 0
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
        elif holds[i]:
            n_holds += 1
            if a_root[i] > 1.0:
                n_big += 1

    if n_holds == 0:
        for i in range(n):
            dm_out[i] = 0.0
            grow_out[i] = 0
        died = 0.0
        for i in range(n):
            if dying_out[i] != 0:
                dv = np.float64(mass[fl[i]])
                if dv > 0.0:
                    died += dv
        return (shed_total, n_age, n_starve, 0.0, 0.0, died, 0.0, 0.0, 0.0,
                np.empty(0, np.int32), np.empty(0, np.int32),
                np.empty(0, np.float64))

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
    # Överskjutande area fördelas jämnt över grannarna. Raderna läggs efter
    # samtliga egna celler, precis som concatenate gör i numpy-vägen.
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

    # --- 3b. vattnet per planta ------------------------------------------
    #
    # Samma delning som näringen: rotarean mot cellens totala anspråk. Bara
    # egen cell — vatten spiller inte till grannringen som näringen gör,
    # eftersom marken redan har flyttat det åt oss i hydros återinfiltration.
    #
    # Havsceller och sjöceller har `soil_water = 0` och därmed noll vattentak.
    # Det är hela regeln för att växter inte står i vatten: ingen artgräns,
    # ingen etableringsspärr, bara en resurs som saknas. Plantan som ändå
    # hamnar där växer inte, faller under svältgränsen och dör — samma väg ut
    # som torkan ger.
    for i in range(n):
        w_avail[i] = 0.0

    # --- 4. bladarean per cell och ljuset i skikt (0342) ------------------
    #
    # Samma skiktning som numpy-vägens `population._ljus_i_skikt`: bladen
    # jämnt från marken till höjden, Beer i bladarean ovanför, och skiktens
    # fångst delad efter bladtätheten. Plantorna grupperas per cell i
    # stigande ordning och sorteras stabilt efter fallande höjd, alltså samma
    # ordning som `np.lexsort`, så att summorna går i samma ordning.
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

    # --- 5. allokering -------------------------------------------------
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

    # Transpirationen per cell (0285, FAO-56 dubbla Kc och AquaCrop): bladens
    # täckning gånger Kcb · ET₀, gånger rotzonens stressfaktor
    # Ks = markvatten / ((1 − p) · TAW), högst 1, och högst det vatten som
    # finns. Räknas ur markvattnet före plantornas uttag, som numpy-vägen.
    tr_c = np.zeros(n_cells, np.float64)
    if w_per_kg > 0.0:
        for c in range(n_cells):
            if cellacc[c] > 0.0:
                sw = soil_water[c]
                if sw < 0.0:
                    sw = 0.0
                ks = sw / ks_taw if ks_taw > 0.0 else 1.0
                if ks > 1.0:
                    ks = 1.0
                tp = tr_full * (1.0 - np.exp(-k_ext * lam[c])) * ks
                tr_c[c] = tp if tp < sw else sw

    # --- 6. ljus och tillväxt --------------------------------------------
    for i in range(n):
        dm_out[i] = 0.0
        grow_out[i] = 0
        if not holds[i]:
            continue
        sl = fl[i]
        c = cells[i]
        # Ljuset ur instrålningen (0267): cellen fångar 1 − exp(−k Λ) av
        # `L_cell`, som nu är inkomsten vid full fångst, och fångsten delas
        # efter blad · skugga. Samma uttryck som numpy-vägen.
        d = cellacc[c]
        if d > 0.0:
            light = L_cell * (1.0 - np.exp(-k_ext * lam[c])) * eff[i] / d * (1.0 - 1e-12)
        else:
            light = 0.0

        # Vattnet begränsar kolets inkomst (0270): A = min(ljus, Tr /
        # w_per_kg). Plantans transpiration Tr är cellens delad efter
        # blad · skugga, som ljuset (0285). Den transpireras oavsett om plantan
        # växer. w_per_kg <= 0 betyder att vatten inte är en resurs i den här
        # världen (platt värld utan hydrologi). Samma uttryck som numpy-vägen.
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
        # Nettoproduktionen (0293): brutto minus underhållsrespirationen,
        # gånger 1/(1 + tillväxtrespirationen). Samma uttryck som numpy-vägen.
        netto = light - resp[i]
        if netto < 0.0:
            # Svälten (0294): underskottet betalas med vävnad. Plantan krymper
            # proportionellt i alla fack, strukturandelen står kvar, och den
            # förbrukade vävnadens kväve går till reserven. Samma uttryck som
            # numpy-vägen.
            m_i = m[i]
            if m_i > 0.0:
                ny = _store_down(m_i + netto if m_i + netto > 0.0 else 0.0)
                f = (m_i - ny) / m_i
                Dk = np.float64(leaf_deficit[sl])
                n_vav = m_i * cost[i] - Dk * (NUTRIENT_PER_KG_LABILE - NUTRIENT_PER_KG_STRUCT)
                if n_vav < 0.0:
                    n_vav = 0.0
                reserve[sl] = reserve[sl] + f * n_vav
                root_mass[sl] = np.float32(np.float64(root_mass[sl]) * (1.0 - f))
                leaf_deficit[sl] = np.float32(Dk * (1.0 - f))
                mass[sl] = np.float32(ny)
                energy[sl] = np.float32(ny * e_labile * (1.0 - np.float64(structure[sl])))
                svalt_out[i] = m_i - ny
                m[i] = ny
            netto = 0.0
        netto = netto * npp_frac
        vatten_satte = w_cap < netto
        kol_in = w_cap if vatten_satte else netto

        c_cap = seed_cap_mult * np.float64(seed_mass[sl])
        head_c = c_cap - carbon[sl]
        if head_c < 0.0:
            head_c = 0.0
        to_carbon = kol_in * alloc[i]
        if to_carbon > head_c:
            to_carbon = head_c
        carbon[sl] = carbon[sl] + to_carbon
        light_growth = kol_in - to_carbon

        res = reserve[sl]
        adult = np.float64(adult_mass[sl])
        if adult < 1e-12:
            adult = 1e-12
        if not (m[i] < adult and res > 0.0 and light_growth > 0.0):
            continue
        cst = cost[i]
        # Återväxten går till bladen först (0262): så länge bladunderskottet
        # finns byggs skottets del som blad, labil vävnad, som kostar
        # `(1 − ρ) · s · ΔN` mer näring per kilo än plantans medel.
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
        # Vem som band: 1 näring, 2 ljus, 3 vatten. Kolet (ljus och vatten)
        # mot näringen; vatten när vattnet satte kolets inkomst (0270).
        if light_growth < dm_nutrient:
            grow_out[i] = 3 if vatten_satte else 2
        else:
            grow_out[i] = 1
        want = adult - m[i]
        if dm_nutrient < want:
            want = dm_nutrient
        if light_growth < want:
            want = light_growth
        stored = _store_down(m[i] + want)
        dm = stored - m[i]
        if dm <= 0.0:
            continue
        dm_out[i] = dm
        # Bladunderskottet minskar med skottets tillskott gånger s, och det
        # lagrade värdet avrundas uppåt så att det bokförda tillskottet av
        # blad aldrig överstiger det reserven betalade för.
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

    # --- 7. summorna, seriellt och i slotordning -------------------------
    produced = 0.0
    taken = 0.0
    died = 0.0
    n_grow = 0
    light_lim = 0
    water_lim = 0
    transpired = 0.0
    for i in range(n):
        produced += dm_out[i]
        taken += dm_out[i] * cost[i]
        if w_per_kg > 0.0:
            transpired += wc_out[i]
        g = grow_out[i]
        if g != 0:
            n_grow += 1
            if g == 2:
                light_lim += 1
            elif g == 3:
                water_lim += 1
        if dying_out[i] != 0:
            dv = np.float64(mass[fl[i]])
            if dv > 0.0:
                died += dv

    ll = np.float64(light_lim) / np.float64(n_grow) if n_grow > 0 else 0.0
    wl = np.float64(water_lim) / np.float64(n_grow) if n_grow > 0 else 0.0
    return (shed_total, n_age, n_starve, produced, taken, died, ll, wl,
            transpired, row_plant, row_cell, row_share)


growth_kernel = _njit(cache=True, nogil=True)(_growth_kernel_impl)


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
