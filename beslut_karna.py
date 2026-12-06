"""
Valet och efterarbetet i beslutspasset i numbakärnor över alla djur
(P12 E4a, 0433).

`Agent.plan_actions` äger semantiken: `styrning.valj`, `Agent._valj_anspravk`
och efterarbetet i slutet av `plan_actions`. Kärnorna gör samma räkning i
samma ordning, djur för djur, och ska vara bitlika med dem (prövade med
`runs/takter/beslutkoll.py`, med bitprovet och med sluttillståndet bitvis).
Samma grund som kroppens och rörelsens kärnor (`kropp_karna.py`,
`rorelse_karna.py`):
- uttrycken i samma ordning;
- `max` och `clamp` med Pythons semantik;
- `math`-funktionerna till samma libm;
- inga importerade konstanter. `kostnad_vag_kernel` importeras och bakas in
  i cachen: ändras den, ska cachen för den här modulen tas bort.

Gången (`valj_alla`):
1. Anspråken, som `Agent._plan_fore_valet` har samlat djur för djur, packas
   till `A` (djur × anspråk × fält) med namnen som koder (`NAMN`).
2. `valj_kernel` väljer vinnaren och bygger kandidaterna för vägen: den egna
   bäringen, sektorernas mitt och den bundna bäringen.
3. Kandidaternas cosinus och sinus räknas i numpy över hela matrisen, som
   `Agent._kostnad_vag` gör per djur. Numpy kan räkna dem med SIMD och ge
   andra bitar än libm, så de räknas inte i kärnan
   (`docs/varldens-skala.md` 2.5, fällorna).
4. `vag_kernel` räknar vägkostnaden (`kostnad_vag_kernel`), profilen,
   bundenhetens marginal och efterarbetet.

Det som är eget här:
- `x % 2π` på flyttal räknar numba som CPython (`fmod` och teckenrättelse
  efter divisorn), som i `rorelse_karna._signed_angle`.
- Poängen är `λ^(N − nivå) · styrka` med libm:s `pow`, som Pythons
  `float ** int`.
- Sektorernas vinklar och födoaggregat är float32. Vinklarna lyfts till
  float64 före räkningen, som `float(a)`. Födan per sektor (`_dir_food`)
  räknas i float32 med numpys klämning (`a > b ? a : b`, NaN igenom).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from fauna_karnor import kostnad_vag_kernel

# Anspråkens namn som koder ägs av faunans tabell, där `_sittande` och
# `_bunden_namn` lagras som koder (0436).
import fauna_tabell as ft
from fauna_tabell import ANSPRAK_NAMN as NAMN, ANSPRAK_KOD as KOD

# --- Anspråkets fält (A) ------------------------------------------------------
A_KOD, A_NIVA, A_STYRKA, A_BARING, A_THRUST_MIN, A_EXPL_MULT = range(6)
NA = 6

# --- Indata per djur (X) ------------------------------------------------------
(X_VILAR, X_SOVER, X_SITT, X_HEAD, X_X, X_Y, X_B_FINNS, X_B_BARING, X_B_KOD,
 X_B_HEAD, X_REF, X_HIND, X_VIKT, X_MARG, X_RACK, X_NPROV, X_HUNGER, X_DIET,
 X_B0, X_C0, X_MATE) = range(21)
NX = 21

# --- Utdata per djur (U) ------------------------------------------------------
U_TURN, U_THRUST, U_ALLOW_MOVE, U_ALLOW_EAT, U_EXPLORE, U_VACKT = range(6)
NU = 6


@njit(inline="always")
def _pmax(a, b):
    return b if b > a else a


@njit(inline="always")
def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


@njit(cache=True)
def valj_kernel(A, nA, X, ANG, nang, vackare, lam, n_niv, hyst,
                VIN, KAND, NK, BB, BV):
    """
    `styrning.valj` och kandidaterna i `Agent._valj_anspravk`, alla djur.

    Den vilande (`X_VILAR`) får bara väckarna (`vackare[kod]`), som filtret i
    `plan_actions`. Ordningen bland anspråken är listans, så det första med
    högst poäng vinner.

    Ut: `VIN` vinnarens plats i `A` (−1 utan vinnare), `KAND` kandidaterna i
    normerat kursfel, `NK` deras antal (0 när djuret saknar sektorer), `BB`
    om den sista kandidaten är den bundna bäringen, `BV` kandidaternas vinkel
    i världen (`b · π + kurs`).
    """
    n = X.shape[0]
    pi = math.pi
    tva_pi = 2.0 * math.pi
    for i in range(n):
        vilar = X[i, X_VILAR] != 0.0
        sitt = X[i, X_SITT]
        bast = -1
        bast_p = 0.0
        for k in range(nA[i]):
            if vilar and not vackare[np.int64(A[i, k, A_KOD])]:
                continue
            st = A[i, k, A_STYRKA]
            if st <= 0.0:
                continue
            p = math.pow(lam, n_niv - A[i, k, A_NIVA]) * st
            if A[i, k, A_KOD] == sitt:
                p *= hyst
            if p > bast_p:
                bast_p = p
                bast = k
        VIN[i] = bast
        NK[i] = 0
        BB[i] = False
        if bast < 0:
            continue
        na = nang[i]
        if na <= 1:
            continue
        KAND[i, 0] = A[i, bast, A_BARING]
        for j in range(na):
            KAND[i, 1 + j] = ((np.float64(ANG[i, j]) + pi) % tva_pi - pi) / pi
        nk = na + 1
        if X[i, X_B_FINNS] != 0.0 and A[i, bast, A_KOD] == X[i, X_B_KOD]:
            # Den bundna bäringen är lagrad i kroppsram från förra ticket och
            # roteras med kursändringen sedan dess.
            d = X[i, X_HEAD] - X[i, X_B_HEAD]
            KAND[i, nk] = ((X[i, X_B_BARING] * pi - d + pi) % tva_pi - pi) / pi
            BB[i] = True
            nk += 1
        NK[i] = nk
        h = X[i, X_HEAD]
        for j in range(nk):
            BV[i, j] = KAND[i, j] * pi + h


@njit(cache=True)
def vag_kernel(A, X, T4, VIN, KAND, NK, BB, CA, SA, AB, AC, nfood,
               CS, RS, W, H, rc_cell, Rhex, xm, zm, water, thr,
               U, PROF, BIAS, DF):
    """
    Vägen till vinnarens mål och efterarbetet, alla djur.

    Vägen (`Agent._valj_anspravk`): `styrka · cos(Δ) − vikt · kostnad(b)` över
    kandidaterna, med kostnaden ur `kostnad_vag_kernel`. Den bundna bäringen
    står kvar om den bästa inte är bättre med marginalen. Vinnarens
    `thrust_min` och `explore_mult` tillämpas.

    Efterarbetet (slutet av `plan_actions`): väckningen, den vilandes nollor,
    födan under djuret och per sektor, utforskningens dämpning och
    parningssökets golv.

    `T4` är nätets avkodade `(thrust, allow_move, allow_eat, explore_drive)`.
    Ut: `U` planen och `_vackt`, `PROF` profilen per kandidat, `BIAS` den
    valda bäringen (gäller när `NK > 0`), `DF` födan per sektor (float32).
    """
    n = X.shape[0]
    pi = math.pi
    noll32 = np.float32(0.0)
    ett32 = np.float32(1.0)
    for i in range(n):
        thrust = T4[i, 0]
        allow_move = T4[i, 1]
        allow_eat = T4[i, 2]
        explore = T4[i, 3]
        turn = 0.0
        v = VIN[i]
        if v >= 0:
            st = A[i, v, A_STYRKA]
            bias = A[i, v, A_BARING]
            nk = NK[i]
            if nk > 0:
                kost = kostnad_vag_kernel(
                    X[i, X_X], X[i, X_Y], CA[i, :nk], SA[i, :nk], X[i, X_RACK],
                    np.int64(X[i, X_NPROV]), CS, RS, W, H, rc_cell, Rhex, xm,
                    zm, water, thr, X[i, X_REF], X[i, X_HIND])
                vikt = X[i, X_VIKT]
                har_bb = BB[i]
                bb = KAND[i, nk - 1]
                basta_v = 0.0
                basta_b = 0.0
                forsta = True
                v_bunden = 0.0
                har_vb = False
                for j in range(nk):
                    b = KAND[i, j]
                    val = st * math.cos((b - bias) * pi) - vikt * kost[j]
                    PROF[i, j] = val
                    if har_bb and b == bb:
                        v_bunden = val
                        har_vb = True
                    if forsta or val > basta_v:
                        basta_v = val
                        basta_b = b
                        forsta = False
                marg = X[i, X_MARG] * st
                if har_vb and basta_v - v_bunden < marg:
                    bias = bb
                else:
                    bias = basta_b
                BIAS[i] = bias
            tmin = A[i, v, A_THRUST_MIN]
            if tmin > 0.0:
                thrust = _clamp(_pmax(thrust, tmin), 0.0, 1.0)
            explore = explore * A[i, v, A_EXPL_MULT]
            turn = _clamp(bias, -1.0, 1.0)

        U[i, U_VACKT] = 1.0 if (X[i, X_SOVER] != 0.0 and v >= 0) else 0.0
        if X[i, X_VILAR] != 0.0 and v < 0:
            thrust = 0.0
            allow_move = 0.0
            allow_eat = 0.0
            explore = 0.0

        hunger = X[i, X_HUNGER]
        diet = X[i, X_DIET]
        w_ort = math.pow(1.0 - diet, 0.7)
        w_as = math.pow(diet, 0.7)
        food_local = _clamp(X[i, X_B0] * w_ort + X[i, X_C0] * w_as, 0.0, 1.0)
        w_ort32 = np.float32(w_ort)
        w_as32 = np.float32(w_as)
        for j in range(nfood[i]):
            f = AB[i, j] * w_ort32 + AC[i, j] * w_as32
            if not math.isnan(f):
                f = f if f > noll32 else noll32
                f = f if f < ett32 else ett32
            DF[i, j] = f

        explore = explore * (1.0 - hunger * food_local)
        if X[i, X_MATE] != 0.0:
            explore = _pmax(explore, 1.0 - hunger)

        U[i, U_TURN] = turn
        U[i, U_THRUST] = thrust
        U[i, U_ALLOW_MOVE] = allow_move
        U[i, U_ALLOW_EAT] = allow_eat
        U[i, U_EXPLORE] = explore


def _ur_raden(rad, k_n, k0):
    """
    Ett sektorfält ur djurens rader: matrisen `(n, längsta)` i float32 och
    längderna, som `_stapla` ger dem.
    """
    langd = rad[:, k_n].astype(np.int64)
    bredd = max(1, int(langd.max()) if langd.size else 1)
    return (np.ascontiguousarray(rad[:, k0:k0 + bredd], dtype=np.float32),
            langd)


def _stapla(lst, n):
    """
    En lista med en float32-array eller `None` per djur blir en matris
    `(n, längsta)` och längderna. Olika långa rader fylls med nollor.
    """
    try:
        M = np.array(lst, dtype=np.float32)
    except (ValueError, TypeError):
        M = None
    if M is not None and M.ndim == 2 and M.shape[0] == n:
        return M, np.full(n, M.shape[1], dtype=np.int64)
    langd = np.array([0 if v is None else len(v) for v in lst], dtype=np.int64)
    M = np.zeros((n, max(1, int(langd.max()) if n else 1)), dtype=np.float32)
    for i, v in enumerate(lst):
        if langd[i]:
            M[i, :langd[i]] = v
    return M, langd


def valj_alla(world, alive, fore, BC, T4, rad, XP, vackare, lam, n_niv, hyst):
    """
    Valet och efterarbetet för alla djur i `alive`.

    `fore[i]` är `(anspråk, Tloc)` ur `Agent._plan_fore_valet`, `BC` födan
    och kadavren i cellen per djur, `XP` kolumnerna `X_REF`–`X_DIET` räknade
    i svep ur tabellen (0451: kroppens djup, flytkraftens hinder,
    vägkostnadens tal, hungern och kosten), `T4` nätets
    avkodade `(thrust, allow_move, allow_eat, explore_drive)` per djur,
    `rad` djurens rader ur faunans tabell (`fauna_tabell`, 0435–0436):
    läget, kursen och beslutens tillstånd,
    `vackare` namnen som väcker den vilande, och `lam`, `n_niv`, `hyst`
    trappans tal ur `styrning`. Världen ska vara den öppna regionen med
    vatten (`world.drainage`); anroparen vaktar det.

    Returnerar `(VIN, VKOD, U, KAND, PROF, NK, BIAS, DF, nfood, nang)`, där
    `VKOD` är vinnarens kod (0 utan vinnare). Inget skrivs i djuren här;
    det gör anroparen.
    """
    n = len(alive)
    flat = []
    ant = []
    for anskrav, _Tloc in fore:
        for k in anskrav:
            flat.append((KOD[k[0]], k[1], k[2], k[3], k[4], k[5]))
        ant.append(len(anskrav))
    nA = np.array(ant, dtype=np.int64)
    X = np.zeros((n, NX), dtype=np.float64)
    X[:, X_REF:X_DIET + 1] = XP
    # Kroppens djup behövs bara för den som har ett anspråk.
    X[nA == 0, X_REF] = 0.0
    X[:, X_B0] = BC[:, 0]
    X[:, X_C0] = BC[:, 1]
    # Det tabellen äger läses ur raderna, utan insamling per djur.
    X[:, X_X] = rad[:, ft.K_X]
    X[:, X_Y] = rad[:, ft.K_Y]
    X[:, X_HEAD] = rad[:, ft.K_HEAD]
    X[:, X_VILAR] = rad[:, ft.K_VILAR]
    X[:, X_SOVER] = rad[:, ft.K_SOVER]
    X[:, X_SITT] = rad[:, ft.K_SITTANDE]
    _bb = rad[:, ft.K_BUNDEN_BARING]
    _finns = ~np.isnan(_bb)
    X[:, X_B_FINNS] = _finns
    X[:, X_B_BARING] = np.where(_finns, _bb, 0.0)
    X[:, X_B_KOD] = rad[:, ft.K_BUNDEN_NAMN]
    X[:, X_B_HEAD] = rad[:, ft.K_BUNDEN_HEADING]
    X[:, X_MATE] = rad[:, ft.K_MATE_SEARCH]
    rad0 = rad
    A = np.zeros((n, max(1, int(nA.max()) if n else 1), NA), dtype=np.float64)
    if flat:
        start = np.cumsum(nA) - nA
        rad = np.repeat(np.arange(n), nA)
        A[rad, np.arange(rad.shape[0]) - start[rad]] = np.array(flat, dtype=np.float64)

    # Sektorfälten ur djurens rader (0455). Har något djur fler sektorer
    # än raden rymmer (längden −1) samlas fälten ur djuren som förut.
    _len = rad0[:, ft.K_SEK_NB:ft.K_SEK_NANG + 1]
    if n and _len.min() < 0.0:
        angs = []
        aBs = []
        aCs = []
        for a in alive:
            sn = getattr(a, "sensors", None)
            angs.append(getattr(sn, "_acc_dir_ang", None))
            aBs.append(getattr(sn, "_acc_dir_B", None))
            aCs.append(getattr(sn, "_acc_dir_C", None))
        ANG, nang = _stapla(angs, n)
        AB, nB = _stapla(aBs, n)
        AC, nC = _stapla(aCs, n)
    else:
        AB, nB = _ur_raden(rad0, ft.K_SEK_NB, ft.K_SEK_B)
        AC, nC = _ur_raden(rad0, ft.K_SEK_NC, ft.K_SEK_C)
        ANG, nang = _ur_raden(rad0, ft.K_SEK_NANG, ft.K_SEK_ANG)
    nfood = np.where((nB == nC) & (nB > 1), nB, 0)

    vk = np.zeros(len(NAMN), dtype=np.bool_)
    for namn in vackare:
        vk[KOD[namn]] = True

    K = ANG.shape[1] + 2
    VIN = np.empty(n, dtype=np.int64)
    NK = np.empty(n, dtype=np.int64)
    BB = np.empty(n, dtype=np.bool_)
    KAND = np.zeros((n, K), dtype=np.float64)
    BV = np.zeros((n, K), dtype=np.float64)
    valj_kernel(A, nA, X, ANG, nang, vk, float(lam), float(n_niv), float(hyst),
                VIN, KAND, NK, BB, BV)

    CA = np.cos(BV)
    SA = np.sin(BV)

    G = world.grid
    xm, zm = G._mitt_xz
    U = np.empty((n, NU), dtype=np.float64)
    PROF = np.zeros((n, K), dtype=np.float64)
    BIAS = np.zeros(n, dtype=np.float64)
    DF = np.zeros((n, min(AB.shape[1], AC.shape[1])), dtype=np.float32)
    vag_kernel(A, X, T4, VIN, KAND, NK, BB, CA, SA, AB, AC, nfood,
               float(G.COL_SPACING), float(G.ROW_SPACING), int(G.width),
               int(G.height), G.rc_cell, int(G.radie), int(xm), int(zm),
               world.water, float(world.WP.submerged_threshold),
               U, PROF, BIAS, DF)
    VKOD = np.where(VIN >= 0, A[np.arange(n), np.maximum(VIN, 0), A_KOD], 0.0)
    return VIN, VKOD, U, KAND, PROF, NK, BIAS, DF, nfood, nang
