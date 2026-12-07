"""
Anspråken i en kärna över faunans tabell (P12 E4b–E4c, 0457).

`Agent._plan_fore_valet` samlar varje djurs anspråk på rörelseriktningen
och uppdaterar minnena. Den **äger semantiken**. Kärnan här gör samma
räkning för de djur vars väg genom den går att räkna ur kolumner, och
pekar ut de andra (`SPEC`), som passet låter gå genom
`_plan_fore_valet` som förut.

Ett djur går genom Python när något av det här gäller:
- det ser en artfrände som kan vara hot eller byte, eller som inte är
  med i passet;
- det har ett flockminne (`_flock_sett`) och ser ingen artfrände eller
  har inget sällskap: då slås minnet upp, och det kan strykas i;
- sektorfälten är olika långa eller för många för raden.

Urvalet görs innan något skrivs, så att ett djur aldrig räknas halvvägs.
Det får vara för stort, aldrig för litet.

Det hörda ropet (`_hort`) räknas här sedan 0465: avsändarens affinitet
slås upp i flockens kanttabell (`FB_ID`, `FB_W`, `FB_OF`), ropet blir
grannminne åt flocken och mål åt sällskapet, och det glöms när djuret ser
en artfrände eller når platsen.

Parningsläget räknas här sedan 0466: partnern är grannen ur synrundan om
den också är i parningsläge och har den andra rollen (bärare eller
inte), och anspråket bär driften (`styrning.parningsdrift`) gånger
närheten. Parningstermerna (`last_mate_terms`) skrivs i `MT`, och passet
bygger ordboken ur dem.

Kärnan skriver det `_plan_fore_valet` skriver: grannminnet (`_nb_mem`),
sällskapsbehovet, det hörda ropet och `_mate_search`. Kolumner som Python lämnar orörda
lämnas orörda här också, så att raderna är lika bit för bit.

Allt kärnan läser kommer som argument: kolumnernas nummer i `Q`,
parametrarnas i `R`, konstanterna i `C`. Inget importeras, så
numbacachen kan inte baka in ett gammalt tal.

Uttrycken står i samma ordning som i `agent.py` och `styrning.py`, och
Pythons `min`, `max` och `%` skrivs ut med Pythons semantik.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

# --- Kolumnerna i faunans tabell (Q) ----------------------------------------
(Q_X, Q_Y, Q_HEAD, Q_VILAR, Q_LAST_SPEED, Q_MATE_SEARCH,
 Q_HIT_N, Q_HIT_NU, Q_HIT_ND, Q_HIT_SLOT, Q_HIT_ID,
 Q_NB_X, Q_NB_Y, Q_NB_H, Q_NB_ALDER, Q_NB_FINNS,
 Q_SALL_K, Q_SALL_X, Q_SALL_Y, Q_SALL_FINNS,
 Q_FA_X, Q_FA_Y, Q_FA_FINNS, Q_HORT_FINNS, Q_SBEHOV,
 Q_SEK_NB, Q_SEK_NC, Q_SEK_NANG, Q_SEK_B, Q_SEK_C, Q_SEK_ANG,
 Q_SVALT, Q_TB,
 Q_VG_N, Q_VG_X, Q_VG_Y,
 Q_SS_N, Q_SS_CX, Q_SS_CY, Q_SS_HX, Q_SS_HY,
 Q_HORT_X, Q_HORT_Y, Q_HORT_ID,
 Q_BM, Q_BM_FAST, Q_BM_SLOW, Q_RES_CAP, Q_REPRO_CD, Q_MATING, Q_BEARARE) = range(51)
NQ = 51

# --- Parametrarna (R) -------------------------------------------------------
(R_SOC, R_DIET, R_HUNT_EFF, R_HUNT_EXP, R_THREAT_MIN, R_PRED_MIN, R_MEM_LIM,
 R_RF, R_SB_TAU, R_TB_MIN, R_TB_SET, R_COLD,
 R_MREQ, R_RTAU, R_ARANGE, R_MRAD, R_ECAP) = range(17)
NR = 17

# --- Konstanterna (C) -------------------------------------------------------
(C_DT, C_DYGN, C_LU, C_NIVA_SVALT, C_NIVA_NEDKYLNING, C_NIVA_VARDAG,
 C_KOD_SVALT, C_KOD_NEDKYLNING, C_KOD_FODOSOK, C_KOD_TERMO, C_KOD_FLOCK,
 C_KOD_SALLSKAP,
 C_LEAN_DM, C_E_GLY, C_E_LIP, C_NIVA_PARNING, C_KOD_PARNING) = range(17)
NC = 17

# Parningstermerna i `MT` (0466), i `last_mate_terms`:s ordning; `MT_FINNS`
# är 1 när djuret var i parningsläge och termerna är skrivna.
MT_NAMN = ("n", "t_beredd", "massoverskott", "reservandel", "drift", "narhet",
           "dist", "styrka", "ensam", "d_inom3", "d_3_5", "d_5_8", "d_over8")
MT_FINNS = len(MT_NAMN)
NMT = MT_FINNS + 1

# Anspråkets fält, som `beslut_karna.A_*`.
A_KOD, A_NIVA, A_STYRKA, A_BARING, A_THRUST_MIN, A_EXPL_MULT = range(6)


@njit(inline="always")
def _pmax(a, b):
    # Pythons max(a, b): a om inte b > a.
    return b if b > a else a


@njit(inline="always")
def _pmin(a, b):
    # Pythons min(a, b): a om inte b < a.
    return b if b < a else a


@njit(inline="always")
def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


@njit(inline="always")
def _signed_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@njit(inline="always")
def _prod_fel(x, y, z):
    # Dekkers produkt: x·y − z exakt, där z är den avrundade produkten.
    t = x * 134217729.0
    xh = t - (t - x)
    xl = x - xh
    t = y * 134217729.0
    yh = t - (t - y)
    yl = y - yh
    return ((xh * yh - z) + xh * yl + xl * yh) + xl * yl


@njit
def _hypot(a, b):
    """
    `math.hypot(a, b)` som CPython räknar den (`vector_norm` i
    `mathmodule.c`, 3.10 och senare): skalning med en tvåpotens, kvadraterna
    summerade med dubbel längd och en korrektion av roten. C-bibliotekets
    `hypot`, som numba annars använder, skiljer i sista biten i omkring
    0,15 % av fallen. Prövad mot `math.hypot` i `runs/takter/hypotkoll.py`.
    """
    x0 = abs(a)
    x1 = abs(b)
    if math.isinf(x0) or math.isinf(x1):
        return math.inf
    if math.isnan(x0) or math.isnan(x1):
        return math.nan
    mx = x0 if x0 > x1 else x1
    if mx == 0.0:
        return mx
    efter = 1.0
    _m, e = math.frexp(mx)
    if e < -1023:
        # Subnormalt: skala upp med DBL_MIN först, som CPython.
        dmin = 2.2250738585072014e-308
        x0 = x0 / dmin
        x1 = x1 / dmin
        mx = mx / dmin
        efter = dmin
        _m, e = math.frexp(mx)
    scale = math.ldexp(1.0, -e)
    csum = 1.0
    frac1 = 0.0
    frac2 = 0.0
    for q in range(2):
        v = (x0 if q == 0 else x1) * scale
        hi = v * v
        lo = _prod_fel(v, v, hi)
        s = csum + hi
        slo = (csum - s) + hi
        csum = s
        frac1 += lo
        frac2 += slo
    h = math.sqrt(csum - 1.0 + (frac1 + frac2))
    hi = -h * h
    lo = _prod_fel(-h, h, hi)
    s = csum + hi
    slo = (csum - s) + hi
    csum = s
    frac1 += lo
    frac2 += slo
    v = csum - 1.0 + (frac1 + frac2)
    h += v / (2.0 * h)
    if efter != 1.0:
        return efter * (h / scale)
    return h / scale


@njit(cache=True)
def hypot_kernel(A, B, ut):
    """`_hypot` över arrayer, för jämförelsen mot `math.hypot`."""
    for i in range(A.shape[0]):
        ut[i] = _hypot(A[i], B[i])


@njit(inline="always")
def _lagg(A, nA, i, kod, niva, st, baring, tmin, emult):
    j = nA[i]
    A[i, j, A_KOD] = kod
    A[i, j, A_NIVA] = niva
    A[i, j, A_STYRKA] = st
    A[i, j, A_BARING] = baring
    A[i, j, A_THRUST_MIN] = tmin
    A[i, j, A_EXPL_MULT] = emult
    nA[i] = j + 1


@njit(cache=True)
def anspravk_kernel(T, P, rr, Q, R, C, TLOC, HUNGER, BAL, IDS, MM, FM,
                    s_alive, s_kind, s_id, rad_av_slot, A, nA, SPEC,
                    FB_ID, FB_W, FB_OF, MT):
    """
    Anspråken för djuren på raderna `rr` (se modulens text).

    `TLOC` är temperaturen där djuret står, `HUNGER` `Body.hunger()`, `BAL`
    bålens längd i meter (`balens_langd_m(max(1e-6, M_wet))`), `IDS`
    djurens id, `MM` parningsläget och `FM` om djuret har ett flockminne
    (`_flock_sett` och `_flock` båda icke-tomma). `s_alive`, `s_kind` och
    `s_id` är storens arrayer och `rad_av_slot` raden för djuret i en slot
    (−1 om sloten inte hör till ett djur i passet). `FB_ID`, `FB_W` och
    `FB_OF` är flockens kanttabell (`fauna_tabell.Flockblock`): id, affinitet
    och ordningstalet i `_flock` (0 = kanten finns inte där). `MT` får
    parningstermerna (`MT_NAMN`) för djuren i parningsläge.

    Skriver anspråken i `A` (djur × anspråk × fält) med antalet i `nA`, och
    `SPEC[i] = True` för de djur som ska gå genom `_plan_fore_valet`; för
    dem är inget skrivet.
    """
    n = rr.shape[0]
    n_store = s_alive.shape[0]
    dt = C[C_DT]
    LU = C[C_LU]
    k_b = Q[Q_SEK_B]
    k_c = Q[Q_SEK_C]
    k_ang = Q[Q_SEK_ANG]
    for i in range(n):
        r = rr[i]
        nA[i] = 0
        SPEC[i] = False
        MT[i, MT_FINNS] = 0.0
        x = T[r, Q[Q_X]]
        y = T[r, Q[Q_Y]]
        head = T[r, Q[Q_HEAD]]
        vilar = T[r, Q[Q_VILAR]] != 0.0
        soc = P[r, R[R_SOC]]
        N = T[r, Q[Q_HIT_N]]
        Nu = T[r, Q[Q_HIT_NU]]
        Nd = T[r, Q[Q_HIT_ND]]
        sall_finns = T[r, Q[Q_SALL_FINNS]] != 0.0

        # --- Grannen ur synrundan (`_resolve_detected_agent`) -------------
        det = -1
        okand = False
        if N > 0.5:
            slot = np.int64(T[r, Q[Q_HIT_SLOT]])
            hid = np.int64(T[r, Q[Q_HIT_ID]])
            if (slot >= 0 and slot < n_store and s_alive[slot]
                    and s_kind[slot] == 0):
                did = np.int64(s_id[slot])
                if (did > 0 and did != IDS[i]
                        and not (hid > 0 and did != hid)):
                    dr = rad_av_slot[slot]
                    if dr < 0:
                        okand = True
                    else:
                        det = dr

        # --- Vilka som går genom Python --------------------------------------
        nb_ = np.int64(T[r, Q[Q_SEK_NB]])
        nc_ = np.int64(T[r, Q[Q_SEK_NC]])
        na_ = np.int64(T[r, Q[Q_SEK_NANG]])
        sp = okand
        if nb_ < 0 or nc_ < 0 or na_ < 0:
            sp = True
        if nb_ > 0 and nc_ > 0 and na_ > 0 and (nc_ != nb_ or na_ < nb_):
            sp = True
        if det >= 0:
            if P[det, R[R_HUNT_EXP]] != P[r, R[R_HUNT_EXP]]:
                sp = True
            if P[det, R[R_HUNT_EFF]] >= P[r, R[R_THREAT_MIN]]:
                sp = True
            if P[r, R[R_HUNT_EFF]] >= P[r, R[R_PRED_MIN]]:
                sp = True
        if FM[i] and (det < 0 or not sall_finns):
            sp = True
        if sp:
            SPEC[i] = True
            continue

        # --- Grannminnet (`_nb_mem`) -----------------------------------------
        mem_lim = P[r, R[R_MEM_LIM]]
        if det >= 0:
            T[r, Q[Q_NB_X]] = T[det, Q[Q_X]]
            T[r, Q[Q_NB_Y]] = T[det, Q[Q_Y]]
            T[r, Q[Q_NB_H]] = T[det, Q[Q_HEAD]]
            T[r, Q[Q_NB_ALDER]] = 0.0
            T[r, Q[Q_NB_FINNS]] = 1.0
        elif T[r, Q[Q_NB_FINNS]] != 0.0:
            alder = T[r, Q[Q_NB_ALDER]] + 1.0
            if alder > mem_lim:
                T[r, Q[Q_NB_FINNS]] = 0.0
            else:
                v = T[r, Q[Q_LAST_SPEED]] * dt
                mh = T[r, Q[Q_NB_H]]
                T[r, Q[Q_NB_X]] = T[r, Q[Q_NB_X]] + v * math.cos(mh)
                T[r, Q[Q_NB_Y]] = T[r, Q[Q_NB_Y]] + v * math.sin(mh)
                T[r, Q[Q_NB_ALDER]] = alder

        # --- Sällskapsbehovet (0382) -----------------------------------------
        # Kontakten: de djuret såg, och den det senast hörde ropa
        # (`_flock.get(id, 0.0)`: första platsen med id:t, och dess affinitet
        # om kanten finns i `_flock`).
        kont = T[r, Q[Q_SALL_K]] if sall_finns else 0.0
        hort = T[r, Q[Q_HORT_FINNS]] != 0.0
        if hort:
            hid = np.int64(T[r, Q[Q_HORT_ID]])
            wf = 0.0
            for j in range(FB_ID.shape[1]):
                if FB_ID[r, j] == hid:
                    if FB_OF[r, j] > 0:
                        wf = FB_W[r, j]
                    break
            kont += wf
        und = 1.0 - _pmin(1.0, kont)
        beh = T[r, Q[Q_SBEHOV]]
        if math.isnan(beh):
            beh = und
        else:
            tau = P[r, R[R_SB_TAU]] * C[C_DYGN]
            beh = und + (beh - und) * math.exp(-dt / _pmax(tau, 1e-12))
        T[r, Q[Q_SBEHOV]] = beh

        # --- Minnet som granne åt flocken ------------------------------------
        nb = False
        nb_a = 0.0
        nb_d = 0.0
        nb_h = 0.0
        nb_trust = 0.0
        # Det hörda ropet (`_hort_anspravk`, 0376): glöms när djuret ser en
        # artfrände; annars, för det sällskapliga, riktning och avstånd till
        # platsen, utan kurs och med full tillit, och glömt inom en cell.
        if det >= 0:
            if hort:
                T[r, Q[Q_HORT_FINNS]] = 0.0
                hort = False
        elif soc > 0.5 and hort:
            dxm = T[r, Q[Q_HORT_X]] - x
            dym = T[r, Q[Q_HORT_Y]] - y
            dm = _hypot(dxm, dym)
            if dm <= 1.0:
                T[r, Q[Q_HORT_FINNS]] = 0.0
                hort = False
            else:
                rf = P[r, R[R_RF]]
                nb = True
                nb_a = math.atan2(dym, dxm)
                nb_d = dm / _pmax(rf, 1e-9)
                nb_h = math.nan
                nb_trust = 1.0
        if (det < 0 and not nb and T[r, Q[Q_NB_FINNS]] != 0.0
                and mem_lim > 0.0):
            dxm = T[r, Q[Q_NB_X]] - x
            dym = T[r, Q[Q_NB_Y]] - y
            dm = _hypot(dxm, dym)
            rf = P[r, R[R_RF]]
            if dm <= rf:
                nb = True
                nb_a = math.atan2(dym, dxm)
                nb_d = dm / _pmax(rf, 1e-9)
                nb_h = T[r, Q[Q_NB_H]]
                nb_trust = _pmax(0.0, 1.0 - T[r, Q[Q_NB_ALDER]]
                                 / _pmax(1.0, mem_lim))

        # --- Anspråken (`_samla_anspravk`) -----------------------------------
        T[r, Q[Q_MATE_SEARCH]] = 0.0
        svalt = T[r, Q[Q_SVALT]]

        # Födans bäring (`styrning.foda_signal`), i float32 som sektorfälten.
        har_foda = False
        bias_food = 0.0
        if not (vilar and not svalt > 0.0):
            if nb_ > 0 and nc_ > 0 and na_ > 0:
                diet = P[r, R[R_DIET]]
                herb32 = np.float32(math.pow(1.0 - diet, 0.7))
                scav32 = np.float32(math.pow(diet, 0.7))
                i_best = 0
                best = (np.float32(T[r, k_b]) * herb32
                        + np.float32(T[r, k_c]) * scav32)
                if not math.isnan(best):
                    for j in range(1, nb_):
                        f = (np.float32(T[r, k_b + j]) * herb32
                             + np.float32(T[r, k_c + j]) * scav32)
                        if math.isnan(f):
                            best = f
                            i_best = j
                            break
                        if f > best:
                            best = f
                            i_best = j
                if np.float64(best) > 0.05:
                    har_foda = True
                    bias_food = _clamp(
                        _signed_angle(T[r, k_ang + i_best]) / math.pi,
                        -1.0, 1.0)

        if har_foda and svalt > 0.0:
            _lagg(A, nA, i, C[C_KOD_SVALT], C[C_NIVA_SVALT], svalt, bias_food,
                  0.90, 0.10)

        # Värmens bäring.
        Tb = T[r, Q[Q_TB]]
        Tb_min = P[r, R[R_TB_MIN]]
        if Tb >= Tb_min:
            ned = 0.0
        else:
            ned = _clamp((Tb_min - Tb) / 10.0, 0.0, 1.0)
        har_varme = False
        bias_varme = 0.0
        stress = 0.0
        if not (vilar and not ned > 0.0) and T[r, Q[Q_VG_N]] > 0.0:
            Tb_set = P[r, R[R_TB_SET]]
            stress = _clamp((Tb_set - TLOC[i]) / Tb_set, 0.0, 1.0)
            gx = T[r, Q[Q_VG_X]]
            gy = T[r, Q[Q_VG_Y]]
            if abs(gx) + abs(gy) > 1e-9:
                har_varme = True
                bias_varme = _clamp(
                    _signed_angle(math.atan2(gy, gx)) / math.pi, -1.0, 1.0)

        if har_varme and ned > 0.0:
            _lagg(A, nA, i, C[C_KOD_NEDKYLNING], C[C_NIVA_NEDKYLNING], ned,
                  bias_varme, 0.60, 0.30)

        # --- Parningen (0466; `_evaluate_local_agent_drives` och nivå 5) ----
        # Räknas också för den vilande, som i `_samla_anspravk`; valet
        # filtrerar bort anspråket.
        if MM[i]:
            mate = (det >= 0 and T[det, Q[Q_MATING]] != 0.0
                    and (T[r, Q[Q_BEARARE]] != 0.0)
                    != (T[det, Q[Q_BEARARE]] != 0.0))
            if mate:
                dx = T[det, Q[Q_X]] - x
                dy = T[det, Q[Q_Y]] - y
                d2 = dx * dx + dy * dy
                dist = math.sqrt(d2) if d2 > 0.0 else 0.0
                err = _signed_angle(math.atan2(dy, dx) - head)
                mreq = P[r, R[R_MREQ]]
                # `Body.M_lean_wet`, `Body.reserve_frac`.
                Ml = T[r, Q[Q_BM]] / C[C_LEAN_DM]
                rc = T[r, Q[Q_RES_CAP]]
                cap = rc if rc != 0.0 else P[r, R[R_ECAP]]
                Ecap = cap * (Ml if Ml > 1e-9 else 1e-9)
                if Ecap <= 1e-9:
                    resf = 0.0
                else:
                    rq = (T[r, Q[Q_BM_FAST]] * C[C_E_GLY]
                          + T[r, Q[Q_BM_SLOW]] * C[C_E_LIP]) / Ecap
                    resf = 0.0 if rq < 0.0 else (1.0 if rq > 1.0 else rq)
                mov = (Ml - mreq) / _pmax(mreq, 1e-9)
                # `styrning.parningsdrift`.
                tb = _pmax(0.0, -T[r, Q[Q_REPRO_CD]])
                tf = tb / (tb + _pmax(P[r, R[R_RTAU]], 1e-9))
                drift = tf * _pmin(_clamp(mov, 0.0, 1.0), _clamp(resf, 0.0, 1.0))
                # `styrning.narhet`.
                d_ak = P[r, R[R_ARANGE]]
                d_no = P[r, R[R_MRAD]]
                if dist <= d_ak:
                    nar = 1.0
                elif dist >= d_no:
                    nar = 0.0
                else:
                    nar = (d_no - dist) / _pmax(d_no - d_ak, 1e-9)
                st = drift * nar
                MT[i, 0] = 1.0
                MT[i, 1] = _pmax(0.0, -T[r, Q[Q_REPRO_CD]])
                MT[i, 2] = mov
                MT[i, 3] = resf
                MT[i, 4] = drift
                MT[i, 5] = nar
                MT[i, 6] = dist
                MT[i, 7] = st
                MT[i, 8] = 0.0
                MT[i, 9] = 1.0 if dist <= 3.0 else 0.0
                MT[i, 10] = 1.0 if 3.0 < dist <= 5.0 else 0.0
                MT[i, 11] = 1.0 if 5.0 < dist <= 8.0 else 0.0
                MT[i, 12] = 1.0 if dist > 8.0 else 0.0
                MT[i, MT_FINNS] = 1.0
                _lagg(A, nA, i, C[C_KOD_PARNING], C[C_NIVA_PARNING], st,
                      _clamp(err / math.pi, -1.0, 1.0), 0.95, 0.0)
            else:
                for j in range(MT_FINNS):
                    MT[i, j] = 0.0
                MT[i, 8] = 1.0
                MT[i, MT_FINNS] = 1.0
                T[r, Q[Q_MATE_SEARCH]] = 1.0

        if vilar:
            continue

        if har_foda:
            st = _clamp(HUNGER[i], 0.0, 1.0)
            if st > 0.0:
                _lagg(A, nA, i, C[C_KOD_FODOSOK], C[C_NIVA_VARDAG], st,
                      bias_food, 0.0, 1.0)

        if har_varme:
            st = P[r, R[R_COLD]] * stress
            if st > 0.0:
                _lagg(A, nA, i, C[C_KOD_TERMO], C[C_NIVA_VARDAG], st,
                      bias_varme, 0.0, 1.0)

        # --- Flocken (`_flock_anspravk`) -------------------------------------
        if N > 0.5 or nb:
            vikt = 1.0
            har_kurs = False
            head_mem = 0.0
            if N > 0.5:
                a_hit = head + (2.0 * math.pi * Nu)
                Nd_f = Nd
                if det >= 0:
                    har_kurs = True
                    head_mem = T[det, Q[Q_HEAD]]
                trust = 1.0
            else:
                a_hit = nb_a
                Nd_f = nb_d
                har_kurs = True
                head_mem = nb_h
                trust = nb_trust
            err = _signed_angle(a_hit - head)
            b_granne = _clamp(err / math.pi, -1.0, 1.0) * trust
            rf_m = P[r, R[R_RF]] * LU
            REP = BAL[i] / _pmax(rf_m, 1e-9)
            soc_bias = 2.0 * soc - 1.0
            tecken = -1.0 if soc_bias < 0.0 else 1.0
            ex = 0.0
            ey = 0.0
            if Nd_f < REP:
                w = 1.0 - (Nd_f / REP)
                if not w <= 0.0:
                    a_ = (-b_granne) * math.pi
                    ex += w * math.cos(a_)
                    ey += w * math.sin(a_)
            else:
                wcoh = _clamp((Nd_f - REP) / _pmax(1e-6, 1.0 - REP), 0.0, 1.0)
                b_koh = b_granne
                ss_n = T[r, Q[Q_SS_N]]
                if ss_n >= 0.0 and soc_bias > 0.0:
                    if ss_n > 0.0:
                        cx = T[r, Q[Q_SS_CX]]
                        cy = T[r, Q[Q_SS_CY]]
                        if abs(cx) + abs(cy) > 1e-9:
                            b_koh = _clamp(
                                _signed_angle(math.atan2(cy, cx)) / math.pi,
                                -1.0, 1.0)
                        hx = T[r, Q[Q_SS_HX]]
                        hy = T[r, Q[Q_SS_HY]]
                        if T[r, Q[Q_FA_FINNS]] != 0.0:
                            fx = T[r, Q[Q_FA_X]]
                            fy = T[r, Q[Q_FA_Y]]
                            if (abs(fx) + abs(fy)) > 1e-9:
                                hx = fx
                                hy = fy
                        if abs(hx) + abs(hy) > 1e-9:
                            b_ali = _clamp(
                                _signed_angle(math.atan2(hy, hx)) / math.pi,
                                -1.0, 1.0)
                            w = abs(soc_bias) * (4.0 * wcoh * (1.0 - wcoh))
                            if not w <= 0.0:
                                a_ = (tecken * b_ali) * math.pi
                                ex += w * math.cos(a_)
                                ey += w * math.sin(a_)
                elif har_kurs and soc_bias > 0.0 and head_mem == head_mem:
                    errA = _signed_angle(head_mem - head)
                    w = vikt * abs(soc_bias) * (4.0 * wcoh * (1.0 - wcoh))
                    if not w <= 0.0:
                        a_ = (tecken * _clamp(errA / math.pi, -1.0, 1.0)) * math.pi
                        ex += w * math.cos(a_)
                        ey += w * math.sin(a_)
                w = vikt * abs(soc_bias) * wcoh
                if not w <= 0.0:
                    a_ = (tecken * b_koh) * math.pi
                    ex += w * math.cos(a_)
                    ey += w * math.sin(a_)
            rl = _hypot(ex, ey)
            if not rl <= 1e-12:
                bias = _clamp(math.atan2(ey, ex) / math.pi, -1.0, 1.0)
                st = _clamp(rl, 0.0, 1.0)
                if not st <= 0.0:
                    _lagg(A, nA, i, C[C_KOD_FLOCK], C[C_NIVA_VARDAG], st, bias,
                          0.0, 1.0)

        # --- Sällskapet (`_sallskap_anspravk`) -------------------------------
        sb = 2.0 * soc - 1.0
        st = beh * sb
        # Målet: de djuret ser, annars platsen för ropet det hörde.
        if not st <= 0.0 and (sall_finns or hort):
            if sall_finns:
                dxm = T[r, Q[Q_SALL_X]] - x
                dym = T[r, Q[Q_SALL_Y]] - y
            else:
                dxm = T[r, Q[Q_HORT_X]] - x
                dym = T[r, Q[Q_HORT_Y]] - y
            if not _hypot(dxm, dym) * LU <= BAL[i]:
                baring = math.atan2(dym, dxm)
                bias = _clamp(_signed_angle(baring - head) / math.pi, -1.0, 1.0)
                _lagg(A, nA, i, C[C_KOD_SALLSKAP], C[C_NIVA_VARDAG],
                      _pmin(1.0, st), bias, 0.0, 1.0)
