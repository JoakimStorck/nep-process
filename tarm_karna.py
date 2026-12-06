"""
Tarmens kärnor (P12, 0442–): tarmens tömning och smältningen över alla djur
på faunans tabell.

`Agent.tarm_tom` **äger semantiken** för tömningen; kärnan ska ge samma
resultat bitvis. Tabellens kolumnindex tas som argument, så att kärnan inte
bakar in dem i numbacachen.
"""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def tom_kernel(T, rr, k_F, k_assim, k_M, k_Mfast, k_Mslow, k_Npool,
               lean, glyc_w, adipose, ret_coef, ret_exp, dt_h):
    """
    Tarmens tömning under ticken (0392), som `Agent.tarm_tom`:
    `F ← F · exp(−dt / τ')`, `τ' = τ(M_wet) · (1 − a/2)`, där `a` är den
    senast uppmätta assimilationsandelen klämd till 0,02–1.

    `dt_h` är ticken i timmar, räknad av anroparen som `dt / DYGN · 24`.
    Den våta massan summeras som `Body.M_wet`: mager, reserv, kväveförråd.
    """
    for i in range(rr.shape[0]):
        r = rr[i]
        F = T[r, k_F]
        if F <= 0.0:
            continue
        a = T[r, k_assim]
        if not (a > 0.02):          # max(0.02, a)
            a = 0.02
        if a > 1.0:                 # min(1.0, ·)
            a = 1.0
        M_wet = (T[r, k_M] / lean
                 + (T[r, k_Mfast] * (1.0 + glyc_w) + T[r, k_Mslow] / adipose)
                 + T[r, k_Npool] / lean)
        m = M_wet if M_wet > 1e-9 else 1e-9
        tau_e = (ret_coef * m ** ret_exp) * (1.0 - 0.5 * a)
        if not (tau_e > 1e-9):
            tau_e = 1e-9
        T[r, k_F] = F * math.exp(-dt_h / tau_e)


# --- Efterarbetet efter rörelsen (0446) --------------------------------------
# Konstanterna (C), lästa av anroparen ur `phenotype.py` vid varje anrop.
(C_LEAN, C_GLYC_W, C_ADIPOSE, C_RET_COEF, C_RET_EXP, C_FERM_RATE,
 C_E_LABILE, C_E_FIBER, C_FERM_LOSS, C_LIGNIN, C_N_LAB, C_N_STRUCT) = range(12)
NC = 12
# Tabellens och parametermatrisens kolumner (KOL), heltal.
(Q_M, Q_MFAST, Q_MSLOW, Q_NPOOL, Q_TARM_F, Q_ASSIM, Q_ALLOW_EAT, Q_KI0,
 Q_P_ELAB, Q_P_PRED, Q_P_VREF, Q_P_VREF_M, Q_P_VEXP) = range(13)
NQ = 13
# Världsanropen per betande djur (SE): exkrement och kväverest för
# växtfödan och för kadavret. Noll betyder inget anrop.
(SE_EXK_L, SE_S_L, SE_N_L, SE_EXK_D, SE_S_D, SE_N_D) = range(6)


@njit(inline="always")
def _smalt(m, energy_J, diet_eff, tau_h, jasbar, e_lab, pred, C):
    """
    En måltid, som `Agent._digest`. Ger (assimilerad massa, energi, kväve,
    exkrement kg, exkrementets strukturandel, kväverest). Exkrement 0 och
    rest 0 betyder att respektive världsanrop inte görs.
    """
    if m <= 1e-15:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    n = m * e_lab
    if 1e-30 > n:                       # max(m·e_lab, 1e-30)
        n = 1e-30
    s_in = 1.0 - (energy_J / n)
    if not (s_in > 0.0):                # max(0.0, ·)
        s_in = 0.0
    if not (s_in < 1.0):                # min(1.0, ·)
        s_in = 1.0
    dig = 0.80 * diet_eff
    if not (dig > 0.0):
        dig = 0.0
    if not (dig < 1.0):
        dig = 1.0
    m_lab = m * (1.0 - s_in)
    m_lab_assim = m_lab * dig
    E_avail = m_lab_assim * C[C_E_LABILE]
    N_assim = m_lab_assim * C[C_N_LAB]
    m_ferm = 0.0
    if jasbar:
        lig = C[C_LIGNIN] * s_in * s_in
        ff = s_in - lig
        if not (ff > 0.0):
            ff = 0.0
        fib = m * ff
        p = pred
        if not (p > 0.0):
            p = 0.0
        if not (p < 1.0):
            p = 1.0
        malning = 1.0 - p
        t = tau_h
        if not (t > 0.0):
            t = 0.0
        jast = 1.0 - math.exp(-C[C_FERM_RATE] * t)
        m_ferm = fib * jast * diet_eff * malning
        E_avail += m_ferm * C[C_E_FIBER] * (1.0 - C[C_FERM_LOSS])
    N_food = m * (C[C_N_LAB] * (1.0 - s_in) + C[C_N_STRUCT] * s_in)
    out_kg = m - m_lab_assim - m_ferm
    if not (out_kg > 0.0):
        out_kg = 0.0
    N_ut = N_food - N_assim
    if not (N_ut > 0.0):
        N_ut = 0.0
    if out_kg <= 1e-15:
        return m_lab_assim + m_ferm, E_avail, N_assim, 0.0, 0.0, N_ut
    span = C[C_N_LAB] - C[C_N_STRUCT]
    d = span
    if not (d > 1e-30):                 # max(1e-30, span)
        d = 1e-30
    s_out = (C[C_N_LAB] - N_ut / out_kg) / d
    if not (s_out > 0.0):
        s_out = 0.0
    if not (s_out < 1.0):
        s_out = 1.0
    N_i = out_kg * (C[C_N_LAB] * (1.0 - s_out) + C[C_N_STRUCT] * s_out)
    diff = N_ut - N_i
    if not (abs(diff) > 1e-18):
        diff = 0.0
    return m_lab_assim + m_ferm, E_avail, N_assim, out_kg, s_out, diff


@njit(cache=True)
def efter_kernel(T, P, rr, speed, e_move, eat, ut, h_eff, s_eff, KOL, C,
                 kort, SE):
    """
    Det som följer på rörelsen, för alla djur (0446): smältningen av tuggan
    och tarmens bokföring för dem som betade (`Agent._bete_efter`),
    aktiviteten (`Agent._activity_proxy`) och kroppens indata
    (`fauna_tabell.INDATA`). `Agent._efter_rorelsen` äger semantiken.

    `eat[i]` är djurets plats i betets fält (`ut`, `h_eff`, `s_eff`) eller
    −1. Världsanropen (exkrement, kväverest) görs inte här: de lämnas per
    betande djur i `SE`, och anroparen gör dem i djurens ordning.
    `kort` är sant när ticken är kortare än ett dygn (tarmen fylls då).
    """
    k_M = KOL[Q_M]; k_Mf = KOL[Q_MFAST]; k_Ms = KOL[Q_MSLOW]
    k_Np = KOL[Q_NPOOL]; k_F = KOL[Q_TARM_F]; k_A = KOL[Q_ASSIM]
    k_ae = KOL[Q_ALLOW_EAT]; ki = KOL[Q_KI0]
    lean = C[C_LEAN]
    for i in range(rr.shape[0]):
        r = rr[i]
        f0 = 0.0; f1 = 0.0; f2 = 0.0; f3 = 0.0; f4 = 0.0
        f5 = 0.0; f6 = 0.0; f7 = 0.0; f8 = 0.0; f9 = 0.0
        q = eat[i]
        if q >= 0:
            got_l = ut[q, 0]; got_d = ut[q, 1]; e_l = ut[q, 2]; e_d = ut[q, 3]
            M_wet = (T[r, k_M] / lean
                     + (T[r, k_Mf] * (1.0 + C[C_GLYC_W]) + T[r, k_Ms] / C[C_ADIPOSE])
                     + T[r, k_Np] / lean)
            mw = M_wet if M_wet > 1e-9 else 1e-9
            tau_h = C[C_RET_COEF] * mw ** C[C_RET_EXP]
            e_lab = P[r, KOL[Q_P_ELAB]]
            pred = P[r, KOL[Q_P_PRED]]
            a_l, E_l, N_l, x0, x1, x2 = _smalt(got_l, e_l, h_eff[q], tau_h,
                                               True, e_lab, pred, C)
            a_d, E_d, N_d, y0, y1, y2 = _smalt(got_d, e_d, s_eff[q], tau_h,
                                               False, e_lab, pred, C)
            SE[q, SE_EXK_L] = x0; SE[q, SE_S_L] = x1; SE[q, SE_N_L] = x2
            SE[q, SE_EXK_D] = y0; SE[q, SE_S_D] = y1; SE[q, SE_N_D] = y2
            ing = got_l + got_d
            if kort:
                T[r, k_F] = T[r, k_F] + ing
            if ing > 1e-12:
                v = (a_l + a_d) / ing
                if not (v > 0.02):
                    v = 0.02
                if not (v < 1.0):
                    v = 1.0
                T[r, k_A] = v
            f0 = got_l; f1 = got_d; f2 = e_l; f3 = e_d; f4 = a_l
            f5 = a_d; f6 = E_l; f7 = E_d; f8 = N_l; f9 = N_d
        # Aktiviteten.
        M = T[r, k_M] / lean
        if not (M > 1e-9):
            M = 1e-9
        vm = P[r, KOL[Q_P_VREF_M]]
        if not (vm > 1e-9):
            vm = 1e-9
        mf = P[r, KOL[Q_P_VREF]] * (M / vm) ** P[r, KOL[Q_P_VEXP]]
        if not (mf > 1e-9):
            mf = 1e-9
        sn = speed[i] / mf
        if sn < 0.0:
            sn = 0.0
        elif sn > 1.0:
            sn = 1.0
        ate = 1.0 if (T[r, k_ae] > 0.20 and (f0 + f1) > 0.0) else 0.0
        T[r, ki] = speed[i]
        T[r, ki + 1] = 0.03 + 0.45 * sn + 0.10 * ate
        T[r, ki + 2] = f0; T[r, ki + 3] = f1; T[r, ki + 4] = f2
        T[r, ki + 5] = f3; T[r, ki + 6] = f4; T[r, ki + 7] = f5
        T[r, ki + 8] = f6; T[r, ki + 9] = f7; T[r, ki + 10] = f8
        T[r, ki + 11] = f9
        T[r, ki + 12] = e_move[i]


# --- Betets begäran (0448) ----------------------------------------------------
(B_LEAN, B_GLYC_W, B_ADIPOSE, B_E_GLY, B_E_LIP, B_TARM_COEF, B_TARM_EXP,
 B_FARD_REF, B_FARD_EXP, B_LENGTH_UNIT, B_DIET_EXP, B_MUN_REF, B_MUN_EXP,
 B_TACKA, B_TAK_REF, B_TAK_EXP, B_TUGG_REF, B_TUGG_EXP) = range(18)
NB = 18
(R_M, R_MFAST, R_MSLOW, R_NPOOL, R_TARM_F, R_ASSIM, R_ALLOW_EAT, R_RES_CAP,
 R_KG_UT, R_P_ELAB, R_P_CAP, R_P_DIET) = range(12)
NRB = 12
# Utdata per djur (G).
(G_AT, G_WANT, G_DIET, G_H_EFF, G_S_EFF, G_B, G_TAK, G_R, G_TBETE) = range(9)
NG = 9


@njit(cache=True)
def begaran_kernel(T, P, rr, speed, utv, KOL, C, dt, t_tick, G):
    """
    Betets begäran för alla djur (0448), som `Agent._bete_begaran` och det
    `Population._bete_alla` räknar per betande djur: vad djuret vill ta
    (det minsta av tarmens lediga utrymme och energibehovet), kostens
    verkningsgrader, tuggans mått och betestiden. `G[i, G_AT]` är 1 för den
    som äter. Bara för tick kortare än ett dygn (tarmens form A, 0392).
    """
    lean = C[B_LEAN]
    for i in range(rr.shape[0]):
        r = rr[i]
        G[i, G_AT] = 0.0
        if utv[i] or T[r, KOL[R_ALLOW_EAT]] <= 0.20:
            continue
        G[i, G_AT] = 1.0
        M_lw = T[r, KOL[R_M]] / lean
        # `tarmtak_kg`: tarmens lediga utrymme.
        M_wet = (M_lw
                 + (T[r, KOL[R_MFAST]] * (1.0 + C[B_GLYC_W])
                    + T[r, KOL[R_MSLOW]] / C[B_ADIPOSE])
                 + T[r, KOL[R_NPOOL]] / lean)
        mw = M_wet if M_wet > 1e-9 else 1e-9          # np.maximum(1e-9, ·)
        Gt = C[B_TARM_COEF] * mw ** C[B_TARM_EXP]
        tak_t = Gt - T[r, KOL[R_TARM_F]]
        if not (tak_t > 0.0):
            tak_t = 0.0
        # `energibehov_kg`.
        rc = T[r, KOL[R_RES_CAP]]
        cap = rc if rc != 0.0 else P[r, KOL[R_P_CAP]]
        Ecap = cap * (M_lw if M_lw > 1e-9 else 1e-9)
        Et = T[r, KOL[R_MFAST]] * C[B_E_GLY] + T[r, KOL[R_MSLOW]] * C[B_E_LIP]
        utr = (Ecap - Et) / P[r, KOL[R_P_ELAB]]
        if not (utr > 0.0):
            utr = 0.0
        forb = T[r, KOL[R_KG_UT]]
        if not (forb > 0.0):
            forb = 0.0
        a = T[r, KOL[R_ASSIM]]
        if not (a > 0.02):
            a = 0.02
        if not (a < 1.0):
            a = 1.0
        behov = (utr + forb) / a
        want = tak_t
        if behov < want:                 # min(tarmtak, energibehov)
            want = behov
        G[i, G_WANT] = want
        diet = P[r, KOL[R_P_DIET]]
        G[i, G_DIET] = diet
        d = diet
        if not (d > 0.0):
            d = 0.0
        if not (d < 1.0):
            d = 1.0
        G[i, G_H_EFF] = (1.0 - d) ** C[B_DIET_EXP]
        G[i, G_S_EFF] = d ** C[B_DIET_EXP]
        M_kg = M_lw
        if not (M_kg > 1e-6):            # max(1e-6, M_lean_wet)
            M_kg = 1e-6
        G[i, G_B] = C[B_MUN_REF] * 1e-3 * M_kg ** C[B_MUN_EXP]
        G[i, G_TAK] = C[B_TAK_REF] * (M_kg / C[B_TACKA]) ** C[B_TAK_EXP]
        G[i, G_R] = C[B_TUGG_REF] * (M_kg / C[B_TACKA]) ** C[B_TUGG_EXP]
        t_fard = (abs(speed[i]) * dt * C[B_LENGTH_UNIT]
                  / (C[B_FARD_REF] * 60.0 * M_kg ** C[B_FARD_EXP]))
        tb = t_tick - t_fard
        if not (tb > 0.0):
            tb = 0.0
        G[i, G_TBETE] = tb
