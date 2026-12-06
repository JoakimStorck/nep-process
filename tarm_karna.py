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
