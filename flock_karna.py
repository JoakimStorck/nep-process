"""
Flockens kärna (P12 E4d, 0464): affinitetens uppdatering vid synrundan i
`Population._acquire_neighbours`, för alla sensande djur i en slinga över
kanttabellen (`fauna_tabell.Flockblock`).

Pythonslingan i `_acquire_neighbours` äger semantiken
(`population.FLOCK_I_KARNA`); kärnan gör samma steg i samma ordning:
- för varje sensande djur, i ordning: tiden sedan förra synrundan, avtagandet
  av affiniteten till dem det inte ser (kanten tas bort under golvet, ur
  båda ordböckerna), sedan för varje kandidat i kandidaternas ordning
  affiniteten upp, platsen där kamraten sågs, och summorna för kontakten
  och flockens kurs;
- häckningsfasens dragning, som läser kamraternas fas levande ur tabellen
  (en kamrat tidigare i slingan kan redan ha dragits).

`math.exp`, `math.cos`, `math.sin` och `math.atan2` är C-bibliotekets i
numba liksom i CPython, och `%` på flyttal har CPythons tecken. En ny kant
får nästa tal i den löpande ordningen (`seq`), som ordbokens
insättningsordning.
"""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def _plats(ID, OF, OS, r, k):
    for j in range(ID.shape[1]):
        if ID[r, j] == k and (OF[r, j] > 0 or OS[r, j] > 0):
            return j
    return -1


@njit(cache=True)
def _ledig(OF, OS, r):
    for j in range(OF.shape[1]):
        if OF[r, j] == 0 and OS[r, j] == 0:
            return j
    return -1


@njit(cache=True)
def flock_kernel(T, rad, lo, hi, c_id, c_px, c_py, c_rad, c_head, pull,
                 ID, W, S, OF, OS, seq,
                 K_X, K_Y, K_HEAD, K_BP, K_FT, K_SALL_K, K_SALL_X, K_SALL_Y,
                 K_SALL_FINNS, K_FA_X, K_FA_Y, K_FA_FINNS,
                 t_nu, dt_forval, tau_upp, tau_ned, golv):
    """
    `rad[r]` är det sensande djurets rad i tabellen, `lo[r]:hi[r]` dess
    kandidater i kandidaternas ordning (`c_*`: kamratens id, plats, rad i
    tabellen eller −1, kurs). `pull` är dragningens styrka per djur.
    Kolumnen `K_FT` är tiden för djurets förra synrunda, NaN före den
    första. Bredden i kanttabellen räcker för alla nya kanter (vidgad före
    anropet). `seq[0]` är den senast utdelade ordningen.
    """
    for r in range(rad.shape[0]):
        ra = rad[r]
        t_forra = T[ra, K_FT]
        if t_forra != t_forra:
            dt_r = dt_forval
        else:
            dt_r = t_nu - t_forra
        T[ra, K_FT] = t_nu
        f_ned = math.exp(-dt_r / tau_ned)
        f_upp = math.exp(-dt_r / tau_upp)
        # Avtagandet för dem djuret inte ser.
        for j in range(ID.shape[1]):
            if OF[ra, j] <= 0:
                continue
            k = ID[ra, j]
            sedd = False
            for t in range(lo[r], hi[r]):
                if c_id[t] == k:
                    sedd = True
                    break
            if sedd:
                continue
            v = W[ra, j] * f_ned
            if v < golv:
                OF[ra, j] = 0
                OS[ra, j] = 0
                ID[ra, j] = 0
            else:
                W[ra, j] = v
        hx = 0.0
        hy = 0.0
        s_kont = 0.0
        kx = 0.0
        ky = 0.0
        ax = T[ra, K_X]
        ay = T[ra, K_Y]
        for t in range(lo[r], hi[r]):
            cid = c_id[t]
            j = _plats(ID, OF, OS, ra, cid)
            w0 = 0.0
            if j >= 0 and OF[ra, j] > 0:
                w0 = W[ra, j]
            w = 1.0 - (1.0 - w0) * f_upp
            if j < 0:
                j = _ledig(OF, OS, ra)
                ID[ra, j] = cid
            if OF[ra, j] == 0:
                seq[0] += 1
                OF[ra, j] = seq[0]
            W[ra, j] = w
            if OS[ra, j] == 0:
                seq[0] += 1
                OS[ra, j] = seq[0]
            harh = c_rad[t] >= 0
            S[ra, j, 0] = c_px[t]
            S[ra, j, 1] = c_py[t]
            S[ra, j, 2] = c_head[t] if harh else np.nan
            if harh:
                h = c_head[t]
                hx += w * math.cos(h)
                hy += w * math.sin(h)
            ddx = c_px[t] - ax
            ddy = c_py[t] - ay
            s_kont += w
            kx += w * ddx
            ky += w * ddy
        if s_kont > 0.0:
            T[ra, K_SALL_K] = min(1.0, s_kont)
            T[ra, K_SALL_X] = ax + kx / s_kont
            T[ra, K_SALL_Y] = ay + ky / s_kont
            T[ra, K_SALL_FINNS] = 1.0
        hd = T[ra, K_HEAD]
        ch = math.cos(-hd)
        sh_ = math.sin(-hd)
        T[ra, K_FA_X] = hx * ch - hy * sh_
        T[ra, K_FA_Y] = hx * sh_ + hy * ch
        T[ra, K_FA_FINNS] = 1.0
        # Häckningsfasens dragning.
        p = pull[r]
        if p > 1e-6:
            px = 0.0
            py = 0.0
            for t in range(lo[r], hi[r]):
                ro = c_rad[t]
                if ro < 0:
                    continue
                j = _plats(ID, OF, OS, ra, c_id[t])
                w = W[ra, j] if (j >= 0 and OF[ra, j] > 0) else 0.0
                if w <= 0.0:
                    continue
                ang = 2.0 * math.pi * T[ro, K_BP]
                px += w * math.cos(ang)
                py += w * math.sin(ang)
            if abs(px) + abs(py) > 1e-12:
                own = T[ra, K_BP]
                tgt = math.atan2(py, px) / (2.0 * math.pi)
                d_ = (tgt - own + 0.5) % 1.0 - 0.5
                T[ra, K_BP] = (own + p * d_) % 1.0
