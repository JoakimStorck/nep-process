"""
Numba-kärnor för faunans små uppslag per djur och tick.

Faunans pass arbetar djur för djur, och vid timtick blir det många anrop
med små arrayer. Numpys fasta kostnad per anrop, omkring en mikrosekund per
ufunc, överväger då arbetet. Kärnorna här gör samma flyttalsräkning steg för
steg som numpyvägen de ersätter och är bitlika med den (prövat med bitprovet
vid dygnstick och timtick).

Allt som kärnorna läser kommer som argument. Inga konstanter importeras, så
numbacachen kan inte baka in ett gammalt tal (se CLAUDE.md, "Numba-cachen
bakar in importerade konstanter").
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _cell_spegel(x, y, CS, RS, W, H, rc_cell, Rhex, xm, zm):
    """
    `Grid.cell_of_many_spegel` för en punkt på den öppna regionen: samma
    uttryck som `_pos_to_rowcol`, `_axial_round` (avrundning till jämnt),
    `_i_rutan` och `_spegla_rc_sma` / `_spegla_index`.
    """
    xs = x - 0.5 * CS
    ys = y - 0.5 * RS
    Rr = CS / math.sqrt(3.0)
    qf = (math.sqrt(3.0) / 3.0 * xs - ys / 3.0) / Rr
    rf = (2.0 / 3.0 * ys) / Rr
    xf = qf
    zf = rf
    yf = -xf - zf
    rx = np.rint(xf)
    ry = np.rint(yf)
    rz = np.rint(zf)
    dx = abs(rx - xf)
    dy = abs(ry - yf)
    dz = abs(rz - zf)
    fix_x = (dx > dy) and (dx > dz)
    fix_z = (not fix_x) and (dz > dy)
    if fix_x:
        rx = -ry - rz
    if fix_z:
        rz = -rx - ry
    q = np.int64(rx)
    r = np.int64(rz)
    c = q + ((r - (r & 1)) // 2)
    if 0 <= r < H and 0 <= c < W:
        cell = rc_cell[r * W + c]
        if cell >= 0:
            return cell
    # Utanför regionen: spegelcellen över randen.
    if Rhex <= 0:
        m = r % (2 * H)
        r2 = m if m < H else 2 * H - 1 - m
        m = c % (2 * W)
        c2 = m if m < W else 2 * W - 1 - m
    else:
        x0 = c - ((r - (r & 1)) // 2) - xm
        z0 = r - zm
        v0 = x0
        v1 = -x0 - z0
        v2 = z0
        for _ in range(256):
            a0 = abs(v0)
            a1 = abs(v1)
            a2 = abs(v2)
            if a0 >= a1 and a0 >= a2:
                k = 0
                mm = a0
            elif a1 >= a2:
                k = 1
                mm = a1
            else:
                k = 2
                mm = a2
            if mm <= Rhex:
                break
            if k == 0:
                A = v0
                B = v1
                C = v2
            elif k == 1:
                A = v1
                B = v2
                C = v0
            else:
                A = v2
                B = v0
                C = v1
            if A > 0:
                A2 = 2 * Rhex + 1 - A
                B2 = -C - Rhex - 1
                C2 = -B - Rhex
            else:
                A2 = -2 * Rhex - 1 - A
                B2 = -C + Rhex + 1
                C2 = -B + Rhex
            if k == 0:
                v0 = A2
                v1 = B2
                v2 = C2
            elif k == 1:
                v1 = A2
                v2 = B2
                v0 = C2
            else:
                v2 = A2
                v0 = B2
                v1 = C2
        r2 = v2 + zm
        c2 = v0 + xm + ((r2 - (r2 & 1)) // 2)
    if 0 <= r2 < H and 0 <= c2 < W:
        return rc_cell[r2 * W + c2]
    return -1


@njit(cache=True)
def kostnad_vag_kernel(x, y, ca, sa, R, n_prov, CS, RS, W, H, rc_cell,
                       Rhex, xm, zm, water, thr, ref, hind):
    """
    `Agent._kostnad_vag` på den öppna regionen (prestanda, bitlikt med
    numpyvägen): det värsta avståndsviktade provet av vattnets hinder längs
    varje bäring. `ca`, `sa` är bäringarnas cosinus och sinus, räknade i
    numpy av anroparen. Samma ordning i uttrycken som numpyvägen:
    `x + (R · frak) · cos`, `(min(1, d/ref) · hind) · (1 − frak/2)`.
    """
    n = ca.shape[0]
    out = np.zeros(n, dtype=np.float64)
    ref_ = max(ref, 1e-12)
    for i in range(n):
        best = 0.0
        forsta = True
        for j in range(n_prov):
            frak = (np.float64(j) + 1.0) / n_prov
            px = x + R * frak * ca[i]
            py = y + R * frak * sa[i]
            cell = _cell_spegel(px, py, CS, RS, W, H, rc_cell, Rhex, xm, zm)
            if cell < 0:
                cell += water.shape[0]
            d = np.float64(water[cell])
            if d > thr:
                k = min(1.0, d / ref_) * hind * (1.0 - 0.5 * frak)
            else:
                k = 0.0
            if forsta or k > best:
                best = k
                forsta = False
        out[i] = max(best, 0.0)
    return out
