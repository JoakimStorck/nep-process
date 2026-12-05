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


@njit(cache=True)
def bete_uttag_kernel(cells, idx_cells, idx_starts, cell_slots,
                      fidx_cells, fidx_starts, fcell_slots, alive, kind,
                      mass, root, structure, deficit, amt, meristem_keep):
    """
    Uppslaget och den giriga tuggan i `Population._consume_flora_from_store`
    (prestanda, bitlikt med numpyvägen):

    - slotarna i `cells` i cellernas ordning. Inom en cell sammanfogas
      florans index (`idx_*`, `cell_slots`) och faunans (`fidx_*`,
      `fcell_slots`) i stigande slotordning, vilket är det gemensamma
      indexets följd före 0399. Djurens slotar ger inget ätbart men står
      kvar i följden, så att summorna över den (`take.sum()` hos anroparen)
      har samma längd och ordning;
    - det ätbara per planta, `max(0, max(0, max(0, m − min(m, rot)) · (1 − s)
      − D) − rot · (keep − 1))`, noll för döda, icke-växter och `m ≤ 1e-12`;
    - uttaget: tuggan fylls ur plantorna i tur och ordning tills `amt` är
      nådd, med samma löpande summa som `np.cumsum` och samma gräns som
      `searchsorted(side="left")`.

    Returnerar `(sl, m, s, D0, take, n_ätbart)`, där `n_ätbart` är antalet
    plantor med något ätbart. Summorna och skrivningarna gör anroparen i
    numpy, så att summeringsordningen är oförändrad.
    """
    nidx = idx_cells.shape[0]
    nfidx = fidx_cells.shape[0]
    nc = cells.shape[0]
    a0 = np.zeros(nc, dtype=np.int64)
    a1 = np.zeros(nc, dtype=np.int64)
    b0 = np.zeros(nc, dtype=np.int64)
    b1 = np.zeros(nc, dtype=np.int64)
    tot = 0
    for ci in range(nc):
        c = cells[ci]
        i = np.searchsorted(idx_cells, c)
        if i < nidx and idx_cells[i] == c:
            a0[ci] = idx_starts[i]
            a1[ci] = idx_starts[i + 1]
        i = np.searchsorted(fidx_cells, c)
        if i < nfidx and fidx_cells[i] == c:
            b0[ci] = fidx_starts[i]
            b1[ci] = fidx_starts[i + 1]
        tot += (a1[ci] - a0[ci]) + (b1[ci] - b0[ci])
    sl = np.empty(tot, dtype=np.int64)
    p = 0
    for ci in range(nc):
        ka = a0[ci]
        kb = b0[ci]
        while ka < a1[ci] or kb < b1[ci]:
            if kb >= b1[ci] or (ka < a1[ci] and cell_slots[ka] < fcell_slots[kb]):
                sl[p] = cell_slots[ka]
                ka += 1
            else:
                sl[p] = fcell_slots[kb]
                kb += 1
            p += 1
    m = np.empty(tot, dtype=np.float64)
    s = np.empty(tot, dtype=np.float64)
    D0 = np.empty(tot, dtype=np.float64)
    ed = np.zeros(tot, dtype=np.float64)
    n_ed = 0
    for k in range(tot):
        j = sl[k]
        mk = np.float64(mass[j])
        rk = np.float64(root[j])
        sk = np.float64(structure[j])
        dk = np.float64(deficit[j])
        m[k] = mk
        s[k] = sk
        D0[k] = dk
        blad = max(0.0, max(0.0, mk - min(mk, rk)) * (1.0 - sk) - dk)
        e = blad - rk * (meristem_keep - 1.0)
        if alive[j] and kind[j] == 1 and mk > 1e-12 and e > 0.0:
            ed[k] = e
            n_ed += 1
    take = ed.copy()
    if n_ed > 0 and tot > 0:
        # `cs[-1] <= amt`: allt ätbart tas, som numpyvägen.
        cs = 0.0
        for k in range(tot):
            cs = cs + ed[k]
        if not (cs <= amt):
            # Första k där den löpande summan når `amt` (searchsorted, left).
            cs = 0.0
            for k in range(tot):
                cs_forra = cs
                cs = cs + ed[k]
                if cs >= amt:
                    take[k] = amt - (cs_forra if k > 0 else 0.0)
                    for kk in range(k + 1, tot):
                        take[kk] = 0.0
                    break
    return sl, m, s, D0, take, n_ed
