"""
Numba-kärnor för faunans små uppslag per djur och tick.

Faunans pass arbetar djur för djur, och vid timtick blir det många anrop
med små arrayer. Numpys fasta kostnad per anrop, omkring en mikrosekund per
ufunc, överväger då arbetet. Kärnorna här gör samma flyttalsräkning steg för
steg som numpyvägen de ersätter och är bitlika med den (prövat med bitprovet
vid dygnstick och timtick).

Cellen för en punkt på den öppna regionen räknas i `grid_karnor` (0400).

Allt som kärnorna läser kommer som argument. Inga konstanter importeras, så
numbacachen kan inte baka in ett gammalt tal (se CLAUDE.md, "Numba-cachen
bakar in importerade konstanter"). Funktionen `_cell_spegel` importeras och
bakas in på samma sätt: ändras den, ska cachen för den här modulen tas bort.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from grid_karnor import _cell_spegel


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
                      mass, root, structure, deficit, amt, meristem_keep,
                      x, y, pos_x, pos_y):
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

    **Närmast först** (0418). Följden sorteras efter avståndet från djuret
    i (x, y) till plantans plats (`store.pos_x`/`pos_y`), stabilt.
    Djurens slotar sist. Djuret betar alltså av plantorna i den ordning det
    når dem, och anroparen flyttar det till den sista det betade.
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
    d2 = np.empty(tot, dtype=np.float64)
    for k in range(tot):
        j = sl[k]
        if kind[j] == 1:
            px = np.float64(pos_x[j]) - x
            py = np.float64(pos_y[j]) - y
            d2[k] = px * px + py * py
        else:
            d2[k] = np.inf
    sl = sl[np.argsort(d2, kind="mergesort")]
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


@njit(cache=True)
def genomslapp_kernel(t_cell, elev, eyes, d_m, par, ring, ordning):
    """
    Siktlinjens kedja i `Population._genomslapp` (prestanda, bitlikt med
    numpyvägen): genomsläppet och horisonten förs ut ring för ring längs
    föräldrakedjan, och målet stängs där terrängen reser sig över linjen.

    `t_cell` är växternas genomsläpp per cell, räknat i numpy av anroparen
    (`exp`). `ordning` är cellerna sorterade på ring, så att föräldern
    alltid är klar före barnet. Samma operationer som numpyvägen, element
    för element: `(elev − e0) / d`, `(elev + öga − e0) / d`, produkten och
    maximum.
    """
    n, m = t_cell.shape
    tau = np.ones((n, m), dtype=np.float64)
    horis = np.empty(m, dtype=np.float64)
    for a in range(n):
        e0 = elev[a, 0] + eyes[a]
        for i in range(m):
            horis[i] = -np.inf
        for k in range(ordning.shape[0]):
            i = ordning[k]
            if ring[i] == 0:
                continue
            p = par[i]
            tau[a, i] = tau[a, p] * t_cell[a, p]
            if ring[p] > 0:
                ang = (elev[a, p] - e0) / d_m[p]
            else:
                ang = -np.inf
            hp = horis[p]
            # np.maximum: NaN släpps igenom.
            if hp != hp or ang != ang:
                horis[i] = np.nan
            else:
                horis[i] = hp if hp >= ang else ang
        for i in range(m):
            if ring[i] > 0:
                mal = (elev[a, i] + eyes[a] - e0) / d_m[i]
            else:
                mal = np.inf
            if mal >= horis[i]:
                tau[a, i] = tau[a, i] * 1.0
            else:
                tau[a, i] = tau[a, i] * 0.0
    return tau


@njit(inline="always")
def _parvis_blad(a, lo, n):
    # Bladet i numpys `pairwise_sum` (n ≤ 128), som `organism_store._pairwise_sum`.
    if n < 8:
        res = 0.0
        for i in range(n):
            res += a[lo + i]
        return res
    if n <= 128:
        r0 = a[lo]
        r1 = a[lo + 1]
        r2 = a[lo + 2]
        r3 = a[lo + 3]
        r4 = a[lo + 4]
        r5 = a[lo + 5]
        r6 = a[lo + 6]
        r7 = a[lo + 7]
        i = 8
        end = n - (n % 8)
        while i < end:
            r0 += a[lo + i]
            r1 += a[lo + i + 1]
            r2 += a[lo + i + 2]
            r3 += a[lo + i + 3]
            r4 += a[lo + i + 4]
            r5 += a[lo + i + 5]
            r6 += a[lo + i + 6]
            r7 += a[lo + i + 7]
            i += 8
        res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:
            res += a[lo + i]
            i += 1
        return res


@njit(cache=True)
def _parvis_summa(a):
    """
    `a.sum()` för en sammanhängande float64-array, bit för bit: numpys
    reduktion börjar från noll och lägger till `pairwise_sum` av hela
    arrayen (prövat mot numpy 2.4.2, 20 000 slumpade längder 1–400).
    `reduceat` börjar i stället från första elementet, se
    `organism_store._pairwise_sum`.

    Samma träd som numpys rekursion, men med en explicit stack. Den
    rekursiva funktionen gick inte att ladda ur numbacachen när den anropades
    från en annan cachad kärna (0410: "Symbol not found" och segfault).
    """
    n = a.shape[0]
    if n <= 128:
        return 0.0 + _parvis_blad(a, 0, n)
    s_lo = np.empty(64, dtype=np.int64)
    s_n = np.empty(64, dtype=np.int64)
    s_st = np.zeros(64, dtype=np.int64)
    v = np.empty(64, dtype=np.float64)
    top = 0
    nv = 0
    s_lo[0] = 0
    s_n[0] = n
    s_st[0] = 0
    while top >= 0:
        lo = s_lo[top]
        m = s_n[top]
        if m <= 128:
            v[nv] = _parvis_blad(a, lo, m)
            nv += 1
            top -= 1
            continue
        n2 = m // 2
        n2 -= n2 % 8
        if s_st[top] == 0:
            s_st[top] = 1
            top += 1
            s_lo[top] = lo
            s_n[top] = n2
            s_st[top] = 0
        elif s_st[top] == 1:
            s_st[top] = 2
            top += 1
            s_lo[top] = lo + n2
            s_n[top] = m - n2
            s_st[top] = 0
        else:
            v[nv - 2] = v[nv - 2] + v[nv - 1]
            nv -= 1
            top -= 1
    return 0.0 + v[0]


@njit(inline="always")
def _npmax0(x):
    # `np.maximum(0.0, x)`: noll om inte x är större; NaN släpps igenom.
    return 0.0 if 0.0 >= x else x


@njit(cache=True)
def bete_tugga_kernel(cells, idx_cells, idx_starts, cell_slots,
                      fidx_cells, fidx_starts, fcell_slots, alive, kind,
                      mass, root, structure, deficit, amt, meristem_keep,
                      E_lab, cell_idx, flora_cell_mass, energy,
                      x, y, pos_x, pos_y):
    """
    Hela tuggan i `Population._consume_flora_from_store` efter
    betesbudgeten (0410, prestanda, bitlik med numpyvägen där): uttaget
    (`bete_uttag_kernel`), skrivningarna till store och summorna.

    Samma operationer som numpyvägen, element för element:
    - plantans nya massa och bladunderskott som float32;
    - `energy` som `max(0, ny massa · E_lab · (1 − s))`, också för djurens
      slotar i följden, som numpyvägen;
    - cellfältet minskas i float32 i följdens ordning (`np.add.at`) och
      kläms sedan mot noll i de tuggade cellerna.

    Summorna `take.sum()` och energins följer numpys parvisa summering
    (`_parvis_summa`).

    Returnerar `(tugga, energi, döda slotar, skrev, bx, by)`; `skrev` är
    falskt när numpyvägen återvände före skrivningarna. (bx, by) är platsen
    för den sista plantan djuret betade (0418), dit det går.
    """
    sl, m, st, D0, take, n_ed = bete_uttag_kernel(
        cells, idx_cells, idx_starts, cell_slots, fidx_cells, fidx_starts,
        fcell_slots, alive, kind, mass, root, structure, deficit, amt,
        meristem_keep, x, y, pos_x, pos_y)
    tot = sl.shape[0]
    tom = np.empty(0, dtype=np.int64)
    if tot == 0 or n_ed == 0:
        return 0.0, 0.0, tom, False, x, y
    tot_take = _parvis_summa(take)
    if tot_take <= 1e-12:
        return 0.0, 0.0, tom, False, x, y
    bx, by = x, y
    for k in range(tot - 1, -1, -1):
        if take[k] > 0.0:
            j = sl[k]
            bx = np.float64(pos_x[j])
            by = np.float64(pos_y[j])
            break
    lab = np.empty(tot, dtype=np.float64)
    nyM = np.empty(tot, dtype=np.float64)
    for k in range(tot):
        j = sl[k]
        nm = m[k] - take[k]
        nyM[k] = nm
        mass[j] = np.float32(nm)
        d1 = np.float32(D0[k] + take[k] * st[k])
        deficit[j] = d1
        labk = take[k] * (1.0 - st[k]) + (np.float64(d1) - D0[k])
        e_kg = E_lab * (1.0 - st[k])
        energy[j] = np.float32(_npmax0(nm * e_kg))
        lab[k] = _npmax0(labk) * E_lab
    E_sum = _parvis_summa(lab)
    for k in range(tot):
        if take[k] > 0.0:
            c = cell_idx[sl[k]]
            flora_cell_mass[c] = flora_cell_mass[c] + (-np.float32(take[k]))
    n_dod = 0
    for k in range(tot):
        if take[k] > 0.0:
            c = cell_idx[sl[k]]
            v = flora_cell_mass[c]
            if not (v >= 0.0 or v != v):
                flora_cell_mass[c] = np.float32(0.0)
            if nyM[k] <= 1e-12:
                n_dod += 1
    doda = np.empty(n_dod, dtype=np.int64)
    q = 0
    for k in range(tot):
        if take[k] > 0.0 and nyM[k] <= 1e-12:
            doda[q] = sl[k]
            q += 1
    return tot_take, E_sum, doda, True, bx, by


@njit(cache=True)
def torr_vag_kernel(torr, par, ring, ordning):
    """
    Den torra vägens kedja i `Population._torr_vag` (0429, prestanda,
    bitlik med numpyvägen där): en cell nås när den själv och föräldern
    på ringen innanför nås. `ordning` är cellerna sorterade på ring, så att
    föräldern alltid är klar före barnet. Den egna cellen nås alltid.
    """
    n, m = torr.shape
    nar = np.ones((n, m), dtype=np.bool_)
    for a in range(n):
        for k in range(ordning.shape[0]):
            i = ordning[k]
            if ring[i] == 0:
                continue
            nar[a, i] = torr[a, i] and nar[a, par[i]]
    return nar
