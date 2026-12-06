"""
Numba-kärnor för rutnätets uppslag: position till cell (0400).

`Grid.cell_of_many_spegel` räknade cellen i ett tjugotal numpyanrop över
hela arrayen: avrundningen i kubkoordinater, rutans uppslag och speglingen
av punkterna utanför regionen. Kärnan gör samma räkning punkt för punkt i
ett svep. Den är bitlik med numpyvägen: samma uttryck i samma ordning, i
float64, och samma avrundning till jämnt (`np.rint` som `np.round`).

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
def celler_spegel_kernel(xs, ys, CS, RS, W, H, rc_cell, Rhex, xm, zm):
    """
    `Grid.cell_of_many_spegel` på den öppna regionen för float64-arrayer av
    samma längd: cellen för varje punkt, spegelcellen över randen för en
    punkt utanför. Returnerar int32, som numpyvägen.
    """
    n = xs.shape[0]
    out = np.empty(n, dtype=np.int32)
    for i in range(n):
        out[i] = _cell_spegel(xs[i], ys[i], CS, RS, W, H, rc_cell, Rhex, xm, zm)
    return out


@njit(cache=True)
def grannskap_spegel_kernel(row, col, dq, dr, W, H, rc_cell, Rhex, xm, zm):
    """
    `Grid.cells_within_many(..., spegel=True)` på den öppna regionen (0450):
    för varje mittcell (rad, kolumn) och varje offset i grannskapet cellen
    på platsen, speglad över randen om den ligger utanför. Samma
    heltalsräkning som numpyvägen (`_spegla_rc` följt av `_i_rutan`), cell
    för cell: en spegling per varv, den koordinat som ligger längst ut
    först (den första vid lika). Returnerar int32 med form (n, K) och antalet
    platser där speglingen inte konvergerade (numpyvägen kastar då).
    """
    n = row.shape[0]
    K = dq.shape[0]
    out = np.empty((n, K), dtype=np.int32)
    fel = 0
    for i in range(n):
        r0 = row[i]
        q0 = col[i] - ((r0 - (r0 & 1)) // 2)
        for j in range(K):
            r = r0 + dr[j]
            c = q0 + dq[j] + ((r - (r & 1)) // 2)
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
                klar = False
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
                        klar = True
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
                if not klar:
                    fel += 1
                r2 = v2 + zm
                c2 = v0 + xm + ((r2 - (r2 & 1)) // 2)
            if 0 <= r2 < H and 0 <= c2 < W:
                out[i, j] = rc_cell[r2 * W + c2]
            else:
                out[i, j] = -1
    return out, fel


@njit(cache=True, inline="always")
def _hash01(i, salt):
    """
    Likformigt tal i [0, 1) ur organism-id och salt (splitmix64), samma tal
    som `viewframe.hash01`.
    """
    x = (np.uint64(i) + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return np.float64(x >> np.uint64(11)) / 9007199254740992.0


@njit(cache=True, inline="always")
def plantans_plats(i, cx, cy, CS):
    """
    Plantans plats i cellen (0416, `docs/vaxternas-livscykel.md`), i
    längdenheter: likformigt över cellens sexhörning kring mittpunkten
    (cx, cy), ur organismens id. Plantan har ingen plats som tillstånd;
    platsen är en funktion av id, som aldrig återanvänds, och står därför
    still hela livet.

    Sexhörningen är rutnätets Voronoicell: spetsarna pekar längs y, den
    inskrivna radien är CS/2 och den omskrivna CS/√3. En av de sex
    trianglerna mellan mitten och två grannhörn väljs (salt 5), och en punkt
    tas likformigt i den (salt 1 och 2, speglad om a + b > 1).
    """
    R = CS / math.sqrt(3.0)
    k = int(6.0 * _hash01(i, 5))
    a = _hash01(i, 1)
    b = _hash01(i, 2)
    if a + b > 1.0:
        a = 1.0 - a
        b = 1.0 - b
    t0 = (0.5 + k / 3.0) * math.pi
    t1 = t0 + math.pi / 3.0
    return (cx + R * (a * math.cos(t0) + b * math.cos(t1)),
            cy + R * (a * math.sin(t0) + b * math.sin(t1)))


@njit(cache=True)
def plantplatser_kernel(ids, cells, cx, cy, CS):
    """`plantans_plats` för många plantor: id, cell och cellernas mittpunkter."""
    n = ids.shape[0]
    xs = np.empty(n, dtype=np.float64)
    ys = np.empty(n, dtype=np.float64)
    for j in range(n):
        c = cells[j]
        xs[j], ys[j] = plantans_plats(ids[j], cx[c], cy[c], CS)
    return xs, ys
