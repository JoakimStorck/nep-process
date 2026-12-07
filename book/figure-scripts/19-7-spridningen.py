# Figur 19-7: spridningskärnan. (a) Andelen frön som når längre än ett
# avstånd, för tre mödrar. Avståndet dras som i modellen
# (Population._dispersal_system_flora): d = L · E^(1/0,7) med E
# standardexponentiell, alltså P(D > d) = exp(−(d/L)^0,7), med skalan
# L = phenotype.dispersal_scale(vuxenmassa, vingandel, frömassa) i
# cellbredder (cellen är 100 m², `LENGTH_UNIT_M` = 10 m). Mödrarna har
# vuxenmassan ur FloraRanges ytterlägen och mitt (gånger WorldParams.B_K) och
# vingandel och frömassa ur grundarnas spridning i runs/p13-f1 (p10, median,
# p90; phenotype.py vid FROBANK_*): 0,068 / 0,245 / 0,43 och 0,153 / 0,0103 /
# 0,00036 kg.
# (b) Andelen frön som landar i moderns egen cell, mot medianavståndet, när
# fröna sprids från cellens mitt och från en plats likformigt i cellen (där
# plantan står sedan 0416). Räknat med modellens rutnät (grid.Grid, sexkantiga
# celler med area 1) och dess cell_of_many, 200 000 frön per punkt, fast frö.

import math

import numpy as np

import stil
import phenotype as ph
from grid import Grid
from world import WorldParams

EXP = 0.7
METER = float(ph.LENGTH_UNIT_M)
BK = float(WorldParams().B_K)
R = ph.FloraRanges()
MODRAR = [
    ("small mother,\nheavy wingless seed", R.adult_mass_k_min * BK, 0.068, 0.153, stil.SERIE3),
    ("middle mother", 0.5 * (R.adult_mass_k_min + R.adult_mass_k_max) * BK, 0.245, 0.0103, stil.MODELL),
    ("large mother, light\nwinged seed", R.adult_mass_k_max * BK, 0.43, 0.00036, stil.SERIE2),
]
MEDIAN = math.log(2.0) ** (1.0 / EXP)       # medianen av E^(1/0,7)

rng = np.random.default_rng(7)
g = Grid(size=128)
c0 = int(g.rowcol_of(0)[0]) * 0 + (64 * g.width + 64)
cx, cy = float(g.cell_center_x[c0]), float(g.cell_center_y[c0])
# Platser likformigt i cellen (förkastning i en ruta runt mitten)
bx = cx + rng.uniform(-0.7, 0.7, 600_000)
by = cy + rng.uniform(-0.7, 0.7, 600_000)
inne = g.cell_of_many(bx, by) == c0
ux, uy = bx[inne][:200_000], by[inne][:200_000]
print(f"cellens area ur förkastningen: {inne.mean() * 1.4 * 1.4:.3f} (ska vara 1)")


def egen_cell(L, fran_mitten):
    n = ux.size
    d = L * rng.standard_exponential(n) ** (1.0 / EXP)
    th = rng.uniform(0.0, 2.0 * math.pi, n)
    x0, y0 = (np.full(n, cx), np.full(n, cy)) if fran_mitten else (ux, uy)
    x, y = x0 + d * np.cos(th), y0 + d * np.sin(th)
    return float(np.mean((g.cell_of_many(x, y) == c0) & (d < 40.0)))


Ls = np.logspace(math.log10(0.15), math.log10(8.0), 24)
mitt = np.array([egen_cell(L, True) for L in Ls])
plats = np.array([egen_cell(L, False) for L in Ls])

fig, (a1, a2) = stil.figur(hojd_mm=104, nrows=2, gridspec_kw=dict(hspace=0.45))

# (a)
d_m = np.logspace(0, math.log10(1000.0), 300)
for namn, M, a, m, farg in MODRAR:
    L = float(ph.dispersal_scale(M, a, m))
    p = np.exp(-(d_m / (L * METER)) ** EXP)
    a1.plot(d_m, p, color=farg, label=namn.split(",")[0])
    med = L * MEDIAN * METER
    a1.plot([med], [0.5], "o", color=farg, ms=2.8, mec="white", mew=0.5, zorder=5)
    p1 = L * math.log(100.0) ** (1.0 / EXP) * METER
    print(f"{namn.splitlines()[0]}: L {L:.2f} cellbredder, median {med:.1f} m, var hundrade {p1:.0f} m")
a1.axhline(0.5, color=stil.SVAG, lw=0.4, ls=":")
a1.axhline(0.01, color=stil.SVAG, lw=0.4, ls=":")
stil.etikett(a1, 950, 0.55, "half", ha="right", va="bottom", farg=stil.TEXT2)
stil.etikett(a1, 48, 0.0105, "1 in 100", ha="left", va="bottom", farg=stil.TEXT2)
a1.legend(loc="lower left", frameon=False, fontsize=6.0, handlelength=1.6, borderaxespad=0.1)
a1.set_xscale("log")
a1.set_yscale("log")
a1.set_xlim(1, 1000)
a1.set_ylim(0.003, 1.2)
a1.set_xticks([1, 10, 100, 1000])
a1.set_xticklabels(["1", "10", "100", "1000"])
a1.set_yticks([0.01, 0.1, 0.5, 1])
a1.set_yticklabels(["1%", "10%", "50%", "100%"])
a1.minorticks_off()
a1.set_xlabel("distance from the mother (m)", labelpad=1)
a1.set_ylabel("seeds going\nfurther")
stil.panelbokstav(a1, "a")

# (b)
med_m = Ls * MEDIAN * METER
a2.plot(med_m, 100 * mitt, color=stil.SVAG, lw=1.0, ls=(0, (4, 2)))
a2.plot(med_m, 100 * plats, color=stil.MODELL, lw=1.4)
for namn, M, a, m, farg in MODRAR:
    L = float(ph.dispersal_scale(M, a, m))
    a2.plot([L * MEDIAN * METER], [100 * egen_cell(L, False)], "o", color=farg, ms=3.0,
            mec="white", mew=0.5, zorder=5)
i = np.searchsorted(med_m, 4.0)
stil.etikett(a2, med_m[i] * 1.1, 100 * mitt[i] + 3, "from the cell's centre", ha="left",
             va="bottom", farg=stil.TEXT2)
j = np.searchsorted(med_m, 9.0)
stil.etikett(a2, med_m[j] * 0.9, 100 * plats[j] - 4, "from the plant's own place\n(the model)",
             ha="right", va="top", linespacing=1.15)
a2.set_xscale("log")
a2.set_xlim(med_m[0], med_m[-1])
a2.set_xticks([1, 2, 5, 10, 20, 50])
a2.set_xticklabels(["1", "2", "5", "10", "20", "50"])
a2.minorticks_off()
a2.set_ylim(0, 100)
a2.set_xlabel("median distance (m)", labelpad=1)
a2.set_ylabel("seeds landing in\nthe mother's cell (%)")
stil.panelbokstav(a2, "b")
stil.spara(fig, "19-7")
