# Figur 18-12: skottets byggnad. Stödandelen och skottets massa från en
# centimeter till tio meter, ur modellens egen tabell över det bästa skottet
# per höjd (phenotype.skott_tabell, som både numpy-vägen och tillväxtkärnan
# läser): stjälken efter Greenhill och Euler, nerverna som bladmassan upphöjd
# till 1,75, och bladmassan som minimerar stödandelen. Exempelskotten vid
# 0,2, 1 och 5 m är de kapitlet nämner.

import math

import numpy as np

import stil
import phenotype as ph

ln_h, s_opt, ln_M = ph.skott_tabell()
h = np.exp(ln_h)
M = np.exp(ln_M)                       # kg torr, hela skottet
P = M * (1.0 - s_opt)                  # bladen
sel = (h >= ph.SKOTT_HOJD_MIN) & (h <= ph.SKOTT_HOJD_MAX)

exempel = (0.2, 1.0, 5.0)
for he in exempel:
    s_e = float(np.interp(math.log(he), ln_h, s_opt))
    M_e = math.exp(float(np.interp(math.log(he), ln_h, ln_M)))
    print(f"h {he:4.1f} m: stödandel {s_e:.2f}, skottets massa {M_e * 1000:.3g} g")


def text_g(kg):
    g = kg * 1000.0
    if g >= 1000:
        return f"{g / 1000:.1f} kg"
    if g >= 10:
        return f"{g:.0f} g"
    if g >= 1:
        return f"{g:.1f} g"
    return f"{g:.2g} g"


fig, (a1, a2) = stil.figur(hojd_mm=95, nrows=2, sharex=True, gridspec_kw=dict(hspace=0.18))

a1.plot(h[sel], s_opt[sel], color=stil.MODELL)
a1.set_ylim(0, 1)
a1.set_ylabel("support fraction\n(stem and veins)")
stil.panelbokstav(a1, "a")

a2.plot(h[sel], M[sel], color=stil.MODELL)
a2.plot(h[sel], P[sel], color=stil.MODELL, lw=0.8, ls=(0, (3, 1.5)))
a2.set_yscale("log")
a2.set_ylabel("dry mass of one shoot (kg)")
a2.set_xlabel("height of the shoot (m)")
stil.panelbokstav(a2, "b")
stil.etikett(a2, 1.6, 1.0, "the whole shoot", ha="right")
stil.etikett(a2, 2.2, math.exp(float(np.interp(math.log(2.2), ln_h, np.log(P)))) / 6.0,
             "its leaves", ha="left", farg=stil.TEXT2)

for he in exempel:
    s_e = float(np.interp(math.log(he), ln_h, s_opt))
    M_e = math.exp(float(np.interp(math.log(he), ln_h, ln_M)))
    for ax, y in ((a1, s_e), (a2, M_e)):
        ax.plot([he], [y], "o", color=stil.MODELL, ms=3.5, mec="white", mew=0.6, zorder=4)
    stil.etikett(a1, he / 1.25, s_e + 0.04, f"{s_e:.2f}", ha="right", va="bottom")
    stil.etikett(a2, he / 1.25, M_e * 1.6, text_g(M_e), ha="right", va="bottom")

a2.set_xscale("log")
a2.set_xlim(ph.SKOTT_HOJD_MIN, ph.SKOTT_HOJD_MAX)
a2.set_xticks([0.01, 0.1, 1, 10])
a2.set_xticklabels(["0.01", "0.1", "1", "10"])

stil.spara(fig, "18-12")
