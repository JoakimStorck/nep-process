# Figur 15-6: basflödets avtagande. Grundvattnet är ett linjärt magasin,
# Q = κ · G (Beck m.fl. 2013 ekv. 1, refs/beck-2013.pdf), och modellen tar
# varje dygn andelen 1 − exp(−κ · dygn) av förrådet, exakt för magasinet
# (hydro.soil_pass, `gw_frac`). Kurvorna stegas så, ett dygn i taget, från
# ett förråd på 1. κ för modellen är WorldParams.grundvatten_kappa; Becks
# medianer per klimat står i hans tabell 4 (s. 7856), som kapitlet citerar:
# 0,05 för klimat med kall vinter, 0,08 för tempererat utan torrperiod och
# 0,17 för stäpp, vilket världen vid 30° N är.

import math

import numpy as np

import stil
from world import WorldParams

DAGAR = 30
KAPPA_MODELL = float(WorldParams().grundvatten_kappa)
BECK = [(0.05, "cold winter"), (0.08, "temperate"), (0.17, "steppe")]


def recession(kappa: float) -> np.ndarray:
    gw_frac = 1.0 - math.exp(-kappa * 1.0)
    G = [1.0]
    for _ in range(DAGAR):
        G.append(G[-1] * (1.0 - gw_frac))
    return np.array(G)


fig, ax = stil.figur(hojd_mm=56)
fig.subplots_adjust(right=0.66)
d = np.arange(DAGAR + 1)
farger = {0.05: stil.SERIE2, 0.08: stil.MODELL, 0.17: stil.SERIE3}
ax.axhline(0.5, color=stil.SVAG, lw=0.4, ls=":")
stil.etikett(ax, DAGAR + 1.0, 1.0, "$\\kappa$ per day", ha="left", farg=stil.TEXT2)
for kappa, namn in BECK:
    G = recession(kappa)
    halv = math.log(2.0) / kappa
    modell = abs(kappa - KAPPA_MODELL) < 1e-12
    ax.plot(d, G, color=farger[kappa], lw=1.4 if modell else 1.0, clip_on=False)
    ax.plot([halv], [0.5], "o", color=farger[kappa], ms=2.8, mec="white", mew=0.5, zorder=5)
    text = f"{kappa:.2f}, {namn}" + ("\n(the model)" if modell else "")
    stil.etikett(ax, DAGAR + 1.0, G[-1], text, ha="left", linespacing=1.15)
    print(f"κ {kappa:.2f}: halveringstid {halv:.1f} dygn, kvar efter {DAGAR} dygn {G[-1]:.3f}")
stil.etikett(ax, DAGAR, 0.52, "half gone", ha="right", va="bottom", farg=stil.TEXT2)
ax.set_yscale("log")
ax.set_ylim(0.005, 1.0)
ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
ax.set_yticklabels(["0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1"])
ax.minorticks_off()
ax.set_xlim(0, DAGAR)
ax.set_xlabel("days without percolation")
ax.set_ylabel("groundwater left\n(share of the start)")
stil.spara(fig, "15-6")
