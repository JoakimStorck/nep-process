# Figur 15-12: Budykos kurva, ritad efter Donohue m.fl. 2007 ekv. 12
# (refs/donohue-2007.pdf): andelen av regnet som avdunstar,
# E/P = [φ · tanh(1/φ) · (1 − exp(−φ))]^½, mot torrhetsindex φ = ET₀/P, med
# de två gränserna (inte mer än regnet, inte mer än energin räcker till).
#
# Modellens två klimat: φ räknas ur världens egen ET₀ och regn
# (varldar.py, samma tal som figur 14-10). Den uppmätta avdunstningen vid
# 48° N är kapitlets: av 551 mm regn gick 0–78 mm till havet över
# byggandets steg och 3–6 mm i den sista fullständiga budgeten (tabell
# 15-staircase, groundwater-raden). Vid 30° N är budgeten inte mätt.

import numpy as np

import stil
from varldar import et0_och_regn_per_manad


def budyko(phi):
    phi = np.asarray(phi, dtype=np.float64)
    return np.sqrt(phi * np.tanh(1.0 / phi) * (1.0 - np.exp(-phi)))


for phi in (0.5, 0.7, 1.0, 1.5, 2.0, 3.0):
    print(f"φ {phi}: avrinning {1.0 - float(budyko(phi)):.2f}")

klimat = {}
for lat in (30.0, 48.0):
    et0, regn = et0_och_regn_per_manad(lat)
    klimat[lat] = (et0.sum(), regn.sum(), et0.sum() / regn.sum())
    print(f"{lat:.0f}° N: ET0 {et0.sum():.0f}, regn {regn.sum():.0f}, φ {klimat[lat][2]:.2f}, "
          f"kurvan väntar avrinning {1 - float(budyko(klimat[lat][2])):.2f}")

P48 = klimat[48.0][1]
MATT_STEGEN = (0.0, 78.0)      # mm till havet, byggandets steg
MATT_SIST = (3.0, 6.0)         # mm till havet, sista fullständiga budgeten

fig, ax = stil.figur(hojd_mm=62)
phi = np.linspace(0.02, 4.0, 400)
ax.plot(phi, np.minimum(phi, 1.0), color=stil.KALLA, lw=0.7, ls=(0, (4, 2)))
ax.plot(phi, budyko(phi), color=stil.KALLA, lw=1.0)
stil.etikett(ax, 0.47, 0.62, "energy\nlimit", ha="right", farg=stil.TEXT2, linespacing=1.15)
stil.etikett(ax, 3.95, 1.03, "water limit: no more than the rain", ha="right", va="bottom",
             farg=stil.TEXT2)
stil.etikett(ax, 3.45, 0.925, "Budyko's curve", ha="center", va="top")

# 48° N: uppmätt
x48 = klimat[48.0][2]
lo, hi = (1.0 - MATT_STEGEN[1] / P48, 1.0 - MATT_STEGEN[0] / P48)
ax.plot([x48, x48], [lo, hi], color=stil.MODELL, lw=2.4, solid_capstyle="butt", alpha=0.45)
ax.plot([x48], [1.0 - np.mean(MATT_SIST) / P48], "o", color=stil.MODELL, ms=3.5,
        mec="white", mew=0.6, zorder=5)
ax.plot([x48], [budyko(x48)], "o", color=stil.KALLA, ms=3.0, mfc="white", mew=0.8, zorder=5)
stil.etikett(ax, x48 + 0.07, 0.993, "the model at 48° N", ha="left", va="top", fontsize=6.0)

# 30° N: inte mätt
x30 = klimat[30.0][2]
ax.plot([x30], [budyko(x30)], "o", color=stil.KALLA, ms=3.0, mfc="white", mew=0.8, zorder=5)
ax.plot([x30, x30], [0.0, float(budyko(x30)) - 0.025], color=stil.SERIE3, lw=0.6, ls=":")
stil.etikett(ax, x30 + 0.07, 0.5, "the model at 30° N,\nnot yet measured", ha="left",
             farg=stil.TEXT2, linespacing=1.15)

ax.set_xlim(0, 4)
ax.set_ylim(0, 1.12)
ax.set_xlabel("aridity index, ET$_0$ / rain")
ax.set_ylabel("share of the rain that evaporates")
stil.spara(fig, "15-12")
