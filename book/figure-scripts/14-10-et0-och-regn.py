# Figur 14-10: referensavdunstningen ET₀ och regnet månad för månad vid 30°
# och 48° N. Talen räknas av världens egna metoder: `_update_temperature`
# (årstidens temperatur och ET₀ ur klimat.et0_dygn, med världens fuktighet
# och vind per månad) och `_rain_now` (årssumman fördelad efter
# `nederbord_manadsandel`), på världen utan terräng i varldar.py; utan
# dränering är orografin 1, alltså regnet före höjdens lyft. Båda världarna
# har förvalens fuktighet, vind och regn (för 46–50° N), som kapitlet säger.

import numpy as np

import stil
from varldar import varld, et0_och_regn_per_manad as per_manad


fig, ax = stil.figur(hojd_mm=58)
x = np.arange(12) + 0.5
resultat = {}
for lat in (30.0, 48.0):
    resultat[lat] = per_manad(lat)
    et0, regn = resultat[lat]
    print(f"{lat:.0f}° N: ET0 {et0.sum():.0f} mm/år, regn {regn.sum():.0f} mm/år, "
          f"T {varld(lat).T_mean:.1f} ± {abs(varld(lat).T_amp):.1f} °C")

regn = resultat[30.0][1]
assert np.allclose(regn, resultat[48.0][1])
ax.bar(x, regn, width=0.72, color=stil.SKUGGA, edgecolor="none", zorder=1)
for lat, farg in ((30.0, stil.SERIE3), (48.0, stil.MODELL)):
    ax.plot(x, resultat[lat][0], color=farg, marker="o", ms=2.5, zorder=3)
et30, et48 = resultat[30.0][0], resultat[48.0][0]
stil.etikett(ax, 9.35, 150, f"ET$_0$ at 30° N\n{et30.sum():.0f} mm a year",
             ha="left", linespacing=1.2)
stil.etikett(ax, 6.0, 0.5 * (et48.max() + regn.max()) + 6,
             f"ET$_0$ at 48° N\n{et48.sum():.0f} mm a year", ha="center", linespacing=1.2)
stil.etikett(ax, 0.1, et30.max() + 12, f"bars: rain, {regn.sum():.0f} mm a year,\nthe same at both",
             ha="left", va="top", farg=stil.TEXT2, linespacing=1.2)

stil.manadsaxel(ax)
ax.set_ylabel("millimetres a month")
ax.set_ylim(0, et30.max() + 15)
stil.spara(fig, "14-10")
