# Figur 14-10: referensavdunstningen ET₀ och regnet månad för månad vid 30°
# och 48° N. Talen räknas av världens egna metoder: `_update_temperature`
# (årstidens temperatur och ET₀ ur klimat.et0_dygn, med världens fuktighet
# och vind per månad) och `_rain_now` (årssumman fördelad efter
# `nederbord_manadsandel`). Objektet skapas utan __init__, så att varken
# terräng eller dränering byggs; utan dränering är orografin 1, alltså
# regnet före höjdens lyft. Båda världarna har förvalens fuktighet, vind och
# regn (för 46–50° N), som kapitlet säger.

import math

import numpy as np

import stil
import klimat
from world import World, WorldParams, DYGN


def varld(lat: float) -> World:
    w = World.__new__(World)
    w.WP = WorldParams(latitud=lat)
    w.drainage = None
    w._oro = None
    w.T_mean = float(klimat.arsmedeltemperatur(lat, w.WP.kontinentalitet))
    w.T_amp = float(klimat.arsamplitud(lat, w.WP.kontinentalitet)) * klimat.halvklotstecken(lat)
    w.season_lag = float(klimat.faseftersläpning(lat, w.WP.kontinentalitet))
    w.t = 0.0
    return w


def per_manad(w: World):
    """ET₀ och regn i mm per kalendermånad, ur dygnsvärden över ett år."""
    et0 = np.zeros(12)
    regn = np.zeros(12)
    for dag in range(365):
        # Kalenderdag → modellens tid (t = 0 vid vårdagjämningen), mitt på dygnet.
        w.t = ((dag + 0.5 - klimat._VARDAGJAMNING_J) % 365.0) / 365.0 * 12.0
        w._update_temperature()
        m = min(11, int(dag / 365.0 * 12.0))
        et0[m] += w.et0_mm_dygn
        regn[m] += w._rain_now() * DYGN        # mm per månad → mm per dygn
    return et0, regn


fig, ax = stil.figur(hojd_mm=58)
x = np.arange(12) + 0.5
resultat = {}
for lat in (30.0, 48.0):
    resultat[lat] = per_manad(varld(lat))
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
