# Figur 14-1: solens upp- och nedgång och dagens längd över året vid 30, 48
# och 60° N, ur modellens egen astronomi (klimat.solens_upp_och_nedgang,
# FAO-56 ekv. 24, 25 och 34). Modellens tid t = 0 är vårdagjämningen, dag
# _VARDAGJAMNING_J i FAO:s räkning; x-axeln är kalendern.

import numpy as np

import stil
import klimat


def t_ur_dag(d):
    """Kalenderdag → modellens tid i månader (t = 0 vid vårdagjämningen)."""
    return ((np.asarray(d, dtype=float) - klimat._VARDAGJAMNING_J) % 365.0) / 365.0 * 12.0


fig, ax = stil.figur(hojd_mm=62)

dagar = np.arange(0, 366)
x = dagar / 365.0 * 12.0
serier = [(30.0, stil.SERIE3), (48.0, stil.MODELL), (60.0, stil.SERIE2)]
rader = []
for lat, farg in serier:
    upp, ned = np.array([klimat.solens_upp_och_nedgang(lat, t) for t in t_ur_dag(dagar)]).T
    ax.plot(x, upp, color=farg)
    ax.plot(x, ned, color=farg)
    stil.etikett(ax, 12.15, upp[-1], f"{lat:.0f}° N", ha="left")
    stil.etikett(ax, 12.15, ned[-1], f"{lat:.0f}° N", ha="left")
    u_s, n_s = klimat.solens_upp_och_nedgang(lat, t_ur_dag(172))
    u_v, n_v = klimat.solens_upp_och_nedgang(lat, t_ur_dag(355))
    rader.append(f"{lat:.0f}° N   {n_s - u_s:4.1f}   {n_v - u_v:4.1f}")
    print(f"{lat:.0f}° N: längsta dag {n_s - u_s:.2f} h, kortaste {n_v - u_v:.2f} h")

stil.etikett(ax, 1.0, 19.6, "sunset", ha="center", farg=stil.TEXT2)
stil.etikett(ax, 1.0, 4.6, "sunrise", ha="center", farg=stil.TEXT2)
ax.text(6.0, 12, "day length (h)\n          June   Dec.\n" + "\n".join(rader),
        ha="center", va="center", fontsize=6.0, color=stil.TEXT2, linespacing=1.3)

stil.manadsaxel(ax)
ax.set_ylim(0, 24)
ax.set_yticks([0, 3, 6, 9, 12, 15, 18, 21, 24])
ax.set_ylabel("solar time (h)")

stil.spara(fig, "14-1")
