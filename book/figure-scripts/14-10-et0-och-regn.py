# Figur 14-10: referensavdunstningen ET₀ och regnet månad för månad i regionen
# (30° N 8,5° Ö på planeten för frö 1), med planetens klimat (0523–0524) mot de
# lånade förvalen som gällde före P14 (CRU-medianen för 46–50° N, kontinentalitet
# 0,55). Talen räknas av världens egna metoder: `_update_temperature`
# (temperaturen och ET₀ ur klimat.et0_dygn, med världens fuktighet och vind per
# månad) och `_rain_now` (årssumman fördelad efter `nederbord_manadsandel`), på
# världen utan terräng i varldar.py; utan dränering är orografin 1, alltså regnet
# före höjdens lyft. Vinden är förvalets i båda.

import numpy as np

import stil
from varldar import et0_och_regn_per_manad as per_manad, planetens


fig, ax = stil.figur(hojd_mm=60)
x = np.arange(12) + 0.5
et_p, regn_p = per_manad(30.0, **planetens(30.0, 8.5))
et_f, regn_f = per_manad(30.0)
for namn, et, regn in (("planeten", et_p, regn_p), ("förvalen", et_f, regn_f)):
    print(f"{namn}: ET0 {et.sum():.0f} mm/år, regn {regn.sum():.0f} mm/år, kvot {regn.sum() / et.sum():.2f}; "
          f"regnets topp månad {int(np.argmax(regn)) + 1}, ET0:s topp {int(np.argmax(et)) + 1}")

ax.bar(x, regn_p, width=0.72, color=stil.SERIE2, edgecolor="none", zorder=2)
ax.step(np.r_[0, x + 0.5], np.r_[regn_f[0], regn_f], where="pre", color=stil.SVAG, lw=0.8,
        ls=(0, (3, 1.5)), zorder=3)
ax.plot(x, et_p, color=stil.MODELL, marker="o", ms=2.5, zorder=4)
ax.plot(x, et_f, color=stil.SVAG, marker="o", ms=2.0, lw=0.8, zorder=3)

def mm(v):
    return f"{v:,.0f}".replace(",", " ")


kw = dict(ha="center", linespacing=1.15)
stil.etikett(ax, 6.0, 138, f"ET$_0$, the planet's\nclimate: {mm(et_p.sum())} mm", **kw)
stil.etikett(ax, 7.3, 194, f"ET$_0$, borrowed: {mm(et_f.sum())} mm", farg=stil.TEXT2, ha="center")
stil.etikett(ax, 6.0, 106, f"rain, the planet's\nclimate (bars): {mm(regn_p.sum())} mm", **kw)
stil.etikett(ax, 6.0, 79, f"rain, borrowed\n(dashed): {mm(regn_f.sum())} mm", farg=stil.TEXT2, **kw)

stil.manadsaxel(ax)
ax.set_ylabel("millimetres a month")
ax.set_ylim(0, 205)
stil.spara(fig, "14-10")
