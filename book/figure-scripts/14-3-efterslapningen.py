# Figur 14-3: årets temperatur mot strålningen vid atmosfärens topp, med
# eftersläpningen utmärkt. Strålningen är klimat.extraterrestrisk_stralning
# (FAO-56 ekv. 21–25), temperaturen världens egen `_update_temperature` på
# världen utan terräng i varldar.py (havsnivå), med medel, amplitud och
# eftersläpning ur klimat för läget. Båda räknas som
# läge i årsspannet, från −1 (årets minsta) till 1 (årets största), så att de
# kan ritas på samma axel; temperaturens tal i grader står i kapitlets text.
# Pilen går från sommarsolståndet till luftens topp och är världens
# eftersläpning `season_lag`. Strålningens egen topp ligger några dagar före
# solståndet, eftersom jorden är längst från solen i juli (FAO-56 ekv. 23).

import numpy as np

import stil
import klimat
from varldar import varld, modelltid


DAGAR = np.arange(0.0, 365.0, 0.25)
KAL = DAGAR / 365.0 * 12.0                                        # kalendermånad, 0–12
T_MOD = np.array([modelltid(d) for d in DAGAR])                  # t = 0 vid vårdagjämningen


def normerad(y):
    y = np.asarray(y, dtype=np.float64)
    mitt = 0.5 * (y.max() + y.min())
    return (y - mitt) / (0.5 * (y.max() - y.min()))


def temperatur(lat):
    w = varld(lat)
    T = np.empty(DAGAR.size)
    for i, t in enumerate(T_MOD):
        w.t = float(t)
        w._update_temperature()
        T[i] = float(w.T_air)
    return w, T


print_rad = "{:.0f}° N: medel {:.1f} °C, amplitud {:.1f}, eftersläpning {:.2f} mån; " \
    "solen högst vid månad {:.2f}, luften varmast vid {:.2f}"

fig, axar = stil.figur(hojd_mm=84, nrows=2, sharex=True, gridspec_kw=dict(hspace=0.25))
for ax, lat, farg, bokstav in ((axar[0], 48.0, stil.MODELL, "a"), (axar[1], 30.0, stil.SERIE3, "b")):
    ra = np.array([klimat.extraterrestrisk_stralning(lat, float(t)) for t in T_MOD])
    w, T = temperatur(lat)
    t_ra, t_luft = KAL[np.argmax(ra)], KAL[np.argmax(T)]
    print(print_rad.format(lat, w.T_mean, abs(w.T_amp), w.season_lag, t_ra, t_luft))
    # Solståndet: t = 3 månader efter vårdagjämningen, i kalendermånader.
    t_sol = (klimat._VARDAGJAMNING_J + 365.0 * 3.0 / 12.0) / 365.0 * 12.0
    assert abs(t_sol + w.season_lag - t_luft) < 0.02
    print(f"   strålningen {ra.min():.1f}–{ra.max():.1f} MJ/m²/dygn")

    ax.plot(KAL, normerad(ra), color=stil.KALLA, lw=0.9, ls=(0, (4, 2)))
    ax.plot(KAL, normerad(T), color=farg)
    for x, f in ((t_ra, stil.KALLA), (t_luft, farg)):
        ax.plot([x], [1.0], "o", color=f, ms=2.8, mec="white", mew=0.5, zorder=5)
    ax.annotate("", xy=(t_luft, 1.2), xytext=(t_sol, 1.2),
                arrowprops=dict(arrowstyle="->", color=stil.TEXT2, lw=0.6,
                                shrinkA=0, shrinkB=0))
    ax.plot([t_sol, t_sol], [1.0, 1.28], color=stil.SVAG, lw=0.4)
    stil.etikett(ax, t_sol - 0.1, 1.2, "solstice", ha="right", farg=stil.TEXT2)
    stil.etikett(ax, t_luft + 0.15, 1.2, f"lag {w.season_lag:.1f} month", ha="left",
                 farg=stil.TEXT2)
    stil.etikett(ax, 2.75, 0.62, "sun at the top\nof the atmosphere", ha="right",
                 farg=stil.TEXT2, linespacing=1.15)
    stil.etikett(ax, 9.55, 0.55, f"air at {lat:.0f}° N", ha="left")
    stil.panelbokstav(ax, bokstav)
    ax.set_ylim(-1.15, 1.38)
    ax.set_yticks([-1, 1])
    ax.set_yticklabels(["least", "most"])
    ax.set_ylabel("place in the year's range")
    stil.manadsaxel(ax)
axar[0].tick_params(axis="x", which="minor", labelbottom=False)
stil.spara(fig, "14-3")
