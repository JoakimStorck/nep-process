# Figur 16-4: nedbrytningens klimat. Temperaturfaktorn ur Lloyd & Taylor
# (refs/lloyd-1994.pdf ekv. 11) mot en fast fördubbling per tio grader
# (Q10 = 2), och fuktfunktionen efter Bauer m.fl. 2008 i Sierra m.fl. 2015
# (refs/sierra-2015.pdf tabell 2). Båda är 1 vid 10 °C i fuktig mark.
#
# Faktorn räknas av världens egen metod, `World._nedbrytningens_klimat`,
# på ett objekt som bara har de fält metoden läser: cellernas temperatur,
# markvattnet, kapaciteten och ett hav utan celler. Ändras metoden ändras
# figuren med den.

from types import SimpleNamespace

import numpy as np

import stil
from world import World, WorldParams


def klimatfaktor(T, W):
    """f(T) · f(W) per punkt, ur världens metod."""
    T = np.asarray(T, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    n = T.size
    WP = WorldParams()
    w = SimpleNamespace(
        WP=WP,
        temperature_of_cells=lambda c: T[c],
        soil_water=W * float(WP.soil_capacity),
        water=np.zeros(n, dtype=np.float32),
        drainage=SimpleNamespace(sea=np.zeros(n, dtype=bool)),
    )
    return World._nedbrytningens_klimat(w, np.arange(n))


fig, (a1, a2) = stil.figur(hojd_mm=92, nrows=2, gridspec_kw=dict(hspace=0.55))

# (a) temperaturen, i fuktig mark (W = 1, alltså f(W) = 1)
T = np.linspace(-10.0, 35.0, 451)
f_T = klimatfaktor(T, np.ones_like(T))
q10 = 2.0 ** ((T - 10.0) / 10.0)
a1.plot(T, q10, color=stil.KALLA, lw=0.9, ls=(0, (4, 2)))
a1.plot(T, f_T, color=stil.MODELL)
a1.axvline(10.0, color=stil.SVAG, lw=0.4, ls=":")
a1.axhline(1.0, color=stil.SVAG, lw=0.4, ls=":")
stil.etikett(a1, 9.0, 2.6, "Lloyd and Taylor\n(the model)",
             ha="right", linespacing=1.15)
stil.etikett(a1, 23.0, 0.6, "doubling per\nten degrees",
             ha="left", farg=stil.TEXT2, linespacing=1.15)
a1.set_xlim(-10, 35)
a1.set_ylim(0, None)
a1.set_xlabel("temperature (°C)")
a1.set_ylabel("rate of decay\n(1 at 10 °C)")
stil.panelbokstav(a1, "a")
for t in (0.0, 20.0, 30.0):
    print(f"T {t:4.0f} °C: Lloyd–Taylor {np.interp(t, T, f_T):.2f}, Q10=2 {2 ** ((t - 10) / 10):.2f}")

# (b) fukten, vid 10 °C
W = np.linspace(0.0, 1.0, 201)
f_W = klimatfaktor(np.full_like(W, 10.0), W)
a2.plot(W, f_W, color=stil.MODELL)
a2.axvline(0.5, color=stil.SVAG, lw=0.4, ls=":")
stil.etikett(a2, 0.52, 0.45, "$4W(1-W)$ below half full,\n1 above", ha="left", linespacing=1.15)
a2.set_xlim(0, 1)
a2.set_ylim(0, 1.1)
a2.set_xlabel("soil water, share of what the root zone holds ($W$)")
a2.set_ylabel("rate of decay\n(1 in moist soil)")
stil.panelbokstav(a2, "b")

stil.spara(fig, "16-4")
