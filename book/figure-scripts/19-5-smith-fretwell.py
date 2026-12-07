# Figur 19-5: Smith och Fretwells tangent i modellen. Etableringens
# sannolikhet mot fröets förråd för tre nivåer av trängsel, och avkastningen
# per gram, p/r, med sitt maximum på halvmättnaden. Ur modellens egen
# funktion, phenotype.establish_p (Hillexponent 2, halvmättnaden
# ESTABLISH_HALF · exp(ESTABLISH_CROWD · trängsel)).
#
# Nivåerna: öppen mark (trängsel 0, halvmättnaden 50 g), en mellannivå
# (trängsel 1) och den trängsel där halvmättnaden blir omkring 5 kg, som i
# den äldre mätningen kapitlet nämner (ln 100 / ESTABLISH_CROWD).

import math

import numpy as np

import stil
import phenotype as ph

r = np.logspace(math.log10(ph.SEED_MASS_MIN), math.log10(50.0), 600)   # kg förråd
nivaer = [
    (0.0, stil.MODELL, "open ground", "right"),
    (1.0, stil.SERIE2, "crowded", "center"),
    (math.log(100.0) / ph.ESTABLISH_CROWD, stil.SERIE3, "very crowded", "left"),
]


def halv(c):
    return ph.ESTABLISH_HALF * math.exp(ph.ESTABLISH_CROWD * c)


def text_kg(kg):
    return f"{kg * 1000:.0f} g" if kg < 1 else f"{kg:.1f} kg"


fig, (a1, a2) = stil.figur(hojd_mm=92, nrows=2, sharex=True, gridspec_kw=dict(hspace=0.18))

for c, farg, namn, justering in nivaer:
    p = ph.establish_p(r, c)
    a1.plot(r, p, color=farg)
    h = halv(c)
    a1.plot([h], [0.5], "o", color=farg, ms=3.0, mec="white", mew=0.5, zorder=4)

    ret = p / r
    ret = ret / ret.max()
    a2.plot(r, ret, color=farg)
    i = int(np.argmax(ret))
    a2.axvline(h, color=farg, lw=0.4, ls=":")
    stil.etikett(a2, h * {"right": 1.15, "left": 0.87, "center": 1.0}[justering], 1.04,
                 f"{namn}\n$r_{{1/2}}$ = {text_kg(h)}", ha=justering, va="bottom",
                 linespacing=1.15)
    print(f"trängsel {c:.2f}: halvmättnad {h:.4g} kg, max p/r vid {r[i]:.4g} kg")

a1.axhline(0.5, color=stil.SVAG, lw=0.4, ls=":")
a1.set_ylim(0, 1.02)
a1.set_ylabel("chance of establishment")
stil.panelbokstav(a1, "a")

a2.set_ylim(0, 1.32)
a2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
a2.set_ylabel("return per gram\n(1 at its best)")
a2.set_xscale("log")
a2.set_xlim(ph.SEED_MASS_MIN, 50.0)
a2.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
a2.set_xticklabels(["0.1 g", "1 g", "10 g", "100 g", "1 kg", "10 kg"])
a2.set_xlabel("the seed's store $r$")
stil.etikett(a2, 2e-4, 0.85, "best at the\nhalf-saturation", ha="left", farg=stil.TEXT2,
             linespacing=1.15)
stil.panelbokstav(a2, "b")
# Modellens fröintervall: förrådet ryms under fröets massa, 0,1 g–0,5 kg.
for ax in (a1, a2):
    ax.axvspan(ph.SEED_MASS_MAX, 50.0, color=stil.SKUGGA, lw=0, zorder=0)
stil.etikett(a1, 0.62, 0.43, "beyond the\nlargest seed", ha="left", farg=stil.TEXT2,
             linespacing=1.15)

stil.spara(fig, "19-5")
