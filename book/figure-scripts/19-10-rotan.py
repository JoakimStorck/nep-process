# Figur 19-10: röterisken och den förväntade livslängden mot strukturandelen
# och temperaturen. Risken per år är 12 / phenotype.flora_lifespan(s) gånger
# nedbrytningens klimatfaktor (Population._rot_klimat, här genom
# varldar.klimatfaktor), i fuktig mark; livslängden är dess invers.
# Lines m.fl. 2010 (refs/lines-2010.pdf, tabell 1 s. 7): medianen 0,5 % per
# år för 21 trädarter vid 20 cm stamdiameter, i artens eget klimat, spann
# 0,05–4 %. Medianen är modellens nivå för en vedartad planta
# (ROT_S_VED = 0,85) vid 10 °C.

import numpy as np

import stil
import phenotype as ph
from varldar import klimatfaktor

s = np.linspace(0.0, 1.0, 201)
TEMPERATURER = [(0.0, stil.SERIE2), (10.0, stil.MODELL), (20.0, stil.SERIE3)]
risk = {}
for T, _ in TEMPERATURER:
    f = float(klimatfaktor(np.array([T]), np.array([1.0]))[0])
    risk[T] = 12.0 / ph.flora_lifespan(s) * f
    print(f"{T:4.0f} °C: klimat {f:.2f}, risk {risk[T][0]:.2%}–{risk[T][-1]:.2%} per år, "
          f"livslängd {1 / risk[T][0]:.0f}–{1 / risk[T][-1]:.0f} år; vid s 0,05 {12 / ph.flora_lifespan(0.05) * f:.2%}")

fig, (a1, a2) = stil.figur(hojd_mm=96, nrows=2, sharex=True, gridspec_kw=dict(hspace=0.3))

# (a) risken
a1.axhspan(0.05, 4.0, color=stil.SKUGGA, lw=0, zorder=0)
a1.axhline(0.5, color=stil.KALLA, lw=0.6, ls=(0, (4, 2)))
for T, farg in TEMPERATURER:
    a1.plot(s, 100 * risk[T], color=farg, lw=1.4 if T == 10.0 else 1.0)
    stil.etikett(a1, 0.02, 100 * risk[T][4] * 1.18, f"{T:.0f} °C", ha="left", va="bottom")
a1.plot([ph.ROT_S_VED], [0.5], "o", color=stil.MODELL, ms=3.5, mec="white", mew=0.6, zorder=5)
stil.etikett(a1, 0.3, 0.5 * 1.12, "Lines's median, 0.5%", ha="left", va="bottom", farg=stil.TEXT2)
stil.etikett(a1, 0.99, 3.6, "Lines's range,\n21 tree species", ha="right", va="top", farg=stil.TEXT2,
             linespacing=1.15)
a1.set_yscale("log")
a1.set_ylim(0.04, 8)
a1.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5])
a1.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
a1.minorticks_off()
a1.set_ylabel("risk of rot\n(per cent a year)")
stil.panelbokstav(a1, "a")

# (b) livslängden
for T, farg in TEMPERATURER:
    a2.plot(s, 1.0 / risk[T], color=farg, lw=1.4 if T == 10.0 else 1.0)
    stil.etikett(a2, 0.02, 1.0 / risk[T][4] * 1.15, f"{T:.0f} °C", ha="left", va="bottom")
a2.set_yscale("log")
a2.set_ylim(10, 2000)
a2.set_yticks([10, 20, 50, 100, 200, 500, 1000])
a2.set_yticklabels(["10", "20", "50", "100", "200", "500", "1000"])
a2.minorticks_off()
a2.set_ylabel("expected lifespan\n(years)")
a2.set_xlim(0, 1)
a2.set_xlabel("structural fraction of the plant")
stil.panelbokstav(a2, "b")
stil.spara(fig, "19-10")
