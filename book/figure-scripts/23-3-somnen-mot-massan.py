# Figur 23-3: sömn mot kroppsmassa hos växtätare och köttätare, med
# modellens kurva, phenotype.somn_h_per_dygn = 9,47 · M^−0,159 timmar.
#
# Punkterna är msleep-datamängden (figure-data/msleep.csv, se README där):
# växtätarna (vore = herbi, 32 arter) som kurvan är anpassad till, och
# köttätarna (carni, 19 arter). Skriptet anpassar om växtätarna och
# kontrollerar att det ger modellens konstanter. Kurvan ritas hel över
# modellens djur, 0,05–5 kg, och streckad över resten av växtätarnas massor.

import csv
from pathlib import Path

import numpy as np

import stil
import phenotype as ph

DATA = Path(__file__).resolve().parents[1] / "figure-data" / "msleep.csv"
rader = list(csv.DictReader(DATA.open()))


def grupp(vore):
    d = np.array([(float(r["bodywt"]), float(r["sleep_total"])) for r in rader if r["vore"] == vore])
    return d[:, 0], d[:, 1]


Mh, Sh = grupp("herbi")
Mc, Sc = grupp("carni")
b, a = np.polyfit(np.log(Mh), np.log(Sh), 1)
r = np.corrcoef(np.log(Mh), np.log(Sh))[0, 1]
bc, ac = np.polyfit(np.log(Mc), np.log(Sc), 1)
rc = np.corrcoef(np.log(Mc), np.log(Sc))[0, 1]
print(f"växtätare n {Mh.size}: {np.exp(a):.2f} · M^{b:.3f}, r {r:.2f}")
print(f"köttätare n {Mc.size}: {np.exp(ac):.2f} · M^{bc:.3f}, r {rc:.2f}")
assert abs(np.exp(a) - ph.SOMN_H_REF) < 0.01 and abs(b - ph.SOMN_EXP) < 0.001
print(f"modellen vid 1,2 kg: {float(ph.somn_h_per_dygn(1.2)):.2f} h")

fig, ax = stil.figur(hojd_mm=60)
ax.axvspan(0.05, 5.0, color=stil.SKUGGA, lw=0, zorder=0)
ax.plot(Mc, Sc, "o", color=stil.SERIE3, ms=3.0, mfc="white", mew=0.8, zorder=3)
ax.plot(Mh, Sh, "o", color=stil.KALLA, ms=2.6, mec="white", mew=0.4, zorder=4)
M = np.logspace(np.log10(Mh.min()), np.log10(Mh.max()), 200)
inne = (M >= 0.05) & (M <= 5.0)
y = ph.somn_h_per_dygn(M)
ax.plot(M, y, color=stil.MODELL, lw=0.8, ls=(0, (4, 2)), zorder=5)
ax.plot(M[inne], y[inne], color=stil.MODELL, lw=1.6, zorder=6)

stil.etikett(ax, np.sqrt(0.05 * 5.0), 0.5, "the model's animals", ha="center", va="bottom",
             farg=stil.TEXT2)
stil.etikett(ax, 120, float(ph.somn_h_per_dygn(120)) + 2.6,
             f"the model, {ph.SOMN_H_REF:.1f} $M^{{{ph.SOMN_EXP:.2f}}}$ hours", ha="left", va="bottom")
stil.etikett(ax, 0.0068, 3.6, "herbivores", ha="left", va="center")
ax.plot([0.0056], [3.6], "o", color=stil.KALLA, ms=2.6, mec="white", mew=0.4)
stil.etikett(ax, 0.0068, 1.9, "carnivores", ha="left", va="center")
ax.plot([0.0056], [1.9], "o", color=stil.SERIE3, ms=3.0, mfc="white", mew=0.8)

ax.set_xscale("log")
ax.set_xlim(0.004, 10000)
ax.set_xticks([0.01, 0.1, 1, 10, 100, 1000, 10000])
ax.set_xticklabels(["0.01", "0.1", "1", "10", "100", "1000", "10 000"])
ax.minorticks_off()
ax.set_ylim(0, 21)
ax.set_yticks([0, 4, 8, 12, 16, 20])
ax.set_xlabel("body mass (kg)")
ax.set_ylabel("sleep (hours a day)")
stil.spara(fig, "23-3")
