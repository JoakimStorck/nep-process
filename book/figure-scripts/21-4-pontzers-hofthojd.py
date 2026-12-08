# Figur 21-4: Pontzers höfthöjder. De sju däggdjuren 0,2–74 kg med mätt
# höfthöjd i Pontzer 2007 (tabell 1 och 2; figure-data/pontzer-2007.csv) och
# förlagans regression h = 0,104 · M^0,472 m (djurets_forlaga.hoft_hojd, 0380),
# med modellens massor 0,2–4 kg utmärkta. Häst och elefant, som regressionen
# lämnar utanför, står som ofyllda punkter; med dem blir exponenten 0,40.
#
# Skriptet räknar om regressionen ur tabellens tal och prövar att den ger
# förlagans konstanter, så att figuren och modellen inte kan glida isär.

import csv

import numpy as np

import stil
import djurets_forlaga as df

with open(stil.BOK / "figure-data" / "pontzer-2007.csv", newline="") as f:
    rader = list(csv.DictReader(f))
M = np.array([float(r["massa_kg"]) for r in rader])
h = np.array([float(r["hofthojd_cm"]) for r in rader])
med = np.array([r["i_regressionen"] == "ja" for r in rader])
namn = [r["namn"] for r in rader]

b, lg_a = np.polyfit(np.log10(M[med]), np.log10(h[med] / 100.0), 1)
a = 10 ** lg_a
r2 = np.corrcoef(np.log10(M[med]), np.log10(h[med]))[0, 1] ** 2
b9, _ = np.polyfit(np.log10(M), np.log10(h), 1)
print(f"de sju: h = {a:.4f} · M^{b:.3f} m, r² = {r2:.3f}; med häst och elefant exponenten {b9:.2f}")
assert abs(a - df.HOFT_A_M) < 5e-4 and abs(b - df.HOFT_EXP) < 5e-4, "förlagans regression har ändrats"
for m in (0.2, 4.0):
    print(f"  {m} kg: kurvan {df.hoft_hojd(m) * 100:.1f} cm")

M_MIN, M_MAX = 0.2, 4.0
fig, ax = stil.figur(hojd_mm=62)
ax.axvspan(M_MIN, M_MAX, color=stil.SKUGGA, lw=0, zorder=0)
stil.etikett(ax, np.sqrt(M_MIN * M_MAX), 200, "the model's\nmasses", ha="center", va="top",
             farg=stil.TEXT2, fontsize=6.0, linespacing=1.1)

# Regressionen heldragen över de sju punkternas massor, streckad utanför.
x = np.logspace(np.log10(0.1), np.log10(2500), 200)
y = np.array([df.hoft_hojd(m) for m in x]) * 100.0
lo, hi = M[med].min(), M[med].max()
inne = (x >= lo) & (x <= hi)
ax.plot(x[inne], y[inne], color=stil.MODELL, zorder=2)
for del_ in (x <= lo, x >= hi):
    ax.plot(x[del_], y[del_], color=stil.MODELL, lw=0.8, ls=(0, (3, 2)), zorder=2)
stil.etikett(ax, 6.0, 8.0, r"$h = 0.104\,M^{\,0.472}$ m", ha="left", farg=stil.MODELL)

ax.plot(M[med], h[med], "o", color=stil.KALLA, ms=3.2, zorder=3)
ax.plot(M[~med], h[~med], "o", mfc="white", mec=stil.KALLA, mew=0.7, ms=3.2, zorder=3)

# Etiketterna vid punkterna; hundarna och geten ligger tätt och får egna lägen.
lagen = {
    "rat": (1.3, 1.0, "left", "center"),
    "cat": (0.78, 1.0, "right", "center"),
    "dog (small)": (1.3, 0.97, "left", "center"),
    "goat": (0.80, 1.0, "right", "center"),
    "dog (medium)": (1.12, 0.84, "left", "top"),
    "dog (large)": (0.82, 1.06, "right", "bottom"),
    "caribou": (0.80, 1.04, "right", "bottom"),
    "horse": (1.0, 0.86, "center", "top"),
    "elephant": (1.0, 0.86, "center", "top"),
}
for m, hh, n in zip(M, h, namn):
    fx, fy, ha, va = lagen[n]
    stil.etikett(ax, m * fx, hh * fy, n, ha=ha, va=va, fontsize=6.0,
                 farg=stil.TEXT if n not in ("horse", "elephant") else stil.TEXT2)
stil.etikett(ax, 850, 72, "not in the fit", ha="center", va="top", farg=stil.TEXT2, fontsize=6.0)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.1, 2500)
ax.set_ylim(2, 230)
ax.set_xticks([0.1, 1, 10, 100, 1000])
ax.set_xticklabels(["0.1", "1", "10", "100", "1000"])
ax.set_yticks([2, 5, 10, 20, 50, 100, 200])
ax.set_yticklabels(["2", "5", "10", "20", "50", "100", "200"])
ax.minorticks_off()
ax.set_xlabel("body mass (kg)", labelpad=1)
ax.set_ylabel("hip height (cm)")
stil.spara(fig, "21-4")
