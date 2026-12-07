# Figur 17-2: ljusets utsläckning i ett bestånd, Monsi & Saekis lag
# I/I₀ = exp(−k L) (Monsi & Saeki 1953, refs/monsi-1953.pdf), för k = 0,3,
# 0,5 och 0,9, med deras ängar och modellens bestånd utmärkta. Modellens k
# är WorldParams.light_extinction, den som cellens ljusfångst 1 − exp(−k L)
# räknas med.
#
# Talen ur källorna, som kapitlet anger dem: Monsi & Saekis höga ängar,
# bladyta 4–7 och 2–3 % av ljuset vid marken; deras bestånd av silvergräs,
# bladyta 11 och 1,3 % (tabell 5); världens gräsmarker i medel 1,7, spridda
# 0,3–5 (Scurlock m.fl. 2001 tabell 6). Modellens bladyta, omkring 0,5, är
# kapitlets uppmätta tal (kapitel 17, "What the model gets is a sparse
# stand"), inte räknat här.

import numpy as np

import stil
from matplotlib.patches import Rectangle
from world import WorldParams

K_MODELL = float(WorldParams().light_extinction)
L_MODELL = 0.5

L = np.linspace(0.0, 12.0, 300)
fig, ax = stil.figur(hojd_mm=62)

# Världens gräsmarker (Scurlock) som band, ängarna som ruta
ax.axvspan(0.3, 5.0, color=stil.SKUGGA, lw=0, zorder=0)
ax.axvline(1.7, color=stil.SVAG, lw=0.5, ls=":", zorder=1)
ax.add_patch(Rectangle(
    (4.0, 0.02), 3.0, 0.01, facecolor="none", edgecolor=stil.KALLA, lw=0.8, zorder=4))
ax.plot([11.0], [0.013], "s", color=stil.KALLA, ms=3.0, mfc="white", mew=0.8, zorder=4)

for k, farg in ((0.3, stil.SVAG), (0.5, stil.MODELL), (0.9, stil.SVAG)):
    y = np.exp(-k * L)
    ax.plot(L, y, color=farg, lw=1.4 if k == K_MODELL else 0.9)
    i = np.searchsorted(L, 9.0 if k < 0.8 else 3.2)
    stil.etikett(ax, L[i] + 0.15, y[i] * 1.2, f"$k$ = {k:.1f}" + (" (the model)" if k == K_MODELL else ""),
                 ha="left", va="bottom")

y_m = float(np.exp(-K_MODELL * L_MODELL))
ax.plot([L_MODELL], [y_m], "o", color=stil.MODELL, ms=3.5, mec="white", mew=0.6, zorder=5)
print(f"k {K_MODELL}: vid bladyta {L_MODELL} når {y_m:.2f} av ljuset marken; "
      f"vid 1,7 {np.exp(-K_MODELL * 1.7):.2f}; vid 4–7 {np.exp(-K_MODELL * 7):.3f}–{np.exp(-K_MODELL * 4):.3f}")

stil.etikett(ax, L_MODELL + 0.25, y_m * 1.12, f"the model's stands,\n{y_m:.0%} to the ground",
             ha="left", va="bottom", linespacing=1.15)
stil.etikett(ax, 1.85, 0.0062, "the world's\ngrasslands,\nmean 1.7", ha="left", va="bottom",
             farg=stil.TEXT2, linespacing=1.15)
stil.etikett(ax, 6.65, 0.0103, "Monsi and Saeki's\nmeadows", ha="center", va="center",
             farg=stil.TEXT2, linespacing=1.15)
stil.etikett(ax, 11.0, 0.0105, "silver grass", ha="center", va="top", farg=stil.TEXT2)

ax.set_yscale("log")
ax.set_ylim(0.005, 1.15)
ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
ax.set_yticklabels(["1%", "2%", "5%", "10%", "20%", "50%", "100%"])
ax.minorticks_off()
ax.set_xlim(0, 12)
ax.set_xlabel("leaf area index (leaf area per ground area)")
ax.set_ylabel("light reaching the ground")
stil.spara(fig, "17-2")
