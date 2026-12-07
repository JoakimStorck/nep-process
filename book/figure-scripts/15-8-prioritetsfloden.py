# Figur 15-8: en sänka fylls. Prioritetsfloden (drainage._priority_flood,
# modellens egen) går från havet och uppåt och höjer varje cell i en sluten
# sänka till höjden av dess tröskel; skillnaden mellan den fyllda ytan och
# marken blir sjön. Här körs floden på en påhittad profil, en rad celler med
# två grannar var och havet i vänsterkanten; i modellen går den över kartans
# sex grannar per cell. Profilen är en illustration, inte en modellvärld.

import numpy as np

import stil
from drainage import _priority_flood

N = 400
x = np.linspace(0.0, 1.0, N)
# Påhittad profil (meter): stigande från havet, med tre slutna sänkor.
z = (-3.0 + 30.0 * x
     - 9.0 * np.exp(-((x - 0.36) / 0.05) ** 2)
     - 11.0 * np.exp(-((x - 0.48) / 0.035) ** 2)
     - 6.0 * np.exp(-((x - 0.78) / 0.045) ** 2))
grannar = np.stack([np.maximum(np.arange(N) - 1, 0), np.minimum(np.arange(N) + 1, N - 1)],
                   axis=1).astype(np.int32)
hav = z < 0.0
hav[np.argmax(~hav):] = False            # bara den sammanhängande kusten
fylld, _ = _priority_flood(z, grannar, hav)
sjo = (fylld > z + 1e-9) & ~hav

# Sjöarna och deras trösklar
sjoar = []
i = 0
while i < N:
    if sjo[i]:
        j = i
        while j < N and sjo[j]:
            j += 1
        sjoar.append((i, j, float(fylld[i])))
        i = j
    else:
        i += 1
for a, b, niva in sjoar:
    print(f"sjö x {x[a]:.2f}–{x[b - 1]:.2f}: yta {niva:.2f} m, djupast {float((fylld - z)[a:b].max()):.2f} m")

fig, ax = stil.figur(hojd_mm=50)
botten = -9.0
ax.fill_between(x, botten, z, color="#D9D2C5", lw=0, zorder=1)
ax.plot(x, z, color=stil.KALLA, lw=0.8, zorder=3)
ax.fill_between(x, z, fylld, where=sjo, color=stil.SERIE2, alpha=0.55, lw=0, zorder=2,
                interpolate=True)
ax.fill_between(x, np.minimum(z, 0.0), 0.0, where=hav | (x < 0.02), color=stil.SERIE2,
                alpha=0.55, lw=0, zorder=2)
ax.plot(x, np.where(sjo, fylld, np.nan), color=stil.MODELL, lw=1.0, ls=(0, (4, 2)), zorder=4)

for a, b, niva in sjoar:
    # Tröskeln: cellen strax nedströms (åt havet) där den fyllda ytan börjar falla.
    k = a - 1
    ax.plot([x[k]], [z[k]], "o", color=stil.KALLA, ms=2.8, mfc="white", mew=0.8, zorder=5)
    stil.etikett(ax, 0.5 * (x[a] + x[b - 1]), niva + 1.2, "lake", ha="center", va="bottom")
    stil.etikett(ax, x[k] - 0.01, z[k] + 1.0, "rim", ha="right", va="bottom", farg=stil.TEXT2)
stil.etikett(ax, 0.015, 1.0, "sea", ha="left", va="bottom", farg=stil.TEXT2)
stil.etikett(ax, 0.43, -2.6, "each lake spills over its rim\ninto the next one towards the sea",
             ha="center", va="top", farg=stil.TEXT2, linespacing=1.15, fontsize=6.0)
stil.etikett(ax, 0.98, 4.0, "dashed: the surface\nafter the flood", ha="right", va="bottom",
             farg=stil.TEXT2, linespacing=1.15)

ax.set_xlim(0, 1)
ax.set_ylim(botten, 36)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.set_ylabel("height (m)")
stil.spara(fig, "15-8")
