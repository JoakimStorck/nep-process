# Figur 22-3: siktlinjen genom ängen. Genomsläppet längs en siktlinje i
# ögonhöjd faller som exp(−k · LAD(ögat) · x), med ljusmodellens k
# (WorldParams.light_extinction) och bladytetätheten LAD i ögats höjd: summan
# av blad / höjd över plantor högre än ögat, med bladen jämnt fördelade från
# marken till toppen. LAD räknas av populationens egen metod,
# Population._lad_vid, på ett objekt med ett krontak i en cell; ögats höjd
# avrundas nedåt till metodens höjdkanter (_SIKT_KANTER), som i modellen.
# Ögonhöjderna är phenotype.ogonhojd_m för ett djur på 1 kg, stående och
# spanande (rest på bakbenen).
#
# I modellen räknas genomsläppet cell för cell, tio meter i taget (halv cell
# i djurets egen); här ritas samma lag som funktion av avståndet i meter.
# Bestånden är kapitlets: en halvmetersäng med bladyta 2, och modellens
# glesa bestånd med bladyta 0,5 (kapitel 17); som jämförelse en svål på 0,25 m.

from types import SimpleNamespace

import numpy as np

import stil
import phenotype as ph
from population import Population
from world import WorldParams

K = float(WorldParams().light_extinction)
OGA_STAR = float(ph.ogonhojd_m(1.0, False))
OGA_SPAN = float(ph.ogonhojd_m(1.0, True))


def lad(lai: float, hojd: float, oga: float) -> float:
    stub = SimpleNamespace(_kron=(np.array([0]), np.array([lai]), np.array([hojd])),
                           grid=SimpleNamespace(n_cells=1),
                           _SIKT_KANTER=Population._SIKT_KANTER)
    j = int(np.clip(np.searchsorted(Population._SIKT_KANTER, oga, side="right") - 1, 0,
                    Population._SIKT_KANTER.size - 1))
    return float(Population._lad_vid(stub, j)[0])


x = np.linspace(0.0, 10.0, 400)
BESTAND = [
    ("0.5 m tall, leaf area 2", 2.0, 0.5, stil.KALLA),
    ("0.5 m tall, leaf area 0.5 (the model's)", 0.5, 0.5, stil.MODELL),
    ("0.25 m tall, leaf area 0.5", 0.5, 0.25, stil.SERIE3),
]
print(f"ögat: stående {OGA_STAR:.3f} m, spanande {OGA_SPAN:.3f} m; k {K}")

fig, ax = stil.figur(hojd_mm=60)
for namn, lai, hojd, farg in BESTAND:
    L_st, L_sp = lad(lai, hojd, OGA_STAR), lad(lai, hojd, OGA_SPAN)
    t_st, t_sp = np.exp(-K * L_st * x), np.exp(-K * L_sp * x)
    halv = np.log(2.0) / (K * L_st) if L_st > 0 else np.inf
    print(f"{namn.splitlines()[0]}: LAD stående {L_st:.2f}, spanande {L_sp:.2f} m²/m³; "
          f"halva sikten vid {halv:.2f} m; genom en cell (10,7 m) {np.exp(-K * L_st * 10.75):.1e}")
    if abs(L_sp - L_st) > 1e-12:
        ax.plot(x, t_st, color=farg, lw=1.3, label=f"{namn}, standing")
        ax.plot(x, t_sp, color=farg, lw=1.0, ls=(0, (4, 2)), label="the same, raised above it")
    else:
        ax.plot(x, t_st, color=farg, lw=1.3, label=namn)

ax.legend(loc="upper right", frameon=False, fontsize=6.0, handlelength=1.8,
          bbox_to_anchor=(1.0, 0.86))
ax.set_xlim(0, 10)
ax.set_ylim(0, 1.12)
ax.set_yticks([0, 0.5, 1])
ax.set_xlabel("distance along the line of sight (m)")
ax.set_ylabel("share of the line open")
stil.spara(fig, "22-3")
