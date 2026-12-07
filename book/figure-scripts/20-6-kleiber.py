# Figur 20-6: Kleibers lag. (a) Basalmetabolismen mot massan: modellens
# konstant (AgentParams.k_basal, J per månad och kg^0,75, omräknad till watt)
# med det ärftliga spannet ±15 % (PhenoRanges.metabolism_min/max), mot
# Kleibers 3,39 W · M^0,75 (kapitel 20). (b) Vad det kostar att gå en
# kilometer, som andel av dygnets basal: Taylors transportkostnad
# COT = cot_k · M^−0,316 J/(kg·m) (AgentParams.cot_k, cot_mass_exp), och
# samma sak för modellens dagliga bansträcka, forage_path_rate cellbredder
# per månad gånger (M / forage_ref_mass_kg)^0,25 (Agent._bansträcka), med
# cellbredden 10 m (viewframe.CELLAREA_M2 = 100 m²). Modellens djur väger
# 0,05–5 kg.

import math

import numpy as np

import stil
from agent import AgentParams
from phenotype import PhenoRanges
from viewframe import CELLAREA_M2
from world import DYGN

AP = AgentParams()
R = PhenoRanges()
SEK_PER_MANAD = 86400.0 / DYGN
K_W = float(AP.k_basal) / SEK_PER_MANAD          # W per kg^0,75
KLEIBER_W = 3.39
CELL_M = math.sqrt(CELLAREA_M2)

M = np.logspace(math.log10(0.05), math.log10(5.0), 200)
basal = K_W * M ** 0.75
basal_dygn_J = basal * 86400.0
km_J = float(AP.cot_k) * M ** (1.0 + float(AP.cot_mass_exp)) * 1000.0
bana_km = (float(AP.forage_path_rate) * DYGN * CELL_M / 1000.0
           * (M / float(AP.forage_ref_mass_kg)) ** float(AP.forage_mass_exp))
andel_km = km_J / basal_dygn_J
andel_bana = andel_km * bana_km

print(f"k_basal {K_W:.3f} W/kg^0,75 mot Kleibers {KLEIBER_W}")
for m in (0.05, 0.21, 1.0, 1.2, 5.0):
    i = int(np.argmin(abs(M - m)))
    print(f"{m:4.2f} kg: basal {K_W * m ** 0.75:.2f} W, en km {andel_km[i]:.1%} av dygnets basal, "
          f"bana {bana_km[i]:.2f} km/dygn = {andel_bana[i]:.1%}, COT {AP.cot_k * m ** AP.cot_mass_exp:.1f} J/kg/m")

fig, (a1, a2) = stil.figur(hojd_mm=96, nrows=2, gridspec_kw=dict(height_ratios=[1.35, 1.0], hspace=0.5))

# (a)
a1.fill_between(M, basal * float(R.metabolism_min), basal * float(R.metabolism_max),
                color=stil.MODELL, alpha=0.15, lw=0)
a1.plot(M, basal, color=stil.MODELL, lw=1.6)
a1.plot(M, KLEIBER_W * M ** 0.75, color=stil.KALLA, lw=0.6, ls=(0, (3, 2)), zorder=4)
stil.etikett(a1, 0.35, K_W * 0.35 ** 0.75 * 1.45,
             f"the model, {K_W:.2f} $M^{{0.75}}$ watts,\ninherited ±15%", ha="right", va="bottom",
             linespacing=1.15)
stil.etikett(a1, 0.7, KLEIBER_W * 0.7 ** 0.75 * 0.72, f"Kleiber, {KLEIBER_W:.2f} $M^{{0.75}}$ watts\n(dashed, on top)",
             ha="left", va="top", farg=stil.TEXT2, linespacing=1.15)
a1.set_yscale("log")
a1.set_yticks([0.3, 1, 3, 10])
a1.set_yticklabels(["0.3", "1", "3", "10"])
a1.set_ylim(0.3, 16)
a1.set_ylabel("basal metabolism (W)")
stil.panelbokstav(a1, "a")

# (b)
a2.plot(M, 100 * andel_km, color=stil.MODELL, lw=1.2)
a2.plot(M, 100 * andel_bana, color=stil.MODELL, lw=0.9, ls=(0, (4, 2)))
stil.etikett(a2, 0.06, 100 * andel_km[0] - 0.35, "one kilometre", ha="left", va="top")
stil.etikett(a2, 0.06, 100 * andel_bana[0] - 0.35, "the model's daily foraging path",
             ha="left", va="top")
a2.set_ylim(0, 7)
a2.set_ylabel("share of the day's\nbasal (%)")
stil.panelbokstav(a2, "b")

for ax in (a1, a2):
    ax.set_xscale("log")
    ax.set_xlim(0.05, 5.0)
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.set_xlabel("body mass (kg)", labelpad=1)
stil.spara(fig, "20-6")
