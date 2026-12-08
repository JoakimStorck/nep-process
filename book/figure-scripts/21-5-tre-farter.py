# Figur 21-5: tre farter i samma skala, meter per dygn mot massan.
#
#   travfarten     phenotype.FARD_M_S_REF · M^FARD_EXP m/s (Heglund & Taylor
#                  1988, ekv. 1), här som om djuret travade ett helt dygn
#   marschfarten   AgentParams.v_travel_ref · (M/v_ref_mass_kg)^v_mass_exp
#                  cellbredder per månad (Agent.marschfart, 0219), ett dygnsmedel
#   bansträckan    AgentParams.forage_path_rate · (M/forage_ref_mass_kg)^0,25
#                  cellbredder per månad (Agent._bansträcka, 0223)
#   Garland 1983   dagsvandringen 1,04 · M^0,25 km/dygn (ekv. 1), källans kurva
#
# Cellbredden är phenotype.LENGTH_UNIT_M, månaden 1/world.DYGN dygn. Modellen
# räknar marschfarten och banan på den magra våta massan; här står massan på
# axeln utan skillnad.
#
# Den uppmätta förflyttningen är ur runs/p0392 (oppen6, timtick, frö 1–8,
# 150 dygn, mått från dygn 30; KRONIKA 0392), avskriven i
# figure-data/p0392-forflyttning.csv: medianen per frö av varje djurs
# nettoförflyttning och bana per dygn, vid frönas medianmassa. Utskriften
# avrundar till hela meter, så en median på 0 m betyder under en halv meter
# och ritas som en pil nedåt. Körningen är från 0392; kapitlet beskriver 0505.

import csv

import numpy as np

import stil
import phenotype as ph
import world
from agent import AgentParams

AP = AgentParams()
CELL = float(ph.LENGTH_UNIT_M)
DYGN_PER_MAN = 1.0 / float(world.DYGN)

M_MIN, M_MAX = 0.2, 4.0
M = np.logspace(np.log10(M_MIN), np.log10(M_MAX), 100)

trav = ph.FARD_M_S_REF * M ** ph.FARD_EXP * 86400.0
marsch = AP.v_travel_ref * CELL / DYGN_PER_MAN * (M / AP.v_ref_mass_kg) ** AP.v_mass_exp
bana = AP.forage_path_rate * CELL / DYGN_PER_MAN * (M / AP.forage_ref_mass_kg) ** AP.forage_mass_exp
garland = 1.04e3 * M ** 0.25

for m in (0.2, 2.0, 4.0):
    i = np.argmin(abs(M - m))
    print(f"{M[i]:.1f} kg: trav {trav[i] / 1000:.0f} km/dygn ({trav[i] / 86400:.2f} m/s), "
          f"marsch {marsch[i]:.0f} m/dygn, bana {bana[i]:.0f} m/dygn, Garland {garland[i]:.0f}")

# Den uppmätta förflyttningen
with open(stil.BOK / "figure-data" / "p0392-forflyttning.csv", newline="") as f:
    uppm = np.array([(float(r["massa_p50_kg"]), float(r["netto_p50_m_per_dygn"]),
                      float(r["bana_p50_m_per_dygn"])) for r in csv.DictReader(f)])
print(f"uppmätt, {len(uppm)} frön: massa {uppm[:, 0].min()}–{uppm[:, 0].max()} kg, "
      f"netto {uppm[:, 1].min():.0f}–{uppm[:, 1].max():.0f} m, bana {uppm[:, 2].min():.0f}–"
      f"{uppm[:, 2].max():.0f} m; noll i {int((uppm[:, 1] == 0).sum())} frön")

GOLV = 0.5
fig, ax = stil.figur(bredd=59 * stil.MM, hojd_mm=70)
ax.plot(M, trav, color=stil.MODELL)
ax.plot(M, marsch, color=stil.MODELL)
ax.plot(M, bana, color=stil.MODELL)
ax.plot(M, garland, color=stil.KALLA, lw=0.8, ls=(0, (3, 2)))

E = dict(ha="left", fontsize=6.0, linespacing=1.1)
stil.etikett(ax, M_MAX * 1.07, trav[-1], "trot speed,\nkept up all day", **E)
stil.etikett(ax, M_MAX * 1.07, bana[-1], "foraging path", **E)
stil.etikett(ax, 0.215, garland[0] * 0.93, "Garland's day range in mammals", farg=stil.TEXT2,
             ha="left", va="top", fontsize=6.0)
stil.etikett(ax, M_MAX * 1.07, marsch[-1], "marching speed", **E)

# De uppmätta medianerna: bana ofylld, netto fylld, noll som pil mot golvet.
for m, netto, b in uppm:
    for v, fylld in ((b, False), (netto, True)):
        if v > 0:
            ax.plot(m, v, "o", ms=3.0, mec=stil.KALLA, mew=0.7,
                    mfc=stil.KALLA if fylld else "white", zorder=4)
for m in np.unique(uppm[uppm[:, 1] == 0, 0]):
    ax.plot(m, GOLV, marker="v", ms=3.0, color=stil.KALLA, zorder=4, lw=0)
# Förklaringen med markörerna själva (typsnittet saknar tecknen).
stil.etikett(ax, 1.75, 30.0, "measured in the model, median of eight runs:", farg=stil.TEXT2,
             ha="left", fontsize=6.0)
for i, (mk, mfc, text) in enumerate((("o", "white", "path walked"), ("o", stil.KALLA, "net distance"),
                                     ("v", stil.KALLA, "both under half a metre"))):
    y = 30.0 / 2.0 ** (i + 1)
    ax.plot(1.84, y, marker=mk, ms=3.0, mec=stil.KALLA, mew=0.7, mfc=mfc, lw=0)
    stil.etikett(ax, 2.0, y, text, farg=stil.TEXT2, ha="left", fontsize=6.0)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(M_MIN, M_MAX)
ax.set_ylim(0.35, 3e5)
ax.set_xticks([0.2, 0.5, 1, 2, 4])
ax.set_xticklabels(["0.2", "0.5", "1", "2", "4"])
ax.set_yticks([1, 10, 100, 1e3, 1e4, 1e5])
ax.set_yticklabels(["1 m", "10 m", "100 m", "1 km", "10 km", "100 km"])
ax.minorticks_off()
ax.set_xlabel("body mass (kg)", labelpad=1)
ax.set_ylabel("distance per day")
stil.spara(fig, "21-5")
