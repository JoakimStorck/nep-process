# Figur 21-3: djurets mått mot massan, log–log, över modellens 0,2–4 kg, med
# massintervallet i varje källas data utmärkt. Måtten räknas av förlagan
# (djurets_forlaga.kropp, steg_m, hoft_hojd, munbredd_m) och travfarten av
# phenotype (FARD_M_S_REF · M^FARD_EXP), alltså samma tal som tabell 21-matt.
#
# Källornas massor, som koden och kapitlet anger dem:
#   Heglund & Taylor 1988 (steget, travfarten): 16 arter, 30 g–200 kg
#   Pontzer 2007 (höftens höjd): sju däggdjur med mätt höfthöjd, 0,2–74 kg
#   Illius & Gordon 1987 (munnen): 32 idisslare, 30–1 200 kg
#   bålen: konvention (förlagans volymandelar), ingen källa

import numpy as np

import stil
import djurets_forlaga as df
import phenotype as ph

M_MIN, M_MAX = 0.2, 4.0
M = np.logspace(np.log10(M_MIN), np.log10(M_MAX), 100)

langd = {
    "stride": np.array([df.steg_m(m) for m in M]) * 100.0,
    "trunk": np.array([df.kropp(M=m)["L_bal"] for m in M]) * 100.0,
    "hip height": np.array([df.hoft_hojd(m) for m in M]) * 100.0,
    "mouth": np.array([df.munbredd_m(m) for m in M]) * 100.0,
}
trav = ph.FARD_M_S_REF * M ** ph.FARD_EXP

for m in (0.2, 0.4, 1.0, 2.0, 4.0):
    k = df.kropp(M=m)
    print(f"{m:3.1f} kg: bål {k['L_bal'] * 100:.1f} cm, höft {df.hoft_hojd(m) * 100:.1f} cm, "
          f"steg {df.steg_m(m) * 100:.1f} cm, mun {df.munbredd_m(m) * 1000:.1f} mm, "
          f"trav {ph.FARD_M_S_REF * m ** ph.FARD_EXP:.2f} m/s")

kallor = [
    ("Heglund & Taylor: stride, trot", 0.03, 200.0, stil.MODELL),
    ("Pontzer: hip height", 0.2, 74.0, stil.MODELL),
    ("Illius & Gordon: mouth", 30.0, 1200.0, stil.SERIE3),
    ("trunk: a convention, no data", None, None, None),
]

fig, (a1, a2, a3) = stil.figur(
    hojd_mm=124, nrows=3, gridspec_kw=dict(height_ratios=[3.0, 1.4, 1.9], hspace=0.5))

# (a) längderna, cm
for namn, y in langd.items():
    a1.plot(M, y, color=stil.MODELL)
    stil.etikett(a1, M_MAX * 1.06, y[-1], namn, ha="left")
a1.set_xscale("log")
a1.set_yscale("log")
a1.set_ylabel("length (cm)")
a1.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
a1.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
a1.set_ylim(0.4, 70)
a1.minorticks_off()
stil.panelbokstav(a1, "a")

# (b) travfarten, m/s
a2.plot(M, trav, color=stil.MODELL)
stil.etikett(a2, M_MAX * 1.06, trav[-1], "trot speed", ha="left")
a2.set_xscale("log")
a2.set_yscale("log")
a2.set_ylabel("speed (m/s)")
a2.set_yticks([0.7, 1.0, 1.5])
a2.set_yticklabels(["0.7", "1.0", "1.5"])
a2.minorticks_off()
a2.set_ylim(0.65, 1.65)
stil.panelbokstav(a2, "b")

for ax in (a1, a2):
    ax.set_xlim(M_MIN, M_MAX)
    ax.set_xticks([0.2, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "4"])
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xlabel("adult mass (kg)", labelpad=1)

# (c) källornas massintervall mot modellens
a3.axvspan(M_MIN, M_MAX, color=stil.SKUGGA, lw=0, zorder=0)
for i, (namn, lo, hi, farg) in enumerate(kallor):
    y = len(kallor) - 1 - i
    if lo is not None:
        a3.plot([lo, hi], [y, y], color=farg, lw=2.4, solid_capstyle="butt")
        stil.etikett(a3, lo, y + 0.22, namn, ha="left", va="bottom", fontsize=6.0)
    else:
        stil.etikett(a3, 0.03, y + 0.22, namn, ha="left", va="bottom", farg=stil.TEXT2,
                     fontsize=6.0)
stil.etikett(a3, np.sqrt(M_MIN * M_MAX), -0.75, "the model", ha="center", va="top",
             farg=stil.TEXT2, fontsize=6.0)
a3.set_xscale("log")
a3.set_xlim(0.01, 3000)
a3.set_ylim(-1.3, len(kallor) - 0.2)
a3.set_yticks([])
a3.spines["left"].set_visible(False)
a3.set_xticks([0.01, 0.1, 1, 10, 100, 1000])
a3.set_xticklabels(["0.01", "0.1", "1", "10", "100", "1000"])
a3.set_xlabel("mass of the animals in the source's data (kg)", labelpad=1)
stil.panelbokstav(a3, "c")

stil.spara(fig, "21-3")
