# Figur 15-3: efter ett regn torkar ytskiktet dag för dag. Kapitlets cell:
# full mark (150 mm), ytan våt morgonen efter regnet, blad över en femtedel av
# marken och en sommarvecka med avdunstningsbehovet ET₀ = 5 mm per dygn. Den
# bara marken avdunstar med Kc_max · ET₀ (FAO-56).
#
# Dagarna räknas av markpassets egen kärna, hydro.soil_pass, på en cell med
# dagens jordart ur jordar.py (TAW, TEW och REW per jordart, och rotzonens
# lager under ytan), utan regn. Växterna transpirerar i samma kärna sedan 0511
# och tar också ur ytan sedan 0512; här är transpirationen satt till noll, så
# att figuren visar avdunstningen ensam. Steget är ett dygn, som världspasset
# (Population.PP.takt_varld_dygn = 1). Ändras ytskiktets tal eller kärnan
# ändras figuren med dem.

import numpy as np

import stil
import jordar
from hydro import soil_pass
from world import WorldParams

DAGAR = 14
ET0 = 5.0           # mm per dygn, kapitlets sommarvecka
COVER = 0.2         # bladens ljusfångst, en femtedel


def torka(steg_per_dygn: int):
    WP = WorldParams()
    tab = jordar.markpassets_tabeller(jordar.jordarter(WP))
    taw, tew, rew = float(tab[0][0]), float(tab[1][0]), float(tab[2][0])
    soil = np.array([taw])
    lag_taw = jordar.lagrens_taw(jordar.jordarter(WP), WP.lagergranser_m)
    lag = lag_taw[0][:, None].copy()       # lagren under ytan, fulla
    taw_y = jordar.ytans_taw_tabell(jordar.jordarter(WP))
    rotvikt = np.zeros((lag.shape[0] + 1, 1))
    tr_norm = np.zeros_like(rotvikt)
    # Inga plantor: ett tomt rotutdrag till markpasset (0539, poster 0540).
    rot_start = np.zeros(2, dtype=np.int64)
    rot_idx = np.zeros(0, dtype=np.int64)
    rot_tom = np.zeros((0, rotvikt.shape[0]))
    phi_y, phi_l = jordar.gardners_tabeller(jordar.jordarter(WP))
    inv_d, inv_p = jordar.gardners_invers(jordar.jordarter(WP))
    deficit = np.zeros(1)
    gw = np.zeros(1)
    runoff = np.zeros(1)
    acc = np.zeros(3)
    jord_id = jordar.enhetlig_karta(1)
    e_pot = float(WP.kc_max_mark) * ET0 / steg_per_dygn
    per_dag, D = [], []
    for _ in range(DAGAR):
        e_dag = 0.0
        for _ in range(steg_per_dygn):
            soil_pass(soil, 0.0, np.ones(1), e_pot, jord_id, *tab, 0.0,
                      np.zeros(1, dtype=bool), np.full(1, -1, dtype=np.int32),
                      np.zeros(1, dtype=np.float32), 1.0, runoff, acc, deficit,
                      np.full(1, COVER), gw,
                      0.0, 0.0, 0.0, tr_norm,
                      lag, taw_y, lag_taw, rotvikt,
                      rot_start, rot_idx, rot_idx, rot_tom, rot_tom, rot_tom, rot_tom,
                      phi_y, phi_l, 0.0, np.zeros((0, 4)), inv_d, inv_p, np.zeros(0))
            e_dag += float(acc[1])
        per_dag.append(e_dag)
        D.append(float(deficit[0]))
    return np.array(per_dag), np.array(D), taw, tew, rew, float(WP.kc_max_mark)


e, D, taw, tew, rew, kc = torka(1)
print(f"TAW {taw:.0f}, TEW {tew:.0f}, REW {rew:.0f} mm, Kc_max {kc:.2f}")
print("avdunstat per dygn:", " ".join(f"{x:.1f}" for x in e), f"summa {e.sum():.1f}")

fig, (a1, a2) = stil.figur(hojd_mm=78, nrows=2, sharex=True, gridspec_kw=dict(hspace=0.3))
dag = np.arange(1, DAGAR + 1)

# (a) avdunstningen per dygn
a1.bar(dag, e, width=0.62, color=stil.MODELL, edgecolor="none")
full = kc * ET0 * (1.0 - COVER)
a1.axhline(full, color=stil.SVAG, lw=0.6, ls=(0, (4, 2)))
stil.etikett(a1, DAGAR + 0.4, full, f"full rate,\n{full:.1f} mm a day", ha="right", va="bottom",
             farg=stil.TEXT2, linespacing=1.15)
for x, y in zip(dag[:6], e[:6]):
    stil.etikett(a1, x, y + 0.15, f"{y:.1f}", ha="center", va="bottom", fontsize=5.8)
a1.set_ylim(0, 6.6)
a1.set_ylabel("evaporation\n(mm a day)")
stil.panelbokstav(a1, "a")

# (b) ytskiktets uttorkning, med det lättavdunstade och det som alls kan gå
a2.axhspan(0, rew, color=stil.SKUGGA, lw=0, zorder=0)
a2.axhline(tew, color=stil.KALLA, lw=0.6, ls=(0, (4, 2)))
a2.step(np.r_[0, dag], np.r_[0.0, D], where="post", color=stil.MODELL)
stil.etikett(a2, DAGAR + 0.4, rew / 2, f"evaporates at full rate,\nfirst {rew:.0f} mm",
             ha="right", farg=stil.TEXT2, linespacing=1.15)
stil.etikett(a2, DAGAR + 0.4, tew + 0.8, f"all that can leave the layer, {tew:.0f} mm",
             ha="right", va="bottom", farg=stil.TEXT2)
a2.set_ylim(0, 24)
a2.set_ylabel("dried from the\nsurface layer (mm)")
a2.set_xlim(0.4, DAGAR + 0.6)
a2.set_xticks(range(1, DAGAR + 1))
a2.set_xlabel("days after the rain")
stil.panelbokstav(a2, "b")
stil.spara(fig, "15-3")
