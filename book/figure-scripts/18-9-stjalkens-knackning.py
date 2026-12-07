# Figur 18-9: Greenhills pelare och Eulers topplast. (a) En stjälk med bladen
# i toppen, dess kritiska längd L och säkerhetsfaktorn f = L / h: modellens
# stjälk står på den kritiska längden (f = 1), en ört i Niklas medel på en
# femtedel av den (f = 5,6). (b) Stjälkens diameter som krävs för ett skott med
# ett gram blad (torrt), mot höjden, för f = 1 (modellen), 4 (McMahons träd)
# och 5,6 (Niklas örter, medel). Räknat av modellens egen phenotype.skott_stod,
# som löser tvärsnittet ur Eulers och Greenhills laster tillsammans (Givnish
# 1982 ekv. A8) med styvheten ur förvedningen; säkerhetsfaktorn är
# modulkonstanten STJALK_SAKERHET, som skriptet sätter och återställer.
# Stjälkens torrmassa är S = (S + V) − V med nerverna V = Ω · P^(7/4), och
# diametern d = 2 · sqrt(A / π) med A = S / (ρ_torr · h).

import math

import numpy as np
from matplotlib.patches import Ellipse

import stil
import phenotype as ph

P_BLAD = 1e-3            # kg torr bladmassa per skott
h = np.logspace(math.log10(0.03), math.log10(3.0), 200)
FAKTORER = [(1.0, "$f$ = 1, the model", stil.MODELL),
            (4.0, "$f$ = 4, McMahon's trees", stil.SVAG),
            (5.6, "$f$ = 5.6, Niklas's herbs", stil.KALLA)]


def diameter_mm(f):
    gammal = ph.STJALK_SAKERHET
    ph.STJALK_SAKERHET = f
    try:
        stod, _ = ph.skott_stod(h, np.full_like(h, P_BLAD))
    finally:
        ph.STJALK_SAKERHET = gammal
    S = stod - ph.NERV_OMEGA * P_BLAD ** 1.75
    A = S / (ph.STJALK_TORRDENSITET * h)
    return 2.0 * np.sqrt(A / math.pi) * 1000.0


d = {f: diameter_mm(f) for f, _, _ in FAKTORER}
for f in d:
    i = int(np.argmin(abs(h - 0.5)))
    print(f"f {f}: diameter vid 0,5 m {d[f][i]:.2f} mm, vid 1 m {d[f][np.argmin(abs(h - 1))]:.2f} mm")

fig, (a1, a2) = stil.figur(hojd_mm=62, ncols=2, gridspec_kw=dict(width_ratios=[0.8, 1.2], wspace=0.45))

# (a) schemat
a1.set_xlim(0, 2.3)
a1.set_ylim(-0.25, 6.0)
a1.axhline(0.0, color=stil.KALLA, lw=0.8)
for x0, hojd, L, farg, rubrik in ((0.6, 4.6, 4.6, stil.MODELL, "the model,\n$f$ = 1"),
                                  (1.7, 0.95, 5.3, stil.KALLA, "a herb,\n$f$ = 5.6")):
    a1.plot([x0, x0], [0, L], color=stil.SVAG, lw=0.7, ls=(0, (3, 2)))
    a1.plot([x0, x0], [0, hojd], color=farg, lw=2.0, solid_capstyle="butt")
    a1.add_patch(Ellipse((x0, hojd + 0.18), 0.42, 0.36, color=farg, alpha=0.6, lw=0))
    a1.plot([x0 + 0.26, x0 + 0.26], [0, hojd], color=stil.TEXT2, lw=0.5)
    stil.etikett(a1, x0 + 0.3, hojd / 2, "$h$", ha="left", farg=stil.TEXT2)
    a1.plot([x0 - 0.26, x0 - 0.26], [0, L], color=stil.TEXT2, lw=0.5)
    stil.etikett(a1, x0 - 0.3, L / 2, "$L$", ha="right", farg=stil.TEXT2)
    stil.etikett(a1, x0, -0.12, rubrik, ha="center", va="top", linespacing=1.15, fontsize=6.0)
stil.etikett(a1, 2.3, 5.95, "$f = L\\,/\\,h$", ha="right", va="top")
a1.axis("off")
stil.panelbokstav(a1, "a")

# (b) diametern
for f, namn, farg in FAKTORER:
    a2.plot(h, d[f], color=farg, lw=1.4 if f == 1.0 else 1.0, label=namn)
a2.legend(loc="upper left", frameon=False, fontsize=6.0, handlelength=1.6, borderaxespad=0.2)
a2.set_xscale("log")
a2.set_yscale("log")
a2.set_xlim(0.03, 3.0)
a2.set_xticks([0.03, 0.1, 0.3, 1, 3])
a2.set_xticklabels(["0.03", "0.1", "0.3", "1", "3"])
a2.set_yticks([0.3, 1, 3, 10, 30])
a2.set_yticklabels(["0.3", "1", "3", "10", "30"])
a2.minorticks_off()
a2.set_xlabel("height of the shoot (m)")
a2.set_ylabel("stem diameter needed (mm)")
stil.panelbokstav(a2, "b")
stil.spara(fig, "18-9")
