# Figur 22-4: kontaktropet mot avståndet. Sfärisk spridning från 85,7 dB på
# en meter, Greens markdämpning ovanpå den och hörseltröskeln 28,3 dB, ur
# modellens egen funktion phenotype.rop_niva_db (Green m.fl. 2020,
# refs/green-2020.pdf, 3.1–3.2). Greens mätta nivåer är de som står i
# phenotype.py, avlästa ur hans figur 2. Siktens räckvidd i ängen (under tio
# meter, kapitel 22 och 0375) är kapitlets uppmätta tal och ritas som ett band.

import numpy as np
from scipy.optimize import brentq

import stil
import phenotype as ph

r = np.logspace(0.0, 2.0, 400)
L = ph.rop_niva_db(r)
sfar = ph.ROP_L0_DB - 20.0 * np.log10(r)
rackvidd = brentq(lambda x: float(ph.rop_niva_db(x)) - ph.HORSEL_TROSKEL_DB, 1.0, 100.0)
print(f"ropet hörs till {rackvidd:.1f} m")

# Greens mätta nivåer (phenotype.py: 83 / 57 / 45 / 36 dB vid 1 / 5 / 10 / 20 m)
green_r = ph._ROP_R_M
green_L = ph.ROP_L0_DB - 20.0 * np.log10(green_r) - ph._ROP_A_DB

fig, ax = stil.figur(hojd_mm=58)
ax.axvspan(1.0, 10.0, color=stil.SKUGGA, lw=0, zorder=0)
ax.plot(r, sfar, color=stil.KALLA, lw=0.8, ls=(0, (4, 2)))
ax.plot(r, L, color=stil.MODELL)
ax.plot([1.0, 5.0, 10.0, 20.0], [83.0, 57.0, 45.0, 36.0], "o", color=stil.KALLA, ms=3.0,
        mfc="white", mew=0.8, zorder=4)
ax.axhline(ph.HORSEL_TROSKEL_DB, color=stil.SVAG, lw=0.6)
ax.plot([rackvidd], [ph.HORSEL_TROSKEL_DB], "o", color=stil.MODELL, ms=3.5, mec="white",
        mew=0.6, zorder=5)

stil.etikett(ax, 30.0, float(np.interp(30.0, r, sfar)) + 3.0, "spherical spreading",
             ha="left", va="bottom", farg=stil.TEXT2)
stil.etikett(ax, 13.0, float(np.interp(13.0, r, L)) - 4.0, "with the ground\n(the model)",
             ha="right", va="top", linespacing=1.15)
stil.etikett(ax, 11.0, 47.5, "Green's measurements", ha="left", va="bottom",
             farg=stil.TEXT2, linespacing=1.15)
stil.etikett(ax, 1.08, ph.HORSEL_TROSKEL_DB - 2.0, f"hearing threshold, {ph.HORSEL_TROSKEL_DB:.1f} dB",
             ha="left", va="top", farg=stil.TEXT2)
stil.etikett(ax, rackvidd * 1.06, ph.HORSEL_TROSKEL_DB + 4.0, f"heard to\n{rackvidd:.0f} m", ha="left",
             va="bottom", linespacing=1.15)
stil.etikett(ax, 3.2, 96.0, "sight in the meadow:\nunder ten metres", ha="center", va="top",
             farg=stil.TEXT2, linespacing=1.15)

ax.set_xscale("log")
ax.set_xlim(1.0, 100.0)
ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
ax.set_xlabel("distance (m)")
ax.set_ylim(15, 98)
ax.set_ylabel("level of the call (dB SPL)")
stil.spara(fig, "22-4")
