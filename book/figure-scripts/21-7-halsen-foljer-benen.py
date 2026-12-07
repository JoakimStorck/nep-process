# Figur 21-7: halsen följer benen. Betande ställning med benen böjda till
# 0,8 av höfthöjden och huvudet 65° nedåt (djurets_forlaga.KONV bete_huk,
# bete_psi), för benlängder 0,6, 1,0 och 1,3 gånger förlagans, vid 2 kg.
# Måtten och lägena är förlagans egna: kropp(M, benfaktor=f) räknar halsen
# ur betet (hals_ur_betet) och hallning(k, "betar") ger ledernas, halsens och
# munnens lägen. `benfaktor` finns inte i modellen; den visar bara hur halsen
# följer benen (som förlagans varianter, docs/djurens-varianter.svg, rad 4).
# Ritningen är förenklad: bålen som ellips, benen och halsen som linjer,
# huvudet som ellips längs huvudets riktning.
#
# Förbehåll: i förlagans betande ställning når frambenet 1,6–3,4 cm under
# marken (zick hittar ingen böjning inom sitt tak för frambenets små vinklar).
# Halsen räknas ur höjden och inte ur benen, så måtten påverkas inte; marken
# ritas här som ett band ovanpå benen.

import math

import numpy as np
from matplotlib.patches import Ellipse

import stil
import djurets_forlaga as F

M = 2.0
FAKTORER = (0.6, 1.0, 1.3)
FYLL = "#D9D2C5"

fig, ax = stil.figur(hojd_mm=46)
x0 = 0.0
for f in FAKTORER:
    k = F.kropp(M=M, benfaktor=f)
    p = F.hallning(k, "betar")
    print(f"benen × {f}: höft {k['h'] * 100:.1f} cm, hals {k['L_hals'] * 100:.1f} cm, "
          f"hals/bål {k['L_hals'] / k['L_bal']:.2f}, halsens vinkel {math.degrees(k['phi_bete']):.0f}°")
    dx = x0 - min(min(q[0] for q in p["bak"]), p["cx"] - 0.5 * k["L_bal"])
    X = lambda q: (q[0] + dx, q[1])
    for ben, farg in ((p["bak"], stil.KALLA), (p["fram"], stil.KALLA)):
        xs, ys = zip(*[X(q) for q in ben])
        ax.plot(xs, ys, color=farg, lw=1.6, solid_capstyle="round", solid_joinstyle="round")
    ax.add_patch(Ellipse(X((p["cx"], p["cy"])), k["L_bal"], k["H"], color=FYLL, ec=stil.KALLA,
                         lw=0.6, zorder=3))
    hb, ne = X(p["hb"]), X(p["ne"])
    ax.plot([hb[0], ne[0]], [hb[1], ne[1]], color=stil.MODELL, lw=3.0, solid_capstyle="round",
            zorder=4)
    C = X(p["C"])
    ax.add_patch(Ellipse(C, k["L_huv"], k["huv_b"] * 0.8, angle=math.degrees(p["psi"]),
                         color=FYLL, ec=stil.KALLA, lw=0.6, zorder=5))
    mun = X(p["mun"])
    ax.plot([mun[0]], [max(0.0, mun[1])], "o", color=stil.KALLA, ms=1.8, zorder=9)
    mitt = X((p["cx"], 0.0))[0]
    stil.etikett(ax, mitt, -0.045, f"legs × {f:.1f}\nneck {k['L_hals'] * 100:.0f} cm",
                 ha="center", va="top", linespacing=1.15, fontsize=6.0)
    x0 = max(q[0] for q in (mun, X(p["fram"][-1]))) + 0.08

ax.axhspan(-0.04, 0.0, color="#EFEBE3", lw=0, zorder=7)
ax.axhline(0.0, color=stil.KALLA, lw=0.6, zorder=8)
ax.set_xlim(-0.01, x0)
ax.set_ylim(-0.095, 0.27)
ax.set_aspect("equal")
ax.axis("off")
stil.etikett(ax, -0.01, 0.26, "neck in green", ha="left", va="top", farg=stil.TEXT2, fontsize=6.0)
stil.spara(fig, "21-7")
