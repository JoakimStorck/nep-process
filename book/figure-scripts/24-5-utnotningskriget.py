# Figur 24-5: utnötningskriget. Två djurs skada växer med tiden mot var sin
# gräns θ; den som först når sin gräns ger vika. Skadetakten per anfall är
# modellens egen lag, phenotype.skada_per_anfall(vapen, M_angripare,
# M_mottagare) (0242, 0245), här utan vapen och med D_max = 1. Stridens regler
# är Population._strid_om_betet: t_i = θ_i / r_i, den med kortast t ger vika,
# och striden varar t_min · (t_min / t_max), så att olikvärdiga avgör det
# nästan direkt; båda får skadan r · den tiden.
#
# Gränsen θ = min(V/c, D_max − D) beror på djurets tillstånd (betets värde,
# reparationens kostnad, skadan det redan bär). Här är den satt lika för båda,
# 0,25 av D_max, som för två lika hungriga och oskadda djur; talet är valt för
# figuren, inte uppmätt. Massorna är magra våta massor.

import numpy as np

import stil
import phenotype as ph

THETA = 0.25
PAR = [((2.0, 1.8), "a", "nearly equal: 2.0 and 1.8 kg"),
       ((2.0, 1.2), "b", "unequal: 2.0 and 1.2 kg")]

fig, axar = stil.figur(hojd_mm=92, nrows=2, gridspec_kw=dict(hspace=0.55))
for ax, ((Ma, Mb), bokstav, rubrik) in zip(axar, PAR):
    r_a = ph.skada_per_anfall(0.0, Mb, Ma, 1.0)      # skadan a tar, av b
    r_b = ph.skada_per_anfall(0.0, Ma, Mb, 1.0)
    t_a, t_b = THETA / r_a, THETA / r_b
    t_min, t_max = min(t_a, t_b), max(t_a, t_b)
    t_str = t_min * (t_min / t_max)
    print(f"{Ma} mot {Mb} kg: r {r_a:.3f} / {r_b:.3f} per anfall, gränsen nås vid {t_a:.2f} / "
          f"{t_b:.2f} anfall, striden varar {t_str:.2f}; skadan {r_a * t_str:.3f} / {r_b * t_str:.3f}")
    T = 1.15 * t_max
    t = np.linspace(0.0, T, 200)
    ax.axvspan(0.0, t_str, color=stil.SKUGGA, lw=0, zorder=0)
    ax.axhline(THETA, color=stil.KALLA, lw=0.6, ls=(0, (4, 2)))
    for M, r, ti, farg in ((Ma, r_a, t_a, stil.MODELL), (Mb, r_b, t_b, stil.SERIE3)):
        ax.plot(t[t <= ti], (r * t)[t <= ti], color=farg, lw=0.9, ls=(0, (2, 2)))
        ax.plot([0.0, t_str], [0.0, r * t_str], color=farg, lw=1.6)
        ax.plot([ti], [THETA], "o", color=farg, ms=3.0, mfc="white", mew=0.9, zorder=5)
        ax.plot([t_str], [r * t_str], "o", color=farg, ms=3.2, mec="white", mew=0.5, zorder=6)
        stil.etikett(ax, ti, THETA + 0.012, f"{M:.1f} kg", ha="center", va="bottom", fontsize=6.0)
    stil.etikett(ax, T, THETA - 0.012, "limit $\\theta$", ha="right", va="top", farg=stil.TEXT2)
    stil.etikett(ax, t_str / 2, 0.355, "the fight", ha="center", va="top", farg=stil.TEXT2,
                 fontsize=6.0)
    ax.set_title("   " + rubrik, loc="left", fontsize=6.5, pad=3)
    ax.set_xlim(0, T)
    ax.set_ylim(0, 0.38)
    ax.set_ylabel("damage\n(share of lethal)")
    stil.panelbokstav(ax, bokstav)
axar[1].set_xlabel("time, in blows")
stil.spara(fig, "24-5")
