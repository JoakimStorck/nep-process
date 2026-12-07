# Figur 22-5: behovens stege. Sex nivåer från flykt till vardagens behov;
# anspråkets poäng är λ^(N − nivå) · styrka med λ = 2 och N = 6
# (styrning.score, LAMBDA, N_NIVAER), så varje nivå är värd dubbelt så mycket
# som den under. Styrkan ligger i (0, 1]. Varje nivå ritas som poängens
# spann för styrkor från 0,05 till 1 på en logaritmisk axel, så att det syns
# var ett starkt lågt anspråk slår ett svagt högt. Nivåernas nummer är
# styrning.NIVA_*; namnen är kapitlets.

import numpy as np

import stil
import styrning as st

NIVAER = [
    (st.NIVA_FLYKT, "flight"),
    (st.NIVA_SVALT, "starvation"),
    (st.NIVA_NEDKYLNING, "chilling"),
    (st.NIVA_JAKT, "hunting"),
    (st.NIVA_PARNING, "mating"),
    (st.NIVA_VARDAG, "foraging, warmth,\nflock, company"),
]
S_MIN = 0.05
assert len(NIVAER) == st.N_NIVAER

fig, ax = stil.figur(hojd_mm=64)
for rad, (niva, namn) in enumerate(NIVAER):
    y = st.N_NIVAER - rad
    lo, hi = st.score(niva, S_MIN), st.score(niva, 1.0)
    ax.plot([lo, hi], [y, y], color=stil.MODELL, lw=4.0, solid_capstyle="butt", alpha=0.35)
    ax.plot([hi], [y], "o", color=stil.MODELL, ms=3.5, mec="white", mew=0.6, zorder=5)
    exp = st.N_NIVAER - niva
    stil.etikett(ax, hi * 1.25, y, f"$2^{{{exp}}}$ = {hi:g}", ha="left")
    print(f"nivå {niva} ({namn.splitlines()[0]}): poäng {lo:.3g}–{hi:g}")

# Exemplet ur kapitlet: ett fullt önskemål om sällskap (poäng 1) mot en svag
# hunger och mot flykt.
ax.axvline(st.score(st.NIVA_VARDAG, 1.0), color=stil.SVAG, lw=0.5, ls=":", zorder=0)
stil.etikett(ax, 1.1, -0.55, "the strongest everyday wish beats\nstarvation weaker than 1/16, "
             "but\nnever flight stronger than 1/32", ha="left", va="bottom", farg=stil.TEXT2,
             fontsize=6.0, linespacing=1.15)

ax.set_xscale("log")
ax.set_xlim(S_MIN * 0.8, 130)
ax.set_xticks([0.1, 1, 10, 100])
ax.set_xticklabels(["0.1", "1", "10", "100"])
ax.minorticks_off()
ax.set_xlabel(f"score for strengths from {S_MIN:g} to 1 (dot: full strength)")
ax.set_ylim(-0.6, st.N_NIVAER + 0.5)
ax.set_yticks([st.N_NIVAER - r for r in range(len(NIVAER))])
ax.set_yticklabels([n for _, n in NIVAER], linespacing=1.1)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
stil.spara(fig, "22-5")
