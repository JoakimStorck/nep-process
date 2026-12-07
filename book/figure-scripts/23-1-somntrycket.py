# Figur 23-1: sömntrycket över tre dygn med tröskeln, natt och dag skuggade:
# ett ostört djur och ett som hålls vaket i två timmar den första natten.
#
# Räknat som populationen räknar (Population._somn_och_vila): timtick, klockan
# i tickens mitt, solens upp- och nedgång ur klimat.solens_upp_och_nedgang,
# sömnbehovet ur phenotype.somn_h_per_dygn, tidskonstanterna ur somn_tau_h,
# tröskeln ur somn_troskel och steget ur somn_steg. Djuret startar med
# jämviktens tryck för klockslaget (somn_jamvikt), som ett djur som träder in
# i världen. Djurets magra våta massa är 1,2 kg, som i kapitlet; läget är
# referensvärldens 30° N vid vårdagjämningen, alltså tolv timmars dag.

import numpy as np

import stil
import klimat
import phenotype as ph
from world import DYGN

LAT = 30.0
M = 1.2
DT_H = 1.0
TIMMAR = 72
STORT = (26, 28)          # störningen, timmar från början: klockan 2–4 första natten,
                          # som i förtestet runs/p0393/tva.py

T = float(ph.somn_h_per_dygn(M))
tv, ts = (float(v) for v in ph.somn_tau_h(M))
H = float(ph.somn_troskel(T, tv, ts))
print(f"M {M} kg: sömn {T:.2f} h/dygn, τ_v {tv:.2f} h, τ_s {ts:.2f} h, tröskel H {H:.3f}")


def kor(stord: bool):
    S = np.zeros(TIMMAR)
    sov = np.zeros(TIMMAR, dtype=bool)
    natt = np.zeros(TIMMAR, dtype=bool)
    s_, v_ = None, None
    for i in range(TIMMAR):
        timme = (i + 0.5) % 24.0                 # tickens mitt, soltid
        t_mitt = (i + 0.5) / 24.0 * DYGN         # modellens tid i månader från vårdagjämningen
        upp, ned = klimat.solens_upp_och_nedgang(LAT, t_mitt)
        nt = not (upp <= timme < ned)
        if s_ is None:
            s0, sv0 = ph.somn_jamvikt((timme - upp) % 24.0, ned - upp, T, tv, ts, H)
            s_, v_ = float(s0), bool(sv0)
        else:
            vackt = stord and STORT[0] <= i < STORT[1]
            s2, v2 = ph.somn_steg(np.array([s_]), np.array([v_]), np.array([vackt]), nt,
                                  DT_H, tv, ts, H)
            s_, v_ = float(s2[0]), bool(v2[0])
        S[i], sov[i], natt[i] = s_, v_, nt
    return S, sov, natt


def insomning(sov):
    """Klockslagen då djuret somnar, ett per kväll."""
    return [i for i in range(1, sov.size) if sov[i] and not sov[i - 1]]


S0, sov0, natt = kor(False)
S1, sov1, _ = kor(True)
for namn, sov in (("ostört", sov0), ("stört", sov1)):
    print(namn, "somnar vid timme", [i % 24 for i in insomning(sov)],
          "sover", int(sov.sum()), "av", TIMMAR, "h")

fig, ax = stil.figur(hojd_mm=60)
t = np.arange(TIMMAR) + 1.0          # tillståndet i slutet av varje tick

# Natten skuggad
i = 0
while i < TIMMAR:
    if natt[i]:
        j = i
        while j < TIMMAR and natt[j]:
            j += 1
        ax.axvspan(i, j, color=stil.SKUGGA, lw=0, zorder=0)
        i = j
    else:
        i += 1
ax.axvspan(STORT[0], STORT[1], color=stil.SERIE3, alpha=0.18, lw=0, zorder=0)

ax.axhline(H, color=stil.KALLA, lw=0.6, ls=(0, (4, 2)))
ax.plot(np.r_[0.0, t], np.r_[S1[0], S1], color=stil.SERIE3)
ax.plot(np.r_[0.0, t], np.r_[S0[0], S0], color=stil.MODELL, lw=0.9)

# Sömnen som band under kurvorna
for sov, y, farg in ((sov0, 0.06, stil.MODELL), (sov1, 0.02, stil.SERIE3)):
    for k in np.flatnonzero(sov):
        ax.plot([k, k + 1], [y, y], color=farg, lw=2.2, solid_capstyle="butt")

stil.etikett(ax, 1.0, H + 0.03, f"threshold $H$ = {H:.2f}", ha="left", va="bottom")
stil.etikett(ax, 0.5 * (STORT[0] + STORT[1]), 0.97, "kept awake\n02–04", ha="center", va="top",
             farg=stil.TEXT2, linespacing=1.15)
stil.etikett(ax, 72.5, 0.06, "asleep, undisturbed", ha="left", fontsize=6.0)
stil.etikett(ax, 72.5, 0.02, "asleep, disturbed", ha="left", fontsize=6.0)

ax.set_xlim(0, TIMMAR)
ax.set_xticks(range(0, TIMMAR + 1, 6))
ax.set_xticklabels([f"{h % 24:02d}" for h in range(0, TIMMAR + 1, 6)])
ax.set_xlabel("solar time, three days at the equinox (h)")
ax.set_ylim(0, 1)
ax.set_ylabel("sleep pressure $S$")
stil.spara(fig, "23-1")
