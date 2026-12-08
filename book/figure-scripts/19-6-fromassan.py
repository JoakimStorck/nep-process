# Figur 19-6: fröets massa över 150 år mot Salisburys medeltal.
# Modellen: medianen och p10–p90 av `flora_seed_mass` (kg) bland de levande
# plantorna, ett prov per halvår, i tre körningar av oppen6-256-utan-fauna
# vid 30° N, frö 1–3, på koden efter 0505 (runs/p150-0505/s*_halvar.jsonl,
# kor.py där; mätningen 0507, rapporter/2026-12-08-floran-150-ar-0505.md).
# Salisbury 1942, s. 19 och 185: medelvikten för 70 arter på öppen mark 1,19
# mg, 32 örter i skogsbryn och snår 4,4 mg och 27 skuggarter i skog 13,7 mg.
import json

import numpy as np

import stil

D = stil.ROT / "runs" / "p150-0505"
SALIS = [("open ground", 1.19e-3), ("wood margin", 4.4e-3), ("shade", 13.7e-3)]   # gram

fig, ax = stil.figur(hojd_mm=62)
farger = [stil.MODELL, stil.SERIE2, stil.SERIE3]
for i, s in enumerate((1, 2, 3)):
    R = [json.loads(l) for l in open(D / f"s{s}_halvar.jsonl")]
    t = np.array([r["ar"] for r in R])
    q = np.array([r["flora_seed_mass"][:3] for r in R]) * 1000.0      # kg → g
    if i == 0:
        ax.fill_between(t, q[:, 0], q[:, 2], color=stil.SKUGGA, lw=0, zorder=1)
    ax.plot(t, q[:, 1], color=farger[i], lw=1.0, zorder=3, label=f"seed {s}")
    print(f"frö {s}: median år 10 {q[np.argmin(abs(t - 10)), 1]:.1f} g, år 40 {q[np.argmin(abs(t - 40)), 1]:.1f} g, "
          f"år 150 {q[-1, 1]:.1f} g; p10 {q[-1, 0]:.2f}, p90 {q[-1, 2]:.0f} g")
for namn, g in SALIS:
    ax.axhline(g, color=stil.KALLA, lw=0.5, ls="--", zorder=2)
    stil.etikett(ax, 149, g * 1.18, f"Salisbury: {namn}", ha="right", va="bottom", farg=stil.TEXT2)
stil.etikett(ax, 75, 0.25, "grey: 10th–90th percentile, seed 1", ha="center", va="center", farg=stil.TEXT2)
ax.set_yscale("log")
ax.set_xlim(0, 150)
ax.set_ylim(5e-4, 1e3)
ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1000])
ax.set_yticklabels(["1 mg", "10 mg", "0.1 g", "1 g", "10 g", "100 g", "1 kg"])
ax.minorticks_off()
ax.set_xlabel("years", labelpad=1)
ax.set_ylabel("seed mass")
ax.legend(loc="center right", frameon=False, fontsize=6.0, handlelength=1.6, bbox_to_anchor=(1.0, 0.62))
stil.spara(fig, "19-6")
