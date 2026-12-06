"""Jämför betesmatt-körningar: jamfor.py ETIKETT=mönster ... (mönster med {s} för fröet), frö 1–N via FRON."""
import json, os, sys
import numpy as np
fron = [int(x) for x in os.environ.get("FRON", "1,2,3,4,5,6,7,8,9,10,11,12").split(",")]
for arg in sys.argv[1:]:
    namn, mon = arg.split("=", 1)
    rs = []
    for s in fron:
        f = mon.format(s=s)
        if os.path.exists(f):
            rs.append(json.load(open(f)))
    if not rs:
        print(namn, "inga filer"); continue
    sv = np.array([r["dodsorsaker"].get("starvation", 0) for r in rs])
    dm = np.array([r["dodsorsaker"].get("damage", 0) for r in rs])
    sl = np.array([r["djur_slut"] for r in rs])
    fi = np.array([r["fick_per_djurtick_g"] for r in rs])
    gr = [r["grans"] for r in rs]; tot = [sum(g.values()) for g in gr]
    print(f"{namn:6s} n={len(rs):2d}  svält {sv.sum():4d} (medel {sv.mean():5.1f} ± {sv.std(ddof=1)/np.sqrt(len(sv)):4.1f})"
          f"  skada {dm.sum():4d}  slut {sl.mean():5.1f} ± {sl.std(ddof=1)/np.sqrt(len(sl)):4.1f}"
          f"  intag {fi.mean():.3f} g  under halva {np.mean([r['andel_fick_under_halva'] for r in rs]):.3f}"
          f"  tak {np.mean([g['tak']/t for g, t in zip(gr, tot)]):.3f}"
          + (f"  kamrat≤10m {np.mean([r['kamrat_inom_10m'] for r in rs]):.3f}" if "kamrat_inom_10m" in rs[0] else ""))
    print("        svält per frö", sv.tolist(), " slut per frö", sl.tolist())
