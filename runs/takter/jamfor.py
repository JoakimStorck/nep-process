"""Jämför två etiketter i en mätkatalog: medel, sd och parad skillnad per mått. jamfor.py KATALOG A B"""
import sys, re, glob, numpy as np
kat, A, B = sys.argv[1], sys.argv[2], sys.argv[3]
M = {"n medel": r"n medel ([\d.]+)", "slut": r"slut (\d+)", "födslar": r"födslar (\d+)",
     "dödsfall": r"dödsfall (\d+)", "in": r" in (\d+)", "assimilerat": r"assimilerat ([\d.]+)",
     "massa p50": r"massa p50 ([\d.]+)", "kvar 10 dygn": r"dygn [\d.]+ [\d.]+ ([\d.]+)",
     "sover": r"sover ([\d.]+) väckt", "ms/dygn": r"([\d.]+) ms/dygn"}
def las(lab):
    ut = {}
    for f in glob.glob(f"{kat}/{lab}-*.log"):
        s = int(re.search(r"-(\d+)\.log", f).group(1)); t = open(f).read().strip().splitlines()[-1]
        ut[s] = {k: float(re.search(p, t).group(1)) for k, p in M.items() if re.search(p, t)}
    return ut
a, b = las(A), las(B); fr = sorted(set(a) & set(b)); print(f"{len(fr)} frön")
print(f"{'mått':14s} {A:>14s} {B:>14s} {'skillnad':>9s} {'se':>6s} {'t':>5s}")
for k in M:
    x = np.array([a[s].get(k, np.nan) for s in fr]); y = np.array([b[s].get(k, np.nan) for s in fr]); d = y - x
    print(f"{k:14s} {x.mean():8.2f}±{x.std(ddof=1):5.2f} {y.mean():8.2f}±{y.std(ddof=1):5.2f} {d.mean():9.2f} {d.std(ddof=1)/np.sqrt(len(d)):6.2f} {d.mean()/(d.std(ddof=1)/np.sqrt(len(d))+1e-12):5.1f}")
