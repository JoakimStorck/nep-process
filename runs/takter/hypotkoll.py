"""
`anspravk_karna._hypot` mot `math.hypot` (0457).

CPythons `hypot` är inte C-bibliotekets, och numba använder C-bibliotekets.
Kärnan har därför CPythons algoritm utskriven. Verktyget jämför den bitvis
med `math.hypot` på slumpade par i många skalor, också subnormala tal och
ytterfallen, och räknar samtidigt hur ofta C-bibliotekets skiljer.

    python runs/takter/hypotkoll.py [ANTAL PER SKALA] [FRÖ]
"""
import math, os, sys
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
import numpy as np
import anspravk_karna as ak
antal = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
fel = 0; libm = 0; n = 0
for skala in (1.0, 1e-3, 1e3, 1e-9, 1e12, 1e-200, 1e200, 1e-300, 1e-310, 1e-320):
    A = rng.normal(0.0, 1.0, antal) * skala
    B = rng.normal(0.0, 1.0, antal) * skala * rng.choice([1.0, 1e-3, 1e3, 1e-8, 0.0], antal)
    ut = np.empty(antal)
    ak.hypot_kernel(A, B, ut)
    ref = np.array([math.hypot(a, b) for a, b in zip(A.tolist(), B.tolist())])
    fel += int((ut.view(np.int64) != ref.view(np.int64)).sum())
    libm += int((np.hypot(A, B) != ref).sum())
    n += antal
yt = [(0.0, 0.0), (0.0, 3.0), (3.0, 4.0), (-3.0, 4.0), (5e-324, 0.0), (5e-324, 5e-324),
      (1e-320, 1e-321), (math.inf, 1.0), (1.0, -math.inf), (math.nan, 1.0),
      (math.inf, math.nan), (1.7e308, 1.0), (1.2e308, 1.2e308), (-0.0, 0.0)]
A = np.array([a for a, _ in yt]); B = np.array([b for _, b in yt]); ut = np.empty(len(yt))
ak.hypot_kernel(A, B, ut)
for (a, b), u in zip(yt, ut.tolist()):
    p = math.hypot(a, b)
    lika = (math.isnan(p) and math.isnan(u)) or np.float64(p).tobytes() == np.float64(u).tobytes()
    fel += not lika; n += 1
print(f"{n} par, fel {fel}; numpys hypot skilde i {libm}")
print("SLUT fel", fel)
