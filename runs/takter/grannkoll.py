"""
Grannskapens spegling: numbakärnan mot numpyvägen (0450).

`Grid.cells_within_many(..., spegel=True)` går sedan 0450 i
`grid_karnor.grannskap_spegel_kernel`. Verktyget jämför den med numpyvägen
(`grid.GRANNSKAP_I_KARNA = False`) för alla celler i regionen eller ett
slumpat urval, för radierna 0–RMAX, och för skalär mittcell.

    python runs/takter/grannkoll.py SCENARIO [RMAX] [ANTAL]
"""
import os, sys
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
import numpy as np
import grid as G, run_headless as rh
scen = sys.argv[1]; rmax = int(sys.argv[2]) if len(sys.argv) > 2 else 12
antal = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", "1", "--quiet"]
a = rh.parse_args(); rh.apply_scenario(a); pop = rh.build_population(a, 1)
g = pop.grid
rng = np.random.default_rng(1)
nc = int(g.n_cells)
celler = np.arange(nc) if nc <= antal else rng.choice(nc, antal, replace=False)
fel = 0; prov = 0; speglade = 0
for r in range(0, rmax + 1):
    G.GRANNSKAP_I_KARNA = True
    k = g.cells_within_many(celler, r, spegel=True)
    ks = g.cells_within_many(int(celler[0]), r, spegel=True)
    G.GRANNSKAP_I_KARNA = False
    n = g.cells_within_many(celler, r, spegel=True)
    ns = g.cells_within_many(int(celler[0]), r, spegel=True)
    u = g.cells_within_many(celler, r)
    fel += int((k != n).sum()) + int(k.dtype != n.dtype) + int(k.shape != n.shape)
    fel += int((ks != ns).sum()) + int(ks.shape != ns.shape)
    prov += k.size; speglade += int((u < 0).sum())
G.GRANNSKAP_I_KARNA = True
print(f"{scen}: {celler.size} mittceller, radie 0–{rmax}, {prov} platser, "
      f"därav {speglade} utanför regionen, fel {fel}")
print("SLUT fel", fel)
