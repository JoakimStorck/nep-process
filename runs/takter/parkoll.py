"""Parametermatrisen mot nyräknade parametrar, per djur och tick."""
import sys, os
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, nt = sys.argv[1], int(sys.argv[2])
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", "1", "--quiet"]
import numpy as np, run_headless as rh, fauna_tabell as ft, population as P
import kropp_karna as kk, rorelse_karna as rk
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, 1)
n = fel = ogiltiga = nya = 0
kanda = set()
for t in range(nt):
    pop.step()
    for a in pop.agents:
        if not a.body.alive:
            continue
        nya += a.id not in kanda; kanda.add(a.id)
        if a._T.item(a._rad, ft.K_PAR_OK) == 0.0:
            ogiltiga += 1          # född eller invandrad efter passen
            continue
        n += 1
        a.body.__dict__.pop("_karnans_par", None); a.__dict__.pop("_rorelse_par", None)
        rad = pop.ft.P[a._rad]
        fel += rad[P._PK0:P._PK1].tobytes() != kk.parametrar(a.body, a.pheno).tobytes()
        fel += rad[P._PR0:P._PR1].tobytes() != rk.parametrar(a).tobytes()
        fel += rad[P._P_SOC] != float(getattr(a.pheno, "sociability", 0.0))
        fel += rad[P._P_DIET] != float(getattr(a.pheno, "diet", 0.5))
        fel += rad[P._P_REACH] != float(int(a.AP.graze_reach_cells))
        fel += rad[P._P_KVIKT] != float(a.AP.kostnad_vikt)
        fel += rad[P._P_MARG] != float(a.AP.baring_marginal)
        fel += rad[P._P_NPROV] != float(max(1, int(a.AP.kostnad_prov)))
        fel += tuple(rad[P._P_ANSP:P._P_ANSP + 10].tolist()) != P.anspravkens_parametrar(a)
print(f"{scen}: {nt} tick, {n} djurtick med giltig rad, fel {fel}; nya djur {nya}, ännu oräknade vid tickens slut {ogiltiga}")
