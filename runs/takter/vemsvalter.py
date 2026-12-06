"""
Vem svälter ihjäl? (natten 6 december) Vid varje död: orsak, ålder i
månader mot mognadsåldern, ursprung (född i världen, grundare,
invandrare) och massan mot målmassan. Ingen ändring i modellen.

    REPO=<träd> vemsvalter.py SCENARIO TICK FRÖ UT.json
"""
import json, os, sys
R = os.environ["REPO"]; sys.path.insert(0, R); os.chdir(R)
scen, nt, seed, ut = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np, run_headless as rh, population as P
from phenotype import LEAN_DM_FRAC
from population import MILK_RADIUS_CELLS, MILK_MOTHER_FLOOR
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)
ursprung = {}
for a in pop.agents:
    ursprung[int(a.id)] = "grundare"
ob = P.Population._birth if hasattr(P.Population, "_birth") else None
oi = P.Population._invandra


ankomst = {}


def inv(self, *k, **kw):
    a = oi(self, *k, **kw); ursprung[int(a.id)] = "invandrare"; ankomst[int(a.id)] = float(self.t); return a


P.Population._invandra = inv
rec = []
od = P.Population._step_deaths


def deaths(self):
    for a in self.agents:
        if not a.body.alive:
            mal = float(a.pheno.M_target) * LEAN_DM_FRAC
            rec.append({"orsak": str(getattr(a.body, "death_cause", "") or "okänd"),
                        "ursprung": ursprung.get(int(a.id), "född"),
                        "alder_mognad": (float(self.t) - float(a.birth_t)) / max(1e-9, float(a.pheno.A_mature)),
                        "massa_mal": float(a.body.M) / max(1e-12, mal),
                        "diande": bool(a.dias(float(self.t) - 1e-9)) or int(a.mother_id) >= 0,
                        "i_varlden_man": float(self.t) - ankomst.get(int(a.id), 0.0)})
            if int(a.mother_id) >= 0:
                mor = next((b for b in self.agents if int(b.id) == int(a.mother_id)), None)
                rec[-1]["mor_lever"] = bool(mor is not None and mor.body.alive)
                if mor is not None and mor.body.alive:
                    rec[-1]["mor_avst_celler"] = float(a._torus_delta_to(mor)[2])
                    rec[-1]["mor_spar_andel"] = float(mor.body.E_total() / max(1e-30, mor.body.E_cap()))
                    rec[-1]["mor_hunger"] = float(mor.body.hunger())
    return od(self)


P.Population._step_deaths = deaths
lev = []
for k in range(nt):
    pop.step()
    if k % 730 == 0:
        for a in pop.agents:
            lev.append({"ursprung": ursprung.get(int(a.id), "född"),
                        "alder_mognad": (float(pop.t) - float(a.birth_t)) / max(1e-9, float(a.pheno.A_mature))})
json.dump({"doda": rec, "levande": lev}, open(ut, "w"), ensure_ascii=False)
