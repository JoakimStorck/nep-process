"""
Tiden i ett pass per del (E4d, mätt före bygget): funktionens källa får
klockpunkter vid valda rader och körs i stället för originalet. Instrument,
ändrar ingenting i banan.

    passplit.py                       # `_acquire_neighbours`, 3 000 grundare
    FUNK=_folj_uppbrotten PUNKTER='text|etikett;text|etikett' passplit.py
Miljö: REPO, SCEN, N, VARM, FUNK, PUNKTER (raden som börjar med texten
inleder delen med etiketten).
"""
import collections, inspect, os, sys, textwrap, time
HEMMA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.environ.get("REPO", HEMMA); sys.path.insert(0, R); os.chdir(R)
SCEN = os.path.abspath(os.path.join(HEMMA, os.environ.get(
    "SCEN", "runs/fart3000/oppen6-256-3000.yaml")))
sys.argv = ["x", "--scenario", SCEN, "--ticks", "1", "--seed", "1", "--quiet"]
import population as PO, run_headless as rh

FUNK = os.environ.get("FUNK", "_acquire_neighbours")
PUNKTER = [  # (text i raden, etikett för delen som börjar där)
    ("fslots = np.asarray(self._fauna_slots()", "uppslaget"),
    ("want_mate = np.zeros(n, dtype=bool)", "parningskanalen"),
    ("ok = (", "filtret och prio"),
    ("head_of = {}", "ordböcker över alla"),
    ("tau_upp = float(self.PP.flock_tau_upp_dygn)", "flockslingan"),
    ("srt = np.lexsort((dist, prio, cand_row))", "valet"),
]
if os.environ.get("PUNKTER"):
    PUNKTER = [tuple(p.split("|", 1)) for p in os.environ["PUNKTER"].split(";")]
src = textwrap.dedent(inspect.getsource(getattr(PO.Population, FUNK)))
rader = src.split("\n")
ut = []
for rad in rader:
    for txt, et in PUNKTER:
        if rad.strip().startswith(txt):
            ind = rad[:len(rad) - len(rad.lstrip())]
            ut.append(f"{ind}_KLOCKA({et!r})")
    if rad.strip().startswith("return"):
        ind = rad[:len(rad) - len(rad.lstrip())]
        ut.append(f"{ind}_KLOCKA('slut')")
    ut.append(rad)
_doc = [i for i, r in enumerate(ut) if r.strip().endswith('"""')]
ut.insert(_doc[1] + 1 if len(_doc) > 1 else 1, "    _KLOCKA('början')")
C = collections.Counter(); N_ANROP = collections.Counter()
_st = {"t": None, "et": None}

def _KLOCKA(et):
    t = time.perf_counter()
    if _st["et"] is not None and _st["et"] != "slut":
        C[_st["et"]] += t - _st["t"]
    _st["t"], _st["et"] = t, et

g = dict(vars(PO)); g["_KLOCKA"] = _KLOCKA
exec("\n".join(ut), g)
ny = g[FUNK]

a = rh.parse_args(); rh.apply_scenario(a); pop = rh.build_population(a, 1)
for _ in range(int(os.environ.get("VARM", "20"))):
    pop.step()
storlek = []
def omsl(self, *arg):
    _st["et"] = None
    t0 = time.perf_counter()
    r = ny(self, *arg)
    C["hela"] += time.perf_counter() - t0
    if FUNK == "_acquire_neighbours":
        alive, idx = arg[0], arg[1]
        N_ANROP["sensande"] += len(idx)
        for i in idx:
            storlek.append(len(getattr(alive[i], "_flock", None) or {}))
    return r
setattr(PO.Population, FUNK, omsl)
N = int(os.environ.get("N", "30"))
for _ in range(N):
    pop.step()
print(f"djur {len(pop.agents)}, sensande per tick {N_ANROP['sensande']/N:.0f}")
for et, v in C.most_common():
    print(f"{v / N * 1000:7.2f} ms  {et}")
import numpy as np
s = np.array(storlek or [0])
if storlek: print(f"flockens storlek hos de sensande: medel {s.mean():.1f}, median {np.median(s):.0f}, p90 {np.percentile(s, 90):.0f}, max {s.max()}")
