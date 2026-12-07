"""Tiden per pass i `Population.step`, mot hela tickens tid.

Varje pass i listan lindas med en klocka, och summan jämförs med hela
ticken: det som blir över ("utanför passen") är lika viktigt som passen
själva. Lärdomen från 0450 är att 46 ms låg i två pass som stod i `step`
men saknades i mätverktygens lista; listan nedan ska därför följa `step`.

    python runs/takter/passtid.py            # 3 000 grundare, 30 tick
    N=60 SCEN=scenarios/oppen6.yaml python runs/takter/passtid.py
    PROF=_step_sense_system python runs/takter/passtid.py   # anropade ur ett pass

Miljö: REPO (träd att mäta), SCEN (scenario), N (tick som mäts), VARM
(tick före mätningen), PASS (kommalista som ersätter förvalet), PROF
(kommalista av funktioner vars anropade skrivs ut ur cProfile).
Instrument, ändrar ingenting i banan.
"""
import collections
import cProfile
import io
import os
import pstats
import sys
import time

HEMMA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.environ.get("REPO", HEMMA)
sys.path.insert(0, R)
os.chdir(R)
SCEN = os.path.abspath(os.path.join(HEMMA, os.environ.get(
    "SCEN", "runs/fart3000/oppen6-256-3000.yaml")))
sys.argv = ["x", "--scenario", SCEN, "--ticks", "1", "--seed", "1", "--quiet"]

import population as PO  # noqa: E402
import run_headless as rh  # noqa: E402

# Passen i den ordning `Population.step` anropar dem.
FORVAL = ("_uppdatera_diande,_step_world_and_flora,_step_metabolism_system,"
          "_nattens_lage,_step_sense_system,_step_decision_system,_budget_mal,"
          "_budget_mal_varme,_folj_uppbrotten,_budget_i_skugga,"
          "_step_move_system,_step_body_system,_step_interaction_system,"
          "_step_deaths,_step_births,_step_lactation,_step_invandring,"
          "_step_sampling,_finalize_store_and_emit")

a = rh.parse_args()
rh.apply_scenario(a)
pop = rh.build_population(a, 1)
for _ in range(int(os.environ.get("VARM", "20"))):
    pop.step()

C = collections.Counter()
for namn in os.environ.get("PASS", FORVAL).split(","):
    f = getattr(PO.Population, namn)

    def g(*arg, _f=f, _n=namn, **kw):
        t = time.perf_counter()
        r = _f(*arg, **kw)
        C[_n] += time.perf_counter() - t
        return r
    setattr(PO.Population, namn, g)

N = int(os.environ.get("N", "30"))
t0 = time.perf_counter()
for _ in range(N):
    pop.step()
tot = time.perf_counter() - t0
print(f"djur {len(pop.agents)}, {tot / N * 1000:.1f} ms/tick")
for namn, v in C.most_common():
    print(f"{v / N * 1000:7.1f} ms {v / tot * 100:5.1f} %  {namn}")
rest = tot - sum(C.values())
print(f"{rest / N * 1000:7.1f} ms {rest / tot * 100:5.1f} %  utanför passen")

if os.environ.get("PROF"):
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(20):
        pop.step()
    pr.disable()
    for f in os.environ["PROF"].split(","):
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumulative").print_callees(f"\\({f}\\)")
        rader = [r for r in s.getvalue().splitlines() if r.strip()]
        print("==", f)
        print("\n".join(r[:160] for r in rader[2:22]))
