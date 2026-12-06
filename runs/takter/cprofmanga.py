"""
cProfile med många djur (frågan 6 december: varför går körningar med
tusentals djur så långsamt?). Scenariot ges som argument; första VARM tick
utan profil, sedan TICK med. Ingen ändring i modellen.

    REPO=<träd> cprofmanga.py SCENARIO FRÖ VARM TICK UT.prof
"""
import cProfile, os, sys, time
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, seed, varm, nt, ut = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import run_headless as rh
a = rh.parse_args(); rh.apply_scenario(a); pop = rh.build_population(a, seed)
t0 = time.perf_counter()
for _ in range(varm): pop.step()
t1 = time.perf_counter()
print("djur", len(pop.agents), "varm ms/tick", round((t1 - t0) / max(1, varm) * 1e3, 1), flush=True)
pr = cProfile.Profile(); pr.enable()
t0 = time.perf_counter()
for _ in range(nt): pop.step()
t1 = time.perf_counter()
pr.disable(); pr.dump_stats(ut)
print("djur", len(pop.agents), "profilerat ms/tick", round((t1 - t0) / nt * 1e3, 1))
