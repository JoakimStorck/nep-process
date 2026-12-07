"""
P8 punkt 1: profil vid 1024² utan fauna. Var tiden går och minnet.

Uppstarten (med `[...]`-raderna och tiden per del ur cProfile), minnet
(ru_maxrss efter uppstarten och vid slutet), tiden per tick utan
profilerare över N tick (floran i veckotakt, så N bör vara en multipel
av sju), och sedan cProfile över lika många tick.

    SCEN=... N=28 python runs/takter/florprofil.py UTKATALOG
Instrument; ändrar ingenting i banan.
"""
import cProfile, io, os, pstats, resource, sys, time
R = "/home/joc/code/nep-process"; sys.path.insert(0, R); os.chdir(R)
ut = sys.argv[1]; os.makedirs(ut, exist_ok=True)
SCEN = os.environ.get("SCEN", "scenarios/oppen6-1024-utan-fauna.yaml")
N = int(os.environ.get("N", "28"))
sys.argv = ["x", "--scenario", SCEN, "--ticks", "1", "--seed", "1", "--quiet"]
import run_headless as rh

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # GB (kB → GB)

a = rh.parse_args(); rh.apply_scenario(a)
pr = cProfile.Profile()
t0 = time.perf_counter(); pr.enable()
pop = rh.build_population(a, 1)
pr.disable(); t_upp = time.perf_counter() - t0
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(45)
open(f"{ut}/uppstart.txt", "w").write(s.getvalue())
print(f"uppstart {t_upp:.1f} s (med profilerare), minnestopp {rss():.2f} GB", flush=True)
st = pop.store
print(f"plantor {int((st.alive[:st.n] & (st.kind[:st.n] == 1)).sum())}, celler {pop.grid.n_cells if hasattr(pop.grid, 'n_cells') else '?'}", flush=True)

# Uppvärmning: kompilering och första veckan.
for _ in range(7):
    pop.step()
t0 = time.perf_counter()
per = []
for _ in range(N):
    t1 = time.perf_counter(); pop.step(); per.append(time.perf_counter() - t1)
T = time.perf_counter() - t0
per.sort()
print(f"{N} tick utan profilerare: {T/N*1e3:.1f} ms/tick i medel; median {per[N//2]*1e3:.1f}, "
      f"max {per[-1]*1e3:.1f} ms; minnestopp {rss():.2f} GB", flush=True)

pr = cProfile.Profile(); pr.enable()
for _ in range(N):
    pop.step()
pr.disable()
for sort in ("cumulative", "tottime"):
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats(sort).print_stats(50)
    open(f"{ut}/tick_{sort}.txt", "w").write(s.getvalue())
print("KLART", flush=True)
