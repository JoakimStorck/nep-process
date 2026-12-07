"""
Tiden i florans spridningspass (`_dispersal_system_flora`) per anrop, mot
hela ticken, i trädet REPO. Floran går i veckotakt, så N tick ger N/7 pass.

    REPO=<träd> SCEN=... N=56 VARM=7 python runs/takter/spridtid.py
Instrument; ändrar ingenting i banan.
"""
import os, sys, time
HEMMA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.environ.get("REPO", HEMMA); sys.path.insert(0, R); os.chdir(R)
SCEN = os.path.abspath(os.path.join(HEMMA, os.environ.get("SCEN", "scenarios/oppen6-256-utan-fauna.yaml")))
sys.argv = ["x", "--scenario", SCEN, "--ticks", "1", "--seed", "1", "--quiet"]
import population as PO, run_headless as rh
a = rh.parse_args(); rh.apply_scenario(a); pop = rh.build_population(a, 1)
for _ in range(int(os.environ.get("VARM", "7"))):
    pop.step()
f = PO.Population._dispersal_system_flora
acc = [0.0, 0, 0.0]
def g(self, *x, **k):
    t = time.perf_counter(); c = time.process_time()
    r = f(self, *x, **k)
    acc[0] += time.perf_counter() - t; acc[2] += time.process_time() - c; acc[1] += 1; return r
PO.Population._dispersal_system_flora = g
N = int(os.environ.get("N", "56"))
t0 = time.perf_counter()
for _ in range(N):
    pop.step()
T = time.perf_counter() - t0
print(f"{os.path.basename(SCEN)}: {N} tick {T/N*1e3:.1f} ms/tick; spridningen {acc[1]} pass, {acc[0]/max(1,acc[1])*1e3:.1f} ms per pass, {acc[0]/T:.0%} av tiden; processtid {acc[2]/max(1,acc[1])*1e3:.1f} ms per pass")
