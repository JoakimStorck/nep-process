import sys,os,time
R="/home/joc/code/nep-process"; sys.path.insert(0,R); os.chdir(R)
sys.argv=["x","--scenario","scenarios/oppen6-256.yaml","--ticks","1","--seed","2","--quiet"]
import run_headless as rh, population as PO, numpy as np
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,2)
f=PO.Population._dispersal_system_flora
def g(self):
    t=time.perf_counter(); r=f(self); dt=time.perf_counter()-t
    print(f"pass {1e3*dt:.0f} ms: frön {self._last_flora_seeds}, etablerade {r[0]}, mödrar {self._last_gate_all}, flora {self._flora_slots().size}")
    return r
PO.Population._dispersal_system_flora=g
for _ in range(24*29): pop.step()
