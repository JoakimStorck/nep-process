import sys,os,time,collections
R=sys.argv[1]; sys.path.insert(0,R); os.chdir(R)
sys.argv=["x","--scenario","scenarios/oppen6-256.yaml","--ticks","1","--seed","2","--quiet"]
import run_headless as rh, population as PO
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,2)
T=[0.0]; C=collections.Counter(); f=PO.Population._budget_mal
def g(self,ctx):
    t=time.perf_counter(); f(self,ctx); T[0]+=time.perf_counter()-t
    for q in self.agents:
        if getattr(q,"_sittande","") in ("födosök","svält"): C["betare"]+=1; C["mål ()"]+= q._mal==()
PO.Population._budget_mal=g
for _ in range(24*10): pop.step()
T[0]=0; C.clear(); t=time.perf_counter()
for _ in range(24*15): pop.step()
print(R.split('/')[-1], f"budget_mal {1000*T[0]/15:.1f} ms/dygn av {1000*(time.perf_counter()-t)/15:.0f}; betare per tick {C['betare']/360:.1f}, stående {C['mål ()']/360:.1f}")
