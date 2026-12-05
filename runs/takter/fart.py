import sys,os,time
R=sys.argv[1]; sys.path.insert(0,R); os.chdir(R)
scen,d0,d1,seed=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
sys.argv=["x","--scenario",scen,"--ticks","1","--seed",str(seed),"--quiet"]
import run_headless as rh
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,seed)
for _ in range(24*d0): pop.step()
t=time.perf_counter()
for _ in range(24*(d1-d0)): pop.step()
print(f"{R.split('/')[-1]}: {1000*(time.perf_counter()-t)/(d1-d0):.0f} ms/dygn, djur {len(pop.agents)}")
