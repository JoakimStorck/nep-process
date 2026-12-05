import sys,os,cProfile,pstats
R="/home/joc/code/nep-process"; sys.path.insert(0,R); os.chdir(R)
sys.argv=["x","--scenario","scenarios/oppen6-256.yaml","--ticks","1","--seed","2","--quiet"]
import run_headless as rh, population as PO
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,2)
pr=cProfile.Profile(); f=PO.Population._dispersal_system_flora
def g(self):
    pr.enable(); r=f(self); pr.disable(); return r
PO.Population._dispersal_system_flora=g
for _ in range(24*29): pop.step()
p=pstats.Stats(pr); p.sort_stats('tottime'); p.print_stats(18)
