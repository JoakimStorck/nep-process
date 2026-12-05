import sys,os,cProfile,pstats
R="/home/joc/code/nep-process"; sys.path.insert(0,R); os.chdir(R)
sys.argv=["x","--scenario","scenarios/oppen6-256.yaml","--ticks","1","--seed","2","--quiet"]
import run_headless as rh, population as PO
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,2)
pr=cProfile.Profile(); f=PO.Population._budget_mal
def g(self,ctx):
    pr.enable(); f(self,ctx); pr.disable()
PO.Population._budget_mal=g
for _ in range(24*10): pop.step()
pr=cProfile.Profile()
for _ in range(24*10): pop.step()
p=pstats.Stats(pr); p.sort_stats('tottime'); p.print_stats(16)
