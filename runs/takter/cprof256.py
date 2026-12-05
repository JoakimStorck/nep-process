"""cProfile över oppen6-256 med timtick, dygn START till START+DAGAR, frö 2. cprof256.py START DAGAR UT.prof"""
import sys,os,cProfile
R=os.environ.get("REPO","/home/joc/code/nep-process"); sys.path.insert(0,R); os.chdir(R)
s0,nd,ut=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
sys.argv=["x","--scenario","scenarios/oppen6-256.yaml","--ticks","1","--seed","2","--quiet"]
import run_headless as rh
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,2)
for _ in range(24*s0): pop.step()
pr=cProfile.Profile(); pr.enable()
for _ in range(24*nd): pop.step()
pr.disable(); pr.dump_stats(ut)
