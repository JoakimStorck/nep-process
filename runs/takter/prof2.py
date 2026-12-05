"""Tid per pass och tick med timtick: medel per dygn och toppar per tick."""
import sys, os, time, collections
R=os.environ.get("REPO","/home/joc/code/nep-process"); sys.path.insert(0,R); os.chdir(R)
import numpy as np, run_headless as rh, population as PO, world as WO
scen, dagar, seed, start = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sys.argv=["x","--scenario",scen,"--ticks","1","--seed",str(seed),"--quiet"]
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,seed)
NIV={}  # namn -> nivå (0 = toppnivå i step)
CUR=collections.Counter(); MATA=[False]
def wrap(cls,name,lab,niv):
    f=getattr(cls,name); NIV[lab]=niv
    def g(*a,**k):
        t=time.perf_counter(); r=f(*a,**k)
        if MATA[0]: CUR[lab]+=time.perf_counter()-t
        return r
    setattr(cls,name,g)
top=["_uppdatera_diande","_step_world_and_flora","_step_metabolism_system","_nattens_lage","_step_sense_system","_step_decision_system",
     "_budget_mal","_budget_i_skugga","_step_move_system","_step_body_system","_step_interaction_system","_step_deaths","_step_births",
     "_step_lactation","_step_invandring","_step_sampling","_finalize_store_and_emit"]
for n in top: wrap(PO.Population,n,n,0)
for n in ("_drift_system","_growth_system_flora","_dispersal_system_flora","_inkomst_system_flora"): wrap(PO.Population,n,n,1)
wrap(WO.World,"step","World.step",1)
wrap(PO.OrganismStore if hasattr(PO,"OrganismStore") else type(pop.store),"rebuild_spatial_index","rebuild_spatial_index",1)
for n in ("_build_sector_percept","_acquire_neighbours","_kontaktrop","_strid_om_betet","_step_predation","_genomslapp"): wrap(PO.Population,n,n,1)
SER=[]; TOT=[]
for k in range(dagar*24):
    if k==start*24: MATA[0]=True
    CUR.clear(); t=time.perf_counter(); pop.step(); dt=time.perf_counter()-t
    if MATA[0]: SER.append(dict(CUR)); TOT.append(dt)
nt=len(TOT); d=nt/24; TOT=np.array(TOT)
print(f"{nt} tick, {1000*TOT.sum()/d:.0f} ms per dygn, djur {len(pop.agents)}; tick p50 {1e3*np.median(TOT):.1f} p99 {1e3*np.percentile(TOT,99):.1f} max {1e3*TOT.max():.1f} ms")
labs=sorted({k for s in SER for k in s}, key=lambda k:-sum(s.get(k,0) for s in SER))
print(f"  {'pass':28s} {'ms/dygn':>8s} {'andel':>6s} {'tick med':>8s} {'p50 ms':>7s} {'max ms':>7s}")
for k in labs:
    v=np.array([s.get(k,0.0) for s in SER]); nz=v[v>0]
    print(f"  {('  ' if NIV[k] else '')+k:28s} {1000*v.sum()/d:8.1f} {100*v.sum()/TOT.sum():5.1f}% {len(nz):8d} {1e3*np.median(nz) if nz.size else 0:7.2f} {1e3*v.max():7.1f}")
# andel av tiden i de tyngsta tickarna
o=np.sort(TOT)[::-1]; print("tyngsta 1 % av tickarna bär", f"{100*o[:max(1,nt//100)].sum()/TOT.sum():.1f} % av tiden; tyngsta 5 %: {100*o[:max(1,nt//20)].sum()/TOT.sum():.1f} %")
