"""Väggklocka per funktion med timtick, utan cProfile."""
import sys, os, time, collections
R=os.environ.get("REPO","/home/joc/code/nep-process"); sys.path.insert(0,R); os.chdir(R)
import numpy as np, run_headless as rh, agent as AG, population as PO, world as WO
scen, dagar, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); START=int(sys.argv[4]) if len(sys.argv)>4 else 30
sys.argv=["x","--scenario",scen,"--ticks","1","--seed",str(seed),"--quiet"]
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,seed)
T=collections.Counter(); N=collections.Counter(); MATA=[False]; NOLL=[0]
def wrap(cls,name,lab=None):
    f=getattr(cls,name); lab=lab or name
    def g(*a,**k):
        t=time.perf_counter(); r=f(*a,**k)
        if MATA[0]:
            T[lab]+=time.perf_counter()-t; N[lab]+=1
            if name=="_kostnad_vag" and not any(r): NOLL[0]+=1
        return r
    setattr(cls,name,g)
for n in ("plan_actions","_samla_anspravk","_valj_anspravk","_kostnad_vag","_flock_anspravk","execute_action_plan","_integrate_motion","_perform_feeding","build_inputs","_digest"):
    wrap(AG.Agent,n)
for n in ("_step_world_and_flora","_step_sense_system","_step_decision_system","_step_move_system","_step_interaction_system","_step_invandring","_nattens_lage","_kontaktrop","_strid_om_betet","_consume_flora_from_store","consume_food","_budget_mal","_acquire_neighbours","_build_sector_percept","_step_body_system","_flush_body_outputs","_genomslapp"):
    wrap(PO.Population,n)
B=pop.agents[0].body.__class__; wrap(B,"step","Body.step")
tot=0.0; nt=0
for k in range(dagar*24):
    if k==START*24: MATA[0]=True
    t=time.perf_counter(); pop.step()
    if MATA[0]: tot+=time.perf_counter()-t; nt+=1
d=nt/24
print(f"{1000*tot/d:.0f} ms per dygn; _kostnad_vag helt noll {NOLL[0]}/{N['_kostnad_vag']}")
for n,v in sorted(T.items(),key=lambda x:-x[1]): print(f"  {n:28s} {1000*v/d:7.1f} ms/dygn  {1e3*v/max(1,N[n]):.4f} ms/anrop  {N[n]/nt:.1f}/tick")
