"""Tid per pass med timtick, och per djur för sovande respektive vakna."""
import sys, os, time, collections
R=os.environ.get("REPO","/home/joc/code/nep-process"); sys.path.insert(0,R); os.chdir(R)
import numpy as np, run_headless as rh, agent as AG, population as PO
scen, dagar, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv=["x","--scenario",scen,"--ticks","1","--seed",str(seed),"--quiet"]
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,seed)
T=collections.Counter(); N=collections.Counter(); PA=collections.Counter(); PN=collections.Counter()
MATA=[False]
def wrap_pop(name):
    f=getattr(PO.Population,name)
    def g(self,*a,**k):
        t=time.perf_counter(); r=f(self,*a,**k)
        if MATA[0]: T[name]+=time.perf_counter()-t; N[name]+=1
        return r
    setattr(PO.Population,name,g)
for n in ("_step_world_and_flora","_step_metabolism_system","_nattens_lage","_step_sense_system","_step_decision_system",
          "_budget_mal","_budget_i_skugga","_step_move_system","_step_body_system","_step_interaction_system",
          "_step_deaths","_step_births","_step_lactation","_step_invandring","_step_sampling","_finalize_store_and_emit",
          "_acquire_neighbours","_build_sector_percept","_kontaktrop","_strid_om_betet"):
    if hasattr(PO.Population,n): wrap_pop(n)
def wrap_ag(cls,name,lab,agent_of=lambda s:s):
    f=getattr(cls,name)
    def g(self,*a,**k):
        t=time.perf_counter(); r=f(self,*a,**k)
        if MATA[0]:
            ag=agent_of(self); s="sover" if getattr(ag,"_sover",False) else "vaken"
            PA[(lab,s)]+=time.perf_counter()-t; PN[(lab,s)]+=1
        return r
    setattr(cls,name,g)
wrap_ag(AG.Agent,"build_inputs","build_inputs")
wrap_ag(AG.Agent,"plan_actions","plan_actions")
wrap_ag(AG.Agent,"execute_action_plan","execute_action_plan")
# kroppens steg: körs på a.body; slå upp djuret via populationens lista
_bodystep=pop.agents[0].body.__class__.step
owner={}
def bstep(self,*a,**k):
    t=time.perf_counter(); r=_bodystep(self,*a,**k)
    if MATA[0]:
        ag=owner.get(id(self)); s="sover" if (ag is not None and getattr(ag,"_sover",False)) else "vaken"
        PA[("body.step",s)]+=time.perf_counter()-t; PN[("body.step",s)]+=1
    return r
pop.agents[0].body.__class__.step=bstep
_tot=[0.0]; dagt=0
for k in range(dagar*24):
    if k==30*24: MATA[0]=True
    owner={id(q.body):q for q in pop.agents}
    t=time.perf_counter(); pop.step()
    if MATA[0]: _tot[0]+=time.perf_counter()-t; dagt+=1
d=dagt/24
print(f"tick {dagt}, {1000*_tot[0]/d:.0f} ms per dygn, djur i medel {sum(PN[k] for k in PN if k[0]=='body.step')/dagt:.1f}")
for n,v in sorted(T.items(),key=lambda x:-x[1]): print(f"  {n:28s} {1000*v/d:7.1f} ms/dygn  {100*v/_tot[0]:5.1f} %")
print("per djur och tick:")
for lab in ("build_inputs","plan_actions","execute_action_plan","body.step"):
    for s in ("vaken","sover"):
        if PN[(lab,s)]: print(f"  {lab:20s} {s:5s} {1e3*PA[(lab,s)]/PN[(lab,s)]:.3f} ms × {PN[(lab,s)]/dagt:.1f}/tick = {1000*PA[(lab,s)]/d:.0f} ms/dygn")
