import sys,os,collections
R="/home/joc/code/nep-process"; sys.path.insert(0,R); os.chdir(R)
sys.argv=["x","--scenario","scenarios/oppen6-256.yaml","--ticks","1","--seed","2","--quiet"]
import numpy as np, run_headless as rh, population as PO
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,2)
for _ in range(24*15): pop.step()
C=collections.Counter(); S=collections.Counter(); W=collections.Counter()
orig=PO.Population._step_sense_system
def g(self,ctx):
    al=[q for q in self.agents if q.body.alive]
    for q in al:
        C["djur"]+=1
        if int(q._sense_cd)<=0:
            C["sensar"]+=1
            C["sensar, parningsläge" if self._mating_mode_slot(q.store_slot) else "sensar, annars"]+=1
            if q._sover: C["sensar men sover"]+=1
    return orig(self,ctx)
PO.Population._step_sense_system=g
ob=PO.Population._step_body_system
def h(self,ctx,bb):
    for q in self.agents:
        if not q.body.alive: continue
        if q._sover: W["sover"]+=1; continue
        if q._vilar: W["vilar vaken"]+=1; continue
        v=getattr(q,"_dir_vinnare",""); m=getattr(q,"_mal",None)
        W[("vaken: "+v+(" står (mål ())" if m==() else " mot mål" if m else ""))]+=1
    return ob(self,ctx,bb)
PO.Population._step_body_system=h
for _ in range(24*10): pop.step()
print({k:round(v/240,2) for k,v in C.items()}, "per tick")
tot=sum(W.values())
for k,v in W.most_common(14): print(f"  {k:40s} {100*v/tot:5.1f} %")
