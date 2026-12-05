"""Synepisoder i parningsläge vid timtick: hur länge en artfrände står i synen."""
import sys,os,collections
R="/home/joc/code/nep-process"; sys.path.insert(0,R); os.chdir(R)
seed=int(sys.argv[1]); dagar=int(sys.argv[2])
sys.argv=["x","--scenario","scenarios/oppen6.yaml","--ticks","1","--seed",str(seed),"--quiet"]
import numpy as np, run_headless as rh, agent as AG
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,seed)
SED={}  # id -> (tick, agent_near, hit_id, vilar)
orig=AG.Agent._update_sensing_schedule
def g(self,*,food_near,agent_near,j_agent,m_full):
    if self._mating_mode: SED[self.id]=(agent_near, self._vilar)
    return orig(self,food_near=food_near,agent_near=agent_near,j_agent=j_agent,m_full=m_full)
AG.Agent._update_sensing_schedule=g
lopp=collections.defaultdict(int); EP=[]; ntot=0; nnear=0; nvil=0
for t in range(24*dagar):
    SED.clear(); pop.step()
    for i,(near,vil) in SED.items():
        ntot+=1; nvil+=vil
        if near and not vil: lopp[i]+=1; nnear+=1
        elif lopp.get(i,0)>0: EP.append(lopp.pop(i))
EP=np.array(EP)
print(f"frö {seed}: parningslägespings {ntot}, varav sovande/vilande {nvil}, ser artfrände {nnear}; episoder {EP.size}, längd i timmar p25 {np.percentile(EP,25):.0f} p50 {np.median(EP):.0f} p75 {np.percentile(EP,75):.0f} medel {EP.mean():.1f}; andel episoder =1 h {np.mean(EP==1):.2f}")
