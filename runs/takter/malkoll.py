"""Hur ofta byter budgetens mål? Löplängder (timmar) för samma `_mal` under födosök/svält."""
import sys,os,collections
R=os.environ.get("REPO","/home/joc/code/nep-process"); sys.path.insert(0,R); os.chdir(R)
seed=int(sys.argv[1]); dagar=int(sys.argv[2]); scen=sys.argv[3] if len(sys.argv)>3 else "scenarios/oppen6.yaml"
sys.argv=["x","--scenario",scen,"--ticks","1","--seed",str(seed),"--quiet"]
import numpy as np, run_headless as rh
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,seed)
prev={}; lopp=collections.defaultdict(int); L={"()":[], "mål":[]}; byte=collections.Counter(); n=0
for t in range(24*dagar):
    pop.step()
    if t<24*10: continue
    for q in pop.agents:
        m=getattr(q,"_mal",None); i=q.id
        if m is None:
            if i in prev: L["()" if prev[i]==() else "mål"].append(lopp.pop(i,0)); prev.pop(i)
            continue
        n+=1
        if i in prev and prev[i]==m: lopp[i]+=1
        else:
            if i in prev:
                L["()" if prev[i]==() else "mål"].append(lopp.pop(i,0)); byte[("()" if prev[i]==() else "mål")+"→"+("()" if m==() else "mål")]+=1
            prev[i]=m; lopp[i]=1
for k,v in L.items():
    v=np.array(v); print(f"frö {seed} {k}: {v.size} löp, timmar p25 {np.percentile(v,25):.0f} p50 {np.median(v):.0f} p75 {np.percentile(v,75):.0f} medel {v.mean():.1f}")
print(f"frö {seed}: djurtimmar med mål {n}, byten {dict(byte)}")
