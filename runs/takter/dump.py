import sys,os
R=sys.argv[1]; sys.path.insert(0,R); os.chdir(R)
scen,ticks,seed,ut=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
sys.argv=["x","--scenario",scen,"--ticks","1","--seed",str(seed),"--quiet"]
import numpy as np, run_headless as rh
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,seed)
for _ in range(ticks): pop.step()
st=pop.store; n=st.n; d={}
for k in ("id","alive","kind","mass","energy","structure","flora_leaf_deficit","flora_root_mass","cell_idx","pos_x","pos_y","flora_cell_mass"):
    v=getattr(st,k); d[k]=v[:n] if v.shape[0]==st.capacity else v
w=pop.world
for k in ("detritus","water"):
    if hasattr(w,k): d["w_"+k]=np.asarray(getattr(w,k))
d["agents"]=np.array([(q.id,q.x,q.y,q.body.M,q.body.E_total()) for q in pop.agents])
np.savez(ut,**d)
