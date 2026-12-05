"""Kärnan för betets uttag mot numpyvägen, anrop för anrop, bit för bit."""
import sys,os
R0="/home/joc/code/nep-process"; sys.path.insert(0,R0); os.chdir(R0)
scen, ticks, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv=["x","--scenario",scen,"--ticks","1","--seed",str(seed),"--quiet"]
import numpy as np, run_headless as rh, population as PO
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,seed)
K=PO.bete_uttag_kernel; N=[0,0,0]
def gammal(cells, store, amt, keep):
    sl=store.slots_in_cells(cells)
    if sl.size==0: return None
    sl=np.asarray(sl,dtype=np.int64); m=store.mass[sl].astype(np.float64,copy=False)
    ok=(store.alive[sl])&(store.kind[sl]==1)&(m>1e-12)
    _rot=store.flora_root_mass[sl].astype(np.float64,copy=False); _st=store.structure[sl].astype(np.float64,copy=False)
    _D0=store.flora_leaf_deficit[sl].astype(np.float64,copy=False)
    _blad=np.maximum(0.0,np.maximum(0.0,m-np.minimum(m,_rot))*(1.0-_st)-_D0)
    ed=_blad-_rot*(keep-1.0); ed=np.where(ok,ed,0.0); np.maximum(ed,0.0,out=ed)
    if not ed.any(): return (sl,m,_st,_D0,None)
    cs=np.cumsum(ed)
    if cs[-1]<=amt: take=ed
    else:
        k=int(np.searchsorted(cs,amt,side="left")); take=ed.copy(); take[k+1:]=0.0; take[k]=amt-(cs[k-1] if k>0 else 0.0)
    return (sl,m,_st,_D0,take)
def g(cells, ic, ist, cslots, alive, kind, mass, root, st, D, amt, keep):
    r=K(cells, ic, ist, cslots, alive, kind, mass, root, st, D, amt, keep)
    o=gammal(cells, pop.store, amt, keep); N[0]+=1
    sl,m,s,D0,take,n=r
    if o is None: assert sl.size==0
    else:
        assert np.array_equal(o[0],sl) and o[1].tobytes()==m.tobytes() and o[2].tobytes()==s.tobytes() and o[3].tobytes()==D0.tobytes()
        if o[4] is None: assert n==0
        else:
            assert n>0 and o[4].tobytes()==take.tobytes(), (o[4],take); N[1]+=1; N[2]+=int((take>0).sum())
    return r
PO.bete_uttag_kernel=g
for _ in range(ticks): pop.step()
print("anrop",N[0],"med uttag",N[1],"plantor betade",N[2],"— alla lika")
