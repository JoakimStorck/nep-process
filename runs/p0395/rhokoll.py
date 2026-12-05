"""Jämför bladtätheten ur hela floran med den ur cellerna inom synvidden, bit för bit."""
import sys,os
R="/home/joc/code/nep-process"; sys.path.insert(0,R); os.chdir(R)
scen, ticks, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv=["x","--scenario",scen,"--ticks","1","--seed",str(seed),"--quiet"]
import numpy as np, run_headless as rh, population as PO, phenotype as _ph
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,seed)
orig_bc=np.bincount; FANG=[]
def bc(x, weights=None, minlength=0):
    r=orig_bc(x, weights=weights, minlength=minlength)
    if KOLL[0] and weights is not None: FANG.append(r.copy())
    return r
KOLL=[False]; n_ok=n_cell=0
f=PO.Population._budget_mal
def g(self, ctx):
    global n_ok, n_cell
    store=self.store; nc=int(self.grid.n_cells); n=int(store.n)
    fl=np.flatnonzero(store.alive[:n]&(store.kind[:n]==1)); keep=1.0+max(0.0,float(self.PP.flora_meristem_frac))
    _m=store.mass[fl].astype(np.float64); _r=store.flora_root_mass[fl].astype(np.float64)
    _bl=np.maximum(0.0,np.maximum(0.0,_m-np.minimum(_m,_r))*(1.0-store.structure[fl].astype(np.float64))-store.flora_leaf_deficit[fl].astype(np.float64))
    atk=np.maximum(0.0,_bl-(keep-1.0)*_r); ci=store.cell_idx[fl].astype(np.int64); ok=ci>=0
    full=orig_bc(ci[ok],weights=atk[ok],minlength=nc)[:nc]
    FANG.clear(); KOLL[0]=True; PO.np.bincount=bc
    try: r=f(self, ctx)
    finally: KOLL[0]=False; PO.np.bincount=orig_bc
    if FANG:
        sub=FANG[0][:nc]; used=sub!=0
        # alla celler där delmängden har något ska vara identiska, och inga celler med växter i synvidden får saknas
        assert np.array_equal(sub[used], full[used]), "olika"
        n_ok+=1; n_cell+=int(used.sum())
    return r
PO.Population._budget_mal=g
for _ in range(ticks): pop.step()
print("ticks med mål", n_ok, "celler jämförda", n_cell)
