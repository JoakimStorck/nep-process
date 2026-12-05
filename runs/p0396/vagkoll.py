"""Kärnan mot numpyvägen för vägkostnaden, anrop för anrop, bit för bit."""
import sys,os,math
R0="/home/joc/code/nep-process"; sys.path.insert(0,R0); os.chdir(R0)
scen, ticks, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv=["x","--scenario",scen,"--ticks","1","--seed",str(seed),"--quiet"]
import numpy as np, run_headless as rh, agent as AG
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,seed)
def gammal(self, baringar):
    n=len(baringar); world=self.world
    ref=self._body_depth(); hind=1.0-float(getattr(self.pheno,"buoyancy",0.0))
    R=float(self.AP.kostnad_rackvidd); np_prov=max(1,int(self.AP.kostnad_prov)); h=float(self.heading)
    _b=np.asarray(baringar,dtype=np.float64)*math.pi+h
    _frak=(np.arange(np_prov,dtype=np.float64)+1.0)/np_prov
    _ca=np.cos(_b)[:,None]; _sa=np.sin(_b)[:,None]
    _xs=float(self.x)+R*_frak[None,:]*_ca; _ys=float(self.y)+R*_frak[None,:]*_sa
    _c=np.asarray(world.grid.cell_of_many_spegel(_xs.ravel(),_ys.ravel()))
    _d=np.asarray(world.water,dtype=np.float64)[_c].reshape(n,np_prov)
    _vat=_d>float(world.WP.submerged_threshold)
    _k=np.minimum(1.0,_d/max(ref,1e-12))*hind*(1.0-0.5*_frak[None,:]); _k=np.where(_vat,_k,0.0)
    return [float(v) for v in np.maximum(_k.max(axis=1),0.0)]
ny=AG.Agent._kostnad_vag; N=[0,0,0]
def g(self,b):
    r=ny(self,b); o=gammal(self,b); N[0]+=1; N[1]+=len(r); N[2]+=sum(1 for v in r if v!=0)
    assert len(r)==len(o) and all(x==y and math.copysign(1,x)==math.copysign(1,y) for x,y in zip(r,o)), (r,o)
    return r
AG.Agent._kostnad_vag=g
for _ in range(ticks): pop.step()
# provpunkter utanför regionen och långt ut: slumpade djurlägen nära randen
G=pop.grid; rng=np.random.default_rng(0); ag=pop.agents[0]; x0,y0=ag.x,ag.y
ext=max(float(np.max(G.cell_center_x)),float(np.max(G.cell_center_y)))
for _ in range(3000):
    ag.x=float(rng.uniform(-0.2*ext,1.2*ext)); ag.y=float(rng.uniform(-0.2*ext,1.2*ext)); ag.heading=float(rng.uniform(-4,4))
    g(ag, list(rng.uniform(-1,1,8)))
ag.x,ag.y=x0,y0
print("anrop",N[0],"bäringar",N[1],"ej noll",N[2],"— alla lika")
