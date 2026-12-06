"""
Hungriga djur med ett mål ur budgeten (natten 6 december): når de målet,
ligger vatten djupare än kroppen på linjen dit, och vad får de? Ingen
ändring i modellen.

    REPO=<träd> malvag.py FRÖ TICK
"""
import sys, os, math
R = os.environ["REPO"]; sys.path.insert(0, R); os.chdir(R)
seed=int(sys.argv[1]); nt=int(sys.argv[2])
sys.argv = ["x", "--scenario", "scenarios/oppen6.yaml", "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np, run_headless as rh, population as popmod, agent as A, phenotype as ph
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)
cur=[None]; rec=[]
om = popmod.Population._step_move_system
fore={}
def mv(self, ctx, db):
    fore.clear()
    for a in self.agents:
        m=getattr(a,"_mal",None)
        if isinstance(m,tuple) and len(m)==2 and float(a.body.hunger())>0.8:
            w=np.asarray(self.world.water); dep=a._body_depth(); blk=False; spar=False
            L=math.hypot(m[0]-a.x,m[1]-a.y); n=max(1,int(L/0.25))
            for q in range(1,n+1):
                c=int(self.grid.cell_of(a.x+(m[0]-a.x)*q/n, a.y+(m[1]-a.y)*q/n))
                if c>=0 and float(w[c])>dep: blk=True; break
            fore[id(a)]=(a.x,a.y,m,blk)
    return om(self, ctx, db)
popmod.Population._step_move_system = mv
of = A.Agent._perform_feeding
def pf(self, world, dt, allow_eat, fart=0.0):
    f=fore.get(id(self))
    if f is not None:
        st=self.utvandrad
        kvar=math.hypot(self.x-f[2][0], self.y-f[2][1])
        gick=math.hypot(self.x-f[0], self.y-f[1])
        mal_d=math.hypot(f[2][0]-f[0], f[2][1]-f[1])
        cur[0]=[allow_eat, kvar, gick, mal_d, fart, None, None, int(pop.grid.cell_of(f[2][0],f[2][1])), int(pop.grid.cell_of(self.x,self.y)), f[3]]
        rec.append(cur[0])
    try: return of(self, world, dt, allow_eat, fart=fart)
    finally: cur[0]=None
A.Agent._perform_feeding = pf
ot = popmod.Population._consume_flora_from_store
def tg(self, x, y, amount, max_radius=1, M_kg=0.0, t_bete_min=0.0):
    g,e = ot(self, x, y, amount, max_radius=max_radius, M_kg=M_kg, t_bete_min=t_bete_min)
    if cur[0] is not None:
        cur[0][5]=(amount,g,t_bete_min)
    return g,e
popmod.Population._consume_flora_from_store = tg
# Kroken ser bara tuggorna djur för djur (0431).
if hasattr(popmod, "BETE_ALLA_I_KARNA"):
    popmod.BETE_ALLA_I_KARNA = False
for _ in range(nt): pop.step()
r=rec; n=len(r); print("gå-tick med hunger>0.8:",n)
if n:
    ae=np.array([x[0] for x in r]); print("allow_eat<=0.2:", np.mean(ae<=0.2).round(3))
    print("kvar till målet (cellbredder) p50/p90:", np.percentile([x[1] for x in r],[50,90]).round(3), " målets avstånd p50:", np.median([x[3] for x in r]).round(2), " gick p50:", np.median([x[2] for x in r]).round(2))
    print("nådde målcellen:", np.mean([x[7]==x[8] for x in r]).round(3), " målcell utanför regionen:", np.mean([x[7]<0 for x in r]).round(3))
    blk=np.array([x[9] for x in r]); stod=np.array([x[2]<1e-9 for x in r])
    print("vatten på linjen:", blk.mean().round(3), " stod still:", stod.mean().round(3), " stod still bland blockerade:", stod[blk].mean().round(3) if blk.any() else None, " stod still bland fria:", stod[~blk].mean().round(3) if (~blk).any() else None)
    ate=[x for x in r if x[5] is not None]; print("anrop till floran:", len(ate), "andel", round(len(ate)/n,3))
    if ate:
        print("fick/vill p50:", np.median([x[5][1]/max(1e-12,x[5][0]) for x in ate]).round(3), " t_bete p50:", np.median([x[5][2] for x in ate]).round(1), " fick=0 andel:", np.mean([x[5][1]<=0 for x in ate]).round(3))
