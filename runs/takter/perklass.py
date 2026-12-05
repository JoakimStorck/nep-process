"""Kostnad per djur och tick för beslut, rörelse och kropp, per tillstånd."""
import sys,os,time,collections
R=os.environ.get("REPO","/home/joc/code/nep-process"); sys.path.insert(0,R); os.chdir(R)
sys.argv=["x","--scenario","scenarios/oppen6-256.yaml","--ticks","1","--seed","2","--quiet"]
import run_headless as rh, agent as AG
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,2)
B2A={}
T=collections.defaultdict(float); N=collections.Counter(); MATA=[False]
def klass(q):
    if q._sover: return "sover"
    if q._vilar: return "vilar vaken"
    if getattr(q,"_mal",None)==(): return "står och betar"
    return "vaken, annat"
def wrap(name):
    f=getattr(AG.Agent,name)
    def g(self,*x,**k):
        t=time.perf_counter(); r=f(self,*x,**k)
        if MATA[0]:
            c=klass(self); T[(name,c)]+=time.perf_counter()-t; N[(name,c)]+=1
        return r
    setattr(AG.Agent,name,g)
for n in ("plan_actions","execute_action_plan","build_inputs"): wrap(n)
fb=AG.Body.step
def gb(self,*x,**k):
    t=time.perf_counter(); r=fb(self,*x,**k)
    q=B2A.get(id(self))
    if MATA[0] and q is not None:
        c=klass(q); T[("step",c)]+=time.perf_counter()-t; N[("step",c)]+=1
    return r
AG.Body.step=gb
for _ in range(24*15): pop.step()
MATA[0]=True
for _ in range(24*10):
    B2A.clear(); B2A.update({id(q.body): q for q in pop.agents}); pop.step()
kl=["sover","vilar vaken","står och betar","vaken, annat"]
print(f"{'metod':22s}"+"".join(f"{k:>22s}" for k in kl))
for n in ("build_inputs","plan_actions","execute_action_plan","step"):
    print(f"{n:22s}"+"".join(f"{1e6*T[(n,k)]/max(1,N[(n,k)]):12.0f} µs {N[(n,k)]/240:6.1f}" for k in kl))
print("djurtick per tick:", {k: round(N[('step',k)]/240,1) for k in kl})
