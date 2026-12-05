"""Kostnaden i plan_actions per del, för vilande och vakna djur."""
import sys,os,time,collections
R=os.environ.get("REPO","/home/joc/code/nep-process"); sys.path.insert(0,R); os.chdir(R)
sys.argv=["x","--scenario","scenarios/oppen6-256.yaml","--ticks","1","--seed","2","--quiet"]
import run_headless as rh, agent as AG, styrning
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,2)
T=collections.defaultdict(float); N=collections.Counter(); MATA=[False]; DJUP=[0]
def wrap(cls,name):
    f=getattr(cls,name)
    def g(self,*x,**k):
        DJUP[0]+=1; t=time.perf_counter(); r=f(self,*x,**k); dt=time.perf_counter()-t; DJUP[0]-=1
        if MATA[0] and hasattr(self,"_vilar"):
            c="vilar" if self._vilar else "vaken"; T[(name,c)]+=dt; N[(name,c)]+=1
        return r
    setattr(cls,name,g)
for n in ("plan_actions","_decode_action_outputs","_split_recurrent_output","_resolve_detected_agent","_evaluate_local_agent_drives",
          "_hort_anspravk","_flock_minne","_samla_anspravk","_flock_anspravk","_sallskap_anspravk","_valj_anspravk","_kostnad_vag"):
    wrap(AG.Agent,n)
for _ in range(24*15): pop.step()
MATA[0]=True
for _ in range(24*8): pop.step()
nv=N[("plan_actions","vilar")]; nw=N[("plan_actions","vaken")]
print(f"plan_actions: vilar {nv/192:.1f} per tick, vaken {nw/192:.1f}")
for n in sorted({k[0] for k in T}, key=lambda n:-T[(n,"vilar")]):
    print(f"  {n:30s} vilar {1e6*T[(n,'vilar')]/max(1,nv):6.1f} µs/djurtick   vaken {1e6*T[(n,'vaken')]/max(1,nw):6.1f}")
