import sys,os,time
R="/home/joc/code/nep-process"; sys.path.insert(0,R); os.chdir(R)
sys.argv=["x","--scenario","scenarios/oppen6-256.yaml","--ticks","1","--seed","2","--quiet"]
import numpy as np, run_headless as rh, organism_store as OS
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,2)
st=pop.store; nd=0; orig=OS.OrganismStore.rebuild_spatial_index
def g(self,with_flora_fields=True):
    global nd
    if not with_flora_fields and self._index_dirty: nd+=1
    return orig(self,with_flora_fields)
OS.OrganismStore.rebuild_spatial_index=g
for _ in range(24*15): pop.step()
nd=0
for _ in range(24*3): pop.step()
print("smutsiga slutbyggen per tick", nd/72, "n", st.n, "levande", int(st.alive[:st.n].sum()), "fauna", int((st.alive[:st.n]&(st.kind[:st.n]==0)).sum()))
def T(f,k=50):
    t=time.perf_counter()
    for _ in range(k): f()
    return 1e3*(time.perf_counter()-t)/k
def full(): st._index_dirty=True; orig(st,False)
n=st.n
print("helt bygge (utan florafält) ms", T(full))
print("  flatnonzero alive", T(lambda: np.flatnonzero(st.alive[:n])))
live=np.flatnonzero(st.alive[:n]); ids=st.id[live].astype(np.int64)
def idpart():
    st._clear_prev_id_entries(); st.id_to_slot_arr[ids]=live.astype(np.int32); st._ids_prev=ids
print("  id-uppslaget", T(idpart))
print("  CSR-kärnan", T(lambda: OS._csr_and_flora_fields(live, st.cell_idx, st.kind, st.mass, st.flora_root_mass, st.structure, st.flora_leaf_deficit, st._csr_cursor, st.cell_slots, st.flora_cell_mass, False)))
fa=np.flatnonzero(st.alive[:n]&(st.kind[:n]==0))
def faun():
    fl=np.flatnonzero(st.alive[:n]&(st.kind[:n]==0)); c=st.cell_idx[fl].astype(np.int64); o=np.argsort(c,kind="stable"); sc=c[o]; ss=fl[o]
    return sc, ss
print("faunans eget index (numpy)", T(faun))
