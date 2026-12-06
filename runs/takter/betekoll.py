"""
Betet över alla djur (0431) mot betet djur för djur, på samma tillstånd
(E0-verktyget för betet). Populationen kopieras, och den ena kopian tar
tuggorna djur för djur (`BETE_ALLA_I_KARNA = False`), den andra i kärnan.
För att pröva de sällsynta vägarna störs kopiorna lika före steget:
- kadaver läggs i cellerna där djuren står, och var tredje djur får en
  kost som gör kadavret mer värt än bladen;
- plantorna i var fjärde djurs cell blir små blad utan rot och stam,
  så att tuggan dödar dem.
Efter steget jämförs store, världens fält och djurens tillstånd bitvis.

    REPO=<träd> betekoll.py SCENARIO FRÖ VARM PROV
"""
import copy, os, sys
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, seed, varm, prov = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np, run_headless as rh, population as P
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)
for _ in range(varm):
    pop.step()


def stor(p, rng):
    w = p.world; st = p.store; G = p.grid
    ag = [a for a in p.agents if a.body.alive]
    for i, a in enumerate(ag):
        c = int(G.cell_of(a.x, a.y))
        if c < 0:
            continue
        if i % 2 == 0:
            w._carcass_add(c, float(rng.uniform(0.0, 0.05)), float(rng.uniform(0.0, 0.6)))
        if i % 3 == 0:
            a.pheno = __import__("dataclasses").replace(a.pheno, diet=0.9)
        if i % 4 == 1:
            fl = np.asarray(st.flora_slots_in_cells(np.array([c])), dtype=np.int64)
            fl = fl[st.alive[fl] & (st.kind[fl] == 1)]
            ny = rng.uniform(0.0, 2e-4, size=fl.size).astype(np.float32)
            st.mass[fl] = ny
            st.flora_root_mass[fl] = np.float32(0.0)
            st.structure[fl] = np.float32(0.0)
            st.flora_leaf_deficit[fl] = np.float32(0.0)


def tillstand(p):
    st = p.store; w = p.world; d = {}
    for k in ("mass", "energy", "alive", "flora_leaf_deficit", "flora_cell_mass", "pos_x",
              "pos_y", "cell_idx", "flora_reserve", "flora_dod"):
        d["st." + k] = np.array(getattr(st, k)).copy()
    for k in ("carcass", "carcass_n", "carcass_structure", "_carcass_member", "detritus",
              "detritus_n", "detritus_structure", "nutrient"):
        d["w." + k] = np.array(getattr(w, k)).copy()
    d["w._carcass_dirty"] = np.array([bool(getattr(w, "_carcass_dirty", False))])
    rad = []
    for a in p.agents:
        b = a.body
        rad.append([a.x, a.y, a.heading, a.path_len, a.disp_x, a.disp_y, b.M, b.M_fast,
                    b.M_slow, b.N_pool, float(getattr(a, "_tarm_F", 0.0)),
                    float(getattr(a, "_assim_ratio", 0.0)), float(b.alive)])
    d["djur"] = np.array(rad)
    return d


rng = np.random.default_rng(1)
fel = 0
doda = kad = 0
for t in range(prov):
    s = int(rng.integers(1 << 30))
    p1 = copy.deepcopy(pop); p2 = copy.deepcopy(pop)
    stor(p1, np.random.default_rng(s)); stor(p2, np.random.default_rng(s))
    k0 = float(np.sum(p2.world.carcass))
    P.BETE_ALLA_I_KARNA = False; p1.step()
    n_fl = int(np.sum(p1.store.alive & (p1.store.kind == 1)))
    P.BETE_ALLA_I_KARNA = True; p2.step()
    A = tillstand(p1); B = tillstand(p2)
    olika = [k for k in A if A[k].shape != B[k].shape or
             not np.array_equal(A[k].view(np.uint8) if A[k].dtype != bool else A[k],
                                B[k].view(np.uint8) if B[k].dtype != bool else B[k])]
    n0 = int(np.sum(pop.store.alive & (pop.store.kind == 1)))
    print(f"prov {t}: djur {len(p2.agents)}, kadaver ätet {k0 - float(np.sum(p2.world.carcass)):.4f} kg, "
          f"plantor {n0} -> {n_fl}, olika: {olika}", flush=True)
    fel += len(olika)
    pop.step()
print("SLUT", "fel", fel)
