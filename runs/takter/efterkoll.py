"""
P12: efterarbetet efter rörelsen i kärnan (0446, `tarm_karna.efter_kernel`)
mot `Agent._efter_rorelsen`, på samma tillstånd.

Före varje prövat steg kopieras populationen. Kopian går steget med
`EFTER_I_KARNA = False`, originalet med kärnan. Efter steget jämförs
bitvis: varje djurs hela rad i faunans tabell (läget, tarmen, kroppens
indata, kroppen), världens detritus och näring, faunans läge i store och
slumpgeneratorn. Originalet går vidare på kärnvägen.

    REPO=<träd> [FLAGGA=BEGARAN_I_KARNA] efterkoll.py SCENARIO FRÖ VARM PROV [VAR]

Med `FLAGGA=BEGARAN_I_KARNA` prövas i stället betets begäran i kärnan
(0448, `tarm_karna.begaran_kernel`) mot `Agent._bete_begaran`.
"""
import copy, gc, os, sys
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
scen, seed, varm, prov = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
var = int(sys.argv[5]) if len(sys.argv) > 5 else 1
sys.argv = ["x", "--scenario", scen, "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np, run_headless as rh, population as P, organism_store as OS, tarm_karna as tk
import fauna_tabell as ft
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)

# Vilken kärna som prövas mot sin referensväg: EFTER_I_KARNA (0446) eller
# BEGARAN_I_KARNA (0448).
FLAGGA = os.environ.get("FLAGGA", "EFTER_I_KARNA")
assert hasattr(P, FLAGGA), FLAGGA
VARLD = ("detritus", "detritus_structure", "detritus_n", "nutrient", "carcass",
         "carcass_n", "carcass_structure")
stat = {"djurtick": 0, "betande": 0, "exkrement": 0, "rest": 0, "gick": 0, "fel": 0}
_ok = tk.efter_kernel


def raknad(T, Pm, rr, speed, e_move, eat, ut, *arg):
    _ok(T, Pm, rr, speed, e_move, eat, ut, *arg)
    SE = arg[-1]
    stat["djurtick"] += rr.shape[0]
    stat["betande"] += int((eat >= 0).sum())
    stat["exkrement"] += int((SE[:, 0] > 0).sum() + (SE[:, 3] > 0).sum())
    stat["rest"] += int((SE[:, 2] != 0).sum() + (SE[:, 5] != 0).sum())
    q = eat[eat >= 0]
    stat["gick"] += int(((ut[q, 4] != 0) & ~(speed[eat >= 0] > 0)).sum())


tk.efter_kernel = raknad


def bild(p):
    d = {"id": [int(a.id) for a in p.agents]}
    d["rader"] = b"".join(a._T[a._rad].tobytes() for a in p.agents)
    for n in VARLD:
        v = getattr(p.world, n, None)
        if isinstance(v, np.ndarray):
            d[n] = v.tobytes()
    st = p.store
    d["pos_x"] = st.pos_x[:st.n].tobytes(); d["pos_y"] = st.pos_y[:st.n].tobytes()
    d["cell_idx"] = st.cell_idx[:st.n].tobytes()
    for namn in ("rng", "_rng"):
        g = getattr(p, namn, None)
        if g is not None and hasattr(g, "bit_generator"):
            d[namn] = repr(g.bit_generator.state)
    return d


for _ in range(varm):
    pop.step()
for t in range(prov):
    ref = copy.deepcopy(pop)
    rakn = copy.copy(OS._organism_id_counter)
    setattr(P, FLAGGA, False); ref.step()
    OS._organism_id_counter = rakn
    setattr(P, FLAGGA, True); pop.step()
    A, B = bild(ref), bild(pop)
    olika = [k for k in A if A[k] != B.get(k)]
    if olika:
        stat["fel"] += 1
        if stat["fel"] <= 5:
            print(f"FEL prov {t}: skiljer i {olika}", flush=True)
            if "rader" in olika and A["id"] == B["id"]:
                for a, b in zip(ref.agents, pop.agents):
                    ra, rb = a._T[a._rad], b._T[b._rad]
                    k = np.flatnonzero(~((ra == rb) | ((ra != ra) & (rb != rb))))
                    if k.size:
                        print("   djur", a.id, "kolumner", k.tolist()[:8],
                              ra[k][:4].tolist(), rb[k][:4].tolist(), flush=True)
                        break
    # Kopian släpps genast: den bär hela världen och floran, och cyklerna i
    # den städas annars inte förrän minnet är fullt (12 GB efter fyra steg i
    # `oppen6-256`).
    del ref, A, B
    gc.collect()
    for _ in range(var - 1):
        pop.step()
print(FLAGGA, end=": ")
print(f"{scen} frö {seed}, {prov} prov från tick {varm}, var {var}:e: " +
      ", ".join(f"{k} {v}" for k, v in stat.items()))
print("SLUT fel", stat["fel"])
