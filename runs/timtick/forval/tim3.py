"""Timtick mot dygnstick: mått per simulerat dygn. tim.py SCENARIO DYGN FRÖ TICK_PER_DYGN ETIKETT"""
import sys, os, time, collections
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
import numpy as np, run_headless as rh, agent as AG
from scipy.spatial import cKDTree
scen, dagar, seed, tpd, lab = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sys.argv = ["x", "--scenario", scen, "--ticks", str(dagar * tpd), "--seed", str(seed), "--quiet"]
a = rh.parse_args(); rh.apply_scenario(a); pop = rh.build_population(a, seed)
ass = [0.0]
orig = AG.Agent._digest
def dig(self, *x, **k):
    r = orig(self, *x, **k); ass[0] += float(r[0]); return r
AG.Agent._digest = dig
U = 10.0
n_d = []; netto = []; bana = []; hist = []; massa = []
VS = [0, 0, 0, 0]
PROF = [[0, 0] for _ in range(24)]
import world as _W; DYGN_ = float(_W.DYGN)
prev = {}; banlangd = collections.Counter()
t0 = time.perf_counter()
for d in range(dagar):
    start = {int(q.id): (q.x, q.y) for q in pop.agents}
    last = dict(start)
    for k in range(tpd):
        pop.step()
        if d >= 30:
            for q in pop.agents:
                VS[0] += 1; VS[1] += bool(getattr(q, "_vilar", False)); VS[2] += bool(getattr(q, "_sover", False))
                VS[3] += bool(getattr(q, "_vackt", False))
                _h = int(((pop.t - 0.5 * pop.WP.dt) / DYGN_ % 1.0) * 24.0)
                PROF[_h][0] += 1; PROF[_h][1] += bool(getattr(q, "_sover", False))
        if tpd > 1:
            for q in pop.agents:
                i = int(q.id)
                if i in last:
                    banlangd[i] += np.hypot(q.x - last[i][0], q.y - last[i][1]) * U
                last[i] = (q.x, q.y)
    ag = [q for q in pop.agents if q.body.alive]
    n_d.append(len(ag))
    if d >= 30:
        massa.extend(q.body.M_wet() for q in ag)
        for q in ag:
            i = int(q.id)
            if i in start:
                netto.append(np.hypot(q.x - start[i][0], q.y - start[i][1]) * U)
                if tpd > 1: bana.append(banlangd[i])
    banlangd.clear()
    hist.append({int(q.id): (q.x, q.y) for q in ag})
wall = time.perf_counter() - t0
def kvar(lag):
    tot = ok = 0
    for d in range(30, len(hist) - lag):
        h = hist[d]; ids = list(h)
        if len(ids) < 2: continue
        P = np.array([h[i] for i in ids]) * U
        for i, j in cKDTree(P).query_pairs(50.0):
            a_, b_ = ids[i], ids[j]; tot += 1
            h2 = hist[d + lag]
            if a_ in h2 and b_ in h2 and np.hypot(h2[a_][0] - h2[b_][0], h2[a_][1] - h2[b_][1]) * U <= 50.0: ok += 1
    return ok / max(tot, 1)
n_d = np.array(n_d); ad = n_d[30:].sum()
print(f"{lab} frö {seed}: n medel {n_d[30:].mean():.1f} slut {n_d[-1]}, födslar {pop._births_total}, dödsfall {pop._deaths_total}, "
      f"in {pop._n_invandrare}; assimilerat {1000*ass[0]/max(1,n_d.sum()):.1f} g/djurdygn; massa p50 {np.median(massa):.2f} kg; "
      f"netto/dygn p50 {np.median(netto):.0f} m" + (f", bana/dygn p50 {np.median(bana):.0f} m" if bana else "")
      + f"; vilar {VS[1]/max(1,VS[0]):.2f} sover {VS[2]/max(1,VS[0]):.2f} väckt {VS[3]/max(1,VS[0]):.4f}; sover per timme " + " ".join(f"{p[1]/max(1,p[0]):.2f}" for p in PROF) + f"; kvar inom 50 m efter 1/5/10 dygn {kvar(1):.2f} {kvar(5):.2f} {kvar(10):.2f}; {1000*wall/dagar:.0f} ms/dygn")
