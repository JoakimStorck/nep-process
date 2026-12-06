"""
Vad ser ett hungrigt djur som budgeten låter stå kvar? (natten 6 december)
Per sådant djur och tick: antalet celler utöver den egna som syns och nås
torrskodd, den åtkomliga tätheten i egen cell och den bästa bland de sedda,
och vad den egna cellens tid till mättnad är mot den bästa sedda cellens
färd plus bete. Ingen ändring i modellen.

    REPO=<träd> sikt_vid_svalt.py FRÖ TICK
"""
import sys, os
R = os.environ["REPO"]; sys.path.insert(0, R); os.chdir(R)
seed = int(sys.argv[1]); nt = int(sys.argv[2])
sys.argv = ["x", "--scenario", "scenarios/oppen6.yaml", "--ticks", "1", "--seed", str(seed), "--quiet"]
import numpy as np, run_headless as rh, population as popmod, phenotype as ph
a_ = rh.parse_args(); rh.apply_scenario(a_); pop = rh.build_population(a_, seed)
rec = []
ob = popmod.Population._budget_mal


def bm(self, ctx):
    ob(self, ctx)
    ag = [a for a in self.agents if a.body.alive and getattr(a, "_mal", None) == ()
          and getattr(a, "_sittande", "") in ("födosök", "svält") and float(a.body.hunger()) > 0.8]
    if not ag:
        return
    st = self.store; G = self.grid; nc = int(G.n_cells)
    n = int(st.n)
    fl = np.flatnonzero(st.alive[:n] & (st.kind[:n] == 1))
    keep = 1.0 + max(0.0, float(self.PP.flora_meristem_frac))
    m = st.mass[fl].astype(np.float64); r_ = st.flora_root_mass[fl].astype(np.float64)
    bl = np.maximum(0.0, np.maximum(0.0, m - np.minimum(m, r_)) * (1.0 - st.structure[fl]) - st.flora_leaf_deficit[fl])
    atk = np.maximum(0.0, bl - (keep - 1.0) * r_)
    ci = st.cell_idx[fl].astype(np.int64); ok = ci >= 0
    rho = np.bincount(ci[ok], weights=atk[ok], minlength=nc)[:nc] / ph.LENGTH_UNIT_M ** 2
    for a in ag:
        r = max(1, int(round(float(a.AP.ray_len_front))))
        c0 = np.array([G.cell_of(a.x, a.y)], dtype=np.int64)
        cells = G.cells_within_many(c0, r, spegel=True).astype(np.int64)
        tau = self._genomslapp(cells, self._ogon([a]), r)
        dq, dr, dist, _, _ = self._sector_tables(r, 6)
        syns = popmod._siktlinjens_tal(self.seed, popmod._ogats_kod(np.array([a.x]), np.array([a.y]))[:, None],
                                       np.maximum(cells, 0)) < tau
        nar = self._torr_vag(cells, np.array([a._body_depth()]), r)
        bra = syns[0] & nar[0] & (cells[0] >= 0) & (dist > 0)
        rc = rho[np.clip(cells[0], 0, nc - 1)]
        rec.append((int(bra.sum()), int((syns[0] & (dist > 0)).sum()), float(rc[dist == 0][0]),
                    float(rc[bra].max()) if bra.any() else 0.0, float(rc[(cells[0] >= 0) & (dist > 0)].max())))


popmod.Population._budget_mal = bm
for _ in range(nt):
    pop.step()
R_ = np.array(rec)
print("hungriga stående djurtick:", len(R_))
if len(R_):
    print("sedda och nådda celler utöver egen, p10/p50/p90:", np.percentile(R_[:, 0], [10, 50, 90]))
    print("sedda celler utöver egen (oavsett väg), p50:", np.median(R_[:, 1]), " ingen sedd:", np.mean(R_[:, 1] == 0).round(3))
    print("täthet g/m², egen cell p50:", np.median(R_[:, 2] * 1000).round(2), " bästa sedda och nådda p50:", np.median(R_[:, 3] * 1000).round(2),
          " bästa inom synvidden oavsett sikt p50:", np.median(R_[:, 4] * 1000).round(2))
