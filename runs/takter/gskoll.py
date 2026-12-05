import sys,os
R="/home/joc/code/nep-process"; sys.path.insert(0,R); os.chdir(R)
sys.argv=["x","--scenario","scenarios/oppen6.yaml","--ticks","1","--seed","4","--quiet"]
import numpy as np, run_headless as rh, population as PO
def gamla(self, cells, eyes, r_max):
    import phenotype as _ph
    par, ring, d_m = self._sikt_kedja(r_max)
    n, m = cells.shape
    cc = np.clip(cells, 0, int(self.grid.n_cells) - 1)
    j = np.clip(np.searchsorted(self._SIKT_KANTER, eyes, side="right") - 1, 0, self._SIKT_KANTER.size - 1)
    lad = np.empty((n, m), dtype=np.float64)
    for jj in np.unique(j):
        rows = np.flatnonzero(j == jj); lad[rows] = self._lad_vid(int(jj))[cc[rows]]
    L = float(self.grid.COL_SPACING) * _ph.LENGTH_UNIT_M; k = float(self.WP.light_extinction)
    t_cell = np.exp(-k * lad * L); t_cell[:, ring == 0] = np.exp(-k * lad[:, ring == 0] * 0.5 * L)
    el = self.world.elevation
    elev = np.asarray(el, dtype=np.float64)[cc] * _ph.LENGTH_UNIT_M if np.ndim(el) else np.zeros((n, m))
    e0 = elev[:, 0] + eyes
    with np.errstate(divide="ignore", invalid="ignore"):
        ang = np.where(ring[None, :] > 0, (elev - e0[:, None]) / d_m[None, :], -np.inf)
        mal = np.where(ring[None, :] > 0, (elev + eyes[:, None] - e0[:, None]) / d_m[None, :], np.inf)
    tau = np.ones((n, m)); horis = np.full((n, m), -np.inf)
    for d in range(1, int(ring.max()) + 1):
        ii = np.flatnonzero(ring == d); pp = par[ii]
        tau[:, ii] = tau[:, pp] * t_cell[:, pp]; horis[:, ii] = np.maximum(horis[:, pp], ang[:, pp])
    tau *= (mal >= horis)
    return tau
ny=PO.Population._genomslapp; N=[0,0,0]
def g(self,cells,eyes,r):
    a=ny(self,cells,eyes,r); b=gamla(self,cells,eyes,r); N[0]+=1; N[1]+= a.tobytes()==b.tobytes() and a.shape==b.shape; N[2]+=a.size
    return a
PO.Population._genomslapp=g
a=rh.parse_args(); rh.apply_scenario(a); pop=rh.build_population(a,4)
for _ in range(24*12): pop.step()
print("anrop", N[0], "bitlika", N[1], "celler", N[2])
