"""
Fröbanken (P13 F2 och G1, docs/vaxternas-livscykel.md 4.1; designen i 10.13).

Inget frö räknas för sig. Banken är täta arrayer per cell, kull och plats:

| array | form | innehåll |
|---|---|---|
| `n` | cell × kull × S | antal frön per genotypplats |
| `mor` | cell × kull × S | rad i modertabellen, −1 för en tom plats |
| `f` | cell × kull × S | andelen av platsens frön som redan grott (F_förra) |
| `m` | cell × kull × S | platsens frömassa, kg |
| `theta` | cell × kull × K_ψ | groningens progress för varje tröskel ψ_k |
| `mognad` | cell × kull | efterkantsmognadens termiska tid, °C·dygn |

**Kullarna** (beslut 7): tolv månadsklasser i en ring för det första året,
sedan årsklasserna 1–2, 2–3 och 3+ år. Varje månadsskifte slås den ringklass
som är tolv månader gammal ihop med årsklass 1–2 och töms; varje årsskifte
flyttas årsklasserna ett steg. Ihopslagningen väger progress och mognad med
fröantalen, vilket är en approximation för frön äldre än ett år.

**Platserna** (S, beslut 3b): ett paket som landar tar en ledig plats. Är
platserna fulla väljs en plats j slumpvis, och paketet tar den med
sannolikheten `n_nytt / (n_j + n_nytt)`. Antalet läggs till platsen. En
slumpvis vald plats är då en slumpvis vald fröets genotyp, i väntevärde
exakt.

**Sammanslagningen: vinnaren efter massa (regel D).** Platsen bär sin
frömassa `m`, och ett frö i den väger `m / n`. När ett paket slås ihop med
en full plats tar platsen paketets genotyp med sannolikheten
`m_nytt / (m_gammal + m_nytt)`, och antalet räknas om ur massan:
`x = M / vinnarens frömassa`, `n = golv(x) + Bernoulli(x − golv(x))`.
Då är E[n] = Σ nᵢ per genotyp, eftersom P(i) · M / mᵢ = nᵢ, och massan är
exakt. Fröets massa `M / n` avviker från genotypens med högst 1/n åt båda
hållen. Blir `n` noll går massan till förna i cellen (`forna`).

Härledningen är vår egen, ur villkoret för väntevärdesriktig viktning
(Douc m.fl. 2005 ekv. 3, refs/inkommande/douc-2005.pdf) och samma princip
som superdropparnas koalescens (Shima m.fl. 2009 ekv. 20,
refs/inkommande/shima-2009.pdf). Prövad syntetiskt i
`runs/p13-f2/sammanslagning.py`: etablerade per genotyp 0,99–1,01 av
okomprimerat. Två regler är prövade och förkastade
(rapporter/2026-12-07-frobankens-sammanslagning.md):
- Vinnaren efter antal med platsens medelmassa gav små frön de stora frönas
  förråd. Frömassans median föll från 55 till 17 g på 40 år.
- Vinnaren efter antal med vinnarens massa bevarar massan bara i väntevärde.

Andelen grodda `f` vägs med antalen och läses med vinnarens Ψb50; det är
ungefärligt och inte mätt.

**Modertabellen.** En rad per moder med frön i banken: en kopia av hennes
gener och de tal som fröna bär. Raden kopieras eftersom moderns plats kan
återanvändas (princip 5) och modern kan dö medan fröna ligger kvar. Raden
frigörs när ingen plats pekar på den.

**Ägarskap.** Banken skrivs bara av florapasset. Världen äger groningens
summor (`World.groning_summa`, `World.mognad_summa`); banken läser
skillnaden mot sina egna förra värden.

**Talen** (beslut 8, floran 10.13, groningens tal):
- θHT = 40 MPa·°C·dygn och σ = 0,3 MPa: *Bromus tectorum*, Meyer & Allen 2009
  tabell 1 (refs/inkommande/meyer-2009.pdf; θHT 22–52, σ 0,31–0,60).
- Dvalan vid fröfallet δ0 = 1,0 MPa: samma tabell, Ψb50 från omkring 0 vid
  skörden till −1,1–−1,2 som moget.
- Mognadens takt 0,006 MPa per °C·vecka över T_L: Meyer & Allen tabell 2
  (0,0052–0,0064). Mognaden räknas på bara temperaturen; ytskiktet når inte
  de torra värden (−400 till −150 MPa) som Bair m.fl. 2006 mätte på.
- Dvalan under bladverk, k: 0 tills en källa är läst (beslut 4).
"""
from __future__ import annotations

import math

import numpy as np

from flora_growth import _njit
from phenotype import flora_grobas_cols, frobank_overlevnad_ar

# Groningens tal (se modulens text).
THETA_HT = 40.0                 # MPa·°C·dygn
SIGMA_PSIB = 0.3                # MPa
DELTA0 = 1.0                    # MPa
DLR_PER_GRADDYGN = 0.006 / 7.0  # MPa per °C·dygn

# Kullarna: tolv månader i en ring och tre årsklasser.
N_RING = 12
KULL_AR1 = 12
KULL_AR2 = 13
KULL_AR3 = 14
N_KULL = 15


@_njit(cache=True, nogil=True)
def _lagg_plats(n, mor, f, m, r_fro, forna, c, k, n_ny, rad, f_ny, m_ny, u1, u2, u3):
    """
    Ett paket (eller en plats ur en annan kull) in i cell `c`, kull `k`.
    Full plats: vinnaren efter massa, antalet stokastiskt avrundat ur
    massan (regel D i modulens docstring).
    """
    S = n.shape[2]
    fri = -1
    for s in range(S):
        if n[c, k, s] > 0 and mor[c, k, s] == rad:
            tot = n[c, k, s] + n_ny
            f[c, k, s] = (f[c, k, s] * n[c, k, s] + f_ny * n_ny) / tot
            n[c, k, s] = tot
            m[c, k, s] += m_ny
            return
        if n[c, k, s] == 0 and fri < 0:
            fri = s
    if fri >= 0:
        n[c, k, fri] = n_ny
        mor[c, k, fri] = rad
        f[c, k, fri] = f_ny
        m[c, k, fri] = m_ny
        return
    j = int(u1 * S)
    if j >= S:
        j = S - 1
    M = m[c, k, j] + m_ny
    if u2 * M < m_ny:
        mor[c, k, j] = rad
    f[c, k, j] = (f[c, k, j] * n[c, k, j] + f_ny * n_ny) / (n[c, k, j] + n_ny)
    x = M / r_fro[mor[c, k, j]]
    nn = int(math.floor(x))
    if u3 < x - nn:
        nn += 1
    if nn == 0:
        forna[c] += M
        n[c, k, j] = 0
        mor[c, k, j] = -1
        f[c, k, j] = 0.0
        m[c, k, j] = 0.0
        return
    n[c, k, j] = nn
    m[c, k, j] = M


@_njit(cache=True, nogil=True)
def lagg_in_paket(n, mor, f, m, r_fro, forna, celler, antal, rader, massa, k, U1, U2, U3):
    """Paketen från spridningen in i kull `k`, i paketens ordning."""
    for i in range(celler.shape[0]):
        if antal[i] > 0:
            _lagg_plats(n, mor, f, m, r_fro, forna, celler[i], k, antal[i], rader[i],
                        np.float32(0.0), massa[i], U1[i], U2[i], U3[i])


@_njit(cache=True, nogil=True)
def sla_ihop_kull(n, mor, f, m, r_fro, forna, theta, mognad, src, dst, U1, U2, U3):
    """
    Kull `src` in i kull `dst` i varje cell, och `src` töms. Progress och
    mognad vägs med fröantalen. `U1`, `U2`, `U3` har formen (celler, S).
    """
    nc = n.shape[0]
    S = n.shape[2]
    K = theta.shape[2]
    for c in range(nc):
        Ns = 0
        for s in range(S):
            Ns += n[c, src, s]
        if Ns == 0:
            for q in range(K):
                theta[c, src, q] = 0.0
            mognad[c, src] = 0.0
            continue
        Nd = 0
        for s in range(S):
            Nd += n[c, dst, s]
        if Nd == 0:
            for q in range(K):
                theta[c, dst, q] = theta[c, src, q]
            mognad[c, dst] = mognad[c, src]
        else:
            w = Ns / (Ns + Nd)
            for q in range(K):
                theta[c, dst, q] = theta[c, dst, q] * (1.0 - w) + theta[c, src, q] * w
            mognad[c, dst] = mognad[c, dst] * (1.0 - w) + mognad[c, src] * w
        for s in range(S):
            if n[c, src, s] > 0:
                _lagg_plats(n, mor, f, m, r_fro, forna, c, dst, n[c, src, s],
                            mor[c, src, s], f[c, src, s], m[c, src, s],
                            U1[c, s], U2[c, s], U3[c, s])
            n[c, src, s] = 0
            m[c, src, s] = 0.0
            mor[c, src, s] = -1
            f[c, src, s] = 0.0
        for q in range(K):
            theta[c, src, q] = 0.0
        mognad[c, src] = 0.0


@_njit(cache=True, nogil=True)
def progress_och_troskel(theta, mognad, ck_c, ck_k, d_theta, d_tt, psi_k,
                         delta0, dlr, k_skugga, tackning, theta_ht):
    """
    Veckans progress för de kullar som har frön, och tröskeln ψ* per kull.

    Dvalan `δ = max(0, δ0 − DLR · mognad) + k · täckning` flyttar fröets
    verkliga tröskel till Ψb + δ, så veckans tillskott för tröskeln ψ_k är
    världens tillskott vid ψ_k + δ, linjärt interpolerat i rutnätet. Ovanför
    rutnätets översta punkt går tillskottet linjärt mot noll vid ψ = 0.

    ψ* är den högsta tröskeln där `theta ≥ θHT`, interpolerad mellan
    rutnätets punkter; frön med Ψb ≤ ψ* har grott. Når ingen punkt θHT är
    ψ* = −∞ (returneras som −1e9).
    """
    m = ck_c.shape[0]
    K = psi_k.shape[0]
    topp = psi_k[0]
    steg = psi_k[0] - psi_k[1]
    ut = np.empty(m, np.float64)
    for i in range(m):
        c = ck_c[i]
        k = ck_k[i]
        mognad[c, k] += d_tt[c]
        d = delta0 - dlr * mognad[c, k]
        if d < 0.0:
            d = 0.0
        d += k_skugga * tackning[c]
        for q in range(K):
            x = psi_k[q] + d
            if x >= 0.0:
                v = 0.0
            elif x > topp:
                v = d_theta[0, c] * (x / topp)
            else:
                pos = (topp - x) / steg
                j = int(pos)
                if j >= K - 1:
                    v = d_theta[K - 1, c]
                else:
                    fr = pos - j
                    v = d_theta[j, c] + fr * (d_theta[j + 1, c] - d_theta[j, c])
            theta[c, k, q] += v
        # ψ*: theta växer när ψ sjunker.
        if theta[c, k, 0] >= theta_ht:
            ut[i] = topp
        else:
            ps = -1.0e9
            for q in range(1, K):
                if theta[c, k, q] >= theta_ht:
                    a = theta[c, k, q - 1]
                    b = theta[c, k, q]
                    ps = psi_k[q - 1] + (theta_ht - a) / (b - a) * (psi_k[q] - psi_k[q - 1])
                    break
            ut[i] = ps
    return ut


@_njit(cache=True, nogil=True)
def andel_grodda(psi_stjarna, psib50, sigma):
    """`F = Φ((ψ* − Ψb50)/σ)` per plats, med `math.erf`."""
    m = psi_stjarna.shape[0]
    ut = np.empty(m, np.float64)
    r2 = math.sqrt(2.0)
    for i in range(m):
        z = (psi_stjarna[i] - psib50[i]) / sigma
        ut[i] = 0.5 * (1.0 + math.erf(z / r2))
    return ut


class Frobank:
    """Fröbanken; se modulens text."""

    def __init__(self, n_celler: int, S: int, n_traits: int, psi_k: np.ndarray,
                 t_manader: float, store_kapacitet: int, naring_per_kg: float):
        self.S = int(S)
        self.psi_k = np.ascontiguousarray(psi_k, dtype=np.float64)
        self.K = int(self.psi_k.shape[0])
        nc = int(n_celler)
        self.n_celler = nc
        # int32: vid 1024² är det en miljon celler, och räknarna och indexen
        # tar då 8 byte per plats och kull i stället för 16.
        self.n = np.zeros((nc, N_KULL, self.S), dtype=np.int32)
        self.mor = np.full((nc, N_KULL, self.S), -1, dtype=np.int32)
        self.f = np.zeros((nc, N_KULL, self.S), dtype=np.float32)
        self.m = np.zeros((nc, N_KULL, self.S), dtype=np.float64)
        # Massa ur platser som avrundades till noll frön; töms som förna i
        # nästa vecka (`vecka`).
        self.forna = np.zeros(nc, dtype=np.float64)
        self.naring_per_kg = float(naring_per_kg)
        self.theta = np.zeros((nc, N_KULL, self.K), dtype=np.float32)
        self.mognad = np.zeros((nc, N_KULL), dtype=np.float32)
        # Dvalan under bladverk, MPa per enhet bladtäckning (beslut 4).
        self.k_skugga = 0.0
        self.manad = int(math.floor(float(t_manader)))
        self._theta_forra: np.ndarray | None = None
        self._tt_forra: np.ndarray | None = None
        # Modertabellen.
        cap = 1024
        self.r_traits = np.zeros((cap, int(n_traits)), dtype=np.float32)
        self.r_fro = np.zeros(cap, dtype=np.float64)       # moderns frömassa, kg
        self.r_app = np.zeros(cap, dtype=np.float64)       # vingandel
        self.r_psib = np.zeros(cap, dtype=np.float64)      # Ψb50, MPa
        self.r_s_ar = np.zeros(cap, dtype=np.float64)      # årlig överlevnad
        self.r_fodd = np.zeros(cap, dtype=np.float64)      # moderns födelse, månader
        self.r_id = np.full(cap, -1, dtype=np.int64)       # moderns organism-id
        self.r_fri = np.ones(cap, dtype=np.bool_)
        self.rad_av_slot = np.full(int(store_kapacitet), -1, dtype=np.int64)
        # Senaste veckans tal, för rapporten.
        self.senast = dict(doda=0, grodda=0, etablerade=0, in_fro=0)

    # ---- modertabellen ---------------------------------------------------

    def _vaxa_rader(self, behov: int) -> None:
        cap = self.r_fri.shape[0]
        if behov <= cap:
            return
        ny = max(behov, 2 * cap)
        for namn in ("r_fro", "r_app", "r_psib", "r_s_ar", "r_fodd"):
            a = getattr(self, namn)
            b = np.zeros(ny, dtype=a.dtype)
            b[:cap] = a
            setattr(self, namn, b)
        t = np.zeros((ny, self.r_traits.shape[1]), dtype=np.float32)
        t[:cap] = self.r_traits
        self.r_traits = t
        i = np.full(ny, -1, dtype=np.int64)
        i[:cap] = self.r_id
        self.r_id = i
        fr = np.ones(ny, dtype=np.bool_)
        fr[:cap] = self.r_fri
        self.r_fri = fr

    def rader(self, store, modrar: np.ndarray, t_manader: float) -> np.ndarray:
        """Raden per moder (slotindex `modrar`); nya rader skapas vid behov."""
        modrar = np.asarray(modrar, dtype=np.int64)
        cap_s = int(store.id.shape[0])
        if self.rad_av_slot.shape[0] < cap_s:
            a = np.full(cap_s, -1, dtype=np.int64)
            a[: self.rad_av_slot.shape[0]] = self.rad_av_slot
            self.rad_av_slot = a
        r = self.rad_av_slot[modrar]
        rc = np.maximum(r, 0)
        ok = (r >= 0) & ~self.r_fri[rc] & (self.r_id[rc] == store.id[modrar])
        nya = modrar[~ok]
        if nya.size:
            fria = np.flatnonzero(self.r_fri)
            if fria.size < nya.size:
                gammal = self.r_fri.shape[0]
                self._vaxa_rader(gammal + nya.size - fria.size)
                fria = np.flatnonzero(self.r_fri)
            rr = fria[: nya.size]
            tr = store.traits[nya, :]
            fro = np.maximum(1e-9, store.flora_seed_mass[nya].astype(np.float64))
            app = store.flora_apparatus[nya].astype(np.float64)
            self.r_traits[rr] = tr
            self.r_fro[rr] = fro
            self.r_app[rr] = app
            self.r_psib[rr] = flora_grobas_cols(tr)
            self.r_s_ar[rr] = frobank_overlevnad_ar(app, fro)
            self.r_fodd[rr] = float(t_manader) - store.age[nya].astype(np.float64)
            self.r_id[rr] = store.id[nya]
            self.r_fri[rr] = False
            self.rad_av_slot[nya] = rr
            r = self.rad_av_slot[modrar]
        return r

    def _stada_rader(self) -> None:
        """Rader som ingen plats pekar på frigörs."""
        m = self.mor[self.mor >= 0]
        ref = np.bincount(m, minlength=self.r_fri.shape[0])
        self.r_fri |= ref[: self.r_fri.shape[0]] == 0

    # ---- kullarna ---------------------------------------------------------

    def _rotera(self, t_manader: float, rng) -> None:
        M = int(math.floor(float(t_manader)))
        while self.manad < M:
            self.manad += 1
            if self.manad % 12 == 0:
                self._sla_ihop(KULL_AR2, KULL_AR3, rng)
                self._sla_ihop(KULL_AR1, KULL_AR2, rng)
            self._sla_ihop(self.manad % N_RING, KULL_AR1, rng)
            self._stada_rader()

    def _sla_ihop(self, src: int, dst: int, rng) -> None:
        U1 = rng.random((self.n_celler, self.S))
        U2 = rng.random((self.n_celler, self.S))
        U3 = rng.random((self.n_celler, self.S))
        sla_ihop_kull(self.n, self.mor, self.f, self.m, self.r_fro, self.forna,
                      self.theta, self.mognad, int(src), int(dst), U1, U2, U3)

    # ---- veckan -------------------------------------------------------------

    def lagg_in(self, celler, antal, rader, massa, rng) -> None:
        """Spridningens paket in i månadens kull; `massa` är paketets kg."""
        m = int(np.asarray(celler).shape[0])
        if m == 0:
            return
        U1 = rng.random(m)
        U2 = rng.random(m)
        U3 = rng.random(m)
        lagg_in_paket(self.n, self.mor, self.f, self.m, self.r_fro, self.forna,
                      np.ascontiguousarray(celler, dtype=np.int64),
                      np.ascontiguousarray(antal, dtype=np.int64),
                      np.ascontiguousarray(rader, dtype=np.int32),
                      np.ascontiguousarray(massa, dtype=np.float64),
                      int(self.manad % N_RING), U1, U2, U3)
        self.senast["in_fro"] = int(np.sum(antal))

    def vecka(self, world, dt_manader: float, rng):
        """
        Veckans steg: kullarnas ålder, progressen, dödligheten och groningen.

        Returnerar `(doda_cell, doda_massa, grodda_cell, grodda_antal,
        grodda_rad, grodda_fromassa)`: de döda frönas massa per plats, och de
        grodda per plats med sin moders rad och frömassan per frö (platsens
        medel). De döda bär också massan ur platser som sammanslagningen
        avrundade till noll frön (`forna`).
        """
        self._rotera(float(world.t), rng)
        fc = np.flatnonzero(self.forna > 0.0)
        fm = self.forna[fc].copy()
        self.forna[fc] = 0.0
        if self._theta_forra is None:
            self._theta_forra = world.groning_summa.copy()
            self._tt_forra = world.mognad_summa.copy()
        d_theta = world.groning_summa - self._theta_forra
        d_tt = world.mognad_summa - self._tt_forra
        self._theta_forra[...] = world.groning_summa
        self._tt_forra[...] = world.mognad_summa

        S = self.S
        Nck = self.n.sum(axis=2).reshape(-1)
        ck = np.flatnonzero(Nck)
        tom = (fc.astype(np.int64), fm, np.zeros(0, np.int64),
               np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
        if ck.size == 0:
            self.senast.update(doda=0, grodda=0)
            return tom
        ck_c = ck // N_KULL
        ck_k = ck % N_KULL
        psi_st = progress_och_troskel(
            self.theta, self.mognad, ck_c, ck_k, d_theta, d_tt, self.psi_k,
            DELTA0, DLR_PER_GRADDYGN, float(self.k_skugga),
            np.asarray(world.bladtackning, dtype=np.float64), THETA_HT)

        nflat = self.n.reshape(-1)
        mflat = self.mor.reshape(-1)
        fflat = self.f.reshape(-1)
        kgflat = self.m.reshape(-1)
        idx = (ck[:, None] * S + np.arange(S)[None, :]).reshape(-1)
        upptagen = nflat[idx] > 0
        idx = idx[upptagen]
        ps = np.repeat(psi_st, S)[upptagen]
        nn = nflat[idx].astype(np.int64)
        rad = mflat[idx].astype(np.int64)

        # Dödligheten: årets överlevnad omräknad till passets längd.
        s_p = self.r_s_ar[rad] ** (float(dt_manader) / 12.0)
        doda = rng.binomial(nn, 1.0 - s_p)
        kvar = nn - doda

        # Groningen: andelen av platsens frön med Ψb ≤ ψ*.
        F = andel_grodda(ps, self.r_psib[rad], SIGMA_PSIB)
        fp = fflat[idx].astype(np.float64)
        pg = np.where(fp < 1.0, (F - fp) / np.maximum(1e-12, 1.0 - fp), 0.0)
        pg = np.clip(pg, 0.0, 1.0)
        grodda = rng.binomial(kvar, pg)
        # Massan per frö är platsens medel; den döda och den grodda massan
        # dras ur platsen, och den tömda platsen behåller ingen rest.
        kg = kgflat[idx]
        per_fro = kg / np.maximum(1, nn)
        nflat[idx] = kvar - grodda
        fflat[idx] = np.maximum(fp, F).astype(np.float32)
        kgflat[idx] = kg - (doda + grodda) * per_fro
        tomma = idx[nflat[idx] == 0]
        mflat[tomma] = -1
        fflat[tomma] = 0.0
        kgflat[tomma] = 0.0

        cell = idx // (N_KULL * S)
        d = doda > 0
        g = grodda > 0
        self.senast.update(doda=int(doda.sum()), grodda=int(grodda.sum()))
        return (np.concatenate([cell[d], fc]), np.concatenate([doda[d] * per_fro[d], fm]),
                cell[g], grodda[g], rad[g], per_fro[g])

    # ---- budgeten -------------------------------------------------------------

    def fron(self) -> int:
        return int(self.n.sum())

    def massa(self) -> float:
        return float(np.sum(self.m, dtype=np.float64) + np.sum(self.forna))

    def naring(self) -> float:
        """Kväve i banken, kg: frönas massa gånger fröets näringshalt."""
        return self.massa() * self.naring_per_kg
