"""
Faunans tillstånd i en tabell: en rad per djur, en kolumn per fält
(P12 E5, `docs/varldens-skala.md` 2.5, "Lagringen"; användarens beslut
6 december: lagringen först).

Tabellen `T` är float64, `(rader, NK)`, och **äger** fälten i `KOLUMNER`.
`Agent` och `Body` har dem som egenskaper som läser och skriver sin rad
(`_T`, `_rad`), så all kod som skriver `a.x` eller `b.M` fungerar som
förut. Kroppen delar rad med sitt djur (`knyt_kroppen`). Kärnor läser och skriver kolumnerna direkt, utan insamling.

Raden:
- Ett djur i populationen har en rad i populationens tabell
  (`FaunaTabell.ta`). Raden flyttar aldrig så länge djuret lever där.
- Ett djur utanför populationen, alltså nyskapat och ännu inte infört,
  eller dött och borttaget, har en egen lös rad (`los_rad`). Fälten finns
  därmed alltid, och ett dött djur behåller sina sista värden. Den lösa
  radens nummer är −1 (sista och enda raden i den egna arrayen), så att
  `rader` ser ett djur som inte hör till tabellen.
- Rader återanvänds, som slotarna i store. Raden är inget id: kod som
  följer ett djur över tid använder `Agent.id`.
- Ordningen bland raderna betyder ingenting. Passen går i djurens ordning
  (`Population.agents`) och slår upp raden per djur.

Tabellen växer genom fördubbling. Då byts arrayen, och `ta` pekar om alla
djur som har en rad i den.

Ett fält flyttas hit genom att få ett namn i `KOLUMNER`; `agent.py` gör
egenskapen. Vad flytten kostar Pythons läsare mäts först med
`runs/takter/lasningar.py`: en läsning genom egenskapen tar omkring 50 ns
mot attributets 9.
"""
from __future__ import annotations

from operator import attrgetter

import numpy as np

_RAD = attrgetter("_rad")

# Anspråkens namn som koder (0433, hit i 0436). Plats 0 är "inget anspråk".
# Ett nytt anspråk läggs till här; ett okänt namn ger KeyError.
ANSPRAK_NAMN = ("", "flykt", "svält", "nedkylning", "jakt", "parning",
                "födosök", "termoreglering", "flock", "sällskap")
ANSPRAK_KOD = {n: i for i, n in enumerate(ANSPRAK_NAMN)}

# Kolumnernas slag. Tabellen är float64; slaget säger vad egenskapen på
# djuret ger tillbaka, så att koden som läser fältet får samma typ som när
# det var ett attribut.
TAL = "tal"            # flyttal
BOOL = "bool"          # 0.0 eller 1.0, läst som bool
ANSPRAK = "anspråk"    # kod i ANSPRAK_NAMN, läst som namnet
VALFRITT = "valfritt"  # flyttal eller None; None lagras som NaN
HELTAL = "heltal"      # räknare, läst som int

# Kolumnerna, i ordning: (fältets namn på Agent, slag). Index heter K_<NAMN>.
KOLUMNER = (
    # läget och kursen (0434)
    ("x", TAL), ("y", TAL), ("heading", TAL),
    # beslutens tillstånd (0436)
    ("_vilar", BOOL), ("_sover", BOOL), ("_vackt", BOOL),
    ("_mate_search", BOOL), ("_sittande", ANSPRAK), ("_bunden_namn", ANSPRAK),
    ("_bunden_baring", VALFRITT), ("_bunden_heading", TAL),
    # rörelsens tillstånd (0438)
    ("last_speed", TAL), ("_v_egen", TAL), ("_mv_dir", TAL), ("_mv_sd", TAL),
    ("_mv_step", TAL), ("path_len", TAL), ("disp_x", TAL), ("disp_y", TAL),
    ("_drift_dx", TAL), ("_drift_dy", TAL),
    # tarmens tillstånd (0442)
    ("_tarm_F", TAL), ("_assim_ratio", TAL),
)
(K_X, K_Y, K_HEAD, K_VILAR, K_SOVER, K_VACKT, K_MATE_SEARCH, K_SITTANDE,
 K_BUNDEN_NAMN, K_BUNDEN_BARING, K_BUNDEN_HEADING,
 K_LAST_SPEED, K_V_EGEN, K_MV_DIR, K_MV_SD, K_MV_STEP, K_PATH_LEN, K_DISP_X,
 K_DISP_Y, K_DRIFT_DX, K_DRIFT_DY, K_TARM_F, K_ASSIM) = range(len(KOLUMNER))

# Kroppens tillstånd (0437): fälten på `Body` som kroppens kärna läser och
# skriver, i samma ordning som `kropp_karna.S_NAMN`, så att kärnans
# tillståndsmatris är ett sammanhängande block av raden. De tre sista läser
# kärnan bara. `Body.alive` och dödsorsaken är inte med: de är inte
# kärnans tillstånd.
KROPPENS = (
    ("M_fast", TAL), ("M_slow", TAL), ("M", TAL), ("D", TAL), ("A", TAL),
    ("W", TAL), ("P", TAL), ("Fg", TAL), ("Tb", TAL), ("N_pool", TAL),
    ("out_nutrient_kg", TAL), ("_slow_mobil_used", TAL), ("_M_peak", TAL),
    ("gest_M", TAL), ("gest_E_J", TAL), ("_i_underskott_last_step", BOOL),
    ("_svalt_andel", TAL), ("_kg_ut_forra", TAL), ("_reserve_cap", TAL),
    ("_M_expected", TAL), ("_D_prev", TAL),
    ("ledger_steps", HELTAL), ("ledger_bad_steps", HELTAL),
    ("ledger_max_abs", TAL), ("ledger_max_rel", TAL),
    ("guard_steps", HELTAL), ("guard_killed", HELTAL),
    ("guard_clamp_steps", HELTAL),
    ("gestating", BOOL), ("gest_M_target", TAL), ("_n_pool_cap_frac", TAL),
)
KB0 = len(KOLUMNER)            # kroppens första kolumn
KB1 = KB0 + len(KROPPENS)      # en förbi den sista

# Planen (0439): det beslutet lämnar till rörelsen, betet och kroppen i
# samma tick. `agent.ActionPlan` är en vy över de här kolumnerna i djurets
# rad. De fem första ligger i samma ordning som beslutskärnans utdata
# (`beslut_karna.U_TURN` … `U_EXPLORE`).
PLANENS = ("turn", "thrust", "allow_move", "allow_eat", "explore_drive",
           "B0", "C0", "Tloc")
KP0 = KB1                      # planens första kolumn
KP1 = KP0 + len(PLANENS)       # en förbi den sista
(K_P_TURN, K_P_THRUST, K_P_ALLOW_MOVE, K_P_ALLOW_EAT, K_P_EXPLORE,
 K_P_B0, K_P_C0, K_P_TLOC) = range(KP0, KP1)

# Målet och sällskapet (0440). Tidsbudgetens mål (`Agent._mal`) är tre
# kolumner: slaget (0 inget mål, 1 står kvar, 2 går mot en punkt) och
# punkten. `K_SOC_SER` är härledd: 1 när sällskapets sektorfält
# (`Agent._soc_sectors`) har någon artfrände i sig. Den skrivs av
# sinnespasset tillsammans med sektorerna och läses av rörelsen.
(K_MAL_TYP, K_MAL_X, K_MAL_Y, K_SOC_SER) = range(KP1, KP1 + 4)
MAL_INGET, MAL_STA, MAL_GA = 0.0, 1.0, 2.0
# Parametrarnas giltighet (0441): 1 när djurets rad i `FaunaTabell.P` är
# räknad ur dess fenotyp och `AP`. Den är 0 för ett djur som just fått sin
# rad (`FaunaTabell.ta`), och `Agent.apply_traits` nollar den. Fenotypen
# och `AP` byts ingen annanstans; den som börjar byta dem på ett levande
# djur ska nolla flaggan (`ogiltiga_parametrar`).
K_PAR_OK = KP1 + 4

# Kroppens indata (0445): det rörelsen, betet och smältningen lämnar till
# kroppens steg i samma tick, i `kropp_karna.I_NAMN`:s ordning (de tretton
# första; temperaturen är planens `Tloc`). `agent.BodyStepInput` är en vy
# över dem i djurets rad.
INDATA = ("speed", "activity", "food_bio_kg", "food_carcass_kg",
          "food_bio_J", "food_carcass_J", "assim_bio_kg", "assim_carcass_kg",
          "assim_bio_J", "assim_carcass_J", "assim_bio_N", "assim_carcass_N",
          "E_move")
KI0 = K_PAR_OK + 1             # indatas första kolumn
KI1 = KI0 + len(INDATA)        # en förbi den sista
# Det sociala läget (0454): det synrundan och beslutet minns om artfränder,
# som anspråken läser. Varje fält var en tupel, en lista eller None på
# djuret; här är det talen i följd och, där fältet kan vara None, en
# kolumn som säger om det finns. `sociala_egenskaper` ger djuret fälten
# tillbaka i sin gamla form.
#   `_cached_agent_hit`  (N, Nu, Nd, slot, id) ur senaste synrundan
#   `_nb_mem`            [x, y, kurs, ålder i tick] eller None
#   `_sallskap`          (kontakt, x, y) eller None
#   `_flock_align`       (x, y) eller None
#   `_hort`              (x, y, id) eller None
#   `_sallskapsbehov`    tal eller None (NaN)
(K_HIT_N, K_HIT_NU, K_HIT_ND, K_HIT_SLOT, K_HIT_ID,
 K_NB_X, K_NB_Y, K_NB_H, K_NB_ALDER, K_NB_FINNS,
 K_SALL_K, K_SALL_X, K_SALL_Y, K_SALL_FINNS,
 K_FA_X, K_FA_Y, K_FA_FINNS,
 K_HORT_X, K_HORT_Y, K_HORT_ID, K_HORT_FINNS,
 K_SBEHOV) = range(KI1, KI1 + 22)
# Sensorernas riktningsfält (0455): födan, kadavren och sektorernas vinklar
# ur djurets senaste synrunda (`Sensors._acc_dir_B`, `_acc_dir_C`,
# `_acc_dir_ang`), högst `SEK_MAX` sektorer. **Härledda**: sensorerna äger
# fälten, och `Agent._skriv_sektorer` skriver av dem hit när synrundan är
# gjord, som `K_SOC_SER`. Längden är 0 för ett fält som saknas och −1 för
# ett som har fler sektorer än platserna; då samlar valet fälten ur djuren
# som förut. Platserna efter längden är noll.
SEK_MAX = 8
K_SEK_NB, K_SEK_NC, K_SEK_NANG = range(KI1 + 22, KI1 + 25)
K_SEK_B = KI1 + 25
K_SEK_C = K_SEK_B + SEK_MAX
K_SEK_ANG = K_SEK_C + SEK_MAX
# Sektorernas summor (0457), räknade en gång per synrunda av sinnespasset,
# som anspråkens kärna läser. **Härledda** ur `Agent._temp_sectors` och
# `Agent._soc_sectors`, samma tal som djuret cachar i `_varme_grad` och
# `_soc_summa`. `K_VG_N` är antalet temperatursektorer (0 utan fält);
# `K_SS_N` antalet sällskapssektorer, −1 när djuret inte har något fält.
(K_VG_N, K_VG_X, K_VG_Y,
 K_SS_N, K_SS_CX, K_SS_CY, K_SS_HX, K_SS_HY) = range(
    K_SEK_ANG + SEK_MAX, K_SEK_ANG + SEK_MAX + 8)
# Sinnenas cache (0459): nedräkningen till nästa synrunda och födans och
# kadavrens signal ur den senaste. Ligger sist, så att kolumnerna före
# behåller sina nummer.
SINNENAS = (("_sense_cd", HELTAL), ("_cached_B0", TAL), ("_cached_C0", TAL))
KS0 = K_SS_HY + 1
(K_SENSE_CD, K_CACHED_B0, K_CACHED_C0) = range(KS0, KS0 + len(SINNENAS))
# Parningsläget (0460): den mjuka grinden och avsvalningen som sinnespasset
# läser ur store, och den realiserade häckningsfasen, som flockens
# dragning skriver och säsongsgrinden läser.
# Rollen (`_bearare`, 0462): bäraren av ungen, satt vid födseln; grannarnas
# parningskanal läser den per kandidat.
PARNINGENS = (("_mating_mode", BOOL), ("_repro_cd_s", TAL),
              ("_breed_phase_real", TAL), ("_bearare", BOOL))
KM0 = KS0 + len(SINNENAS)
(K_MATING_MODE, K_REPRO_CD_S, K_BREED_PHASE, K_BEARARE) = range(
    KM0, KM0 + len(PARNINGENS))
# Flockens klocka (0464): tiden för djurets förra synrunda, None före den
# första (`_flock_t`); flockslingan räknar affinitetens tid ur den.
FLOCKENS = (("_flock_t", VALFRITT),)
KF0 = KM0 + len(PARNINGENS)
(K_FLOCK_T,) = range(KF0, KF0 + len(FLOCKENS))
NK = KF0 + len(FLOCKENS)

# Nätets indata (0459) ligger i en egen matris `FaunaTabell.X`, float32 som
# vektorn nätet får, en rad per djur med samma radnummer som i `T`:
# observationerna (`Agent.OBS_DIM`) och sedan det rekurrenta minnet
# (`h_dim`). Raden är djurets `_cached_x_in`. Två fält som förut var egna
# arrayer är vyer i den: `obs_trace` är platserna 8–15 (sinnena skrev
# alltid spåret dit), och `_h` är platserna efter observationerna (sinnena
# kopierade alltid minnet dit innan raden lämnades till nätet).
X_SPAR0, X_SPAR1 = 8, 16


def ogiltiga_parametrar(a) -> None:
    """Djurets rad i parametermatrisen ska räknas om före nästa pass."""
    a._T[a._rad, K_PAR_OK] = 0.0


def malets_egenskap() -> property:
    """
    `Agent._mal` som förut: None (budgeten styr inte), `()` (står kvar)
    eller `(x, y)`.
    """
    def las(self):
        T = self._T
        r = self._rad
        t = T.item(r, K_MAL_TYP)
        if t == MAL_INGET:
            return None
        if t == MAL_STA:
            return ()
        return (T.item(r, K_MAL_X), T.item(r, K_MAL_Y))

    def skriv(self, v):
        T = self._T
        r = self._rad
        if v is None:
            T[r, K_MAL_TYP] = MAL_INGET
        elif len(v) == 0:
            T[r, K_MAL_TYP] = MAL_STA
        else:
            T[r, K_MAL_TYP] = MAL_GA
            T[r, K_MAL_X] = v[0]
            T[r, K_MAL_Y] = v[1]

    return property(las, skriv)


def egenskap(k: int, slag: str) -> property:
    """Egenskapen som läser och skriver kolumn `k` i objektets rad."""
    if slag == TAL:
        def las(self):
            return self._T.item(self._rad, k)

        def skriv(self, v):
            self._T[self._rad, k] = v
    elif slag == BOOL:
        def las(self):
            return self._T.item(self._rad, k) != 0.0

        def skriv(self, v):
            self._T[self._rad, k] = 1.0 if v else 0.0
    elif slag == HELTAL:
        def las(self):
            return int(self._T.item(self._rad, k))

        def skriv(self, v):
            self._T[self._rad, k] = v
    elif slag == ANSPRAK:
        def las(self):
            return ANSPRAK_NAMN[int(self._T.item(self._rad, k))]

        def skriv(self, v):
            self._T[self._rad, k] = ANSPRAK_KOD[v]
    elif slag == VALFRITT:
        def las(self):
            v = self._T.item(self._rad, k)
            return None if v != v else v

        def skriv(self, v):
            self._T[self._rad, k] = np.nan if v is None else v
    else:
        raise ValueError(slag)
    return property(las, skriv)


# Förval som inte är noll (0442). En dataklass tilldelar inte fält med
# `init=False` i `__init__`; förvalet låg som klassattribut, och det
# ersätts av egenskapen. En ny rad ska därför bära förvalet själv.
# `agent.py` prövar vid import att varje flyttat fält får sitt förval.
FORVAL = {
    K_BUNDEN_BARING: float("nan"),      # None
    K_ASSIM: 0.25,                      # `Agent._assim_ratio`
    K_HIT_SLOT: -1.0,                   # `_cached_agent_hit`: ingen träff
    K_SBEHOV: float("nan"),             # None
    K_SS_N: -1.0,                       # inget sällskapsfält
    K_BREED_PHASE: -1.0,                # `Agent._breed_phase_real`
    K_FLOCK_T: float("nan"),            # `Agent._flock_t`: None
}


def tupelns_egenskap(k0: int, typer: tuple, k_finns: int = -1,
                     som=tuple) -> property:
    """
    Ett fält som är en tupel eller lista av tal: kolumnerna `k0` och
    framåt, lästa med `typer` (float eller int per plats). Med `k_finns`
    kan fältet vara None; kolumnen är då 1 när det finns.
    """
    n = len(typer)
    heltal = tuple(t is int for t in typer)

    def las(self):
        T = self._T
        r = self._rad
        if k_finns >= 0 and T.item(r, k_finns) == 0.0:
            return None
        return som(int(T.item(r, k0 + j)) if heltal[j] else T.item(r, k0 + j)
                   for j in range(n))

    def skriv(self, v):
        T = self._T
        r = self._rad
        if v is None:
            if k_finns < 0:
                raise ValueError("fältet kan inte vara None")
            T[r, k_finns] = 0.0
            return
        if len(v) != n:
            raise ValueError(f"fältet ska ha {n} tal, fick {len(v)}")
        T[r, k0:k0 + n] = v
        if k_finns >= 0:
            T[r, k_finns] = 1.0

    return property(las, skriv)


def sociala_egenskaper() -> dict:
    """Det sociala lägets fält (0454) som egenskaper, namn till egenskap."""
    return {
        "_cached_agent_hit": tupelns_egenskap(K_HIT_N, (float, float, float, int, int)),
        "_nb_mem": tupelns_egenskap(K_NB_X, (float, float, float, int), K_NB_FINNS, list),
        "_sallskap": tupelns_egenskap(K_SALL_K, (float, float, float), K_SALL_FINNS),
        "_flock_align": tupelns_egenskap(K_FA_X, (float, float), K_FA_FINNS),
        "_hort": tupelns_egenskap(K_HORT_X, (float, float, int), K_HORT_FINNS),
        "_sallskapsbehov": egenskap(K_SBEHOV, VALFRITT),
    }


def sinnenas_egenskaper(obs_dim: int) -> dict:
    """
    Nätets indata (0459) som egenskaper: `_cached_x_in`, `obs_trace` och
    `_h` är vyer i djurets rad i `X` (`a._X`, `a._rad`). Att tilldela
    fältet skriver talen i raden.
    """
    def vy(k0, k1):
        def las(self):
            return self._X[self._rad, k0:k1]

        def skriv(self, v):
            self._X[self._rad, k0:k1] = v
        return property(las, skriv)

    return {
        "_cached_x_in": vy(0, None),
        "obs_trace": vy(X_SPAR0, X_SPAR1),
        "_h": vy(obs_dim, None),
    }


def los_x(bredd: int) -> np.ndarray:
    """Nätets indata för ett djur utanför populationen: en rad med nollor."""
    return np.zeros((1, int(bredd)), dtype=np.float32)


def los_rad() -> np.ndarray:
    """En egen rad för ett djur utanför populationen, med fältens förval."""
    rad = np.zeros((1, NK), dtype=np.float64)
    for k, v in FORVAL.items():
        rad[0, k] = v
    return rad


def knyt_kroppen(a) -> None:
    """
    Kroppen delar rad med sitt djur. En nyskapad kropp har en egen lös rad
    med sina startvärden; de förs över till djurets rad, och kroppen pekas
    dit.
    """
    b = a.body
    a._T[a._rad, KB0:KB1] = b._T[b._rad, KB0:KB1]
    b._T = a._T
    b._rad = a._rad


class FaunaTabell:
    def __init__(self, rader: int = 256, npar: int = 0, nx: int = 0) -> None:
        self.T = np.zeros((int(rader), NK), dtype=np.float64)
        # Nätets indata (0459), `nx` = `Agent.OBS_DIM` + `h_dim`, samma för
        # alla djur i populationen.
        self.X = np.zeros((int(rader), int(nx)), dtype=np.float32)
        # Flockens kanter (0463), samma radnummer.
        self.FB = Flockblock(int(rader), FLOCK_BREDD)
        # Parametrarna (0441): det kärnorna läser men aldrig skriver, en rad
        # per djur med samma radnummer som i `T`. Populationen äger
        # kolumnernas betydelse och fyller raden när `K_PAR_OK` är 0.
        self.P = np.zeros((int(rader), int(npar)), dtype=np.float64)
        # Lägsta lediga rad först.
        self.fria = list(range(int(rader) - 1, -1, -1))
        self.agare: list = [None] * int(rader)

    def ta(self, a) -> None:
        """Ge djuret `a` en rad här. Dess värden följer med från den gamla."""
        if not self.fria:
            n = self.T.shape[0]
            T = np.zeros((2 * n, NK), dtype=np.float64)
            T[:n] = self.T
            self.T = T
            P = np.zeros((2 * n, self.P.shape[1]), dtype=np.float64)
            P[:n] = self.P
            self.P = P
            X = np.zeros((2 * n, self.X.shape[1]), dtype=np.float32)
            X[:n] = self.X
            self.X = X
            self.FB = self.FB.langre(2 * n)
            self.fria = list(range(2 * n - 1, n - 1, -1))
            self.agare.extend([None] * n)
            for b in self.agare:
                if b is not None:
                    b._T = T
                    b.body._T = T
                    b._X = X
                    b._FB = self.FB
        if a._X.shape[1] != self.X.shape[1]:
            raise ValueError(f"nätets indata har bredden {a._X.shape[1]}, "
                             f"tabellens {self.X.shape[1]}")
        if a._FB.bredd > self.FB.bredd:
            self.vidga_flock(a._FB.bredd)
        rad = self.fria.pop()
        self.T[rad] = a._T[a._rad]
        self.X[rad] = a._X[a._rad]
        self.FB.kopiera_rad(rad, a._FB, a._rad)
        # Raden i `P` är en annans gamla: parametrarna räknas om.
        self.T[rad, K_PAR_OK] = 0.0
        self.agare[rad] = a
        a._T = self.T
        a._X = self.X
        a._FB = self.FB
        a._ft_agare = self
        a._rad = rad
        a.body._T = self.T
        a.body._rad = rad

    def vidga_flock(self, bredd: int) -> None:
        """Flockens block får `bredd` platser per rad; djuren pekas om."""
        self.FB = self.FB.vidgad(int(bredd))
        for b in self.agare:
            if b is not None:
                b._FB = self.FB

    def rader(self, djur) -> np.ndarray:
        """
        Raderna för `djur`, i deras ordning, för samlad läsning och skrivning
        av kolumner: `T[rader, K_X]`. Alla ska ha sin rad i den här tabellen.
        """
        r = np.fromiter(map(_RAD, djur), dtype=np.intp, count=len(djur))
        if r.size and r.min() < 0:
            raise ValueError("ett djur utan rad i populationens tabell i en samlad läsning")
        return r

    def slapp(self, a) -> None:
        """Djuret `a` lämnar tabellen och tar sina värden med till en lös rad."""
        if a._T is not self.T:
            return
        rad = a._rad
        egen = los_rad()
        egen[0] = self.T[rad]
        egen[0, K_PAR_OK] = 0.0
        a._T = egen
        a._X = self.X[rad].reshape(1, -1).copy()
        a._FB = los_flock(self.FB.bredd)
        a._FB.kopiera_rad(0, self.FB, rad)
        a._ft_agare = None
        a._rad = -1
        a.body._T = egen
        a.body._rad = -1
        self.agare[rad] = None
        self.fria.append(rad)


# ---------------------------------------------------------------------------
# Flockens relation som kanttabell (P12 E4d, 0463)
# ---------------------------------------------------------------------------
#
# `Agent._flock` (kamratens id → affinitet) och `Agent._flock_sett`
# (kamratens id → var den sågs senast och vart den gick, `(x, y, kurs)`)
# var ordböcker per djur. De ligger nu i block med samma radnummer som `T`:
# per rad `FK` platser, var och en en kant till en kamrat. En kant finns i
# `_flock` när `OF > 0` och i `_flock_sett` när `OS > 0`; talet är dess
# plats i ordbokens insättningsordning (en löpande räknare, gemensam för
# alla djur), så att en iteration går i samma ordning som ordboken gjorde.
# Den ordningen bär bitarna: följandet summerar affiniteterna i den, och
# flockens minne sorterar stabilt på affiniteten. En plats är ledig när
# båda är 0. Blocket växer på bredden när en rad behöver fler platser.
#
# `Agent._flock` och `Agent._flock_sett` är vyer (`FlockVy`, `SettVy`) med
# ordbokens metoder, så att koden som läser och skriver dem är oförändrad.

_ORDNING = [0]


def _nasta_ordning() -> int:
    _ORDNING[0] += 1
    return _ORDNING[0]


class Flockblock:
    """Kanterna för `rader` rader med `bredd` platser var."""

    __slots__ = ("ID", "W", "S", "OF", "OS")

    def __init__(self, rader: int, bredd: int) -> None:
        self.ID = np.zeros((rader, bredd), dtype=np.int64)
        self.W = np.zeros((rader, bredd), dtype=np.float64)
        self.S = np.zeros((rader, bredd, 3), dtype=np.float64)
        self.OF = np.zeros((rader, bredd), dtype=np.int64)
        self.OS = np.zeros((rader, bredd), dtype=np.int64)

    @property
    def bredd(self) -> int:
        return self.ID.shape[1]

    def kopiera_rad(self, r: int, fran: "Flockblock", rf: int) -> None:
        """Rad `r` här får raden `rf` ur `fran`; bredden här räcker."""
        k = fran.bredd
        for a in self.__slots__:
            dst = getattr(self, a)
            dst[r] = 0
            dst[r, :k] = getattr(fran, a)[rf]

    def vidgad(self, bredd: int) -> "Flockblock":
        ny = Flockblock(self.ID.shape[0], bredd)
        k = self.bredd
        for a in self.__slots__:
            getattr(ny, a)[:, :k] = getattr(self, a)
        return ny

    def langre(self, rader: int) -> "Flockblock":
        ny = Flockblock(rader, self.bredd)
        n = self.ID.shape[0]
        for a in self.__slots__:
            getattr(ny, a)[:n] = getattr(self, a)
        return ny


FLOCK_BREDD = 8


def los_flock(bredd: int = FLOCK_BREDD) -> Flockblock:
    """Flockens kanter för ett djur utanför populationen: en tom rad."""
    return Flockblock(1, bredd)


def _ledig_plats(a) -> int:
    """
    En ledig plats i djurets rad; blocket vidgas när raden är full. Ett
    djur i populationens tabell vidgar hela tabellens block (`_ft_agare`).
    """
    FB = a._FB
    r = a._rad
    led = np.flatnonzero((FB.OF[r] == 0) & (FB.OS[r] == 0))
    if led.size:
        return int(led[0])
    k = FB.bredd
    tab = getattr(a, "_ft_agare", None)
    if tab is not None and r >= 0 and tab.FB is FB:
        tab.vidga_flock(2 * k)
    else:
        a._FB = FB.vidgad(2 * k)
    return k


class _Vy:
    """Gemensamt för `FlockVy` och `SettVy`: platserna i ordning."""

    __slots__ = ("_a",)
    _ORD = ""

    def __init__(self, a) -> None:
        self._a = a

    # Raden är kort (`FLOCK_BREDD` platser); en Pythonlista över den är
    # snabbare än numpyanrop. En upptagen plats har id > 0, en ledig 0.

    def _platser(self) -> list:
        o = getattr(self._a._FB, self._ORD)[self._a._rad].tolist()
        return [j for _, j in sorted((x, j) for j, x in enumerate(o) if x > 0)]

    def _plats(self, k) -> int:
        try:
            return self._a._FB.ID[self._a._rad].tolist().index(k)
        except ValueError:
            return -1

    def _i(self, k) -> int:
        j = self._plats(k)
        if j >= 0 and getattr(self._a._FB, self._ORD).item(self._a._rad, j) > 0:
            return j
        return -1

    def __len__(self) -> int:
        n = 0
        for x in getattr(self._a._FB, self._ORD)[self._a._rad].tolist():
            if x > 0:
                n += 1
        return n

    def __bool__(self) -> bool:
        return self.__len__() > 0

    def __contains__(self, k) -> bool:
        return self._i(k) >= 0

    def __iter__(self):
        ID = self._a._FB.ID[self._a._rad].tolist()
        return iter([ID[j] for j in self._platser()])

    def keys(self):
        return list(self.__iter__())

    def _ta_bort(self, j: int) -> None:
        FB = self._a._FB
        r = self._a._rad
        getattr(FB, self._ORD)[r, j] = 0
        if FB.OF[r, j] == 0 and FB.OS[r, j] == 0:
            FB.ID[r, j] = 0

    def __delitem__(self, k) -> None:
        j = self._i(k)
        if j < 0:
            raise KeyError(k)
        self._ta_bort(j)

    def pop(self, k, *forval):
        j = self._i(k)
        if j < 0:
            if forval:
                return forval[0]
            raise KeyError(k)
        v = self._varde(j)
        self._ta_bort(j)
        return v

    def get(self, k, forval=None):
        j = self._i(k)
        return self._varde(j) if j >= 0 else forval

    def __getitem__(self, k):
        j = self._i(k)
        if j < 0:
            raise KeyError(k)
        return self._varde(j)

    def items(self):
        ID = self._a._FB.ID[self._a._rad].tolist()
        return [(ID[j], self._varde(j)) for j in self._platser()]

    def __setitem__(self, k, v) -> None:
        j = self._plats(k)
        if j < 0:
            j = _ledig_plats(self._a)
            self._a._FB.ID[self._a._rad, j] = k
        FB = self._a._FB
        r = self._a._rad
        o = getattr(FB, self._ORD)
        if o[r, j] == 0:
            o[r, j] = _nasta_ordning()
        self._skriv(j, v)

    def __eq__(self, other) -> bool:
        return dict(self.items()) == dict(other.items() if hasattr(other, "items") else other)

    def __repr__(self) -> str:
        return repr(dict(self.items()))


class FlockVy(_Vy):
    """`Agent._flock`: kamratens id → affinitet."""

    __slots__ = ()
    _ORD = "OF"

    def _varde(self, j: int) -> float:
        return self._a._FB.W.item(self._a._rad, j)

    def _skriv(self, j: int, v) -> None:
        self._a._FB.W[self._a._rad, j] = v


class SettVy(_Vy):
    """`Agent._flock_sett`: kamratens id → `(x, y, kurs)` där den sågs."""

    __slots__ = ()
    _ORD = "OS"

    def _varde(self, j: int) -> tuple:
        S = self._a._FB.S
        r = self._a._rad
        return (S.item(r, j, 0), S.item(r, j, 1), S.item(r, j, 2))

    def _skriv(self, j: int, v) -> None:
        self._a._FB.S[self._a._rad, j] = v


def _flockens_egenskap(vy, ord_namn: str) -> property:
    def las(self):
        return vy(self)

    def skriv(self, v):
        # Att tilldela fältet ersätter innehållet: platserna i ordboken
        # töms och de nya läggs in i sin ordning.
        FB = self._FB
        r = self._rad
        o = getattr(FB, ord_namn)
        for j in np.flatnonzero(o[r] > 0).tolist():
            vy(self)._ta_bort(j)
        if v:
            w = vy(self)
            for k, x in (v.items() if hasattr(v, "items") else v):
                w[k] = x
    return property(las, skriv)


def flockens_egenskaper() -> dict:
    """`_flock` och `_flock_sett` som vyer över djurets kanter."""
    return {"_flock": _flockens_egenskap(FlockVy, "OF"),
            "_flock_sett": _flockens_egenskap(SettVy, "OS")}
