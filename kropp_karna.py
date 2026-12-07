"""
Kroppens steg i en numbakärna över alla djur (P12 E1, 0406).

`Body.step` i `agent.py` äger semantiken. Kärnan här gör samma
flyttalsräkning i samma ordning, djur för djur, och ska vara bitlik med den
(prövad per djur och tick med `runs/takter/kroppkoll.py`, med bitprovet och
med sluttillståndet bitvis).

Varför en kärna över alla djur och inte en per djur: anropet av en
kompilerad funktion kostar lika mycket som Pythons räkning det ersätter
(mikroprov 5 december, `docs/varldens-skala.md` 2.5). Tillståndet samlas
därför till arrayer i `Population._step_body_system`, kärnan räknar alla
djur och resultatet skrivs tillbaka.

**Bitlikheten vilar på fyra saker.**
- Samma operationer i samma ordning, uttryck för uttryck. Python räknar
  `a * b * c` som `(a * b) * c`, och kärnan skriver samma sak.
- `math.exp`, `math.log` och `**` går till samma libm i CPython och i numba
  (`fastmath` är av, så LLVM skriver inte om dem).
- Pythons `max(a, b)` ger `a` om inte `b > a`, och `min(a, b)` ger `a` om
  inte `b < a`. `_pmax` och `_pmin` gör exakt så, också för NaN.
- Slumpdraget för den slumpmässiga döden görs inte i kärnan. Kärnan räknar
  sannolikheten och flaggar djuret, och anroparen drar talen i djurens
  ordning (`rng.random(k)` ger samma ström som k enskilda drag). Kärnan
  sparar tillståndet före svansen (`T`), så att ett djur som dör av slumpen
  kan få tillbaka det: i `Body.step` återvänder det före klämningarna och
  ledgern.

Allt kärnan läser kommer som argument; inga konstanter importeras från
andra moduler (CLAUDE.md, "Numba-cachen bakar in importerade konstanter").
Kolumnernas index står i den här filen och följer med cachen.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

# --- Tillståndets kolumner (S) ----------------------------------------------
# Läses och skrivs; `gestating`, `gest_M_target` och `n_pool_cap_frac` läses
# bara.
S_M_FAST, S_M_SLOW, S_M, S_D, S_A, S_W, S_P, S_FG, S_TB, S_N_POOL = range(10)
S_OUT_N = 10
S_SLOW_USED = 11
S_M_PEAK = 12
S_GEST_M = 13
S_GEST_E = 14
S_UNDERSKOTT = 15
S_SVALT = 16
S_KG_UT = 17
S_RES_CAP = 18
S_M_EXP = 19
S_D_PREV = 20
S_L_STEPS = 21
S_L_BAD = 22
S_L_MAX_ABS = 23
S_L_MAX_REL = 24
S_G_STEPS = 25
S_G_KILLED = 26
S_G_CLAMP = 27
S_GESTATING = 28
S_GEST_TGT = 29
S_NCAP = 30
NS = 31

# Kroppens fältnamn i kolumnernas ordning.
S_NAMN = (
    "M_fast", "M_slow", "M", "D", "A", "W", "P", "Fg", "Tb", "N_pool",
    "out_nutrient_kg", "_slow_mobil_used", "_M_peak", "gest_M", "gest_E_J",
    "_i_underskott_last_step", "_svalt_andel", "_kg_ut_forra",
    "_reserve_cap", "_M_expected", "_D_prev",
    "ledger_steps", "ledger_bad_steps", "ledger_max_abs", "ledger_max_rel",
    "guard_steps", "guard_killed", "guard_clamp_steps",
    "gestating", "gest_M_target", "_n_pool_cap_frac",
)
assert len(S_NAMN) == NS

# --- Parametrarnas kolumner (P), konstanta under djurets liv ----------------
P_NAMN = (
    # AgentParams
    "E_labile_J_per_kg", "anabolism_eff", "catabolism_eff", "k_basal",
    "compute_cost", "v_travel_ref", "v_ref_mass_kg", "v_mass_exp", "D_max",
    "M_min", "starve_stress_gain", "frailty_gain_cap", "fatigue_effort",
    "fatigue_recover", "Tb_set", "Tb_min", "thermo_k_W_per_C",
    "thermo_mass_exp", "heatcap_J_per_kgC", "thermo_Pmax_per_kg",
    "cold_damage_gain", "water_heatloss_gain", "gest_ref_mass_kg",
    "gestation_growth_kg_per_s", "gest_mass_exp", "k_damage",
    "death_h_base", "death_h_age", "death_h_D", "wear_a0", "wear_aE",
    "wear_aD", "wear_aR", "M0", "vapen_massandel", "TURNOVER_SHARE_BMR",
    "repair_W_decay", "IRREPARABLE_FRAC", "M_waste_frac", "M_peak_tau",
    "M_birth_min", "E_cap_per_M", "mobil_max_x_basal", "pain_k_dD",
    "pain_k_D", "pain_k_hunger", "pain_tau", "repair_gain", "repair_eta0",
    "repair_eta_W", "k_cat_dmg", "growth_R_min", "growth_R_full",
    "starve_mass_ok_frac", "starve_mass_crit_frac", "starve_damage_gain",
    "underskott_min", "ledger_eps_abs", "ledger_eps_rel", "isolering_halv",
    "isolering_max",
    # `weakness()` läser kritgränsen med ett annat förval än steget.
    "svaghet_crit",
    # Fenotypen
    "M_target", "structure", "fast_frac", "reserve_cap", "predation",
    "metabolism_scale", "repair_capacity", "susceptibility", "frailty_gain",
    "stress_per_drain", "child_M", "A_mature",
    # `Body._sense_cost(pheno)`, räknad i Python
    "sense_cost",
)
NP = len(P_NAMN)
(P_E_LAB, P_ANA, P_CAT, P_K_BASAL, P_COMPUTE, P_V_REF, P_V_REF_M, P_V_EXP,
 P_D_MAX, P_M_MIN, P_STARVE_GAIN, P_FRAIL_CAP, P_FAT_EFF, P_FAT_REC,
 P_TB_SET, P_TB_MIN, P_THERMO_K, P_THERMO_EXP, P_HEATCAP, P_THERMO_PMAX,
 P_COLD_DMG, P_WATER_HEAT, P_GEST_REF_M, P_GEST_GROWTH, P_GEST_EXP,
 P_K_DAMAGE, P_H_BASE, P_H_AGE, P_H_D, P_WEAR_A0, P_WEAR_AE, P_WEAR_AD,
 P_WEAR_AR, P_M0, P_VAPEN, P_TURNOVER, P_REP_W_DECAY, P_IRREP, P_M_WASTE,
 P_M_PEAK_TAU, P_M_BIRTH_MIN, P_E_CAP_PER_M, P_MOBIL_MAX, P_PAIN_DD,
 P_PAIN_D, P_PAIN_HUNGER, P_PAIN_TAU, P_REPAIR_GAIN, P_REP_ETA0,
 P_REP_ETA_W, P_K_CAT_DMG, P_GR_MIN, P_GR_FULL, P_STARVE_OK,
 P_STARVE_CRIT, P_STARVE_DMG, P_UNDERSKOTT_MIN, P_EPS_ABS, P_EPS_REL,
 P_ISOL_HALV, P_ISOL_MAX, P_SVAGHET_CRIT,
 P_M_TARGET, P_STRUCTURE, P_FAST_FRAC, P_RESERVE_CAP, P_PREDATION,
 P_METAB, P_REPAIR_CAP, P_SUSC, P_FRAILTY, P_STRESS_DRAIN, P_CHILD_M,
 P_A_MATURE, P_SENSE_COST) = range(NP)

# --- Indata (I), samma namn som `Body.step`:s argument -----------------------
I_NAMN = (
    "speed", "activity", "food_bio_kg", "food_carcass_kg", "food_bio_J",
    "food_carcass_J", "assim_bio_kg", "assim_carcass_kg", "assim_bio_J",
    "assim_carcass_J", "assim_bio_N", "assim_carcass_N", "extra_drain",
    "T_env", "submersion", "age_s", "carried_kg",
)
NI = len(I_NAMN)
(I_SPEED, I_ACT, I_FOOD_BIO_KG, I_FOOD_CAR_KG, I_FOOD_BIO_J, I_FOOD_CAR_J,
 I_ASSIM_BIO_KG, I_ASSIM_CAR_KG, I_ASSIM_BIO_J, I_ASSIM_CAR_J,
 I_ASSIM_BIO_N, I_ASSIM_CAR_N, I_EXTRA, I_TENV, I_SUBM, I_AGE,
 I_CARRIED) = range(NI)

# --- Fysikens konstanter (K), från `phenotype.py` och `agent.py` -------------
(K_LEAN, K_GLYC_W, K_ADIPOSE, K_FETUS, K_E_GLY, K_E_LIP, K_E_PROT, K_N_PROT,
 K_ENDOG, K_GROWTH_MATURE) = range(10)
NK = 10

# --- Status per djur ----------------------------------------------------------
ST_KLAR = 0          # steget fullföljt
ST_GUARD_PRE = 1     # tillståndet icke-ändligt; inget räknat
ST_GUARD_IN = 2      # indata icke-ändliga; inget räknat
ST_DAMAGE = 3
ST_STARVATION = 4
ST_HAZARD = 5        # sätts av anroparen efter dragningen
ST_GUARD_POST = 6

# Reservuttagens ändamål för instrumentet `--stats` (`run_headless.
# instrument_reserv`), i den ordning steget gör dem.
RES_UNDERHALL = 0
RES_EFTER_KAT = 1
RES_DRAKTIGHET = 2
RES_TILLVAXT = 3
RES_REPARATION = 4
RES_TRIMNING = 5
NRES = 6
RES_ETIKETT = ("underhåll", "underhåll: efter katabolism",
               "dräktighet: byggarbete", "tillväxt: byggarbete",
               "reparation", "trimning")

NDMG = 11
NREP = 7
NLED = 45
NFLX = 26


@njit(inline="always")
def _pmax(a, b):
    # Pythons max(a, b): a om inte b > a.
    return b if b > a else a


@njit(inline="always")
def _pmin(a, b):
    # Pythons min(a, b): a om inte b < a.
    return b if b < a else a


@njit(inline="always")
def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


@njit(inline="always")
def _lean_wet(s, K):
    return s[S_M] / K[K_LEAN]


@njit(inline="always")
def _reserve_wet(s, K):
    return (s[S_M_FAST] * (1.0 + K[K_GLYC_W])
            + s[S_M_SLOW] / K[K_ADIPOSE])


@njit(inline="always")
def _e_total(s, K):
    return s[S_M_FAST] * K[K_E_GLY] + s[S_M_SLOW] * K[K_E_LIP]


@njit(inline="always")
def _e_store_total(s, K):
    return _e_total(s, K) + s[S_N_POOL] * K[K_E_PROT]


@njit(inline="always")
def _e_cap(s, p, K):
    M = _lean_wet(s, K)
    rc = s[S_RES_CAP]
    # `float(_reserve_cap) or E_cap_per_M`: noll ger förvalet, NaN inte.
    cap = rc if rc != 0.0 else p[P_E_CAP_PER_M]
    return cap * (M if M > 1e-9 else 1e-9)


@njit(inline="always")
def _reserve_frac(s, p, K):
    Ecap = _e_cap(s, p, K)
    if Ecap <= 1e-9:
        return 0.0
    r = _e_total(s, K) / Ecap
    return 0.0 if r < 0.0 else (1.0 if r > 1.0 else r)


@njit
def _take_reserve(s, p, K, amount_J, dt, strypt):
    """`Body._take_reserve_energy`."""
    want = amount_J
    if want <= 0.0:
        return 0.0
    E_fast = s[S_M_FAST] * K[K_E_GLY]
    d_fast = want if want < E_fast else E_fast
    if d_fast > 0.0:
        s[S_M_FAST] = _pmax(0.0, s[S_M_FAST] - d_fast / K[K_E_GLY])
    rest = want - d_fast
    d_slow = 0.0
    E_slow = s[S_M_SLOW] * K[K_E_LIP]
    if rest > 0.0 and E_slow > 0.0:
        if strypt:
            M_carry = _lean_wet(s, K) + _reserve_wet(s, K)
            P_basal = p[P_K_BASAL] * (M_carry ** 0.75)
            tak = p[P_MOBIL_MAX] * P_basal * dt
            kvar = tak - s[S_SLOW_USED]
            if kvar < 0.0:
                kvar = 0.0
            d_slow = _pmin(_pmin(rest, E_slow), kvar)
            s[S_SLOW_USED] = s[S_SLOW_USED] + d_slow
        else:
            d_slow = _pmin(rest, E_slow)
        if d_slow > 0.0:
            s[S_M_SLOW] = _pmax(0.0, s[S_M_SLOW] - d_slow / K[K_E_LIP])
    return d_fast + d_slow


@njit
def _take_energy(s, p, K, amount, dt, matt, RM, i, c):
    """
    `Body.take_energy`, strypt. Med `matt` bokförs uttaget i `RM[i, c]` som
    `(anropat, begärt, givet, reserven före)`, de tal instrumentet läser.
    """
    amt = _pmax(0.0, amount)
    if amt <= 0.0:
        return 0.0
    if matt:
        RM[i, c, 3] = _e_total(s, K)
    ut = _take_reserve(s, p, K, amt, dt, True)
    if matt:
        RM[i, c, 0] = 1.0
        RM[i, c, 1] = amt
        RM[i, c, 2] = ut
    return ut


@njit
def _catabolize(s, p, K, dM_cat, structure):
    """`Body._catabolize`."""
    dM = dM_cat
    if dM <= 0.0:
        return 0.0
    sv = _pmin(1.0, _pmax(0.0, structure))
    cat_eff = _pmax(0.0, p[P_CAT])
    protein = dM * (1.0 - sv)
    s[S_M] = s[S_M] - dM
    E_yield = protein * K[K_E_PROT] * cat_eff
    if E_yield > 0.0:
        s[S_M_FAST] = s[S_M_FAST] + E_yield / K[K_E_GLY]
    if protein > 0.0:
        s[S_OUT_N] += protein * K[K_N_PROT]
    return E_yield


@njit
def _growth_k(child_M, M_target, A_mature, K):
    if M_target <= 0.0 or A_mature <= 1e-9:
        return 0.0
    u0 = _pmin(0.999999, _pmax(0.0, (_pmax(0.0, child_M) / M_target)
                                ** (1.0 / 3.0)))
    uA = K[K_GROWTH_MATURE] ** (1.0 / 3.0)
    if uA <= u0:
        return 0.0
    return -math.log((1.0 - uA) / (1.0 - u0)) / A_mature


@njit
def _growth_curve_mass(child_M, M_target, A_mature, age, K):
    if M_target <= child_M:
        return M_target
    k = _growth_k(child_M, M_target, A_mature, K)
    if k <= 0.0:
        return M_target
    u0 = (_pmax(0.0, child_M) / M_target) ** (1.0 / 3.0)
    u = 1.0 - (1.0 - u0) * math.exp(-k * _pmax(0.0, age))
    return M_target * (u * u * u)


@njit
def _growth_rate(child_M, M_target, A_mature, M, K):
    if M <= 0.0 or M >= M_target:
        return 0.0
    k = _growth_k(child_M, M_target, A_mature, K)
    if k <= 0.0:
        return 0.0
    return (3.0 * k * (M ** (2.0 / 3.0))
            * (M_target ** (1.0 / 3.0) - M ** (1.0 / 3.0)))


@njit(inline="always")
def _massunderskott(m_rel, m_ok, m_crit):
    """`styrning.massunderskott`."""
    if m_rel >= m_ok:
        return 0.0
    if m_rel <= m_crit:
        return 1.0
    return (m_ok - m_rel) / _pmax(m_ok - m_crit, 1e-9)


@njit
def _hunger(s, p, K):
    """`Body.hunger`."""
    if s[S_UNDERSKOTT] != 0.0:
        return 1.0
    Et = _e_total(s, K)
    Ecap = _e_cap(s, p, K)
    h = (Ecap - Et) / (Ecap if Ecap > 1e-9 else 1e-9)
    h = 0.0 if h < 0.0 else (1.0 if h > 1.0 else h)
    M_exp = s[S_M_PEAK]
    if M_exp > 1e-9:
        span = _pmax(1e-9, M_exp - p[P_M_MIN])
        hm = (M_exp - s[S_M]) / span
        hm = 0.0 if hm < 0.0 else (1.0 if hm > 1.0 else hm)
        if hm > h:
            h = hm
    return h


@njit(cache=True)
def hunger_kernel(S, Pm, K, ut):
    """
    `Body.hunger` för alla djur (0451): `S` är kroppens tillstånd per djur,
    `Pm` kroppskärnans parametrar. Beslutspasset läser hungern i svep.
    """
    for i in range(S.shape[0]):
        ut[i] = _hunger(S[i], Pm[i], K)


@njit
def kropp_kernel(S, Pm, I, K, dt, har_rng, T, status, p_haz, dra,
                 klamp, varst, DMG, REP, LED, FLX, matt, RM):
    """
    `Body.step` för varje rad i `S`, i radernas ordning.

    Skriver tillståndet i `S` på plats och lämnar:
    - `status` per djur (`ST_*`);
    - `dra`, `p_haz`: om djuret ska dra ett tal för den slumpmässiga döden,
      och sannolikheten; `T` är tillståndet före svansen, som gäller om det
      dör;
    - `klamp`: om svansen klämde något (vakten "post_clamp");
    - `varst`: om ledgern blev den sämsta hittills (`ledger_worst`);
    - diagnostiken `DMG`, `REP`, `LED` och `FLX` i nycklarnas ordning
      (`agent.DIAG_*_KEYS`). `LED` bär `ok` och `gestating` som 0 och 1;
    - med `matt` reservuttagen per ändamål i `RM` (`RES_*`), för instrumentet.
    """
    n = S.shape[0]
    for i in range(n):
        s = S[i]
        p = Pm[i]
        x = I[i]
        status[i] = ST_KLAR
        dra[i] = False
        p_haz[i] = 0.0
        klamp[i] = False
        varst[i] = False

        # (0) Vakter före
        if not (math.isfinite(s[S_M_FAST]) and math.isfinite(s[S_M_SLOW])
                and math.isfinite(s[S_M]) and math.isfinite(s[S_D])
                and math.isfinite(s[S_FG])):
            status[i] = ST_GUARD_PRE
            continue
        if not (math.isfinite(x[I_SPEED]) and math.isfinite(x[I_ACT])
                and math.isfinite(x[I_FOOD_BIO_KG])
                and math.isfinite(x[I_FOOD_CAR_KG])
                and math.isfinite(x[I_EXTRA]) and math.isfinite(x[I_AGE])):
            status[i] = ST_GUARD_IN
            continue

        # (0B)
        s[S_SLOW_USED] = 0.0
        E_before = _e_store_total(s, K)
        M_before = s[S_M]

        # (0C)
        _E_labile = p[P_E_LAB]
        _ana_eff = _pmax(1e-9, p[P_ANA])
        _cat_eff = _pmax(0.0, p[P_CAT])
        _k_basal = p[P_K_BASAL]
        _compute_cost = p[P_COMPUTE]
        _Ml = _pmax(1e-9, _lean_wet(s, K))
        _v_max = _pmax(1e-9, p[P_V_REF] * (_Ml / _pmax(1e-9, p[P_V_REF_M]))
                       ** p[P_V_EXP])
        _D_max = p[P_D_MAX]
        _M_min = p[P_M_MIN] * K[K_LEAN]
        _starve_gain = p[P_STARVE_GAIN]
        _frailty_cap = p[P_FRAIL_CAP]
        _fatigue_eff = p[P_FAT_EFF]
        _fatigue_rec = p[P_FAT_REC]
        _Tb_set = p[P_TB_SET]
        _Tb_min = p[P_TB_MIN]
        _thermo_k = p[P_THERMO_K]
        _thermo_exp = p[P_THERMO_EXP]
        _heatcap = p[P_HEATCAP]
        _thermo_Pmax = p[P_THERMO_PMAX]
        _cold_dmg = p[P_COLD_DMG]
        _water_heat = p[P_WATER_HEAT]
        _Mg = _pmax(1e-9, _lean_wet(s, K))
        _Mg_ref = _pmax(1e-9, p[P_GEST_REF_M])
        _gest_rate = p[P_GEST_GROWTH] * (_Mg / _Mg_ref) ** p[P_GEST_EXP]
        _k_damage = p[P_K_DAMAGE]
        _h_base = p[P_H_BASE]
        _h_age = p[P_H_AGE]
        _h_D = p[P_H_D]
        _M_target = p[P_M_TARGET]
        _M_target_dm = _M_target * K[K_LEAN]
        _structure = _pmin(1.0, _pmax(0.0, p[P_STRUCTURE]))
        _build_E_kg = _E_labile * (1.0 / _ana_eff - 1.0)
        _gest_build_E_kg = _build_E_kg
        _growth_build_E_kg = _build_E_kg

        E_material = 0.0
        E_overflow = 0.0
        s[S_UNDERSKOTT] = 0.0
        s[S_SVALT] = 0.0

        # (1) Intag
        m_bio = _pmax(0.0, x[I_FOOD_BIO_KG])
        m_car = _pmax(0.0, x[I_FOOD_CAR_KG])
        E_raw_bio = _pmax(0.0, x[I_FOOD_BIO_J])
        E_raw_car = _pmax(0.0, x[I_FOOD_CAR_J])
        m_assim_bio = _pmax(0.0, x[I_ASSIM_BIO_KG])
        m_assim_car = _pmax(0.0, x[I_ASSIM_CAR_KG])
        m_assim = m_assim_bio + m_assim_car
        E_in_bio = _pmax(0.0, x[I_ASSIM_BIO_J])
        E_in_car = _pmax(0.0, x[I_ASSIM_CAR_J])
        E_in = E_in_bio + E_in_car
        N_in_food = _pmax(0.0, x[I_ASSIM_BIO_N]) + _pmax(0.0, x[I_ASSIM_CAR_N])
        E_in_gross_bio = E_raw_bio
        E_in_gross_car = E_raw_car
        E_loss_digest_bio = _pmax(0.0, E_raw_bio - E_in_bio)
        E_loss_digest_car = _pmax(0.0, E_raw_car - E_in_car)
        if m_assim > 0.0:
            p_equiv = N_in_food / K[K_N_PROT]
            E_prot = p_equiv * K[K_E_PROT]
            if E_prot > E_in and E_prot > 0.0:
                p_equiv *= E_in / E_prot
            n_cap = s[S_NCAP] * _pmax(0.0, s[S_M])
            room = _pmax(0.0, n_cap - s[S_N_POOL])
            to_pool = p_equiv if p_equiv < room else room
            s[S_N_POOL] = s[S_N_POOL] + to_pool
            excess_p = p_equiv - to_pool
            if excess_p > 0.0:
                s[S_OUT_N] += excess_p * K[K_N_PROT]
            E_to_reserve = _pmax(0.0, E_in - to_pool * K[K_E_PROT])
            _fs = p[P_FAST_FRAC]
            s[S_M_FAST] += _fs * E_to_reserve / K[K_E_GLY]
            s[S_M_SLOW] += (1.0 - _fs) * E_to_reserve / K[K_E_LIP]
        dE_store = E_in
        E_to_M = 0.0

        # (2) Massan och dräneringarna
        s[S_RES_CAP] = p[P_RESERVE_CAP]
        M_carry = (_lean_wet(s, K) + _reserve_wet(s, K)
                   + s[S_N_POOL] / K[K_LEAN])
        if s[S_GESTATING] != 0.0:
            M_carry += _pmax(0.0, s[S_GEST_M] / K[K_FETUS])
        M_carry += _pmax(0.0, x[I_CARRIED])
        M_carry += p[P_VAPEN] * p[P_PREDATION] * _lean_wet(s, K)
        M_eff = _pmax(1e-9, M_carry)
        metab = p[P_METAB]
        out_basal = dt * metab * (M_eff ** 0.75) * _k_basal
        _basal_full = out_basal
        _E_synt_oms = p[P_E_LAB] * (1.0 / _pmax(1e-9, p[P_ANA]) - 1.0)
        _andel_oms = p[P_TURNOVER]
        _flode_oms = 0.0
        _u_oms = 1.0
        if _andel_oms > 0.0 and s[S_M] > 0.0 and _E_synt_oms > 0.0:
            _flode_oms = (_andel_oms * out_basal / dt) / (s[S_M] * _E_synt_oms)
            _kap = p[P_REPAIR_CAP] * math.exp(-p[P_REP_W_DECAY] * s[S_W])
            _u_oms = _kap if _kap < 1.0 else 1.0
            _u_oms = _u_oms if _u_oms > 0.0 else 0.0
            out_basal *= (1.0 - _andel_oms * (1.0 - _u_oms))
        out_compute = dt * metab * M_eff * _compute_cost * x[I_ACT]
        out_sense = _basal_full * p[P_SENSE_COST]
        out_loco = _pmax(0.0, x[I_EXTRA])

        # (2B) Värmen
        Tb = s[S_TB]
        Tenv = x[I_TENV]
        _spack = s[S_M_SLOW] / _pmax(1e-9, M_eff)
        _fh = _pmax(1e-9, p[P_ISOL_HALV])
        _isol = p[P_ISOL_MAX] * _spack / (_spack + _fh)
        Kt = _thermo_k * (M_eff ** _thermo_exp) * (1.0 - _isol)
        if x[I_SUBM] > 0.0:
            Kt *= 1.0 + _water_heat * x[I_SUBM]
        Cth = _pmax(1e-9, _heatcap * M_eff)
        P_need = _pmax(0.0, Kt * (_Tb_set - Tenv)) if Tb < _Tb_set else 0.0
        P_met = ((out_basal + out_compute + out_sense + out_loco) / dt
                 if dt > 0.0 else 0.0)
        P_met_used = P_met if P_met < P_need else P_need
        P_gen = _pmin(P_need - P_met_used, _thermo_Pmax * M_eff)
        out_thermo = dt * P_gen
        T_inf = Tenv + ((P_gen + P_met_used) / Kt if Kt > 1e-30 else 0.0)
        decay = math.exp(-Kt * dt / Cth) if Cth > 1e-30 else 0.0
        s[S_TB] = T_inf + (Tb - T_inf) * decay

        # (2C)
        out_gest_overhead = 0.0
        out_gest_build = 0.0
        dM_gest = 0.0
        dM_cat_gest = 0.0
        E_from_M_gest = 0.0
        out_growth = 0.0
        dM_growth = 0.0
        growth_gate = 0.0

        # (2D) Dräneringarna betalas en gång
        E_out_drain = (out_basal + out_compute + out_sense + out_loco
                       + out_thermo + out_gest_overhead)
        s[S_KG_UT] = E_out_drain / _pmax(1e-30, _E_labile)
        paid = _take_energy(s, p, K, E_out_drain, dt, matt, RM, i, RES_UNDERHALL)
        deficit = _pmax(0.0, E_out_drain - paid)
        E_paid_drain = paid
        if E_out_drain <= 1e-30:
            s[S_SVALT] = 0.0
        else:
            s[S_SVALT] = _clamp(deficit / E_out_drain, 0.0, 1.0)
        s[S_UNDERSKOTT] = 1.0 if s[S_SVALT] > p[P_UNDERSKOTT_MIN] else 0.0

        # (3) Katabolismen
        E_from_M = 0.0
        dM_cat = 0.0
        if deficit > 0.0:
            # Proteinets täthet, som `_catabolize` (0477).
            yield_J_per_kg = _pmax(1e-12, (1.0 - _structure) * _cat_eff
                                   * K[K_E_PROT])
            want_cat = deficit / yield_J_per_kg
            free = _pmax(0.0, s[S_M] - _M_min)
            dM_cat = _pmin(want_cat, free)
            if dM_cat > 0.0:
                E_from_M = _catabolize(s, p, K, dM_cat, _structure)
                dD_cat = p[P_K_CAT_DMG] * dM_cat / _pmax(s[S_M], 1e-9)
                s[S_D] = _clamp(s[S_D] + dD_cat, 0.0, _D_max)
            paid2 = _take_energy(s, p, K, deficit, dt, matt, RM, i,
                                 RES_EFTER_KAT)
            deficit = _pmax(0.0, deficit - paid2)
            E_paid_drain += paid2

        # (3A0) Den endogena kväveförlusten
        out_endog_N = K[K_ENDOG] * out_basal
        if out_endog_N > 0.0:
            p_need = out_endog_N / K[K_N_PROT]
            from_pool = p_need if p_need < s[S_N_POOL] else s[S_N_POOL]
            if from_pool > 0.0:
                s[S_N_POOL] = s[S_N_POOL] - from_pool
                s[S_M_FAST] = (s[S_M_FAST]
                               + from_pool * K[K_E_PROT] / K[K_E_GLY])
                s[S_OUT_N] += from_pool * K[K_N_PROT]
            rest_N = out_endog_N - from_pool * K[K_N_PROT]
            if rest_N > 1e-18:
                p_per_kg = _pmax(1e-12, 1.0 - _structure)
                dM_endog = rest_N / (K[K_N_PROT] * p_per_kg)
                free_endog = _pmax(0.0, s[S_M] - _M_min)
                dM_endog = _pmin(dM_endog, free_endog)
                if dM_endog > 0.0:
                    E_from_M += _catabolize(s, p, K, dM_endog, _structure)
                    dM_cat += dM_endog

        # (3A) Fostret
        if s[S_GESTATING] != 0.0 and deficit <= 0.0:
            M_tgt = _pmax(0.0, s[S_GEST_TGT])
            M_cur = _pmax(0.0, s[S_GEST_M])
            if M_tgt > 0.0 and M_cur < M_tgt:
                dM_want = _pmin(_gest_rate * dt, M_tgt - M_cur)
                if dM_want > 0.0:
                    _p_per_kg = _pmax(0.0, 1.0 - _structure)
                    need_p = dM_want * _p_per_kg
                    have_kg = s[S_N_POOL]
                    if have_kg < need_p and _p_per_kg > 0.0:
                        _M_top = s[S_M_PEAK]
                        _M_golv = (_pmax(_M_min, p[P_M_WASTE] * _M_top)
                                   if _M_top > 0.0 else _M_min)
                        free = _pmax(0.0, s[S_M] - _M_golv)
                        yield_kg = _pmax(1e-12, (1.0 - _structure) * _cat_eff)
                        dM_cat_gest = _pmin(
                            (need_p - have_kg)
                            / _pmax(1e-12, yield_kg * _p_per_kg), free)
                        if dM_cat_gest >= free:
                            dM_cat_gest = free * (1.0 - 1e-9)
                        if dM_cat_gest > 0.0:
                            E_from_M_gest = _catabolize(s, p, K, dM_cat_gest,
                                                        _structure)
                            dD_cat = (p[P_K_CAT_DMG] * dM_cat_gest
                                      / _pmax(s[S_M], 1e-9))
                            s[S_D] = _clamp(s[S_D] + dD_cat, 0.0, _D_max)
                        have_kg = s[S_N_POOL]
                    build_kg = (dM_want if _p_per_kg <= 0.0
                                else _pmin(dM_want, have_kg / _p_per_kg))
                    if build_kg > 0.0:
                        out_gest_build = _take_energy(
                            s, p, K, build_kg * _gest_build_E_kg, dt,
                            matt, RM, i, RES_DRAKTIGHET)
                        if _gest_build_E_kg > 0.0:
                            build_kg = _pmin(build_kg,
                                             out_gest_build / _gest_build_E_kg)
                        p_used = build_kg * _p_per_kg
                        s[S_N_POOL] = _pmax(0.0, s[S_N_POOL] - p_used)
                        dM_gest = build_kg
                        E_material += p_used * K[K_E_PROT]
                        if dM_gest > 0.0:
                            s[S_GEST_M] = M_cur + dM_gest
                            s[S_GEST_E] = s[S_GEST_E] + out_gest_build

        # (3B) Tillväxten
        if deficit <= 0.0 and s[S_M] < _M_target_dm:
            r_now = _reserve_frac(s, p, K)
            gR0 = p[P_GR_MIN]
            gR1 = _pmax(gR0 + 1e-9, p[P_GR_FULL])
            if r_now <= gR0:
                growth_gate = 0.0
            elif r_now >= gR1:
                growth_gate = 1.0
            else:
                growth_gate = (r_now - gR0) / (gR1 - gR0)
            if growth_gate > 0.0:
                _r = _growth_rate(
                    _pmax(p[P_M_MIN], p[P_CHILD_M]) * K[K_LEAN],
                    _M_target_dm,
                    _pmax(1e-9, p[P_A_MATURE]),
                    s[S_M], K)
                dM_want = _pmin(_r * dt * growth_gate, _M_target_dm - s[S_M])
                _p_per_kg = _pmax(0.0, 1.0 - _structure)
                if _p_per_kg > 0.0:
                    dM_want = _pmin(dM_want, s[S_N_POOL] / _p_per_kg)
                if dM_want > 0.0:
                    out_growth = _take_energy(s, p, K,
                                              dM_want * _growth_build_E_kg, dt,
                                              matt, RM, i, RES_TILLVAXT)
                    mat = dM_want
                    if _growth_build_E_kg > 0.0:
                        mat = _pmin(mat, out_growth / _growth_build_E_kg)
                    if mat > 0.0:
                        p_used = mat * _p_per_kg
                        s[S_N_POOL] = _pmax(0.0, s[S_N_POOL] - p_used)
                        s[S_M] = s[S_M] + mat
                        dM_growth = mat
                        E_material += p_used * K[K_E_PROT]

        # (4) Skadan
        Et = _e_total(s, K)
        Ecap = _e_cap(s, p, K)
        D_before = s[S_D]
        e_lack = _clamp((Ecap - Et) / _pmax(Ecap, 1e-9), 0.0, 1.0)
        d_norm = _clamp(D_before / _pmax(_D_max, 1e-9), 0.0, 1.0)
        speed_n = _clamp(x[I_SPEED] / _pmax(_v_max, 1e-9), 0.0, 1.0)
        effort = speed_n + 0.6 * x[I_ACT]
        rest = _pmax(0.0, 1.0 - speed_n) * _pmax(0.0, 1.0 - x[I_ACT])
        # `weakness()`
        peak = s[S_M_PEAK]
        if peak <= 1e-9:
            w = 1.0
        else:
            w = 1.0 - _massunderskott(s[S_M] / peak, p[P_STARVE_OK],
                                      p[P_SVAGHET_CRIT])
        starve_stress = 1.0 + _starve_gain * (1.0 - w)
        susc = p[P_SUSC]
        frailty_gain = _clamp(p[P_FRAILTY], 0.0, _pmax(0.0, _frailty_cap))
        frail = 1.0 + frailty_gain * d_norm
        drain_rate = E_out_drain / _pmax(dt, 1e-12)
        basal_rate = _pmax(1e-30, _k_basal * (M_eff ** 0.75))
        drain_rate_n = drain_rate / basal_rate
        dD_eff = dt * (_k_damage * susc * (1.0 + 1.2 * e_lack) * frail
                       * effort * starve_stress)
        dD_met = dt * (p[P_STRESS_DRAIN] * drain_rate_n * starve_stress)
        dD_age = 0.0
        dA = dt * _flode_oms * (1.0 - _u_oms * (1.0 - p[P_IRREP]))
        # `expected_mass(pheno, age_s)`
        _cM = _pmax(p[P_M_BIRTH_MIN], p[P_CHILD_M])
        _Mt = _pmax(_cM, p[P_M_TARGET])
        _Am = _pmax(1e-9, p[P_A_MATURE])
        M_expected = _growth_curve_mass(_cM, _Mt, _Am, x[I_AGE], K) * K[K_LEAN]
        s[S_M_EXP] = M_expected
        # `_uppdatera_topp(dt)`
        Mt_ = s[S_M]
        pk = s[S_M_PEAK]
        if Mt_ >= pk:
            s[S_M_PEAK] = Mt_
            M_ref = Mt_
        else:
            tau = _pmax(1e-9, p[P_M_PEAK_TAU])
            pk += (Mt_ - pk) * (1.0 - math.exp(-dt / tau))
            if pk < Mt_:
                pk = Mt_
            s[S_M_PEAK] = pk
            M_ref = pk
        m_rel = s[S_M] / _pmax(M_ref, 1e-9)
        mass_severity = _massunderskott(m_rel, p[P_STARVE_OK],
                                        p[P_STARVE_CRIT])
        dD_starve = dt * p[P_STARVE_DMG] * mass_severity
        Tb_now = s[S_TB]
        if Tb_now >= _Tb_min:
            sev = 0.0
        else:
            sev = _clamp((_Tb_min - Tb_now) / 10.0, 0.0, 1.0)
        dD_cold = dt * _cold_dmg * sev if sev > 0.0 else 0.0
        dD_in = dD_eff + dD_met + dD_age + dD_starve + dD_cold
        dD_pos_rate = dD_in / _pmax(dt, 1e-9)

        d = DMG[i]
        d[0] = dD_eff
        d[1] = dD_met
        d[2] = dD_age
        d[3] = dD_starve
        d[4] = dD_cold
        d[5] = dA
        d[6] = _flode_oms
        d[7] = _u_oms
        d[8] = effort
        d[9] = rest
        d[10] = speed_n

        D_raw = D_before + dD_in
        s[S_D] = _clamp(D_raw, 0.0, _D_max)
        s[S_A] = s[S_A] + dA

        # `step_pain_and_repair`
        _E_synt = p[P_E_LAB] * (1.0 / _pmax(1e-9, p[P_ANA]) - 1.0)
        dD = (s[S_D] - D_before) / _pmax(1e-9, dt)
        dD_pos = dD if dD > 0.0 else 0.0
        hunger = _hunger(s, p, K)
        P_target = (p[P_PAIN_DD] * dD_pos + p[P_PAIN_D] * s[S_D]
                    + p[P_PAIN_HUNGER] * hunger)
        alpha = dt / _pmax(1e-9, p[P_PAIN_TAU])
        alpha = 0.0 if alpha < 0.0 else (1.0 if alpha > 1.0 else alpha)
        s[S_P] = s[S_P] + (P_target - s[S_P]) * alpha
        R_max = p[P_REPAIR_CAP] * math.exp(-p[P_REP_W_DECAY] * s[S_W])
        R_des = _pmax(0.0, p[P_REPAIR_GAIN] * s[S_P])
        _R_onskad = R_des * dt
        R_des = _pmin(R_des, R_max) * dt
        eta = p[P_REP_ETA0] * math.exp(-p[P_REP_ETA_W] * s[S_W])
        _R_fore_skada = R_des
        R_des = _pmin(R_des, s[S_D] / _pmax(eta, 1e-9))
        _R_kapad = R_des < _R_fore_skada - 1e-18
        E_per_D = _pmax(1e-9, s[S_M]) * _E_synt
        E_need = R_des * E_per_D
        E_paid = _take_energy(s, p, K, E_need, dt, matt, RM, i,
                              RES_REPARATION)
        R = E_paid / E_per_D
        s[S_D] = _pmax(0.0, s[S_D] - eta * R)
        r = REP[i]
        r[0] = _R_onskad
        r[1] = R_max * dt
        r[2] = R
        r[3] = E_need
        r[4] = E_paid
        r[5] = 1.0 if _R_onskad > R_max * dt + 1e-15 else 0.0
        r[6] = 1.0 if _R_kapad else 0.0
        s[S_D_PREV] = s[S_D]
        E_out_repair = E_paid

        # `step_aging`
        E_spent_total = E_paid_drain + E_out_repair
        s[S_W] = s[S_W] + dt * (
            p[P_WEAR_A0]
            + p[P_WEAR_AE] * E_spent_total
            + p[P_WEAR_AR] * 0.0
            + p[P_WEAR_AD] * dD_pos_rate
        )

        d_norm2 = _clamp(s[S_D] / _pmax(_D_max, 1e-9), 0.0, 1.0)
        fatigue_effort_eff = _fatigue_eff * (1.0 + 0.4 * d_norm2)
        fatigue_recover_eff = _fatigue_rec * _pmax(0.0, 1.0 - 0.05 * d_norm2)
        s[S_FG] = _clamp(
            s[S_FG] + dt * (fatigue_effort_eff * effort
                            - fatigue_recover_eff * rest),
            0.0, 1.0)

        Et = _e_total(s, K)
        Ecap = _e_cap(s, p, K)
        if Et > Ecap:
            if matt:
                RM[i, RES_TRIMNING, 3] = Et
            E_overflow = _take_reserve(s, p, K, Et - Ecap, dt, False)
            if matt:
                RM[i, RES_TRIMNING, 0] = 1.0
                RM[i, RES_TRIMNING, 1] = Et - Ecap
                RM[i, RES_TRIMNING, 2] = E_overflow

        # (5) Den bestämda döden
        _M_top = s[S_M_PEAK]
        _M_dod = (_pmax(_M_min, p[P_M_WASTE] * _M_top)
                  if _M_top > 0.0 else _M_min)
        _skada_total = D_raw + s[S_A]
        if _skada_total >= _D_max or s[S_M] <= _M_dod:
            status[i] = ST_DAMAGE if _skada_total >= _D_max else ST_STARVATION
            continue

        # (6) Den slumpmässiga döden: draget görs av anroparen.
        if har_rng:
            hazard_rate = _pmax(0.0, _h_base + _h_age * x[I_AGE]
                                + _h_D * d_norm2)
            if hazard_rate > 0.0:
                p_haz[i] = 1.0 - math.exp(-hazard_rate * dt)
                dra[i] = True
        for c in range(NS):
            T[i, c] = s[c]

        # (7) Vakter efter
        clamped = False
        if s[S_M_FAST] < 0.0:
            s[S_M_FAST] = 0.0
            clamped = True
        if s[S_M_SLOW] < 0.0:
            s[S_M_SLOW] = 0.0
            clamped = True
        if s[S_M] < 0.0:
            s[S_M] = 0.0
            clamped = True
        D0 = s[S_D]
        s[S_D] = _clamp(D0, 0.0, _D_max)
        if s[S_D] != D0:
            clamped = True
        Fg0 = s[S_FG]
        s[S_FG] = _clamp(Fg0, 0.0, 1.0)
        if s[S_FG] != Fg0:
            clamped = True
        if clamped:
            s[S_G_STEPS] += 1.0
            s[S_G_CLAMP] += 1.0
            klamp[i] = True
        if not (math.isfinite(s[S_M_FAST]) and math.isfinite(s[S_M_SLOW])
                and math.isfinite(s[S_M]) and math.isfinite(s[S_D])
                and math.isfinite(s[S_FG])):
            s[S_G_STEPS] += 1.0
            s[S_G_KILLED] += 1.0
            status[i] = ST_GUARD_POST
            continue

        # (8) Ledgern
        E_from_M_total = E_from_M + E_from_M_gest
        dM_cat_total = dM_cat + dM_cat_gest
        E_after = _e_store_total(s, K)
        M_after = s[S_M]
        expected_E_after = (
            E_before
            + dE_store
            + E_from_M_total
            - E_out_drain
            - out_gest_build
            - E_out_repair
            - E_material
            - E_overflow
            - out_growth
        )
        drift = E_after - expected_E_after
        drift_abs = abs(drift)
        scale = _pmax(1.0, abs(E_before))
        scale = _pmax(scale, abs(E_after))
        scale = _pmax(scale, abs(dE_store))
        scale = _pmax(scale, abs(E_out_drain))
        scale = _pmax(scale, abs(E_out_repair))
        scale = _pmax(scale, abs(E_from_M_total))
        drift_rel = drift / scale
        drift_rel_abs = abs(drift_rel)
        eps_abs = p[P_EPS_ABS]
        eps_rel = p[P_EPS_REL]
        ok = (drift_abs <= eps_abs) or (drift_rel_abs <= eps_rel)
        s[S_L_STEPS] += 1.0
        if not ok:
            s[S_L_BAD] += 1.0
        prev_max_abs = s[S_L_MAX_ABS]
        prev_max_rel = s[S_L_MAX_REL]
        s[S_L_MAX_ABS] = _pmax(prev_max_abs, drift_abs)
        s[S_L_MAX_REL] = _pmax(prev_max_rel, drift_rel_abs)

        L = LED[i]
        L[0] = 1.0 if ok else 0.0
        L[1] = eps_abs
        L[2] = eps_rel
        L[3] = scale
        L[4] = drift
        L[5] = drift_abs
        L[6] = drift_rel
        L[7] = E_before
        L[8] = E_in
        L[9] = E_in_bio
        L[10] = E_in_car
        L[11] = E_in_gross_bio
        L[12] = E_in_gross_car
        L[13] = E_loss_digest_bio
        L[14] = E_loss_digest_car
        L[15] = dE_store
        L[16] = E_to_M
        L[17] = E_material
        L[18] = E_overflow
        L[19] = out_basal
        L[20] = out_compute
        L[21] = out_sense
        L[22] = out_loco
        L[23] = out_thermo
        L[24] = out_gest_overhead
        L[25] = out_gest_build
        L[26] = out_growth
        L[27] = E_out_drain
        L[28] = E_out_repair
        L[29] = E_from_M_total
        L[30] = deficit
        L[31] = E_after
        L[32] = M_before
        L[33] = dM_growth
        L[34] = dM_cat_total
        L[35] = M_after
        L[36] = 1.0 if s[S_GESTATING] != 0.0 else 0.0
        L[37] = s[S_GEST_M]
        L[38] = s[S_GEST_TGT]
        L[39] = s[S_GEST_E]
        L[40] = dM_gest
        L[41] = dM_cat_gest
        L[42] = M_expected
        L[43] = m_rel
        L[44] = dD_starve

        f = FLX[i]
        f[0] = m_bio
        f[1] = m_car
        f[2] = E_in_bio
        f[3] = E_in_car
        f[4] = E_in
        f[5] = E_loss_digest_bio
        f[6] = E_loss_digest_car
        f[7] = out_basal
        f[8] = out_compute
        f[9] = out_sense
        f[10] = out_loco
        f[11] = out_thermo
        f[12] = out_gest_overhead
        f[13] = out_growth
        f[14] = out_gest_build
        f[15] = E_out_repair
        f[16] = E_from_M_total
        f[17] = _pmax(0.0, dM_cat_total * (1.0 - _structure) * K[K_E_PROT]
                      - E_from_M_total)
        f[18] = dM_growth
        f[19] = M_expected
        f[20] = m_rel
        f[21] = dD_starve
        f[22] = _reserve_frac(s, p, K)
        f[23] = growth_gate
        f[24] = dM_gest
        f[25] = dM_cat_total

        varst[i] = drift_abs >= prev_max_abs


# --- Python-sidan: parametrarna och konstanterna ------------------------------

def parametrar(body, pheno) -> np.ndarray:
    """
    Kärnans parametrar för en kropp, i `P_NAMN`:s ordning, med samma förval
    som `Body.step` läser dem med. Cachas på kroppen och byggs om när
    fenotypen eller `AP` byts ut (identitet, inte värde: båda ändras bara
    genom att bytas).
    """
    AP = body.AP
    c = getattr(body, "_karnans_par", None)
    if c is not None and c[0] is pheno and c[1] is AP:
        return c[2]
    g = getattr
    v = [
        AP.E_labile_J_per_kg, g(AP, "anabolism_eff", 1.0),
        g(AP, "catabolism_eff", 1.0), AP.k_basal, AP.compute_cost,
        AP.v_travel_ref, AP.v_ref_mass_kg, AP.v_mass_exp, AP.D_max,
        AP.M_min, AP.starve_stress_gain, AP.frailty_gain_cap,
        AP.fatigue_effort, AP.fatigue_recover, AP.Tb_set, AP.Tb_min,
        AP.thermo_k_W_per_C, AP.thermo_mass_exp, AP.heatcap_J_per_kgC,
        AP.thermo_Pmax_per_kg, AP.cold_damage_gain,
        g(AP, "water_heatloss_gain", 0.0), AP.gest_ref_mass_kg,
        AP.gestation_growth_kg_per_s, AP.gest_mass_exp,
        g(AP, "k_damage", 0.02), AP.death_h_base, AP.death_h_age,
        AP.death_h_D, AP.wear_a0, AP.wear_aE, AP.wear_aD, AP.wear_aR,
        AP.M0, AP.vapen_massandel, AP.TURNOVER_SHARE_BMR,
        AP.repair_W_decay, AP.IRREPARABLE_FRAC, AP.M_waste_frac,
        AP.M_peak_tau, AP.M_birth_min, AP.E_cap_per_M,
        AP.mobil_max_x_basal, AP.pain_k_dD, AP.pain_k_D, AP.pain_k_hunger,
        AP.pain_tau, AP.repair_gain, AP.repair_eta0, AP.repair_eta_W,
        g(AP, "k_cat_dmg", 1.0), g(AP, "growth_R_min", 0.30),
        g(AP, "growth_R_full", 0.60), g(AP, "starve_mass_ok_frac", 0.85),
        g(AP, "starve_mass_crit_frac", 0.55),
        g(AP, "starve_damage_gain", 0.025), g(AP, "underskott_min", 0.01),
        g(AP, "ledger_eps_abs", 1e-8), g(AP, "ledger_eps_rel", 1e-12),
        g(AP, "isolering_halv", 0.15), g(AP, "isolering_max", 0.0),
        g(AP, "starve_mass_crit_frac", 0.65),
        g(pheno, "M_target", float(AP.M0)), g(pheno, "structure", 0.25),
        g(pheno, "fast_frac", 0.85), g(pheno, "reserve_cap", 0.0),
        g(pheno, "predation", 0.0), pheno.metabolism_scale,
        pheno.repair_capacity, pheno.susceptibility, pheno.frailty_gain,
        pheno.stress_per_drain, pheno.child_M, g(pheno, "A_mature", 1.0),
        body._sense_cost(pheno),
    ]
    assert len(v) == NP
    arr = np.array([float(t) for t in v], dtype=np.float64)
    body._karnans_par = (pheno, AP, arr)
    return arr


def konstanter() -> np.ndarray:
    """
    Fysikens konstanter i `K_*`:s ordning, lästa vid anropet ur `agent`,
    där `Body.step` läser dem (de kommer ursprungligen ur `phenotype.py`).
    """
    import agent as _ag
    return np.array([
        _ag.LEAN_DM_FRAC, _ag.GLYCOGEN_WATER_PER_KG, _ag.ADIPOSE_LIPID_FRAC,
        _ag.FETUS_DM_FRAC, _ag.E_GLYCOGEN_J_PER_KG, _ag.E_LIPID_J_PER_KG,
        _ag.E_PROTEIN_J_PER_KG, _ag.N_PER_KG_PROTEIN, _ag.ENDOGENOUS_N_PER_J,
        _ag.GROWTH_MATURE_FRAC,
    ], dtype=np.float64)
