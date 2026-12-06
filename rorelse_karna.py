"""
Rörelsens integrering i en numbakärna över alla djur (P12 E2, 0408).

`Agent._integrate_motion` och rörelsedelen av `Agent.execute_action_plan`
äger semantiken. Kärnan gör samma räkning i samma ordning, djur för djur,
och ska vara bitlik med dem (prövad med `runs/takter/rorelsekoll.py`, med
bitprovet och med sluttillståndet bitvis). Samma grund som kroppens kärna
(`kropp_karna.py`, 0406):
- uttrycken i samma ordning;
- `max` och `min` med Pythons semantik;
- `math`-funktionerna till samma libm;
- inga importerade konstanter.

Det som är eget här:
- **Cellen för en punkt** räknas som `Grid.cell_of`, den skalära vägen, med
  Pythons `round` (jämnt vid lika, alltså `np.rint`) och −1 utanför
  regionen. Ett negativt cellindex läser från slutet av fältet, som Pythons
  indexering gör.
- **Lutningen** läses ur `World._grad_x`/`_grad_y`, som är float32. Numpy
  räknar då `gx[c] * cos(h)` i float32 (Pythons flyttal är svagt typat), och
  kärnan gör samma sak med uttryckliga float32.
- **Brusets slumptal** dras av anroparen i djurens ordning
  (`rng.normal(0, 1, size=n)` ger samma ström som n enskilda drag) och
  kommer in som `Z`.
- **Målets avstånd och bäring** (`math.hypot`, `math.atan2`) räknas av
  anroparen i Python: CPythons `hypot` är inte libm:s. De beror bara på
  målet och startpunkten.
- `Agent._signed_angle` är `(a + π) % 2π − π` med Pythons `%`, som numba
  följer för flyttal.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

# --- Indata per djur (X) ------------------------------------------------------
(X_X, X_Y, X_HEAD, X_FG, X_M, X_M_PEAK, X_D, X_A, X_TURN, X_THRUST, X_ALLOW,
 X_EXPLORE, X_MAL_TYP, X_MAL_LANGD, X_MAL_HEAD, X_DRIFT_DX, X_DRIFT_DY,
 X_PATH, X_DISP_X, X_DISP_Y, X_SOC_FLAGGA, X_SOC) = range(22)
NX = 22

# --- Parametrar per djur (R), konstanta under djurets liv --------------------
R_NAMN = (
    "v_weak_min", "starve_mass_ok_frac", "svaghet_crit", "D_max",
    "v_travel_ref", "v_ref_mass_kg", "v_mass_exp", "water_drag_gain",
    "slope_ref", "climb_gain", "descend_gain", "dir_tau_local", "tau_dir_feno",
    "kostnad_rackvidd", "cot_k", "cot_mass_exp", "forage_ref_mass_kg",
    "forage_mass_exp", "forage_path_rate", "water_depth_floor", "rho",
    "buoyancy",
)
NR = len(R_NAMN)
(R_V_WEAK_MIN, R_OK, R_CRIT, R_D_MAX, R_V_REF, R_V_REF_M, R_V_EXP, R_DRAG,
 R_SLOPE_REF, R_CLIMB, R_DESCEND, R_TAU_LOCAL, R_TAU_FENO, R_KOST_RACK,
 R_COT_K, R_COT_EXP, R_FORAGE_REF, R_FORAGE_EXP, R_FORAGE_RATE,
 R_DEPTH_FLOOR, R_RHO, R_BUOY) = range(NR)

# --- Utdata per djur (U) ------------------------------------------------------
(U_X, U_Y, U_HEAD, U_SPEED, U_E_MOVE, U_V_EGEN, U_MV_DIR, U_MV_SD,
 U_MV_STEP, U_PATH, U_DISP_X, U_DISP_Y, U_UTVANDRAD, U_DRIFT_NOLL) = range(14)
NU = 14

# --- Konstanter (C) -----------------------------------------------------------
(C_DT, C_LEAN, C_LENGTH_UNIT, C_SUBM, C_CW, C_RH, C_SQRT3, C_W, C_H,
 C_HAR_DRAN, C_HAR_GRAD) = range(11)
NC = 11


@njit(inline="always")
def _pmax(a, b):
    return b if b > a else a


@njit(inline="always")
def _pmin(a, b):
    return b if b < a else a


@njit(inline="always")
def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


@njit(inline="always")
def _signed_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@njit
def _cell_of(x, y, C, rc_cell):
    """`Grid.cell_of` på den öppna regionen: −1 utanför."""
    W = int(C[C_W])
    H = int(C[C_H])
    cw = C[C_CW]
    rh = C[C_RH]
    sq3 = C[C_SQRT3]
    xs = x - 0.5 * cw
    ys = y - 0.5 * rh
    R = cw / sq3
    qf = (sq3 / 3.0 * xs - ys / 3.0) / R
    rf = (2.0 / 3.0 * ys) / R
    yf = -qf - rf
    rx = np.rint(qf)
    ry = np.rint(yf)
    rz = np.rint(rf)
    dx = abs(rx - qf)
    dy = abs(ry - yf)
    dz = abs(rz - rf)
    if dx > dy and dx > dz:
        rx = -ry - rz
    elif dz > dy:
        rz = -rx - ry
    q = np.int64(rx)
    r = np.int64(rz)
    col = q + ((r - (r & 1)) // 2)
    if 0 <= r < H and 0 <= col < W:
        return np.int64(rc_cell[r * W + col])
    return np.int64(-1)


@njit(inline="always")
def _index(c, n):
    # Pythons negativa index: −1 är sista cellen.
    return c + n if c < 0 else c


@njit
def rorelse_kernel(X, Rm, Z, C, rc_cell, water, gx, gy, U):
    """
    Rörelsedelen av `Agent.execute_action_plan` för varje rad i `X`:
    `_integrate_motion` och utvandringens kontroll. Skriver utdata i `U`
    (`U_*`); `U_UTVANDRAD` och `U_DRIFT_NOLL` är 0 eller 1.
    """
    n = X.shape[0]
    dt = C[C_DT]
    LEAN = C[C_LEAN]
    nw = water.shape[0]
    for i in range(n):
        x = X[i]
        p = Rm[i]
        o = U[i]
        x0 = x[X_X]
        y0 = x[X_Y]
        heading = x[X_HEAD]

        fatigue = x[X_FG]
        fatigue_factor = _clamp(1.0 - 0.9 * fatigue, 0.05, 1.0)
        # `Body.move_factor()`: konditionen gånger den funktionella andelen.
        peak = x[X_M_PEAK]
        if peak <= 1e-9:
            w = 1.0
        else:
            m_rel = x[X_M] / peak
            m_ok = p[R_OK]
            m_crit = p[R_CRIT]
            if m_rel >= m_ok:
                mu = 0.0
            elif m_rel <= m_crit:
                mu = 1.0
            else:
                mu = (m_ok - m_rel) / _pmax(m_ok - m_crit, 1e-9)
            w = 1.0 - mu
        avmagring = p[R_V_WEAK_MIN] + (1.0 - p[R_V_WEAK_MIN]) * w
        d_f = (x[X_D] + x[X_A]) / _pmax(1e-9, p[R_D_MAX])
        funk = _clamp(1.0 - d_f, 0.0, 1.0)
        weak_move = avmagring * funk
        u = _clamp(x[X_ALLOW] * x[X_THRUST] * fatigue_factor * weak_move,
                   0.0, 1.0)
        M_lean = x[X_M] / LEAN
        M_pre = _pmax(1e-9, M_lean)
        Mv = _pmax(1e-9, M_lean)
        v_egen = p[R_V_REF] * (Mv / _pmax(1e-9, p[R_V_REF_M])) ** p[R_V_EXP]

        # Kroppens djup (`Agent._body_depth`).
        m_bd = _pmax(1e-9, M_lean)
        bd = (m_bd / p[R_RHO]) ** (1.0 / 3.0) / C[C_LENGTH_UNIT]
        body_depth = _pmax(p[R_DEPTH_FLOOR], bd)

        # `_water_factor()`
        w_fac = 0.0
        c0 = np.int64(-1)
        if C[C_HAR_DRAN] != 0.0:
            c0 = _cell_of(x0, y0, C, rc_cell)
            d = np.float64(water[_index(c0, nw)])
            if d <= C[C_SUBM]:
                w_fac = 0.0
            else:
                depth = d / body_depth
                if depth > 1.0:
                    depth = 1.0
                w_fac = depth * (1.0 - p[R_BUOY])

        # `_slope_along_heading()`
        s_along = 0.0
        if C[C_HAR_DRAN] != 0.0 and C[C_HAR_GRAD] != 0.0:
            ci = _index(c0, gx.shape[0])
            s32 = (gx[ci] * np.float32(math.cos(heading))
                   + gy[ci] * np.float32(math.sin(heading)))
            s_along = np.float64(s32)
        smult_cot = 1.0
        if s_along != 0.0:
            sref = _pmax(1e-9, p[R_SLOPE_REF])
            r = s_along / sref
            if r > 1.0:
                r = 1.0
            elif r < -1.0:
                r = -1.0
            if r > 0.0:
                smult = 1.0 + p[R_CLIMB] * r
            else:
                smult = 1.0 + p[R_DESCEND] * r
            if smult < 0.1:
                smult = 0.1
            smult_cot = smult
        motst_fart = 1.0
        if w_fac > 0.0:
            motst_fart *= 1.0 + p[R_DRAG] * w_fac
        if s_along != 0.0:
            motst_fart *= _pmax(0.1, smult_cot)
        speed = _pmax(0.0, u * v_egen / _pmax(1e-9, motst_fart))

        d_steer = _clamp(x[X_ALLOW] * x[X_TURN], -1.0, 1.0) * math.pi
        tau_local = _pmax(1e-6, p[R_TAU_LOCAL])
        tau_run = _pmax(tau_local, p[R_TAU_FENO])
        e = _clamp(x[X_EXPLORE], 0.0, 1.0)
        if x[X_SOC_FLAGGA] != 0.0:
            e *= 1.0 - _clamp(2.0 * (x[X_SOC] - 0.5), 0.0, 1.0)
        tau_dir = tau_local + (tau_run - tau_local) * e
        o[U_MV_DIR] = _signed_angle(heading + d_steer)
        o[U_MV_SD] = math.sqrt(2.0 * dt / tau_dir)
        d_noise = math.sqrt(2.0 * dt / tau_dir) * Z[i]
        heading = _signed_angle(heading + d_steer + d_noise)

        langd = abs(dt * speed)
        mal_typ = x[X_MAL_TYP]
        if mal_typ == 1.0:
            langd = 0.0
        elif mal_typ == 2.0:
            langd = x[X_MAL_LANGD]
            if langd > 0.0:
                heading = x[X_MAL_HEAD]

        delsteg = _pmax(1.0, p[R_KOST_RACK] * 0.5)
        if langd > 0.0:
            # `int(min(8.0, math.ceil(v)))`
            cc = np.ceil(langd / delsteg)
            n_del = np.int64(cc) if cc < 8.0 else np.int64(8)
        else:
            n_del = np.int64(0)
        gick = 0.0
        cx = x0
        cy = y0
        ref_djup = _pmax(1e-9, body_depth)
        for _k in range(n_del):
            dd = langd / n_del
            nx = cx + dd * math.cos(heading)
            ny = cy + dd * math.sin(heading)
            c = _cell_of(nx, ny, C, rc_cell)
            if c >= 0 and np.float64(water[c]) > ref_djup:
                break
            cx = nx
            cy = ny
            gick += dd
        speed = gick / dt if dt > 0.0 else 0.0
        step_x = gick * math.cos(heading)
        step_y = gick * math.sin(heading)
        o[U_MV_STEP] = abs(dt * speed)
        o[U_PATH] = x[X_PATH] + abs(dt * speed)
        disp_x = x[X_DISP_X] + step_x
        disp_y = x[X_DISP_Y] + step_y
        ddx = x[X_DRIFT_DX]
        ddy = x[X_DRIFT_DY]
        o[U_DRIFT_NOLL] = 0.0
        if ddx != 0.0 or ddy != 0.0:
            disp_x += ddx
            disp_y += ddy
            o[U_DRIFT_NOLL] = 1.0
        o[U_DISP_X] = disp_x
        o[U_DISP_Y] = disp_y

        cot = p[R_COT_K] * (M_pre ** p[R_COT_EXP])
        # `_bansträcka(dt)`
        Mb = _pmax(1e-9, M_lean)
        Mb_ref = _pmax(1e-9, p[R_FORAGE_REF])
        skala = (Mb / Mb_ref) ** p[R_FORAGE_EXP]
        banstracka = _pmax(0.0, p[R_FORAGE_RATE] * dt * skala * funk)
        stracka_lu = banstracka + _pmax(0.0, gick)
        motstand = 1.0
        if w_fac > 0.0:
            motstand *= 1.0 + p[R_DRAG] * w_fac
        if s_along != 0.0:
            motstand *= _pmax(0.1, smult_cot)
        E_move = cot * M_pre * stracka_lu * C[C_LENGTH_UNIT] * motstand
        nyx = x0 + step_x + ddx
        nyy = y0 + step_y + ddy

        # Utvandringen (`execute_action_plan`): utanför regionen går djuret
        # tillbaka till startpunkten och flaggas.
        o[U_UTVANDRAD] = 0.0
        if _cell_of(nyx, nyy, C, rc_cell) < 0:
            o[U_UTVANDRAD] = 1.0
            nyx = x0
            nyy = y0
        o[U_X] = nyx
        o[U_Y] = nyy
        o[U_HEAD] = heading
        o[U_SPEED] = speed
        o[U_E_MOVE] = E_move
        o[U_V_EGEN] = v_egen


# --- Python-sidan -------------------------------------------------------------

@njit(cache=True)
def vatten_kernel(T, P, rr, k_x, k_y, k_M, p_rho, p_floor, p_buoy, C,
                  rc_cell, water, ut):
    """
    `Agent._water_factor` för alla djur på faunans tabell (0447): hur
    mycket vattnet hindrar kroppen där den står, i [0, 1]. Samma räkning
    som i `rorelse_kernel`, på läget efter rörelsen. `C` är rörelsens
    konstanter; anroparen har redan prövat att världen har vatten.
    """
    nw = water.shape[0]
    for i in range(rr.shape[0]):
        r = rr[i]
        c0 = _cell_of(T[r, k_x], T[r, k_y], C, rc_cell)
        d = np.float64(water[_index(c0, nw)])
        if d <= C[C_SUBM]:
            ut[i] = 0.0
            continue
        m_bd = _pmax(1e-9, T[r, k_M] / C[C_LEAN])
        bd = (m_bd / P[r, p_rho]) ** (1.0 / 3.0) / C[C_LENGTH_UNIT]
        body_depth = _pmax(P[r, p_floor], bd)
        depth = d / body_depth
        if depth > 1.0:
            depth = 1.0
        ut[i] = depth * (1.0 - P[r, p_buoy])


@njit(cache=True)
def djup_kernel(T, P, rr, k_M, p_rho, p_floor, lean, length_unit, ut):
    """
    `Agent._body_depth` för alla djur på faunans tabell (0451): kroppens
    djup i längdenheter, samma räkning som i `rorelse_kernel` och
    `vatten_kernel`. `lean` är `LEAN_DM_FRAC` och `length_unit`
    `LENGTH_UNIT_M`, givna som argument.
    """
    for i in range(rr.shape[0]):
        r = rr[i]
        m_bd = _pmax(1e-9, T[r, k_M] / lean)
        bd = (m_bd / P[r, p_rho]) ** (1.0 / 3.0) / length_unit
        ut[i] = _pmax(P[r, p_floor], bd)


def parametrar(a) -> np.ndarray:
    """
    Kärnans parametrar för ett djur, i `R_NAMN`:s ordning, med samma förval
    som rörelsen läser dem med. Cachas på djuret så länge fenotypen och `AP`
    är samma objekt.
    """
    pheno = a.pheno
    AP = a.AP
    c = getattr(a, "_rorelse_par", None)
    if c is not None and c[0] is pheno and c[1] is AP:
        return c[2]
    from phenotype import body_density, WATER_DENSITY
    BAP = a.body.AP
    g = getattr
    v = [
        BAP.v_weak_min, g(BAP, "starve_mass_ok_frac", 0.85),
        g(BAP, "starve_mass_crit_frac", 0.65), BAP.D_max,
        BAP.v_travel_ref, BAP.v_ref_mass_kg, BAP.v_mass_exp,
        AP.water_drag_gain, AP.slope_ref, AP.climb_gain, AP.descend_gain,
        AP.dir_tau_local, a.pheno_dir_tau(), AP.kostnad_rackvidd, AP.cot_k,
        AP.cot_mass_exp, AP.forage_ref_mass_kg, AP.forage_mass_exp,
        AP.forage_path_rate, AP.water_depth_floor,
        body_density(float(g(pheno, "structure", 0.25))) * WATER_DENSITY,
        g(pheno, "buoyancy", 0.0),
    ]
    assert len(v) == NR
    arr = np.array([float(t) for t in v], dtype=np.float64)
    a._rorelse_par = (pheno, AP, arr)
    return arr
