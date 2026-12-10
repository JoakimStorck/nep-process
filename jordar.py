"""
Jordarterna: en tabell med en rad per jordart och en karta `jord_id` per cell
(docs/geologin-och-vattnet.md 7.11, paket P13 steg J1).

Markpasset och dess läsare tar hinkens tal per cell genom uppslag på
`jord_id`, i stället för tre skalärer ur `WorldParams`. Det gör att världen
kan täckas av olika jordarter. Modellen har ännu bara en, och kartan är
enhetlig.

**Dagens jord.** Den enda raden heter `dagens`, och dess tal är
`WorldParams.soil_capacity`, `ytans_tew_mm` och `ytans_rew_mm`, som förut:
150, 19 och 9 mm (FAO-56 ekv. 82 och tabell 19, refs/allen-1998.pdf, mitten
av intervallen för loam). De är kalibrerade mot dagens hink och inte
härledda ur en retentionskurva. Parametrarna i `WorldParams` äger talen för
den här raden, så att en körning med ändrad `soil_capacity` gör det den
gjorde förut. Kommande jordarter härleds ur van Genuchtens kurva (7.11), och
då får tabellen sina egna rader.

**Ägarskap.** `jord_id` skrivs en gång, när världen skapas. `taw_mm` per
cell och markpassets tabeller per jordart härleds ur kartan och tabellen vid
samma tillfälle och är inget tillstånd: ingen skriver dem under körningen.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


# Vattenpelarens höjd per MPa: 1 MPa / (ρ_vatten · g) = 101,97 m.
CM_PER_MPA = 1.0e6 / (1000.0 * 9.80665) * 100.0
# Vissningsgränsen, 15 atmosfärer ≈ 1,52 MPa (Richards 1954, s. 22–23,
# refs/richards-1954.pdf).
VISSNING_MPA = 15.0 * 0.101325


@dataclass(frozen=True)
class VanGenuchten:
    """
    Retentionskurvan `Se = [1 + (α|ψ|)^n]^(−m)`, m = 1 − 1/n, med
    `θ = θr + (θs − θr) · Se` (van Genuchten 1980). Parametrarna ur Assouline
    & Or 2014 (refs/assouline-2014.pdf), tabell 1, s. 4789.

    `ksat_cm_dygn` är den mättade ledningsförmågan, ur samma rad i samma
    tabell (0535). Med Mualems form ger den ledningsförmågan
    `K(Se) = Ks Se^0,5 [1 − (1 − Se^(1/m))^m]²` (samma artikel) och
    matrisflödespotentialen Φ, som Gardners tak läser (0539). Utan Ksat har
    jorden inget tak.
    """
    namn: str
    alfa_per_cm: float
    n: float
    theta_s: float
    theta_r: float
    ksat_cm_dygn: float | None = None

    def theta(self, psi_cm):
        """Vattenhalten (m³/m³) vid sugtrycket `psi_cm` (cm vattenpelare, ≥ 0)."""
        m = 1.0 - 1.0 / self.n
        return self.theta_r + (self.theta_s - self.theta_r) * (
            1.0 + (self.alfa_per_cm * np.asarray(psi_cm, dtype=np.float64)) ** self.n) ** (-m)

    def psi_mpa(self, theta):
        """Vattenpotentialen (MPa, ≤ 0) vid vattenhalten `theta`."""
        m = 1.0 - 1.0 / self.n
        se = np.clip((np.asarray(theta, dtype=np.float64) - self.theta_r)
                     / (self.theta_s - self.theta_r), 1e-12, 1.0)
        return -((se ** (-1.0 / m) - 1.0) ** (1.0 / self.n) / self.alfa_per_cm) / CM_PER_MPA

    def psi_fc_cm(self) -> float:
        """Fältkapacitetens sugtryck, `(1/α)·((n−1)/n)^((1−2n)/n)` (Assouline & Or ekv. 2)."""
        n = self.n
        return (1.0 / self.alfa_per_cm) * ((n - 1.0) / n) ** ((1.0 - 2.0 * n) / n)

    def theta_fc(self) -> float:
        return float(self.theta(self.psi_fc_cm()))

    def theta_wp(self) -> float:
        return float(self.theta(VISSNING_MPA * CM_PER_MPA))

    def ledningsformaga_m_s(self, psi_cm):
        """Mualems K (m/s) vid sugtrycket `psi_cm` (cm vattenpelare, ≥ 0)."""
        m = 1.0 - 1.0 / self.n
        se = (1.0 + (self.alfa_per_cm * np.asarray(psi_cm, dtype=np.float64)) ** self.n) ** (-m)
        ks = float(self.ksat_cm_dygn) / 100.0 / 86400.0
        return ks * np.sqrt(se) * (1.0 - (1.0 - se ** (1.0 / m)) ** m) ** 2

    def matrisflodet(self, psi_mpa):
        """
        Matrisflödespotentialen `Φ(Ψ) = ∫_h^∞ K(h') dh'` i m²/s, där h är
        sugtrycket i meter vid `psi_mpa` (≤ 0). Gardners flöde mellan två
        potentialer är skillnaden i Φ (Sperry m.fl. 1998 ekv. 6,
        refs/sperry-1998.pdf). Ur en tabell över ln h, se `_phi_tabell`.
        """
        ln_h, phi = _phi_tabell(self)
        h = np.maximum(-np.asarray(psi_mpa, dtype=np.float64) * CM_PER_MPA / 100.0, 1e-300)
        return np.interp(np.log(h), ln_h, phi)

    def ytans_psi_mpa(self, underskott_mm, tew_mm):
        """
        Ytskiktets vattenpotential (MPa) ur FAO:s underskott D. Ytskiktet går
        från fältkapaciteten vid D = 0 till halva vissningsgränsens vattenhalt
        vid D = TEW (FAO-56 ekv. 73, refs/allen-1998.pdf), linjärt i D.
        """
        f = self.theta_fc()
        t = f - (np.asarray(underskott_mm, dtype=np.float64) / tew_mm) * (f - 0.5 * self.theta_wp())
        return self.psi_mpa(t)

    def rotzonens_psi_mpa(self, markvatten_mm, taw_mm):
        """Rotzonens vattenpotential (MPa) ur hinken: 0 mm är vissningsgränsen, TAW fältkapaciteten."""
        w, f = self.theta_wp(), self.theta_fc()
        return self.psi_mpa(w + (np.asarray(markvatten_mm, dtype=np.float64) / taw_mm) * (f - w))


@lru_cache(maxsize=None)
def _phi_tabell(kurva: VanGenuchten):
    """
    Φ som tabell över ln h, h i meter från 1e-4 till 1e5 (−1 kPa till
    −980 MPa), 20 001 punkter. Integralen tas med trapetsregeln i ln h,
    `∫ K dh = ∫ K h d(ln h)`, bakifrån från den torra änden, där K är
    försumbart.
    """
    ln_h = np.linspace(np.log(1e-4), np.log(1e5), 20001)
    h = np.exp(ln_h)
    f = kurva.ledningsformaga_m_s(h * 100.0) * h
    seg = 0.5 * (f[1:] + f[:-1]) * np.diff(ln_h)
    phi = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    return ln_h, phi


# Gilat sandy loam: den av Assoulines 23 jordar vars TAW (163 mm över 1 m
# rötter) och TEW (18,9 mm, Ze = 0,10 m) stämmer med dagens hink och ytskikt
# och ligger inom FAO:s intervall för texturen (geologin 7.11). En anpassning
# till modellens tal, inte en uppmätt plats. Ksat 660,1 cm/d ur samma rad
# (0535).
GILAT = VanGenuchten("Gilat sandy loam", alfa_per_cm=0.0115, n=1.50,
                     theta_s=0.44, theta_r=0.02, ksat_cm_dygn=660.1)


@dataclass(frozen=True)
class Jordart:
    """
    En jordarts tal för markpasset, alla i mm vattenpelare.

    - `taw_mm`: det tillgängliga vattnet i rotzonen, `1000 · (θFC − θWP) · Zr`
      (FAO-56 ekv. 82). Hinkens storlek: noll är vissningsgränsen,
      `taw_mm` är fältkapaciteten.
    - `tew_mm`: det som alls kan avdunsta ur ytskiktet,
      `1000 · (θFC − 0,5 · θWP) · Ze` (FAO-56 ekv. 73).
    - `rew_mm`: det som avdunstar med full takt ur ytskiktet (FAO-56
      tabell 19).
    - `taw_yta_mm`: ytskiktets del av TAW, `1000 · (θFC − θWP) · Ze` ur
      kurvan (0512, docs/vaxternas-livscykel.md 10.12). Rotzonens två lager
      är ytan, `taw_yta_mm`, och djupet, `taw_mm − taw_yta_mm`. Skillnaden
      `tew_mm − taw_yta_mm` är vatten under vissningsgränsen i ytan, som
      bara avdunstningen når.
    """
    namn: str
    taw_mm: float
    tew_mm: float
    rew_mm: float
    taw_yta_mm: float = 0.0
    # Retentionskurvan, för vattenpotentialen. Läses i dag bara av mätningen
    # (P13 J2); groningen (G1) blir den första läsaren i simuleringen.
    kurva: VanGenuchten | None = None


# Ytskiktets djup Ze, m: FAO-56:s 0,10–0,15 m (tabell 19, s. 144,
# refs/allen-1998.pdf), den undre gränsen, som `ytans_tew_mm` är räknad för.
ZE_M = 0.10


def _taw_yta(kurva, taw_mm: float, tew_mm: float) -> float:
    """Ytskiktets del av TAW, `1000 · (θFC − θWP) · Ze`, högst TAW och TEW."""
    if kurva is None:
        return min(taw_mm, tew_mm)
    v = 1000.0 * (kurva.theta_fc() - kurva.theta_wp()) * ZE_M
    return float(min(v, taw_mm, tew_mm))


def jordarter(WP) -> tuple[Jordart, ...]:
    """Tabellen. Rad 0, `dagens`, tar sina tal ur `WP` (se modulens text)."""
    taw, tew = float(WP.soil_capacity), float(WP.ytans_tew_mm)
    return (
        Jordart(
            namn="dagens",
            taw_mm=taw,
            tew_mm=tew,
            rew_mm=float(WP.ytans_rew_mm),
            taw_yta_mm=_taw_yta(GILAT, taw, tew),
            kurva=GILAT,
        ),
    )


def enhetlig_karta(n_celler: int) -> np.ndarray:
    """Kartan när hela världen har samma jord: rad 0 överallt."""
    return np.zeros(int(n_celler), dtype=np.uint8)


def markpassets_tabeller(tabell: tuple[Jordart, ...]
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Tabellerna per jordart som markpasset slår upp i med `jord_id`:
    `(taw, tew, rew, 1/(tew − rew))`, float64.

    Inversen räknas här, en gång per jordart, och inte i kärnan. Med de
    skalärer tabellerna ersatte lyfte fastmath ut inversen ur loopen och
    multiplicerade med den; räknad i kärnan per cell viker LLVM ihop
    multiplikationen till en division, och den sista biten flyttar sig
    (hydro.soil_pass). Har en jordart tew = rew blir inversen oändlig, men
    då används den aldrig: kärnan når bara grenen när rew < D < tew.
    """
    taw = np.array([j.taw_mm for j in tabell], dtype=np.float64)
    tew = np.array([j.tew_mm for j in tabell], dtype=np.float64)
    rew = np.array([j.rew_mm for j in tabell], dtype=np.float64)
    with np.errstate(divide="ignore"):
        krinv = 1.0 / (tew - rew)
    return taw, tew, rew, krinv


def ytans_taw_tabell(tabell: tuple[Jordart, ...]) -> np.ndarray:
    """Ytskiktets del av TAW per jordart, mm, float64 (0512)."""
    return np.array([j.taw_yta_mm for j in tabell], dtype=np.float64)


# Punkter i Gardners tabeller (0539). Tabellen är linjär i lagrets fyllnad.
# Med 4 097 punkter är interpolationens fel i ΔΦ högst 0,013 % utom inom
# 0,1 % av fyllnaden närmast vissningsgränsen, där ΔΦ är nära noll (uppmätt
# mot direkt räkning för Gilat, 200 000 slumpade punkter). Φ ur
# `_phi_tabell` stämmer med en integration på hundra gånger tätare nät till
# 1e-6.
GARDNER_PUNKTER = 4097
# Φ där jorden saknar Ksat: så stort att taket aldrig binder.
GARDNER_UTAN_TAK = 1.0e30


def gardners_tabeller(tabell: tuple[Jordart, ...], n: int = GARDNER_PUNKTER
                      ) -> tuple[np.ndarray, np.ndarray]:
    """
    Gardners tak (0539, docs/vaxternas-livscykel.md 10.12): ΔΦ = Φ(Ψ) −
    Φ(Ψ_min) i m²/s per jordart, som tabeller `[jordart, punkt]` över
    lagrets tillstånd x från 0 till 1 i n jämna steg, float64. Ψ_min är
    vissningsgränsen (beslutat i 0535), där hinken är tom.
    - Ytan: x = D/TEW, och Ψ ur `ytans_psi_mpa`. Bortom TAW_yta/TEW är
      ytan under vissningsgränsen, och ΔΦ är noll.
    - Lagren under: x = W/TAW_lager, och Ψ ur `rotzonens_psi_mpa`.
    En jordart utan kurva eller Ksat får `GARDNER_UTAN_TAK`.
    """
    x = np.linspace(0.0, 1.0, int(n))
    yta = np.full((len(tabell), x.size), GARDNER_UTAN_TAK)
    lag = np.full((len(tabell), x.size), GARDNER_UTAN_TAK)
    for r, j in enumerate(tabell):
        kv = j.kurva
        if kv is None or kv.ksat_cm_dygn is None:
            continue
        phi_min = float(kv.matrisflodet(-VISSNING_MPA))
        yta[r] = np.maximum(0.0, kv.matrisflodet(kv.ytans_psi_mpa(x, 1.0)) - phi_min)
        lag[r] = np.maximum(0.0, kv.matrisflodet(kv.rotzonens_psi_mpa(x, 1.0)) - phi_min)
        yta[r, x * j.tew_mm >= j.taw_yta_mm] = 0.0
        lag[r, 0] = 0.0
    return yta, lag


def gardners_invers(tabell: tuple[Jordart, ...], n: int = GARDNER_PUNKTER
                    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Inversen till Gardners ΔΦ (0547): plantans Ψ i gryningen ur det vägda
    ΔΦ = Φ(Ψ_p) − Φ(Ψ_min). Två tabeller `[jordart, punkt]`, ΔΦ (m²/s,
    stigande) och Ψ (MPa), med Ψ från vissningsgränsen till
    fältkapaciteten, jämnt i ln(−Ψ). Uppslagningen är linjär i ΔΦ. En
    jordart utan kurva eller Ksat får Ψ = 0 överallt, alltså ingen stress.
    """
    dphi = np.tile(np.linspace(0.0, 1.0, int(n)), (len(tabell), 1))
    psi = np.zeros((len(tabell), int(n)))
    for r, j in enumerate(tabell):
        kv = j.kurva
        if kv is None or kv.ksat_cm_dygn is None:
            continue
        psi_fc = kv.psi_fc_cm() / CM_PER_MPA
        ps = -np.exp(np.linspace(np.log(VISSNING_MPA), np.log(psi_fc), int(n)))
        phi_min = float(kv.matrisflodet(-VISSNING_MPA))
        d = np.maximum(0.0, kv.matrisflodet(ps) - phi_min)
        d[0] = 0.0
        dphi[r] = np.maximum.accumulate(d)
        psi[r] = ps
    return dphi, psi


# Näringens diffusion till rötterna som nollsänkor (beslut 14, 0551; byggt
# i 0552): de Willigen & van Noordwijk 1987 (refs/dewilligen-1987.pdf),
# tabell 9.2 s. 123, talen för kväve. D är diffusionskoefficienten i jorden
# (cm²/dygn) och Θβ buffertkapaciteten (vattenhalten 0,3 och ingen
# adsorption, K_a = 0).
NARING_D_CM2_DYGN = 0.1
NARING_THETA_BETA = 0.3


def nollsankans_takt(lv_cm, r0_cm, d=NARING_D_CM2_DYGN, theta_beta=NARING_THETA_BETA):
    """
    Takten k (per dygn) med vilken cellens näringspool töms av jämnt
    fördelade rötter som nollsänkor (0552; de Willigen & van Noordwijk 1987,
    ekv. 12.8 s. 184 och 9.19 s. 125): `k = D / (R₀² Θβ G(ρ, 0))` med
    `G(ρ,0) = ½ [(1 − 3ρ²)/4 + ρ⁴ ln ρ / (ρ² − 1)]`, ρ = R₁/R₀ och
    R₁ = (π L_v)^−½, samma cylinder som Gardners r_s. `lv_cm` i cm/cm³ och
    `r0_cm` i cm, arrayer. ρ hålls över 2, ett numeriskt skydd som rötterna
    når först vid L_v = 1/(4π R₀²), över 100 cm/cm³.
    """
    lv = np.asarray(lv_cm, dtype=np.float64)
    r0 = np.asarray(r0_cm, dtype=np.float64)
    rho = np.maximum((np.pi * lv) ** -0.5 / r0, 2.0)
    r2 = rho * rho
    G = 0.5 * ((1.0 - 3.0 * r2) / 4.0 + r2 * r2 * np.log(rho) / (r2 - 1.0))
    return d / (r0 * r0 * theta_beta * G)


def vatten_under_vissning_mm(tabell: tuple[Jordart, ...], lag_taw: np.ndarray) -> np.ndarray:
    """
    Vattnet under vissningsgränsen i rotzonen, mm per jordart (0552):
    `1000 · θ_WP · Zr`, med Zr summan av lagrens tjocklek
    (`lagrens_tjocklek_m`). Markvattnets totala mängd är detta plus det
    växttillgängliga (`World.soil_water`); näringens koncentration räknas mot
    summan. Utan kurva 0.
    """
    zr = lagrens_tjocklek_m(tabell, lag_taw).sum(axis=1)
    ut = np.zeros(len(tabell), dtype=np.float64)
    for r, j in enumerate(tabell):
        if j.kurva is not None:
            ut[r] = 1000.0 * j.kurva.theta_wp() * zr[r]
    return ut


def lagrens_tjocklek_m(tabell: tuple[Jordart, ...], lag_taw: np.ndarray) -> np.ndarray:
    """
    Lagrens tjocklek i meter per jordart, `[jordart, lager]` med ytan
    först (0539): TAW-delen delad med `1000 · (θFC − θWP)`. Ytan blir Ze och
    det understa lagret går till rotzonens botten. Rötternas täthet per
    volym (Gardners r_s) läser den. Utan kurva 1 m, som inte läses.
    """
    ut = np.ones((len(tabell), lag_taw.shape[1] + 1), dtype=np.float64)
    for r, j in enumerate(tabell):
        kv = j.kurva
        dth = (kv.theta_fc() - kv.theta_wp()) if kv is not None else 0.0
        if dth > 0.0:
            ut[r, 0] = j.taw_yta_mm / (1000.0 * dth)
            ut[r, 1:] = lag_taw[r] / (1000.0 * dth)
    return ut


def lagrens_taw(tabell: tuple[Jordart, ...], granser_m=()) -> np.ndarray:
    """
    Kapaciteten i mm för rotzonens lager under ytan, per jordart (0514),
    som `[jordart, lager]`, float64.

    Ytan är 0–Ze (`ZE_M`). `granser_m` är gränserna under den, i meter och
    stigande; rotzonens botten är `Zr = TAW / (1000 · (θFC − θWP))`, 0,92 m
    för `dagens`. Lager k mellan gränserna b_k och b_(k+1) rymmer
    `1000 · (θFC − θWP) · (b_(k+1) − b_k)`, avkortat vid Zr; det understa tar
    det som återstår av TAW, så att summan med ytan är exakt TAW. Utan
    gränser är det ett enda lager, djupet, `TAW − TAW_yta` (0512).
    """
    gr = [float(g) for g in granser_m]
    if any(b <= a for a, b in zip([ZE_M] + gr, gr)):
        raise ValueError(f"lagrens gränser måste stiga och ligga under Ze: {gr}")
    ut = np.zeros((len(tabell), len(gr) + 1), dtype=np.float64)
    for r, j in enumerate(tabell):
        kv = j.kurva
        dth = (kv.theta_fc() - kv.theta_wp()) if kv is not None else 0.0
        zr = j.taw_mm / (1000.0 * dth) if dth > 0.0 else ZE_M
        b = [ZE_M] + gr
        fylld = 0.0
        for k in range(len(gr)):
            ovre, undre = min(b[k], zr), min(b[k + 1], zr)
            v = 1000.0 * dth * max(0.0, undre - ovre)
            ut[r, k] = v
            fylld += v
        ut[r, len(gr)] = (j.taw_mm - j.taw_yta_mm) - fylld
    return ut


def rotzonens_djup_m(tabell: tuple[Jordart, ...]) -> np.ndarray:
    """Rotzonens botten Zr i meter per jordart, `TAW / (1000 · (θFC − θWP))`
    (0515); 0,92 m för `dagens`. Utan kurva Ze."""
    ut = []
    for j in tabell:
        kv = j.kurva
        dth = (kv.theta_fc() - kv.theta_wp()) if kv is not None else 0.0
        ut.append(j.taw_mm / (1000.0 * dth) if dth > 0.0 else ZE_M)
    return np.array(ut, dtype=np.float64)


def cellernas_taw(jord_id: np.ndarray, tabell: tuple[Jordart, ...]) -> np.ndarray:
    """
    Hinkens storlek TAW per cell i mm, ur kartan och tabellen. Läses av
    ruttningens återinfiltration, nedbrytarnas fuktfunktion, växternas
    vattenstress, rapporten och bilden; markpasset slår själv upp i
    tabellerna.

    Uppslaget ger exakt radens tal i float64, så att en enhetlig karta
    räknar bit för bit som skalären den ersätter.
    """
    jord_id = np.asarray(jord_id)
    if jord_id.size and int(jord_id.max()) >= len(tabell):
        raise ValueError(
            f"jord_id {int(jord_id.max())} saknar rad i tabellen ({len(tabell)} jordarter)")
    return np.array([j.taw_mm for j in tabell], dtype=np.float64)[jord_id]


# Upplösningen i ytans tabell över D/TEW. 256 steg ger ett största fel i Ψ
# på under 0,5 % i det band där fröna gror (−3 till 0 MPa) för Gilat.
YTANS_PSI_STEG = 256


def ytans_psi_tabell(tabell: tuple[Jordart, ...], steg: int = YTANS_PSI_STEG) -> np.ndarray:
    """
    Ytskiktets vattenpotential (MPa) per jordart som tabell över `D/TEW` i
    `steg + 1` jämna punkter från 0 till 1, formen `(jordarter, steg + 1)`.
    Världens groningssummor slår upp i den med linjär interpolation, så att
    kärnan slipper van Genuchtens potenser per cell och timme.
    """
    u = np.linspace(0.0, 1.0, int(steg) + 1)
    rader = []
    for j in tabell:
        if j.kurva is None:
            raise ValueError(f"jordarten {j.namn} saknar retentionskurva")
        rader.append(j.kurva.ytans_psi_mpa(u * j.tew_mm, j.tew_mm))
    return np.ascontiguousarray(np.array(rader, dtype=np.float64))

