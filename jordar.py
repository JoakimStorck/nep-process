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
    """
    namn: str
    alfa_per_cm: float
    n: float
    theta_s: float
    theta_r: float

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


# Gilat sandy loam: den av Assoulines 23 jordar vars TAW (163 mm över 1 m
# rötter) och TEW (18,9 mm, Ze = 0,10 m) stämmer med dagens hink och ytskikt
# och ligger inom FAO:s intervall för texturen (geologin 7.11). En anpassning
# till modellens tal, inte en uppmätt plats.
GILAT = VanGenuchten("Gilat sandy loam", alfa_per_cm=0.0115, n=1.50,
                     theta_s=0.44, theta_r=0.02)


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

