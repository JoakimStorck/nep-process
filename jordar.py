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
    """
    namn: str
    taw_mm: float
    tew_mm: float
    rew_mm: float


def jordarter(WP) -> tuple[Jordart, ...]:
    """Tabellen. Rad 0, `dagens`, tar sina tal ur `WP` (se modulens text)."""
    return (
        Jordart(
            namn="dagens",
            taw_mm=float(WP.soil_capacity),
            tew_mm=float(WP.ytans_tew_mm),
            rew_mm=float(WP.ytans_rew_mm),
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
