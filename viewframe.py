"""
ViewFrame — det simuleringen visar, skilt från det simuleringen är.

Viewern läste tidigare `Population` direkt: den sonderade `store`-arrayer,
plockade attribut ur `Agent` och `Body` med getattr-kedjor och kände till
hur floran låg i slotarna. Det gjorde presentationen till en andra läsare
av kärnans interna form, och varje ändring i store:n riskerade att tyst
ändra bilden.

`ViewFrame` är snittet däremellan. Den innehåller bara det som ska ritas,
i den form det ska ritas, och ingenting som pekar tillbaka in i
simuleringen. Tre saker följer av det:

  * viewern går att köra mot en inspelad eller mottagen bildruta, inte
    bara mot ett levande `Population`
  * bildrutan går att serialisera och skicka över nätet, vilket är hela
    poängen med uppdelningen
  * flera viewers kan läsa samma bildruta utan att simuleringen märker
    det, eftersom den byggs en gång per tick och inte en gång per klient

Geometrin skickas inte. `Grid` härleder allt — grannmatris, cellcentrum,
bandlatituder — ur `width` och `height` i `__post_init__`, så mottagaren
rekonstruerar den exakt ur två heltal. Det är också det enda stället där
geometrin får finnas, och det gäller i mottagaränden lika mycket som i
sändaränden.

Normeringen sker här och inte i viewern. Skalorna är modellkonstanter —
`B_K`, frömassans intervall, vuxenmassans — och om viewern bar dem hade
de funnits i två exemplar. Här finns de en gång, och en mottagare behöver
inte känna till `WorldParams` för att rita rätt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from grid import Grid
from grid_karnor import plantplatser_kernel
from phenotype import LEAN_DM_FRAC, NERV_OMEGA, STJALK_TORRDENSITET, skott_hojd, skott_stod, skott_tabell

# 4: klienten förhandlar sitt synliga utsnitt med `cmd: "view"`, och servern
# packar anspråksrader bara för de cellerna. Frame-formatet är oförändrat —
# radarrayerna kunde alltid vara tomma — men förvalet är nu *inga* rader tills
# en klient bett om dem, så en klient från version 3 skulle tappa floran tyst.
# Handskakningen avvisar den i stället.
# 5: bildrutan bär terrängen och vattnet. `elevation01` är normerad över
# världens eget höjdspann med spannet som skalärer, och `wet_kind` klassar varje
# cell som land, fåra, sjö eller hav. Klassningen görs i världen och inte i
# viewern: trösklarna mellan de fyra hör till modellen, och en mottagare som
# räknade om dem ur djupet skulle rita en annan värld än den som simuleras.
# 6: höjden skickas en gång vid handskakningen i stället för i varje bildruta.
# Den är statisk, och att sända om den femton gånger i sekunden var två
# tredjedelar av det terrängen kostade på tråden. `wet_kind` och `soil01`
# stannar i bildrutan — sjönivåer och fåror ändras med årstiden.
# 7: bildrutan bär faunans sektorpercept och vinnande anspråk. `fauna_dir_food`
# är födoprofilen per riktningssektor i kroppsram, dietviktad i `Agent` där
# uttrycket redan finns — inte omräknad här, eftersom två exemplar av samma
# uttryck är hur styrningen och fysiken glider isär. 1013 mätte att
# arbitreringens `styrka · cos(Δ)` är en cosinus och inte ett fält; det är
# profilen *före* kollapsen som bär världen, och det är den som ritas.
# 8: bildrutan bär faunans synvidd. Utan den kan viewern inte rita kilarna i
# den skala djuret faktiskt ser, och en halo som inte går att lägga mot
# terrängen säger inte vad djuret ser — bara att det ser något.
# 9: bildrutan bär de tre återstående sektorkanalerna och övergångens tre tal.
#
# Temperatur och artfränder har beräknats per sektor sedan länge och aldrig
# visats; beslutsprofilen sedan 1013. Med dem kan viewern stega mellan kanaler i
# stället för att ha en, och kulören kan bära **vilken kanal** i stället för
# vilket anspråk — ett anspråk är en bäring och hörde aldrig hemma i ett fält.
#
# `fauna_step`, `fauna_dir_mean` och `fauna_dir_sd` är övergångsfördelningens
# ingredienser: steglängd, medelriktning före brusdraget, och brusets vidd.
# Fördelningen över celler räknas i viewern och inte här — den är geometri, och
# geometrin ägs av `Grid` i mottagaränden lika mycket som i sändaränden.
# 10: djurens organism-id (`fauna_id`) och höjden i 16 bitar. Id:t behövs för
# att följa ett djur mellan två bildrutor och interpolera dess rörelse;
# radordningen duger inte, eftersom den följer slotarna och slotindex
# återanvänds (CLAUDE.md princip 5). Höjden i 8 bitar gav 0,13 m per steg i
# demovärlden men 4–8 m vid ett spann på 1–2 km, och en vy från marken ser
# det som terrasser (docs/bilden.md 8.3). Höjden skickas en gång per
# anslutning, så de 16 bitarna kostar 65 kB extra vid 256² och 4 MB vid 2048².
# 11: cellfälten går i rutor om 64×64 celler (docs/bilden.md 10.2, P9 A5).
# Bildrutan bär inga cellfält längre, bara skalärer, djur och anspråksrader;
# cellfälten skickas som rutor i tre grupper efter takt (`TILE_GROUPS`), i den
# nivå klienten bett om och bara när rutans version är nyare än den klienten
# har. Höjden lämnar den statiska posten och blir en rutgrupp som aldrig byter
# version. `claim_starts` (n_cells + 1 heltal, 16,8 MB vid 2048² även tom)
# skickas som de celler som har rader och deras antal.
# 12: buffertarna ligger på 8-byte-gränser (P9 A6), så att en webbläsare kan
# läsa dem direkt som `Float32Array` eller `BigInt64Array` utan kopia. Varje
# array i bildrutan bär sin plats (`o`) i nyttolasten, och i ett rutblock
# fylls varje fält ut till en multipel av åtta. Med självtestet på bär varje
# array och block sin Adler-32 (`k`) över byten på tråden, så att en mottagare
# kan visa att avkodningen gav samma byte som servern packade.
# 13: solen och instrålningen som skalärer (P9 A7): latituden, solens
# deklination, timvinkeln vid solnedgången och dygnets strålning vid
# atmosfärens topp och vid marken, ur `klimat.py`. Klienten ritar solen ur dem
# och bär ingen egen solmodell; bara tiden på dygnet är dess konvention,
# eftersom modellens minsta steg är dygnet.
# 14: vattenytans höjd per cell (`vattenyta01`) i rutgruppen `mark` (P9 B3),
# så att klienten kan lägga vattnet på havets, sjöns och fårans egen nivå i
# stället för att gissa den ur klassen.
# 15: djurets våta massa i kg (`fauna_massa_kg`, P9 B5), så att klienten kan
# rita kroppen i storlekskonventionen 0,33 · M^(1/3) m utan modellens M0.
# 16: närbandets plantor (P9 C1): id, plats, höjd, kronradie, bladandel och
# struktur per planta i de celler en klient bett om med kommandot `nara`
# (en cirkel kring kameran). 22 byte per planta; tomt när ingen frågar.
# 17: mellanbandets plantor (P9 C4) i rutgruppen `plantor`, med eget
# blockformat: antalet plantor och, per planta, plats i rutan, höjd och
# kronradie i 16 bitar och bladandel och struktur i 8 (`PLANT_SPEC`). Klienten
# ber om rutorna med `plantrutor`; servern tar en ny ögonblicksbild högst var
# `PLANTOR_VAR_S` sekund, och genast när en ny ruta begärs.
# 18: plantans ton (`flora_nara_ton`, och `ton` i plantblocket), ett tal ur id
# i 8 bitar, så att mottagarens färg och form blir desamma för samma planta i
# när- och mellanbandet; mellanbandet bär inget id.
# 21: plantans antal skott (`flora_nara_skott`, och `skott` i plantblocket),
# som log2 i 8 bitar (0–16, steg 1/16, alltså 4 % i antalet), så att
# mottagaren kan rita plantan som de skott den består av (0344, `skott_antal`).
# 22: skottets form ur mekaniken (`skott_form`): bladytan per skott med alla
# blad kvar och stjälkens diameter, båda som log2 i 8 bitar, i båda banden
# (`flora_nara_skott_yta`, `flora_nara_skott_d`; `skott_yta`, `skott_d` i
# plantblocket), så att mottagaren kan rita varje skott i sin storlek (0350).
# 23: kronskiktet per cell (C2, `kronskikt`): bladarealindex Λ och den
# bladviktade medelhöjden som log2 i rutgruppen `flora` (`kron_lai`,
# `kron_hojd`), så att mottagaren kan lyfta marken mot vegetationens höjd
# där de ritade skotten inte bär bladen (0356).
# 24: kronornas form och färg per cell (C3, `kronskikt`): den ytviktade
# kronradien som log2 (`kron_radie`), strukturen (`kron_struktur`) och
# bladandelen (`kron_bladandel`), vägda med kronornas yta (0358). Med Λ och
# höjden räcker de till Li & Strahlers geometrisk-optiska ljus.
# 25: de stående döda (0361) i bilden (0362): plantans skott räknas ur det
# stående skottet, levande plus döda, och varje planta bär de dödas andel av
# bladytan (`flora_nara_dod`, `dod` i `PLANT_SPEC`). Cellen bär de dödas
# bladarealindex (`kron_dod`), och kronskiktets höjd, radie, struktur och
# bladandel vägs med den stående bladytan.
# 26: kroppens delar per djur (0364, `docs/djurens-anatomi.md` 4), så att
# mottagaren kan rita kroppen efter förlagan: den magra våta massan
# (`fauna_mager_kg`), reservens våta massa (`fauna_reserv_kg`), ramen, alltså
# den magra våta massan vid kroppens topp (`fauna_ram_kg`), fostrets våta
# massa (`fauna_foster_kg`), askandelen (`fauna_askandel`) och moderns id för
# en unge som diar (`fauna_mor`, −1 annars).
# 27: flödena över regionens rand (0422): invandrade och utvandrade djur sedan
# start (`invandrade_total`, `utvandrade_total`), skalärer bredvid
# `births_total` och `deaths_total`, som bara räknar födslar och dödsfall i
# regionen.
PROTOCOL_VERSION = 27

# Buffertarnas gräns på tråden.
_ALIGN = 8


def _pad8(n: int) -> int:
    return (-int(n)) % _ALIGN

# Vattnets topologi per cell. Ordningen är bindande — den är värdet i
# `ViewFrame.wet_kind`.
WET_LAND = 0
WET_CHANNEL = 1
WET_LAKE = 2
WET_SEA = 3

# Traitaxlarna floran kan färgkodas på. Ordningen är bindande: den är
# kolumnordningen i `claim_trait` och den ordning tangenten T stegar i.
FLORA_TRAITS: tuple[str, ...] = ("temp_opt", "dispersal", "adult_mass", "growth")

# Normeringsintervall per traitaxel. `adult_mass` skalas med B_K och
# hanteras därför separat i `frame_from_pop`.
_TRAIT_RANGE = {
    "temp_opt": (-5.0, 35.0),
    "dispersal": (0.0002, 0.0200),
    "growth": (0.005, 0.050),
}

# Anspråken faunan kan vinna med. Ordningen är bindande — den är värdet i
# `ViewFrame.fauna_claim` och den ordning viewern färgar efter. Index 0 är
# "inget anspråk vann", vilket är ett verkligt utfall och inte en frånvaro.
FAUNA_CLAIMS: tuple[str, ...] = (
    "", "flykt", "svält", "nedkylning", "jakt", "parning", "födosök",
    "termoreglering", "flock", "sällskap",
)
_CLAIM_IDX = {namn: i for i, namn in enumerate(FAUNA_CLAIMS)}

TEMP_RANGE = (-10.0, 40.0)


# ---------------------------------------------------------------------------
# Plantans geometri — en ägare för stillbilden och vyn i realtid
# ---------------------------------------------------------------------------
#
# Flyttad hit från `platsbild.py` i 0298 (docs/bilden.md 3 och 10.3), så att
# varje bild som ritar en planta ritar samma planta. Modellen har i dag ingen
# höjd i meter, ingen krona och ingen plats inom cellen. Det som ritas är:
#
#   höjd     skottets höjd ur mekaniken, `phenotype.skott_hojd` (0344):
#            den ärvda höjden ett skott byggs för, eller lägre så länge
#            plantan väger mindre än ett skott. Samma höjd som ljuspasset
#            delar ljuset efter. Ersatte i 0341 Niklas & Enquists
#            `2,58 · M^0,264`, som gav varje planta samma styvhet.
#   täckning cellens täckta yta är 1 − exp(−k Λ) av cellen, med Λ och k ur
#            modellens ljuspass; varje planta får sin bladandel av den. Det är
#            modellens egen storhet: andelen ljus som inte når marken.
#   bladandel blad / (skott · (1 − s)), alltså hur mycket av bladen som finns
#            kvar efter bete och svält.
#
# Formen skickas som talen själva (höjd, krona, struktur, bladandel); hur de
# blir en form avgör mottagaren.

# Längdenheten är 10 m och cellarean 100 m² (docs/varldens-skala.md 1).
METER_PER_ENHET = 10.0
CELLAREA_M2 = 100.0


def vaxtgeometri(mass, root, struct, deficit, cell, n_cells, sla, B_K, k, dod=None, dod_s=None):
    """
    Höjd (m), kronradie (m), bladandel per planta, cellens täckning och de
    dödas andel av bladytan.

    `mass`, `root` och `deficit` i kg, `struct` som andel, `cell` som
    cellindex, `sla` i cellareor per kg delat med B_K som i ljuspasset, `k`
    ljusets utsläckningskoefficient. `dod` och `dod_s` är de stående dödas
    massa och strukturmassa (0361): plantan ritas som sitt stående skott,
    levande plus döda. Höjden och kronan räknas ur det, de döda bladen är
    `dod − dod_s`, och bladandelen är den stående bladytans andel av den som
    skulle stå utan bete. Utan `dod` är allt som före 0362.
    """
    m = np.maximum(1e-9, mass.astype(np.float64))
    shoot = np.maximum(0.0, m - root)
    blad = np.maximum(0.0, shoot * (1.0 - struct) - deficit)
    if dod is None:
        dod = np.zeros_like(shoot)
        dod_s = np.zeros_like(shoot)
    dod = np.asarray(dod, dtype=np.float64)
    dblad = np.maximum(0.0, dod - np.asarray(dod_s, dtype=np.float64))
    lam_p = sla * (blad + dblad) / B_K             # cellareor, som i ljuspasset
    lam_c = np.bincount(cell, weights=lam_p, minlength=n_cells)
    tack_c = 1.0 - np.exp(-k * lam_c)
    andel = np.where(lam_c[cell] > 0, lam_p / np.maximum(lam_c[cell], 1e-30), 0.0)
    yta = tack_c[cell] * andel * CELLAREA_M2
    L = skott_hojd(shoot + dod, struct)
    r = np.sqrt(yta / math.pi)
    full = shoot * (1.0 - struct) + dblad
    bladfrac = np.where(full > 0, (blad + dblad) / np.maximum(full, 1e-30), 0.0)
    dodfrac = np.where(blad + dblad > 0, dblad / np.maximum(blad + dblad, 1e-30), 0.0)
    return L, r, bladfrac, tack_c, dodfrac


# Plantans plats i cellen är modellens: `store.pos_x`/`pos_y`, satt vid
# födseln (0417, `docs/vaxternas-livscykel.md` 2). Ett frö står där det
# landade; en planta utan förälder likformigt i cellens sexhörning ur id
# (`grid_karnor.plantans_plats`, 0416). `plats_i_cellen` nedan är den senare
# regeln och läses bara av stillbilden för underlag sparade före 0417. Före
# 0416 var platsen bildens konvention, en skiva med radien 0,53 cellbredder.


def hash01(ids, salt):
    """Likformigt tal i [0, 1) ur id och salt (splitmix64)."""
    x = (ids.astype(np.uint64) + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def plats_i_cellen(ids, cell, center_x, center_y):
    """Plantans plats ur id (längdenheter), regeln för plantor utan förälder."""
    return plantplatser_kernel(
        np.asarray(ids, dtype=np.int64), np.asarray(cell, dtype=np.int64),
        np.asarray(center_x, dtype=np.float64), np.asarray(center_y, dtype=np.float64),
        float(Grid.COL_SPACING))


def skott_antal(shoot_mass, hojd):
    """
    Plantans antal skott: skottmassan (kg) delad med massan hos ett skott av
    plantans höjd (m), ur skottets optimum i `phenotype.skott_tabell` (0344).
    En planta som väger mindre än ett helt skott står på den höjd vars skott
    väger lika mycket (`skott_hojd`), och har därmed ett skott. Minst 1.
    """
    ln_h, _s, ln_M = skott_tabell()
    L = np.maximum(1e-30, np.asarray(hojd, dtype=np.float64))
    M = np.exp(np.interp(np.log(L), ln_h, ln_M))
    return np.maximum(1.0, np.asarray(shoot_mass, dtype=np.float64) / M)


def kronskikt(pop) -> dict[str, np.ndarray]:
    """
    Kronskiktet per cell (docs/bilden.md 9.6, C2 och C3), som float32-fält:

    - `kron_lai`: bladarealindex Λ, summan av plantornas bladyta
      `sla · blad / B_K` i cellareor, som ljuspasset;
    - `kron_hojd`: plantornas höjd ur skottets mekanik (`phenotype.skott_hojd`)
      vägd med bladytan, som log2 (m); 2⁻⁸ m i en cell utan blad;
    - `kron_radie`: kronradien vägd med kronans yta, som log2 (m); 2⁻¹⁰ m utan
      blad. Kronan är `vaxtgeometri`s: kronornas ytor delar cellens täckning
      `1 − e^(−kΛ)` i proportion till bladytan;
    - `kron_struktur`, `kron_bladandel`: plantornas struktur och bladandel,
      vägda med kronans yta;
    - `kron_dod`: de stående dödas bladarealindex (0361), `sla · (dod − dod_s)
      / B_K` summerat över cellen.

    Kronan är det stående skottet, levande plus döda (0362): höjden, radien,
    strukturen och bladandelen vägs med den stående bladytan, som kronans yta
    är proportionell mot inom en cell. Λ är bara de levande bladen.
    """
    store, grid = pop.store, pop.grid
    nc = int(grid.n_cells)
    ut = {"kron_lai": np.zeros(nc), "kron_hojd": np.full(nc, -8.0),
          "kron_radie": np.full(nc, -10.0), "kron_struktur": np.zeros(nc),
          "kron_bladandel": np.zeros(nc), "kron_dod": np.zeros(nc)}
    fl = _flora_slots(store)
    if fl.size > 0:
        WP = pop.world.WP
        struct = np.asarray(store.structure[fl], dtype=np.float64)
        root = np.asarray(store.flora_root_mass[fl], dtype=np.float64)
        dfc = np.asarray(store.flora_leaf_deficit[fl], dtype=np.float64)
        cell = np.asarray(store.cell_idx[fl], dtype=np.int64)
        dod, dod_s = store.flora_dod[fl], store.flora_dod_struktur[fl]
        L, r, bladfrac, _, _ = vaxtgeometri(
            store.mass[fl], root, struct, dfc, cell, nc, float(WP.leaf_area_per_kg),
            float(WP.B_K), float(WP.light_extinction), dod, dod_s)
        m = np.maximum(1e-9, np.asarray(store.mass[fl], dtype=np.float64))
        shoot = np.maximum(0.0, m - root)
        sla_bk = float(WP.leaf_area_per_kg) / float(WP.B_K)
        lam = sla_bk * np.maximum(0.0, shoot * (1.0 - struct) - dfc)
        lam_d = sla_bk * np.maximum(0.0, dod - dod_s)
        lam_s = lam + lam_d
        lai = np.bincount(cell, weights=lam, minlength=nc)
        tot = np.bincount(cell, weights=lam_s, minlength=nc)
        har = tot > 0
        def medel(x, w, t):
            v = np.bincount(cell, weights=w * x, minlength=nc)
            return v[har] / t[har]
        ut["kron_lai"] = lai
        ut["kron_dod"] = np.bincount(cell, weights=lam_d, minlength=nc)
        ut["kron_hojd"][har] = np.log2(np.maximum(2.0 ** -8, medel(L, lam_s, tot)))
        a = r * r
        asum = np.bincount(cell, weights=a, minlength=nc)
        har_a = har & (asum > 0)
        rr = np.bincount(cell, weights=a * r, minlength=nc)
        ut["kron_radie"][har_a] = np.log2(np.maximum(2.0 ** -10, rr[har_a] / asum[har_a]))
        ut["kron_struktur"][har] = medel(struct, lam_s, tot)
        ut["kron_bladandel"][har] = medel(bladfrac, lam_s, tot)
    return {k: v.astype(np.float32) for k, v in ut.items()}


_SKOTT_FORM = None


def skott_form(hojd, sla_m2):
    """
    Ett skotts bladyta (m², med alla blad kvar) och stjälkens diameter (m) vid
    höjden `hojd` (m), ur skottets optimum (`phenotype.skott_tabell`, 0344):
    bladmassan P = M · (1 − s), bladytan `sla_m2` · P, och stjälkens tvärsnitt
    A = S / (ρ_torr · h) där S är stödmassan utan nerverna V = ω · P^1,75
    (`phenotype.skott_stod`). Tabellen över höjden räknas en gång och cachas.
    """
    global _SKOTT_FORM
    if _SKOTT_FORM is None:
        ln_h, s_tab, ln_M = skott_tabell()
        h = np.exp(ln_h)
        P = np.exp(ln_M) * (1.0 - s_tab)
        SV, _ = skott_stod(h, P)
        S = np.maximum(1e-30, SV - NERV_OMEGA * P ** 1.75)
        d = 2.0 * np.sqrt(S / (STJALK_TORRDENSITET * h) / math.pi)
        _SKOTT_FORM = (ln_h, np.log(P), np.log(d))
    ln_h, ln_P, ln_d = _SKOTT_FORM
    x = np.log(np.maximum(1e-30, np.asarray(hojd, dtype=np.float64)))
    return sla_m2 * np.exp(np.interp(x, ln_h, ln_P)), np.exp(np.interp(x, ln_h, ln_d))


def _nara_flora(pop, nara_cells) -> dict[str, np.ndarray]:
    """
    Plantorna i närbandet (docs/bilden.md 9.6, P9 C1): varje planta vars cell
    ligger i `nara_cells`, med plats, höjd, kronradie, bladandel och struktur.

    Urvalet tar hela celler, så cellens täckning i `vaxtgeometri` räknas över
    alla cellens plantor. `None` ger inga rader. Mellanbandets rader
    (`plantor_*`, 0318) tas med samma funktion.
    """
    store, grid = pop.store, pop.grid
    nc = int(grid.n_cells)
    tom = {"id": np.zeros(0, np.int64), "x": np.zeros(0, np.float32),
           "y": np.zeros(0, np.float32), "hojd": np.zeros(0, np.float32),
           "krona": np.zeros(0, np.float32), "blad": np.zeros(0, np.float32),
           "struktur": np.zeros(0, np.float32), "cell": np.zeros(0, np.int32),
           "ton": np.zeros(0, np.float32), "skott": np.zeros(0, np.float32),
           "skott_yta": np.zeros(0, np.float32), "skott_d": np.zeros(0, np.float32),
           "dod": np.zeros(0, np.float32)}
    if nara_cells is None:
        return tom
    keep = np.asarray(nara_cells, dtype=np.int64)
    keep = keep[(keep >= 0) & (keep < nc)]
    fl = _flora_slots(store)
    if keep.size == 0 or fl.size == 0:
        return tom
    mask = np.zeros(nc, dtype=bool)
    mask[keep] = True
    s = fl[mask[store.cell_idx[fl]]]
    if s.size == 0:
        return tom
    WP = pop.world.WP
    cell = np.asarray(store.cell_idx[s], dtype=np.int64)
    dod = store.flora_dod[s]
    L, r, bladfrac, _, dodfrac = vaxtgeometri(
        store.mass[s], np.asarray(store.flora_root_mass[s], dtype=np.float64),
        np.asarray(store.structure[s], dtype=np.float64),
        np.asarray(store.flora_leaf_deficit[s], dtype=np.float64),
        cell, nc, float(WP.leaf_area_per_kg), float(WP.B_K), float(WP.light_extinction),
        dod, store.flora_dod_struktur[s])
    # Det stående skottet, levande plus döda (0362).
    skott = np.maximum(0.0, np.asarray(store.mass[s], dtype=np.float64)
                       - np.asarray(store.flora_root_mass[s], dtype=np.float64)) + dod
    ids = np.asarray(store.id[s], dtype=np.int64)
    # Bladytan per kilo i m²: cellareor per kg delat med B_K, som i ljuspasset.
    yta, d = skott_form(L, float(WP.leaf_area_per_kg) * CELLAREA_M2 / float(WP.B_K))
    x = np.asarray(store.pos_x[s], dtype=np.float64)
    y = np.asarray(store.pos_y[s], dtype=np.float64)
    return {"id": ids, "x": x.astype(np.float32), "y": y.astype(np.float32),
            "hojd": L.astype(np.float32), "krona": r.astype(np.float32),
            "blad": bladfrac.astype(np.float32),
            "struktur": np.asarray(store.structure[s], dtype=np.float32),
            "cell": cell.astype(np.int32),
            "ton": hash01(ids, 3).astype(np.float32),
            "skott": np.log2(skott_antal(skott, L)).astype(np.float32),
            "skott_yta": np.log2(yta).astype(np.float32),
            "skott_d": np.log2(d).astype(np.float32),
            "dod": dodfrac.astype(np.float32)}


def _norm(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((np.asarray(x, dtype=np.float64) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)


@dataclass
class ViewFrame:
    """En bildruta. Rena arrayer, inga referenser in i simuleringen."""

    protocol: int = PROTOCOL_VERSION

    # --- geometri: allt annat härleds ur dessa av mottagarens Grid ---
    grid_width: int = 0
    grid_height: int = 0

    # --- tid och räknare ---
    tick: int = 0
    t: float = 0.0
    births_total: int = 0
    deaths_total: int = 0
    invandrade_total: int = 0      # över regionens rand, sedan start (0422)
    utvandrade_total: int = 0

    # --- körningens läge ---
    #
    # Bildrutan bär det, inte en sidokanal, så att en klient som ansluter
    # mitt i en paus ser rätt tillstånd på sin allra första bild. Servern
    # stämplar fälten vid packning.
    paused: bool = False
    paused_by: str = ""
    control_enabled: bool = False

    # --- cellindexerade fält, längd n_cells ---
    # Normerade till [0, 1] här, inte i viewern: skalorna B_K och C_K är
    # modellkonstanter, och en mottagare ska inte behöva WorldParams för att
    # rita rätt. Temperaturen skickas rå eftersom HUD:en visar den i grader.
    detritus01: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    flora_shoot01: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # Kronskiktet per cell (protokoll 23, `kronskikt`): Λ och den bladviktade
    # medelhöjden som log2 (m).
    kron_lai: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    kron_hojd: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # Kronornas form och färg per cell (protokoll 24): ytviktad kronradie som
    # log2 (m), struktur och bladandel.
    kron_radie: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    kron_struktur: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    kron_bladandel: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # De stående dödas bladarealindex per cell (protokoll 25).
    kron_dod: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    temperature: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    claimed: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    # --- terräng och vatten ---
    #
    # `elevation01` är normerad över världens eget höjdspann, som följer med som
    # `elev_min` och `elev_max` så att HUD:en kan visa råa tal och viewern kan
    # placera havsnivån. Att normera här och inte i viewern följer samma regel
    # som B_K och C_K: en mottagare ska inte behöva WorldParams för att rita
    # rätt.
    #
    # `wet_kind` är klassificeringen, inte djupet. Gränsen mellan fåra och
    # sluttning är en modellutsaga — se hydro.derive_water — och den ska inte
    # räknas om av en mottagare som gissar en tröskel. Ett byte per cell.
    #
    # `soil01` är markfukten som andel av fältkapacitet, alltså det tal florans
    # tillväxt faktiskt läser.
    # `elevation01`, `elev_min` och `elev_max` är statiska och skickas inte i
    # bildrutan — se `WorldStatic` och `_WIRE_STATIC`. De finns kvar som fält
    # eftersom lokala renderingar bygger rutan direkt ur populationen och då
    # ska ha allt på ett ställe; det är bara tråden som delar upp dem.
    elevation01: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    wet_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    soil01: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # `vattenyta01` är vattenytans höjd, marken plus det stående vattendjupet
    # (`world.water`, härlett i hydro.derive_water), i samma skala som
    # `elevation01`. Där inget vatten står (samma tröskel som `wet_kind`) är den
    # noll. Havet står vid sin nivå, sjön vid magasinets nivå och fåran vid sitt
    # Manningdjup. Ytan och inte djupet går på tråden: en sjö har en enda nivå,
    # och ett fält där alla sjöns celler bär samma tal packas till nästan
    # ingenting när nivån ändras. Uppmätt i demovärlden 256²: djupet lade 34 kB
    # på varje tick i rutorna, ytan 6 kB.
    vattenyta01: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    has_terrain: bool = False
    elev_min: float = 0.0
    elev_max: float = 0.0
    # --- den öppna regionens omland (protokoll 19, P10 steg 7) ---
    #
    # `rand` är "torus" eller "oppen". På den öppna regionen ritas terrängen
    # bortom randen ur omlandet: ett fönster om (W + 2m) × (H + 2m) celler,
    # rad för rad, där regionens cell (r, c) är fönstrets (r + m, c + m).
    # Höjden och vattenytan har samma skala som `elevation01` (`elev_min`,
    # `elev_max` täcker hela fönstret), och vattenytan är noll där inget vatten
    # står. `omland_vat` är våtklassen (`WET_*`): land, sjö eller hav. Allt är
    # statiskt och går i `WorldStatic`.
    rand: str = "torus"
    omland_m: int = 0
    omland_hojd01: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    omland_yta01: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    omland_vat: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    # Regionens platser i bildens ruta (protokoll 20, 0339): 1 där rutans
    # plats är en cell i regionen. Den sexhörniga regionen fyller inte sin
    # omslutande ruta; cellfälten sprids ut i rutan, och platserna utanför
    # bär utfyllnad. `radie` är sexhörningens radie, 0 för en rektangel.
    radie: int = 0
    region_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))

    # --- ytfördelningen, CSR över celler ---
    #
    # `claim_starts` har längd n_cells + 1 och pekar in i radarrayerna, som
    # är sorterade efter cell. Raderna i cell c är [starts[c], starts[c+1]).
    # Summan av `claim_share` över en cell är den upptagna andelen; resten
    # upp till 1 är bar mark. En planta med rotarea över 1 når in i sina sex
    # grannar och har därför en rad per berörd cell.
    claim_starts: np.ndarray = field(default_factory=lambda: np.zeros(1, np.int64))
    claim_share: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    claim_fill: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    claim_trait: np.ndarray = field(default_factory=lambda: np.zeros((0, len(FLORA_TRAITS)), np.float32))

    # Riktningen från radens cell till plantans egen cell, som en andel av
    # ett varv. -1 för rader i plantans egen cell. Viewern använder den för
    # att rikta grannkilarna in mot moderplantan, så att en planta som täcker
    # flera celler går att se som en planta.
    claim_dir: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    # --- fauna, en post per levande djur ---
    # Organism-id, inte slot: det enda som följer ett djur över tid.
    fauna_id: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    fauna_x: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_y: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_heading: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_energy_frac: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_damage_frac: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_mass_frac: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # Våt massa utan foster (`Body.M_wet`), kg; samma storhet som stillbilden
    # (`platsbild.py`) ritar kroppen efter.
    fauna_massa_kg: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_predation: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_gest_frac: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # Kroppens delar (protokoll 26), våt massa i kg ur `Body`: den magra
    # vävnaden (`M_lean_wet`), reserven (`M_reserve_wet`), ramen (`_M_peak`
    # som våt mager massa; aldrig under den magra massan nu) och fostret
    # (`M_fetus_wet`). Askandelen är `pheno.structure`. `fauna_mor` är
    # moderns organism-id medan ungen diar (`Agent.dias`), annars −1.
    fauna_mager_kg: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_reserv_kg: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_ram_kg: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_foster_kg: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_askandel: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_mor: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    fauna_ready: np.ndarray = field(default_factory=lambda: np.zeros(0, np.bool_))

    # Födoperceptet per riktningssektor, `(n, S)`, i kroppsram och i [0, 1].
    # Sektor k pekar `(k + 0,5)` sektorbredder från nosen. Tom array när inget
    # djur hunnit sensa. Kvantiseras till en byte per sektor på tråden.
    fauna_dir_food: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    # Index i `FAUNA_CLAIMS` för anspråket som vann arbitreringen.
    fauna_claim: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    # Synellipsens långa halva i cellbredder, per djur. Sensingnivån gör den
    # olika mellan individer, så den kan inte vara en skalär.
    fauna_sense_r: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    # Övriga sektorkanaler, samma form som `fauna_dir_food`: `(n, S)` i
    # kroppsram. `temp` är normerad mot `TEMP_RANGE` här, eftersom skalan är en
    # modellkonstant och en mottagare inte ska behöva känna den. `flock` är
    # antal artfränder per sektor, rått. `beslut` är arbitreringens
    # `styrka · cos(Δ) − vikt · kostnad` per sektor, i styrkeenheter och
    # därmed tecknad.
    fauna_dir_temp: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    fauna_dir_flock: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    fauna_dir_beslut: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))

    # Övergångsfördelningen: steglängd i cellbredder, medelriktning i radianer
    # före brusdraget, och brusets standardavvikelse i radianer.
    fauna_step: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_dir_mean: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    fauna_dir_sd: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    # --- närbandets plantor (protokoll 16), en post per planta i de celler
    # en klient bett om med `nara`; tomt annars ---
    # Organism-id; plats i längdenheter (`plats_i_cellen`, ovikt); höjd och
    # kronradie i meter, bladandel och struktur som andelar (`vaxtgeometri`).
    flora_nara_id: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    flora_nara_x: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    flora_nara_y: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    flora_nara_hojd: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    flora_nara_krona: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    flora_nara_blad: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    flora_nara_struktur: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # Plantans ton, ett tal i [0, 1) ur id (`hash01`, salt 3, som stillbildens
    # färgspridning): mottagarens konventioner för färg och form läser den, så
    # att samma planta får samma i båda banden (protokoll 18).
    flora_nara_ton: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # Antalet skott som log2 (`skott_antal`, protokoll 21).
    flora_nara_skott: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # Skottets bladyta (m², alla blad kvar) och stjälkens diameter (m), båda
    # som log2 (`skott_form`, protokoll 22).
    flora_nara_skott_yta: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    flora_nara_skott_d: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # De stående dödas andel av plantans bladyta (protokoll 25).
    flora_nara_dod: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    # --- mellanbandets plantor (protokoll 17): samma rader för plantorna i de
    # rutor klienterna bett om med `plantrutor`, med cellen. Går i rutgruppen
    # `plantor`, inte i bildrutan, och är bara ifyllda när servern tagit en ny
    # ögonblicksbild (`plantor_ny`); `plantor_rutor` är rutorna den täcker. ---
    plantor_ny: bool = False
    plantor_rutor: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    plantor_cell: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    plantor_x: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    plantor_y: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    plantor_hojd: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    plantor_krona: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    plantor_blad: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    plantor_struktur: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    plantor_ton: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    plantor_skott: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    plantor_skott_yta: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    plantor_skott_d: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    plantor_dod: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    # --- HUD ---
    T_band: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    band_lat: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    flora_n: int = 0
    flora_mass: float = 0.0
    flora_summary: dict[str, float] = field(default_factory=dict)

    # --- solen (protokoll 13), ur `klimat.py` vid bildrutans tid ---
    sol_latitud_deg: float = 0.0
    sol_deklination: float = 0.0       # radianer
    sol_ws: float = 0.0                # timvinkeln vid solnedgången, radianer
    stralning_toa_MJ: float = 0.0      # MJ per m² och dygn vid atmosfärens topp
    stralning_mark_MJ: float = 0.0     # MJ per m² och dygn vid marken (Ångström)
    solskenskvot: float = 0.0          # n/N, andelen möjliga soltimmar

    @property
    def n_cells(self) -> int:
        return int(self.claim_starts.shape[0]) - 1

    @property
    def fauna_n(self) -> int:
        return int(self.fauna_x.shape[0])


def _terrain_fields(world, n_cells: int):
    """
    Höjd, vattentopologi och markfukt, färdiga att ritas.

    En platt värld har ingen av delarna, och då skickas tomma arrayer i stället
    för nollfyllda: `has_terrain` säger åt viewern att inte erbjuda lägena, och
    bildrutan växer inte för en värld som inte har terräng.
    """
    dr = getattr(world, "drainage", None)
    if dr is None:
        z = np.zeros(0, np.float32)
        return z, np.zeros(0, np.uint8), z, 0.0, 0.0, False

    elev = np.asarray(world.elevation, dtype=np.float64)
    lo = float(elev.min())
    hi = float(elev.max())
    # På den öppna regionen täcker spannet hela omlandet (P10 steg 7), så att
    # terrängen bortom randen har samma skala.
    om = getattr(world, "omland", None)
    if om is not None and getattr(om, "hojd", None) is not None:
        lo = min(lo, float(om.hojd.min()))
        hi = max(hi, float(om.fylld.max()))
    elev01 = ((elev - lo) / max(hi - lo, 1e-12)).astype(np.float32, copy=False)

    # Ordningen är bindande: hav slår sjö slår fåra. En sjöcell vid kusten är
    # sjö, inte hav, och en fåra som mynnar i en sjö är sjö där den gör det.
    wet = np.full(n_cells, WET_LAND, dtype=np.uint8)
    water = np.asarray(world.water, dtype=np.float64)
    thr = float(getattr(world.WP, "submerged_threshold", 1e-6))
    wet[(water > thr)] = WET_CHANNEL
    wet[(np.asarray(dr.lake_id) >= 0) & (water > thr)] = WET_LAKE
    wet[np.asarray(dr.sea)] = WET_SEA

    cap = np.maximum(np.asarray(world.taw_mm, dtype=np.float64), 1e-12)
    soil01 = np.clip(np.asarray(world.soil_water, dtype=np.float64) / cap,
                     0.0, 1.0).astype(np.float32, copy=False)

    return elev01, wet, soil01, lo, hi, True


def _omland_falt(world, lo: float, hi: float):
    """
    Omlandets fält för bilden (P10 steg 7): (rand, m, höjd01, yta01, våtklass).
    Statiska, så de byggs en gång per värld och spann och cachas på världen.
    """
    rand = "oppen" if not bool(getattr(world.grid, "torus", True)) else "torus"
    om = getattr(world, "omland", None)
    tom = (rand, 0, np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.uint8))
    if om is None or getattr(om, "hojd", None) is None:
        return tom
    nyckel = (lo, hi)
    cache = getattr(world, "_bild_omland", None)
    if cache is not None and cache[0] == nyckel:
        return cache[1]
    z = np.asarray(om.hojd, dtype=np.float64)
    f = np.asarray(om.fylld, dtype=np.float64)
    hav = np.asarray(om.hav, dtype=bool)
    sjo = (~hav) & (f > z + 1e-6)
    sl = float(getattr(world.WP, "sea_level", 0.0))
    yta = np.where(hav, sl, np.where(sjo, f, np.nan))
    span = max(hi - lo, 1e-12)
    h01 = ((z - lo) / span).astype(np.float32)
    y01 = np.where(np.isnan(yta), 0.0, np.clip((yta - lo) / span, 1e-6, 1.0)).astype(np.float32)
    vat = np.full(z.shape, WET_LAND, dtype=np.uint8)
    vat[sjo] = WET_LAKE
    vat[hav] = WET_SEA
    ut = (rand, int(om.bredd), h01, y01, vat)
    world._bild_omland = (nyckel, ut)
    return ut


def _vattenyta01(world, lo: float, hi: float, has_terrain: bool) -> np.ndarray:
    """Vattenytan i höjdspannets skala, noll där inget vatten står; tomt i en platt värld."""
    if not has_terrain:
        return np.zeros(0, np.float32)
    w = np.asarray(world.water, dtype=np.float64)
    thr = float(getattr(world.WP, "submerged_threshold", 1e-6))
    yta = _norm(np.asarray(world.elevation, dtype=np.float64) + w, lo, hi)
    return np.where(w > thr, yta, 0.0).astype(np.float32)


def _flora_slots(store) -> np.ndarray:
    n = int(store.n)
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(store.alive[:n] & (store.kind[:n] == 1)).astype(np.int64)


def _claim_table(pop, keep_cells=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Ytfördelningen sorterad efter cell, som CSR.

    `keep_cells` begränsar raderna till de cellerna. Tabellen är en rad per
    planta och berörd cell och dominerar bildrutan fullständigt när floran är
    stor: vid 818 128 plantor i en värld på 65 536 celler är den 24 MB av
    rutans 25,6, medan de cellindexerade fälten är 1,57 oavsett bestånd.

    Raderna går inte heller att se i det läget. En cell är då omkring fyra
    pixlar och innehåller 12,5 plantor, så servern packade tolv kilar per cell
    för att viewern skulle rita dem i fyra pixlar. `None` betyder inga rader
    alls — inte alla — eftersom det är det billiga förvalet och klienten säger
    till när den zoomat in tillräckligt för att kilarna ska synas.

    Anspråkstabellen skrivs av upptagspasset i den ordning plantorna råkar
    ligga, med grannraderna sist. Viewern ritar per cell och vill ha den
    grupperad. Sorteringen är presentation och görs därför här, inte i
    passet — annars betalar simuleringen för en ordning bara bilden
    behöver.
    """
    store = pop.store
    n_cells = int(pop.grid.n_cells)

    if keep_cells is None:
        slots = np.zeros(0, dtype=np.int64)
        cells = np.zeros(0, dtype=np.int64)
        share = np.zeros(0, dtype=np.float64)
    else:
        slots = np.asarray(store.flora_claim_slot, dtype=np.int64)
        cells = np.asarray(store.flora_claim_cell, dtype=np.int64)
        share = np.asarray(store.flora_claim_share, dtype=np.float64)
        keep = np.asarray(keep_cells, dtype=np.int64)
        if keep.size and slots.size:
            mask = np.zeros(n_cells, dtype=bool)
            mask[keep[(keep >= 0) & (keep < n_cells)]] = True
            sel = mask[np.clip(cells, 0, n_cells - 1)] & (cells >= 0) & (cells < n_cells)
            slots, cells, share = slots[sel], cells[sel], share[sel]
        else:
            slots = np.zeros(0, dtype=np.int64)
            cells = np.zeros(0, dtype=np.int64)
            share = np.zeros(0, dtype=np.float64)

    if slots.size == 0:
        return (
            np.zeros(n_cells + 1, dtype=np.int64),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros((0, len(FLORA_TRAITS)), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )

    # Raderna kan peka på en slot som hunnit dö efter upptagspasset —
    # betningen och dispersionen ligger senare i ticken. En död planta ska
    # inte hålla mark i bilden.
    ok = (slots >= 0) & (slots < int(store.n))
    ok[ok] &= store.alive[slots[ok]] & (store.kind[slots[ok]] == 1)
    ok &= (cells >= 0) & (cells < n_cells)
    if not np.all(ok):
        slots, cells, share = slots[ok], cells[ok], share[ok]

    order = np.argsort(cells, kind="stable")
    slots, cells, share = slots[order], cells[order], share[order]

    counts = np.bincount(cells, minlength=n_cells)[:n_cells]
    starts = np.zeros(n_cells + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])

    m = np.asarray(store.mass[slots], dtype=np.float64)
    m_adult = np.maximum(1e-12, np.asarray(store.flora_adult_mass[slots], dtype=np.float64))
    fill = np.clip(m / m_adult, 0.0, 1.0)

    BK = float(pop.WP.B_K)
    trait = np.empty((slots.size, len(FLORA_TRAITS)), dtype=np.float32)
    for j, name in enumerate(FLORA_TRAITS):
        if name == "temp_opt":
            v = _norm(store.flora_temp_opt[slots], *_TRAIT_RANGE["temp_opt"])
        elif name == "dispersal":
            v = _norm(store.flora_seed_mass[slots], *_TRAIT_RANGE["dispersal"])
        elif name == "adult_mass":
            v = _norm(store.flora_adult_mass[slots], 0.25 * BK, 4.0 * BK)
        else:
            v = _norm(store.flora_repro_alloc[slots], *_TRAIT_RANGE["growth"])
        trait[:, j] = v.astype(np.float32, copy=False)

    # Riktning mot moderplantans cell. Grannraderna uppstår när en plantas
    # rotarea överstiger 1 och spiller ut i de sex grannarna; för dem pekar
    # riktningen tillbaka mot plantans egen cell. Avståndet tas kortaste
    # vägen, eftersom världen wrappar.
    grid = pop.grid
    home = np.asarray(store.cell_idx[slots], dtype=np.int64)
    cx = np.asarray(grid.cell_center_x, dtype=np.float64)
    cy = np.asarray(grid.cell_center_y, dtype=np.float64)
    ex, ey = float(grid.extent_x), float(grid.extent_y)
    dx = (cx[home] - cx[cells] + 0.5 * ex) % ex - 0.5 * ex
    dy = (cy[home] - cy[cells] + 0.5 * ey) % ey - 0.5 * ey
    direction = (np.arctan2(dy, dx) / (2.0 * np.pi)) % 1.0
    direction[home == cells] = -1.0

    return (
        starts,
        share.astype(np.float32, copy=False),
        fill.astype(np.float32, copy=False),
        trait,
        direction.astype(np.float32, copy=False),
    )


def _fauna_table(pop) -> dict[str, np.ndarray]:
    """
    Faunan som arrayer.

    Detta är enda stället som fortfarande sonderar `Agent` och `Body` med
    getattr. Det är avsiktligt: fauna är halvmigrerad, `Body` är alltjämt
    source of truth för fysiologin, och sonderingen hör hemma här i
    översättningen snarare än utspridd i viewerns ritkod. När Steg 5 flyttat
    tillståndet till store-arrayer blir funktionen en ren slicing.
    """
    agents = [a for a in getattr(pop, "agents", []) or [] if getattr(getattr(a, "body", None), "alive", True)]
    n = len(agents)
    out = {
        k: np.zeros(n, dtype=np.float32)
        for k in ("x", "y", "heading", "energy_frac", "damage_frac", "mass_frac", "massa_kg",
                  "predation", "gest_frac", "mager_kg", "reserv_kg", "ram_kg", "foster_kg",
                  "askandel")
    }
    out["mor"] = np.full(n, -1, dtype=np.int64)
    t_nu = float(getattr(pop, "t", 0.0))
    out["ready"] = np.zeros(n, dtype=np.bool_)
    out["id"] = np.full(n, -1, dtype=np.int64)
    out["claim"] = np.zeros(n, dtype=np.uint8)
    out["sense_r"] = np.zeros(n, dtype=np.float32)

    # Sektorantalet tas ur det första djur som har en profil. Alla har samma,
    # men ett djur som ännu inte sensat har ingen alls.
    S = 0
    for a in agents:
        d = getattr(a, "_dir_food", None)
        if d is not None:
            S = int(len(d))
            break
    out["dir_food"] = np.zeros((n, S), dtype=np.float32)
    out["dir_temp"] = np.zeros((n, S), dtype=np.float32)
    out["dir_flock"] = np.zeros((n, S), dtype=np.float32)
    out["dir_beslut"] = np.zeros((n, S), dtype=np.float32)
    for k in ("step", "dir_mean", "dir_sd"):
        out[k] = np.zeros(n, dtype=np.float32)

    AP = getattr(pop, "AP", None)
    D_max = float(getattr(AP, "D_max", 1.0) or 1.0)
    M0 = float(getattr(AP, "M0", 1.0) or 1.0)

    for i, a in enumerate(agents):
        b = getattr(a, "body", None)
        out["id"][i] = int(getattr(a, "id", -1))
        out["x"][i] = float(getattr(b, "x", getattr(a, "x", 0.0)))
        out["y"][i] = float(getattr(b, "y", getattr(a, "y", 0.0)))
        out["heading"][i] = float(getattr(b, "heading", getattr(a, "heading", 0.0)))

        if b is not None:
            try:
                cap = float(b.E_cap())
                out["energy_frac"][i] = float(b.E_total()) / max(cap, 1e-12)
            except Exception:
                pass
            out["damage_frac"][i] = min(1.0, float(getattr(b, "D", 0.0)) / max(D_max, 1e-12))
            out["mass_frac"][i] = float(getattr(b, "M", 0.0)) / max(M0, 1e-12)
            if hasattr(b, "M_wet"):
                out["massa_kg"][i] = float(b.M_wet())
            if bool(getattr(b, "gestating", False)):
                tgt = max(1e-12, float(getattr(b, "gest_M_target", 1e-9)))
                out["gest_frac"][i] = min(1.0, float(getattr(b, "gest_M", 0.0)) / tgt)
            if hasattr(b, "M_lean_wet"):
                mager = float(b.M_lean_wet())
                out["mager_kg"][i] = mager
                out["reserv_kg"][i] = float(b.M_reserve_wet())
                out["foster_kg"][i] = float(b.M_fetus_wet())
                topp = float(getattr(b, "_M_peak", 0.0)) / LEAN_DM_FRAC
                out["ram_kg"][i] = max(mager, topp)
        try:
            if a.dias(t_nu):
                out["mor"][i] = int(a.mother_id)
        except Exception:
            pass
        out["askandel"][i] = float(getattr(getattr(a, "pheno", None), "structure", 0.25))

        out["predation"][i] = float(getattr(getattr(a, "pheno", None), "predation", 0.0))

        out["claim"][i] = _CLAIM_IDX.get(str(getattr(a, "_dir_vinnare", "")), 0)
        out["sense_r"][i] = float(getattr(getattr(a, "AP", None), "ray_len_front", 0.0))
        out["step"][i] = float(getattr(a, "_mv_step", 0.0))
        out["dir_mean"][i] = float(getattr(a, "_mv_dir", 0.0))
        out["dir_sd"][i] = float(getattr(a, "_mv_sd", 0.0))

        if S:
            d = getattr(a, "_dir_food", None)
            if d is not None and len(d) == S:
                out["dir_food"][i] = d
            t = getattr(a, "_temp_sectors", None)
            if t is not None and len(t) == S:
                out["dir_temp"][i] = _norm(np.asarray(t, dtype=np.float64),
                                           TEMP_RANGE[0], TEMP_RANGE[1])
            sc = getattr(a, "_soc_sectors", None)
            if sc is not None and len(sc) and len(sc[0]) == S:
                out["dir_flock"][i] = np.asarray(sc[0], dtype=np.float32)
            # Beslutsprofilen: plats 1..S i `_dir_prof` är sektormitterna.
            pr = getattr(a, "_dir_prof", None)
            if pr is not None and len(pr[1]) >= 1 + S and float(pr[2]) > 0.0:
                out["dir_beslut"][i] = (np.asarray(pr[1][1:1 + S], dtype=np.float64)
                                        / float(pr[2])).astype(np.float32)

        slot = int(getattr(a, "store_slot", -1))
        if slot >= 0 and hasattr(pop, "_ready_to_reproduce_slot"):
            try:
                out["ready"][i] = bool(pop._ready_to_reproduce_slot(slot))
            except Exception:
                pass

    return out


def frame_from_pop(pop, births_total: int = 0, deaths_total: int = 0,
                   claim_cells=None, nara_cells=None, plantor=None) -> ViewFrame:
    """
    Bygg en bildruta ur ett levande `Population`.

    Kostnaden är en sortering av anspråkstabellen plus några kopior. Den
    betalas en gång per tick oavsett hur många viewers som tittar.

    `claim_cells` är de celler någon viewer zoomat in tillräckligt på för att
    plantornas kilar ska vara upplösbara. `None` ger inga anspråksrader, vilket
    är förvalet: cellfälten räcker för att rita floran som täckningsgrad, och
    det är ändå allt en cell på fyra pixlar kan visa.

    `nara_cells` är cellerna i närbandets cirklar (`ViewerServer.nara_cells`);
    deras plantor skickas en och en. `None` ger inga.

    `plantor` är `(celler, rutor)` för mellanbandets ögonblicksbild
    (`ViewerServer.plantor_cells`), eller None när ingen är på tur.
    """
    store = pop.store
    world = pop.world
    grid = pop.grid
    n_cells = int(grid.n_cells)

    BK = max(1e-12, float(getattr(pop.WP, "B_K", 1.0)))
    CK = max(1e-12, float(getattr(pop.WP, "C_K", getattr(world, "C_K", 1.0)) or 1.0))

    starts, share, fill, trait, cdir = _claim_table(pop, claim_cells)
    fa = _fauna_table(pop)
    nf = _nara_flora(pop, nara_cells)
    mf = _nara_flora(pop, plantor[0]) if plantor is not None else None
    kron = kronskikt(pop)

    fl = _flora_slots(store)
    flora_mass = float(np.sum(store.mass[fl], dtype=np.float64)) if fl.size else 0.0

    summary: dict[str, float] = {}
    if hasattr(pop, "_flora_summary"):
        try:
            summary = {k: float(v) for k, v in pop._flora_summary().items()}
        except Exception:
            summary = {}

    if hasattr(world, "temperature_field"):
        temp = np.asarray(world.temperature_field(), dtype=np.float32)
    else:
        temp = np.zeros(n_cells, dtype=np.float32)

    elev01, wet, soil01, e_lo, e_hi, has_terr = _terrain_fields(world, n_cells)
    om_rand, om_m, om_h, om_y, om_v = _omland_falt(world, e_lo, e_hi)
    sol = _sol(pop.WP, float(getattr(world, "t", 0.0)))

    # Bildens ruta (0339). En sexhörnig region fyller inte sin omslutande
    # ruta: cellfälten sprids ut på regionens platser i rutan, och allt som
    # pekar på en cell (anspråkens CSR, plantornas celler) räknas om till
    # platser. Rutan är bildens rutnät för rutorna, texturerna och viewern.
    # För torusen och rektangeln är platsen cellen själv.
    W_r, H_r = int(grid.width), int(grid.height)
    helt = n_cells == W_r * H_r
    plats = (np.asarray(grid.cell_row, dtype=np.int64) * W_r
             + np.asarray(grid.cell_col, dtype=np.int64))

    def ut(a, fyll=0):
        a = np.asarray(a)
        if helt or a.shape[0] != n_cells:
            return a
        o = np.full(W_r * H_r, fyll, dtype=a.dtype)
        o[plats] = a
        return o

    if not helt:
        per = np.zeros(W_r * H_r, dtype=np.int64)
        per[plats] = np.diff(np.asarray(starts, dtype=np.int64))
        starts = np.zeros(W_r * H_r + 1, dtype=np.int64)
        np.cumsum(per, out=starts[1:])
        if mf is not None:
            mf = dict(mf)
            mf["cell"] = plats[np.asarray(mf["cell"], dtype=np.int64)].astype(np.int32)
    mask = (np.asarray(grid.region_mask, dtype=np.uint8) if not helt
            else np.zeros(0, np.uint8))

    return ViewFrame(
        grid_width=int(grid.width),
        grid_height=int(grid.height),
        tick=int(getattr(pop, "tick", 0)),
        t=float(getattr(pop, "t", getattr(world, "t", 0.0)) or 0.0),
        births_total=int(births_total),
        deaths_total=int(deaths_total),
        invandrade_total=int(getattr(pop, "_n_invandrare", 0)),
        utvandrade_total=int(getattr(pop, "_n_utvandrare", 0)),
        detritus01=ut(np.sqrt(_norm(world.detritus, 0.0, CK)).astype(np.float32)),
        flora_shoot01=ut(_norm(store.flora_cell_mass, 0.0, BK).astype(np.float32)),
        temperature=ut(temp.copy()),
        claimed=ut(np.asarray(store.flora_cell_claimed, dtype=np.float32).copy()),
        kron_lai=ut(kron["kron_lai"]),
        kron_hojd=ut(kron["kron_hojd"], fyll=-8.0),
        kron_radie=ut(kron["kron_radie"], fyll=-10.0),
        kron_struktur=ut(kron["kron_struktur"]),
        kron_bladandel=ut(kron["kron_bladandel"]),
        kron_dod=ut(kron["kron_dod"]),
        elevation01=ut(elev01),
        wet_kind=ut(wet),
        soil01=ut(soil01),
        vattenyta01=ut(_vattenyta01(world, e_lo, e_hi, has_terr)),
        has_terrain=has_terr,
        elev_min=e_lo,
        elev_max=e_hi,
        rand=om_rand,
        omland_m=om_m,
        omland_hojd01=om_h,
        omland_yta01=om_y,
        omland_vat=om_v,
        radie=int(getattr(grid, "radie", 0)),
        region_mask=mask,
        claim_starts=starts,
        claim_share=share,
        claim_fill=fill,
        claim_trait=trait,
        claim_dir=cdir,
        fauna_id=fa["id"],
        fauna_x=fa["x"],
        fauna_y=fa["y"],
        fauna_heading=fa["heading"],
        fauna_energy_frac=fa["energy_frac"],
        fauna_damage_frac=fa["damage_frac"],
        fauna_mass_frac=fa["mass_frac"],
        fauna_massa_kg=fa["massa_kg"],
        fauna_predation=fa["predation"],
        fauna_dir_food=fa["dir_food"],
        fauna_claim=fa["claim"],
        fauna_sense_r=fa["sense_r"],
        fauna_dir_temp=fa["dir_temp"],
        fauna_dir_flock=fa["dir_flock"],
        fauna_dir_beslut=fa["dir_beslut"],
        fauna_step=fa["step"],
        fauna_dir_mean=fa["dir_mean"],
        fauna_dir_sd=fa["dir_sd"],
        fauna_gest_frac=fa["gest_frac"],
        fauna_mager_kg=fa["mager_kg"],
        fauna_reserv_kg=fa["reserv_kg"],
        fauna_ram_kg=fa["ram_kg"],
        fauna_foster_kg=fa["foster_kg"],
        fauna_askandel=fa["askandel"],
        fauna_mor=fa["mor"],
        fauna_ready=fa["ready"],
        flora_nara_id=nf["id"],
        flora_nara_x=nf["x"],
        flora_nara_y=nf["y"],
        flora_nara_hojd=nf["hojd"],
        flora_nara_krona=nf["krona"],
        flora_nara_blad=nf["blad"],
        flora_nara_struktur=nf["struktur"],
        flora_nara_ton=nf["ton"],
        flora_nara_skott=nf["skott"],
        flora_nara_skott_yta=nf["skott_yta"],
        flora_nara_skott_d=nf["skott_d"],
        flora_nara_dod=nf["dod"],
        plantor_ny=mf is not None,
        plantor_rutor=(np.asarray(plantor[1], dtype=np.int32) if plantor is not None
                       else np.zeros(0, np.int32)),
        plantor_cell=mf["cell"] if mf is not None else np.zeros(0, np.int32),
        plantor_x=mf["x"] if mf is not None else np.zeros(0, np.float32),
        plantor_y=mf["y"] if mf is not None else np.zeros(0, np.float32),
        plantor_hojd=mf["hojd"] if mf is not None else np.zeros(0, np.float32),
        plantor_krona=mf["krona"] if mf is not None else np.zeros(0, np.float32),
        plantor_blad=mf["blad"] if mf is not None else np.zeros(0, np.float32),
        plantor_struktur=mf["struktur"] if mf is not None else np.zeros(0, np.float32),
        plantor_ton=mf["ton"] if mf is not None else np.zeros(0, np.float32),
        plantor_skott=mf["skott"] if mf is not None else np.zeros(0, np.float32),
        plantor_skott_yta=mf["skott_yta"] if mf is not None else np.zeros(0, np.float32),
        plantor_skott_d=mf["skott_d"] if mf is not None else np.zeros(0, np.float32),
        plantor_dod=mf["dod"] if mf is not None else np.zeros(0, np.float32),
        # Klimatet är en skalär sedan latituden föll. Fältet behålls som en
        # array av längd ett tills viewerns HUD skrivs om — protokollet är
        # oförändrat, och profilen har bara krympt till sin sanna längd.
        T_band=np.asarray([getattr(world, "T_air", 0.0)], dtype=np.float32),
        band_lat=np.zeros(1, dtype=np.float32),
        flora_n=int(fl.size),
        flora_mass=flora_mass,
        flora_summary=summary,
        **sol,
    )


def _sol(WP, t: float) -> dict[str, float]:
    """Solens läge och dygnets strålning ur `klimat.py`, vid världens tid."""
    import klimat

    lat = float(getattr(WP, "latitud", 0.0))
    kont = float(getattr(WP, "kontinentalitet", 0.5))
    yl = float(getattr(WP, "year_len", 12.0))
    d = klimat.solens_deklination(t, yl)
    nN = klimat.solskenskvot(lat, kont, t, yl)
    return {
        "sol_latitud_deg": lat,
        "sol_deklination": d,
        "sol_ws": klimat.solnedgangsvinkel(lat, d),
        "stralning_toa_MJ": klimat.extraterrestrisk_stralning(lat, t, yl),
        "stralning_mark_MJ": klimat.globalstralning(lat, t, nN, yl),
        "solskenskvot": nN,
    }


# ---------------------------------------------------------------------------
# Trådformat
# ---------------------------------------------------------------------------
#
# En bildruta på nätet är en JSON-header följd av råa buffertar. Ingen ny
# dependency: klienten ska klara sig på numpy och pygame, och varje extra
# paket är ett hinder till vid uppsättningen.
#
# Formatet är avsiktligt förlustbehäftat för de fält som bara ska ritas.
# Viewern normerar ändå allt till [0, 1] och landar i en 8-bitars färgkanal,
# så uint8 över ett känt intervall är visuellt likvärdigt med float32 och
# fjärdedelar storleken. En bildruta som packas och packas upp är därför
# inte bitidentisk med originalet — den är identisk på skärmen. Fält som
# HUD:en visar som tal (T_band, skalärer) skickas orörda.

import json
import struct
import zlib

_MAGIC = b"NEPV"
_MAGIC_STATIC = b"NEPS"


@dataclass
class WorldStatic:
    """
    Det som inte ändras under en körning. Skickas en gång per klient, direkt
    efter handskakningen och före första bildrutan.

    Höjden är världens enda genuint statiska cellfält, och den är samtidigt det
    dyraste: uppmätt två tredjedelar av vad terrängen lade på tråden, sänt om
    femton gånger i sekunden utan att ändras. Att sända den en gång är inte en
    optimering utan samma princip som kadensmodellen: ett fält som inte ändras
    ska inte röras varje tick.

    Vattnet hör *inte* hit. Sjöar fylls och töms med årstiden och fåror torkar
    ut, så `wet_kind` och `soil01` stannar i bildrutan.
    """

    protocol: int = PROTOCOL_VERSION
    grid_width: int = 0
    grid_height: int = 0
    has_terrain: bool = False
    elev_min: float = 0.0
    elev_max: float = 0.0
    # --- den öppna regionens omland (protokoll 19, P10 steg 7) ---
    #
    # `rand` är "torus" eller "oppen". På den öppna regionen ritas terrängen
    # bortom randen ur omlandet: ett fönster om (W + 2m) × (H + 2m) celler,
    # rad för rad, där regionens cell (r, c) är fönstrets (r + m, c + m).
    # Höjden och vattenytan har samma skala som `elevation01` (`elev_min`,
    # `elev_max` täcker hela fönstret), och vattenytan är noll där inget vatten
    # står. `omland_vat` är våtklassen (`WET_*`): land, sjö eller hav. Allt är
    # statiskt och går i `WorldStatic`.
    rand: str = "torus"
    omland_m: int = 0
    omland_hojd01: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    omland_yta01: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    omland_vat: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    # Regionens platser i bildens ruta (protokoll 20, 0339): 1 där rutans
    # plats är en cell i regionen. Den sexhörniga regionen fyller inte sin
    # omslutande ruta; cellfälten sprids ut i rutan, och platserna utanför
    # bär utfyllnad. `radie` är sexhörningens radie, 0 för en rektangel.
    radie: int = 0
    region_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))


# Fält i ViewFrame som bärs av WorldStatic i stället och därför hoppas över vid
# packning. Mottagaren fyller dem ur den statiska posten. Höjden själv går i
# rutor sedan protokoll 11 (`TILE_GROUPS["hojd"]`).
_WIRE_STATIC: frozenset[str] = frozenset({"elev_min", "elev_max", "rand", "omland_m",
                                           "omland_hojd01", "omland_yta01", "omland_vat",
                                           "radie", "region_mask"})


def static_from_frame(frame: ViewFrame) -> WorldStatic:
    """Plocka ut den statiska delen ur en färdig bildruta."""
    return WorldStatic(
        grid_width=int(frame.grid_width),
        grid_height=int(frame.grid_height),
        has_terrain=bool(frame.has_terrain),
        elev_min=float(frame.elev_min),
        elev_max=float(frame.elev_max),
        rand=str(frame.rand),
        omland_m=int(frame.omland_m),
        omland_hojd01=frame.omland_hojd01,
        omland_yta01=frame.omland_yta01,
        omland_vat=frame.omland_vat,
        radie=int(frame.radie),
        region_mask=frame.region_mask,
    )


def apply_static(frame: ViewFrame, static: "WorldStatic | None") -> ViewFrame:
    """
    Fyll bildrutans statiska fält ur den post som kom vid handskakningen.

    Utan en statisk post lämnas fälten tomma, och viewern ritar då utan
    terräng i stället för att krascha — en klient ska inte behöva veta om
    servern körde en platt värld eller om posten uteblev.
    """
    if static is None:
        return frame
    frame.elev_min = float(static.elev_min)
    frame.elev_max = float(static.elev_max)
    frame.rand = str(getattr(static, "rand", "torus"))
    frame.omland_m = int(getattr(static, "omland_m", 0))
    frame.radie = int(getattr(static, "radie", 0))
    for _f in ("omland_hojd01", "omland_yta01", "omland_vat", "region_mask"):
        if hasattr(static, _f):
            setattr(frame, _f, getattr(static, _f))
    if not bool(static.has_terrain):
        frame.has_terrain = False
    return frame

# Fält som kvantiseras till uint8, med det intervall de normeras över.
_WIRE_U8: dict[str, tuple[float, float]] = {
    "detritus01": (0.0, 1.0),
    "flora_shoot01": (0.0, 1.0),
    "claim_share": (0.0, 1.0),
    "claim_fill": (0.0, 1.0),
    "claim_trait": (0.0, 1.0),
    # Anspråket kan överstiga 1 — det är hela poängen med det. Taket 4 rymmer
    # den uppmätta spridningen med marginal; över det är cellen ändå mättad.
    "claimed": (0.0, 4.0),
    # Kronskiktet: Λ i steg om 1/16, och höjden som log2 från 4 mm till 64 m
    # i steg om 4 %.
    "kron_lai": (0.0, 16.0),
    "kron_hojd": (-8.0, 6.0),
    # Kronradien som log2 från 1 mm till 16 m i steg om 4 %.
    "kron_radie": (-10.0, 4.0),
    "kron_struktur": (0.0, 1.0),
    "kron_bladandel": (0.0, 1.0),
    "kron_dod": (0.0, 16.0),
    # -1 betyder "egen cell". Intervallet rymmer sentinelvärdet och ger
    # riktningen 1/128 varv, alltså knappt 3 grader — gott om upplösning
    # för sex grannriktningar.
    "claim_dir": (-1.0, 1.0),
    "temperature": TEMP_RANGE,
    "soil01": (0.0, 1.0),
    # Sex byte per djur i stället för tjugofyra. Profilen ritas som opacitet,
    # och ögat skiljer inte tvåhundrafemtiosex steg i en genomskinlig kil.
    "fauna_dir_food": (0.0, 1.0),
    "fauna_dir_temp": (0.0, 1.0),
    # Närbandets andelar: formen väljs ur dem steglöst, och 1/255 syns inte.
    "flora_nara_blad": (0.0, 1.0),
    "flora_nara_struktur": (0.0, 1.0),
    "flora_nara_ton": (0.0, 1.0),
    # log2 av antalet skott: 1 till 65 536 skott i steg om 4 %.
    "flora_nara_skott": (0.0, 16.0),
    # log2 av skottets bladyta (m²): 2⁻²⁴ till 16 m², steg 8 % i ytan; och av
    # stjälkens diameter (m): 2⁻¹⁶ (15 µm) till 0,25 m, steg 4 %.
    "flora_nara_skott_yta": (-24.0, 4.0),
    "flora_nara_skott_d": (-16.0, -2.0),
    "flora_nara_dod": (0.0, 1.0),
}

# Fält som kvantiseras till uint16. Höjden ritas från marken, där 8 bitar ger
# synliga terrasser (protokoll 10); den skickas en gång och tål kostnaden.
_WIRE_U16: dict[str, tuple[float, float]] = {
    "elevation01": (0.0, 1.0),
    "omland_hojd01": (0.0, 1.0),
    "omland_yta01": (0.0, 1.0),
    # Fårornas djup är centimeter mot ett höjdspann på tiotals meter; 8 bitar
    # gav steg om 13 cm i demovärlden, 16 bitar ger 0,5 mm. Nollan (torr cell)
    # är exakt, och en våt yta rundas aldrig till noll (se `_quantize`).
    "vattenyta01": (0.0, 1.0),
}

# Fält som byter till en smalare heltalstyp utan att tappa något.
_WIRE_CAST: dict[str, str] = {}


def _quantize(name: str, v: np.ndarray) -> tuple[np.ndarray, list[float] | None]:
    """
    Ett fälts form på tråden: kvantiserat till uint8 eller uint16 över sitt
    intervall, smalare heltal, eller orört. Returnerar arrayen och intervallet
    (None om den inte är kvantiserad). Används av bildrutan och av rutorna, så
    att samma fält blir samma byte vilken väg det än går.
    """
    if name in _WIRE_U8 or name in _WIRE_U16:
        u8 = name in _WIRE_U8
        lo, hi = _WIRE_U8[name] if u8 else _WIRE_U16[name]
        top = 255.0 if u8 else 65535.0
        a = np.clip((v.astype(np.float64) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
        # Ett positivt värde får aldrig rundas till noll: nollan
        # betyder frånvaro i ritkoden, och en groddplanta som
        # försvinner ur bilden är inte avrundning utan en utplåning.
        a = np.where(v > 0, np.maximum(1.0, np.rint(a * top)), np.rint(a * top))
        return a.astype(np.uint8 if u8 else np.uint16), [float(lo), float(hi)]
    if name in _WIRE_CAST:
        return v.astype(_WIRE_CAST[name], copy=False), None
    return np.ascontiguousarray(v), None


def _dequantize(raw: np.ndarray, q) -> np.ndarray:
    """Tillbaka till float32. Skalan följer typen: uint8 delas med 255, uint16 med 65535."""
    if q is None:
        return raw
    lo, hi = float(q[0]), float(q[1])
    top = np.float32(np.iinfo(raw.dtype).max)
    return (raw.astype(np.float32) / top) * np.float32(hi - lo) + np.float32(lo)


def pack(frame: ViewFrame, compress: bool = True, *, magic: bytes = _MAGIC,
         skip: frozenset[str] | None = None, selftest: bool = False) -> bytes:
    """
    Serialisera en bildruta eller en statisk post. Returnerar ett komplett
    ramat meddelande.

    Rutinen itererar över dataklassens fält och är därmed oberoende av vilken
    klass den får. `magic` skiljer de två meddelandetyperna åt på tråden, och
    `skip` utelämnar de fält som bärs av den andra; förvalet för en bildruta
    är de statiska fälten och cellfälten, som går i rutor.

    `claim_starts` skickas som cellerna med rader (`claim_rows_cell`) och
    deras antal (`claim_rows_n`), och `unpack` bygger upp den igen.
    """
    from dataclasses import fields as _fields

    if skip is None:
        skip = _WIRE_STATIC | TILED_FIELDS | PLANTOR_FIELDS
    scalars: dict[str, object] = {}
    arrays: list[dict] = []
    bufs: list[bytes] = []

    def _add(name: str, a: np.ndarray, q) -> None:
        b = np.ascontiguousarray(a).tobytes()
        spec = {"n": name, "d": a.dtype.str, "s": list(a.shape), "q": q}
        if selftest:
            spec["k"] = zlib.adler32(b)
        arrays.append(spec)
        bufs.append(b)

    for f in _fields(frame):
        if f.name in skip:
            continue
        v = getattr(frame, f.name)
        if isinstance(v, np.ndarray):
            if f.name == "claim_starts":
                n = np.diff(np.asarray(v, dtype=np.int64))
                c = np.flatnonzero(n)
                _add("claim_rows_cell", c.astype(np.int32), None)
                _add("claim_rows_n", n[c].astype(np.int32), None)
                continue
            a, q = _quantize(f.name, v)
            _add(f.name, a, q)
        elif isinstance(v, dict):
            scalars[f.name] = {str(k): float(x) for k, x in v.items()}
        else:
            scalars[f.name] = v

    # Platserna: huvudet fylls ut med blanksteg (giltig JSON) så att första
    # bufferten börjar på en 8-byte-gräns, och varje buffert fylls ut med nollor.
    # Platsen beror på huvudets längd, som beror på platserna; två varv räcker,
    # eftersom ett tal som växer en siffra bara flyttar allt med en jämn gräns.
    for _varv in range(10):
        header = json.dumps(
            {"protocol": PROTOCOL_VERSION, "scalars": scalars, "arrays": arrays},
            separators=(",", ":"),
        ).encode("utf-8")
        start = 4 + len(header)
        start += _pad8(start)
        off, moved = start, False
        for spec, b in zip(arrays, bufs):
            if spec.get("o") != off:
                spec["o"] = off
                moved = True
            off += len(b) + _pad8(len(b))
        if not moved:
            break
    else:
        raise RuntimeError("buffertarnas platser i bildrutan konvergerade inte")
    header += b" " * (start - 4 - len(header))
    parts = [struct.pack("<I", len(header)), header]
    for b in bufs:
        parts.append(b)
        parts.append(b"\0" * _pad8(len(b)))
    payload = b"".join(parts)
    flags = 0
    if compress:
        payload = zlib.compress(payload, 1)
        flags = 1
    return magic + struct.pack("<BI", flags, len(payload)) + payload


def pack_static(static: WorldStatic, compress: bool = True) -> bytes:
    """Serialisera den statiska posten."""
    return pack(static, compress, magic=_MAGIC_STATIC, skip=frozenset())


def check_frame(head: bytes, payload: bytes) -> list[str]:
    """
    Självtestet i Python: de arrayer vars byte inte stämmer med sin Adler-32.
    Tom lista om allt stämmer eller om rutan saknar kontrollsummor.
    """
    flags, _n = struct.unpack("<BI", head[4:HEADER_SIZE])
    if flags & 1:
        payload = zlib.decompress(payload)
    (hlen,) = struct.unpack("<I", payload[:4])
    header = json.loads(payload[4:4 + hlen].decode("utf-8"))
    bad = []
    for spec in header["arrays"]:
        if "k" not in spec:
            continue
        n = int(np.prod(spec["s"])) * np.dtype(spec["d"]).itemsize if spec["s"] else 0
        if zlib.adler32(payload[spec["o"]:spec["o"] + n]) != spec["k"]:
            bad.append(spec["n"])
    return bad


HEADER_SIZE = len(_MAGIC) + 5


def message_kind(head: bytes) -> str:
    """"frame", "static" eller "tiles" ur meddelandets första byten."""
    if len(head) < HEADER_SIZE:
        raise ValueError("för kort huvud")
    if head[:4] == _MAGIC:
        return "frame"
    if head[:4] == _MAGIC_STATIC:
        return "static"
    if head[:4] == _MAGIC_TILES:
        return "tiles"
    raise ValueError("okänt magiskt tal på tråden")


def payload_size(head: bytes) -> int:
    """Läs nyttolastens längd ur de första HEADER_SIZE byten."""
    message_kind(head)
    _flags, n = struct.unpack("<BI", head[4:HEADER_SIZE])
    return int(n)


def unpack_static(head: bytes, payload: bytes) -> WorldStatic:
    """Återskapa den statiska posten."""
    return unpack(head, payload, cls=WorldStatic)


def unpack(head: bytes, payload: bytes, cls=ViewFrame):
    """Återskapa en bildruta eller statisk post ur ram och nyttolast."""
    flags, _n = struct.unpack("<BI", head[4:HEADER_SIZE])
    if flags & 1:
        payload = zlib.decompress(payload)

    (hlen,) = struct.unpack("<I", payload[:4])
    header = json.loads(payload[4 : 4 + hlen].decode("utf-8"))

    got = int(header.get("protocol", -1))
    if got != PROTOCOL_VERSION:
        raise ValueError(
            f"protokollversion {got} från servern, klienten talar "
            f"{PROTOCOL_VERSION} — kör samma commit i båda ändar"
        )

    frame = cls(**header["scalars"])
    off = 4 + hlen
    rows: dict[str, np.ndarray] = {}
    for spec in header["arrays"]:
        dt = np.dtype(spec["d"])
        shape = tuple(spec["s"])
        n = int(np.prod(shape)) if shape else 0
        off = int(spec["o"])
        raw = np.frombuffer(payload, dtype=dt, count=n, offset=off).reshape(shape)
        raw = _dequantize(raw, spec["q"])
        if spec["n"] in ("claim_rows_cell", "claim_rows_n"):
            rows[spec["n"]] = raw
            continue
        setattr(frame, spec["n"], np.array(raw, copy=True))
    if rows:
        n_cells = int(frame.grid_width) * int(frame.grid_height)
        per = np.zeros(n_cells, dtype=np.int64)
        per[rows["claim_rows_cell"].astype(np.int64)] = rows["claim_rows_n"]
        starts = np.zeros(n_cells + 1, dtype=np.int64)
        np.cumsum(per, out=starts[1:])
        frame.claim_starts = starts
    return frame


# ---------------------------------------------------------------------------
# Rutorna (protokoll 11, docs/bilden.md 10.2)
# ---------------------------------------------------------------------------
#
# Världen delas i rutor om TILE × TILE celler i rad- och kolumnled; ruta
# (tx, ty) täcker kolumnerna [64 tx, 64 tx + 64) och raderna [64 ty, 64 ty + 64),
# och dess nummer är ty · ntx + tx. En ruta i världens kant kan vara smalare.
# Varje ruta finns i nivåerna 0 … TILE_LEVELS − 1, där nivå L har en cell per
# 2^L × 2^L celler: medelvärdet för kontinuerliga fält och den vanligaste
# klassen för `wet_kind` (lika många: den lägsta klassen, alltså land före
# vatten). Nivåerna räknas ur nivå 0:s kvantiserade värden, så att en ruta vars
# nivå 0 inte ändrats har samma byte i varje nivå. Hexförskjutningen gör en
# grov cell till en konvention, inte en geometri; nivå 0 är exakt.
#
# Fälten delas i grupper efter takt, och varje grupp och ruta har ett
# versionsnummer som stiger när rutans kvantiserade nivå 0 ändras. Höjden
# ändras aldrig, vattnet och markfukten per tick, floran i sin egen takt.

TILE = 64
TILE_LEVELS = 7          # 64, 32, 16, 8, 4, 2, 1 celler per sida

TILE_GROUPS: dict[str, tuple[str, ...]] = {
    "hojd": ("elevation01",),
    "mark": ("wet_kind", "soil01", "temperature", "detritus01", "vattenyta01"),
    "flora": ("flora_shoot01", "claimed", "kron_lai", "kron_hojd", "kron_radie",
              "kron_struktur", "kron_bladandel", "kron_dod"),
}
TILED_FIELDS: frozenset[str] = frozenset(n for g in TILE_GROUPS.values() for n in g)
# Klassfält: nedskalas med den vanligaste klassen, och antalet klasser.
_TILE_CLASSES: dict[str, int] = {"wet_kind": 4}
# Grupper vars innehåll inte ändras under en körning.
_TILE_STATIC = frozenset({"hojd"})

_MAGIC_TILES = b"NEPT"

# Mellanbandets plantor per ruta (protokoll 17). Platsen räknas från rutans
# första kolumn och rad i längdenheter, `c0 · COL` och `r0 · ROW`, med en
# cells marginal åt båda håll (plantan står upp till 0,53 cellbredder från
# sitt centrum); höjd och kronradie i meter.
_COL = math.sqrt(2.0 / math.sqrt(3.0))       # = Grid.COL_SPACING
_ROW = _COL * math.sqrt(3.0) / 2.0          # = Grid.ROW_SPACING
PLANT_SPEC: tuple[tuple[str, str, tuple[float, float]], ...] = (
    ("x", "<u2", (-1.0, (TILE + 2) * _COL)),
    ("y", "<u2", (-1.0, (TILE + 2) * _ROW)),
    ("hojd", "<u2", (0.0, 64.0)),
    ("krona", "<u2", (0.0, 32.0)),
    ("blad", "|u1", (0.0, 1.0)),
    ("struktur", "|u1", (0.0, 1.0)),
    ("ton", "|u1", (0.0, 1.0)),
    ("skott", "|u1", (0.0, 16.0)),
    ("skott_yta", "|u1", (-24.0, 4.0)),
    ("skott_d", "|u1", (-16.0, -2.0)),
    ("dod", "|u1", (0.0, 1.0)),
)
PLANTOR_FIELDS: frozenset[str] = frozenset(
    {"plantor_ny", "plantor_rutor", "plantor_cell", "plantor_x", "plantor_y", "plantor_hojd",
     "plantor_krona", "plantor_blad", "plantor_struktur", "plantor_ton",
     "plantor_skott", "plantor_skott_yta", "plantor_skott_d", "plantor_dod"})


def _plant_block(width: int, tid: int, rows: dict[str, np.ndarray]) -> bytes:
    """En rutas plantrader som block: antalet (uint32, utfyllt till 8) och fälten."""
    ntx, _ = tile_grid(width, 1)
    ty, tx = divmod(int(tid), ntx)
    x0, y0 = tx * TILE * _COL, ty * TILE * _ROW
    n = int(rows["x"].shape[0])
    parts = [struct.pack("<II", n, 0)]
    for name, dt, (lo, hi) in PLANT_SPEC:
        v = rows[name].astype(np.float64)
        if name == "x":
            v = v - x0
        elif name == "y":
            v = v - y0
        top = float(np.iinfo(np.dtype(dt)).max)
        a = np.rint(np.clip((v - lo) / (hi - lo), 0.0, 1.0) * top).astype(dt)
        raw = a.tobytes()
        parts.append(raw)
        parts.append(b"\0" * _pad8(len(raw)))
    return b"".join(parts)


def tile_grid(width: int, height: int) -> tuple[int, int]:
    """Antalet rutor i kolumn- och radled."""
    return -(-int(width) // TILE), -(-int(height) // TILE)


def tile_extent(width: int, height: int, tid: int) -> tuple[int, int, int, int]:
    """Rutans första kolumn och rad, och dess bredd och höjd i celler på nivå 0."""
    ntx, _nty = tile_grid(width, height)
    ty, tx = divmod(int(tid), ntx)
    c0, r0 = tx * TILE, ty * TILE
    return c0, r0, min(TILE, int(width) - c0), min(TILE, int(height) - r0)


def tiles_from_rects(width: int, height: int, rects) -> dict[int, int]:
    """
    Rutorna en förfrågan täcker, med nivå: ruta -> nivå.

    Varje rektangel är `[tx0, ty0, tx1, ty1, nivå]` i rutor, halvöppen, och får
    gå över världens rand (torus): rutnumren tas modulo. Täcks en ruta av flera
    rektanglar gäller den finaste nivån.
    """
    ntx, nty = tile_grid(width, height)
    want: dict[int, int] = {}
    for r in rects or ():
        tx0, ty0, tx1, ty1, L = (int(x) for x in r[:5])
        L = min(max(L, 0), TILE_LEVELS - 1)
        xs = range(tx0, tx0 + min(max(tx1 - tx0, 0), ntx))
        ys = range(ty0, ty0 + min(max(ty1 - ty0, 0), nty))
        for ty in ys:
            for tx in xs:
                tid = (ty % nty) * ntx + (tx % ntx)
                if tid not in want or L < want[tid]:
                    want[tid] = L
    return want


def _level_shape(w: int, h: int, level: int) -> tuple[int, int]:
    f = 1 << int(level)
    return -(-w // f), -(-h // f)


def _downsample(sub: np.ndarray, w: int, h: int, level: int, classes: int) -> np.ndarray:
    """
    En rutas fält på nivå `level` ur dess kvantiserade nivå 0, (TILE, TILE)
    med giltiga celler i [:h, :w]. Celler utanför världen räknas inte.
    """
    if level == 0:
        return np.ascontiguousarray(sub[:h, :w])
    f = 1 << int(level)
    m = TILE // f
    valid = np.zeros((TILE, TILE), dtype=bool)
    valid[:h, :w] = True
    wl, hl = _level_shape(w, h, level)
    if classes:
        cnt = np.stack([((sub == k) & valid).reshape(m, f, m, f).sum(axis=(1, 3))
                        for k in range(classes)])
        out = np.argmax(cnt, axis=0).astype(sub.dtype)
    else:
        s = np.where(valid, sub, 0).astype(np.float64).reshape(m, f, m, f).sum(axis=(1, 3))
        n = valid.reshape(m, f, m, f).sum(axis=(1, 3))
        mean = s / np.maximum(n, 1)
        # Samma regel som kvantiseringen: ett positivt medel blir minst ett steg.
        out = np.where(s > 0, np.maximum(1.0, np.rint(mean)), np.rint(mean)).astype(sub.dtype)
    return np.ascontiguousarray(out[:hl, :wl])


class TileGeneration:
    """
    Rutorna ur en bildruta: varje fälts kvantiserade nivå 0, utfylld till hela
    rutor, och versionen per grupp och ruta räknad mot föregående generation.

    Generationen ändras inte efter bygget; packade block cachas i den och förs
    vidare till nästa generation så länge rutans version står still.
    """

    def __init__(self, frame: ViewFrame, prev: "TileGeneration | None" = None) -> None:
        W, H = int(frame.grid_width), int(frame.grid_height)
        self.width, self.height = W, H
        self.ntx, self.nty = tile_grid(W, H)
        self.tick = int(frame.tick)
        n_cells = W * H
        same = prev is not None and (prev.width, prev.height) == (W, H)
        self.q: dict[str, np.ndarray] = {}
        self.spec: dict[str, list] = {}      # fält -> [dtype, intervall]
        self.fields: dict[str, tuple[str, ...]] = {}
        self.versions: dict[str, np.ndarray] = {}
        nt = self.ntx * self.nty
        for g, names in TILE_GROUPS.items():
            if same and g in _TILE_STATIC and g in prev.fields:
                self.fields[g] = prev.fields[g]
                for n in prev.fields[g]:
                    self.q[n] = prev.q[n]
                    self.spec[n] = prev.spec[n]
                self.versions[g] = prev.versions[g]
                continue
            present = tuple(n for n in names
                            if np.asarray(getattr(frame, n)).shape == (n_cells,))
            if not present:
                continue
            changed = np.zeros(nt, dtype=bool)
            for n in present:
                a, qr = _quantize(n, np.asarray(getattr(frame, n)))
                pad = np.zeros((self.nty * TILE, self.ntx * TILE), dtype=a.dtype)
                pad[:H, :W] = a.reshape(H, W)
                self.q[n] = pad
                self.spec[n] = [pad.dtype.str, qr]
                if same and n in prev.q and prev.q[n].dtype == pad.dtype:
                    changed |= (pad != prev.q[n]).reshape(
                        self.nty, TILE, self.ntx, TILE).any(axis=(1, 3)).ravel()
                else:
                    changed[:] = True
            self.fields[g] = present
            if same and g in prev.versions and prev.fields.get(g) == present:
                self.versions[g] = prev.versions[g] + changed
            else:
                self.versions[g] = np.ones(nt, dtype=np.int64)
        # Mellanbandets plantor: rutorna ur den senaste ögonblicksbilden förs
        # vidare tills en ny tas, och en täckt ruta får ny version.
        self.plant_raw: dict[int, bytes] = dict(prev.plant_raw) if same else {}
        self.plant_versions = (prev.plant_versions.copy() if same
                               else np.zeros(nt, dtype=np.int64))
        if bool(getattr(frame, "plantor_ny", False)):
            cell = np.asarray(frame.plantor_cell, dtype=np.int64)
            rt = (cell // W) // TILE * self.ntx + (cell % W) // TILE
            order = np.argsort(rt, kind="stable")
            rt = rt[order]
            cols = {n: np.asarray(getattr(frame, "plantor_" + n))[order]
                    for n, _d, _q in PLANT_SPEC}
            for tid in np.asarray(frame.plantor_rutor, dtype=np.int64):
                a, b = np.searchsorted(rt, [tid, tid + 1])
                self.plant_raw[int(tid)] = _plant_block(
                    W, int(tid), {n: c[a:b] for n, c in cols.items()})
                self.plant_versions[tid] += 1
        self._cache: dict[tuple, bytes] = {}
        if same:
            for k, b in prev._cache.items():
                g, tid, _L, v = k
                if g in self.versions and int(self.versions[g][tid]) == v:
                    self._cache[k] = b
                elif g == "plantor" and int(self.plant_versions[tid]) == v:
                    self._cache[k] = b

    def plant_block(self, tid: int) -> tuple[bytes, int] | None:
        """Rutans plantblock komprimerat och dess Adler-32, eller None om rutan saknar bild."""
        raw = self.plant_raw.get(int(tid))
        if raw is None:
            return None
        v = int(self.plant_versions[tid])
        key = ("plantor", int(tid), 0, v)
        b = self._cache.get(key)
        if b is None:
            b = (zlib.compress(raw, 1), zlib.adler32(raw))
            self._cache[key] = b
        return b

    def block(self, g: str, tid: int, level: int) -> tuple[bytes, int]:
        """
        Gruppens fält i en ruta och nivå, efter varandra och vart och ett
        utfyllt till en multipel av åtta byte, zlib-komprimerade; och Adler-32
        över det okomprimerade blocket.
        """
        v = int(self.versions[g][tid])
        key = (g, int(tid), int(level), v)
        b = self._cache.get(key)
        if b is not None:
            return b
        c0, r0, w, h = tile_extent(self.width, self.height, tid)
        parts = []
        for n in self.fields[g]:
            sub = self.q[n][r0:r0 + TILE, c0:c0 + TILE]
            raw = _downsample(sub, w, h, level, _TILE_CLASSES.get(n, 0)).tobytes()
            parts.append(raw)
            parts.append(b"\0" * _pad8(len(raw)))
        raw = b"".join(parts)
        b = (zlib.compress(raw, 1), zlib.adler32(raw))
        self._cache[key] = b
        return b


def pack_tiles(gen: TileGeneration, want: dict[int, int],
               have: dict[tuple[str, int], tuple[int, int]],
               selftest: bool = False, plant_want=()) -> tuple[bytes | None, dict]:
    """
    Rutmeddelandet till en klient: varje grupp och ruta den vill ha (`want`,
    ruta -> nivå) vars nivå eller version skiljer från det den har (`have`,
    (grupp, ruta) -> (nivå, version)). Returnerar meddelandet, eller None om
    inget är nytt, och de poster som ska föras in i `have` när det skickats.

    `plant_want` är rutorna klienten vill ha mellanbandets plantor i; de går
    som gruppen `plantor` på nivå 0, med eget blockformat (`PLANT_SPEC`).
    """
    blocks, bufs, ny = [], [], {}
    for tid in plant_want:
        tid = int(tid)
        if tid >= gen.plant_versions.shape[0]:
            continue
        v = int(gen.plant_versions[tid])
        if v == 0 or have.get(("plantor", tid)) == (0, v):
            continue
        pb = gen.plant_block(tid)
        if pb is None:
            continue
        b, k = pb
        blocks.append(["plantor", tid, 0, v, len(b)] + ([k] if selftest else []))
        bufs.append(b)
        ny[("plantor", tid)] = (0, v)
    for g, ver in gen.versions.items():
        for tid, L in want.items():
            if tid >= ver.shape[0]:
                continue
            v = int(ver[tid])
            if have.get((g, tid)) == (L, v):
                continue
            b, k = gen.block(g, tid, L)
            blocks.append([g, int(tid), int(L), v, len(b)] + ([k] if selftest else []))
            bufs.append(b)
            ny[(g, tid)] = (L, v)
    if not blocks:
        return None, {}
    header = json.dumps(
        {"protocol": PROTOCOL_VERSION, "tick": gen.tick, "w": gen.width, "h": gen.height,
         "fields": {**{g: [[n] + gen.spec[n] for n in gen.fields[g]] for g in gen.fields},
                    "plantor": [[n, d, list(q)] for n, d, q in PLANT_SPEC]},
         "blocks": blocks},
        separators=(",", ":"),
    ).encode("utf-8")
    # Blocken är komprimerade och packas upp var för sig, så deras plats i
    # meddelandet behöver ingen gräns; gränserna gäller inuti varje block.
    payload = struct.pack("<I", len(header)) + header + b"".join(bufs)
    return _MAGIC_TILES + struct.pack("<BI", 0, len(payload)) + payload, ny


class TileAssembler:
    """
    Mottagarens bild av cellfälten: rutorna läggs in i hela världens arrayer på
    nivå 0, en grov nivå upprepad över sina celler. Fält som ingen ruta burit
    finns inte, och bildrutan får då en tom array, som en platt värld.
    """

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = int(width), int(height)
        self.fields: dict[str, np.ndarray] = {}
        self.blocks = 0

    def apply(self, payload: bytes) -> None:
        (hlen,) = struct.unpack("<I", payload[:4])
        header = json.loads(payload[4:4 + hlen].decode("utf-8"))
        got = int(header.get("protocol", -1))
        if got != PROTOCOL_VERSION:
            raise ValueError(f"rutor med protokoll {got}, klienten talar {PROTOCOL_VERSION}")
        W, H = int(header["w"]), int(header["h"])
        if (W, H) != (self.width, self.height):
            raise ValueError("rutornas värld har andra mått än den statiska posten")
        specs = header["fields"]
        off = 4 + hlen
        for blk in header["blocks"]:
            g, tid, L, _v, clen = blk[:5]
            raw = zlib.decompress(payload[off:off + clen])
            off += clen
            if len(blk) > 5 and zlib.adler32(raw) != blk[5]:
                raise ValueError(f"självtest: rutblock {g} {tid} nivå {L} stämmer inte")
            if g == "plantor":      # mellanbandets plantor; inget cellfält
                self.blocks += 1
                continue
            c0, r0, w, h = tile_extent(W, H, tid)
            wl, hl = _level_shape(w, h, L)
            f = 1 << int(L)
            p = 0
            for n, d, q in specs[g]:
                dt = np.dtype(d)
                a = np.frombuffer(raw, dtype=dt, count=wl * hl, offset=p).reshape(hl, wl)
                p += wl * hl * dt.itemsize
                p += _pad8(p)
                a = _dequantize(a, q)
                if f > 1:
                    a = np.repeat(np.repeat(a, f, axis=0), f, axis=1)[:h, :w]
                dst = self.fields.get(n)
                if dst is None:
                    dst = np.zeros(W * H, dtype=a.dtype)
                    self.fields[n] = dst
                dst.reshape(H, W)[r0:r0 + h, c0:c0 + w] = a
            self.blocks += 1

    def fill(self, frame: ViewFrame) -> ViewFrame:
        """Sätt bildrutans cellfält till kopior av det som tagits emot."""
        for n, a in self.fields.items():
            setattr(frame, n, a.copy())
        return frame
