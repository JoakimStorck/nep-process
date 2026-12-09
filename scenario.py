"""
Scenario: en körnings utgångsläge som data i stället för som kommandorad.

Kommandoraden hade vuxit till fjorton flaggor varav sex bara beskrev
scenariot, och tre av dem — `nutrient_input`, `nutrient_init`,
`detritus_init` — skalar alltid tillsammans men räknades fram för hand vid
varje körning. De hann gå isär två gånger.

Två saker den här formen ger utöver kortare kommandorad:

**Bördigheten blir ett tal.** Jämvikten skalar linjärt med näringsflödet, så
faktor 4 betyder fyra gånger alla tre. Det går inte längre att sätta dem
inkonsekvent.

**Insättningen kan uttryckas som en princip.** `fauna.insatts_vid:
"jamvikt"` i stället för ett tickvärde jag gissat fram — det felet gjorde
både p87 och p97 ogiltiga, eftersom faunan mötte en halvfärdig flora.

Filen skrivs till körningens katalog, så att varje utfall bär sitt eget
utgångsläge.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

from world import DYGN

# Bördighetens basvärden vid faktor 1.
#
# `_NUTRIENT_INIT_BASE` och `_DETRITUS_INIT_BASE` är **kalibrerade** mot den
# uppmätta jämvikten i p201 (`f6-256-utan-fauna`, 80 000 tick, bördighet 4),
# anpassad från månad 1 000: fri näring ~975 kg, flora 6 375 kg, förna
# 7,06e5 kg — över 65 536 celler och delat med bördigheten. Florans andel
# läggs i den fria poolen som i 0086, eftersom sådden betalas därifrån.
#
# De ersätter 0086:s identitet `mineralisering = nutrient_input · n_cells /
# nutrient_loss_frac` (0,117 och 21,16), som bara kände mineraliseringens
# förlustväg. Sedan urlakningen och sedimenttransporten kom bär den vägen
# högst 12 % av förlusten, och sådden hamnade drygt fem gånger över
# jämvikten — se p198, 0201 och p201 i TODO.md.
#
# Förbehåll: förlusten per varv bestäms av terrängens hydrologi, så värdena
# är jämvikt för f6-256:s terräng och en approximation för andra. Att de
# skalar linjärt med bördigheten är antaget, inte mätt.
_NUTRIENT_INPUT_BASE = 4.6e-5
_NUTRIENT_INIT_BASE = 0.0280
_DETRITUS_INIT_BASE = 2.69

# Sentinel: låt simuleringen själv upptäcka när floran nått jämvikt, i stället
# för att gissa ett tickvärde. Jämvikten infaller olika sent vid olika
# bördighet, och ett tal mätt vid faktor 1 och 4 är en gissning utanför det
# intervallet. Se `Population._fauna_release_now`.
_EQUILIBRIUM_TICKS = -1


@dataclass
class VarldSpec:
    bredd: int = 64
    hojd: int = 256
    dt: float = DYGN   # ett dygn i månader (0250)
    # En multiplikator på näringsflödet. Skalar nutrient_input, nutrient_init
    # och detritus_init tillsammans, eftersom jämvikten är linjär i flödet.
    bordighet: float = 1.0
    # Världens position på planeten. Klimatet härleds ur de två — se
    # `klimat.py`. Latituden är världens som helhet och inte ett fält över
    # celler: en dalgång på en kilometer ligger *på* en breddgrad. Negativ
    # latitud lägger världen på södra halvklotet och inverterar årstiden.
    #
    # Kontinentalitet 0 är en ö i havet, 1 är mitt i en landmassa. Den styr
    # årstidens djup och dess eftersläpning mot solen, alltså underlagets
    # termiska tröghet — samma breddgrad kan bära Dublin och Irkutsk.
    # På den öppna regionen härleds den ur planetens klimat (`klimat_planet`,
    # 0524) och får inte anges; None ger världens förval 0,55 på torusen.
    latitud: float = 48.0
    kontinentalitet: float | None = None
    # Longituden i grader. Läses bara på den öppna regionen, där latitud och
    # longitud är regionens position på planeten och terrängfältets
    # tangentpunkt (`docs/varldens-skala.md` 5.4). Klimatet läser den inte.
    longitud: float = 0.0
    # Terrängen. Utelämnad eller None ger en platt värld, vilket är vad varje
    # scenario före Steg 7 antog — de behöver därför inte ändras. Nycklarna är
    # fälten i terrain.TerrainParams; okända nycklar är fel, inte tystnad.
    terrang: dict | None = None
    # Randen (`docs/varldens-skala.md` 5): "torus" eller "oppen", regionen som
    # ett utsnitt med en spökring (P10). Den öppna regionen är byggd för
    # världen och vattnet men inte än för populationen (P10 steg 4–6).
    rand: str = "torus"
    # Den öppna regionens radie i celler (beslutat 3 december,
    # `docs/varldens-skala.md` 5.3): regionen är en sexhörning om
    # 3R² + 3R + 1 celler. Krävs på den öppna regionen, där `bredd` och
    # `hojd` inte gäller; R = 36 ger 3 997 celler, nära 64².
    radie: int = 0


@dataclass
class FloraSpec:
    """
    Florans utgångsläge.

    Sådden hade ingen plats i scenariofilen alls, trots att den avgör hur
    världen ser ut vid tick 0. Regeln låg i `Population.__init__` och bytte
    dessutom gren beroende på om faunan var insatt än — vilket gav en
    fjärdedels värld för samma fil, se 0130. En underförstådd regel som ändrar
    utgångsläget hör hemma i filen, inte i koden.
    """
    # "bordighet" = så tills markens fria näring är förbrukad, alltså exakt så
    # mycket vävnad som bördigheten bär. Ett tal = måltotal i kg.
    sadd: Any = "bordighet"
    # Medelmassa per sådd planta. Antalet faller ut ur måltotalen delat med
    # det här talet, i stället för ur cellantalet.
    plantmassa: float = 1.32
    # Fröbankens genotypplatser per cell och kull (P13 F2, beslut 3b):
    # `PopParams.flora_frobank_platser`. Fler platser ger mer mångfald lokalt
    # till priset av 8 byte per plats, kull och cell.
    frobank_platser: int = 5


@dataclass
class FaunaSpec:
    antal: int = 20
    # Heltal = tick. "jamvikt" = när floran nått stationärt tillstånd.
    insatts_vid: Any = 0
    # Antal grundargrupper. Flera fläckar ger genetisk struktur från start i
    # stället för en enda linje — mätt i p91 tog två grundarlinjer av tjugo 73
    # procent av avkommorna.
    flackar: int = 1
    flackradie: float = 0.0
    # Avstånd mellan gruppernas tyngdpunkter i traitrymden (logit-enheter), och
    # skala på spridningen inom varje grupp. Kvoten avgör om det blir raser
    # eller arter. 0 = alla grundare ur samma fördelning.
    grupp_avstand: float = 0.0
    grupp_spridning: float = 1.0
    max_antal: int = 4096
    # Grundarnas kost (0370). "likformig": `diet` dras likformigt över hela
    # axeln som de andra dragen. "vaxtatare": `diet` dras likformigt i den
    # del av axeln där växtföda tas upp bättre än kadaver
    # (`phenotype.diet_vaxtatargrans`). En värld som bara har växter vid
    # start kan bara ha fått sina grundare från en art som lever på växter;
    # med likformig kost var hälften asätare och svalt inom två veckor
    # (mätt 4 december, docs/scenariers-anatomi.md 2).
    kost: str = "likformig"


# Grundarnas kost, se `FaunaSpec.kost`.
KOSTER = ("likformig", "vaxtatare")


@dataclass
class FysiologiSpec:
    # Multiplikator på marschfarten. Skalar `AgentParams.v_travel_ref`, alltså
    # den riktade förflyttningen vid full gas — se `Body.marschfart()`.
    #
    # Fram till 0220 gick skalan via `drag_lin = 220/fartskala`, som satte
    # jämviktsfarten i den kraftbalans marschfarten härleddes ur. Kraftbalansen
    # togs bort i 0219 och `drag_lin` i 0220; däremellan hade fartskalan ingen
    # verkan alls, vilket upptäcktes i 0220 och rättas här (0221).
    fartskala: float = 1.0
    sociability: float | None = None
    sociability_sd: float = 0.5


@dataclass
class Scenario:
    namn: str = "standard"
    varld: VarldSpec = field(default_factory=VarldSpec)
    flora: FloraSpec = field(default_factory=FloraSpec)
    fauna: FaunaSpec = field(default_factory=FaunaSpec)
    fysiologi: FysiologiSpec = field(default_factory=FysiologiSpec)

    # -- härledda världsvärden ------------------------------------------

    @property
    def nutrient_input(self) -> float:
        return _NUTRIENT_INPUT_BASE * float(self.varld.bordighet)

    @property
    def nutrient_init(self) -> float:
        return _NUTRIENT_INIT_BASE * float(self.varld.bordighet) * self.jamviktsfaktor

    @property
    def detritus_init(self) -> float:
        return _DETRITUS_INIT_BASE * float(self.varld.bordighet) * self.jamviktsfaktor

    @property
    def jamviktsfaktor(self) -> float:
        """
        Startförrådets skala mot basvärdena (0269): den totala externa
        tillförseln, vittring plus kväve ur luften, delad med vittringen.

        Basvärdena är jämvikten för vittringen ensam (p201). Med kvävet ur
        luften ska startförrådet vara den jämvikt den större tillförseln ger
        (princip 3 i docs/geologin-och-vattnet.md 5; användarens beslut 29
        november). Att jämvikten skalar linjärt med tillförseln är samma
        antagande som bördigheten redan gör — förlusterna går som förrådet —
        och är inte mätt.
        """
        from world import WorldParams
        from phenotype import LENGTH_UNIT_M
        vitt = float(self.nutrient_input)                    # kg per cell och månad, medel
        if vitt <= 0.0:
            return 1.0
        wp = WorldParams()
        luft = (float(wp.kvave_ur_luften) * float(LENGTH_UNIT_M) ** 2 / 1000.0
                / float(wp.year_len))                         # kg per cell och månad
        tp = self.terrain
        if str(self.varld.rand) != "torus":
            # Havets andel är regionens, räknad ur terrängfältet i ett urval
            # av cellerna (`terrain.havsandel_klot`).
            from grid import Grid
            from terrain import havsandel_klot
            g = Grid(radie=int(self.varld.radie), rand="oppen")
            ej_hav = 1.0 - havsandel_klot(g, tp)
        else:
            ej_hav = 1.0 - float(tp.hav_andel) if tp is not None else 1.0
        return 1.0 + luft * ej_hav / vitt

    @property
    def terrain(self):
        """TerrainParams, eller None för en platt värld."""
        raw = self.varld.terrang
        if raw is None:
            return None
        from terrain import TerrainParams

        known = set(TerrainParams.__dataclass_fields__)
        okänt = set(raw) - known
        if okänt:
            raise ValueError(f"okända fält i varld.terrang: {sorted(okänt)}")
        # Nycklar som bara den ena randen läser är fel i den andra, inte
        # tystnad (`docs/geologin-och-vattnet.md` 2.1).
        rand = str(self.varld.rand)
        bara_torus = {"hav_andel", "hav_lutning", "lambda_max_frac",
                      "hurst", "noise_sd", "lambda_ref"}
        bara_plan = {"lambda_max", "omland", "sd_ref", "sd_lam_lo", "sd_lam_hi",
                     "skorpa_lam_min", "skorpa_lam_max", "skorpa_beta", "skorpa_moder",
                     "skorpa_prov"}
        if {"fonster_rad", "fonster_kol"} & set(raw):
            raise ValueError("varld.terrang: fönstret sätts ur positionen; regionens mitt ligger där")
        if {"latitud", "longitud"} & set(raw):
            raise ValueError("varld.terrang: positionen anges som varld.latitud och varld.longitud")
        if rand == "torus":
            fel = set(raw) & bara_plan
        elif rand == "oppen":
            fel = set(raw) & bara_torus
            for nyckel in ("lambda_max", "sd_ref"):
                if nyckel not in raw:
                    raise ValueError(f"varld.terrang.{nyckel} krävs på den öppna regionen")
        else:
            raise ValueError(f"varld.rand måste vara torus eller oppen, fick {rand!r}")
        if fel:
            raise ValueError(f"varld.terrang: {sorted(fel)} gäller inte randen {rand!r}")
        if rand == "oppen" and self.varld.kontinentalitet is not None:
            raise ValueError("varld.kontinentalitet härleds ur planetens klimat på den öppna "
                             "regionen (geologin 3.1, 0524) och anges inte")
        tp = TerrainParams(**raw)
        if rand == "oppen":
            import dataclasses
            # Positionen är regionens mitt: tangentpunkten ligger mitt i
            # fönstret, och raden är jämn så att radförskjutningen stämmer.
            # Mittcellen är (R, R) i sexhörningens ruta.
            R = int(self.varld.radie)
            tp = dataclasses.replace(tp, latitud=float(self.varld.latitud),
                                     longitud=float(self.varld.longitud),
                                     fonster_rad=-(R & ~1), fonster_kol=-R)
        if tp.former is not None and not isinstance(tp.former, list):
            raise ValueError("varld.terrang.former måste vara en lista av former")
        return tp

    @property
    def flora_seed_kg(self) -> float | None:
        """Måltotal för sådden i kg, eller None för bördighetsregeln."""
        v = self.flora.sadd
        if isinstance(v, str):
            key = v.strip().lower()
            if key in ("bordighet", "bördighet", "fertility", "jamvikt", "jämvikt"):
                return None
            raise ValueError(f"okänt värde för flora.sadd: {v!r}")
        return float(v)

    @property
    def flora_jamvikt(self) -> bool:
        """Starten ur modellen för jämvikten (0272), `flora.sadd: jamvikt`."""
        v = self.flora.sadd
        return isinstance(v, str) and v.strip().lower() in ("jamvikt", "jämvikt")

    @property
    def fauna_at_tick(self) -> int:
        v = self.fauna.insatts_vid
        if isinstance(v, str):
            key = v.strip().lower()
            if key in ("jamvikt", "jämvikt", "equilibrium"):
                return _EQUILIBRIUM_TICKS
            if key in ("start", "genast", "0"):
                return 0
            raise ValueError(f"okänt värde för fauna.insatts_vid: {v!r}")
        return int(v)

    @property
    def v_travel_ref_skala(self) -> float:
        """Multiplikator på `AgentParams.v_travel_ref` (0221)."""
        return max(1e-6, float(self.fysiologi.fartskala))

    # -- serialisering ---------------------------------------------------

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Scenario":
        def _kontrollera_kost(f: FaunaSpec) -> FaunaSpec:
            if str(f.kost) not in KOSTER:
                raise ValueError(f"fauna.kost måste vara en av {list(KOSTER)}, fick {f.kost!r}")
            return f

        def sub(cls, key):
            raw = dict(d.get(key) or {})
            known = {f for f in cls.__dataclass_fields__}
            okänt = set(raw) - known
            if okänt:
                raise ValueError(f"okända fält i {key}: {sorted(okänt)}")
            return cls(**raw)

        known_top = {"namn", "varld", "flora", "fauna", "fysiologi"}
        okänt = set(d) - known_top
        if okänt:
            raise ValueError(f"okända fält i scenariot: {sorted(okänt)}")
        rv = dict(d.get("varld") or {})
        if str(rv.get("rand", "torus")) == "oppen":
            if {"bredd", "hojd"} & set(rv):
                raise ValueError("varld: den öppna regionen är en sexhörning; ange radie, inte bredd och hojd")
            if int(rv.get("radie", 0)) <= 0:
                raise ValueError("varld.radie krävs på den öppna regionen")
        elif "radie" in rv:
            raise ValueError("varld.radie gäller bara den öppna regionen")
        return Scenario(
            namn=str(d.get("namn", "namnlöst")),
            varld=sub(VarldSpec, "varld"),
            flora=sub(FloraSpec, "flora"),
            fauna=_kontrollera_kost(sub(FaunaSpec, "fauna")),
            fysiologi=sub(FysiologiSpec, "fysiologi"),
        )

    @staticmethod
    def load(path: str) -> "Scenario":
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            return Scenario.from_dict(yaml.safe_load(fh) or {})

    def dump(self, path: str) -> None:
        """Skriv scenariot till körningens katalog, för spårbarhet."""
        import yaml

        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, allow_unicode=True, sort_keys=False)

    def summary(self) -> str:
        tp = self.terrain
        terr = (
            "platt värld"
            if tp is None
            else (
                f"terräng frö {tp.seed} relief {tp.relief:g} öppen region, "
                f"band {tp.lambda_min:g}–{tp.lambda_max:g} β{tp.beta:g} H{tp.hurst:g} "
                f"position {tp.latitud:g}°, {tp.longitud:g}°"
            ) if str(self.varld.rand) != "torus"
            else (
                f"terräng frö {tp.seed} relief {tp.relief:g} "
                f"band {tp.lambda_min:g}–{tp.lambda_max_frac:g}x celler β{tp.beta:g} H{tp.hurst:g} "
                + (f"hav {100*tp.hav_andel:g} % lutning {tp.hav_lutning:g}x"
                   if not tp.former else f"{len(tp.former)} placerade former")
            )
        )
        return (
            f"scenario '{self.namn}': {terr}, "
            + (f"sexhörning radie {self.varld.radie} ({3 * self.varld.radie ** 2 + 3 * self.varld.radie + 1} celler), "
               if str(self.varld.rand) != "torus" else f"{self.varld.bredd}x{self.varld.hojd}, ")
            + f"bördighet {self.varld.bordighet:g} "
            f"(nutrient_input {self.nutrient_input:.3e}), "
            f"flora {'bördighetens tak' if self.flora_seed_kg is None else f'{self.flora_seed_kg:g} kg'} "
            f"a {self.flora.plantmassa:g} kg, "
            f"{self.fauna.antal} djur i {self.fauna.flackar} fläck(ar) "
            f"radie {self.fauna.flackradie:g} vid tick {self.fauna_at_tick}, "
            f"gruppavstånd {self.fauna.grupp_avstand:g}/spridning "
            f"{self.fauna.grupp_spridning:g}, kost {self.fauna.kost}, "
            f"fartskala {self.fysiologi.fartskala:g}"
        )
