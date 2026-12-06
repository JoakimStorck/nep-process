# 06 Mekanism, källa och frihet — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

Varifrån kommer modellens tal, och hur vet läsaren vilka som är fysik, vilka
som är lästa ur en källa, vilka som är anpassade och vilka som bara är
valda? Läsaren ska förstå regeln "mekanism före heuristik", hur projektet
håller reda på varje påståendes status, och vilka friheter modellen tar —
öppet, så att de inte förväxlas med resultat.

---

## 6.1 Mekanism före heuristik

**I allmänhet.**

- En modell som anpassats till rätt utfall av fel skäl ger fel svar så fort
  förhållandena ändras; Kirchner kallar kravet "the right answers for the
  right reasons". [allmän kunskap — källa behövs; förslag: Kirchner 2006.]
- Klimatmodellernas "flödeskorrektion" (flux adjustment), en konstgjord term
  som höll kopplade modeller från att driva, är ett känt exempel på en
  motkraft som byggts för att nå ett önskat utfall, och den fasades ut när
  modellerna blev bättre. [allmän kunskap — källa behövs; förslag: IPCC
  AR4 (2007), WG1 kap. 8, avsnittet om flux adjustments.]
- Ekvifinalitet (Beven 2006) gör att ett gott anpassat utfall inte bevisar
  mekanismen.

**I modellen.**

- **Princip 1** (CLAUDE.md): "Kod ska modellera en process, inte producera
  ett önskat utfall. Konstanter härleds fysiskt; en kalibrerad konstant
  markeras som sådan i kommentar, med vad den kalibrerades mot. Bygg aldrig
  en ny motkraft för att nå ett önskat utfall — hitta den saknade mekanismen
  i stället."
- **Protesen som står kvar:** `ESTABLISH_CROWD` (etableringens trängsel) "är
  protes för saknad underhållsrespiration — den avvecklas sist, efter
  respirationen, en ändring per körning" (CLAUDE.md, "Vad som inte får
  göras"). Regeln: ta inte bort en heuristik innan mekanismen som ersätter
  den finns och är mätt.
- **Granskningen 30 november** (`rapporter/2026-11-30-heuristik-granskning.md`):
  omkring 180 konstanter, former och regler i klimatet, vattnet, näringen och
  floran klassades. Fyra mönster gick igen:
  1. saknade mekanismer ersatta med kalibrerade proteser (underhållsrespirationen,
     humus, kvävets återtagning, perkolation, snö och tjäle, fenologi);
  2. takter utan källa, ofta runda tal (0,25 per månad för basflödet,
     0,077 för nedbrytningen, 0,6 för urlakningen …);
  3. formler som ser fysikaliska ut men har fel skala (nederbördens årstid som
     "Clausius–Clapeyron", `2^(ΔT/10)`, gav en årstid dubbelt så stark som
     CRU:s; orografin normerad mot världens högsta punkt, så 53 m relief gav
     +60 % regn);
  4. tal kalibrerade mot faunan (`flora_root_dieback`, "ger flest djur").
- **Vad det betydde:** "Arbetet med vattnet (0275–0280) visade gång på gång
  att utfallet bestämdes av en konstant utan källa … När de byttes mot fysik
  och data flyttade floran sig med en faktor två eller mer" (rapporten, 1).
  Vattnets pris gick från 1 740 kg/kg till 200, i nivå med FAO:s 180–300
  (`docs/vaxternas-livscykel.md` 10.6a).
- **En storhet utan enhet** (`README.md` 7): "Den ser ut som ett tal och beter
  sig som ett tal, men den går inte att ställa mot något utanför modellen —
  och därmed går den inte heller att sätta fel på ett sätt som märks."
  Exemplen: höjden var enhetslös, `water_extract_frac` var per tick där den
  skulle vara per månad, och temperaturens höjdgradient valdes "mot vad den
  gjorde med tillväxtgrinden i stället för mot 6,5 grader per kilometer".

**Vägval.** Granskningens ordning (vattnet före kvävet, kvävet före
respirationen, protesen sist) blev arbetsplanens P2–P4 (`TODO.md`). Klimatets
och vattnets poster (H0–H6) byggdes i 0282–0286; nederbördens årstid och
orografin i exemplen ovan är alltså rättade.

---

## 6.2 Talen ur litteraturen

**I allmänhet.**

- Fysiologins tal kommer ofta som *allometrier*, potenslagar i kroppsmassa
  (Kleibers ¾-lag för ämnesomsättningen); de är empiriska samband över
  många arter, med spridning kring linjen. [allmän kunskap — källa behövs;
  förslag: Kleiber M (1932), "Body size and metabolism", *Hilgardia* 6:
  315–353; Peters RH (1983), *The Ecological Implications of Body Size*,
  Cambridge UP; West GB, Brown JH, Enquist BJ (1997), "A general model for
  the origin of allometric scaling laws in biology", *Science* 276: 122–126.]
- Ett tal ur en källa har ett giltighetsområde (arter, storlekar, klimat).
  Att föra det utanför området är en frihet, inte en förankring.
- Klimatdata finns som gridade klimatologier (CRU). [I `refs/`:
  `new-2002`, New m.fl. 2002, CRU CL 2.0.]

**I modellen.**

- **Regeln** (CLAUDE.md; `refs/README.md`): källorna ligger i fulltext i
  `refs/`, namngivna `förstaförfattare-år.pdf`. Grunddokumenten hänvisar till
  filen, och "ett tal som läses ur en källa märks med var det står:
  ekvation, tabell eller avläst ur figur". Listan har en status per källa:
  finns, saknas, ingen åtkomst, valfri.
- **Exempel på tal ur källor** (enligt `refs/README.md`):

  | tal | källa | var |
  |---|---|---|
  | travfarten `1,09 · M^0,222` m/s | `heglund-1988` | tabell 3 |
  | sömnen `9,47 · M^−0,159` h | `savage-2007` | — |
  | munnens bredd `8,6 · M^0,36` mm | `illius-1987` | — |
  | ljusutnyttjandet ε 2,4 g/MJ | `ruimy-1995` | säsongsmedel (`docs/vaxternas-livscykel.md` 10.6a) |
  | kvävefixeringen 0,23–0,31 g N/m²·år i tempererad gräsmark | `cleveland-1999` | tabell 5b |
  | basflödets κ 0,08 per dygn (Köppen Cf) | `beck-2013` | tabell 4, s. 7856 |
  | nettotransportkostnaden `90,28 · L_E^−0,77` J/kg·m | `pontzer-2007` | fig. 2A, tabell 4 |
  | ropets räckvidd 47 m | `green-2020` | (0376) |
  | bladens respiration mot kväve | `reich-2008` | tabell 1, s. 797 |

- **Klimatet:** astronomin, Penman–Monteith (FAO-56), Ångström och CRU:s
  klimatologi är klass A eller B i granskningen ("Klimatet och strålningen
  står på fast grund").
- **Luckor som är utskrivna:** djurens täthet jämfördes med "2 kg herbivor
  10–100/km²" utan källa, och en jämförelse "bör göras mot ett samband
  mellan täthet och kroppsmassa ur en källa (till exempel Damuth 1981), som
  inte finns i `refs/`" (`docs/varldens-skala.md` 1.1). Gräsmarkens stående
  massa 100–400 g/m² "har ingen källa i `refs/`" (samma ställe). I
  refs-listan: "källa saknas i dokumentet: återhämtningen efter hårt arbete".
- **Ärlighet om citat:** granskningen skriver "Inga sidhänvisningar har
  hittats på", och kandidater som inte kontrollerats märks "källa ska letas
  fram".

**Friheter.** Allometrier mätta på djur från tiotals gram till ton används
för djur på 0,4–1,2 kg; där en källa inte täcker modellens räckvidd står det
(t.ex. `refs/README.md` om räckvidder 0,2–0,9 m).

---

## 6.3 Härlett, kalibrerat och valt

**I allmänhet.**

- Parametrar brukar delas i fysikaliska konstanter, uppmätta värden,
  kalibrerade (anpassade så att modellen träffar data) och fria. En
  känslighetsanalys visar vilka som betyder något. [allmän kunskap — källa
  behövs; förslag: Saltelli A m.fl. (2008), *Global Sensitivity Analysis:
  The Primer*, Wiley.]
- Kalibrering mot modellens eget utfall (snarare än mot oberoende data) är
  cirkulär: talet kan bara reproducera det det anpassades till. [allmän
  kunskap — källa behövs; förslag: Hartig F m.fl. (2011), "Statistical
  inference for stochastic simulation models — theory and application",
  *Ecol. Lett.* 14: 816–827, för kalibrering av stokastiska modeller.]

**I modellen.** Granskningens fyra klasser (rapporten, Sammanfattning):
**A** härledd ur fysik, **B** empiriskt samband med källa, **C** kalibrerad
mot modellens eget beteende eller omräknad från ett enhetslöst tal, **D**
heuristik utan mekanism och källa. Exempel ur hela modellen:

- **Härlett (A):**
  - centrumavståndet ur cellens area, `d = √(2A/√3)`;
  - solhöjd, dagslängd och instrålning ur latituden "som exakt astronomi
    utan en enda kalibrerad konstant" (`README.md` 7);
  - invandringens flöde `J = ρ d̄ / π` och bandets bredd `√(4Dτ)`
    (`docs/varldens-skala.md` 5.3);
  - betningens form ur tidsbudgeten och den svepta ytan (0176).
- **Med källa (B):** tabellen i 6.2.
- **Kalibrerat (C), och märkt:**
  - bördighetens basvärden (`_NUTRIENT_INPUT_BASE = 4,6e-5` m.fl.),
    "kalibrerade mot den uppmätta jämvikten i p201 … Att de skalar linjärt
    med bördigheten är antaget, inte mätt" (`scenario.py`);
  - flockens tidskonstanter 7,6 och 19 dygn, "kalibrerade mot de tidigare
    talen per synrunda" (0379);
  - ropets takt, en per dygn: "kalibrerat mot sannolikheten `soc_bias` per
    synrunda … ingen källa för takten fanns" (0383);
  - klimatets årsmedel och amplitud, en uppslagsformel "anpassad mot jordens
    klimatologi en gång" (sjutton stationer; `README.md` 7, rapporten 3.1);
  - terrängens spektrum och relief, anpassade mot kusttal och sjöandel
    (rapporten 4).
- **Valt:**
  - cellen 100 m², en ar (användarens beslut, `docs/varldens-skala.md` 1);
  - latituden 30° N och kontinentaliteten 0,55 i scenarierna;
  - bördigheten 4,0: "Bördigheten 4,0 har ingen härledning; den är ärvd från
    mindre världar och inte skalfri" (`docs/scenariers-anatomi.md` 3.1);
  - randbandets tidskonstant en månad ("valt") och landskapets tolv månader
    ("användarens val") (5.3);
  - `sociability: 0.8` låst i alla scenarier, vilket gör en ärftlig egenskap
    oselekterbar (`docs/scenariers-anatomi.md` 2);
  - tidssteget 0,02 månader, ett val som ingen gjort (0250).
- **Regeln för scenariot** (`docs/scenariers-anatomi.md` 1.1, 1.2):
  "Filen anger avsikter. Koden härleder tal." Och provet för vad som hör till
  scenariot: "kan två olika värden vara samtidigt riktiga i två körningar?
  Bördighet ja, cellarea nej."

**Friheter.** Ett C-tal är tillåtet om det är märkt; ett D-tal är en skuld som
står i granskningens åtgärdslista (H0–H18).

---

## 6.4 Byggt, mätt, beslutat, förslag, falsifierat

**I allmänhet.**

- Vetenskapens motor är att hypoteser kan förkastas; Platts "strong
  inference" ställer upp alternativa hypoteser och experiment som utesluter.
  [allmän kunskap — källa behövs; förslag: Popper K (1959), *The Logic of
  Scientific Discovery*; Platt JR (1964), "Strong inference", *Science* 146:
  347–353.]
- Negativa resultat publiceras sällan (lådeffekten), och kunskapen om vad
  som inte fungerar går förlorad. [allmän kunskap — källa behövs; förslag:
  Rosenthal R (1979), "The file drawer problem and tolerance for null
  results", *Psychol. Bull.* 86: 638–641.]
- I programvara dokumenteras beslut med sitt sammanhang (architecture
  decision records); i ekologisk modellering samlar TRACE modellens
  utveckling och provning. [allmän kunskap — källa behövs; förslag: Nygard M
  (2011), "Documenting architecture decisions", blogg; Grimm m.fl. 2014
  (TRACE); för modellbeskrivning ODD: Grimm V m.fl. (2006), "A standard
  protocol for describing individual-based and agent-based models", *Ecol.
  Model.* 198: 115–126, och uppdateringarna 2010 och 2020.]

**I modellen.**

- **De fem statusorden** (varje grunddokuments huvud, t.ex.
  `docs/varldens-skala.md`):
  - **Byggt** — beskriver koden som den är, med fil och parameter;
  - **Mätt** — uppmätt utfall, med körning och commit;
  - **Beslutat** — låst inriktning som inte öppnas under implementationen;
  - **Förslag** — ännu inte beslutat; "användaren avgör formen och de
    förankrade konstanterna innan något byggs";
  - **Falsifierat** — prövat och förkastat; "ska inte prövas om".
- **Livscykeln:** Förslag → Beslutat (användaren) → Byggt (patch) → Mätt
  (körning). Ett Förslag kan bli Falsifierat utan att byggas, eller byggas,
  mätas och dras tillbaka. Rubrikerna bär ofta flera statusar och datum, t.ex.
  "2.5 Faunans kärna i arrayer (P12) — *Beslutat* 5 december; E1 *Byggt*
  0405–0407, E2 *Byggt* 0408 …".
- **Falsifierat, exempel:**
  - latituden som cellfält (`docs/varldens-skala.md` 3.1);
  - glesning av hydro, "falsifierat som behov" (4.1): jämviktslösningen
    kostar mindre än diffusionen;
  - parallelliseringen av tillväxtkärnan (0117, tillbakadragen i 0119);
  - vägkostnaden samlad över alla djur (0413);
  - budgetens mål med glesare omprövning (T2, "prövat, inte infört", 2.3).
- **Var statusen står** (CLAUDE.md, "Var planen finns"): ett grunddokument
  per område är den gällande sanningen; KRONIKA.md är historiken med en rad
  och en sektion per patch (fyrsiffrigt nummer, 0001–0417); TODO.md är
  planen; `rapporter/` är försöksrapporter i IMRAD-form som "inte är gällande
  sanning"; `ideer/` är idéer som varken är plan eller sanning.
- **Misslyckanden dokumenteras lika noga** (princip 2): "en falsifierad
  hypotes skrivs in i KRONIKA.md så att den inte prövas om". 0413:s sektion
  "är hela patchen".
- **Projektet använder inte ODD eller TRACE**; grunddokumenten med statusord
  och krönikan fyller i praktiken samma roll. Det kan vara värt en mening i
  boken (kapitel 10 tar upp ODD).

---

## 6.5 Modellens friheter

**I allmänhet.**

- Varje modell abstraherar; frågan är om abstraktionerna är uttalade. En
  inkonsistens som är känd är en öppen fråga; en som är okänd är en felkälla.
- Vetenskaplig visualisering skiljer på data och framställning
  (färgskalor, belysning, utfyllnad); en bild utan utskrivna konventioner
  kan föra läsaren bakom ljuset. [allmän kunskap — källa behövs; förslag:
  Tufte 1983.]

**I modellen.** Manifestets formulering (`README.md` 7): "Att skriva ut det
här är avsiktligt: en inkonsistens som står i manifestet är en öppen fråga,
medan en som bara finns i koden är en dold felkälla."

- **Tekniska friheter:**
  - hexagonala celler på 100 m²; fält per cell, djuren kontinuerliga;
  - ticken en timme, floran i veckotakt, vattnet löst till jämvikt varje
    dygn;
  - regionen som utsnitt med spegel och randband; planeten beskriven men inte
    simulerad;
  - en modellplanta som individ, utan beslut om vad den motsvarar (A8);
  - djurens beslut i ett litet neuronnät per individ; 32 egenskaper per
    organism.
- **Kalibrerade proteser:** `ESTABLISH_CROWD`; tidigare `water_per_kg`, "ett
  kalibrerat tal utan enhet som sattes mot ett ljustak som inte längre
  finns" (`TODO.md` 1).
- **Valda tal:** listan i 6.3.
- **Konventioner i bilden** (`docs/bilden.md` 2, 15): djurets kroppsform,
  plantans form ur ett formbibliotek, sol, dis och sikten 30 km, klonernas
  utströdning, ögats plats i huvudet, klientens dygnsklocka.
- **Friheter som inte tas:**
  - vind i gräset ritas inte, eftersom modellen har en fast vind (`docs/bilden.md`
    9.8);
  - ingen hård rand, ingen latitud som cellfält, ingen plattektonik som process
    (`docs/varldens-skala.md` 8);
  - inga spawnregler (kapitel 2).
- **Konstnärliga friheter som blev modell:** plantans plats i cellen var en
  ritkonvention tills 0416 gjorde den till modellens och 0417 lät dynamiken
  läsa den.

**Vägval.** Faunans fart låg tvåhundra gånger för lågt så länge höjden var
enhetslös; manifestet skrev ut inkonsistensen, och den löstes i 0219 med en
biomekanisk fart och delsteg inom ticken (`docs/varldens-skala.md` 2.2).

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 6.1 | Statuslivscykeln: Förslag → Beslutat → Byggt → Mätt, med grenarna till Falsifierat och tillbakadragen, och användarens beslut som grind | schema | statusdefinitionerna i grunddokumentens huvud | måste ritas |
| 6.2 | Granskningens klasser: andel A/B/C/D per område (klimat, vatten, kväve, flora) | diagram | `rapporter/2026-11-30-heuristik-granskning.md` 3.1–3.5 | går att göra (räkna raderna) |
| 6.3 | Från tal till källa: ett exempel (travfarten) från tabellen i Heglund 1988 via `refs/README.md` och `phenotype.fardfart_m_min` till djurets fart i bilden | schema | `refs/README.md`, `phenotype.py` | måste ritas |
| 6.4 | Vattnets pris före och efter: 1 740 → 200 kg/kg mot FAO:s 180–300 | diagram | `docs/vaxternas-livscykel.md` 10.6a | går att göra |
| 6.5 | Dokumentens roller: grunddokument, KRONIKA, TODO, rapporter, idéer, och vart ett påstående flyttar | schema | CLAUDE.md, "Var planen finns" | måste ritas |
| 6.6 | Konventionslistan i bilden: modellens storheter och konventioner sida vid sida | tabell | `docs/bilden.md` 2, 15 | finns (tabell) |

## Ännu inte i modellen

- Underhållsrespiration hos plantorna, så att `ESTABLISH_CROWD` kan
  avvecklas (H12, H16).
- Humus, immobilisering och kvävets återtagning (P4, H7–H11). Klimatets och
  vattnets poster H0–H6 är klara (0282–0286, `TODO.md`); orografin är nu en
  absolut gradient, `oro = 1 + 0,038 · z_m/100`
  (`docs/geologin-och-vattnet.md`).
- Ett kalibreringsblock i scenariot, så att kalibrerade konstanter kan
  svepas utan kodändring (`docs/scenariers-anatomi.md` 5, *Förslag*).
- En täthetsjämförelse för faunan mot en källa (Damuth 1981, saknas i
  `refs/`).

## Källor i kapitlet

- Från `refs/`: `heglund-1988`, `savage-2007`, `illius-1987`, `ruimy-1995`,
  `cleveland-1999`, `beck-2013`, `pontzer-2007`, `green-2020`, `reich-2008`,
  `allen-1998` (FAO-56), `steduto-2012` (FAO 66), `new-2002` (CRU).
- Saknas och behövs (allmän kunskap): Kirchner 2006; Beven 2006; IPCC AR4
  (flux adjustment); Kleiber 1932; Peters 1983; West, Brown & Enquist 1997;
  Saltelli m.fl. 2008; Hartig m.fl. 2011; Popper 1959; Platt 1964; Rosenthal
  1979; Nygard 2011; Grimm m.fl. 2006 (ODD), 2014 (TRACE); Tufte 1983;
  Damuth J (1981), "Population density and body size in mammals", *Nature*
  290: 699–700 (nämnd i `docs/varldens-skala.md` 1.1 som saknad).


---

# Kapitel 6 (Mechanism, Source and Licence) — källpass 6 december 2026

Kapitlet: `book/chapters/06-mechanism-and-source.tex` (235 rader, läget vid läsningen).
Arbetsfiler: `k06/` (textutdrag i `k06/txt/`, hämtlogg `k06/hamtlogg-k06.tsv`, Crossref-svar i `k06/cr/`).
Sidnummer är källans tryckta sidor; där jag räknat om från pdf-sida står pdf-sidan inom parentes.
Inget under projektträdet är ändrat utom sex nya pdf:er i `refs/inkommande/`.

Kapitlet citerar 19 nycklar (kontrollerat mot .tex-filen; listan i uppdraget stämmer).

---

## 1. Redan citerade källor, ställe för ställe

### allen-1998 — läsnivå: fulltext (på de ställen som anges)
Fil: `refs/allen-1998.pdf` (fanns).

- **Rad 99–100** ("the standard equation for evaporation") — **STÄMMER, med förbehåll om ordet.** Källan s. 15 (pdf 41): "the FAO Penman-Monteith method is now recommended as the sole standard method for the definition and computation of the reference evapotranspiration." Standarden gäller *referensavdunstningen* (evapotranspiration från en referensgröda), inte avdunstning i allmänhet. [läst i fulltext]
- **Rad 71** (6,5 grader per kilometer, ingen hänvisning i kapitlet) — talet står i FAO-56: bilaga 3, s. 223 (pdf 249): "constant lapse rate moist air = 0.0065 [K m-1]", och används i ekv. 7, s. 31 (pdf 57): P = 101.3 [(293 − 0.0065 z)/293]^5.26. En befintlig nyckel kan alltså bära talet. [läst i fulltext]

### beck-2013 — fulltext
Fil: `refs/beck-2013.pdf` (fanns).

- **Rad 97–98** ("A stream's flow between rains decays by 8 per cent a day", tabell 4) — **STÄMMER för en klimattyp, AVVIKER som allmän sats.** Tabell 4, s. 7856: "Median Estimated BFI and k for the Major Köppen-Geiger Climate Types"; raden "Cf: temperate, no dry season … 0.63 … 0.08" (k i d⁻¹). k definieras s. 7843 som "the rate of base flow decay" och i ekv. 1 (s. 7846) Q(t) = kS(t), linjär reservoar. Talet 0,08 per dygn är medianen av *skattade* värden för Köppen Cf; tabellens spann är 0,04 (EF) till 0,27 (BW). exp(−0,08) = 0,923, alltså 7,7 % per dygn. [läst i fulltext; omräkningen egen räkning]

### cleveland-1999 — fulltext
Fil: `refs/cleveland-1999.pdf` (fanns).

- **Rad 95–97** ("Temperate grassland fixes 0.23–0.31 grams of nitrogen per square metre and year", tabell 5b) — **STÄMMER i tal, förbehåll om "temperate" och om "fixes".** Tabell 5b, s. 632: "Data-Based Estimates of N fixation in Tall/Medium Grassland (8), Short Grassland (9), Temperate Nonforested Floodplain (18), and Temperate Savanna (20) Ecosystems"; N fixed 0,235 / 0,270 / 0,305 g N m⁻² år⁻¹ vid 5 / 15 / 25 % täckning av kvävefixerare (2,35 / 2,70 / 3,05 kg N ha⁻¹ år⁻¹). Texten s. 632: "between 2.3 and 3.1 kg N ha-1 yr-1 are added to grassland via biological fixation (Tables 5a and 5b)". Kategorin heter gräsmark (hög/medelhög och kort), inte "tempererad gräsmark"; underlaget i tabell 5a har bland annat en västafrikansk gräsmark, och texten säger "grasslands worldwide". Talen är en litteraturbaserad skattning vid antagen täckningsgrad, inte en mätning. 0,235 avrundas i kapitlet nedåt till 0,23 och 0,305 uppåt till 0,31 (källans egen text gör samma avrundning i kg/ha). [läst i fulltext]

### grimm-2006 — post (ingen fri fil; Elsevier spärrar)
- **Rad 166–168** ("standard forms for describing a model") — **STÄMMER, belagt i andra hand.** grimm-2020 (fulltext, `refs/inkommande/grimm-2020.pdf`), §1.2, s. 2: "the ODD protocol (Overview, Design concepts, Details; Grimm et al. 2006, 2010) was proposed as a standard format for describing ABMs". Originalet inte läst. [andra hand]

### grimm-2014 — post (sciencedirect.com svarade 403)
- **Rad 166–168** ("and for documenting how it was developed and tested") — **STÄMMER, belagt i andra hand.** grimm-2020 §2.4, s. 3–4: TRACE är "a standard format for documenting all elements of model development, including parameterization, model analysis, and model 'evaludation'"; tillägg S6 (s. 8): "a standard format for planning and documenting all elements of iterative model development, analysis, and application (Grimm et al. 2014)". Originalet inte läst. [andra hand]

### heglund-1988 — fulltext
Fil: `refs/heglund-1988.pdf` (fanns).

- **Rad 89–91** ("The speed of an animal's trot is 1.09 metres per second times its mass in kilograms to the power 0.222 \parencite[table~3]") — **AVVIKER i tabellnumret; talen stämmer.** Talen står i **tabell 2**, s. 305 ("Allometric equations relating five 'equivalent' speeds within a trot and gallop to body size"): "Preferred trotting speed 1·09 (0·913, 1·31) 0·222 (0·172, 0·272) r² 0·83", och som ekv. 1 på samma sida: "preferred trotting speed = 1·09 Mb^0·222", med m s⁻¹ och kg. **Tabell 3** (s. 311) gäller stegfrekvensen (3,35 · Mb^−0,130 vid föredragen travfart), inte farten. Det är dessutom den *föredragna* travfarten (mitten av travens fartområde), inte travfart i allmänhet; lägsta travfart är 0,593 · Mb^0,249 och övergången trav–galopp 1,54 · Mb^0,216. Underlaget: 16 arter fyrfota däggdjur, 0,029 kg (mus) till 680 kg (häst) enligt metoddelen s. 303; sammanfattningen säger "30 g mice to 200 kg horses". [läst i fulltext]
- **Rad 113–115** (figurtexten "from the table in Heglund and Taylor's paper") — STÄMMER (tabell 2). [läst i fulltext]
- Samma fel (tabell 3) står i underlaget `material/06-…md` rad 101; om det också står i `refs/README.md` har jag inte ändrat det.

### illius-1987 — fulltext
Fil: `refs/illius-1987.pdf` (fanns).

- **Rad 92–93** ("the width of its mouth rises with it") — **STÄMMER, men räckvidden gör inte det (se rad 105–107).** S. 991: "The relationship between incisor breadth and body weight (W) was obtained from material comprising thirty-two grazing species of the Ruminantia from the collection of the British Museum, ranging from the mountain reedbuck … (30 kg) to the water buffalo … (1200 kg). Incisor breadth was found to equal 8·6 W^0·36 mm … This explained 84·8% of variance … (n=32)." Storheten är framtandsbågens bredd hos betande idisslare. [läst i fulltext]
- **Rad 105–107** ("Allometries measured on animals from tens of grams to tonnes are applied to animals of about a kilogram, well inside their range") — **AVVIKER för den här källan.** Illius & Gordons samband är mätt på 30–1 200 kg; ett djur på omkring ett kilo ligger en och en halv tiopotens *under* räckvidden. För heglund-1988 (0,029–680 kg), pontzer-2007 (12 mg–1 542 kg, tabell 1 s. 1754) och savage-2007 ("six orders of magnitude in body size", s. 1051) håller meningen. [läst i fulltext]

### kirchner-2006 — fulltext (höjd från sammanfattning)
Fil: hämtad från författarens egen sida, `https://seismo.berkeley.edu/~kirchner/reprints/2006_77_right_answers_right_reasons.pdf`, sparad som `refs/inkommande/kirchner-2006.pdf`. Hela artikeln läst (5 sidor).

- **Rad 20–21** ("A model that has been adjusted to give the right result for the wrong reason gives the wrong result as soon as conditions change", ingen egen hänvisning men nästa mening bär kirchner-2006) — **STÄMMER i sak, skärpt i ordalydelsen.** [2], s. 1: "getting the right answers for the right reasons could be crucial for getting the right answers at all, if conditions shift beyond our range of prior experience (due to extreme precipitation events, climate change, or shifts in land use, for example)." Och [10], s. 2: "when such models are calibrated to data from one time interval, they often perform poorly when tested against data from another time interval". Källan säger "could be crucial" och "often", inte "as soon as". [läst i fulltext]
- **Rad 21–23** ("The hydrologist James Kirchner called the requirement getting the right answers for the right reasons") — **STÄMMER.** Titeln och sammanfattningen, s. 1: "advancing the science of hydrology will require not only developing theories that get the right answers but also testing whether they get the right answers for the right reasons." Förnamnet står ("James W. Kirchner"). Yrket står inte: tillhörigheten är "Department of Earth and Planetary Science, University of California, Berkeley". Han säger själv, [3] s. 1, att han inte är först: "I am neither the first commentator on this subject, nor the most luminous [e.g., Klemes, 1986, 1988; Grayson et al., 1992; Beven, 2002]" — "called" håller, "coined" skulle inte göra det. [läst i fulltext]

### kleiber-1932 — fulltext (höjd från post)
Fil: hämtad från University of Minnesotas arkiv AgEcon Search (adressen i postens verifiedat), sparad som `refs/inkommande/kleiber-1932.pdf` (41 sidor skannat, 17 MB). Läst: s. 315–322 och 340–341.

- **Rad 76–78** ("Max Kleiber found in 1932 that metabolic rate rises with mass to the power of about three quarters, from dove to steer") — **STÄMMER.** Titelsidan: "VOL. 6 JANUARY, 1932 No. 11 … MAX KLEIBER". Tabell 1 (s. 317): tretton grupper från "Ring dove 0.150" kg till "Steer 679" kg (även människa, får, hund, höna, duva, råtta). S. 320: "The distribution of the deviations from the mean is best … if the metabolism is calculated to the 0.74 power of the body weight. In this case the coefficient of variability is ± 7.6 per cent." S. 341: "the best-fitting unit of body weight is from W^0.72 to W^0.74 or approximately the ¾ power." Storheten är basalomsättningen (kcal per dygn) hos däggdjur och fåglar. [läst i fulltext]
- Förbehåll som källan själv gör, s. 321: materialet är "not yet homogenous and not adequate enough to decide conclusively to which power of the body weight (between the ⅔ and the ¾) the general influence of body size on the metabolism is most closely related." Kapitlets "about three quarters" håller; "found that … three quarters" utan "about" skulle inte göra det. [läst i fulltext]

### new-2002 — fulltext
Fil: `refs/new-2002.pdf` (fanns).

- **Rad 100–101** ("a gridded climatology of the Earth") — **STÄMMER, förbehåll om "the Earth".** Titeln: "A high-resolution data set of surface climate over global land areas". Sammanfattningen, s. 1: klimatologin gäller "global land areas, excluding Antarctica", åtta klimatelement, stationsmedel "for the period centred on 1961 to 1990", och inledningen på samma sida talar om en "mean monthly climatology". Den täcker land, inte hav. [läst i fulltext]

### nygard-2011 — fulltext (höjd från post)
Webbsida hos utgivaren (cognitect.com, adressen i posten), hämtad som html och läst i sin helhet; ingen pdf sparad (det är ingen pdf).

- **Rad 165–166** ("Software engineers meet the same problem and answer it by recording each decision together with its context") — **STÄMMER om beslutet och sammanhanget; "the same problem" är kapitlets egen brygga.** Nygard, avsnittet Context: "One of the hardest things to track during the life of a project is the motivation behind certain decisions." Decision: "We will keep a collection of records for 'architecturally significant' decisions … Each record describes a set of forces and a single decision in response to those forces." Formatet har delarna Title, Context, Decision, Status, Consequences. Nygards problem är att *skälen* till ett beslut glöms, inte att negativa resultat inte publiceras. Sidan är daterad "November 15, 2011". [läst i fulltext]
- Värt att veta för modellrutan på rad 173–196 (ingen ändring krävs): Nygards Status-fält har orden "proposed", "accepted", "deprecated", "superseded"; "ADRs will be numbered sequentially and monotonically. Numbers will not be reused"; "If a decision is reversed, we will keep the old one around, but mark it as superseded." [läst i fulltext]

### peters-1983 — post (bok, ingen fri fil)
- **Rad 78–79** ("the same form has since been fitted to stride, lifespan, gut and sleep") — **EJ PRÖVAD.** Boken har inte gått att läsa. Tre av de fyra exemplen går att belägga ur nycklar som redan finns och är lästa: steget i heglund-1988 (tabell 3, s. 311: stegfrekvensen), sömnen i savage-2007 (s. 1053, lutningen −0,16), livslängden i savage-2007 s. 1054 ("lifespan scales like a typical physiological time (≈M^1/4 …)"). Tarmen har jag inte belagt i det här passet. Om Peters 1983 alls tar upp sömn vet jag inte.

### platt-1964 — post
Ingen fri fil (science.org bakom betalvägg; PubMed-posten 17739513 har ingen sammanfattning, bara underrubriken).

- **Rad 161–164** ("Science advances by discarding hypotheses, and it has a bad habit of forgetting which ones it discarded. Negative results are seldom published; they end in the file drawer, and the knowledge of what does not work is lost and paid for again", med platt-1964 och rosenthal-1979) — **EJ PRÖVAD mot Platt.** Det enda jag läst är titel och underrubrik i PubMed: "Strong Inference: Certain systematic methods of scientific thinking may produce much more rapid progress than others." Att Platts artikel säger något om glömda eller opublicerade negativa resultat har jag inget belägg för; se punkt 5.6.

### pontzer-2007 — fulltext
Fil: `refs/pontzer-2007.pdf` (fanns).

- **Rad 93–95** ("What it costs to carry a kilogram one metre follows from the length of the leg", fig. 2A, tabell 4) — **STÄMMER.** Fig. 2A, s. 1757: "y=90.284x^–0.77" (COT i J kg⁻¹ m⁻¹ mot effektiv benlängd L_E i **cm**), "for all 28 species". Tabell 4, s. 1757, analysgrupp 3: N = 28, r² = 0,98, lutning −0,772, intercept (log) 1,956 (10^1,956 = 90,4). Sammanfattningen s. 1752: "effective limb length explains 98% of the observed variance in locomotor cost". "Effektiv benlängd" är höfthöjden ("i.e. hip height"). [läst i fulltext; 10^1,956 egen räkning]

### randall-2007 — fulltext (höjd från post)
Fil: `refs/inkommande/randall-2007.pdf` (fanns). Läst: s. 591, 596, 607, 619.

- **Rad 23–28** (flödeskorrektionen) — **STÄMMER, två små förbehåll.** S. 607 (8.2.7): "Since the TAR, more climate models have been developed that do not adjust the surface heat, water and momentum fluxes artificially to maintain a stable control climate." S. 591: "Most AOGCMs no longer use flux adjustments, which were previously required to maintain a stable climate." S. 596: "most of the models no longer use flux adjustments (Manabe and Stouffer, 1988; Sausen et al., 1988) to reduce climate drift" (nämnt som exempel på modellförbättringar). S. 619: "despite the elimination of flux adjustment in all but two of the recent models". Förbehållen: (a) källan säger värme, vatten **och rörelsemängd**; kapitlet nämner värme och vatten; (b) "it was retired" — år 2007 var den borta ur de flesta modellerna, inte alla (två av de senaste fjorton hade den kvar). "For years" och "as needed" är kapitlets ord; källan säger "previously required". [läst i fulltext]

### rosenthal-1979 — post
Ingen fri fil (APA, betalvägg); varken Crossref eller PubMed har en sammanfattning.

- **Rad 162–164** — **EJ PRÖVAD.** Bara titeln är belagd: "The file drawer problem and tolerance for null results". Att negativa resultat publiceras mer sällan är belagt i fulltext ur fanelli-2010 (se avsnitt 2.3). "Lost and paid for again" har ingen källa bland de lästa.

### saltelli-2008 — post (bok, ingen fri fil)
- **Rad 121–122** ("A sensitivity analysis shows which of them matter") — **EJ PRÖVAD mot boken; satsen är belagd i fulltext ur iooss-2015** (avsnitt 2.2), som i sin tur hänvisar till Saltelli. [andra hand för Saltelli]

### savage-2007 — fulltext
Fil: `refs/savage-2007.pdf` (fanns).

- **Rad 91–92** ("Its need for sleep falls with mass") — **STÄMMER.** S. 1051 (sammanfattningen): teorin "explains, for example, why mice sleep ≈14 hours per day relative to the 3.5 hours per day that elephants sleep. Data for 96 species of mammals, spanning six orders of magnitude in body size". S. 1053: lutningen för ln(t_S/t_A) mot ln(M) är "–0.16 [P < 0.0001; n = 83, 95% confidence interval (CI): –0.21, −0.11]". Källan mäter sömn*tid* (kvoten sömn/vaka); "need" är kapitlets ord. Underlagets formel `9,47 · M^−0,159 h` har jag inte hittat i artikelns huvudtext (sökt på 9.47 och 0.159); den står inte i kapitlet och är inte prövad vidare. [läst i fulltext]

### steduto-2012 — fulltext (på de ställen som anges)
Fil: `refs/steduto-2012.pdf` (fanns).

- **Rad 51–53** ("level with the 180–300 of field crops \parencite{steduto-2012}") — **AVVIKER: talen 180–300 står inte i källan.** De är projektets egen räkning ur källans WP*: `docs/vaxternas-livscykel.md` räknar kg vatten per kg torrsubstans = ET₀ · 1000 / WP*, med WP* 17 g/m² och ET₀ 3 respektive 5 mm/dygn (3000/17 = 176; 5000/17 = 294). Det källan säger: ekv. 5, s. 25 (pdf 40; grunddokumentet anger s. 24), WP* = B / Σ(Tr/ET₀); s. 25: WP* "proved to be nearly constant for a given crop when mineral nutrients are not limiting, regardless of water stress except for extremely severe cases"; och s. 240 (pdf 255), i avsnittet om tef: värdena "fell in the range of 14 to 20 g/m2, similar to values common for C3 species but much lower than the 30 g/m2 found for other C4 species … The general WP* values noted above for C3 and C4 species are for crops grown with optimal mineral nutrition". Källan anger alltså ingen transpirationskvot i kg/kg, och 14–20 g/m² är en uppgift om C3-grödor i förbigående i tef-avsnittet. Med hela C3-spannet 14–20 och ET₀ 3–5 blir kvoten 150–357 kg/kg. [källan läst i fulltext; 180–300 egen räkning av projektet, kontrollräknad här]
- Samma tal i figurtexten rad 56–58 ("against the range measured in the field") — **AVVIKER** av samma skäl: spannet är härlett, inte uppmätt i fält.

### Sammanräkning del 1
19 källor; 13 lästa i fulltext på de angivna ställena (allen, beck, cleveland, heglund, illius, kirchner, kleiber, new, nygard, pontzer, randall, savage, steduto), 6 kvar på post (grimm-2006, grimm-2014, peters, platt, rosenthal, saltelli).
Domar per prövat ställe (22 ställen): STÄMMER 13 (varav flera med förbehåll, och två i andra hand), AVVIKER 5 (heglund tabellnummer; illius räckvidd rad 105–107; steduto 180–300 rad 51–53 och figurtexten rad 56–58; beck som allmän sats), EJ PRÖVAD 4 (peters, platt, rosenthal, saltelli). GÅR INTE ATT FINNA: 0 i kapitlets text (underlagets sömnformel hittades inte, men den står inte i kapitlet).

---

## 2. Underlag ur nya källor och höjda gamla, per ämne

### 2.1 Cirkulär kalibrering (noten på rad 125)

- Oreskes m.fl. 1994 (befintlig nyckel oreskes-1994, `refs/inkommande/oreskes-1994.pdf`; filen är en maskingenererad kopia utan sidnummer, så jag anger avsnitt): i avsnittet "Calibration of Numerical Models" definieras kalibrering som "the manipulation of the independent variables to obtain a match between the observed and simulated distribution or distributions of a dependent variable". Om tvåstegsschemat där data delas i en kalibrerings- och en "verifierings"-del: "models almost invariably need additional tuning during the so-called verification phase … This limitation indicates that the so-called verification is a failure. The second step is merely a part of the calibration." Och: "the empirical adequacy of numerical models is forced." [läst i fulltext]
- Kirchner 2006, [16] s. 3: "Parameter tuning makes models more flexible, and thus makes their behavior less dependent on their structure. This in turn makes validation exercises less effective for diagnosing models' structural problems. By making it easier for models to get the right answer, overparameterization makes it harder to tell whether they are getting the right answer for the right reason." [13] s. 3: sådana modeller är "mathematical marionettes; they often can dance to the tune of the calibration data." [17] s. 3: "very little parameter tuning is still too much." [läst i fulltext]
- Schmidt m.fl. 2017 (ny, schmidt-2017), s. 3207 (sammanfattningen): "Knowing how and why climate models are tuned and which targets are used is essential to avoiding possible misattributions of skillful predictions to data accommodation and vice versa." S. 3209: trimning mot osäkra mål "risks overfitting the model to imperfect data, potentially reducing skill in 'out-of-sample' predictions (those for which the evaluation data either did not exist at the time of the prediction or were not used in model development or tuning)." S. 3218: "Should simulations be up-weighted in the ensemble because of a closer climatology to observations, or down-weighted because this is partly due to accommodation?" [läst i fulltext]
- Hourdin m.fl. 2017 (ny, hourdin-2017): sammanfattningen säger att trimning "consists of adjusting the values of these parameters to bring the solution as a whole into line with aspects of the observed climate" och att den väcker frågan "whether tuning methods a priori constrain the model results in unintended ways". [läst sammanfattningen, ur Crossrefs post]
- Mauritsen m.fl. 2012 (ny, mauritsen-2012): sammanfattningen: "considerable ambiguity exists in the choice of parameters", visat med "three alternatively tuned, yet plausible configurations". [läst sammanfattningen, ur Crossrefs post]
- **Vad källorna bär och inte bär.** De bär satsen att en överensstämmelse med det modellen trimmats mot inte är ett belägg för modellen (Oreskes, Kirchner, Schmidt). Ingen av dem talar om kapitlets särfall, ett tal trimmat mot *modellens eget tidigare beteende*; det är projektets egen iakttagelse och bör stå som sådan. Ordet "circular" står inte i någon av de lästa källorna. [läst i fulltext]

### 2.2 Parametrarnas slag och känslighetsanalysen (rad 119–122)

- Schmidt m.fl. 2017, s. 3208: "Parameters in climate models vary widely in their physical interpretation. Some are well-determined physical values, such as the Coriolis parameter, the acceleration due to gravity, or the Stefan–Boltzmann constant. Some, such as reaction rates for chemical or microphysical processes, may be inferred from laboratory or field measurements (with some uncertainty). Some emerge from the construction of parameterizations but do not correspond directly to well-defined physical processes … A number of parameters remain that are not strongly constrained by process-level observations or theory but that nonetheless have large impacts on emergent properties of the simulation. It is these additional degrees of freedom that are used to 'tune' or calibrate the emergent properties of the model against a selected set of target observations." Det är tre–fyra slag (fysikaliska konstanter, uppmätta, konstruktionsburna, fria som trimmas), nära kapitlets fyra men inte samma indelning, och det är klimatmodellerare som talar, inte "modellers" i allmänhet. [läst i fulltext]
- Samma sida: "in some cases, even when parameter values are well constrained physically or experimentally, simulations can often be improved by choosing values that violate these constraints" (exemplet: en tröskelradie för molndroppar satt mindre än den observerade gav en bättre 1900-talsuppvärmning). Det är kapitlets "right result for the wrong reason" med ett namngivet fall. [läst i fulltext]
- Iooss & Lemaître 2015 (ny, iooss-2015; läst i arXiv-versionen 1404.2405v1, vars sidnumrering jag anger), s. 1–2: känslighetsanalys "allow[s] to study how the uncertainty in the output of a model can be apportioned to different sources of uncertainty in the model input (Saltelli et al.)". Målen, s. 2: "identify and prioritize the most influential inputs, identify non-influential inputs in order to fix them to nominal values, map the output behavior in function of the inputs …, calibrate some model inputs using some available information". Det bär "A sensitivity analysis shows which of them matter". [läst i fulltext]

### 2.3 Negativa resultat och byrålådan (rad 161–164)

- Fanelli 2010 (ny, fanelli-2010), s. 1 och 3: 2 434 artiklar ur alla discipliner som uppgav sig ha prövat en hypotes; "Overall, 2045 papers (84%) reported a positive or partial support for the tested hypothesis"; "Space Science had the lowest percentage of positive results (70.2%) and Psychology and Psychiatry the highest (91.5%)." S. 7: negativa resultat "can remain unpublished because researchers prefer not to submit them and/or because journal editors and peer reviewers are more likely to reject them". [läst i fulltext]
- Fanelli 2012 (ny, fanelli-2012): "over 4,600 papers published in all disciplines between 1990 and 2007"; "The overall frequency of positive supports has grown by over 22% between 1990 and 2007". [läst sammanfattningen, på utgivarens artikelsida]
- Förbehåll: Fanelli mäter andelen publicerade artiklar som rapporterar stöd för sin hypotes. Det är ett mått på utfallet av flera saker (publiceringsbias, hur hypoteser väljs och formuleras), vilket han själv diskuterar s. 7; det är inte en mätning av hur många negativa resultat som ligger i lådor. [läst i fulltext]

### 2.4 Flera arbetshypoteser och uteslutning (rad 161)

- Chamberlin 1890 (ny, chamberlin-1890), s. 92: föredrag "read before the Society of Western Naturalists, by President T. C. Chamberlin, Oct. 25, 1889"; tre metoder: "the method of the ruling theory … the method of the working hypothesis … the method of multiple working hypotheses". S. 93 om den härskande teorin: "There is an unconscious selection and magnifying of phenomena that fall into harmony with the theory and support it, and an unconscious neglect of those that fail of coincidence … There springs up, also, an unconscious pressing of the theory to make it fit the facts, and a pressing of the facts to make them fit the theory." S. 93 om botemedlet: "The effort is to bring up into view every rational explanation of new phenomena, and to develop every tenable hypothesis respecting their cause and history. The investigator thus becomes the parent of a family of hypotheses; and, by his parental relation to all, he is forbidden to fasten his affections unduly upon any one … knowing well that some of his intellectual children will die before maturity". [läst i fulltext]
- Det bär tanken att hypoteser ställs upp för att somliga ska falla. Det bär inte "forgetting which ones it discarded". Platt 1964 bygger enligt gängse uppgift på Chamberlin, men det har jag inte läst. [ej verifierat mot källan]

### 2.5 Mekanism före utfall; ekvifinalitet (rad 20–28)

- Beven 2006 (befintlig nyckel beven-2006, författarmanus i `refs/inkommande/beven-2006.pdf`), sammanfattningen, manus s. 1: "the potential for multiple acceptable models as representations of hydrological and other environmental systems (the equifinality thesis) should be given more serious consideration than hitherto". Underlaget nämner ekvifinaliteten men kapitlet tar inte upp den; Kirchner [13] s. 3 gör kopplingen: "many different parameter sets will give almost identical fits to the calibration data (the equifinality problem [Beven and Binley, 1992]), but can yield dramatically different predictions of how the system will behave as conditions change." [läst i fulltext]
- Kirchner [13] s. 3 har också en formulering som passar kapitlets princip: "This violates a basic principle of mathematical modeling, namely, that the constants should stay constant while the variables vary." [läst i fulltext]

### 2.6 Exponenten (rad 76–80)

- Kleiber 1932: se del 1. Bästa anpassning 0,74 (alla tretton grupper) respektive 0,73 (utan idisslarna, variationskoefficient ±5,6 %), s. 320; "approximately the ¾ power", s. 341; inte avgjort mellan ⅔ och ¾, s. 321. [läst i fulltext]
- Savage & West 2007 säger om *sömnens* exponent, s. 1053, att konfidensintervallet (−0,21, −0,11) "includes both −1/6 and −3/16 … but exclude[s] −1/4", och att tecknet är motsatt det som en vanlig fysiologisk tid skulle ha ("the naive expectation if t_S behaves like a typical physiological time. Not only does it have the wrong magnitude but, more significantly, the wrong sign"). Artikeln förutsätter kvartspotensen för ämnesomsättningen men mäter den inte. Talen 0,65–0,76 på s. 1052 gäller hjärnmassans skalning med kroppsmassan, inte ämnesomsättningens exponent. [läst i fulltext]
- "with scatter around it" (rad 80): Heglund & Taylor ger 95 % konfidensgränser för varje koefficient och exponent (tabell 2: 0,913–1,31 och 0,172–0,272 för föredragen travfart, r² 0,83), Illius & Gordon 84,8 % förklarad varians, Kleiber ±7,6 %. [läst i fulltext]

### 2.7 Dokumentationsformer (rad 165–168)

- Nygard 2011: se del 1. [läst i fulltext]
- Grimm m.fl. 2020 (befintlig, fulltext): ODD och TRACE, citaten i del 1; dessutom §1.2, s. 2: ofullständiga beskrivningar "violate the central requirement of science that materials and methods must be specified in sufficient detail to allow replication of results". [läst i fulltext]

---

## 3. Nyckel, läsnivå, sparad pdf

### Redan citerade

| nyckel | läsnivå nu | fil |
|---|---|---|
| allen-1998 | fulltext (s. 15, 31, 223) | `refs/allen-1998.pdf` (fanns) |
| beck-2013 | fulltext | `refs/beck-2013.pdf` (fanns) |
| cleveland-1999 | fulltext (s. 632) | `refs/cleveland-1999.pdf` (fanns) |
| grimm-2006 | post | — |
| grimm-2014 | post | — (sciencedirect 403) |
| heglund-1988 | fulltext | `refs/heglund-1988.pdf` (fanns) |
| illius-1987 | fulltext | `refs/illius-1987.pdf` (fanns) |
| kirchner-2006 | **fulltext** (var sammanfattning) | `refs/inkommande/kirchner-2006.pdf` (**ny**) |
| kleiber-1932 | **fulltext** (var post) | `refs/inkommande/kleiber-1932.pdf` (**ny**) |
| new-2002 | fulltext (s. 1–2) | `refs/new-2002.pdf` (fanns) |
| nygard-2011 | **fulltext** (var post) | webbsida, ingen pdf |
| peters-1983 | post | — |
| platt-1964 | post | — |
| pontzer-2007 | fulltext | `refs/pontzer-2007.pdf` (fanns) |
| randall-2007 | **fulltext** (var post; s. 591, 596, 607, 619) | `refs/inkommande/randall-2007.pdf` (fanns) |
| rosenthal-1979 | post | — |
| saltelli-2008 | post | — |
| savage-2007 | fulltext | `refs/savage-2007.pdf` (fanns) |
| steduto-2012 | fulltext (s. 25, 240) | `refs/steduto-2012.pdf` (fanns) |

Använda som stöd, redan införda: oreskes-1994 (fulltext, fanns), beven-2006 (fulltext, författarmanus, fanns), grimm-2020 (fulltext, fanns).

### Nya (kap06.bib)

| nyckel | läsnivå | fil | varifrån |
|---|---|---|---|
| chamberlin-1890 | fulltext | `refs/inkommande/chamberlin-1890.pdf` | archive.org, objektet `jstor-1764336` (JSTOR:s Early Journal Content, som JSTOR själv lagt ut fritt; inte Wayback) |
| fanelli-2010 | fulltext | `refs/inkommande/fanelli-2010.pdf` | journals.plos.org (CC BY) |
| schmidt-2017 | fulltext | `refs/inkommande/schmidt-2017.pdf` | gmd.copernicus.org (CC BY) |
| iooss-2015 | fulltext (arXiv-versionen v1) | `refs/inkommande/iooss-2015.pdf` | arxiv.org/pdf/1404.2405 |
| fanelli-2012 | sammanfattning | — | link.springer.com (artikelsidan; pdf ej fri) |
| hourdin-2017 | sammanfattning | — | Crossrefs post; journals.ametsoc.org 403 |
| mauritsen-2012 | sammanfattning | — | Crossrefs post; agupubs.onlinelibrary.wiley.com 403 |

Sju nya poster, fyra i fulltext. Alla sju kontrollerade mot Crossref 6 december 2026 (svaren i `k06/cr/`). Posten iooss-2015 gäller bokkapitlet (s. 101–122 enligt Crossref); det jag läst är förtrycket, och sidhänvisningarna ovan är förtryckets.

---

## 4. Kapitlets \note{...}

| rad | not | läge |
|---|---|---|
| 125 | "source needed for circular calibration; Hartig et al. 2011 is about inference for stochastic models and does not carry it" | **Löst till hälften.** Satsen att en träff mot det modellen trimmats mot inte är belägg bärs av oreskes-1994 (avsnittet om kalibrering), kirchner-2006 ([13], [16]) och schmidt-2017 (s. 3207, 3209), alla lästa i fulltext. Särfallet "tuned against the model's own behaviour" har ingen källa bland de lästa, och ordet "circular" står inte i någon av dem. Förslag till ordalydelse i 5.5. Hartig 2011 är inte läst (Wiley spärrar); notens omdöme om den är alltså oprövat. |

Raden 3 nämner bara att noter förekommer. Kapitlet har ingen annan \note.

---

## 5. Ställen där texten säger mer än källorna bär, med förslag

1. **Rad 89–91, tabellnumret.** `\parencite[table~3]{heglund-1988}` ska vara tabell 2 (eller ekv. 1), s. 305. Förslag: "An animal's preferred trotting speed is 1.09 metres per second times its mass in kilograms to the power 0.222 \parencite[table~2]{heglund-1988}." Ordet "preferred" behövs: tabellen har tre travfarter.
2. **Rad 51–53 och figurtexten rad 56–58, 180–300.** Talen står inte i FAO 66 utan är räknade ur dess WP*. Förslag: "…went from 1\,740 kilograms to 200, level with the 180--300 that follow from the water productivity of field crops \parencite[p.~240]{steduto-2012} at an evaporative demand of three to five millimetres a day." Figurtexten: "against the range that follows from field-crop water productivity", inte "measured in the field".
3. **Rad 105–107, räckvidden.** "well inside their range" håller inte för munnens bredd (illius-1987: 30–1 200 kg). Förslag: "Most of the allometries were measured on animals from tens of grams to hundreds of kilograms or more and are applied to animals of about a kilogram, well inside their range. The width of the mouth is the exception: it was measured on grazing ruminants from 30 kilograms up \parencite{illius-1987} and is carried a long way below them; that is noted." (Sista ledet förutsätter att dokumenten faktiskt noterar det; det har jag inte prövat.)
4. **Rad 97–98, basflödet.** Förslag: "In a temperate climate without a dry season a stream's flow between rains decays by about 8 per cent a day \parencite[table~4]{beck-2013}." Tabellens tal är en median för klimattypen Cf.
5. **Rad 122–125, cirkulär kalibrering.** Förslag som håller mot det lästa: "A calibrated number carries a debt. Agreement with the data a model was tuned to is no evidence for the model \parencite{oreskes-1994, kirchner-2006}, and climate modellers now ask that the targets of tuning be stated so that accommodation is not mistaken for skill \parencite{schmidt-2017}. A number tuned against the model's own earlier behaviour is the limiting case: it can only reproduce what it was tuned to." Sista meningen är då kapitlets egen och behöver ingen källa.
6. **Rad 161–164, Platt och byrålådan.** Tre led saknar belägg i det lästa: att Platt säger något om *glömda* förkastade hypoteser; "lost and paid for again"; och att meningen om byrålådan kan stå på Platt. Förslag: "Science advances by setting up hypotheses that can fail and letting them \parencite{chamberlin-1890, platt-1964}. It is worse at remembering the failures. Negative results are published less often than positive ones: of 2\,434 papers that said they had tested a hypothesis, 84 per cent reported support for it \parencite{fanelli-2010}, and the unpublished remainder is what Rosenthal called the file drawer \parencite{rosenthal-1979}." Platt och Rosenthal står då bara för det deras titlar bär; den som har tillgång bör läsa dem innan meningen låses. "Paid for again" stryks eller står som kapitlets egen slutsats.
7. **Rad 119–121, "Modellers usually sort their parameters into …".** Ingen läst källa har just de fyra slagen. Schmidt m.fl. 2017 s. 3208 har en närliggande indelning för klimatmodeller. Förslag: "Climate modellers describe their parameters as ranging from well-determined physical values through quantities inferred from measurement to those that are constrained by neither and are used to tune the model \parencite{schmidt-2017}." Eller behåll meningen utan hänvisning som kapitlets egen indelning.
8. **Rad 121–122, saltelli-2008.** Boken är inte läst. Lägg till eller byt mot iooss-2015, som är läst och bär satsen.
9. **Rad 20–21, "as soon as conditions change".** Kirchner säger "could be crucial … if conditions shift beyond our range of prior experience" och "often perform poorly". Förslag: "…is liable to give the wrong result when conditions change."
10. **Rad 26–28, flödeskorrektionen.** Förslag: "…which added and removed heat, water and momentum at the sea surface…", och "most models had retired it by 2007 \parencite{randall-2007}" i stället för "it was retired".
11. **Rad 95–97, "Temperate grassland".** Källans kategori är gräsmark (hög/medelhög och kort); "temperate" står bara för savannen och flodslätten som fått samma tal. Förslag: "Grassland fixes an estimated 0.23--0.31 grams…". "An estimated" därför att talen är en skattning vid antagen täckning av kvävefixerare.
12. **Rad 99–101, "evaporation" och "of the Earth".** Förslag: "the standard equation for reference evapotranspiration \parencite{allen-1998} and … a gridded climatology of the Earth's land surface \parencite{new-2002}".
13. **Rad 78–79, peters-1983 för "stride, lifespan, gut and sleep".** Oprövat. Säkrare: hänvisa per exempel till lästa nycklar (heglund-1988 för steget, savage-2007 för sömn och livslängd) och låt Peters stå som allmän hänvisning; "gut" behöver en egen källa.
14. **Rad 71, 6,5 grader per kilometer** saknar hänvisning; allen-1998 (bilaga 3, s. 223) bär talet.

---

## 6. Obelagda förnamn, yrken, nationaliteter och årtal i löptexten

- **"The hydrologist James Kirchner" (rad 22).** Förnamnet belagt (artikelns författarrad). Yrket står inte i källan; den anger institutionen (Earth and Planetary Science, Berkeley), och artikeln handlar om hydrologi och är tryckt i Water Resources Research. "Hydrologist" är en rimlig men obelagd beteckning.
- **"Max Kleiber … in 1932" (rad 76).** Förnamn och år belagda (titelsidan: "MAX KLEIBER", "JANUARY, 1932").
- **"Heglund and Taylor's paper" (rad 114).** Belagt.
- Inga nationaliteter eller orter i kapitlet. Inga andra årtal i löptexten utanför modellrutorna ("In November" på rad 37 är projektets egen uppgift).
- I förslagen ovan: "Rosenthal called the file drawer" bygger bara på titeln; Chamberlins förnamn står inte i källan (bara "T. C.", "President T. C. Chamberlin") och bör inte skrivas ut ur den.

---

## 7. Arbeten belagda utan post

- Janssen & Heuberger 1995, "Calibration of process-oriented models", *Ecological Modelling* 83(1–2): 55–66, doi 10.1016/0304-3800(95)00084-9. [bara bibliografiskt belagd, Crossref]
- Jakeman, Letcher & Norton 2006, "Ten iterative steps in development and evaluation of environmental models", *Environmental Modelling & Software* 21(5): 602–614, doi 10.1016/j.envsoft.2006.01.004. [bara bibliografiskt belagd, Crossref]
- Augusiak, Van den Brink & Grimm 2014, "Merging validation and evaluation of ecological models to 'evaludation'", *Ecological Modelling* 280: 117–128, doi 10.1016/j.ecolmodel.2013.11.009. [bara bibliografiskt belagd, Crossref; omnämnd i grimm-2020 §2.4]
- Chamberlin 1965 (omtrycket), *Science* 148(3671): 754–759, doi 10.1126/science.148.3671.754; PubMeds underrubrik: "With this method the dangers of parental affection for a favorite theory can be circumvented." [bara bibliografiskt belagd]
- Chamberlin 1897, "Studies for Students: The Method of Multiple Working Hypotheses", *Journal of Geology* (archive.org `jstor-30054868`). [bara bibliografiskt belagd, ej hämtad]
- Grimm m.fl. 2010 (grimm-2010 finns redan som post). Inte läst.

Ingen av dem behövs för något kapitlet säger i dag; de har inte fått poster.

---

## 8. Fria för människa, hämtas för hand

Värdar som spärrade den automatiska klienten (noterat, inte kringgånget):

- Hourdin m.fl. 2017, BAMS: https://doi.org/10.1175/BAMS-D-15-00135.1 (journals.ametsoc.org svarade 403).
- Mauritsen m.fl. 2012, JAMES (öppen): https://doi.org/10.1029/2012MS000154 (agupubs.onlinelibrary.wiley.com svarade 403).
- Grimm m.fl. 2014 (TRACE): https://doi.org/10.1016/j.ecolmodel.2014.01.018 (sciencedirect.com svarade 403; om artikeln är fri för läsare har jag inte kunnat se).

Inte fria hos utgivaren såvitt jag kunde se (betalvägg eller inloggning), listade för att de bär meningar i kapitlet:

- Platt 1964: https://doi.org/10.1126/science.146.3642.347
- Rosenthal 1979: https://doi.org/10.1037/0033-2909.86.3.638
- Fanelli 2012 (pdf): https://doi.org/10.1007/s11192-011-0494-7
- Grimm m.fl. 2006 (ODD): https://doi.org/10.1016/j.ecolmodel.2006.04.023
- Hartig m.fl. 2011: https://doi.org/10.1111/j.1461-0248.2011.01640.x (inte prövad; samma värd som spärrade Mauritsen)
- Peters 1983 och Saltelli m.fl. 2008 är böcker; ingen fri utgåva sökt bortom utgivarnas poster.

---

## Det som inte gjordes

- Peters 1983, Platt 1964, Rosenthal 1979, Saltelli 2008, Grimm 2006 och Grimm 2014 är inte lästa; domarna för deras ställen är EJ PRÖVAD eller andra hand.
- Savage & Wests tilläggstabell (SI) är inte läst; underlagets sömnformel är inte funnen i huvudtexten.
- `refs/README.md` och grunddokumenten är inte genomgångna efter samma fel som kapitlet (tabell 3 för travfarten; s. 24 för ekv. 5 i FAO 66); jag såg dem i underlaget respektive i `docs/vaxternas-livscykel.md` men har inte ändrat något.
- Oreskes-filen saknar sidnummer; citaten anges per avsnitt.
- Uppgifterna i modellrutorna är inte prövade utöver de tal som sägs komma ur en namngiven källa.
