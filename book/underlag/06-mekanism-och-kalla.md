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
