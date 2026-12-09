# Scenariers anatomi

*Reviderad 25 september 2026; scenarierna (3) 4 december. **Det här dokumentet är den gällande sanningen
om scenariofilen:** vad ett scenario är, vilka sektioner det har, hur det möter
kommandoraden, vilka scenarier som finns och vad som gör en körning ogiltig.
Världens fysik — skala, tid, klimatets position — ägs av
`docs/varldens-skala.md`; terrängens parametrar av
`docs/geologin-och-vattnet.md`. Statusmärkningen är densamma som där: Byggt,
Mätt, Beslutat, Förslag.*

*Ersätter den ursprungliga versionen (augusti 2026, 0173).*

---

## 1. Vad ett scenario är — *Byggt*

Ett scenario är **en körnings utgångsläge som data** (`scenario.py`, 0106).
`kor.sh` skriver det till körningens katalog som `scenario.yaml`, bredvid
`commit.txt`, `dirty.txt` och konsolutskriften, så att varje utfall bär sitt
eget utgångsläge.

Före `scenario.py` var utgångsläget fjorton kommandoradsflaggor. Tre av dem —
`nutrient_input`, `nutrient_init`, `detritus_init` — skalar alltid tillsammans
men räknades fram för hand, och de hann gå isär två gånger.

### 1.1 Den bärande regeln — *Beslutat*

> **Filen anger avsikter. Koden härleder tal.**

`bordighet: 4.0` i stället för tre näringskonstanter. `sadd: bordighet` i
stället för ett plantantal. `insatts_vid: jamvikt` i stället för ett gissat
tick — det felet gjorde p87 och p97 ogiltiga, eftersom faunan mötte en
halvfärdig flora. `fartskala: 0.5` i stället för ett eget fartal. Varje
härledning ligger i `scenario.py` som en `@property` med sin motivering.

### 1.2 Gränsen mot parameterklasserna — *Beslutat*

Scenariot beskriver **detta körningsfall**, inte modellen. Konstanter som gäller
all fysik och biologi hör i `WorldParams`, `AgentParams` och `PopParams`.
Provet: *kan två olika värden vara samtidigt riktiga i två körningar?*
Bördighet ja, cellarea nej.

---

## 2. Sektionerna — *Byggt*

Okända nycklar är **fel, inte tystnad**, på varje nivå: toppnivån, varje
sektion och `varld.terrang`.

### `namn`

Bär in i loggarna och i körningskatalogen.

### `varld` — vilken värld

| fält | förval | betydelse |
|---|---|---|
| `bredd`, `hojd` | 64, 256 | i celler; `hojd` måste vara jämn. En cell är 100 m² och en värld på 256x256 är 2,75 x 2,38 km — se `docs/varldens-skala.md` §1 |
| `dt` | `world.TIMME` = 1/730,485 | ticklängden i månader, en timme sedan 0398 (ett dygn 0250–0397). Scenarierna utan fauna har ett dygn |
| `bordighet` | 1,0 | multiplikator på näringsflödet; skalar `nutrient_input`, `nutrient_init` och `detritus_init` tillsammans |
| `latitud`, `longitud` | 48,0, 0,0 | världens position på planeten. På den öppna regionen kommer klimatet ur planetens klimatfil på positionen (`klimat_planet`, geologin 3.1). Saknas filen är körningen ogiltig. Negativ latitud = södra halvklotet |
| `kontinentalitet` | utelämnad | anges bara på torusen (förval 0,55), och driver där `klimat.py`. På den öppna regionen härleds den ur planetens årsamplitud, och att ange den är fel (0524) |
| `terrang` | utelämnad = platt | nycklarna är fälten i `terrain.TerrainParams`; se `docs/geologin-och-vattnet.md` §2 |

Bördighetens basvärden (`_NUTRIENT_INPUT_BASE = 4,6e-5`,
`_NUTRIENT_INIT_BASE = 0,0280`, `_DETRITUS_INIT_BASE = 2,69`) är
**kalibrerade** mot jämvikten i p201 (`f6-256-utan-fauna`, 80 000 tick,
bördighet 4) sedan 0202. Förbehåll i koden: de är jämvikt för `f6-256`:s
terräng och en approximation för andra, och att de skalar linjärt med
bördigheten är antaget, inte mätt.

### `flora` — vad marken bär vid tick 0

`sadd: bordighet` sår tills markens fria näring är förbrukad. Ett tal är ett
måltotal i kg. Sådden låg tidigare som en regel i koden och bytte gren beroende
på om faunan var insatt än (0130).

`plantmassa` är medelmassan per planta i den gamla sådden (`sadd` som
tal), så att **antalet faller ut** ur måltotalen delat med den.
Jämviktsstarten läser den inte; plantornas massor kommer ur skattningens
kvantiler. *Rättat i 0467:* fältet hade ingen läsare och fördes aldrig
till `PopParams.flora_init_plant_mass`, vilket inte märktes eftersom varje
scenario anger förvalet 1,32. Nu läses det, och `--flora-plant-mass`
vinner.

`frobank_platser` (0501, förval 5) är fröbankens platser S per cell och
kull: hur många mödrars genotyper en cells månadskull bär samtidigt
(floran 4). Det ändrar driften men inte väntevärdet. Nyckeln förs till
`PopParams.flora_frobank_platser` och har ingen flagga.

### `fauna` — vilka som släpps in, var och när

`antal`, `flackar` och `flackradie` sätter grundarnas rumsliga fördelning;
`grupp_avstand` och `grupp_spridning` deras fördelning i traitrymden — kvoten
avgör om det blir raser eller arter. `kost` (0370) är `likformig` (förval)
eller `vaxtatare`: som växtätare dras grundarnas `diet` likformigt under
gränsen där växtföda tas upp bättre än kadaver
(`phenotype.diet_vaxtatargrans`, 0,5 med dagens verkningsgrader). `insatts_vid`: ett tick, `start`, eller
`jamvikt` (simuleringen upptäcker själv när floran står still). `max_antal` är
store-kapaciteten.

Att sprida grundarna över hela världen gör grundarproblemet värre: ett djur som
inte hittar en partner bidrar med ingenting.

**Grundarnas drag dras likformigt över fenotyprummet** (`seed_fauna`), och
**kroppen får en fast reserv**. *Mätt 4 december*
(`runs/randen/svalt*.py`, `oppen6-256`, frö 1, 16 tick):
- **Kosten avgör vilka som svälter.** Med `diet` likformig mellan 0 och 1
  är ungefär hälften av grundarna asätare i en värld nästan utan kadaver.
  Över 0,6 svalt 31 av 34 grundare, under 0,4 ingen av 27. Asätarna får
  samma 9,3 MJ per kilo växtföda brutto men tar upp 3,2 MJ netto, mot
  11,8 hos växtätarna. Intaget täcker 0,20 av basalen vid `diet` 0,8–1,0
  och 1,70 vid 0–0,2.
- **Reserven tar slut på två dygn.** Grundaren får `AP.E0` = 1,4 MJ,
  oavsett storlek, gånger 0,4–0,95. Reserven kläms mot förvalstaket
  `E_cap_per_M`, eftersom fenotypens `reserve_cap` sätts först i
  `Body.step`. 85 % av den är glykogen. Efter första ticken håller
  grundarna 5–20 % av sitt eget tak. När reserven är slut bryts mager
  vävnad ned med omkring 7 % per dygn tills tröskeln på 65 % av toppen
  nås, i median efter 8 tick.
- *Rättat i 0369:* grundaren får 0,4–0,95 av sitt eget reservtak,
  fördelat på glykogen och fett efter sin egen `fast_frac`. Det är samma
  regel som `Body.step` använder för intaget. Grundarna svälter nu 19 tick
  i median i stället för 8. Kosten avgör fortfarande vilka som svälter.
- *Beslutat och byggt i 0370 (användaren 4 december, väg a):* scenariot
  anger grundarnas kost (`kost`, ovan). En värld som bara har växter vid
  start kan bara ha fått sina grundare från en art som lever på växter.
  `oppen6` och `oppen6-256` har `kost: vaxtatare`. I `oppen6-256` svalt
  då 1 av 80 grundare på 400 tick, mot 33.

### `fysiologi` — skalningar och låsningar

`fartskala` multiplicerar `AgentParams.v_travel_ref`, talet `Body.marschfart()`
läser. Mellan 0219 och 0221 verkade den inte alls — den satt i kraftbalansens
`drag_lin`, som togs bort — och det märktes inte. Rättat i 0221.

**`sociability` och `sociability_sd` låser en ärftlig egenskap.** En låst trait
kan inte selekteras, och just den axeln skulle avgöra om flockningen är
adaptiv. Alla scenarier utom `geo`-filerna sätter `sociability: 0.8`.

### 2.1 Filen och kommandoraden — *Byggt*

`run_headless.apply_scenario` avgör vem som vinner, och det är inte enhetligt:

- **Filen vinner alltid:** `bredd`, `hojd`, `dt`, `antal`, `max_antal`. Flaggorna
  `--width`, `--height`, `--dt`, `--init_pop` och `--max_pop` skrivs över tyst.
- **Flaggan vinner:** `--nutrient-input`, `--nutrient-init`, `--detritus-init`,
  `--fauna-at`, `--fauna-spawn-radius`, `--sociability-init`,
  `--sociability-init-sd`.
- **Bara på kommandoraden:** `--nutrient-loss-frac`, `--uptake-rate`,
  `--sense-idle`, `--sense-alert`, `--flora-ratio`.
- **Flaggan vinner över filen** sedan 0467: `--flora-plant-mass` över
  `flora.plantmassa`.

**Överstyrningen hamnar inte i den dumpade filen.** `scenario.yaml` i en
körningskatalog är filen som den lästes, inte utgångsläget som kördes; den
fullständiga sanningen är filen plus kommandoraden i `console.log`.

---

## 3. Scenarierna som finns — *Byggt*

Sedan 4 december (0367) är de gällande scenarierna de som körs på den öppna
regionen (`varld.rand: oppen`, `docs/varldens-skala.md` 5.3).

| fil | värld | syfte |
|---|---|---|
| `oppen6` | sexhörning med radie 36 (3 997 celler), latitud 30, longitud 8,5 | **rökprovet** (CLAUDE.md); inte ekologiskt, beståndet går 40 → 19 på 400 tick |
| `oppen6-utan-fauna` | som `oppen6` | floran ensam i liten skala |
| `oppen6-256` | radie 147 (65 269 celler, nära 256²), samma punkt på planeten | **referensvärlden** (efter `f6-256`); 80 grundare i tre fläckar |
| `oppen6-256-utan-fauna` | som `oppen6-256` | floran ensam; jämviktsmätningen och kontrollen till betningen |
| `oppen6-1024-utan-fauna` | radie 591 (1 049 617 celler, nära 1024²) | skalmätningarna i P8 och bilden 18 (efter `f6-1024`) |

Alla fem är utsnitt kring samma punkt på planeten med frö 1, latitud 30 och
longitud 8,5, så att den mindre regionen är mitten av den större. Floran
startar ur jämviktsmodellen (`sadd: jamvikt`, 0340).

**Mätt i 0368** (frö 1, invariantsviten godkänd i alla):

| scenario | uppstart | ms/tick | 400 tick |
|---|---|---|---|
| `oppen6` | 1,5 s | 17 | fauna 40 → 19; efter 0370 40 → 34 |
| `oppen6-256` | 11 s | 124 | fauna 80 → 7; efter 0370 80 → 71; flora 552 → 822 t |
| `oppen6-256-utan-fauna` | 11 s | 106 | flora 559 → 830 t |
| `oppen6-1024-utan-fauna` | 61 s | 12 000 (30 tick, med `--stats`) | 9,5 GB minne; flora 3,64 → 3,59 milj. plantor |

Förbehållen:
- **Faunan byts ut över randen.** Före 0369–0370 svalt grundarna; nu
  står beståndet kvar, men nästan bara som invandrare. I `oppen6-256` gick
  74 av 80 grundare ut inom 10 tick i median, och 3 746 invandrare kom in
  på 400 tick, de flesta tillbaka ut inom en tick. Födslarna var omkring
  7.
- **Jämviktsstarten ligger under jämvikten.** Fuktindex W har median 1,38,
  utanför träningens 0,41–0,55, och skattningen klämmer det. Floran växer
  därför med hälften på 13 månader.
- **Sjöandelen beror på regionens storlek:** 15 % vid radie 147 och 30 % vid
  radie 591, eftersom planetens landskap har för många slutna sänkor (P11).

### 3.0 Arkivet — *Beslutat* (4 december)

Torusens och den platta världens scenarier ligger i `scenarios/arkiv/` med en
arkivrad i `README.md`. De går att köra därifrån tills torusen tas bort i
P10 steg 8, och de är historik, inte gällande scenarier:

| fil | värld | syfte då |
|---|---|---|
| `f6-256` | 256x256, terräng, bördighet 4 | referensvärlden; 80 grundare i tre fläckar |
| `f6-256-utan-fauna`, `f6-256-utan-fauna-jamvikt` | som `f6-256` | floran ensam; p201, 968a195, 118b2e4 |
| `f6-256-mager` | bördighet 1 | har världen rumslig struktur för perceptet? (3.1) |
| `f6-256-tat` | 320 grundare i tolv fläckar | samma lokala täthet per fläck, fyra gånger fler |
| `f6-256-varm` | latitud 25 | enda ändringen mot `f6-256` |
| `f6-1024-utan-fauna-jamvikt`, `f6-2048-utan-fauna-jamvikt` | 1024² och 2048² | skalmätningarna i P8 och P9 A1 |
| `liten6`, `liten6-utan-fauna` | 64x64, latitud 30 | rökprovet till 0367; floran ensam i liten skala |
| `f5-terrang` | 64x128, terräng | äldre terrängvärld |
| `geo`, `geo-d-placerad-sjo` | 64x256 / 64x128, utan fauna | terrängprov; den senare med placerade former |
| `f4-start20`, `f4-256-start20`, `f4-flock`, `f4-flock-kall`, `f4-raser` | platta | från före terrängen (Steg 6a); deras tal är förklimatkollaps (7013) |

### 3.1 `f6-256-mager` — *Mätt, frågan öppen* (arkiverad)

Vid `bordighet 4.0` är varje landcell sluten — `bar` 20,1 % mot `hav` 20,0 % —
och perceptets toppandel är 0,185 mot jämnfördelningens 0,167 (1014, 1015).
Riktningen bär nästan ingen information. `f6-256-mager` prövar om en magrare
värld ger fläckighet utan kodändring. **Mätt efter 0197:** 800 tick, 36 → 15
djur; den magra världen har inte flora nog när förnan inte längre är föda.
Själva perceptfrågan är inte körd. Bördigheten 4,0 har ingen härledning; den är
ärvd från mindre världar och inte skalfri.

---

## 4. Vad som gör en körning ogiltig — *Beslutat*

**Inkörningen.** Floran sås omkring 30 % över jämvikten, faller i 50 månader,
slår över och landar efter 200–300 månader (`f6-256-utan-fauna`, KRONIKA
"florans insvängning"). Näringen ligger sedan 0202 inom 1–3 % av jämvikten från
tick 0, men floran gör det inte. **Vänta med slutsatser om jämvikt till efter
tick 15 000** (300 månader). Fem-frö-körningarna i serien 0235–0249, 150
månader, ligger alla i dalen och återhämtningen; de säger något om riktning,
inte om jämvikt.

**Ett frö.** Frön passerar eller fastnar i grundarflaskhalsen oberoende av
varandra: i 0236 dog populationen ut vid månad 82, 91, 102 och 128 i fyra frön
och levde i det femte. Populationstrender kräver minst tre frön, dynamikändringar
fem.

**Aggregat över sneda fördelningar.** Näringspoolens medel låg åtta gånger över
medianen i ett mätfall. Percentiler, inte medelvärden.

**Kadensbyte utan prov.** Ett `dt`-byte ändrar innebörden av varje takt. Mätt i
0176: en halvering av tidssteget tog 27 % av intaget med den gamla formen.
Se `docs/varldens-skala.md` §2.1.

---

## 5. Planerade ändringar — *Förslag*

**`dt` i varje fil.** De gällande scenarierna skriver ut den (0367). Ett nytt
scenario gör det också, så att samma filnamn inte blir två olika världar
efter ett tickbyte.

**Ett kalibreringsblock.** Kalibrerade konstanter kan inte sättas per scenario;
ett svep kräver kodredigering eller en flagga för varje prov. Formen bör följa
terrängens: ett block vars nycklar är fält i `AgentParams`, `WorldParams` eller
`PopParams`, okända nycklar som fel, och **överstyrningen i den dumpade filen**.
Med blocket kan de spridda flaggorna i §2.1 fasas ut, och `scenario.yaml` blir
åter hela utgångsläget.

**`fysiologi` delas.** Att skala en fysikkonstant och att låsa en ärftlig
egenskap är olika ingrepp. Låsningen hör under ett namn som säger vad den
kostar, så att den inte görs av misstag.

**Filhuvudet beskriver syftet.** `f6-256.yaml` beskriver fortfarande
skillnaden mot `f5-terrang`, en historia. Överst ska stå vad scenariot är till
för och vad som gör en körning ogiltig. `f6-256-mager` och `liten6` gör redan så.

**De platta `f4`-scenarierna.** *Avgjort 4 december:* arkiverade med
torusens scenarier (3.0).

---

## 6. Mätpunkter

| mätpunkt | målvärde | status |
|---|---|---|
| okända nycklar | fel på varje nivå | håller |
| fält utan läsare | inga | håller (`flora.plantmassa` läst sedan 0467) |
| `dt` utskriven | alla scenarier | båda de gällande (0367) |
| dumpad fil = kört utgångsläge | alltid | **nej**, flaggor saknas i `scenario.yaml` |
| samma regel för fil mot flagga | en regel | **nej**, tre (§2.1) |
| bördighetens basvärden | jämvikt vid start | näring inom 1–3 % (0202); floran ~30 % över |
| bördighet 4,0 härledd | härledning i fil eller kod | **nej** |
| perceptet i `f6-256-mager` | toppandel tydligt över 0,167 | **ej körd** |
