# Klimatet ur planetens egen geografi: en GCM prövad mot jorden och körd för frö 1

*Försök 8–9 december 2026, P14 punkt 1 (0520). Rapporten beskriver ett försök
och föreslår åtgärder. Det som håller förs in i `docs/geologin-och-vattnet.md`
avsnitt 3 och åtgärderna i TODO P14.*

## 1. Introduktion

Regnets årssumma, regndagarna, årstiden och luftens fuktighet och vind är
världens parametrar. Förvalen är CRU-medianen för 46–50° N. De följer inte med
när scenariot placerar världen, så `oppen6` ligger vid 30° med Centraleuropas
regn (0519). Tre vägar lades fram: en jordisk förlaga, en klimattyp plus
breddgrad, eller planetens egen position. Användaren valde att utreda den
tredje, alltså klimatet ur modellplanetens egen geografi. Modellen *får vara
grov, men klimatets variationer ska hänga ihop med de viktigaste
faktorerna*.

Försöket svarar på fyra frågor:

1. Vilka faktorer styr klimatet, och går de att läsa lokalt ur platsens
   geografi?
2. Ger en enkel GCM jordens klimatmönster med bara land och höjd?
3. Går nivåfelen att rätta med något som kan föras över till en annan
   planet?
4. Hur ser planeten för frö 1 ut?

## 2. Metod

**Underlaget.** CRU CL 2.0, normalerna 1961–90 på 10′-rutnät (New m.fl.
2002, `refs/new-2002.pdf`, `runs/hamtat-cru/`).

**Lokala faktorer (fråga 1).** För 566 268 landrutor räknades nio faktorer
ur bara landmasken och höjden:

- latituden och halvklotet,
- avståndet till närmaste hav,
- avståndet till hav längs parallellen åt väst och åt öst,
- höjden,
- den högsta barriären på vägen mot havet åt väst och åt öst,
- reliefen inom omkring 50 km.

Klimatet förutsades sedan med kNN (k = 40) på 120 000 rutor. En kontinent i
taget hölls utanför, och måttet är R² på den. Kontinenterna var Afrika,
Amerika, Australien och Eurasien. Skriptet ligger i jobbkatalogen och är
inte spårat; huvudtalen står i resultaten nedan.

**GCM:en (fråga 2).** ExoPlaSim 3.4.2, som bygger på PlaSims kärna (Paradise
m.fl. 2022, `refs/paradise-2022.pdf`). Uppställningen var T21 (32 × 64 rutor
om 5,6°) med 10 lager och ett slabhav om 50 m utan flödeskorrektion. Venv och
skript ligger i `runs/p14-gcm/`.

- **V1:** bara jordens landmask och topografi. ExoPlaSim tar då bort alla
  övriga randfält (albedo, skog, glaciärer och havsytans klimatologi). Det är
  den uppställning en modellplanet får.
- **V0:** alla jordens randfält, som diagnos.

Båda kördes i 60 år, och klimatologin är medlet över år 40–59. Jämförelsen
(`jamfor.py`) medlar in CRU i T21-rutorna. Den görs över 498 landrutor där
CRU täcker mer än halva rutan och modellen har land, söder om 60° S
undantaget.

*Fälla:* GCM:ens år är 12 × 30 dygn medan banan är 365,25 dygn, så månaderna
glider omkring 5 dygn per år mot kalendern. Varje år fasas därför mot sin
egen deklination (FAO-56 ekv. 24, restfel under 0,8°) och interpoleras
periodiskt till kalendermånadernas mitt innan åren medlas. Utan det
korrelerade temperaturens månadsprofil med −0,77 mot CRU.

**Rättelsen (fråga 3).** Linjära samband från GCM:ens egen utdata till CRU:
log årsregn, log månadsregn, årsmedeltemperatur och amplitud. De anpassades
med en kontinent i taget utanför. Rättelsen läser modellens utdata, inte
jordens geografi, och kan därför i princip användas på en annan planet.

**Planeten (fråga 4).** Landmasken och höjden för frö 1 togs ur skorpan
(`terrain.skorpans_hojd`) och lades på T21-rutnätet (`planet.py`):

- landandelen ur 8 × 8 delpunkter per ruta, och rutan räknas som land om
  andelen är över hälften,
- geopotentialen g·z ur medelhöjden över rutans land,
- det fraktala fältet är utelämnat, eftersom det ger meter på 600 km.

Uppställningen var densamma som i V1, och körningen gick i 60 år
(`planetklimat.py`).

## 3. Resultat

### 3.1 Lokala faktorer bär temperaturen men inte regnet

R² med en kontinent utanför:

| mål | bara latitud | + kust | + hav väst/öst | + höjd | alla nio |
|---|---|---|---|---|---|
| log årsregn | −0,11 | −0,22 | −0,61 | −0,52 | −0,34 |
| sommarandel av regnet | 0,01 | −0,01 | −0,17 | −0,13 | −0,11 |
| regndagar per år | −0,02 | −0,27 | −0,38 | −0,35 | −0,26 |
| T årsmedel | 0,87 | 0,84 | 0,80 | 0,85 | 0,78 |
| T amplitud | 0,72 | 0,76 | 0,78 | 0,77 | 0,67 |

Regnet får negativt R² på alla fyra kontinenterna (−0,2 till −0,7).

### 3.2 GCM:en ger mönstret, med fel nivåer

År 40–59 mot CRU:

| mått | V1 | V0 |
|---|---|---|
| log årsregn | r 0,71, R² 0,16, bias −0,07 | r 0,72, R² 0,13 |
| log årsregn per kontinent, r | Afrika 0,85, Amerika 0,53, Australien 0,78, Eurasien 0,70 | 0,78 / 0,63 / 0,55 / 0,73 |
| regnets månadsprofil per ruta | median r 0,74; topp inom ±1 månad 55 %, ±2 månader 74 % | 0,76; 57 % / 78 % |
| sommarandel av regnet | r 0,46 | r 0,46 |
| T årsmedel | r 0,97, −3,3 °C | r 0,97, −4,2 °C |
| T amplitud | r 0,94, +3,7 °C | r 0,95, +4,2 °C |
| temperaturens månadsprofil | median r 0,99 | 0,99 |
| RF årsmedel | r 0,74, −6 procentenheter | r 0,71 |
| vind | r 0,20 | r 0,28 |

Vinden är jämförd på modellens nedersta nivå (σ 0,983, omkring 140 m) mot
CRU:s 10 m, och måttet säger lite.

Zonalt årsregn över land, CRU / V1, i mm:

| 10–0° S | 0–10° N | 10–20° N | 40–50° N | 50–60° N |
|---|---|---|---|---|
| 1 840 / 1 788 | 1 638 / 1 266 | 706 / 495 | 536 / 732 | 570 / 728 |

Tropikerna norr om ekvatorn är för torra (log-bias −0,81 i Afrika), och
mellanbredderna är 25–35 % för våta.

V0 skiljer sig knappt från V1. Jordens övriga randfält betyder alltså lite,
och mask och höjd bär nästan allt.

Körtiden var 35 s per år på 8 trådar för en ensam körning och 74 s när två
körningar gick samtidigt. 16 trådar var långsammare än 8. Jämvikten nåddes
efter omkring 30 år.

### 3.3 Rättelsen håller på en kontinent den inte sett

R² med en kontinent utanför:

| mått | GCM rå | rättad |
|---|---|---|
| log årsregn (log GCM) | 0,16 | 0,48 |
| log årsregn (log GCM + GCM-T) | 0,16 | 0,58 |
| log månadsregn (log GCM-månad) | 0,19 | 0,40 |
| T årsmedel | 0,81 | 0,91 |
| T amplitud | 0,39 | 0,86 |

Koefficienterna, anpassade på alla landrutor:

- årsregnet: log(P + 10) = 2,518 + 0,585 · log(P_GCM + 10) + 0,016 · T_GCM
- månadsregnet: log(P + 3) = 1,551 + 0,572 · log(P_GCM + 3)
- temperaturen: T = 4,44 + 0,764 · T_GCM
- amplituden: 1,59 + 0,663 · amplituden från GCM:en

Lutningarna under 1 visar att GCM:en överdriver kontrasterna. Koefficienterna
är regressionsmått, inte fysik.

### 3.4 Planeten för frö 1

- **Landet:** 28,7 % land på T21 (29,1 % ur delpunkterna), nästan inget norr
  om 30° N. En superkontinent i söder har en platå på 6,3 km i rutmedel,
  5,5 km efter T21:s spektrala utjämning.
- **Temperaturen:** global medeltemperatur 8,5 °C, mot 12,0 °C för jorden i
  V1. Över land är den 11,6 °C, och regnet där är 939 mm per år (rått).
- **Regnets mönster:** ett vått bälte vid ekvatorn (1 400–1 600 mm mellan
  10° S och 10° N), torra subtropiska bälten, och öken i superkontinentens
  inland kring 20–40° S. Kartan ligger i `runs/p14-gcm/p14-planeten-fro1.png`.

**oppen6:s ruta** ligger på 30,5° N, 11,2° O och har 55 % land och 44 m höjd.

| | jan | feb | mar | apr | maj | jun | jul | aug | sep | okt | nov | dec | år |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| regn rått, mm | 17 | 9 | 11 | 11 | 10 | 11 | 13 | 22 | 27 | 33 | 21 | 16 | 200 |
| regn rättat, mm | 32 | 23 | 25 | 25 | 24 | 25 | 28 | 37 | 41 | 47 | 36 | 31 | 374 |
| T rättad, °C | 13,7 | 14,9 | 17,0 | 19,1 | 21,0 | 22,3 | 22,7 | 23,0 | 21,6 | 19,2 | 16,4 | 14,3 | 18,8 |
| RF, % | 62 | 53 | 45 | 39 | 37 | 36 | 39 | 46 | 54 | 64 | 69 | 69 | 51 |

Det är ett halvtorrt kustklimat med regn på hösten och vintern. Förvalen ger
i stället 551 mm med topp i juni, och `klimat.py` ger 21,6 °C.

## 4. Diskussion

- **Faktorerna.** Temperaturen följer platsen: latituden ensam förklarar 87 %
  av årsmedlet på en kontinent som anpassningen inte sett. Regnet gör det
  inte. Samma lokala faktorer ger olika regn på olika kontinenter.
  - Litteraturen pekar på faktorer som beror på hela planeten: hur regnbältet
    vid ekvatorn vandrar, monsunen, de subtropiska högtrycken och var havet
    ligger i lovart, samt kalla västkuster. Se Agnew & Palutikof 2000
    (tabell 5), Makarieva & Gorshkov 2007 (tabell 1) och Weaver m.fl. 2001
    (s. 361).
  - Det är min tolkning, inte en mätning. En översättning från jordens
    geografi till en annan planets bär inte, men cirkulationen räknad på
    planeten gör det.
- **Nivåerna** är GCM:ens kända svagheter vid låg upplösning.
  - Holden m.fl. 2016 (`refs/holden-2016.pdf`, s. 3354) beskriver
    nederbörden som "reasonable given our low resolution".
  - Haberkorn m.fl. 2011 (`refs/haberkorn-2011.pdf`, s. 33) ger de tropiska
    maxima 1 200 mot 1 800 mm per säsong.
  - Slabhavet utan flödeskorrektion saknar havets värmetransport. Det kan
    förklara den kalla jorden och den stora amplituden, men det är inte
    prövat.
- **Rättelsen** är en regression, inte en mekanism. Den gör GCM:ens nivåer
  till jordens som funktion av vad GCM:en själv räknat. Antagandet är att
  felet beror på modellens tillstånd och inte på var på jorden rutan ligger.
  Kontinentprovet stöder det för årsregnet och temperaturen, svagare för
  månadsregnet (0,40). Den ska märkas som kalibrerad, med vad den
  kalibrerades mot.
- **Regionen ligger under rutnätets upplösning.** oppen6:s ruta är 55 % land,
  och regionen ligger 220 km från kusten i en ruta om 600 km.
  - Hur värdet förs från rutnätet till regionen är inte avgjort: närmaste
    ruta, interpolation eller avstånd till kust.
  - Det är inte heller avgjort om T42 behövs. Paradise 2022 anger 15–16 min
    per år på 16 trådar, vilket blir 15–25 timmar per planet.
- **Regndagarna** är inte prövade. GCM:er regnar lätt för ofta (Sun m.fl.
  2006, `refs/sun-2006.pdf`, s. 916), så regndagarna bör komma ur
  månadssumman med ett samband ur CRU, inte ur GCM:ens dygn.
- **Statiskt klimat.** GCM:en körs en gång per planet. Det finns ingen
  klimatförändring och ingen återkoppling från floran.

## 5. Åtgärder (förslag)

1. **Beslut:** klimatet ur planetens GCM, körd en gång per frö, med
   resultatet som en spårad fil i `data/`.
   - Nyckeln är fröet, skorpans parametrar, axellutningen och GCM:ens
     version och inställningar.
   - Simuleringen läser bara filen och kör aldrig GCM:en. Saknas filen är
     körningen ogiltig.
2. **Beslut:** rättelsen anpassad på jorden (V1 mot CRU) som kalibrerad del,
   för regnet och temperaturen. Fuktigheten och vinden tas antingen råa eller
   in i rättelsen.
3. **Beslut:** ska temperaturen, dygnsspannet och solskenet också komma ur
   GCM:en? I så fall ersätts `klimat.py`:s anpassningar för planetens
   världar, och astronomin (dagslängd, Ra) står kvar.
4. **Beslut:** hur värdet förs från rutnätet till regionen, och om T21 räcker
   eller T42 behövs.
5. **Mätning före bygget:** regndagarnas samband med månadssumman ur CRU
   (`rd0` mot `pre`).
6. **Sedan P14 punkt 3:** korta körningar utan fauna vid några platser på
   planeten, med befintlig kod.
