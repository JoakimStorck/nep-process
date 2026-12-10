# Geologin, marken och vattnet

*Reviderad 25 september 2026; terrängen på planeten 3 december. **Det här dokumentet är den gällande sanningen
om allt abiotiskt under och på marken:** terräng, jord, markvatten, hydrologi
och näringens väg genom den fysiska världen. Där ett annat dokument säger
något annat gäller det här. Skalan (cellens storlek, längdenheten) ägs av
`docs/varldens-skala.md` och upprepas inte här utöver det som behövs.*

*Varje avsnitt bär sin status:*

- **Byggt** — beskriver koden som den är, med fil och parameter.
- **Mätt** — uppmätt utfall, med körning och commit.
- **Beslutat** — låst inriktning som inte öppnas under implementationen.
- **Förslag** — ännu inte beslutat; användaren avgör formen och de förankrade
  konstanterna innan något byggs.

*Ersätter: den ursprungliga versionen av det här dokumentet (augusti 2026,
underlag för Steg 7) och `docs/arkiv/naringens-ekonomi.md` (juli 2026). Deras
resonemang finns i git-historiken; det som fortfarande gäller står här.*

---

## 1. Tidsskalan och varför hydro löser jämvikt — *Beslutat*

Ticken är ett dygn (0250; före det 0,02 månader, ungefär femton timmar). Vatten
i en fåra hinner korsa hela världen på ett tick. Ett explicit grannflöde håller informationshastigheten
under ungefär en cell per tick och skulle låta en flod behöva tio simulerade
månader på att nå havet — en fördröjning som är numerik utan biologisk
motsvarighet. Uppmätt i Numba vid 256x256: explicit grannflöde 2,83 ms,
routing över dräneringsnätet 0,18 ms.

**Hydro löser därför stationärt tillstånd per tick längs en förberäknad
topologisk ordning.** Fysiken är oförändrat lokal, gradientdriven och
kontinuitetsbevarande; det är lösningsmetoden som skiljer.

**Tvålagersdesignen:** allt som bara beror på terrängen är statiskt och räknas
en gång. Allt som beror på väder och biologi är dynamiskt.

```
statiskt (drainage.py, terrain.py)       dynamiskt (world.py, hydro.py)
elevation      höjd                      soil_water     markvatten, punktvis
flow_to        brantaste fallets granne  runoff         avrinning per tick
flow_order     källa -> mynning          discharge      genomflöde, ett svep
slope          fall mot flow_to          lake_storage   magasin per bassäng
upslope_area   uppströms cellantal       water          djup, härlett
lake_id        sjötillhörighet           nutrient       löst näring
sea            havsmask                  detritus       förna
_weathering    vittringsvikt             
_oro           orografisk nederbördsvikt
_T_offset      höjdens temperaturavdrag
```

`discharge` är en egen kadensklass: tät men riktad, varje cell rörd exakt en
gång i en ordning som terrängen bestämmer. Den parallelliserar inte, vilket är
rätt för CPU-Numba.

---

## 2. Terrängen — *Byggt*

`terrain.py`. Höjden är

```
elevation = relief · (grundhöjd + fraktalt brus + placerade former)
```

**Bruset** är spektralsyntes över `Grid`s kontinuerliga koordinater, inte en
FFT över ett rutnät, så geometrin läcker inte. Bandet anges i cellbredder
(`lambda_min = 3`, `lambda_max_frac = 0,75`), spektret knäcker vid
`lambda_bryt = 24` (7021) och amplituden följer en Hurstexponent
`hurst = 0,64`, anpassad mot relief-mot-skala hos verkliga landskap.

**Placerade former** (`former`, typerna `bassang`, `kon`, `rygg`) är tektonik
med absoluta mått: ett berg blir inte högre för att kartan blir större. **Havet
är världens basnivå** och placeras som en bred bassäng, inte som ett
polarbälte — latituden föll när skalan fastställdes. Havsnivån sätts ur
`hav_andel`.

Uppmätt, tre frön per storlek (7018–7021):

```
värld      relief    hav %    sjö %
64x128      22 m     20,0     1,6–2,0
128x128     33 m     20,0     0,1–0,8
256x256     53 m     20,0     0,0–2,3
```

**Brister som står kvar.** Reliefen är 53 meter i `f6-256`, alltså ett
flackt landskap; en placerad rygg på några hundra meter är det enda sättet att
få en höjdgradient i temperaturen. Sjön kan inte beställas i hektar — planen
att hitta en sänka och höja dess tröskel är inte byggd.

### 2.1 Terrängen i en öppen region — *Beslutat* (3 december)

*Torusen och skålen ska bort (`docs/varldens-skala.md` 5). Uppmätt i
varldens-skala 5.2: standardformens bassäng gör sömmen till en vattendelare
och världen till ett slutet avrinningsområde. Avsnitt 2 ovan beskriver
koden tills P10 är byggd.*

**Terrängen är ett fält över planet, och regionen är ett fönster i
det.** Spektralsyntesen får fria vågvektorer i stället för heltaliga vågtal
över världens utsträckning, så höjden är definierad överallt och inte
periodisk. Bandets övre ände anges i längdenheter som en egenskap hos
landskapet, inte som en andel av världen (`lambda_max_frac` går), och den
får vara längre än regionen. De långa vågorna syns då i fönstret som en
lutning, och lutningen mot basnivån kommer ur spektret i stället för ur en
placerad bassäng. `_default_shapes`, `hav_lutning` och `_wrapped_delta`
går. Placerade former finns kvar som tektonik, med absoluta mått.

**Ett frö är ett landskap** (bekräftat av användaren 3 december).
Terrängfröet (`terrang.seed`) bestämmer höjden överallt på planet, och
regionen väljer bara var och hur stort man tittar. Två regioner med samma
frö visar samma topografi genom olika fönster, och ett annat frö är en
annan värld. Körningens frö (`--seed`) är skilt från det: terrängfröet är
landskapet, körningens frö är historien i det.

Därför får ingenting i terrängen bero på fönstret:

- **Bandets båda ändar** anges i längdenheter (`lambda_min` är det redan;
  `lambda_max_frac` går).
- **Höjdskalan** är landskapets. Normeringen ur Hurstkurvan
  (`amp_scale`) räknas med landskapets band och inte fönstrets, så
  reliefen blir en egenskap hos landskapet och inte hos kartan (jämför P7:
  53 m i scenariot mot landets 20–29 m).
- **De placerade formerna** får absoluta koordinater i landskapet, i
  längdenheter, i stället för andel av världens utsträckning. Annars
  flyttar en rygg med fönstret.
- **Fönstrets läge** ligger på cellgittret: hela celler i sidled och ett
  jämnt antal rader, så att radförskjutningen stämmer. Två överlappande
  fönster samplar då samma punkter, och höjden är bit för bit densamma där
  de överlappar. Det är provet när terrängen byggs (P10 steg 2): en region
  på 256² ur en på 1024² med samma frö.

Det som räknas *ur* topografin beror däremot på fönstret tills omlandet
finns: avrinningen ser bara det som regnar inne i fönstret, så samma
dalgång får en mindre flod i ett litet fönster än i ett stort.

**Havsnivån är absolut.** Den är noll i fältet, och scenariot anger var
regionen ligger: landskapets medelhöjd över havet och fönstrets läge i
fältet. Hav i regionen finns där höjden går under noll och området hänger
ihop med randen. *Ersatt av 2.2 (3 december): havet är planetens, och
regionens läge är en position på klotet. Medelhöjden och fönstret gäller
i koden tills planeten är byggd.* En sänka under havsnivån utan förbindelse med randen är en
sjö, som i dag (`drainage._ocean_mask`, Kaspiska havet). `hav_andel` går:
andelen hav är en egenskap hos fönstret, inte hos landskapet.

**Det som rinner följer terrängen ut.** Vatten, urlakning och sediment
går ut över randen där terrängen faller utåt. Avrinningsnätet rotas i havet
och i randcellerna, och det som når en randcell lämnar regionen och
bokförs. Inflöde uppströms från omlandet hör till `docs/varldens-skala.md`
6. Tills dess är randen bara mynning, och felet i 9 (en flod kan inte bli
större än regionens egen nederbörd) står kvar.

Randcellen är mynning på sin egen höjd ur fältet. Förutsägelsen var att
randen skulle dämma upp sjöar som i landskapet hade runnit vidare utanför.
**Mätningen sa det motsatta** (0326, nedan): ingen sjöcell i ett 256²-fönster
saknas i 1024²-fönstret runt det, men 1024²-fönstret har upp till tre
gånger så mycket sjö i samma celler. Randen skär genom bassänger och
dränerar dem på randcellens höjd, som ligger under deras verkliga
bräddpunkt. Botemedlet är fortfarande omlandets avrinning, inte en regel
vid randen.

#### Fältet som det byggdes i 0324 — *Ersatt* av fältet på klotet (0329, 2.2)

*Fältet över planet är ersatt. Avsnittet står kvar för mätningarna, som
gjordes med det.*

`terrain.generate_elevation_plan`, vald av `generate_elevation` när
`Grid` är öppen. Höjden räknas för regionens celler och randcellerna
(`n_total`).

- **Moderna:** `max_modes` (4 096) moder med våglängden log-likformig i
  [`lambda_min`, `lambda_max`], riktningen och fasen likformiga. Varje mod
  har vikten `a(λ) · k`, där `a(λ)` är torusens knäckta potenslag (`beta`,
  `beta_kort`, `lambda_bryt`); faktorn `k` gör att urvalet får samma
  spektrum som torusens gitter, som har likformig täthet i vågtalsplanet.
- **Spridningen över planet** är `noise_sd · (lambda_max / lambda_ref)^hurst`,
  samma Hurstnormering som torusens med landskapets band.
- **Positionerna** räknas ur cellens heltaliga rad och kolumn i fältet
  (`plan_xy`), inte ur `cell_center_x` (float32), och kärnan
  (`_synth_plan`) saknar fastmath, så att summan tas i samma ordning för
  varje punkt.
- **Höjden** är `relief · (medelhojd + fält + former)`. Formernas `x`, `y`,
  `fran` och `till` är längdenheter i fältet och måste anges.

**Mätt (0324):**

- *Fönstret:* tre fönster ur ett 1024²-fönster med samma frö, 256² vid rad
  och kolumn 384, 64 × 255 vid rad 2 och kolumn 101 och 300 × 323 vid rad
  700, ger bit för bit samma höjd i alla gemensamma celler, randcellerna
  inräknade.
- *Bandets övre ände* (frö 1, `beta` 2,4, `runs/terrang-plan/`, bild i
  `lambda-max.png`):

  | `lambda_max` | spridning över planet | 256²-fönster: spridning, spann | brantaste fall, median | planlutning i 256² | hav i nio 256²-fönster |
  |---|---|---|---|---|---|
  | 192 (1,9 km) | 4,1 m | 3,3–4,4 m, 18–27 m | 0,035 | 0,0006–0,0008 | 11–24 % |
  | 500 (5 km) | 7,6 m | 4,7–8,8 m, 28–41 m | 0,022 | 0,003–0,008 | 3–56 % |
  | 1 000 (10 km) | 11,9 m | 2,8–9,6 m, 19–39 m | 0,012 | 0,001–0,012 | 0–34 % |
  | 2 000 (20 km) | 18,5 m | 3,4–8,7 m, 17–40 m | 0,012 | 0,003–0,011 | 0–100 % |

  Jämförelse: torusen i `f6-256`, med skålen, har spridningen 7,4 m,
  spannet 34 m och brantaste fall 0,028. Havet i tabellen är allt under
  noll med `medelhojd` satt till 0,84 gånger spridningen, alltså 20 % hav
  över planet om fältet vore normalfördelat; om det hänger ihop med randen
  är inte prövat.

  Vid 1,9 km ligger sänkorna som en jämn textur av innanhav, och varje
  fönster ser likadant ut. Från 5 km har landskapet landformer större än
  fönstret: vikar, uddar och en lutning i fönstret. Vid 20 km är ett 256²-
  fönster antingen land eller hav.

  **Spektret och normeringen drar åt olika håll.** Normeringen ger
  spridningen över planet ur Hurstkurvan (H = 0,64), men spektret över
  knäcken har `beta` 2,4. Det motsvarar H = 1,4 och lägger nästan all energi i
  de längsta vågorna. Ett längre `lambda_max` flyttar därför energi från de
  korta vågorna till de långa, och brantaste fallet sjunker från 0,035 till
  0,012. Inom ett landskap är det ett konstantval och inget fönsterfel, men
  `beta` 2,4 kalibrerades för att samla dräneringen i en liten torusvärld
  och har ingen källa på landskapsskala.

**`lambda_max` är 500 längdenheter, 5 km** (användarens beslut 3
december, efter bilden): 1,9 km ger ett för plottrigt landskap. När
världarna blir större kan 10 km passa bättre. Talet är valt ur bilden och har
ingen källa än; en spektralanalys av svensk topografi kan ge det, se
`TODO.md` P10.

**Konstanterna som återstår:** `medelhojd` och fönstrets läge i
scenarierna, och om `beta` ska följa Hurstkurvan över knäcken. Sjöandelen
och dräneringens organisation mäts i P10 steg 3 med `lambda_max` 5 km.

#### Avrinningen på den öppna regionen — *Byggt* (0326) och *Mätt*

`drainage.build` tar randcellernas höjd (`elevation_rand`). Prioritetsfloden
startar i havet och i varje randcell; grannmatrisen får för floden en rad
per randcell med dess grannar i regionen (`_ring_rader`). En regioncell vars
väg går in i ringen är en **mynning**: `flow_to` −1 och `mynning` sann. En
sjö vars bräddpunkt är en mynning spiller ut över randen. Havet är det som
ligger under noll och hänger ihop med en randcell under noll
(`_ocean_mask_open`). Fälten har regionens längd; ringen finns bara under
bygget och i gradienten, där randcellernas höjd läses ur
`World.elevation_rand`.

Kärnorna (`route_reservoirs`, `leach_pass`, `sediment_pass`) får grenen för
mynningen bredvid havets. Det som rinner ut bokförs som förlust:
vattnet i `_water_lost_total` och `_water_ut_rand`, näringen i
`_nutrient_lost_total` och `_nutrient_ut_rand`. `check_drainage` godtar en
mynning som ändstation och kräver att den är land, saknar riktning inom
regionen och inte finns på torusen.

**Mätt** (`runs/oppen-vatten/`, världen ensam utan växter och utan
diffusion, fem år, `lambda_max` 5 km, frö 1):

| fönster | medelhöjd | hav | sjö | största sjö | ut över randen, andel av regnet |
|---|---|---|---|---|---|
| 256² vid (0, 0) | 6 m | 34,4 % | 2,1 % | 67 | 2,6 % |
| 256² vid (384, 384) | 6 m | 7,1 % | 14,6 % | 5 728 | 3,4 % |
| 256² vid (768, 768) | 6 m | 17,1 % | 3,9 % | 155 | 2,7 % |
| 256² vid (0, 0) | 30 m | 0 | 16,9 % | 8 522 | 2,8 % |
| 256² vid (384, 384) | 30 m | 0 | 14,7 % | 5 728 | 7,4 % |
| 256² vid (768, 768) | 30 m | 0 | 4,6 % | 155 | 13,9 % |
| 1024² vid (0, 0) | 6 m | 12,6 % | 19,8 % | 136 055 | 1,2 % |

Nätet bryter inte mot `check_drainage` i något fönster, och vattenbalansens
rest är högst 3·10⁻¹⁴ av regnet. Resten av regnet avdunstar eller når
havet; i 1024² avdunstar de stora sjöarna mer än det regnar under de fem
åren, eftersom magasinen börjar fulla.

**Fönstret avgör sjöarna** (`sjoar_i_fonster.py`): fyra 256²-fönster jämförda
med samma celler i 1024²-fönstret runt dem. Ingen sjöcell finns bara i det
lilla fönstret. Men i två av dem är samma celler 50–52 % sjö i 1024² mot
15–16 % i 256², och med medelhöjden 30 m är de övriga två 31 % mot 16 %.
Randen skär genom bassänger som i landskapet är slutna och dränerar dem på
randcellens höjd. Förutsägelsen om sjöar dämda mot randen föll: de som har
sin bräddpunkt i randen (upp till 77 % av sjöytan i ett fönster) är sjöar
också i det större landskapet, bara större där.

**Därmed berodde sjöarna, och allt som räknas ur avrinningen, på fönstrets
storlek och läge**, vilket strider mot att ett frö är ett landskap. Det som
saknades var omlandets avrinning, som byggdes i 0327 (nedan).

**Sjöandelen i det större fönstret är hög:** 19,8 % av 1024² och en sjö på
13,6 km². Det svenska landskapet har omkring 9 % sjö. Utan skålen finns
ingen regional lutning som samlar dräneringen, och fältets slutna
bassänger på kilometerskala fylls till sjöar. Det hänger på konstanterna
(`beta`, `lambda_max`) och på en mekanism modellen saknar: erosionen, som i
ett verkligt landskap skär ut bassängernas trösklar. Det är en fråga för
analysen av svensk topografi.

#### Omlandet — *Byggt* (0327) och *Mätt*

`drainage.omland` kör prioritetsfloden över ett fönster i samma fält som är
`TerrainParams.omland` celler bredare åt alla håll. Floden startar i det
större fönstrets rand. Randcellerna får därur sin bräddhöjd, och regionens
hav blir det som ligger under noll och hänger ihop med omlandets yttre
rand. Regionens nät startar sedan floden i randcellerna på deras
bräddhöjd. Den fyllda höjden i regionen blir då den omlandets flod ger,
eftersom varje väg ut passerar en randcell vars bräddhöjd redan räknar
resten av vägen. Omlandet prövar att det större fönstret har regionens höjd
i regionens celler. Vatten som lämnar regionen och kommer tillbaka längre
bort räknas inte tillbaka. Det gäller också en sjö som når utanför
regionen och har sitt utlopp i en annan del av regionen.

**Mätt** (`runs/oppen-vatten/omland.py`, frö 1, `lambda_max` 5 km):

| omland, celler | hav | sjö | sjöceller olika mot omland 1536 | tid |
|---|---|---|---|---|
| 0 | 7,1 % | 14,6 % | 26 236 | 0,6 s |
| 64 | 7,1 % | 20,5 % | 22 357 | 1,1 s |
| 128 | 0 | 35,2 % | 12 739 | 1,8 s |
| 256 | 0 | 40,9 % | 9 029 | 3,9 s |
| 512 | 0 | 50,0 % | 3 050 | 11 s |
| 1024 | 0 | 53,0 % | 1 061 | 36 s |
| 1536 | 0 | 54,6 % | — | 78 s |

256² vid (384, 384), medelhöjd 6 m. Med medelhöjden 30 m är sjöarna desamma
från omlandet 128 och utåt: utan hav är medelhöjden bara en förskjutning.
Med omlandet 512 ger fyra 256²-fönster samma sjöar och samma hav som
1024²-fönstret runt dem, utom i högst 5 celler (fylld höjd olika i högst
9 celler). 1024² med omlandet 512 är 40,5 % sjö och tar 31 s. Nätet bryter
inte mot `check_drainage`, och vattnet i fem år går ihop på 1·10⁻¹⁴, med
4,0 % av regnet ut över randen.

**Det fraktala fältet ger varken hav eller ett rimligt sjölandskap.** Det
är stationärt och saknar struktur över `lambda_max`. Fläckarna under noll
är då ändliga, eftersom en mindre andel än hälften ligger där
(perkolationströskeln för ett symmetriskt fält i planet), och ett ändligt
område är inte havet. Med ett tillräckligt brett omland försvinner därför
havet. Och en cell som fylls till sin bräddhöjd mot oändligheten fylls till
den nivå där sänkorna perkolerar, alltså ungefär fältets median. Sjöandelen
går därför mot omkring hälften av ytan, som tabellen visar. Ett verkligt
landskap undviker det på tre sätt, som alla saknas här: den storskaliga
strukturen (kontinentalplattorna ger land och ocean, och landet lutar mot
kusten), erosionen som skär ut trösklar, och avdunstningen som håller slutna
bassänger under brädden. Den första är beslutad i 2.2. Erosionen är
utesluten tills vidare (`drainage.py`).

### 2.2 Terrängen på planeten — *Beslutat* (3 december)

*Världen är en planet (`docs/varldens-skala.md` 5.4). Här står vad det
betyder för terrängen. Användarens val 3 december, efter 0327.*

**Gränsen mellan hav och land kommer från jordskorpan, inte från det
fraktala fältet.** Kontinental skorpa är tjock och lätt och flyter högt.
Oceanisk skorpa är tunn och tung och ligger lågt (isostasi). Därför är
jordens höjdfördelning tvåtoppig, med kontinenterna kring +0,8 km och
oceanbottnarna kring −4 km. Ett gaussiskt fält ger en topp, oavsett hur
många våglängder det har. Höjden är därför summan av två delar:

    höjd(p) = skorpans nivå(p) + fraktala fältet(p),   p en punkt på klotet

- **Skorpans nivå** säger om punkten ligger på kontinent eller ocean, med
  kontinentalsockeln och sluttningen emellan, och ger landet dess
  regionala lutning mot kusten. Den bär planetens största skala.
- **Det fraktala fältet** är det som byggdes i 0324, definierat på klotet
  med vågvektorer i rummet i stället för i planet. I regionen är det
  tangentplanets fält till (d/R)² när. Det ger kustlinjen dess form och
  landet dess relief.

**Havet är planetens.** På oceanisk skorpa ligger botten kilometer under
havsnivån, så där är det hav per konstruktion, och sockeln binder havet
till kusten. Ingen sammanhangsanalys över klotet behövs. En sänka under
havsnivån på kontinenten är en sjö, som Kaspiska havet. Innanhav är stora
sjöar.

**Sjöarna får en basnivå.** Landet lutar mot kusten, så omlandets flod når
havet på ändligt avstånd och fyller inte sänkorna mot oändligheten.
Mekanismen bakom 0327:s halva yta sjö (perkolationen vid medianen) faller
då bort. Slutna bassänger kan finnas i kontinentens inre, men som
undantag. Hur stor sjöandelen blir är en mätning när det är byggt. Målet
beror på landskapstypen: Sverige har omkring 9 % sjö eftersom isen skurit ut
bassänger, och jordens landyta utanför glaciärerna har i storleksordningen
1,8 % i sjöar över 10 ha (Messager m.fl. 2016, `refs/messager-2016.pdf`,
sammanfattningen) och 3,7 % med de minsta sjöarna (Verpoorter m.fl. 2014,
`refs/verpoorter-2014.pdf`, sammanfattningen).

**Fältet på klotet är en funktion, inte en karta.** Höjden räknas i varje
punkt som behövs, som i dag (`terrain._synth_plan`). Ett frö ger samma höjd
i samma punkt oavsett vilken region som frågar. *Det gäller sedan
10 december det fraktala fältet. Planetens storskaliga höjd kommer ur
tektoniken (beslut a, 0542) och blir en lagrad karta, som regionen läser
med interpolation. Kartans upplösning är beslut (c) i "Tektoniken som
process" sist i 2.2.*

**Besluten om formen** (användarens val 3 december):

- **Skorpan formas av tektoniken** (*Beslutat* 10 december, 0542,
  användarens beslut (a)). Planetens storskaliga höjd kommer ur en
  tektonisk process: plattor som rör sig, kolliderar, subducerar och
  spricker. Processen körs en gång per frö innan tiden börjar, som GCM:en,
  och inte under simuleringen. Det ersätter beslutet 3 december att
  skorpan är ett fält med en tröskel och att plattorna bara ger relief
  längs gränserna. En kontinent är fortfarande inte en platta: samma
  platta kan bära både kontinent och ocean. Formen och talen står i
  "Tektoniken som process" sist i 2.2.
- **Skorpans konstanter kalibreras mot jordens hypsografiska kurva**, alltså
  andelen av ytan över varje höjd (Eakins & Sharman 2012,
  `refs/eakins-2012.pdf`, histogrammet i tabell 1). Avbildningen från skorpfältet till höjd görs så att planetens
  kurva följer jordens. Kontinentandelen, nivåerna, sockeln och sluttningen
  följer därur och sätts inte var för sig. Som kontroll mot kurvan: land
  29 % av ytan, landets medelhöjd omkring 840 m, djuphavet −4 till −5 km,
  sockelkanten −130 till −200 m. Källan säger själv om de två topparna:
  kontinenterna några hundra meter över havet och djuphavsslätterna kring
  −4 300 m (s. 1). *Ändrat 10 december (0543, beslut b): kurvan blir en
  kontroll och inte en avbildning. Tektonikens konstanter kalibreras mot
  den, och kontrolltalen ovan gäller.*
- **Radien är jordens, 6 371 km**, som konstant och inte som scenarionyckel.
  Klimatformeln (`klimat.py`) är anpassad till jordstationer.
- **Analysen avgör det fraktala fältets band** på klotet. `lambda_max` 5 km
  (2.1) gäller tills dess, och bandet byggs som parameter.

**Analysen av topografin — *Förslag*.** Användaren påpekade att olika
landskap har olika karaktär och att Sverige ensamt inte räcker, medan
statistik över alla jordens landskap inte går att göra. Förslaget delar
analysen efter skala:

- **Planetens skala** (hundratals till tusentals km) mäts globalt, ur en
  global höjdmodell (ETOPO 2022) och litteraturen om jordens topografiska
  spektrum. Den ger en statistik för planeten och hör ihop med skorpan.
  Gagnon, Lovejoy & Schertzer (2006, `refs/gagnon-2006.pdf`,
  sammanfattningen) fann isotrop skalning från planetens skala ned till
  omkring 40 m, utan brott, med H 0,66 för kontinenterna, 0,77 för
  kontinentalranden och 0,46 för havsbottnen. Kontinenternas värde ligger
  nära fältets Hurstexponent 0,64. Om det håller, finns ingen naturlig övre
  gräns vid 5 km, och `lambda_max` är en modellgräns och inte landskapets.
  De fann också topografin **multifraktal** (α 1,79, C1 0,12): amplituden
  varierar från plats till plats på ett sätt som ett gaussiskt fält inte
  fångar. Det är samma fråga som typlandskapen prövar.
- **Landskapets skala** (30 m till omkring 100 km) mäts i några typlandskap
  som spänner upp variationen: ett nedisat urberg (Sverige, Lantmäteriet),
  ett tektoniskt aktivt bergsområde, ett gammalt nednött bergland och en
  sedimentslätt (Copernicus höjdmodell, 30 m, samma metod för alla).
  Copernicus finns fritt i rutor om en grad, så utöver typlandskapen kan
  analysen dra många slumpvis valda landskap och se hur parametrarna
  fördelar sig. Sjöandelen i samma fönster tas ur HydroLAKES. Data och
  källor står i `refs/README.md` 12.
- **Det analysen prövar:** om typerna har samma spektrala form och olika
  amplitud, eller olika form. Är det bara amplituden räcker ett spektrum
  vars amplitud varierar över planeten med en mekanism: landskapets ålder
  och tektoniska läge, som plattorna senare kan bära (aktiva randområden är
  skrovliga, gamla sköldar släta). Skiljer sig formen blir typen en
  egenskap hos platsen.
- Rapporten skrivs i `rapporter/`.

**Analysen gjord, första omgången — *Mätt* (0328).**
`rapporter/2026-12-03-topografins-statistik.md`, `topografi_analys.py`. Fyra
typlandskap i 30 m och sextio slumpvisa landrutor i 90 m ur Copernicus, och
modellens fält med samma mått:

- **H är 0,66** i median ur relief mot skala (10–90 %: 0,43–0,82), som
  Gagnons kontinenter och nära `hurst` 0,64. Exponenten håller.
- **Spektrumet fortsätter förbi 5 km** som potenslag till rutans storlek
  (50–100 km) utan brott. Modellens relief planar ut vid 8 m över 5 km, mot
  17–364 m på 30 km i typlandskapen.
- **Knäcken är omvänd i modellen.** Landskapet: γ 3,7 under 1 km (`beta`
  1,85) och 2,8 över (`beta` 1,4), där P ∝ k^−γ och `beta` = γ/2. Modellen:
  `beta` 2,4 över 240 m och 1,4 under. Det förklarar spänningen mellan
  `beta` och `hurst` (2.1).
- **Formen är fast, amplituden varierar.** Reliefen på 10 km spänner 22
  gånger mellan tionde och nittionde percentilen, och variationskoefficienten
  för reliefen på 1 km inom en ruta är 0,74 (modellen 0,30). Lutningen 1–10 km
  är okorrelerad med amplituden (r = 0,03). Multifraktaliteten i
  strukturfunktionerna är svag (ξ(1) − ξ(3)/3 = 0,05).
- **Slutna sänkor djupare än 1 m** täcker 3,8 % i median (0,3–12 %), mot 35 %
  i modellens fält. Sjöandelen ur Copernicus vattenmask är 2,9 % i medel,
  9,6 % i Bergslagen.

Förbehåll: Copernicus är en ytmodell med skogens kronor, som ger kortvågig
ojämnhet och falska sänkor. Det långa bandet är begränsat till rutan.
Planetens skala är inte mätt. Följderna för fältet står i TODO P10 3c.

#### Fältet på klotet — *Byggt* (0329) och *Mätt*

`terrain.generate_elevation_klot`, som `generate_elevation` väljer när
`Grid` är öppen. Moderna har vågvektorer i rummet, med riktningen likformig
och våglängden log-likformig i bandet. Varje mod väger `a(λ) · k` som i
planet, och då behåller ytans spektrum potenslagen (`_modes_klot`).
Regionens celler ligger i tangentplanet vid positionen (`latitud`,
`longitud`, ur scenariots `varld`) och projiceras centralt på klotet
(`klot_punkter`), med radien `KLOTETS_RADIE` = 637 100 längdenheter.
Amplituden normeras så att standardavvikelsen mellan `sd_lam_lo` och
`sd_lam_hi` (200 m och 1 km) är `sd_ref`. Hurstkurvan läses inte här:
spektrumets form ger resten. `hojd_klot(x, y, tp)` är kärnan och används också
av analysskriptet, så att modellen mäts med samma kod.

**Mätt** (`topografi_analys.py modell klot`, `runs/oppen-vatten/klot.py`),
med konstanterna ur 0328: `lambda_max` 100 000 (1 000 km), `beta` 1,4 över
`lambda_bryt` 100 (1 km), `beta_kort` 1,85 under, `sd_ref` 0,443 (4,4 m),
8 192 moder, frö 1, position 60° N 15° Ö:

| mått | fältet | landskapets median (0328) | fältet i 0327 |
|---|---|---|---|
| γ 0,1–1 / 1–10 / 10–50 km | 3,76 / 2,89 / 2,62 | 3,70 / 2,79 / 2,72 | 4,15 / — / — |
| relief 1 / 10 / 30 km | 5 / 16 / 26 m | 5,3 / 18,3 / — m | 2 / 8 / 8 m |
| H ur relief | 0,56 | 0,66 | 0,67 |
| variationskoeff., 1 km | 0,20 | 0,74 | 0,30 |
| slutna sänkor > 1 m | 32 % | 3,8 % | 35 % |

- **Spektrumet och reliefen träffar landskapet.** Variationen inom ett
  landskap gör det inte, eftersom amplitudfältet saknas.
- **Sänkorna gör det inte heller, som väntat** (0328): ett gaussiskt fält
  leder inget vatten. Med medelhöjden 500 m och omlandet 512 är 256² mitt i
  regionen 37,5 % sjö, och omlandet har konvergerat (37,6 % vid 1 024).
  Skorpans lutning mot kusten är nästa del-steg.
- **Fönstren är bit för bit lika:** tre 256²-fönster mot 1024²-fönstret med
  samma position, höjden bitvis lika och sjöarna olika i högst 71 celler.
- **De långa vågorna förskjuter höjden** omkring 100 m vid den här
  positionen (spann −175 till −41 m utan medelhöjd i 1024²). Utan skorpan
  avgör det slumpen om regionen är land eller hav. Det är väntat, och
  skorpan ska ta det.
- **Kostnaden** är 14 s för höjden i 1024², och omlandet 512 runt den
  (2048²) tar 67 s, varav det mesta är höjden. Det är för dyrt för
  uppstarten. Omlandet längre ut behöver de långa moderna på ett grövre
  gitter, vilket är omlandets upplösningsnivåer nedan.

#### Skorpan — *Byggt* (0330) och *Mätt*

`terrain.skorpans_hojd`: ett eget fält på klotet (`_skorpans_moder`, egen
slumpföljd ur fröet) med våglängder mellan `skorpa_lam_min` och
`skorpa_lam_max` (3 000 och 20 000 km), där amplituden per mod går som
λ^`skorpa_beta` (2). Fältets fördelning över klotets yta räknas i 200 000
Fibonaccipunkter. Varje punkts andel av ytan under sig slås upp på jordens
hypsografiska kurva (`data/hypsometri-etopo2022.csv`). Varje planet får därmed
jordens höjdfördelning, och fröet bestämmer var kontinenterna ligger. Bandet
och lutningen är valda och inte uppmätta. Höjden är skorpan plus det fraktala
fältet. `medelhojd` är borta, och fönstret sätts av scenariot så att positionen
är regionens mitt.

**Kurvan** räknades ur ETOPO 2022 (60 bågsekunder, ytan med isarna, area ∝
cos latitud; `topografi_analys.py hypsometri`): land 29,09 % av ytan (Eakins
& Sharman 2012: 29,05 %), landets medelhöjd 794 m, median −3 305 m.

**Mätt**, frö 1 (`runs/oppen-vatten/skorpa.py`, kartan `planet-1.png`):

- **Planeten:** fem kontinenter med socklar och djuphav, 28,6 % land med
  fältet (29,1 % skorpan ensam). Kurvans översta procent, där Antarktis och
  Grönlands is ingår, blir en högplatå i den största kontinentens inre. Det
  var väntat: mekanismen lägger den tjockaste skorpan längst in, medan
  jordens bergskedjor ligger vid plattgränserna (plattorna kommer senare).
- **Tre platser**, 256² med omland 512 och 61 km i 30 m:

  | plats | från kusten | höjd | regional lutning | sjö i 256² | slutna sänkor > 1 m |
  |---|---|---|---|---|---|
  | kust | 56 km | 69 m | 0,44 m/km | 28,1 % | 20,5 % |
  | inland | 284 km | 294 m | 1,47 m/km | 17,6 % | 32,7 % |
  | kontinentens inre | 947 km | 527 m | 2,24 m/km | 38,4 % | 27,2 % |

- **Provet klaras inte.** Sänkorna är 20–33 % mot landskapets 3,8 % (0,3–12 %),
  och sjöarna 18–38 %. Skorpans lutning mot kusten (0,4–2,2 m/km) är för svag
  mot fältets bassänger, som har 5 m relief på 1 km och 16 m på 10 km.
  Det som saknas är det 0328 pekade ut: verkliga landskap är utskurna av
  vattnet.
- Världen går att bygga vid positionen. Inga brott mot `check_drainage`, och
  vattnet ett år går ihop på 4·10⁻¹⁴.

#### Erosionsförsöket — *Mätt* (3 december, 0331), inte byggt

Ett försök vid sidan av modellen (`erosion_forsok.py`, loggar i
`runs/erosion/`): planetens höjd vid de tre platserna, 2048² punkter à 30 m
(61 km), med åtta grannar och inte modellens hexgitter. **Strömkraftslagen**
dh/dt = −K·A^0,5·S, löst implicit i flödesordningen (Braun & Willett 2013),
med mottagarna på den fyllda ytan. En sjös yta är basnivå för strömmen som
rinner ut i den, och under ytan eroderar ingenting. Sluttningarna har
diffusion, D = 0,005 m²/år. K = 10⁻⁵ per år, och steget är 20 000 år.
K, D och lyftningen är valda, inte kalibrerade. Bara frö 1.

**Utan lyftning** töms sänkorna men reliefen nöts ned:

| plats | sänkor > 1 m, början → 1 → 2 miljoner år | relief 1/10 km vid 1 miljon år |
|---|---|---|
| kust | 20,5 → 2,3 → 0,8 % | 3,2 / 10,6 m |
| inland | 32,7 → 11,9 → 9,2 % | 2,9 / 9,3 m |
| kontinentens inre | 27,2 → 5,3 → 2,0 % | 3,1 / 10,6 m |

**Med lyftning**, där det fraktala fältet är tektoniken: höjden börjar
som skorpan, och fältet lyfts in med styrka 1 per miljon år medan erosionen
verkar. Bara havet ligger stilla, och utsnittets kant lyfts men eroderas inte.
Efter 2 miljoner år:

| plats | sänkor > 1 m (hela / inre hälften) | relief 1/10 km | spektrum γ 0,1–1 / 1–10 km |
|---|---|---|---|
| kust | 1,9 / 0,5 % | 6,9 / 21,6 m | 3,79 / 3,01 |
| inland | 11,9 / 13,7 % | 5,7 / 17,9 m | 3,93 / 2,86 |
| kontinentens inre | 5,3 / 6,9 % | 6,0 / 19,6 m | 3,91 / 2,93 |
| landskapet (0328) | 3,8 % (0,3–12 %) | 5,3 / 18,3 m | 3,70 / 2,79 |

**Slutsatser:**
- Tektonik och erosion tillsammans ger samtidigt landskapets sänkor, relief och
  spektrum. Erosion ensam ger hälften av reliefen.
- Läget är inte i jämvikt efter 2 miljoner år: reliefen växer och sänkorna
  minskar fortfarande.
- Medelhöjden flyttar sig 40–170 m, och planeten följer då inte längre
  jordens kurva exakt.
- Det korta bandet blir något för brant, troligen för att diffusionen är för
  stark.
- Kostnaden är ~100 s för 2048² och 100 steg.
- Fel som rättades under försöket: att låta tillflöden skära ned till
  sjöbotten gav sänkor som växte igen, och en fast kant mot ett sjunkande
  inre gav jättebassänger.

Om resultatet byggs in blir landskapet beroende av utsnittet, eftersom
erosionen inte är lokal. Två överlappande regioner får då inte samma
höjd där de möts. Det kan lösas med en cache per region, eller med rutor i
ett fast rutnät på planeten som eroderas med överlapp.

**Öppet** (pausat 3 december, `TODO.md` P11): om erosionshistorien ska byggas
in och med vilka konstanter, och omlandets upplösningsnivåer mellan
regionens tio meter och klotets grova karta, med 0327:s full upplösning som
facit.

#### Tektoniken som process vid tillkomsten — *Beslutat* (10 december, 0536, 0542, 0543), inte byggt

*Användaren 10 december: planeten utan plattor ser inte jordlik ut.
Kontinenterna är släta, och det högsta berget är en kon mitt i den största
kontinentens inre. Beslut (a), samma dag (0542): den första punkten i
besluten om formen ovan och `docs/varldens-skala.md` 5.4 punkt 3 är
upprivna. Tektoniken är en process som körs en gång per frö, som GCM:en
(3.1), och inte under simuleringen. Besluten (b)–(g) om formen togs samma
kväll (0543) och står under "Bygget" nedan. Öppna är tiden och de
kalibrerade konstanterna. Inget är byggt.*

**Varför skorpan ger en kon.** Uppmätt 10 december, frö 1,
`planetkarta.hojdkarta` med 512 rader. Skorpan är ett mjukt fält med
våglängder från 3 000 km, och dess fördelning avbildas kvantil för kvantil
på jordens kurva. Ordningen bevaras, så kurvans översta del hamnar runt
fältets största värde. Runt ett mjukt maximum växer ytan över en nivå
ungefär linjärt med avståndet ned från toppen, och kurvans översta del är
brant. Höjden i en ring kring toppen blir därför kurvans höjd vid ringens
yta:

| höjd | yta över | radie för en cirkel med samma yta |
|---|---|---|
| > 3 000 m | 7,5 milj. km² | 1 550 km |
| > 5 000 m | 0,73 milj. km² | 480 km |
| > 7 000 m | 0,11 milj. km² | 180 km |
| > 8 000 m | 0,015 milj. km² | 68 km |

Toppen är 8 143 m vid 43° S, 140° Ö. Det fraktala fältet slutar vid
`lambda_max` 100 km och ger meter, så det ändrar inte formen. På jorden
ligger samma yta i bälten längs plattgränserna. Bird (2003, se nedan)
räknar orogenerna till 0,937 steradianer, 7,5 % av jordens yta (§116),
och kratonerna i kontinenternas inre är låga och flacka. Modellen har det
omvänt. Cortial m.fl. (2019, figur 14) beskriver samma fel hos planeter
gjorda av brus: bergskedjorna ligger mitt i kontinenterna. Skorpans
mätning (0330) såg redan platån i den största kontinentens inre och
väntade på plattorna.

**Källorna.** Läget per källa står i `refs/README.md` 23.

- **Cortial m.fl. 2019** (`refs/cortial-2019.pdf`): den närmaste förlagan.
  Plattor på klotet med procedurella regler, uttryckligen
  "fenomenologiska, utan garanterad fysisk noggrannhet" (§3).
  - *Plattorna:* punkter i ett Fibonaccigitter på klotet med en sfärisk
    Delaunaytriangulering (§6). Startplattorna är sfäriska Voronoiceller
    kring slumpade centroider, med avstånden förvrängda av brus så att
    gränserna blir oregelbundna (§3). Varje platta roterar stelt kring en
    axel genom klotets mitt, s(p) = ω w × p (§3). En platta kan bära både
    kontinent och ocean.
  - *Skorpan per punkt* (tabell 1): typ (oceanisk eller kontinental),
    tjocklek, höjd, havsbottnens ålder och ryggens riktning, och för
    kontinenten bergskedjans ålder, typ (Anderna- eller Himalayatyp) och
    veckriktning. Höjden förs direkt; tjockleken ger den inte.
  - *Subduktion* (§4.1): den äldre av två oceaniska plattor dyker, och
    oceanisk skorpa dyker alltid under kontinental. Den övre plattan lyfts
    med ũ = u₀ · f(d) · g(v) · h(z̃), där f är en kubisk profil över
    avståndet till fronten upp till r_s, g(v) = v/v₀ och h = z̃² ur den
    dykande plattans höjd. Plattan som dyker dras mot fronten (slab pull)
    genom att dess rotationsaxel vrids.
  - *Kollision* (§4.2): kontinental skorpa som tränger in mer än 300 km
    (§6) bryts loss och sys fast på den andra plattan. Höjden ökar en gång
    med Δz = Δc · A · (1 − (d/r)²)², där r = r_c · √(v/v₀ · A/A₀) växer
    med terranens yta A och farten.
  - *Ny havsbotten* (§4.3): punkter mellan plattor som glider isär får en
    mall för ryggens profil, blandad med kanternas höjd.
  - *Riftning* (§4.4): en platta spricker i 2–4 delar som Voronoiceller,
    som Poissonhändelser med en takt som växer med kontinentens yta. Det
    hindrar en superkontinent.
  - *Erosion och havsbottnens sjunkande* (§4.5): linjära avtag,
    z ← z − (z/z_c)·ε_c·δt på land och z ← z − (1 − z/z_t)·ε_o·δt i havet,
    och djuphavsgravarna fylls med ε_t.
  - *Konstanterna* (bilaga A, tabell 3): δt 2 miljoner år; ryggens topp
    −1 km, djuphavsslätten −6 km, gravarna −10 km, högsta land 10 km;
    r_s 1 800 km, r_c 4 200 km, Δc 1,3·10⁻⁵ per km, v₀ 100 mm/år;
    ε_o 0,04, ε_c 0,03, ε_t 0,3 och u₀ 0,6 mm/år. De är valda, inte
    kalibrerade.
  - *Tiden och kostnaden:* planeterna blir realistiska efter några hundra
    steg, omkring 250 miljoner år (§7.1). Ett steg tar 0,19 s med 60 000
    punkter (102 km) och 1,90 s med 500 000 (35 km). Ny havsbotten tar
    13,1 s och riftning 7,7 s vid 35 km, och de körs var 20–120:e miljon
    år (tabell 2, C++ på en i7 vid 4 GHz).
  - *Detaljen* (§5): den grova skorpan förstärks per punkt med exempel
    ur SRTM, valda efter terrängtyp: ung Himalaya, Anderna, gamla berg
    eller slätt.
  - *Brister enligt en tektoniker* (§7.5): för många tvingade
    subduktioner, riftningen sliter i stället för att bryta, inga passiva
    marginaler eller socklar, inga heta fläckar, och havsbottnens åldrande
    saknas.
- **Viitanen 2012** (`refs/viitanen-2012.pdf`, PlaTec):
  - Rektangulära höjdkartor per platta på en platt värld (§7.1).
    Plattorna rör sig i rak linje tills friktionen stoppar dem, och sedan
    delas världen om (§7.1). Linjär rörelse ger artefakter i form av långa
    räta linjer, och vinkelhastighet står som framtida arbete (§9).
  - Isostasi är medvetet utelämnad som "omärkbar", eftersom kollision och
    erosion ändå är grovt förenklade (§7.2).
  - Kollisionen förs som skorpans mängd (`folding_ratio`), och oceanisk
    skorpa subducerar (§7.3). Erosionen är en utsmetning (§8.1).
  - Resultatet saknar djuphavsgravar, ryggar och kontinentalsocklar.
    Parametrarna att ställa in är "mer konst än vetenskap" (§8.1).
  - 1024² tog 300–480 s på en Pentium 4 (tabell 1).
  - Koden (`github.com/Mindwerks/plate-tectonics`) har konstanterna:
    kontinentens bas 1,0, havets 0,1, `SUBDUCT_RATIO` 0,5, och ny
    indelning när rörelseenergin fallit till 15 %.
- **Parsons & Sclater 1977** (`refs/parsons-1977.pdf`, inskannad, läst
  med OCR): havsbottnens djup mot ålder i norra Stilla havet och norra
  Atlanten, ut till 160 miljoner år.
  - d(t) = 2 500 + 350·√t m för 0 < t < 70 miljoner år (ekv. 21).
  - d(t) = 6 400 − 3 200·exp(−t/62,8) m för t > 20 miljoner år (ekv. 22).
  - En plattmodell med tjockleken 125 ± 10 km och 1 350 °C vid botten
    förklarar båda (sammanfattningen).
  - Det är en mekanism: havsbotten svalnar och drar ihop sig. Den ersätter
    Cortials linjära avtag, som Cortial själv listar som en brist.
- **Bird 2003** (`refs/bird-2003.pdf`): jordens plattgränser i modellen
  PB2002.
  - 52 plattor, varav 14 stora.
  - Antalet plattor större än en yta Ω följer ungefär 7 · Ω^−1/3
    (Ω i steradianer) mellan 0,002 och 1 sr, alltså 81 000 till
    41 milj. km² (§115, figur 19; i texten saknas minustecknet). Det ger
    sju plattor över 1 sr och omkring 55 över 0,002 sr.
  - Plattor större än 1 sr är färre än lagen säger (§118). Ytan är
    ändlig, och mantelns konvektion bryter troligen upp större plattor.
  - Gränserna delas i sju klasser efter skorpa (oceanisk eller
    kontinental) och relativ rörelse (isär, längs eller mot) (tabell 3,
    §127). En gräns räknas som transform om den relativa hastigheten
    ligger inom ±20° från gränsens riktning:

    | klass | längd, km | medelhastighet, mm/år |
    |---|---|---|
    | kontinental kollision | 23 003 | 26,2 |
    | kontinental transform | 26 132 | 24,7 |
    | kontinental rift | 27 472 | 17,6 |
    | oceanisk spridningsrygg | 67 338 | 46,6 |
    | oceanisk transform | 47 783 | 40,5 |
    | oceanisk kollision | 17 449 | 17,6 |
    | subduktionszon | 51 310 | 62,3 |
    | alla | 260 487 | 39,6 |

  - Jordens yta delad med takten som ny litosfär bildas (0,108 m²/s) ger
    en förnyelsetid på 150 miljoner år (§128). Det är processens naturliga
    tidsskala, och den stämmer med Cortials 250 miljoner år.
- **Cordonnier m.fl. 2016** (`refs/cordonnier-2016.pdf`, bokens nyckel):
  en karta över lyftningen plus strömkraftslagen
  dh/dt = u − k·A^m·S^n med n = 1 och m = 0,5 (ekv. 1). Det är samma lag
  som i erosionsförsöket ovan.
  - u = 5·10⁻⁴ m/år, "medellyftningen bland jordens berg", och
    k = 5,61·10⁻⁷ per år ger berg på omkring 2 000 m (§6).
  - Bergens höjd växer linjärt med u/k (§6.4).
  - Steget är 2,5·10⁵ år. Bergen är formade efter omkring 50 steg och
    ändras inte efter 100–300 (§6.3).
  - 160 000 punkter konvergerar på 252 s (tabell 1).
  - Domänen är 50 × 50 km, och lyftningen målas för hand. Cortial
    (§7.2) pekar ut den som vägen att skära ut skorpans grova höjd.
- **Braun & Willett 2013** (`refs/braun-2013.pdf`, bokens nyckel):
  den implicita lösningen i flödesordningen, som redan används i
  `erosion_forsok.py`.
- **Källa saknas: isostasin för kontinenterna.** Kontinentens höjd ur
  skorpans tjocklek och tätheter (Airy) är lärobokens fysik, men ingen
  läst källa ger talen. Både Cortial och Viitanen hoppar över den.

**Vad som är mekanism och vad som är regel.** Ingen av modellerna är
fysik i mantelns mening. En modell där mantelns konvektion själv bildar
plattor kostar beräkningsdygn per planet och ligger utom räckhåll
(Cortial §1).

- **Mekanism inom räckhåll:**
  - plattornas rörelse som rotationer kring Eulerpoler på klotet (exakt
    geometri);
  - havsbottnens ålder och djupet ur åldern (Parsons & Sclater);
  - skorpans tjocklek, som bevaras och flyttas, och höjden ur den genom
    isostasi (källa saknas).
- **Regler som måste kalibreras:**
  - hur mycket en subduktion lyfter och hur långt in i den andra plattan;
  - hur mycket en kollision lyfter och hur brett;
  - när och hur plattor spricker;
  - erosionen på klotets skala, om den inte görs med strömkraftslagen.

  Cortials konstanter är valda. De kalibreras här mot Birds
  fördelningar (plattornas storlek, gränsklassernas längd och fart),
  mot orogenernas andel och mot jordens hypsografiska kurva, och
  markeras som kalibrerade.

**Bygget** (*Beslutat* 10 december, 0543; användarens val i parentes):

1. **Ett verktyg som körs en gång per frö**, som `klimat_gcm.py`.
   Simuleringen läser bara den fil det skriver, under en nyckel av fröet,
   parametrarna och källkodens kontrollsumma. Kedjan blir:
   frö → tektoniken med erosionen → GCM:en → regionen. GCM:ens nyckel tar
   tektonikfilens kontrollsumma, så att ett nytt landskap ger ett nytt
   klimat.
2. **Ett eget bygge på klotet efter Cortials form** (d): Fibonaccipunkter,
   plattor som Voronoiceller med förvrängda gränser och rotationer kring
   Eulerpoler. PlaTec väljs bort, eftersom den är platt och har rak
   rörelse. Plattornas storlekar dras mot Birds lag och farterna mot hans
   tabell 3.
3. **Kartan har omkring 50 km mellan punkterna** (c). Det blir omkring
   200 000 punkter på klotet; Cortial använde 250 000 vid 50 km
   (tabell 2). Den möter det fraktala fältet, som slutar vid 100 km, utan
   glapp.
4. **Startläget är dagens skorpfält** (g). Skorpfältet säger var skorpan
   är kontinental när processen börjar, och plattorna läggs ut över det.
5. **Processen** följer Cortials fyra händelser: subduktion, kollision,
   ny havsbotten och riftning.
6. **Höjden är blandad** (b, alternativ 3):
   - Havet tar djupet ur åldern med Parsons & Sclater (ekv. 21–22) i
     stället för Cortials linjära avtag.
   - Landet tar höjden ur Cortials regler: lyftningen vid subduktion och
     kollision.
   - Jordens hypsografiska kurva är en kontroll och inte en avbildning.
     Kvantilavbildningen går bort.
   - Konstanterna i reglerna kalibreras mot kurvan och mot Birds
     fördelningar (plattornas storlek, gränsklassernas längd och fart,
     orogenernas 7,5 %). De markeras som kalibrerade.
   - Isostasin för kontinenterna behövs inte med det här valet.
7. **Erosionen går i samma verktyg** (e). Strömkraftslagen
   (Cordonnier ekv. 1, Braun & Willetts lösning) går på den grova kartan,
   med tektonikens lyftning, och ersätter Cortials linjära erosion på
   land. Regionens egen erosion i tio meter står kvar i P11.
8. **Detaljen under kartans skala** kommer från det fraktala fältet, med
   amplituden efter terrängtypen (P11 punkt 5). Det är samma uppdelning
   som Cortials förstärkning (§5), men med fältet i stället för exempel
   ur SRTM.
9. **Exempelvärldarna placeras om tillsammans** (f), när den nya planeten
   finns, så att de kompletterar varandra. Det gäller oppen6 med
   varianterna (30° N, 8,5° Ö) och de fem platserna för klimattyperna
   (0528, `runs/p13-r3`). Kriterierna läggs fram då.

**Öppet:**

- **Tiden:** några förnyelsetider, 150–250 miljoner år (Bird §128,
  Cortial §7.1). Den väljs när kalibreringen visar när fördelningarna
  slutat ändras.
- **Konstanterna:** se punkt 6.
- **Antalet plattor vid start:** Cortial har 40 (tabell 2). Birds lag
  ger sju plattor över 1 sr och omkring 55 över 0,002 sr.

**Kostnaden:**

- **Verktyget** (skattat ur Cortials tabell 2, inte mätt): 125 steg à
  2 miljoner år med ny havsbotten och riftning ett tiotal gånger ger
  några minuter vid 50 km i C++. Erosionen tillkommer (Cordonnier:
  252 s för 160 000 punkter, tabell 1). Det är i storleksordningen
  GCM:ens 35 minuter eller mindre, och ingenting per tick.
- **Bygget** är 5–7 patchar (`TODO.md` P15).
- **Följderna** är det dyraste. Frö 1 får nya höjder överallt, oppen6:s
  klimat ändras, och exempelvärldarna placeras om, så referenskörningarna
  görs om. Det är en dynamikändring för alla scenarier på klotet. En
  flagga håller de gamla bitidentiska.

---

## 3. Klimatet — *Byggt*

Temperaturen är en tidsprofil (årstiden) plus en statisk höjdmodifierare,
`lapse_rate = 0,065` °C per längdenhet, alltså jordens 6,5 °C/km. Sänkor kyls
inte; kalluftsdränering är en egen mekanism som inte finns.

Nederbörden är en skalär i tiden. Årssumman är `nederbord_mm_ar` (0275), och
den faller på slumpvisa regndagar (0277). Årstiden är tolv månadsandelar
(0282). På den öppna regionen kommer årssumman, årstiden, regndagarna per
månad och luftens fuktighet ur planetens klimat på positionen (3.1, 0523).
Regnets sannolikhet har därmed en årstid. För oppen6 är det 316 mm med topp
i oktober och 84 regndagar. Utan scenario gäller förvalen: CRU-medianen för
46–50° N, alltså 551 mm, 134 regndagar per år och topp i juni. Per cell
multipliceras den med det orografiska lyftet `oro = 1 + 0,038 · z_m/100`,
3,8 % per 100 m höjd över havet (0283; Dura m.fl. 2024,
`refs/dura-2024.pdf`). Ingen regnskugga.

*Öppet (8 december), utrett i 3.1 (0520), regnet och fuktigheten byggda i 0523, temperaturen i 0524:* klimatet följde inte världens plats.
- Regnets årssumma (551 mm), regndagarna (134), årstiden och luftens
  fuktighet och vind per månad är världens egna parametrar.
- Förvalen är CRU-medianen för 46–50° N och kontinentalitet 0,45–0,65.
  Kommentaren i `WorldParams` säger att talen sätts om när världen flyttas,
  men scenarierna gör det inte. `oppen6` och `oppen6-256-utan-fauna`
  ligger vid 30° med Centraleuropas regn, med topp i juni när
  avdunstningen är störst.
- Beslutet att inte räkna regnet ur latituden står: läget förklarar bara
  26 % av spridningen (0266), och Sahara och monsun-Indien ligger båda kring
  20°.
- Positionen är en plats på modellens eget klot (2.2), inte på jorden. CRU
  vid samma koordinater ger alltså inte regionens klimat, eftersom 30° N
  8,5° Ö är Sahara på jorden.
- CRU CL 2.0 på 10 minuters rutnät finns redan nedladdat i
  `runs/hamtat-cru/` (`pre`, `rd0`, `reh`, `wnd`, `tmp`, `dtr`, `sunp`,
  `elv`).

*Beslutat (användaren 8 december):* klimatet görs till platsens först
(floran 10.13 del 5, beslut 9d), före blomningens vattensignal. Därefter
några korta körningar utan fauna med befintlig kod, för att se hur det
påverkar, innan något mer byggs. Hur en plats väljer sitt klimat är den
första frågan (TODO P14).

**Mätt (968a195):** i `f6-256` ger 53 meters relief 0,2 °C, och
tillväxtgrinden ligger på 0,69–0,74 i varje kvintil av landet. Temperaturen
varierar inte i rummet.

*Rättelse 30 november:* världens tillväxtgrind (`T0`, `T1`, `_gate_from_T`)
läses bara av diagnostiken. Floran har en egen, ärftlig gaussisk grind på
näringsupptaget, och markavdunstningen drivs sedan 0278 av ET₀.

### 3.1 Klimatet ur planetens egen geografi — *Mätt* (0520–0521), *Beslutat* (9 december), verktyget *Byggt* (0522), regnet *Byggt* (0523), temperaturen *Byggd* (0524), fyra platser *Mätta* (0525)

*Valt att utreda (användaren 8 december):* klimatet ska följa av
modellplanetens egen geografi, inte lånas från en jordisk plats eller en
klimattyp. Det får vara grovt, men variationerna ska hänga ihop med de
viktigaste faktorerna. Försöket står i
`rapporter/2026-12-09-klimatet-ur-planeten.md`, och instrumenten ligger i
`runs/p14-gcm/`.

**Mätt: temperaturen är lokal, regnet är det inte.** Nio faktorer ur
landmasken och höjden prövades mot CRU CL 2.0 (566 268 landrutor) med en
kontinent i taget utanför. Faktorerna var latitud, kustavstånd, avstånd till
hav i väst och öst, höjd, barriär i lovart och relief.
- Latituden ensam förklarar 87 % av temperaturens årsmedel och 72 % av
  amplituden. Det är samma grund som `klimat.py` står på.
- För regnets årssumma, säsong och regndagar ger samma faktorer negativt R²
  (−0,1 till −0,6). De lokala sambanden skiljer sig mellan kontinenterna.
- Regnet beror alltså på cirkulationen, och cirkulationen beror på hela
  planetens land och hav. Det är regnbältets vandring, monsunen, de
  subtropiska högtrycken, havet i lovart och de kalla västkusterna (Agnew &
  Palutikof 2000, `refs/agnew-2000.pdf`, tabell 5; Makarieva & Gorshkov
  2007, `refs/makarieva-2007.pdf`, tabell 1).
- En statistisk översättning från jordens geografi bär därför inte, och
  energi- och fuktbalansmodeller av UVic-typ kräver jordens vindar (Weaver
  m.fl. 2001, `refs/weaver-2001.pdf`, s. 361).

**Mätt: en GCM med bara land och höjd ger jordens mönster.** ExoPlaSim 3.4.2
(PlaSims kärna; Paradise m.fl. 2022, `refs/paradise-2022.pdf`) vid T21, med
10 lager och slabhav om 50 m utan flödeskorrektion. Körningen fick bara
jordens landmask och topografi, alltså det en modellplanet har, och gick i
60 år. Jämfört mot CRU i 498 landrutor:
- Log årsregn ger r 0,71, och r 0,53–0,85 per kontinent.
- Regnets månadsprofil korrelerar med median 0,74 per ruta, och toppmånaden
  träffar inom ±1 månad i 55 % av rutorna.
- Temperaturen ger r 0,97 för årsmedlet och 0,94 för amplituden.
- Fuktigheten ger r 0,74.
- Nivåerna är fel: tropikerna norr om ekvatorn är för torra och
  mellanbredderna 25–35 % för våta, temperaturen är 3,3 °C för kall och
  amplituden 3,7 °C för stor.
- Med alla jordens övriga randfält blir talen nästan desamma.
- Körtiden är 35 s per simulerat år på 8 trådar, och jämvikten nås på
  omkring 30 år.

**Mätt: nivåerna går att rätta ur GCM:ens egen utdata.** Rättelsen är linjär
i log regn och i temperaturen, anpassad på tre kontinenter och prövad på den
fjärde. R² blir 0,48–0,58 för årsregnet, 0,40 för månadsregnet, 0,91 för
temperaturens årsmedel och 0,86 för amplituden. Rättelsen läser modellens
utdata, inte jordens geografi, och kan därför tillämpas på en annan planet.
Den är kalibrerad mot CRU och ska märkas så. Koefficienterna står i
rapporten (3.3).

**Mätt: planeten för frö 1.** Globalt medel 8,5 °C. Planeten har ett vått
bälte vid ekvatorn och torra subtropiska bälten, och superkontinentens inland
kring 20–40° S är öken. `oppen6`:s ruta (30,5° N, 55 % land) får efter
rättelsen 374 mm per år, med topp i september–november och en torr period
februari–juni. Årsmedlet är 18,8 °C med amplituden 4,6 °C. Det är ett
halvtorrt kustklimat med vinterregn, inte förvalens 551 mm med topp i juni.

**Rättelsen för varje fält — *Mätt* (0521).** Samma prov som ovan: jorden
med bara mask och höjd mot CRU, en kontinent i taget utanför. Skripten är
`runs/p14-gcm/rattelse.py` och `klimatpy_prov.py`.

| fält | ur GCM:en, rättat | `klimat.py` med k ur GCM:ens amplitud |
|---|---|---|
| temperatur per månad, havsnivå | R² 0,94 (0,96 ur medel och amplitud) | — |
| log årsregn / log månadsregn | 0,58 / 0,40 | — |
| relativ fuktighet | 0,26 | — |
| dygnsspann | 0,02 | 0,27 (0,52 inom 15–70°) |
| solskenskvot | 0,18 ur molnigheten, −0,03 ur instrålningen | 0,47 (0,71 inom 15–70°) |
| vind 10 m | −0,14 | — |

`klimat.py`:s anpassningar är gjorda på CRU självt, så de jämförs inte
under samma villkor. Skillnaden är ändå stor.

Regndagarna jämfördes med månadssumman i CRU:s eget 10′-rutnät:
log((rd + 0,5)/n) = −3,123 + 0,520 · log(P + 1), där n är månadens dygn och
P månadens mm. Med en kontinent utanför ger sambandet R² 0,47 i log och 0,33
i andel regndagar. Ur den rättade GCM-nederbörden på T21 ger det regndagarna
per år r 0,54 mot CRU, 15 dygn för få.

**Beslutat (användaren 9 december):**
1. Planetens klimat ur en GCM (ExoPlaSim, T21) som körs en gång per frö.
   Klimatologin sparas som en spårad fil i `data/`, med nyckeln frö,
   skorpans parametrar, axellutning och GCM:ens version och inställningar.
   Simuleringen läser bara filen, och på den öppna regionen är körningen
   ogiltig utan den.
2. Rättelsen ur jorden är en kalibrerad del av klimatet, märkt med vad den
   kalibrerades mot.
3. Temperaturen per månad kommer ur GCM:en, rättad och reducerad till
   havsnivå. Världens höjdmodifierare lägger på höjden som i dag.
   Kontinentaliteten är inte längre ett fritt tal i scenariot. Den härleds
   ur GCM:ens rättade årsamplitud genom att `klimat.arsamplitud` inverteras,
   och driver dygnsspannet och solskenskvoten i `klimat.py`. Beslutet
   ändrades efter mätningen ovan: först skulle även dygnsspannet och
   solskenet komma direkt ur GCM:en.
4. Regnets årssumma och årstid kommer ur GCM:en med rättelsen. Regndagarna
   räknas per månad ur den rättade månadssumman med sambandet ur CRU, och
   regnets sannolikhet får därmed en årstid.
5. Fuktigheten kommer ur GCM:en med rättelsen. Vinden behåller förvalet,
   eftersom GCM:en inte ger den.
6. Värdet förs från rutnätet till regionens position genom bilinjär
   interpolation mellan rutorna, med T21.

**Verktyget och klimatfilen — *Byggt* (0522).** `klimat_gcm.py <scenario>`
räknar planetens klimat för scenariots frö. Det tar planetens land och höjd på
T21 ur skorpan, kör ExoPlaSim i 60 år i en egen venv och fasar varje år mot sin
deklination. Därefter skriver det kalendermånadernas medel för år 40–59 till
`data/klimat/planet-fro<N>-<hash>.npz`. Hashen tas ur nyckeln: skorpans
parametrar, hypsometrin och GCM:ens uppställning. En körning tar omkring 45
minuter på 8 trådar. `klimat_planet.klimat_for_plats(tp, lat, lon)` läser filen,
interpolerar bilinjärt och rättar. Ut kommer de tal som världen konsumerar:
årsregnet, månadsandelarna, regndagarna per månad, fuktigheten, temperaturen
per månad vid havsnivå och kontinentaliteten. Saknas filen, eller hör den till
en annan nyckel, avbryts läsningen. Världen läser ännu ingenting härifrån.
Inkopplingen görs i 0523–0524.

Frö 1 vid oppen6 (30° N, 8,5° O):

| | värde |
|---|---|
| årsregn | 316 mm |
| regnets topp | oktober (1,4 × medel) |
| regndagar | 84 per år |
| fuktighet | 57–70 % |
| temperatur | 15,3–24,2 °C |
| kontinentalitet | 0,21 (scenariot anger 0,55) |

Förbehåll: GCM:en är inte bitvis reproducerbar mellan körningar. Två körningar
av samma planet skiljer sig med 0,3 °C och 2,9 mm per månad i medel över land,
och log årsregn per ruta har r 0,996 mellan dem. Vid oppen6 ger det 316 mm mot
302 mm. Det är 20-årsmedlets brus, och filen i `data/` är därför den gällande
klimatologin, inte GCM:en.

**Regnet och fuktigheten på den öppna regionen — *Byggt* och *Mätt*
(0523).** `run_headless` sätter `nederbord_mm_ar`, `nederbord_manadsandel`,
`regndagar_manad` och `luftfuktighet_manad` ur `klimat_planet` när randen inte
är torus. Regnets sannolikhet per dygn är månadens regndagar delat med
månadens dygn, mitt i månaden, linjärt mellan månaderna. Temperaturen och
kontinentaliteten är ännu scenariots (0524).

Mätningen gjordes på `oppen6-256-utan-fauna`, frö 1, med tio år från
jämviktsstarten (`runs/p14-r1`, `runs/p13-r1/kor.py`). Värdena är medel över
år 5–10:

| | 0522 (förvalen) | 0523 (planeten) |
|---|---|---|
| vatten in (Mmm·celler/år) | 37,1 | 22,1 |
| transpiration | 11,2 | 1,2 |
| florans massa | 3,02 Mkg, växer ännu år 10 (3,85) | 0,84 Mkg, platt från år 2 (0,80–0,93) |
| rotzonens Ψ p50 | −1,02 MPa | −1,48 MPa |
| andel celler över −0,2 MPa | 3,4 % (vinter 12,8 %) | 0,6 % hela året |
| markvatten p50 | 10,7 mm | 0,5 mm |
| djupets vatten p50 | 5,6 mm | 0,0 mm |
| andel där vattnet satte gränsen | 0,44 | 0,88 |

Med 316 mm, regn på hösten och en sommar med 21,7 °C i medel och amplituden
8,2 °C (kontinentaliteten 0,55, ännu ur scenariot) blir regionen halvtorr.
Floran sätter sig på en fjärdedel av massan, och vattnet begränsar den nästan
överallt. Vinterns fuktiga rotzon, som 0517 mätte, finns inte längre.

**Temperaturen och kontinentaliteten — *Byggt* och *Mätt* (0524).** På den
öppna regionen sätter `run_headless` även `temperatur_manad` och
`kontinentalitet` ur `klimat_planet`. Världens `T_air` följer då
månadstabellen, med värdet mitt i varje månad och linjärt mellan månaderna,
i stället för sinusen. Höjdmodifieraren läggs på som förut. `T_mean`,
`T_amp` och `season_lag` blir beskrivning: medlet och tabellens första
harmoniska. Kontinentaliteten driver dygnsspannet, solskenskvoten, ET₀ och
PAR i `klimat.py`. Scenariot får inte ange den på den öppna regionen, och
raden är struken ur de fem oppen6-scenarierna.

För oppen6:

| | sinusen (scenariots k 0,55) | planeten |
|---|---|---|
| medeltemperatur | 21,7 °C | 20,3 °C |
| amplitud | ±8,2 °C | ±4,3 °C (tabellen 15,5–24,0 °C) |
| eftersläpning | — | 0,9 månader |
| kontinentalitet | 0,55 | 0,21 |
| ET₀ | — | 2,2–5,5 mm per dygn, topp i juni |

Mätningen följer samma uppställning som i 0523. Medel över år 5–10:
- massa 0,84 → 1,00 Mkg (+19 %), platt från år 2 (1,00–1,05)
- transpiration 1,22 → 1,53 Mmm·c/år (+25 %)
- plantor 375 000 → 381 000
- Ψ p50 −1,48 → −1,47 MPa; markvatten p50 0,5 mm, oförändrat
- vattnet satte gränsen 0,88 → 0,86

Regionen är fortfarande halvtorr. Regnet bär nästan hela skillnaden mot
förvalen (0523), och temperaturen ger en femtedel tillbaka.

**Fyra platser — *Mätt* (0525).** `oppen6-256-utan-fauna` flyttad till fyra
positioner på frö 1:s planet, tio år utan fauna
(`rapporter/2026-12-09-klimatet-pa-fyra-platser.md`). Medel över år 5–10:

| | tropik 2,8° N | hav 41,5° N | syd 41,5° S | oppen6 30° N |
|---|---|---|---|---|
| regn | 2 003 mm | 1 063 mm | 807 mm, sommarregn | 316 mm |
| vatten in | 112,8 Mmm·c/år | 57,5 | 47,0 | 22,1 |
| transpiration / in | 37 % | 32 % | 34 % | 7 % |
| markvatten p50 | 142 mm | 147 mm | 96 mm | 0,5 mm |
| floran | 3,03 Mkg | 2,44 Mkg | 2,14 Mkg | 1,00 Mkg |
| vattnet satte gränsen | 0,05 | 0,04 | 0,09 | 0,86 |

De tre våta platserna växer ännu vid år 10. Klimatet sprider vattnet in fem
gånger och massan tre gånger.

Klimatet är fortfarande statiskt: det finns ingen klimatförändring och ingen
återkoppling från floran.

---

## 4. Markvattnet och hydrologin — *Byggt*

`hydro.soil_pass`, `hydro.hydro_route`, per tick och i den ordningen:

```
1. mark, punktvis     s += regn · oro;  ytskiktets uttorkning D −= regn
                      e  = Kc_max · ET₀ · dygn · Kr(D) · (1 − bladtäckning)
                                                                   (avdunstning, 0276–0278)
                      tr = Kcb · ET₀ · dygn · bladtäckning · Ks    (transpiration, 0285;
                           Ks = s / ((1 − p) · TAW) ≤ 1;            i markpasset sedan 0511)
                      Σ Tr/ET₀ per cell, löpande                   (florans kol, AquaCrop)
                      perk = djup − djupets kapacitet om större   (perkolation, 0286)
                      två lager sedan 0512: regnet och återinfiltrationen fyller ytan
                      först, avdunstningen tar ur ytan, transpirationen ur båda
                      G += perk;  q = G · (1 − exp(−κ · dygn))     (grundvattnet, κ 0,08/dygn)
2. sjöar              avdunstning ur magasinet
3. routing            q längs flow_order; sjön fångar och spiller; varje cell
                      återinfiltrerar upp till reinfiltration_max · dt
4. härledda fält      nivåer, fåra eller sluttning: fåra där genomflödet
                      överstiger 20 cellers medelnederbörd per tick, räknad
                      ur årets nederbörd (0314)
```

Parametrar sedan 0275, i mm (7.1b):

- `nederbord_mm_ar = 551`; månadsbasen räknas ur temperaturprofilen och
  orografin.
- `soil_capacity = 150` mm (TAW enligt FAO-56).
- Avdunstningsbehovet är ET₀ ur Penman–Monteith (`klimat.et0_dygn`, 0278),
  849 mm/år vid 48° och k 0,55, med luftfuktighet och vind per månad ur
  CRU (0284). Den bara marken avdunstar
  `Kc_max · ET₀ · Kr · (1 − bladtäckning)` med Kc_max 1,20, ytskiktet
  REW 9 och TEW 19 mm (0276), och sjöarna `1,05 · ET₀`.
- Grundvattnet: perkolationen över fältkapaciteten till ett linjärt
  magasin per cell, κ = 0,08 per dygn (Beck m.fl. 2013, 0286).
- `reinfiltration_max = 98` mm/mån (omräknad).
- Sjöarnas volymer i mm · celler (`MM_PER_LANGDENHET = 10 000`). Nivån är
  den sista dränkta tröskelns höjd plus restvolymen delad med den dränkta
  ytan, omräknad från mm till längdenheter (`hydro.lake_levels`). Omräkningen
  saknades från 0275 till 0313, och då stod sjöarna 10 000 gånger för högt
  över tröskeln: 428 av 435 sjöar över bräddpunkten, medeldjup 70 m. Efter
  rättelsen är medeldjupet 8 cm och det största 1,05 m i `f6-256`, och ingen
  sjö står över brädden (0313).
- Gränsen mellan fåra och sluttning, `q_min = 20 · nederbord_mm_ar · dt / år`
  i mm · celler per tick. Den räknades ur dagens regn till 0314. Sedan regnet
  faller i skurar (0277) blev den noll de torra dagarna, och då blev varje
  cell med grundvattenflöde fåra: hela landet vissa dagar. Med årets medel
  är fårorna under 18 % av landet alla dagar i tio år, och de flesta dagar
  bär bara dalarna vatten. Fårnätet växer efter blöta perioder och krymper
  under torra, men det ligger i dalarna (0314).

Vid start står marken på kapaciteten och sjöarna är fulla. Havet och dränkta
sjöceller har inget markvatten.

Vattenbalansen är exakt av strukturella skäl, uppmätt drift ~1e-14 relativt.

### Talen saknade fysisk enhet (före 0275, historik)

*Avsnittet beskriver läget före 0275, då vattnet fick millimeter. Det står
kvar som bakgrund till 7.1a–b.* Ingen av vattenstorheterna hade en enhet. Tolkade som meter vatten, vilket är
den enda tolkning längdenheten och cellarean tillåter, blir de:

```
storhet                modellens tal       tolkat          verklighet
nederbörd              0,32 /mån           320 mm/mån      50–100 mm/mån i ett
                                                           kontinentalt klimat
potentiell avdunstning 1,15 /mån           1 150 mm/mån    100–150 mm/mån sommartid
fältkapacitet          0,60                600 mm          100–250 mm växttillgängligt
                                                           i en djup jord
vatten per kg växt     0,12 per kg         12 000 kg       300–500 kg vatten
                       (per cell om 100 m²) per kg         per kg torrsubstans
```

Talen är satta mot varandra och mot florans utfall (`water_per_kg`
kalibrerades mot att vatten- och ljusbegränsningen blir jämförbara), inte mot
något utanför modellen. Kvoterna kan därför vara rimliga medan nivåerna inte
är det, men det går inte att veta, och det går inte att sätta ett nytt tal
rätt.

### Vad markvattnet gör i dag — *Mätt*

`runs/flora-bindning` (968a195) och `runs/flora-urlakning` (118b2e4),
`f6-256-utan-fauna`, frö 1, månad 288–300:

- Markvattnet ligger på 0,40–0,51 (p10–p90) på land. **Utan växternas
  inverkan** — vattnet avstängt som resurs — ligger det på 0,43–0,52 och följer
  terrängen, med korrelation 0,62 sexton celler bort. Det är det enda
  grovkorniga fält världen har.
- Växterna torkar ut sin egen mark: skillnaden mot den växtlösa marken
  korrelerar 0,92 med biomassan. Sambandet biomassa mot eget markvatten
  (ρ −0,48) är därför mest omvänd orsak; mot terrängens markvatten är ρ −0,16.
- Vattnet binder 20 % av plantorna men 47 % av massan — de stora plantorna.

**Varför nischaxeln inte blev verklig.** Den ursprungliga planen var att
väthetsindexet skulle bli en nischaxel, där en torkanpassad planta på ryggen och
en översvämningsanpassad i dalen straffas på varandras platser. Det har inte
hänt: marken rymmer lika mycket överallt, avdunstningen tömmer den efter
samma regel överallt, och ingen växtegenskap svarar mot fukt. `flood_tolerance`
är ett fält utan läsare och sätts alltid till noll.

### Två lager i rotzonen — *Beslutat* (8 december), *byggt i 0512*

Växternas sida och skälen står i floran 10.12, "Modellen". Med en hink på
1 m späds varje regn ut, så ingen planta ser det (floran 10.13 del 5). Ett
regn är i medel omkring 4 mm (551 mm på 134 regndagar).

- **Lagren.** Ytan är ytskiktet, Ze = 0,10 m (`jordar.ZE_M`), och djupet
  är resten av rotzonen.
  - Ytans tillstånd är FAO-56:s underskott D (`ytans_underskott`, 0 till
    TEW). Det avdunstningsbara vattnet är `TEW − D`.
  - Plantorna når ytan ned till vissningsgränsen,
    `TAW_yta − D`. `TAW_yta = 1000 · (θFC − θWP) · Ze` = 16,3 mm ur Gilats
    kurva (`Jordart.taw_yta_mm`).
  - Djupet rymmer 0 till `TAW − TAW_yta` = 133,7 mm växttillgängligt
    vatten. Sedan 0514 är lagren under ytan en lista
    (`World.lagrens_vatten[lager, cell]`, kapaciteten ur
    `jordar.lagrens_taw`), med gränserna i `WorldParams.lagergranser_m`.
    Utan gränser är det ett lager, djupet (0512–0515). Förvalet sedan 0516
    är gränsen 0,30 m, alltså tre lager: ytan 16,3 mm, 0,10–0,30 m 32,7 mm
    och 0,30–0,92 m 101,0 mm. Valet och jämförelsen mot två och sex lager
    står i floran 10.12, "Antalet lager". Ett lager mellan
    gränserna b och b′ rymmer `1000 · (θFC − θWP) · (b′ − b)`, och det
    understa tar resten av TAW. Det som ett lager inte rymmer går till lagret
    under i slutet av dygnet.
  - `soil_water` är summan av det växttillgängliga i båda lagren. Den
    skrivs av markpasset och ruttningen och läses av nedbrytningen,
    urlakningen, rapporten och bilden.
  - Vattnets lager (`water_stock`) räknar djupet och `TEW − D`, alltså
    också de 2,7 mm i ytan under vissningsgränsen, som bara avdunstningen
    når.
- **Regnet** fyller ytan först, och det ytan inte rymmer går till djupet.
  Djupets överskott över fältkapaciteten perkolerar till grundvattnet.
  Återinfiltrationen ur ruttningen fyller i samma ordning.
- **Avdunstningen** tas bara ur ytan, med FAO-56:s Kr som förut (0276), ned
  till TEW.
- **Ordningen inom dygnet (0513).** Kr och Ks räknas ur samma läge,
  dygnets början efter regnet, som i FAO-56 (`refs/allen-1998.pdf`,
  exempel 35–36, kolumnerna 9–10 och 5). Räcker ytan inte till både
  avdunstningen och transpirationens del ur ytan delas den i proportion.
  Fram till 0513 drogs avdunstningen först, och Ks räknades på det som var
  kvar.
- **Transpirationen** dras i markpasset varje dygn (0511), ur båda lagren
  efter deras tillgängliga vatten (ED2.2 ekv. 96). Ks räknas över båda
  lagren tillsammans, eftersom alla plantor ännu når båda fullt (floran
  10.12 steg 2). I steg 3 får varje planta sin egen rotzon.
- **Upptaget per planta** (0539): sedan 0539 delas varje lagers
  transpiration på plantorna, och varje planta tar högst Gardners tak ur
  sin rotlängd, `G_jk · (Φ(Ψ_k) − Φ(Ψ_min))` (floran 10.12, beslut
  12 (a), "Steg 1"). Jordarten bär Ksat för det (`jordar.VanGenuchten`).
  Sedan 0540 når rötterna också grannceller: en planta nära en kant drar
  en del av sitt vatten ur grannens lager (floran 10.12, "Steg 2").
  Sedan 0547 är FAO-56:s Ks (α per lager) borta. Plantans efterfrågan
  skrivs ned med `exp(b Ψ_p)` ur dess Ψ i gryningen, jämvikten mellan
  lagren som dess rötter når, och taket stoppar uttaget vid
  vissningsgränsen (floran 10.12, "Stressen ur plantans Ψ").
- **Under vatten** blir djupet och ytans vatten avrinning, och ytan står
  som torr (D = TEW). Havet startar så.
- **Ψ** per lager med van Genuchten (7.11) är inte byggt. Groningen läser
  ytans Ψ som förut.
- **Startläget** är båda lagren på fältkapacitet på land.

---

## 5. Näringen i den fysiska världen — *Byggt*

```
vittring  ->  löst näring  ->  växter  ->  förna  ->  (nedbrytning)  ->  löst näring
               |  urlakning nedströms        |  sedimenttransport nedströms
               v                             v
              hav (sänka)                   hav (sänka)
```

**Vittringen** (`nutrient_input_pass`) är en takt per cell:
`nutrient_input · bördighet · w`, där vikten `w = max(lutning, 1e-3)^0,5`,
normerad till medelvärde ett och noll i havet. Berggrunden är outtömlig och
ligger implicit direkt under ytan. Exponenten 0,5 är satt, inte härledd.

**Urlakningen** (`hydro.leach_pass`): den andel av markvattnet som lämnar
cellen tar med samma andel av det lösta, gånger `leach_efficiency = 0,6`, ett
steg nedströms per tick.

**Sedimenttransporten** (`hydro.sediment_pass`): förnan följer vattnet med en
takt som skalar med lutningen (`sediment_rate = 0,5`, `sediment_slope_ref =
0,05`); sjöar är fällor.

**Diffusion** (`transport_pass`) mellan grannar, `nutrient_diffusion = 0,20`.

**Växternas upptag** (0552, floran 3.4 och 10.12 beslut 14): cellens
rötter är nollsänkor, och poolen avtar mot dem med de Willigens takt ur
rotlängdens täthet. Därtill kommer massflödet, alltså plantornas vatten
gånger poolens koncentration i markvattnet. Upptaget är högst plantans
behov.

**Nedbrytningen** frigör förnans näring med `detritus_decay = 0,077` per månad
för den labila fraktionen och 0,15 av det för den strukturella. En andel
`nutrient_loss_frac = 0,01` lämnar systemet.

Havet är sänka för allt som når det: det är begravning i sediment, inte
export.

### Budgeten — *Mätt*

`runs/flora-urlakning` (118b2e4), land, kg per månad:

```
vittring   mineralisering   urlakning in / ut   diffusion   förnans transport   växterna
   12           164           167 / −150           −5              −23             −187
```

**Mineraliseringen är fjorton gånger vittringen.** Varje cell göds av sin
egen förna, så tillförseln följer beståndet och inte platsen. Vittringens
mönster drunknar: biomassa mot vittring ρ ≈ −0,1, och den fria näringen
varierar i cellskala (korrelation 0,16 fyra celler bort). Urlakningen tar
6–17 % av en cells tillförsel; utan den växer floran 11 % men mönstret står
kvar.

Att återföringen dominerar är realistiskt — det mesta av kvävet i ett
ekosystem kommer ur mineraliseringen. I naturen skiljer sig platser ändå åt
genom det som platsen äger och beståndet inte kan ändra: jordens djup,
textur och moderbergart. Det saknas här.

### Principer som gäller — *Beslutat*

Ur `docs/arkiv/naringens-ekonomi.md`, fortfarande giltiga:

1. **Den interna cirkulationen är nästan förlustfri.** En atom går många varv
   genom levande vävnad innan den begravs.
2. **Sänkan är rumslig.** Förlust är transport till havet, inte en
   proportionell avgift. `nutrient_loss_frac` är en platshållare för det som
   inte har en väg ännu (denitrifikation).
3. **Startstocken ska vara ett tillstånd processerna själva skulle ge.** Ett
   artificiellt startvärde har kort halveringstid och lägger en transient
   över körningen — uppmätt ligger `f6-256` 30 % över jämvikten vid start och
   landar först efter 200–300 månader.
4. **Lokaliteten är motriktningen.** Vatten flyttar näring strikt utför; det
   enda som flyttar den uppför är organismer som äter på ett ställe och dör på
   ett annat. Upptag ur egen cell, exkretion där djuret står och kadaver där
   det dör får inte bli globala.

---

## 6. Vad som saknas: platsen äger ingenting — *Mätt*

Sammanfattningen av 968a195 och 118b2e4. I dag varierar florans villkor i
cellskala och följer beståndet:

- **Näringen** är florans egen och fläckarna är en till två celler stora,
  mindre än fröspridningen.
- **Vattnet** varierar grovkornigt men svagt (0,43–0,52), och växterna ändrar
  det mer än terrängen gör.
- **Temperaturen** är densamma överallt.
- **Ljuset** är detsamma i varje cell.

Då finns ingen plats där en egenskap lönar sig som inte lönar sig överallt,
och selektionen kan inte ge olika växtstrategier på olika platser. Bland
cellerna binder näringen i de fattigaste (97 %) och ljus och vatten i de
rikaste (86 %), men egenskaperna följer inte med eftersom fläckarna byts
snabbare än generationerna och är mindre än spridningen.

**Kravet på markmodellen:** platsen ska äga egenskaper som (a) beståndet inte
ändrar på ekologisk tid, (b) varierar grövre än fröspridningen och (c) gör
olika växtegenskaper lönsamma på olika platser.

---

## 7. Markmodellen — *Förslag*

*Inget av det här är beslutat. Talen är storleksordningar ur litteraturen,
inte valda värden.*

**Inriktning från användaren (25 september):** både jordlagrets tjocklek
och dess sammansättning ska spela roll, och jorden är en del av kretsloppet:
jordlagret i en cell ska påverkas av det som sker i cellen, inte bara vara
ett startvärde. Det ändrar 7.2 nedan från ett statiskt fält till ett
tillstånd. Formen är inte beslutad.

Det krockar inte med beslut 2 i avsnitt 8 så länge **höjden** står still:
`flow_order`, lutningen och dräneringen läser terrängens yta, och jordens
djup och sammansättning kan ändras utan att ytan flyttas, om de räknas som
ett lager ovanpå den och inte som höjd. Det som ändras i jorden är i så fall
långsamt: humus som byggs upp där det växer, mineraler som vittras ur och
lakas bort, och en tjocklek som växer med organiskt material och krymper
med nedbrytning och krypning. Två tidsskalor måste hållas isär — den
geologiska (jordbildning, krypning, tusentals år) som bara kan sättas vid
start, och den biologiska (humus, näringsinnehåll, år till sekler) som kan
vara dynamisk under en körning.

**Inriktningen 9 december (användaren, 0527).** Jordmånen slumpas inte ut;
den uppstår. Vissa förlopp går inte att efterlikna, eftersom de är mycket
långa: modermaterialet, vittringen, och istidernas morän och lössjord. Det
översta lagret formas däremot av den nedbrutna förnan och beror på fukten
och växtligheten.

Det stämmer med de två tidsskalorna ovan och ger förslaget en riktning:
- **Jordarten (texturen, och därmed vattenkurvan i 7.11) härleds vid
  start** ur det modellen vet:
  - reliefen och dräneringen: katenan, med grövre jord på krön och finare
    i dalbottnar;
  - planetens klimat (geologin 3.1): vittringens djup och lerhalt;
  - ett modermaterial, tills vidare ett och detsamma.

  Det svarar också på frågan i 7.8, att platsen behöver en grovkornig
  egenskap ur något annat än cellens krökning.
- **Ytjordens humus är tillstånd under körningen.** Den byggs ur förnan
  och bryts ned efter fukt och värme (7.5, P4), och vattnet blir dess
  läsare: humusen höjer jordens vattenhållning. Andra faktorer kan också
  forma ytjorden, till exempel djurens omblandning och erosion och
  avlagring längs sluttningen.

*Inget är beslutat utöver inriktningen.* Först görs en källsökning:
- de jordbildande faktorerna (klimat, organismer, relief, modermaterial,
  tid; Jenny 1941, inte läst);
- katenan;
- humusens verkan på vattenhållningen och hur stor den är;
- pedotransferfunktioner med organiskt material.

Därefter läggs ett förslag fram här, som ersätter vägen genom Heimsath i
7.2–7.8 (TODO avsnitt 0, tråd 3).

### 7.1 Enheter först

Allt vatten i **millimeter vattenpelare** (1 mm över en cell om 100 m² är
100 kg). Nederbörd och avdunstning i mm per månad, markvatten i mm,
jordens djup i meter, växternas vattenbehov i kg vatten per kg torrsubstans.
Varje konstant får enhet och källa i docstringen, eller markeras som
kalibrerad med vad den kalibrerades mot.

#### 7.1a Mätning: vattnets tal i en skala med verklig nederbörd — *Mätt* (30 november)

Utan kodändring. Modellens årsnederbörd i `f6-256` är 4,56 enheter före
orografin och 5,61 med landets orografi (medel 1,23), räknat genom att
`World._rain_now` körs ett år. CRU-normalen för samma läge, 46–50°N och
kontinentalitet 0,45–0,65, är 551 mm i median (p10–p90: 391–1 049, 4 817
rutor; `refs/new-2002.pdf`, data i `runs/hamtat-cru`). Får nederbörden vara
verklig blir **en vattenenhet 98 mm**, och då blir de övriga talen:

```
storhet                    modellens tal   omräknat (98 mm/enhet)   verklighet
nederbörd                  5,61/år         551 mm/år (satt)          391–1 049 mm/år (CRU)
potentiell avdunstning     1,15/mån        113 mm/mån                rimligt sommartid; ET₀ ur FAO-56 i P3
markens kapacitet          0,60            59 mm                     65–270, ~150 mm (se nedan)
vatten per kg växt         0,12 per cell   1 178 kg/kg TS            180–300 kg/kg (FAO 66, 10.6)
```

Markens växttillgängliga vatten är `TAW = 1000 · (θFC − θWP) · Zr` mm (FAO-56
ekv. 82, s. 162, `refs/allen-1998.pdf`). θFC − θWP är 0,13–0,18 för loam
(tabell 19, s. 144), och betesmarkens rotdjup `Zr` är 0,5–1,5 m (tabell 22,
s. 165). Det ger 65–270 mm, kring 150 i mitten.

**Diagnosen:**

- Med verklig nederbörd är **vattnet 4–6 gånger för dyrt** för växterna
  (1 178 mot 180–300 kg/kg).
- Markens kapacitet är 2,5 gånger för liten.
- Avdunstningens nivå är rimlig.

Med skalan ur kapaciteten i stället (150 mm, alltså 250 mm per enhet) blir
vattnet 10–17 gånger för dyrt och nederbörden 1 400 mm per år. Båda skalorna
pekar åt samma håll: det dyra vattnet är den troliga huvudorsaken till att
floran är en tiopotens för gles (`rapporter/2026-11-30-floran-500-ar.md`).

**Komplikationen: terrängen och vattnet delar längdenheten.** Höjden, sjöarnas
djup och magasin och fårornas djup räknas i längdenheten 10 m, och markvattnet
i samma tal. Tolkat så faller 56 m regn om året. Att ge vattnet enheter kan
därför inte vara en ren omskalning: när nederbörden blir 551 mm mot en
terräng i meter fylls sjöarna långsammare och fårorna blir grundare. Sjöarnas
jämvikt (inflöde mot avdunstning per yta) skalar med, men tiden att fylla dem
och fårornas form gör det inte.

#### 7.1a forts. Vattenbudgeten i dag — *Mätt* (30 november, P2 steg 1)

`f6-256-utan-fauna-jamvikt`, frö 1, 100 år, med sonden
`runs/p2-budget/probe_vatten.py`. Sonden är bitidentisk och omsluter
`hydro_soil_pass`, `hydro_route`, `hydro_pass` och växternas uttag.
Budgeten går ihop med en rest under 0,1 mm. Värdena är mm per år och
landcell, med skalan 98 mm per enhet ur 7.1a:

```
                          år 1–3     år 90–100    andel av regnet år 90–100
nederbörd                   536         536            100 %
avdunstning från marken     472–487     434             81 %
transpiration               15–39       95              18 %
avdunstning från sjöar      5–6         5                1 %
avrinning till havet        20–31       2                0,4 %

sjöceller med vatten        2 404–2 412 av 2 417     1 228 av 2 417
fåror (celler)              3 918–4 534               189–411
mättad mark                 45–56 %                   0,4 %
```

- **Markavdunstningen tar fyra femtedelar av regnet.** `soil_pass` avdunstar
  ur hela rotzonens förråd med `grind · et_max · s / kapacitet`, alltså med
  full potentiell takt gånger fuktkvoten. I verkligheten torkar ytan, och
  avdunstningen faller när det lättavdunstade är borta: 16–22 mm i en loams
  översta 0,10 m (TEW, FAO-56 tabell 19, s. 144, ekv. 71–74). Under ett slutet
  bestånd avdunstar marken knappt alls. I en gräsmark dominerar
  transpirationen (andelen saknar källa i `refs/`). Det är en vattensänka som
  är större än priset (7.1a), och den hör till P3:s markavdunstning
  (`ET₀ · Ke`, med Ke begränsad av TEW och REW).
- **Landskapet torkar ut när floran växer.** Sjöarna halveras, fårorna
  nästan försvinner och avrinningen till havet faller från 31 till 2 mm per
  år. I en tempererad fuktig region rinner en betydande andel av nederbörden
  av (källa saknas).
- Transpirationen per producerad massa är 95 mm mot 60 g/m², alltså omkring
  1 600 kg vatten per kg tillväxt, eftersom fröets kol också kostar vatten
  (0270).

#### 7.1b P2: vattnet i millimeter — *Byggt i 0275* (30 november)

**Mål:** markvatten, nederbörd, avdunstning, avrinning och transpiration i mm,
och sjöar och fåror i volym och djup mot en terräng i meter, med konstanter
som har enhet och källa. Vattnets pris för växterna står kvar som det är, men
uttryckt i kg vatten per kg torrsubstans (1 178). Det ändras i P3.

1. **Mätning** (ingen kod): vattenbudgeten i dag per land och år, alltså
   nederbörd, avdunstning från mark och sjö, transpiration, avrinning till
   havet och magasin, samt sjöarnas utbredning och fårornas andel. Det är
   referensen för steg 3.
2. **Konstanterna med källa:**
   - nederbörden som scenarioparameter i mm per år, med förval ur CRU för
     läget. Den rumsliga delen är orografin som i dag, och årstiden är
     temperaturberoendet som i dag. `klimat.py` avstår från att härleda
     nederbörden, eftersom läget bara förklarar 26 % (0266-mätningen);
   - markens kapacitet som TAW, 150 mm (FAO-56);
   - den potentiella avdunstningen omräknad till mm per månad med skalan ur
     nederbörden, 113 mm per månad (ett provisorium till P3);
   - basflödet och återinfiltrationen omräknade;
   - sjöarnas och fårornas konstanter (`channel_k`, `submerged_threshold`,
     `lake_evap_mult`) prövas mot mätningen i steg 1.
3. **Bygget:** markvattnet i mm i `hydro.soil_pass`, och omvandlingen till
   terrängens enhet (10 000 mm) där vattnet går in i sjöar och fåror.
   Växternas uttag i kg vatten per kg torrsubstans. Ändringen ändrar
   dynamiken, eftersom sjöarna och fårorna ändras och kapaciteten ökar 2,5
   gånger. Den mäts kort med två frön, 50–100 år från jämviktsstarten, mot
   steg 1.

**Förutsägelse:** med 2,5 gånger större kapacitet buffrar marken mellan regnen,
och vattnet binder något färre plantor. Produktionen ändras lite, eftersom
priset (1 178 kg/kg) står kvar. Sjöarna krymper eller fylls långsammare.

**Steget efter, P3**, se `docs/vaxternas-livscykel.md` 10.6 steg 3: priset blir
`ET₀ · 1000 / WP*`, och den potentiella avdunstningen blir ET₀.

**Mätt efter 0275** (`runs/p275`, `f6-256-utan-fauna-jamvikt`, två frön, 100
år, sonden från steg 1, mot `runs/p2-budget`). Medel för år 90–100, mm per år
och landcell:

```
                          före 0275     0275
nederbörd                   536          529
avdunstning från marken     434 (81 %)   373 (71 %)
transpiration                95 (18 %)   153 (29 %)
avdunstning från sjöar        5            3
avrinning till havet          2,3          0
fåror (celler)              302            0
sjöceller med vatten      1 278        2 265 av 2 417
```

Floran år 90–100: produktionen 58 → 87–88 g/m² och år, stående massa 94 →
150–151 g/m², plantor 406 → 349–364 tusen, vattenbundna 0,93 → 0,73,
ljusbundna 0,01 → 0,04 och rotandel 0,708 → 0,697.

- **Bufferten gör skillnad.** Med 150 mm kapacitet sparar marken regnet mellan
  skurarna, och växterna hinner ta mer innan avdunstningen tar det.
  Förutsägelsen ("produktionen ändras lite") var fel: kapaciteten bar mer än
  priset.
- **Vattendragen försvann.** Marken mättas nästan aldrig, och avrinningen och
  fårorna är noll. Det är orimligt för en fuktig region, och orsaken är
  markavdunstningen ur hela rotzonen (7.1a), som P3 rättar med ytans torka
  (TEW).
- **Sjöarna** står fullare, men det är en transient. Volymerna är nu i
  verkliga mm mot terrängen och omkring hundra gånger större mot inflödet, så
  de töms mycket långsamt från sin fulla start.
- Nederbörden blev 529 mm mot målet 551. Sjöcellerna räknas i orografins
  medel men tar inget regn i markpasset (en skillnad på 4 %).
- Jämviktsstarten varnar: markvattnet utan växter ligger nu över träningens
  intervall, och skattningen klämmer. P1 tränas om efter P3.

### 7.2 Berggrund och jordlager

Varje landcell får ett **jorddjup `h`** i meter, ovanpå en berggrund.
Jorden bildas ur berget i en takt som avtar med djupet och förs bort längs
sluttningen:

```
jordbildning      P(h) = P₀ · exp(−h / h₀)          Heimsath m.fl. 1997
                  P₀ ~ 0,05–0,5 mm/år, h₀ ~ 0,5 m
bortförsel        krypning, flödet q = K · lutning,
                  nettoförlust = K · konvexitet      K ~ 0,001–0,01 m²/år
jämvikt           P(h*) = K · konvexitet
                  h* = h₀ · ln(P₀ / (K · konvexitet))   på konvex mark
```

Jämviktsdjupet räknas **en gång när världen skapas**, som vittringsvikten
räknas i dag, och är startvärdet för det mineraliska lagret. Därefter ändras
jorden på biologisk tidsskala enligt inriktningen ovan; höjden och
`flow_order` rörs inte. På konvexa ryggar blir jorden
tunn, på plana ytor medeldjup och i konkava svackor tjock.

**Öppet:** i konkava celler är nettot en deposition och jämvikten saknas. Där
behöver djupet ett tak ur något annat — ackumulerad tillförsel från
uppströmsarean, eller en övre gräns i meter. Det avgörs med fältet framför
sig.

### 7.3 Vattnet blir jordens

```
växttillgänglig kapacitet   W_max = min(h, rotdjup) · θ     θ ~ 0,10–0,20 m³/m³
                                                             (textur)
nederbörd                   mm/mån ur klimatet på världens position
potentiell avdunstning      mm/mån ur temperaturen (Thornthwaite eller
                            Hargreaves), inte en fri konstant
transpiration               tillväxt · vattenåtgång, 300–500 kg/kg
```

`soil_capacity` och `et_max` utgår och ersätts av storheter med enhet. En
tunn jord på en rygg rymmer 20–40 mm och torkar ut på en vecka utan regn; en
djup jord i en svacka rymmer 150–300 mm.

### 7.4 Vittringen blir jordbildningen

Vittringen är samma process som bildar jorden: berget bryts ned och frigör
sina mineraler. Tillförseln per cell blir

```
vittring = P(h) · ρ_berg · c_näring          ρ_berg ≈ 2 650 kg/m³
```

där `c_näring` är moderbergartens halt. Det ersätter lutningsexponenten med en
mekanism, och ger avvägningen utan att den kodas: **tunn jord är färsk och
näringsrik men torr; djup jord håller vatten men är utlakad.**

Storleksordningen talar för att det går ihop: `P₀ = 0,1 mm/år` över 100 m² är
26 kg berg per år. Vid en promille fosfor är det 26 g per cell och år, mot
dagens `nutrient_input · bördighet` på 2–3 g. **Öppet:** vilket ämne
modellens "näring" föreställer. Kvävet vittrar inte — det fixeras biologiskt —
och då blir vittringen fel källa för just det ämnet.

### 7.5 Humus

Den långsamma markpool `docs/vaxternas-livscykel.md` efterlyser: en andel av
den nedbrutna förnan stabiliseras som humus, med omsättning på decennier till
sekler. Humusen håller näring mot urlakning och vatten i marken. Den ger
platsen ett minne som är längre än förnans arton månader, och den byggs upp där
det växt länge. **Öppet:** om humusen ska finnas i första steget eller vänta tills
jorddjupet är mätt.

### 7.6 Vad växterna ska läsa

Utan en läsare är fältet write-only-yta. Minst:

- **Rotdjupet** blir en egenskap med kostnad; det avgör hur mycket av
  jordens vatten plantan når. En djuprotad planta vinner i djup jord och
  slösar i tunn.
  Beslutat 8 december (floran 10.12, "Modellen"; markens sida i 4, "Två
  lager i rotzonen"): rotdjupet ur skottets höjd med djupväxt för unga
  plantor, inte som ärftlig egenskap. Kostnaden för ett ärftligt djup
  saknar tal, eftersom ingen källa ger djupet per kg rot.
- **Upptaget** läser den lösta näringen som i dag, men tillförseln kommer ur
  jordens vittring och humus.

Två avvägningar ska stå i dokumentet innan något byggs, eftersom en axel utan
något att svara på förblir död (`docs/arkiv/statusanalys-vaxtcykeln.md`):
rot mot skott svarar mot vatten mot ljus, och rotdjup mot jorddjup.

### 7.7 Ordning

1. **Mät fältet innan det byggs.** Räkna `h*` offline för `f6-256` och några
   frön: fördelning, andel konkava celler, autokorrelation. Kravet (b) ovan
   prövas här — varierar djupet grövre än fröspridningen?
2. **Enheterna** för vattnet, utan ny mekanism: samma hydrologi räknad i mm,
   med bitprov där det går och en egen körning där nivåerna flyttas.
3. **Jorddjupet** som statiskt fält med vattenkapaciteten som läsare.
4. **Vittringen ur jordbildningen**, ersätter `weathering_slope_exp`.
5. **Rotdjupet** som växtegenskap.
6. **Humus**, om mätningarna efter 3–5 visar att platsens minne behövs.

En ändring per commit, och varje dynamikändring med fem frön.

### 7.8 Jämviktsdjupet räknat offline — *Mätt* (28 november)

Steg 1 i 7.7. `runs/markdjup/hstjarna.py` och `hstjarna_utjamnad.py`,
`f6-256`, terrängfrö 1–5. Ingen simulering. Konvexiteten är `κ = −` hexlaplacianen
av höjden i meter. Svept: `P0` 0,05–0,5 mm/år, `K` 0,001–0,01 m²/år,
`h0 = 0,5` m.

```
landets relief             20–29 m (scenariot och KRONIKA anger 53 m, troligen med havsbotten)
κ på land p10/p50/p90      ±2,4–6,9e-3 per meter, median nära noll
konkav eller nästan plan   49 % av landet (41–44 % efter utjämning med σ 5 celler)
h* på konvex mark p50      0,7–3,0 m beroende på P0 och K; p10–p90-spannet ~1,3 m överallt
berg i dagen               0–18 %, bara vid P0 = 0,05 och K = 0,01
autokorrelation h*         0,32 / −0,15 / 0,05 / −0,01 / 0,00 vid 1/2/4/8/16 celler
  med κ på utjämnad yta    σ 2,6 celler: 0,90 / 0,74 / 0,41 / 0,10 / 0,05
fröspridningen (kärnan)    planta på 1 kg, frö 0,157 kg: median 0,28, p90 1,6 celler
                           vuxen 23 kg, frö 0,007 kg: median 1,35, p90 7,5 celler
```

**Krav (b) faller med Heimsaths form på den här terrängen.** Konvexiteten
byter tecken varannan cell, så djupet gör det också. Mönstret är finare än
fröspridningen och korrelerar negativt redan två celler bort. Grövre mönster
uppstår bara om `κ` räknas på en utjämnad yta, alltså över sluttningens längd
i stället för cellens. Det vore ett nytt modellval, och skalan saknar
motivering.

**Halva landet saknar jämvikt.** Taket för konkava celler (7.2, öppet) är
alltså inte en detalj, eftersom det sätter djupet för hälften av världen.

**Vattenkapaciteten skulle knappt skilja mellan platser.** Med så små `κ`
blir `h*` 1–4 m på nästan all konvex mark, djupare än ett rotdjup på 0,3–1 m,
och `W_max = min(h, rotdjup) · θ` mättas därför vid rotdjupet överallt. `h*`
beror dessutom bara logaritmiskt på `κ`: tio gånger större `κ` ger 1,15 m
grundare jord.

**Följd för 7.7:** steg 3–5 kan inte byggas som de står. Platsen behöver en
grovkornig egenskap ur något annat än cellens krökning. Kandidater som inte
prövats:
- uppströmsarean, som redan finns i dräneringsnätet;
- avståndet till fåran;
- en berggrund med egna fläckar, alltså ett modersmaterial med en rumslig
  skala som sätts i scenariot.

Valet är användarens.

**Förbehåll:** sjöar räknas som land om höjden är ≥ 0. Utjämningen är n
medelvärdessteg över cellen och dess sex grannar, och σ är ungefärlig. Talen
för fröspridningen är räknade ur kärnan för en typisk planta, inte avlästa ur
en körning.

---

### 7.9 Kvävets källa och förråd — *Mätt* och *Förslag* (29 november)

Efter steg 6 (`docs/vaxternas-livscykel.md` 10.2a–b) producerar floran
omkring 25 g/m² och år, en tiondel av en gräsmark, och näringen håller den
där. Det här avsnittet mäter varför och skissar vad som saknas. Ingen kod är
ändrad.

**Budgeten efter 0268.** `f6-256-utan-fauna`, frö 1, 300 månader med
dygnstick, med sonden `runs/kvave/probe_budget.py`. Det är sonden från
`runs/flora-urlakning`, med ticken per månad satt till dygnstickets. Värdena
gäller månad 288–300, land, kg per månad:

```
vittring   mineralisering   urlakning in / ut   diffusion   förnans transport   växterna
  11,9          172,5          136,0 / −118,8       −5,0           −24,2          −197,8
```

Förråd och flöden för hela världen, sista året:

```
fri näring            818 kg
i floran            2 990 kg
i förnan            3 604 kg
summa               7 412 kg    = 1,4 g/m² land
tillförsel            135 kg/år  = 0,027 g/m² och år (vittringen)
förlust               141 kg/år  (förna till havet 82, löst 38, nutrient_loss_frac 22)
växternas upptag    2 374 kg/år  = 0,45 g/m² och år
```

- **Kvävets uppehållstid är 53 år** (förrådet delat med tillförseln). En atom
  går omkring 17 varv genom växterna innan den lämnar systemet.
- **Systemet står i jämvikt**, med tillförsel lika med förlust. Förrådet är
  alltså det tillförseln och uppehållstiden ger.

**Vad en gräsmark behöver.** Med modellens kvävehalt i produktionen (1,5 %,
10.2a) kräver Scurlocks medel för fuktig gräsmark, 508 g/m² och år ovan jord
(`refs/scurlock-2002.pdf`), 7,6 g kväve per m² och år bara ovan jord. Med
rötterna, alltså total produktion på 700–2 000 g/m², blir det 10–30 g. Det
är 20–60 gånger modellens upptag.

**Vad en verklig mark har.** Booth m.fl. 2005 (`refs/booth-2005.pdf`):

- Gräsmarkernas mineraljord har i medel 3,9 g kväve per kg jord och 45 g kol
  per kg, alltså C:N 12,4 (s. 147).
- Den grova mineraliseringen följer markens kväve,
  `log min = 0,852 · log N + 1,076`, med min i mg N per kg jord och dygn och N i
  g per kg (tabell 3). Vid 3,9 g/kg blir det 38 mg per kg och dygn, en procent
  av markens kväve per dygn. Omkring tre fjärdedelar tas genast upp igen av
  mikroberna (`log assim = 1,02 · log min − 0,153`, tabell 3). Det växterna
  får ligger mellan netto- och bruttotakten (s. 151).
- Med en matjord på 0,15 m och en skrymdensitet på 1,2 ton per m³ blir
  3,9 g/kg omkring 700 g kväve per m². Djupet och densiteten saknar källa.
  Det är 500 gånger modellens förråd.

**Två saker saknas, inte en:**

1. **Källan.** Kvävet vittrar inte (7.4). Det kommer ur atmosfären genom
   nedfall och biologisk fixering:
   - **Nedfallet** var förindustriellt 50–100 mg N per m² och år i avlägsna
     landområden. I början av 1990-talet fick stora delar av Europa över 750
     (Galloway m.fl. 2004, `refs/galloway-2004.pdf`, s. 172–173).
   - **Fixeringen** i tempererad gräsmark är 0,23–0,31 g N per m² och år.
     Den är mest icke-symbiotisk, från fritt levande bakterier och
     cyanobakterier, omkring 0,22. Baljväxternas symbiotiska fixering bidrar
     bara med 0,02–0,09 (Cleveland m.fl. 1999, `refs/cleveland-1999.pdf`,
     tabell 5b och s. 632). Fixeringen följer ekosystemets avdunstning:
     ungefär `0,234 · ET − 0,17` kg N per hektar och år, med ET i cm per år
     och R² 0,63 (figur 1 på s. 639, avläst ur legenden).
   - **Sammanlagt** ger det 0,3–0,4 g N per m² och år i en förindustriell
     tempererad gräsmark, mot modellens 0,027 från vittringen. Tillförseln är
     alltså 10–15 gånger för liten.
2. **Förrådet.** Utan humus (7.5) är förnan, med sina 18 månader, det enda
   markförrådet. Markens organiska material omsätts på år till decennier i
   ytjorden och på 1 000–10 000 år på djupet. Beständigheten är en egenskap
   hos ekosystemet, framför allt mineralytornas skydd, inte hos molekylerna
   (Schmidt m.fl. 2011, `refs/schmidt-2011.pdf`, figur 1 och texten). Humus
   ökar uppehållstiden men tillför inget.

**Räkningen.** Förrådet i jämvikt är tillförseln gånger uppehållstiden. Med
dagens uppehållstid på 53 år och 10–15 gånger större tillförsel blir förrådet
14–21 g/m², och upptaget, med samma 17 varv, 4,5–7 g/m² och år. Det är nära
de 7,6 som Scurlocks fuktiga gräsmark kräver ovan jord. Kvävets källa kan
alltså ensam ta floran större delen av vägen. Två förbehåll: förlusterna är
inte nödvändigtvis proportionella mot förrådet, och insvängningen tar lika
lång tid som uppehållstiden, alltså omkring 50 år eller 640 månader.

**Alternativ, för användarens beslut:**

- **A. Bara humus** (7.5). Det förlänger uppehållstiden men räcker inte
  ensamt med dagens tillförsel.
- **B. Kvävets tillförsel ur luften.** Nedfall och icke-symbiotisk fixering
  som tillförsel per ytenhet, i g N per m² och år, med 0,3 som värde ur
  källorna ovan. Formen är ett randvillkor i scenariot på samma sätt som
  latituden, som bärs av världens pass bredvid vittringen. När vattnet fått
  enheter (7.1) kan fixeringen följa avdunstningen enligt Clevelands samband.
  Vittringen av "näring" är fel källa för kväve och kan sedan tas bort i en
  egen ändring.
- **C. B först, A sedan.** Humusen tas när platsens minne och kvarhållningen
  behövs (7.7 punkt 6).
- **Senare: symbiotisk fixering som växtegenskap**, med en kostnad i kol på
  2,5–4 g C per g N (källa ska letas fram). Den är liten i gräsmark enligt
  Cleveland, men den är en verklig strategiaxel för floran.

**Förslag: C.** Förutsägelser att mäta när B är byggt:

- Förrådet stiger mot 14–21 g/m² med en tidsskala på omkring 50 år.
- Upptaget når 4,5–7 g/m² och år, och produktionen 300–450 g/m² och år.
- Ljuset börjar binda och produktionen får en årstid.
- Vattnet blir en gräns, där `water_per_kg` saknar enhet.

**Startförrådet** (princip 3 i 5): 50 år är längre än en körning. Antingen
sätts det startförråd som tillförseln och förlusterna ger, eller så körs
floran in i snabbare tid. Det är ett eget beslut.

**Byggt i 0269** (användarens beslut 29 november: B, med jämvikten som
startförråd). `WorldParams.kvave_ur_luften = 0,3` g N per m² och år, lagd
som löst näring på varje cell som inte är hav, i `nutrient_input_pass`.
Startförrådet (`nutrient_init`, `detritus_init`) skalas med
`Scenario.jamviktsfaktor`, den totala tillförseln delad med vittringen: 11,9
för f6-256, under antagandet att jämvikten är linjär i tillförseln.

**Mätt (`runs/p269`, `f6-256-utan-fauna`, fem frön, 300 månader).**

- **Startförrådet låg inte i jämvikt.** Sådden lade ut 714 g/m², som vattnet
  inte bär. Massan föll till 275 g/m² på 24 månader och till 120 vid månad
  200. Linjäriteten håller inte när en annan resurs tar över.
- **Vattnet är den nya gränsen,** som förutsagt. 65 % av plantorna är
  vattenbundna vid månad 240–300 (27 % före), och 10 % ljusbundna.
- **Produktionen är 62 g/m² och år** (25 före), och den stående massan 122
  g/m² (47). Det är 2,5 gånger mer, men en fjärdedel av räkningens 300–450,
  eftersom vattnet binder först.
- **Kvävet samlas löst i marken.** Den fria näringen är 87 000 kg (800 före),
  alltså 17 g/m², eftersom de vattenbundna växterna inte kan ta upp den.
  Förlusten, 3 200 kg per år, mest löst, är dubbelt så stor som tillförseln på
  1 700, och förrådet sjunker långsamt: 21,3 g/m² vid månad 200 och 20,5 vid
  månad 250. En verklig mark håller den mineraliska kvävepoolen liten,
  eftersom mikroberna och humusen binder den (Booth 2005: tre fjärdedelar av
  det mineraliserade tas genast upp igen). Det talar för humusen (A) som nästa
  steg för kvävet.
- **Produktionen har fortfarande ingen årstid.** Den är högst kring
  vårdagjämningen och vintern och lägst på sommaren, som en vattengräns ger.

**Med fauna** (`runs/p269-fauna`, fem frön, 150 månader): tre frön dör ut
tidigt, vid månad 61–84, och två boomar till taket på 8 192 djur. Orsaken är
inte undersökt (KRONIKA 0269).

**Nästa gräns är vattnet,** och den kan inte rättas med en källa förrän
vattnet har enheter (7.1). `water_per_kg` är kalibrerad mot det ljustak som
föll i 0267.

**Källor som saknas:** fixeringens kostnad i kol för den framtida
växtegenskapen, och skrymdensitet och matjordens djup, som bara behövs för att
räkna om Booths halter till förråd per m².

**Kopplingar:** `water_per_kg` är kalibrerad mot det ljustak som föll i 0267.
När kvävet inte längre binder blir vattnet nästa gräns, och den kalibreringen
måste då ersättas med enheter (7.1).

### 7.10 Förnans kväveförråd och stökiometrin — steg 1–3 *Byggda i 0289–0292*, steg 4 *Förslag* (1 december, P4)

*Användarens beslut 1 december: skissa förnans eget kväveförråd. Underlaget
är granskningens H7–H11 (`rapporter/2026-11-30-heuristik-granskning.md`
3.4).*

**Problemet.** Förnans och kadavrens kväve är i dag implicit: `massa ·
näringshalt(strukturandel)`, med de två halterna `NUTRIENT_PER_KG_LABILE`
(1/30) och `NUTRIENT_PER_KG_STRUCT` (1/500). Det får tre följder:

1. Strukturandelen bär två saker samtidigt: hur fort materialet bryts ned
   (lignin) och hur mycket kväve det har. Faunans exkrement räknar fram en
   strukturandel för att få rätt kväve (`agent.py`, `s_out`), och det ändrar
   också nedbrytningstakten.
2. Kväve kan inte lämna vävnaden utan massa. Bladens återtagning före
   förnafall (62 % i medel, gräs 75 %; Vergutz m.fl. 2012) går därför inte
   att bygga.
3. Växter och djur delar halt. Bladen har omkring 2 % kväve (Vergutz tabell
   2), fina rötter 1,1 % (Gordon & Jackson 2000) och djur omkring 8 %
   (insekter C:N ~6, Elser m.fl. 2000). Modellen ger allt labilt 3,3 %.

**Förslaget, i fyra steg, ett per commit:**

1. **Förnans kväve som eget fält** (bokföring). `World.detritus_n` och
   `World.carcass_n`, kg kväve per cell, skrivs av alla som lägger förna
   (förnafall, död, fröer som inte etablerar sig, exkrement, kadaver) och läses
   av nedbrytningen, sedimentet och invariantsviten. Strukturfraktionens
   kväve hålls fast per kg, som CENTURY:s strukturpool med fast C:N, och det
   labila bär resten: `N_lab = N − struktur · N_STRUCT`. Nedbrytningen
   frisätter `d_str · N_STRUCT + d_lab · N_lab / lab`. Så länge alla skrivare
   lägger in `massa · näringshalt(s)` är utfallet detsamma som i dag. Målet
   är bitidentitet, eller en skillnad på avrundningsnivå som redovisas.
2. **Stökiometrin per vävnad och organism.** Halterna för blad, rötter och
   djur var för sig (Vergutz, Gordon & Jackson, Elser), och strukturens 0,2 %
   (utan källa, märkt). Faunans exkrement skrivs med sitt verkliga kväve, och
   strukturandelen lämnas åt ligninet. Kväveåtertagning vid bladens
   förnafall går till reserven, men inte vid rötternas (Gordon & Jackson:
   levande och döda fina rötter har samma halt).
3. **Nedbrytningens klimat.** `k = k_ref · f(T) · f(W)` med Lloyd & Taylors
   temperaturkurva (ekv. 11, `refs/lloyd-1994.pdf`) normerad till 10 °C, och
   en fuktfunktion av markvattnets andel av TAW ur Sierra m.fl. 2015 (tabell
   2, `refs/sierra-2015.pdf`). `k_ref` = 0,077 per månad står kvar och märks
   som okällad. Nedbrytningen får årstid och torka.
4. **Humus och immobilisering** (7.5): en långsam pool med omsättning på år
   till decennier (Schmidt 2011), och mikrobernas upptag av fritt kväve när
   förnan är kvävefattig (Booth 2005). Andelen som humifieras saknar källa
   (Parton 1987 gick inte att hämta). Steget skissas för sig när källan finns.

**Sedimentet och urlakningen** (H10–H11) följer efter. De flyttar förnans
kväve med massan per fraktion och påverkar inte förrådets form.

**Förväntat:**
- Steg 1 ändrar ingenting.
- Steg 2 sänker kostnaden per kg vävnad och behåller mer kväve i plantorna,
  så floran blir tätare där kvävet binder. Förnan blir kvävefattigare, så
  nedbrytningen frisätter mindre per kg.
- Steg 3 flyttar mineraliseringen till sommaren.

**Ägare:** världen äger förnans och kadavrens fält. Floran och faunan
lägger in genom `excrete_cells`, `excrete_at` och `add_carcass`, som får ett
kväveargument.

### 7.11 Jordarten per cell: tabellen och kartan — strukturen *Byggd i 0494*, kurvan *Byggd i 0495*, groningens summor *Byggda i 0501* (7 december)

Användaren 7 december: världen ska kunna täckas av olika slags jord, även om
modellen i dag bara har en. Jordarten behövs nu för att räkna groningens
vattenpotential (floran 10.13 del 3). Avsnittet är strukturen för det som
7.3 tecknar.

**Fältet och tabellen.**
- **`jord_id`** är en uint8 per cell. Den enda som skriver den är världens
  uppstart. Senare kan jorddjupet (7.2) eller terrängen ta över som den
  enda skrivaren. Fältet ändras inte under körningen.
- **`JORDAR`** är en liten tabell med en rad per jordart:
  - van Genuchtens α, n, θs och θr, retentionskurvan
    `Se = [1 + (α|ψ|)^n]^(−m)` med m = 1 − 1/n (Assouline & Or 2014,
    `refs/assouline-2014.pdf`, tabell 1, s. 4789: 23 jordar);
  - rotdjupet Zr och ytskiktets djup Ze;
  - det lättavdunstade REW per textur (`allen-1998.pdf` tabell 19).
- **Härlett per jordart vid uppstart**, inget av det är tillstånd:
  - fältkapaciteten `|ψFC| = (1/α) · ((n−1)/n)^((1−2n)/n)` och θFC
    (Assouline & Or ekv. 2–3);
  - vissningsgränsen θWP vid 15 atmosfärer (Richards 1954, s. 22–23);
  - `TAW = 1000 · (θFC − θWP) · Zr` (FAO ekv. 82);
  - `TEW = 1000 · (θFC − 0,5 · θWP) · Ze` (FAO ekv. 73);
  - en uppslagstabell från ytans uttorkning D till Ψ, med omkring 32
    punkter och linjär interpolation. Den ger samma bitar i Python och
    numba och kostar mindre än potensen i kurvan.
- **Markpasset** slår upp i tabeller per jordart med `jord_id`: `taw`,
  `tew`, `rew` och `1/(tew − rew)`. De ersätter skalärerna
  `soil_capacity`, `ytans_tew_mm` och `ytans_rew_mm`.
  - Inversen är förräknad i tabellen. Med skalärer lyfte fastmath ut den
    ur loopen och multiplicerade med den. Räknad i kärnan viker LLVM ihop
    `x · (1/y)` till `x / y`, också utan flaggan `arcp`, och då flyttade
    sig sista biten i oppen6 från tick 72 (0494).
  - Kartan kostar en byte per cell i markpasset.
- **`taw_mm` per cell** läses av ruttningens återinfiltration.
- **Fyra läsare byter** till cellens TAW:
  - nedbrytarnas fuktfunktion (`world.py`, markvattnets andel);
  - växternas vattenstress (`population.py`, `uttomning_p · TAW`);
  - rapporten (`run_headless.py`);
  - bilden (`viewframe.py`).
- **Scenariofilen:** `varld.mark.jordar` (tabellen eller ett namn ur den)
  och `varld.mark.jordkarta`. Första versionen har bara `enhetlig`.
  Kartor ur jorddjupet, terrängen eller geologin (7.2, P7) är en senare
  fråga, som hänger på beslutet om jordmodellens form efter Heimsath.

**Dagens jord.** Två av Assoulines 23 jordar stämmer med modellens hinke
(150 mm) och ytskikt (19 mm):

| jord | ψFC | TAW, 1 m rötter | TEW, Ze = 0,10 m |
|---|---|---|---|
| Gilat sandy loam (α = 0,0115 cm⁻¹, n = 1,50, θs = 0,44, θr = 0,02) | −37 kPa | 163 mm | 18,9 mm |
| Columbia silt (α = 0,0176, n = 1,34, θs = 0,40, θr = 0) | −31 kPa | 158 mm | 18,8 mm |

Båda talparen ligger inom FAO:s intervall för sandy loam och loam (tabell
19: TAW 110–180 mm/m, TEW 15–22 mm). Columbia silt ligger däremot utanför
FAO:s intervall för silt (TEW 22–26 mm), så Gilat är det konsekventa
valet.

**Första steget är byggt och bitlikt (0494).** `jordar.py` har en enda
jordart, `dagens`. Dess tal är 150, 19 och 9 mm och kommer ur
`WorldParams`, som förut: de är kalibrerade mot dagens hink, inte
härledda. Kartan är enhetlig, och scenariofilen har ännu ingen nyckel för
jorden, eftersom det bara finns ett värde att välja.

**Kurvan (0495).** `jordar.VanGenuchten` räknar θ(ψ), ψ(θ), fältkapaciteten
(Assouline & Or ekv. 2) och Ψ för ytskiktet och rotzonen. Den stämmer med
Assoulines tabell 2 inom 0,8 %, skillnaden kommer ur avrundningen av α.
`dagens` bär kurvan `GILAT`. Att härleda talen ur kurvan i stället (TEW
18,9, och TAW 150 vid Zr = 0,92 m) är en egen dynamikändring.

**Groningens summor, världens fält (0501).** Groningen är kurvans första
läsare i simuleringen. Ytans Ψ slås upp i en förräknad tabell per jordart
över D/TEW (`jordar.ytans_psi_tabell`, 257 punkter; −0,04 MPa vid
fältkapacitet, −0,15 vid halva TEW, −46 vid full TEW). I varje världspass,
en gång per dygn med förvalet `takt_varld_dygn` = 1 och Δt ett dygn
(rättat 8 december; här stod "varje timme"), lägger markpassets kärna `hydro.groningens_summor` till två fält som världen äger
och ensam skriver:
- `World.groning_summa[k, c]` += (Ψ_yta − ψ_k)(T − Tb) · Δt för tolv
  trösklar ψ_k (−0,1 till −2,85 MPa) när Ψ_yta > ψ_k och T > Tb = 6 °C;
- `World.mognad_summa[c]` += (T − T_L) · Δt över T_L = 10 °C.

T är luftens temperatur med cellens förskjutning. En cell i hav eller
under sjöns yta får ingen progress, bara mognad (0502).

Samma kärna summerar blomningens två fält sedan 0505, `World.blom_a` och
`World.blom_b`: graddygn dagtid över 3 °C, och samma vägt med dagslängdens
brutna linje mellan 10 och 14 timmar (Wilczek m.fl. 2009; floran 4.2).
Dagslängden kommer ur latituden och datumet (`World.dagslangd_h`). Summorna nollställs aldrig; fröbanken läser skillnaden mot sina egna
förra värden (floran 4).

**Vad som inte görs nu:**
- genomsläppligheten Ks per jordart för perkolationen och avrinningen;
- Ψ i rotzonen för växternas stress. Den följer FAO:s linjära gräns, och
  den rörs inte här.

## 8. Låsta beslut — *Beslutat*

1. **Jämviktslösning, inte transient.** Det explicita schemat är orakel, inte
   produktionsväg.
2. **Terrängen och allt som bara beror på den är statiskt** och räknas en
   gång. Det gäller också ett jorddjup: ingen erosion under körningen.
3. **Havet och randen är basnivån.** Havsnivån är absolut, och havet ligger
   där fältet går under den och hänger ihop med randen (2.1, beslutat 3
   december; ersätter bassängen). Det som når havet är begravt, och det som
   når randen lämnar regionen och bokförs.
4. **Höjdgradienten följer jordens lapse rate** och får verkan genom relief,
   inte genom ett större tal.
5. **Varje nytt fält har en läsare i samma patchserie.**

## 9. Vad som inte görs

- **Erosion och geomorfologi under körningen.** Gör `flow_order` dynamisk.
- **Transienta översvämningar.** Följer av beslut 1.
- **Uppströms inflöde från ett omland.** Verkligt fel — en region kan inte ha
  en flod större än sin egen nederbörd — men det hör till omlandet
  (`docs/varldens-skala.md` 6). Terrängfältet över planet (2.1) gör det
  beräkningsbart.
- **Kalluftsdränering och sluttningsriktning.** Verkliga på den här skalan,
  men egna mekanismer som väntar tills platsen äger något annat först.

## 10. Mätpunkter

| mätpunkt | målvärde | status |
|---|---|---|
| `flow_order` täcker alla celler, inga cykler | hård invariant | håller |
| vattenbalans över 10 000 tick | drift < 1e-6 relativt | håller, ~1e-14 |
| hydro-passets kostnad vid 65 536 celler | < 2 ms/tick | 0,65 ms (0204) |
| vattnets storheter har enhet och källa | alla | **nej** |
| biomassa mot en platsbunden egenskap | tydligt samband, ρ > 0,3 | **nej**, ρ ≈ −0,1 till −0,16 |
| autokorrelation hos florans begränsande villkor | längre än fröspridningen | **nej**, 1–2 celler |
| växtegenskaper skiljer sig mellan platser | skild fördelning mellan ytterkvintiler | **nej**, rotandel 0,632–0,639 |
| fält utan läsare | inga | håller (`flood_tolerance` borttaget i 0472) |
