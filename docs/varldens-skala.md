# Världen: skala, tid och rand

*Reviderad 25 september 2026; randen och planeten 3 december; skalan 4 december. **Det här dokumentet är
den gällande sanningen om världen som ram:** cellens storlek och längdenheten, tidssteget och
årstiden, världens position på planeten, världsfältens kadensklasser, randen
och förslaget om ett omland. Där ett annat dokument säger något annat gäller
det här. Terrängen, jorden, vattnet och näringens fysiska väg ägs av
`docs/geologin-och-vattnet.md`; scenariofilens form och vad som gör en
körning ogiltig ägs av `docs/scenariers-anatomi.md`.*

*Varje avsnitt bär sin status:*

- **Byggt** — beskriver koden som den är, med fil och parameter.
- **Mätt** — uppmätt utfall, med körning och commit.
- **Beslutat** — låst inriktning som inte öppnas under implementationen.
- **Förslag** — ännu inte beslutat; användaren avgör formen och de förankrade
  konstanterna innan något byggs.
- **Falsifierat** — prövat och förkastat; ska inte prövas om.

*Ersätter: den ursprungliga versionen av det här dokumentet (augusti 2026),
`docs/arkiv/varldens-kadensmodell.md` (juli 2026, underlag för Steg 3) och
`docs/arkiv/regionen-och-omlandet.md` (augusti 2026, 7016–7017). De ligger i
`docs/arkiv/`; det som fortfarande gäller står här.*

---

## 1. Skalan — *Beslutat*, *Byggt*

**En cell har arean 100 m². Längdenheten är 10 meter, och avståndet mellan två
cellcentrum är 10,746 meter.**

Höjd, vattendjup och vågrätt avstånd delar enheten sedan 7011
(`phenotype.LENGTH_UNIT_M = 10`). Arean är det runda talet och
centrumavståndet dess följd, `d = sqrt(2A/sqrt(3))`, eftersom arean är vad
ekologin räknar med: biomassa, näring och ljus per cell.

**Arealogiken är aren** (användarens beslut, bekräftat 30 november): en cell är
en ar, 100 m², och allt som räknas per yta skalar med den. Tusen celler är tio
hektar. Cellstorleken behålls när världarna växer (`TODO.md` P8); skalningen
ska komma ur takterna och partitioneringen (2.3), parallellism och färre
slots, inte ur större celler.

*Byggt* i `grid.py`: cellarean är 1, `COL_SPACING = sqrt(2/sqrt(3)) = 1,0746`
och `ROW_SPACING = COL_SPACING · sqrt(3)/2 = 0,9306`. Djurens plats är
kontinuerlig (`x`, `y` i längdenheter), så rörelse och avstånd under en
cellbredd finns; det som är cellvis är fälten, floran per cell och
terrängens höjd.

### 1.1 Varför tio meter — *Mätt*

Skalan valdes i augusti ur tre oberoende mått i `f4-start20` vid tick 1 200:
florans biomassa per cell gav en cellsida på 2,6–26 m, faunans täthet 4,1–18 m
och faunans fart 1 250–6 250 m. De två första överlappar; farten var den
ensamma avvikaren, omkring tvåhundra gånger för låg, och den är löst sedan
0219 (2.2).

Läget 4 december, i `oppen6-256` (koden vid 0376):

```
storhet          nu                                        källa
flora            725 000 kg på 65 269 celler = 111 g/m²   frö 2, tick 300; rot och skott,
                 (start ur jämviktsskattningen 85 g/m²)     sjöarna inräknade i ytan
fauna, grundare  80 på 6,53 km² = 12/km²                   scenariot
fauna, bestånd   18–71 djur i medel, 3–11/km²              0376, frö 1–4, tick 100–400;
                 medelmassa omkring 0,4 kg                  hålls av randbandet (0371)
fauna, fart      riktad 1 200 cellbredder/mån = 0,4 km/dygn, agent.py `v_travel_ref` (0219)
                 bansträcka 4 340 = 1,4 km/dygn;
                 budgetens färdfart 1,09 · M^0,222 m/s      `phenotype.fardfart_m_min` (0374)
fauna, förflyttning 6–22 m per dygn, median per frö        0375–0376; djuren betar mest på
                                                           platsen (0374)
fauna, sikt      under 10 m i ängen, ropet 47 m            0375, 0376
```

**Jämförelserna saknar delvis källa.** Florans massa jämförs i
`docs/vaxternas-livscykel.md` 10.6a mot produktionen (Scurlock); den
stående massan för gräsmark, 100–400 g/m², som stod här tidigare, har ingen
källa i `refs/`. Djurens täthet jämfördes med "2 kg herbivor 10–100/km²",
också utan källa, och djuren väger nu omkring 0,4 kg i medel; en
jämförelse bör göras mot ett samband mellan täthet och kroppsmassa ur en
källa (till exempel Damuth 1981), som inte finns i `refs/`.

**Skalan står sig, men cellen är nu grövre än djurens värld.** Ingen storhet
kräver en annan cellstorlek. Men sikten i ängen når under 10 m (0375), och
ett djur förflyttar sig 6–22 m per dygn, alltså omkring en cellbredd. Med
timticken (2.3) blir steget omkring en meter. Det som avgör i djurens skala
— siktlinjen genom bladen, en buckla i terrängen, platsen där tuggan finns
— räknas därför per cell, medan djurens plats och rörelse är kontinuerliga.
Terrängen skymmer grövre än den verkliga av det skälet (0375).

### 1.2 Vad världen är — *Byggt*

Världen är en **öppen region**: en sexhörning av celler med radie `R`,
`3R(R + 1) + 1` celler, omgiven av en spökring och ett omland
(5.3; `varld.rand: oppen` och `varld.radie` i scenariot). Sexhörningen ligger i en
rektangulär array med utfyllnad utanför regionen. Den gamla torusen och
den platta världen ligger i `scenarios/arkiv/` (0367).

```
radie    celler       area         hörn–hörn × sida–sida   scenario
   36        3 997      0,40 km²     0,78 × 0,68 km        oppen6, oppen6-utan-fauna (rökprovet)
  147       65 269      6,53 km²     3,17 × 2,75 km        oppen6-256, oppen6-256-utan-fauna
  591    1 049 617    104,96 km²    12,7 × 11,0 km         oppen6-1024-utan-fauna
```

**Det är ett landskap, inte en kontinent**, och det gäller oavsett hårdvara.
Ekologiska körningar görs i dag vid högst `oppen6-256`: 137 ms per
dygnstick med 81 djur och 300 000 plantor (koden vid 0376,
`--pass-timing`, 2.3), varav floran 84 ms i medel och djuren 41. Den
större regionen är mätt utan fauna (9.1: 2,8–3,8 s per tick vid 1024² på
torusen, 0296); med fauna har modellen aldrig körts över `oppen6-256`.

---

## 2. Tiden — *Byggt*

`WorldParams.dt = DYGN = 1/30,436875` månad, ett dygn (0250); 30,4 tick per
månad. Före 0250 var det 0,02 månader, ungefär 14,6 timmar.

**Talet har ingen motivering.** `dt = 0,02` står redan i den första versionen
(`3be84bc`), då i sekunder. När tidsenheten byttes till månader (`38a0cb2`,
29 juli, serien 0049–0052) behölls talet, och en tick blev därmed 14,4 timmar
av en slump — sedan 14,6 med månadens längd 30,44 dygn. Ingen mätning eller
avvägning har valt det.
`year_len = 12` månader. Tidsenheten i allt — takter, loggintervall,
`--world-every`, `--pop-every` — är **månader**, inte tick.

`t = 0` är astronomisk vårdagjämning. Den termiska eftersläpningen gör att
startklimatet ligger under årsmedlet och stiger (7014), så sådden sker i sen
vinter.

`dt` sätts i scenariot (`varld.dt`, förval `world.DYGN` sedan 0255) och är den enda parameter som
ändrar innebörden av varje annan; se `docs/scenariers-anatomi.md`.

### 2.1 Tidsstegsinvarians — *Byggt*

Modellen har aldrig körts med annat `dt` i en körning som utvärderats, men flera
mekanismer är gjorda invarianta inför ett byte: betesytan följer bansträckan
gånger `dt` (0172), betningens intag skalar som `dt¹` i stället för `dt²` (0176),
och rotationsbruset skalar som `√dt` (`docs/arkiv/rorelsens-arkitektur.md`).
**Mätt i 0176:** med den gamla formen tog en halvering av tidssteget 27 % av
intaget. Ett kadensbyte hade svultit populationen utan att någon mekanism
ändrats — det är skälet att varje nytt pass ska prövas mot `dt`.

### 2.2 Faunans fart och ticken — *Byggt*

Augustidokumentets viktigaste öppna fråga var att faunans fart låg tvåhundra
gånger under det realistiska och att ett tak på omkring en cellbredd per tick
hindrade en höjning. **Den är löst i 0219**, på ett tredje sätt än de två
dokumentet såg:

- Marschfarten härleds biomekaniskt, `v = v_travel_ref · (M/2 kg)^0,2` med
  `v_travel_ref = 1 200` cellbredder per månad (`agent.py`), alltså 24
  cellbredder per tick vid full gas för ett djur på 2 kg. Energimodellens
  bansträcka är 4 340 cellbredder per månad.
- Sträckan **gås i delsteg** inom ticken, högst `kostnad_rackvidd / 2 = 3`
  cellbredder och högst åtta, och djuret stannar där vattnet blir djupare än
  det självt.
- **Mätt:** mediansteget är 2,06 cellbredder per tick och p90 10,6 (KRONIKA,
  öppen rad om parningsradien). Faunan överlever i `f6-256` för första gången
  efter 0219–0224.

Det som står kvar är att **beslutet fattas en gång per tick**: kursen omprövas
inte under ticken, bara fotfästet. Ett djur i p90 går hundra meter blint. Den
kvarvarande följden — ett par kan passera varandra inom en tick, parningsradien
3,0 mot p90-steget 10,6 — hör till `docs/design-regleringen.md`.

### 2.3 Kortare tick eller delad kadens — dygnsticket byggt i 0250; flera takter *Beslutat* 4 december

Två vägar har nämnts och ingen är vald. **Dygnstick** (`dt = 1/30,44 ≈
0,0329` månader) gör fjortontimmarsbeslutet till ett dygnsbeslut men
förändrar inte problemet med ändpunkterna; ett timtick ger fjorton gånger
körtiden.

**Tidsbudgeten ger dygnsticket ett skäl** (`docs/synens-axlar.md` §10b, 26
september). Med en tick på ett dygn är budgeten djurets dygn — sömn, bete,
färd och vila summerar till 24 timmar — och sömnen behöver inte tas som
dygnsandel av en tick som inte ligger i fas med dygnet. Körtiden per
simulerad månad sjunker med 39 %, eftersom det går 30,4 tick på en månad i
stället för 50. Risken är mekanismer som inte är tidsstegsinvarianta (§2.1);
ett byte är därför en egen patch, mätt som dynamikändring mot samma kod vid
`dt = 0,02`, och varje skillnad i utfallet pekar ut ett pass som beror på
tidssteget. **Delad kadens** — världen och
floran på 0,02 månader, faunans sensing och beslut i understeg — kostar bara
faunapassen flera gånger, och de är en bråkdel av tickens arbete. Ingen av
vägarna behöver väljas förrän en mätning visar att beslutsintervallet binder.

**Beslutsintervallet binder** (4 december, `docs/synens-axlar.md` 4): ett
djur går 6–22 m per dygn, och i ängen når sikten under 10 m. Två kamrater
kan tappa varandra inom en tick innan någon av dem hunnit reagera, och
kontaktropet når 47 m mot ett avstånd till närmaste granne på 40–90 m.

**Beslutat 4 december (användaren):** djuren uppdateras med mycket högre
frekvens än växterna, och långsammare förlopp ännu mer sällan. Varje pass
får en takt efter förloppets egen tidsskala, inte en gemensam tick.

*Mätt* (`--pass-timing`, `oppen6-256` frö 2, tick 50–300, 81 djur, 300 000
plantor, koden vid 0376): 137 ms per dygnstick, varav floran 84 i medel
(tillväxt 17, spridning 64, index 3; var sjunde tick), djuren 41 (0,5 ms
per djur; synen 33 %, besluten 40 %, rörelsen 27 %), världen 6 och övrigt
omkring 7.

**Takterna — *Beslutat* 4 december (användarens förslag):**

| takt | förlopp |
|---|---|
| tick (timme) | djurens snabba funktioner: rörelsen, synen, besluten, möten och parning, kontaktropet |
| dygn | djurens långsamma funktioner (ämnesomsättning, tillväxt, åldrande, budgetens mål); växternas snabba (ljuset, vattnet, näringsupptaget, betets bladförlust); världens vatten |
| vecka | växternas långsamma funktioner (allokering, spridning och etablering, död och åldrande) |
| månad | geologiska förlopp (vittring, sediment, erosion när den byggs) |

**Ändrat 5 december (användaren):** växternas snabba funktioner går också i
veckotakt, så att floran inte räknas oftare än före delningen; dygnstakten
är ett val för milstolparna (följd 1 nedan).

**I stora världar partitioneras uppdateringarna**, så att inte alla
plantor uppdateras i samma tick. Variant (c) i 2.4 valdes bort för att
grannceller i olika fas konkurrerar om samma näring vid olika tider.
*Förslag:* partitionera i stora sammanhängande block (P8, parallella
rutor), så att bara blockens kanter ligger i olika fas; kanternas andel
och utfallet mäts mot ett pass för alla.

**Tre följder som avgörs vid byggandet:**

1. **Florapasset delas i två — *Byggt* i 0385.** Inkomsten (anspråk,
   upptag, ljus, vatten och andning) går till ett kolförråd i plantan, och
   tillväxtpasset bygger in det (`docs/vaxternas-livscykel.md` 3.5). Båda
   passen går i veckotakt som förval (`flora_inkomst_takt_dygn` = 7,
   användaren 5 december: floran ska inte räknas oftare än förut).
   Inkomsten i dygnstakt tar ned förskjutningen som veckotakten gav
   (produktionen −5 %, kvävet −10 %, 2.4) och kan väljas vid
   milstolparna; den kostade 67 ms per tick i `oppen6-256` med 275 000
   plantor före 0386 och 39 efter.
2. **Ticken är en timme.** Djurens snabba pass kostar i dag 0,48 ms per
   djur och tick; i timtakt blir det 11,6 ms per djur och dygn. Räknat ur
   passtiderna (inte mätt) blir `oppen6-256` med 81 djur omkring 1,1 s per
   dygn mot 0,14 i dag, alltså åtta gånger, och 150 år omkring 17 timmar.
   Hävstången är kostnaden per djur och tick, och tidsbudgetens sömn och
   vila: ett djur som sover behöver inte fatta beslut varje timme.

   *Mätt 5 december* (`runs/timtick`, koden vid 0385, `oppen6` frö 1–4,
   150 dygn, timticken med `dt` = DYGN/24 mot dygnsticken, mått per
   simulerat dygn från dygn 30):

   ```
                                      dygnstick        timtick
   kostnad, ms per dygn               54–61            1 180–1 320    21 gånger
   ms per djur och tick                —               0,48           (syn 0,07, beslut 0,23, rörelse 0,13, kropp 0,05)
   medelbestånd                       38–50            64–83          +60 %
   födslar per 150 dygn               23–52            45–75
   födslar per djur i medel           0,72             0,75           oförändrat
   utvandrare per djur i medel        4,3              2,2            halverat
   assimilerat, g per djur och dygn   27–41            29–34          oförändrat
   djurtick utan förflyttning         62 %             67 %
   par inom 50 m, kvar efter 10 dygn  0,22–0,38        0,52–0,58
   ```

   Kroppen och intaget är tidsstegsoberoende: assimilationen per djur och
   dygn och födslarna per djur är desamma. Det som ändras är rörelsen.
   Med beslut varje timme lämnar färre djur regionen genom randen, och
   paren håller ihop längre. Vid dygnstick väljs kursen en gång och hålls
   ett dygn, och det ger raka sträckor ut ur flocken. Beståndet växer av
   det, inte av fortplantningen. Det är upplösningen som avses, inte ett fel
   i timticken.

   Kostnaden är 21 gånger, inte åtta, eftersom beståndet också är större.
   Per djur och dygn är den 11,6 ms som räknat. Två tredjedelar av
   djurtickarna står djuret still och betar (`födosök` vinner 58 %), och
   modellen har ingen sömn eller vila. Kalendern har alltså inget att hoppa
   över förrän sömnen finns i dynamiken: den finns i skuggan
   (`phenotype.somn_h_per_dygn`, 9,2 h per dygn vid 1,2 kg) men inte i
   rörelsen.
3. **Konstanterna i tid.** Allt som räknas i tick eller synrundor
   (pingschemat, `flock_decay`, `flock_gain`, `social_memory_ticks`,
   ropets och siktdragningarnas sannolikhet per synrunda) skrivs om i tid,
   och varje pass prövas mot sitt tidssteg (2.1).

**Takterna som ram — *Byggt* (0377).** En takt räknas i dygn och översätts
till tick (`Population._takt_tick`): passet går var n:e tick med tidssteget
`n · dt`, i början av sin period. Världen har takten `takt_varld_dygn`
(förval 1) och tar tidssteget som argument (`World.step(dt)`; passen läser
`World._dt()`, och ett pass som anropas för sig utanför `step` får
`WP.dt`). Florans `flora_takt_dygn` räknas nu i dygn. Vid dygnstick är allt
bitlikt (`oppen6` 400 tick, `oppen6-256` 60 tick). Med timtick (prov,
`dt` = en timme, 200 tick) gick världen 9 pass om ett dygn och floran 2;
världens klocka ligger då upp till en period före populationens. Djurens
långsamma takt (kroppen) är inte byggd: kroppen tar rörelsens kostnad per
tick, och den måste samlas över dygnet först (steg e).

**Inventeringen — *Mätt* 4 december** (steg a, koden vid 0376; `agent.py`,
`population.py`, `styrning.py`). Det som byter innebörd när ticken byter
längd:

| räknas | vad | var |
|---|---|---|
| i tick, **dygn sedan 0378** | pingschemat: var 10:e dygn i vila, var 3:e med föda nära, 3–10 med artfrände efter avståndet, varje tick i parningsläge | `AgentParams.sense_idle_dygn`, `sense_alert_dygn`; `Agent._update_sensing_schedule` |
| i tick, **dygn sedan 0378** | dödräkningens minne av senast sedda artfrände, 12 dygn | `AgentParams.social_memory_dygn` |
| i beslut | arbitreringens hysteres, 1,25 på den sittande vinnaren varje tick | `styrning.HYSTERES` |
| i tick | rörelsens delsteg, högst åtta om högst tre cellbredder per tick | `Agent` (0219), `kostnad_rackvidd` |
| i tick | florans takt, `flora_takt_dygn = 7` räknas i tick, och fröns tak per tick | `PopParams.flora_takt_dygn`, `flora_max_seeds_per_tick` |
| per synrunda | flockens affinitet: `flock_gain` 0,25 per observation, `flock_decay` 0,90 per synrunda, golvet 0,05 — *i tid sedan 0379* | `Population._acquire_neighbours` |
| per synrunda | häckningsfasens dragning mot kamraterna (`breed_pull`) | samma loop |
| per synrunda | ropet, med sannolikheten `soc_bias` (0376) — *takt i tid sedan 0383* | `Population._kontaktrop` |
| per synrunda | siktdragningen per kandidat (0375); budgetmålets dragning per cell varje tick — *fast tal per siktlinje sedan 0384* | `_acquire_neighbours`, `_budget_mal` |

Det som redan räknas i tid och står kvar: kroppen (riskdöden
`1 − exp(−h · dt)`, värmen `exp(−K · dt / C)`, skadorna `dt · …`),
riktningspersistensen (`dir_tau` i månader, bruset `√dt`), betets intag
(`dt¹`, 0176), avsvalningen och dräktigheten (`repro_cd − dt`), ungens
överföring, budgetens mål (aptiten och intagstakten), randbandets fönster
och tidskonstant (månader) och världens pass. Pingschemat binder inte vid
dygnstick (falsifierat ovan, `docs/synens-axlar.md` 5), men affiniteten
och ropet räknas per synrunda och flyttar alltså med det.

**Konstanterna i tid — steg (c).** *Byggt i 0378:* pingschemat och
dödräkningens minne räknas i dygn och översätts till tick med
`AgentParams.tick_av`; bitlikt vid dygnstick. Talen är oförändrade och
prövas om i steg (e). Hysteresen (1,25 på den sittande vinnaren) är ett
förhållande per beslut och ingen takt; den står kvar. Rörelsens delsteg
begränsas av sträckan och blir färre av sig själva när ticken kortas.
Tre punkter är inte enhetsbyten utan frågor om mekanismen. *Beslutat 4
december (användaren):* affiniteten och ropet blir takter i tid.
*Affiniteten byggd i 0379:* den växer mot 1 med `flock_tau_upp_dygn` (7,6)
medan kamraten ses och avtar med `flock_tau_ned_dygn` (19) medan den inte
ses, räknat på tiden sedan djurets förra synrunda; kalibrerade mot de
tidigare talen per synrunda vid den uppmätta synrundan, 2,0–2,2 dygn i
medel (den når aldrig tio dygn, eftersom föda nästan alltid finns nära).
*Ropet byggt i 0383:* takten är `soc_bias · ROP_TAKT_PER_DYGN` (1 rop per
dygn, kalibrerat mot sannolikheten `soc_bias` per synrunda vid synrundan
1,9–2,2 dygn; ingen källa för takten fanns), och sannolikheten att djuret
ropat sedan förra synrundan `1 − exp(−takt · Δt)`. Utfallet ligger inom
bruset mellan frön (KRONIKA 0383). *Siktdragningen byggd i 0384:* ett fast
tal per siktlinje (τ ur bladen längs linjen, talet för den okända
bladplaceringen inom cellerna). Linjen bestäms av ögats plats på 1 m och
målet, så synen beror på rörelsen och inte på takten. Ett tal per cellpar
prövades först och var för grovt: ett djur som rör sig inom sin cell
skulle se samma blad hela tiden, och födslarna föll med en femtedel
(KRONIKA 0384). Steg (c) är därmed klart.

**Djuren i en händelsekalender — *Förslag* (4 december).** Ett blandat
upplägg: världsfälten och floran går i fasta takter, eftersom fälten är
täta och kontinuerliga och plantorna många och långsamma; djuren, som är
få och lever i perioder (sömn, bete, färd, vila), räknas när de har något
att besluta.

- **Tidsbudgeten är schemat** (`docs/synens-axlar.md` 10b). Varje djur
  har en tidpunkt för sitt nästa beslut, satt av vad det gör: sömn och
  vila till periodens slut; bete tills platsen är uppäten (behovet genom
  intagstakten, som budgetens mål redan räknar, 0374); färd, kontakt,
  parning och flykt varje tick. Under en lång period räknas bara det som
  måste bokföras (intaget), inget beslut.
- **Kalendern har ett fack per tick.** Händelsetiden avrundas till ticken;
  varje tick tas djuren i dagens fack i fast ordning efter id, och deras
  pass räknas tillsammans, som i dag. Exakt kontinuerlig tid behövs inte,
  rörelsens delsteg sköter det inom ticken.
- **Avbrott ogiltigförklarar.** Ett hört rop, en artfrände eller ett
  rovdjur inom syn eller hörhåll, hunger eller kyla över en tröskel och
  en plats som förändras flyttar djurets nästa beslut till nuvarande tick.
  Den gamla posten bär ett versionsnummer och hoppas över när dess fack
  kommer. Bara djur som rört sig kan väcka andra, så avbrotten prövas med
  ett uppslag i cellindexet för dem; ett sovande djur syns för andra på
  sin plats, och möts två djur väcks båda.
- **Slumpen blir takter i tid.** Sannolikheter per synrunda (ropet,
  siktdragningarna) uttrycks som takter per timme med exponentiell
  väntetid. Det gör följd 3 ovan och gör tidsstegsinvariansen (2.1) till
  en egenskap hos formen i stället för en prövning pass för pass.
- **Möten längs banan** (P5) blir en förutsedd händelse: två banor som
  korsas inom ticken väcker båda djuren.

Ren händelsestyrning kräver att nästa händelse kan förutses, och för djur
med brusig rörelse och skymd sikt går det inte exakt. Därför räknas aktiva
djur varje tick; bara vila och bete blir långa händelser. Upplägget är
händelsestyrt i *vilka* djur som räknas och stegat i *hur* de räknas.

*Kostnad, räknad och inte mätt:* omkring `n · h · 0,48 ms` per dygn för
`n` djur med `h` aktiva timmar, plus de långsamma passen; med 81 djur och
fyra aktiva timmar omkring 0,16 s per dygn mot 0,14 i dag och 1,1 om alla
beslutar varje timme. De aktiva timmarna hos små betare ska tas ur en
källa. Ordningen mellan djur som vaknar samma tick är fast, så att samma
frö ger samma bana, och intaget under en betesperiod ska bli detsamma
oavsett periodens längd.

**Vad kalendern behöver först — *Förslag* 5 december.** Mätningen
(KRONIKA, "Mätt: timticken mot dygnsticken") visar att modellen inte har
något att hoppa över. Djuren varken sover eller vilar i dynamiken:

- `födosök` vinner 58 % av djurtickarna;
- djuret står still i två tredjedelar av dem och betar;
- sömnen räknas bara i skuggan (`phenotype.somn_h_per_dygn`, 9,2 h per dygn
  vid 1,2 kg, Allison & Cicchetti 1976 och Savage & West 2007).

Användaren beslöt 26 september att djuren sover och att sömnen är budgetens
första del (`docs/synens-axlar.md` 10b).

*Kostnaden efter 0387–0388*, räknad med 0,29 ms per djur och timme (mätt i
`oppen6`): `oppen6-256` med 81 djur kostar 0,56 s per dygn mot 0,14 vid
dygnstick, alltså fyra gånger, och 150 år blir omkring 8,5 timmar. Om
sömnen hoppas över blir det 15 vakna timmar, 0,35 s per dygn och 2,5
gånger. Beståndet blev dessutom större med timtick (+60 % i `oppen6`), och
kostnaden växer med det.

*Byggordning, en ändring per commit:*

1. **Sömnen i dynamiken.** Djuret sover `somn_h_per_dygn` timmar i ett
   block. Under sömnen räknas kroppen (ämnesomsättning, värme, matsmältning)
   men inte synen, besluten eller rörelsen. Blocket gäller bara när ticken
   är kortare än sömnen. Vid dygnstick är banan bitlik, eftersom sömnen där
   ryms i ticken som i dag.
2. **Kalendern för de sovande.** De hoppas över i syn, beslut och rörelse
   tills de vaknar eller väcks. Bitlik med steg 1, eftersom den bara slutar
   räkna det som steg 1 redan gjort verkningslöst.

   *Mätt 5 december efter 0394* (`runs/kalender/prof.py`, `oppen6`, frö 1,
   timtick, dygn 30–60, 62 djur i medel, 397 ms per dygn).
   **Vinsten blir liten, och kalendern är inte bitlik.**

   ```
   per djur och tick           vaken            sover
   build_inputs                0,011 ms         0,011 ms
   plan_actions                0,098 ms         0,040 ms
   execute_action_plan         0,088 ms         0,018 ms
   body.step                   0,025 ms         0,025 ms   (kroppen räknas ändå)
   djur per tick               39,6             22,8
   ```

   Det kalendern skulle spara:
   - de sovandes beslut, rörelse och syninsamling, 38 ms per dygn;
   - deras del av policyn, synrundan och budgetens mål, uppskattat
     till 15–25 ms.

   Det blir 10–15 % av tiden. De sovande är redan billiga, eftersom
   anspråken är filtrerade och djuret står still. Tiden går till de vakna,
   vars beslut (0,098 ms) och rörelse (0,088 ms) kostar 180 ms per dygn av
   397.

   *Bitlik är den inte.* De sovande drar slumptal i synen (`build_inputs`)
   och i rörelsens riktningsbrus, och de uppdaterar flockens affinitet i
   synrundan. Att hoppa över dem flyttar slumptalsströmmen och ändrar
   affiniteten, alltså är det en dynamikändring. Väckningen kräver
   dessutom att flykt, kyla och svält prövas också för den som hoppas
   över.

   **Beslutat 5 december (användaren): kalendern för de sovande byggs
   inte.** I stället görs de vakna djurens beslut och rörelse billigare med
   bitlika prestandapatchar. Därefter mäts timticken som förval.

   *Byggt 0395–0397*, bitlikt. I `oppen6-256` med timtick gick dygnet
   från 716 till omkring 590 ms (frö 2, dygn 15–25, en process):
   - budgetens mål räknar bara synvidden (0395);
   - vägkostnaden räknas i en numbakärna (0396);
   - betets uttag räknas i en numbakärna (0397).

   Det som återstår är utspritt: ett tiotal poster på 15–110 ms per dygn,
   där ingen ensam bär mer än en tiondel.

3. **Timticken som förval**, mätt i kostnad och flockning på fyra frön.

   *Mätt 5 december* (`runs/timtick/forval`,
   `oppen6-256`, frö 1–4, 365 dygn, mått från dygn 30, efter 0397). Åtta
   processer gick samtidigt, så kostnaden är under last.

   ```
                                         dygnstick     timtick
   medelbestånd, summa av fyra frön         209          409
   per frö                           24 71 53 61    73 117 114 105
   slutbestånd                       12 49 24 26    55 112 105  94
   födslar, summa                           102          343
   dödsfall, summa                          247          414
   invandrare, summa                       1270          577
   assimilerat g per djur och dygn         35,3         28,0
   massa p50, kg                           1,57         1,09
   par kvar inom 50 m efter 1/5/10 dygn  0,78 0,54 0,42   0,90 0,71 0,58
   kostnad ms per simulerat dygn            119          695
   ```

   - **Beståndet** fördubblas med timtick, och födslarna tredubblas. Vid
     dygnstick krymper beståndet under året i alla fyra frön, och vid
     timtick står det nära sin nivå.
   - **Invandrarna halveras**, eftersom flödet över randen följer
     förflyttningen och djuren sover.
   - **Flockarna håller ihop längre**: 0,58 mot 0,42 kvar inom 50 m efter
     tio dygn.
   - **Intaget per djur är lägre** och djuren mindre. Per kilo kropp är
     intaget 25,7 mot 22,5 g.
   - **Kostnaden** per simulerat dygn är 5,8 gånger så hög, och per djur
     och dygn omkring tre gånger. 150 år i `oppen6-256` blir omkring
     9–11 timmar mot knappt 2.

   Skillnaden är upplösningen, inte ett fel i någon av tickarna: vid
   dygnstick väljs kursen en gång och hålls ett dygn, och sömnen, tarmens
   fyllnad och flockens möten finns bara med timtick. Rökprovet
   (`oppen6` 400 tick) täcker 17 dygn med timtick, mot 13 månader med
   dygnstick.

   **Beslutat 5 december (användaren): timticken är förval. *Byggt* i
   0398.**
   - `world.TIMME` och `WorldParams.dt` är en timme, liksom `dt` i
     `oppen6` och `oppen6-256`.
   - Scenarierna utan fauna behåller dygnet. Där går världen och floran i
     egna takter, och timticken skulle bara lägga till tomma tick.
   - Rökprovet är 2 160 tick, alltså 90 dygn, och tar omkring 40 s.

   Användaren bad samtidigt om en profilering för att korta tiderna:
   - takter efter processernas tidskonstanter (timme, dygn, vecka, månad);
   - uppdateringar spridda i tiden i stället för samtidiga vid fasta
     klockslag;
   - vektorisering och andra bitlika lösningar.

   Se "Takterna efter tidskonstanterna" nedan.

4. **Flockningens steg c**, synkroniseringen (`docs/synens-axlar.md` 11).
   Gemensam sömn ger en del av den gratis.

**Takterna efter tidskonstanterna — *Förslag* 5 december.** Användaren bad
5 december om en profilering för att korta tiderna med timticken som
förval:
- takter efter processernas tidskonstanter;
- uppdateringar spridda i tiden i stället för samtidiga vid fasta
  klockslag;
- vektorisering och andra lösningar som behåller resultatet.

*Mätt* (`runs/takter/prof2.py` och `andel.py`, `oppen6-256`, timtick,
frö 2, dygn 15–45, en process på ledig maskin, efter 0398): **536 ms per
simulerat dygn med 87 djur.** Faunan bär omkring 90 %, 22 ms per tick.
Medianticken tar 24,8 ms och den längsta 393 ms (florans veckopass). Den
tyngsta procenten av tickarna bär 10 % av tiden.

```
pass                          ms/dygn   andel   per tick
förflyttningen (move)          120      22 %    7,6 ms
besluten (decision)            115      22 %    5,2 ms
synen (sense)                   77      14 %    3,0 ms
kroppen (body)                  73      14 %    3,0 ms
världen och floran              57      11 %    veckopass 370 ms, dygnspass 5 ms
  florans fröspridning          36       7 %    272 ms per veckopass
  florans inkomst / tillväxt   6 / 4             48 / 34 ms per veckopass
budgetens mål                   57      11 %    3,8 ms
spatialindexet, ombyggnad       23       4 %    1,5 ms
```

Vad djuren gör (andel djurtimmar, dygn 15–25):
- sover 37 %, vilar vakna 13 %;
- står och betar vid målet 21 %;
- termoreglering 11 %, flock 10 %, sällskap 6 %;
- går mot ett betesmål 1,7 %.

Synrundorna är 13,1 per tick. 12,0 av dem gäller djur i parningsläge,
som enligt pingschemat sensar varje tick, och 5,8 av dessa djur sover.
Schemat skrevs när ticken var ett dygn, så parningslägets synrunda gick
från en gång per dygn till en gång per timme med 0398.

*Inventeringen*, med uppskattad vinst per simulerat dygn av 536 ms:

| | process | takt nu | tidskonstant | förslag | typ | vinst |
|---|---|---|---|---|---|---|
| B1 | spatialindexet | ombyggs varje tick, flora och fauna tillsammans | floran ändras i veckopasset, faunan varje tick | floran och faunan i var sitt index; florans byggs om bara när floran ändras | bitlik | ~20 ms; *Byggt* 0399, mätt 13–20 ms |
| B2 | florans fröspridning | 272 ms per veckopass | vecka | profilera och vektorisera | bitlik | ~15 ms; *mätt*: två miljoner frön per pass och 1 700 etableringar, omkring 120 ns per frö. Celluppslaget i en kärna (0400) gav 20–25 ms per pass. Etableringsslingan (80 ms) är seriell därför att mutationens dragningar är sammanflätade per barn; den lämnas |
| B3 | synens små pass (sektorperceptet, genomsläppet, grannarna) | per synrunda | — | numbakärnor som 0396–0397 | bitlik | ~20 ms; *Byggt* delvis: celluppslaget 0400, siktens genomsläpp 0402 (13–15 ms) |
| T1 | synrundan i parningsläge | varje tick (var ett dygn, nu en timme) | partnersökning: timmar | i tid, och inte för den som sover, som inte kan para sig (0391) | dynamik | ~30 ms; *Byggt* 0401, bara vaken. Synepisoderna är korta med timtick (median 1–3 h, 40–63 % en timme, `runs/takter/episod.py`), så de vakna djurens pingar glesas inte ut |
| T2 | budgetens mål | varje tick för varje betande | bladen ändras på dagar, utom där djuret själv betar | omprövas när målet nåtts, när djuret störs eller var n:e timme, spritt på id | dynamik | ~35 ms; *prövat, inte infört*: 45 → 36 ms. Passets kostnad är fast per synviddsgrupp och tick, inte per djur, och spridningen på id gör att den betalas varje tick (KRONIKA, "Budgetens mål kvar för den som står") |
| T3 | kroppens långsamma delar: fostret, kvävet, tillväxten, skadorna, åldrandet | varje tick | dagar till månader | en gång per dygn, spritt på id; energin och värmen kvar per timme | dynamik | ~30 ms |
| T4 | det stående betande djurets beslut | varje tick | betesperioden: timmar | beslutet hålls tills platsen är avbetad, djuret störs eller n timmar gått, spritt på id; intaget räknas varje timme | dynamik | ~30 ms |
| T5 | florans veckopass | alla celler samma tick | vecka | spritt över veckan i cellblock | dynamik | ±0 totalt, toppen 370 → ~5 ms |
| T6 | `flora_eq_max_ticks` | 40 000 tick | — | i dygn | dynamik | — |

Summan är uppskattningsvis 180–210 ms, alltså omkring 330 ms per dygn och
5–6 timmar för 150 år i `oppen6-256`.

- **T5** sänker toppen men inte summan. Den gäller bilden i realtid, där
  en tick på 370 ms syns som ett hack, och kortar inte körtiden.
- **Det stora steget** är att vektorisera besluten, rörelsen och kroppen
  över alla djur i en SoA-form, i stället för per djur i Python. De bär
  60 % av tiden. Det är ett större bygge och inte en patch, och det står
  utanför planen.

*Mätt efter 0399–0402* (`runs/takter/prof2.py`, samma körning som
ovan): **472 ms per simulerat dygn med 93 djur**, mot 536 ms med 87, alltså
−18 % per djur. 150 år i `oppen6-256` blir omkring 7 timmar.

Fördelningen efter 0399–0402:

| pass | ms per dygn | andel |
|---|---|---|
| förflyttningen | 123 | 26 % |
| besluten | 114 | 24 % |
| kroppen | 74 | 16 % |
| världen och floran | 53 | 11 % |
| synen | 50 | 11 % |
| budgetens mål | 43 | 9 % |

Per djur och tick (`runs/takter/perklass.py`, frö 2, dygn 15–25), i µs:

| | sover | vilar vaket | står och betar | vaket, annat |
|---|---|---|---|---|
| djur per tick | 34,6 | 11,3 | 14,7 | 29,8 |
| beslutet (`plan_actions`) | 38 | 36 | 45 | 52 |
| rörelsen (`execute_action_plan`) | 19 | 16 | 81 | 83 |
| kroppen (`Body.step`) | 25 | 24 | 25 | 26 |
| synen (`build_inputs`) | 4 | 5 | 7 | 7 |

Det som återstår är per djur och tick i Python. Tre vägar, alla större
än en patch:

- **Den vilandes beslut.** Bara väckarna (`NATTENS_VACKARE`) kan vinna,
  men alla anspråk räknas, omkring 37 µs. Det är inte bitlikt att hoppa
  över dem, eftersom `_samla_anspravk` har sidoeffekter:
  - `_mate_search` höjer utforskningsdriften även hos den vilande;
  - flockens anspråk bär minne.

  Sidoeffekterna måste först flyttas ut ur anspråken. Vinsten är omkring
  40 ms per dygn.

  *Byggt* 0403–0404 (användarens beslut 5 december, väg a före c):
  - Det vilande djuret räknar bara väckarna.
  - Bäringarna för föda och värme räknas bara när svältens respektive
    nedkylningens styrka är positiv.
  - Sidoeffekterna görs ändå: parningsgrenen och sällskapets strykning i
    flockens minne.
  - Mätt: anspråken kostade 25 av besluten 44 µs per vilande djurtick
    (`runs/takter/vilbeslut.py`), och vinsten blev 18–31 ms per dygn, inte
    40.
- **T3, kroppens långsamma delar dagligen.** `Body.step` kostar 25 µs per
  djur och tick oavsett tillstånd. Energin och värmen måste gå varje
  timme, men fostret, kvävet, tillväxten, skadorna och åldrandet har
  tidskonstanter på dagar. Det kräver att ledgern delas i en timdel och
  en dygnsdel. Vinsten är högst 20–30 ms per dygn.
- **Besluten och rörelsen vektoriserade** över alla djur i SoA-form, som
  floran. De bär halva tiden. Det är det stora steget, och ett eget
  paket.

T4, den stående betarens beslut, hör till samma fråga som T2. Rörelsen för
den som står kostar lika mycket som för den som går (81 mot 83 µs), och
betet måste räknas varje timme. Vinsten ligger i vektoriseringen, inte i
en glesare takt.

*Spridning mot samling* (mätt med T2). Ett pass som är vektoriserat över
djuren har en fast kostnad per anrop, och den betalas vid varje tick då
någon omprövar. Att sprida omprövningen på id jämnar ut toppen men tar
bort vinsten. Spridning lönar sig där kostnaden är per individ (kroppen,
beslutet), och samling där den är per pass (budgetens mål, synens
celluppslag). Veckopasset (T5) är det fall där toppen är själva problemet.

*Ordning, en ändring per commit:* de bitlika först (B1–B3), sedan
takterna (T1–T4) en i taget. Varje takt mäts mot föregående med tolv frön
i `oppen6`, eftersom födslarna har sd omkring 13 per frö. T5 och T6 kommer
sist.

**Beslutat 5 december (användaren):**

1. **Djuren sover på natten.** De blir lugna vid solens nedgång och sover
   sedan. Tolkat så här: från solnedgången är djuret lugnt, och det sover
   de sista `somn_h_per_dygn` timmarna före soluppgången. Är natten kortare
   än sömnen börjar sömnen vid solnedgången och går in i morgonen. Under
   hela natten varken betar eller förflyttar djuret sig.
2. **Väckningen.** Hot inom syn eller hörhåll, och kyla eller svält över en
   tröskel. Inte kontaktropet: det sovande djuret ropar inte och svarar
   inte.
3. **Världens dygnsvariation** i temperatur och ljus väntar.

**Sömnen — *Byggt* i 0391, *Mätt*.** Klockan är soltid ur modellens tid,
med dygnets början vid midnatt, och den läses i tickens mitt. Soluppgången
och solnedgången kommer ur dagslängden (`klimat.solens_upp_och_nedgang`,
FAO-56 ekv. 34), och läget per djur ur `phenotype.nattens_lage`
(`Population._nattens_lage`). Det lugna eller sovande djuret (`_vilar`)
gör följande:

- bara flykt, nedkylning och svält kan vinna anspråken
  (`agent.NATTENS_VACKARE`);
- vinner inget av dem står det stilla och betar inte;
- det ropar inte, och det svarar inte på ett rop;
- ingen av två parter som vilar parar sig.

Sömnen gäller bara när ticken är kortare än ett dygn, så banan är bitlik
vid dygnstick (`oppen6` 400 tick, `oppen6-256` 60 tick).

*Mätt med timtick* (`runs/p0391`, `oppen6` frö 1–8, 150 dygn, mått från
dygn 30, mot HEAD med timtick):

```
                                   HEAD      sömn
vilar / sover, andel djurtimmar     —        0,44 / 0,40
assimilerat, g per djur och dygn   33,1      21,7     −34 %
födslar, summa                     509        39
medelbestånd, summa                631       240
invandrare, summa                 1593       347
par kvar inom 50 m efter 10 dygn   0,52      0,69
kostnad, ms per dygn              1150       670
```

**Tarmen binder.** Intagets tak per tick är tarmens genomflöde gånger
`dt` (`docs/metabolismen.md` §3). Djuret äter bara de vakna timmarna, så
intaget per dygn faller med nattens andel. Grunddokumentet förutsåg det:
magens fyllnad måste bli ett tillstånd när ticken är kortare än
uppehållstiden, som är 17–23 h vid 1 kg. Ett verkligt djur fyller magen
under dagen och smälter under natten. Timticken blir alltså inte förval
förrän tarmens fyllnad finns. *Tarmens fyllnad byggd i 0392*
(`docs/metabolismen.md` §3): intaget per kilo kropp är återställt, och
födslarna och beståndet ligger nära HEAD utan sömn.

**Sömnen ur två processer — *Beslutat* 5 december (användaren).**
Användaren frågade om sömnen ska komma på ett klockslag, med slump eller
ur trötthet, och beslöt:

1. sömnen styrs av tvåprocessmodellen (Borbély 1982; Daan, Beersma &
   Borbély 1984);
2. en ärftlig kronotyp, alltså individens förskjutning av dygnsklockan,
   kommer senare som ett eget steg;
3. sömntrycket stiger bara med vaken tid, inte med ansträngningen.

Inget slumpbrus. Spridningen mellan djuren kommer ur kroppen och ur
djurets egen historia.

*Formen — Byggt i 0393, Mätt:*

```
sömntrycket  S ∈ [0, 1], ett tal per djur
vaken        S ← 1 − (1 − S) · exp(−dt / τ_v)     (Franken m.fl. 2001, ekv. 1)
sover        S ← S · exp(−dt / τ_s)               (ekv. 2)
natt         somnar när S ≥ H; vaknar inte av sig själv
dag          somnar inte; den som sover vaknar när S < H
```

Dygnsrytmen C är solen. Den sänker tröskeln för att somna på natten och
väcker djuret i gryningen. Det motsvarar Borbélys trösklar som följer
dygnsrytmen, här styckvis konstanta: natt och dag.

- **H per djur** väljs så att ett ostört djur i jämvikt sover
  `somn_h_per_dygn(M)` timmar som slutar vid soluppgången:
  `H = (1 − e^(−W/τ_v)) / (1 − e^(−T/τ_s − W/τ_v))`, där T är sömnen och
  W = 24 − T. H är alltså kalibrerad mot msleep-regeln (`docs/synens-axlar.md`
  §10b), inte fri.
- **Lugnet från solnedgången** följer av sig självt. Vid solnedgången är
  S under H, och djuret vilar vaket tills trycket når tröskeln.
- **Gryningen förankrar fasen.** Ett djur som somnat sent har högre tryck i
  gryningen och somnar tidigare nästa kväll. Avvikelsen dämpas med
  faktorn `τ_v · S_w / (τ_s · (1 − S_w))` ≈ 0,1 per dygn vid 1,2 kg. Med en
  fast nedre tröskel i stället hade fasen varit neutral och drivit
  (prövat numeriskt).
- **Ett djur som väcks** av flykt, kyla eller svält avbryter sömnen men
  lämnar inte sömntillståndet. Trycket stiger medan det är vaket, och det
  somnar om när väckaren inte längre vinner. Natten efter somnar det
  tidigare, alltså återhämtningssömn. Två timmars störning ger 1,2 h
  tidigare insomning; en hel natt utan sömn ger högst natten minus T.
- **Natten kortare än sömnen.** Djuret sover hela natten och vaknar i
  gryningen. Det ersätter 0391:s regel att sömnen går in i morgonen, och
  det är mekanismens svar: korta nätter ger kortare sömn.

*Tidskonstanterna — Förslag.* Möss (Franken m.fl. 2001, tabell 1, sex
inavlade stammar): τ_i 5,3–12,6 h, medel 8,3 h; τ_d 1,5–1,9 h, medel 1,7 h,
lika över stammarna. Människa (Daan m.fl. 1984): 18,2 h och 4,2 h.
Tvåpunktsallometri mellan musen (0,029 kg sedan 0394) och människan
(70 kg, antagen):

```
τ_v = 8,3 · (M / 0,029)^0,101 h      1,2 kg: 12,1 h
τ_s = 1,7 · (M / 0,029)^0,116 h      1,2 kg: 2,62 h
```

Musens massa är 0,029 kg sedan 0394: försök 1 vägde 24–35 g och försök 2
29,3 ± 1,1 g (Franken, Methods s. 2611). Före 0394 var den antagen till
0,025 kg. Daan avsnitt IIA ger avklingningen 0,238 per timme och
uppbyggnaden 0,055 per timme, alltså 4,2 h och 18,2 h.

Två arter och två mätmetoder ger en svag exponent. Konstanterna avgör
bara hur stark återhämtningen blir och hur fort fasen dras tillbaka, inte
jämviktens sömn, som är kalibrerad.

*Byggt* (0393): `phenotype.somn_tau_h`, `somn_troskel`, `somn_jamvikt` och
`somn_steg`, anropade av `Population._nattens_lage`. Trycket ligger i
`Agent._somn_S`, och `plan_actions` sätter `_vackt` när en väckare vinner
över ett sovande djur. Ett djur som träder in i världen får jämviktens
tryck för klockslaget. Formen prövades numeriskt före bygget
(`runs/p0393/tva.py`).

*Mätt med timtick* (`runs/p0393`, `oppen6` frö 1–8, 150 dygn, mått från
dygn 30, mot 0392):

```
                                   0392 klockslag   0393 två processer
sover, andel djurtimmar                0,434              0,384
väckta, andel djurtimmar                 —                0,014
assimilerat g per djur och dygn         26,2               28,0
massa p50, kg                           0,89               1,03
födslar, summa                           436                440
medelbestånd, summa                      571                560
kostnad ms per dygn                      608                550

andel som sover per timme (0393):
19 h 0,49   20 h 0,65   21 h 0,94   22–04 h 1,00   05 h 0,04   06–18 h 0,01
```

Insomningen sprids över tre timmar efter solnedgången, efter kroppen och
trycket, och uppvaknandet samlas i gryningen. På dagen sover 1 % av
djuren: de som hållits vakna under natten, mest av svälten, sover
återhämtningssömn in i dagen tills trycket fallit under H. Populationen
ligger inom bruset mot 0392.

**Källorna lästa 5 december** (`refs/franken-2001.pdf`, `refs/daan-1984.pdf`,
`refs/borbely-1982.pdf`).

*Det som bekräftar formen:*

- **Trycket bara ur vaken tid** (beslut 3). Franken (Discussion, s. 2620):
  "nonspecific factors that inevitably accompany the SD (e.g., increased
  stress and activity) do not seem to be a major contributor to the
  subsequent delta power rebound". Rebound är återhämtningen efter
  sömnberövandet (SD).
- **Liten återhämtning i tid.** Borbély (s. 199–200): efter sömnberövande
  är trycket högre, men "due to the exponential decline of Process S,
  sleep duration is not much prolonged". 0393 ger 0,75 h efter en hel
  natt utan sömn.
- **Uppvaknandet samlas mer än insomningen.** Daan (IIIC) får det ur
  vinklarna där S skär trösklarna, inte inbyggt. Det syns också i 0393:
  insomningen sprids 19–22, och uppvaknandet samlas i gryningen.

*Där 0393 avviker från Daan:*

1. **Tröskeln för att vakna.** Daan har två trösklar som båda följer
   dygnsrytmen, en skev sinus med minimum kl. 05 och maximum kl. 14:
   - L = 0,17 och H = L + 0,50 i medel;
   - amplituden 0,12 (IIIA).

   Sömnen slutar när S faller under L(t), och den stigande L-kurvan på
   morgonen förankrar fasen. 0393 tar gränsfallet av en brant stigande L:
   ingen L på natten och L = H på dagen. Ett djur som förlorat sömn sover
   därför in i dagen bara om trycket är över H, medan det hos Daan sover
   tills S < L(t). Med Borbélys iakttagelse ovan blir skillnaden i
   sömnens längd liten. Daans tal gäller människans dynamiska omfång
   (trycket faller från 0,62 till 0,09 under natten) och går inte att
   föra över direkt. Hos djuret på 1,2 kg faller trycket från 0,71 till
   0,02.
2. **Brus i trösklarna.** Daan (IIIB) lägger autokorrelerat normalbrus på
   trösklarna, sd 0,022 per halvtimme, för att efterlikna spridningen i
   sömntider vid isolering. Motiveringen: "the response to fatigue is not
   a fully deterministic process". Borbély (s. 199) nämner också brus i
   trösklarna. Det är den källgrundade formen av individuell slump som
   användaren frågade om. 0393 har inget brus.

*Förbehåll ur Franken* (Discussion, s. 2619): deltaeffekten styr inte
sömnens längd, och stammarna skiljer sig i sömnens längd utan att skilja
sig i S. Det strider mot tvåprocessmodellens antagande att S bestämmer
sömnens längd. 0393 låter S bestämma när djuret somnar, men sömnens
längd i jämvikt kalibreras mot allometrin. Mössen är nattaktiva och
sover i många pass, så tidskonstanterna gäller en annan sömnform än den
samlade nattsömnen här.

Invandringen faller med förflyttningen. Flödet över randen är
`ρ · d̄ / π`, och den som sover går ingenstans. Det gäller också djuren
utanför randen, så det är inte ett fel.

*Frågorna som de ställdes:*

- **När på dygnet sover djuret?**
  - (A) På natten, efter solen. Dagslängden finns redan i `klimat.py`
    (solnedgångens timvinkel, FAO-56 ekv. 25), och sömnen läggs kring
    nattens mitt. *Rekommenderat:* synen räknas ur blad och terräng utan
    någon ljusnivå, alltså förutsätter den dagsljus. Bilden visar då också
    djuren vakna i dagsljus.
  - (B) Nattaktivt, med sömnen kring dagens mitt. Det passar många små
    gnagare, men då behöver synen en ljusnivå.
  - (C) Varje djur får sin egen fas, och synkroniseringen (steg c) drar
    faserna samman.
- **Vad väcker ett sovande djur?** *Rekommenderat:* hot inom syn eller
  hörhåll, och kyla eller svält över en tröskel. Inte kontaktropet, för
  ett sovande djur ropar inte och svarar inte.
- **Ska världen få dygnsvariation** i temperatur och ljus när ticken är en
  timme? I dag är natten lika varm som dagen. *Rekommenderat:* inte nu.
  Det är en egen ändring, efter sömnen och med en källa för
  dygnsamplituden.

### 2.4 Florans takt — *Byggt som parameter i 0287, mätt* (1 december)

**Profilen** (`runs/prof/f6_jamvikt_2ar.prof`, f6-256 utan fauna, två år
från jämviktsstarten med koden vid 0286, på en maskin med tio andra
körningar): 127 ms per tick, varav

```
florans tillväxtkärna (numba)            55 ms   43 %
spridning och etablering                 47 ms   37 %
  födslar (~160 per tick) och dödsfall (~190), en i taget i Python   ~17 ms
  frönas landningsceller (cell_of_many)                               ~8 ms
spatialindexet (ett bygge per tick)      12 ms   10 %
världens pass                            12 ms    9 %
```

Florans två pass tar fyra femtedelar. Födslar och dödsfall är inte längre
sällsynta händelser, vilket CLAUDE.md förutsätter för loopar per organism.

**Florans takt** (`PopParams.flora_takt_dygn`, `--flora-takt N`; P8 steg 2,
variant a): tillväxt- och spridningspasset går var N:e dygn med N dygns
tidssteg, för alla plantor samtidigt. Världen, vattnet och faunan går varje
dygn. Taket på frön per tick skalas med N, så att fröflödet per tid står
kvar. Spatialindexet byggs bara om efter ett florapass, eftersom dess
florafält annars bara ändras av betningen, som håller det själv. Variant
(c), en sjundedel av cellerna per dygn, valdes inte först: anspråken sprider
sig till grannceller, och grannar i olika fas skulle konkurrera om samma
näring vid olika tider.

På `liten6` med fauna ger N = 7 35 ms per tick mot 89 (2,6 gånger), med
florans massa 1,8 % lägre efter 400 dygn.

**Mätt** (`runs/takt`, `jamfor.py` och `jamfor.txt`; f6-256 utan fauna,
koden vid 0287, tre frön per takt, 150 år från jämviktsstarten, fönstret år
140–150). Kolumnerna är medel för N = 1 och N = 7, skillnaden och frönas
standardavvikelse:

```
                              N = 1     N = 7     skillnad   frön sd
produktion g/m²·år            221       210       −5,1 %     0,9 %
ovan jord                     81,7      77,0      −5,8 %     4,6 %
stående g/m²                  420       404       −3,9 %     4,2 %
bladarealindex                0,81      0,77      −5,8 %     3,8 %
vattenbundna / ljusbundna     0,15/0,18 0,14/0,17 −2 %       3–7 %
rotandel / strukturandel      0,63/0,69 0,63/0,70 +0,5 %     2–3 %
kväve på land g/m²            21,2      19,2      −9,8 %     2,2 %
  fritt                       10,1      8,6       −14,9 %    5,7 %
markavdunstning / transp. mm  398/138   403/134   +1/−3 %    1–4 %
per kvartal från vårdagjämning 292/154/206/232   281/141/196/222
tid per tick (16 körningar)   136–142 ms  61–67 ms   2,2 gånger
```

- **Vattnet och egenskaperna flyttar sig inom eller nära frönas spridning.**
  Det gäller markvattnet, markavdunstningen, bindningen och rot- och
  strukturandelen. Årstidens form står kvar.
- **Produktionen och kvävet flyttar sig utanför den.** Produktionen är 5 %
  lägre och kvävet 10 % lägre (det fria kvävet 15 % lägre). Troligen ligger
  det fria kvävet sex dygn utan upptag och lakas och förloras under tiden.
  Det är den förskjutning planen förutsåg.
- **Förslag:** veckotakt för de korta mätningarna per ändring, som
  jämför ändringar med samma takt, och dygnstakt vid milstolparna och när
  kvävets nivå är det som mäts. Variant (c) eller en kortare takt (N = 3)
  kan prövas om förskjutningen ska ner.

---

### 2.5 Faunans kärna i arrayer (P12) — *Beslutat* 5 december; E1 *Byggt* 0405–0407, E2 *Byggt* 0408, E3 *Byggt* 0409–0410, E4 delvis 0411–0412; E4 vidare *Beslutat* 6 december; E4a *Byggt* och *Mätt* 0432–0433; lagringen först *Beslutat* 6 december, tabellen *Byggt* 0434–0449; grannskapens spegling *Byggt* 0450; anspråken som blandad väg *Byggt* 0451–0457; läget *Mätt* 7 december (0458)

Användarens beslut 5 december: besluten, rörelsen och kroppen räknas
över alla djur på en gång, som ett eget paket (takternas väg c, 2.3).

**Varför.** Efter 0399–0404 kostar ett simulerat dygn i `oppen6-256`
omkring 450 ms, och två tredjedelar av det är per djur och tick i
Python:

| pass | ms per dygn |
|---|---|
| förflyttningen | 123 |
| besluten | 114 → omkring 90 efter 0404 |
| kroppen | 74 |

Profilen är platt (`runs/takter/cprof256.py`):
- `Body.step` står för omkring 38 µs per djurtick under profilering;
- `builtins.max` anropas 140 gånger per djurtick och `getattr` lika ofta.

Ingen enskild punkt dominerar.

**Mätt: kärnan måste gå över alla djur** (mikroprov 5 december, femton
fält och åtta resultat):

| variant | µs per djur |
|---|---|
| Python | 0,45 |
| kompilerad kärna anropad per djur | 0,57 |
| kompilerad kärna över alla djur, tillståndet i arrayer | 0,012 |

Anropet per djur kostar lika mycket som räkningen det ersätter. En
kärna per djur lönar sig bara för en mycket stor bit. Arrayvägen är 40
gånger snabbare.

**Vägen.** Ett pass i taget, utan att röra resten av koden:

1. Passets tillstånd samlas från djuren till arrayer vid passets början.
2. En numbakärna räknar alla djur i en slinga, i samma ordning som förut.
3. Resultatet skrivs tillbaka vid passets slut.

Samlandet och tillbakaskrivningen kostar omkring 50 ns per fält och djur,
alltså 10–15 ms per dygn för kroppens omkring 60 fält. När flera pass har
flyttat flyttas ägarskapet till arrayerna (store-first, krönikans gamla
"Steg 6b"), och de kostnaderna försvinner.

**Bitlikhet.** Varje etapp är en prestandapatch och ska vara bitlik:
- Kärnan gör samma operationer i samma ordning.
- `math.exp`, `math.cos` och de andra går till libm både i CPython och i
  numba, så det skalära Python-uttrycket och kärnans ger samma tal.
- Där Python-vägen använde numpy (SIMD) stannar det i numpy, som i
  0396–0402.
- Varje etapp prövas tre gånger:
  - tillståndet per djur och tick jämförs med den gamla vägen på verklig
    data, som `runs/takter/gskoll.py`;
  - bitprovet;
  - sluttillståndet bitvis.

**Etapperna**, i den ordning de byggs:

| | pass | innehåll | kostnad nu |
|---|---|---|---|
| E0 | verktyget | jämförelsen per pass: den gamla och den nya vägen på samma tillstånd, fält för fält | — |
| E1 | kroppen | `Body.step` (1 100 rader, energin, värmen, fostret, kvävet, tillväxten, skadan, åldrandet) i en kärna över djuren. Diagnostikens ordböcker (`last_repair_terms` m.fl.) blir först arrayer i en egen instrumentpatch | 74 ms |
| E2 | rörelsen | `_integrate_motion`: kraftbalansen, vattnet och lutningen, med celluppslagen i kärnan | ~45 ms |
| E3 | betet | `_perform_feeding` och `_consume_flora_from_store` djur för djur i en kärna, i samma ordning, så att den som betar efter ser det som redan är uppätet | ~40 ms |
| E4 | besluten | anspråken, valet och vägkostnaden | ~90 ms |
| E5 | ägarskapet | fälten flyttar till store, samlandet och tillbakaskrivningen försvinner, `Agent` blir en vy | samlandet |

Etapperna E1–E4 ger var för sig vinsten minus samlandet. Det stora
steget i kostnad kommer först med E5.

**E1 byggt (0405–0406).** Två patchar:
- **0405:** diagnostikens ordböcker blev tupler som byggs till ordböcker
  först när någon läser dem.
- **0406:** steget i `kropp_karna.py`.

Hur kärnan är byggd:
- `Body.step` står kvar och äger semantiken.
  `Population._step_body_system_python` kör den djur för djur, och
  `KROPP_I_KARNA = False` väljer den vägen.
- Kärnan tar tillståndet (31 fält), parametrarna (75 fält) och indata
  (17 fält) som arrayer. Parametrarna cachas på kroppen så länge
  fenotypen och `AP` är samma objekt.
- Slumpdraget för den slumpmässiga döden görs efter kärnan, i djurens
  ordning. Ett djur som dör av slumpen får tillbaka tillståndet före
  svansen, som kärnan har sparat.
- Ett djur som vakterna stoppar före räkningen går genom `Body.step`.
- Instrumentet för reservuttagen (`--stats`) får sina tal ur kärnan per
  ändamål.

Jämförelseverktyget E0 (`runs/takter/kroppkoll.py`) kör `Body.step` på
kopior av kropparna före varje pass och jämför bitvis:
- 245 897 djurtick i `oppen6` (frö 1 och 3) och `oppen6-256` (frö 2);
- 16 döda;
- noll avvikelser, slumpströmmen inräknad.

Utfall: 360 ms per dygn i `oppen6-256` blir 328, alltså 32–34 ms av
kroppens 74. Resten ligger i efterarbetet per djur:
- energiflödenas 26 summor;
- cellen för utflödet;
- store.

Efterarbetet över alla djur (0407): energiflödena summeras kolumnvis med
`np.add.accumulate` i djurens ordning, och store skrivs med index. Det gav
369 → 355 ms per dygn. Utflödet till cellen görs fortfarande djur för djur.

**E2 byggt (0408).** Rörelsen räknas för alla djur före betet, i
`rorelse_karna.py`, bitlikt. Den diande ungen får moderns position som den
var vid ungens tur. Utfall: 392 → 363 ms per dygn.

**E3 byggt (0409–0410).** Cellfältets klämning gäller bara de tuggade
cellerna, och hela tuggan räknas i en kärna. Utfall: omkring 41 ms per
dygn. Resten av betet (aptit, matsmältning, kadaver, exkrement) är
utspritt på småfunktioner.

**E3 fortsatt (0431).** Tuggorna för alla djur tas i en kärna,
`bete_alla_kernel`, i djurens ordning, med kadavret och tätheten.
Begäran och smältningen görs djur för djur före och efter. Där tuggan och
smältningen delar en pool, när en planta dör av betet och faller till
förnan, skjuts skrivningen upp till djurets tur. Jämförelseverktyget är
`runs/takter/betekoll.py`. Utfall med 3 000 djur: −12 %.

**E4 delvis byggt (0411–0412), mätt (0413).**
- **0411:** nätets utdata avkodas för alla djur på en gång.
- **0412:** värmens och flockens sektorsummor räknas en gång per synrunda.

Tillsammans gav de omkring 10 %. Vägkostnaden samlad över alla djur gav
ingen mätbar vinst och drogs tillbaka (0413). Det som är kvar är utspritt
på ett trettiotal småfunktioner, och bara en kärna för anspråken och valet
ger mer än en till två procent.

**E5 bedömt (0413).** En läsning genom store kostar 57–68 ns mot
attributets 20. Så länge besluten och betet läser fälten i Python äter det
upp vinsten av att samlandet försvinner. E5 väntar på E4-kärnan.

**Arrayerna är målet** (*Beslutat*, användaren 6 december). Djurens
tillstånd ska flytta till arrayerna helt (E5), inte stanna vid kärnor som
samlar in och skriver tillbaka. Skälet är större världar: vid R = 591
(105 km²) blir det 10⁴–10⁵ djur, och med dagens omkring 0,2 ms per djur
och tick tar ett simulerat år då timmar till dygn. Vägen går i steg:
1. **E4, besluten, blandad väg.** En kärna över alla djur för det
   vanliga fallet: svält, födosök, värme, flock, sällskap, valet och
   vägkostnaden. De sällsynta grenarna (hot, byte, parning med partner i
   sikte) går genom dagens Python tills de får arrayform.
   `Agent.plan_actions` äger semantiken, och ett jämförelseverktyg prövar
   kärnan djur för djur.
2. Synen, följandet och kroppens efterarbete i samma form.
3. Det som inte är tal får arrayform: flockens affiniteter och minnen som
   glesa kanttabeller, anspråkens namn som koder, parningens diagnostik
   som kolumner, fenotypen som en matris.
4. Ägarskapet flyttar pass för pass (E5). `Agent` blir en vy över store
   för sällsynta händelser, verktyg och klienten.

Varje steg är bitlikt. Flytten av ägarskapet kommer sist, eftersom Python
som läser genom store är långsammare än attributet (mätt ovan).
Världens och florans skalning (P8) är den andra gränsen för stora
världar: vid R = 591 mättes 2,8–3,8 s per tick utan fauna (0296, före
veckotakten och timticken).

**E4, beslutskedjan** (läst 6 december, underlag för bygget). Det
`Agent.plan_actions` gör per djur och tick, i ordning:

1. Utdata från nätet, avkodade samlat i beslutspasset (0411).
2. Temperaturen i djurets punkt (`world.temperature_at`).
3. Fenotypens tal: `sociability`, `predation`, `diet` och
   `hunt_eff = predation · diet^hunt_diet_exp`.
4. Grannen ur synrundan (`_cached_agent_hit`, `_resolve_detected_agent`).
5. *Objekt:* bästa byte, hot och partner
   (`_evaluate_local_agent_drives`). Anfallspoängen läses på grannens
   objekt.
6. Minnet av senast sedda artfrände (`_nb_mem`): satt av grannen, annars
   dödräknat längs dess kurs.
7. Sällskapsbehovet: kontakten ur `_sallskap` och det hörda ropet
   (`_flock` som ordbok), relaxerat med `sallskapsbehov_tau_dygn`.
8. *Ordbok:* grannminnet för flocken. Det kommer ur ropet
   (`_hort_anspravk`), flockens minne (`_flock_minne`, som stryker i
   `_flock_sett`) eller `_nb_mem`.
9. Anspråken (`_samla_anspravk`), tupler `(namn, nivå, styrka, bäring,
   thrust_min, explore_mult)`:
   - *objekt:* flykt och jakt;
   - svält och födosök, med bäringen ur `foda_signal`;
   - nedkylning och termoreglering, med gradienten cachad per synrunda
     (`_varme_grad`);
   - *ordbok för diagnostiken:* parning (`last_mate_terms`, `_mate_search`);
   - flock (`_flock_anspravk`, med summorna cachade per synrunda i
     `_soc_summa` och `styrning.blanda`);
   - sällskap (`_sallskap_anspravk`, som kan läsa flockens minne).
   Den vilande får bara väckarna.
10. Valet (`_valj_anspravk`): `styrning.valj` med hysteres på `_sittande`.
    Kandidaterna är bäringen, sektorernas vinklar och den bundna bäringen.
    Vägkostnaden räknas i `kostnad_vag_kernel` och bundenhetens marginal
    tillämpas. Valet sätter `_sittande`, `_bunden_*` och diagnostiken
    `_dir_prof`.
11. Efterarbetet: `_vackt`, den vilandes nollor, födan under djuret
    (`_food_local`), viewerns `_dir_food` och `_dir_vinnare`, utforskningens
    dämpning och `_mate_search`.

**Fällor för bitlikheten:**
- `np.cos` och `np.sin` över arrayer kan använda SIMD och ge andra bitar
  än libm. Cacharna som räknas en gång per synrunda (`_varme_grad`,
  `_soc_summa`) räknas därför kvar i Python, och talen skickas in i
  kärnan.
- `x % (2π)` på flyttal ska ha Pythons tecken, efter divisorn.
- `argmax` i `foda_signal` tar det första största värdet.

**Etapperna (förslag):**
- **E4a:** valet och efterarbetet (10–11) i en kärna över alla djur.
  Anspråken packas till en array (djur × anspråk × fält).
- **E4b:** vardagens anspråk (svält, födosök, värme, sällskapsbehovet) i
  kärnan. Python behåller bara objekten.
- **E4c:** flockens anspråk i kärnan, med de cachade summorna.
- **E4d:** minnena (`_nb_mem`, `_hort`, `_flock_sett`) som kanttabeller,
  som förberedelse för E5.

Jämförelseverktyget är `runs/takter/beslutkoll.py`. Det kör
`plan_actions` på en kopia av populationen och jämför planen och
sidoeffekterna fält för fält, som `kroppkoll.py` och `betekoll.py`.

**E4a byggt (0432–0433), mätt** (6 december). Valet och efterarbetet görs
för alla djur i `beslut_karna.py`; `Agent._valj_anspravk` och slutet av
`plan_actions` står kvar och äger semantiken (`BESLUT_I_KARNA = False`).
- `plan_actions` är delad: `_plan_fore_valet` (steg 2–9) samlar anspråken
  djur för djur och används av båda vägarna. Inget där läser ett annat
  djurs val, så valen kan göras efteråt.
- Anspråken packas till en array (djur × anspråk × fält) med namnen som
  koder (`beslut_karna.NAMN`).
- Två kärnor med numpy emellan: `valj_kernel` väljer vinnaren och bygger
  kandidaterna, `np.cos` och `np.sin` räknas över hela matrisen som
  referensen räknar dem per djur, och `vag_kernel` gör vägkostnaden,
  profilen, marginalen och efterarbetet.
- Instrumentens bokföring av valet går genom kroken `agent.EFTER_VALET`
  (0432), som båda vägarna anropar i samma läge.

Bitlikt: `beslutkoll.py` gav 0 avvikelser på 139 000 djurtick, störda och
ostörda, och bitprovet och sluttillståndet är lika (krönikan, 0433).

Farten (referensträdet mot arbetsträdet, växelvis, två omgångar):

| | före | efter |
|---|---|---|
| `oppen6`, 56 djur, ms per tick | 8,0 | 7,65 |
| `oppen6-256`, 3 000 djur, ms per tick | 362 | 364 |
| beslutspasset, 3 000 djur, ms per tick | 86–92 | 92 |

Med 3 000 djur ger E4a alltså ingen vinst. Kärnorna tar 1,8 ms per tick,
0,6 µs per djur. Insamlingen ur djuren tar omkring 20 ms, 6 µs per djur,
och det är lika mycket som valet den ersätter:

| insamlingens del | µs per djur |
|---|---|
| radens 21 attribut till en tupel | 1,8 |
| sektorfälten till matriser (`_stapla`) | 0,8 |
| `Body.hunger` | 0,6 |
| `Agent._body_depth` | 0,6 |
| `np.array` över raderna | 0,45 |
| anspråkens tupler till koder, och resten | omkring 1,5 |

Därtill kommer tillbakaskrivningen, omkring 3 µs per djur. Hälften av
djuren vilar utan vinnare och var redan billiga i Python. Det är samma
slutsats som mikroprovet ovan och som 0413: en kärna lönar sig när
tillståndet redan ligger i arrayer. E4a är därmed ställningen som E4b–E4d
och E5 bygger på, inte en vinst i sig. Det som tar bort transporten:
- `hunger`, kroppens djup och fenotypens tal som arrayer (E5, eller en
  cachad parameterrad per djur som i `rorelse_karna.parametrar`);
- sektorfälten som en matris redan i synpasset;
- planen som arrayer till rörelsens kärna, i stället för ett `ActionPlan`
  per djur.

**Lagringen: ska allt ligga i arrayer från början?** (*Mätt* 6 december,
användarens fråga efter E4a; vägvalet *Beslutat* samma dag: (b),
lagringen först.) Tre mätningar med
3 000 djur:

1. *Insamlingen går inte att snabba upp i Python.* `operator.attrgetter`
   över listan av djur, alltså slingan i C, tar 1,76 µs för 23 fält, lika
   mycket som Python-slingan. `np.array` över raderna tar 0,5 µs till.
   Golvet är omkring 75–100 ns per fält och djur så länge fälten är
   attribut på objekt. Bara arrayer som äger fälten tar bort det.
2. *Vad Python läser* (`runs/takter/lasningar.py`, per djur och tick):

   | | fältläsningar | metoduppslag | skrivningar |
   |---|---|---|---|
   | `Agent` | 267 | 37 | 41 |
   | `Body` | 138 | 51 | 7 (kärnan skriver genom `__dict__`) |

   De mest lästa: `body` 56, `pheno` 27, `Body.alive` 26, `AP` 23,
   `Body.M` 23, `x` och `y` 17,5 var, `M_slow` och `M_fast` 13 var,
   `store_slot` 12, `id` 10, `heading` 9.
3. *Vad en läsning kostar:* attributet 9 ns, en lista 10 ns, `array[i]`
   36 ns, en egenskap som läser arrayen 50 ns.

Slutsatser:
- Ett djurtick kostar omkring 120 µs. De 405 läsningarna är 4–8 µs av
  dem. Kostnaden är alltså inte var talen ligger, utan att Python kör
  per djur. En kärna gör samma räkning på omkring 1 µs.
- Flyttas alla fält till arrayer medan Python fortfarande läser dem blir
  varje läsning 30–40 ns dyrare: omkring 12–16 µs per djurtick, alltså
  10–13 % långsammare. Det är samma tal som 0413 kom fram till.
- Kroppen ensam går jämnt upp: insamlingen och tillbakaskrivningen för
  kärnan (omkring 80 fält, 4 µs) mot 138 dyrare läsningar (omkring 5 µs).
- Vinsten kommer alltså först när ett pass både äger sina fält i arrayer
  och räknas helt i en kärna. Varje mellanläge kostar: kärna utan
  ägarskap betalar insamlingen (E4a), ägarskap utan kärna betalar
  läsningarna.

Två ordningar leder till samma mål:

| | (a) kärnorna först, som hittills | (b) lagringen först |
|---|---|---|
| varje steg | bitlikt, referensvägen står kvar | bitlikt; referensvägen läser genom egenskaper |
| farten under vägen | oförändrad per steg (E4a: ±1 %) | 10–13 % långsammare först, sedan full vinst per pass som blir kärna |
| kod som kastas | insamling och tillbakaskrivning per pass | egenskaperna på `Agent` och `Body`, när sista läsaren är borta |
| risk | vinsten syns först vid E5, och varje kärna byggs två gånger (med och utan insamling) | en stor omläggning tidigt; slotindex återanvänds, så raderna måste följa store |

**Beslutat (användaren 6 december): (b).** Kolumngrupp för kolumngrupp
i en float64-tabell (läge och kurs, kroppens tillstånd, beslutens
tillstånd, fenotypen och parametrarna som matris), med `lasningar.py` som
mätning av vad varje grupp kostar innan den flyttas. Skälet är att målet
är beslutat, att E4a visade att (a) inte ger något mätbart före E5, och
att (a) skriver transportkod som sedan ska bort. Det som inte är tal
(flockens minnen, anspråkens namn) får arrayform i samma ordning som i
(a).

**Tabellen** (*Byggt* 0434, `fauna_tabell.py`). `FaunaTabell.T` är
float64, en rad per djur och en kolumn per fält, och äger fälten i
`KOLUMNER`. `Agent` har dem som egenskaper som läser sin rad, så kod som
skriver `a.x` är oförändrad.
- Tabellen följer inte store. Store-slotarna delas med floran och är
  hundratusentals; djuren får egna, täta rader.
- Ett djur i populationen har en rad i populationens tabell, från att det
  förs in (födsel, grundare, invandring) tills det tas bort (död,
  utvandring). Ett djur utanför har en egen lös rad, så fälten finns
  alltid och det döda djuret behåller sina sista värden.
- Rader återanvänds och är inget id. Ordningen bland dem betyder
  ingenting; passen går i djurens ordning.
- Tabellen växer genom fördubbling och pekar då om djuren.
- En djupkopia av populationen får sin egen tabell, som dess djur delar.

Första gruppen är läget och kursen (`x`, `y`, `heading`), 44 läsningar
och 3 skrivningar per djurtick. Bitlikt. Pris med 3 000 djur: 361,1 →
366,6 ms per tick (+1,5 %, tre omgångar på lugn maskin; den första
mätningen gav +2,3 %), och i `oppen6` 7,65 → 7,85 (+2,6 %). Det är den
kostnad (b) tar under vägen.

**Samlade läsningar ur kolumnerna** (*Byggt* 0435). `FaunaTabell.rader`
ger raderna för en lista djur, och 22 uppräkningar över djuren, rörelsens
och betets insamling och beslutens val läser läget som `T[rader, K]`.
Egenskapsläsningarna föll från 44 till omkring 20 per djurtick. Farten är
oförändrad mot 0434 (366,8 mot 366,6 ms per tick): uppslaget av raderna
kostar lika mycket som läsningarna det ersätter. Lärdomen är densamma som
för E4a: att flytta enskilda läsningar ger inget; vinsten kommer när ett
helt pass räknas i en kärna över kolumnerna, med raderna uppslagna en gång.
Lösa rader har numret −1, så att ett djur utanför populationen i en samlad
läsning ger ett fel i stället för fel rad.

Nästa steg i ordning:
1. ~~Kärnorna som redan finns läser läget direkt i tabellen~~ (0435).
   Skrivningarna i rörelsepasset görs fortfarande djur för djur, eftersom
   betet läser andra djurs lägen mellan flytten och nästa djurs tur.
   **Beslutens kolumner** (*Byggt* 0436): `_vilar`, `_sover`, `_vackt`,
   `_mate_search`, `_sittande`, `_bunden_namn`, `_bunden_baring`,
   `_bunden_heading`. Kolumnerna har slag (`fauna_tabell.egenskap`), så
   att egenskapen ger samma typ som attributet gav: tal, sanningsvärde,
   anspråkets namn (lagrat som kod) eller tal-eller-`None` (lagrat som
   NaN). Valets kärnor läser raderna utan insamling och skriver valet i
   kolumnerna för alla djur på en gång. Farten oförändrad (368,8 → 367,7
   ms per tick): femton dyrare läsningar per djurtick mot åtta fält
   mindre att samla in och skriva tillbaka.
   **Kroppens kolumner** (*Byggt* 0437): de 31 fält på `Body` som
   kroppens kärna läser och skriver (`fauna_tabell.KROPPENS`, i kärnans
   ordning), som ett sammanhängande block av raden. Kroppen delar rad med
   sitt djur. `Body.alive` och dödsorsaken är kvar som attribut.
   `kropp_karna` tar sitt tillstånd som blocket för djurens rader och
   resultatet skrivs tillbaka i ett svep; insamlingen med `attrgetter`,
   tillbakaskrivningen per djur och `E_total` per djur före steget är
   borta. Utfall med 3 000 djur: 375,5 → 339,8 ms per tick (−9,5 %, sex
   par); `oppen6` oförändrad. Det är första gruppen som ger tillbaka mer
   än den kostar, och skälet är att passet redan var en kärna.
   **Rörelsens kolumner** (*Byggt* 0438): `last_speed`, `_v_egen`,
   `_mv_dir`, `_mv_sd`, `_mv_step`, `path_len`, `disp_x`, `disp_y`,
   `_drift_dx`, `_drift_dy`. `rorelse_karna` får tretton av sina 22
   indata ur djurens rader i ett svep (läget, kursen, kroppens fem tal,
   driften, vägens summor) och skriver sina elva utdata i tabellen i ett
   svep; driftpasset nollställer sina två kolumner samlat. Kvar per djur
   är planen, målet och sällskapligheten. Utfall med 3 000 djur: 340,3 →
   329,2 ms per tick (−3,3 %, fyra par); `oppen6` 8,0 → 7,85.
   **Planens kolumner** (*Byggt* 0439): `turn`, `thrust`, `allow_move`,
   `allow_eat`, `explore_drive`, `B0`, `C0`, `Tloc`
   (`fauna_tabell.PLANENS`). `ActionPlan` är en vy över dem i djurets rad,
   och varje djur har en plan hela livet (`Agent._plan`). Beslutskärnan
   skriver planen för alla djur i ett svep, och rörelsekärnan får nu
   sjutton av sina 22 indata ur raderna. Förloraren som lämnar fläcken
   får sin plan omskriven på plats. Utfall med 3 000 djur: 329,7 → 327,3
   ms per tick (fyra par, två åt vardera hållet), alltså neutral: det som
   sparas i beslutet och rörelsen går åt till att betet och
   `_efter_rorelsen` läser planen genom egenskaper.
   **Målet och sällskapet** (*Byggt* 0440): tidsbudgetens mål är tre
   kolumner (slaget: inget, stå, gå; och punkten), och `Agent._mal` läser
   och skriver dem i sin gamla form (None, `()`, `(x, y)`). Flaggan
   `K_SOC_SER` är härledd ur sällskapets sektorfält och skrivs av
   sinnespasset tillsammans med sektorerna. Rörelsen läser båda i svep;
   avståndet och bäringen till målet räknas per djur med `math` bara för
   dem som går mot en punkt, så att de blir bitlika med
   `_integrate_motion`. Summan över sektorfältet per djur och tick är
   borta. Utfall med 3 000 djur: 334,1 → 322,6 ms per tick (−3,4 %, fyra
   par åt samma håll); `oppen6` oförändrad. Kvar per djur i rörelsens
   insamling: parametrarna och sällskapligheten, som är fenotyp.
   **Parametermatrisen** (*Byggt* 0441): `FaunaTabell.P`, en rad per djur
   med samma radnummer som tillståndet, med det kärnorna läser men aldrig
   skriver: kroppskärnans parametrar, rörelsekärnans och
   sällskapligheten. Egen matris och inte fler kolumner i `T`, så att de
   samlade radläsningarna av tillståndet inte blir bredare. Raden räknas
   när `K_PAR_OK` är 0, alltså när djuret fått sin rad eller
   `apply_traits` gett det en ny fenotyp; kärnpassen läser sedan blocket
   för sina rader. Rörelsens slinga per djur är därmed borta, och
   kroppens slinga har bara indata kvar. Utfall med 3 000 djur: 322,5 →
   320,5 ms per tick (fyra par, två åt vardera hållet), neutral; `oppen6`
   7,7 före och efter. *Falsifierat* i samma patch: att vakta `pheno` och
   `AP` med en deskriptor som nollar flaggan vid byte. Läsningen går då
   från 4,8 till 15,0 ns, och de läses hundratals gånger per djurtick:
   +1,5 % (313,9 → 318,5). Fenotypens fält i övrigt läggs i matrisen när
   en kärna läser dem, inte före.
   **Tarmens kolumner** (*Byggt* 0443): `_tarm_F` och `_assim_ratio`, och
   tarmens tömning som kärna över tabellen (`tarm_karna.tom_kernel`;
   `Agent.tarm_tom` äger semantiken, `runs/takter/tarmkoll.py` jämför).
   Utfall med 3 000 djur: 317,4 → 312,2 ms per tick (−1,6 %, tre par av
   fyra). **Förval som inte är noll** står i `fauna_tabell.FORVAL` sedan
   0442; `agent.py` prövar vid import att varje flyttat fält får sitt.
   **Läget till store i svep** (*Byggt* 0444): efter rörelsepasset
   skrivs faunans läge och cell till store för alla djur på en gång
   (`Grid.cell_of_many`), i stället för ett djur i taget. Bara när betet
   är taget i förväg; annars skrivs läget i slingan som förut. Utfall med
   3 000 djur: 317,8 → 308,4 ms per tick (−3,0 %, fyra par åt samma håll).
   **Kroppens indata** (*Byggt* 0445): fart, aktivitet, de tio talen
   från betet och smältningen och rörelsens arbete är kolumner
   (`fauna_tabell.INDATA`, i kroppskärnans ordning). `BodyStepInput` är
   en vy över dem i djurets rad, som planen, och varje djur har en hela
   livet (`Agent._indata`). Kroppspasset hämtar blocket i ett svep.
   Utfall med 3 000 djur: 302,2 → 297,5 ms per tick (−1,5 %, tre par av
   fyra).
   **Efterarbetet efter rörelsen i kärna** (*Byggt* 0446):
   `tarm_karna.efter_kernel` räknar för alla djur smältningen av tuggan,
   tarmens bokföring, aktiviteten och kroppens indata, rakt i tabellen.
   `Agent._efter_rorelsen` äger semantiken och är kvar bakom
   `population.EFTER_I_KARNA`. Världsanropen kan inte ligga i kärnan:
   exkrementen och kväveresten blandas in i cellens detritus i djurens
   ordning (`World._pool_add`), så kärnan lämnar talen och slingan gör
   anropen, tillsammans med betesvandringen och den diande ungens plats.
   `runs/takter/efterkoll.py` jämför hela steget mellan vägarna, och
   `smaltkoll.py` smältningens räkning mot `Agent._digest`. Utfall med
   3 000 djur: 302,8 → 295,5 ms per tick (−2,4 %, fyra par åt samma håll).
   **Kroppspassets sista slinga** (*Byggt* 0448): nedsänkningen
   (`rorelse_karna.vatten_kernel`, som `Agent._water_factor`), åldern och
   den burna massan fylls i svep. Kroppspasset har därmed ingen slinga
   per djur före kärnan. Utfall med 3 000 djur: 280,7 → 274,3 ms per tick
   (−2,3 %, fyra par åt samma håll).
   **Betets begäran i kärna** (*Byggt* 0449):
   `tarm_karna.begaran_kernel` räknar för alla djur vad de vill ta (det
   minsta av tarmens lediga utrymme och energibehovet), kostens
   verkningsgrader, tuggans mått och betestiden. Kostpreferensen och
   betets räckvidd ligger i parametermatrisen. `Agent._bete_begaran` äger
   semantiken och är kvar bakom `population.BEGARAN_I_KARNA`. Utfall med
   3 000 djur: 274,3 → 265,3 ms per tick (−3,3 %, fyra par åt samma håll).
   **Summan av steg 2** (0443–0449, 6 december): omkring 317 → 265 ms
   per tick med 3 000 djur, alltså −16 %; profilen före antydde 8–12 %.
   Kvar per djur i rörelsepasset: världsanropen för de betande, de
   uppskjutna floraanropen, betesvandringen och den diande ungens plats.
   **Grannskapens spegling i kärna** (*Byggt* 0450):
   `Grid.cells_within_many(..., spegel=True)` räknade speglingen över
   randen med ett tjugotal numpyanrop per varv över hela matrisen (djur ×
   celler inom synvidden). `grid_karnor.grannskap_spegel_kernel` gör samma
   heltalsräkning cell för cell. Numpyvägen äger semantiken och går när
   `grid.GRANNSKAP_I_KARNA` är av; `runs/takter/grannkoll.py` jämför dem.
   Synen, budgetens mål, värmens mål och följandet läser alla den vägen.
   Utfall med 3 000 djur: 264,7 → 236,2 ms per tick (−10,8 %); `oppen6`
   7,15 → 5,7 (−20 %). Fyndet kom ur de 46 ms per tick som låg utanför de
   klockade passen: `_folj_uppbrotten` 37 ms och `_budget_mal_varme` 9 ms.
   **Valets indata i svep** (*Byggt* 0451, första steget i anspråken):
   `beslut_karna.valj_alla` samlade per djur kroppens djup, hungern och
   vägkostnadens tal. Nu räknas djupet (`rorelse_karna.djup_kernel`) och
   hungern (`kropp_karna.hunger_kernel`) i svep över tabellen, och
   vägkostnadens vikt, bäringens marginal och antalet prov ligger i
   parametermatrisen. Utfall med 3 000 djur, brusig maskin: −2,5 % över
   fyra par och −5,2 % över tre.
   **Anspråken i kärna** (*Byggt* 0454–0457, E4b–E4c som blandad väg).
   Mätt först: 88 % av djurticken går en väg genom `_plan_fore_valet`
   som bara läser tal; 12 % behöver objekten (parningsläge, hört rop,
   flockminnet uppslaget, byte eller hot). Därför:
   - det sociala läget (grannträffen, grannminnet, sällskapet, flockens
     medelkurs, det hörda ropet, sällskapsbehovet) är kolumner i djurets
     rad (0454), sensorernas sektorfält skrivs av dit vid synrundan
     (0455), och sektorernas summor räknas i svep vid synrundan (0457);
   - `anspravk_karna.anspravk_kernel` räknar anspråken för de djur vars
     väg går att räkna ur kolumner, uppdaterar grannminnet och
     sällskapsbehovet, och pekar ut de andra, som går genom
     `Agent._plan_fore_valet` som förut. Urvalet görs innan något skrivs
     och får vara för stort, aldrig för litet. `_plan_fore_valet` äger
     semantiken (`population.ANSPRAK_I_KARNA`);
   - anspråken är en array (djur × anspråk × fält) hela vägen till valet;
   - instrumenten hakar i `agent.ANSPRAKENS_KROKAR` (0456) i stället för
     att linda `_samla_anspravk`.
   **Fälla:** CPythons `math.hypot` är inte C-bibliotekets; numbas skiljer
   i sista biten i 0,15 % av fallen. Kärnan har CPythons algoritm
   utskriven (`_hypot`, prövad i `runs/takter/hypotkoll.py`).
   `runs/takter/anspravkkoll.py` jämför anspråken och djurens rader
   mellan vägarna. Utfall med 3 000 djur: lagringen +4,5 % (0454), sedan
   218,5 → 180,0 ms per tick med kärnan (−17,6 %, 0457). Kärnan tog 83 %
   av djurticken i provet.
   **Kvar per djur i beslutspasset:** nätets minne (`_h`), de 12–17 % som
   går genom Python, flockminnets flagga och parningsläget (två
   läsningar per djur), och utskrivningen av valet (`_dir_prof`,
   `_dir_food`, `_dir_vinnare`). Flockens ordböcker som kanttabeller
   (E4d) tar bort det mesta av resten.
3. Sedan passen som ännu är Python per djur. Anspråken är tagna som
   blandad väg (0457) och betets begäran och smältning i steg 2 (0446,
   0449). Kvar: sinnena (`Agent.build_inputs` per djur), som nu är den
   största posten, och flockens ordböcker (E4d).
   **Sinnenas cacheväg i svep** (*Byggt* 0459): nätets indata ligger i
   `FaunaTabell.X` (float32, en rad per djur, `OBS_DIM` + `h_dim` bred),
   med `obs_trace` och `_h` som vyer i raden och nedräkningen och B0/C0
   som kolumner i `T`. De 94 % av djurticken som inte har en synrunda
   räknas i svep (`Population._sinnenas_cachevag`, hungern med
   `hunger_kernel`); de andra går genom `build_inputs` som förut.
   `Agent.build_inputs` äger semantiken (`population.SINNEN_I_SVEP`), och
   `runs/takter/sinnekoll.py` jämför vägarna. Utfall med 3 000 djur:
   168,8 → 153,5 ms per tick (−9,1 %), sinnespasset 36,5 → 22,7. Kvar i
   passet: grannarna, synrundan för de 6 %, parningsläget per djur och
   sektorpercepten.
   **Parningsläget i svep** (*Byggt* 0460): den mjuka grinden ur store
   och parametermatrisen, säsongsgrinden i `sinne_karna.sasong_kernel`
   (C-bibliotekets `cos` och `exp`, som CPython), och `_mating_mode`,
   `_repro_cd_s` och `_breed_phase_real` som kolumner.
   `_mating_mode_slot` äger semantiken (`population.PARNING_I_SVEP`);
   `runs/takter/parningkoll.py` jämför. Utfall med 3 000 djur: 152,3 →
   147,1 ms per tick (−3,4 %), sinnespasset 22,6 → 17,8. Kvar i passet:
   grannarna (`_acquire_neighbours`), synrundan för de 6 % och
   sektorpercepten.
   **Grannarna utan ordböcker över alla** (*Byggt* 0462): parningskanalen,
   kurserna och häckningsfasen läses ur tabellen per kandidat genom en
   slotkarta, och `_bearare` är en kolumn. −1 % vid tick 20–50, −2,6 % vid
   tick 200–240. *Mätt efter* (`runs/takter/passplit.py`, tick 200–240):
   flockens ordböcker kostar omkring 3 ms per tick av 205 (flockslingan i
   grannarna 1,7, paren i följandet 1,25). Det mesta av följandets 22 ms
   är numpy över grannskapen (genomslappet 6,7). E4d motiveras därför av
   E5, inte av farten.
   **Flockens relation som kanttabell** (*Byggt* 0463, E4d lagringen):
   `_flock` och `_flock_sett` ligger i `FaunaTabell.FB`
   (`fauna_tabell.Flockblock`), en rad per djur med platser för kanterna
   och ordbokens insättningsordning som löpande tal (`OF`, `OS`). Djurets
   fält är vyer med ordbokens metoder. Flockminnets flagga och följandets
   par läses ur blocken i svep. +3,7 % med 3 000 djur, före kärnorna.
   **Grannarnas flockslinga i kärna** (*Byggt* 0464,
   `flock_karna.flock_kernel`): affiniteten, var kamraten sågs, kontakten,
   flockens kurs och häckningsfasens dragning över kanttabellen.
   `Population._flockslinga_python` äger semantiken
   (`population.FLOCK_I_KARNA`), `runs/takter/flockkoll.py` jämför. −1,8 %
   med 3 000 djur, sinnespasset 31,2 → 25,0 ms. Blocket vidgas bara för
   nya kamrater: ett bredare block gjorde varje svep över kanterna dyrare.
   **Det hörda ropet i anspråkskärnan** (*Byggt* 0465): avsändarens
   affinitet ur kanttabellen, ropet som grannminne och sällskapsmål.
   Djuren genom Python i beslutspasset 29,2 → 14,9 % av djurticken;
   −4,1 % med 3 000 djur. Kvar: parningsläget (11,1 %), självt rovdjur
   (2,6 %), flockminnet (1,9 %).
   **Parningsläget i anspråkskärnan** (*Byggt* 0466): partnern, driften
   gånger närheten, `_mate_search`, och parningstermerna i en array som
   passet gör till `last_mate_terms`. Genom Python 14,9 → 4,4 %; −6,0 %
   med 3 000 djur, beslutspasset 39,5 → 28,7 ms.

**Läget 7 december** — *Mätt* (3 000 grundare i `oppen6-256`, 3 063
djur, `runs/takter/passtid.py`, efter 0457, 30 tick efter 20 tick
uppvärmning, lugn maskin, utan instrument): 166,9 ms per tick, mot
omkring 380 den 6 december (efter 0431) och 265 när steg 2 var klart
(0449).

| pass | ms per tick | andel |
|---|---|---|
| sinnena (`_step_sense_system`) | 36,2 | 21,7 % |
| besluten (`_step_decision_system`) | 33,3 | 20,0 % |
| rörelsen och betet (`_step_move_system`) | 21,1 | 12,7 % |
| kroppen (`_step_body_system`) | 18,6 | 11,2 % |
| följandet (`_folj_uppbrotten`) | 15,7 | 9,4 % |
| budgetens mål (`_budget_mal`) | 14,4 | 8,6 % |
| samspelet (`_step_interaction_system`) | 9,9 | 6,0 % |
| värmens mål (`_budget_mal_varme`) | 6,5 | 3,9 % |
| världen och floran | 4,4 | 2,6 % |
| nattens läge, invandring, födslar och övriga pass | 6,2 | 3,7 % |
| utanför passen | 0,6 | 0,4 % |

Verktyget klockar varje pass som `Population.step` anropar och
redovisar resten mot hela ticken. De 46 ms som den 6 december låg
"utanför passen" var `_folj_uppbrotten` och `_budget_mal_varme`, som
stod i `step` men saknades i mätverktygens lista (0450); nu är resten
0,6 ms.

**Tjugo gånger nåddes inte.** Från omkring 375 ms (när lagringen
började flyttas, 0434) till 167 är det 2,2 gånger. Det som är kvar är
inte ett pass utan sju av jämförbar storlek, vart och ett med Python
per djur någonstans: också om sinnena togs bort helt blev ticken bara
22 % kortare. Vägen vidare är därför pass för pass, i tabellens ordning.

**Vad en lång körning kostar** — de två första raderna *Mätta*, den
tredje framskriven. Med 99 djur (`oppen6-256`, frö 2, dygn 10–40) tar
ticken 14,5 ms, med 3 063 djur 166,9: omkring 10 ms i grund och 51 µs
per djur och tick. 150 år är 1 314 900 tick.

| population | ms per tick | 150 år |
|---|---|---|
| omkring 100 djur | 14,5 | 5,3 timmar |
| 3 000 djur | 167 | 2,5 dygn |
| 8 192 djur (`fauna.max_antal`) | ~430, framskrivet linjärt | ~6,5 dygn |

Den tredje raden är den som gäller. I 150-årsförsöket natten till 6
december (`runs/natt-150-0427/`, fyra frön, efter 0427) nådde tre frön
taket på 8 192 djur efter 3,5, 6,5 och 8,5 år, och det fjärde hade
7 409 djur efter 9,5 år; inget frö kom längre än 9,5 år på åtta timmar,
med 3,7–5,6 s per tick vid taket (fyra körningar samtidigt, med
`--stats`, alltså inte på lika villkor med talen ovan). En 150-årskörning
står alltså vid taket nästan hela tiden. Förbehåll: ticken är inte mätt
vid 8 192 djur, och tätare flockar kan göra kostnaden mer än linjär;
med `--stats` anropas instrumentens krokar per djur och en del av
vinsten går tillbaka. Att populationen går i taket är i sig en fråga
för regleringen (`docs/design-regleringen.md`), inte för farten.

**Läget 6 december** (3 000 grundare i `oppen6-256`,
`runs/takter/cprofmanga.py`, efter 0431): omkring 380 ms per tick.

| del | andel av tiden |
|---|---|
| beslutspasset | 32 % |
| `plan_actions` | 29 % (omkring 58 µs per djur) |
| rörelsen och betet | 21 % |
| synen | 11 % |
| kroppens efterarbete | 11 % |
| följandet | 9 % |
| budgetens mål | 5 % |

Den gamla och den nya profilen ligger i `runs/fart3000/`.

**Läget 5 december:** `oppen6-256` omkring 290 ms per dygn (dygn 15–25,
91 djur), mot 390 före 0405 och 536 när timticken infördes (0398).

## 3. Världens position och årstiden — *Byggt*

**Världen ligger *på* en breddgrad; den spänner inte över flera.** På den
öppna regionen kommer temperaturen per månad, regnet och fuktigheten ur
planetens klimat på positionen. Kontinentaliteten härleds där ur planetens
årsamplitud (`docs/geologin-och-vattnet.md` 3.1, 0523–0524). Sinusen nedan
gäller torusen och världar utan scenario. Där anger scenariot `latitud` och
`kontinentalitet` (förval 48,0 och 0,55), och `klimat.py` härleder ur dem tre
tal en gång vid världens tillkomst (7014):

```
årsmedel       T_mean = 25,93 − 49,20·(φ/100)² + k·(4,83 − 50,35·(φ/100)²)   residual 1,96 °C
amplitud       T_amp  = (4,51 + 21,73·k) · sin|φ|                            residual 2,13 °C
eftersläpning  2,0 − 1,0·k månader
```

Koefficienterna är **anpassade**, inte härledda: sjutton stationer från
Singapore till Jakutsk, höjdkorrigerade till havsnivå med 6,5 °C/km. Förvalet
ger 10,9 °C ± 12,2 — ett tempererat inlandsklimat. Negativ latitud inverterar
årstiden. Kända svagheter står i `klimat.py`: maritim amplitud på hög latitud
underskattas (Bergen 6,8 mot formelns 3,9), och kontinentalitet nära 1 vid
ekvatorn extrapolerar. Nederbörden härleds inte ur positionen.

Luftens temperatur är en **skalär i tiden**, `World.T_air =
T_mean + T_amp · sin(2π(t − eftersläpning)/year_len)`, och cellens temperatur
är `T_air + _T_offset[cell]`, där den statiska modifieraren bär höjden. Hur
temperaturen och nederbörden verkar per cell — lapse rate, orografi,
tillväxtgrind — ägs av `docs/geologin-och-vattnet.md` §3.

Fotoperioden har två läsare: sömnen, som vaknar och somnar med solens upp-
och nedgång (`klimat.solens_upp_och_nedgang`, 0391), och blomningsklockan,
som väger värmen med dagslängden (`World.dagslangd_h`, 0505, floran 4.2).
Florans ljusbudget läser den inte; 7022 (fotoperioden med ljusbudgeten som
läsare) är öppen. Dygnsamplituden saknar läsare.

### 3.1 Latituden som cellfält — *Falsifierat*

Modellen hade trettio grader mellan pol och ekvator över världens rader.
Jordens meridionella gradient är 0,003 °C/km; även 4096 rader, 38 km, ger
0,11 grader. Latitudbanden, polarhavet och kontinentallutningen mot polerna
föll därför i 7013 och 7018. **Latituden ska inte återinföras som cellfält.**
Den kan bara komma tillbaka som regionfält i ett omland (§6).

**Kvarleva:** `Grid` bygger fortfarande `cell_lat` och `band_lat` med
formen `(1 + cos(2π·rad/h))/2` från 0112, och `n_bands`/`bands_of_cells`. Ingen
del av världen eller biologin läser dem; läsarna är viewerns bandmedel och
`calibrate.py`. 7015 sade att `cell_lat` skulle dö i 7017, som blev en
dokumentpatch utan kod.

### 3.2 Rumsliga temperatursignaler som finns på den här skalan — *Förslag*

Höjdgradienten är den enda som är byggd, och vid dagens relief (53 m i
`f6-256`) ger den 0,2 °C (968a195). **Kalluftsdränering** — inversioner på
5–10 grader i sänkor klara nätter, med motsatt tecken mot lapse rate — och
**sluttningsriktning** är verkliga på hundratals meter och därmed på modellens
skala. Båda är egna mekanismer och väntar enligt
`docs/geologin-och-vattnet.md` §9.

---

## 4. Kadensklasserna — *Byggt*

Ett världsfält har både en ägare och en kadens. Ägaren säger vem som skriver;
kadensen säger hur ofta fältet behöver röras. **En tom cell ska vara billig**,
av samma skäl som en organism utan en kapacitet inte ska kosta något för den.
Principen står i README.md; ett pass skrivs mot fältets kadensklass från
början.

| klass | form | instanser i `world.py` |
|---|---|---|
| **statisk** | skalär tills något varierar fältet rumsligt; promoveras en gång till array | `elevation` (skalär i platt värld, array med terräng), `_T_offset`, dräneringsnätet; `rain_input`, `spring_input`, `infiltration`, `evaporation` som skalärer, lästa bara av den platta världens hydro |
| **profilberoende** | profil längs en koordinat plus valfri per-cell-modifierare | ingen instans. Klimatet har profillängd ett: `T_air` plus `_T_offset` |
| **glest dynamisk** | aktiv mängd; inaktiva celler exakt noll; pass arbetar mot mängden | `detritus` och `detritus_structure`, `carcass` och `carcass_structure`. Tröskel `_DETRITUS_EPS`; aktiveringar slås ihop en gång per tick |
| **tätt dynamisk** | fullt svep | `nutrient` (diffusion i `transport_pass`), `soil_water`, `water` |
| **nätverksdynamisk** | tätt men riktat; varje cell rörs en gång i `flow_order` | `discharge` |
| **härledd vid läsning** | beräknas när den läses | `surface_level`, `submerged`, `flow_strength`; `temperature_field()` bara för visning |

Kontraktet för glesa fält prövas av `invariants.check_sparse_fields`, **men
bara för förnan** — kadavret bär samma maskineri utan invariant.

**Spatialindexet** följer samma princip (`organism_store.rebuild_spatial_index`):
glest CSR över bebodda celler, ingen term i `n_cells`, numba-kärna sedan 0207.
Andra anropet per tick är no-op när ingen flyttat.

**Mätt (Steg 3, en miljon celler):** världens `step()` 14,41 → 0,047 ms per
tick, målet var storleksordningen 10. Bilden ändrades medvetet när näringen
blev tätt dynamisk och hydro kom; hydro vid 65 536 celler kostar 0,65 ms
(0204).

### 4.1 Glesning av hydro — *Falsifierat som behov*

Kadensskissen planerade en aktiv front för hydro, validerad mot en tät
referens. Den motiverades av att ett tätt grannflöde skulle kosta för mycket.
Jämviktslösningen kostar 0,68 ms vid 262 144 celler, mindre än laplacianen i
`transport_pass`, och 7011 **utgick**. Tas bara upp igen om en mätning i
realistisk skala visar att hydro binder.

---

## 5. Randen: från torus till öppen region

**Världen är ett utsnitt ur ett landskap som fortsätter** (användarens
beslut 3 december). Torusen och skålen ska bort, och hav kan ligga utanför
regionen. Hur bygget ska gå till står i 5.3. Tills det är klart beskriver
5.1 koden som den är, och 5.2 varför den inte räcker.

### 5.1 Hexagonal torus — *Byggt, avvecklas*

`grid.py`: spetsiga hexagoner med radoffset (odd-r), udda rader en halv
cellbredd åt höger. Världen wrappar i båda led; antalet rader måste vara jämnt,
annars matchar halvcellsförskjutningen inte vid sömmen. `distance()` prövar
torusens nio translationer; `cells_within()` är bredden-först i grannmatrisen.
Ingen het loop utanför `Grid` använder rad eller kolumn — geometrin syns bara
när `neighbor_idx` byggs och i `cell_of_many`.

Torusen är ett provisorium, men ett ärligt: ett periodiskt randvillkor säger
att landskapet fortsätter och att det som lämnar liknar det som kommer in. En
hård rand vore sämre — en vägg utan andra sida. Havet ligger som världens
basnivå i en bred bassäng mitt i kartan (`terrain._default_shapes`), vilket
gör att dräneringen terminerar inuti världen trots torusen.

### 5.2 Sömmen är en vattendelare — *Mätt* (3 december)

Torusens motivering ovan förutsätter att randen är en plats som alla andra.
Standardterrängen gör den till något annat. Havsbassängen
(`terrain._default_shapes`) ligger mitt i världen med radien 0,72 L, och
avståndet till den tas wrappat (`_wrapped_delta`) och är som störst 0,5 L.
Bassängen når därför aldrig sin kant: den högsta linjen ligger på sömmen,
där profilen har en knäck. Sömmen blir en ås runt hela världen, och världen
blir en skål med havet i botten.

Uppmätt på 256² med `f6-256`s terrängparametrar (`generate_elevation` och
`drainage.build` direkt, utan simulering), tre frön:

| | frö 1 | frö 2 | frö 3 |
|---|---|---|---|
| medelhöjd på sömmen / i mitten (20×20 celler) | +15 m / −5 m | +17 m / −3 m | +15 m / −7 m |
| havsceller på sömmen | 0 | 0 | 0 |
| flödespilar som korsar sömmen | 295 av 52 429 | 359 av 52 574 | 280 av 52 430 |
| största uppströmsarea som korsar / störst i världen | 500 / 11 984 | 837 / 9 806 | 605 / 10 676 |

Världen är alltså hydrologiskt ett slutet avrinningsområde med en låg ås
längs randen, och bara källbäckar korsar den. Utvecklad är torusen ett
regelbundet gitter av likadana innanhav med 2,7 km mellanrum, vilket är vad
bilden visade från höjden före 0322 (`docs/bilden.md` 11.3).

Därmed bär torusen och skålen tre saker som ett utsnitt inte skulle ha:
den **slutna massbalansen** (havet är enda sänkan, ingenting kommer in), ett
**genflöde som går runt i sig självt** (ett djur som lämnar i öster kommer in
i väster i samma population) och ett **hav som skalar med världen** (vid
2048² ett innanhav på kilometerskala, inte en basnivå utanför regionen).

### 5.3 Den öppna regionen — *Beslutat* (3 december)

Användarens val 3 december, efter 5.2. Formen ligger fast. Hur omlandet ser
ut på andra sidan randen (§6) avgörs senare, och i synnerhet om havet utanför
ska finnas konkret eller bara statistiskt. Besluten här är gjorda så att båda
svaren passar.

**1. Randen är en spökring.** Regionen omges av en ring av randceller, en
cell bred. De ligger i grannmatrisen och i de fält som läses genom den, men
de simuleras inte: ingen planta, inget djur, inget markvatten. De bär
randvillkoret, alltså höjd ur terrängfältet, halter och flöden in och ut.
De heta passen förblir fria från masker, eftersom varje cell i regionen
fortfarande har sex grannar. Randcellen är också gränssnittet mot omlandet,
cell för cell, oavsett om omlandet blir konkret eller statistiskt.
Rumsliga frågor klipps vid regionen, eftersom randen inte är livsmiljö
(`cells_within`, och sökningen efter en artfrände att möta). Det som ser ut
över randen speglas däremot (0333–0335): spridningens landning, rotanspråken
och synens sektorfält. Omlandet är statistiskt likt randbandet.

*Byggt i `Grid` (0323); kopplat till världen och vattnet i 0326
(`varld.rand: oppen`) och till populationen i 0333–0336.* `Grid(rand="oppen")`
numrerar randcellerna efter regionens (`n_cells` till `n_total`; 6(R + 1)
stycken kring sexhörningen) med centrum i `ring_center_x/y`. `neighbor_idx` behåller en rad per
regioncell och pekar in i ringen; randcellerna har inga egna rader. Fyra pass
läser fält genom grannmatrisen (höjden, näringens diffusion, avrinningen och
florans anspråk), och bara de fälten får längden `n_total`. Det som ligger
utanför regionen är `-1` i `cell_of`, `cell_of_many`, `cell_from_rowcol` och
`cells_within_many`, och `cells_within` klipps.

**1b. Regionen är en sexhörning.** *Beslutat 3 december, byggt i 0339.*
Regionen är cellerna inom hexavståndet `radie` R från mittcellen,
3R² + 3R + 1 celler (R = 36 ger 3 997, nära 64²). Varför:
- Dess sex sidor följer gittrets tre radriktningar, så en spegling över
  vilken sida som helst avbildar cell på cell. Rektangelns sidor möttes i
  sicksack, där fröspeglingen lämnade ±9 % radvis (0334).
- Den är en cirkel i gittrets eget avstånd, samma mått som `cells_within`
  och synens räckvidd. Hörnet ligger 15 % längre från mitten än sidans mitt,
  i rektangeln 41 %.
- Omkretsen per yta är 7 % kortare än kvadratens, så utbytet över randen är
  mindre i förhållande till regionens eget liv.
- Sexhörningar täcker planet, vilket en atlas av regioner (P11) kan bygga på.

*Byggt:* `Grid(radie=R, rand="oppen")` lägger sexhörningen i en omslutande
ruta om (2R + 1)² platser, som ger positionerna och bildens rutnät. Cell-ID
räknas radvis genom regionens celler, och `cell_row`/`cell_col` och
`rc_cell` översätter mellan cell och plats. Speglingen (`_spegla_rc`) är en
glidspegling i kubkoordinater, som avbildar ringens rad på randraden cell
för cell, och en punkt utanför ett hörn speglas två gånger. Omlandets
fönster (`drainage.omland`) är fortfarande en rektangel kring rutan. Rutans
hörn utanför sexhörningen är omland som allt annat bortom randen. Scenariot
anger `varld.radie`, och `bredd` och `hojd` är fel på den öppna regionen.

*Mätt* (`runs/oppen-vatten/froprov_hex.py`, R = 36, jämnt bestånd, 400 frön
per moder):
- Med speglingen får randen 0,998–1,002 frön per cell och moder på avstånd
  0–5 celler, mot 1,000 inne i regionen. Tappade frön gav 0,746.
- Var och en av de sex sidorna, utom hörnen, ligger på 0,993–1,008 vid
  spridningslängden 1,5 cellbredder och på 0,973–1,033 vid 4. Cellernas
  slumpspridning är 0,05.
- De sex hörncellerna får 0,82–1,04, i medel 0,92 (0,75–1,07 och 0,87 vid
  4). Hörnen är 120°, och speglingarna sluter sig inte där som i
  rektangelns 90°-hörn. Inom två celler från hörnen är medlet 1,000.
- `oppen6` går 400 tick, och invariantsviten godkänns med näringsdrift
  −4,6·10⁻¹². Torusen `liten6` är bitidentisk mot 0338.

**2–4. Terrängen, havet och det som rinner** ägs av geologin och står i
`docs/geologin-och-vattnet.md` 2.1. I korthet: terrängen är ett fält över
planet och regionen ett fönster i det, havsnivån är absolut, och vatten,
urlakning och sediment går ut över randen där terrängen faller utåt.

**5. Det som sprider sig slumpmässigt möter en spegel.** Omlandet är i
första steget statistiskt likt regionens randband. Det som sprids
slumpmässigt har därför nollflöde över randen i förväntan:

- **Näringens diffusion** har nollgradient mot randen (Neumann). *Byggt
  (0332):* laplacianen tas över grannarna i regionen, så varje par bidrar
  lika och motsatt, och massan bevaras exakt (2·10⁻¹⁶ efter 2 000 pass).
- **Rotanspråken** som når ut över randen speglas. *Byggt (0333):*
  `Grid.neighbor_idx_spegel` ersätter en randgranne med cellen själv, alltså
  spegelbilden över randen, och tillväxten läser den i båda vägarna.
- **Fröna** som landar utanför speglas tillbaka över randen. *Byggt (0333,
  rättat i 0334):* `Grid.cell_of_many_speglad` ger punkten dess cell i det
  obegränsade rutnätet och speglar cellens rad och kolumn över randen.
  *Mätt* med ett jämnt bestånd (`runs/oppen-vatten/froprov.py`):
  randcellerna får i medel 0,999 frön per moder mot 1,000 inne i regionen.
  Tappade frön hade gett 0,746. I rektangeln var över- och underkanten
  exakta. Vänster- och högerkanten var sicksackformade, eftersom varannan
  rad är förskjuten en halv cell, och där växlade randcellerna radvis mellan
  0,90 och 1,09. Sexhörningen (1b, 0339) har bara raka sidor. För frön är
  det samma sak som ett inflöde från ett omland där randbandets plantor
  står spegelvända, eftersom ett frö inte har någon identitet förrän det
  landat.
- **Djuren** behåller sin identitet, och för dem är spegeln ett utbyte och
  inte en reflektion. Ett djur som lämnar regionen är en **utvandrare**: det
  lämnar modellen och bokförs, men det dör inte. **Invandrare** kommer in
  över randen som nya individer med nya id. **Beslutat 4 december**
  (ersätter beslutet 3 december om utvandringens medeltakt): invandringen
  är ett flöde ur en population i omlandet, inte en spegel av utvandrarna.
  Omlandets randband har eget tillstånd, och randen är sluten: en
  utvandrare läggs till bandet, och en invandrare tas ur det. Bandets
  täthet dras mot landskapets, ett årsmedel av regionens och bandets
  täthet tillsammans. Invandrarna dras ur regionens levande djur.

  *Utvandringen byggd (0335):* ett djur vars förflyttning slutar utanför
  regionen står kvar på sin sista plats under resten av ticken. Det betar
  inte, och efter rörelsen lämnar det modellen (`Population._utvandra`).
  En diande unge följer med sin mor. Kroppens kväve bokförs som förlorat
  över randen (`World._nutrient_utvandrat`). Synens sektorfält läser
  spegelcellen bortom randen (`Grid.cell_of_many_spegel`,
  `cells_within_many(spegel=True)`), medan sökningen efter en artfrände
  bara ser riktiga djur. *Mätt:* i `oppen6` (64², 640 m) går 9 av 40 djur ut
  redan första ticken, och efter 50 tick är 38 utvandrade och 2 döda.
  Regionen är liten mot djurens dagliga sträcka på 100–280 m.

  *Invandringen byggd (0336), ersatt av 0371:* takten är utvandringens glidande medel med
  fönstret `invandring_fonster_man` = 1 månad (valt), biaskorrigerat
  eftersom medlet startar från noll. Antalet per tick är Poissonfördelat.
  Platsen är en randcell vald jämnt längs randen, och en ny om cellen står
  under vatten. Randbandets fördelning är de djur som nyss gått ut över
  randen. Invandraren är en spegelbild av en slumpvis vald utvandrare från
  fönstret: samma ålder, massa, reserv, slitage och skada, och arvsmassan
  muterad som hos en avkomma. Den får ett nytt id, och könet dras på nytt.
  Kroppens kväve bokförs som tillfört (`World._nutrient_invandrat`).
  *Mätt* i `oppen6`: populationen står på 40–68 djur i 400 tick, och
  ungefär 11 djur per tick går ut och lika många kommer in (4 367 ut,
  4 455 in).

  *Mätt 4 december* (`runs/randen/randen.py`, frö 1, 400 tick):
  **antalen balanserar**: 1 550 in mot 1 507 ut i `oppen6`, och 512 in
  mot 468 ut i `oppen6-256`. **Men invandrarna studsar tillbaka.** En
  invandrare sätts på en randcell med slumpvis riktning, och synen ser
  spegelcellerna bortom randen som om de vore regionen. I `oppen6-256`
  gick hälften ut igen inom en tick och 79 % inom tio. I `oppen6` gick
  1 472 av 1 550 ut igen, med en tick i median. Utbytet är alltså till
  största delen samma djur fram och tillbaka, och få invandrare når in i
  regionen. **Nedgången kommer inte från randen:** grundarna svälter, 41 av
  80 inom 8 tick i `oppen6-256`, och på torusens `liten6` 23 av 40 inom 14
  tick. Invandrarna är kopior av utvandrarnas kroppar och svälter på samma
  sätt (65 av 512 inom 9 tick). Spegeln bär in det bestånd som finns och
  kan inte rädda ett som svälter. Det är avsett.

  *Omlandets randband byggt (0371,* `Population._step_invandring`*):*
  - **Bandet** har ytan `A_ute = L · w` och tätheten `ρ_ute`. `L` är
    omkretsen av den regelbundna sexhörning som har regionens yta, och
    `w = √(4·D·τ)` är sträckan djuren sprider sig på τ, med
    `D = ⟨d²⟩/(4·dt)` ur djurens förflyttning per tick (glidande medel med
    fönstret τ). Det antar oberoende steg; kursens persistens gör `w` till
    en underskattning. Mätt: `w` ≈ 300 m, bandet 0,7 km² kring `oppen6`
    och 2,6–3,3 km² kring `oppen6-256`.
  - **Randen är sluten.** Varje utvandrare ökar `ρ_ute` med `1/A_ute`, och
    varje invandrare minskar den lika mycket.
  - **Bandet är inte slutet.** Dess födslar, dödsfall och utbyte med
    landskapet längre ut står som en relaxation mot landskapets täthet
    `ρ_land` med τ = `invandring_fonster_man` (en månad, valt).
  - **Landskapets täthet** är ett glidande medel över `landskap_tau_man`
    (tolv månader, användarens val) av `(N_inne + ρ_ute·A_ute) /
    (A_inne + A_ute)`. En utvandring ändrar den inte; födslar och dödsfall
    gör det. Antagandet är att det osynliga landskapet i medel och på lång
    sikt liknar regionen och bandet, och det brister när regionen inte
    gör det: en fattig region får för lite påfyllning. Den riktiga
    skattningen kommer med omlandets egen biologi (§6).
  - **Inströmningen** är flödet över en linje från djur med slumpvis
    riktning, `J = ρ_ute · d̄ / π` per längdenhet och tick, där `d̄` är
    medelförflyttningen över alla djur. Hela randen får Poisson(`J·L`)
    invandrare, högst bandets antal.
  - **Invandraren** är en ny individ mallad på en slumpvis levande individ
    i regionen: arvsmassan muterad som hos en avkomma, och massa, reserv,
    slitage, skada och ålder kopierade. Är regionen tom tas mallen ur ett
    dagligt stickprov över det senaste året. Platsen är en randcell vald
    jämnt längs randen. Kursen är cosinusfördelad kring randcellens
    inåtnormal, eftersom ett djur som korsar en linje har den
    fördelningen.

  *Mätt 4 december* (frö 1, 400 tick, `runs/randen/randen.py` och
  mätskript för remsan innanför randen):
  - **Utflödet följer samma lag som inflödet, men lokalt.** Djuren står
    3,6 gånger tätare än medel inom 20 m från randen och 0,47 gånger
    längre in än 400 m. Med medeltätheten ger formeln en tredjedel till en
    femtedel av det uppmätta utflödet. Med tätheten vid randlinjen stämmer
    den, och bandets täthet (5,7/km²) ligger nära remsans. Randen är
    alltså i lokal balans, och regionen töms eller fylls inåt.
  - **Det omedelbara studsandet är borta.** Av invandrarna gick 15 % ut
    inom en tick (förut 53 %), men 76 % inom tio, i båda scenarierna. Ett
    djur som korsar en linje i en slumpvandring korsar den med stor
    sannolikhet tillbaka. Det gäller åt båda hållen och räknas med i
    flödet, så det är inte ett fel.
  - **Omsättningen** över randen sjönk till omkring en tredjedel: i
    `oppen6` 825–1 103 in på 400 tick mot 1 243–3 020 på HEAD (frö 1–4).
  - **Beståndet** i `oppen6`, medel över tick 100–400, är 20–27 djur mot
    13–33 på HEAD (frö 1–4). I `oppen6-256` är det 14 och 36 mot 72 och
    31 (frö 1–2). HEAD:s 72 i frö 1 bars av den gamla återkopplingen:
    studsande invandrare räknades som utvandrare och höjde takten, så att
    3 746 kom in. Med bandet töms `oppen6-256` frö 1 till 9 djur, eftersom
    dödsfallen (38) och de få födslarna (3) inte bärs av randen. Landskapet
    följer regionen nedåt med ett års fördröjning.

  **Beslutat 4 december (användaren): invandring i grupp.** En flock
  korsar en linje tillsammans. Mallen blir en levande individ i regionen
  och dess flock, och gruppen kommer in tillsammans vid samma randcell.
  Bandets bokföring är oförändrad: varje medlem tas ur bandet.

  *Byggt i 0390* (`Population._grupp_ur`, `_knyt_grupp`):
  - **Gruppen.** Varje levande kamrat i mallens `_flock` följer med, med
    sannolikheten lika med mallens affinitet till den. Bandet är alltså
    lika starkt som sannolikheten att gå tillsammans, och ingen tröskel
    behöver väljas. Kamraterna dras i id-ordning.
  - **Antalet.** Poisson(`J·L`) räknar individer som förut, och den sista
    gruppen kortas till det som återstår.
  - **Platsen och kursen.** Gruppen har samma randcell och samma kurs.
    Mallen står i cellens mitt och de andra i en skiva med cellens inre
    radie kring den.
  - **Relationerna.** De nya känner varandra som förlagorna gjorde:
    affiniteten kopieras, och var kamraten sågs senast är platsen där
    gruppen kom in.
  - **En tom region** har bara stickproven, och deras flockar finns inte
    kvar. Där är gruppen en individ.

  *Mätt* (`runs/p0390`, 400 tick, mot HEAD 0389):
  - **Grupperna:** 1,1–1,4 djur i medel och högst 7. 21–46 % av
    invandrarna kom i en grupp (`oppen6-256` frö 1–4).
  - **Födslarna:** 341 → 294 i `oppen6` frö 1–12 och 256 → 226 i
    `oppen6-256` frö 1–8.
  - **Bruset:** frönas sd är 13 födslar per frö, så skillnaden mellan två
    summor har sd 65 respektive 52. Skillnaden ligger inom den.
  - **Kontrollerna** ger också färre födslar: grupper där medlemmarna inte
    känner varandra 269, och samma medlemmar vid var sin randcell 304.
  - **Sammanhållningen** i `oppen6-256` frö 1–4: par kvar inom 50 m efter
    tio tick, summerat, 1,71 → 1,92.

En hård rand, en vägg som djuren studsar mot, görs inte (§8).

**6. Massbalansen blir öppen med konton.** Den hårda invarianten (näringen
inom 1e-9) fortsätter att gälla, med två nya termer: det som lämnar över
randen och det som kommer in (invandrarnas kroppar). Kontona byggs i samma
steg som det första flödet över randen (§6.3).

**7. Geometrin behåller radoffset.** Utan wrap faller kravet på ett jämnt
antal rader, och invändningen mot romben i `grid.py` likaså (§6.6). Romben
är därmed bara en prestandafråga och hör inte till det här paketet.
Avstånd blir vanliga euklidiska och hexavstånd, utan torusens nio
translationer.

**8. Latituden lämnar `Grid`.** `cell_lat` och `band_lat` är en planet på
torusen som ingen modellkod läser (§9). Klimatet läser latituden som skalär
ur scenariot (§3).

**Ordningen** står i `TODO.md` P10. Stegen 1–3c byggdes bakom en
scenarionyckel (`varld.rand: torus | oppen`, förval torus) och bitprovades
på torusen. **Användarens beslut 3 december:** torusen tas bort nu, utan
krav på bitidentitet mot den. Jämvikterna i den öppna världen får bli
andra än på torusen.

### 5.4 Världen är en planet — *Beslutat* (3 december)

Användarens val 3 december, efter mätningen i 0327: ett fraktalt fält över
ett oändligt plan ger varken hav eller ett rimligt sjölandskap
(`docs/geologin-och-vattnet.md` 2.1). Av två alternativ valdes en konkret
planet framför en region som bara bär sitt läge mot kusten.

**1. Ett frö är en planet.** Terrängfröet bestämmer ett klot. Två regioner
med samma frö ligger på samma klot och kan vara grannar, och ett annat frö
är en annan planet. Det skärper "ett frö är ett landskap" (geologin 2.1)
utan att ändra det.

**2. Regionen är ett plant utsnitt ur klotet.** Regionen ligger i
tangentplanet vid sin position, latitud och longitud, med norr uppåt.
Höjden räknas mot havsnivån, så krökningen påverkar inte avrinningen, och
planet är exakt för vattnet. Avvikelsen i läge är av storleksordningen
(d/R)², omkring 10⁻⁴ för hundra kilometer. Regionens innehåll, med celler,
grannmatris och spökring, är oförändrat från 5.3.

**3. Planeten beskrivs, den simuleras inte.** Höjden är en funktion av
punkten på klotet, och den räknas där den behövs: i regionen, i randen och
i omlandet. Det som går över tid är bara regionen. Plattornas rörelse tar
miljoner år och simuleras inte; planeten är dess resultat, alltså var
skorpan är kontinental och var den är oceanisk. En grov karta över hela
klotet får räknas för bilden eller för omlandet, men ingen modell läser den
tick för tick. Kostnaden är några sekunder och några tiotal MB vid start,
och ingenting per tick (skattat, inte mätt).
*Användaren vill riva upp punkten (10 december): tektoniken som process,
körd en gång per frö före tiden, som GCM:en. Förslaget och besluten står i
geologin 2.2, "Tektoniken som process vid tillkomsten" (0536). Föreslagen
lydelse: planeten simuleras en gång, innan tiden börjar, och det som går
över tid är bara regionen.*

**4. Hierarkin är klotet, omlandet och regionen.** Omlandet (0327) får
grövre upplösning ju längre ut det når, ända till kusten. Floden i det har
då en verklig basnivå, havet, på ändligt avstånd. Det ersätter omlandet med
fast bredd i full upplösning, som var mätinstrumentet. §6 läses i det
ljuset: grovregionerna i 6.1 är planeten, statisk och envägs.

**5. Positionen ger klimatets randvillkor.** Regionens latitud kommer ur
dess position och inte ur en fri skalär. Den är fortfarande en skalär för
hela regionen (§3, §7.3), eftersom regionen är liten. Kontinentaliteten
härleds ur planetens årsamplitud på positionen, ur en GCM (geologin 3.1,
0524), och är inte fri.

**6. Positionen anges som latitud och longitud i scenariot**, med ett
atlasverktyg vid sidan av (användarens val 3 december). Fröet bestämmer var
kontinenterna ligger, så en plats med vissa egenskaper måste letas upp.
Atlasverktyget ritar fröets planet och föreslår platser efter kriterier som
latitudband, avstånd till kusten och höjd. Man väljer, och positionen
skrivs in, så att fröet och positionen tillsammans är en exakt plats som
inte beror på någon sökalgoritm. Scenariots `latitud` blir positionens
latitud, och `fonster_rad`, `fonster_kol` och `medelhojd` går.

**7. Planetens radie är jordens**, 6 371 km, som konstant (geologin 2.2).

Skorpans form och konstanter står i geologin 2.2. **Öppet:** omlandets
upplösningsnivåer. Ordningen står i `TODO.md` P10.

---

## 6. Regionen och omlandet — *Förslag*

*7016 och 7017 var dokumentpatchar. Första nivån, randen mot omlandet, är
beslutad i 5.3: spökringen, terrängfältet över planet och spegeln. Omlandets
avrinning i full upplösning är byggd (0327). Havet utanför regionen är
konkret: världen är en planet (5.4), och grovregionerna nedan är dess
statiska beskrivning. Resten av formen, med inflödet, kontona och
migrationen, avgörs av användaren.*

### 6.1 Idén

Den detaljerade världen — allt som i dag är modellen — blir en **region** i ett
grovt rutnät av regioner utan inre upplösning: *one-way nesting*, som klimat-
och hydrologimodeller gör. Regionen behåller allt. Varje grovregion bär ett
fåtal skalärer — höjd, latitud, nederbörd, temperatur, bördighet, möjligen en
faunatäthet och en genpoolssammanfattning (medel och varians per locus). Tio
tusen regioner med tio fält är 800 kB; **lagret är gratis, kopplingen kostar.**

```
rutnät à 1024²   utsträckning       latitudspann   meridionell ΔT
 16x16            176 x 152 km        1,4°           0,46 °C
100x100         1 100 x 953 km        8,6°           2,86 °C
256x256         2 817 x 2 440 km     22,0°           7,32 °C
```

### 6.2 Vad det löser

- **Uppströms.** Regionen är i dag hela sitt eget avrinningsområde, och en flod
  kan aldrig bli större än regionens nederbörd. Inflöde vid randceller från
  högre grannregioner är ett tal per randcell. Den starkaste och billigaste
  posten.
- **Latituden på rätt skala.** Tre grader kräver tusen kilometer. Som
  regionfält är latituden, regnskuggan och kontinentaliteten verkliga.
- **Genflödet.** Grundarflaskhalsen är mätt (effektiv populationsstorlek fem;
  i p91 tog två grundarlinjer av tjugo 73 % av avkommorna). Enligt Wrights
  tumregel räcker en migrant per generation för att hålla
  ihop delpopulationer — flödet får vara mycket glest.

### 6.3 Farorna

- **Två biologier.** En grovregion bär **produktivitet, inte population**:
  ingen individ och ingen evolution utanför den detaljerade regionen.
- **Tvåvägskoppling** är där riktiga modeller får artefakter. Envägs tills en
  mätning kräver annat.
- **Massbalansen.** Näringsbalansen är i dag hård invariant inom 1e-9. Den kan
  bli sluten på systemnivå, men bara om grovregionerna har **konton** och inte
  bara egenskaper; konton hör till samma steg som det första flödet över
  randen.
- **Skalfelen.** En region om 1024² är 1 048 576 celler; varje flöde över
  gränsen bär kvoten, och en storhet som inte kan uttryckas i modellens enheter
  märks som kalibrerad.

### 6.4 Formen

Grovregionerna ska sitta i ett **hexagonalt gitter** — sex likvärdiga grannar.
En hexagon kaklar inte av hexagoner (rot-7-hierarkin vrider drygt 19° per
nivå), men en **60-graders romb** i axialkoordinater kaklar exakt och bildar ett
triangulärt gitter med sex grannar. Omlandet blir då ett `Grid` till.

7017 gick längre och föreslog att **också den detaljerade regionen** blir en
romb: med `id = q + r·m` blir grannarna sex konstanta förskjutningar
(`±1, ±m, +1−m, −1+m`), radpariteten försvinner, och en numba-kärna slipper
läsa `neighbor_idx` (6,3 MB vid 262 144 celler, större än L2). Regionen blir
då en parallellogram, och viewern måste hantera det. **Påståendet om
snabbhet är inte mätt.** Se den öppna motsägelsen i §6.6.

### 6.5 Ordningen, om det byggs

0. **Den öppna regionen** (5.3, beslutad): spökringen som randvillkor,
   terrängen som fält över planet, mynning ut och spegel för det som sprids.
   Torusen faller här.
1. **Statiskt omland, envägs**: höjd, latitud, nederbörd, temperatur.
   Levererar inflöde vid randceller och dräneringsriktning ut. Planeten
   (5.4) ger höjden utanför regionen; det som kostar är avrinningen över
   omlandet, i grövre upplösning ju längre ut. Bräddhöjden vid randen är
   byggd i full upplösning (0327).
2. **Konton** för vatten och näring i omlandet, så att balansen sluter sig på
   systemnivå.
3. **Migration** med genpool från grannregionerna.
4. **Tvåvägs**, bara om en mätning kräver det.

Havet är inte inbakat i dräneringskoden. Med 5.3 är havsnivån absolut och
kan ligga utanför regionen, och avrinningsnätet rotas i randen. Med 5.4 är
havet planetens.

### 6.6 Öppet

- **Rombens förenlighet med kontinuerlig rörelse.** `grid.py`s docstring
  förkastar romben för den detaljerade världen: *att gå rakt uppåt och wrappa
  skulle förflytta en i sidled — en osynlig drift utan biologisk motsvarighet*.
  Invändningen gäller wrap på torus och faller med 5.3. Romben är därmed en
  ren prestandafråga för regionen (`neighbor_idx` slipper läsas), och
  påståendet om snabbhet är inte mätt. Den hör inte till P10.
- **Regionstorleken** blir med ett omland en modelleringsfråga — var gränsen
  mellan upplöst och aggregerad ekologi går — och inte bara vad maskinen orkar.

---

## 7. Låsta beslut — *Beslutat*

1. **Cellen är 100 m², längdenheten 10 m.** Varje ny storhet får enhet i den.
2. **Tidsenheten är månaden, ticken ett dygn** (0250, `world.DYGN`), och varje
   nytt pass prövas mot `dt`.
3. **Världen ligger på en breddgrad.** Latitud och kontinentalitet är skalärer i
   scenariot; klimatet härleds en gång ur dem.
4. **Varje världsfält har en kadensklass**, och pass skrivs mot den.
5. **Världen är ett utsnitt** (3 december): en öppen region med spökring,
   terrängen ett fält över planet, havsnivån absolut (5.3). Torusen och
   skålen avvecklas i P10.
6. **Världen är en planet** (3 december): ett frö är ett klot, regionen ett
   plant utsnitt vid sin position, och planeten beskrivs men simuleras inte
   (5.4).

## 8. Vad som inte görs

- **Latitud som cellfält**, i någon form (§3.1).
- **Glesning av hydro** utan mätning som kräver den (§4.1).
- **Longitud som klimatvariabel.** Longituden är en del av regionens
  position på planeten (5.4), men klimatet läser den inte.
- **En hård rand**, en vägg som djuren studsar mot. Randen är mynning och
  spegel (5.3).
- **Torusen**, när P10 är klar. Den bär en sluten massbalans, ett genflöde som
  går runt i sig självt och ett hav som skalar med världen (5.2).
- **Evolverande grovregioner** i ett omland (§6.3).
- **Plattektonik som process.** Planeten är resultatet, inte rörelsen (5.4).
  *Ifrågasatt 10 december: en process körd en gång per frö är föreslagen
  (geologin 2.2, 0536).*

## 9. Mätpunkter

| mätpunkt | målvärde | status |
|---|---|---|
| världens `step()` vid en miljon celler | storleksordningen 10 ms | 0,047 ms (Steg 3, före tät näring och hydro) |
| glesa fält: inaktiva celler exakt noll | hård invariant, alla glesa fält | håller för `detritus` och `carcass` (0468) |
| klimatets residual mot stationerna | redovisad | 1,96 °C medel, 2,13 °C amplitud (7014) |
| faunans fart mot kroppen | biomekanisk, `v ∝ M^0,2` | håller (0219) |
| beslut per sträcka | ett beslut per synvidd | **nej**: ett per tick, p90-steget 10,6 cellbredder |
| florans biomassa per cell mot verkliga ekosystem | inom gräsmarkens 100–400 g/m² | **nej**, ~46 g/m² |
| rumslig temperatursignal | märkbar för floran | **nej**, 0,2 °C (968a195) |
| fält utan läsare i `Grid` | inga | `cell_lat`, `band_lat` läses bara av viewern och `calibrate.py` |
| körning med `dt ≠ 0,02` | utvärderad | gjord i 0250: utfallet är **inte** tidsstegsinvariant |
| hela modellen över 256x256 | körd | 1024² startad och körd 21 tick utan fauna (0296, 9.1), profilerad 63 tick efter planeten (0473); 2048²: avrinningsnätet byggs sedan 0325 (11 s); hela världen inte startad |
| uppstart vid 1024² | — | 124 s före 0300, varav 93 % sådden plantvis; 37 s efter 0300 och **28 s** efter 0301, på ledig maskin (9.1) |

### 9.1 Större världar — *Mätt* (2 december)

**Ticken** (0296, `f6-1024-utan-fauna-jamvikt` frö 1, mitt i transienten
efter jämviktsstarten): 2,8–3,8 s per tick vid 1024² mot 49–61 ms vid 256²,
alltså 3,6 gånger mer per cell. Minnet når 7,4 GB. Var tiden går är P8 steg
1.

**Uppstarten** (cProfile runt `build_population`, `runs/prof/uppstart-1024.*`;
200 s under profilen mot 124 s utan, så andelarna är det som gäller):

| del | tid under profilen | andel |
|---|---|---|
| `_seed_flora_jamvikt`, varav | 186 s | 93 % |
| — `_init_flora_slot`, 3 milj. anrop | 103 s | |
| — `genetics.init_organism_traits`, 3 milj. anrop | 43 s (i föregående) | |
| — fenotypens skalärfunktioner (`trait_unit` 39 milj. anrop, `buoyancy_from_structure`, `flora_*`) | merparten av resten | |
| `jamvikt.drivare` (markvattnet utan växter, 730 hydropass) | 22 s | 11 % |
| terrängen (`generate_elevation`, två gånger) | 13 s | 6 % |
| avrinningsnätet (`drainage.build`, två gånger) | 9 s | 4 % |

(Delarna överlappar: `drivare` och terrängen ligger delvis inne i sådden.)
Sådden initierar plantorna **en och en i Python**, med arvsmassa och
fenotyp per planta. Det är den enda delen som växer med antalet plantor
snarare än cellerna. Att sätta upp plantorna som arrayer i ett svep, med
samma slumptal i samma ordning, skulle ta bort det mesta. Terrängen och
avrinningen byggs två gånger, eftersom jämviktsskattningen bygger en egen
värld för markvattnet utan växter.

**Efter 0300** (sådden som arrayer, bit för bit samma store) är uppstarten 48
s vid 1024² och 2,2 s vid 256². Profilen (42 s under profilen): sådden
omkring 6 s, jämviktsskattningens markvatten 22 s (en andra värld med
terräng och avrinning, 11 s, och 730 hydropass, 11 s), huvudvärldens terräng
och avrinning omkring 11 s, och startnäringens bokföring 3 s. (48 s mättes
med en annan körning på maskinen; samma kod tar 37 s på ledig maskin.)

**Efter 0301** kopierar jämviktsskattningens värld terrängen och nätet ur
simuleringens värld: 28 s vid 1024² och 1,7 s vid 256², bit för bit samma
start. Kvar är de 730 hydropassen för markvattnet utan växter (omkring 11 s)
och huvudvärldens terräng och avrinning.

### 9.2 Profilen vid 1024² efter planeten — *Mätt* (7 december, 0473)

P8 steg 1. `oppen6-1024-utan-fauna` frö 1 (1 049 617 celler, 3,64 miljoner
plantor ur jämviktsstarten), `runs/takter/florprofil.py`: uppstarten under
cProfile, sedan en vecka uppvärmning, 28 tick utan profilerare och 28 med.
Maskinen körde samtidigt sex enkeltrådade florakörningar.

**Ticken** utan profilerare: 7,3 s i medel, median 183 ms, längst 52,6 s.
Floran går i veckotakt, så sex tick av sju kostar världens pass och ett
kostar allt annat. Under profilen (214 s för 28 tick):

| pass | tid | andel |
|---|---|---|
| fröspridningen (`_dispersal_system_flora`), varav | 192 s | 90 % |
| — landningsplatsen för alla frön (`_landningsplats`: cellens rad och kolumn, `_pos_to_rowcol`) | 79 s | |
| — passets egna rader (spridningsavstånd, urval, mutation) | 45 s | |
| — förnafallet från fröna (`excrete_cells`) | 17 s | |
| — `dispersal_scale` och `establish_p` över alla frön | 26 s | |
| — de etablerade plantorna, en och en (`_add_or_create_flora_in_cell`, omkring 30 000 per vecka) | 11 s | |
| tillväxtpasset (`_tillvaxt_flora_numba`) | 11 s | 5 % |
| inkomstpasset | 4 s | 2 % |
| världens pass (hydro, nedbrytning, sediment, transport) | 5 s | 2 % |

Kostnaden vid 1024² är alltså **antalet frön**, inte plantornas tillväxt:
varje frö får en landningspunkt, en cell och en etableringschans innan
urvalet. Det är P8 steg 4 (sålla fröna före landningen), och det ska före
kadensen och rutorna. Etableringens Pythonväg per planta är den andra,
mindre delen.

*Byggt efter profilen:* landningsplatsen räknas bara för fröna som
etablerar sig (0474, bitlik); spridningspasset vid 256² 1 195 → 909 ms.
Landningspunkten, etableringschansen och förnan räknas frö för frö i två
numbakärnor (0486, bitlik; `flora_growth.fro_platser` och `fro_utfall`).
Potensen, cosinus och sinus stannar i numpy, eftersom numpys AVX-512-`power`
skiljer i sista biten från libm. I `oppen6-256-utan-fauna`, med omkring två
miljoner frön per vecka, gick spridningen −22 % och ticken 89,2 → 71,1 ms.
Etableringarna initieras satsvis med såddens `_init_flora_slots` (0487,
bitlik; mutationen och sloten en och en, näringen per barn efteråt): ticken
52,8 → 40,7 ms. Kvar i passet: cosinus och sinus med platskärnan och
målcellen.

*Sållningen mätt (0490), inte byggd.* Trängseln kan bara höja
halvmättnaden, så chansen i en tom cell, `p_max` (halvmättnaden
`ESTABLISH_HALF`), är ett exakt tak. Frön som dras mot `p_max` och sedan
godtas med `p/p_max` ger samma etablering i fördelning. I
`oppen6-256-utan-fauna`, 100 år med frö 1 och 2, passerar 0,3–0,5 % av
fröna före omslaget vid år 40 och 1,4–1,8 % efter (37 000–42 000 av
2,1–2,9 miljoner per vecka, från 103 000–136 000 mödrar). Av de passerade
godtas 16–46 % före omslaget och 0,5–3 % efter. Landningen skulle alltså
krympa 55–300 gånger. Kvar per moder blir ett binomialdrag och
förnan från de bortsållade fröna. Var den förnan läggs är ett beslut
(`TODO.md` 4): förnan utsmetad med kärnans vikter inom 5 L kostar 19–29
cellskrivningar per frö och är dyrare än i dag.

**Uppstarten** under profilen: omkring 450 s, mot 28 s efter 0301. Planeten
(0329–0330) gjorde terrängen dyr: `terrain.hojd_klot` tar 170 s per anrop
och anropas två gånger (regionen och omlandet), och omlandets avrinning
(`drainage.omland`) 244 s inklusive sitt anrop. Jämviktsstarten tar 73 s,
varav markvattnet utan växter 21 s. Minnet når 2,9 GB efter uppstarten och
8,2 GB under ticken.
