# nep-process — Krönika

*Projektets historik och patchlogg. Den här filen hette TODO.md fram till
29 november 2026. Den aktuella arbetsplanen står i `TODO.md`. Här fortsätter
patchloggen: varje ny patch får en rad i tabellen under Steg 7 och en sektion,
nyaste överst, precis som förut. Planen från juli (Del A–D) och de öppna
punkterna i tabellen är historik. Det som fortfarande gäller av dem är
sorterat in i `TODO.md`, avsnitt 6.*

---

# Utvecklingsplanen från juli 2026

*Juli 2026. Kompletterar arkitekturmanifestet i README.md: manifestet beskriver vad vi bygger, det här dokumentet var vi står och vad som kommer härnäst.*

---

## Sammanfattande bedömning

Arkitekturen rör sig åt rätt håll. Fauna har en verklig passkedja, världen har primära fält och en delegerande `World.step()`, och store:n bär mer tillstånd än tidigare.

Men det finns ett systematiskt glapp mellan manifestets mekanismer och koden: **kapacitetsmodellen finns som arrayer och driver ingenting.** Samtliga kapacitetsfält har noll läsare, med ett undantag. Ontologin är deklarerad, inte verksam.

Världslagret har samtidigt fått fält utan dynamik och utan konsumenter: `nutrient` allokeras och rörs aldrig, `transport_pass()` returnerar noll, `decomposition_pass()` har `dM_nutrient_from_detritus = 0.0` hårdkodat, `flow_strength` nollställs varje tick. Skelettet är rätt byggt — det är bara tomt, och tomrummet växer.

Näringskretsloppet är sedan Steg 4 slutet hela vägen runt, fauna inräknad, och prövas som hård invariant. Det som återstår i steget är kalibreringen — och den är nu meningsfull, eftersom poolen inte längre fylls på av en bokföringsbugg.

---

# Del A — Målsättningar

Manifestets principer formulerade som prövbara påståenden om vad koden ska kunna.

**A1. Enhetlig ontologi.** Skillnaden mellan växt och rovdjur är kapacitetsprofilens värden, inte klasstillhörighet.

**A2. Kapaciteter kostar.** Underhålls-, aktiverings- och strukturkostnad. En kapacitet som är noll ska varken kosta energi eller CPU.

**A3. Enkla organismer är billiga.** Tiotusentals enkla samtidigt med hundratals komplexa.

**A4. Fasbaserad exekvering.** Systempass mot förberedda, immutabla delmängder. Pass arbetar mot arrayer, inte objekt.

**A5. Dataorienterad kärna.** SoA, minimal kärna, subsystemstate i separata tilläggsarrayer.

**A6. Abstrakt geometri.** `Grid` är den enda plats där geometrin existerar.

**A7. Fysik / värld / biologi som skilda lager.**

**A8. Lokal upptäckt.** Ingen global iteration.

**A9. Levande primärproduktion.** Floran konkurrerar, differentierar sig, koevolverar.

**A10. Emergent beteende som primärt evolutionärt mål.**

**A11. Terrängburen hydrologi.** Primära fält, forcing-fält, delegator, hydro över topografi, `detritus` ersätter `C`.

---

# Del B — Status

| # | Målsättning | Status |
|---|---|---|
| A1 | Enhetlig ontologi | Deklarerad, inte verksam |
| A2 | Kapaciteter kostar | Saknas |
| A3 | Enkla organismer är billiga | ~50–100× från mål |
| A4 | Fasbaserad exekvering | Delvis — passkedja finns, delmängder saknas |
| A5 | Dataorienterad kärna | Delvis |
| A6 | Abstrakt geometri | Delvis, försämras med varje nytt världsfält |
| A7 | Lagerseparation | Strukturellt på plats |
| A8 | Lokal upptäckt | **Uppfylld** |
| A9 | Levande primärproduktion | Strukturellt ja, funktionellt nej |
| A10 | Emergent beteende | **Uppfylld i mekanik** |
| A11 | Hydrologi | Etapp A klar, B och C tomma |

## B1. Kapacitetsprofilen är kopplad till ingenting

Läsare respektive skrivare per kapacitetsfält i `OrganismStore`:

```
uptake_capacity     0 läsare     growth_capacity     0 läsare
dispersal_capacity  0 läsare     sense_radius        0 läsare
sense_rate          0 läsare     mobility            0 läsare
attack_capacity     0 läsare     repair_capacity     0 läsare
flood_tolerance     0 läsare     buoyancy            0 läsare
genome_idx          0 läsare     repro_capacity      1 läsare
```

Detta är kärnpunkten i hela analysen. A1 och A2 är inte delvis implementerade — de är inte implementerade. Det finns ingen plats där en kapacitets underhållskostnad skulle kunna dras, eftersom ingen kostnadsfunktion känner till kapaciteterna.

`age` har tre läsare och `energy_cap` en, vilket är verklig progress från Fas 4.

## B2. Fauna: verklig passkedja, halvmigrerat tillstånd

`Population.step()` kör sex namngivna fauna-pass med explicita batch-objekt mellan sig — `_step_metabolism_system`, `_step_sense_system`, `_step_decision_system`, `_step_move_system`, `_step_body_system`, `_step_interaction_system`. Den generella per-tick-speglingen via `write_agent()` är borta; den anropas bara vid init och födsel. `Body.step()` är intakt som fysiologikärna men anropas från ett eget pass.

Det är verklig arkitektur och motsvarar manifestets Fas 4-ordning. Tillståndet är däremot bara delvis migrerat, i tre lägen:

**Genuint store-ägda:** `age`, `repro_cd`. Skrivs i passen, läses därifrån.

**Speglade från Body:** `mass`, `energy`, `energy_cap`, `damage`, `wear`. En synkhjälpare kopierar från `a.body.*`. `Body` är source of truth. Ärligt men omigrerat.

**Gestationscache:** `gestating`, `gest_M`, `gest_E_J`, `gest_M_target`. `Body` äger dem fram till Steg 6b, eftersom `gest_M` ackumuleras inne i `Body.step()`:s energibudget där fostermassan också belastar buren massa. Store-fälten är en envägscache för de slotbaserade reproduktionsgrindarna, skriven via `_write_gestation_to_store()` och bevakad av en invariant.

## B3. Aktiva delmängder finns inte

Ingen förekomst av delmängdslogik. Per tick körs tre fulla Python-loopar över `range(store.n)` i florapassen, plus `rebuild_spatial_index` — som anropas **två gånger per tick** och själv innehåller två fulla loopar. Kostnaden skalar med kapaciteten, inte med antalet levande organismer.

## B4. Floran är en per-cell-biomassa i organismform

Tre observationer som tillsammans betyder att A9 ännu inte har prövats:

**Max en floraindivid per cell.** `_add_or_create_flora_in_cell()` adderar massa till befintlig flora i målcellen; ny slot allokeras bara om cellen är tom. Ingen konkurrens inom cell.

**Ingen begränsande resurs.** Logistisk tillväxt mot individens egen `flora_adult_mass`, grindad på temperatur. Ordet `nutrient` förekommer inte en enda gång i `population.py`. `uptake_capacity` beräknas vid födsel och läses aldrig.

**Ingen dödlighet.** Ingen wither, ingen senescens. Flora försvinner endast genom att ätas ner under en tröskel.

Konsekvensen är mätbar. Körning, 40 000 tick, `size=64`, `max_pop=256`, seed 1:

```
tick        fauna   flora   capacity
    0          12     128        256
20000          21     194        256
30000          16     323        512
40000           3     529       1024
```

Floran växer monotont, och sedan store:n blev dynamiskt växande finns inget som hejdar den — det arkitektoniska taket är borta och inget ekologiskt har ersatt det. Seed 2 och 3 över 20 000 tick ger samma monotona floratillväxt (till 172 respektive 233) med stabil fauna, så faunanedgången i seed 1 är en sen händelse som inte är belagd som systematisk.

Fas 2:s valideringsfrågor — *uppstår stabila florapopulationer? differentierar sig florastrategier via selektion?* — har därmed aldrig fått ett meningsfullt svar. Selektionstrycket är för svagt för att differentiera något: allt som växer överlever tills det äts.

## B5. Skalningsmålet är 50–100× bort

Uppmätt, 12 fauna, varierande store-kapacitet:

```
flora  130  ->   3.96 ms/tick
flora  517  ->   7.59 ms/tick
flora 2074  ->  19.81 ms/tick
```

Marginellt ungefär **8 µs per floraindivid och tick**. Extrapolerat till 10 000 flora: ~80 ms/tick. A3 kräver att siffran ner under en mikrosekund, vilket är vad vektoriserade array-pass ger.

## B6. Geometrin — och fältrepresentationen bakom den

`grid.py` är oförändrad sedan fas 3. `grid.neighbors()` har noll anropare. Fyra `np.roll`-laplacianer kvar i `abiotic.py`. Sjutton direkta koordinatläckor utanför `Grid` (`rowcol_of`, `bilinear_*`, `grid.size`).

Det avgörande talet: **elva 2D-fält** med formen `(s, s)` i `world.py`. Temperaturen är en radvektor `Ty[row]`, och på hex finns ingen rad. Hexbytet begränsas alltså inte av passlogiken utan av fältrepresentationen, och varje nytt världsfält som tillkommer före cellindexeringen ökar konverteringskostnaden linjärt.

## B7. Traitsemantiken

Locuskartan ägs korrekt av `phenotype.py`, som definierar `_T_*` för samtliga 32 loci med flora på 25–31. Skalningsintervallen låg tidigare duplicerade i `population.py` med hårdkodade heltalsindex; det är löst i Steg 0.

## B8. Testinfrastruktur

`run_headless.py` kör utan pygame med exitkod vid invariantbrott. `invariants.py` prövar nio invarianter: slotbokföring, speglingen mellan `Body` och store, arrayernas indexdomäner, `cell_idx`-konsistens, id-unikhet och id→slot-bijektion, finita och icke-negativa storheter, spatialindexets integritet, `Agent.store_slot`-bindning, samt näringsbalansen.

Näringsbalansen är hård sedan faunabudgeten stängdes. Massbalansen förblir diagnostik och ska så förbli: flora bygger merparten av sin vävnad ur luft och faunans kol lämnar kroppen som koldioxid, så total massa kan aldrig sluta sig. Det som cirkulerar är näringen.

## B9. Genomet

Manifestet anger 8–16 loci initialt. Faktiskt `n_traits = 32`. Bör antingen accepteras skriftligt eller åtgärdas.

---

# Del C — Ordningsfrågan

## Näringskretsloppet före hydro

Det ligger nära till hands att bygga hydro först: det är den svåraste world-processen och tvingar fram rätt lagerindelning. Men hydro har inga konsumenter. `flood_tolerance` och `buoyancy` läses inte, passiv drift är uppskjuten, framkomlighet likaså.

Vi behöver inte spekulera om vad som händer när man bygger produktion utan konsumtion — det har redan hänt med `nutrient`, som ligger allokerat och orört.

`nutrient` och `detritus` har däremot en konsument som väntar och en defekt som behöver dem. Kedjan **död → detritus → nedbrytning → näring → upptag → tillväxt → betning → död** är den minsta slutna slingan i modellen, och den kan byggas utan hydro. Den ger samtidigt:

- den första verkliga läsaren av ett kapacitetsfält (`uptake_capacity`)
- selektionstryck som kan differentiera florastrategier — Fas 2:s hypotes blir prövbar
- ett ekologiskt tak på floran i stället för inget tak alls
- en sluten massbalans, vilket gör ledgern till en hård invariant i stället för diagnostik

Och hydro blir lättare efteråt: när `nutrient` redan transporteras över topologiska grannar med tvåstegsmetod är hydro samma mönster med en annan drivande gradient.

## Hex före ekologin

Manifestet säger att hex ska komma när `Grid`-abstraktionen är ren, så att geometriombyggnad inte blandas med biologisk kalibrering. Villkoret handlar om att de två arbetena inte ska överlappa — inte om att geometrin ska komma sist.

Just nu finns nästan ingen ekologisk kalibrering att skydda: floran är degenererad, näringskretsloppet finns inte, hydro är tomt. Faunans fysiologi är kalibrerad, men den är geometrioberoende — energi, massa och skada bryr sig inte om cellform.

Byter vi geometri efter att ekologin kalibrerats får vi göra om kalibreringen. Grannantalet går från 4 till 6, `cells_within(1)` från 5 celler till 7, och diffusions- och spridningstakter skiftar med dem. Det är dubbelarbete som kan undvikas.

Men inte som nästa handling. Det dyra med hex är inte hexgeometrin utan fältrepresentationen. Byter vi `Grid`-implementation i dag måste `world.py`, `population.py`, `agent.py` och viewern ändras — vilket per planens eget mätkriterium betyder att abstraktionen inte bär bytet. Vi skulle konvertera kvadratbunden 2D-kod till hexbunden 2D-kod.

**Därför: cellindexerade fält först, hex omedelbart därefter, all ekologi sedan i slutgeometrin.**

Bilinjär sampling har ingen naturlig hexmotsvarighet och bör tas bort snarare än översättas. Det är i linje med manifestet, som säger att biologin ska arbeta via cell-ID och aldrig direkt mot råa koordinater. En förenkling, inte en uppoffring.

---

# Del D — Plan

## Steg 0 — Stabilisering och mätbarhet

- ~~Headless entrypoint utan pygame-import.~~ **Klart.**
- ~~Invariantsvit som smoke test.~~ **Klart.**
- ~~Gemensam organism-id-rymd för flora och fauna.~~ **Klart** — fynd från sviten.
- ~~Indexdomäner vid dynamisk store-tillväxt.~~ **Klart** — latent krasch när `capacity` sammanföll med `n_cells`.
- ~~Floras traitsemantik flyttad till `phenotype.py`.~~ **Klart.**
- ~~Arbetsgrenen insmält i `main`.~~ **Klart.** Långlivade parallella grenar är avvecklade som arbetssätt.
- ~~Entydigt ägarskap för gestationstillståndet.~~ **Klart** — `Body` äger, store speglar envägs, divergens fångas av invariant.

**Steg 0 är avslutat.** `python run_headless.py --ticks 12000 --check-every 500` kör grönt, och inget fält har två skrivare.

## Steg 1 — Cellindexerade fält och grannmatris

*Förutsättningen för hex. Blir dyrare för varje världsfält som tillkommer.*

- ~~Alla världsfält blir platta arrayer med längd `n_cells`.~~ **Klart** — samtliga elva plus `T_cell` och `g_cell`.
- ~~Temperatur blir ett per-cell-fält i stället för `Ty[row]`.~~ **Klart** — latitudprofilen kommer från `Grid.cell_lat`.
- ~~`Grid` får en förberäknad grannmatris.~~ **Klart** — `neighbor_idx` `(n_cells, k)` int32 med mask, plus `cell_lat`, `cell_center_x/y`, `cell_of_many` och `wrap_pos_inplace`.
- ~~Bilinjär sampling avvecklas.~~ **Klart** — perception, konsumtion, temperatur och kadaverdeposition läser celler. `bilinear_*` borta ur både `world.py` och `grid.py`.

**Steg 1 är avslutat.** World och biologi refererar inte längre rad, kolumn eller `[y, x]`. Kvarvarande rutnätsberoende är isolerat till `World._as_2d()` med dess enda anropare `World.C`, samt `Ty`/`gy`-egenskaperna — alla tre finns bara för viewer och simlog, och avvecklas i Steg 2.

Mätt: 0 träffar på `rowcol_of`, `cell_from_rowcol`, `grid.size` och `bilinear_*` utanför `grid.py`, viewern och simlog.

## Steg 2 — Hex

- ~~`Grid` implementeras om med hexgeometri.~~ **Klart.** Spetsig hexagon med radoffset, jämnt radantal, cellarea exakt 1 så att täthetsstorheter bevaras.
- ~~Grannmatrisens generering ger sex grannar per cell.~~ **Klart.**
- ~~`distance()` blir hexavstånd, `cells_within(r)` ger 1, 7, 19 … celler.~~ **Klart.** `cells_within` byggs med BFS i grannmatrisen; `distance` med kubkoordinater och torusens nio translationskandidater, validerad mot BFS.
- ~~Viewern översätter cell-ID via `Grid` och ritar hexceller.~~ **Klart.** Varje pixel slås upp mot sin cell via `cell_of_many`, vilket gör renderingen geometriagnostisk.
- ~~`Grid` tar `width` och `height` separat.~~ **Klart.** Hexvärlden är aldrig kvadratisk i kontinuerliga enheter, och radoffset kräver jämnt radantal.
- ~~Latituden görs periodisk, `lat = -cos(2π·r/H)`.~~ **Klart.** Den linjära profilen gav ett enda kallt band som wrappade, med en 24-gradig säsongsdiskontinuitet mitt i sig — ingen isolering plus ett artefakt. Den periodiska ger två kalla band åtskilda av två tempererade zoner, med motfasiga årstider.
- ~~Världsstorleken sätts till 64 × 256 som standard.~~ **Klart.** Periodisk latitud halverar bandbredden, så H=128 hade bara återställt nuläget medan H=256 fördubblar sträckan pol till ekvator. `--size N` finns kvar för kvadratiska världar.

**Steg 2 är avslutat.**

**Klart när:** allt utanför `grid.py` och viewern är oförändrat. Krävs större ändringar i world eller biologi är Steg 1 inte färdigt, och felet ska rättas där.

**Utfall:** geometribytet ändrade enbart `grid.py`. Kriteriet höll. Efter viewerns omskrivning har `world.C`, `Ty`, `gy` och `_as_2d` inga anropare kvar och är borttagna — det sista kvadratberoendet är ute ur `world.py`.

**Uppmätt vid klimatbytet:** sömmen går från 24,10 °C till 0,02 °C vid 64×256, och största steg mellan intilliggande rader från 2,24 till 0,96 °C — gradienten blir alltså både sammanhängande och jämnare än med den linjära profilen. Andel agenter som byter klimatband under livstiden faller från 79 % till 50 %.

## Steg 3 — Världens kadensmodell

*Förutsättningen för en stor värld. Underlag: `docs/arkiv/varldens-kadensmodell.md`.*

Terrängburen hydrologi kräver en värld stor nog att bära höjdskillnader och vattendrag. Vid en miljon celler kostar världspasset ~26 ms per tick, och ungefär 15 av dem är representationsfel snarare än beräkning: temperaturen räknas om per cell trots att den bara beror på latitud, decomposition sveper hela världen för att multiplicera nollor, och samtliga fält lagras som arrayer trots att de är rumsligt konstanta.

- ~~Varje världsfält får en deklarerad **kadensklass**.~~ **Klart** — statisk, profilberoende, glest dynamisk eller tätt dynamisk.
- ~~Statiska fält sveps aldrig och lagras som skalär.~~ **Klart** — `elevation` och de fyra forcing-fälten. `surface_level`, `submerged` och `flow_strength` beräknas vid läsning i stället för varje tick.
- ~~Klimatet blir en profil per latitudband.~~ **Klart** — `T_band`/`g_band` med längd `n_bands`, lästa via `Grid.band_of_cell()` och `bands_of_cells()`.
- ~~`detritus` blir glest dynamiskt med aktiv mängd.~~ **Klart** — kontraktet att inaktiva celler är exakt noll prövas av `invariants.check_sparse_fields()`.
- ~~Ledgern underhålls inkrementellt.~~ **Klart** — hydro och decomposition räknar sina termer ur den aktiva mängden respektive analytiskt ur det konstanta tillskottet, utan fulla summeringar.

**Steg 3 är avslutat.** Världspasset vid en miljon celler gick från 14,4 ms till 0,047 ms — målet var storleksordningen 10.

```
                   före      efter
temperature_pass   2,02  ->  0,010 ms
hydro_pass         6,12  ->  0,000 ms   (0,17 med regn)
decomposition      3,78  ->  0,029 ms   (1480 aktiva celler)
hela step()       14,41  ->  0,047 ms
```

Bilden ändras i Steg 4, där `nutrient` blir tätt dynamiskt och transport införs. Det är avsiktligt: den klassen finns för fält där fullt svep är genuint motiverat.

~~Kadensklasserna ska in i manifestet innan hydro byggs.~~ **Klart i 7001** — README.md har nu ett eget avsnitt, och en femte klass tillkom när hydro fick sin form: **nätverksdynamisk**, ett fält som är tätt men riktat och rörs en gång per cell i en förberäknad ordning.

Glesning av hydro självt är däremot sannolikt onödig. Den motiverades av att ett tätt grannflöde skulle kosta för mycket, men jämviktslösningen i Steg 7 kostar 0,68 ms vid 262 144 celler — mindre än den täta laplacianen i `transport_pass`. Punkten flyttas till Steg 7:s sista patch och görs bara om en mätning kräver den.

## Steg 4 — Näringskretsloppet

- ~~`detritus` blir ensam source of truth.~~ **Klart.**
- ~~`decomposition_pass()`: `detritus → nutrient` plus förlustterm.~~ **Klart**, och per fraktion: labilt och strukturellt material bryts ner med var sin takt, räknade ur massa och strukturandel utan ett andra fält.
- ~~`transport_pass()`: diffusion via grannmatrisen, tvåstegsmetod.~~ **Klart.** Massbevarandet är exakt av strukturella skäl; `nutrient` lagras i float64 för att avvikelsen ska hamna kring 1e-15 i stället för 5e-7.
- ~~`uptake_pass()` med `uptake_capacity` som begränsning.~~ **Klart** — kapacitetsmodellens första verkliga läsare. Fusionerad med tillväxten, eftersom upptaget avgör exakt hur mycket tillväxt som kan betalas.
- ~~Floran får dödlighet.~~ **Klart.** Senescens med förhöjd risk för individer långt under vuxenmassa, så att groddplantor utan näring försvinner.
- ~~Flera floraindivider per cell.~~ **Klart.** Varje frö blir en egen individ; antalet begränsas av näringen, inte av en regel.
- ~~Substratets strukturandel.~~ **Klart.** `structure` som gemensamt locus med fem konsumenter: energitäthet, betningsutbyte, nedbrytningstakt, näringskostnad vid uppbyggnad och exkrementets sammansättning. Se `docs/arkiv/substratets-struktur.md`.
- ~~Exkretion.~~ **Klart.** Icke assimilerad massa återförs som detritus, mer strukturrik än födan.
- ~~Sluten näringsbudget över fauna.~~ **Klart.** Reserven bär massa som är en del av kroppen, tillväxt och gestation kräver material 1:1 ur reserven utöver syntesarbetet, och förbränningens näring utsöndras till cellen. `check_nutrient_balance()` är hård invariant.
- Kalibrering mot mätpunkterna. **Återstår** — se överlämningsanteckningarna nedan. Punkten låg först i Steg 2 men flyttades hit: `transport_pass()` returnerade noll, så det fanns ingen diffusion att kalibrera, och att finjustera floras spridningstakt i en modell utan mortalitet vore att kalibrera fel sak. Hela tillväxtdynamiken byter karaktär här ändå.

### Substratets struktur

*Underlag: `docs/arkiv/substratets-struktur.md`.*

När floran får mortalitet hamnar dött växtmaterial i samma `detritus` som kadaver. För att asätare och detritivorer ska kunna differentiera sig bär detritus en ärvd egenskap i stället för att delas i två fält — ett typfält vore just den artgräns manifestet säger att vi inte kodar.

Egenskapen är **strukturandel**: hur stor del av vävnaden som är segt bärande material — lignin och cellulosa hos växter, kitin och ben hos djur — mot lättomsatt protein, socker och fett. Samma tal beskriver båda ontologierna, vilket är vad manifestet kräver.

Manifestets `digestibility` utgår. Den har ingen uppsida: ingen organism vinner på att vara lättare att äta, så selektionen driver den mot noll och axeln dör. `defense` lämnas orörd — aktivt avskräckande är inte samma sak som passiv seghet.

Följande konsekvenser införs i det här steget, alla med omedelbara läsare:

- `structure` som locus, gemensamt för flora och fauna
- byggkostnad i tillväxt: strukturmaterial kostar mer energi per kilo massa
- energitäthet: strukturmassa lagrar ingen användbar energi, så reserven per kilo sjunker
- nedbrytningstakt som avtar med strukturandel
- näringsfrisättning som följer nedbrytningen, alltså utdragen i stället för pulsad
- betningsutbyte per kilo som sjunker med strukturandel

`detritus` får ett andra glest fält med massviktad medelstrukturandel i samma aktiva mängd och under samma kontrakt.

Underhållskostnad som *sjunker* med strukturandel, och matsmältningskapacitet på konsumentsidan, hör till Steg 6 tillsammans med övriga kapacitetskostnader.

**Krav på varje ny trait.** En trait med en enda konsekvens är ett reglage, inte en anpassning — selektionen hittar optimum och stannar. Diversitet uppstår först när samma tal har motverkande konsekvenser, så att olika nischer gynnar olika värden. Varje ny trait ska prövas mot det: kan den dras åt båda håll av olika selektionstryck? Kan den inte det är den antingen en konstant i förklädnad eller en axel som kommer att kollapsa.

**Klart när:** floran når ett stationärt tillstånd satt av näringstillgång; **närings**balansen sluter sig så att den kan bli hård invariant — total massa kan aldrig sluta sig, eftersom flora bygger merparten av sin vävnad ur luft och fauna växer ur en energibudget; det som cirkulerar är näringen; flora med olika `uptake_capacity` uppvisar mätbart olika överlevnad; och `structure` uppvisar spridning i stället för att kollapsa mot en ände.

Här får Fas 2:s ekologiska hypotes sitt första riktiga svar. Blir svaret nej — revidera floramodellen, inte kärnan.

## Steg 4b — Växternas livscykel

*Underlag: `docs/vaxternas-livscykel.md`. Ersätter den kvarvarande kalibreringspunkten i Steg 4: hela tillväxtdynamiken byter karaktär här, så att finjustera den gamla vore att kalibrera fel sak.*

Mätningen inför steget visade att flera mekanismer vi trodde var verksamma inte är det. `uptake_capacity` binder aldrig — noll av alla individer, fem tiopotenser från taket — och fördelningen inne i cellen sker mot tillväxtunderskottet i stället för mot upptagsförmågan. Flera flora per cell tilläts i 0032 men inträffar i 1,2 procent av cellerna, eftersom den första plantan tar hela flödet oavsett storlek. Den fria näringen ligger till 99,9 procent i obebodda celler medan bebodda är rentvättade till maskinprecision. Floran är alltså inte mätt utan svälter: 1,4 procent når vuxenmassa, medianplantan står på 26 procent. Och näringsekonomin är icke förnybar — `nutrient_init = 0`, tillförseln fem tusendels procent av stocken, förlusten tio procent per varv, vilket tömmer världen på 37 år simulerad tid.

- ~~**Rotarea som anspråk.**~~ **Klart.** `A = m / B_K` ur aktuell massa, härledd per tick, delning `A_i / max(1, ΣA)` med spill över grannringen för `A > 1`. Fullvuxna plantor ingår i anspråket men tar ingenting, vilket är det som låter ett bestånd hålla undan groddplantor.
- ~~**Näringsekonomin.**~~ **Klart.** Bördigheten ligger i `nutrient_init`, sådden debiteras marken, tillförsel och förlust är kalibrerade som par, `uptake_rate_max` är per areaenhet.
- ~~**Inkomst skild från allokering.**~~ **Klart.** `flora_reserve` och `flora_repro_pool` i kg näring, float64 av bokföringsskäl. Allokeringsandelen tar över `_T_GROWTH`, som blev ledigt när tillväxten blev inkomstbegränsad.
- ~~**Omsättning.**~~ **Klart.** Förnafall per tick i en takt som avtar med strukturandel, deponerat vektoriserat via `World.excrete_cells()`.
- ~~**Härledd livslängd**~~ **Klart** ur strukturandel, 7 till 138 månader. Svältdöden är emergent: den som inte växer snabbare än sitt förnafall krymper under `flora_min_mass_frac · B_K`. `flora_mortality` och `flora_seedling_mort_mult` utgår.
- ~~**Fröet.**~~ **Klart.** Propagulmassa som eget locus `_T_SEED_MASS` i absoluta tal, log-skalad över fyra tiopotenser; antalet ur poolen dividerad med den; etablering som Hillfunktion med exponent två på förrådet, halvmättnad växande med målcellens anspråkade area; apparatandel på det frigjorda `_T_DISPERSAL`; spridning ur en stretchad exponentialkärna i kontinuerligt rum via `grid.cell_of_many()`. Etableringsutfallet dras innan slots allokeras och förlorade frön blir förna i sin målcell.

**Efter 0056:** fröaxeln differentierar och rör sig. Medianen går från 6,6 till 120 gram över 4 000 tick medan p10 stiger från 0,33 till 37 — fördelningen samlas kring etableringsoptimum, alltså precis den inre optimum Smith–Fretwell förutsäger. Det är den första trait i modellen som bevisligen selekteras mot ett *inre* värde i stället för mot en ände.

Tre saker återstår att döma, och de kräver längre körningar än sandlådan bär:

- **Apparatandelen driftar neutralt.** p10/median/p90 ligger på 0,095/0,246/0,417 mot initieringens 0,07/0,247/0,429. Antingen tar avståndsvinsten och etableringsförlusten ut varandra, eller är syskonkonkurrensen för svag för att avståndet ska betala. Axeln är alltså införd men ännu inte verksam.
- **`structure` fortsätter mot taket**, 0,567 → 0,763 med p90 på 0,789. Oförändrat sedan 0055 och väntat: ljuset saknas.
- **Faunan går ned till ensiffrigt** mot 256 efter 0055. Floran är nu ett bestånd av många små plantor — 63 154 individer på 62 221 kg, alltså ett kilo i medel — och en betare som tar 1,8 kg per tick raderar hela individer. Systemet är dessutom inte i vila vid tick 4 000: floran växer fortfarande brant. Det behöver 40 000 tick att döma.
- ~~**Tillväxten begränsas av ett `min()` över resurser**~~ **Klart**, med näring som enda post, så att ljus kan läggas till utan att passet skrivs om. Temperaturgrinden sitter numera på upptaget i stället för på en logistisk term som ändå aldrig band.

**Efter 0055:** floran samexisterar på riktigt — 4,06 plantor per bebodd cell i medel, median 3, mest 49, och 79,8 procent av de bebodda cellerna har fler än en. Allokeringsaxeln bär en verklig fördelning (p10 0,30, median 0,48, p90 0,67) i stället för att kollapsa. Faunan går inte längre under: den når `max_pop` på 256 och stannar där, mot en topp på 135 följd av utdöende före steget.

**Men `structure` har kollapsat mot den vedartade änden** — median 0,771 av taket 0,85, p10 till p90 bara 0,690 till 0,789. Det var förutsett i `docs/vaxternas-livscykel.md`, men 0055 gjorde det värre snarare än bättre: axeln fick två *nya* uppsidor, lång livslängd och lågt förnafall, medan den snabba änden fortfarande saknar sin — hög tillväxt är ingen fördel när tillväxten är inkomstbegränsad och inkomsten följer arean, inte vävnadstypen. Seg vävnad är dessutom sex gånger billigare i näring per kilo. Strukturaxeln har alltså fyra uppsidor och noll nedsidor, och kommer att ligga i taket tills ljuset finns. **Den ska inte läsas som ett resultat.**

**Efter 0054:** floran når stationärt beteende satt av näring i stället för av `capacity`, och systemet svänger i stället för att växa monotont. Fauna toppar på 135 individer mot tidigare 29 och överlever till tick 11 000 mot tidigare 5 000, men kollapsar därefter och tar floran med sig ner. Det är boom–bust utan reglering: 0054 höjer produktionen men inför ingen återkoppling. Regleringen är 0055:s uppgift — mortalitet, omsättning och allokering — och faunans egen reglering är en senare fråga.

**Beslut som är låsta:** `M₁ = B_K = 11`, alltså elva gånger dagens växtlighet; area ur aktuell massa; livslängd härledd, inte eget locus; ljus uppskjutet.

**Klart när:** `uptake_capacity` binder mätbart, näring i bebodda celler skalar med obesatt area, floras stationära antal är oförändrat vid dubblad `capacity`, näringsstocken saknar monoton trend över 20 000 tick, och kostnaden per floraindivid ligger kvar under 1 µs.

**Döms inte här:** spridningen i vuxenmassa. Utan ljus är näringskonkurrensen symmetrisk, alla i en cell växer med samma relativa takt, och byggkostnaden i näring gynnar dessutom seg vävnad sexfaldigt. Storleksaxeln mäts men får ingen dom förrän ljuset finns.

## Steg 4c — Instrumentering av växtcykeln

*Litet, men förutsättningen för att 4b ska gå att döma. Tre av dess utfall kunde bara mätas med engångsprobar.*

- ~~Strukturandel, täthet och fröaxel i world-loggen.~~ **Klart** — `flora_mean_structure`, `flora_mean_seed_mass`, `flora_mean_apparatus`, `flora_per_cell`, `flora_cells_occupied`, `flora_reserve_total`, `flora_pool_total`.
- ~~Flöden och dödsorsaker.~~ **Klart** — `flora_shed`, `flora_died_age`, `flora_died_starve`, `flora_seeds`. Förnafallet syntes tidigare bara indirekt som att detritus växte, och dödsorsakerna inte alls.
- ~~Fjärde panelen i `live_world_plot.py`.~~ **Klart** — täthet, dödsorsak och förnafall. Panel tre visar nu allokering, frömassa och strukturandel med rätta etiketter; den sa fortfarande "tillväxttakt" och "spridningstakt" om loci som bytt jobb.
- ~~Världsparametrar på kommandoraden.~~ **Klart** — `--nutrient-init`, `--nutrient-input`, `--nutrient-loss-frac`, `--uptake-rate`. Bördigheten är ett härlett tal, men härledningen går inte att pröva utan att kunna variera den.

**Bördighetstestet** är nu körbart och är den viktigaste enskilda mätningen i planen: `--nutrient-init 0.64` mot standardens 0,32 ska ge omkring dubbel stående biomassa medan dynamikens *form* är oförändrad. Håller det är taket ekologiskt; håller det inte sitter det någon annanstans.

## Steg 5g — Bildrutorna blir dödbara och läsbara

- ~~`SDL_NO_SIGNAL_HANDLERS=1`.~~ **Klart.** SDL installerar egna hanterare för SIGTERM och SIGINT. I dummy-läge finns inget fönster att stänga, signalen tas emot och leder ingenstans, och processen gick inte att döda med `kill` — bara med `kill -9`.
- ~~Bara video och font initieras.~~ **Klart.** `pygame.init()` startade även ljud och joystick, därav ALSA-varningen. Rättat både i `run_headless.py` och i `viewer_pygame.py`; inget i viewern använder mixer eller joystick, så interaktiva körningar påverkas inte.
- ~~`--snapshot-crop X Y W H`.~~ **Klart.** Utsnitt i celler, så att en liten yta kan ritas stort. Vid skala 8 och 48×48 celler blir bilden 384 px och enskilda celler går att skilja åt.

Motivet: den första bildserien från en 256×256-värld i skala 2 var oläsbar. Detritusfältet på 178 000 till 255 000 kg mättade färgskalan så att allt blev rött, och med fyra pixlar per cell fanns ingen upplösning kvar för den variation som betyder något — `B` inom räckhåll har p10 = 0 kg mot median 20,8.

Det gick ändå att läsa två saker ur den: agenterna klumpar sig inte, utan ligger jämnt utspridda, och de sista överlevarna ser friska ut snarare än utmärglade. Båda stämmer med mätningarna.

`--snapshot-mode FLORA` finns redan i viewern och ritar floran utan detritusfältet.

## Steg 5f — Bildrutor från en huvudlös körning

*Rumslig fördelning går inte att läsa ur tidsserier. Viewern fanns men krävde ett fönster.*

- ~~`--snapshot-every` i `run_headless.py`.~~ **Klart.** Plus `--snapshot-dir`, `--snapshot-scale`, `--snapshot-mode`.

Samma ritkod som den interaktiva viewern, sparad till `t0000200.png` och så vidare. `render_frame.py` kunde redan rendera *en* bildruta men körde sin egen simulering fram till den — det gick inte att följa en pågående körning.

Pygame importeras först när första bildrutan begärs, och `SDL_VIDEODRIVER=dummy` sätts strax innan. En körning utan flaggan rör aldrig biblioteket, så den huvudlösa vägen är oförändrad.

## Steg 5e — Perceptionsfältet visar skottmassa

*Rättar ett fel som 0071 införde och som ingen mätning fångade förrän dödsorsakerna loggades.*

- ~~`flora_cell_mass` summerar `mass − flora_root_mass`.~~ **Klart.**

`flora_cell_mass` är fältet strålarna samplar. Det summerade **hela** växtmassan, alltså även rötter. Sedan 0071 stannar betningen vid roten, så djuret navigerade mot en signal som vid den uppmätta rotandelen 0,55–0,70 överdrev måltiden **två till tre gånger**.

Det är inte en fråga om att sensorn ska bedöma ätbarhet. Rötterna är under jord: de kan varken ses eller ätas, och samma horisont definierar båda. Att fältet visade dem betydde att sensorn rapporterade något fysiskt osynligt.

Tidpunkten stämmer med symptomet. Före 0071 var hela plantan ätbar och fältet korrekt. Efter blev svält den dominerande dödsorsaken — 60,2 procent av 221 dödsfall i p71b — hos djur som dog med floran på 47 000 individer omkring sig.

**Principbeslut infört i `docs/synens-axlar.md`:** sensorn detekterar, organismen tolkar. Diskriminering mellan flora, kadaver och artfrände är i dag gratis och felfri — tre färdigsorterade kanaler, alltså en sensor som redan dömt. Den ska bli en kapacitet med kostnad och med brus som gör misstag möjliga. Arbetet prioriteras inte nu, men premissen är beslutad så att Steg 6a slipper ta om frågan.

**Ogjort:** de två navigationsmätningarna — styr agenterna mot det de ser, och hinner de fram. De bör göras efter rättningen; att mäta navigationsförmåga mot ett fält som ljuger om måltiden ger ett svar som inte går att tolka.

## Steg 5d — Dödsorsak i life-loggen

*Använder befintlig infrastruktur. `LifeLogger` och `death_record` fanns redan; de var bara aldrig exponerade.*

- ~~`death_cause` sätts vid varje dödsväg.~~ **Klart.** Fem vägar i `Body.step()`: `damage`, `starvation`, `hazard`, `guard_pre`, `guard_post`, `guard_energy`.
- ~~`--life-log` i `run_headless.py`.~~ **Klart.** Ogrindad; händelserna är få jämfört med tickarna.

Skälet: i p71 dog 86 djur på fyrtio månader utan svält — katabolismen var 0,16 procent av intaget — och utan att åldersdöden borde ha slagit. Vi loggade födslar och dödsfall men aldrig varför, och dödsorsaken har gissats fel tre gånger i det här arbetet.

Två vakter kan dessutom döda agenter vid numeriska avvikelser, och de syntes inte alls i någon logg.

**Första mätningen, 4 000 tick:** 11 `damage`, 3 `unknown`, 1 `hazard`, noll svält och noll vaktdödsfall.

Två saker att notera. `damage` inträffar vid medianålder 57 månader, alltså långt under åldersdödens kalibrerade 121–153 — skadan kommer från ansträngning, köld eller svältstress, inte från klockan. Och `unknown` betyder att det finns minst en dödsväg utanför `Body.step()` som inte sätter orsaken; den bör spåras.

## Steg 5c — Betningshorisonten

*Betaren tar skott och lämnar rot. Ingen ny parameter, inget nytt locus — bara en åtskillnad modellen redan hade.*

- ~~`take = min(m − rot, amt)` i stället för `min(m, amt)`.~~ **Klart.** Den funktionella responsen räknar också bara skottmassa som tillgänglig resurs.

**Mätningen som ledde hit.** Betaren tömmer inte ett grannskap — den lämnar det två till sex gånger snabbare än den hinner: 18 tick att passera mot 44 att beta ner ett mediangrannskap på 20,8 kg. Men den tar `min(m, amt)` per *planta*, och medianplantan väger 0,197 kg mot en tugga på 0,907. Varje tugga svepte därför upp flera hela småplantor.

Det syns i p70: floran föll från 37 324 till 5 396 individer under betningstoppen, alltså antalet i takt med massan. Det sker bara om hela växter försvinner.

Refugen som saknades var alltså inte att lämna plantor i cellen — det gjorde betaren redan — utan att **lämna en del av varje planta**.

**Utfall, 14 000 tick:**

```
tick    fauna   flora antal   flora kg
 2000      22        27 671     42 178
 4000      41        29 437     37 050
 6000      28        21 598     24 877
 8000       8        22 254     28 101
10000      13        52 819     71 061
12000      19        74 567    100 820
```

Faunan toppar på 41 mot p70:s 58 och 100, bottnar på 8 och **återhämtar sig**. Och floran tappar 27 procent av individerna mot p70:s 86 vid andra toppen — antalet håller sig medan massan svänger, vilket var hela avsikten: plantor betas ner men dör inte.

`root_alloc` får dessutom en ny konsekvens. Rot är betesskydd, så den som satsat på skott betalar när trycket kommer. Axeln var redan tvåsidig; nu är den det på tre sätt.

## Steg 5b — Betningens funktionella respons

*Härledd ur att betandet tar tid, inte påsatt som kurva.*

- ~~Hollings typ II i `_consume_flora_from_store`.~~ **Klart.** `intag = dt · a · B / (1 + a·h·B)`, där `B` är växtmassa inom räckhåll, `a` sökeffektivitet och `h` hanteringstid per kilo.

Tidigare: `take = min(m, amt)` utan söktid och utan hanteringstid. Den sista plantan i grannskapet var lika lätt att hitta och äta som den första, och intaget föll inte förrän den lokala massan understeg aptiten — då tvärt till noll. **Bytet hade ingen lågtäthetsrefug.**

Talen är härledda: `h = dt / 1,8` ger samma tak som den uppmätta maximala aptiten, och `a` sätter halvmättnaden vid 20 kg inom räckhåll — mellan mättnadslägets ~76 kg och kollapslägets ~6.

```
B inom räckhåll   intag/tick   andel av taket
        2 kg        0,164          9 %
        6 kg        0,416         23 %
       20 kg        0,901         50 %
       76 kg        1,426         79 %
      200 kg        1,638         91 %
```

**Inte testat i en lång körning.** Typ II är dessutom klassiskt *destabiliserande* i sig — den ger en refug men ingen tröskeleffekt. Typ III, som stabiliserar, kräver byte av föda eller en fysisk refug, och den senare hör till terrängen.

Kostnad: ett extra svep över slots i räckvidden per betningshändelse, omkring 8 procent på ticken.

## Steg 5a — Faunans åldrande

*Första steget i faunaarbetet. Mekanismen fanns; talet var kvar från sekundskalan.*

- ~~Slitagets åldersterm kalibreras.~~ **Klart.** `wear_a0` 0,008 → 0,12.

Uppmätt före: medianskadan i en matt population var **exakt noll** vid varje mätpunkt, individer nådde 157 månader, och **97 procent av alla dödsfall var svält**. Ett djur med `repair_capacity = 0,80` dog aldrig av ålder över 600 månader.

Orsaken var inte att åldersklockan saknades — `dD_age` tickar för alla — utan att slitaget byggdes ur *skadetakten* i stället för ur tiden. Ett djur som aldrig skadas slits aldrig, och ett som aldrig slits reparerar för evigt. Inflödet fanns, ackumulationen inte.

Uppmätt efter: `W` går från 0,26 till 2,6–4,1, maximal ålder från 157 till 58–89 månader, och **andelen dödsfall av skada går från 2,9 till 69,7 procent**. Svälten är kvar som andra orsak, vilket är rätt — den ska finnas, men inte vara den enda.

Och `repair_capacity` slutade selekteras nedåt. Den föll 0,554 → 0,312 i den gamla körningen därför att den kostade energi och köpte ingenting när skadan ändå var noll; nu ligger den stilla på 0,554. Axeln köper uppskjuten död, och avvägningen mot reproduktion är den klassiska.

**Svälten är äkta.** Katabolism mot floramassa korrelerar −0,20, och under de månader floran låg över 50 000 kg inträffade katabolism i 1,7 procent av fallen — noll under den långa återhämtningsfasen. Aptit- och katabolismlogiken tippar alltså inte för lätt; djuren svälte för att maten faktiskt tog slut.

## Statusanalys efter växtcykeln

`docs/arkiv/statusanalys-vaxtcykeln.md` sammanfattar 0053–0067 och de fem 40 000-tickskörningarna: vad som fungerar, vilka förutsägelser som föll, vilka avsnitt i övriga dokument som är motsagda, och vad som återstår i vilken ordning.

Del D i den — de metodiska lärdomarna — är det som är värt att behålla längst. Särskilt att ingenting bedöms före mättnad, och att summor över florans sneda fördelningar är vilseledande.

## Steg 4l — Grindredovisning och fördelningar

*Instrumentering. Svarade direkt på frågan den byggdes för, och svaret var att jag hade fel.*

- ~~Varje reproduktionsgrind räknas för sig.~~ **Klart.** `gate_alive`, `gate_size`, `gate_nutrient`, `gate_carbon`, `gate_all`.
- ~~Kvartiler i stället för summor.~~ **Klart.** `flora_pool_p25/median/p75`, `flora_carbon_median`, `flora_mass_median/p90`.

Uppmätt vid tick 2 500:

```
levande            20 033
passerar storlek    3 322   16,6 %
passerar näring     7 288   36,4 %
passerar kol       14 857   74,2 %
passerar alla tre   1 233    6,2 %

pool p25/median/p75   0,00016 / 0,00085 / 0,00336 kg   (ett frö kostar 0,005)
massa median/p90       0,197 / 5,635 kg
```

**Ingen bugg.** Jag hävdade att fjortontusen mogna plantor med tillräcklig pool bara gav hundrasextio frön, och att det var tre tiopotenser fel. Talet byggde på **medelvärdet** av poolen, och fördelningen är kraftigt sned: medianen är en sjättedel av vad ett frö kostar, och medelvärdet åtta gånger medianen.

Beståndet domineras av småplantor — median 0,197 kg mot p90 på 5,6. De flesta individer är långt från varje grind, och den bindande är storleken.

Det är också en generell lärdom: **summor över en sned fördelning är vilseledande, och florans fördelningar är alltid sneda.** Alla `*_total`-fält i loggen bör läsas med den reservationen.

## Steg 4k — Mognadströskeln

*Den andra halvan av r/K-axeln, utlovad sedan 0062 och skjuten två gånger.*

- ~~`_T_MATURITY` som eget locus.~~ **Klart.** Reproduktion kräver `m >= mognadsandel · vuxenmassa`, utöver golvet `3 · propagulmassa`. Andelen spänner 0,01 till 0,50. Evolverbar och inte konstant: en hårdkodad tröskel kan sterilisera en population, vilket den gjorde i w1, medan ett locus inte kan det — en linje som inte reproducerar sig försvinner omedelbart.

Tidskostnaden kodas inte. Den faller ut ur tillväxthastighet och målstorlek: örten når sin lilla tröskel på månader, det vedartade sin stora på decennier.

**Utfall vid tick 6 000, mot samma tick utan tröskeln:**

```
                        utan       med
vuxenmassa kg             30        23
flora antal           41 998     7 902
biomassa kg           45 513    11 526
mognadsandel               —     0,120  (init 0,120)
andel mogna                —     0,124
```

**Vuxenmassan slutade stiga.** Utan tröskeln gick den 23 → 30 och fortsatte; med den ligger den kvar på 23. Det är den avsedda effekten: stor målstorlek kostar nu tid, och tiden är den valuta strukturbygge faktiskt är dyrt i.

**Men två saker oroar.** Beståndet drog ihop sig kraftigt, och bara tolv procent av plantorna är reproduktionsklara — sterilitetens signatur, mildare än w1 men samma form. Och **locuset rör sig inte**: 0,1207 vid start, 0,1195 efter sextusen tick, alltså exakt sin initieringsmedel. Ingen selektion syns.

Sannolik orsak: poolgrinden binder oftare än massagrinden. Frön ligger på 366 per månad, reproduktionen är näringssvält, och då spelar det liten roll var mognadströskeln står. Locuset skulle i så fall vara nästan neutralt av samma skäl som rot–skott var det i 0063 — det har ingenting att svara på.

Reglagen om det bekräftas är `MATURITY_MAX` och initieringsbandet i `genetics.py`. Men sextusen tick är före mättnad, och fyra gånger har en transient lästs som jämvikt. Ingen justering före en lång körning.

## Steg 4j — Ljusnivån och såddens fördelning

*Två tal, ingen ny mekanism. Båda registrerade som förutsägelser i förväg.*

- ~~`light_input` 0,60 → 1,5.~~ **Klart.** Vid 0,60 låg `flora_light_limited` på 0,886 vid mättnad: ljuset band för nio plantor av tio och kvävet knappt alls. Och ju knappare ljuset är, desto mer är höjd värd — vilket ger strukturandelen en uppsida som förstärker just det ljuset skulle motverka.
- ~~Sådden sprids över alla celler.~~ **Klart.** Massan per individ faller nu ut ur måltotalen och cellantalet i stället för tvärtom. Med fast massandel 0,4–1,0 av `B_K` blev plantorna 7,66 kg och rymdes i 4 172 celler av 16 384: tre fjärdedelar av världen fångade inget ljus, medan varje sådd planta hade bladarea 3,0 i en cell som mättas vid 1,0.

**Utfall vid tick 6 000, mot samma tick före patchen:**

```
                       före      efter
flora antal            4 745     41 998
biomassa kg            3 157     45 513
light_limited           0,65       0,43
root_alloc              0,537      0,641
structure               0,575      0,569
```

Tre saker som inte hänt förut. Relaxationssvackan är borta — biomassan faller inte under sitt startvärde. `flora_light_limited` kommer underifrån och lägger sig kring 0,43 i stället för att klättra mot 0,89. Och **rot–skott-axeln rör sig för första gången**, 0,50 → 0,64, alltså mot mer rot när ljuset blivit rikligare och kvävet relativt knappare. Det är den funktionella jämviktens respons, och axeln var död i alla tidigare körningar.

`structure` ligger stilla på 0,569, samma som vid start.

**Inget av detta är en dom.** Vid tick 6 000 är `per cell` 5,1 och stiger, biomassan stiger, fri näring sjunker. Mättnaden inträffade kring månad 600 i förra körningen. Fyra gånger har jag läst en transient som jämvikt; talen ovan är riktningar, inte jämviktsvärden.

**Attributionen är medvetet offrad.** De två ändringarna verkar dock i olika tid — sådden på transienten, ljusnivån på jämvikten — så de går delvis att skilja i efterhand ändå.

## Steg 4i — Rot mot skott

*Den axel som gör tvåresursbegränsning produktiv i stället för bara inskränkande.*

- ~~`_T_ROOT_ALLOC` som eget locus.~~ **Klart.** Andelen av tillväxten som går till rot. Kroppens sammansättning är integralen av besluten, lagrad i `flora_root_mass`, inte en andel som räknas om retroaktivt — den formen är vad plasticitet senare kräver.
- ~~Ytorna följer kroppens sammansättning.~~ **Klart.** `A_rot = SRA · rot · (1−s) / B_K`, `A_blad = SLA · skott · (1−s) / B_K`. Båda skalas med `(1−s)`: grov rot absorberar lika lite som ved fotosyntetiserar. Strukturandelen får därmed sin andra nedsida.
- ~~Höjden ur stammen.~~ **Klart.** `skott · s` i stället för `m · s`. En planta blir inte längre av att bygga rot — fel redan i 0061, syns först när facken skiljs åt.

`SRA = 6,7` och `SLA = 20` är satta så att inkomsterna vid ρ = 0,5 och s = 0,70 är desamma som före uppdelningen. Axeln startar neutralt.

**Utfall vid tick 8 000:** `structure` 0,5689 → 0,6242 → **0,5757**. För första gången springer axeln inte mot mutationens clip — den vänder och återvänder. Mot 0,6992 med 0062, 0,7582 med 0061 och 0,78 i båda långkörningarna. Och `flora_light_limited` ligger kring 0,42–0,46 större delen av körningen, alltså nära den funktionella jämviktens 0,5.

**Men produktionen föll kraftigt**, 6 440 kg mot 18 149 med 0062, med en djup svacka ned till 2 291 kg. Orsaken är inte svält och inte näring — dödsorsakerna är nästan uteslutande åldrande och fri näring ligger på 5 100 kg av 5 200. Den är att **förnafallet är kalibrerat för fel strukturandel**: `FLORA_TURNOVER_LABILE = 0,083` sattes när strukturandelen låg på 0,78, där omsättningen är 0,0247 per månad. Vid 0,57 är den 0,0406, alltså nästan dubbelt, och tillväxten hinner inte betala underhållet.

Det är mekanismen som fungerar och kalibreringen som inte hängt med: när strukturaxeln äntligen slutade springa mot taket flyttade jämvikten dit talen inte gäller. Nästa steg är att räkna om förnafallet och `light_input` mot den nya jämvikten, inte att backa mekanismen.

## Steg 4h — Tvåvalutareproduktion

*Första halvan av r/K-axeln. Andra halvan är mognadslocuset.*

- ~~Fröet kostar i båda valutorna.~~ **Klart.** Kolpool vid sidan av näringspoolen, matad ur ljusinkomsten med samma allokeringsandel. Ett frö kräver `seed_mass` kol och `seed_mass · nutrient_content(0,15)` näring.
- ~~Fröets näringskostnad räknas ur fröets egen sammansättning.~~ **Klart.** Den räknades tidigare ur moderns strukturandel, vilket gav en vedartad mor 4,5 gångers rabatt per frö — den snabba strategin betalade alltså mest i just den valuta reproduktionen drogs ur.

**Uppmätt vid tick 8 000:** `structure` 0,5696 → 0,6992, mot 0,7582 redan vid tick 6 000 med bara 0061. Första ändringen som bromsar axeln. Och `repro_alloc` ligger stilla på 0,433 mot 0,451 vid start, där den föll till 0,256 i w1 och 0,311 i w2 — reproduktionen lönar sig nu.

**Men kolvalutan binder sällan.** Kolpoolen står på 8 111 kg mot näringspoolens 44: reproduktionen är näringsbegränsad medan tillväxten är ljusbegränsad för 77 procent av plantorna. Det följer av att fröet är näringsrikt, vilket är biologiskt riktigt — fröproduktion är i verkligheten ofta kväve- eller fosforbegränsad — men det betyder att den bladrika plantans kolfördel bara svagt omsätts i frön. Det som faktiskt flyttade talen var att den vedartade rabatten försvann, inte att kolet började betala.

Kolpoolen har tak vid `flora_max_seeds_per_tick · seed_mass`; överskjutande kol går till kropp. Utan taket ackumulerade den obegränsat, vilket är samma fel som den låsta näringspoolen var före 0059.

En näringsläcka rättades under arbetet: fröregnets förna deponerades med moderns strukturandel medan poolen debiterades fröets, vilket förstörde 89 kg näring på 1 500 tick. Invariantsviten fångade den direkt.

## Steg 4g — Ljus som andra begränsande resurs

*Mekanismen är byggd. Kalibreringen är inte gjord, och strukturaxeln har ännu inte fått sin dom.*

- ~~Ljusinkomst per cell och asymmetrisk delning.~~ **Klart.** Bladarean följer `SLA · m · (1 − s) / B_K` — bara labil vävnad fotosyntetiserar. Höjden är `m · s` enligt `docs/arkiv/substratets-struktur.md`. Skuggan är Beer–Lambert i cellens bladarealindex, dämpad av hur hög plantan står mot cellens arealviktade medelhöjd, vilket ger asymmetrin utan en sortering per cell — två `bincount` räcker.
- ~~`min()` över resurser blir verkligt.~~ **Klart.** Näring ur reserven, kol ur ljuset, Liebigs minimumlag. Formen låg färdig sedan 0054.
- ~~Mätpunkt för att ingen resurs är inert.~~ **Klart.** `flora_light_limited` är andelen växande plantor där ljuset är det knappare. Nära noll eller ett betyder att den ena resursen inte gör något.

**Kalibreringen tog två försök och är inte färdig.** Första ansatsen satte bladarean lika med rotarean; då täcker ett kilo blad en elftedels cell, en groddplanta växer långsammare än sitt eget förnafall, och världen dog ut — 11 741 plantor vid tick 1 000, 491 vid tick 8 000. Specifik bladarea är i verkligheten stor, och `leaf_area_per_kg = 10` löser det. Med den kommer `flora_light_limited` upp från 0,14 till 0,70 medan beståndet sluter sig, alltså ett verkligt tvåresursläge.

**Vad som ännu inte är avgjort:**

- `structure` stiger fortfarande, 0,5697 → 0,7582 vid tick 6 000. Men beståndet är då inte mättat — `flora_per_cell` är 10,8 och stiger — och lärdomen från 0059 är att täthetsberoende effekter har fel tecken före mättnad. Domen kräver 40 000 tick.
- Ljuset ger strukturandelen en **ny uppsida**: höjd undgår skugga. Nedsidan är mindre bladarea per kilo. Vilken som väger tyngre är en kalibreringsfråga i `light_extinction` och `light_height_ref`, inte en avgjord sak.
- Primärproduktionen sjönk — 31 691 kg vid tick 4 000 mot 81 083 utan ljus — och faunan dog tidigare. `light_input` är satt till 0,60 mot en uppmätt näringsbegränsad produktion på 0,46 kg per cell och månad, men bara en bråkdel av cellens ljus fångas upp av ett glest bestånd.
- Kolet lagras inte. Fotosyntat som inte används samma tick är borta. Reproduktionen betalas fortfarande enbart ur näringspoolen.

## Steg 4f — Counting sort i spatialindexet

*Enda posten i profilen som kunde accelereras utan att röra biologi. `rebuild_spatial_index` är oförändrad sedan Steg 5 och helt oberoende av modellen.*

- ~~`argsort` ersätts av en counting sort.~~ **Klart.** Cellindex är begränsade heltal, så grupperingen är O(n + n_cells) i stället för O(n log n): räkna, kumulera, strö ut. Elementen besöks i ursprunglig ordning, vilket gör den stabil, och permutationen är **bitidentisk** med `np.argsort(kind="stable")` — verifierat över fyra beståndsstorlekar.

```
plantor    counting sort   argsort stable    kvot
 47 000        0,311 ms        4,334 ms     13,9x
200 000        1,660 ms       21,236 ms     12,8x
350 000        2,452 ms       38,859 ms     15,8x
```

Vid en miljon celler och 350 000 plantor: 4,478 mot 38,765 ms, alltså 8,7 gånger. Kärnan återinför en O(n_cells)-term som Steg 5 tog bort ur indexet, men den kostar två linjära svep — 2,0 ms vid en miljon celler mot argsortens 39. Bufferten allokeras en gång och återanvänds.

Numba är valfri: saknas den faller koden tillbaka på `argsort`, med samma bana och sämre tid. `numba` står redan i `requirements.txt`.

**Uppmätt:** `rebuild_spatial_index` går från 5,55 till 1,98 ms vid 46 843 plantor, och ticken från 24,90 till 21,00 ms — femton procent vid den skalan. Vinsten växer superlinjärt med beståndet, eftersom argsorten gjorde det.

**Kvar i profilen** är nu tillväxtpasset, 12,2 ms vid 46 843 plantor. Det är bandbreddsbundet snarare än beräkningsbundet: passet materialiserar omkring tjugofem temporära arrayer, och vid 350 000 plantor är varje 2,8 MB. En elementvis operation kostar 0,71 ms och en gather 1,90 vid den skalan — kärnorna väntar på minnet. En fusionerad kernel som läser in en gång är sannolikt värd tre till fem gånger, men den fryser kod vi ändrar varannan patch och hör därför till Steg 8, efter ljuset.

## Steg 4e — Reproduktionsgrinden, trängseln och tillförseln

*Tre tal, ingen ny mekanism. Utlöst av att w1-körningen visade en steril flora.*

- ~~Reproduktionsgrinden blir absolut.~~ **Klart.** `m >= 0,20 · vuxenmassa` var skalfri och därmed samma fälla som den 70-procentströskel 0056 tog bort. I det hämmade beståndet låg medianplantan på en sjundedel av tröskeln: 160 frön per månad från 344 000 individer, och 944 kg näring — sjutton procent av världens stock — låst i pooler som aldrig kunde tömmas. Villkoret är nu `m >= 3 · propagulmassa`, absolut i båda leden.
- ~~Trängseltermen i etableringen görs exponentiell.~~ **Klart.** Den linjära formen med koefficient 1,0 var uppmätt verkningslös: vid ΣA = 1,44 etablerade sig ett frö med 0,163 kg förråd med 60 procents sannolikhet. Nu 3,2 procent. Formen är Beer–Lambert — ljuset som når marken avtar exponentiellt med arealindexet ovanför — vilket är samma mekanism ljussteget senare gör explicit.
- ~~`nutrient_input` räknas om.~~ **Klart.** 7,1e-5 → 4,6e-5. Mätt över 40 000 tick gav tillförseln 930 kg mot förlustens 600, en kvot på 1,55, och stocken växte med 331 kg. Härledningen antog 24 månaders levandeomsättning; den verkliga blev längre.

**Uppmätt mot w1-baslinjen, samma seed och tick:**

```
                 tick 8 000              tick 10 000
              baslinje    0059         baslinje    0059
flora          258 556  219 378         273 796  197 865
biomassa (kg)  245 529  263 360         243 716  241 800
medelmassa      0,95     1,20 kg         0,89     1,22 kg
fauna              11       14              23       28
```

Antalet vänder nedåt mellan tick 8 000 och 10 000, vilket baslinjen aldrig gjorde annat än genom faunakollapsen. Medelmassan stiger 37 procent vid oförändrad biomassa: samma näring bärs av färre och större plantor. Det var precis vad hämningen krävde.

**Kostnaden:** den lösare grinden gör att många fler plantor producerar frön, och med tre procents etablering i ett slutet bestånd genereras omkring trettio frön per etablering. Fröregn är verklig biologi, men det syns i profilen. Om posten dominerar kan antalet vinnare dras ur en binomial per moder i stället för per frö — det kräver att trängseln approximeras med moderns grannskap i stället för varje fröas målcell, alltså en approximation att motivera. Hör till Steg 8.

## Steg 4d — Prestanda i florapassen

*Utlöst av att en 40 000-tickskörning tog en timme vid 344 000 plantor. Profilerat, inte gissat.*

- ~~`_sigmoid` i ren python.~~ **Klart.** `np.clip` plus `np.exp` på en skalär kostade 4,42 µs mot 0,116 — trettioåtta gånger — och funktionen anropades tio gånger per floraetablering via `_init_flora_slot`. 422 510 anrop på 1 500 tick, 6,6 procent av ticken. Resultatet är bitidentiskt: båda vägar går till libm.
- ~~`World.excrete_cells()` aggregerar med `bincount` i stället för `np.unique`.~~ **Klart.** Unique sorterar; bincount gör samma jobb med ett svep. 19,9 mot 1,66 ms på 300 000 rader.
- ~~`_occupied_cells` likaså.~~ **Klart.** 13,3 mot 0,60 ms.
- ~~Dödsloopen deponerar i ett svep.~~ **Klart.** Ett anrop per döende planta gav tolvtusen anrop på 1 500 tick, var och en med egen aggregering över en enda rad.

**Uppmätt:** 27,13 → 23,71 ms per tick vid 3 000 tick, alltså 12,6 procent, och 25,56 → 21,36 vid 1 500. Banan är bitidentisk — samma antal, samma massor, samma detritus — så baslinjen är bevarad. Vinsten växer med beståndet, eftersom både unique-kostnaden och antalet etableringar gör det.

**Kvar, och nu de tre största posterna:**

- ~~`rebuild_spatial_index` och dess `argsort`.~~ **Klart i Steg 4f.** Counting sort i en Numba-kernel; permutationen är bitidentisk med `np.argsort(kind="stable")`, så banan är oförändrad.
- Att slopa det andra anropet per tick är nu värt betydligt mer än när frågan stängdes i Steg 5 — då kostade de två anropen 0,38 ms, nu 2,5 ms vid trettiotusen plantor och mer därefter. Det kräver dock att florapassen flyttas sist i ticken, vilket bryter manifestets passordning.
- `grid.cell_of` anropas 495 500 gånger på 1 500 tick, praktiskt taget allt från `see_agent_first_hit` som slår upp en cell per stråle och agent. Det försvinner i Steg 6a, där strålbaserad sampling ersätts av aggregering över `cells_within()`.

## Steg 5 — Aktiva delmängder och vektoriserade florapass

- ~~Delmängder byggs en gång per tick, immutabla under ticken.~~ **Klart** för `flora_slots` och `fauna_slots`. `sensing_slots` hör till Steg 6a, där `sense_rate` får en läsare.
- ~~Florapassen skrivs om som numpy-operationer över `flora_slots`.~~ **Klart.** Tillväxt, senescens, spridningens behörighet och tärningskast, samt floras summering. Sällsynta händelser — dödsfall kring en hundradel av populationen per tick, etableringar färre — hanteras individuellt efter den vektoriserade urvalet, eftersom var och en allokerar en slot eller blandar strukturandelar massviktat.
- ~~`rebuild_spatial_index` vektoriseras.~~ **Klart** med stabil `argsort` och gruppgränser ur den sorterade följden.
- ~~`n_cells`-termen tas bort ur indexet.~~ **Klart.** CSR är nu glest: `idx_cells` bär de bebodda cellerna i stigande ordning, `idx_starts` deras startpositioner, och `slots_in_cell()` slår upp med `searchsorted` i stället för direkt indexering. `flora_cell_mass` förblir tät, eftersom perceptionen läser den med fancy indexing över många celler samtidigt — men bara de celler som var satta nollställs.

  ```
  celler       tät form     gles form
   16 384      0,269 ms      0,185 ms
  1 048 576    5,906 ms      0,191 ms
  ```

  Indexet är därmed platt i världsstorlek, vilket var förutsättningen för miljoncellsvärlden i Steg 3. Vid en miljon celler går ticken från 110 till 93 ms enbart på den här ändringen.

- ~~`rebuild_spatial_index` anropas två gånger per tick.~~ **Stängd genom mätning, inte genom ändring.** Med det glesa indexet kostar de två anropen tillsammans 0,38 ms, alltså knappt 6 % av ticken vid dagens skala och under en halv procent vid en miljon celler. Att ta bort det andra anropet kräver att florapassen flyttas sist i ticken, vilket bryter manifestets passordning och byter fauna–flora-kopplingen mot en tickfördröjning. Det är en beteendeändring som kräver statistisk omvalidering för några få procent. Posten återupptas om profilen någon gång pekar tillbaka hit.

- **Flora-tilläggsfält i komprimerade tilläggsarrayer: medvetet uppskjuten.** Uppmätt kostnad för den okomprimerade formen: 20 B per slot för florafälten och 25 B för faunafälten, mot 263 B totalt — alltså 17 %, eller 9 MB vid 200 000 organismer. Den dominerande posten är `traits` på 128 B per slot, som är gemensam och inte går att komprimera bort. Komprimering kräver ett indirektionslager med egen frilista och allokeringsordning, alltså en verklig buggyta, för en budget som inte binder. A5:s syfte — att kärnan inte växer för att rymma subsystemstate — är uppfyllt: fälten *är* tilläggsarrayer med dokumenterat ägarskap, de är bara inte packade. Återupptas om minnet binder, eller om florapassen visar sig betala mätbart för gather i stället för slice.

**Klart när:** 10 000 flora körs under 10 ms/tick. **Uppmätt 10,1 ms** på referensmaskinen, alltså inom mätbrus från kriteriet.

Marginalkostnaden är uppfylld med god marginal: från 2 147 till omkring 10 000 floraindivider ökar ticken från 6,7 till 10,1 ms, alltså **0,44 µs per floraindivid** mot planens krav på under 1 µs. De resterande dryga 6 ms är fauna- och världsarbete som inte skalar med floran, och sensing är den största enskilda posten där. Den hör till Steg 6a.

**Uppmätt före och efter, seed 1, 64×256:**

```
flora        före        efter     kvot
 2 132     33,8 ms       6,7 ms     5,0x
10 026    ~115 ms *     10,7 ms    ~11x
```

\* extrapolerat från 11,5 µs per individ; den gamla formen kördes aldrig vid den skalan.

Dynamiken är statistiskt oförändrad. Vid 3 000 tick: flora 2 207 mot 2 214 före, floramassa 73,31 mot 73,48 kg, faunamassa 7,342 mot 7,362 kg. Identisk bana går inte att kräva — konsumtionsordningen har ändrats, se nedan.

**Näringen i en cell delas nu proportionellt.** Tidigare betjänade `take_nutrient` individerna i slotordning, så den med lägst slotindex hade första tjing på cellens pool. Det var en artefakt av loopen, inte en biologisk regel, och `docs/arkiv/substratets-struktur.md` beskrev redan konkurrensen som symmetrisk. Nu får alla i cellen samma andel av sin efterfrågan, viktat med `uptake_capacity`. Det gör dokumentet sant och selektionen på `uptake_capacity` ren: en långsam planta kan inte längre vinna på att råka ha lågt slotindex. En marginal på en ulp i delningsfaktorn håller summan strikt under det som finns, så poolen aldrig kan bli negativ av avrundning.

Näringsdriften är oförändrat god efter omskrivningen: 7,7e-10 relativt vid 10 000 flora, 5,3e-09 vid 2 100. Den exakta avräkningen från 0040 — nedåtavrundning av lagrad massa och återföring av mellanskillnaden — är överförd till arrayform.

**Mätverktyg:** `run_headless.py --stats --flora-ratio N` rapporterar ms per tick och µs per floraindivid tillsammans med näringsdrift och invariantstatus; `--profile` ger hotspots.

## Steg 5h — Riktningen som tillstånd

*Numerisk rättning plus en beteendemekanism. Oberoende av allt annat, och först: varje beteendemätning dessförinnan mäter brus. Underlag: `docs/arkiv/rorelsens-arkitektur.md`, Del 1.*

`turn_rate · dt = 6,0` rad per tick mot ett varv på 6,28, och styrningens förstärkning var 1,54 per tick. Riktningen dekorrelerade alltså på ett tick. Djuren rörde sig fort — uppmätt 37 cellbredder per månad — men kom ingenstans: rakheten över livet låg på 0,069, alltså 1 563 cellbredders bana för 85 cellbredders förflyttning.

Rätt svar är inte rak rörelse. Kringgående sök i ett område är rätt beteende när födan är riklig, och den kurviga banan håller organismen kvar på fläcken. Det som saknades var förmågan att välja regim.

- Headingen blir ett tillstånd med persistenstid. `τ_dir` interpolerar mellan kort söktid och lång färdtid, med `explore_drive` som regimval. Bruset skalar som `√dt` så att rotationsdiffusionen blir tidsstegsinvariant — den gamla formen skalade med `dt`.
- Styrningen blir analytisk relaxation med tak på vridhastigheten, ovillkorligt stabil vid godtyckligt `dt`.
- Vridhastighetens tak följer centripetalvillkoret `ω ≤ a_lat / v`. Fart köper räckvidd och kostar manöverförmåga.
- `_T_MOB` (locus 11, utan läsare) får äga färdregimens persistenstid.
- Life-loggen bär bansträcka, nettoförflyttning och deras kvot.

Fartintegrationen rättas **inte** här. Den är divergent för merparten av populationen — förstärkningsfaktorn `|1 − dt·c₁/M|` passerar ett vid 2,2 kg mot en medianmassa på 1,3–1,7 — men att rätta den höjer den realiserade farten och `effort = speed / v_max` matar skademodellen. Uppmätt när båda ändrades samtidigt: dödsorsakerna gick från 68 % svält till 63 % skada och seed 1 dog vid tick 6 000. Farten byter form i Steg 5i med sin omkalibrering.

**Klart när:** rakheten är mätbart högre än 0,069 och varierar med tillståndet, och den är oförändrad vid halverat `dt`.

## Steg 5i — Farten som kraftbalans

*Kräver Steg 5h. Underlag: `docs/arkiv/rorelsens-arkitektur.md`, Del 1.*

Explicit Euler mot dragkraften har förstärkningsfaktorn `|1 − dt·c₁/M|`, som passerar ett vid 2,2 kg mot en uppmätt medianmassa på 1,3–1,7. Schemat var divergent för merparten av populationen och hölls ändligt bara av klampningen, så farten svängde mellan noll och taket i stället för att följa gaspådraget.

- Terminalfarten löses ur `F_prop = c₁v + c₂v²` i stället för att integreras. Relaxationstiden är 0,45 tick, alltså kortare än tidssteget — samma fälla och samma lösning som den termiska relaxationen.
- Skadeinflödets fem termer plus `effort`, `rest` och `speed_n` exporteras till pop-loggen. `effort` normeras mot `v_max = 100`, som är en klampningsgräns och ingen biologisk fart, och omnormeringen ska göras mot en mätning.

Uppmätt, 8 000 tick seed 1: dödsorsakerna går från 61 % skada och 25 % svält till 43 % och 45 %, alltså tillbaka mot baslinjens 58/32. Skadeinflödet fördelar sig `dD_met` 49 %, `dD_eff` 29 %, `dD_age` 15 %, `dD_starve` 6 %, `dD_cold` 1 % — rörelsen står för knappt en tredjedel.

**Klart när:** invariantsviten är godkänd och skadeinflödets fördelning är känd. Omnormeringen av `effort` och kopplingen mellan fart och rörelseregim ligger efter p78.

## Steg 6a — Sensing som evolverbar kapacitet

*Kräver Steg 4 för selektionstrycket och Steg 5 för delmängdsmaskineriet, men inte hela fauna-migreringen. Underlag: `docs/synens-axlar.md`.*

Prioriteringen inom steget är satt av rörelsemotorns behov: sektorformatet och observerbara kännetecken först, `sense_rate` och `sense_fov` sedan. Räckvidden ökas inte — det som krävs är aggregering inom befintlig radie.

Synen är i dag evolverbar i fyra diskreta steg längs en sammanslagen axel. Det som saknas är att axlarna kan handlas mot varandra och att kapaciteten kostar även när den inte används.

- `sense_radius` och `sense_rate` blir kontinuerliga genetiska axlar med läsare: radien avgör vilka celler som läses, frekvensen avgör vilka slots som ingår i sensing-delmängden.
- Vinkelupplösning och synfältsform blir egna axlar. Fix antal riktningssektorer, där akuiteten styr hur mycket de blandas — så att MLP:ns indimension är oberoende av genotypen och vikter förblir ärftliga.
- Strukturkostnad införs: att bära kapaciteten kostar även oanvänd. Aktiveringskostnaden faller ut ur geometrin, eftersom `cells_within(r)` växer som ~3r² på hex.
- Strålbaserad sampling ersätts av aggregering över `cells_within()` grupperad via grannmatrisen.

**Klart när:** en organism med `sense_radius → 0` aldrig berör sensing-koden, och spridningen i `sense_radius` differentierar mot nisch med kostnadsmodellen påslagen men driftar neutralt utan den.

### Mätningen inför steget

*64×256, seed 1, 160 tick efter uppvärmning, `--pass-timing`. Floran hålls på ~16 300 individer i alla tre körningarna: sådden skalar med faunans startmassa, så `--flora-ratio` kompenserar `--init_pop`. Utan den kompensationen mäter man sextonfaldigad flora och inte fler djur.*

```
                        12 djur    50 djur   200 djur      us/djur
totalt                   23,5 ms    40,5 ms    100,1 ms
_step_world_and_flora    13,9       14,3       14,6         konstant
_finalize_store_and_emit  4,4        4,8        6,1         nästan konstant
_step_sense_system        2,40      10,24      37,05       200 → 185
_step_move_system         1,50       6,27      24,69       125 → 123
_step_body_system         0,65       2,76      10,75        54 →  54
_step_decision_system     0,53       1,90       5,99        44 →  30
```

Sensingen är strikt linjär i antalet djur och blir inte billigare per individ med tätheten: den adaptiva frekvensen ger exakt en tredjedel full sensing per tick i alla tre körningarna (4/12, 16,7/50, 66,3/200). Extrapolationen från tolv djur förutsäger 104 ms vid 200 mot uppmätta 100, så den linjära modellen håller. Vid 500 djur och samma flora: ~220 ms/tick, varav sensingen ensam ~93.

**Sensingen är 46 procent av problemet, inte hela.** De fauna-linjära passen kostar tillsammans 395 µs per djur. Finfördelningen med `--pass-timing-inner` vid 200 djur:

```
RaySensors.see_agent_first_hit   19,3 ms    96 us/djur   53 % av sensingen
RaySensors.sense                 13,1 ms    66 us/djur   35 %
Agent._build_obs                  2,4 ms    12 us/djur
Agent._perform_feeding           19,4 ms    97 us/djur   78 % av move-passet
Agent._integrate_motion           3,5 ms    17 us/djur
```

Två fynd som ändrar steget.

`see_agent_first_hit` är den dyraste enskilda posten i hela faunakedjan och levererar **en granne**. Den kostar dessutom mest när den inte hittar något — 349 µs per anrop vid 12 och 50 djur mot 278 vid 200, eftersom den bryter tidigare vid hög täthet. Alltså dyrast precis i den glesa regim vi vill lämna.

`_step_move_system` är i praktiken inte rörelse. `_integrate_motion` är 17 µs; betningen via `world.consume_food` är 97. Betningen är alltså lika dyr som artfrändesensingen och ligger utanför det här steget som det är formulerat. Att lämna den betyder att 500 djur landar på ~130 ms i stället för ~220 — bättre, men inte tillräckligt.

### Vad aggregeringen kostar

Mikrobänk på den aritmetik omarbetningen skulle göra: vektoriserad axialoffsettabell, en gather av `(n_djur, K)` cell-ID, `bincount` till sex sektorer. Fem fält delar en gather.

```
r=7, K=169 celler       12 djur   0,116 ms/tick    9,7 us/djur
                       200 djur   1,361 ms/tick    6,8 us/djur
                       500 djur   3,891 ms/tick    7,8 us/djur
```

169 celler är fler celler än dagens 84 strålpunkter, och ändå ~7 µs mot 185. Strålarna översamplar nära och undersamplar långt; de är både redundanta och ofullständiga. Vinsten ligger inte i att läsa mindre utan i att sluta göra det i Python.

Två designkonsekvenser som mätningen pekar ut:

- **Sektorerna aggregeras i världsram och roteras till kroppsram efteråt.** Rotationen är en viktad blandning mellan grannsektorer, alltså samma operation som akuitetens oskärpa i `docs/synens-axlar.md`. De komponerar, och offsettabellen blir headingoberoende och delas av alla djur.
- **Artfrändekanalen går via täta per-cell-faunafält** byggda med `bincount` över `fauna_slots` en gång per tick: antal, massa, hastighetssumma. Då blir artfränder samma kodväg som floran — en gather, inget CSR-uppslag per cell — och percepten bär observerbara storheter i stället för `pheno.predation`. Defekt 8 i `docs/arkiv/rorelsens-arkitektur.md` faller ut som biprodukt. Samma glesningstrick som `flora_cell_mass` redan använder håller kostnaden nere vid en miljon celler.

### Betningen — mätningen som sa emot designen

*0082. Underlag: samma A/B-mätning, samma process, interfolierade varv.*

Betningen är 97 µs per djur och tick och därmed lika dyr som artfrändesensingen. Uppdelningen inom den, mätt med en probe:

```
slots_in_cell x 7        48 us   45 %   sju searchsorted, ett Python-anrop i taget
B-loopen                 30 us   28 %   ~28 plantor, skalär numpy-indexering
cells_within             21 us   20 %   bredden-först med mängd och frontier
cell_of                   3 us
```

Det såg ut som ett lärobokstillfälle för vektorisering. Det var det inte.

En per-djur-vektorisering — grannskapet som en gather, slotarna i ett svep, girigheten som kumulativsumma — mättes mot originalet i samma process med identiskt utfall (noll avvikelser i B över 200 djur) och blev **1,7 gånger långsammare**: 80,5 mot 48,2 µs. Skälet är storleken. `reach = ceil(v · dt)` är 1 vid uppmätt fart, alltså sju celler och omkring 28 plantor. Numpys anropsoverhead är ~1–2 µs per operation, och femton operationer på 28 element kostar mer än Python-loopen de ersätter. Uppslaget mot store:n har ensamt ~30 µs fast overhead oavsett hur få celler det gäller.

Korsningen ligger vid r = 2. Uppslaget av slotar, µs per djur:

```
K = 7 (r=1)     gammalt 27      vektoriserat 34
K = 19 (r=2)    gammalt 70      vektoriserat 39
K = 37 (r=3)    gammalt 130     vektoriserat 51
```

**Vinsten ligger inte i att vektorisera per djur utan i att batcha över djur.** Samma aritmetik för tvåhundra djur i ett svep — `cell_of_many`, ett `cells_within_many` med formen (n, K), ett uppslag mot store:n, en `reduceat` per djur — kostar 2,26 µs per djur vid r = 1. Mot dagens 48 för samma arbete är det tjugoen gånger.

Det kräver att uppslaget skiljs från förbrukningen: alla djur rör sig, sedan slås grannskapen upp i ett svep, sedan betar djuren i tur och ordning på det redan uppslagna. Ordningen mellan djuren bevaras då exakt, och bara uppslaget batchas. Det är en uppdelning av `_step_move_system` i locomotion och feeding, vilket är den ordning manifestets fasmodell ändå anger.

**0082 levererar därför bara grannskapstabellen**, inte betningen. `cells_within()` byggs ur en cachad axialoffsettabell i stället för en sökning per anrop: 5,6 → 4,3 µs vid r = 1, 20,5 → 7,1 vid r = 2, 49 → 11 vid r = 3. Tabellen härleds ur `_bfs_within()` en gång per radie och ger identisk cellordning — verifierat mot sökningen för 2 500 celler och fem radier. `cells_within_many()` är samma topologi i batchad form och är förutsättningen både för feeding-passet och för sektorpercepten.

`slots_in_cells()` byggdes men ingår inte. Den har ingen vinnande anropare förrän passet delas, och att lägga in produktion utan konsumtion är precis det fel den här planens statusanalys gång på gång pekar ut i världslagret.

### Betningen, andra försöket

*0083. Mätning före design, igen — och den sa något annat än första gången.*

Girigheten rör **1,22 plantor per anrop**. Uppslaget som föregår den rör 12,5 celler och 13,5 plantor. Nittio procent av betningens kostnad ligger alltså i att ta reda på vad som finns, inte i att äta det.

```
uppslag + tillgänglighet   91 us
girighetsloopen            10 us
plantor girigheten rör    1,22
```

Och tillgängligheten låg redan färdig. `store.flora_cell_mass` är summan av `max(0, massa - rotmassa)` per cell — exakt det skottförråd betningshorisonten ser. Den byggdes om plantvis i en Python-loop vid varje tugga för ett tal som fanns i en array.

Ändringen är därför liten: tillgängligheten läses ur fältet, girigheten slås upp lat och hoppar tomma celler på fältet i stället för via spatialindexet, och varje tugga skriver av cellens förråd så att nästa betare inom samma tick ser rätt värde. Ingen batchning, ingen passdelning.

```
uppslag + tillgänglighet   115,7 -> 12,7 us      9,1 ggr   (samma process, interfolierat)
_perform_feeding i drift    kvot mot orörd motion 5,6 -> 2,7
B:s avvikelse mot plantsumman   median 3,2e-8, max 1,4e-7
```

Avvikelsen är float32-epsilon: `flora_cell_mass` lagras i float32, plantsumman räknades i float64. Ändringen är alltså **inte bit-för-bit**. Banorna följs åt inom ett par individer och några procent av floramassan över 600 tick på två seeds, utan systematiskt tecken.

**Passdelningen behövdes inte.** Slutsatsen från 0082 — att vinsten kräver batchning över djur — gällde uppslaget av *slotar*. När tillgängligheten inte behöver slotarna alls faller behovet bort. Batchningen står kvar som nödvändig för sektorpercepten i 0084, där varje djur verkligen behöver läsa hela sitt grannskap.

### Sektorpercepten — världskanalerna

*0084. Första patchen i serien som inte kan vara neutral.*

Strålarna samplade punkter: tolv riktningar gånger sju avståndssteg, med `grid.cell_of` per punkt i en nästlad Python-loop. De översamplade nära — alla tolv strålarna landar i samma sex celler vid avstånd ett — och undersamplade långt, där grannskapet är brett och strålarna glesa.

Nu aggregeras varje cell inom räckvidden till sin riktningssektor. **Räckvidden är oförändrad; det är täckningen inom den som blir hel.** 169 celler mot 84 samplingspunkter, sex sektorer, en per hexgranne. Aggregeringen sker i världsram med en gemensam offsettabell för alla djur på en gång och roteras sedan till kroppsram med en fraktionell cirkulär förskjutning — samma operation som en akuitetsoskärpa, så de komponerar när den kommer.

Mättnaden `x / (x + K)` läggs per cell före medelvärdet, precis som strålarna gjorde per samplingspunkt, med `B_K` och `C_sense_K` oförändrade. Vikten faller med avståndet.

```
_step_sense_system     338,9 -> 246,3 us/djur
fauna-linjära pass     580,3 -> 496,3 us/djur
sektoraggregeringen     16,8 us/djur vid 200 djur (mot sense 118)
```

Referenspassen låg still under mätningen — `_integrate_motion` 25,0 → 26,0, `_perform_feeding` 67,8 → 69,2, `_step_world_and_flora` 112,3 → 110,8 — så maskinstaten är jämförbar och skillnaden är verklig.

**Varför OBS_DIM inte ändrades.** `_build_obs` kollapsade redan strålarna till mean, max och bäringen till max: tolv tal blev sex. Sektorerna går därför in i samma kontrakt utan att observationsvektorn byter längd, utan att hjärnorna ogiltigförklaras och utan att cachevägens indexering skrivs om. Att exponera de sex sektorvärdena direkt för MLP:n är ett eget steg, där dimensionsbytet blir den enda ändringen.

**Inte neutral.** Bruset drar nu sex tal per kanal i stället för tolv, så slumpströmmen skiljer sig, och percepten bär annan information. Banorna över 600 tick på tre seeds ligger inom ett par individer och några procent av floramassan, utan systematiskt tecken — men jämförelser mot äldre loggar på tickavstånd gäller inte längre.

**Kvar:** `see_agent_first_hit` är orörd och är nu 176 av sensingens 246 µs. Den uppfattar exakt en artfrände, kostar mest när den inte hittar något, och läser motpartens arvsmassa i riskvärderingen. Artfrändekanalen återanvänder samma gather och är nästa patch.

>>>>>>> Stashed changes
### Artfrändekanalen

*0085. Strålmarschen är borta.*

`see_agent_first_hit` gick avståndssteg för avståndssteg och stråle för stråle med `grid.cell_of` per punkt. Den kostade **mest när den inte hittade något**, eftersom den då gick hela vägen ut — alltså mest i den glesa regim modellen ska lämna. Vid 200 djur var den 176 av sensingens 246 mikrosekunder.

Grannskapet slås nu upp mot ett faunaeget cellindex. Faunan är hundratal mot florans tiotusental, så indexet är litet och uppslaget behöver inte sålla bort växter en och en. Kandidaterna är typiskt noll eller ett par per grannskap, och de få som finns avgörs vektoriserat.

```
_step_sense_system     338,9 -> 53,1 us/djur     (0084 tog den till 246,3)
fauna-linjära pass     580,3 -> 290,0 us/djur
see_agent_first_hit    176,2 -> 0 anrop
```

Referenspassen låg still: `_integrate_motion` 25,0 → 24,6, `_perform_feeding` 67,8 → 70,0, `_step_world_and_flora` 112,3 → 111,0.

**Lokaliteten är oförändrad.** Kandidater hämtas ur celler inom synellipsens räckvidd, aldrig ur en global lista. Räckvidden är samma ellips som strålarna hade — `r(θ) = r_front (1-e) / (1 - e cos θ)` — så synfältet är fortsatt framåtriktat och den bakre blindzonen består. `m_eff` kapar räckvidden precis som `ray_depths` gjorde.

**Träffen är nu den verkligt närmaste inom räckhåll**, inte den första som råkade ligga på en stråle. Strålarna hade hål mellan sig som växte med avståndet, och en granne kunde vara osynlig för att den stod mellan två strålar.

**En bugg som ändringen blottade.** Födoreflexen läste `sensors._accB` och `_ang_base` direkt — strålsensorns buffertar. Efter 0084 fylls de aldrig, och reflexen läste oinitierat minne. Den läser nu `_acc_dir_B` och `_acc_dir_ang`, som sätts av den perceptionsväg som faktiskt kördes. Fångades av `-W error::RuntimeWarning`, inte av invariantsviten.

**Kvar:** riskvärderingen i `attack_risk` läser fortfarande `pheno.predation`, alltså motpartens arvsmassa. Och percepten bär ännu bara *en* artfrände till MLP:n — sektoraggregat av artfrändetäthet kräver att `OBS_DIM` växer, och det bör vara den enda ändringen i sin egen patch.

### Näringen sås vid sin jämvikt

*0086. Underlag: floraköring utan fauna, 60 000 tick, `runs/p85-flora`.*

`nutrient_init` är den **fria**, växttillgängliga poolen — inte näring bunden i marken. Bundet material är detritus, och det stod på noll. Världen startade alltså med hundra procent av sin näring omedelbart tillgänglig och steril mark. Verkliga ekosystem ligger på motsatt ytterlighet: under en procent tillgängligt, resten i markens organiska material.

Två följder, båda mätta.

**Inkörningen var mest bokföring.** Fri pool 4 142 kg vid tick 500, 50 kg vid jämvikt. De 45 000 ticken gick till största delen åt att flytta näring från den fria poolen in i växter och förna, inte till att floran hittade sin form. Antalet plantor planade ut redan kring tick 12 000.

**Stocken bar inte sig själv.** 5 243 kg såddes, 4 854 återstod efter hundra år, fortfarande fallande. Varje körning startade bördigare än världen kan hålla, så bärkraft mätt vid någon given tick var en mätning på ett förlopp.

Jämvikten följer av en identitet:

```
mineralisering_jämvikt = nutrient_input · n_cells / nutrient_loss_frac = 904 kg/år
uppmätt vid tick 60 000                                               = 1 293 kg/år
```

Nedbrytningstakten påverkar inte det flödet. Den bestämmer bara hur stor detrituspoolen måste vara för att bära det. Faktorn 0,699 ger jämvikten 1 475 kg näring i detritus, 1 885 i flora och 35 fri — totalt 3 395 mot sådda 5 243.

Talen sår den fördelningen direkt. Detritus läggs på sin jämviktsnivå; florans andel läggs i den fria poolen, eftersom det är därifrån växterna tar upp.

```
nutrient_init            0,32  ->  0,117    kg fri näring per cell
detritus_init            0,0   ->  21,16    kg förna per cell
detritus_structure_init         0,93        ny parameter
```

Strukturandelen behövs för att `detritus_structure` styr nedbrytningstakten. Sås förna utan den bryts allt ner som labilt material och hela poolen mineraliseras på nio månader. 0,93 är den uppmätta jämviktssammansättningen: strukturell förna bryts ner 6,7 gånger långsammare och anrikas därför i poolen oavsett vad floran fäller.

Utfall över 6 000 tick:

```
             före          efter
tillfört    6 147 kg      3 461 kg
förlorat    1 293 kg         90 kg
takt        -1 166 kg/h    +23 kg/h
tidskonstant     4 h        144 h
```

**Invariantsviten fångade ett verkligt fel.** Ledgern bokförde utgångstillståndets fria näring och den sådda florans vävnad som tillförd men inte förnan — posten var noll så länge `detritus_init` var det. 1 454 kg av 3 371 låg i marken och såg ut som en läcka på 43 procent. Sviten hittade det på tick 0.

**Kvar att verifiera:** var floran landar. Förutsägelsen är 121 000 kg biomassa och omkring 66 000 plantor, nått kring tick 12 000-15 000 i stället för 45 000. Vid tick 6 000 stod den på 87 500 kg och 68 869 plantor, vilket ligger i banan.

Talen skalar linjärt med `nutrient_input`. Det gör bördighetsstegen enkel att sätta upp: fördubblad bördighet fördubblar alla tre.

### Sådden får den täthet konkurrensen ändå ger

*0087. Fynd ur en faunakörning som visade sig mäta fel sak.*

Sextio djur i den nyseedade världen kollapsade på hundra månader: floran föll 130 170 → 20 268 kg och faunan till noll. Men körningen var ogiltig, och skälet stod i första raden:

```
[flora] sådd nådde 130 169 kg av begärda 191 390 — cellrymden (16384) räckte inte
```

Sådden drog celler **utan återläggning**. Varje cell kunde få högst en planta, så 130 170 kg blev 16 384 individer på 7,94 kg. Jämvikten är 89 319 plantor på 1,32 kg.

Djuren mötte alltså sextusen jättar där det borde stå nittiotusen småplantor. Betningshorisonten verkar per planta — betaren tar skottet och lämnar roten — så refug, återväxt och funktionell respons såg en värld som inte uppstår i drift. Det förklarar också varför floran föll så fort trots att totalmassan låg nära jämvikten.

**Hur många plantor en cell rymmer ska avgöras av rotkonkurrensen, inte av sådden.** Den mekanismen finns redan och är verksam: anspråket är rotarea mot cellarea 1, överskott spiller till de sex grannarna, och summan skalas ner där marken är slut. Jämvikten har 5,45 plantor per cell. Bara sådden kände inte till den.

Ändringen är att dra celler **med** återläggning och låta antalet följa av en rimlig plantstorlek i stället för av världens cellantal:

```
flora_init_plant_mass = 1,32 kg     (uppmätt jämviktsmassa per individ)
n_flora = måltotal / plantmassa
cells   = rng.choice(n_cells, size=n_flora, replace=True)
```

Utfall vid samma måltotal: 144 993 plantor, 8,85 per cell, 16 383 av 16 384 celler bebodda, median 9 och max 23 per cell. Mot tidigare 16 384 plantor och exakt en per cell.

**Tätheten är dessutom självbegränsande.** Sådden köps ur den fria näringspoolen sedan 0086, så en cell med `nutrient_init` = 0,117 kg räcker till omkring fem plantor av den storleken — samma storleksordning som jämviktens 5,45. Vid `--flora-ratio 2000` och `init_pop 60` levererade sådden 119 984 kg av begärda 191 390, alltså praktiskt taget exakt jämviktsmassan 118 104. Taket är nu världens verkliga bördighet i stället för dess cellantal, och diagnostikraden säger det.

Med tjugo djur i den nya sådden håller sig beståndet på 17–26 över 3 000 tick i stället för att kollapsa.

**Kvar:** sådd flora har fortfarande slumpade traits och ingen rumslig struktur — inga fläckar, ingen släktskapsstruktur, ingen selektionshistoria. En kort inkörning behövs fortfarande, men några tusen tick i stället för tjugotusen.

### Fördröjd insättning och grundarfläck

*0088. Två fel som båda gjorde faunakörningar ogiltiga.*

**Faunan mätte en halvfärdig värld.** Sådden ger 56 procent av jämviktens stående gröda, produktionen skalar med den, och ett bestånd som ligger under bärkraften i den färdiga världen ligger över den i den halvfärdiga. Tjugo djur betade ner floran, tappade kondition — medelmassa 1,75 → 1,05 kg — och när floran väl växte tillbaka var beståndet redan för litet. `--fauna-at N` håller tillbaka insättningen tills floran nått jämvikt.

**Jämn utspridning garanterar Allee-fällan.** Synellipsen med `r_front = 7` och excentricitet 0,7 täcker `π r² (1-e)² / (1-e²)^{3/2}` = **38 celler** av 16 384, alltså 0,23 procent:

```
 20 djur  ->  0,04 i synfältet  ->   4 % av tickarna med någon i sikte
100 djur  ->  0,23              ->  21 %
300 djur  ->  0,69              ->  50 %
```

Bärkraften är tjugo djur; mötesfrekvensen kräver trehundra. Vid jämn utspridning är talen femton gånger isär, och beståndet kan inte samtidigt vara stort nog att hitta varandra och litet nog att få mat. Under omkring tio individer upphör reproduktionen helt — uppmätt: 24 födslar mellan tick 1000 och 3000, en enda mellan 6000 och 12000.

`--fauna-spawn-radius` sätter djuren i en fläck. Tjugo djur i tusen celler ger sexton gånger den globala tätheten och ungefär femtio procents mötesfrekvens i stället för fyra. Fläcken köper ett etableringsfönster, inte en lösning: tusen celler producerar omkring 3 400 kg per år och bär ett par individer, så beståndet måste sprida ut sig och möter då samma geometri igen. Vad den gör är att **skilja de två felen åt** — dör beståndet trots parningar under fönstret är det spridningen och inte fodret.

Tre följdfel som ändringen blottade, alla fångade av invariantsviten eller av synliga tal:

- Med fördröjd fauna är `fauna_mass0` noll, och florasådden — som skalas mot den — blev noll. Floran uteblev helt. Skalan tas nu ur den fauna som kommer.
- Djur som sätts in efter tick noll får sin massa gratis och måste bokföras som tillförd näring, precis som utgångstillståndet. Utan det drev balansen 2,2e-4.
- Sådden allokerade 333 333 slots för en sådd som marken sänkte till 82 885 plantor, och store:n växte till en halv miljon. Antalet kapas nu av vad den fria näringspoolen kan betala.

### Utbredningsmåttet

*0089. Litet, men det skiljer två fel som ser likadana ut i populationskurvan.*

Ett bestånd som diffunderar fritt sprids som roten ur tiden och tappar mötesfrekvens tills reproduktionen upphör. Ett som håller ihop planar ut på ett avstånd satt av kohesionen. Båda kan sluta i noll djur, men bara det första är ett geometriproblem.

`--stats` rapporterar nu avstånd till närmaste artfrände — medel och median, toroidalt — och andelen djur som har någon inom `ray_len_front`. Den andelen är den storhet som direkt förklarar parningsfrekvensen.

Referenspunkten är jämn utspridning. Synellipsen täcker `π r² (1-e)² / (1-e²)^{3/2}` = 38 areaenheter av 16 384 vid r = 7 och e = 0,7, alltså 0,23 procent, och tjugo djur ser då varandra fyra procent av tickarna. Ligger andelen väsentligt högre håller beståndet ihop.

Första mätningen, 800 tick efter insättning i en fläck med radie 20: **19 procent har någon inom synhåll** mot fyra vid jämn utspridning. Fläcken finns alltså kvar men glesnar.

**Och kohesion kräver inte ett grannskap.** Reynolds tre regler använder ett, men det är alignment och formationens stabilitet som behöver det. Aggregering — attraktion på avstånd, repulsion på nära håll — fungerar med den närmaste grannen, och den informationen finns redan i percepten som `N_ag`, `pred_bearing` och `pred_dist`. Sektorutvidgningen är därför inte en förutsättning för flockning, vilket jag felaktigt hävdade. Den ger jämnare alignment och en känsla för lokal täthet.

Sektoraggregat ökar inte heller synvidden: sex sektorer över samma ellips ser samma 38 celler. Detektionsproblemet löses varken av en granne eller av ett grannskap — det är radien som sätter det. Vad som kan lösas är att hålla ihop när man väl är tillsammans, och för det räcker en granne.

### Sociability som startvillkor

*0090. Kontrollerat experiment, inte en mekanismändring.*

Reflexen finns redan: `soc_bias = 2·soc − 1` svänger mot artfränden när `sociability` är hög och bort när den är låg. Men **nollpunkten ligger vid 0,5**, så halva en uniformt slumpad startpopulation styr aktivt bort från artfränder. Och driften uttrycks bara när någon syns — i storleksordningen tre procent av agenttickarna — så selektionen på locus hinner inte verka innan beståndets öde avgjorts. Egenskapen driver i praktiken neutralt.

`--sociability-init` sätter grundarnas värde. Locus muteras normalt vidare, så avkomman kan avvika; det är startfördelningen som styrs, inte taket.

Utbredningsmåttet från 0089 fick samtidigt sin **Poissonreferens**. Utan den är andelen inte tolkbar: den stiger med beståndets storlek även vid helt slumpmässig fördelning. I p89-körningen såg 70 procent någon inom synhåll vid femtio djur — men Poissonförväntan vid samma täthet är 62, och medelavståndet 8,58 mot 9,05 vid slump. Beståndet var alltså bara marginellt klumpat, och de 70 procenten kom av täthet och inte av kohesion. Kvoten mot förväntan är det tal som säger om djuren håller ihop.

**Baslinjen att jämföra mot är p89**, som är den första körning där beståndet bar sig självt: insatt vid tick 15 000 i en fläck med radie 20, oscillerande mellan 22 och 50 över 25 000 tick, 341 födslar och 361 unika individer, med floran i motfas — en rovdjur–bytesdjur-cykel. Bärkraften ser ut att ligga på 35–50, högre än den skattning på 15–25 som gjordes ur kollapskörningen.

Den kvarvarande flaskhalsen är inte detektion utan vad som händer efter den: 5 276 tillfällen då en partner sågs gav 364 parningar, alltså sju procent.

### Alignment — den tredje regeln

*0091. Mekanismen som saknades för att flockning ska vara möjlig.*

0090 visade att `sociability` inte producerar aggregering: kohesionskvoten mot Poisson mättes till 1,02, 0,98 och 1,10 för base, 0,65 och 0,80 — alla ett. Höga värden skadade dessutom: vid 0,95 dog två av tre populationer ut och medelbeståndet föll till 14 mot baslinjens 30.

Djuren betalade alltså kostnaden utan att få nyttan, och koden visar varför.

```python
REP_ZONE = 0.35
if Nd_f < REP_ZONE:                     # separation
    turn -= 0.70 * rs * biasN
else:                                    # kohesion
    wdist = clamp(1.0 - Nd_f, 0.0, 1.0)
    turn += 0.70 * soc_bias * wdist * biasN
```

Två av Reynolds tre regler fanns. **Alignment saknades helt**, och det är den regel som omvandlar ett möte till ett sällskap: två djur som möts och sedan matchar kurs färdas tillsammans, två som möts utan att matcha divergerar omedelbart.

Viktningen var dessutom omvänd. `wdist = 1 − Nd` är störst på nära håll, alltså starkast precis där separationen borde ta över och svagast där gruppen behöver dras ihop. Hos Reynolds verkar kohesionen på lång räckvidd.

Ändringen ger de tre reglerna var sin räckvidd:

```
nära      separation     stöt bort
mellan    alignment      matcha kurs      w = 4·x·(1−x), topp vid halva vägen
långt     kohesion       dra ihop         w stiger med avståndet
```

Alignment läser motpartens **kurs**, inte dess arvsmassa — en observerbar storhet. Den hämtas i reflexen från den redan detekterade agenten, så `OBS_DIM` är oförändrad.

En tredje rättelse: utforskningsdriften dämpades med `abs(soc_bias)`, så även ett djur som *undviker* artfränder slutade söka föda. Dämpningen gäller nu bara den som söker sällskap.

**Mekanismen, inte beteendet.** Vad som kodas är att alignment är möjlig; `sociability` styr styrkan och är evolverbar. `--sociability-init` är fusket vi mäter med under utvecklingen, och locus släpps fritt när mekanismen visat sig fungera.

**Overifierad.** Sandlådan hinner inte en giltig körning: faunan måste sättas in i en flora vid jämvikt, alltså tidigast tick 15 000, och 40 000 tick tar tjugo minuter. Kohesionskvoten mot Poisson är måttet som avgör om alignment gör skillnad.

### Synfältet och minnet

*0092. Två fynd ur en visuell körning, båda räknebara i efterhand.*

0091 gav ingen mätbar flockning: kohesionskvoten mot Poisson låg kring ett i alla fyra nivåer och båda körningarna, med spridning inom en nivå från 0,79 till 1,88. Medelbeståndet var oförändrat, 24,2 mot 25,3. Vid visuell granskning syntes djuren upptäcka varandra frontalt, göra en ömsesidig riktningsändring — och sedan fortsätta i tangentens riktning.

**Synfältet är blint åt sidan.**

```
r(θ) = r_front · (1−e) / (1 − e·cos θ)     r_front = 10, e = 0,7

rakt fram    10,0        åt sidan   3,0
snett bak     2,1        rakt bak   1,8
```

En flockkamrat som färdas jämsides på fyra enheters avstånd är osynlig — och det är just där en flockkamrat befinner sig. Alignment kan inte fungera i ett sådant synfält oavsett hur regeln formuleras.

Sedan 0084 läser världskanalerna sitt grannskap isotropt via sektoraggregat, så ellipsen styr numera **bara** var en artfrände kan upptäckas. Att sänka excentriciteten till 0,3 påverkar därför ingenting annat: tio fram, sju åt sidan, 5,4 bak. Framåtriktningen är kvar men sidosynen räcker för att hålla sällskap. Det bör också höja parningsfrekvensen, som legat på sex till sju procent av alla tillfällen då en partner setts, orörd av allt vi gjort.

**Tidsskalan är knapp.** Vid 0,74 enheter per tick och sensing var tionde tick i vila förflyttar sig djuret 7,4 enheter mellan två sensingar — nästan hela synfältets längd. Alignmentfönstret är fyra och en halv enheter brett, vilket två djur på frontal kurs sluter på tre tick. De hinner ett enda samplingstillfälle per möte.

`social_memory_ticks` låter en sedd artfrände minnas efter att den lämnat synfältet. Positionen dödräknas framåt längs dess senast sedda kurs och tilltron avtar linjärt med åldern. Minnet styr **bara** — parning och predation kräver fortfarande en verkligt detekterad motpart.

Sätt `social_memory_ticks = 0` för att pröva excentriciteten ensam. De två ändringarna är avsiktligt separerbara.

### Rörelse- och perceptionsflaggor

*0093. Verktyg, inte beteende. Förvalen är oförändrade.*

Efter 0092 syntes fortfarande ingen flockning, varken vid ekologisk täthet eller i ett tätt visuellt test med `sociability = 0,9`. Mätning av reflexen visade att den **verkar**: den utlöses i 63 procent av anropen, flyttar styrkommandot med median 0,128 och klipps aldrig av mättnad. Men var tredje detektion gäller en **annan individ**, och var sjätte byter den sociala termen tecken. Nettoeffekten över ett möte är en slumpvandring i kurs.

Orsaken är dimensionslös och räknebar:

```
fart median 44 per månad  ->  0,88 enheter per tick
sensing var 10:e tick i vila
sträcka mellan två sensingar   8,80 enheter
synvidd                        7,00 enheter
kvot                           1,26
```

**Djuret förflyttar sig längre mellan två sensingar än synfältet är långt.** En granne som syns vid en sensing är ofta utanför räckhåll vid nästa — inte för att den flyttat sig, utan för att observatören gjort det. Vid det täta testet fanns bara två kandidater inom synvidd i median, så grannbytena beror på att den gamla grannen lämnat synfältet, inte på att kandidaterna är många.

Kvoten går att sänka från två håll, och båda ska kunna prövas utan kodändring:

```
--drag-lin      farten sätts av kraftbalansen F0·M^(2/3) mot drag_lin·v + drag_quad·v²
--drag-quad     vid v = 44 dominerar den linjära termen fyra mot ett
--v-max         binder inte vid förval: taket är 100, realiserad fart 44
--sense-idle    tick mellan sensingar i vila, förval 10
--sense-alert   tick mellan sensingar i beredskap, förval 3
```

Uppmätt:

```
drag_lin  220    fart 44,0    8,80 enh mellan sensingar    kvot 1,26
drag_lin 1350    fart  8,3    1,65 enh mellan sensingar    kvot 0,24
```

1350 ger alltså 81 procents fartsänkning och fyra observationer per gång en granne passerar synfältet.

Att räkna med vid sänkt fart: rörelse kostar energi, så åtta gånger långsammare djur betalar långt mindre för locomotion och energibudgeten ändras kraftigt. Betningsräckvidden `ceil(v·dt)` förblir 1 i båda fallen.

### Sådden mot marken, inte mot konsumenterna

*0094. Samma koppling har nu brustit fyra gånger.*

`target_mass = flora_init_mass_ratio · fauna_mass0` kräver att det finns fauna att skala mot. Bristerna i tur och ordning: vid ändrad världsstorlek gav samma ratio hundra gånger fel födotäthet; vid ändrad `init_pop` likaså; vid fördröjd fauna blev målet noll och floran uteblev; och senast vid `--init_pop 0` sådde en bördighetsstege med tolv körningar **en enda planta på 7,64 kg** och mätte därmed ingenting alls.

Rätt storhet fanns hela tiden. Sedan 0087 köps sådden ur den fria näringspoolen, så bördigheten var redan taket — nu blir den **målet** i stället för en spärr.

```
init_pop=0   nutrient_init=0,117   ->   82 201 plantor,  94 782 kg
init_pop=0   nutrient_init=0,936   ->  657 608 plantor, 851 541 kg
init_pop=20  nutrient_init=0,117   ->   51 588 plantor,  65 807 kg
```

Vid faktor 1 hamnar sådden på 94 782 kg mot jämviktens uppmätta 118 104, alltså i rätt storleksordning utan att någon parameter behöver ställas per körning. `flora_init_mass_ratio` används fortfarande när fauna finns, så befintliga körningar är oförändrade.

Åttafaldig bördighet ger 657 608 plantor, alltså **åtta gånger fler och inte större**. Det är en första indikation på att antalet skalar linjärt med bördigheten och att en femdubbling därför kostar omkring 160 ms/tick — men det är sådden och inte jämvikten, och bördighetsstegen ska avgöra saken.

### Mutationssteget och grundarspridningen

*0095. Två fel som tillsammans gjorde evolutionen omöjlig på våra tidsskalor.*

Analys av `life.jsonl` från p89 och p91 visade att fenotyperna är i praktiken kloner. I p89 hade 203 individer med kull och 158 utan **identisk median på tre decimaler** i `A_mature`, `M_target`, `sociability` och `mobility`. I p91 låg `median_M` fast på exakt 0,714 kg i varje mätpunkt från tick 540 och framåt.

**Den verksamma mutationsstorheten är `σ√p`, inte `σ`.**

```
traits_sigma = 0,02   traits_p = 0,05   ->   σ√p = 0,0045 logit/generation
                                        ->   0,0007 fenotypenheter
```

Uppmätt spridning bland 264 avkommor i p91: 0,0017 fenotypenheter. Vid mutation-drift-jämvikt `V = 2·Ne·σ_m²` svarar det mot **Ne ≈ 5** — i ett bestånd som räknade tjugo till femtio individer. Två grundarlinjer av tjugo tog 73 procent av avkommorna, och sex av tjugo lämnade ingen avkomma alls.

Drift raderar dessutom startvariationen snabbare än den kan användas:

```
Ne =  5    kvar efter 70 generationer   0,1 %    halveringstid    7 gen
Ne = 25                                24,3 %                    34 gen
Ne = 50                                49,5 %                    69 gen
```

**Kravet.** För att flytta en egenskap en halv fenotypenhet över 200 generationer vid måttlig selektionsintensitet (i = 0,2) krävs σ_A ≈ 0,078 i logit-rymden, vilket vid Ne = 20–50 motsvarar σ_m mellan 0,008 och 0,018.

```
traits_sigma  0,02 -> 0,05        traits_p  0,05 -> 0,15
σ√p           0,0045 -> 0,019     drygt fyra gånger
```

Högre än så är kontraproduktivt: mutationssteget börjar då konkurrera ut selektionen, och egenskaperna blir brus i stället för anpassningar.

**Grundarspridningen.** `--sociability-init` satte alla grundare till samma tal, så p90 och p91 jämförde tre konstanter snarare än tre startfördelningar. `sociability_init_sd` gör värdet till ett medelvärde: vid 0,5 i logit-rymden blir fenotypspridningen 0,077 kring 0,8, alltså p10 0,685 och p90 0,873. Det är samma storleksordning som den stående variation en verklig grundarpopulation bär, och drygt hundra gånger den effektiva mutations-sd:n per generation.

**Förbehåll.** Ne ≈ 20–50 är förutsättningen för att någotdera ska verka. Vid census 20–50 med skev reproduktion får vi Ne = 5, och då blir två linjer av tjugo två linjer av tjugo oavsett mutationstakt.

### Reproduktionen är inte energibegränsad

Ur `pop.jsonl` från p89, andel av energiintaget:

```
underhåll (basal)   77,8 %      termoreglering   60,1 %
rörelse              7,0 %      tillväxt          0,0 %
dräktighet           0,0 %
```

Dräktigheten är fem tiopotenser mindre än underhållet. Sjutton månader mellan kullar kan alltså inte förklaras av att spara ihop energi — kvar står dräktighetstiden och partnersökningen, och den senare är mätt till **fjorton månaders väntan efter mognad** med 42 procent som aldrig får någon kull.

Underhåll och termoreglering summerar till 138 procent av intaget: beståndet går med underskott och lever på reserven mellan måltider. Tillväxten är nära noll, vilket förklarar varför medianindividen aldrig når mer än hälften av `M_target`. Att termoregleringen ensam tar 60 procent av intaget är värt en egen undersökning.

`repro_cooldown_s = 8,0` binder aldrig: median kullintervall är 16,2–17,3 månader och **noll procent** av intervallen ligger under parametern.

### Köldaversionen får en läsare

*0096. En egenskap som fanns men inte gjorde något.*

`cold_aversion` hade **fem förekomster i hela repot**, alla i `phenotype.py`: deklaration, intervallgränser, härledning och export till loggen. Noll läsare. Djuren bar en ärftlig köldaversion som inte påverkade någonting.

Följden är mätbar i p89. Rumslig analys av 311 dödsfall mot temperaturfältet:

```
                dödsfall   andel   andel av världen
T < 5 °C            183    58,8 %          30,5 %
5-10                 66    21,2 %          14,1 %
25-30                 8     2,6 %          19,5 %

svält   n=233   T median  2,6 °C
skada   n= 76   T median 12,2 °C
```

**Svältdöden är en kylddöd.** Åttio procent av dödsfallen sker under tio grader. Och djuren drev dit: temperatur vid födsel median 11,5, vid död 3,8, med 68 procent som slutade kallare än de föddes. Vägsträcka 1 372 mot nettoförflyttning 175 — ren slumpvandring.

Kostnaden förklarar varför det dödar:

```
Tenv    termo/basal      fixkostnad relativt 2,6 °C
  0        1,23                 1,00
 12        0,84                 0,86
 25        0,40                 0,65
 30        0,23                 0,57
```

Vid noll grader kostar termoregleringen mer än hela basalmetabolismen. Underhåll plus termo låg på 138 procent av energiintaget; i de varmaste banden vore samma post 79 procent. Skillnaden mellan kroniskt underskott och överskott ligger i var djuret står.

**Ändringen** lägger temperaturen som tredje världskanal i sektorpercepten från 0084 — samma gather, ingen mättnad, eftersom temperatur är ett värde och inte en mängd. Reflexen styr mot den lokala gradienten, beräknad som viktad vektorsumma över sektorernas avvikelse från sitt medelvärde, skalad av `cold_aversion` och av hur mycket djuret faktiskt fryser.

Utfall efter 1 500 tick med 60 djur:

```
start                     T median 13,5
tick 1500                 T median 22,6     (världens median 12,2)
  hög cold_aversion                24,7
  låg cold_aversion                16,2
```

**Motverkande konsekvens finns i geometrin.** De varma banden är ungefär en fjärdedel av världen. Den som söker värme trängs med alla andra som gör det och betar hårdare lokalt; den som tål kyla får resten av världen. Det är en nisch-axel, inte en gratis vinst.

Och koncentrationen är en biprodukt värd att mäta: samlas djuren i banden fyrdubblas tätheten där, vilket mildrar mötesproblemet — fjorton månaders väntan efter mognad, 42 procent barnlösa — utan att någon flockningsmekanik behöver fungera.

### Parningsvillig som egen sökkanal

*0097. Defekten stod dokumenterad från början.*

Detektionen var odiskriminerande: `_acquire_neighbours` gav närmaste artfrände oavsett tillstånd, och filtret på parningsvillighet kom först efteråt i `_resolve_detected_agent`. Var den närmaste ovillig hade djuret **ingen** partner alls — även om en villig stod tio procent längre bort. Det är precis den defekt `docs/arkiv/rorelsens-arkitektur.md` beskriver: fel granne närmast blockerar parningsdriften.

Med 32,7 procent grannbyten mellan på varandra följande detektioner byttes målet dessutom under approachen. En villig partner byter inte tillstånd varje tick, så en egen kanal ger något stabilt att hålla fast vid under de åtta till fyrtio tick det tar att sluta avståndet.

Ett parningsberett djur söker nu närmaste **villiga** inom synhåll; övriga söker närmaste artfrände. Sorteringsnyckeln gör det utan en andra gather. Lokaliteten är orörd — samma celler, samma synellips. Biologiskt är det en separat perceptuell kanal och inte en genväg: läten, dofter och uppvisning är evolverade just för att vara märkbara på avstånd.

**Bakgrund ur p96.** Sex körningar vid f4-bördighet med 80 startdjur. Perceptionen löstes — andelen blinda gick från 96,9 procent i p89 till 62–72 — och toppopulationerna nådde 159–193 mot tidigare högst 113, med upp till 942 unika individer. Men parningsandelen föll från 6,5 till 2,1 procent, och andelen reproduktionsberedda som ser en partner utanför parningsradien steg från 0,9 till 21,8.

`halv-s2` genomlevde fyra fullständiga rovdjur–bytesdjur-cykler över 60 000 tick, med återhämtning från tre individer till nittiotvå tre gånger om, innan den fjärde bottnen tog den. Långsammare djur ger grundare svängningar och överlevnad genom bottnarna.

**Vad som inte var problemet.** Reproduktionens kostnad är korrekt bokförd: fostervävnad byggs ur moderns reserv kilo för kilo, och räcker inte reserven kataboliserar hon egen vävnad. `E_build_gestation` är bara syntesarbetet ovanpå materialet — att jämföra den mot basalmetabolismen och dra slutsatsen att reproduktionen är gratis var en felläsning. Kullintervallet ligger på 15,6 månader i p96 mot 17,3 i p89, alltså praktiskt taget oförändrat mellan en explosiv och en stagnerande körning: takten är fysiologisk och redan emergent. `repro_cooldown_s = 8` binder i ingendera.

Explosionen kom från antalet, inte från takten. Median kullar per individ är fortfarande noll, medelvärdet 0,92 — populationen växer genom att fler individer lyckas alls.

**Nästa steg.** `mating_radius = 3,0` motsvarar nästan tre cellbredder och en träffyta på 28 celler, med grannavstånd 1,07. Parning bör kräva samma cell, alltså radie kring 0,6. Men att strama åt den innan approachen håller skulle sänka träffytan trettiofem gånger och stoppa reproduktionen helt — radien sätts därför efter att den här ändringen mätts.

### Säsongsbunden parning

*0098. Kvadreringen är det som dödar reproduktionen.*

Beredskapen var asynkron: varje individ blev redo på sin egen tidtabell. Uppmätt i p97 var **14,8 procent** av agenttickarna reproduktivt klara, och två djur måste vara det *samtidigt*:

```
båda redo   0,148²  =  2,2 %
```

Innan de ens ska hitta varandra och sluta avståndet. Det förklarar också varför 0097 inte hjälpte: att söka närmaste **villiga** i stället för närmaste artfrände gör målet längre bort när villiga är sällsynta, och andelen utanför parningsradien steg från 21,8 till 23,3 procent. Premissen var fel — problemet var inte fel granne närmast utan att villiga partners knappt finns.

Grindas beredskapen till en period blir alla redo samtidigt:

```
i dag                0,148² × 12 mån  =  0,26 månadsekvivalenter per år
tvåmånadersfönster   1,0²   ×  2 mån  =  2,0        ungefär åtta gånger fler
```

Två loci: `breed_phase` (när på året) och `breed_sync` (hur snävt). Grinden är von Mises-liknande, `exp(k·(cos Δ − 1)) ≥ 0,5`:

```
skärpa 0    fönster 12,0 mån    ingen säsong — dagens beteende
skärpa 1             4,9
skärpa 3             2,7
skärpa 6             1,9
```

Vid skärpa noll är grinden konstant ett, så det asynkrona beteendet är bevarat som en punkt i parameterrummet snarare än borttaget. Kuen är årscykeln som redan finns — `year_len` med sinusformad temperatur — så ingen ny perception behövs.

**Avvägningen är verklig och behöver inte uppfinnas.** En strikt säsongsparare som missar fönstret väntar ett år. Ju snävare synkronisering, desto större vinst i mötesfrekvens och desto större risk att individen inte är i kondition just då. Den adaptiva motiveringen är också verklig: säsongsparare synkroniserar för att avkomman ska födas när fodret är rikligt, och floran har en temperaturgrindad tillväxtcykel.

`n_traits` går från 38 till 40.

### Om sådden vid hög bördighet

p97 visade självgallring rent: sådden gav 328 804 plantor på 1,27 kg, jämvikten 92 370 på 3,42 kg. Antalet faller till 28 procent medan medelmassan nästan tredubblas — emergent ur rotkonkurrensen om cellarean och ljuskonkurrensen om höjd, inget i koden säger att beståndet ska gallra sig.

Praktisk följd: `flora_init_plant_mass = 1,32` sattes mot jämvikten vid f1, men vid f4 är den 3,42. Skalas plantmassan med bördigheten hamnar sådden nära jämvikt direkt, och inkörningen kortas från fjortontusen tick till några tusen.

### Följ samma individ

*0099. Nödvändigt men inte tillräckligt.*

Valet av artfrände var alltid "närmaste", och närmaste granne är en **instabil referens**: två djur på snarlikt avstånd byter plats i rangordningen vid minsta rörelse.

```
fart 37,5   sträcka/sensing 7,51   grannbyte 32,8 %
fart 23,2   sträcka/sensing 4,65   grannbyte 32,9 %
```

Samplingskvoten förbättrades en tredjedel och grannbytet rörde sig inte alls. Förklaringen att grannen hann lämna synfältet mellan sensingar var alltså fel — det är måttet som är instabilt, inte perceptionen som är för gles.

Följden var att den sociala reflexen svängde mot A, sedan B, sedan A. Amplituden var stor — median 0,128 i styrkommandot, aldrig mättad av klippning — men riktningen inkoherent. Kohesionskvoten mot Poisson har legat på 1,0 genom fyra patchar.

Ändringen gör den tidigare följda individen till förstahandsval så länge den är synlig, som ett halvt steg i sorteringsnyckeln — parningsvillighet väger fortfarande tyngre än vanan. Ingen global koordination: samma celler, samma synellips, samma gather. Bara valet inom grannskapet ändras. Ballerini m.fl. 2008 visade att starar följer bestämda grannar över tid snarare än de närmaste.

```
grannbyte        32,9 %  ->   8,6 %
kohesionskvot     1,00   ->   1,03
medelavstånd      4,67   ->   4,06     (Poisson-förväntan 4,67)
```

**Stabiliteten var nödvändig men inte tillräcklig.** Målvalet är åtgärdat och flockningen uppstår ändå inte. Medelavståndet ligger något under förväntan, vilket är en antydan men inte mer.

Nästa hypotes ska alltså sökas någon annanstans än i målvalet. Kvar står aggregat över grannskapet — tyngdpunkt för kohesion, medelkurs för alignment, närmaste avstånd för separation — som är vad Reynolds faktiskt gör. Medelvärden hoppar inte, men de bär också en riktning som en enskild granne inte kan ge: mot mitten av gruppen snarare än mot en individ.

### Reynolds tre regler på grannskapet

*0100. Kohesionen svarar för första gången. Alignment gör det inte.*

En enskild granne kan bara ge riktningen mot **den grannen**. Djur som svänger mot närmaste artfrände roterar runt varandra i stället för att konvergera. Ett aggregat ger riktningen mot gruppens **tyngdpunkt**, och det är en annan storhet.

0099 gjorde målvalet stabilt — grannbyte 32,9 → 8,6 procent — utan att kohesionskvoten rörde sig från 1,0. Stabiliteten var nödvändig men inte tillräcklig.

Artfränder byggs nu som täta per-cell-fält med `bincount` över `fauna_slots`, samma mönster som `flora_cell_mass`: antal och hastighetssumma. De går genom samma gather som flora, detritus och temperatur, och roteras till kroppsram — sektorindex med fraktionell förskjutning, vektorkomponenter med egen kurs avdragen.

**Vikterna delas, inte adderas.** De tre reglerna får dela på samma totala vikt som den enda kohesionstermen hade: 0,40 för tyngdpunkt, 0,20 för medelkurs, separationen oförändrad. Flockningen ska vara en drift bland flera — föda, värme, flykt och parning verkar oförändrat — inte ta över styrningen.

```
              inom synhåll   Poisson   kvot   nn/Poisson   kursordning
soc 0,1          84,7 %       82,1 %   1,03   4,34/4,73      0,067
soc 0,9          88,9 %       83,1 %   1,07   4,06/4,66      0,065
```

**Kohesionen svarar på `sociability` för första gången.** 1,07 mot 1,03, och medelavståndet 4,06 mot Poisson-förväntan 4,66. Effekten är liten men den är den första som alls beror på egenskapen.

**Alignment ger ingenting.** Kursordningen ligger på 0,066 i båda fallen, och slumpvärdet för 185 individer är 0,074 — kurserna är helt okorrelerade. Termen är 0,20 · soc_bias · (fel/π), alltså i storleksordningen 0,08 mot en total styrsignal som domineras av föda, värme och flykt. Att höja den skulle bryta mot att flockningen inte får ta över, så nästa steg är inte mer vikt utan att förstå varför riktningen inte hålls mellan tick.

### Ett synfält, inte två

*0101. Städning av en artefakt från den stegvisa migreringen.*

Individidentifieringen ärvde strålmodellens ellips från 0085, medan världskanalerna sedan 0084 läser en cirkel via `cells_within_many`. Samma djur hade därmed **två olika synfält för artfränder**:

```
aggregatet (sektorer)   cirkel, radie 10, 314 celler
identiteten             ellips: 10 framåt, 7 åt sidan, 5,4 bakåt
```

Ett djur kunde känna att det fanns artfränder rakt bakom sig utan att kunna identifiera någon av dem, och de två kanalerna gick därför inte att jämföra. Det var inte designat — det var en rest från 0085, där ellipsen bevarades för att inte ändra beteendet, med sektorkanalerna lagda ovanpå.

Den framåtriktade biasen var motiverad för jakt och födosök, men **födosöket använder den inte längre**. Ellipsen påverkade i praktiken ingenting utom vilka artfränder som kunde identifieras, och för flockning är den aktivt skadlig: en flockkamrat färdas jämsides, och där var räckvidden kortast.

`ray_eccentricity` har därmed noll läsare och kan tas bort när strålmodellens övriga rester städas — `RaySensors.sense` och `see_agent_first_hit` är också döda sedan 0084 och 0085.

```
                   före 0101    efter
kohesionskvot          1,07      1,03
medelavstånd      4,06/4,66   4,14/4,74
kursordning           0,065     0,097     (slumpvärde 0,074)
```

Kursordningen steg över slumpvärdet för första gången. Effekten är liten och ett enskilt mått på 182 individer, men det är rätt tecken och det kom av att synfältet blev konsistent.

### Kortsiktig plan för flockningen

Alignment kan inte verka i nuvarande brusregim. `tau_dir` interpolerar mot `explore_drive` och ligger vid `dir_tau_local = 0,35` som lägst:

```
riktningsbrus per tick              0,34 rad = 19 grader
ackumulerat över 10 tick            1,07 rad = 61 grader
alignmentkorrigering per sensing    0,04 rad =  2 grader
```

Bruset är trettio gånger starkare och verkar tio gånger oftare. Kursen randomiseras helt mellan två observationer. Att höja vikten till dominans är uteslutet — flockningen ska vara en drift bland flera.

Tre åtgärder, i ordning:

1. **Sensa oftare när grannar finns.** Artfrändedetektion utlöser beredskap, `sense_alert_steps = 3` mot `sense_idle_steps = 10`. Tre gånger tätare korrigering mot samma brus. Sensing kostar energi, så avvägningen finns redan.
2. **Sänk bruset när djuret följer någon.** `tau_dir` interpolerar redan mot `explore_drive`; att låta flockning räknas som "har ett mål" är en rad och är biologiskt riktig — ett djur som följer flocken irrar inte.
3. **Låt alignment verka mellan sensingar.** Grannarnas medelkurs finns i `_soc_sectors` och skulle kunna appliceras varje tick, precis som `_nb_mem` bär position mellan observationer.

### Avståndsberoende sensing och lugnare kurs i flock

*0102. Kohesionen svarar tydligare. Alignment fortfarande inte.*

**Sensingfrekvensen blir avståndsberoende**, som ekolokalisering: långsamma ping när ingenting är i närheten, tätare ju närmare grannen kommer. Intervallet interpolerar linjärt mellan `sense_alert_steps` och `sense_idle_steps` efter grannens avstånd i förhållande till synvidden.

Två fasta steg räckte inte. Riktningsbruset verkar varje tick och ackumulerar 61 grader över tio, mot en alignmentkorrigering på två grader per sensing — kursen randomiseras helt mellan två observationer. Sensing kostar energi, så avvägningen finns redan: ett djur som ständigt har grannar nära betalar mer.

**Riktningsbruset sänks när djuret följer flocken.** `tau_dir` interpolerade redan mot `explore_drive` — låg utforskning ger rakare färd — och att följa en granne är lika mycket "har ett mål" som att stå på föda. Ett djur som följer flocken irrar inte.

```
                 0100      0101      0102
kohesionskvot    1,07      1,03      1,11    (soc 0,9)
                 1,03      —         1,08    (soc 0,1)
medelavstånd  4,06/4,66  4,14/4,74  3,95/4,73
kursordning      0,065     0,097     0,025
```

Kohesionen har nu stigit tre mätningar i rad och medelavståndet ligger sexton procent under Poisson-förväntan. Djuren håller ihop mer än slumpen — svagt, men konsekvent.

**Alignment ger fortfarande ingenting**, och kursordningen svänger mellan 0,025 och 0,097 kring slumpvärdet 0,074 utan mönster.

**Måttet är dessutom fel.** Kursordningen beräknas globalt över hela populationen. Finns flera flockar som rör sig åt olika håll blir den låg även vid perfekt lokal samordning. Det som ska mätas är **lokal** ordning — medelkursen bland grannar inom synhåll, jämförd med samma mått i en slumpblandad population. Innan det är gjort vet vi inte om alignment är trasig eller osynlig.

**Kvar att göra:** låta alignment verka mellan sensingar, och städa strålmodellens rester. `RaySensors.sense`, `see_agent_first_hit` och `ray_eccentricity` har alla noll verkliga anropare sedan 0084, 0085 och 0101 — men reservgrenarna i `_run_full_sensing` gör att en borttagning behöver verifieras med omsorg snarare än göras blint.

### Strålmodellens reservgrenar bort

*0103. Verifierat dött innan borttagning.*

`_run_full_sensing` hade två reservgrenar kvar från migreringen: `if sectors is None` föll tillbaka på `RaySensors.sense`, och `if neighbour is False` på `see_agent_first_hit`. Båda är rester från 0084 och 0085, där den gamla vägen bevarades för säkerhets skull.

Mätt över två parameteruppsättningar, 400 tick vardera:

```
_run_full_sensing anrop              23 209
RaySensors.sense                          0
RaySensors.see_agent_first_hit            0
```

Grenarna togs aldrig. Att låta dem ligga kvar dolde dessutom att metoderna var döda — de såg ut att ha anropare.

Grenarna är borttagna. Metoddefinitionerna står kvar tills vidare men har nu bevisligen ingen väg in; de kan tas i en egen omgång tillsammans med `_rebuild_cache`, strålvikterna och `sample_flora_rays`, vilket är en större operation än den här. `ray_eccentricity` är satt till noll och märkt oanvänd sedan 0101.

### Flocken som relation

*0104. Alignment ger utslag för första gången.*

"Alla inom synhåll" ger en flock som byter medlemmar varje gång någon passerar: två flockar som möts smälter omedelbart samman, och en ensam vandrare fångas av den första grupp den korsar. Ingen identitet över tid.

Medlemskapet byggs nu upp som en **affinitet** — den stiger med `flock_gain` vid varje observation och avtar med `flock_decay` mellan dem. Vid 0,25 och 0,90 krävs ungefär fyra observationer för full medlem, och en granne som försvinner tappas efter ungefär trettio. En främling som passerar får låg vikt tills den varit där ett tag.

**Kohesion och alignment behandlas olika.** Kohesionen behåller det täta per-cell-fältet — att dras mot där det finns artfränder alls är rimligt även för icke-medlemmar — medan alignment blir medlemsviktad. Det ger en naturlig asymmetri: man dras mot främlingar men följer bara sina egna.

Aggregatet i `_build_sector_percept` kan inte viktas per observatör, eftersom alla läser samma fält. Alignment räknas därför i `_acquire_neighbours`, över varje djurs egna kandidater — listan finns redan efter filtreringen, så det är ingen ny gather.

**Och måttet var fel.** Kursordningen beräknades globalt över hela populationen och blir låg även vid perfekt lokal samordning om flera flockar rör sig åt olika håll. Rätt mått är lokal ordning — medelkursen bland grannar inom synhåll — jämförd med samma mått i en slumpblandad population.

```
                 lokal kursordning   blandad kontroll   kvot
soc 0,1                0,404              0,430         0,94
soc 0,9                0,494              0,407         1,21
```

Tjugoen procents överskott vid hög sociability och inget vid låg. Medianflocken har 25 medlemmar över affinitetsgolvet. Kohesionskvoten ligger kvar på 1,07–1,08 med medelavstånd 3,79 mot Poisson-förväntan 4,68, alltså nitton procent tätare än slumpen.

Flockning finns nu i mätbar form: djuren håller ihop tätare än slumpen och samordnar kurs med dem de känner.

### Ett varmt bälte, inte två

*0105. Ett räknefel som delade världen i två.*

```python
band_lat = -cos(2π · row / h)          # en cykel: -1 -> +1 -> -1
T        = T_eq - dT_pole · |lat|^1.5   # absolutbeloppet dubblar frekvensen
```

`band_lat` gjorde **en** cykel över världen, men klimatet läser `|lat|`, och absolutbeloppet dubblar frekvensen. Resultatet blev två varma och två kalla band i stället för ett av varje — uppmätt profil över 256 rader hade period 128.

Konsekvensen är värre än estetisk. **De två kalla banden delade den beboeliga världen i två frånskilda remsor.** Djur i den ena nådde inte den andra utan att korsa en zon där termokostnaden överstiger basalmetabolismen, och populationen fragmenterades i två delbestånd — i en modell där den effektiva populationsstorleken redan mätts till fem.

Latituden är nu `(1 − cos(2π·row/h)) / 2`: noll vid rad 0, ett vid rad h/2, tillbaka till noll vid rad h. Ett sammanhängande varmt bälte och ett sammanhängande kallt, båda hela vägen runt torusen — den närmaste analogin till jordens ekvator och poler som en torus tillåter.

```
                    före        efter
median              12,2 °C     19,4 °C
andel över 15 °C     ~35 %       58 %
andel över 20 °C     ~28 %       49 %
```

Medianen steg sju grader eftersom absolutbeloppet gav dubbelt så mycket kall yta. Termokostnaden i mediancellen faller därmed omkring tjugo procent.

**All temperaturkalibrering gjord före den här patchen är oanvändbar**, och det gäller även bärkraftsmätningarna: en varmare värld med sammanhängande beboelig zon bär fler djur vid samma bördighet.

### Scenariot som fil

*0106. Utgångsläget blir data i stället för kommandorad.*

Kommandoraden hade vuxit till fjorton flaggor varav sex bara beskrev scenariot, och tre av dem — `nutrient_input`, `nutrient_init`, `detritus_init` — skalar alltid tillsammans men räknades fram för hand vid varje körning. De hann gå isär två gånger.

**Bördigheten blir ett tal.** Jämvikten är linjär i näringsflödet, så faktor 4 betyder fyra gånger alla tre. Det går inte längre att sätta dem inkonsekvent.

**Insättningen uttrycks som en princip.** `fauna.insatts_vid: jamvikt` i stället för ett tickvärde valt på känsla — det felet gjorde både p87 och p97 ogiltiga, eftersom faunan mötte en halvfärdig flora och därmed låg över bärkraften just då fastän den legat under i den färdiga världen.

**Flera grundargrupper.** `flackar: 3` ger tre skilda fläckar i stället för en. En enda fläck ger en enda linje: i p91 tog två grundarlinjer av tjugo 73 procent av avkommorna, och den effektiva populationsstorleken mättes till fem.

```yaml
namn: f4-flock
varld:   {bredd: 64, hojd: 256, bordighet: 4.0}
fauna:   {antal: 80, insatts_vid: jamvikt, flackar: 3, flackradie: 20.0, max_antal: 8192}
fysiologi: {fartskala: 0.5, sociability: 0.8, sociability_sd: 0.5}
```

Uttryckliga flaggor vinner över filen, så ett scenario kan användas som utgångsläge och enskilda tal varieras ovanpå.

`kor.sh` tar scenario, utdatakatalog och ticks. Katalogen får scenariot, commit-hashen, en `dirty.txt` med eventuella oincheckade ändringar och hela konsolutskriften — så att en körning går att förstå långt efteråt utan terminalhistorik. Att blanda ihop vilken patch en körning gjordes mot har hänt flera gånger under arbetet.

```
./kor.sh scenarios/f4-flock.yaml runs/p106 60000
```

### Jämvikten upptäcks, inte gissas

*0107. Sista gissningen ur scenariot.*

`fauna.insatts_vid: jamvikt` översattes till en konstant på 20 000 tick. Det var mätt vid bördighet 1 och 4 och därmed en gissning utanför det intervallet — jämvikten infaller olika sent vid olika bördighet, eftersom sådden ligger närmare målet ju rikare marken är men gallringen tar längre tid när plantorna är fler.

Simuleringen upptäcker den nu själv. `fauna_at < 0` betyder jämvikt: floramassan mäts var `flora_eq_window` tick, och faunan sätts in när den relativa förändringen faller under `flora_eq_tol`.

```
flora_eq_window = 1000     flora_eq_tol = 0,01     flora_eq_max_ticks = 40000
```

En procent per tusen tick. Uppmätt låg floramassan på 2,5 procent per 5 000 tick vid tick 30 000, alltså långt under tröskeln, medan den under uppbyggnaden ändras tiotals procent per fönster. Takgränsen finns för att en värld som aldrig stabiliseras inte ska hänga för evigt.

Skälet att detektera i stället för att gissa är mätt: faunan mot en halvfärdig flora mäter fel sak. Sådden ger omkring hälften av jämviktens stående gröda, produktionen skalar med den, och ett bestånd som ligger under bärkraften i den färdiga världen ligger över den i den halvfärdiga. Det gjorde både p87 och p97 ogiltiga.

**Overifierad i drift.** Sandlådan hinner inte fram till jämvikt inom sin tidsgräns; mekaniken är prövad men inte själva utlösningen. Raden `[flora] jämvikt vid tick N` i utskriften visar när den slår till, och det talet bör jämföras med de 12 000–15 000 där floraantalet planade ut i p94.

### Jämvikten kräver att både massa och antal står still

*0108. Detektorn från 0107 mätte fel storhet.*

```
tick 3000   flora 105 019   M_flora 237 156
tick 4000   flora  84 720   M_flora 236 088   -> 0,45 %, utlöste
```

Massan låg still medan **antalet föll nitton procent**. Det är gallringsfasen: många små plantor dör bort medan de överlevande växer lika mycket som de döda tappar, så massan passerar en platå mitt i förloppet. Den verkliga jämvikten låg vid 316 000 kg i p97, alltså trettio procent högre.

Djuren sattes därmed in i en värld som fortfarande krympte, och p107 blev ogiltig av samma skäl som p87 och p97 — bara med en annan orsak till feldateringen.

Antalet är monotont under gallringen och avslöjar den direkt. Kriteriet kräver nu att **båda** står still: `max(rel_massa, rel_antal) <= flora_eq_tol`.

Utskriften visar båda, så det går att se vilken som band:

```
[flora] jämvikt vid tick N: M kg i C plantor, ändring X % massa / Y % antal per 1000 tick
```

### Betning öppnar inga luckor

*Observation från p107, ännu inte åtgärdad.*

När växtligheten betas ner är det de **stora** plantorna som återhämtar sig, inte små snabbväxare som återetablerar sig. Orsaken är mekanisk.

Betningen tar skott och lämnar rot, och `_release_flora_slot` anropas bara när massan går till noll — vilket kräver att plantan saknar rot helt. Betning dödar därför praktiskt taget aldrig. Det var med avsikt: rotrefugen var det som hindrade överbetningen i p87.

Men rotanspråket på cellarean är `a_root = sra · rot · (1−struktur)`, och **roten rörs inte av betningen**. En hårt betad cell har alltså exakt samma totala anspråk som före. Ingen yta frigörs, inga luckor öppnas, och ett frö som landar där får andel noll.

Återhämtningen kan därför bara ske genom att de sittande växer tillbaka ur sin reserv. **Rotrefugen som skyddar mot överbetning blockerar också successionen.**

Följden är att det inte finns någon r-strategi att evolvera mot. Utan luckor betyder `dispersal` och `seed_mass` ingenting, och Smith–Fretwell-optimum i fröstorleken saknar mening — det finns ingen anledning att satsa på små frön om det aldrig finns någonstans att landa.

**Åtgärden i naturen:** rotunderhåll kostar kol, och kolet kommer från bladen. En avlövad växt kan inte försörja sitt rotsystem och fäller rot. Det ger tre saker på en gång: luckor öppnas efter hård betning, snabbväxare får en verklig nisch, och strukturandelen får ännu en avvägning eftersom en vedartad planta har långsam återväxt och tappar mer när den betas hårt.

Mekaniken finns till hälften: `root_alloc` sätter målandelen och massan faller vid betning, så ett målvärde som följer aktuell massa skulle få överskottsroten att fällas av sig själv.

### Häckningsfasen mot årstiden

*0109. Rättar ett tankefel i 0098.*

`breed_phase` var en **absolut fas** i årscykeln, kodad av ett fritt locus som pekade var som helst. Två djur fick därmed oberoende fönster, och grinden blev ett filter i stället för en synkronisering: om var och en är i säsong en fjärdedel av året och faserna är oberoende är sannolikheten att två är det samtidigt en sextondel — **sämre** än den asynkrona utgångspunkten den skulle förbättra.

Regressionen är mätt. p108 mot p96, med allt annat lika eller bättre — varmare värld, sammanhängande bälte, tre fläckar, flockning:

```
                p96 (halv)     p108
födslar          211–862         75
unika            291–942        155
parningar        192–364         76
topp             159–193        116
överlevnad     60 000 tick   8 000 tick
```

I naturen är häckningstiden inte en godtycklig fas utan låst till att ungarna ska födas när fodret är rikligt, och djuret läser en signal — dagslängd eller temperatur — som är **gemensam för alla i samma trakt**. Synkroniseringen uppstår då gratis: alla läser samma värld, och ingen delad genetik behövs. Två djur på samma latitud får samma säsong även om de aldrig träffats; två på olika latitud får olika, vilket är biologiskt riktigt och ger rumslig struktur på köpet.

`breed_phase` är nu en **förskjutning** mot årets temperaturtopp, i intervallet ±0,25 år. Kvar att evolvera är förskjutningens storlek: rätt läge beror på dräktighetstid och på när floran faktiskt producerar, vilket djuret inte vet i förväg.

```
                          i säsong    båda samtidigt
absolut fas                 22 %          6,0 %
förskjutning mot toppen     22 %         10,9 %
```

Nästan fördubblad överlappning vid oförändrad andel av året per individ, mätt över 200 slumpade loci vid `breed_sync = 3,0`.

### På horisonten: band som riktade relationer

`_flock` bär i dag enbart positiv affinitet, byggd av närvaro. Ett band med **tecken**, byggt av utfall i stället, skulle göra samma mekanism till både flockbildning och predatorundvikande — och den skiljer då inte på art utan på erfarenhet.

Två skäl utöver realismen. Det är observerbart per definition och **kan slå fel**, vilket är vad startpromptens tredje mål efterlyser: riskvärderingen läser i dag `pheno.predation`, alltså motpartens arvsmassa.

Och aversionen bör kunna uppstå av att se **andra** angripas, inte bara av egen erfarenhet. Ett band byggt på egen erfarenhet lärs bara av dem som överlever mötet; den som dödades hann aldrig uppdatera något. Att observera flyttar informationen dit den behövs — den som ser attacken lever fortfarande. Bandet ska riktas mot angriparen, vilket kräver att observatören identifierar båda.

Det ger också ett selektionstryck mot att jaga i en flocks åsyn: ju fler som ser, desto fler undviker. Jaktbeteende som uppstår ur bandmekaniken i stället för att kodas.

### Social synkronisering av häckningsfasen

*0110. Flocken blir en reproduktiv enhet.*

Spridningen i `breed_phase` är ±0,19 år mot ett fönster på 2,7 månader vid skärpa 3 — **spridningen är större än fönstret**, och därför återstår bara halva överlappningen: 10,9 procent mot de 22 som identiska faser skulle ge. Att stänga glappet genom smalare spridning eller bredare fönster är kalibrering.

Social synkronisering av brunst är väldokumenterad hos får, getter, möss och flera flockdjur: kemisk signalering mellan individer som ofta är nära drar gruppens honor mot en gemensam cykel. **Affinitetsmatrisen är precis den viktning det ska ske över** — ett djur drar sin fas mot dem det verkligen umgås med, inte mot vem som helst som passerar.

`_T_BREED_PULL` kodar hur stor andel av avståndet till flockens fas som stängs per observation, 0 till 0,20. Locus behåller individens anlag; det som styr grinden är anlaget plus dragningen. Faser är cirkulära och medelvärdesbildas som vektorer, med kortaste vägen runt.

Konvergens vid 30 djur, full affinitet och dragning 0,10:

```
utgångsläge (±0,19 år)   R = 0,78
efter  1 observation     R = 0,79
efter  5                 R = 0,91
efter 10                 R = 0,97
efter 20                 R = 1,00
```

Tjugo observationer räcker för fullständig samling. Vid avståndsberoende sensing kring var åttonde tick är det omkring 160 tick, alltså drygt tre månader — snabbare än ett år, så synkroniseringen hinner verka innan första säsongen.

**Tre saker kalibrering inte kan ge.** Synkroniseringen blir **lokal**, så varje flock konvergerar mot sin egen fas — två flockar i olika delar av världen får därmed reproduktiv isolering, vilket är begynnande artbildning ur en mekanism som inte kodar den. Slingan är **självförstärkande**, eftersom de som synkroniserar får fler parningar och avkomman ärver dragningen. Och **avvägningen finns inbyggd**: stark dragning betyder att man följer flocken även när dess fas är dålig för den egna konditionen, och en ensam individ med hög dragning har ingen att dra mot.

Parbildningen faller ut som konsekvens i stället för som egen mekanism: flocken blir en reproduktiv enhet, inte bara en rumslig.

`n_traits` 40 → 41.

### Grundargrupper med egen tyngdpunkt

*0111. Raser vid introduktion.*

Varje grundares genom slumpades oberoende, så tre fläckar innehöll tre stickprov ur samma fördelning: geografiskt åtskilda men **genetiskt identiska**. Med en egen tyngdpunkt per grupp och liten spridning inom den får man verkliga raser redan vid introduktionen — en grupp kan ha starkt flockbeteende medan en annan saknar det.

```yaml
fauna:
  flackar: 3
  grupp_avstand: 1.0      # mellan tyngdpunkterna, i logit-enheter
  grupp_spridning: 0.4    # skala på spridningen inom gruppen
```

Uppmätt vid de värdena, 60 grundare i tre grupper:

```
avstånd inom grupp     3,96
avstånd mellan grupper 8,48
kvot                   2,14
```

**Kvoten avgör om det blir raser eller arter**, och det är just den som är intressant att variera: den säger när grupperna slutar utbyta gener.

Kombinerat med den sociala fassynkroniseringen i 0110 blir isoleringen **dubbel** — grupperna skiljs både genetiskt och reproduktivt, eftersom varje flock drar mot sin egen säsong. Det är ungefär så artbildning faktiskt börjar, och ingen av mekanismerna kodar den.

Scenariofilen beskriver därmed en **fauna** i stället för bara ett antal.

### Polerna vid kanterna

*0112. Kall zon överst och nederst, kontinent emellan.*

`(1 − cos(2π·row/h))/2` gav varmt vid rad 0 och rad h och kallt i mitten — alltså en kall zon tvärs över kartans mitt. Formen är nu `(1 + cos)/2`: kallt vid kanterna, varmast vid rad h/2.

Torusen gör rad 0 och rad h−1 till grannar, så de två kalla halvorna möts och bildar **ett** smalt polband. Det visuella intrycket blir två poler med en kontinent emellan.

```
rad     0   32   64   96  128  160  192  224
temp    0    6   19   28   30   28   19    6
```

Medianen är oförändrad 19,4 grader — det är samma profil, bara förskjuten en halv cykel.

### Profilering inför optimering

Flora ensam, f4-bördighet, 292 459 plantor:

```
                          ms/tick   andel   us/planta
totalt                      298,7             1,021
_step_world_and_flora       222,6   74,5 %    0,761
  _growth_system_flora      166,1   55,6 %    0,568
  _rebuild_flora_summary     45,2   15,1 %    0,155
  _dispersal_system_flora    28,8    9,7 %    0,099
```

Tillväxtpasset är över hälften av takten. Det är redan vektoriserat, så vinsten ligger i allokeringar snarare än algoritm: varje temporär mellanprodukt på 300 000 element kostar en full genomgång av minnet.

`_rebuild_flora_summary` bygger om per-cell-cachen varje tick och bör kunna använda samma glesningstrick som `detritus_active`.

### Profilering av florapasset

*0113. En liten säker vinst, och en tydlig karta över resten.*

```
                          ms/tick   andel   us/planta
totalt                      298,7             1,021
  _growth_system_flora      166,1   55,6 %    0,568
  _rebuild_flora_summary     45,2   15,1 %    0,155
  _dispersal_system_flora    28,8    9,7 %    0,099
```

cProfile inuti passet, 292 459 plantor:

```
_growth_system_flora   egen tid 125 ms/tick
astype                 2 854 anrop / 30 tick = 95 per tick
partition                240 anrop = 8 per tick
```

**Tillväxtpasset gör 29 `astype`-anrop.** Store:n är float32 och räkningen sker i float64, så varje läsning kopierar hela arrayen — 2,4 MB per anrop vid 300 000 plantor, alltså omkring 70 MB allokering per tick. Det är minnesbandbredd, inte aritmetik.

`stored_left.astype(np.float64)` förekom fyra gånger på samma array. Hissad till en variabel ger det identiskt resultat och sparar tre fulla genomgångar.

```
1,021 -> 0,983 us/planta      hissad konvertering
0,983 -> 0,823               kvantilerna gatade
                             tillsammans 20 procent
```

**Kvantilerna var sju procent för statistik ingen läste.** `_rebuild_flora_summary` beräknade sex percentiler varje tick — sex fulla partitioneringar av hela floravektorn — men de konsumeras bara av `_emit_world`, som skrivs vid loggintervall. De räknas nu bara när posten faktiskt skrivs. Summorna och medelvärdena är enkla genomgångar och kostar en bråkdel; det är sorteringen som är dyr.

**Tjugo procent, inte hälften.** De återstående vägarna är större och behöver var sin verifiering:

- **Räkna i float32 genomgående.** Alla 29 konverteringar försvinner och varje temporär halveras. Men float32 ger sju siffrors precision, och ledgerns drift ska hållas under 1e-9 relativt — det kräver att summeringarna hålls kvar i float64 och att felfortplantningen mäts, inte antas.
- **`_rebuild_flora_summary` på 15 procent** bygger om per-cell-cachen varje tick. Samma glesningstrick som `detritus_active` använder borde gå att tillämpa: bara de celler som faktiskt ändrats.
- **`np.partition`, åtta anrop per tick** — det är `median` eller `percentile` någonstans i passet. Åtta fulla partitioneringar av 300 000 element är 0,68 sekunder av 30 tick, alltså sju procent, för statistik som kanske bara behövs vid rapportering.

Den sista är troligen den billigaste riktiga vinsten: om partitioneringen bara behövs när diagnostik efterfrågas är det sju procent för ingenting.

### Tillväxtpasset som kompilerad kärna

*0114. Skal, kärna och efterspel.*

Avsnittsprofilen inuti passet visade att det inte finns någon enskild dyr del att angripa. Vid 310 240 plantor:

```
passet totalt   113,8 ms/tick   54,3 % av takten
  1 förnafall     16,5   14,5 %      5 allokering    5,2    4,6 %
  2 dödlighet     11,4   10,0 %      6 ljus         21,6   19,0 %
  3 anspråk       12,6   11,0 %      7 tillväxt     29,8   26,1 %
  4 inkomst       13,5   11,8 %      0 uppsättning   3,3    2,9 %
```

**Fördelningen är platt**, så en partiell konvertering hade gett lite. Hela passets aritmetik ligger nu i `flora_growth.growth_kernel`, en njit-kärna som bara tar arrayer och skalärer. `Population._growth_system_flora` är en dispatcher; `_growth_system_flora_numpy` är kvar som referens och väljs med `PopParams.flora_growth_backend` eller `--flora-growth numpy`.

**Två världsanrop måste ligga utanför, men bara det ena kunde skjutas upp.** `world.temperature_of_cells()` hissas till skalet. `world.excrete_cells()` flyttar till efterspelet, vilket är säkert eftersom passet aldrig läser `detritus` — bara `nutrient`. Näringsåterföringen från döende plantor kan däremot **inte** vänta: `_release_flora_slot` gör den i avsnitt 2 och avsnitt 3 läser `nutrient`, så grannarna ska hinna ta upp den samma tick. Kärnan gör den därför på plats, och `_release_flora_slot` har fått `return_nutrient=False` för bokföringen efteråt.

**Reduktionerna ackumuleras i radordning.** `np.bincount` summerar i indataordning, så en utströdd addition i samma ordning ger samma avrundning. Det är därför anspråk, upptag och bladarea kan flytta in i kärnan utan att sista biten flyttar med.

Två fällor som bara syns i en elementvis jämförelse: strukturandelen används **klippt** i näringsinnehåll, omsättning och livslängd men **oklippt** i areorna och energitätheten, och rotmassan går via en float32-rundtur i store:n mellan avsnitt 1 och 3.

**Verifieringen är två identiska världar med var sin väg**, jämförda fält för fält över hela slot- och cellrymden efter varje tick. `run_headless.py --verify-flora-growth N`. Att invariantsviten går igenom säger för lite: den skulle godkänna ett pass som fördelade upptaget fel mellan plantor så länge summan stämde.

```
400 tick, 64x64 med fauna, ingen strukturell avvikelse
  mass, energy, flora_root_mass, detritus, detritus_structure,
  flora_cell_claimed, flora_claim_share, alive, cell_idx      0
  flora_reserve, flora_repro_pool, flora_carbon_pool, nutrient
                                     ~1e-18 abs, ~2e-16 mot faltets skala
```

Massan är alltså bitidentisk. Kvar står float64-ackumulatorerna på sista bitens nivå — `exp` och `pow` skiljer sig mellan numpys vektoriserade och libms skalära variant, och bitidentitet var aldrig möjlig.

Uppmätt i samma process med interfolierade varv, 316 503 plantor:

```
                 passet          hel tick        us/planta
numpy           127,7 ms         261,1 ms          0,825
numba            60,4 ms         174,9 ms          0,552
kvot              2,12x            1,49x
```

**Kärnan är nu bara hälften av det som är kvar** i passet. Resten är skalets minnestrafik: gathers 8,4 ms, `excrete_cells` 3,6, scatters och `set_flora_claims` omkring 7, `rng.random` 0,8.

Två mätvärden inför `prange`: att allokera åtta n-långa arbetsvektorer i kärnan kostar mätbart noll, och att fylla dem 0,69 ms — bandbredden är alltså fortfarande inte flaskhalsen, vilket stämmer med float32-utfallet i 0113. Däremot är `40,0**s` i livslängden 4,7 ms av kärnans 30, eftersom `pow` är 2,4 gånger dyrare än `exp` utan SVML. Att skriva den som `exp(s·ln 40)` sparar omkring tre millisekunder men bryter den elementvisa jämförelsen, och är därför inte gjord.

### Efterhandsanalysen mot dagens loggar

*0115. `genopheno_analyze.py` skrivet om.*

Skriptet hade drivit ifrån både loggformatet och frågan. Tre fel gjorde det missvisande snarare än bara inaktuellt.

**Halva filen läste ett event som inte skrivs.** All per-agent-statistik byggdes ur `event: "step"`. `steps_life: 0` stod i rapporten och samtliga härledda fält var tysta NaN.

**Dödsorsaken lästes aldrig** — `cause` från Steg 5d, och `straightness` från Steg 5h som bär ett av Del E:s måltal.

**Selektionsdifferentialen rankades i blandade enheter.** `reserve_cap` överst med −78 021 och `mobility` med +0,037 säger bara att den ena mäts i joule. Den är nu i spridningsenheter, och bredvid står en permutationsbaserad brusnivå: med 41 loci och 211 individer är en topplista utan nollhypotes garanterat brus.

**Nollhypotesen finns dessutom i genomet.** Floraloci ärvs och muterar i faunans genom men har ingen läsare där, så de mäter vad urvalet ger av sig självt. Mot p114:

```
locus        differential   brusnivå   över brus
m_target           +0,383      0,168      ja
metab              -0,202      0,164      ja
hidden_2           -0,150      0,173
structure  flora   -0,115      0,164
uptake     flora   -0,107      0,168
```

Två faunaloci över bruset, noll av tretton floraloci. Det är första gången faunans selektion är avgränsad mot brus i stället för rapporterad som en topplista.

Rapporten är nu ett avsnitt per fråga: dödsorsaker över tid, energibudget per djur med kadaverandel, härstamning till grundargrupp, selektion per locus, rörelse över livstiden. `--run runs/pNNN` läser katalogen och skriver rapporten bredvid loggarna. 887 rader blir 426.

### Vägarna mätta mot varandra

*0116. `--bench-flora-growth`, och två rader i `kor.sh`.*

En körnings `ms/tick` går inte att jämföra med en annan. Beståndet skiljer sig, maskinen skiljer sig, och tickens fasta del — världspassen över alla celler — gör att `us/planta` stiger när floran krymper. p114 slutade på 0,31 us/planta mot 0,823 före patchen, men vid 91 209 plantor mot 292 459, så talen mäter inte samma sak.

Verktyget mäter i stället två vägar **i samma process med interfolierade varv**, under `pop.step()` och inte genom att anropa passet i en loop: upprepade anrop utan spridning låter floran krympa mellan mätpunkterna och mäter ett bestånd som inte finns. Passets egen tid tas med `perf_counter`, alltså samma oförvrängda metod som `--pass-timing`.

```
python run_headless.py --scenario scenarios/f4-flock.yaml \
    --bench-flora-growth 17000 --bench-rounds 5 --bench-ticks 8
```

Uppvärmningen bär två saker som inte hör till den stationära kostnaden: kompileringen vid första anropet, och att floran ska hinna till det bestånd man vill mäta vid. Den bokfördes först på den väg som råkade vara vald och gav 1 286 procents passandel innan nollställningen kom på plats.

Vägarna räknas upp ur `flora_growth.available_backends()`, så en tillkommande kärna syns i mätningen utan att verktyget rörs. `PopParams.flora_growth_backend` bär nu en sträng i stället för en boolesk flagga.

**Två rader i `kor.sh`.** `--world-log` skrivs — utan den går florans selektion inte att mäta i efterhand, och det är Steg 4:s hela fråga. Och `NUMBA_NUM_THREADS=1` är borttagen ur miljöprefixet: så länge kärnan bara fanns i njit-form var en tråd rätt, men en hårdkodad etta framför en parallelliserad kärna är samma sak som att mäta parallelliseringen med den avstängd. BLAS-trådarna står kvar på ett.

### Tillväxtkärnan parallelliserad

*0117. `prange` på samma källa.*

**En källa, två kompilat.** `_growth_kernel_impl` dekoreras två gånger, med och utan `parallel=True`. `prange` beter sig som `range` när parallelliseringen är av, så den seriella varianten är oförändrad i allt utom formen och de två kan inte glida isär. Vägen väljs med `--flora-growth parallel`.

**Ingen `prange` bär en reduktionsvariabel.** Varje parallell loop skriver bara per-planta-fält; allt som ackumulerar — summor, räknare och de utströdda additionerna till cellfälten — ligger i korta seriella svep emellan. Det kostar några extra genomlöpningar men ger två saker som är värda mer. Reduktionerna behåller sin ordning, så `np.bincount`-avrundningen följer med och den elementvisa jämförelsen står kvar. Och resultatet är bitidentiskt oavsett trådantal, vilket följer av konstruktionen och inte av tur: parallella loopar rör bara egna index, seriella svep har fast ordning.

Tre omflyttningar krävdes. Näringsåterföringen från döende plantor ligger nu i det seriella svepet efter dödlighetsloopen — den måste ändå ske före anspråken, och en utströdd addition till `nutrient` går inte att parallellisera. Bladarean per cell och den skuggvägda arean strös ut seriellt efter var sin parallell loop. Och tillväxten skriver `dm_out` och en flagga i stället för att summera på plats, så att `produced`, `taken` och andelen ljusbegränsade räknas i slotordning efteråt.

**Parallellt:** dödlighet med `exp` och areorna, inkomsten, allokeringen med skuggans `exp`, samt ljus och tillväxt. **Seriellt:** räknarna, radbygget, tre utströdda additioner och slutsummorna. Alla transcendentaler ligger i den parallella delen.

Verifierat elementvis mot numpy-vägen, 200 tick med fauna:

```
mass, energy, flora_root_mass, detritus, anspråken     0
flora_reserve, flora_repro_pool, nutrient              ~2e-16 mot fältets skala
```

Alltså samma nivå som den seriella kärnan, och ingen strukturell avvikelse.

**Farten är inte mätt.** Sandlådan har en kärna, och där kostar parallellversionen 8 procent extra i ren trådhantering — vilket är precis vad man ska se. Talet måste tas med `--bench-flora-growth` på tolvkärningsmaskinen. Räkna inte med tolv gånger: de seriella svepen är fortfarande O(n), och kärnan var redan bara hälften av passets tid efter 0114. Amdahl gäller på båda nivåerna.

### Mätordningen, och vad 0117 faktiskt gav

*0118. Alternerad ordning i `--bench-flora-growth`.*

Uppmätt på referensmaskinen vid 102 205 plantor, alltså vid det bestånd en riktig körning står i:

```
väg          passet   hel tick   kvot mot numpy
numpy        12,93      41,55
numba        10,20      37,71     1,27x
parallel     10,31      37,87     1,25x
```

**0117 gav ingenting.** Parallellversionen är en procent långsammare än den seriella på tolv kärnor. Orsaken är designvalet i 0117 självt: varje reduktion gjordes seriell för att bevara `bincount`-ordningen, och det lämnade fyra parallella loopar mot åtta seriella O(n)-svep. Amdahl med en seriell andel över hälften ger max omkring 1,6 gånger på kärnan, kärnan är halva passet, och trådstarten äter resten. Den räkningen gick att göra i förväg och gjordes inte.

**Och njit gav 1,27x, inte 2,12x som i utvecklingsmiljön.** Per planta: 0,127 mot 0,100 µs på referensmaskinen, 0,403 mot 0,191 i sandlådan. Maskinen är 3,2 gånger snabbare på numpy-vägen men bara 1,9 på kärnan, eftersom numpys elementvisa operationer är SIMD-vektoriserade medan kärnan är skalär — grenarna på `if holds[i]` hindrar autovektorisering. Ju bättre CPU, desto mindre vinst av att kompilera bort temporärerna. **Kvoter mellan njit och numpy bär alltså inte mellan maskiner**, bara mellan vägar på samma maskin.

Passet är efter allt detta 27 procent av takten i stället för 55, och 80 000 tick tar femtio minuter. Prestandan binder inte längre på 64x256.

**Mätfelet:** vägarna kördes i samma ordning varje varv medan floran drev monotont, tre procent under en mätning. Det gynnade den som kördes sist med ungefär en procent — samma storleksordning som skillnaden mellan njit och prange. Ordningen vänds nu varannat varv, och en drift över fem procent skrivs ut som varning.

### Parallelliseringen tillbakadragen

*0119. `prange` bort, kärnans form kvar.*

Två fel låg ovanpå varandra och tog tre mätomgångar att skala av.

**Kärnan kompilerades aldrig parallellt.** Numbas diskcache slår upp på funktionens `__qualname__` och signatur, inte på kompileringsflaggorna. `growth_kernel` och `growth_kernel_par` byggdes av samma funktionsobjekt med `cache=True`, hamnade i samma cachepost, och den som kompilerades sist läste in den förstas objektkod. Tyst, utan varning, med `parallel_diagnostics()` tom. Det förklarade varför `NUMBA_NUM_THREADS=1` och tolv trådar gav identiska tal.

**Med kompileringen rättad blev den tio gånger långsammare.** Vid 102 205 plantor:

```
trådar     passet    kvot mot njit
     1     10,2 ms          —
     2      8,8 ms       1,16x
    12    104,5 ms       0,10x
```

Orsaken är kärnans form. Den varvar tolv parallella regioner med åtta seriella O(n)-svep, eftersom reduktionerna hölls seriella för att bevara `bincount`-ordningen. Numbas trådlager parkerar inte trådarna mellan regionerna utan låter dem snurra, så elva trådar bränner CPU under varje seriellt svep medan den tolfte gör arbetet. Ju fler kärnor, desto värre.

**Bästa uppmätta utfall var 1,16x på passet vid två trådar**, alltså fyra procent av ticken — mot att bära en andra kodväg, en cachefiness som redan lurat oss en gång, och en patologi som gör körningen tre gånger långsammare om trådantalet råkar vara maskinens. Vägen är därför borta. `available_backends()` ger två vägar igen.

**Kärnans form är behållen.** Uppdelningen i räknande loopar och separata reduktionssvep kom till för parallelliseringen men står på egna meriter: reduktionerna har en fast ordning, så `bincount`-avrundningen följer med och den elementvisa jämförelsen mot numpy-vägen står kvar. Verifierad oförändrad efter reverten.

**Lärdomen inför nästa parallellisering:** en kärna som varvar parallellt och seriellt arbete är fel form för `prange`. Ska hydro, transporten eller sensingen parallelliseras ska passet vara parallellt hela vägen igenom — reduktioner via per-trådsackumulatorer, inte via seriella mellanled. Det är ett krav på passets utformning, inte ett val vid kompileringen. Och `cache=True` på två dispatchers ur samma funktionsobjekt är alltid fel.

### Världsposten byggdes varje tick och kastades

*0120. `hub.wants()` före nyttolasten.*

Passtidtagning vid 256x256 med noll djur visade `_finalize_store_and_emit` på 36 procent av takten. Nedbrytningen gav en post som inte borde funnits alls:

```
growth_flora      62,99 ms   34,0 %
rebuild_index     45,24 ms   24,4 %
emit_world        44,48 ms   24,0 %     <- med loggning avstängd
dispersal_flora   26,86 ms   14,5 %
world.step         5,58 ms    3,0 %
```

`_emit_world` byggde en full florasammanfattning **med kvantiler**, plus två svep över cell- och floravektorerna för näringskretsloppet, och lämnade den till `_emit` — som kastade allt när `self.hub is None`. Hela avgörandet låg i mottagaren. Och även med en logg kopplad skriver `WorldLogger` i sin egen kadens, som standard var annan simulerad sekund, alltså vart hundrade tick.

Värre: 0113 gatade percentilerna bakom `_flora_want_quantiles` för att de bara lästes vid loggning. `_emit_world` satte flaggan igen varje tick och tog tillbaka det mesta av den vinsten.

**Producenten frågar nu först.** `BaseObserver.wants(name, t)` är en sidoeffektfri variant av `allow()` — den flyttar inte fram nästa tillåtna tidpunkt, den svarar bara på om posten skulle skrivas. `EventHub.wants()` frågar alla observatörer, och `_emit_world` returnerar direkt om svaret är nej. Skillnaden mot `allow()` är hela poängen: `allow()` är fortfarande den som avgör när posten väl kommer.

Uppmätt:

```
256x256, noll djur, ingen loggning    188,3 -> 140,8 ms/tick   -25 %
64x64 med fauna och full loggning      13,9 ->  11,5 ms/tick   -17 %
```

Simuleringens utfall är oförändrat i båda fallen, och världsloggen skrivs med samma kadens och samma 56 fält som förut.

Mönstret gäller fler poster än den här. `_emit_population` är billig i dag men bygger också ovillkorligt, och samma fråga bör ställas där när den växer.

### Kadaver skilt från förna

*0121. Egen pool, egen strukturandel, egen nedbrytningstakt.*

Kroppar hälldes i `detritus`. Eftersom strukturandelen blandas massviktat drunknade ett kadaver vid 0,25 i cellens förna vid 0,83 och kom ut kring 0,80. Tre följder på en gång, alla uppmätta i p114.

**Asätarnischen kunde inte löna sig.** En ren asätare fick 0,087 ur detritus mot betarens 0,258 ur flora — en enkelriktad nackdel, inte en avvägning, och därmed ett brott mot regeln att varje trait ska ha motverkande konsekvenser. `_T_DIET` kunde straffa men aldrig belöna.

**Dödsspiralen hade ett skafferi.** Faunan åt 4 594 kg kadaver mot 3 248 kg flora över hela sin livstid, med andelen stigande monotont från 20 till 86 procent genom kollapsen. Kadaver är en stock: varje dödsfall matar de överlevande en gång till, vilket fördröjer kollapsen och gör den brantare när stocken tar slut.

**Och `M_detritus` mätte två saker.**

Efter delningen har dietaxeln en verklig brytpunkt:

```
diet    flora   kadaver   förna     bäst
0,00    0,258     —         —       flora
0,25    0,211   0,202     0,033     flora
0,50    0,159   0,329     0,053     kadaver
1,00      —     0,534     0,087     kadaver
```

En ren asätare får alltså **0,534 per kilo mot betarens 0,258** — högre kvalitet, men mot en resurs som är fläckvis, kortlivad och beror av andras död. Det är avvägningen som saknades.

**Tre designval.** Förnan är fortfarande ätbar; felet var aldrig att den var det utan att kadavret drunknade i den. Kadaver bryts ned åtta gånger snabbare, `carcass_decay = 0,62` mot förnans 0,077 — halveringstid knappt en månad i stället för nio, vilket är mekanismen som tar bort skafferiet. Och kadaver diffunderar inte; spridningen i `add_carcass` är deponering, en kropp som skingras där den faller.

Perceptionen skiljer inte på poolerna. Ett djur ser att här ligger något dött; vad det är värt visar sig när det äter. En egen sinneskanal vore en större ändring än defekten motiverar.

**Maskineriet är gemensamt, inte duplicerat.** `_pool_add`, `_pool_deactivate_if_empty` och `_decompose_pool` tar poolens arrayer som argument; `_detritus_*` och `_carcass_*` är tunna omslag. Poolerna ligger inte i en klass eftersom `detritus` och `detritus_structure` läses som attribut på `World` från ett dussin ställen.

Näringsledgern räknar båda poolerna. Missas den ena syns det som en läcka i takt med dödligheten, vilket är den storleksordning som är svårast att skilja från en verklig läcka. Uppmätt drift efter delningen: −7,7e-10 relativt över 1 500 tick.

### Förna och kadaver var för sig i loggen

*0122. Två pooler, två kurvor.*

`M_C` blev summan av båda dödpoolerna i 0121, vilket stänger ledgern men döljer just det som är intressant: poolerna har olika strukturandel, olika nedbrytningstakt och olika roll i födovalet. En gemensam kurva kan inte skilja ett bestånd som betar från ett som lever på sina egna döda.

Världsposten bär nu `M_detritus` och `M_carcass` var för sig, plus `nutrient_in_litter` och `nutrient_in_carcass` samt cellräknare för båda. `M_C` och `nutrient_in_detritus` är kvar som totalsiffror så att summan fri + flora + fauna + detritus stänger som förut för läsare som inte känner till delningen.

`live_world_plot.py` ritar kadavret som egen kurva i massapanelen och som eget skikt i näringsstacken. Skiktet är tunt — vid 1 200 tick står kadavret på 0,10 kg mot förnans 85 152 — men det är det som växer under en kollaps.

**Äldre loggar fungerar oförändrat.** Saknas de nya fälten blir kadaverserien NaN och ritas inte, medan förnan faller tillbaka på `M_C`, alltså exakt den kurva som ritades förut. Verifierat mot en logg med fälten borttagna.

### Spatialindexet gjorde allt två gånger

*0123. Delat efter kadensbehov, plus en smutsflagga.*

Efter 0120 var indexbygget den största posten vid 256x256: 45 ms av 141, alltså trettiotvå procent, och det byggdes två gånger per tick.

**Bygget gör tre saker med olika kadensbehov.** `id -> slot` och CSR-layouten ändras när någon föds, dör eller byter cell. De härledda florafälten `flora_cell_mass` och `flora_cell_structure` ändras varje tick, eftersom florans massa gör det. Båda anropen gjorde allt tre.

Ett tidigare försök var att bara ta bort det andra anropet. Simuleringens utfall blev bitidentiskt över 2 000 tick, men invariantsviten flaggade `[spatial_index] slotar i fel cellbucket`: bygget är redundant för simuleringen men inte för invarianten att indexet stämmer vid tickgränsen. Sviten gjorde sitt jobb.

En ren smutsflagga hjälpte inte heller, eftersom florans massa ändras varje tick och flaggan därmed alltid hade varit satt.

**Delningen är efter vad som faktiskt ändras.** Andra anropet, efter faunapassen, tar `with_flora_fields=False`: där kan bara medlemskapet ha ändrats, och betningen håller de härledda fälten uppdaterade inkrementellt medan den äter. Och `_index_dirty` sätts bara av `alloc_slot`, `clear_slot` och av rörelse som **verkligen byter cell** — ett djur som rör sig inom sin cell ändrar ingenting, och det är det vanliga fallet eftersom en tick sällan räcker över en cellbredd. Har ingen flyttat blir andra anropet en ren no-op.

```
256x256, noll djur      140,8 -> 94,6 ms/tick   -33 %
64x64 med fauna          10,7 ->  9,4 ms/tick   -12 %
```

Vid 256x256 utan fauna är `_finalize_store_and_emit` nu helt borta ur profilen: 99,7 procent av takten ligger i `_step_world_and_flora`.

**Utfallet är oförändrat.** Tio rapportpunkter över 2 000 tick med fauna ger identiska tal för bestånd, massa och detritus — bara millisekunderna skiljer.

Kvar i indexet är att andra anropet fortfarande sorterar om hela beståndet för att flytta hundra djur av trehundratusen. En inkrementell uppdatering av CSR är rätt operation men en riktig ändring i layouten, och den betalar sig först när fauna är många.

### Nedbetade plantor kunde aldrig växa igen

*0124. Meristemrefug och rotens återgång.*

Betningshorisonten tog `edible = m - rotmassa`. Eftersom tuggan normalt är större än medianplantans skott hamnade plantan på **exakt** skott = 0 — och då är bladarean noll, ljuset noll och `can_grow` falskt. Plantan kunde aldrig fotosyntetisera igen.

Uppmätt i en betad värld, 64x64:

```
tick 1500   87,5 % av floran hade skott = 0
tick 2500   82,9 %, och de höll 66 % av all rotmassa
```

2 693 sådana plantor följdes i 1 000 tick. **Inte en enda fick tillbaka ett skott.** De krympte monotont, 0,571 till 0,341 kg, och dog långsamt av svält medan de höll två tredjedelar av cellernas näringsanspråk och blockerade all nyrekrytering. Kodkommentaren vid betningen sa redan att plantan *"skjuter igen ur sin reserv"*. Koden gjorde inte det.

**Refugen måste mätas mot roten, inte mot skottet.** Första försöket lämnade en andel av skottet. Det räckte inte: andelen krymper geometriskt vid upprepade passager och rundas till noll i float32, och skott = 0 föll bara från 82,5 till 67,2 procent. Mot rotmassan är golvet stabilt och representerbart. `edible = m - rot·(1 + meristem)`.

**Rotens återgång** fäller överskjutande rot mot plantans egen `flora_root_alloc`. Utan den behåller en nedbetad planta hela sitt anspråk, eftersom anspråket räknas ur rotmassan och betningen inte rör roten. Den exakta återställningen är `(rot - rho·m)/(1 - rho)`, vilket för en hårt betad planta är merparten av den, så takten begränsar steget. Axeln får därmed en motverkande konsekvens: mer rot ger större anspråk men mer att fälla när betet kommer.

Effekterna separerade, 2 000 tick:

```
meristem  återgång   flora   massa   fauna   skott=0   rotandel
    0,00      0,00    6359    5769      22    82,5 %      0,847
    0,10      0,00    8920   11268      26     6,6 %      0,810
    0,00      0,50    1208    1761      12    12,5 %      0,548
    0,10      0,10    5265    3149      27     0,1 %      0,661
    0,10      0,50    1500    1177      20     0,0 %      0,587
```

Refugen ensam tar bort fällan och ger både mer flora och mer fauna. Återgången kostar floramassa — den fäller rot till förna — men sänker rotandelen från 0,85 till 0,66, vilket är det som faktiskt öppnar luckor, och ger flest djur. Vid 0,50 är den för hård. Valda värden: `flora_meristem_frac = 0,10`, `flora_root_dieback = 0,1`.

Elementvis jämförelse mellan numpy-vägen och kärnan är oförändrad: massa och rotmassa exakt lika, ackumulatorerna kring 1e-16.

### Rapportraden blandade massa och näring

*0125. Märkta grupper, kadaverpoolen synlig, rimlig precision.*

Raden såg ut så här:

```
detritus=325549.1440  fri_när=11423.54244
```

Två tal i samma enhet, bredvid varandra, som mäter olika saker: det första är kilo torrsubstans, det andra kilo näring. Att förnan väger hundra gånger mer än den bär i näring är dessutom hela poängen med strukturandelen — förnan är kol, inte kväve. Vid strukturandel 0,86 bär den 0,0065 kg näring per kilo.

Grupperna är nu märkta `M(kg)` och `N(kg)`, precisionen nedskuren från fyra decimaler på tal i tusental, och kadaverpoolen har fått plats fast den varit egen sedan 0121. Rotandelen står också med — den kom med 0124 och säger hur stor del av beståndet som är anspråk utan bladverk.

```
tick 2000  t=  40.0  fauna=  18  flora=  6481  rot=0.83
M(kg) fauna=  13.8 flora=5.925e+03 förna=7.375e+04 kadaver=  1.81
N(kg) fri=     253 flora=    326 förna=    263
föd=   9  död=  11  dräkt=  2/ 50%  19.23 ms/tick
```

Sammanfattningen delar näringen i förna och kadaver och skriver ut andelarna, eftersom fördelningen mellan fri, levande och död är det som säger något om systemets tillstånd — och det var den frågan p124 väckte.

`diagnostics()` får `carcass_mass_kg` och `flora_root_frac`; `nutrient_balance()` får `in_litter` och `in_carcass`. `in_detritus` står kvar som summa för läsare som inte känner till delningen.

### Ensamhet nådde aldrig rörelsens regimval

*0126. Söktillstånd när djuret är parningsberett och inte ser någon.*

`_integrate_motion` interpolerar redan `tau_dir` mellan kringgående sök och rak färd, styrt av `explore_drive`. Mekanismen fanns alltså. Det som saknades var att ensamhet aldrig nådde den.

Reflexkedjan hade fyra grenar — fly, jaga, gå till partner, flocka — och ingen för *parningsberedd utan någon i sikte*. Det fallet föll igenom till födostyrningen, som **sänker** utforskningen när organismen står på föda den vill ha:

```
explore_drive *= 1.0 - hunger_now * food_local
```

Ett mättat djur ensamt på full betesmark fick alltså minimal utforskning, kortaste persistenstid och en bana som slingrade på fläcken. Precis det djur som borde färdas stod stilla.

**p125 frö 2 är fallet renodlat.** Från tick 20 000 dog inte ett enda djur av svält på 8 000 tick. Floran låg på 92 000 plantor, mer än i någon av de överlevande körningarna. De tio som fanns kvar fick fyra ungar och dog av ålder med median-D på 0,999 — och medianavståndet till närmaste artfrände var 16 cellbredder mot en synradie på 7. De svalt inte. De hittade aldrig varandra.

Söktillståndet skyddas mot födodämpningen med `max(explore_drive, 1 - hunger_now)`, så hungern har fortfarande företräde: ett svältande djur letar mat, inte partner.

**Reflexen säger när, `_T_MOB` säger hur mycket.** Persistenstiden i sökläget är `pheno_dir_tau()`, som redan bär avvägningen — hög persistens ger effektiv förflyttning men dålig lokal genomsökning. Ingen ny parameter, och magnituden är evolverbar.

Uppmätt, samma frö och samma värld:

```
                        n   rakhet   nettoförflyttning
96x96, 8 djur    före   5    0,161         241
                 efter  5    0,318         496
96x96, 40 djur   före  65    0,167         154
                 efter 75    0,172         191
```

Effekten är stark där djuren är ensamma och nästan borta där de är många — vilket är hela poängen. Vid 40 djur rör medianen sig knappt medan p90 går från 0,398 till 0,469: det är svansen som färdas, alltså de individer som råkar vara ensamma.

Del E:s måltal för rakhet är att den ska ligga över 0,069 **och vara tillståndsberoende**. Den andra halvan är uppfylld först nu.

### Prefix i stället för gruppetiketter

*0127. `n_`, `M_`, `N_` på varje fält.*

0125 delade raden i grupper med rubrikerna `M(kg)` och `N(kg)`. Det löste enhetsförväxlingen men skapade en ny börda: läsaren måste hålla reda på vilken grupp hen befinner sig i, och ett fält mitt i raden säger ingenting om sig självt.

Prefixen gör varje fält självbeskrivande. `n_` är antal, `M_` massa i kilo torrsubstans, `N_` näring i kilo. `grep M_flora` fungerar oavsett var i raden det står.

```
tick 1500  t=  30.0  n_fauna=  28  n_flora=  6610  rotandel=0.67
M_fauna=   33.4  M_flora=4.711e+03  M_förna=8.506e+04  M_kadaver=   0.00
N_fri=     337  N_flora=    146  N_förna=    358
n_föd=   9  n_död=   1  dräkt=  2/ 94%  17.66 ms/tick
```

`M_`-prefixen är desamma som i världsloggen, så samma namn betyder samma sak i konsol och logg.

**Den korta raden fick samma delning.** `format_diagnostics`, som körs utan `--stats`, skrev fortfarande `M_detritus` för det som sedan 0121 bara är förna, och saknade kadaverpoolen helt. Två rapportformat som beskriver samma tillstånd med olika namn är värre än ett otydligt.

### Takten var kumulativ, inte aktuell

*0128. Glidande fönster över senaste rapportintervallet.*

`ms/tick` räknades som `elapsed / tick`, alltså ett medel över hela körningen från tick noll. Det gör talet trögt på ett sätt som är lätt att missta för information: i p124 stod det på 44,20 vid tick 1 000 och 22,17 vid 30 000, och fortsatte sjunka långt efter att takten planat ut. Marginaltakten i slutet var 26,8 medan raden skrev 27,17.

Fönstret är nu senaste rapportintervallet, alltså redan ett medel över `--report-every` tick — vid tusen tick är det gott om utjämning utan att lägga till eftersläpning. Det kumulativa medlet står kvar inom parentes, eftersom det är rätt tal för frågan *hur lång tid tar resten*.

```
17.11 ms/tick (medel 17.11)
16.84 ms/tick (medel 16.97)
18.13 ms/tick (medel 17.36)
19.03 ms/tick (medel 17.78)
15.89 ms/tick (medel 17.40)
```

Nu syns att takten faktiskt varierar med beståndet — de två sista raderna skiljer sig tjugo procent, vilket det kumulativa medlet döljer helt.

Fönstret nollställs per körning, eftersom `--seeds` kör flera världar i samma process. Sista raden, där tick inte hunnit öka sedan förra rapporten, faller tillbaka på det kumulativa medlet.

### Dräktigheten var en ögonblicksbild av en säsong

*0129. Tidsmedel och topp över rapportintervallet.*

`dräkt=` räknade antalet dräktiga i just den tick raden skrevs. Det är fel sorts mått på en säsongsbunden process.

Gestationen i p124 har uppmätt period **12,03 månader**, alltså exakt `WorldParams.year_len`, och pågår under en del av året. Rapportintervallet på tusen tick är 20 månader, alltså 1,67 år. Ett årligt förlopp samplat var 1,67 år ger en **svävning med period tre** — och det är precis den som ligger bakom att p124 växlade mellan `dräkt=0/0%` och `dräkt=39/54%` varannan rad. Talet mätte samplingsfasen, inte reproduktionen.

Måttet är nu tidsmedlet över rapportintervallet plus toppen: `dräkt=1.6/5`. Medlet svarar på hur mycket reproduktion som pågår, toppen på hur stor kullen kan bli. Ackumuleringen sker i samma genomgång av agenterna som `unika`, alltså utan extra kostnad.

Median-andelen av målmassan är borta. Den var meningsfull bara som ögonblicksbild och därmed aliasad på samma sätt.

Fönstret nollställs vid avläsning och per körning.

**Fallgropen är generell.** Varje mått som samplas vid rapporttillfället och beskriver något årstidsbundet — dräktighet, tillväxt, temperaturgrind — riskerar samma svävning så länge `--report-every · dt` inte är en multipel av `year_len`. Vid dt 0,02 och tolv månaders år är 600 tick ett år.

### Sådden hade två regler beroende på när faunan sattes in

*0130. Bördighetsmålet gäller alltid. Nytt scenario `f4-start20`.*

Sådden skalades mot `flora_init_mass_ratio · fauna_mass0` när det fanns agenter vid världens skapelse, och mot markens bördighet när det inte gjorde det. Kommentaren i koden listade redan fyra tillfällen då kvoten brustit och slog fast att bördighetsmålet var rätt storhet — men den låg kvar som huvudregel.

Femte gången: ett scenario med `insatts_vid: start` i stället för `jamvikt` gav **en fjärdedels värld**, eftersom grundarna hann bli till före sådden och den andra grenen därmed togs. 58 480 plantor mot 317 246.

Det värre fyndet ligger bakom det. **Samtliga körningar från p114 till p126 sätter in faunan vid jämvikt och hade alltså noll agenter vid sådden.** De använde redan bördighetsmålet. Kvoten gällde i praktiken bara körningar med fauna från start — alltså rökproven — så samma scenario byggde två olika världar beroende på en flagga som inte handlar om floran.

Nu gäller bördighetsmålet i båda fallen:

```
f4-flock   (80 djur, jämvikt)   317 246 plantor   4,1583e5 kg
f4-start20 (20 djur, start)     317 336 plantor   4,1577e5 kg
```

Skillnaden på 0,03 procent är att `seed_fauna` drar ur samma slumpström före sådden och förskjuter den. Att göra floran bitidentiskt oberoende av faunan kräver en egen ström för sådden, vilket skulle ändra utgångsläget i **alla** tidigare körningar och göra dem ojämförbara. Det är inte värt 0,03 procent.

`scenarios/f4-start20.yaml` är f4-flock med tjugo djur insatta vid tick 0. Ingen kompensation behövs.

**Kvar att veta om:** floran är inte i jämvikt vid tick 0. Sådden ligger över jämvikten och självgallrar — 204 640 plantor vid tick 1 000, botten 70 782 vid tick 6 000, jämvikt 102 205 vid 17 000. Faunan möter alltså en födobas som faller till en tredjedel under sina första sextusen tick, av skäl som inte har med betningen att göra. Det är en verklig skillnad mot p126, inte ett fel.

### Viewern förhandlar sitt utsnitt

*0132. Protokoll 4. Anspråksrader bara för synliga celler.*

Bildrutan bär en rad per planta och berörd cell — `claim_share`, `claim_fill`, `claim_dir` och `claim_trait`, tillsammans 28 byte per rad. Vid 256x256 med bördighet 4 blir det ohållbart:

```
                        plantor   MB/ruta   varav rader   vid 15 fps
p126  64x256            102 205      3,4         3,0        51 MB/s
p132 256x256 (t=1000)   818 128     25,6        24,0       384 MB/s
p132 vid sådd         1 315 216     40,2        38,6       604 MB/s
```

De cellindexerade fälten är 1,57 MB oavsett bestånd. **Nittiofyra procent av rutan var rader**, och de gick inte att se: en cell är då omkring fyra pixlar och innehåller 12,5 plantor, så servern packade tolv kilar per cell för att viewern skulle rita dem i fyra pixlar.

**Klienten säger vad den ser.** `{"cmd": "view", "cx", "cy", "hw", "hh"}` i världskoordinater, skickat när utsnittet ändrats — en stillastående viewer kostar ingen trafik. Under `DETAIL_MIN_PPU` pixlar per cellbredd skickar den `detail: false` i stället, eftersom en kil då inte är upplösbar. Beslutet ligger hos klienten därför att det är där pixlarna finns.

Kommandot går **före** styrgrinden: utsnittet ändrar inte simuleringen, bara vad servern bemödar sig att packa, och ska inte kräva `--serve-control`.

Servern tar unionen över klienterna, inte en ruta per klient. Rutan packas en gång och sänds till alla, och det vanliga fallet är en enda viewer. Två viewers på olika ställen får varandras celler också, vilket är billigare än två packningar.

`Grid.cells_in_rect()` gör världsrektangeln till celler. Geometrin bor där och inte hos viewern, så hexövergången ändrar utsnittsberäkningen på ett ställe. Rektangeln får wrappa; punkterna viks av `cell_of_many`.

Uppmätt på 128x128 med 73 521 plantor, komprimerad blob på tråden:

```
inga rader (utzoomat)   0,030 MB
40x40-utsnitt           0,070 MB
hela världen            0,403 MB
```

**Förvalet är inga rader**, inte alla. En klient som aldrig frågar får floran som celltäckning, vilket är allt som ändå syns utzoomat. Det gör att en klient från protokoll 3 skulle tappa floran tyst — så versionen är bumpad till 4 och handskakningen avvisar den i stället.

### `_Client` har `__slots__`

*0133. Ett fältnamn som saknades.*

`view` tilldelades i `__init__` men stod inte i `__slots__`, så första anslutningen gav `AttributeError`. Två saker gjorde felet obehagligare än det borde varit.

**Det syntes inte i rökprovet.** `_Client` skapas först när någon ansluter, och ingen av verifieringarna av 0132 öppnade en socket — de anropade `frame_from_pop` och `pack` direkt. Serverdelen var alltså aldrig körd.

**Och körningen avbröts inte.** Undantaget kastades i accept-tråden, efter att servern rapporterat att den lyssnar. Simuleringen fortsatte i huvudtråden medan viewern aldrig kunde ansluta.

Verifieringen är nu en riktig anslutning: handskakning, `cmd: "view"` med och utan `detail`, och kontroll av att `claim_cells()` svarar med respektive utan celler.

### Sökgrenen låg före flockningen

*0134. Ordningen i reflexkedjan, och vad den inte förklarar.*

0126 lade söktillståndet i kedjan **före** flockningsgrenen, trots att anteckningen till samma patch säger att den ska ligga efter "så den bara fångar ser ingen alls". Koden gjorde alltså något annat än beskrivningen.

Följden: ett parningsberett djur som ser en artfrände utan att den är en giltig partner — `best_mate` kräver att motparten också är parningsberedd — hoppade över flockningen helt. Värre är att flockningsgrenen bär minnet: `elif N > 0.5 or neighbour_memory is not None`. Sökgrenen före den föregriper alltså även det minne som håller ihop ett sällskap när sikten tillfälligt bryts, och den gör det för de 74,7 procent av agenttickarna där djuret är parningsberett.

Grenen ligger nu sist.

**Men det förklarar inte varför djuren inte slår följe**, och det ska sägas rakt ut. En A/B över 2 500 tick i en gles värld gav *identiskt* utfall — samma bestånd, samma medelavstånd, samma kvot mot slumpen. Uppmätt är fallet sällsynt:

```
agenttick          21 745
  parningsberedd   74,7 %
  ser någon alls    3,4 %
  berett OCH ser    2,4 %
  varav giltig partner  2,2 %   <- 90 % av mötena
  söktillstånd     70,8 %
```

Nio av tio möten sker mellan två parningsberedda djur, så partnergrenen tar dem ändå. Ordningsfelet biter i 0,2 procent av tickarna.

Det verkliga svaret ligger i de tre andra talen. Djuren är ensamma 96,6 procent av tiden, de **närmar sig** varandra när de möts, och sedan finns ingenting som håller dem kvar: söktillståndet återinträder så snart sikten bryts, och flockningen är svag med avsikt — nitton procent tätare än slumpen. Sensingen hjälper inte heller: i vila går tio tick mellan två avläsningar, alltså 5,6 celler av en synvidd på tolv.

### Kontaktens varaktighet

*0135. Mätning innan mekanik.*

Frågan *slår de följe när de möts* gick inte att svara på. Kvoten mot Poisson mäter momentan täthet och låg på 0,95 till 1,03 oavsett vad flockningen gjorde — och när en affinitetsmekanism prövades gav den 0,950 mot 0,973 med spridningen 0,936–0,987 inom respektive grupp. Måttet kunde inte skilja effekt från brus.

Det som saknades var **varaktigheten**. Ett möte som varar en tick är ingen flock.

Ett möte är en obruten följd av tick där samma artfrände ligger i `_cached_agent_hit`. Byter motparten identitet, eller försvinner den, stängs mötet och längden bokförs. Tre tal faller ut:

```
kontakt      977 avslutade möten, 1.450 per djur och månad
             längd median 0.14 mån, p90 0.38, max 1.6
             sällskap 29.1 % av agenttickarna
```

Medianmötet varar alltså **sju tick** — 0,14 månader — mot en synvidd på åtta cellbredder och en fart på 0,43 celler per tick. De passerar varandra. Det förklarar också varför Poisson-kvoten var okänslig: djuren har någon inom synhåll 29 procent av tiden, men nästan alltid en ny någon.

Tillståndet ligger i en dict med individens id som nyckel, inte på agenten, så instrumenteringen rör ingen produktionskod och är helt borta utan `--stats`.

**En fälla värd att minnas.** Nollställningen hamnade först i `gestation_window()`, som nollställer vid avläsning — alltså anropad av `format_stats` precis före utskriften. Räknarna var därför alltid noll när de skulle skrivas, och blocket hoppades tyst över. Två nollställningsmönster i samma fil, ett vid avläsning och ett per körning, och de ser likadana ut.

## Steg 6c — Rörelsemotorn

*Kräver Steg 5h för att vara mätbar och Steg 6a för sektorpercepten. Underlag: `docs/arkiv/rorelsens-arkitektur.md`, Del 2–6.*

Den exklusiva reflexkedjan ersätts av viktade drifter. Tre döda beteendetraits får sina första läsare, predationen aktiveras, och flockning blir möjlig.

- Sex drifter — föda, flykt, jakt, parning, värme, social — ger var sin riktning och vikt. Vektorsumman styr; ingen drift skriver över någon annan.
- MLP:n viktar drifterna och får en sjunde utgång som är en fri riktning med egen vikt. Drifternas riktningar går in i observationsvektorn. Formen är beslutad: A med en utgång som är D, se dokumentets Del 4.
- `_T_RISK_AV`, `_T_COLD_AV` och `_T_SOC` får läsare som flyktens, värmens och avståndshållningens vikter. `_T_SOCIAL_DIST` och `_T_ALIGN` tillkommer. Genomet går 38 → 40.
- Predationen aktiveras: `attack_energy_gain` får en läsare så att predatorn tillgodogörs sitt byte. Förutsätter att kadaver skiljs från förna — beslutet står öppet sedan Steg 4 och blir här blockerande.
- Hungern skalar födodriften kontinuerligt i stället för att grinda den vid 0,4. Det är mekanismen bakom flockdelning: en mätt flock håller ihop, en hungrig följer var sin gradient.

**Klart när:** predationsdödsfall > 0 över 100 000 tick, inget beteendetrait saknar läsare, och `sociability` differentierar med predationen påslagen men driftar neutralt utan den.

### Två fynd ur styrningsmätningen (0136, 0138)

**Parningsgrenen är redan ett val.** Den skriver `turn = clamp(0,95 · biasN)`,
en tilldelning — inte `turn +=` som de åtta övriga. Den kastar alltså MLP:ns
och köldtermens anspråk och behåller ett. Att den samtidigt avviker mest av
grenarna från det slutliga `turn` — 30,3 % över trettio grader mot flockens
23,4 — är därför inte ett fel utan definitionen på ett val: den enda gren som
avviker mycket är den enda som faktiskt väljer, och det som lagts på efteråt
är födan.

Grenen ska alltså inte rättas utan **generaliseras**. Den är den befintliga
formen av det arbitreringen ska göra för alla nio bidrag. Det som saknas i den
är bara det arbitreringen tillför: en poäng som avgör *vilken* som vinner, i
stället för elif-kedjans fasta ordning.

**Predationens grind ligger i `attack_score`, inte i traitet.** Antagandet att
hotgrenen sällan avfyrar för att predatoriska genotyper är ovanliga stämmer
inte. Mätt över 79 000 agenttick i `f4-start20`-liknande värld:

```
hunt_eff                       median 0,124   p90 0,365   max 0,529
över predator_trait_min 0,20                  29,9 % av agenttickarna
över threat_predation_min 0,35                12,3 %

med byte i sikte och hunt_eff ≥ 0,20                     n = 9 736
  attack_score                 median −0,307  p90 −0,030  max +0,313
  över hunt_score_min 0,12                     1,2 %
  över attack_score_min 0,18                   0,4 %
  avstånd under attack_range 1,5               8,5 %
  båda villkoren samtidigt                     0,34 %
```

`attack_risk` har medianen 0,830 mot `attack_value` 0,578, alltså är
differensen negativ i det normala fallet. Termen `0,40 · target_pred` ensam
räcker för att göra en genomsnittlig artfrände olönsam att angripa för en
genomsnittlig predator. Utfallet blev 52 flykttick och 226 jakttick av 78 961,
och noll dödsfall i predationspasset.

Två följder. Steg 6c:s riskvärdering behöver kalibreras om, inte bara få nya
läsare — och det arbetet är skilt från att aktivera `attack_energy_gain`.
Och: flyktens mättnadsvärde i behovstrappans normering kan inte mätas i den
här världen, eftersom grenen knappt avfyrar. Det värdet blir en gissning som
ingen mätning motsäger, och det ska stå skrivet snarare än döljas av att det
finns en siffra. En scenariovariant med predatorisk diet i tillräcklig andel
av beståndet är eget arbete och hör inte till normeringssteget.

### Fyra beslut som p140 gör skarpare

**Jaktens beslutströskel ligger under attackens.** Båda använder `attack_score`,
men grenen avfyrar på `> hunt_score_min` 0,12 medan angreppet kräver
`> attack_score_min` 0,18. Ungefär två tredjedelar av alla jaktbeslut är alltså
åtaganden som per konstruktion inte kan sluta i ett angrepp — 41 173 jakttick i
p140 utan ett enda byte. Tröskeln ska inte flyttas för sig: i trappan är
jaktens *styrka* bytets värde mot risken, alltså `attack_score`, och den ska
normeras så att den är noll där angreppet blir omöjligt. Flykten mäter mot
samma 0,12 fast för motpartens poäng; två olika beslut delar i dag en konstant
utan skäl och ska ha var sin.

**λ måste prövas om när predationen slås på.** Trappans nivå 1 och 4 avfyrar i
dag i 0,18 respektive 0,51 procent av tickarna, och noll dödsfall följer. En
kalibrering av λ i den världen säger inget om hur trappan beter sig när flykten
blir vanlig. Ordningen är ändå rätt — λ är en ordning, och en gren utan styrka
stör ingen ordning — men omprövningen ska vara planerad, inte upptäckt.

**Styrkraften har redan en kanal, och det är slitage och inte energi.**
`effort = speed_n + 0,6 · activity` och `activity = 0,03 + 0,45 · speed_n +
0,10 · ate`. Ingen term för vridning, och `_integrate_motion` löser farten ur
kraftbalansen utan koppling till `d_steer`. Att svänga är alltså gratis i dag.
Men `dD_eff` är 33,7 procent av all skada i p140 och matar också
trötthetsintegratorn, medan lokomotionen bara är 3,8 procent av energiintaget.
Steg 5 behöver därför ingen ny mekanism utan en vinkelterm i ett uttryck som
redan finns — avvägningen uppstår genom slitage, inte genom joule.

**Normeringen i steg 2 måste bevara produkten vikt × styrka.** Att skala om
`fd` från 0–0,6 till 0–1 ändrar amplituden med faktorn 1,67 om inte vikten
följer med från 0,60 till 0,36. Görs det inte blir steg 2 en tyst
beteendeändring maskerad som en refaktor, och p140 upphör att vara jämförbar.
Kravet är starkare än så: eftersom simuleringen är kaotisk räcker det inte att
produkten stämmer analytiskt — även en omassociering på sista biten driver isär
banorna på några hundra tick. Steg 2 ska därför vara **bitidentisk**, inte bara
ekvivalent.

### Florans luckor saknar pionjärer

Uppmätt i p148, 80 000 tick på `f4-flock`:

```
  i   flora_n   celler  per cell    frön  etabl   frömassa  medianmassa  rotandel
  0    317719    16384     19,4    7683      0     0,0429      1,314       0,50
237     81773    16219      5,0     861     62     0,1814      0,297       0,58
790     55203    14043      3,9     104     39     0,1718      0,226       0,69
```

Fröproduktionen har fallit 200-faldigt, frömassan har fyrdubblats, och 2 300
celler — fjorton procent av världen — står tomma. Luckorna finns. Det saknas
frön att fylla dem med.

**Varför fröna blev stora.** `p = m²/(m² + h²)` med `h = 0,05 · e^(2·trängsel)`.
I det täta ungbeståndet var trängseln omkring 2,3 och `h ≈ 5 kg`; ett frö på
0,043 kg fick etableringssannolikheten sju hundratusendelar, och första
rapporten har noll etableringar på 7 683 frön. Selektionen gjorde det enda den
kunde. Sedan tunnade betet ut beståndet, trängseln föll till omkring 0,07 och
`h ≈ 0,057` — nu skulle ett frö på 0,05 kg vinna med runt sextio procent i
förväntad avkomma. Axeln vänder också: frömassan toppade på 0,187 och är nere
på 0,15–0,17. Selektionen är bara långsam jämfört med hur snabbt betet ändrar
världen.

**Två strukturella brister.**

Fröproduktionen kollapsar med plantstorleken: medianplantan väger 0,20 kg mot
1,31, och 69 procent är rot. Avsättningen går ur inkomsten, inkomsten ur
bladarean, och bladarean är det betet tar. Bete → små plantor → få frön →
luckor består → glesare bestånd → mindre plantor. Positiv återkoppling mot ett
glest tillstånd, inte en jämvikt.

Och **det finns ingen fröbank**. Etableringen avgörs i samma tick som fröet
landar; det som misslyckas blir detritus. Ett frö kan inte vänta på en lucka,
vilket är precis vad pionjärstrategin bygger på i verkligheten. Utan bank måste
den lilla genotypen råka producera ett frö som råkar landa i en av 2 300 tomma
celler — och hela världen gör 110 frön per rapportintervall.

**Förslag.** Frön som inte etablerar sig läggs i en per-cell-pool med en
överlevnadstakt och prövar igen varje tick. Förlusttakten är avvägningen som
gör det till en riktig axel enligt husregeln: en bank är dyr att bygga och
läcker. Den ger också frömassan en andra konsekvens i motsatt riktning — stora
frön etablerar bättre men lever kortare i banken.

### Aptitens massterm importerar florabristen

`hunger()` returnerar `max(reservunderskott, massunderskott)`, där
massatermen är `(M_exp − M)/(M_exp − M_min)`. Den kom till av ett riktigt
skäl: `Ecap = reserve_cap · M`, så när djuret magrar krymper både reserven och
taket och kvoten står nästan still — ett djur på väg mot `M_min` rapporterade
aptiten 0,33.

Men det är samma kategorifel som svälten hade en nivå upp. Att vara liten är
ett tillstånd, inte en aptit, och i p148 låg hela populationen stadigt på 69
procent av `expected_mass` **därför att floran inte levererar**. Massatermen
importerar alltså florabristen rakt in i födosökets styrka, och när dödzonen
nu är borta väger den tyngre än förut.

Rätt fix är troligen inte massatermen utan att mäta reserven mot *förväntad*
kapacitet: `Et / (reserve_cap · M_exp)` faller genuint när djuret tynar, utan
att importera ett kroniskt massunderskott. Då kan massatermen tas bort helt.

Bör göras efter fröbanken, inte före — annars kalibreras aptiten mot en värld
som ska ändras.

### Skademodellens svältterm

`dD_starve` drivs fortfarande av `massunderskott()`, alltså massan relativt
förväntad massa. Styrningens svältstyrka gör det inte längre — den bygger på
underskottets andel av underhållet, av det biologiska skälet att kronisk låg
tillgång ger mindre vuxna och inte sjuka vuxna.

Att låta skademodellen följa med är ett rimligt nästa steg men **inte samma
beslut**. Det ändrar dödligheten och därmed hela ekologin, och det är dessutom
sammanflätat med florabristen ovan: en del av dagens massunderskott är florans
fel, inte fysiologins. Rätt ordning är att laga floran, mäta om, och först då
avgöra om ett stadigt litet djur ska ta svältskada eller inte.

### Vad florabristen gör med styrningens beslut

Faunan i p148 ligger stadigt på 69 procent av `expected_mass` därför att floran
inte kan leverera, inte därför att målvikten är felkalibrerad. Rör alltså inte
`expected_mass`.

Följden för behovstrappan är att våra beslut ska delas i två högar. **Styrningen
byggs efter hur det bör fungera, inte för att kompensera en floramodell som ska
lagas.**

Står oberoende av floran, eftersom de kommer ur trösklar, fysiologi eller
struktur:

- flyktens mättnad = `attack_score_min`
- `styrka_angrepp` som kapacitet gånger närhet, kapaciteten utvärderad vid
  kontakt
- nedkylning ur `Tb` mot `Tb_min`
- parningsdriften som tid gånger den bindande av massöverskott och reserv
- `sig` som bäring, hungern som styrka
- regeln att ett nödläges styrka ska vara nära noll i normaldrift

Att svälten byggs på katabolism i stället för massunderskott hör också hit, men
**av det biologiska skälet, inte det uppmätta**: kronisk låg tillgång ger mindre
vuxna, inte sjuka vuxna, och ett litet djur i energibalans är friskt. Att
`mass_severity` låg på 0,52 i median i p148 är ett symptom på floran och får
inte ensamt bära beslutet.

Provisoriskt, och ska mätas om när floran är lagad:

- **λ.** Väljs ur den uttalade avsikten — ett maximalt socialt önskemål ska
  kunna slå en svag hunger men aldrig en verklig flykt — och inte ur p148:s
  fördelningar, som är fördelningar för ett överbetat system.
- nivåernas inbördes ordning i botten, särskilt födosök mot flock
- varje mättnadsvärde som skulle ha lästs ur en fördelning

### Synvidd, fart och ticklängd är samma fråga

Tre tal som var för sig ser rimliga ut och tillsammans inte går ihop:

```
tick        0,02 månader = 14,6 timmar
fart        0,52 cellbredder per tick = 100 m  ->  2,4 km/dygn, rimligt
syn         6 cellbredder = 600 m              ->  sex dygn dit, orimligt
```

Farten är den enda som stämmer. Att ett djur ser sexhundra meter men behöver
sex dygn för att nå dit betyder att synvidden inte är kalibrerad mot rörelsen.

Två utvägar som utesluter varandra. **Synvidden är för lång** — ett par
cellbredder är vad ett djur i den storleken urskiljer, och då nås målet på en
till två tick. Det skulle också göra sensing billigare, vilket är faunapassets
tyngsta post. **Eller farten är för låg**, vilket `varldens-skala.md` redan
hävdar: tvåhundra gånger under det realistiska. Då nås sexhundra meter på en
halv tick, och problemet blir det motsatta — djuret hoppar över det det ser.

Den andra vägen kräver kortare tidssteg, och där sitter låsningen: en timmes
tick ger fjorton gånger körtiden, alltså fyra timmar per körning i stället för
sjutton minuter. Utvägen är **delad kadens** — världen och floran på 0,02
månader, faunans rörelse och sensing i understeg inom samma tick. Faunapassen
är en bråkdel av tickens arbete (150 djur mot 300 000 plantor), så tio
understeg av bara dem kanske dubblar körtiden i stället för att fjortondubbla
den. `docs/arkiv/varldens-kadensmodell.md` finns redan och tänker i de termerna.

Ingen av vägarna behöver väljas förrän farten ska höjas mot det realistiska.
Med omedelbar riktning hinner djuret sex tick genom sin egen synvidd och kan
väja under vilket som helst av dem, vilket räcker för nuvarande fart.

## Steg 6b — Fauna store-first

*Störst risk, störst utdelning.*

- `Body`:s skalära tillstånd flyttas fält för fält till store-arrayer med dokumenterat ägarskap. `Body.step()` behålls som sammanhållen fysiologikärna men opererar på store-slices.
- Gestationstillståndet byter ägare från `Body` till store när `gest_M`-ackumulationen flyttat med.
- Återstående kapacitetsfält kopplas till läsare: `mobility` styr rörelsekostnad, `attack_capacity` styr predation. Efter detta ska listan i B1 vara tom.
- Underhållskostnad per buren kapacitet generaliseras från sensing till övriga kapaciteter. Det är A2 fullt ut.
- Synkhjälparen och gestationscachen avvecklas när sista fältet bytt ägare.

**Klart när:** inget fauna-tillstånd har två skrivare, och inget kapacitetsfält saknar läsare.

## Steg 7 — Geologin och vattnet

*Underlag: `docs/geologin-och-vattnet.md`. Patchserien 7001 och uppåt.*

Steget hette tidigare bara "Hydro" och beskrev ett explicit grannflöde med tvåstegsmetod. Mätningen inför steget ändrade formen. Tidssteget är omkring femton timmar och vatten hinner på den tiden korsa hela världen, så ett CFL-begränsat schema låter en flod behöva tio simulerade månader på att nå havet. Uppmätt kostar det dessutom 11,4 ms per tick vid 512x512 mot jämviktslösningens 0,68. **Hydro löser därför stationärt tillstånd per tick längs ett förberäknat dräneringsnät.** Fysiken är oförändrat lokal, gradientdriven och kontinuitetsbevarande; det explicita schemat behålls som valideringsorakel.

Geologin kommer med i samma steg, eftersom hydro inte går att pröva utan höjdskillnader — och eftersom terrängen på köpet ger det modellen saknar mest: en miljöaxel som varierar finkornigt i **två** dimensioner. Latituden är i dag den enda rumsliga axeln, och korskorrelationen i födelsetakt mellan latitudband ligger på 0,45–0,67 mot ett mål under 0,3.

**Låsta beslut:** jämviktslösning, inte transient; 64x256 först och 512x512 efter florans GPU-väg; havet som ett sammanhängande bälte kring polerna; säsongsbunden och latitudberoende nederbörd med statisk orografisk modifierare; höjdgradient på temperaturen direkt.

| | innehåll | konsument | utfall |
|---|---|---|---|
| ~~7001~~ | dokumentet, kadensklasserna i manifestet, planen | — | **klart** |
| ~~7002~~ | terränggenerator via spektralsyntes över `grid.cell_center_*`; polarhavet; `varld.terrang` | ögat | **klart** |
| ~~7003~~ | dräneringsnätet: prioritetsflod, `flow_to`, `flow_order`, sjöhypsometri, `sea_mask` | 7004 | **klart** |
| ~~7004~~ | `hydro_pass()` som jämviktslösning; vattenbalans som hård invariant | 7005–7008 | **klart**, drift 1e-16 |
| ~~7005~~ | temperaturens höjdgradient, per cell | klimatet blir 2D | **klart** |
| ~~7006~~ | markvattnet som tredje term i tillväxtens `min()` | floran | **klart** |
| ~~7007~~ | vittring ur lutning, urlakning nedströms, havet som sänka | näringen | **klart**, 3,6x gradient |
| ~~7008~~ | partikulär transport av förna nedströms; sjöar som fällor | faunans asätande | **klart** |
| ~~7009~~ | täthet härledd ur strukturandel; `buoyancy` får skrivare och läsare; drag i vatten | faunans rörelse | **klart, men läsaren fyrar aldrig — se nedan** |
| ~~7009b~~ | lutningen som framkomlighet: uppför kostar, nedför är billigt | faunans rörelse | **klart**, fart 55 nedför mot 20 uppför |
| ~~7009c~~ | vadandet kostar, värmeledning vid nedsänkning, passiv drift ur kontinuitet | faunan möter vattnet | **klart** |
| ~~7023~~ | kroppen får ett djupmått; tre läsare delar det | draget, styrningen, driften | **klart**, se nedan |
| ~~7024~~ | driften blir uppehållstid längs nätet; `drift_max` utgår | styrningen | **klart**, se nedan — max 143 → 13 utan tak |
| ~~0169~~ | perceptets halvmättnad; `C_sense_K` var en halv gram | perceptet, 0170 | **klart**, se nedan — havet 0,60 → 0,003 |
| ~~0170~~ | betningen följer vägen i stället för en cirkel | florans fläckighet | **klart**, se nedan — **återtagen i 0171** |
| ~~0171~~ | betesgrannskapet är en rumslig räckvidd, inte en väg | betningen | **klart**, se nedan — 40/40/40 |
| ~~0172~~ | betesytan blir bansträcka gånger kroppens räckvidd | kadensbytet | **klart**, se nedan — neutral, men skalar med `dt` |
| ~~0174~~ | rörelsen kostar transport, inte dragdissipation | budgeten, kadensen | **klart**, se nedan — uppför var billigare än platt |
| ~~0175~~ | assimilationen straffade segheten två gånger | födobudgeten | **klart**, se nedan — 16 → 21 % |
| ~~0176~~ | betningen blir tidsstegsinvariant; `h` och `eat_rate` är samma tal | kadensbytet | **klart**, se nedan — intaget skalade som `dt²` |
| ~~0177~~ | parningen kunde inte vinna, och sökte i fel säsong | reproduktionen | **klart**, se nedan |
| ~~0178~~ | avsvalningen härleds ur dräktighet och laktation | reproduktionen | **klart**, se nedan |
| ~~0179~~ | kullstorleken som ärftlig axel; dödströskeln blir relativ | reproduktionen, r/K | **klart**, se nedan |
| ~~0180~~ | avmagring mäts mot kroppens egen topp, inte mot ett löfte | selektionen | **klart**, se nedan |
| ~~0181~~ | livshistoriens massor blir andelar av vuxenmassan | selektionen | **klart**, se nedan |
| ~~0182~~ | mognaden blir ett utfall, inte en ålder | selektionen | **klart**, se nedan |
| ~~0183~~ | betningen tar hela grannskapet i ett svep | prestanda | **klart**, se nedan — 3,4× |
| ~~0184~~ | kostnadsproven batchas; kustmätningen blir valfri | prestanda | **klart**, se nedan — `cell_of` 4,8× färre |
| ~~0185~~ | genomklämman höjs så att det deklarerade spannet blir nåbart | selektionen | **klart**, se nedan |
| ~~0186~~ | kustmätningen flyttar från modellen till instrumenteringen | mätningen | **klart**, se nedan |
| ~~0187~~ | bärarrollen blir en ärftlig allokering i stället för massa | selektionen | **klart**, se nedan — `M_target` stannar |
| ~~0189~~ | aptiten, reservtaket och fettets uttagstakt som en enhet | svälten | **klart**, se nedan — spillet 1249 → 91 kg |
| ~~0190~~ | reservuttagen namngavs efter fel bildruta; dödsposten rapporterade noll | mätningen | **klart**, se nedan — bitidentisk körning |
| ~~0191~~ | syntesarbetet härleds ur `anabolism_eff`; tre ärvda konstanter faller | budgeten | **klart**, se nedan — 0,13 → 86,7 kg |
| ~~0192~~ | näringsbalansen sluter sig: golvet betalas, buffertarna räknas | balansen | **klart**, se nedan — 2,6e-07 → 1,9e-09 |
| ~~0193~~ | fettets mobiliseringstak mättes mot depån i stället för mot ämnesomsättningen | svälten | **klart**, se nedan — reserv vid död 0,0108 → 0 kg |
| ~~0194~~ | dödströskeln och svältskadans ramp sätts ihop mot toppmassan | dödligheten | **klart**, se nedan — massförlust 92,8 → 37,8 % |
| ~~0195~~ | `sammandrag.py` läser dödspostens massa, reserv och skada; årstid mot ålder och fett | mätningen | **klart**, se nedan |
| ~~0196~~ | reparationen lagade skada som inte fanns och kostade lika mycket oavsett kroppsstorlek | budgeten | **klart**, se nedan — 77 % av energin köpte ingenting |
| ~~0197~~ | förnan var föda; `detritus` är nedbrytningssubstrat och inte mat | ekologin | **klart**, se nedan — 81,8 % av intaget försvinner |
| ~~0198~~ | etableringens mätpunkter: landningsträngsel, etablerarnas frömassa, pooler hos omogna | mätningen | **klart**, se nedan — fröregnet faller vid trängsel 2,3; 79 % av poolen hos plantor som inte kan tömma den |
| ~~0199~~ | `SLUT`-raden klockar uppstarten och totalen, inte bara tickloopen; `--world-every`-hjälpen anger rätt enhet | mätningen | **klart**, se nedan — uppstarten var 135 s mot loopens 3,3 vid f6-256 |
| ~~0200~~ | id-uppslagets nollning slutar växa med ackumulerade födslar | prestanda | **klart**, se nedan — bitidentisk bana; kostnaden får tak |
| ~~0201~~ | förlustvägarna redovisas var för sig; sammanfattningens näringsrad räknar i månader | mätningen | **klart**, se nedan — bitidentisk bana; i `liten6` går 78 % av förlusten som förna till havet |
| ~~—~~ | mättnadskörningen om: `f6-256-utan-fauna` 80 000 tick, `--world-every 12` | jämvikten | **klart**, `runs/p201`, se nedan — floran står nästan still, näringen inte |
| ~~0202~~ | `nutrient_init` och `detritus_init` kalibreras mot p201:s jämvikt, inte mot 0086:s identitet | inkörningen | **klart**, se nedan — näringen inom 1–3 % av jämvikten från tick 0; faunan dör ut snabbare |
| ~~—~~ | faunan bär sig inte i `f6-256`: utdöd vid månad ~84 före 0202 och ~24 efter | ekologin | **falsifierad** efter 0219–0224: beståndet överlever 150 månader, se 150-månadersmätningen |
| ~~0210~~ | poploggens energi som flöden över loggintervallet, med poster för allt som ändrar reserven utanför `Body.step`; populationens energi stänger | mätningen | **klart**, se nedan — bitidentisk bana; resten 9e-15 |
| ~~0211~~ | `docs/arkiv/sammansattning-och-vatten.md`: torrsubstans och vatten som två tillstånd, kemisk sammansättning, fiberjäsning, djurens vätskebalans | planen | **klart**, designskiss — serien i sex steg står i dokumentet |
| ~~0212~~ | termoregleringen räknar av den metaboliska värmen; bara det som fattas produceras särskilt | budgeten | **klart**, se nedan — termo 0,5 → 0,02 × basal; faunan lever längre men bär sig inte |
| ~~0213~~ | mobiliseringstaket gäller per tick, delat av alla strypta uttag | budgeten | **klart**, se nedan — rättelse; utfallet inom frönas spridning |
| ~~0214~~ | fostret byggs efter underhållet; katabolism för fostret med skada och strikt över avmagringströskeln | budgeten | **klart**, se nedan — rättelse; utfallet inom frönas spridning |
| ~~0215~~ | accessorer för våt massa införda där fysiken läser (steg 1a i skissen) | serien | **klart**, se nedan — bitidentisk |
| ~~0216~~ | kroppens kemi: torrsubstans per komponent, verkliga tätheter, kvävefri reserv, kvävepool, urea, endogen förlust, kvävebegränsad tillväxt, kadavrets kväve (steg 1b–1d) | serien | **klart**, se nedan — fettandel 4–12 %, kvävepoolen tom hos ~30 % |
| ~~0217~~ | födans sammansättning och matsmältning: labilt, jäsbar fiber och lignin; jäsningen följer uppehållstiden i tarmen (steg 2) | serien | **klart**, se nedan — energin per kg 2,4×, faunan lever längre men bär sig inte |
| ~~—~~ | mätning: varför faunan inte bär sig — ungarna dör, de vuxna är mätta | ekologin | **klart**, se nedan (`runs/dod`) |
| ~~0218~~ | laktation: mjölk per tick inom en liten radie, ungen bärs av modern, massbaserad avvänjning | reproduktionen | **klart**, se nedan — mekanismen når fram men vänder inte rekryteringen |
| ~~—~~ | mätning: fartens massberoende och skala | rörelsen | **klart**, se nedan — M^0,95 mot biologins M^0,2, och 40 gånger för långsamt |
| ~~0219~~ | marschfarten härleds biomekaniskt (`v ∝ M^0,2`) och sträckan gås i delsteg inom ticken | rörelsen | **klart**, se nedan — faunan överlever i `f6-256` för första gången |
| ~~0220~~ | kraftbalansens döda konstanter och `Body._add_N` borttagna; `store.mobility` speglar marschfarten | städning | **klart**, se nedan — bitidentisk |
| ~~0221~~ | `fartskala` kopplad till marschfarten igen, och scenariernas 0,5 satt till 1,0 | scenarioformen | **klart**, se nedan — mätt vad 0,5 hade betytt; banan bitidentisk |
| — | steget är 11–28 cellbredder per tick mot en synvidd på 7: djuret planerar inte om inom ticken, det stannar bara vid vatten. Ticklängd, synvidd och fart är samma fråga | rörelsen | **omformulerad** — mätt 25 sep: det realiserade steget är p99 6–8 celler och sällan över synvidden; felet är att allt sker i tickens ändpunkter, se raden nedan |
| ~~—~~ | `docs/tidens-skalor.md` refererades på tre ställen men finns inte | städning | **klart** i 0220 — hänvisningarna pekar nu på kön |
| — | hungern ser bara energi; 38 % av ungarnas tick är energirika men kvävefattiga | budgeten | **öppen** — se mätningen |
| ~~0222~~ | kväveförrådet blir labilt kroppsprotein med ärftligt tak, buret som vävnad | budgeten | **klart**, se nedan — dräktighetsintervallet 10,7 → 1,4 mån, och `f6-256` skjuter över |
| ~~—~~ | reproduktionen har ingen annan broms än kvävet: `f6-256` går 80 → 6 169 djur på 36 månader | ekologin | **klart** i 0223 och 0224 — bromsen var allometrin, beståndet cyklar nu 7–436 |
| ~~—~~ | revision: faunans storleksskalning — vilka termer beror på massan och med vilken exponent | storleken | **klart**, se nedan (`docs/arkiv/revision-storleksskalningen.md`) |
| ~~0223~~ | födosökets bansträcka skalar allometriskt, `L ∝ M^0,25` (rättelse 1 av 4 ur revisionen) | storleken | **klart**, se nedan — överskjutningen borta, storleksglidningen kvar |
| ~~0224~~ | fosterbygget skalar med moderns ämnesomsättning, dräktighet `∝ M^0,25` (rättelse 2 av 4) | storleken | **klart**, se nedan — storleksglidningen vänder; `M_target` stiger i stället |
| ~~—~~ | mätning: 150 månader i `f6-256`, och varför skadesystemet aldrig biter | dödligheten | **klart**, se nedan — åldrandets klocka är 53× för långsam; rättelse 3 kan inte mätas förrän den går |
| ~~—~~ | dödligheten har **en** kanal: svält 3 188, skada 4 av 3 192 dödsfall på 150 månader. Ingen ålderstermin i hazarden (`death_h_age = 0`) | dödligheten | **besvarad** av 0226–0229 — åldrandet dödar genom svälten (se `docs/metabolismen.md`) |
| ~~—~~ | konstruktionsskiss: åldrandet som två flöden med härledd klocka | dödligheten | **klart** — `docs/arkiv/aldrandet.md`; rättelse 3 utgår som egen patch, allometrin faller ut ur mekanismen |
| ~~0225~~ | instrumentering: `W`, `D`, ålder och skadetermer per massakvintil, plus reparationens tre kapningar (steg 1 i `docs/arkiv/aldrandet.md`) | dödligheten | **klart**, se nedan — bitidentisk; taket binder i 100 %, skadan i 95,5 %, energin aldrig |
| ~~0226~~ | de två flödena: omsättningen inom basalen, irreversibel skada `A`, `dD_age` borttagen (steg 2 i `docs/arkiv/aldrandet.md`) | dödligheten | **klart**, se nedan — åldrandet biter: 18 % av dödsfallen mot 0,2 % |
| ~~0227~~ | `repair_capacity`-intervallet ankrat om till 0,95–1,60 efter locusets nya innebörd | dödligheten | **klart**, se nedan — `liten6` återställt; optimumet 1,21 bekräftat från ett annat håll |
| ~~0229~~ | skadan sänker farten och bansträckan: åldrandet dödar genom svälten (steg 3 i `docs/arkiv/aldrandet.md`) | dödligheten | **klart**, se nedan — Gompertz-formen faller ut som utfall |
| ~~0230~~ | `weakness()` mäter mot kroppens egen topp i stället för mot `M_crit`; konstanten borttagen | storleken | **klart**, se nedan — en dold storleksbroms försvann, och jämviktsmassan halverades |
| ~~0232~~ | sinnenas kostnad härledd som andel av basalen ur provtagningsvolymen; enhetsfelet på sju tiopotenser rättat | budgeten | **klart**, se nedan — traiten går från fri drift till stabiliserande selektion på nivå 1 |
| ~~—~~ | `M_target` landar på 1,57 utan den dolda bromsen mot 2,95 med den: vilket är rätt? | storleken | **besvarad** i baslinjen — ingendera; locus driver fritt mellan 1,38 och 2,82 mellan frön |
| ~~—~~ | baslinje: tre frön av `f6-256`, 150 månader, efter 0226–0232 | ekologin | **klart**, se nedan — två av tre frön dör ut kring månad 105 |
| — | faunan dör ut i 2 av 3 frön kring månad 105 genom **parningsmisslyckande**, inte svält: under ~500 djur är medelavståndet till närmaste granne större än parningsradien | ekologin | **öppen**, nästa |
| ~~0233~~ | instrument: parningsanspråkets faktorer var för sig, ackumulerade per tick | reproduktionen | **klart**, se nedan — bitidentisk; närheten stryper, inte driften |
| ~~—~~ | partnern upptäcks ut till synvidden men parningsdriften är noll från 5 celler | reproduktionen | **falsifierad** — att ta bort närhetsfaktorn gav färre parningar och utdöende i 3 frön av 3, se nedan |
| ~~0234~~ | instrument: avståndshinkar för den upptäckta partnern | reproduktionen | **klart**, se nedan — bitidentisk; bara 0,88 % av redo-tickarna har en partner inom parningsavstånd |
| ~~—~~ | uppbromsning vid möte: farten skalas med `1 − närhet` när parningen vinner arbitreringen | reproduktionen | **falsifierad** — bromsen tar i under en tiondel av mötena; utdöende tidigare i alla tre frön, se nedan |
| ~~—~~ | mätning: sensingen mot rörelsen, två prober och fyra facitexperiment (`docs/arkiv/sensingen-mot-rorelsen.md`) | perceptionen | **klart**, se nedan — dagens sensing kostar ungefär halva reproduktionen |
| ~~0235~~ | räckviddstaket `_sense_m_eff` borttaget: varje djur ser till sin egen synvidd i stället för 3 celler så fort föda finns nära | perceptionen | **klart**, se nedan — "ser ingen alls" 53–57 % → 18–29 %; populationsutfallet inom bruset |
| — | sektorpercepten och grannsökningens yttre radie läser `ray_len_front` från det första djuret i listan (`AP0`) och använder den för alla; synvidden är ärftlig och betald per nivå | perceptionen | **öppen** — funnen i 0235 |
| — | tre frön avgör inte populationens öde: B och 0235 är samma mekanism men gav utdöende vid månad 124 respektive 85 i frö 1 | mätningen | **öppen** — fler frön eller ett mått som inte hänger på banan |
| ~~0236~~ | parningsläget låser på: ping varje tick i stället för den döda grenen i `build_inputs` | perceptionen | **klart**, se nedan — parningar per redo-tick +30–60 %; populationsutfallet inom bruset |
| ~~0237~~ | partnerkanalen kräver komplementär roll: ett parningsberett djur söker närmaste villiga av den andra rollen | reproduktionen | **klart**, se nedan — fyra frön av fem lever vid månad 150; svansen efter kraschen överlever och växer igen |
| ~~0238~~ | två kön: `_try_mating` avvisar par med samma roll | reproduktionen | **klart**, se nedan — parningar per redo-tick faller till en fjärdedel; fyra frön av fem dör ut igen |
| ~~0239~~ | kön genom mendelsk nedärvning: ett myntkast 0,5 per unge; `bearer_p` utgår och index 43 reserveras | reproduktionen | **klart**, se nedan — bärarandel vid födseln 0,487 mot 0,52–0,60; kvoten bland levande faller bara i kraschen |
| — | bärarandelen vid födseln är 0,4866 av 6 548 i 0239, −2,2 SD, alla fem frön under 0,5; dragningen är `rng.random() < 0.5` och ingen mekanism hittad | reproduktionen | **öppen** — bevaka med fler frön |
| — | boom och krasch: alla femton körningar i mätningen boomar kring månad 20–30 och kraschar, oavsett sensing | ekologin | **öppen** — den saknade regleringen söks i verkliga ekosystem |
| ~~—~~ | mätning: populationens reglering, fem frön (`docs/arkiv/regleringen.md`) | ekologin | **klart**, se nedan — scramble utan contest; reproduktionen läser inte trängseln; livshistorien skenar under boomen |
| — | konkurrensen är ren scramble: under kraschen ligger 30–50 % av de vuxna under underhåll samtidigt, och ingen grupp behåller tillgången | ekologin | **öppen** — contest-mekanism saknas (revir, rangordning, interferens) |
| — | fortplantningen läser individens energi men inte trängseln: mödrarna har median `E_frac` 0,95–0,99 vid parningen även under kraschen | reproduktionen | **öppen** |
| — | livshistorien skenar under boomen: i frö 5 krymper medianmassan 15× och föräldrar föder vid 1,8 månader | livshistorien | **öppen** — en liten kropp är inte dyr nog i en trängd värld |
| — | designskiss för regleringen: rangordning vid betet (contest), inkomstbaserad fortplantning, interferens, revir, utvandring, refug (`docs/design-regleringen.md`) | ekologin | **förslag**, reviderad 22 sep — rangordning genom strid: `predation` blir vapen (vävnad, skärande tänder), sedan ömsesidig strid, sedan minne och utmaning; därefter inkomst |
| — | kostens avvägning ligger på fel komponent: `_digest` låter `diet_eff` styra även den lättsmälta delen, så en ren betare får noll ur kadaver och en ren köttätare noll ur växtens socker och protein; i naturen är kött lättsmält för alla och det är fiberjäsningen som kräver anpassning | budgeten | **öppen** — egen rättelse, se `docs/design-regleringen.md` |
| ~~0240~~ | vapnet bärs: `predation` är vapnets storlek, och vapenvävnaden (`vapen_massandel = 0,03`, förankrad) läggs till den burna massan | selektionen | **klart**, se nedan — mekanismen verkar, men selektionen syns inte mot driften |
| ~~0241~~ | skärande tänder maler inte: fiberjäsningen gånger `1 − predation` | selektionen | **klart**, se nedan — vapnet selekteras nedåt i tre frön av fem; populationen fattigare under övergången |
| ~~0242~~ | predationens skada följer arbetet i stöten: `D_max · vapen · M_angripare / M_byte` per anfall; `attack_damage_per_s` borttagen | reproduktionen | **klart**, se nedan — mätt tillsammans med 0243; predationen dödar för första gången, 4–11 % av dödsfallen |
| ~~0243~~ | anfallet kostar en rusning: 10 gånger basalen i 5 minuter (förankrat); `attack_cost_per_s` och `hunt_mismatch_cost` borttagna | reproduktionen | **klart**, se nedan — anfallets kostnad föll 100–500 gånger |
| ~~—~~ | bytet föder inte angriparen | reproduktionen | **falsifierad**, se nedan — angriparen åt av bytet efter 72 % av dödandena, fem gånger så mycket kadaver som en kontroll; den oförändrade kadaverandelen berodde på att bytena är få och små |
| — | angriparen äter bara 8,7 % av sitt byte under de tio tick som följer; aptiten begränsas av reservens plats, samma regel som för betare, medan köttätare i naturen frossar (ett lejon äter en fjärdedel av sin vikt i ett mål) | reproduktionen | **öppen** — inte mätt vad som begränsar |
| ~~0244~~ | bytet slår tillbaka: skadan i anfallet är ömsesidig och följer samma fysik; ny dödsorsak `försvar` | reproduktionen | **klart**, se nedan — en angripare av fem körningar dog av försvar; färre dödade i fyra frön |
| ~~0245~~ | knuffen är grunden och vapnet en förstärkning: verkan `1 + k·vapen`, k = 9 (förankrat), normerad så att fullt vapen dödar ett jämstort djur i ett anfall; gemensam `skada_per_anfall` | reproduktionen | **klart**, se nedan — inom bruset; förutsättning för strid mellan obeväpnade |
| ~~0246~~ | strid om betet: uthållighetskrig mellan betande grannar, vinnaren betar först; diande ungar strider inte, gränsen kapad vid kvarvarande skada, striden förkortad med jämbördigheten | reproduktionen | **klart**, se nedan — strider sker, storleken avgör, skadorna är stora, men förturen ger nästan inget |
| — | hungern påverkar inte striden: vinnaren är den hungrigare i 43–49 %, fast betets värde ingår i gränsen | reproduktionen | **öppen** — funnen i 0246 |
| — | förtur vid betet ger nästan inget: vinnare och förlorare betar lika mycket per kilo kropp; fläckarna tycks sällan vara uppätna när förloraren kommer fram | ekologin | **öppen** — contest verkar bara där betet är knappt, inte mätt var det är det |
| ~~0247~~ | minne och utmaning: den som minns en förlust viker utan strid, om den inte bedömer att den nu skulle vinna | reproduktionen | **klart**, se nedan — en fjärdedel av mötena avgörs utan strid; tre fjärdedelar är första möten |
| — | en rangordning byggd på minne av individer kräver att samma individer möts igen, men tre fjärdedelar av mötena är första möten: populationen byts snabbt och djuren rör sig mellan flockar | ekologin | **öppen** — stabila grupper eller statussignaler (rang utan individuell bekantskap) |
| ~~0248~~ | förloraren lämnar fläcken: både den som förlorar en strid och den som viker går bort från vinnaren med flyktens fart | ekologin | **klart**, se nedan — förloraren betar lika mycket eller mer per kilo; födan är inte knapp där djuren strider |
| — | födan är inte lokalt begränsande där och när djuren strider: förloraren som lämnar fläcken betar 3–33 % mer per kilo än vinnaren. Contest kan inte fördela en brist som inte finns på platsen; kraschen kommer ur annat, t.ex. global uttömning | ekologin | **öppen** — viktigaste fyndet för regleringen; mät var och när födan är knapp |
| ~~0249~~ | den uppenbart underlägsna underordnar sig direkt: vid ett första möte tar den inte strid som skulle förlora även med full insats | ekologin | **klart**, se nedan — 93–99 % av mötena utan strid; kvar strider jämbördiga |
| ~~0250~~ | tidssteget blir ett dygn, `dt = 1/30,436875` månad, i stället för 0,02 — ett arv från sekunderna | tiden | **klart**, se nedan — utfallet spretar mer, födslarna per djur och månad första året −25 %, körtiden −42 % |
| ~~0251~~ | spegeln mellan kropp och store vid födseln: ungen som krymps när moderns cell saknar kväve får sin massa skriven till store:n | invarianterna | **klart**, se nedan — brottet borta; bitidentisk på `liten6` och på `f6-256` frö 3 utöver brottet |
| ~~0252~~ | instrument: tidsbudgeten i skugga (`--budget-log`), storheterna med källor i `phenotype.py` | tiden | **klart**, se nedan — bitidentisk; med tuggan som en jämn matta kan faunan inte äta; aptiten är för stor; tuggan ska räknas mot plantorna |
| ~~0253~~ | `render_frame.py --scenario` tar tidssteget från scenariot; det låg kvar på CLI-standarden 0,02 sedan 0250 | verktygen | **klart**, se nedan — rökprovet orört, bildrutan räknas med dygnsticket |
| ~~0254~~ | budgetloggen stängs i `finally` runt körningen; med `--quiet` eller vid avbrott föll sista månaden bort | verktygen | **klart**, se nedan — bitidentisk; `--quiet` ger nu 14 rader i stället för 13 |
| ~~0255~~ | `VarldSpec.dt` importerar `world.DYGN` i stället för att upprepa talet 1/30,436875 | tiden | **klart**, se nedan — samma flyttal, bitidentisk |
| ~~0256~~ | den onåbara grenen `d_m[rows, j]` i budgetinstrumentet tas bort; `d_m` har alltid en rad | tiden | **klart**, se nedan — bitidentisk, även budgetloggens `foda` |
| ~~0257~~ | skada från ett annat djur, med tak, spegling och dödsorsak, samlas i `_tillfor_skada`; den stod tre gånger i striden och anfallet | striden | **klart**, se nedan — bitidentisk; dödsgrenarna för strid och försvar nås inte i någon körning efter 0250 och är provade direkt |
| ~~0258~~ | uppehållstiden i tarmen förankras i Müller m.fl. 2013, `22,8 · M^0,297` h (arter under 10 kg), i stället för `20 h · (M/2)^0,25`; jäsningstakten kalibreras om mot samma mål, 26 % jäst fiber vid 2 kg | kroppen | **klart**, se nedan — inom bruset; jäst andel vid 0,25 kg 16,3 → 15,1 %, oförändrad vid 2 kg |
| ~~0259~~ | instrument: aptiten ur tarmen i budgeten i skugga (`phenotype.tarmens_genomflode_kg`, Müllers ekv. 7) | budgeten | **klart**, se nedan — bitidentisk; tarmen binder alltid, aptiten 2,6–3,6 % av kroppen per dygn; vid bästa målet ryms färd och bete i ticken i 100 % månad 0–20 och i 48–100 % därefter |
| ~~—~~ | försök 0260: aptiten ur tarmen som dynamik (`onskat_intag_kg` = min(tarmens tak, energibehovet); `eat_rate` utgår) | budgeten | **tillbakadraget**, se nedan — alla djur i fem frön av fem svälter ihjäl inom 1,1 månad; diff i `runs/p260/0260-forsok.diff` |
| ~~0260~~ | bladen blir ett tillstånd: bladunderskottet `flora_leaf_deficit` per planta, ljuspasset läser `skott·(1−s) − D` i båda vägarna, invariant `0 ≤ D ≤ skott·(1−s)` | floran | **klart**, se nedan — bitidentisk; ingen skrivare än, betet sätter D i 0261 |
| ~~0261~~ | betet tar bladen: det ätbara är `skott·(1−s) − D` ovanför refugen, `D` växer med `uttag·s`, födan är labil; förnafall och död deponeras med den faktiska sammansättningen `s + D/m`; cellens födofält blir bladen och `flora_cell_structure` utgår | floran, betet | **klart**, se nedan — alla fem frön lever vid månad 150 (före: alla döda vid 93–132); smältbarheten 0,48 i median; kropparna krymper till 0,03–0,12 kg |
| ~~0262~~ | återväxten går till bladen: skottets tillskott byggs som blad så länge bladunderskottet finns, till kostnaden `(1 − ρ)·s·ΔN` mer näring per kilo; kärnan lämnar ut det underskott förnafallet tog | floran | **klart**, se nedan — fyra frön av fem lever vid månad 150; kropparna 0,15–0,38 kg mot 0,03–0,12; färre djur |
| ~~0263~~ | aptiten ur tarmen: `onskat_intag_kg` = min(tarmens genomflöde, energibehovet), `eat_rate` utgår (försök 0260 igen, nu med bladen som föda) | budgeten | **klart**, se nedan — aptiten 3,2–6 % av kroppen per dygn; grundarna dör ut tidigt i två frön, tre boomar och kraschar till 1–85 djur vid månad 150 |
| ~~0264~~ | `platsbild.py`: stillbilder av landskapet och floran från en vald kamera, från marken eller uppifrån — ett mätinstrument, `docs/bilden.md` | bilden | **klart**, se nedan — rent instrument, banan orörd; `f6-256` frö 1 vid månad 150 ser ut som ett glest buskland, inte en gräsmark |
| ~~0265~~ | Monteiths inkomst i skugga: absorberad PAR ur instrålningen (FAO-56, scenariots latitud) med modellens och Wrights bladyta, och florans tillväxt, som integraler i världsloggen | ljuset, steg 6.2 | **klart**, se nedan — bitidentisk; numpy- och numba-vägen ger samma skugga |
| ~~0266~~ | solskenskvoten och PAR ur läget i `klimat.py` (anpassning mot CRU CL 2.0, med årstid); skuggan läser dem | klimatet, steg 6.3 | **klart**, se nedan — bitidentisk utom skuggfälten; PAR vid 48°/k 0,55 = 2 043 MJ/m² och år |
| ~~0267~~ | ljuset ur instrålningen: cellen fångar `1 − exp(−kΛ)` av ε · PAR (ε = 2,4 g/MJ, Ruimy 1995), `light_input` utgår | ljuset, steg 6.3 | **klart**, se nedan — ljusbundna plantor 17 % → 0, produktionen +2–3 %, stående massa +3–5 %; näringen och vattnet binder |
| ~~0268~~ | specifik bladarea ur Wright 2004: 20 m²/kg i stället för 182 (`leaf_area_per_kg` 20 → 2,2) | floran, steg 6.4 | **klart**, se nedan — ljusfångsten 0,30 → 0,05, ljusbundna 0 → 6 %, produktionen orörd; groddplantorna klarar sig |
| ~~0269~~ | kvävet ur luften: 0,3 g N/m² och år (fixering + nedfall; Cleveland 1999, Galloway 2004) på varje cell som inte är hav; startförrådet skalat till jämvikten (faktor 11,9) | kvävet, geologin 7.9 | **klart**, se nedan — produktionen 25 → 62 g/m²·år, stående 47 → 122 g/m²; vattnet binder 65 %; fri näring 800 → 87 000 kg; startförrådet låg inte i jämvikt |
| ~~—~~ | mätning: egenskaper och bindning längs vatten- och ljusgradienten efter 0269 (`runs/gradient`) | floran | **klart** — vattnet delar bindningen (torrt: vatten 0,73, blött: näring 0,69) men inte egenskaperna (η² ≤ 0,006); beståndet glest (Λ 0,25), lägsta plantan får 93 % av den högstas ljus; `docs/vaxternas-livscykel.md` 10.5 |
| ~~—~~ | mätning: spridning mot gradientens skala och selektionsgradienter per vattenkvintil (`runs/selektion`) | floran | **klart** — spridning median 1 cell, p90 5; markvattnets autokorrelation 0,58 vid 1 cell; selektionen stark på storlek och fortplantning men ingen på rotandelen (|β| < 0,02) i någon kvintil; `docs/vaxternas-livscykel.md` 10.5 |
| ~~0270~~ | vattnet begränsar kolets inkomst: A = min(ljus, vatten / `water_per_kg`) till kropp och kolpool; transpirationen för fröets kol och vävnaden | floran, 10.6 steg 1 | **klart**, se nedan — rotandelen väljs nu (β 0,008 → 0,037), strukturandelen byter tecken längs vattnet (−0,076 torrt, +0,047 blött); produktionen 62 → 38 g/m²·år |
| ~~0271~~ | instrument för jämvikten: `jamvikt.py` sparar drivarna per cell (ljus, terräng, kväve, markvatten utan växter) och årsmedlet av cellernas tillstånd som träningsdata; `--jamvikt-ut` | starten, P1 | **klart**, se nedan — bitidentisk |
| ~~—~~ | mätning: första träningsdatan för jämvikten och anpassningen, `f6-256-utan-fauna` fem frön (`runs/p271`) | starten, P1 | **klart** — massan per cell är brus (0,02 mellan frön); väntevärdet följer markvattnet utan växter, B = 20,45·(W − 0,354)^0,41, inom 1 % i alla deciler; `docs/vaxternas-livscykel.md` 10.4 |
| ~~0272~~ | starten ur modellen för jämvikten: `flora.sadd: jamvikt` — plantor, förna och fri näring per cell dragna kring skattningen ur `jamvikt_parametrar.yaml` | starten, P1 | **klart**, se nedan — driften i massa 165 % → 49 %, plantor 480 % → 24 %, 4× snabbare; men körningen hamnar i ett annat tillstånd (struktur 0,58 mot 0,69, produktion 50 mot 38) |
| ~~0273~~ | `live_flora_plot.py`: följer florans utfall i flera världsloggar medan körningarna går (massa, produktion, struktur och rotandel, plantor, kväve, bindning; tid i år) | verktygen | **klart**, se nedan — läser bara loggarna |
| ~~0274~~ | loggarnas takt schemaläggs kumulativt: nästa post räknas från den förra schemalagda tiden, inte från posttiden | mätningen | **klart**, se nedan — banan orörd; intervallen 30/31 tick i stället för alltid 31 (1 mån) eller 92 (3 mån) |
| ~~—~~ | mätning: vattenbudgeten i dag (P2 steg 1), `f6-256-utan-fauna-jamvikt` 100 år (`runs/p2-budget`) | vattnet, P2 | **klart** — markavdunstningen tar 81 % av regnet, transpirationen 18 %, avrinningen 0,4 %; landskapet torkar ut när floran växer (sjöarna halveras, fårorna försvinner); `docs/geologin-och-vattnet.md` 7.1a |
| ~~0275~~ | vattnet i millimeter: nederbörd 551 mm/år ur CRU, markens kapacitet 150 mm (FAO-56), sjövolymer i mm mot terrängen i meter, priset som transpirationskvot 1 176 kg/kg | vattnet, P2 | **klart**, se nedan — produktionen 58 → 87 g/m²·år, vattenbundna 0,93 → 0,73; men avrinningen och fårorna försvann |
| ~~0276~~ | markavdunstningen ur ytskiktet: FAO-56 REW 9 och TEW 19 mm, bara från den bara marken (1 − bladens fångst) | vattnet, P3 steg 1 | **klart**, se nedan — med duggregn varje dag *sämre*: markavdunstning 71 → 92 % av regnet, produktion 87 → 27 g/m²·år; kräver regn i skurar (0277) |
| ~~0277~~ | regn i skurar: 134 regndagar per år (CRU `rd0`), dagens mängd medel / andel; vädret med eget frö | vattnet, P3 steg 1 | **klart**, se nedan — med 0276: produktion 27 → 39–45 g/m²·år (0275: 87), markavdunstning 92 → 85 %; år skiljer sig; floran gles tills priset rättas (P3 steg 2) |
| ~~0278~~ | avdunstningsbehovet ur klimatet: ET₀ ur FAO-56 Penman–Monteith (dygnsspannet anpassat mot CRU `dtr`), markens Kc_max 1,20, sjöarnas Kc 1,05 | vattnet, P3 steg 2a | **klart**, se nedan — mellanläge: floran nästan borta (produktion 2–6 g/m²·år) tills priset följer ET₀ (0279) |
| ~~0279~~ | vattnets pris ur avdunstningsbehovet: transpirationskvoten `ET₀ · 1000 / WP*`, WP* 17 g/m² (C3, FAO 66) | vattnet, P3 steg 2b | **klart**, se nedan — produktion 140–161 g/m²·år (0275: 87), vattenbundna 0,33–0,41, ljusbundna 0,17–0,19, rotandel 0,70 → 0,65; avrinningen tillbaka; produktionen fortfarande utan årstid (kolet saknar temperaturgrind, P6) |
| ~~0280~~ | temperaturens eftersläpning anpassad mot CRU: 0,83–0,96 mån i alla k-band (var 2,0 vid kusten och 1,0 i inlandet, ansatt); `lag = L0 + L1 k + L2 p + L3 k p` | klimatet | **klart**, se nedan — eftersläpningen 1,45 → 1,01 mån vid 48°; produktionen 140–161 → 105–125 g/m²·år, vattenbundna 0,33–0,41 → 0,45–0,51 |
| ~~0281~~ | kolförrådet och den bromsade inbyggnaden: förråd S ≤ 0,25 · m, inbyggnaden f(T) · min(S, näring, rum) med Peacocks kurva | floran, 10.7 | **avvisad**, se nedan — formen tar en andel av lager per tick och beror på dt; toppen i februari–april; patchen i runs/p281/patch.diff |
| ~~0282~~ | nederbördens årstid ur CRU: tolv månadsandelar (världens parameter, förval medianen för läget) i stället för `2^(ΔT/10)` | klimatet, H1 | **klart**, se nedan — produktion 104–125 → 195–198 g/m²·år, vattenbundna 0,45–0,51 → 0,07; markvattnets median 2–17 → 141–143 mm |
| ~~0283~~ | orografin som absolut gradient: 3,8 % per 100 m (Dura 2024) i stället för `1 + 0,6 · z/z_max` | klimatet, H2 | **klart**, se nedan — helheten oförändrad; den skalfria fuktgradienten (+60 % vid 53 m) borta |
| ~~0284~~ | avdunstningsbehovets indata ur CRU: luftfuktighet och vind (10 m → 2 m, FAO ekv. 47) per månad i stället för ångtrycket ur Tmin och 2 m/s | klimatet, H6 | **klart**, se nedan — ET₀ 865 → 849 mm/år; markavdunstningen −20 mm, till havet +23 mm |
| ~~0285~~ | transpirationen ur bladtäckningen: `Kcb · täckning · ET₀ · Ks` per cell (FAO-56 dubbla Kc), delad efter blad · skugga, oavsett tillväxt; ersätter uttaget 0,25/mån och transpirationen bunden till kolet | vattnet, H3 + H5 | **klart**, se nedan — transpiration 43–44 → 117–129 mm; produktionen får en vårtopp; rötterna förlorar sin roll för vattnet |
| ~~0286~~ | grundvattnet som linjärt magasin: perkolation över fältkapaciteten, `Q = κ G` med κ 0,08/dygn (Beck 2013); ersätter basflödet 0,25/mån ur rotzonen | vattnet, H4 | **klart**, se nedan — produktion 192–195 → 219–226 g/m²·år, kväve 14 → 23–24 g/m² |
| ~~0287~~ | florans takt som parameter: `flora_takt_dygn` (förval 1), florapassen var N:e dygn med N dygns tidssteg; fröns tak skalas | P8 steg 2 | **klart**, se nedan — bitidentisk vid 1; N = 7 2,6 gånger snabbare på liten6; förvalet avgörs av `runs/takt` |
| ~~0288~~ | florans takt: veckotakt som förval (`flora_takt_dygn = 7`) | P8 steg 2 | **klart**, se nedan — användarens beslut; 2,2 gånger snabbare, produktion −5 % och kväve −10 % mot dygnstakt; milstolpar med `--flora-takt 1` |
| ~~0289~~ | förnans och kadavrens kväve som egna fält (`detritus_n`, `carcass_n`); strukturens kväve fast per kg, det labila bär resten | P4 steg 1 | **klart**, se nedan — bokföring, bitidentisk på liten6 (400 och 3 000 tick) |
| ~~0290~~ | växtvävnadens labila kväve 2,0 % (Vergutz 2012) i stället för 3,3 % | P4 steg 2, H7 | **klart**, se nedan — produktion 209–211 → 257 g/m²·år, ovan jord +45 %, rotandel 0,63 → 0,55–0,57 |
| ~~0291~~ | kväveåtertagning vid bladens förnafall: 62,1 % av bladens labila kväve till reserven (Vergutz 2012), inte vid rötternas | P4 steg 2, H8 | **klart**, se nedan — produktion 257 → 264–265 g/m²·år |
| ~~0292~~ | nedbrytningens klimat: förnans takt gånger f(T) (Lloyd & Taylor) och f(W) (Bauer, i Sierra 2015) | P4 steg 3, H9 delvis | **klart**, se nedan — förna 1 413 → 2 200 g/m², fritt kväve 10,6–11,1 → 9,4, produktion 264 → 234–237 g/m²·år |
| ~~0293~~ | kolets inkomst och respirationen ur MOD17: GPP = 0,86 g C/MJ · f(TMIN) · f(VPD), underhållsrespiration för blad och fina rötter med Q10, NPP = 0,8 · (GPP − Rm) | floran, H12 | **klart**, se nedan — produktionen får facits årstid (387/175/126/57 per kvartal från vårdagjämningen); produktion 234–237 → 171–186, ovan jord oförändrad, rotandel 0,57 → 0,45, ljusbundna 0,18 → 0,52 |
| ~~0294~~ | svälten: när respirationen överstiger bruttoproduktionen betalas underskottet med vävnad, och vävnadens kväve går till reserven | floran, H12/H14 | **klart**, se nedan — liten verkan i medel (produktion 176–181); vägen för att avveckla `ESTABLISH_CROWD` och livslängden som klocka |
| ~~0295~~ | röterisken ersätter livslängden som klocka: konstant risk 0,5 % per år för ved (Lines 2010), skalad med vävnadens nedbrytbarhet och förnans klimat | floran, H14 steg 2 | **klart**, se nedan — produktion 176–181 → 231–233, bladarealindex 1,0 → 1,85, döden från ålder till svält; spridningen blev dyrare (31 → 67 ms/tick) |
| ~~0296~~ | skalmätningen för bilden (P9 A1): bildrutan, kopian och packningen vid 256² och 1024²; scenarier `f6-1024-` och `f6-2048-utan-fauna-jamvikt`, `bildmatning.py` | bilden, P9 | **klart** för 256² och 1024², se nedan — rutan är 2–3 % av ticken; ticken kostar 3,6 gånger mer per cell vid 1024²; 2048² stoppas av en cykel i avrinningsnätet |
| ~~0297~~ | protokoll 10: djurens organism-id i bildrutan och höjden i 16 bitar | bilden, P9 A2 | **klart**, se nedan — bitprov noll skillnad; höjdfelet 0,1 mm mot 2,8 cm i liten6 |
| ~~0298~~ | plantans geometri (höjd, krona, bladandel, täckning) flyttas från `platsbild.py` till `viewframe.py` med en ägare | bilden, P9 A3 | **klart**, se nedan — stillbilden byte för byte lika, bitprov noll skillnad |
| ~~0299~~ | bildrutan packas i serverns egen packartråd i stället för i simuleringens | bilden, P9 A4 | **klart**, se nedan — 256²: 51,1 mot 51,9 ms/tick; 1024²: inte mätbart; bitprov noll skillnad |
| ~~0300~~ | jämviktssådden som arrayer: slumptalen i samma ordning, fenotypen och slotarna i block | skalan, P8 | **klart**, se nedan — store, slumptal och id bit för bit lika vid 256² och 1024²; uppstarten 9,2 → 2,2 s och 120 → 48 s |
| ~~0301~~ | jämviktsskattningens värld kopierar terrängen och dräneringsnätet ur simuleringens värld i stället för att generera om dem | skalan, P8 | **klart**, se nedan — bit för bit samma drivare och store; uppstarten vid 1024² 36,7 → 28,0 s |
| ~~0302~~ | `ViewFrame.tick` var alltid 0: populationen får en läsbar `tick` | bilden | **klart**, se nedan — rutan bär ticken; bitprov noll skillnad |
| ~~0303~~ | protokoll 11: cellfälten i rutor om 64×64 celler med nivåer och versioner; bildrutan utan cellfält; pygame-klienten flyttad till rutorna | bilden, P9 A5 | **klart**, se nedan — nivå 0 bit för bit som protokoll 10; 1024²: bildrutan 0,8 ms mot 58, en kamera 0,20 MB; bitprov noll skillnad |
| ~~0304~~ | protokoll 12: WebSocket och sidans filer på samma port, buffertar på 8-byte-gränser, självtestets kontrollsummor; första webbsidan och `webbprov.py` | bilden, P9 A6 | **klart**, se nedan — sidan i Firefox: avkodning OK och samma HUD-tal som pygame; bitprov noll skillnad |
| ~~0305~~ | klientens skelett: three.js r187 i repot, scen, förstapersonskamera, HUD med konventioner | bilden, P9 B1 | **klart**, se nedan — sidan ritar i Firefox, kameran rör sig, självtestet OK |
| ~~0306~~ | protokoll 13: solens deklination, solnedgångsvinkel och dygnets strålning i bildrutan, ur `klimat.py` | bilden, P9 A7 | **klart**, se nedan — strålningen tal för tal som förut; bitprov noll skillnad på två scenarier |
| ~~0307~~ | terrängen i webbläsaren: höjdkartan som textur, nio nivåer kring kameran, solen ur bildrutan | bilden, P9 B2 | **klart**, se nedan — inga hål vid horisonten och ingen söm vid torusranden; att kasta pixlar falsifierat |
| ~~0308~~ | protokoll 14: vattenytans höjd per cell i rutorna, för vattnet i webbläsaren | bilden, P9 B3 | **klart**, se nedan — ytan i stället för djupet: 6 kB per tick i stället för 34 kB i demovärlden; bitprov noll skillnad |
| ~~0309~~ | vattnet i webbläsaren: ytan på vattnets egen nivå, stranden där terrängen möter den, botten genom vattnet, Fresnel | bilden, P9 B3 | **klart**, se nedan — havets stränder mjuka; bilden visade två fel i modellens vatten (nedan) |
| ~~0310~~ | himlen och luften i webbläsaren: Hillaires atmosfär, sikt 30 km, luftperspektiv per pixel, automatisk exponering, ACES | bilden, P9 B4 | **klart**, se nedan — kontrasten på 1, 2 och 5 km inom 0,7 % av Koschmieder |
| ~~0311~~ | protokoll 15: djurets våta massa i kg i bildrutan, för kroppens storlek i webbläsaren | bilden, P9 B5 | **klart**, se nedan — samma tal som `Body.M_wet`; bitprov noll skillnad |
| ~~0312~~ | djuren i webbläsaren: ellipsoider efter massan, uppspelade på en klocka i tick och interpolerade per id | bilden, P9 B5 | **klart**, se nedan — största steget 19 m per bild mot rutornas 229 m; att spela upp efter ankomsttid falsifierat |
| ~~0313~~ | sjönivåns restvolym räknas om från mm till längdenheter innan den läggs till höjden (fel sedan 0275, funnet med bilden i 0309) | vattnet, P2 | **klart**, se nedan — sjöarnas medeldjup 70 m → 8 cm, ingen sjö över brädden; i `f6-256` överlever faunan tio år (4 876 djur) i stället för att dö ut inom fem |
| ~~0314~~ | fåratröskeln räknas ur årets medelnederbörd, inte dagens regn (fel sedan regnet föll i skurar, 0277) | vattnet, P2 | **klart**, se nedan — största fårandelen av landet 100 % → 18 %; småceller med under 20 celler uppströms 53 % → 2 % av fårorna |
| ~~0315~~ | närbandets plantor i bildrutan: id, plats, höjd, krona, bladandel och struktur per planta i en cirkel kring kameran (protokoll 16) | bilden, P9 C1 | **klart**, se nedan — bitprov noll skillnad; raderna lika stillbildens geometri utan avvikelse; 13 425 plantor inom 300 m, 221 kB per bildruta, 2 ms |
| ~~0316~~ | `_Client.__slots__` saknade `nara`, så varje anslutning föll vid handskakningen efter 0315 | bilden, P9 C1 | **klart**, se nedan — följdrättelse; sidan ansluter och självtestet är OK |
| ~~0317~~ | närbandet i webbläsaren: varje planta inom 300 m som instans, kronan ur höjd och kronradie, stam vid hög struktur, färg ur bladandel | bilden, P9 C1 | **klart**, se nedan — 6 000–15 000 plantor; ombyggnaden 0,9 ms per bildruta vid 6 077; bildtakten på arbetsstationen inte mätt |
| ~~0318~~ | mellanbandets plantor i rutor: rutgruppen `plantor` med eget blockformat, begärd med `plantrutor`, ny bild högst var 4:e sekund (protokoll 17) | bilden, P9 C4 | **klart**, se nedan — hela 256²-världen 235 897 plantor i 2,0 MB; platsfel under 6 mm; 21 ms per bild i simuleringens tråd; bitprov noll skillnad |
| ~~0319~~ | plantans ton ur id i båda banden (protokoll 18), så att samma planta får samma färg och form nära och på avstånd | bilden, P9 C4 | **klart**, se nedan — 1 byte per planta; bitprov noll skillnad; självtestet OK |
| ~~0320~~ | mellanbandet i webbläsaren: varje planta till 1,5 km med färre trianglar, tuvan som ny form, dithering mellan banden | bilden, P9 C4 | **klart**, se nedan — 440 000–460 000 plantor; ombyggnaden 2 ms, uppackningen i kö högst 4 ms per bild; bildtakten på arbetsstationen inte mätt |
| ~~0321~~ | Koschmieder-provet i sidan döljer allt utom himlen; sedan 0320 skymde plantorna tavlorna och kontrasten blev 0 | bilden, P9 B4 | **klart**, se nedan — 0,8776–0,8778 på 1 km och 0,7753–0,7755 på 2 km mot 0,8777 och 0,7704 |
| ~~0322~~ | världen ritas en gång: bortom halva världens minsta utsträckning ersätts ytan av himlen vid horisonten, så att torusen inte upprepar sig från höjden; ett klot övervägt och förkastat | bilden, P9 | **klart**, se nedan — gränsen 1,19 km vid 256²; Koschmieder oförändrat; bilder före och efter |
| ~~0323~~ | `Grid` med spökring: den öppna regionen som alternativ till torusen, randcellerna i grannmatrisen men utan egna rader, `-1` för det som ligger utanför regionen | världen, P10 | **klart**, se nedan — torusen bit för bit oförändrad; invarianten prövar båda |
| ~~0324~~ | terrängen som fält över planet på den öppna regionen: fria vågvektorer, bandet i längdenheter, absolut havsnivå, formerna i fältets koordinater, höjd också för randcellerna | geologin, P10 | **klart**, se nedan — tre fönster bit för bit lika med 1024²-fönstret; torusens höjd oförändrad; `lambda_max` mätt 1,9–20 km |
| ~~0325~~ | avrinningsnätet får en cykel vid 2048² (`f6-2048-utan-fauna-jamvikt` frö 1): en cell en float32-ULP under sjöns bräddnivå är inte sjö (`LAKE_EPS` 1e-6), floden leder genom den ut ur sjön och in igen, och utloppet väljs på den | geologin, P8 | **klart**, se nedan — ett utlopp vars väg leder tillbaka in i sjön underkänns; nätet byggs vid 2048², alla mindre nät bit för bit oförändrade |
| ~~0326~~ | avrinningen och vattnet på den öppna regionen: floden startar i randen, mynningar för det som rinner ut, havet hänger ihop med randen, bokföringen av vatten och näring över randen; `varld.rand` i scenariot | geologin, P10 | **klart**, se nedan — torusen oförändrad; randen dränerar bassänger, så sjöarna beror på fönstret (15 % mot 50 % i samma celler) |
| ~~0327~~ | omlandets avrinning: prioritetsfloden över ett större fönster i samma fält ger randcellerna deras bräddhöjd och regionen dess hav | geologin, P10 3b | **klart**, se nedan — samma celler ger samma sjöar i två fönster; fältet fylls till halva ytan sjö och har inget hav |
| ~~0328~~ | topografins statistik ur Copernicus: analysskriptet `topografi_analys.py` och rapporten; fyra typlandskap, sextio slumpvisa rutor och modellens fält | geologin 2.2, P10 3c | **klart**, se nedan — H 0,66 håller; spektrumet fortsätter förbi 5 km; modellens knäck är omvänd; sänkor 3,8 % mot modellens 35 % |
| ~~0329~~ | terrängen som fält på klotet: vågvektorer i rummet, regionen i tangentplanet vid sin position, spektrumet ur 0328 och normering i bandet 200 m – 1 km | geologin 2.2, P10 3c | **klart**, se nedan — spektrum och relief som landskapets median; sänkorna 32 % som väntat |
| ~~0330~~ | skorpan: ett långvågigt fält på klotet avbildat på jordens hypsografiska kurva ur ETOPO 2022 | geologin 2.2, P10 3c | **klart**, se nedan — 28,6 % land; sänkorna fortfarande 20–33 % mot 3,8 % |
| ~~0331~~ | erosionsförsöket: strömkraftslagen med fältet som lyftning ger landskapets sänkor, relief och spektrum | geologin 2.2, P11 | **mätt**, se nedan — inte byggt; 3c pausad som P11 |
| ~~0332~~ | näringens diffusion på den öppna regionen: nollgradient mot randen | varldens-skala 5.3, P10 steg 4 | **klart**, se nedan |
| ~~0333~~ | floran vid randen: rotanspråk och frön speglas; populationen tar den öppna regionen utan fauna | varldens-skala 5.3, P10 steg 5 | **klart**, se nedan |
| ~~0334~~ | fröspeglingen speglar cellen och inte punkten: radernas förskjutning gav 1,14 och 0,71 frön per moder vid sidokanterna | varldens-skala 5.3, P10 steg 5 | **klart**, se nedan |
| ~~0335~~ | faunan vid randen: utvandringen och synen bortom randen | varldens-skala 5.3, P10 steg 6 | **klart**, se nedan — utan invandring töms 64² på 50 tick |
| ~~0336~~ | faunan vid randen: invandringen som Poissonprocess i utvandringens glidande medeltakt | varldens-skala 5.3, P10 steg 6 | **klart**, se nedan — `oppen6` håller 40–68 djur |
| ~~0337~~ | bilden på den öppna regionen: omlandet bortom randen, kanten tonad, randen som svag linje (protokoll 19) | bilden 11.3, P10 steg 7 | **klart**, se nedan — självtestet OK på öppen region och torus |
| ~~0338~~ | `Agent._perform_feeding` returnerar tio värden även i den tidiga returen (`allow_eat <= 0,20`) | kroppen | **klart**, se nedan — bitidentiskt på `liten6`; `oppen6` går 3 000 tick |
| ~~0339~~ | den öppna regionen är en sexhörning: raka sidor i gittrets radriktningar, glidspegling, bildens ruta | varldens-skala 5.3 punkt 1b, bilden 11.3, P10 | **klart**, se nedan — sidorna 0,97–1,03, hörncellerna 0,92; torusen bitidentisk |
| ~~0340~~ | `oppen6` och `oppen6-utan-fauna` startar ur jämviktsmodellen i stället för `liten6`:s sådd, som gav 108 plantor per cell och 1,5 kg/m² | scenarierna, P10 | **klart**, se nedan — 16 000 plantor vid start, 26 000 efter fyra år; faunan 40 → 20 som förut; jämviktsmodellen utanför sin träning vid 30° N |
| ~~0341~~ | höjden i meter ur stjälkens mekanik i `phenotype.stjalk_hojd` (Greenhill, Niklas 1995:s styvhet ur `s`); bilden läser den i stället för Niklas & Enquist | floran 10.11a, bilden 3 | **klart**, se nedan — bitidentiskt på `liten6`; medianhöjden i f6-256 0,90 m (förut 2,22) |
| ~~0342~~ | ljuset delas i skikt efter höjden i meter (Beer i bladarean ovanför, bladen från marken till toppen) i stället för den relativa rangen med `light_height_ref` | floran 3.6, P6 punkt 5 | **klart**, se nedan — 50 år, två frön: stående massa +11 %, medianplantan 1,0 → 2,8 kg; strukturen hänger fortfarande inte ihop med storleken (0,05–0,06) |
| ~~0343~~ | säkerhetsfaktorn i stjälkens höjd blir 1 (den mekaniska gränsen i en värld med bara tyngdkraft); faktorn 4 stod för laster modellen saknar, framför allt vinden | floran 10.11c, P6 punkt 5 | **klart**, se nedan — 50 år, två frön: dynamiken oförändrad (frö 2 bitidentiskt med 0342), eftersom ljuset i skikt bara beror på höjdernas förhållanden; plantorna 2,8 gånger högre i bilden |
| ~~0344~~ | skottets höjd blir ett ärftligt drag (`_T_SKOTT_HOJD`), och florans strukturandel följer av den: skottet är en stjälk som bär sina blad och nerver (Givnish 1982 bilaga A), med skottets storlek som Givnishs optimum; plantan växer genom fler skott, inte genom att bli högre | floran 10.11b–c, P6 punkt 5 | **klart**, se nedan — 50 år, två frön: höjden lossnar från massan (korrelation 0,98 → 0,18), höjd p50 1,26 → 0,58 m, 15 % av plantorna under 0,3 m; massan +27 %; strukturandelen stiger fortfarande (0,57 → 0,61), ingen jämvikt |
| ~~0345~~ | plantans antal skott på tråden (protokoll 21), så att bilden kan rita plantan som de skott den består av | bilden, P9 | **klart**, se nedan — median 42–46 skott, 95:e percentilen 2 300–2 500 i `oppen6`; bitprov noll skillnad |
| ~~0346~~ | plantan ritas som sina skott: en fläck av element med modellens höjd och antal skott över den täckta ytan, strån eller stjälkar med blad efter styvheten | bilden, P9 | **klart**, se nedan — 3,2–4,0 miljoner trianglar per bild mot 8,9 med en nivå; självtestet OK; bildtakten inte mätt |
| ~~0347~~ | plantorna i bitar med gränssfärer, så att bitar utanför synfältet inte ritas; bildens kostnad mätt på båda grafikkorten | bilden, P9 | **klart**, se nedan — 35–45 % färre trianglar, samma bild; 1,3–1,8 ms per bild på RTX 5060 Ti, 28 ms på AMD (bildpunkterna) |
| ~~0348~~ | HUD:ens konvention för floran sade 3 element bortom 300 m; detaljnivån slutar vid 60 m sedan 0346 | bilden, P9 | **klart**, se nedan |
| ~~0349~~ | bildtiden, JavaScript-tiden och grafikkortet i HUD:en, så att användaren ser vilket kort sidan ritar på | bilden, P9 | **klart**, se nedan — AMD 25,6 ms, RTX 5060 Ti 16,7 ms (60 Hz) |
| ~~0350~~ | skottets bladyta och stjälkens diameter på tråden (protokoll 22), så att bilden kan rita varje skott i sin storlek | bilden, P9 | **klart**, se nedan — bladyta 79/268/1 541 cm², diameter 1,2/2,3/6,0 mm (p5/p50/p95) i `oppen6`; bitprov noll skillnad |
| ~~0351~~ | varje skott ritas i sin storlek: stjälk med modellens diameter och blad med modellens yta, omväxlande i två rader eller i spiral efter styvheten; upp till 128 skott per planta nära | bilden, P9 | **klart**, se nedan — 1,4–1,7 ms per bild på RTX 5060 Ti; bara 3–18 % av bladytan ritas, marken syns bar |
| ~~0352~~ | marken bär täckningens gröna ton även där plantorna ritas en och en; de ritade skotten är ett stickprov | bilden, P9 | **klart**, se nedan — landskapet grönt där cellerna är slutna |
| ~~0353~~ | taken för ritade skott per planta höjs: 1 024, 256, 64, 16 och 4 efter avståndet | bilden, P9 | **klart**, se nedan — 79–83 % av bladytan ritas inom 12 m och 55–58 % till 40 m; 1,8–2,4 ms per bild på RTX 5060 Ti, 60 bilder/s |
| ~~0354~~ | terrängens egen skugga: en skuggtextur ur höjdkartan på grafikkortet, läst av ljusfunktionen som alla ytor delar (C5, första delen) | bilden, P9 | **klart**, se nedan — 1,0 ms per omräkning på RTX 5060 Ti, 18,6 ms på AMD; 9,5 % i skugga vid 3,8° sol |
| ~~0355~~ | plantornas skuggor: en skuggkarta från solen ±50 m kring kameran, där närbandets nivåer till 120 m ritas in; alla ytor läser den | bilden, P9 | **klart**, se nedan — skuggpasset 1,6 ms på RTX 5060 Ti, 12,5 ms på AMD; bildtakten på AMD 12/s |
| ~~0356~~ | kronskiktet per cell på tråden: Λ och bladviktad medelhöjd i florans rutor (C2, protokoll 23) | bilden, P9 | **klart**, se nedan — 1,5 ms per bildruta i `oppen6`; Λ median 0,39, höjd median 0,50 m; bitprov noll skillnad |
| ~~0357~~ | kronskiktets höjd: marken lyfts bortom 15 m mot cellens bladhöjd gånger täckningen (C3, första delen) | bilden, P9 | **klart**, se nedan — lyftet 0,27 m i medel, högst 0,82 m; synligt men litet i en gles värld; kostnaden inom bruset |
| ~~0358~~ | kronornas form och färg per cell på tråden: ytviktad kronradie, struktur och bladandel (C3, protokoll 24) | bilden, P9 | **klart**, se nedan — 1,8 ms per anrop; kronorna är platta, höjd/diameter median 0,2; bitprov noll skillnad |
| ~~0359~~ | kronskiktets ljus: Li & Strahlers fyra andelar, och kronskiktet bär den bladyta som inte ritas, i stället för anspråkets gröna ton | bilden, P9 | **klart**, se nedan — hotspot och täckning enligt modellen; albedoprovet inte avgjort; kostnaden inom bruset |
| ~~0360~~ | cellnätet: ett svagt nät längs cellgränserna på terrängen, på och av med N | bilden, P9 | **klart**, se nedan |
| ~~0361~~ | stående döda: skottets förnafall står kvar på plantan och faller till förnan med 0,1 per månad | floran | **klart**, se nedan — levande flora oförändrad utan fauna på fem år; 8 700 kg stående döda, 28 % av det stående skottet; förnan −2,4 % |
| ~~0362~~ | de stående döda på tråden: plantan som sitt stående skott, de dödas andel per planta och deras bladarealindex per cell (protokoll 25) | bilden, P9 | **klart**, se nedan — de döda är 22 % av plantans bladyta i median; bitprov noll skillnad |
| ~~0363~~ | de stående döda i bilden: döda blad i halmens färg efter sin andel, betade blad kortare men inte bruna, kronskiktet stående | bilden, P9 | **klart**, se nedan |
| ~~0364~~ | kroppens delar på tråden: mager massa, reserv, ram, foster, askandel och moderns id per djur (protokoll 26) | bilden, P9 | **klart**, se nedan. Bitprov noll skillnad; dräktighet och diande unge prövade med satta tillstånd, eftersom de korta körningarna inte gav några |
| ~~0365~~ | kroppen i klienten: djuret ritat ur sina delar efter förlagan, trav efter sträckan, huvudet nere vid födosök, ungen vid modern, skugga i plantornas skuggkarta | bilden, P9 | **klart**, se nedan — självtest OK; 4,3 ms JavaScript per bildruta mot 0,8 på HEAD med 680 djur |
| ~~0366~~ | markörerna över djuren: en lodrät linje med id och massa över varje djur, ovanpå allt, på och av med M (D5) | bilden, P9 | **klart**, se nedan — 0,26 ms per bildruta för 35 synliga djur |
| ~~0367~~ | torusens scenarier arkiverade i `scenarios/arkiv/`, rökprovet flyttat från `liten6` till `oppen6` | scenarierna, P10 | **klart**, se nedan — rökprovet på `oppen6` 9 s, invariantsviten godkänd |
| ~~0368~~ | urvalet för provkörning på den öppna regionen: `oppen6-256`, `oppen6-256-utan-fauna` och `oppen6-1024-utan-fauna`, kring samma punkt som `oppen6` | scenarierna, P10 | **klart**, se nedan — alla startar med invariantsviten godkänd; faunan i `oppen6-256` 80 → 7 på 400 tick |
| ~~0369~~ | grundarnas reserv ur kroppen: en andel av det egna reservtaket, fördelad efter den egna `fast_frac`, i stället för fasta `E0` klämt mot förvalstaket | faunan, P5 | **klart**, se nedan — `oppen6-256`: grundarna svälter efter 19 tick i stället för 8, 17 djur efter 400 tick i stället för 7 |
| ~~0370~~ | grundarnas kost ur scenariot: `fauna.kost: vaxtatare` drar `diet` under gränsen där växtföda lönar sig bäst; `oppen6` och `oppen6-256` får den | faunan, scenarierna, P5 | **klart**, se nedan — `oppen6-256`: 1 av 80 grundare svalt på 400 tick (33 efter 0369), beståndet 80 → 71; stänger den öppna raden om grundarnas svält |
| ~~0371~~ | omlandets randband: invandringen är ett flöde ur ett band utanför randen med eget tillstånd, i stället för en spegel av utvandrarna; randen sluten, bandet dras mot landskapets täthet (årsmedel), kurs inåt | varldens-skala 5.3, P10 | **klart**, se nedan — invandrarna som går ut inom en tick 53 % → 15 %, omsättningen en tredjedel; stänger den öppna raden om studsandet |
| ~~0372~~ | grundare och invandrare sätts in utan avsvalning: ingen unge följer med, och den som inte bär får aldrig avsvalning av en parning | faunan, P5 | **klart**, se nedan — `oppen6-256` födslar 3 → 18 och 13 → 86 (frö 1–2); stänger den öppna raden om insättningens avsvalning |
| ~~0373~~ | flockens minne: var kamraten senast sågs, och den som inte ser någon går dit | rörelsen, P5 | **klart**, se nedan — par kvar inom 50 m efter tio tick 0,54 → 0,60, födslar 173 → 179 (frö 1–4), inom spridningen |
| ~~—~~ | försök: socialt födosök, födosökets och värmens bäring blandad med flockens termer efter behovets styrka | rörelsen, P5 | **falsifierat** 4 december, se nedan — sammanhållningen 0,60 → 0,52 och födslarna 179 → 164 ovanpå 0373; inte byggt |
| ~~0374~~ | tidsbudgetens mål för födan: cellen inom synvidden där färd plus bete tar kortast tid; den egna cellen bäst ger att djuret står kvar och betar | rörelsen, P5 | **klart**, se nedan — förflyttningen 37–45 → 7–32 m per tick, medelbeståndet 166 → 220 (frö 1–4), `oppen6` 40 → 39 med 81 födslar |
| ~~0375~~ | sikten skyms: siktlinjen dämpas av bladen över ögonhöjden som ljuset dämpas, och terrängen stänger den; den som inte ser någon artfrände spanar från högre höjd | perceptionen, P5 | **klart**, se nedan — artfrände i sikte 24–61 → 6–25 %, födslarna 187 → 100 (frö 1–4); kontaktkanalen ska ge kontakten tillbaka |
| ~~0376~~ | kontaktropet: den sällskapliga som inte ser någon artfrände ropar med sannolikheten `soc_bias`, och den som hör söker sig dit; nivån och dämpningen ur Green 2020 | perceptionen, P5 | **klart**, se nedan — 8–20 % av ropen hörs, medelbeståndet 156 → 192, födslarna 100 → 98 (frö 1–4) |
| ~~—~~ | pingtakten (var 3–10 tick, satt när en tick var 14,6 timmar) som förklaring till att djuren är utspridda: syn varje tick ger samma bestånd, födslar och sammanhållning inom frönas spridning | perceptionen, P5 | **falsifierat** 4 december, se nedan |
| ~~0377~~ | takterna som ram: en takt räknas i dygn och översätts till tick; världen tar sitt tidssteg som argument och florans takt räknas i dygn | världen, P5 | **klart**, se nedan — bitlikt vid dygnstick (`oppen6` 400 tick, `oppen6-256` 60 tick) |
| ~~0378~~ | pingschemat och dödräkningens minne räknas i dygn i stället för i tick (`AgentParams.tick_av`) | perceptionen, P5 | **klart**, se nedan — bitlikt vid dygnstick |
| ~~0379~~ | flockens affinitet i tid: växer mot 1 med 7,6 dygn medan kamraten ses, avtar med 19 dygn medan den inte ses, i stället för +0,25 per observation och ×0,90 per synrunda | rörelsen, P5 | **klart**, se nedan — par kvar inom 50 m efter tio tick 0,41 → 0,47, födslarna 98 → 116 (frö 1–4) |
| ~~—~~ | mätning: sällskapsbehovet (Matthews & Tye 2019) drar inte de ensamma till flocken; separationszonen, 0,35 av synvidden (25–42 m), binder | rörelsen, P5 | **klart**, se nedan — inte infört; patchen i `patches/` |
| ~~0380~~ | höftens höjd ur Pontzer 2007, `0,104 · M^0,472` m, i stället för λ/2; benet står böjt, halsen och ögat lägre | anatomin, P5 | **klart**, se nedan — ögat 0,26 → 0,19 m vid 2 kg; artfrände i sikte 19 → 13 %, födslarna 116 → 85 (frö 1–4) |
| ~~0381~~ | separationen är en kollisionsgräns: en bållängd i stället för 0,35 av synvidden (25–42 m) | rörelsen, P5 | **klart**, se nedan — par kvar inom 50 m efter tio tick 0,31 → 0,54, födslarna 85 → 87 (frö 1–4) |
| ~~—~~ | separationszonen var 0,35 av synvidden, 25–42 m, utan källa: hälften av flockens förlorade beslut skedde innanför den | rörelsen, P5 | **klart** i 0381 |
| ~~0382~~ | sällskapsbehovet som eget anspråk: kontakten är affiniteten till dem djuret ser eller hör, underskottet driver behovet med ett dygns tidskonstant, och anspråket `sällskap` siktar mot kamraterna | rörelsen, P5 | **klart**, se nedan — födslarna 87 → 125 och närmaste granne närmare (frö 1–4); `oppen6` frö 1 dör ut |
| ~~0383~~ | kontaktropet som takt i tid: `soc_bias` rop per dygn, sannolikheten `1 − exp(−takt · Δt)` sedan förra synrundan i stället för `soc_bias` per synrunda | takterna, P5 punkt 5 (c) | **klart**, se nedan — inom bruset; `oppen6` frö 1 lever igen |
| ~~0384~~ | siktdragningen som fast tal per siktlinje: ögats plats på 1 m och målet bestämmer talet, i stället för en ny dragning per synrunda och per tick för budgetmålet | takterna, P5 punkt 5 (c) | **klart**, se nedan — födslarna inom bruset, sammanhållningen bättre; tal per cellpar falsifierat (födslarna −21 %) |
| ~~0385~~ | florapasset delat i ett inkomstpass och ett tillväxtpass med ett kolförråd emellan (`flora_kol`, tak 0,20 · m, BASGRA och Martínez-Vilalta 2016); båda i veckotakt som förval | takterna, P5 punkt 5 (d) | **klart**, se nedan — produktionen +25 % i alla tre frön, kvävet oförändrat |
| ~~0386~~ | skottets höjd utan numbas `np.interp` för ett tal, som allokerade per anrop: `_interp1` med samma aritmetik | prestanda, P5 punkt 5 (d) | **klart**, se nedan — bitlikt; inkomstkärnan 67 → 39 ms per tick i dygnstakt |
| ~~—~~ | mätning: timticken mot dygnsticken, `oppen6` frö 1–4, 150 dygn | takterna, P5 punkt 5 (e) | **klart**, se nedan — 21 gånger dyrare per dygn; kroppen och intaget tidsstegsoberoende; beståndet +60 % genom att färre lämnar regionen |
| ~~0387~~ | cellen för en punkt i regionen utan speglingens arrayväg: speglingen är identiteten där, och en punkt räknas i ren Python | prestanda, P5 punkt 5 (e) | **klart**, se nedan — bitlikt; 498 → 425 µs per djur och tick vid timtick |
| ~~0388~~ | speglingen över randen element för element i ren Python för högst 64 punkter, i stället för numpys väg per varv | prestanda, P5 punkt 5 (e) | **klart**, se nedan — bitlikt; med 0387 388 → 290 µs per djur och tick vid timtick |
| ~~0389~~ | fröregnets celler speglar bara fröna utanför regionen, samma räkning som 0387 | prestanda, P8 | **klart**, se nedan — bitlikt; spridningen 114 → 47 ms per tick, hela ticken 144 → 69 i `oppen6-256-utan-fauna` |
| ~~0390~~ | invandring i grupp: mallen och dess flock, där varje kamrat följer med med sannolikheten lika med affiniteten, vid samma randcell med samma kurs och med relationerna kopierade | randen, P5 punkt 7 | **klart**, se nedan — födslarna och beståndet inom frönas brus, sammanhållningen något bättre |
| ~~—~~ | prestanda: fröregnets cellslag i en numbakärna (samma flyttal, bitlikt) — profilen under last gav 2 av spridningens 9 sekunder | prestanda, P8 | **falsifierat** 5 december, se nedan — 37,0 → 36,5 ms per tick, inom bruset; inte infört |
| ~~0391~~ | sömnen: lugn från solnedgången, sömn de sista `somn_h_per_dygn` timmarna före soluppgången; bara flykt, nedkylning och svält väcker; inget rop, ingen parning | takterna, P5 punkt 5 (e) | **klart**, se nedan — bitlik vid dygnstick; med timtick intaget −34 %, födslarna 509 → 39: tarmens fyllnad saknas |
| ~~0392~~ | tarmens fyllnad som tillstånd (form A): tömning med den effektiva uppehållstiden varje tick, också under sömnen, och intagets tak är det lediga utrymmet; smältningen kvar vid intaget | kroppen, P5 punkt 5 (e) | **klart**, se nedan — bitlik vid dygnstick; med timtick och sömn intaget per kilo återställt, födslarna 39 → 436 |
| ~~0393~~ | sömnen ur tvåprocessmodellen: sömntrycket stiger vaket och klingar av i sömnen (mus–människa-allometri), tröskeln kalibrerad mot `somn_h_per_dygn`, natten sänker tröskeln och gryningen väcker | takterna, P5 punkt 5 (e) | **klart**, se nedan — bitlik vid dygnstick; insomningen sprids 19–22, populationen inom bruset |
| ~~0394~~ | sömnen: musens massa 0,029 kg ur Franken 2001 (Methods), inte antagen 0,025 kg | takterna, P5 punkt 5 (e) | **klart**, se nedan — tidskonstanterna ändras omkring 1 %, utfallet med timtick identiskt i åtta frön |
| ~~0395~~ | prestanda: budgetens mål räknar bladtätheten bara i cellerna inom de betandes synvidd, inte för hela floran varje tick | takterna, P5 punkt 5 (e) | **klart**, se nedan — bitlik vid dygnstick och timtick; `oppen6-256` med timtick 72 → 49 ms per dygn i passet |
| ~~0396~~ | prestanda: vägkostnaden i en numbakärna (`fauna_karnor.kostnad_vag_kernel`), samma uttryck prov för prov | takterna, P5 punkt 5 (e) | **klart**, se nedan — bitlik vid dygnstick och timtick; 0,054 → 0,007 ms per anrop, `oppen6-256` med timtick 663 → 613 ms per dygn |
| ~~0397~~ | prestanda: betets uppslag, det ätbara och den giriga tuggan i en numbakärna (`fauna_karnor.bete_uttag_kernel`); summorna och skrivningarna kvar i numpy | takterna, P5 punkt 5 (e) | **klart**, se nedan — bitlik vid dygnstick och timtick; uttaget 80 → 50 ms per dygn, `oppen6-256` med timtick 613 → 588 ms per dygn |
| ~~0398~~ | timticken är förval: `world.TIMME`, `WorldParams.dt` och `dt` i `oppen6` och `oppen6-256`; scenarierna utan fauna behåller dygnet; rökprovet 2 160 tick | takterna, P5 punkt 5 (e) | **klart**, se nedan — mätt före beslutet (`runs/timtick/forval`): beståndet fördubblat, flockarna håller ihop längre, kostnaden 5,8 gånger per simulerat dygn |
| ~~0399~~ | spatialindexet delat i flora och fauna: florans byggs om bara när florans medlemskap ändrats, `id -> slot` när den läses; betets kärna fogar ihop dem per cell | takterna B1, P5 punkt 5 (e) | **klart**, se nedan — bitlikt (fyra bitprov, sluttillståndet bitvis), 13–20 ms av 520–570 per dygn i `oppen6-256` |
| ~~0400~~ | `Grid.cell_of_many_spegel` i en numbakärna (`grid_karnor.py`), för alla anropare: fröregnet, synen, temperaturen, kadavren | takterna B2–B3, P5 punkt 5 (e) | **klart**, se nedan — bitlikt; fröpasset 233 → 214 ms, 4–5 ms per dygn i `oppen6-256` |
| ~~0401~~ | parningsläget låser synen bara när djuret är vaket: sovande och vilande pingar efter schemat, och ett vaket djur i parningsläge pingar direkt | takterna T1, P5 punkt 5 (e) | **klart**, se nedan — 12 frön: inget mått skiljer sig signifikant (beståndet +6, t 1,9), kostnaden −14 % per djur |
| ~~0402~~ | siktens genomsläpp (`_genomslapp`) förs ut ring för ring i en numbakärna; växternas `exp` stannar i numpy | takterna B3, P5 punkt 5 (e) | **klart**, se nedan — bitlikt (981 anrop på verklig data, tre bitprov), 13–15 ms av 485–505 per dygn i `oppen6-256` |
| ~~0403~~ | arbitreringens statistik räknar bara de anspråk som tävlar: hos det vilande djuret väckarna | instrument, takterna (a) | **klart**, se nedan — banan oförändrad, närvaron i `oppen6` 3,12 → 1,70 anspråk per agenttick |
| ~~0404~~ | den vilandes beslut räknar bara väckarna; födans och värmens bäring bara när svälten respektive nedkylningen har styrka | takterna (a), P5 punkt 5 (e) | **klart**, se nedan — bitlikt mot 0403 (fem bitprov, sluttillståndet bitvis), 18–31 ms av 470–493 per dygn i `oppen6-256` |
| ~~0405~~ | kroppens diagnostik lagras som rader och blir ordbok först när någon läser den | P12 E1 | **klart**, se nedan — bitlikt (fyra bitprov), 2–6 ms av 363 per dygn i `oppen6-256` |
| ~~0406~~ | kroppens steg i en numbakärna över alla djur; `Body.step` står kvar som referensväg | P12 E1 | **klart**, se nedan — bitlikt (fyra bitprov, sluttillståndet bitvis, 245 897 djurtick per djur), 360 → 328 ms per dygn i `oppen6-256` |
| ~~0407~~ | kroppens efterarbete över alla djur: energiflödena summeras kolumnvis i djurens ordning, store skrivs med index | P12 E1 | **klart**, se nedan — bitlikt (fyra bitprov, pop-, liv- och världsloggen bytelika), 369 → 355 ms per dygn i `oppen6-256` |
| ~~0408~~ | rörelsens integrering i en numbakärna över alla djur, före betet; `execute_action_plan` står kvar som referensväg | P12 E2 | **klart**, se nedan — bitlikt (fyra bitprov, sluttillståndet bitvis, 245 903 djurtick per djur), 392 → 363 ms per dygn i `oppen6-256` |
| ~~0409~~ | betets klämning mot noll gäller bara de tuggade cellerna, inte hela cellfältet per tugga | P12 E3 | **klart**, se nedan — bitlikt (fyra bitprov, sluttillståndet bitvis, loggarna bytelika), 359 → 338 ms per dygn i `oppen6-256` |
| ~~0410~~ | hela tuggan i en numbakärna: uttaget, skrivningarna till store och summorna; numpyvägen står kvar som referens | P12 E3 | **klart**, se nedan — bitlikt (tuggkoll 96 000 tuggor, fyra bitprov, sluttillståndet bitvis), 308 → 287 ms per dygn i `oppen6-256` |
| ~~0411~~ | nätets utdata avkodas för alla djur på en gång i beslutspasset; avkodningen i `plan_actions` står kvar som referens | P12 E4 | **klart**, se nedan — bitlikt, 288 → 284 ms per dygn (inom bruset) |
| ~~0412~~ | värmens gradient och flockens sektorsummor räknas en gång per synrunda, inte varje tick; temperaturen slås upp en gång per djur | P12 E4 | **klart**, se nedan — bitlikt, 316 → 292 ms per dygn (omkring 8 %) |
| ~~0413~~ | vägkostnaden samlad över alla djur i beslutspasset: **prövad och tillbakadragen**, ingen mätbar vinst | P12 E4 | **falsifierat**, se nedan — bitlikt men 300 → 295 ms per dygn över sex omgångar, inom bruset; ägarskapet i store (E5) bedömt olönsamt så länge besluten är Python |
| ~~0414~~ | markörerna över djuren skyms av terrängen: bakom en höjd syns bara linjens övre del | bilden, instrument | **klart**, se nedan — 0,54 ms per bildruta för omkring 70 markörer |
| ~~0415~~ | kameran i ett valt djurs ögon: klick på djuret eller dess markör vid siktet, V tillbaka till huvudkameran | bilden, instrument | **klart**, se nedan — prövat i headless Firefox: valet, följandet och återgången |
| ~~0416~~ | plantans plats i cellen blir modellens: en funktion av id, likformigt i cellens sexhörning, i stället för bildens skiva som nådde in i grannens cell | floran, bilden | **klart**, se nedan — simuleringen bitlik (ingen läser platsen än); 16 190 av 16 190 plantor i egen cell |
| ~~0417~~ | fröet står där det landade: spridningen räknade en landningspunkt men behöll bara cellen, och plantan fick cellens mitt | floran, bilden | **klart**, se nedan — plantorna +1,8 % i alla sex frön efter ett år, massan oförändrad; frön i moderns cell 32,9 → 27,5 % |
| ~~0418~~ | djuren står där de betar: målet är en planta i målcellen i stället för cellens mitt, betet tar de närmaste plantorna först och djuret står vid den sista | betet, rörelsen | **klart**, se nedan — svältdöden 394 → 142 och skadorna 142 → 190 på ett år över sex frön; effekten ur betesvandringen, inte ur målplantan; hälften var en bugg, rättad i 0423 |
| ~~0419~~ | V lämnar huvudkameran i djurets öga, med samma plats och blickriktning, i stället för där den var före valet | bilden | **klart**, se nedan — plats och rotation lika före och efter bytet, 6 cm över marken |
| ~~0420~~ | följekameran låg en bildruta efter djuret, upp till 7 m när djuret flyttade sig, och såg då djurets egen kropp framför sig | bilden | **klart**, se nedan — eftersläpningen 0 i 2 400 bilder |
| ~~0421~~ | kronskiktets lyft (0357) låg 10–16 cm över `hojdM` även intill kameran sedan 0359, så djur och plantor syntes nedsjunkna och följekameran hamnade under ytan (öppen punkt sedan 0365) | bilden | **klart**, se nedan — lyftet tonas in mellan 15 och 120 m igen, som i 0357 |
| ~~0422~~ | räknaren i bilden räknade inte flödena över randen: `born` och `dead` var bara födslar och dödsfall i regionen, så `pop` gick inte att stämma av; invandrade och utvandrade på tråden, raden på svenska | bilden | **klart**, se nedan — protokoll 27; bitprov noll skillnad |
| ~~0423~~ | betesvandringen (0418) drog ett djur som gått under ticken tillbaka till plantan det stod vid, i 69 % av fallen till exakt startpunkten och utan kostnad; bara det stående djuret går nu till betet | betet, rörelsen | **klart**, se nedan — svältdöden 394 (0417) → 142 (0418) → 273; hälften av 0418:s minskning var bindningen |
| ~~0424~~ | betet ur tuggan: intaget under ticken är Shipleys intagstakt i djurets cell gånger betestiden, i stället för Hollings typ II med svept yta | betet, P5 punkt 3 | **klart**, se nedan — svälten 273 → 343, slutbeståndet 80 → 66 på ett år; flock, sällskap och värme får 21–27 % av aptiten |
| ~~0425~~ | flocken följer uppbrotten: den som ser en kamrat bryta upp följer med Pillots takt (2011), i kedja genom gruppen, till kamratens målcell; ersätter den öppna punkten från 0424 | flockningen, steg c | **klart**, se nedan — grupperna tätare, svälten oförändrad 343 → 336 |
| ~~0426~~ | värmens mål ur budgeten: cellen där termoregleringens vinst under resten av ticken överstiger färdens kostnad mest, annars står djuret kvar; förut följde det gradienten, som är brus | tidsbudgeten, P5 punkt 3 | **klart**, se nedan — svälten 680 → 493 på tolv frön |
| ~~0427~~ | budgetens mål låg bortom vatten: 72 % av de hungriga djurens mål hade vatten djupare än kroppen på linjen, och där stod djuret still vid stranden tick efter tick; nu kan bara celler som nås torrskodd längs siktlinjens kedja bli mål | tidsbudgeten, rörelsen | **klart**, se nedan — medelbeståndet 61 → 79, svälten per djurår 0,68 → 0,55 |
| ~~0428~~ | följarna (0425) prövade inte vägen: nu följs bara en kamrat vars målcell följaren når torrskodd | flockningen, rörelsen | **klart**, se nedan — svälten per djurår 0,55 → 0,47, omkring 1,4 standardfel |
| ~~0429~~ | den torra vägens kedja (0427) i en numbakärna, prestanda, bitlik | prestanda | **klart**, se nedan — 26,7 → 25,0 ms/tick i rökprovet |
| ~~0430~~ | följandets siktprov (0425) samlat över paren, prestanda, bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 500 → 419 ms/tick, rökprovet 23,7 → 19,9 |
| ~~0431~~ | tuggorna för alla djur i en kärna (P12 E3 vidare), prestanda, bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 429 → 380 ms/tick |
| ~~0437~~ | kroppens tillstånd i tabellen: de 31 fält `kropp_karna` läser och skriver, som ett block av raden; kärnan läser och skriver utan insamling, bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 375,5 → 339,8 ms/tick (−9,5 %) |
| ~~0438~~ | rörelsens tillstånd i tabellen: tio fält; `rorelse_karna` får tretton indata ur raderna och skriver elva utdata i ett svep, bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 340,3 → 329,2 ms/tick (−3,3 %) |
| ~~0439~~ | planen i tabellen: åtta kolumner, `ActionPlan` en vy över djurets rad; beslutskärnan skriver och rörelsekärnan läser i svep, bitlik | prestanda, P12 | **klart**, se nedan — neutral (329,7 → 327,3 ms/tick med 3 000 djur) |
| ~~0440~~ | målet och sällskapets flagga i tabellen: `_mal` som tre kolumner, flaggan härledd ur sektorfältet; rörelsen läser i svep, bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 334,1 → 322,6 ms/tick (−3,4 %) |
| ~~0441~~ | parametermatrisen: kärnornas parametrar och sällskapligheten som `FaunaTabell.P`, räknade när raden är ny; rörelsens slinga per djur borta, bitlik | prestanda, P12 | **klart**, se nedan — neutral (322,5 → 320,5 ms/tick); vakt med deskriptor falsifierad (+1,5 %) |
| ~~0442~~ | `_bunden_baring` var 0,0 i stället för None i en ny rad sedan 0436: förval som inte är noll står nu i `fauna_tabell.FORVAL`, och `agent.py` prövar alla flyttade fält vid import | rättelse, P12 | **klart**, se nedan — latent, bitlik |
| ~~0443~~ | tarmens tillstånd i tabellen (`_tarm_F`, `_assim_ratio`) och tömningen som kärna (`tarm_karna.py`), bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 317,4 → 312,2 ms/tick (−1,6 %) |
| ~~0444~~ | faunans läge och cell skrivs till store i ett svep efter rörelsepasset, bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 317,8 → 308,4 ms/tick (−3,0 %) |
| ~~0445~~ | kroppens indata i tabellen: tretton kolumner, `BodyStepInput` en vy över djurets rad; kroppspasset hämtar blocket i svep, bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 302,2 → 297,5 ms/tick (−1,5 %) |
| ~~0446~~ | efterarbetet efter rörelsen i kärna: smältningen, tarmens bokföring, aktiviteten och kroppens indata för alla djur; världsanropen kvar i djurens ordning, bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 302,8 → 295,5 ms/tick (−2,4 %) |
| ~~0447~~ | `beslutkoll.py` släpper kopian efter varje prov: minnet växte utan gräns i `oppen6-256` | instrument, P12 | **klart**, se nedan — toppen 3,5 GB över 24 prov |
| ~~0448~~ | kroppspassets indata i svep: nedsänkningen i kärna (`vatten_kernel`), åldern och den burna massan; ingen slinga per djur före kroppskärnan, bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 280,7 → 274,3 ms/tick (−2,3 %) |
| ~~0449~~ | betets begäran i kärna: önskat intag, verkningsgrader, tuggans mått och betestid för alla djur; kost och räckvidd i parametermatrisen, bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 274,3 → 265,3 ms/tick (−3,3 %) |
| ~~0450~~ | grannskapens spegling över randen i numbakärna (`cells_within_many` med `spegel`), för synen, budgetens och värmens mål och följandet; bitlik | prestanda, P12 | **klart**, se nedan — 3 000 djur 264,7 → 236,2 ms/tick (−10,8 %), `oppen6` −20 % |
| ~~0436~~ | beslutens tillstånd i tabellen (`_vilar`, `_sover`, `_vackt`, `_mate_search`, `_sittande`, `_bunden_*`), med kolumnslag; valet läser och skriver kolumnerna samlat, bitlik | prestanda, P12 | **klart**, se nedan — farten oförändrad (368,8 → 367,7 ms/tick) |
| ~~0435~~ | läget läses samlat ur tabellens kolumner: 22 uppräkningar över djuren, rörelsens och betets insamling och beslutens val, bitlik | prestanda, P12 | **klart**, se nedan — ingen mätbar skillnad mot 0434 (366,8 mot 366,6 ms/tick) |
| ~~0434~~ | faunans tillstånd i en tabell (P12 E5, lagringen först): `fauna_tabell.py`, och läget och kursen (`x`, `y`, `heading`) som första kolumner, bitlik | prestanda, P12 | **klart**, se nedan — priset under vägen +1,5 % med 3 000 djur (361,1 → 366,6 ms/tick, ommätt i 0435) |
| ~~0433~~ | valet och efterarbetet för alla djur i en kärna (P12 E4a), prestanda, bitlik | prestanda, P12 | **klart**, se nedan — bitlikt, men ingen vinst med 3 000 djur (362 → 364 ms/tick); `oppen6` 8,0 → 7,65 |
| ~~0432~~ | arbitreringens bokföring (`--stats`) lindade `Agent._valj_anspravk` och skulle tystna när valet görs i en kärna; nu en krok efter valet, `agent.EFTER_VALET` | instrument, P12 | **klart**, se nedan — bitprovet diff 0 |
| — | florans jämvikt beror på historien: överfull sådd väljer seg vävnad (struktur 0,69, produktion 38), lugn start behåller snabb (0,58, 50). Konvergerar tillstånden på längre sikt? | floran | **öppen** — funnen i 0272 |
| — | faunan slår i taket `max_antal` 8 192 när floran får mer föda (0269–0270): körningarna blir dyra (1,5–3 s/tick) och utfallet mäter taket, inte regleringen | faunan | **öppen** — samma regleringsproblem (boom och krasch) som står öppet sedan 0263 |
| ~~—~~ | vattnet begränsar bara kroppens tillväxt, inte fortplantningen: fröna betalas ur näringsinkomsten och kolpoolen, så rötternas vatten syns inte i fitness | floran | **rättat i 0270** |
| — | `store.age` räknas bara upp för faunan; floran har ålder noll, och generationstiden går inte att läsa | mätningen | **öppen** — funnen 29 november |
| ~~—~~ | mätning: kvävebudgeten efter steg 6, `f6-256-utan-fauna` 300 månader med dygnstick (`runs/kvave`) | världen | **klart** — tillförsel = förlust ≈ 140 kg/år, förråd 1,4 g/m², uppehållstid 53 år, upptag 0,45 g/m²·år (en gräsmark kräver 10–30); `docs/geologin-och-vattnet.md` 7.9 |
| ~~—~~ | mätning: skuggan i jämvikt, `f6-256-utan-fauna` 300 månader med dygnstick (`runs/p265-skugga`) | ljuset | **klart** — produktion 23–26 g/m² och år, ljusfångst 30 % (modellens SLA) och 5 % (Wrights), implicit ε 0,04 och 0,24 g/MJ; produktionen saknar årstid, `docs/vaxternas-livscykel.md` 10.2b |
| — | florans produktion har ingen årstid: 1,85–2,49 g/m² per månad året runt, lägst vid midsommar, eftersom ljustaket är konstant och ingen resurs följer solen | floran | **öppen** — steg 6.3 ger ljuset årstid; 10.2b |
| ~~—~~ | mätning: solskenskvoten ur läget, CRU CL 2.0 (New 2002), 427 698 landrutor (`runs/solsken`) | klimatet | **klart** — latitud och k förklarar 69 % (nederbörden 26 %); restfel 0,09; formen som temperaturens; årstid ×2,8 vid 48°; `docs/vaxternas-livscykel.md` 10.2c |
| — | födan är för dålig för en tarm av verklig storlek: skenbar smältbarhet `aD` 0,24–0,38 (hela plantans medel, strukturandel 0,57–0,68) mot 0,6–0,7 i det små växtätare äter; genom tarmen ger det 0,57 BMR mot förbränningens 1,30. Faunan har levt på en obegränsad tarm (3–17 % av kroppen per dygn) | budgeten | **löst i 0261–0263**: med bladen som föda är smältbarheten 0,5–0,7 och aptiten ur tarmen bär faunan |
| ~~—~~ | mätning: bladen som föda, `f6-256` frö 1, tick 0 (`runs/atplats-geometri`) | floran | **klart** — blad 12,9 g/m², åtkomliga 9,8; tugga 0,7–0,9 mg och 3 g/h vid 1 kg; se `docs/vaxternas-livscykel.md` 10.1 |
| ~~—~~ | mätning: höjden ur Niklas & Enquist 2001 mot djurens räckvidd, `f6-256` frö 1, tick 0 | floran | **klart** — plantorna 2–3 m, 3–7 % av bladen åtkomliga för 0,3–2 kg (0,3–0,7 g/m²); steg 4 kräver steg 6 först, se `docs/vaxternas-livscykel.md` 10.1 |
| — | `leaf_area_per_kg` = 182 m² per kg blad, kalibrerat, mot verklig specifik bladarea 5–50 m²/kg (Wright m.fl. 2004): bladen är 4–36 gånger för tunna och väger ~13 g/m² vid Λ 2,35 | floran | **öppen** — förankras ihop med `light_input` mot primärproduktion; se 10.1 punkt 5 |
| ~~—~~ | aptiten `onskat_intag_kg` är 250–350 g per dygn för djur på omkring en kilo och når taket 2,96 kg hos svältande; verkliga växtätare äter omkring fem procent av kroppsvikten per dygn | budgeten | **form beslutad** 28 nov: tarmens volym genom uppehållstiden (`docs/metabolismen.md` §3); konstanterna ur Müller m.fl. 2013 (`refs/muller-2013.pdf`): tarmens fyllnad 0,028 · M^0,91 kg, smältbarheten i genomflödet (ekv. 7); byggs som 0259–0261 |
| ~~—~~ | `retention_time_h` var 25–30 % kortare än Müller m.fl. 2013 för arter under 10 kg | kroppen | **rättat i 0258** |
| ~~—~~ | mätning: plantgeometrin vid munnen, `f6-256` frö 1, tick 0 (`runs/atplats-geometri`) | rörelsen | **klart**, se nedan — kronorna täcker cellen (Λ p50 2,35, > 1 i 90 % av cellerna); mattan är rätt modell, och 0252:s slutsats att tuggan ska räknas mot plantorna är återkallad |
| ~~—~~ | mätning: florans första 36 månader med dygnstick, utan fauna (`runs/flora-start`) | floran | **klart**, se nedan — ingen inkörningsfas; floran faller jämnt från start, och en kort väntan med faunan ger inget |
| ~~—~~ | mätning: florans insvängning, bördighet och mångfald utan fauna, 500 månader (`runs/flora-utan-fauna`) | floran | **klart**, se nedan |
| — | världen skapas överfull: sådden fyller tills fri näring tar slut; floran faller från 313 000 till 213 000 kg på 50 månader, slår över nedåt och landar kring 240 000 efter 200–300 månader. Alla fem-frö-körningar (150 mån) har legat i transienten | floran | **öppen** — sådd mot lokal bärförmåga, eller fauna insatt efter insvängningen (`insatts_vid: jamvikt` finns) |
| — | bördighet och vatten styr inte floran: biomassa per landcell mot vittring ρ ≈ −0,09; de blötaste cellerna har minst växtlighet (ρ upp till −0,66, en femtondel av de torraste) | floran | **öppen** — mätt, se nedan: den fria näringen binder, och vittringen når inte fram dit den sätts in |
| — | olika växtstrategier uppstår inte: vuxenmassan står stilla i 500 månader, alla växter blir långsamt mer strukturella och rotinriktade, fröna 20× större; ingen tvåtoppighet | floran | **öppen** — kräver att bördighet och vatten binder, sedan en avvägning snabb/näringsrik mot långsam/strukturell |
| ~~—~~ | mätning: vilken resurs binder floran per cell, utan fauna, tre årsfönster till månad 300 (`runs/flora-bindning`) | floran | **klart**, se nedan |
| — | florans miljö varierar bara i cellskala: fri näring korrelerar 0,54 med grannen och 0,16 fyra celler bort, biomassan 0,33 och 0,13. Fröna sprids några celler, så ingen planta växer upp under samma villkor som sin moder. Det enda grovkorniga fältet är markvattnet (0,62 sexton celler bort), och det verkar bara genom näringen | floran | **öppen** — lokal anpassning kräver miljöskillnader som är grövre än spridningen |
| — | ingen planta når sin vuxenmassa: medelplantan väger 1,0 kg mot vuxenmassan 23 kg, och åldersdöden är 10–30 gånger vanligare än svälten. Egenskapen vuxenmassa kommer aldrig till uttryck och kan inte selekteras | floran | **öppen** — oklart om tillväxten är för långsam eller livet för kort |
| — | temperaturen är lika överallt: tillväxtgrinden ligger på 0,69–0,74 i varje kvintil, eftersom 53 meters relief ger 0,2 °C. Grinden verkar dessutom bara på upptagsförmågan, som binder i en sjättedel av näringsfallen | floran | **öppen** — höjdgradienten behöver placerad relief (`former`); grindens verkan på kolet saknas |
| ~~—~~ | blöta celler är näringsfattiga: vid varje lutning faller biomassan till en tredjedel från torra till blöta celler, och den fria näringen till en tredjedel eller mindre | floran | **utrett**, se mätningen av näringsbudgeten — mest omvänd orsak: växterna torkar ut sin egen mark. Mot terrängens markvatten är ρ −0,16, varav urlakningen står för en liten del |
| ~~—~~ | mätning: den lösta näringens budget per cell, med och utan urlakning, och markvattnet utan växter (`runs/flora-urlakning`) | floran | **klart**, se nedan |
| — | näringen är florans egen: mineraliseringen ur förnan tillför 164 kg/mån på land mot vittringens 12. Varje cell göds av sin egen förna, så bördigheten följer beståndet och inte platsen, och vittringens mönster kan inte synas | floran | **öppen** — grundorsaken till att bördigheten inte styr floran |
| ~~—~~ | dokument: `docs/geologin-och-vattnet.md` reviderad till den gällande sanningen om terräng, jord, vatten och näringens fysiska väg; `docs/arkiv/naringens-ekonomi.md` markerad som ersatt | världen | **klart** |
| — | markmodellen: vattnets storheter saknar enhet (`soil_capacity`, `et_max`, `rain_base`, `water_per_kg`), och platsen äger ingenting som beståndet inte ändrar. Förslag: jorddjup ur jordbildning mot krypning, vatten i mm, vittring ur jordbildningen, rotdjup, humus | världen | **förslag** — `docs/geologin-och-vattnet.md` avsnitt 7; väntar på beslut om form och konstanter |
| ~~—~~ | mätning: jämviktsdjupet `h*` offline, `f6-256` terrängfrö 1–5 (`runs/markdjup`) | världen | **klart**, se nedan och `docs/geologin-och-vattnet.md` 7.8 |
| — | jorddjupet ur Heimsaths jämvikt uppfyller inte krav (b): konvexiteten byter tecken varannan cell, 49 % av landet är konkavt eller plant och saknar jämvikt, och `h*` blir 1–4 m nästan överallt, så vattenkapaciteten mättas vid rotdjupet | världen | **öppen** — platsen behöver en grovkornig egenskap ur något annat än cellens krökning; användarens val |
| ~~—~~ | mätning 6.1: florans inkomst mot ljustaket och instrålningen vid 48°, ur `runs/flora-utan-fauna` | floran | **klart**, se nedan — floran producerar 28 g/m² och år av takets 180, och näringen binder; kväveförrådet på land är 1,35 g/m², två till tre tiopotenser under en verklig mark; PAR 1 900–2 100 MJ/m² och år |
| ~~—~~ | markens organiska kväveförråd saknas: produktionen hålls på en tiondel av en gräsmark av näringens kretslopp, inte av ljuset | floran, världen | **källan byggd i 0269**; humusen (geologin 7.5, 7.9 A) står kvar som nästa steg för kvävet |
| — | landets relief i `f6-256` är 20–29 m, inte 53 m som scenariot och TODO anger (troligen med havsbotten) | världen | **öppen** — kontrollera vad 53 m mäter |
| — | topografin är flack: landet 0–26 m, brantaste lutning median 2,9 %, lokal relief 5 m inom 100 m och 20 m inom 500 m (Hurst 0,64, jordmedel). Kan behöva ses över, och kan tas med i florans växtbetingelser (vatten, exponering, jorddjup) | världen | **öppen** — noterad 29 november, efter växtligheten |
| — | arter: `genetic_compatibility` är en tärning vid parningen (≈ 0,9 för två godtyckliga djur vid σ = 2) över alla loci, även osynliga; djuren väljer aldrig bort en olämplig partner. Förslag: partnerval på det som syns (storlek, vapen) så att vapnet blir en "magisk egenskap", och samma igenkänning styr vem som anfalls | reproduktionen | **öppen** — egen designskiss (`docs/design-arter.md`) efter predationen och striden |
| — | ärftliga loci beter sig som släktmarkörer: grundarnas värden sprider brett, mutationen är liten och flaskhalsarna fixerar en linje. `bearer_p` (0239) och `predation` (0240) visade samma mönster; en kostnad på några procent av basalen syns inte på 150 månader | selektionen | **öppen** — gäller alla ärftliga egenskaper |
| — | parningsradien är 3,0 celler medan mediansteget är 2,06 och p90 är 10,6: ett par kan hoppa förbi varandra inom en tick | reproduktionen | **öppen**, nästa — samma fälla som 0219 löste för terrängen med delsteg |
| — | flockningen är **inte** problemet: klustringen är 8,5× bättre än slump, bäst uppmätta någonsin, och flockanspråket vinner 48 % av tickarna | ekologin | **besvarad** i 0233 — hypotesen att farten brutit flockningen falsifierad |
| — | kontroll saknas: vi vet inte om utdöendet vid månad 105 är nytt efter 0226–0232 eller fanns före | ekologin | **öppen** — kräver samma trefrökörning på 0224 |
| ~~0228~~ | `k_age0`, `k_age1` och `k_ageD` borttagna — den kalenderdrivna åldrandeklockans konstanter | städning | **klart** — bitidentisk |
| — | `M_target` går till 3,645 och fryser — men med p10–p90 på 0,02 efter en flaskhals på sju individer: drift, inte selektion | storleken | **öppen** — kräver flera frön och ett skadesystem som biter |
| — | betning mot kontroll: `liten6` faller till hälften utan djur, betningen tar resten | ekologin | **öppen** — se mätningen nedan |
| — | `_T_N_POOL` nålas mot taket 0,093 av 0,10 redan i första fjärdedelen: bärkostnaden är för svag mot nyttan | budgeten | **öppen** — funnen i 0222 |
| ~~—~~ | `Body._add_N` har ingen anropare: intaget skriver samma logik inline | städning | **klart** i 0220 — borttagen |
| — | kadavrets energi för asätare räknas med förnans konstant och underskattar fettet | ekologin | **öppen**, rättas i steg 2 |
| — | reserven belastar basal, värmeledning och termoreglering men inte rörelse, kroppsdjup, betesräckvidd eller predationens massjämförelse | budgeten | **öppen**, funnen i 0215 |
| — | en graviditet som avstannar avbryts aldrig (ingen resorption) | reproduktionen | **öppen**, se 0214 |
| ~~—~~ | växtföda gav en tredjedel av sin energi | födobudgeten | **klart** i 0217 — revisionen F1 |
| — | startdjuren sätts in med 6 % reserv: 14 av 80 svälter inom en månad; nyfödda har ~3 ticks reserv | utgångsläget | **öppen** — revisionen, mätkörningen, L6 |
| ~~0203~~ | passtidtagningen delar upp `_step_world_and_flora` i världens delpass, florans tre system och spatialindexet | mätningen | **klart**, se nedan — bitidentisk bana; hydro väntar på trådar under last |
| ~~0204~~ | hydrokärnorna `soil_pass` och `derive_water` blir seriella | prestanda | **klart**, se nedan — −6,8 ms/tick (−14 %); banan oberoende av kärnantalet |
| ~~0205~~ | passtidtagningen ser in i florapassen och spatialindexet: kärnan, skalets världsanrop, slotfrisläppning, etablering | mätningen | **klart**, se nedan — bitidentisk bana; mätningen vid jämvikt följer |
| ~~0206~~ | tillväxtkärnan läser och skriver store:n via `fl` i stället för 15 gathers och 6 scatters | prestanda | **klart**, se nedan — bitidentisk; −2,4 ms/tick (−6 %) |
| ~~0207~~ | spatialindexets CSR-bygge och florafält i en numba-kärna, med numpys summeringsordning återskapad | prestanda | **klart**, se nedan — bitidentisk; −2,0 ms/tick (−5 %) |
| ~~0208~~ | spridningens helsvep — frögrindarna och trängselfältet — i numba-kärnor; frödelen läser bara behöriga mödrar | prestanda | **klart**, se nedan — bitidentisk; −2,0 ms/tick (−5,5 %) |
| ~~0209~~ | florans livslängd räknas när plantan skapas, inte varje tick | prestanda | **klart**, se nedan — bitidentisk; −1,6 ms/tick (−4,5 %) |
| — | sådden skapar plantor som inte bär sig: 20 % svälter ihjäl vid första ticken, 23 % efter 0202 | sådden | **öppen**, se p198 och 0202 |
| — | ~~fröregnet halveras på ~100 mån~~ (falsifierat i p201: bottnar kring 220 frön/tick); 95 % av reproduktionspoolen hos omogna | florarevisionen | **öppen**, se p198 och p201 |
| — | sammanfattningen saknar väg för en körning utan fauna: massakvot 2,9e17, "ingen omsättning alls" | mätningen | **öppen**, se p198 |
| — | världsloggens `nutrient_in_flora` är bara vävnaden; reserven och reproduktionspoolen, 56 % av florans näring, saknas | mätningen | **öppen**, se p201 |
| — | **mål: körtiden ned mot 30 ms/tick** (ursprungligen halverad, ~25; sänkt 2026-09-19 — de sista ~5 ms kräver omstrukturerad kärna eller avvikelse i sista biten, se p208). ms/tick i `f6-256-utan-fauna` vid jämvikt (~250 000 plantor), fast frö, ledig maskin; baslinje 49,6 (p203-trad) | prestanda | **pågår** — efter 0208: 35,5 (p208); 0209 ytterligare −1,6 i tidigt tillstånd |
| — | `f6-256-mager` 800 tick: 36 → 15 djur; magra världen har inte flora nog utan förnan | ekologin | **öppen**, kör `f6-256` |
| — | skade- och reparationssystemet är nästan inert: `D` har medianen 0,0000 och `repair_capacity` binder i 2 % av tickarna | selektionen | **öppen** — del av dödlighetsmätningen nedan |
| — | barnets startreserv betalas till 43–74 %; föräldern har inte råd med den redan minimala gåvan | livshistorien | **öppen**, hör ihop med `E_cap_per_M` |
| — | ett `cell_idx`-brott i p194/s3 vid tick 2000, en slot av 1,2 miljoner | invarianterna | **öppen** |
| — | `M_peak_tau = 12` mån är längre än den uppmätta livslängden; avklingningen är i praktiken av | dödligheten | **öppen**, mät efter 0194 |
| — | `dD_starve` kan inte döda: 0,025/mån mot `D_max = 1` är fyrtio månader vid full svält | dödligheten | **öppen** — del av dödlighetsmätningen nedan |
| — | tio procent av dödsfallen sker med fett kvar, för att taket binder vid hög dränering | svälten | **öppen**, bieffekt av 0193 |
| — | reparationen är näst största posten och betalas till 80–86 % | budgeten | **öppen** — härledningen av kostnaden per skadeenhet är klar sedan 0196 (`M · E_synt`); raden sade tidigare att den saknades |
| ~~—~~ | `sense_cost_L1..L3` ligger fel i enhet — sensing är gratis | A2 | **klart** i 0232 — felet var sju tiopotenser, inte sex |
| ~~0231~~ | fostret bärs: `M_carry` räknar det, och dess underhåll faller ut ur Kleiber | reproduktionen | **klart**, se nedan — jämviktsmassan nära fördubblad |
| — | nyfödda utrustas mot `E_cap_per_M`, inte mot sin egen `reserve_cap` | livshistorien | **öppen**, se 0190 |
| ~~—~~ | Fishers jämvikt nås inte; bärarandelen beror på `lactation_k` | reproduktionen | **utgången** i 0239 — kvoten är inte längre ärftlig; locuset drev fritt och frekvensberoendet saknades fram till 0238 |
| ~~—~~ | `f6-256-mager`: bär perceptet någon riktning i en fläckig värld? | 0169, kärnan | **scenariot finns**, kör det |
| — | per-agent-Python är kvar; store-first och Numba är nästa | prestanda | **öppen**, manifestets Fas 4–5 |
| — | `cell_of` anropas 65 gånger per djur och tick | prestanda | **öppen**, nästa |
| — | `M_repro_frac` 0,15–0,45 är bevarad storlek; verkligt är 0,6–0,8 | livshistorien | **öppen**, se 0181 |
| ~~—~~ | `M_waste_frac = 0,075` är bevarad storlek, inte fysiologisk | mortaliteten | **inaktuell** — värdet är 0,65; se `docs/metabolismen.md` |
| ~~—~~ | `child_M` är absolut där den borde vara en andel av `M_target` | livshistorien | **besvarad** — `child_M = child_frac · M_target` sedan 0181; förklaringen i 0231 bygger på det gamla läget och håller inte |
| — | kullstorleken som ärftlig axel: antal mot storlek | reproduktionen | **öppen**, nästa |
| — | bäraren väljs på massa, vilket blir en väg ut ur reproduktionens kostnad | selektionen | **öppen**, se 0178 |
| — | `repro_cooldown_s` bär könsmognad och kullintervall i samma tal | reproduktionen | **öppen**, se 0177 |
| — | anspråkens styrkor spänner 0,044–0,955 i median på en deklarerad 0–1-skala | arbitreringen | **öppen**, se 0177 |
| — | hanteringstiden är åtta gånger för lång; aptiten blir enda taket | födobudgeten | **öppen**, se 0176 |
| ~~—~~ | reserven behöver en strukturandel innan magen får komma åt segt material | Steg 6 | **besvarad** av 0217 |
| ~~0173~~ | `docs/scenariers-anatomi.md` | scenarioformen | **klart**, se nedan |
| — | `dt` skrivs ut i varje scenario | kadensbytet | **öppen**, se dokumentet |
| — | kalibreringsblock i scenariofilen | svep utan kodredigering | **öppen**, se dokumentet |
| — | `f6-256-mager`: bär perceptet någon riktning i en fläckig värld? | 0169, kärnan | **öppen**, kräver ingen kod |
| 7010 | vattendjupet som fjärde världskanal och fri MLP-ingång | selektionen | öppen |
| ~~7010~~ | ~~vattenaxeln som nisch~~ | | **slås ihop med 7009** |
| ~~7011~~ | ~~glesning av hydro~~ | | **utgår**, se nedan |
| ~~7013~~ | klimatet som tidsprofil; latituden faller ur världsmodellen | hela världen | **klart**, se nedan |
| ~~7014~~ | världens position på en jordlik planet; klimatet härlett ur latitud och kontinentalitet | klimatet, fotoperioden | **klart**, se nedan |
| ~~7015~~ | lapse rate ur fysik: 6,5 °C/km, referensytan mot havsnivån | höjdklimatet | **klart**, se nedan |
| ~~7016~~ | `docs/arkiv/regionen-och-omlandet.md`: den detaljerade världen som en region i ett grovt rutnät | planen | **klart**, se nedan |
| ~~7017~~ | landformerna som styrt brus; regionens form som romb i hexgitter | planen | **klart**, se nedan |
| ~~7018~~ | havet placeras efter höjd som bred bassäng; latituden ur terrängen | dräneringen | **klart**, se nedan |
| ~~7019~~ | bandet skalat mot världen; amplituden som Hurstexponent | höjdgradienten, sjöarna | **klart**, se nedan |
| ~~7020~~ | havet som nivå i stället för form; kustlinjen blir en nivåkurva | kusten | **klart**, se nedan |
| ~~7021~~ | knäckt spektrallutning: brant för långa vågor, flack för korta | kusten, sjöarna | **klart**, se nedan |
| 7022 | fotoperioden med florans ljusbudget som första läsare | floran, fenologin | öppen |
| ~~1010~~ | viewern visar terräng och vatten; världen klassar, viewern färgar | ögat | **klart** |
| ~~1011~~ | höjden skickas en gång vid handskakningen | bandbredd | **klart**, protokoll 6 |
| ~~1012~~ | höjdkurvor i viewern, ovanpå vattnet | ögat | **klart**, se nedan |
| ~~1013~~ | riktningsfördelningen fångas och mäts | 0169, 1014 | **klart**, se nedan — fördelningen är en cosinus |
| ~~1014~~ | sektorperceptet ritas som kilar; opaciteten är andelen | ögat, 0169 | **klart**, protokoll 7, se nedan — perceptet är nästan platt |
| ~~1015~~ | radien bär fördelningen, opaciteten mängden; kusten som kontroll | ögat, 0169 | **klart**, protokoll 8, se nedan — marken är sluten överallt |
| ~~1016~~ | kanalerna får var sitt läge; uppehållsfördelningen och visaren | ögat, 0169 | **klart**, protokoll 9, se nedan |
| 1017 | vattnet som kanal i bilden | ögat | **väntar på 7010** |
| ~~—~~ | dokument: ett grunddokument per område i `docs/`, tolv dokument arkiverade i `docs/arkiv/`, tabellen i CLAUDE.md | dokumenten | **klart** |
| — | katabolismens behov räknas med `E_labile` (9,3 MJ/kg, `agent.py:2565`) medan `_catabolize` ger proteinets utbyte: vävnaden bryts ned ~1,85 gånger för mycket och överskottet läggs i glykogenet; svältsignalen och `E_loss_catabolism` blir fel | budgeten | **öppen** — funnen vid revisionen av `docs/metabolismen.md`; verkan på dynamiken omätt |
| — | `flora.plantmassa` i scenariot har ingen läsare: den förs aldrig till `PopParams.flora_init_plant_mass` (osynligt eftersom alla filer anger förvalet 1,32) | scenarierna | **öppen** — se `docs/scenariers-anatomi.md` |
| — | scenariofilen skriver tyst över `--dt`, `--width` och `--init_pop`, och överstyrande flaggor hamnar inte i den dumpade `scenario.yaml` | scenarierna | **öppen** — en regel för vem som vinner behövs |
| — | etableringens trängsel (`flora_crowd`) räknar `Σ min(1, m/B_K)`, anspråket före 0063, medan upptaget delas efter rotarean; docstringen säger att det är samma storhet | floran | **öppen** — se `docs/vaxternas-livscykel.md` §12 |
| — | florans mutationsklämma är hårdkodad till ±2,5 (`population.py:3435`) medan `traits_clip` är 4,0 sedan 0185; florans axlar pinnar vid 0,076–0,924 av intervallet | floran | **öppen** |
| — | MLP:ns kursutgång (`y[0]`) har ingen läsare; augustibeslutet om viktade drifter är i praktiken ersatt av behovstrappans hårda val utan att ha återkallats | rörelsen | **öppen** — användarens beslut, se `docs/synens-axlar.md` |
| — | riskbedömningen läser motpartens arvsmassa (`pheno.predation`, `diet` i `_evaluate_local_agent_drives` och `attack_risk`); sedan 0242–0244 dödar predationen, så felet verkar | perceptionen | **öppen** |
| — | döda fält: `risk_aversion`, `flee_radius`, `attack_energy_gain`, `ray_eccentricity`, `n_rays` utan läsare; `store.sense_radius`, `store.sense_rate` och `flood_tolerance` skrivs men läses aldrig | städning | **öppen** — se `docs/synens-axlar.md` och `docs/geologin-och-vattnet.md` |
| — | `check_sparse_fields` prövar bara `detritus`; `carcass` har samma glesa maskineri utan invariant | invarianterna | **öppen** |
| ~~—~~ | mätning: vad ett djur gör under en tick, `f6-256` frö 1–3, 150 månader (`runs/rorelse-per-tick`) | rörelsen | **klart**, se `docs/synens-axlar.md` §10 |
| — | ticken är ett beslut, en rak linje och två ändpunkter: 33–49 % av mötena inom parningsavstånd och 39–64 % inom attackavstånd sker mitt i ticken och missas; under boomen passerar 28–31 % av banorna dubbelt så bra bete som slutpunkten; betet räknar med en bana på 868 m (kapsel) medan mötena räknar med en punkt | rörelsen | **beslutad inriktning** 25 sep: händelser längs banan, se `docs/synens-axlar.md` §10b; ordning parning, predation, bete, strid |
| — | logiken förs över från behovstrappan (`styrning.py`) till MLP:n, som fanns först; MLP:ns kursutgång har i dag ingen läsare | rörelsen | **beslutad inriktning**, kommande steg, inte nästa — `docs/synens-axlar.md` §14.7 |
| ~~—~~ | mätning: betar djuren vid alla farter? `f6-256` frö 1, månad 5–60 (`runs/bete-och-fart`) | rörelsen | **klart**, se `docs/synens-axlar.md` §10b |
| — | varje tick är en betestick (100 % av djurtickarna), betet beror inte på farten, och förflyttningen kostar ingen betestid: intaget stiger med den riktade sträckan (0,03 kg stilla mot 0,17 vid 4–6 celler). Det finns inget läge för förflyttning utan bete | rörelsen | **beslutad princip** 25 sep: bete bara i strövfart; förslag om tidsbudget vila/bete/förflyttning i §10b |
| — | tröttheten `Body.Fg` har månaders tidsskala (`fatigue_effort` 0,05, `fatigue_recover` 0,02 per månad; ~50 månader till återhämtning) mot timmar i verkligheten | kroppen | **öppen** — mätt 25 sep: `Fg` 0,03–0,23, sänker farten 5–13 %, i praktiken overksam; förslag om trötthet i tickens skala i `docs/synens-axlar.md` §10b |
| ~~—~~ | mätning: vilket anspråk vinner och hur långt bort är målet, `f6-256` frö 1–3, månad 5–60 (`runs/malavstand`) | rörelsen | **klart**, se `docs/synens-axlar.md` §10b |
| ~~—~~ | föda, svält och värme (40–46 % av tickarna) pekar ut en riktning men inget avstånd | rörelsen | **mätt** 25 sep: födan finns 5–7 celler bort; förslag att budgeten väljer målet som den cell där behovet täcks på kortast tid, se `docs/synens-axlar.md` §10b |
| ~~—~~ | värmeanspråken styr efter brus: största temperaturhöjning inom synvidden är p50 0,005–0,007 °C (max 0,04), men termoreglering och nedkylning vinner 27 % av tickarna och ger riktningen mot den varmaste cellen | rörelsen | **klart** i 0426 — budgeten väljer värmens mål efter vinst mot färd; i `oppen6` står djuret alltid kvar |
| — | bilden i realtid: förstapersonsvy i en webbklient, världen i rutor, floran i tre band (P9) | bilden | **beslutad** 2 december, bygginstruktionen i `docs/bilden.md` 18; A1 delvis klar (0296), A2 klar (0297), A3 klar (0298), A4 klar (0299), A5 klar (0303), A6 klar (0304), B1 klar (0305), A7 klar (0306), B2 klar (0307), B3 klar (0308–0309), B4 klar (0310), B5 klar (0311–0312), C1 klar (0315–0317), C4 klar (0318–0320), världen ritad en gång (0322), nästa steg C2 |
| — | växter i dränkta celler svälter av torka (markvattnet är noll), fast det som saknas i vatten är syre till rötterna; plantor gror på torrlagda sjöbottnar och tynar när vattnet kommer | floran, P6 | **förslag** 3 december i `docs/vaxternas-livscykel.md` 10.10 — rötternas syre och porositeten som ärftligt drag; sett i bilden (P9 C1), 2,5 % av plantorna i sjöceller efter två år |
| — | frön gror i havsceller och plantorna står kvar och svälter; havet torkar aldrig ut | floran, P6 | **öppen** — sett i bilden (0320): 0,76 % av plantorna i havet efter 300 dygn i `f6-256-utan-fauna-jamvikt`, median 39 g, andelen växer; floran 10.10 |
| — | alla plantor växer sig stora: höjden ritas ur massan utan hänsyn till strukturen, så böjliga plantor blir strån på 6 m och marken mellan dem är tom; i modellen hänger strukturen inte ihop med storleken | floran, bilden, P6 | **förslag** 3 december i `docs/vaxternas-livscykel.md` 10.11 — höjden ur stjälkens mekanik, `L ∝ (E(s) · s · m_skott)^(1/4)`; mätt efter tio år: korrelationen log massa–struktur 0,03, största plantan per cell 23 kg, biomassan 0,43 kg/m² |
| — | rotarean har faktorn (1 − s), och `s` följer sedan 0344 av skottets höjd, så rötternas upptagande yta per kilo beror på skottens höjd | floran, P6 | **öppen** — iakttaget i 0345: (1 − s) 0,62 i median under 0,3 m och 0,20 över 1 m |
| — | hungern läser reserven och inte intagets underskott: flockande djur som får under halva aptiten har födosöket med styrkan 0,24 mot flockens 0,51 och bryter inte upp förrän reserven tömts (0425) | faunan, P5 | **öppen**, mätt i 0425; de som svälter ihjäl är dock inte flockande (natten 6 december, se 0427), och hungern ur tarmen saknar källa för formen (*Förslag* i `docs/metabolismen.md` 3) |
| — | pygame-klienten skickar inte om sitt anspråksutsnitt (`view`) efter en ny anslutning, så anspråksraderna uteblir tills man panorerar eller zoomar | bilden | **öppen** — funnen i 0303; rutförfrågan skickas om sedan 0303 |
| — | torusen och skålen bort: världen som ett utsnitt, en öppen region med spökring, terrängen som fält över planet, absolut havsnivå, mynning för det som rinner och spegel för det som sprids (P10) | världen, geologin | **beslutad** 3 december efter mätningen att sömmen är en vattendelare (`docs/varldens-skala.md` 5.2–5.3, geologin 2.1); steg 1 klart (0323, `Grid` med spökring), steg 2 klart (0324, terrängen som fält över planet), steg 3 klart (0326, avrinningen och vattnet), 3b klart (0327, omlandet); världen är en planet, beslutad 3 december (varldens-skala 5.4, geologin 2.2); analysen av landskapets skala klar (0328), fältet på klotet klart (0329), skorpan klar (0330), erosionsförsöket mätt (0331); 3c pausad som P11; torusen tas bort nu (beslut 3 december) |
| — | flocken håller inte ihop i den öppna regionen: den vinner 14–33 % av besluten i `oppen6-256` (53–59 % i `f6-256`), födosök och värme vinner även med en kamrat i sikte, ett möte inom 30 m varar en tick i median, och den som tappat kontakten har inget minne att söka efter | rörelsen, P5 | **öppen**, mätt 4 december — minnet byggt (0373), socialt födosök falsifierat; vidare i tidsbudgeten (punkt 3) |
| — | invandrarna kommer in ensamma, fast en flock korsar en linje tillsammans | världen, P10 | **öppen**, beslutat 4 december — punkt 5 i paketet |
| — | djuren håller inte kontakten genom ängen: med siktlinjen (0375) syns en artfrände i 6–25 % av besluten, och kontaktropet (0376) når 47 m medan djuren står hundratals meter isär; födslarna halverade mot 0374 | perceptionen, P5 | **öppen**, mätt 4 december |
| — | beslutsintervallet binder: djuren går 6–22 m per dygnstick och ser under 10 m i ängen, så kamrater tappar varandra inom en tick | världen, P5 | **öppen**, beslutat 4 december — djuren i tätare takt än växterna, varje pass i sin takt (`docs/varldens-skala.md` 2.3) |
| — | betet skriver `store.energy` för djuren i den betade cellen med plantans formel, och parningens grind läser fältet | betet, P5 | **öppen**, funnen i 0399 |
| — | rotarean (floran 3.3) är en heuristik från florans första bygge (användaren 5 december) och antar rötter kant i kant utan överlapp; med plantans plats (0417) kan rötterna bli skivor kring stjälken: etableringen där fröet landar, sedan andelen ur överlappet | floran, P6 | **öppen**, förslag i `docs/vaxternas-livscykel.md` 10.12 |
| — | det hungriga djuret som står kvar ser ingen annan cell än sin egen i 64 % av fallen (ängen skymmer, 0375): det betar 28 g/m² medan bästa cellen inom synvidden har 118 (frö 6, ett år, efter 0427) | perceptionen, tidsbudgeten, P5 | **öppen**, mätt natten 6 december (`runs/takter/sikt_vid_svalt.py`); se `rapporter/2026-12-06-faunan-natten.md` |
| — | diande ungar vars mor dött svälter ihjäl: 42 av 45 födda svältdöda (frö 1–6, ett år, efter 0429), vid 0,42 av mognadsåldern | reproduktionen, P5 | **öppen**, mätt natten 6 december (`runs/takter/vemsvalter.py`) |
| — | invandrarna svälter oftare än de födda: 55 % av svältdöden mot 43 % av de levande, efter median 2,8 månader i världen, fast de kommer in med full reserv och utan hunger | världen, P5 | **öppen**, mätt natten 6 december (`runs/takter/vemsvalter.py`) |


### Vad mätningarna ändrade i planen

**7008 blev något annat än planen sa.** Dränkning som mekanism visade sig onödig: markvattnet är noll i vatten, så en planta som hamnar där växer inte och svälter — uppmätt 14 individer i havets 3 275 celler av 30 917 totalt. Ingen regel behövdes. Och strandzonen rör sig knappt: 69 celler av 16 384 pendlar mellan blött och torrt över ett år, alltså 0,4 procent av världen. En mortalitetsregel för dem vore kod utan ekologi.

I stället gjordes 7008 till partikulär transport av förna, eftersom mätningen visade att **det inte fanns något att äta i vatten**: 22,6 procent av världen var vatten och innehöll 1,7 procent av växtligheten. Utan föda där får varje akvatisk trait bara en nedsida, och den kollapsar mot den terrestra änden precis som `digestibility` gjorde.

**Vattnet kan inte fragmentera den här världen.** Uppmätt: även med hav, sjöar och samtliga vattendrag oframkomliga är landet ett enda sammanhängande område. Det är en strukturell konsekvens av 7002:s kontinentallutning — vattendelaren ligger vid ekvatorn och alla floder rinner polerna till, så en flod går alltid att gå runt vid källan. Bara en flod som förbinder hav med hav skulle skära av, och lutningen gör det omöjligt per konstruktion. Motivet "floder sänker korskorrelationen mellan latitudband" faller därmed.

**`sediment_rate` är ett reglage mellan land och vatten, inte en fri parameter.** Näringsförlusten motsvarar exakt sedimentexporten: sjöarna behåller sitt, men floderna är ett avlopp till havet. Vid 0,5 kostar det 16 procent av näringsstocken och en tredjedel av floran att göra vattnet rikare per cell än landet.

**Glesning av hydro utgår.** Motivet var att ett tätt grannflöde skulle bli för dyrt. Jämviktslösningen kostar 0,216 ms per tick vid 16 384 celler och 4,1 vid 262 144 — mindre än den täta laplacianen i `transport_pass`. Görs bara om en mätning på en stor värld motiverar den.

### Perceptets halvmättnad låg fem tiopotenser fel (0169)

`_build_sector_percept` mättar världskanalerna med `v/(v+K)`. `K` är
halvmättnadsvärdet och måste ligga där fältet typiskt ligger.

Floraskanalen gjorde det: den läste `B_K = 11,0`, alltså en vuxen plantas
massa, mot en stock på 9,2 kg per landcell. Förnakanalen läste **`C_sense_K =
5e-4`, en halv gram**, mot 99 kg per landcell. Det är samma halva gram `B_K`
en gång hade — den höjdes till 11,0 när massaskalan rättades, och
syskonkonstanten lämnades kvar. **En kalibrering som flyttas på ett ställe och
inte på det andra ger ingen felsignal; den ger en kanal som alltid säger ja.**

Uppmätt i `liten6` efter 250 tick:

```
fält                land    sjö     hav      kg per cell
flora                 9,2    8,5    0,00
detritus+kadaver     99,0  187,4    0,38

kanal               land    sjö     hav
B  vid K = 11      0,415  0,410  0,0001     bär kontrasten
C  vid K = 5e-4    1,000  1,000  0,9705     mättad överallt
C  vid K = 80      0,524  0,677  0,0044
```

Dietviktat läste **havet 0,60 mot landets 0,87** trots 262 gångers skillnad i
verklig födomängd. Det var alltså förnakanalen som sa ja ute till havs, inte
floraskanalen — djuren såg inte växtlighet i vattnet, de såg en mättad
sedimentkanal.

Halvmättnaden läggs vid den uppmätta medianen, 88 kg, avrundat till 80.
`B_sense_K` får samtidigt ett eget namn vid samma värde som `B_K`; perceptet
läste massaskalan direkt, så en ändring av vad en planta väger ändrade tyst vad
ett djur ser.

Utfallet, `liten6` 400 tick, tre frön:

```
                toppandel median      vid kust
frö    7024    0169    0170     7024   0169   0170
 1     0,179   0,209   0,197    0,182  0,238  0,219
 2     0,179   0,200   0,190    0,183  0,227  0,212
 3     0,180   0,198   0,187    0,182  0,226  0,199
```

**Kustkontrollen går från att falla till att hålla.** Överskottet mot
jämnfördelningens 0,167 fyrdubblas vid kusten, och — avgörande — kustdjuren har
nu en *toppigare* profil än inlandsdjuren (0,238 mot 0,209) i stället för samma.
Tre sektorer mot hav kan inte ge en jämn profil, och nu gör de det inte heller.

Sjöarna hamnar över landet på förnakanalen, vilket de faktiskt är sedan 7008.
**Den akvatiska nischen fanns redan och var osynlig.**

Beståndet efter 400 tick: 32, 39, 39 mot 41, 39, 38. Frö 1 faller, de andra
står. **Detta invaliderar kalibreringar mot den mättade kanalen** — födostyrkans
skala och hungerns grindning sattes när `C` läste 1,0 i varje cell.

### Städning: den kalenderdrivna åldrandeklockans konstanter (0228)

Städning, bitidentisk bana. `k_age0`, `k_age1` och `k_ageD` bar `dD_age`, som
utgick i 0226 när åldrandet flyttades till `A` — den irreparabla andelen av
omsättningsflödet, som går i takt med ämnesomsättningen per kilo i stället för
med kalendern. De tre hade inga läsare kvar.

`dD_age` står kvar som noll i `last_damage_terms`, eftersom loggens fält
fortfarande bär det och en jämförelse bakåt mot p219–p226 ska kunna göras.

**Bitprov:** ren HEAD mot arbetsträdet, `liten6` 400 tick frö 1, med pop- och
världslogg på båda sidor. Noll skillnad i konsoll, världslogg och pop-logg.

### Grannskapens spegling i kärna (0450)

Prestanda. Bitlik.

**Mätt före** (6 december, 3 063 djur, 254,5 ms per tick, utan
profilerare): besluten 80,7 ms, sinnena 41,2, rörelsen 25,9, budgetens
mål 20,1, kroppen 19,2, och 46 ms utanför de klockade passen. De 46 var
`_folj_uppbrotten` (37 ms) och `_budget_mal_varme` (9 ms), som stod i
`step` utan att vara med i mätverktygens lista. I följandet tog
`cells_within_many` 16 ms för omkring 750 kandidater, och `_spegla_rc`
var den näst största posten i hela profilen efter `getattr`.

**Ändringen.** `Grid.cells_within_many(..., spegel=True)` på den öppna
regionen går i `grid_karnor.grannskap_spegel_kernel`: för varje mittcell
och offset cellen på platsen, speglad över randen om den ligger utanför.
Samma heltalsräkning som `_spegla_rc` följt av `_i_rutan` (och
`_spegla_index` för rektangeln), en spegling per varv, den koordinat som
ligger längst ut först. Numpyvägen står kvar, äger semantiken och går när
`grid.GRANNSKAP_I_KARNA` är av. Utan `spegel` och på torusen är vägen
oförändrad.

**Mätt:**
- `runs/takter/grannkoll.py` (nytt), kärnan mot numpyvägen för radierna
  0–14: `oppen6` alla 3 997 celler, 13,5 miljoner platser varav 1,8
  miljoner utanför regionen; `oppen6-256` 20 000 celler, 67,5 miljoner
  platser varav 2,3 miljoner utanför: 0 fel. Två rektangulära öppna
  regioner (40 × 30 och 17 × 23), radierna 0–39, 102 miljoner platser:
  0 fel (prövat vid sidan av, inget scenario använder rektangeln).
- Bitprovet mot d0459fb: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `tarmkoll.py`, `kroppkoll.py`, `rorelsekoll.py`, `beslutkoll.py` störd,
  `parkoll.py`, `efterkoll.py` och radernas bokföring: 0 fel.
- Farten, växelvis, fyra par, 3 000 djur: före 263,3, 266,2, 264,1, 265,2
  ms per tick; efter 235,1, 235,9, 235,2, 238,5. Medel 264,7 → 236,2
  (−10,8 %). `oppen6`: 7,1 och 7,2 före, 5,7 och 5,7 efter (−20 %).
  Rökprovet 34,5 s mot omkring 38.

**Lärdom.** Mätverktygens lista över pass (`prof2.py` och profilen 6
december) saknade två anrop i `step`. En femtedel av ticken var därmed
osynlig i tabellerna som styrde ordningen i steg 2. Summan av passen ska
jämföras med hela ticken innan en profil får styra.

### Betets begäran i kärna (0449)

P12, sista delen av steg 2. Bitlik.

**Mätt före** (profil 6 december): `_bete_begaran` och slingorna runt
den i `_bete_alla` omkring 4 % av ticken under profileraren.

**Ändringen.**
- `tarm_karna.begaran_kernel`: för alla djur som får äta (planens
  `allow_eat` över 0,20, inte utvandrat) det önskade intaget (det minsta
  av tarmens lediga utrymme och energibehovet), kostens verkningsgrader,
  munnens bredd, tuggans tak, tuggningens takt och betestiden, som
  `Agent._bete_begaran` och det `_bete_alla` räknade per betande djur.
- Parametermatrisen får två kolumner: kostpreferensen och betets
  räckvidd i celler. Olika räckvidd bland de betande ger som förut betet
  djur för djur.
- De betandes celler räknas med `Grid.cell_of_many`.
- Bara för tick kortare än ett dygn (tarmens form A, 0392); annars går
  slingan som förut. `Agent._bete_begaran` äger semantiken och är kvar
  bakom `population.BEGARAN_I_KARNA`.
- `efterkoll.py` väljer med `FLAGGA` vilken kärna som prövas mot sin
  referensväg, och `parkoll.py` prövar de två nya kolumnerna.

**Mätt:**
- `efterkoll.py` med `FLAGGA=BEGARAN_I_KARNA` (hela steget mot
  referensvägen: djurens rader, världen, store, slumpgeneratorn):
  `oppen6` frö 1 (120 prov) och frö 3 (80 prov från tick 900) och
  `oppen6-256` frö 2 (30 prov): 0 fel. Efterarbetets flagga, 60 prov: 0
  fel.
- Bitprovet mot 46219b7: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `tarmkoll.py`, `kroppkoll.py`, `rorelsekoll.py`, `beslutkoll.py` störd,
  `parkoll.py` (med de nya kolumnerna) och radernas bokföring: 0 fel.
  Rökprovet godkänt.
- Farten, växelvis, fyra par, 3 000 djur, lugn maskin: före 275,0, 274,6,
  274,2, 273,4 ms per tick; efter 264,4, 268,2, 265,0, 263,6. Medel
  274,3 → 265,3 (−3,3 %). `oppen6`: 7,3 och 7,4 före, 7,3 efter.

**Förbehåll:**
- Grenen med olika räckvidd bland de betande inträffar inte i
  scenarierna; den är inte prövad.
- Potenserna (`**`) räknas nu i kärnan i stället för med numpys skalärer.
  De gav samma bitar i alla prov, men det är en empirisk likhet på den
  här maskinens libm, inte en garanti.

**Summan av steg 2** (0443–0449): omkring 317 → 265 ms per tick med
3 000 djur, −16 %, sammanlagt över sex prestandapatchar mätta var för
sig mot sin föregångare. Uppskattningen ur profilen var 8–12 %.

### Nedsänkningen, åldern och den burna massan i svep (0448)

P12. Bitlik.

**Mätt före** (profil 6 december): `_water_factor` 2,0 % av ticken under
profileraren, ett anrop per djur och tick med en skalär `cell_of` i
varje.

**Ändringen.** I `_step_body_system` fylls de tre sista indata utan
slinga per djur:
- nedsänkningen i `rorelse_karna.vatten_kernel`, samma räkning som
  rörelsekärnan redan gör för `Agent._water_factor` (cellen ur läget,
  vattendjupet mot kroppens djup, flytkraften), på läget efter rörelsen
  och med parametrarna ur matrisen. En värld utan avrinning ger noll; en
  torus går kvar per djur, eftersom kärnans cellfunktion gäller den öppna
  regionen;
- åldern ur store för alla slotar på en gång;
- den burna massan ur `_diande_per_mor`, bara när någon diar.

Kroppspasset har därmed ingen slinga per djur före kärnan.

**Mätt:**
- `kroppkoll.py`, som räknar nedsänkningen själv med `_water_factor` och
  kör `Body.step` på kopior: `oppen6` 22 408 djurtick och `oppen6-256`
  7 901 djurtick (644 djurtick i vatten i samma körning enligt
  `rorelsekoll.py`): 0 fel.
- Bitprovet mot ab43c31: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `efterkoll.py` 60 prov, `tarmkoll.py`, `rorelsekoll.py`, `beslutkoll.py`
  störd, `parkoll.py` och radernas bokföring: 0 fel. Rökprovet godkänt.
- Farten, växelvis, fyra par, 3 000 djur: före 288,0, 277,6, 279,3, 277,9
  ms per tick; efter 274,8, 276,2, 273,7, 272,4. Medel 280,7 → 274,3
  (−2,3 %). `oppen6`: 7,3 före och efter.

**Förbehåll:** första parets referens sticker ut; utan det är vinsten
−1,5 %. Passet läser populationens värld, inte djurets egen
(`Agent.world`); de är samma objekt för alla djur i populationen.

### Beslutkoll släpper kopian (0447)

Instrument. Ingen kod i simuleringen ändras.

`beslutkoll.py` djupkopierar populationen före varje prov, och kopian
hölls kvar av fångsten, krokloggen och slingans sista variabel. I
`oppen6-256` växte minnet för varje prov; det är den troliga förklaringen
till körningen som dog tyst vid 0433, och samma fel i `efterkoll.py` tog
minnet slut på maskinen två gånger vid 0446. Nu släpps kopian och
skräpsamlaren körs efter varje prov.

**Mätt** (`/usr/bin/time -v`, `oppen6-256` frö 2, vart fjärde tick): 12
prov toppade på 6,4 GB med bara kopian släppt, 24 prov på 3,5 GB när
också slingans sista referens släpptes; 0 fel i båda. Störd körning i
`oppen6`, 80 prov: 0 fel, som förut.

### Efterarbetet efter rörelsen i kärna (0446)

P12, steg 2 i listan från 6 december. Bitlik.

**Mätt före** (profil 6 december, 30 tick, 3 000 djur):
`_efter_rorelsen` 7,9 % av ticken under profileraren, varav smältningen
(`_digest`, två anrop per betande djur) och aktiviteten det mesta. 40 %
av djurticken betar.

**Ändringen.**
- `tarm_karna.efter_kernel`: för alla djur smältningen av tuggan
  (`_smalt`, som `Agent._digest`), tarmens fyllnad och
  assimilationsandelen, aktiviteten (`_activity_proxy`) och de tretton
  indatakolumnerna, skrivna rakt i tabellen.
- Världsanropen ligger kvar i slingan i `_rorelse_i_karna`, i djurens
  ordning och i samma följd som förut: de uppskjutna floraanropen,
  betesvandringen för det stående djuret, exkrementen och kväveresten
  (växtfödan före kadavret), och den diande ungens plats. Kärnan lämnar
  talen per betande djur; noll betyder inget anrop.
- `_bete_alla` lämnar betets fält (de betandes platser, tuggorna,
  verkningsgraderna) vidare till kärnan.
- Konstanterna läses ur `phenotype.py` vid varje anrop och ges som
  argument, så att numbacachen inte bakar in dem.
- `Agent._efter_rorelsen` äger semantiken och är kvar bakom
  `population.EFTER_I_KARNA`. `rorelsekoll.py` går den vägen, eftersom det
  jämför rörelsens fält i just det anropet.

**Nya verktyg.**
- `runs/takter/efterkoll.py`: kopian går steget med referensvägen och
  originalet med kärnan; efteråt jämförs varje djurs hela rad i tabellen,
  världens detritus, näring och kadaver, faunans läge i store och
  slumpgeneratorn.
- `runs/takter/smaltkoll.py`: `_smalt` mot `Agent._digest` på slumpade
  måltider med ytterfallen, inklusive världsanropen.

**Mätt:**
- Bitprovet mot 4faf313: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `efterkoll.py`: `oppen6` frö 1 (120 prov) och frö 3 (80 prov från tick
  900) och `oppen6-256` frö 2 (30 prov, 10 914 djurtick, 5 528 betande,
  5 158 exkrement, 3 312 betesvandringar): 0 fel.
- `smaltkoll.py`: 900 000 måltider i tre frön, 0 fel; per 300 000 omkring
  4 300 med kväverest utan exkrement, 15 300 med rest efter exkrement och
  120 000 kadaver.
- `tarmkoll.py`, `kroppkoll.py`, `rorelsekoll.py`, `beslutkoll.py` störd,
  `parkoll.py` och radernas bokföring: 0 fel. Rökprovet godkänt.
- Farten, växelvis, fyra par, 3 000 djur: före 302,6, 303,0, 303,6, 302,1
  ms per tick; efter 292,2, 298,8, 290,0, 300,9. Medel 302,8 → 295,5
  (−2,4 %). `oppen6`: 7,9 och 7,8 före, 8,0 och 7,7 efter.

**Förbehåll:**
- I simuleringen inträffade kväverestens gren aldrig (`rest 0` i alla
  `efterkoll`-körningar); den är prövad bara i `smaltkoll.py`.
- Vinsten är mindre än profilen antydde. Världsanropen, betesvandringen
  och den diande ungens plats går kvar per djur.

**Verktygets minne.** `efterkoll.py` djupkopierar populationen före varje
prövat steg. Utan att kopian släpps och skräpsamlaren körs toppade fyra
steg i `oppen6-256` på 12,2 GB, och en körning med trettio steg tog
minnet slut på maskinen två gånger (en gång stoppad utifrån, en gång tyst
död). Med `del` och `gc.collect()` efter varje steg är toppen 3,5 GB.
`beslutkoll.py` har samma mönster och är troligen förklaringen till den
tysta döden som står antecknad vid 0433.

### Kroppens indata i tabellen (0445)

P12, E5. Bitlik.

**Ändringen.**
- `fauna_tabell.INDATA`: `speed`, `activity`, de tio talen från betet och
  smältningen och `E_move`, som kolumnerna `KI0`–`KI1`, i
  `kropp_karna.I_NAMN`:s ordning. Temperaturen, `B0` och `C0` är redan
  planens kolumner.
- `BodyStepInput` är inte längre en dataklass utan en vy över djurets rad,
  som `ActionPlan` sedan 0439. Varje djur har en (`Agent._indata`).
  `_efter_rorelsen` skriver de tretton talen i raden och lämnar vyn.
- `_step_body_system` hämtar blocket och temperaturen för alla djur i två
  tilldelningar. Nedsänkningen, åldern och den burna massan fylls ännu
  per djur.

**Mätt:**
- Bitprovet mot ceb3463: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `kroppkoll.py` (läser indata genom vyn och kör `Body.step` på kopior):
  22 408 djurtick, 0 fel. `tarmkoll.py`, `rorelsekoll.py`, `beslutkoll.py`
  störd, `parkoll.py` och radernas bokföring: 0 fel. Rökprovet godkänt.
- Farten, växelvis, fyra par, 3 000 djur: före 301,4, 301,4, 302,7, 303,2
  ms per tick; efter 297,1, 294,9, 308,7, 289,4. Medel 302,2 → 297,5
  (−1,5 %), tre par av fyra. `oppen6`: 7,5 före och efter.

**Förbehåll:** indata lever kvar mellan tick, som planen; ett djur som
inte rör sig en tick bär förra tickens tal, och inget läser dem då.

### Läget till store i svep (0444)

P12. Bitlik.

**Mätt före:** `_write_spatial_to_store` 2,0 % av ticken under
profileraren (90 998 anrop på 30 tick med 3 000 djur), det mesta i den
skalära `cell_of` och i numpys skalärtilldelningar.

**Ändringen.** Efter slingan i `_rorelse_i_karna` skrivs `pos_x`,
`pos_y` och `cell_idx` för alla djur på en gång ur tabellens läge, med
`Grid.cell_of_many`, och indexet smutsas om någon cell bytts. Det görs
bara när betet är taget i förväg (`_bete_alla`): då läser inget i slingan
faunans läge i store. Utan förtagna tuggor betar djuren i slingan, och
läget skrivs där som förut.

**Mätt:**
- Läget i store mot djurens läge och den skalära `cell_of` efter varje
  tick: `oppen6` 720 tick, 34 308 djurtick, och 3 000 djur 30 tick,
  90 223 djurtick: 0 fel.
- Bitprovet mot c16bec9: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `tarmkoll.py`, `kroppkoll.py`, `rorelsekoll.py`, `beslutkoll.py` störd,
  `parkoll.py` och radernas bokföring: 0 fel. Rökprovet godkänt.
- Farten, växelvis, fyra par, 3 000 djur: före 317,0, 314,7, 330,8, 308,8
  ms per tick; efter 308,2, 312,4, 307,3, 305,8. Medel 317,8 → 308,4
  (−3,0 %). `oppen6`: 7,7 före, 7,6 efter i båda paren.

**Förbehåll:** maskinen bar annan last när tidtagningen började (last 5),
och tredje parets referens sticker ut; utan det paret är vinsten −1,5 %.

### Tarmens tillstånd i tabellen, tömningen i kärna (0443)

P12, E5. Bitlik.

**Ändringen.**
- Två kolumner: `_tarm_F` och `_assim_ratio` (förval 0,25 i
  `fauna_tabell.FORVAL`).
- Ny fil `tarm_karna.py` med `tom_kernel`: tarmens tömning för alla djur
  över tabellen, med den våta massan summerad som `Body.M_wet` ur
  kroppens kolumner. `Agent.tarm_tom` äger semantiken och är kvar som
  referensväg bakom flaggan `population.TARM_I_KARNA`.
- Nytt verktyg `runs/takter/tarmkoll.py`: kärnan mot `tarm_tom` på kopior,
  per djur och tick.

**Första försöket föll i bitprovet** (diff 130 rader i `oppen6`), fast
kärnan var bitlik med `tarm_tom`: förvalet 0,25 för `_assim_ratio` blev
0 i en ny rad. Det ledde till rättelsen 0442.

**Mätt:**
- Bitprovet mot 4ed3879: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `tarmkoll.py`: `oppen6` 20 dygn, 22 416 djurtick varav 22 082 tömda, och
  `oppen6-256` 5 dygn, 9 906 djurtick: 0 fel.
- `kroppkoll.py`, `rorelsekoll.py`, `beslutkoll.py` störd, `parkoll.py`
  och radernas bokföring: 0 fel. Rökprovet godkänt.
- Farten, växelvis, fyra par, 3 000 djur: före 310,6, 320,5, 325,2, 313,3
  ms per tick; efter 321,6, 300,5, 318,7, 308,1. Medel 317,4 → 312,2
  (−1,6 %), tre par av fyra. `oppen6`: 7,7 före, 7,7 och 7,6 efter.

**Förbehåll:** maskinen var belastad när tidtagningen började (last 11
under minuten före), och första paret går åt fel håll. Vinsten är liten
och osäkert bestämd.

### Förvalen i en ny rad (0442)

P12, rättelse av 0436. Latent fel, bitlik.

**Felet.** En dataklass tilldelar inte fält med `init=False` i
`__init__`; förvalet ligger som klassattribut. När fältet flyttas till
faunans tabell ersätts klassattributet av egenskapen, och en ny rad ger
då radens nolla. För `_bunden_baring` (förval None) gav en ny rad 0,0
sedan 0436.

**Varför det inte syntes.** Bäringen används bara när vinnarens namn är
lika med `_bunden_namn`, som är tomt i en ny rad, så ingen bana
påverkades: bitprovet mot trädet före 0436 gav diff 0. `beslutkoll.py`
kunde inte se det, eftersom båda vägarna läser samma rad. Det hittades
när `_assim_ratio` (förval 0,25) flyttades och bitprovet föll.

**Rättelsen.** `fauna_tabell.FORVAL` bär förval som inte är noll, och
`los_rad` lägger dem i varje ny rad. `agent._prova_forvalen` går vid
import igenom alla flyttade fält på `Agent` och `Body` och kräver att en
ny rad ger fältets förval, med värde och typ.

**Mätt:** bitprovet mot 3439a8c diff 0 i alla fyra körningarna,
`dumpkoll.sh` 15 arrayer lika, `kroppkoll.py`, `rorelsekoll.py`,
`beslutkoll.py` och `parkoll.py` 0 fel, rökprovet godkänt. Farten är
inte mätt; ändringen rör bara radens skapande.

### Parametermatrisen (0441)

P12, E5. Bitlik. Neutral i fart; en väg falsifierad.

**Ändringen.**
- `FaunaTabell.P`: en matris vid sidan av tillståndet, samma radnummer,
  med kroppskärnans parametrar (`kk.NP`), rörelsekärnans (`rk.NR`) och
  sällskapligheten. Populationen äger kolumnernas betydelse
  (`_PK0`–`_PK1`, `_PR0`–`_PR1`, `_P_SOC`). Egen matris, så att de samlade
  radläsningarna av tillståndet (`FT[rr]`) inte blir bredare.
- `K_PAR_OK` i tillståndet: 1 när raden i `P` är räknad. Den är 0 för ett
  djur som just fått sin rad (`FaunaTabell.ta`), och `Agent.apply_traits`
  nollar den (`fauna_tabell.ogiltiga_parametrar`).
- `Population._parametrar(djur, rr)` räknar de ogiltiga raderna med
  `kk.parametrar` och `rk.parametrar` och lämnar matrisen. Rörelsens och
  kroppens kärnpass läser blocket för sina rader.
- Rörelsens slinga per djur är borta. Kroppens har indata kvar.
- Nytt verktyg, `runs/takter/parkoll.py`: matrisens rader mot nyräknade
  parametrar, per djur och tick.

**Ändrad regel.** Före 0441 prövade cachen fenotypens och `AP`:s
identitet per djur och tick. Nu gäller att den som byter dem på ett
levande djur nollar flaggan. I dag byts de bara i `__post_init__` och
`apply_traits`, före djuret har en rad i populationens tabell.

**Falsifierat: vakt med deskriptor.** Första bygget lät en deskriptor med
bara `__set__` på `Agent.pheno`, `Agent.AP` och `Body.AP` nolla flaggan
vid varje byte. Det var bitlikt men långsammare: fyra par 313,5, 310,9,
311,5, 319,6 före mot 315,8, 316,3, 321,1, 320,8 efter (+1,5 %). Mätt
enskilt går läsningen av ett vaktat attribut från 4,8 till 15,0 ns
(Python 3.12; tolkens snabba väg för instansattribut gäller inte när
klassen har en deskriptor med samma namn), och `pheno` och `AP` läses
hundratals gånger per djurtick.

**Mätt** (den slutliga koden):
- Bitprovet mot cfea672: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `parkoll.py`: `oppen6` 720 tick, 34 279 djurtick, och 3 000 djur 30
  tick, 90 158 djurtick: 0 fel. (Med vakten, 2 160 tick: 122 116
  djurtick, 0 fel.)
- `kroppkoll.py` 22 408 djurtick, `rorelsekoll.py` 19 436 djurtick,
  `beslutkoll.py` störd 80 prov: 0 fel. Rökprovet godkänt.
- Farten, växelvis, fyra par, 3 000 djur: före 328,4, 321,0, 317,6, 323,1
  ms per tick; efter 320,4, 317,9, 319,6, 324,1. Medel 322,5 → 320,5,
  två par åt vardera hållet: neutral. `oppen6`: 7,7 före och efter.

**Förbehåll:**
- Ingen mätbar vinst: det som försvann var två cacheuppslag per djurtick,
  omkring en mikrosekund av 105.
- Ett byte av fenotyp eller `AP` på ett levande djur utan att flaggan
  nollas ger tyst gamla parametrar i kärnorna. `parkoll.py` ser det.

### Målet och sällskapets flagga i tabellen (0440)

P12, E5. Bitlik.

**Ändringen.**
- Fyra kolumner: `K_MAL_TYP` (0 inget mål, 1 står kvar, 2 går mot en
  punkt), `K_MAL_X`, `K_MAL_Y` och `K_SOC_SER`.
- `Agent._mal` är en egenskap över de tre första och har kvar sin form
  (None, `()`, `(x, y)`), så budgetpassen och mätverktygen läser och
  skriver som förut. `_budget_mal` nollställer slaget för alla levande
  djur med en tilldelning.
- `K_SOC_SER` är härledd: 1 när sällskapets sektorfält har någon
  artfrände i sig. Den skrivs av sinnespasset på samma ställe som
  `_soc_sectors`, för de djur som sensar den ticken, och står kvar
  däremellan precis som sektorerna. Fältet är icke-negativt (interpolerade
  antal), så summans ordning påverkar inte tecknet.
- `_rorelse_i_karna` läser slaget och flaggan i svep. Avståndet och
  bäringen till målet räknas med `math.hypot` och `math.atan2` per djur,
  men bara för dem som går mot en punkt. Summan över sektorfältet per
  djur och tick (`np.sum`) är borta. Kvar i slingan: parametrarna och
  sällskapligheten.

**Mätt:**
- Bitprovet mot 6a5217e: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `rorelsekoll.py`: tre körningar, 53 774 djurtick, 22 803 med mål, 0
  fel, 0 rng-fel. `beslutkoll.py` störd 80 prov och radernas bokföring
  720 tick: 0 fel. Rökprovet godkänt.
- Flaggan mot sektorerna, `oppen6` 480 tick: 22 426 djurtick, alla med
  sällskaplighet över 0,5, 21 019 med sällskap i sikte, 0 avvikelser.
- Farten, växelvis, fyra par, 3 000 djur: före 332,1, 330,1, 331,7, 342,4
  ms per tick; efter 324,2, 322,1, 325,0, 319,0. Medel 334,1 → 322,6
  (−3,4 %); utan det sista paret, där referensen stack iväg, −2,3 %.
  `oppen6`, två par: 7,8 före och efter.

**Förbehåll:**
- Flaggan är en andra bild av det sektorfältet redan säger. Den har en
  skrivare, på samma ställe som sektorerna; den som börjar skriva
  `_soc_sectors` någon annanstans måste skriva flaggan med.
- `kroppkoll.py` kördes inte; kroppen är orörd.

### Planen i tabellen (0439)

P12, E5. Bitlik. Neutral i fart.

**Ändringen.**
- `fauna_tabell.PLANENS`: `turn`, `thrust`, `allow_move`, `allow_eat`,
  `explore_drive`, `B0`, `C0`, `Tloc` som kolumnerna `KP0`–`KP1`, de fem
  första i beslutskärnans utdataordning.
- `ActionPlan` är inte längre en dataklass med egna tal utan en vy över
  kolumnerna i djurets rad. Varje djur har en plan hela livet
  (`Agent._plan`), som varje beslut skriver om. Fälten har därmed en
  ägare, tabellen.
- `Agent.plan_actions` (referensvägen) skriver de åtta talen i raden och
  lämnar vyn. `_beslut_i_karna` skriver dem för alla djur i tre
  tilldelningar och skapar inga planobjekt.
- `_lamnar_flacken` skriver om förlorarens plan på plats i stället för
  att göra en ny med `replace`.
- `_rorelse_i_karna` får `turn`, `thrust`, `allow_move` och
  `explore_drive` ur raderna: sjutton av kärnans 22 indata kommer nu ur
  tabellen. Kvar per djur: målet och sällskapets flagga.

**Mätt:**
- Bitprovet mot 5bb18a5: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `beslutkoll.py` (planen fält för fält mot `plan_actions`): 60 prov
  ostörd och 100 prov störd, 0 fel. `rorelsekoll.py`: 41 852 djurtick i
  två körningar, 0 fel, 0 rng-fel. `kroppkoll.py` 10 563 djurtick och
  radernas bokföring 720 tick: 0 fel. Rökprovet godkänt.
- Farten, växelvis, fyra par, 3 000 djur: före 326,8, 332,8, 328,0, 331,3
  ms per tick; efter 327,5, 321,3, 326,8, 333,6. Medel 329,7 → 327,3
  (−0,7 %), två par åt vardera hållet: neutral. `oppen6`: 8,0 och 7,9
  före, 7,8 och 7,9 efter.

**Varför neutral.** Beslutet slipper skapa ett planobjekt per djur och
rörelsen slipper fyra läsningar, men betet och `_efter_rorelsen` läser
`allow_eat`, `Tloc`, `B0` och `C0` per djur, nu genom egenskaper (omkring
50 ns mot 9). Vinsten kommer när de passen läser kolumnerna samlat.

### Rörelsens tillstånd i tabellen (0438)

P12, E5. Bitlik.

**Ändringen.**
- Tio nya kolumner i `fauna_tabell.KOLUMNER`: `last_speed`, `_v_egen`,
  `_mv_dir`, `_mv_sd`, `_mv_step`, `path_len`, `disp_x`, `disp_y`,
  `_drift_dx`, `_drift_dy`.
- `Population._rorelse_i_karna`: tretton av kärnans 22 indata (läget,
  kursen, kroppens `Fg`, `M`, `_M_peak`, `D`, `A`, driften och vägens
  summor) fylls ur djurens rader i ett svep (`_RK_IN`), och de elva
  utdata som är tillstånd skrivs i tabellen i ett svep (`_RK_UT`).
  Driftens nollställning och `utvandrad` görs bara för de djur det gäller.
  Kvar per djur: planen, målet och sällskapligheten.
- Driftpasset nollställer sina två kolumner för alla djur med en
  tilldelning i stället för en slinga.
- `Agent.__copy__` ger en grund kopia en egen rad, som `Body` i 0437, så
  att `rorelsekoll.py` kan stega kopian utan att skriva i originalet.
  `rorelsekoll.py` tar dessutom emot `tugga=` (det hade gått sönder med
  0431 och ingen hade kört det sedan dess).

**Mätt:**
- `rorelsekoll.py` (kärnan mot `_integrate_motion` på kopior): `oppen6`
  frö 1 dygn 0–20, 22 416 djurtick; frö 3 dygn 40–55, 19 436; `oppen6-256`
  frö 2 dygn 0–6, 11 922. Sammanlagt 53 774 djurtick, 22 803 med mål,
  1 029 i vatten, 16 utvandrade: 0 fel, 0 rng-fel.
- Bitprovet mot 9f2d544: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `beslutkoll.py` störd, 80 prov: 0 fel. `kroppkoll.py` 10 563 djurtick:
  0 fel. Radernas bokföring 720 tick: 0 fel. Rökprovet godkänt.
- Farten, växelvis, fyra par, 3 000 djur: före 343,1, 338,6, 341,9, 337,7
  ms per tick; efter 328,9, 329,0, 327,8, 331,2. Medel 340,3 → 329,2
  (−3,3 %). `oppen6`, två par: 7,9 och 8,1 före, 7,8 och 7,9 efter.

**Förbehåll:**
- Bitprovet och `dumpkoll` kördes före `Agent.__copy__` lades till.
  Ingen kod i simuleringen gör en grund kopia av ett djur (bara
  verktygen), och rökprovet är kört efteråt.

### Kroppens tillstånd i tabellen (0437)

P12, E5. Bitlik. Första kolumngruppen som ger tillbaka.

**Mätt före** (`lasningar.py`, 3 000 djur): 138 fältläsningar per djurtick
på `Body`. Av dem är `alive` 26, som inte är kärnans tillstånd, och
omkring femton kärnans egen insamling. Omkring 73 läsningar blir dyrare,
mot 31 fält som slipper samlas in och skrivas tillbaka.

**Ändringen.**
- `fauna_tabell.KROPPENS`: de 31 fälten i `kropp_karna.S_NAMN`, i samma
  ordning, som kolumnerna `KB0`–`KB1`. Nytt slag `HELTAL` för räknarna.
- `Body` får en egen lös rad i `__new__` och egenskaper för fälten.
  `Agent.__post_init__` knyter kroppen till djurets rad
  (`knyt_kroppen`), och `FaunaTabell.ta` och `slapp` flyttar båda.
  `Body.__copy__` ger en grund kopia en egen rad, så att `kroppkoll.py`
  kan köra `Body.step` på kopian utan att skriva i originalet.
- `Population._step_body_system`: tillståndet är blocket
  `T[rader, KB0:KB1]`, reservens energi före steget räknas ur det med
  samma uttryck som `Body.E_total`, och kärnans resultat skrivs i
  tabellen i ett svep för alla djur som inte går genom `Body.step`
  (raden före svansen för den som dog av slumpen). De tre kolumner kärnan
  bara läser skrivs inte. `_skriv_kroppen` är borta.

**Mätt:**
- `kroppkoll.py` (kärnan mot `Body.step` på kopior, per djur och tick):
  `oppen6` frö 1 dygn 0–30, 34 284 djurtick och 4 döda, och frö 3 dygn
  40–60, 25 582 djurtick och 4 döda: 0 fel, 0 rng-fel, samma typer.
- Bitprovet mot ff3f4a4: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- `beslutkoll.py` störd, 100 prov: 0 fel. Radernas bokföring med kroppen
  (kroppen pekar på djurets rad): `oppen6` 2 160 tick och 3 000 djur 30
  tick med växande tabell, 0 fel.
- Farten, växelvis, sex par, 3 000 djur: före 365,9, 370,6, 380,4, 381,3,
  383,0, 371,7 ms per tick; efter 331,1, 341,4, 345,7, 344,9, 333,9,
  341,9. Medel 375,5 → 339,8 (−9,5 %). `oppen6`, två par: 7,8 och 7,9
  före, 7,9 och 7,9 efter.

**Förbehåll:**
- Referensträdet gick 5–10 ms långsammare än i mätningen för 0436 samma
  förmiddag; jämförelsen är parvis och håller i varje par (−8 till −13 %).
- Den vakt- och dödsgren som går genom `Body.step` (`ST_GUARD_*`)
  inträffade inte i `kroppkoll`-körningarna utöver de åtta döda; den
  läser och skriver nu genom egenskaperna.

### Beslutens tillstånd i tabellen (0436)

P12, E5. Bitlik. Farten oförändrad.

**Ändringen.**
- `fauna_tabell.py` får kolumnslag: `TAL`, `BOOL`, `ANSPRAK` (anspråkets
  namn lagrat som kod) och `VALFRITT` (tal eller `None`, lagrat som NaN).
  `egenskap(k, slag)` gör egenskapen, så att den som läser fältet får
  samma typ som när det var ett attribut. Anspråkens koder
  (`ANSPRAK_NAMN`) flyttar hit från `beslut_karna.py`.
- Åtta kolumner: `_vilar`, `_sover`, `_vackt`, `_mate_search`,
  `_sittande`, `_bunden_namn`, `_bunden_baring`, `_bunden_heading`.
- `beslut_karna.valj_alla` får djurens rader och fyller kärnans indata ur
  dem. `Population._beslut_i_karna` skriver vinnaren och den bundna
  bäringen i kolumnerna för alla djur före slingan och `_vackt` efter den,
  så att instrumentens krok ser samma läge som i `plan_actions`.

**Mätt:**
- `beslutkoll.py`, `oppen6`, 150 prov vart femte tick: frö 1 ostörd 7 158
  djurtick, frö 2 störd 7 371, 0 fel i båda. Verktyget jämför typen också,
  så egenskaperna ger samma typer som referensvägen skriver.
- Bitprovet mot ff3f4a4: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen lika.
- Farten, växelvis, tre omgångar, 3 000 djur: 367,9, 368,6, 370,0 ms per
  tick före; 368,0, 365,6, 369,4 efter.

### Läget läses samlat ur kolumnerna (0435)

P12, E5. Bitlik. **Ingen mätbar skillnad i fart.**

**Ändringen.**
- `FaunaTabell.rader(djur)` ger raderna för en lista djur, i deras
  ordning. Lösa rader har numret −1, och ett sådant djur i listan ger ett
  fel i stället för att läsa fel rad.
- 22 uppräkningar i `population.py` av formen
  `np.fromiter((a.x for a in alive), …)` och `np.array([a.x for a in ag])`
  läser `T[rader, K_X]`.
- Rörelsens och betets insamling tar läget ur tabellen före slingan, och
  `beslut_karna.valj_alla` får det som en array.
- Skrivningarna i rörelsepasset görs som förut, djur för djur: betet läser
  andra djurs lägen (`_strid_om_betet`) mellan flytten och nästa djurs tur.

**Mätt:**
- Bitprovet mot 3781897: diff 0 i alla fyra körningarna, invariantsviten
  godkänd. `dumpkoll.sh`: 15 arrayer bitvis lika, pop- och livsloggen
  lika. `beslutkoll.py` störd, 120 prov: 0 fel. Radernas bokföring, 720
  tick: 0 fel.
- `lasningar.py`: fältläsningarna på `Agent` går från 361 till 314 per
  djurtick.
- Farten, tre träd växelvis, tre omgångar, 3 000 djur, lugn maskin:

  | träd | ms per tick |
  |---|---|
  | före tabellen (3781897) | 360,4, 361,0, 361,8 |
  | 0434 | 365,4, 368,3, 366,2 |
  | 0435 | 365,1, 369,7, 365,5 |

  0434 kostar alltså 1,5 %, inte 2,3 % som den första mätningen gav, och
  0435 ändrar ingenting: uppslaget av raderna per läsning kostar lika
  mycket som egenskapsläsningarna det ersätter.

**Förbehåll:** två tidigare mätomgångar gjordes medan en annan session
körde på maskinen och är strukna (samma träd gav 357–410 ms). I `oppen6`
mättes 0434 till 7,65 → 7,85 ms per tick (+2,6 %); 0435 är inte mätt där.

### Faunans tillstånd i en tabell (0434)

P12, E5 påbörjad. Användarens beslut 6 december efter E4a: lagringen
först (`docs/varldens-skala.md` 2.5, "Lagringen"). Bitlik. **Långsammare
under vägen, som mätt i förväg.**

**Mätt före** (commit 3781897): insamlingen ur djuren har ett golv på
75–100 ns per fält och djur, och en läsning ur en array kostar Python
omkring 50 ns mot attributets 9.

**Ändringen.**
- `fauna_tabell.py`: `FaunaTabell.T`, float64, en rad per djur och en
  kolumn per fält i `KOLUMNER`. Rader delas ut med `ta` och lämnas med
  `slapp`; tabellen växer genom fördubbling och pekar då om djuren.
- `Agent` får sin rad i `__new__` (en egen lös rad), och fälten i
  `KOLUMNER` är egenskaper som läser `self._T.item(self._rad, k)`.
- `Population.ft` är populationens tabell. Djuret får sin rad där det
  förs in i `_slot_to_agent` (födsel, grundare, invandring) och lämnar den
  där det tas bort (död, utvandring).
- Första kolumnerna: `x`, `y`, `heading`.

**Mätt:**
- Radernas bokföring, varje tick: alla djur i populationen har en egen
  rad i populationens tabell och ingen rad har två ägare. `oppen6` 2 160
  tick med 102 nya och 51 borttagna djur, och 3 000 djur i 30 tick där
  tabellen växte från 256 till 4 096 rader: 0 fel.
- Bitprovet mot 3781897: diff 0 i alla fyra körningarna, invariantsviten
  godkänd.
- `dumpkoll.sh`: 15 arrayer bitvis lika i båda världarna, pop- och
  livsloggen lika.
- `beslutkoll.py` (störd, `oppen6` frö 3, 120 prov): 0 fel. Den
  djupkopierar populationen, så kopian får sin egen tabell.
- Farten, växelvis, två omgångar, 3 000 djur: 364,9 och 363,1 ms per tick
  före, 372,6 och 372,4 efter (+2,3 %). Ommätt i 0435 med tre omgångar:
  361,1 → 366,6 (+1,5 %). `lasningar.py`: `x` och `y` läses
  17,5 gånger var per djurtick och `heading` 8,7.

**Förbehåll:** en grund kopia av ett djur (`copy.copy`) delar rad med
originalet. Inget i trädet gör en sådan; verktygen kopierar kroppen eller
hela populationen.

### Valet och efterarbetet i en kärna (0433)

P12, etapp E4a (`docs/varldens-skala.md` 2.5). Prestanda och bitlik.
**Utfallet är ingen vinst med 3 000 djur.**

**Ändringen.**
- `Agent.plan_actions` är delad. `_plan_fore_valet` är steg 2–9
  (temperaturen, grannen, minnena, sällskapsbehovet, anspråken), flyttade
  oförändrade, och båda vägarna anropar den. Valet (`_valj_anspravk`) och
  efterarbetet står kvar i `plan_actions`, som äger semantiken.
- `beslut_karna.py`: anspråken packas till en array (djur × anspråk ×
  fält) med namnen som koder. `valj_kernel` gör `styrning.valj`, den
  vilandes filter och kandidaterna. `np.cos` och `np.sin` räknas i numpy
  över hela matrisen. `vag_kernel` gör vägkostnaden (med
  `kostnad_vag_kernel`), profilen, bundenhetens marginal, `thrust_min` och
  `explore_mult`, väckningen, den vilandes nollor, födan under djuret och
  per sektor, och utforskningens dämpning.
- `Population._beslut_i_karna` samlar anspråken djur för djur, anropar
  kärnorna och skriver utfallet i djuren i samma följd som `plan_actions`,
  med kroken `EFTER_VALET` (0432) på samma ställe.
- `BESLUT_I_KARNA = False` väljer referensvägen. Den används också på
  torus och utan vatten.

**Varför valen kan göras efteråt.** Inget i `_plan_fore_valet` läser ett
annat djurs `_sittande`, `_bunden_*`, `_vackt` eller `_dir_*`, och inget i
planvägen drar slumptal.

**Mätt, bitlikheten:**
- `runs/takter/beslutkoll.py` (det nya E0-verktyget för besluten) kopierar
  populationen, kör steget med `plan_actions` på kopian och med kärnan på
  originalet, och jämför planen och fjorton fält per djur bitvis och med
  typ, vad kroken ser, och tillståndet efter steget. Med `STOR=1` får båda
  sidor påhittade anspråk på flykt, jakt och parning, djur utan sektorer
  och djur utan födoaggregat. 0 avvikelser i alla:

  | körning | djurtick | grenar utöver vardagen |
  |---|---|---|
  | `oppen6` frö 1, 90 dygn, vart tredje tick | 40 703 | svält 226, nedkylning 27, parning 7, väckta 223 |
  | `oppen6` frö 3, störd, 90 dygn, vart tredje | 32 804 | flykt 1 298, parning 671, jakt 669, svält 277, utan sektorer 891 |
  | `oppen6-256` frö 2, 30 dygn, vart sjätte | 10 442 | svält 54 |
  | 3 000 djur, frö 1, tio prov | 30 448 | svält 30, nedkylning 13 |
  | 3 000 djur, frö 2, störd, åtta prov | 24 253 | flykt 1 065, jakt 412, parning 397, utan sektorer 696 |

  Den bundna bäringen var kandidat i ungefär hälften av djurticken och stod
  kvar i knappt hälften av dem.
- Verktyget prövat: med referensvägen på båda sidor (`SJALV=1`) ger det 0,
  och en ulp inlagd i ett djurs `explore_drive` upptäcks.
- Bitprovet mot 0239fc6 ger diff 0 i alla fyra körningarna (87, 86, 83 och
  33 rader, med `--stats`), invariantsviten godkänd.
- `dumpkoll.sh`: 15 arrayer bitvis lika i båda världarna, pop- och
  livsloggen lika.

**Mätt, farten** (referensträdet mot arbetsträdet, växelvis, två omgångar):
- 3 000 djur: 362,2 och 361,1 ms per tick före, 364,6 och 363,8 efter.
- `oppen6`, 56 djur, 1 200 tick: 8,0 och 8,0 före, 7,7 och 7,6 efter.
- Beslutspasset med 3 000 djur: 86–92 ms per tick före, 92 efter. Kärnorna
  tar 1,8 ms av dem, insamlingen ur djuren omkring 20 ms (6 µs per djur:
  radens attribut 1,8, sektorfälten 0,8, `hunger` 0,6, kroppens djup 0,6,
  `np.array` 0,45), och tillbakaskrivningen omkring 3 µs per djur.

**Slutsats.** Valet i Python kostade lika mycket som att bära tillståndet
till och från kärnan, och hälften av djuren vilar utan vinnare. Samma
lärdom som mikroprovet 5 december och 0413. Kärnan står kvar som förval
därför att E4b–E4d och E5 bygger på den och bitprovet då vaktar den; den
kostar inget mätbart. Vad som tar bort transporten står i grunddokumentet.

**Förbehåll:**
- Verktyg som lindar `Agent._valj_anspravk` eller `_kostnad_vag`
  (`runs/takter/vilbeslut.py`, `perklass.py`, `runs/p0395/tid.py`,
  `runs/malavstand/probe_mal.py`, `runs/kalender/prof.py` nämner dem) ser
  inte kärnvägen och ska sätta `BESLUT_I_KARNA = False`. De är inte
  genomgångna.
- Den första `beslutkoll`-körningen i `oppen6-256` dog utan utskrift när
  tretton processer gick samtidigt. Ensam gick den igenom. Orsaken är inte
  fastställd; minnet är det troliga (verktyget djupkopierar världen).
- Flykt, jakt och parning med partner i sikte är bara prövade med
  påhittade anspråk, eftersom scenarierna har växtätare.

### Bokföringen av valet i en krok (0432)

P12, förarbete till E4a. Instrument och bitlik.

**Vad som var fel.** `run_headless.instrument_steering` (`--stats`) bokförde
vinnaren, bytena och riktningsfördelningen genom att linda
`Agent._valj_anspravk`. En kärna som gör valet för alla djur går förbi den
metoden, och bokföringen hade tystnat utan att något gick sönder.

**Ändringen.** `agent.EFTER_VALET` är en krok, `None` utan instrument.
`plan_actions` anropar den med `(djuret, vinnarens namn)` direkt efter
`_valj_anspravk`, alltså i samma läge som lindningen läste djuret:
`_sittande`, `_bunden_*` och `_dir_prof` gäller den här ticken, `_dir_food`
ännu den förra. Instrumentet sätter kroken i stället för att linda metoden.
Lindningen av `_samla_anspravk` står kvar.

**Mätt:** bitprovet mot 0239fc6 ger diff 0 i alla fyra körningarna (87, 86,
83 och 33 rader, med `--stats`), invariantsviten godkänd.

### Tuggorna för alla djur i en kärna (0431)

P12, etapp E3 fortsatt. Prestanda och bitlik.

**Mätt före** (`cprofmanga.py`, 3 000 djur, efter 0430). Betet efter
steget (`Agent._efter_rorelsen`) tog 23 % av tiden, varav anropskedjan för
tuggan 14 %: `World.consume_food` → `Population.consume_food` →
`_consume_flora_from_store` med cellens uppslag, tätheten i numpy och
tuggkärnan, omkring 70 µs per tugga.

**Ändringen.**
- `Agent._perform_feeding` är delad i `_bete_begaran` (vad djuret vill ta;
  läser bara den egna kroppen) och `_bete_efter` (gå till betet, smälta,
  tarmen). Den hela vägen står kvar och äger semantiken.
- `Population._bete_alla` räknar alla djurs begäran och tar sedan
  tuggorna i `fauna_karnor.bete_alla_kernel`, i djurens ordning. Kärnan gör
  det `consume_food` gör: värdeordningen mellan kadaver och blad, tätheten
  i den egna cellen med numpys parvisa summa, tuggans tak och kadavrets
  uttag med kvävet och avaktiveringen. Den anropar 0410:s tuggkärna för
  bladen.
- `phenotype.tuggans_matt` ger munnens bredd, tuggans tak och tuggningens
  takt. `tugga_kg` och `intagstakt_kg_min` läser dem därifrån med samma
  uttryck som förut.

**Varför ordningen kan delas.** Tuggan läser och skriver bladen, cellernas
skottförråd och kadavret. Smältningen skriver förnan och den fria näringen.
Två ställen möts:
- **En planta som dör av betet** faller till förnan och lämnar sin näring.
  Kärnan stannar efter den tuggan, så att plantan frigörs före nästa djurs
  tugga. Skrivningarna till förnan och näringen skjuts upp till djurets tur
  (`uppskjut` i `_staende_dod_faller` och `_release_flora_slot`), så att de
  hamnar i samma ordning som exkrementen.
- **Den diande ungens position** läser moderns plats efter hennes
  betesvandring. Den görs fortfarande djur för djur, efter tuggorna.

**Mätt:**
- `runs/takter/betekoll.py` (det nya E0-verktyget för betet) kopierar
  populationen och kör ett steg med båda vägarna. Kopiorna störs lika:
  - kadaver i djurens celler och kadaverkost för var tredje djur, så att
    kadavret tas före bladen;
  - små plantor utan rot i var fjärde djurs cell, så att tuggan dödar dem.
  Efter steget jämförs store, världens fält och djurens tillstånd bitvis.
  Sex prov i `oppen6`, 0,05–0,17 kg kadaver ätet och 0–2 plantor dödade
  per prov, gav 0 avvikelser.
- Bitprovet mot eb182bb ger diff 0 i alla fyra körningarna.
- `dumpkoll.sh` visar sluttillståndet bitvis lika.
- `oppen6-256` med 3 000 grundare, 480 tick med `--stats`: utskriften är
  lika.
- Med 3 000 djur gick tiden från 429 till 380 ms per tick (−12 %), två
  omgångar var, växelvis. Rökprovet gick från 22,9 till 20,6 ms per tick.

**Förbehåll:** mätverktyg som kopplar in sig i `_consume_flora_from_store`
(`betesmatt.py`, `svaltmatt.py`, `malvag.py`, `tuggkoll.py`) sätter nu
`BETE_ALLA_I_KARNA = False` och mäter på den gamla vägen.

### Följandets siktprov samlat (0430)

Prestanda och bitlik. Det första steget efter beslutet 6 december att
fortsätta P12.

**Mätt före** (`runs/takter/cprofmanga.py`, `oppen6-256` med 3 000
grundare, 48 tick). `_folj_uppbrotten` tog 20 % av tiden. Siktprovet
gjordes par för par: för varje kandidat och kamrat anropades
`_siktlinjens_tal`, `_ogats_kod`, `cell_of_many` och `flatnonzero` var för
sig, 146 000 gånger på 48 tick.

**Ändringen.** Paren samlas för hela gruppen av kandidater med samma
synvidd. Därefter räknas avståndet, kamratens cell, cellens kolumn i
grannskapet och siktlinjens tal med ett anrop var över alla par. Alla
stegen räknas element för element (heltal, `hypot`, jämförelser), och
paren läggs till i samma ordning som förut, så D- och S-summorna blir
desamma.

**Mätt:**
- Bitprovet mot 7ebdf10 ger diff 0 i alla fyra körningarna, och
  `dumpkoll.sh` visar sluttillståndet bitvis lika (15 arrayer i
  `oppen6-256` och `oppen6`, pop- och livsloggen lika).
- Med 3 000 djur gick det från 500 till 419 ms per tick (−16 %), två
  omgångar var, växelvis.
- Rökprovet gick från 23,7 till 19,9 ms per tick.

### Den torra vägen i en kärna (0429)

Prestanda och bitlik. `Population._torr_vag` (0427) förde kedjan cell för
cell i en Python-slinga, 0,15–0,27 ms per anrop och 1,4 ms per tick i
`oppen6` (cProfile, 1 000 tick). Slingan går nu i
`fauna_karnor.torr_vag_kernel`, med samma logik element för element.
Numpyvägen står kvar som referens bakom `TORR_VAG_I_KARNA`.

**Mätt:**
- Samma utfall som numpyvägen på 200 slumpvisa grannskap.
- 0,145 → 0,009 ms per anrop vid fem djur.
- Bitprovet (`runs/takter/bitprov.sh` mot 0428, fyra körningar) ger diff
  0 i alla.
- Rökprovet tog 26,7 → 25,0 ms per tick, två körningar var, växelvis
  under samma last (åtta långkörningar i bakgrunden).

### Följarna prövar vägen (0428)

Förbehållet i 0427: följarna gick till ledarens målcell utan att pröva om
de själva nådde den. De kunde då stå vid en strand som budgetens djur
gjorde före 0427.

**Ändringen** (`Population._folj_uppbrotten`): kandidatens torra celler
räknas med `_torr_vag`. Bara en kamrat vars målcell finns bland dem kan
väljas som ledare. Når kandidaten ingen står den kvar, också när Pillots
takt säger följ. Takten själv är oförändrad: D och S räknar alla kamrater
djuret ser gå och stå.

**Mätt** (`oppen6`, ett år, frö 1–12, `betesmatt.py`, mot 0427). Rökprovet
och invariantsviten är godkända.

| | 0427 | 0428 |
|---|---|---|
| följare per tick | 0,117 | 0,101 |
| svältdöd, summa | 512 | 420 |
| svältdöd per djurår | 0,55 ± 0,04 | 0,47 ± 0,04 |
| medelbestånd | 78,7 ± 3,8 | 77,1 ± 5,2 |
| skada i strid | 341 | 371 |
| intag per djur och tick, g | 1,40 | 1,48 |

- Svälten per frö: 28, 47, 30, 42, 24, 40, 42, 33, 20, 35, 47, 32, mot
  36, 41, 31, 53, 31, 60, 36, 45, 33, 31, 71, 44.
- Skillnaden per djurår är omkring 1,4 standardfel, alltså svag.

**Förbehåll:** att en följare stod vid stranden mättes inte direkt före
ändringen. Effekten på svälten kan vara brus.

### Budgetens mål kräver torr väg (0427)

Funnet under natten 6 december, när svälten mättes. Planen var att
bygga hungern ur tarmen, men det visade sig vara fel spår.

**Vem som svälter** (`runs/takter/svaltmatt.py`, `oppen6`, ett år, frö
1–6, koden vid 0425, `runs/natt-svalt/svalt-0425-*`). Det är veckan före
döden för de 336 svältdöda, mot ett slumpvis levande djur vid samma tick:

| | svältdöda | levande |
|---|---|---|
| hunger, veckans första och sista dygn | 0,90 → 0,99 | 0,53 → 0,53 |
| reservens fyllnad | 0,10 → 0,015 | 0,47 → 0,48 |
| intag, g per dygn | 21 | 33 |
| flocken vinner | 3 % | 7 % |
| födosök och svält vinner | 63 % | 35 % |
| intag genom aptit när budgeten låter dem gå till ett mål, median | 0,0 | 0,59–0,69 |

Hungern hade alltså redan vunnit. Djuren som svälter är inte flockande
djur som bryter upp för sent (öppna punkten från 0425). De är hungriga
djur som går mot ett mål och inte får något.

**Varför** (`runs/takter/malvag.py`, frö 6, ett år, 5 607 tick där ett
djur med hunger över 0,8 hade ett mål att gå till):
- Djuret nådde målcellen i 28 % av fallen och gick i median ingenting.
- Vatten djupare än kroppen låg på linjen till målet i 72 % av fallen.
  Där stod djuret still i 99,6 %, mot 2,6 % när linjen var fri.
- Rörelsen stannar där vattnet blir djupare än kroppen (0219). Budgeten
  räknade färden längs en rak linje och såg inte sjön, och sjöarna är 15 %
  av `oppen6`. Djuret valde samma mål bortom sjön tick efter tick, stod
  vid stranden på avbetad mark och svalt.

**Ändringen** (`Population._torr_vag`):
- En cell kan bli mål, för födan och för värmen, bara om djuret når den
  utan att vada djupare än sig självt.
- Vägen är siktlinjens kedja (`_sikt_kedja`): en cell nås när den själv
  och föräldern på ringen innanför nås. Djuret ser vattnet mellan sig och
  målet.
- Efter ändringen fanns 622 sådana tick i frö 6. Djuret nådde målcellen
  i alla och fick i median hela aptiten.

**Mätt** (`oppen6`, ett år, frö 1–12, `betesmatt.py`, mot 0426).
Rökprovet och invariantsviten är godkända.

| | 0426 | 0427 |
|---|---|---|
| medelbestånd (± medelfel) | 60,9 ± 3,6 | 78,7 ± 3,8 |
| slutbestånd | 59,1 ± 5,6 | 78,4 ± 6,1 |
| svältdöd, summa | 493 | 512 |
| svältdöd per djurår | 0,68 ± 0,07 | 0,55 ± 0,04 |
| skada i strid | 319 | 341 |
| intag per djur och tick, g | 1,50 | 1,40 |
| kamrat inom 10 m | 19,8 % | 23,1 % |

- Slutbeståndet per frö: 92, 112, 64, 74, 82, 100, 103, 69, 41, 81, 70,
  53, mot 50, 96, 50, 48, 55, 79, 77, 54, 55, 36, 78, 31.
- Fler djur lever, och svälten i antal är densamma.

**Förbehåll:**
- Kedjan följer cellerna närmast den raka linjen. Rörelsen går den
  verkliga linjen och kan i sällsynta fall snudda vid en vattencell som
  kedjan inte ser. Efter ändringen hade 0,3 % av de hungriga djurens
  linjer vatten.
- Djuret går inte runt sjön. Celler bortom vatten är inga mål, också när
  vägen runt är kort. Det är vägvalet, som inte finns.
- Följarna (0425) går till ledarens målcell utan egen prövning av vägen.

### Värmens mål ur budgeten (0426)

Den näst sista delen av P5 punkt 3, enligt formen i
`docs/synens-axlar.md` 10b ("Målet väljs av budgeten", 25 september).
Nattens plan, 6 december.

**Före:** när termoregleringen eller nedkylningen vann gick djuret längs
den lokala temperaturgradienten. Inom synvidden skiljer den tusendelar av
en grad, så kursen var i praktiken slumpmässig (mätt i "Målavståndet för
föda och värme").

**Nu** (`Population._budget_mal_varme`, efter födans mål):
- Målet är cellen inom synvidden där `G(c) − E_färd(c)` är störst.
- `G(c) = min(P_gen, K · max(0, T_c − T_0)) · (dt − d/v_färd)` är den värme
  djuret slipper producera under resten av ticken.
- `E_färd = cot · M · d` är färdens kostnad.
- `K` och `P_basal` räknas med kroppens uttryck på den våta massan.
- Är ingen cell bättre står djuret kvar (`_mal = ()`) och betar där.
- I `oppen6` skiljer temperaturen 0,2 °C över hela världen, och vid
  21 °C täcker basalvärmen förlusten. I frö 1 under en månad stod djuret
  kvar i alla 4 156 fall.

**Mätt** (`oppen6`, ett år, frö 1–12, `runs/takter/betesmatt.py`, mot
0425). Rökprovet och invariantsviten är godkända.

| | 0425 | 0426 |
|---|---|---|
| svältdöd, summa (medel ± medelfel per frö) | 680 (56,7 ± 5,9) | 493 (41,1 ± 4,2) |
| skada i strid | 328 | 319 |
| slutbestånd, medel ± medelfel | 65,8 ± 4,7 | 59,1 ± 5,6 |
| intag per djur och tick, g | 1,35 | 1,50 |
| tuggor under halva aptiten | 21 % | 18 % |
| kamrat inom 10 m | 17,5 % | 19,8 % |

- Svälten per frö (0425 → 0426): 27 → 49, 62 → 31, 62 → 24, 55 → 48,
  35 → 29, 95 → 62, 75 → 43, 42 → 36, 38 → 19, 64 → 45, 82 → 68,
  43 → 39. Lägre i elva frön av tolv.
- Skillnaden i summa är omkring två standardfel.
- Slutbeståndet sjönk något, inom bruset.

**Förbehåll:**
- Varför djur som står kvar svälter mindre är inte isolerat. De går
  mindre, och de står där betet räknas.
- I `oppen6` är vinsten alltid noll. Formen är inte prövad där
  temperaturen skiljer mer, till exempel i `oppen6-256` med höjdklimatet
  (−1,1 °C på högsta punkten).

### Flocken följer uppbrotten (0425)

Användaren 6 december: bygg flocken som flyttar till nytt bete som grupp.
Det var den öppna punkten från 0424, och den är steg c i flockningen ur
beteenden (`docs/synens-axlar.md` 11, punkt 4–5, beslutat 4 december).

**Källan kontrollerad.** Pillot m.fl. 2011 (`refs/pillot-2011.pdf`),
ekvation 1 och figur 3G: `μ(D, S) = α · D^β / S^γ` med α = 0,19 s⁻¹,
β = 1,16 och γ = 0,6. S räknar den som väljer, så i ett par är D = S = 1.
95 % följde inom tolv sekunder.

**Byggt** (`Population._folj_uppbrotten`, efter `_budget_mal`):
- Ett djur som budgeten skickar till en annan cell bryter upp.
- Ett vaket, sällskapligt djur med ett vardagligt vinnande anspråk, som
  ser en kamrat bryta upp, följer med sannolikheten `1 − exp(−μ · 3600 s)`.
- D och S viktas med affiniteten.
- Kontakten är synvidden och siktlinjen just nu.
- Följandet går i kedja genom gruppen, med ett fast tal per djur och tick
  (splitmix, `_folj_tal`), till fixpunkten.
- Följaren går till den ätbara planta i målcellen hos den kamrat den har
  starkast affinitet till, närmast sig själv.

**Mätt** (`oppen6`, ett år, sex frön, `runs/takter/betesmatt.py`, mot
0424; närheten var 24:e tick). Rökprovet och invariantsviten är godkända.

| | 0424 | 0425 |
|---|---|---|
| uppbrott per tick | 0,83 | 0,83 |
| följare per tick | — | 0,20 |
| närmaste artfrände, kvartiler, m | 4,1 / 18,6 / 45 | 1,0 / 15 / 40 |
| kamrat (affinitet ≥ 0,5) inom 10 m | 14 % | 18 % |
| svältdöd, summa | 343 | 336 |
| skada i strid | 153 | 160 |
| slutbestånd, medel | 66 | 65 |
| intag per djur och tick, g | 1,51 | 1,42 |

- Svälten per frö (0424 → 0425): 59 → 27, 70 → 62, 31 → 62, 69 → 55,
  48 → 35, 66 → 95. Inom bruset.
- Under flock, sällskap och värme är intaget genom aptiten oförändrat
  0,20–0,27 (frö 1, ett kvartal).

**Varför det inte hjälper** (frö 1, ett kvartal):
- Bland flockande, sällskapssökande och värmesökande djur som fick under
  halva aptiten fanns ett födosöksanspråk i 97 % av fallen.
- Dess styrka var 0,24 i median mot vinnarens 0,51.
- Födosökets styrka är `Body.hunger`, som läser reserven och kroppen och
  inte att tickens tugga blev för liten.
- Den som betar för lite bryter alltså inte upp, och då finns inget
  uppbrott att följa. Det står som öppen punkt.

**Förbehåll:**
- Synkroniseringen av vila och bete (punkt 4) är inte byggd, bara
  uppbrotten.
- Avståndet räknas utan torusvikning. De öppna scenarierna har ingen
  torus.

### Betet ur tuggan (0424)

Steg 3 i planen efter 0422 (användaren 5 december), P5 punkt 3. Formen
beslutades 25 september och skrevs ut 28 november
(`docs/synens-axlar.md` 10, "Ätandet").

**Före:**
- Uttaget av växtmassa kapades av Hollings typ II mot massan i en svept
  kapsel, `2·r·L + π·r²`, med bansträckan 868 m per tick.
- Konstanterna `graze_take_frac` och `graze_handle_h` var kalibrerade mot
  en sjucellsskiva och medianmassan 1,2 kg (0171–0176).
- Kapseln täckte omkring sju cellareor. Därför fick ett djur nästan full
  aptit var det än stod.

**Nu:**
- Uttaget är högst `I(M, ρ_åtk) · t_bete`.
- `I` är Shipleys intagstakt (`phenotype.intagstakt_kg_min`).
- `ρ_åtk` är bladen ovanför meristemrefugen i djurets cell, per m², läst
  färskt vid varje tugga.
- `t_bete` är ticken minus tiden att gå tickens sträcka i färdfart.
- Det är samma intagstakt och täthet som tidsbudgeten väljer målet med
  sedan 0374.
- `graze_take_frac`, `graze_handle_h`, `graze_reach_k` och `_svept_yta`
  utgick.
- `forage_path_rate` står kvar för rörelsearbetet.
- Taket räknas före vägvalet mellan numpy och kärnan, så båda vägarna får
  samma `amt`. `tuggkoll.py`: 17 591 tuggor, fel 0.

**Mätt:** `oppen6`, ett år, sex frön, `runs/takter/betesmatt.py`, mot 0423.
Rökprovet och invariantsviten är godkända.

| | 0423 | 0424 |
|---|---|---|
| svältdöd, summa | 273 | 343 |
| skada i strid | 189 | 153 |
| slutbestånd, medel | 80 | 66 |
| intag per djur och tick, g | 1,65 | 1,51 |
| rörelsens steg per djur och tick, cellbredder | 0,047 | 0,034 |
| tuggor där taket binder | 3,5 % | 28 % |
| tuggor under halva aptiten | 4,1 % | 20 % |

- Svälten per frö (0423 → 0424): 41 → 59, 56 → 70, 53 → 31, 34 → 69,
  27 → 48, 62 → 66.
- Slutbeståndet per frö: 81 → 85, 100 → 100, 55 → 25, 74 → 50, 67 → 59,
  100 → 74.
- `ρ_åtk` vid tuggan är 30–40 g/m² i median och 1,6–14 g/m² i den tionde
  percentilen.
- Betestiden är 60 minuter i median: färden tar sekunder.

**Vem som får för lite** (frö 1, ett kvartal, intaget genom aptiten,
0423 → 0424):

| | 0423 | 0424 |
|---|---|---|
| står och betar (budgeten) | 0,98 | 0,78 |
| går till målet (budgeten) | 0,94 | 0,47 |
| flock | 0,82 | 0,21 |
| sällskap | 0,92 | 0,27 |
| värme | 0,96 | 0,24 |

Djur under flockens, sällskapets och värmens anspråk står 41 % av
tuggorna. De betar där gruppen står, och där är betet ofta uppätet. Att
flocken flyttar till nytt bete som grupp finns inte. Det står som öppen
punkt.

**Förbehåll:**
- Ticken i rökprovet tog 21,1 ms mot 19,2 ms för 0423, en körning var.
  Tätheten räknas med numpy för plantorna i cellen vid varje tugga.
  Skillnaden är inte mätt mot bruset.
- Cellens yta räknas som `LENGTH_UNIT_M²`, samma som budgeten.

### Bara det stående djuret går till betet (0423)

Steg 2 i planen efter 0422 (användaren 5 december): förstå varför
svältdöden föll med två tredjedelar i 0418, innan betet ur tuggan byggs.

**Mätverktyget** `runs/takter/betesmatt.py` kopplar in sig i en körning
utan att ändra den. Dödsorsaker och slutbestånd blev desamma som i de
vanliga körningarna. Per tugga mäter det aptiten, Hollings tak, det
ätbara i betesfönstret och det som togs. Per djur och tick mäter det
rörelsepassets förflyttning, uppdelad efter vinnande anspråk och
tidsbudgetens beslut.

**Fynd 1, fönstret.** Med 0417 tog fönstret slut före taket i 2,5 % av
tuggorna, och det ätbara i fönstret var då 0 g varje gång. Djuret stod i
cellens mitt i ett avbetat fönster. Med 0418 hände det i 0,04 %.

**Fynd 2, en bugg i 0418.**
- Rörelsepassets förflyttning per tick föll från 0,047 till 0,029
  cellbredder.
- När flockning, sällskap eller värme vann stod djuren helt still i
  73–79 % av tickarna, mot 11–21 % med 0417.
- Drivkraften, tillåtelsen att röra sig, tröttheten, svagheten, vattnet
  och marschfarten var desamma i båda versionerna.
- Rörelsen själv gav noll steg i bara 2,6 % av fallen. Det var betet
  efteråt som flyttade tillbaka djuret: närmaste plantan var ofta den
  djuret stod vid före steget.
- Av 24 228 betesvandringar efter en förflyttning (`oppen6` frö 1, 1 500
  tick) gick 16 828 (69 %) tillbaka till exakt startpunkten och 86 % bakåt
  mot färdriktningen.
- Djuret betalade för steget och drogs tillbaka utan kostnad. Det band
  det vid födan.

**Ändringen:** `_perform_feeding` får veta om djuret gick under ticken,
alltså om rörelsens fart var större än noll. Bara ett djur som inte gick
flyttas till betet. Ett djur som gick betar de närmaste plantorna där det
hamnade och står kvar där. Efter ändringen gick ingen av 19 776
betesvandringar efter en förflyttning.

**Mätt:** `oppen6`, ett år, sex frön, med `betesmatt.py`. Rökprovet och
invariantsviten godkända.

| | 0417 | 0418 | 0423 |
|---|---|---|---|
| svältdöd, summa | 394 | 142 | 273 |
| skada i strid | 142 | 190 | 189 |
| slutbestånd, medel | 81 | 87 | 80 |
| intag per djur och tick, g | 1,55 | 1,63 | 1,65 |
| rörelsens steg per djur och tick | 0,047 | 0,029 | 0,047 |
| tuggor under halva aptiten | 5,4 % | 1,2 % | 4,1 % |
| tuggor i ett tomt fönster | 2,5 % | 0,04 % | 1,4 % |

- Ungefär hälften av 0418:s minskning av svälten var bindningen.
- Det som står kvar, −31 % mot 0417, följer av att det stående djuret
  flyttar fönstret med födan.
- Striderna står kvar på 0418:s nivå, +33 % mot 0417. Det är inte
  isolerat.
- Svälten per frö (0417 → 0423): 70 → 41, 79 → 56, 47 → 53, 88 → 34,
  22 → 27, 88 → 62.

**Förbehåll:**
- Ett djur som gått kan fortfarande dras tillbaka av betet om rörelsen
  stoppades av vatten i första delsteget. Farten är då noll och djuret
  räknas som stående.
- De sex 0418-körningarna i tabellen är de från steg 2. 0419–0422 ändrar
  inte banan.

### Invandrade och utvandrade i räknaren (0422)

*Instrumentpatch.* Användaren 5 december: står de invandrade under `born`?

Det gör de inte. `born` var `Population._births_total`, alltså födslarna
ur `_step_births`. `dead` var dödsfallen ur `_step_deaths`. Invandrarna
sätts in i `_step_invandring` och utvandrarna tas bort i rörelsesteget,
och ingen av dem räknades i bilden. `pop` gick därför inte att stämma av
mot räknarna.

Livsloggen (`--life-log`) skriver däremot en invandrare som en födsel
utan förälder. Därför gav räkningen av livsloggens händelser i 0418
omkring 2 300 födslar på sex frön, mot 426 i räknaren. Slutsatserna där
lästes ur dödsorsakerna och påverkas inte.

**Ändringen:** protokoll 27 lägger två skalärer i bildrutan,
`invandrade_total` och `utvandrade_total`, ur `_n_invandrare` och
`_n_utvandrare`. Räknarraden visar dem och blir svensk:
`djur`, `födda`, `döda`, `invandrade`, `utvandrade`.

**Prövat:**
- I headless Firefox efter 2 989 tick: 40 grundare + 46 födda − 21 döda +
  69 invandrade − 50 utvandrade = 84, som djuren i bilden. Självtestet
  godkänt.
- Bitprovet (fyra körningar): noll skillnad.

### Kronskiktets lyft tonas in från kameran igen (0421)

Användaren 5 december, med kameran i ett djur: djuret och växterna omkring
det ser nedsjunkna ut, och kameran visar delvis vad som finns under marken.
Detsamma iakttogs i 0365 och stod som öppen punkt: *ska djuren stå i
kronskiktet, och ska lyftet tunnas ut nära kameran där plantorna ritas?*

**Orsaken:**
- Kronskiktet (0357) lyfter den ritade marken till cellens bladviktade höjd
  gånger täckningen.
- I 0357 tonades lyftet in mellan 15 och 120 m. I 0359 fick kronskiktet
  bära den bladyta som inte ritas, och övertoningen togs bort.
- Plantor med fler skott än taket och breddningen rymmer lämnar en rest
  även intill kameran, och den lyfter ytan där.
- Plantorna och djuren står på `hojdM`, under ytan.

Mätt i headless Firefox, `oppen6` frö 1, med kameran i två djurs ögon, 20 s
vardera. Lyftet vid ögat var 0,3 cm respektive 10 cm i median, med p90 6
respektive 16 cm. Ögat satt 17–19 cm över `hojdM` och hamnade under den
lyfta ytan i 20 av 1 200 bilder hos det andra djuret.

**Ändringen:** lyftet tonas in mellan 15 och 120 m från kameran igen,
`smoothstep` på avståndet i terrängens hörnskuggare (`LYFT_NARA_M`,
konvention som i 0357). Täckningens ton och ljus (0359) är oförändrade.
Nära kameran bär kronskiktet alltså den bladyta som inte ritas bara i
markens ton och ljus. Där står plantorna och djuren på marken och syns
hela.

**Prövat:** bild från 0,5 m vid ett djur (`runs/bild3d/p0421/nara-efter.png`).
Plantornas stjälkar når marken intill kameran. Självtestet godkänt.

**Förbehåll:**
- bortom 15 m döljs djurens nedre del som förut där det växer tätt;
- den bladyta som inte ritas har ingen volym nära kameran.

### Följekameran i samma bilds öga (0420)

Användaren 5 december: när kameran följer ett djur syns ofta ett djur i
bild, och det kan vara djuret självt.

**Felet:** bildslingan ställde kameran (`kamera.update`) före djuren
(`djur.update`). Följekameran läste därför förra bildens öga och låg en
bild efter djuret. Klienten spelar modellens tid i 67–83 tick per sekund,
så ett djur som flyttar sig går långt på en bild.

Mätt i headless Firefox, `oppen6` frö 1, två djur under 20 s vardera,
med avståndet mellan kameran och samma bilds öga efter att djuren ställts:
- före: median 5 cm, p90 1,4–1,5 m, högst 6,5–7,4 m;
- efter: 0 i alla 2 400 bilder.

Med kameran meter bakom ögat ser den djurets kropp utan huvud framför sig.
Det var djuret självt användaren såg.

**Ändringen:** `Kamera.update` rör inte kameran medan den följer.
`Kamera.foljSteg()` ställer den i ögat och anropas i slingan direkt efter
`djur.update`, och kontrollen att djuret finns kvar flyttas dit. Terrängen
och floran läser kamerans plats före djuren och får förra bildens plats;
det var de redan förut. Självtestet godkänt.

### Tillbaka till huvudkameran i djurets öga (0419)

Användaren 5 december, efter att ha provat 0415: när kameran kopplas loss
från djuret ska huvudkameran få exakt den plats och riktning som djuret hade
vid bytet. Förut gick huvudkameran tillbaka dit den var före valet.

**Ändringen** (`web/js/kamera.js`):
- Följekameran sparar sin blick (yaw och pitch, djurets kurs plus musens
  vridning) i varje bild.
- `slapp()` ställer huvudkameran i ögats plats med den blicken, i
  flygläget. Bildvinkeln går tillbaka till 70°.
- Flygläget har ett golv 1,7 m över marken, och ögat sitter centimeter
  över den. Utan ändring skulle kameran ha lyfts. Golvet sänks därför till
  ögats höjd och det närmaste planet till 5 cm, och båda står kvar tills
  kameran flugits upp över 1,7 m eller G trycks.
- Fanns inget öga än (djuret valt men aldrig ritat), går kameran som förut
  tillbaka dit den var.

**Prövat** i headless Firefox mot `oppen6` frö 1:
- Djuret följdes med blicken vriden 0,7 rad åt sidan och 0,3 nedåt. Plats
  och rotation var bitlika före och efter bytet.
- Kameran stod 6,3 cm över marken, med golvet 6,3 cm och det närmaste
  planet 0,05 m.
- Efter 3 m uppåt och 10 m nedåt var golvet 1,7 m och planet 0,3 m igen.

Provet fann ingen bugg, men en fälla i provet: `fauna_id` är en
BigInt-array. Ett id som skickas därifrån till `foljDjur` matchar inget
djur, och kameran släpper efter 30 bilder. Klicket ger ett vanligt tal.

### Djuren står där de betar (0418)

Användarens punkt 1 (5 december): djuren stod i cellens mitt ett dygn i
taget och vände sig åt olika håll medan de betade. Det var modellen och
inte bilden. Tidsbudgeten (0374) satte målet i målcellens mitt. Djuret
rörde sig inte medan det betade, och kursens brus vred det på stället.
Betesytan räknade samtidigt med en bansträcka (`_bansträcka`) som
positionen aldrig gick.

Plantorna har en plats sedan 0416–0417. Användaren (b): när djuren går
ska de gå till en planta i cellen de går till, inte till cellens mitt.

**Ändringen**, tre delar:
1. **Målet är en planta.** `_budget_mal` väljer målcellen som förut och
   sätter målet på den planta i cellen som har blad ovanför
   meristemrefugen och står närmast djuret. För en speglad cell läggs
   plantans läge relativt cellens mitt på platsen djuret ser cellen på.
2. **Betet tar de närmaste plantorna först.** `bete_uttag_kernel`
   sorterar plantorna inom betesfönstret efter avståndet till djuret,
   stabilt; djurens slotar sist. Tuggans storlek och fördelning är
   oförändrade. Numpyvägen och kärnan delar uppslaget, och `tuggkoll.py`
   jämför nu även betesplatsen: 6 567 tuggor i `oppen6` och 1 040 i
   `oppen6-256`, inga fel.
3. **Djuret står vid den sista plantan det betade.** `consume_food`
   lämnar betesplatsen som femte värde, och `Agent._ga_till_betet` flyttar
   djuret dit. Kursen vänds längs steget, och steget räknas in i
   `path_len` och `disp_*`. Arbetet är redan betalt genom
   `_bansträcka`, som både rörelsekostnaden och betesytan läser.
   Uppmätt på 1 440 tick, 39 457 vandringar: steget är 0,09 cellbredder
   i median, p90 0,32 och högst 1,58, mot en betald bansträcka på 5,1 i
   median. Det överskred den aldrig.

**Mätt:** `oppen6`, ett år, sex frön, mot 0417, med dödsorsaker ur
`--life-log`. Rökprovet och invariantsviten godkända.

| | 0417 | 0418 | variant: målet i cellens mitt |
|---|---|---|---|
| svältdöd, summa | 394 | 142 | 139 |
| skada i strid | 142 | 190 | 198 |
| predation | 15 | 9 | 10 |
| slutbestånd, medel | 81 | 87 | 104 |
| faunans massa, medel kg | 25,9 | 30,7 | 35,8 |
| sällskap, andel agenttick | 45 % | 26 % | — |

- Svältdöden sjunker i fem frön av sex. I det sjätte är den oförändrad,
  22 mot 22.
- Varianten (del 2–3 utan del 1) visar att minskningen kommer ur
  betesvandringen och inte ur målplantan. Varför ett djur som står vid
  plantorna svälter mindre är inte isolerat. En hypotes, inte prövad:
  nästa ticks betesfönster och budget räknas från där födan faktiskt
  fanns, i stället för från en mittpunkt.
- Striderna ökar. Det kan följa av fler överlevande, men det är inte
  isolerat.
- Sällskapsmåttet räknar samma närmaste kamrat tick efter tick, och det
  faller från 45 till 26 %. Mötena blir fler och kortare, och avståndet
  till närmaste artfrände är oförändrat (2,0–4,5 mot 2,2–3,2
  cellbredder). Djur som valde samma cell stod förut på samma punkt.
- Takten i `oppen6-256`: 344 ms per dygn för 0417 mot 320 för 0418, med
  96 mot 86 djur. Ingen mätbar kostnad.
- I bilden (`runs/bild3d/p0418/nara.png`, 2,5 m över ett djur) står
  djuret vid en plantas stjälk, under kronan. Självtestet godkänt.

**Förbehåll:** sex frön under ett år. Strid och svält har inte mätts
vid en milstolpe.

### Fröet står där det landade (0417)

Användarens nivå 1 (5 december), och första dynamikändringen på vägen mot att
djuren står vid plantorna de betar (0418).

**Felet:** spridningen drog en landningspunkt kring moderns plats
(`d = L · E^(1/0,7)`, vinkel likformig) men behöll bara cellen. Plantan
fick cellens mitt i `pos_x`/`pos_y`, så alla frön spreds från mittpunkter.
I 0416 blev platsen en funktion av id, men bara bilden läste den.

**Ändringen:** platsen skrivs i `store.pos_x`/`pos_y` vid födseln, och
plantan flyttar sig aldrig.
- Ett frö får sin landningspunkt (`_landningsplats`). Landar det utanför
  den öppna regionen speglas cellen som förut, och fröet behåller sitt
  läge relativt mitten av cellen det landade i.
- En planta utan förälder (sådden, starten ur jämvikten) får 0416:s
  likformiga plats i sexhörningen ur id.
- `_flora_plats32` lagrar platsen i float32 och drar en punkt som
  avrundningen för över en cellgräns mot mitten. På 400 000 provpunkter
  kring och utanför regionen behövdes det ingen gång.
- Bilden läser fältet. Stillbilden sparar `fl_x`/`fl_y` i underlaget och
  faller tillbaka på id-regeln för äldre underlag.

**Mätt:** `oppen6`, ett år (8 766 tick), sex frön, mot 0416. Rökprovet
godkänt, och invariantsviten håller `check_cell_idx` för alla plantor.

| frö | plantor 0416 | 0417 | M_flora 0416 | 0417 | djur 0416 | 0417 |
|---|---|---|---|---|---|---|
| 1 | 20 273 | 20 795 | 45 200 | 45 940 | 95 | 77 |
| 2 | 20 426 | 20 764 | 45 590 | 45 290 | 89 | 134 |
| 3 | 20 342 | 20 651 | 42 910 | 42 730 | 51 | 53 |
| 4 | 20 058 | 20 300 | 42 570 | 42 800 | 74 | 69 |
| 5 | 20 120 | 20 492 | 46 020 | 45 730 | 70 | 72 |
| 6 | 20 582 | 21 041 | 42 960 | 44 080 | 121 | 81 |

- Plantorna blir fler i alla sex frön, i medel 20 300 → 20 674 (+1,8 %).
  Massan är oförändrad (44 375 → 44 428 kg), så plantorna blir något
  mindre i medel.
- Orsaken, prövad på startbeståndet med 20 dragningar per planta:
  spridningsskalan är 2,1 cellbredder i median. Från cellens mitt föll
  32,9 % av fröna i moderns egen cell, från plantans plats 27,5 %. Färre
  frön möter moderns egen trängsel vid etableringen (`ESTABLISH_CROWD`).
- Djuren skiljer sig åt åt båda håll mellan frön. Banorna divergerar, och
  sex frön över ett år skiljer inte ut någon verkan där.
- Takten är oförändrad inom bruset (24–30 ms/tick på 12 samtidiga körningar).

**Förbehåll:** rotarean i 3.3 läser fortfarande inte platsen. Användaren
konstaterade samtidigt att 3.3 är en heuristik från florans första bygge.
Vad platserna gör möjligt står som förslag i `docs/vaxternas-livscykel.md`
10.12: etableringen där fröet landar, och sedan andelen ur rotskivornas
överlapp.

### Plantans plats i cellen blir modellens (0416)

Första steget mot att djuren står där de betar (användaren 5 december,
0417). Simuleringen är bitlik, eftersom ingen i modellen läser platsen än.
Bilden ändras.

Plantan hade en cell men ingen plats i den. Bilden strödde ut den i en
skiva kring cellens mitt, med radien 0,53 cellbredder, ur id
(`viewframe.plats_i_cellen`, 0315). Skivan hade samma yta som cellen men
nådde in i grannarnas celler, så en planta kunde ritas i fel cell.

Nu är platsen modellens: `grid_karnor.plantans_plats(id, cx, cy, CS)`.
- Platsen är likformig över cellens sexhörning, som är rutnätets
  Voronoicell, med spetsarna längs y och inskriven radie CS/2.
- En av sex trianglerna mellan mitten och två grannhörn väljs ur id
  (salt 5), och en punkt tas likformigt i den (salt 1 och 2).
- Det är samma splitmix64 som förut. Salt 3 och 4 är plantans ton.
- Platsen är en funktion och inget fält. Id återanvänds aldrig, så plantan
  står still hela livet, och inget behöver skrivas vid födseln.
- `viewframe.plats_i_cellen` och stillbilden anropar samma kärna.

**Prövat:**
- `oppen6` frö 1 vid start: alla 16 190 plantor ligger i sin egen cell
  enligt `Grid.cell_of`. Medelavståndet till mitten är 0,378
  cellenheter och det största 0,618, mot sexhörningens omskrivna radie
  0,620.
- Andelen inom en fjärdedels cellbredd är 22,3 % mot väntade 22,7 %.
- Hashen är bitlik med `viewframe.hash01` på 200 000 id.
- Bitprovet mot 0415 (fyra körningar): noll skillnad.
- I headless Firefox ovanifrån med cellnätet på
  (`runs/bild3d/p0416/ovanifran.png`) står plantorna inne i sina
  sexhörningar. Självtestet godkänt.

### Kameran i djurets ögon (0415)

*Klientpatch, instrument (`docs/bilden.md` 14).* Användaren 5 december:
kameran ska kunna placeras hos ett valfritt djur genom att det aktiveras
med ett klick när djuret eller dess markör är i fokus. Bilden visar sedan
det djuret ser, tills vyn tas tillbaka till huvudkameran.

**Valet** (`Markorer.valj`). Ett klick väljer det djur vars markör eller
kropp ligger närmast, inom 14 bildpunkter. Med låst mus gäller bildens
mitt, och där ritas ett litet sikte. Annars gäller pekaren. Markören
räknas som linjen från ryggen och 36 bildpunkter upp, också när
markörerna är av, och bara den del som terrängen inte skymmer (0414). Ett
klick utan träff låser musen som förut.

**Vyn** (`Kamera.folj`, `Djur._oga`):
- Kameran sitter i djurets öga: huvudets mitt flyttad en fjärdedel av
  huvudets längd fram och en tredjedel av dess bredd upp. Det är en
  konvention, eftersom förlagan inte ritar några ögon.
- Ögat följer huvudet och sänks alltså när djuret betar.
- Blicken går längs djurets kurs, 0,1 rad under horisonten. Musen vrider
  den inom ±150° åt sidorna och ±60° upp och ned, ungefär en växtätares
  synfält.
- Bildvinkeln är 90° lodrätt och det närmaste planet 5 cm.
- Djurets egen hals, huvud och nos ritas inte. Bålen och benen syns om
  djuret ser ned.
- Huvudkamerans läge sparas och återställs med V. Försvinner djuret, i
  30 bilder i följd, tar huvudkameran över.
- HUD:en visar `ser med djur …`, och bildtexten får konventionen.

**Prövat** mot `oppen6` frö 1 i headless Firefox (`runs/bild3d/p0415/`):
- Ett klick på en markör valde djur 20110. Ögat satt 0,2 m över marken,
  eftersom djuret väger under ett kilo (`oga.png`).
- Ögat följde djuret 57 m på 8 s medan servern gick.
- V gav tillbaka huvudkameran på exakt samma plats och med 70°.
- Självtestet var godkänt.
- Det enda felet i konsolen var att musen inte går att låsa i en
  webbläsare utan fönster.

### Markörerna skyms av terrängen (0414)

*Klientpatch, instrument (`docs/bilden.md` 14).* Användaren 5 december:
markörerna ska inte synas genom skymmande kullar. Står djuret bakom en
höjd ska bara linjens övre del synas, och det som ligger bakom kullen är
dolt.

Markörerna ritas på en 2D-yta ovanpå bilden och har inget djup.
`Markorer.synligFran(x, z)` följer därför siktlinjen från kameran över
markens höjd, en gång per cellbredd och högst 128 prov. Den ger den lägsta
höjd vid djuret som syns över all terräng däremellan. Siktlinjen till
punkten (x, y, z) går över marken g vid andelen f av vägen om
`kp.y + f·(y − kp.y) > g`, alltså om `y > kp.y + (g − kp.y)/f`. Provet vid
djuret självt räknas inte.
- Linjen ritas från den höjden och uppåt.
- Ligger hela linjen under den höjden ritas varken linjen eller
  etiketten.
- Etiketten ritas om linjens topp syns.

Plantorna skymmer inte markören, eftersom den finns för att visa djuren
genom växtligheten.

**Prövat** mot `oppen6` frö 1 vid tick 4400, i headless Firefox:
- Kameran ställdes i ögonhöjd 150 m från ett djur, där en höjd skymmer
  linjens nedre del. Av 72 markörer i bilden var 21 hela, 46 delvis
  skymda och 5 helt dolda.
- I utsnittet (`runs/bild3d/p0414/skymd2-utsnitt.png`) slutar linjerna
  bakom krönet vid krönets kant.
- `rita()` tar 0,54 ms per bildruta (50 anrop i följd).
- Självtestet är godkänt.

### Vägkostnaden samlad: prövad och tillbakadragen (0413)

P12 etapp E4. Prestandaförsök, falsifierat. Koden är inte committad, och
den här sektionen är hela patchen.

**Hypotesen.** Valet med vägkostnaden (`_valj_anspravk`, 0,135 s i
profilen efter 0412, varav `_kostnad_vag` 0,061) skulle bli billigare om
vägkostnaden räknades för alla djurs kandidater i ett anrop. Det betyder
cosinus och sinus i numpy över en platt array och en kärna över alla djur
i stället för en per djur.

**Byggt och prövat.**
- `plan_actions` delades i anspråken, valets två delar och resten.
- Beslutspasset körde anspråken för alla djur, sedan vägkostnaden i
  `kostnad_vag_many_kernel` och därefter valet och resten djur för djur.
- Ordningen gick att dela. Besluten läser grannarnas position, kurs,
  fenotyp, parningsläge och kropp, och skriver bara djurets egna minnen och
  val. De drar inga slumptal.
- Numpys `cos` och `sin` gav samma bitar över en platt array som över
  djurets korta (14 842 prov).
- Bitprovet var rent, och referensvägen i trädet gav samma utskrift.
  Statistikens krok fick flyttas från `_valj_anspravk` till den nya delen
  `_plan_efter_valet`, eftersom ingen väg längre anropade den förra.

**Utfall.** `oppen6-256`, dygn 15–25, frö 2, sex omgångar: före 300, 303,
288, 302, 307 och 298, efter 286, 294, 292, 302, 297 och 301 ms per dygn.
Medlen 300 och 295 skiljer omkring 1,5 %, inom bruset. Kostnaden låg inte
i kärnanropet per djur utan i Pythons urvalsloop över kandidaterna och i
uppdelningen själv. Försöket tillför en väg till och delar ett kärnbeslut
i fem funktioner utan att vinna något mätbart. Det drogs därför tillbaka.

**Vad det säger om E4.** Efter 0411–0412 är besluten (`plan_actions`
0,58 s, beslutspassets egen tid 0,10 s och `_budget_mal` 0,25 s av
profilens 2,3 s) utspridda på ett trettiotal småfunktioner. Ingen av dem
står för mer än 0,07 s. Ytterligare små patchar ger en till två procent
var. Den stora vinsten kräver att anspråken och valet skrivs som en kärna
över alla djur. Där är hotet, bytet, parningen och flockens minne
objektbundna (ordböcker, anfallspoäng mot grannens kropp).

**E5 bedömt.** Mätt 5 december, mikroprov: ett fält som läses ur store
genom en property kostar 57–68 ns mot 20 ns för ett attribut. Samlandet
och tillbakaskrivningen som E5 skulle ta bort står för omkring 0,15 av
profilens 2,3 s. Betet och besluten är fortfarande Python och läser fälten
många gånger per djur och tick, och de dyrare läsningarna skulle äta upp
vinsten och sannolikt mer. E5 lönar sig först när besluten är en kärna.

### Anspråkens sektorsummor en gång per synrunda (0412)

P12 etapp E4, andra patchen. Prestandapatch, bitlik.

**Mätt före.** I anspråken (`_samla_anspravk`, 0,28 s i profilen) gjorde
värmens bäring och flockens kohesion ett tiotal numpyanrop per djur och
tick: `mean`, `arange`, `cos`, `sin` och `sum` på sex sektorer. Därtill slog
anspråken upp temperaturen en gång till i samma punkt som `plan_actions`
redan hade slagit upp den.

**Mekanismen.** Sektorerna (`_temp_sectors`, `_soc_sectors`) är rader ur
matriserna som synen bygger. De sätts bara när djuret sensar och ändras
aldrig efteråt. Gradienten och summorna beror bara på dem. De räknas nu
när en ny rad kommer och sparas med raden som nyckel (`_varme_grad`,
`_soc_summa`, jämförda med `is`). Övriga tick läses de ur förrådet.
Temperaturen tas från `plan_actions`; det är samma anrop med samma punkt.

**Prövat.**
- **Bitprovet** mot 0411 (fyra körningar): noll skillnad utom tidtagningen.
- **Sluttillståndet** är bitlikt, och poplogg och livslogg är bytelika.

**Utfall.** `oppen6-256`, dygn 15–25, frö 2, tre omgångar: 322, 312 och 315
ms per dygn före, 294, 295 och 288 efter. Maskinen gick långsammare än vid
0411 (290 för nästan samma kod), så den relativa vinsten, omkring 8 %, är
talet att lita på. Det är mer än profilen förutsade (omkring 0,07 av
besluten 0,73 s). Profilerns kostnad per anrop överskattar inte de små
numpyanropen lika mycket som Pythonraderna.

### Nätets utdata avkodade samlat (0411)

P12 etapp E4, första patchen. Prestandapatch, bitlik.

**Mätt före.** Efter 0410 tar besluten 0,73 s i profilen (`oppen6-256`,
dygn 15–20), fördelat på ett femtontal funktioner per djur. Störst är
anspråken (0,28 s) och valet med vägkostnaden (0,13 s). `plan_actions`
har 0,12 s egen tid. Avkodningen av nätets utdata och det rekurrenta
tillståndet (`_split_recurrent_output`, `_decode_action_outputs`) tog
0,04 s.

**Ändringen.** Beslutspasset har redan nätets utdata som en matris `Y`
över alla djur. Det räknar nu tanh och sigmoiderna på hela matrisen och
ger varje djur dess fem tal och nya `_h`. Med `AVKODA_SAMLAT = False`
avkodar `plan_actions` själv, referensvägen.

**Prövat.**
- **Bitlikheten:** numpys float32-tanh och float64-exp ger samma bitar för
  en matris som för ett tal i taget. Prövat på 5 000 slumpade rader i fyra
  storleksordningar, numpy 2.4.2.
- **Bitprovet** mot 0410 (fyra körningar): noll skillnad utom tidtagningen.
- **Sluttillståndet** är bitlikt, och poplogg och livslogg är bytelika.

**Utfall.** `oppen6-256`, dygn 15–25, frö 2, tre omgångar: 290, 290 och 284
ms per dygn före, 282, 281 och 289 efter. Vinsten är omkring 4 ms, inom
bruset, som profilen förutsade. Patchen står kvar som första steget i E4:s
struktur, där besluten tar sina tal ur matriser över alla djur.

### Tuggan i en numbakärna (0410)

P12 etapp E3, andra patchen. Prestandapatch, bitlik.

**Mätt före.** Efter 0409 stod `_consume_flora_from_store` fortfarande för
0,24 s av betets 0,45 s i profilen (`oppen6-256`, dygn 15–20). Uppslaget och
den giriga tuggan låg redan i en kärna (0397). Efter kärnan gjordes ett
tjugotal numpyanrop på ett hundratal plantor per tugga.

**Ändringen.** `fauna_karnor.bete_tugga_kernel` gör hela tuggan efter
betesbudgeten: uttaget (`bete_uttag_kernel`), plantornas nya massa,
bladunderskott och energi, cellfältets avdrag och klämning, och de två
summorna. Numpyvägen står kvar som referens (`BETE_I_KARNA = False`).

**Två fällor.** Båda är värda att minnas.
- **`ndarray.sum()` summerar inte som `reduceat`.** Reduktionen börjar från
  noll och lägger till numpys `pairwise_sum` av hela arrayen. `reduceat`,
  som `organism_store._pairwise_sum` efterliknar, börjar i stället från
  första elementet. Med `reduceat`s ordning skilde var tredje tugga i sista
  biten (tuggkollen). Prövat mot numpy 2.4.2 på 20 000 slumpade längder
  0–5000: `0 + pairwise(hela)` träffar alla, `första + pairwise(resten)`
  54 %.
- **En rekursiv numbafunktion går inte att ladda ur cachen** när den
  anropas från en cachad kärna i en annan modul. Det gav "LLVM ERROR: Symbol
  not found" och segfault vid andra körningen. Kopian i samma modul
  kraschade också. Summan skrivs därför utan rekursion, med en explicit
  stack över numpys träd (`_parvis_summa`).

**Prövat.**
- **Tuggkollen** (`runs/takter/tuggkoll.py`, ny): numpyvägen på kopior av
  fälten, tugga för tugga, jämförd bitvis med kärnan. Svaren, `mass`,
  `flora_leaf_deficit`, `energy`, `flora_cell_mass` och de döda slotarna
  jämfördes. Utfallet var 5 116 tuggor i `oppen6` frö 1 över 240 tick
  (både vid kompileringen och ur cachen), 59 091 i `oppen6` frö 3 över
  2160 tick och 31 769 i `oppen6-256` frö 2 över 720 tick. Inga fel. Ingen
  tugga dödade en planta: den vägen nås bara av plantor utan rot.
- **Bitprovet** mot 0408 (fyra körningar; 0409 är bitlik med 0408): noll
  skillnad utom tidtagningen.
- **Sluttillståndet** är bitlikt, och poplogg och livslogg är bytelika.

**Utfall.** `oppen6-256`, dygn 15–25, frö 2, tre omgångar: 307, 311 och 305
ms per dygn före (0409), 289, 289 och 284 efter. Vinsten är omkring 20 ms.

### Betets klämning bara i de tuggade cellerna (0409)

P12 etapp E3, första patchen. Prestandapatch, bitlik.

**Mätt före.** Profilen över betet i `oppen6-256` (dygn 15–20) visade att
`_consume_flora_from_store` stod för 0,33 av betets 0,56 s, och 0,21 av det
var egen tid: 38 µs per tugga. Efter varje tugga klämdes hela
`flora_cell_mass` mot noll med `np.maximum(…, out=…)`, alltså omkring 65 000
celler i `oppen6-256`, för att de tuggade cellerna inte skulle bli negativa.

**Ändringen.** Bara de tuggade cellerna kläms. Övriga celler är redan
≥ 0 eller NaN, så `np.maximum(x, 0)` lämnar dem orörda. Fältet skrivs bara
på två ställen:
- av ombyggnaden ur floran, både kärnan och numpyvägen i
  `organism_store.py`, som summerar blad klämda mot noll;
- av betet självt.

**Prövat.**
- Invarianten: en tillfällig kontroll före klämningen i `oppen6-256` frö 2,
  dygn 0–10, med veckans florapass inräknat. Inga negativa celler utanför
  tuggan i någon av 9 704 tuggor.
- Bitprovet mot 0408 (fyra körningar): noll skillnad utom tidtagningen.
- `runs/takter/dumpkoll.sh` (nytt): sluttillståndet efter `oppen6-256` 720
  tick och `oppen6` 2160 tick är bitlikt, och poplogg och livslogg är
  bytelika.

**Utfall.** `oppen6-256`, dygn 15–25, frö 2, tre omgångar: 364, 360 och 354
ms per dygn före, 343, 332 och 340 efter. Vinsten är 14–28 ms, i medel 21.

### Rörelsen i en numbakärna (0408)

P12 etapp E2 (`docs/varldens-skala.md` 2.5). Prestandapatch, bitlik.

**Ordningen.** Rörelsepasset gick djur för djur: rörelse, bete, diande
ungens position och store, sedan nästa djur. Rörelsen läser ingenting som
betet eller ett annat djurs rörelse skriver. Betet flyttar inga djur och
drar inga slumptal (prövat på `_digest`, `onskat_intag_kg`, `_svept_yta`,
`_activity_proxy` och `dias`). Därför kan rörelsen räknas för alla djur
först. Det enda som binder djuren är den diande ungen: den tar moderns
position, och modern har bara hunnit röra sig om hon kommer före ungen i
passet. Passet sparar startpunkten och ger ungen moderns position som den
var vid ungens tur.

**Kärnan** (`rorelse_karna.rorelse_kernel`) gör `_integrate_motion` och
utvandringens kontroll. Det som är eget jämfört med kroppens kärna:
- **Cellen** räknas som `Grid.cell_of`, den skalära vägen, med −1 utanför
  regionen. Ett negativt index läser från slutet, som Pythons indexering.
- **Lutningen:** `_grad_x` och `_grad_y` är float32, och numpy räknar
  `gx[c] * cos(h)` i float32 när Pythons flyttal är svagt typat. Kärnan
  gör samma sak uttryckligen.
- **Brusets slumptal** dras på en gång, `rng.normal(0, 1, size=n)`, som
  ger samma ström som n enskilda drag (prövat).
- **Målets avstånd och bäring** räknas i Python före kärnan, eftersom
  CPythons `math.hypot` inte är libm:s.

`Agent.execute_action_plan` är delad i rörelsen och `_efter_rorelsen`
(betet, aktiviteten, kroppens underlag) och står kvar som referensväg.
`RORELSE_I_KARNA = False` väljer den. På torusen går passet alltid den
vägen.

**Prövat:**
- **Rörelsekollen** (`runs/takter/rorelsekoll.py`): rörelsen på kopior
  före varje pass, jämförd bitvis när passet når betet. 245 903 djurtick,
  noll avvikelser, slumpströmmen inräknad.

| körning | djurtick | med mål | i vatten | utvandrade |
|---|---|---|---|---|
| `oppen6` frö 1, dygn 0–90 | 116 346 | 30 870 | 2 610 | 44 |
| `oppen6` frö 3, dygn 0–60 | 66 893 | 24 864 | 2 575 | 50 |
| `oppen6-256` frö 2, dygn 0–30 | 62 764 | 12 800 | 5 128 | 5 |

- **Bitprovet** mot 0407 (fyra körningar): noll skillnad utom
  tidtagningen.
- **Sluttillståndet** efter `oppen6-256` 720 tick och `oppen6` 2160 tick
  är bitlikt.
- **Loggarna:** `oppen6-256`:s poplogg och livslogg är bytelika.

**Utfall.** `oppen6-256`, dygn 15–25, frö 2, tre omgångar: 397, 389 och 391
ms per dygn före, 368, 356 och 366 efter. Vinsten är 25–33 ms. Maskinen gick
långsammare den här gången än vid 0407 (369 för samma kod), så vinsten
gäller jämförelsen inom omgången.

**Förbehåll.** Tidtagningsinstrumentet för inre metoder lindar in
`_integrate_motion` och ser den inte längre. Det används bara i separata
körningar.

### Kroppens efterarbete över alla djur (0407)

P12 E1, fortsättning på 0406. Prestandapatch, bitlik.

Efter kärnan gick passet djur för djur genom `_efter_kroppen`. Under
profilering var det 0,21 av passets 0,35 s på fem dygn i `oppen6-256`.
Per djur gjordes:
- 26 anrop till `_efl_add`;
- tre funktioner som skriver tio skalärer till store;
- utflödet till cellen.

**Ändringen.** Kärnans väg gör efterarbetet över alla djur i
`_efter_kropparna`. Python-vägen har kvar `_efter_kroppen`.
- **Energiflödena:** en matris per pass, en kolumn per nyckel, och
  `np.add.accumulate` längs djuren. Det är en löpande summa,
  `((acc + v1) + v2) …`, alltså samma tal som `_efl_add` djur för djur.
  Saknade nycklar läggs in med noll i den ordning djuren först rör dem, så
  att ordbokens ordning blir densamma.
- **Store:** skrivs med index ur sluttillståndet. Sluttillståndet är
  kärnans rad, raden före svansen för den som dog av slumpen och kroppen
  själv för den som gick genom `Body.step`. Reservens tak räknas som i
  `E_cap`. Varje djur har sin egen slot, och inget i passet läser det som
  skrivs.
- **Utflödet till cellen** och `last_B0`/`last_C0` görs djur för djur som
  förut. `world.add_nutrient` lägger till i cellen i djurens ordning, och
  `grid.cell_of` är en egen skalär implementation som jag inte bytt mot
  vektorvägen.

**Bitprov** mot 0406 med `runs/takter/bitprov.sh`: noll skillnad utom
tidtagningen. Konsolen visar inte energiflödena, så poploggen jämfördes
också.

| körning | loggar | utfall |
|---|---|---|
| `oppen6` 2160 tick | pop-, liv-, världs- och budgetloggen | bytelika utom budgetloggens `ms_per_tick` |
| `oppen6-256` 720 tick, `--pop-every 0.05` | 20 posters poplogg och livsloggen | bytelika |

**Utfall.** `oppen6-256`, dygn 15–25, frö 2, tre omgångar:

| | omgång 1 | omgång 2 | omgång 3 |
|---|---|---|---|
| före, ms per dygn | 374 | 366 | 364 |
| efter, ms per dygn | 355 | 354 | 356 |

Vinsten är 8–19 ms per dygn, i medel 13. Ett kortare fönster, dygn 15–20,
gav 331 → 319 och 328 → 336: bruset är av samma storlek som vinsten över
fem dygn.

### Kroppens steg i en numbakärna (0406)

P12 etapp E1 (`docs/varldens-skala.md` 2.5). Prestandapatch, bitlik.

**Mekanismen.** `kropp_karna.kropp_kernel` gör `Body.step` för alla djur i
en slinga, i samma ordning som förut. Tillståndet (31 fält), parametrarna
(75) och indata (17) samlas till arrayer i `Population._step_body_system`,
och resultatet skrivs tillbaka djur för djur. Efterarbetet följer i samma
ordning som förut och är utbrutet till `_efter_kroppen`:
- utflödet till cellen;
- energiflödena;
- store.

`Body.step` står kvar och äger semantiken, som numpyvägen i floran.
Referensvägen heter `_step_body_system_python` och väljs med
`KROPP_I_KARNA = False`. `measure_leak.py` kör den, eftersom den mätningen
lindar in `Body.step`.

**Det som höll bitlikheten:**
- **Uttrycken skrivna i samma ordning.** Python räknar `a * b * c` som
  `(a * b) * c`.
- **`max` och `min` med Pythons semantik.** `max(a, b)` ger `a` om inte
  `b > a`, och argumentordningen följer originalet.
- **`math.exp`, `math.log` och `**`** går till samma libm i CPython och i
  numba när `fastmath` är av.
- **Slumpdraget efter kärnan.** Den slumpmässiga döden drar ett tal per djur
  som har skada. Kärnan räknar sannolikheten och sparar tillståndet före
  svansen (klämningarna och ledgern). Passet drar sedan alla tal på en gång
  i djurens ordning, och `rng.random(k)` ger samma ström som k enskilda
  drag (prövat). Ett djur som dör av slumpen får tillbaka tillståndet före
  svansen, som i `Body.step`, där det återvänder före den.
- **Vakterna före räkningen.** Ett djur med icke-ändligt tillstånd eller
  icke-ändliga indata går genom `Body.step`, eftersom det inte drar något
  slumptal.
- **Reservinstrumentet.** `--stats` räknar uttagen ur reserven genom att
  linda in `Body._take_reserve_energy` och läsa anropsplatsen ur stacken.
  Kärnan anropar inte metoden. Den bokför i stället samma tal per ändamål
  (begärt, givet och reserven före) och lämnar dem till instrumentet i
  stegets ordning (`KROPP_RESERV_MATT`). Utan det skilde bitprovets
  uttagstabell, och bara den.

**Jämförelseverktyget** (E0, `runs/takter/kroppkoll.py`) kör `Body.step` på
grunda kopior av kropparna före varje pass, med en klon av
slumpgeneratorn. Det jämför sedan varje fält, varje diagnostiktupel,
dödsorsaken, utflödet och slumpgeneratorns tillstånd bitvis.

| körning | dygn | djurtick | döda | avvikelser |
|---|---|---|---|---|
| `oppen6` frö 1 | 0–90 | 116 295 | 10 | 0 |
| `oppen6` frö 3 | 0–60 | 66 843 | 4 | 0 |
| `oppen6-256` frö 2 | 0–30 | 62 759 | 2 | 0 |

Alla tillståndsfält var Python-flyttal, heltal eller sanningsvärden, så
inga float32-värden smög in i den gamla vägens räkning.

**Bitprov** mot ren HEAD (0405) med `runs/takter/bitprov.sh`:
- `oppen6` 2160 tick;
- `oppen6-dygn` 400 tick;
- `oppen6-256` 720 tick;
- `oppen6-utan-fauna` 400 tick.

Noll skillnad utom tidtagningen. Sluttillståndet efter `oppen6-256` 720
tick och `oppen6` 2160 tick är bitlikt (`runs/takter/dump.py`, 15 arrayer
var).

**Utfall.** `oppen6-256`, dygn 15–20, frö 2, två omgångar: 360 och 362 ms
per dygn före, 328 och 328 efter.

Under profilering gick passet från 1,21 till 0,35 s på fem dygn. Av det
som är kvar är 0,21 s efterarbetet per djur:
- 26 energiflöden summeras ett i taget;
- cellen för utflödet slås upp per djur;
- kroppens yta skrivs till store.

Det är nästa bit att flytta.

**Förbehåll.**
- Kärnan och `Body.step` måste ändras tillsammans. En ändring i steget som
  inte förs in i kärnan syns inte i bitprovet mot sig själv, bara i
  `kroppkoll.py` eller med `KROPP_I_KARNA = False`.
- De sällsynta vägarna är inte prövade på verklig data, eftersom de inte
  inträffade. Det gäller vakterna efter räkningen (klämningen,
  `guard_post`) och vakterna före. De två senare går genom `Body.step`.

### Kroppens diagnostik som rader (0405)

Första patchen i P12, faunans kärna i arrayer (`docs/varldens-skala.md` 2.5),
etapp E1, kroppen. Instrumentpatch, bitlik.

**Läget.** `Body.step` byggde fyra ordböcker per djur och tick:
- `last_ledger`, 45 nycklar;
- `last_flux`, 26 nycklar;
- `last_damage_terms`, 11 nycklar;
- `last_repair_terms`, 7 nycklar.

Dessutom kopierades ledgern till `ledger_worst` nästan varje tick, eftersom
villkoret `drift_abs >= ledger_max_abs` håller så länge driften är noll.
`ledger_worst` har ingen läsare. I den heta vägen läses bara 25 av talen,
av poploggens energiflöden. Resten läses vid loggtillfället.

**Ändringen.**
- Steget lagrar värdena som en tupel i nycklarnas ordning
  (`DIAG_*_KEYS` i `agent.py`).
- De fem namnen är egenskaper som bygger ordboken vid första läsningen
  och sparar den.
- Energiflödena i `_step_body_system` läser tupeln direkt med index.
- Läsarna i `_emit_population`, `measure_leak.py` och annorstädes ser
  samma ordbok som förut.

Tupeln är också formen kärnan i nästa patch lämnar sin diagnostik i.

**Bitprov** (`runs/takter/bitprov.sh`, nytt):
- `oppen6` 2160 tick;
- `oppen6-dygn` 400 tick;
- `oppen6-256` 720 tick;
- `oppen6-utan-fauna` 400 tick.

Noll skillnad utom tidtagningen.

**Utfall.** `oppen6-256`, dygn 15–20, frö 2, i två omgångar: 363 och 367 ms
per dygn före, 361 och 361 efter. Vinsten är liten, 2–6 ms. Ordböckerna var
inte den stora kostnaden; den sitter i stegets egen räkning, och den tar
kärnan.

### Den vilandes beslut räknar bara väckarna (0404)

Takternas väg (a), användarens beslut 5 december (`docs/varldens-skala.md`
2.3).

Det vilande djuret, alltså det som sover eller vilar vaket (0391), kan
bara väckas av hot, kyla eller svält. `plan_actions` filtrerade fram de
anspråken ur alla som `_samla_anspravk` byggt.

Mätt med `runs/takter/vilbeslut.py` (`oppen6-256`, frö 2):
- besluten kostade 44 µs per vilande djurtick;
- anspråken stod för 25 µs av dem;
- flocken för 6 µs;
- sällskapet för 2 µs.

Omkring 46 av 90 djur vilar i varje tick.

**Ändringen** (prestanda): `_samla_anspravk` får `vilar`.

- Hos den vilande räknas bara flykten, svälten och nedkylningen.
- Födans bäring räknas bara när `_svalt_andel > 0`, värmens bara när
  `styrka_nedkylning(Tb, Tb_min) > 0`.
- Jakten, födosöket, termoregleringen, flocken och sällskapet räknas
  inte.
- Det som har sidoeffekter görs ändå:
  - parningsgrenen, som sätter `_mate_search` (den höjer
    utforskningsdriften även hos den vilande) och `last_mate_terms`;
  - sällskapets strykning i flockens minne, `_flock_minne`, under samma
    villkor som i `_sallskap_anspravk`.

De utelämnade delarna är rena: `attack_score`, `hunger`,
`temperature_at` och styrningens funktioner läser bara.

**Prov** mot 0403, vars statistik räknar samma anspråk:
- bitprovet i `oppen6` med timtick, frö 1, 3 och 5 i 4 320 tick (180
  dygn), i `oppen6` med dygnstick och i `oppen6-256` (720 tick): noll
  skillnad;
- sluttillståndet i `oppen6` efter 1 440 tick med frö 3 är bitlikt i 15
  arrayer.

Väckarna vinner i omkring 1 % av djurtimmarna, så den lata vägen har
prövats.

**Tid** (`oppen6-256`, dygn 10–30, 0403 och patchen samtidigt): 493 → 462
och 470 → 452 ms per dygn. Uppskattningen var 40 ms; flocken, sällskapet
och bäringarna var mindre än hela anspråkskostnaden.

### Arbitreringens statistik räknar de anspråk som tävlar (0403)

Instrument, förberedelse för takternas väg (a), den vilandes beslut
(användarens beslut 5 december, `docs/varldens-skala.md` 2.3).

`run_headless.instrument_steering` räknade närvaron och styrkan för varje
anspråk som `_samla_anspravk` byggde. Hos det vilande djuret filtrerar
`plan_actions` sedan bort allt utom väckarna (`NATTENS_VACKARE`, 0391),
så statistiken räknade vardagsanspråk som inte kan vinna. Termoregleringen
stod som närvarande i 100 % av agenttickarna, varav omkring hälften på
natten.

**Ändringen:** hos ett vilande djur räknas bara väckarna, samma filter som
`plan_actions`.

**Utfall** (`oppen6`, timtick, 2 160 tick, frö 1, mot HEAD): bara
arbitreringens rader skiljer sig.
- 3,12 → 1,70 anspråk per agenttick.
- Närvaron:
  - födosöket 85,3 → 42,7 %;
  - flocken 68,7 → 38,6 %;
  - termoregleringen 100 → 55,6 %;
  - sällskapet 57,0 → 32,1 %;
  - parningen 0,4 → 0,2 %.
- Vinstandelarna och alla andra rader är oförändrade.

Loggen ligger i `runs/takter/0403-instr-tim.log`.

### Siktens genomsläpp i en numbakärna (0402)

Takternas B3, och den fasta kostnaden som T2 visade
(`docs/varldens-skala.md` 2.3). `_genomslapp` (0375) förde ut
genomsläppet och horisonten ring för ring längs siktlinjens
föräldrakedja, med fancy indexing över alla djur och celler, omkring
tjugo ringar per anrop. Det kostade 0,13 ms per anrop utöver
bladtätheten (`runs/takter/bmprof.py`). Funktionen har tre anropare:
- sektorperceptet;
- synens grannuppslag;
- budgetens mål.

**Ändringen** (prestanda): `fauna_karnor.genomslapp_kernel` gör samma
kedja djur för djur, med cellerna sorterade på ring, så att föräldern är
klar före barnet. Ordningen cachas per synvidd. Kvar i numpy:
- växternas genomsläpp `exp(−k · LAD · L)`, eftersom numpys `exp` kan
  skilja en ulp från libm;
- bladtäthetens uppslag;
- höjderna.

Kärnan gör samma operationer som numpyvägen, element för element:
- kvoterna `(elev − e0) / d` och `(elev + öga − e0) / d`;
- produkten och maximum, där NaN släpps igenom som i `np.maximum`;
- slutligen multiplikationen med 0 eller 1.

**Prov:**
- `runs/takter/gskoll.py` jämför med den gamla numpyvägen på verklig data
  (`oppen6`, frö 4, 12 dygn): 981 anrop och 1,4 miljoner celler, alla
  bitlika;
- bitprovet mot ren HEAD i `oppen6` med timtick (2 160 tick) och med
  dygnstick (400), och i `oppen6-256` (360): noll skillnad.

**Tid** (`oppen6-256`, dygn 10–30, HEAD och patchen samtidigt): 504 → 489
och 484 → 471 ms per dygn.

### Budgetens mål kvar för den som står — prövat, inte infört (T2)

Takternas T2 (`docs/varldens-skala.md` 2.3). *Falsifierat* som
prestandavinst, och därför inte infört.

**Mätt före** (`runs/takter/malkoll.py`, `oppen6`, frö 1–3, dygn 10–40):
- en betare som står kvar (`_mal == ()`) behåller målet i 12 timmar i
  median, alltså hela den vakna dagen;
- målet byts i 3–5 % av de stående löpen.

Ändå räknade `_budget_mal` om det varje timme.

**Prövat** (diffen i `runs/takter/t2/t2.diff`): den stående behåller sitt
mål så länge
- den är kvar i samma cell,
- cellens blad inte fallit under hälften av värdet vid bedömningen
  (marginalvärdet),
- mättnaden inte slagit om,
- och dess omprövning inte infallit. Omprövningen kom var fjärde timme,
  när `(tick + id)` var en multipel av perioden, så att djuren inte
  omprövade samtidigt.

**Utfall:**

- Passet i `oppen6-256` (`runs/takter/bmkoll.py`, frö 2, dygn 10–25): 45
  → 36 ms per dygn, av 461–469. Omkring tre av fyra stående hölls kvar.
- I `oppen6`, frö 1–12, 150 dygn (`runs/takter/t2`), mot 0401:
  - medelbestånd 71,8 → 66,9 (t −2,1);
  - födslar 53,8 → 51,3 (t −0,7);
  - assimilerat 25,9 → 26,9 g (t 1,3).

**Varför vinsten uteblev** (`runs/takter/bmprof.py`): passets kostnad är
fast per synviddsgrupp och tick, inte per djur:
- `_genomslapp`, siktens genomsläpp i cellerna inom synvidden, 0,2 ms per
  anrop;
- speglingen i `cells_within_many`;
- bladtätheten.

Med omprövningen spridd på id omprövar några djur varje tick, och då
betalas de fasta delarna varje tick ändå: 2,35 grupper per tick före och
efter.

Vinsten, 9 ms per dygn, motiverar inte en dynamikändring som lutar mot
ett mindre bestånd.

**Lärdom:** spridning i tiden lönar sig där kostnaden är per individ, och
samling där den är per pass. De fasta delarna görs billigare bitlikt i
stället.

### Parningslägets syn bara när djuret är vaket (0401)

Takternas T1 (`docs/varldens-skala.md` 2.3). Parningsläget låser synen
på: pingschemat nollas efter varje ping (0236), så ett djur i
parningsläge pingar varje tick. Regeln sattes när en tick var 14,6
timmar. Med timtick betyder den en synrunda i timmen.

**Mätt före** (`runs/takter/episod.py`, `oppen6`, frö 1–4, 60 dygn):
- 44–45 % av parningslägets pingar gjordes av djur som sover eller vilar,
  och de kan inte para sig (`_try_mating`, 0391);
- de vakna djurens synepisoder, timmar i följd med en artfrände i synen,
  är korta: median 1–3 timmar, och 40–63 % varar bara en timme.

Att glesa ut de vakna djurens pingar skulle alltså tappa partner, och
planens förslag "i tid" byggs inte.

**Ändringen** (dynamik):
- Låset gäller bara ett vaket djur.
- Ett sovande eller vilande djur följer schemat (`_update_sensing_schedule`).
- Ett vaket djur i parningsläge får `_sense_cd = 0` innan synlistan väljs
  (`_step_sense_system`). Det pingar alltså direkt när det vaknar, och
  också när det går in i parningsläge. Före 0401 väntade det då ut sin
  nedräkning, vilket inte var avsikten i 0236.

**Utfall** (`runs/takter/t1`, `oppen6`, timtick, frö 1–12, 150 dygn,
`runs/takter/jamfor.py`). HEAD → 0401, parad skillnad och t:

- medelbestånd 65,9 → 71,8 (+6,0, t 1,9);
- födslar 48,2 → 53,8 (+5,6, t 1,2);
- dödsfall 32,8 → 35,3 (t 1,5);
- invandrare 126 → 134 (t 1,2);
- assimilerat 27,6 → 25,9 g per djur och dygn (t −1,9);
- massa p50 1,03 → 0,89 kg (t −1,3);
- kvar inom 50 m efter tio dygn 0,59 → 0,57 (t −1,0);
- andel sovande 0,38 → 0,39 (t 2,2);
- kostnad 1 212 → 1 142 ms per dygn (24 processer samtidigt), per djur
  18,4 → 15,9 ms, alltså −14 %.

**Förbehåll:** ingen skillnad är signifikant, men beståndet, födslarna
och intaget lutar åt samma håll: fler djur som äter något mindre var. Ett
djur som går in i parningsläge och pingar direkt kan hitta en partner
tidigare. Om lutningen håller syns den i milstolpens längre körning.

### Cellen för en punkt i en numbakärna (0400)

Takternas B2 och B3 (`docs/varldens-skala.md` 2.3). Fröspridningen sprider
omkring två miljoner frön per veckopass i `oppen6-256`, och 1 700 av dem
etablerar sig. Passet tog 233–270 ms (`runs/takter/sprid2.py`), alltså
omkring 120 ns per frö. Celluppslaget för fröregnet,
`cell_of_many_spegel`, stod för 56 ms per pass
(`runs/takter/spridning.py`).

**Ändringen** (prestanda): `Grid.cell_of_many_spegel` räknar cellen i
`grid_karnor.celler_spegel_kernel`, punkt för punkt i ett svep.

- Funktionen `_cell_spegel` flyttas dit från `fauna_karnor.py`, där
  vägkostnaden (0396) använder den.
- Punkterna görs om till float64 först, som `_pos_to_rowcol` gör, så
  kärnan är bitlik också för synens float32.
- Formen och dtypen (int32) behålls, också för skalärer och
  tvådimensionella arrayer.
- Numpyvägen finns kvar som `_cell_of_many_spegel_numpy`.

**Prov:**

- Kärnan mot numpyvägen, punkt för punkt, i `oppen6`, `oppen6-256` och en
  rektangulär öppen region. Punkterna gick upp till 1,5 utsträckningar
  utanför, en tredjedel av dem på exakta halvvägar, och indata prövades i
  float64, float32, två dimensioner och som skalär. Alla lika.
- Bitprovet mot ren HEAD i de fyra körningarna från 0399: noll skillnad.

**Tid:**

- Mikroprov, två miljoner punkter: 172 → 63 ms. 400 punkter: 87 → 4,9 µs,
  och 30 punkter: 33 → 1,6 µs.
- Fröpasset på plats: 233 → 214, 253 → 233 och 270 → 246 ms.
- `oppen6-256` dygn 10–30, med HEAD och patchen samtidigt: 543 → 539 och
  498 → 493 ms per dygn, alltså inom bruset. Vinsten är omkring 3 ms per
  dygn ur fröpasset och lite ur synen.

**Inte byggt:**

- `dispersal_scale` per moder i stället för per frö, omkring 20 ms per
  pass.
- En kompilerad skalär `cell_of`: 0,83 → 0,30 µs per anrop, med omkring
  22 000 anrop per dygn, alltså omkring 11 ms per dygn.

Båda är små mot takterna, som kommer först.

### Spatialindexet delat i flora och fauna (0399)

Takternas B1 (`docs/varldens-skala.md` 2.3). Med timtick byter något djur
cell i ungefär varannan tick (0,51 smutsiga slutbyggen per tick i
`oppen6-256`). Det gemensamma indexet sorterade då om 262 000 plantor för
ett hundratal djurs skull.

Ett bygge kostade 1,3 ms (`runs/takter/idx.py`):
- CSR-kärnan 0,58 ms;
- `id -> slot` 0,23 ms;
- `flatnonzero` över `alive` 0,09 ms;
- resten i nollningar och kopior.

Faunans eget index kostar 0,03 ms.

**Ändringen** (prestanda):

- `OrganismStore` har två glesa CSR-index: `flora_idx_cells`,
  `flora_idx_starts` och `flora_cell_slots`, samt `fauna_idx_cells`,
  `fauna_idx_starts` och `fauna_cell_slots`.
- Florans index byggs om när florafälten ska räknas om (florapasset) eller
  när `_flora_index_dirty` är satt. Flaggan sätts av
  `mark_flora_index_dirty` (nya plantor) och av `clear_slot` för en planta.
- Faunans index byggs om vid varje bygge som det gemensamma gjorde, alltså
  när `_index_dirty` är satt.
- Båda är därför vid varje tidpunkt exakt sin del av det gemensamma
  indexet. Inom en cell står slotarna i stigande ordning.
- `id_to_slot_arr` byggs när den läses (`slot_for_id`). Dess enda läsare
  är invariantsviten.
- `bete_uttag_kernel` fogar ihop florans och faunans slotar per cell i
  stigande ordning. Djurens slotar ger inget ätbart, men de står kvar i
  följden, så att `take.sum()` och energisumman har samma längd och
  ordning som förut.
- `budget_mal` läser florans index (`flora_slots_in_cells`) och siktens
  strålar faunans (`fauna_slots_in_cell`). Båda filtrerade redan på rike.
- `check_spatial_index` prövar båda indexen, och att varje slot står i
  rätt rike.

**Bitprov** mot ren HEAD (filtret i CLAUDE.md), noll skillnad i alla fyra:
- `oppen6`, timtick, 2 160 tick, frö 1;
- `oppen6` med dygnstick (`runs/timtick/oppen6-dygn.yaml`), 400 tick;
- `oppen6-256`, 360 tick, frö 2;
- `oppen6-utan-fauna`, 400 tick.

Sluttillståndet efter 720 tick i `oppen6` med frö 3 är dessutom bitlikt i
15 arrayer (`runs/takter/dump.py`), bland dem massan, energin,
bladunderskottet, `flora_cell_mass` och djurens läge och kropp.

**Tid** (`runs/takter/fart.py`, `oppen6-256`, dygn 10–30, HEAD och patchen
samtidigt): frö 2 567 → 554 ms per dygn, frö 3 522 → 502.

**Funnet på vägen:** betet skriver `store.energy[sl]` för alla slotar i
följden, också djurens, med plantans formel `max(0, M · E_lab · (1 − s))`.
Parningens grind (`_ready_to_reproduce_slot`) läser `store.energy`, så ett
djur som står i en cell där en senare betare åt bär fel energiandel tills
sin nästa skrivning. Felet är äldre än 0397 och står kvar här, eftersom
patchen är bitlik. Det är en öppen punkt, och rättelsen är en
dynamikändring.

### Timticken är förval (0398)

Användaren beslöt 5 december att timticken blir förval, efter mätningen i
`runs/timtick/forval` (`docs/varldens-skala.md` 2.3, byggordningens punkt
3).

**Ändringen:**

- `world.TIMME = DYGN / 24`, och `WorldParams.dt` är `TIMME`.
- `dt` i `oppen6` och `oppen6-256` är en timme, och kommentarernas
  tickantal i `oppen6-256` är omräknade till dygn.
- Scenarierna utan fauna behåller dygnet: världen och floran går i egna
  takter (dygn och vecka), och timticken skulle bara lägga till tomma
  tick.
- Rökprovet i CLAUDE.md är 2 160 tick (90 dygn, omkring 40 s); förut 400
  tick, alltså 13 månader.

**Utfallet** är mätningen före beslutet (`oppen6-256`, frö 1–4, 365
dygn, efter 0397). Dygnstick mot timtick:

- medelbestånd 209 → 409 (summa) och födslar 102 → 343;
- invandrare 1 270 → 577;
- par kvar inom 50 m efter tio dygn 0,42 → 0,58;
- assimilerat 35,3 → 28,0 g per djur och dygn;
- kostnad 119 → 695 ms per simulerat dygn, med åtta processer samtidigt.

Rökprovet med de nya scenarierna godkänns (invariantsviten).

**Kvar i tick:** `PopParams.flora_eq_max_ticks` (40 000) är florans
jämviktsdetektors hårda gräns. Den var 110 år vid dygnstick och är 4,6 år
med timtick. Den tas upp i inventeringen av takterna.

### Betets uttag i en numbakärna (0397)

Prestandapatch, bitlik. `Population._consume_flora_from_store` gjorde ett
tjugotal numpyanrop på ett hundratal plantor:

- uppslaget i spatialindexet (`slots_in_cells`);
- sex hämtningar med typbyte;
- det ätbara, den kumulativa summan och gränsen.

Med timtick i `oppen6-256` kostade det 0,076 ms per anrop och 80 ms per
simulerat dygn.

**Ändringen.** `fauna_karnor.bete_uttag_kernel` gör uppslaget, det
ätbara och tuggan i en kärna:

- slotarna i cellernas ordning, som `slots_in_cells`;
- det ätbara med samma uttryck;
- tuggan med samma löpande summa som `np.cumsum` och samma gräns som
  `searchsorted(side="left")`. När allt ätbart ryms tas det orört, som
  förut.

Summorna (`take.sum()`, energin) och skrivningarna till store:n står kvar
i numpy. Numpys parvisa summering är därför oförändrad.

**Prövat:**

- *Direkt jämförelse* (`runs/p0397/betekoll.py`): kärnan mot numpyvägen
  anrop för anrop, med slotarna, massan, strukturen, D och uttaget bit för
  bit. Alla lika i 27 151 anrop (`oppen6` med timtick, 1 000 tick) och
  7 992 anrop (`oppen6` vid dygnstick, 300 tick, frö 3).
- *Bitprov*, noll skillnad:
  - `oppen6` 400 tick frö 1;
  - `oppen6-256` 60 tick frö 2;
  - `oppen6` med timtick 720 tick frö 1;
  - `oppen6-256` med timtick 360 tick frö 2.

**Vinst** (`runs/p0395/tid.py`, `oppen6-256` med timtick, frö 2, dygn
15–25):

- uttaget 80 → 50 ms per dygn (0,076 → 0,047 ms per anrop);
- hela dygnet 613 → 588 ms.

### Vägkostnaden i en numbakärna (0396)

Prestandapatch, bitlik. `Agent._kostnad_vag` slår upp sex prov längs
varje bäring, alltså 48 punkter för åtta bäringar, genom omkring tjugo
små numpyanrop. Med timtick i `oppen6-256` blev det 0,054 ms per anrop
och 58 ms per simulerat dygn. Numpys fasta kostnad per anrop överväger
arbetet.

**Ändringen.** `fauna_karnor.kostnad_vag_kernel` gör samma räkning
punkt för punkt:

- positionen till cellen som `_pos_to_rowcol` och `_axial_round`
  (avrundning till jämnt med `np.rint`);
- regionens uppslag som `_i_rutan`;
- spegelcellen över randen som `_spegla_rc_sma` (sexhörningen) eller
  `_spegla_index` (rektangeln);
- hindret med uttrycken i samma ordning.

Cosinus och sinus räknas i numpy som förut, eftersom numpys vektoriserade
cosinus kan skilja en ulp från libm. Torusen går den gamla vägen.
Kärnan läser allt som argument och importerar inga konstanter.

**Prövat:**

- *Direkt jämförelse* (`runs/p0396/vagkoll.py`): kärnan mot numpyvägen
  anrop för anrop, värde och tecken. Den omfattar 20 726 anrop och
  165 128 bäringar (32 370 skilda från noll) under 720 tick i `oppen6`
  med timtick, och 3 000 slumpade lägen inom och utanför regionen. Alla
  är lika.
- *Bitprov*, noll skillnad:
  - `oppen6` 400 tick frö 1;
  - `oppen6-256` 60 tick frö 2;
  - `oppen6` med timtick 720 tick frö 1;
  - `oppen6-256` med timtick 360 tick frö 2.

**Vinst** (`runs/p0395/tid.py`, `oppen6-256` med timtick, frö 2, dygn
15–25):

- vägkostnaden 58 → 7 ms per dygn (0,054 → 0,007 ms per anrop);
- `plan_actions` 157 → 97 ms per dygn;
- hela dygnet 663 → 613 ms.

### Budgetens mål räknar bara synvidden (0395)

Prestandapatch, bitlik. `Population._budget_mal` räknade bladtätheten
ovanför meristemrefugen per cell för hela floran varje tick: 272 000
plantor i `oppen6-256`. Med timtick blev det 3 ms per tick och 72 ms per
simulerat dygn, 10 % av tiden. Målet läser bara cellerna inom de betande
djurens synvidd.

**Ändringen:**

- Synviddens celler räknas först per räckvidd, och unionen av dem slås
  upp i spatialindexet.
- Plantorna sorteras på slot, så att `bincount` summerar varje cell i
  samma ordning som förut.

**Prövat:**

- *Direkt jämförelse* (`runs/p0395/rhokoll.py`, `oppen6` med timtick,
  1 500 tick): tätheten ur delmängden är bit för bit lika med tätheten ur
  hela floran i 1,8 miljoner cellvärden, i 1 020 tick med mål.
- *Bitprov*, noll skillnad:
  - `oppen6` 400 tick frö 1;
  - `oppen6-256` 60 tick frö 2;
  - `oppen6` med timtick 720 tick frö 1;
  - `oppen6-256` med timtick 360 tick frö 2.

**Vinst** (`runs/p0395/tid.py`, `oppen6-256` med timtick, frö 2, dygn
15–25, mot HEAD): passet 72 → 49 ms per dygn (3,0 → 2,1 ms per tick),
hela dygnet 716 → 663 ms.

### Musens massa ur källan (0394)

0393 antog musens massa till 0,025 kg i tvåpunktsallometrin för
sömntryckets tidskonstanter. Franken m.fl. 2001 står nu i `refs/`, och
massan står där: försök 1, där tidskonstanterna skattades, vägde 24–35 g,
och försök 2 vägde 29,3 ± 1,1 g (Methods, s. 2611). Massan är nu
0,029 kg.

Exponenterna går från 0,099 till 0,101 och från 0,114 till 0,116. Vid
1,2 kg blir τ_v 12,08 h (förut 12,2) och τ_s 2,62 h (förut 2,64).

**Utfall med timtick** (`runs/p0394`, `oppen6` frö 1–8, 150 dygn): samma
utskrift som 0393 i alla frön, till sista decimal. Tröskeln H räknas om
med konstanterna, så jämviktens sömn är densamma, och djuren byter läge
i samma timtick.

Dygnstick: oppen6 400 tick, noll skillnad.

### Sömnen ur två processer (0393)

Användaren frågade 5 december om djuren ska somna på ett klockslag, med
slumpvariation eller efter trötthet. Svaret var tvåprocessmodellen
(Borbély 1982; Daan, Beersma & Borbély 1984), utan kronotyp i första
steget och med trycket bara ur vaken tid. 0391 lät alla djur av samma
storlek somna på samma minut, och ett djur som väckts av ett hot bar ingen
sömnskuld.

**Mekanismen** (`docs/varldens-skala.md` 2.3):

- **Sömntrycket** `S` är ett tal per djur. Vaket stiger det mot 1 med
  `τ_v`, och i sömn klingar det av mot 0 med `τ_s` (Franken m.fl. 2001,
  ekv. 1–2).
- **Natten** sänker tröskeln. Djuret somnar när `S ≥ H` och vaknar inte av
  sig självt. På dagen somnar det inte, och den som sover vaknar när
  `S < H`.
- **H** väljs per djur så att jämvikten ger `somn_h_per_dygn(M)` timmar
  som slutar i gryningen.
- **Tidskonstanterna** kommer ur tvåpunktsallometri mellan mus (Franken
  tabell 1: 8,3 och 1,7 h) och människa (Daan: 18,2 och 4,2 h). Vid
  1,2 kg blir de 12,2 och 2,64 h.
- **En väckare** (flykt, kyla, svält) avbryter sömnen men inte
  sömntillståndet. Trycket stiger medan djuret är vaket.

**Prövat numeriskt före bygget** (`runs/p0393/tva.py`):

- *Fast nedre tröskel* (Borbélys L): fasen är neutral, och djuren drev
  från gryningen till att vakna 08:15. Förkastat.
- *Gryningen väcker*: fasen dras tillbaka med faktorn ≈ 0,1 per dygn och
  stabiliseras inom två dygn från vilket startvärde som helst.
  - Två timmars störning ger 1,2 h tidigare insomning natten efter.
  - En hel natt utan sömn ger 0,75 h, eftersom trycket mättas och
    insomningen inte kan komma före solnedgången.
  - Är natten kortare än sömnen sover djuret hela natten. Det ersätter
    0391:s regel att sömnen går in i morgonen.

**Bitprov vid dygnstick:** `oppen6` 400 tick frö 1 och `oppen6-256` 60
tick frö 2, noll skillnad.

**Utfall med timtick** (`runs/p0393`, `oppen6` frö 1–8, 150 dygn, mått
från dygn 30, mot 0392):

```
                                   0392       0393
sover, andel djurtimmar            0,434      0,384     (9,2 h)
väckta, andel djurtimmar             —        0,014
assimilerat g per djur och dygn    26,2       28,0
               per frö 0393:  26,1 29,8 27,4 28,0 31,4 27,7 25,4 27,9
massa p50, kg                      0,89       1,03
födslar, summa                      436        440
               per frö 0393:  63 79 37 42 47 44 68 60
medelbestånd, summa                 571        560
invandrare                         1073       1024
par kvar inom 50 m efter 10 dygn   0,57       0,58
kostnad ms per dygn                 608        550

andel som sover per timme:
19 h 0,49   20 h 0,65   21 h 0,94   22–04 h 1,00   05 h 0,04   06–18 h 0,01
```

**Tolkning:**

- Insomningen sprids över tre timmar efter solnedgången, och uppvaknandet
  samlas i gryningen.
- Djuren sover 9,2 h per dygn, som kalibrerat. I 0392 sov de 10,4 h,
  eftersom klockregeln inte drog av för djur som redan sovit.
- På dagen sover 1 %. Det är djur som hållits vakna under natten, mest av
  svälten, och de sover in i dagen tills trycket fallit under H.
- Populationen och födslarna ligger inom bruset mot 0392.
- Massan (0,89 → 1,03 kg) och intaget (+7 %) går åt samma håll som den
  kortare sömnen, men skillnaden är inte prövad mot bruset.

**Förbehåll:**

- Tidskonstanterna är svagt förankrade.
- Franken och Daan finns inte i `refs/`: automatisk hämtning nekades, och
  talen är lästa ur PMC:s html (Franken) och ur andrahandskällor (Daan).
- Musens massa, 0,025 kg, är antagen.

### Tarmens fyllnad som tillstånd (0392)

Med timtick och sömn föll intaget 34 % (0391), eftersom taket per tick var
tarmens genomflöde gånger `dt`. Användaren valde 5 december form A
(`docs/metabolismen.md` §3): fyllnaden blir ett tak, och smältningen sker
som förut vid intaget.

**Mekanismen:**

- `Agent._tarm_F` är tarmens innehåll i kg torrsubstans, och djuret äger
  fältet.
- `tarm_tom` tömmer tarmen i början av varje tick med
  `F ← F · exp(−dt/τ')`, där `τ' = τ · (1 − aD/2)` är samma effektiva
  uppehållstid som genomflödet bygger på (Müller m.fl. 2013, ekv. 7).
- Taket på intaget är det lediga utrymmet `G − F`, med `G` ur Müller
  tabell 5, och det som äts läggs till fyllnaden.
- Med tarmen full hela tiden blir tömningen per tick `G(1 − e^(−dt/τ'))`,
  alltså genomflödet.
- Allt gäller bara när ticken är kortare än ett dygn.

**Bitprov vid dygnstick:** `oppen6` 400 tick frö 1 och `oppen6-256` 60
tick frö 2, noll skillnad.

**Utfall med timtick** (`runs/p0392`, `oppen6` frö 1–8, 150 dygn, mått
från dygn 30):

```
                                  HEAD utan sömn   0391 sömn   0392
assimilerat g per djur och dygn       33,1           21,7       26,2
                  per frö 0392:   24,9 27,6 29,5 23,6 25,2 25,0 26,7 27,3
assimilerat g per kg kropp (p50)      27,6           17,6       29,4
massa p50, kg                         1,20           1,23       0,89
födslar, summa                         509             39        436
                  per frö 0392:   82 71 18 43 60 79 39 44
medelbestånd, summa                    631            240        571
invandrare                            1593            347       1073
par kvar inom 50 m efter 10 dygn      0,52           0,69       0,57
vilar, andel djurtimmar                 —            0,44       0,46
kostnad ms per dygn                   1129            671        608
```

Vad som binder intaget (frö 1, dygn 30–90): tarmen 47 % av djurtimmarna,
inget ätande 46 % (mest natten), energibehovet 6 % och betet 1 %. Djuret
fyller magen vid gryningen, 12 g första timmen, och äter sedan 2 g per
timme, vilket är genomflödet.

**Tolkning:**

- Per kilo kropp är intaget återställt.
- Födslarna (436 mot 509) ligger inom bruset. Med sd omkring 25 per frö
  har summan över åtta frön en skillnad med sd omkring 100.
- Djuren är mindre, med median 0,89 mot 1,20 kg, och det är inte utrett.
  Ett skäl kan vara fler unga i ett bestånd som växer, eller kortare
  tid att växa.

### Sömnen efter solen (0391)

Användaren beslöt 5 december: djuren blir lugna vid solens nedgång och
sover sedan. Hot, kyla och svält väcker dem, och kontaktropet gör det inte
(`docs/varldens-skala.md` 2.3).

**Mekanismen:**

- **Klockan** är soltid ur modellens tid, med dygnets början vid midnatt,
  och den läses i tickens mitt.
- **Solen.** `klimat.solens_upp_och_nedgang` ger soluppgången och
  solnedgången ur dagslängden `24 · ωs / π` (FAO-56 ekv. 34).
- **Läget per djur** (`phenotype.nattens_lage`). Djuret är lugnt från
  solnedgången och sover de sista `somn_h_per_dygn` timmarna före
  soluppgången, räknat på den magra våta massan (9,2 h vid 1,2 kg). Är
  natten kortare än sömnen börjar sömnen vid solnedgången och går in i
  morgonen.
- **Det lugna eller sovande djuret** (`Agent._vilar`, ägare
  `Population._nattens_lage`):
  - bara `flykt`, `nedkylning` och `svält` kan vinna anspråken;
  - vinner inget av dem står det stilla och betar inte;
  - det ropar inte, och ett rop det hör sparas inte;
  - ingen av två parter som vilar parar sig.
- **Vid dygnstick** gäller inget av detta: natten ryms i ticken som förut.

**Bitprov vid dygnstick:** `oppen6` 400 tick frö 1 och `oppen6-256` 60
tick frö 2, noll skillnad.

**Utfall med timtick** (`runs/p0391/tim2.py`, `oppen6` frö 1–8, 150 dygn,
mått från dygn 30, mot HEAD med timtick):

```
frö                          1     2     3     4     5     6     7     8
assimilerat g/djurdygn HEAD 31,6  38,6  34,7  31,7  33,3  32,0  32,7  30,2
                       sömn 20,4  22,6  20,7  22,6  20,3  22,3  23,3  21,5
födslar               HEAD   86    49    15    71    52    58    69   109
                       sömn   5     7     0     9     6     0     4     8
medelbestånd          HEAD  90    78    52    85    72    78    75   101
                       sömn  28    29    32    31    32    25    30    34
par kvar inom 50 m efter 10 dygn
                      HEAD  .50   .47   .70   .51   .54   .48   .45   .49
                       sömn .66   .80   .54   .77   .68   .65   .64   .79
kostnad ms/dygn       HEAD 1209  1146   924  1140  1035  1039  1169  1371
                       sömn 573   734   693   644   607   699   772   643
```

Djuren vilar 44 % av timmarna och sover 40 %. Invandrarna faller från
1 593 till 347: flödet över randen följer förflyttningen, och den som sover
går ingenstans, utanför randen lika väl som innanför.

**Tolkning.** Intaget faller med nattens andel. Taket per tick är tarmens
genomflöde gånger `dt`, och djuret äter bara de vakna timmarna. Ett
verkligt djur fyller magen under dagen och smälter under natten.
`docs/metabolismen.md` §3 förutsåg detta: magens fyllnad måste bli ett
tillstånd när ticken är kortare än uppehållstiden, 17–23 h vid 1 kg.
Svälten i mätningen är alltså den saknade mekanismen, inte sömnen.
Timticken blir inte förval före den.

**Kostnaden** per dygn halveras redan nu, eftersom de stillastående
djuren betar och rör sig mindre. Kalendern, som slutar räkna dem, är
nästa steg efter tarmen.

### Falsifierat: fröregnets cellslag i numba (5 december)

Profilen efter 0389 (`oppen6-256-utan-fauna`, 20 spridningspass) gav
`_axial_round`, `_pos_to_rowcol` och `_i_rutan` tillsammans 2,0 av
spridningens 9,3 sekunder. Det tydde på omkring 100 ms per pass.

Prövat: en numbakärna (`grid._rutans_cell_nb`) med samma flyttalsuttryck i
samma ordning och `np.rint` för avrundningen till jämnt. Den var bitlik:

- 1,8 miljoner punkter i ett tätt rutnät över cellernas kanter och hörn,
  och slumpade punkter i float32 och float64: lika;
- `oppen6` 400 tick och `oppen6-256` 60 tick: noll skillnad.

**Utfall** (`--pass-timing`, tick 30–170, HEAD och patchen samtidigt):
spridningen 37,0 → 36,5 ms per tick och hela ticken 56,0 → 54,9. Det är
inom bruset, och ändringen infördes inte.

Profilen togs medan femtio andra körningar gick (lastmedel 95). Numpys
stora arrayoperationer begränsas då av minnesbandbredden och blir flera
gånger långsammare. På en lättare lastad maskin var cellslaget aldrig
någon stor post. En profil av minnesbundna pass tas på ledig maskin.

### Invandring i grupp (0390)

Användaren beslöt 4 december att en flock korsar en linje tillsammans
(`docs/varldens-skala.md` 5.3 punkt 5). Förut kom varje invandrare in för
sig, mallad på en slumpvis levande individ.

**Mekanismen:**

- **Gruppen** (`Population._grupp_ur`). Varje levande kamrat i mallens
  `_flock` följer med, med sannolikheten lika med mallens affinitet till
  den. Kamraterna dras i id-ordning.
- **Antalet.** Poisson(`J·L`) räknar individer som förut, och den sista
  gruppen kortas till det som återstår. Bandets bokföring är oförändrad.
- **Platsen och kursen.** Gruppen har samma randcell och samma kurs. Mallen
  står i cellens mitt och de andra i en skiva med cellens inre radie.
- **Relationerna** (`_knyt_grupp`). De nya får förlagornas affinitet till
  varandra, och var kamraten sågs senast är platsen där gruppen kom in.
- **En tom region** har bara årets stickprov, och deras flockar finns inte
  kvar. Där är gruppen en individ.

**Utfall** (`runs/p0390`, 400 tick, mot HEAD 0389):

```
                                   HEAD    0390
oppen6 frö 1–12   födslar           341     294    fler i 3 av 12
                  medelbestånd      440     376    summa över fröna
                  dödsfall          899     767
oppen6-256 frö 1–8 födslar          256     226    fler i 3 av 8
                  medelbestånd      367     379
oppen6-256 frö 1–4 par kvar inom 50 m efter 10 tick, summa   1,71 → 1,92
                  kamrat inom 10 m  .02 .07 .07 .11 → .03 .09 .08 .05
grupper (oppen6-256 frö 1–4)        1,14–1,41 djur i medel, högst 7;
                                    21–46 % av invandrarna i grupp
```

**Bruset.** Födslarna per frö har sd 13 i båda scenarierna. Skillnaden
mellan två summor har då sd 65 över tolv frön och 52 över åtta. −47 och
−30 ligger inom det.

**Kontroller** (`runs/p0390/jfr_var.py`, `oppen6` frö 1–12):

- grupper där medlemmarna inte känner varandra: 269 födslar;
- samma medlemmar, men var och en vid en egen randcell: 304 födslar.

Alla tre varianterna ligger under HEAD:s 341 och inom samma brus.
Riktningen är inte avgjord. Att även de som kommer var för sig ger färre
pekar på sammansättningen, alltså att mallarnas kamrater blir mallar
oftare, snarare än på att gruppen anländer tillsammans. Det är inte mätt.

### Fröregnet speglar bara fröna utanför regionen (0389)

En prestandapatch. Spridningen är den största posten i långkörningarna,
70–80 % av ticken i `oppen6-256-utan-fauna`. Profilen (frö 1, tick 30–170,
20 spridningspass, 281 000 plantor) gav 11,6 sekunder för spridningen.
Av dem tog `grid._spegla_rc` 4,8. Fröregnets celler
(`cell_of_many_speglad`) speglade alla frön över randen, också de som
landat inne i regionen.

`cell_of_many_speglad` går nu samma väg som `cell_of_many_spegel` sedan 0387.
Speglingen är identiteten för en cell i regionen, så bara fröna utanför
speglas. På torusen är funktionen oförändrad.

**Bitprov:**

- Gamla och nya vägen för 0 till 300 000 slumpade punkter i och omkring
  `oppen6`: lika.
- `oppen6` 400 tick frö 1 och `oppen6-256` 60 tick frö 2: noll skillnad.
- `oppen6-256-utan-fauna` 170 tick frö 1: samma rapportrader.

**Mätt** (`--pass-timing`, `oppen6-256-utan-fauna` frö 1, tick 30–170,
HEAD och patchen samtidigt):

```
ms per tick, medel   HEAD    0389
spridningen         113,6    47,1
tillväxten            9,3     5,8
inkomsten            11,0     8,9
hela ticken         144,4    68,9
```

Tillväxten och inkomsten är oförändrade i koden; skillnaden där är lasten
från den andra körningen.

### Speglingen element för element för få punkter (0388)

En prestandapatch som följer 0387. Profilen efter 0387 visade att
`grid._spegla_rc` fortfarande tog 2,6 av 26 sekunder, med 26 600 anrop.
Det är punkterna utanför regionen som vägkostnaden slår upp för djur nära
randen. Varje varv i speglingen staplar tre små arrayer, söker största
värdet och gör nio `np.where`, och numpys omkostnad per varv dominerar för
några få punkter.

`_spegla_rc_sma` räknar samma heltal element för element i ren Python:

- den koordinat som ligger längst ut speglas först, och vid lika den första,
  som `argmax` gör;
- en spegling per varv;
- varje element för sig, som i arrayvägen.

Den används för högst `_SPEGLA_SMA` = 64 punkter. Spridningens fröregn går
fortfarande arrayvägen.

**Mätt** på den här maskinen, punkter upp till två radier utanför: 6 punkter
tar 3,7 µs mot 46, och 64 punkter 24 µs mot 84.

**Bitprov:**

- 15 000 slumpade fall med 1–32 punkter, upp till fem radier ut och flera
  speglingar, samt 0-d-fallet: lika, med samma dtype och form.
- `oppen6` 400 tick frö 1 och `oppen6-256` 60 tick frö 2: noll skillnad.
- `oppen6` med timtick 720 tick frö 1: noll skillnad mot koden före 0387.

**Mätt** (timtick, tick 240–720, 51 djur, båda körningarna samtidigt, mot
koden före 0387): 388 → 290 µs per djur och tick för 0387 och 0388
tillsammans. Besluten gick från 209 till 118 µs, och hela ticken från 23,0
till 18,0 ms.

### Cellen för en punkt i regionen utan speglingen (0387)

En prestandapatch. Profilen med timtick (`oppen6`, frö 1, tick 480–1200,
55 djur) visade att 7,3 av 30 sekunder gick till `grid.cell_of_many_spegel`,
med 135 000 anrop. Uppslagen gällde en enda punkt eller några få:

- `World.temperature_at`, två gånger per djur och tick;
- `sample_flora_local` och `sample_carcass`;
- vägkostnaden `Agent._kostnad_vag`, en liten array per djur och tick.

Varje anrop gick genom numpys väg för små arrayer och speglade alla punkter
över randen.

**Ändringen:**

- Speglingen (`_spegla_rc`) är identiteten för en cell i regionen. Det är
  uppmätt för alla celler i `oppen6` (3 997) och `oppen6-256` (65 269):
  `rc_cell ≥ 0` precis där speglingen inte flyttar cellen, och den räknas
  element för element. `cell_of_many_spegel` speglar därför bara punkterna
  utanför.
- `cell_of_spegel` tar en punkt i regionen med `cell_of` i ren Python. Den
  räknar samma uttryck med samma avrundning till jämnt som
  `_pos_to_rowcol`.

**Bitprov:**

- 500 000 slumpade punkter i och omkring `oppen6`, gamla och nya vägen:
  lika, och samma dtype.
- `oppen6` 400 tick frö 1 och `oppen6-256` 60 tick frö 2: noll skillnad
  mot HEAD.
- `oppen6` med timtick 720 tick frö 1: noll skillnad.

**Mätt** (timtick, tick 240–720, 51 djur, båda körningarna samtidigt):
498 → 425 µs per djur och tick. Besluten gick från 312 till 242 µs och
synen från 35 till 30.

### Mätt: timticken mot dygnsticken (5 december)

Mätningen görs före steg (e) i takternas plan (`docs/varldens-skala.md`
2.3, följd 2). `runs/timtick/tim.py` kör `oppen6` med samma kod (0385) och
samma frön, en gång med dygnstick och en gång med timtick (`dt` = DYGN/24,
scenariot `runs/timtick/oppen6-tim.yaml`). Varje mått räknas per simulerat
dygn, från dygn 30 till dygn 150.

```
frö                                1      2      3      4
medelbestånd       dygn          50,1   48,7   38,5   45,8
                   timme         76,3   82,7   63,7   76,3
födslar            dygn            52     23     29     28
                   timme           58     75     45     46
assimilerat g/djurdygn  dygn     30,7   40,7   27,0   28,6
                   timme         31,2   33,9   32,0   29,1
par kvar inom 50 m efter 10 dygn
                   dygn          0,38   0,22   0,37   0,31
                   timme         0,52   0,52   0,58   0,53
kostnad ms/dygn    dygn            54     61     56     61
                   timme         1244   1268   1177   1316
```

Utvandrarna är räknade ur balansen: födda − döda + invandrare − ändringen
i beståndet. I medel är de 197 vid dygnstick och 167 vid timtick, alltså
4,3 och 2,2 per djur i medelbeståndet. Födslarna per djur är 0,72 och
0,75, och dödsfallen per djur 0,58 och 0,40.

**Tolkning:**

- Kroppen och intaget är tidsstegsoberoende. Det har steg (c) gett.
- Skillnaden ligger i rörelsen. Vid dygnstick väljs kursen en gång per
  dygn och hålls hela dygnet, och då lämnar fler djur regionen genom
  randen. Med beslut varje timme håller paren ihop dubbelt så länge.
- Det större beståndet kommer av att färre utvandrar, inte av
  fortplantningen.

**Var tiden går** (`--pass-timing`, timtick, frö 1, tick 480–1440, 56
djur): 31 ms per tick, varav 0,48 ms per djur och tick. Fördelningen är
synen 0,07, besluten 0,23, rörelsen 0,13 och kroppen 0,05. Världen och
floran tar under en millisekund per tick. Kostnaden blir 21 gånger
dygnstickens, inte åtta som räknat i 2.3, eftersom beståndet också är
större. Per djur och dygn är den 11,6 ms, som räknat.

**Vad kalendern kan hoppa över:**

| andel av djurtickarna | dygnstick | timtick |
|---|---|---|
| djuret förflyttar sig inte | 62 % | 67 % |
| `födosök` vinner | 58 % | 59 % |
| `flock` vinner | 15 % | 18 % |
| `sällskap` vinner | 14 % | 11 % |
| `termoreglering` vinner | 5 % | 12 % |
| `nedkylning` vinner | 6 % | 0 % |

Kalendern hoppar över djur som sover eller vilar, men modellen har varken
sömn eller vila i dynamiken. Sömnen räknas bara i skuggan
(`phenotype.somn_h_per_dygn`). Kalendern har alltså inget att hoppa över
förrän sömnen finns i rörelsen.

### Skottets höjd utan allokering per planta (0386)

En prestandapatch. Profilen av inkomstkärnan i dygnstakt (`oppen6-256-utan-fauna`,
275 000 plantor, ledig maskin) gav 62 ms per anrop. Avsnitt 1, plantans kropp,
tog 50 av dem, och skottets höjd tog 43. Höjden läser två tabeller med
`np.interp`. Numbas `np.interp` för ett tal lägger talet i en array och
allokerar per anrop.

`flora_growth._interp1` gör samma räkning för ett tal: bisektion utan hopp
och samma aritmetik som `numba.np.arraymath.np_interp_impl_inner`. Den
används i `_skott_hojd`.

**Mätt** (ms per tick, ledig maskin, inkomsten i dygnstakt):

```
                  totalt   inkomstkärnan   spridningen
HEAD 0384, vecka     92          —              70
0385                144         67              64
0385 + 0386         116         39              64
```

Med förvalet i veckotakt blir besparingen en sjundedel av detta.

**Bitprov** mot 0385:

- `oppen6` 400 tick frö 1 och `oppen6-256` 60 tick frö 2: noll skillnad.
- Med inkomsten i dygnstakt, där kärnans in- och utdata jämfördes direkt:
  bitlikt i 40 av 40 anrop.

### Florapasset delat, med kolförrådet (0385)

Steg (d) i takternas plan (`docs/varldens-skala.md` 2.3). Tillväxtkärnan
gjorde förut allt på en gång var sjunde dygn. Den är nu två pass, i både
numpy-vägen och numba-vägen:

- **Inkomstpasset** (`Population._inkomst_flora_numpy`,
  `flora_growth.inkomst_kernel`) räknar anspråk, upptag, ljus, vatten och
  underhållsrespiration. Nettot går till ett nytt fält, `flora_kol`, som är
  plantans förråd av icke-strukturella kolhydrater. Det tar inget mer upp
  än taket `kolforrad_tak · m`, med taket 0,20. Det ändrar ingen vävnad.
- **Tillväxtpasset** (`_tillvaxt_flora_numpy`, `tillvaxt_kernel`) räknar
  förnafall, död och kolskuld. Därefter delar det förrådet mellan kolpoolen
  och kroppen. Det som inte byggs in står kvar till nästa pass.
- **Kolskulden.** Har plantan andats mer än ljuset gav blir förrådet
  negativt, och skulden betalas med vävnad, som svälten i 0294.

Taket kommer ur vallens vinterlager, 13–28 % av biomassan med 0,15 i medel
(Höglind m.fl. 2016), och ur Martínez-Vilalta m.fl. 2016: omkring 10 % över
alla växtformer, örterna högre, och säsongens minimum vid 46 % av maximum.
Källan finns som `refs/martinezvilalta-2016.pdf`. Grunddokument:
`docs/vaxternas-livscykel.md` 3 och 3.5.

**Takten.** Inkomsten gick först varje dygn, efter takttabellen tolkad
bokstavligt vid dygnstick. Användaren avgjorde 5 december att floran inte
ska räknas oftare än förut. Båda passen går därför var sjunde dygn som
förval (`flora_inkomst_takt_dygn` = 7), och dygnstakten är ett val för
milstolparna. Inkomstpasset går efter tillväxtpasset samma tick.

**Verifiering:**

- `--verify-flora-growth` 60 tick: alla fält ≤ 3e-16 relativt, `flora_kol`
  inräknat.
- Med inkomsten i dygnstakt dessutom 30 och 120 tick, ≤ 1,4e-15.
- Rökprovet `oppen6` 400 tick är godkänt.

**Utfall** (`runs/p0385`, `oppen6-256-utan-fauna`, frö 1–3, 20 år från
jämviktsstarten, år 10–20, mot HEAD 0384 med floran i veckotakt):

```
                          0384     0385
produktion g/m²·år        66,4     83,2    +25 %   frö för frö +23, +29, +25 %
stående massa g/m²       136,5    170,5    +25 %
bladarealindex            0,38     0,48    +25 %
plantor/m²               0,075    0,081     +8 %
fritt kväve g/m²          32,5     31,1     −4 %   frönas sd 6,5 %
allt kväve g/m²           39,0     38,8      0 %
rotandel                 0,455    0,455
strukturandel            0,584    0,582
produktion per kvartal   52 47 78 89 → 76 68 87 103   från vårdagjämningen
```

Produktionen ökar mest under våren och försommaren, med omkring 45 %. Förut
gick kol förlorat när tillväxten var begränsad av reserven eller av den
vuxna storleken. Nu står det kvar och byggs in när näringen räcker.

**Förbehåll:**

- Spridningen mellan fröna är stor: produktionen 41–87 g/m²·år, sd 38 %.
  Det som bär slutsatsen är att skillnaden har samma tecken och samma
  storlek i alla tre fröna.
- Vattenbudgetens sond som `runs/takt` använde finns inte längre i koden,
  så markvatten och transpiration mättes inte. Landytan i
  `runs/p0385/jamfor.py` är tagen ur facit, 52 429 celler. Kvoterna beror
  inte på den.
- Det förrådet ännu inte gör: hålla ett golv, och bromsa inbyggnaden i
  kyla (`docs/vaxternas-livscykel.md` 10.7).

**Kostnad.** Mätt med inkomsten i dygnstakt, ledig maskin, 275 000 plantor:
144 ms per tick mot 92. Inkomstkärnan tog 67 ms, och 0386 rättar det. Med
förvalet i veckotakt kostar de två passen tillsammans, mätt under last,
lika mycket som det gamla passet: 22 mot 24 ms och 33 mot 32 ms per tick i
två omgångar. Spridningen var 50–60 ms högre per tick i samma omgångar. Det
är inte avgjort om det beror på lasten eller på att fler plantor når
fröpoolens grind.

### Siktdragningen som fast tal per siktlinje (0384)

Det sista enhetsbytet i steg (c) (`docs/varldens-skala.md` 2.3). Före
ändringen avgjordes om en artfrände syntes med en ny dragning mot
genomsläppet `τ` i varje synrunda, och budgetmålets celler med en ny
dragning varje tick. Synen berodde därmed på takten. Efter n dragningar ses
en cell med sannolikheten `1 − (1 − τ)ⁿ`, så med timticken hade djuren sett
nästan allt.

**Mekanismen.** `τ` räknas ur bladen i cellerna längs linjen. Det som är
okänt är var bladen sitter inom cellerna. Ett fast tal per siktlinje
(`population._siktlinjens_tal`, splitmix64 över fröet och linjens
ändpunkter, lika åt båda hållen) står för den placeringen, och linjen är
öppen när talet är under `τ`. Ändpunkterna är ögats plats kvantiserad till
`SIKT_KORR_M` = 1 m och målet: den andra artfrändens öga, eller målcellen
för budgeten. 1 m är en storleksordning för en plantas krona. Vid
dygnstick flyttar djuren 6–28 m per tick, långt över den längden.

**Prövat först och förkastat: ett tal per cellpar.** Med cellerna som
ändpunkter föll födslarna i `oppen6-256` frö 1–8 från 337 till 265 (−21 %)
och medelbeståndet från 469 till 378. Ett prov där bara artfränderna fick
det fasta talet och budgetmålet drogs som förut gav frö 5–8 236 födslar mot
207. Hela minskningen kom alltså av budgetmålet. Ett djur som rör sig inom
sin 10-meterscell ser med det talet samma blad hela tiden, vilket är fel
geometri. Ögats plats på 1 m rättar det.

**Utfall** (mot 0383):

```
oppen6-256, 400 tick                frö 1      frö 2      frö 3      frö 4
medelbestånd tick 100–400           19 → 18    70 → 66    64 → 49    51 → 56
födslar                              0 → 2     56 → 48    43 → 44    31 → 43
artfrände i sikte vid besluten       5 → 6     25 → 23    23 → 23    14 → 21 %
par kvar inom 50 m efter 10 tick   .15 → .30  .51 → .55  .36 → .47  .46 → .52
närmaste granne p50 (tick 100–300) 275 → 124   70 → 83    71 → 77   105 → 85 m
kamrat inom 10 m                   .00 → .00  .12 → .13  .08 → .10  .07 → .09

oppen6-256, 400 tick                frö 5      frö 6      frö 7      frö 8
medelbestånd tick 100–400           60 → 53    58 → 47    76 → 57    71 → 69
födslar                             52 → 56    39 → 38    55 → 28    61 → 63

oppen6, 400 tick                    frö 1      frö 2      frö 3      frö 4
medelbestånd tick 100–400           27 → 30    37 → 50    38 → 38    31 → 39
födslar                             17 → 11    16 → 33    38 → 18    23 → 20
```

Summerat över `oppen6-256` frö 1–8: födslarna 337 → 322 (inom bruset),
medelbeståndet 469 → 415, lägre i sex av åtta frön. Sammanhållningen är
bättre i alla fyra mätta frön (par kvar inom 50 m efter tio tick, summa
1,48 → 1,84), och kamrat inom 10 m är oförändrad till något högre. I
`oppen6` är födslarna 94 → 82 och medelbeståndet 133 → 157.

**Förbehåll.** Det lägre medelbeståndet i `oppen6-256` är inte förklarat.
Både invandringen in (1632 → 1476 i frö 5–8) och dödsfallen (364 → 413)
ändras. Ett djur som står still ser nu inte födan bakom bladen förrän det
flyttar sig, vilket är avsikten, men kostnaden i bestånd är inte isolerad
från bruset.

*Tillägg 5 december:* medelbeståndet i `oppen6-256` varierar med sd 11
per frö (`runs/p0390`, frö 1–8 vid 0389). Skillnaden mellan två summor
över åtta frön har då sd omkring 43, och −54 är 1,3 standardavvikelser.
Sänkningen är alltså förenlig med bruset och kräver ingen egen förklaring.

### Kontaktropet som takt (0383)

Steg (c) i takternas plan (`docs/varldens-skala.md` 2.3): konstanter som
räknades per synrunda blir takter i tid, så att de inte flyttar när
synrundan gör det med timticken.

**Mekanismen.** Före ändringen ropade ett sällskapligt djur som inte såg
någon artfrände med sannolikheten `soc_bias` per synrunda. Nu ropar det med
takten `soc_bias · ROP_TAKT_PER_DYGN`, och sannolikheten att det ropat sedan
sin förra synrunda är `1 − exp(−takt · Δt)`. Δt är tiden sedan förra
synrundan (`_rop_t`). `ROP_TAKT_PER_DYGN` = 1 i `phenotype.py`.

Talet är *kalibrerat* mot det gamla: vid synrundan 1,9–2,2 dygn ger
soc_bias 0,7 sannolikheten 0,75 mot 0,70. Ingen källa för takten fanns:
Green 2020 mäter nivån men inte takten, och för får fanns bara att
isolerade djur bräker oftare (sökt 4 december). Det är alltså ett
enhetsbyte som inte är bitlikt, eftersom slumpdragningen ändras.

**Utfall** (frö 1–4 mot 0382):

```
oppen6-256, 400 tick                frö 1      frö 2      frö 3      frö 4
medelbestånd tick 100–400           21 → 19    71 → 70    50 → 64    55 → 51
födslar                              0 → 0     50 → 56    45 → 43    30 → 31
rop                               3977 → 3293 6980 → 7244 5505 → 6563 6305 → 6218
närmaste granne p50 (tick 100–300) 179 → 275   70 → 70    79 → 71    96 → 105 m
kamrat inom 10 m                   .01 → .00  .13 → .12  .09 → .08  .06 → .07

oppen6, 400 tick                    frö 1      frö 2      frö 3      frö 4
medelbestånd tick 100–400           12 → 27    65 → 37    47 → 38    28 → 31
födslar                              0 → 17    73 → 16    38 → 38     7 → 23
```

Summerat i `oppen6-256`: födslarna 125 → 130, medelbeståndet 196 → 204 och
ropen 22 767 → 23 318. I `oppen6` föll födslarna 118 → 94 med stora
svängningar åt båda håll mellan fröna: frö 1 0 → 17, frö 2 73 → 16. Frö 1,
som dog ut efter 0382, lever. Ändringen ligger inom bruset mellan frön.
Utdöendet efter 0382 var alltså troligen brus och inget fel i behovet.

### Sällskapsbehovet som anspråk (0382)

Steg b i flockningen ur beteenden (`docs/synens-axlar.md` 11).

**Mekanismen.** Sällskap som homeostatiskt behov (Matthews & Tye 2019,
`refs/matthews-2019.pdf`, figur 1).
- *Kontakten* är summan av affiniteten till dem djuret såg i sin senaste
  synrunda och till den det senast hörde ropa, högst ett. En främling väger
  lite och en kamrat mycket. Den sätts i `Population._acquire_neighbours`
  (`_sallskap`: kontakten och platsen viktad med affiniteten), och ropet bär
  nu ropets id (`_hort`).
- *Behovet* följer underskottet `1 − kontakten` med tidskonstanten
  `sallskapsbehov_tau_dygn` = 1 dygn. Det är en storleksordning: 2–48 h
  isolering hos gnagare enligt Matthews & Tye s. 6, och Matthews 2016
  visar ökningen bara som en trend.
- *Anspråket* `sällskap` har styrkan `behovet · (2·sociability − 1)`. Det
  siktar mot de sedda viktade med affiniteten, annars mot den hörda, annars
  mot flockens minne, och tystnar inom en bållängd från målet.
- `viewframe.FAUNA_CLAIMS` har fått namnet sist, index 9.

Boidsflockningen står kvar.

**Utfall** (frö 1–4 mot 0381; kontaktmåtten ur `kontakt.py`, tick 100–300):

```
oppen6-256, 400 tick                frö 1      frö 2      frö 3      frö 4
medelbestånd tick 100–400           21 → 21    59 → 71    48 → 50    38 → 55
födslar                              5 → 0     28 → 50    25 → 45    29 → 30
närmaste granne p50 (tick 100–300) 186 → 179   90 → 70    97 → 79   135 → 96 m
kamrat inom 10 m                   .03 → .01  .10 → .13  .09 → .09  .05 → .06
par inom 10 m varar, medel          25 → 3     20 → 16    14 → 11    10 → 14 tick
par kvar inom 50 m efter 10 tick   .56 → .20  .54 → .52  .48 → .40  .59 → .43

oppen6, 400 tick                    frö 1      frö 2      frö 3      frö 4
medelbestånd tick 100–400           31 → 12    41 → 65    25 → 47    27 → 28
födslar                             37 → 0     29 → 73     9 → 38     8 → 7
```

**Tolkning.** Behovet ger fler födslar och ett större bestånd i båda
scenarierna, och djuren står närmare varandra. Andelen med en kamrat nära är
oförändrad, så kontakten hålls inte bättre. Att par inom 50 m håller ihop
sämre är ett boidsmått och väger mindre. Behovet är nästan alltid fullt
(median 1,0): affiniteten når sällan högt när djuren ser varandra under
10 m och tar ett steg på 6–22 m per dygn. Behovet stannar alltså vid
kontaktens gräns, och nästa steg är synkroniseringen med timticken
(steg c).

**Förbehåll.** `oppen6` frö 1 dör ut, med 0 födslar och 4 djur kvar mot 37
födslar före. Frö 2–3 får fler. Det är ett av åtta frön och inom den
spridning `oppen6` frö 1 har haft, 17–53 födslar mellan körningar. Det
följs upp.

### Separationen som kollisionsgräns (0381)

Steg a i flockningen ur beteenden (`docs/synens-axlar.md` 11, beslutat av
användaren 4 december). Separationszonen var `styrning.REP_ZONE` = 0,35 av
synvidden, 25–42 m för djur på 0,4 kg, utan källa, och hälften av flockens
förlorade beslut skedde innanför den (mätningen 4 december). Nu är den
bålens längd, `phenotype.balens_langd_m(M)` ur förlagan (16 cm vid 0,4 kg,
27 cm vid 2 kg), delad med synvidden i meter: närmare än så mellan
mittpunkterna överlappar kropparna. Det är geometri och ingen kalibrerad
konstant. Kohesionens och alignmentens avståndsvikter räknas från den nya
gränsen; boidstermerna tas bort i steg e.

**Utfall** (`oppen6-256` frö 1–4, 400 tick, mot 0380):

```
                                   frö 1     frö 2     frö 3     frö 4
medelbestånd tick 100–400          17 → 21   70 → 59   45 → 48   32 → 38
födslar                             0 → 5    63 → 28   15 → 25    7 → 29
artfrände i sikte vid besluten      5 → 6    23 → 18   12 → 21   10 → 16 %
avstånd till sedd artfrände, p50   33 → 14   19 → 18   27 → 16   32 → 10 m
par kvar inom 50 m efter 10 tick  .11 → .56 .48 → .54 .35 → .48 .30 → .59
```

Summerat: sammanhållningen 0,31 → 0,54, födslarna 85 → 87,
medelbeståndet 163 → 166. `oppen6` frö 1: 40 → 26 djur, 37 födslar (23).

**Tolkning.** Djuren står nu nära nog att se varandra genom ängen och
håller ihop i alla fyra frön. Födslarna jämnas ut mellan fröna men ökar
inte i summa, och frö 2 tappar. Förbehåll: med boidskohesionen kvar är
kohesionen noll vid kollisionsgränsen och full vid synviddens kant, så det
önskade avståndet är inte modellerat ännu; det kommer ur betet (steg d).

### Höftens höjd ur Pontzer (0380)

Användaren 4 december: anatomin revideras efter Pontzer 2007
(`refs/pontzer-2007.pdf`, `docs/djurens-anatomi.md` 4.3). Höften stod på
`λ/2`, benets längd vid förlagans grundvinklar. Nu står den på den uppmätta
effektiva benlängden, `h = 0,104 · M^0,472` m, räknad ur tabell 1 som en
regression över sju däggdjur 0,2–74 kg (r² = 0,98). Benets segment är
desamma, så benet står böjt; halsen följer benen och blir kortare; ögat
står lägre. Ändrat i `djurets_forlaga.py` (`hoft_hojd(M)`, `ben_langd(λ)`),
i ögonhöjdens docstring i `phenotype.py` och i klientens kopia
(`web/js/djur.js`).

```
                       0,3 kg   1 kg    2 kg
ögat stående, före     0,13     0,21    0,26 m
ögat stående, efter    0,08     0,13    0,19
ögat spanande, efter   0,20     0,32    0,43
```

**Utfall** (`oppen6-256` frö 1–4, 400 tick, mot 0379; sällskapsmätningen
emellan ändrade ingen kod):

```
                                   frö 1     frö 2     frö 3     frö 4
medelbestånd tick 100–400          19 → 17   66 → 70   63 → 45   37 → 32
födslar                             0 → 0    50 → 63   45 → 15   21 → 7
artfrände i sikte vid besluten      5 → 5    28 → 23   27 → 12   16 → 10 %
par kvar inom 50 m efter 10 tick  .32 → .11 .47 → .48 .55 → .35 .52 → .30
```

Summerat: födslarna 116 → 85, medelbeståndet 185 → 163, artfrände i sikte
19 → 13 % i medel, sammanhållningen 0,47 → 0,31. `oppen6` frö 1: 40 → 19
djur, 23 födslar (18).

**Tolkning.** Ett lägre öga har fler blad över sig, så djuren ser
varandra mer sällan genom ängen, och flockningen, som bygger på sikten,
blir sämre. Det är väntat och ingen anledning att höja ögat igen: höjden
har källa, och flockningen byggs om (`docs/synens-axlar.md` 11, steg a–e).
Förbehåll: kurvan under 4 kg vilar på en punkt, råttan.

### Sällskapsbehovet prövat; separationszonen binder (mätning, 4 december)

**Frågan** (användaren): djur utan flock, som invandrarna, borde dras till
de flockar de möter. *Mätt* (`ensam.py`, `oppen6-256` frö 2–3, 300 tick, vid
0379): med en artfrände i sikte vinner flocken i 62–65 % för djur utan
kamrat (affinitet under 0,5) mot 79–83 % för djur med; när den förlorar har
den styrkan 0,27–0,28 mot vinnarens 0,46–0,48.

**Källorna** (`refs/README.md` 15): Matthews & Tye 2019 beskriver sällskap
som en homeostas av samma slag som hunger (figur 1); gnagare som isolerats
2–48 timmar ägnar mer tid åt socialt beteende (s. 6); Matthews m.fl. 2016
visar förändring efter 24 timmar. Korstudierna från Rönnegårds grupp
(Marina 2024a–b, Hansson 2023) gäller vilka kontakter som knyts och hur
länge de består, inte ensamhetens drivkraft; fulltexterna gick inte att
hämta.

**Prövat:** ett behov `B` som följer underskottet `1 − affiniteten till den
närmaste synliga artfränden` med tidskonstanten ett dygn, och som lyfter
kohesionens avståndsvikt till `w + B·(1 − w)` för sällskapliga djur.
Patchen: `patches/provat-sallskapsbehovet-2026-12-04.diff`.

```
oppen6-256, frö 1–4 summerat, 400 tick     0379   +behov   zon 0,05   zon 0,05 + behov
födslar                                     116     104      163        137
medelbestånd tick 100–400 (summa)           185     160      201        178
par kvar inom 50 m efter 10 tick (medel)   0,47    0,41     0,54       0,57
par inom 50 m i medel (summa)               103      80      112        102
oppen6 frö 1: födslar                        18      53       38         17
```

(`zon 0,05`: `styrning.REP_ZONE` 0,35 → 0,05 i en kopia, bara som försök.)

**Utfallet.** Behovet ger inga fler födslar och ingen bättre
sammanhållning, varken med dagens zon eller med den krympta. Styrkan när
flocken förlorar är oförändrad 0,29, och hälften av förlusterna (45 % för
djur utan kamrat, 51 % för djur med, frö 2) sker inne i separationszonen,
där bara separationen verkar. Zonen är 0,35 av synvidden, alltså 25–42 m,
utan källa; djuren väger 0,4 kg. Krympt till 0,05 stiger födslarna 116 →
163, medelbeståndet 185 → 201 och sammanhållningen 0,47 → 0,54, allt med
samma tecken i tre eller fyra frön. Behovet är inte infört; det prövas om
när zonen följer kroppen. Förbehåll: `oppen6` frö 1 svänger kraftigt mellan
körningarna (17–53 födslar), och fyra frön är få.

### Flockens affinitet i tid (0379)

Beslutat 4 december (användaren): affiniteten blir en relation i tid, så
att banden inte beror på hur ofta djuret tittar.

**Före** ökade affiniteten med `flock_gain` 0,25 per observation (taket 1)
och avtog med `flock_decay` 0,90 per synrunda, för alla, också de som sågs.
**Nu** räknas tiden sedan djurets förra synrunda, `Δt`: en kamrat som ses
får `1 − (1 − a) · exp(−Δt / τ_upp)`, en som inte ses `a · exp(−Δt / τ_ned)`,
och golvet 0,05 står kvar. Vid den första synrundan är `Δt` en tick.

**Kalibreringen.** Synrundan mättes (`runda.py`, `oppen6-256` frö 2–3, 300
tick, koden vid 0378): median 1 dygn utan artfrände i sikte och 3 med, medel
1,9–2,2 dygn; aldrig tio dygn, eftersom föda nästan alltid finns nära och
djuret då står i beredskap. 0,90 per 2,0 dygn ger `τ_ned = 19 dygn`, och 0,25
per 2,2 dygn ger `τ_upp = 7,6 dygn` (`PopParams.flock_tau_upp_dygn`,
`flock_tau_ned_dygn`). Ingen källa.

**Utfall** (`oppen6-256` frö 1–4, 400 tick, 0376 → 0379; 0377 och 0378 är
bitlika med 0376):

```
                                   frö 1     frö 2     frö 3     frö 4
medelbestånd tick 100–400          18 → 19   71 → 66   52 → 63   52 → 37
födslar                             0 → 0    36 → 50   34 → 45   28 → 21
artfrände i sikte vid besluten      6 → 5    21 → 28   22 → 27   18 → 16 %
par inom 50 m i medel             2,5 → 2,1 27 → 46   26 → 41   18 → 14
par kvar inom 50 m efter 10 tick  .30 → .32 .42 → .47 .44 → .55 .47 → .52
```

`oppen6` frö 1, 400 tick: 40 → 19 djur, 18 födslar, 33 dödsfall (0376: 33,
17, 24).

**Tolkning.** Sammanhållningen förbättras i alla fyra frön (0,41 → 0,47 i
medel), och födslarna stiger i tre. Skälet är troligen att en kamrat som
ses inte längre avtar samtidigt som den växer: ett par som håller ihop når
full affinitet och följer varandra med full vikt. Förbehåll: skillnaderna
i bestånd och födslar ligger nära frönas spridning.

### Pingschemat och minnet i dygn (0378)

Steg (c) i paketet om takterna (`docs/varldens-skala.md` 2.3): det som
räknades i tick räknas i tid. `AgentParams.tick_av(dygn)` ger
`round(dygn · DYGN / dt)` tick. `sense_idle_steps` (10) och
`sense_alert_steps` (3) heter `sense_idle_dygn` och `sense_alert_dygn`,
`social_memory_ticks` (12) heter `social_memory_dygn`; kommandoradens
`--sense-idle` och `--sense-alert` tar dygn. Den skrivna men olästa
`OrganismStore.sense_rate` följer med. Talen är desamma, eftersom en tick
redan var ett dygn; de sattes när en tick var 14,6 timmar och prövas om
med timticken (steg e).

**Bitprovet:** `oppen6` frö 1 400 tick och `oppen6-256` frö 2 60 tick, ren
HEAD mot arbetsträdet utan tidtagning och reservetiketternas radnummer:
inga skillnader. Invariantsviten godkänd.

**Inte gjort:** affiniteten, ropet och siktdragningen räknas per synrunda
eller observation, och att uttrycka dem i tid är en fråga om mekanismen,
inte ett enhetsbyte. De väntar på beslut.

### Takterna som ram (0377)

Användarens beslut 4 december (`docs/varldens-skala.md` 2.3): varje förlopp
i sin takt, djurens snabba funktioner per tick (en timme), djurens
långsamma och växternas snabba per dygn, växternas långsamma per vecka,
geologin per månad. Det här är steg (b), ramen, utan att något byter takt.

**Ändringen.** `Population._takt_tick(dygn)` översätter en takt i dygn till
tick, `n = round(dygn · DYGN / dt)`, och ett pass med takten går var n:e
tick med tidssteget `n · dt`, i början av sin period, som florans pass
redan gjorde. Världen får takten `PopParams.takt_varld_dygn` (förval 1);
`World.step(dt)` tar tidssteget som argument, och de nio ställen i
`world.py` som läste `WP.dt` läser `World._dt()`, som ger stegets
tidssteg under `step` och `WP.dt` för ett pass som anropas för sig (som
jämviktsskattningens hydropass). `flora_takt_dygn` räknades i tick och
räknas nu i dygn; fröns tak "per tick" är ett tak per dygn och skalas
som förut med takten i dygn.

**Bitprovet.** `oppen6` frö 1, 400 tick, och `oppen6-256` frö 2, 60 tick,
ren HEAD mot arbetsträdet, utskriften utan tidtagning: inga skillnader
utom radnumren i reservuttagens etiketter (`rad population.py:…`), som
följer källkodens rader. Invariantsviten godkänd.

**Prov med timtick** (`dt` = en timme, `oppen6` frö 1, 200 tick, drygt
åtta dygn): världen gick 9 pass med ett dygns tidssteg och floran 2.
Världens klocka ligger upp till en period före populationens, eftersom
passet går i början av perioden. Banan i provet är inte meningsfull:
konstanterna räknas fortfarande i tick (steg c).

**Inte gjort.** Djurens långsamma takt (kroppen per dygn) byggs inte här:
kroppen tar rörelsens kostnad per tick, och den måste samlas över dygnet
först. Det hör till steg (e). Geologin har ingen egen takt, eftersom inget
geologiskt pass ännu skiljs från världens.

### Pingtakten förklarar inte utspridningen (falsifierat, 4 december)

Användaren såg i klienten att djuren är mycket utspridda, utan synlig
flockning. En prob (`varfor.py` i jobbets tillfälliga katalog; `oppen6-256`
frö 2 och `oppen6` frö 1, tick 100/200/300, koden vid 0376) gav:

```
                                         oppen6-256          oppen6
andel som söker flocken (soc > 0,5)      100 %               100 %
flocken vinner när en artfrände syns     68 %                56 %
närmaste granne, median                  39 / 94 / 85 m      30 / 64 / 67 m
  vid slumpvis placering                 125 / 147 / 174 m   45 / 60 / 66 m
Clark–Evans                              0,71 / 0,80 / 0,77  0,78 / 1,09 / 1,19
granne inom 20 m                         35 / 11 / 0 %       37 / 14 / 9 %
vistelse i regionen, median              77 / 115 / 207 tick 27 / 44 / 47 tick
invandrare bland de levande vid tick 300 22 av 54            23 av 23
flockens styrka när den förlorar        0,29 mot vinnarens 0,53 (0,39 mot 0,67)
```

Viljan finns och verkar när en artfrände syns. Det som saknas är kontakten
(sikten under 10 m, ropet 47 m mot grannar 40–90 m bort) och, i `oppen6`,
någon att hålla ihop med: beståndet blir ensamma invandrare som stannar en
dryg månad.

Pingschemat (`docs/synens-axlar.md` 5) räknar i tick och sattes när en
tick var 14,6 timmar, så sedan 0250 uppdaterar ett djur i vila sin bild av
omgivningen var tionde dygn. Hypotesen var att det håller isär djuren.
**Mätt** (`oppen6-256` frö 1–4, 400 tick, `--sense-idle 1 --sense-alert 1`
mot förvalet):

```
                                   frö 1     frö 2     frö 3     frö 4
medelbestånd tick 100–400          18 → 21   71 → 67   52 → 49   52 → 37
födslar                             0 → 2    36 → 45   34 → 35   28 → 31
artfrände i sikte vid besluten      6 → 5    21 → 26   22 → 21   18 → 15 %
par kvar inom 50 m efter 10 tick  .30 → .17 .42 → .56 .44 → .45 .47 → .46
```

Skillnaderna ligger inom frönas spridning: pingtakten binder inte vid
dygnstick. Det som binder är steget inom dygnet, 6–22 m blint mot en sikt
under 10 m, och det är skälet till beslutet om djurens egen takt
(`docs/varldens-skala.md` 2.3). Pingtakten skrivs om i tid i det paketet.

### Kontaktropet (0376)

Beslutat 4 december (användaren): sikten byggs med en kontaktkanal, och
benägenheten att ropa är samma `sociability` som styr flocksökandet.

**Mekanismen.** I synrundan ropar den som inte ser någon artfrände, med
sannolikheten `soc_bias = 2·sociability − 1`; ett asocialt djur ropar
inte (`Population._kontaktrop`). Nivån vid lyssnaren är
`85,7 − 20·log10(r) − A(r)` dB (`phenotype.rop_niva_db`), med källnivån
och överdämpningen nära marken ur Green m.fl. 2020 (avsnitt 3.1 och
figur 2, avläst: 14 dB vid 5 m, 20 vid 10 m, 24 vid 20 m och därefter),
och ropet hörs över tröskeln 28,3 dB (avsnitt 3.2), alltså till 47 m.
Lyssnaren tar det starkaste ropet och minns platsen i `_hort` tills den
ser en artfrände, når platsen (en cell) eller hör ett nytt rop. Ett
sällskapligt djur utan artfrände i sikte söker sig dit som ett
flockanspråk med full vikt och utan kurs (`Agent._hort_anspravk`), före
flockens minne.

**Utfall** (`oppen6-256` frö 1–4, 400 tick, 0375 → 0376):

```
                                   frö 1     frö 2     frö 3     frö 4
rop / hörda                        3166/249  7924/1518 5440/1086 5979/850
medelbestånd tick 100–400          20 → 18   55 → 71   53 → 52   28 → 52
födslar                             9 → 0    32 → 36   45 → 34   14 → 28
artfrände i sikte vid besluten      6 → 6    22 → 21   25 → 22   13 → 18 %
flockanspråket vinner               — → 8    21 → 30   22 → 29   11 → 23 %
par kvar inom 50 m efter 10 tick  .35 → .30 .45 → .42 .45 → .44 .48 → .47
```

`oppen6` frö 1, 400 tick: 40 → 33 djur, 17 födslar, 24 dödsfall (0375: 31,
15, 30).

**Tolkning.** Ropet höjer medelbeståndet en femtedel och flockanspråket
vinner oftare, men födslarna och sammanhållningen står still. De flesta
rop hörs inte: 47 m räcker inte när djuren står hundratals meter isär, och
den som hör byter vid nästa beslut till födosök eller värme, eftersom
anspråken väljs hårt (beslut 5). Sikten tog halva födslarna (0375), och
ropet ger dem inte tillbaka. Förbehåll: ropet kostar ingen energi än,
spaningen ingen tid, och flockens minne (0373) stryker en plats inom
synvidden som inte syns, fast sikten nu skyms — den regeln skrevs för det
öppna synfältet och bör prövas för sig.

### Sikten skyms (0375)

Användarens iakttagelse 4 december: synfältet sattes när världen var en
öppen yta, och nu ska terräng och växter skymma. Varje cell inom
synvidden (70–120 m) sågs, viktad med 1/(1 + avstånd).

**Mekanismen.** Siktlinjens genomsläpp `τ` per cell i grannskapet räknas
längs en kedja mot djuret, där varje cell har som förälder cellen på
ringen innanför som ligger närmast den raka linjen (kubavrundning,
`Population._sikt_kedja`, cachad per räckvidd). Genom varje cell linjen
korsar faller `τ` med `exp(−k · LAD(ögat) · L)`, med ljusmodellens
`light_extinction` (0,5) och cellens bredd 10 m (halva i djurets egen
cell); `LAD(z) = Σ blad / h` över plantor högre än `z`, bladen jämnt
fördelade från marken. Terrängen stänger linjen där marken i cellerna
emellan står över lutningen till målet i ögonhöjd. Bladen och höjden
kommer ur tillväxtpasset, båda vägarna (numba-kärnan returnerar nu `leaf`
och `height`; numpy-vägen sparar sina): sikten ser samma krontak som
ljuset delas i, och den står still mellan florapassen. Krontaket ur
kärnan mot numpy-vägens efter två florapass: största relativa skillnad
4,4e-16, samma nollmönster.

Ögonhöjden (`phenotype.ogonhojd_m`) är huvudets mitt i förlagans stående
hållning, och för den som vid förra synrundan inte såg någon artfrände
höftens höjd plus avståndet från höften till huvudet: spaning, rest på
bakbenen. 0,13/0,21/0,26 m stående och 0,28/0,43/0,54 m spanande vid
0,3/1/2 kg.

`τ` har tre läsare: sektorperceptet väger varje cells bidrag med `τ`, en
artfrände syns med sannolikheten `τ` till sin cell (en dragning per
kandidat), och budgetens mål väljs bara bland celler som syns (en
dragning per cell; den egna cellen ses alltid).

**Kostnaden.** Första versionen räknade plantornas höjd ur lagret varje
tick, 30 ms per tick av 200 under profilering (`skott_hojd` över 270 000
plantor och en `bincount` per ögonhöjd). Med krontaket ur tillväxtpasset
kostar siktlinjen 4 ms per tick av 150 (`oppen6-256` frö 2, 200 tick,
cProfile). En numba-kärna som räknade höjden själv var långsammare än
numpy (97 ms, 38 ms med egen interpolation) och slängdes.

**Utfall** (`oppen6-256` frö 1–4, 400 tick, 0374 → 0375):

```
                                   frö 1     frö 2     frö 3     frö 4
artfrände i sikte vid besluten     24 → 6    61 → 22   54 → 25   49 → 13 %
medelbestånd tick 100–400          15 → 20   86 → 55   70 → 53   50 → 28
födslar                             4 → 9    70 → 32   70 → 45   43 → 14
par kvar inom 50 m efter 10 tick  .29 → .35 .52 → .45 .51 → .45 .66 → .48
förflyttning, m per tick            7 → 6    32 → 22   21 → 17    7 → 15
```

`oppen6` frö 1, 400 tick: 40 → 31 djur, 15 födslar, 30 dödsfall (0374:
39, 81, 58); 28 ms per tick (35), med färre djur.

**Tolkning.** Sikten ensam tar kontakten: djuren ser en artfrände i en
fjärdedel till en tiondel av besluten, flocken förlorar sin ram och
parningen sina möten. Det är vad proben förutsade, och skälet till att
dämpningen beslutades tillsammans med kontaktkanalen. Förbehåll: spaningen
kostar ännu ingenting (tiden ur budgeten är inte byggd), terrängen är
cellvis och skymmer därför grövre än den verkliga, och dragningarna per
kandidat och cell ändrar slumpströmmen, så att enskilda frön inte går att
jämföra bana för bana.

### Tidsbudgetens mål för födan (0374)

*Dynamikändring, rörelsen (`docs/synens-axlar.md` 10b, "Målet väljs av
budgeten").* Punkt 3 i paketet om födslarna och flockningen, första
delen. Användaren 4 december: betande djur springer inte runt medan de
betar; de står i princip stilla där maten finns.

Varje tick var en betestick med förflyttning: kursen och farten ur
nätverket och anspråken, i snitt 37–45 m per dygn, och den som gick längre
fick mer bete. Nu väljer `Population._budget_mal`, för djur där födosöket
eller svälten vinner, målcellen fritt inom synvidden:

    mål = argmin_c  d(c) / v_färd(M)  +  behov / I(M, ρ_åtk(c))

med `behov` ur tarmen, Shipleys intagstakt och Heglund & Taylors travfart,
samma storheter som budgeten i skugga (0252). Den egna cellen bäst: djuret
står kvar. Annars går det rakt till målcellens mitt. Ett mätt djur står
kvar. Intaget är oförändrat (svept yta och Hollings tak kring platsen), och
värmen, flocken och de andra anspråken rör sig som förut.

**Mätt** (`oppen6-256`, 400 tick, mot 0373):

```
                                   frö 1   frö 2   frö 3   frö 4
förflyttning, m per tick    0373     —      37–45 i alla frön
                            0374      7      32      21       7
medelbestånd tick 100–400   0373   18,9    61,3    51,4    34,4
                            0374   15,0    85,7    69,8    49,9
födslar                     0373     11      78      45      45
                            0374      4      70      70      43
utvandrare                  0373    519     666     628     711
                            0374    225     510     491     370
par kvar inom 50 m, 10 tick 0373   0,65    0,64    0,48    0,64
                            0374   0,29    0,52    0,51    0,66
```

Djuren står mer stilla, lämnar regionen mer sällan, och beståndet är
större. Sammanhållningen blev inte bättre: varje djur väljer sin egen bästa
cell inom synvidden, upp till 120 m bort, och frö 1 har för få par för att
säga något (2,3 i medel).

**Rökprov** `oppen6` 400 tick: invariantsviten godkänd, fauna 40 → 39
(12 efter 0373), 81 födslar (13), 35,7 ms/tick med fler djur.

### Socialt födosök: falsifierat

*Försök, inte byggt* (`docs/synens-axlar.md` 11). Punkt 2A i paketet om
födslarna och flockningen. Bäringen för födosök, svält, nedkylning och
termoreglering blandades med flockens termer (separation, kohesion,
alignment), behovets styrka mot flockens vikter, inom anspråket så att
valet mellan anspråken förblev hårt.

```
                                        frö 1   frö 2   frö 3   frö 4   summa/medel
par kvar inom 50 m efter 10 tick  0373   0,65    0,64    0,48    0,64    0,60
                            0373 + A     0,28    0,60    0,52    0,67    0,52
födslar                           0373     11      78      45      45     179
                            0373 + A       17      70      33      44     164
```

Utan minnet, mot 0372, var sammanhållningen oförändrad och födslarna
föll 173 → 116. Ett djur som väger in flocken medan det söker föda får
sämre föda utan att hålla ihop bättre. Användaren 4 december: betande djur
står i princip stilla där maten finns och rör sig sakta mot det de ser ett
par steg bort. Det som håller en betande flock samman är alltså att den
inte rör sig medan den betar, och det är tidsbudgeten (punkt 3).

### Flockens minne (0373)

*Dynamikändring, rörelsen (`docs/synens-axlar.md` 11).* Punkt 2B i
paketet om födslarna och flockningen.

Det fanns ett minne av senast sedda artfrände (`_nb_mem`, tolv tick,
dödräknat), men det användes bara om platsen låg inom synvidden: det
överbryggade synrundorna, inte en förlorad flock. Djuret som tappat de sina
hade inget att gå efter, och i `oppen6-256` ser djuren ingen artfrände i
36–60 % av besluten.

- `Population._acquire_neighbours` skriver `_flock_sett[id] = (x, y,
  kurs)` för varje kamrat det ser, bredvid affiniteten, och stryker posten
  när affiniteten faller under golvet.
- `Agent._flock_minne`: ser ett sällskapligt djur ingen går det mot platsen
  för kamraten med starkast affinitet. Kohesionens vikt gånger
  affiniteten väger dragningen. Ligger platsen inom synvidden och ingen syns
  där stryks den, och nästa kamrat prövas.

**Mätt** (`oppen6-256`, 400 tick, sammanhållningen över 250 tick):

```
                                       frö 1    frö 2    frö 3    frö 4
par inom 50 m kvar efter 10 tick  0372  0,60     0,58     0,54     0,45
                                  0373  0,65     0,64     0,48     0,64
födslar                           0372    18       86       48       21
                                  0373    11       78       45       45
medelbestånd tick 100–400         0372  17,0     75,1     47,9     23,1
                                  0373  18,9     61,3     51,4     34,4
```

Flocken vinner 20–44 % av besluten, varav 13–21 % ur minnet. Effekten är
liten och ligger inom frönas spridning.

**Försök före, inte byggt: socialt födosök (2A).** Födosökets, svältens
och värmens bäring blandad med flockens termer, med behovets styrka som
vikt. Utan minnet, mot 0372, frö 1–4: sammanhållningen oförändrad (frö
2–4; frö 1 fick för få par), födslarna 173 → 116 och medelbeståndet 163 →
141, mest i frö 1–2. Födosöket vinner när ingen syns, så blandningen hade
lite att verka på. Prövas igen ovanpå minnet.

**Rökprov** `oppen6` 400 tick: invariantsviten godkänd, fauna 40 → 12,
13 födslar.

### Avsvalningen vid insättning (0372)

*Dynamikändring, faunan (`docs/design-regleringen.md` 3).* Punkt 1 i
paketet om födslarna och flockningen, beslutat 4 december.

Grundare och invandrare fick `repro_cd` dragen likformigt över en hel
avsvalning (dräktighet plus laktation, 3,5–5,3 månader), båda rollerna.
Avsvalningen följer en kull. Ingen unge följer med en grundare eller en
invandrare, och den som inte bär får aldrig avsvalning av en parning.
Spridningen var till för att beredskapen inte skulle vara synkron vid
tick 0; säsongsgrinden samordnar den nu. I den öppna regionen bärs
beståndet av invandrare, så avsvalningen kom in med varje ny individ och
stängde grinden i 63–77 % av djurtickarna. Nu sätts `repro_cd = 0`.
Dragningen ur slumpströmmen står kvar, så resten av insättningen drar
samma tal.

**Mätt** (`oppen6-256`, 400 tick):

```
                         frö 1             frö 2
                      0371    0372      0371    0372
födslar                  3      18        13      86
avsvalning stänger    76,8 %   1,3 %    62,7 %   3,3 %
säsongen stänger      12,3    42,9      21,4    44,0
för liten              2,3    20,3       5,4    28,7
redo                   6,7    24,7       7,8    17,3
medelbestånd 100–400  14,0    17,0      36,0    75,1
```

Grinden stänger nu på säsongen och på massan; de för små är ungar och
unga djur (median 0,42 av kravet). Närmaste redo partner står i median
268–412 m bort, och ett möte varar fortfarande en tick: det är punkt 2–4.

**Rökprov** `oppen6` 400 tick: invariantsviten godkänd, fauna 40 → 22
(10 efter 0371), 5 födslar (0).

### Omlandets randband (0371)

*Dynamikändring, världen (`docs/varldens-skala.md` 5.3 punkt 5).*
Användarens beslut 4 december: invandringen ska inte spegla utvandrarna
utan vara en ström ur en population utanför regionen, skattad ur
tätheten. Första förslaget, landskapets täthet som ett långsamt medel av
regionens, föll på användarens invändning att en utvandrare då sänker den
antagna tätheten utanför fast den ökar antalet där. Därför har omlandet
eget tillstånd, och randen är sluten.

- **Bandet utanför randen**, ytan `L · w` med `w = √(4·D·τ)` ur djurens
  uppmätta förflyttning (≈ 300 m). En utvandrare läggs till bandet och en
  invandrare tas ur det. Bandet dras mot landskapets täthet med τ = en
  månad, för det som händer där och inte syns.
- **Landskapets täthet** är ett årsmedel av regionens och bandets täthet
  tillsammans, så en utvandring ändrar den inte.
- **Inströmningen** är Poisson(`ρ_ute · d̄ · L / π`) per tick, alltså
  flödet över en linje från djur med slumpvis riktning.
- **Invandraren** mallas på en slumpvis levande individ i regionen, inte
  på en utvandrare, och kommer in med kursen cosinusfördelad kring
  randcellens inåtnormal. Utvandrarnas förlagor och takten
  (`_utv_forlagor`, `_invandring_takt`) är borta.

**Mätt** (frö 1, 400 tick):

| | `oppen6` HEAD | `oppen6` 0371 | `oppen6-256` HEAD | `oppen6-256` 0371 |
|---|---|---|---|---|
| invandrare ut inom en tick | — | 118 av 860 | 2 000 av 3 746 | 65 av 429 |
| invandrare ut inom tio tick | — | 653 av 860 | — | 325 av 429 |
| in / ut | 3 020 / 2 961 | 860 / 835 | 3 746 / 3 656 | 429 / 465 |
| medelbestånd, tick 100–400 | 32,5 | 20,4 | 71,6 | 14,0 |

Över fler frön är medelbeståndet i `oppen6` 13–33 på HEAD och 20–27 med
bandet (frö 1–4), och i `oppen6-256` frö 2 31 på HEAD och 36 med bandet.
HEAD:s 72 i `oppen6-256` frö 1 bars av den gamla återkopplingen, där
studsande invandrare räknades som utvandrare och höjde takten.

**Utflödet stämmer med formeln lokalt, inte i medel.** Djuren står 3,6
gånger tätare än medel inom 20 m från randen. Med medeltätheten ger
formeln en tredjedel till en femtedel av det uppmätta utflödet, med
tätheten vid randlinjen stämmer den. Bandet ställer in sig nära remsans
täthet (5,7/km² mot remsans omkring 5), så randen är i lokal balans, och
regionens nedgång i `oppen6-256` frö 1 (80 → 9) kommer inifrån: 38
dödsfall och 3 födslar.

**Förbehåll:**
- 76 % av invandrarna går ut igen inom tio tick. Det är slumpvandringens
  återkorsningar, och de räknas med i flödet åt båda hållen.
- `w` antar oberoende steg och underskattar bandet när kursen håller i
  sig.
- Landskapets täthet följer regionen, och en region som dör drar ned den
  med ett års fördröjning. Omlandets egen biologi (§6) är den riktiga
  skattningen.
- Medelbeståndet är inte mätt över fler än två frön i `oppen6-256`.

**Rökprov** `oppen6` 400 tick: invariantsviten godkänd, fauna 40 → 10
(34 på HEAD; frö 1–4 ger 10–28 vid slutet).

### Grundarnas kost ur scenariot (0370)

*Dynamikändring, faunan och scenarierna (`docs/scenariers-anatomi.md` 2).*
Användarens beslut 4 december, väg a: scenariot anger grundarnas kost.
Grundarnas drag dras likformigt över fenotyprummet. Med `diet` likformig
mellan 0 och 1 var hälften asätare, och i en värld nästan utan kadaver
svalt de: över 0,6 svalt 31 av 34 grundare, under 0,4 ingen. Det var
grundarnas svält, den öppna raden från 0364, och den stängs här.

- **`fauna.kost`** i scenariot, `likformig` (förval) eller `vaxtatare`.
  Okända värden är fel.
- **Gränsen ur modellen:** `phenotype.diet_vaxtatargrans` löser var
  `herb_eff = scav_eff` i `diet_efficiency`, 0,5 med dagens symmetriska
  verkningsgrader. `u_diet_for` inverterar fenotypens `_lerp`.
- **Dragningen:** som växtätare dras grundarens u för `diet` likformigt
  under gränsen, med samma logit-invers som de andra dragen. Övriga drag
  är orörda.
- **Scenarierna:** `oppen6` och `oppen6-256` har `kost: vaxtatare`. De
  arkiverade behåller förvalet.

**Bitprov** med `kost` utelämnad (`oppen6` före nyckeln, 400 tick, frö 1):
banan är bitidentisk. De enda skillnaderna är den nya texten `kost
likformig` i sammanfattningen och radnummer i två reservetiketter.

**Mätt** med `kost: vaxtatare` (frö 1, 400 tick):
- `oppen6`: faunan 40 → 34, mot 9 efter 0369. Invariantsviten godkänd.
- `oppen6-256`: 1 av 80 grundare svalt (33 efter 0369), och beståndet stod
  på 58–81 (80 → 71).

Kvar, och inte rört här:
- **Grundarna stannar inte:** 74 av 80 grundare gick ut över randen inom
  10 tick i median, så beståndet bars av invandrare. Av dem kom 3 746 in,
  och 2 000 gick ut igen inom en tick (den öppna raden om studsandet).
- **Invandrare svälter fortfarande:** 62 av dem, efter 19 tick i median.
- **Nästan inga födslar:** omkring 7 på 400 tick (P5).

### Grundarnas reserv ur kroppen (0369)

*Dynamikändring, faunan (`docs/scenariers-anatomi.md` 2, `fauna`).*
Tidigare fick varje grundare `AP.E0` = 1,4 MJ i reserven, samma tal för
alla storlekar och 85 % glykogen. `seed_fauna` skalade den med 0,4–0,95 och
klämde den mot förvalstaket `E_cap_per_M`, eftersom fenotypens
`reserve_cap` sätts först i `Body.step`. Efter första ticken höll
grundarna därför 5–20 % av sitt eget tak och tömde det på två dygn. Nu
sätts `_reserve_cap` ur fenotypen före reserven. Grundaren får andelen
0,4–0,95 av sitt eget tak, en oförändrad konvention, fördelad på glykogen
och fett efter sin egen `fast_frac` räknat i energi. Det är regeln
`Body.step` lägger intaget i reserven med, så grundaren bär den reserv dess
kropp hade byggt.

**Mätt** (`oppen6-256`, frö 1, `runs/randen/randen.py` och `svalt3.py`):

| | före | efter |
|---|---|---|
| svalt inom 16 tick | 32 av 80 | 13 av 80 |
| grundare svultna på 400 tick | 41, efter 8 tick i median | 33, efter 19 tick i median |
| djur efter 400 tick | 7 | 17 |
| födslar på 400 tick | 4 | 5 |

Kosten avgör fortfarande vilka som svälter. 12 av 23 grundare med `diet`
0,8–1,0 svalt inom 16 tick, men ingen under 0,6. Invandrarna ärver
utvandrarnas kost, och 122 av dem svalt. Rökprovet på `oppen6`:
invariantsviten godkänd, och faunan gick 40 → 9 (19 före). Rökprovet är en
körning med ett frö, och utbytet över randen är stort, så det talet säger
lite om riktningen.

### Urvalet för provkörning på den öppna regionen (0368)

*Scenarierna, P10 steg 8 (`docs/scenariers-anatomi.md` 3).* Användaren
4 december bad om ett urval av scenarier för provkörning, och om en region
av samma storlek som den gamla 1024²-världen. Tre nya scenarier ersätter
torusens arbetshästar. Alla är utsnitt kring samma punkt på planeten som
`oppen6` (frö 1, 30° N, 8,5° O), så att den mindre regionen är mitten av
den större. Alla har `dt` utskrivet och floran ur jämviktsmodellen.

| scenario | radie | celler | ersätter |
|---|---|---|---|
| `oppen6-256` | 147 | 65 269 (256² = 65 536) | `f6-256`; 80 grundare i tre fläckar med radien 20 |
| `oppen6-256-utan-fauna` | 147 | 65 269 | `f6-256-utan-fauna-jamvikt` |
| `oppen6-1024-utan-fauna` | 591 | 1 049 617 (1024² = 1 048 576) | `f6-1024-utan-fauna-jamvikt` |

En sexhörning med radien R har 3R(R+1) + 1 celler. Radierna är de som
kommer närmast torusens storlekar.

**Mätt**, frö 1, invariantsviten godkänd i alla. 400 tick med `--stats` för
256-regionerna; 30 tick för 1024, i `runs/prov-oppen6-1024/`.
- `oppen6-256`: 11 s uppstart och 124 ms/tick. Ingen hav, 15,2 % sjö.
  Faunan gick 80 → 7, med 596 individer genom randen, 121 dödsfall och 4
  födslar. Floran växte från 552 till 822 t.
- `oppen6-256-utan-fauna`: 106 ms/tick. Floran växte från 559 till 830 t.
- `oppen6-1024-utan-fauna`: 61 s uppstart, 12,1 s/tick i medel över de
  första 30 tick, 9,5 GB minne och 29,5 % sjö. Torusens 1024² mättes i
  0296 till 2,8–3,8 s/tick och 7,4 GB, men mitt i transienten och utan
  `--stats`. Jämförelsen är inte gjord på lika villkor.

**Förbehåll**, som också står i filhuvudena och i scenariers-anatomi 3:
- **Faunan håller sig inte i regionen** (den öppna raden om faunans
  start). Ett ekologiskt prov med fauna på den öppna regionen finns alltså
  inte än.
- **Jämviktsstarten ligger under jämvikten.** Fuktindex W har median
  1,38 på den här punkten, mot träningens 0,41–0,55, och skattningen
  klämmer det. Floran växer därför med hälften på 13 månader.
- **Sjöandelen beror på regionens storlek:** 15 % vid radie 147 och 30 %
  vid radie 591. Planetens landskap har för många slutna sänkor (P11), så
  den större regionen är inte samma landskap i större skala.

`bildmatning.py` pekar fortfarande på det arkiverade `f6-1024`. Den är inte
prövad på den öppna regionen.

### Torusens scenarier arkiverade (0367)

*Scenarierna, P10 steg 8 (`docs/scenariers-anatomi.md` 3).* Användaren
4 december: alla scenarier som rör torusvärlden flyttas till ett arkiv.
Arton av tjugo scenarier körde på torusen (`varld.rand` utelämnad, förval
`torus`) eller på den platta världen. De ligger nu i `scenarios/arkiv/` med
en `README.md` som arkivrad. Kvar i `scenarios/` står `oppen6` och
`oppen6-utan-fauna`.

- **Rökprovet** i CLAUDE.md körs på `oppen6` i stället för `liten6`.
  Uppmätt med 400 tick, frö 1 och `--check-every 100`: 6,7 s körning,
  1,5 s uppstart, 16,6 ms/tick, och invariantsviten godkänd. Faunan går
  40 → 19, så scenariot är lika lite ekologiskt som `liten6` (40 → ~11).
- **Arkivet går att köra** tills torusen tas bort: `liten6` från
  `scenarios/arkiv/` gick 5 tick med invariantsviten godkänd.
- **Hänvisningar:** sökvägarna i `platsbild.py`, `bildmatning.py` och
  `docs/vaxternas-livscykel.md` pekar på arkivet, och exemplet i
  `kor.sh` på `oppen6`. `platsbild.py` viker fortfarande torusen.
- **De platta `f4`-scenarierna**, en öppen fråga i
  scenariers-anatomi 5, är därmed avgjorda: arkiverade.

Ingen kod ändrades, så bitprovet behövs inte.

### Markörerna över djuren (0366)

*Klientpatch, P9, instrument (`docs/bilden.md` 14, D5).* Djuren är svåra
att se. På några hundra meters håll är ett djur en bildpunkt, och nära
skyms det av plantorna. `web/js/markorer.js` ritar på en genomskinlig
2D-yta (`#markor`) ovanpå bilden, när M är på:
- en lodrät linje på 36 bildpunkter från ryggen och uppåt, ljus med mörk
  kant;
- överst djurets id och våta massa, t.ex. `376685 · 3,70 kg`.

Platsen är den ritade kroppens, ur `djur.lage`: samma uppspelningsklocka,
samma kopia av torusen och ungen vid sin mor. Markören följer alltså
djuret. Markörerna ritas ovanpå allt och syns genom terräng och plantor.
Etiketterna läggs närmast först, och en etikett som skulle täcka en redan
lagd utelämnas, medan linjen ritas ändå. Bildtexten får konventionen när
markörerna är på.

**Prövat** mot `liten6` med 92 djur, i headless Firefox:
- `runs/bild3d/markorer-hog.png`, från 60 m höjd: 37 markörer och 13
  etiketter;
- `markorer-lag.png`, längs marken: 42 markörer, varav 5 med etikett vid
  horisonten;
- `markorer-nara-b.png`, inne i tät växtlighet medan servern gick:
  markörerna syns genom plantorna.

`rita()` tar 0,26 ms per bildruta med 35 synliga djur (200 anrop i
följd). Självtestet godkänt.

### Kroppen i klienten (0365)

*Klientpatch, P9 (`docs/bilden.md` 13.2, `docs/djurens-anatomi.md` 4).*
`web/js/djur.js` ritar djuret ur protokoll 26:s delar efter förlagan
(`djurets_forlaga.py`). Ellipsoiden från 0311 är borta.

- **Kroppen:** bålens längd ur ramen och omfånget ur det som finns i bålen
  nu (0,74 av det magra plus reserven och fostret, delat med densiteten).
  Ett fett djur blir rundare och ett avmagrat smalare, men inget av dem blir
  kortare. Steget är `λ = 0,325 · M^0,352` och höften står på `λ/2`.
  Benen är tre segment i sicksack med förlagans vinklar, och deras bredd
  följer benens volymandel. Askandelen gör de nedre delarna grövre. Halsen
  är så lång att munnen når marken på räckvidden `0,5 · (M/60)^⅓` när
  djuret betar. Vapnet ger en bredare skalle. Färgen är förlagans brunt,
  ±20 % ur id.
- **Hållningen och gången:** vid födosök (anspråk 6) sänks huvudet och
  benen böjs, mjukt över bildrutorna. Annars står djuret. Benen går i trav
  med en cykel per steglängd tillryggalagd sträcka, högst en femtedels
  cykel per bildruta. Kedjans böjning söks så att dess längd når foten, och
  kedjan vrids kring leden så att foten hamnar på marken. Flykt och termoreglering har ingen egen hållning
  än.
- **Ungen:** en unge som diar ritas vid moderns sida, så att kropparna
  nätt och jämnt inte möts (halva bredden av var och en plus 2 cm), med
  hennes riktning. I provet stod ungen (0,43 kg) 10 cm från modern
  (1,49 kg).
- **Skuggan:** varje delsamling har en tvilling i plantornas skuggscen
  (0355), med samma geometri och samma instansmatriser. Djuret skuggar
  alltså marken, plantorna, andra djur och sig självt inom 50 m från
  kameran, och tar emot plantornas skugga. Kartans texel är 2,4 cm, så en
  kropp på 25 cm blir en kantig skugga på omkring tio texlar, och de tunna
  benen faller ofta mellan texlarna.
- **Detaljnivåerna:** inom 30 m ritas bål, hals, huvud med nos, svans och
  benen i tre segment med leder och tassar. Längre bort ritas bål, hals,
  huvud och ett segment per ben. Den tredje nivån i 13.2, en utdithrad
  ellipsoid bortom 200 m, är inte byggd.

**Prövat** mot `liten6` i headless Firefox, pausat (bilder i `runs/bild3d/`):
- `djur-sida0.png`: ett stående djur på 3,8 kg från sidan, jämfört med
  förlagans panel A;
- `djur-steg.png`: samma djur mitt i steget, med cykeln satt;
- `djur-bete-utankron.png`: ett betande djur (2,4 kg) med munnen vid marken;
- `djur-40m.png`: mellannivån;
- `djur-unge.png`, `djur-unge-nara.png`: ungen vid modern;
- `djur-skugga0.png`, `djur-skugga1.png`: skuggan utan och med floran.

Självtestet godkänt. Med 680 djur och kameran över landskapet tar sidans
JavaScript 4,3 ms per bildruta i median, mot 0,8 ms på HEAD (80 prov på 8 s
vardera, iGPU:n). Bildtiden styrs av floran.

**Iakttaget:** kronskiktets lyft (0357) lägger den ritade marken 15–18 cm
över `hojdM` där djuren står. Djuren mäts mot `hojdM`, så ett betande djur
syns nedsjunket i kronskiktets yta. Det är en fråga om vad kronskiktet är,
inte om djuret, och står som öppen rad.

### Kroppens delar på tråden (0364)

*Instrumentpatch, P9 (`docs/djurens-anatomi.md` 4, `docs/bilden.md` 13.2).*
Förlagan ritar kroppen ur ramens massa, den magra vävnaden, fettet och
fostret. Bildrutan bar bara den våta massan, massan mot `M0`, predationen
och fosterandelen mot målet. Protokoll 26 lägger till per djur, ur `Body`
och `Phenotype`:

| fält | storhet |
|---|---|
| `fauna_mager_kg` | `M_lean_wet()` |
| `fauna_reserv_kg` | `M_reserve_wet()`, glykogen med sitt vatten plus fettväv |
| `fauna_ram_kg` | `_M_peak / LEAN_DM_FRAC`, aldrig under den magra massan |
| `fauna_foster_kg` | `M_fetus_wet()` |
| `fauna_askandel` | `pheno.structure` |
| `fauna_mor` | `mother_id` medan `Agent.dias(t)`, annars −1 (int64) |

Bitar på tråden: 5 · 4 + 8 = 28 byte per djur, okomprimerat.

**Prövat:**
- I `f6-256` frö 1, var 25:e tick upp till 300, gick alla fält oförändrade
  genom `pack`/`unpack`.
- Ramen låg aldrig under den magra massan, och mager/ram var som lägst
  0,76.
- Inget djur var dräktigt och ingen unge diade i de korta körningarna.
  Därför prövades vägarna med satta tillstånd i `liten6`: gest_M = 0,02 kg
  gav `fauna_foster_kg` = 0,100 (= 0,02 / `FETUS_DM_FRAC`), och en unge
  med `mother_id` och spärren i framtiden gav moderns id. Moderns eget
  fält var −1.

**Bitprov:** ren HEAD mot arbetsträdet, `liten6` 400 tick frö 1. Noll
skillnad, och invariantsviten godkänd.

**Iakttaget vid sidan av, inte utrett:** `f6-256` frö 1 sätter i dag ut
12 djur, inte scenariots 80, och de är 2 vid tick 225. `oppen6` har 12 vid
start och 2 vid tick 300. I `runs/p270-fauna` var det 80 vid start och 33
vid tick 1 000, innan beståndet växte. Se den öppna raden.

### De stående döda i bilden (0363)

*Klientpatch, P9 (`docs/bilden.md` 9.12, 9.16).* Ett blad är stående dött
med sannolikheten lika med de dödas andel av plantans bladyta, valt ur
bladets och skottets nummer, och ritas i halmens färg. Bladandelen, det
betade, gör bara bladen kortare: före 0363 drog den också färgen mot brunt.
Kronskiktet räknar tätheten på levande och döda blad, och färgen dras mot
halmen efter de dödas andel. Mellanbandets rader har en tolfte plats för
andelen.

Självtestet OK. Bilder (`runs/bild3d/dod-nara.png`, `dod-hog.png`): halmen
syns som enstaka blad i tuvorna, och kronskiktet på avstånd får en
olivton. Kostnaden är inte mätt; ändringen är en hash per hörn.

### De stående döda på tråden (0362)

*Instrumentpatch, P9 (`docs/bilden.md` 10.3).* Bilden ska rita de döda
(0361) som bruna skott. `vaxtgeometri` räknar plantan som sitt stående
skott, levande plus döda: höjden och skottens antal ur hela det stående
skottet, och kronan ur den stående bladytan. De döda bladen är poolens
massa minus dess strukturmassa. Varje planta bär de dödas andel av
bladytan, och varje cell de dödas bladarealindex. Kronskiktets höjd, radie,
struktur och bladandel vägs nu med den stående bladytan, medan Λ fortfarande
är bara de levande bladen. Stillbilden (`platsbild.py`) anropar utan döda,
som förut.

**Mätt** i `oppen6-utan-fauna` efter två år (`runs/c1/dod_vf.py`):
- de döda är 22 % av plantans bladyta i median (p5 0,10, p95 0,35);
- höjden ändras knappt: medianen går från 0,490 till 0,492 m;
- de döda har i medel Λ 0,19 mot de levandes 0,55 i celler med blad;
- plantraderna avkodas med fel högst 0,002 i andelen
  (`runs/c1/prov_plantrutor.py`);
- `kronskikt` tar 2,0 ms;
- bitprov på `liten6`: noll skillnad, invariantsviten godkänd.

### Stående döda (0361)

*Dynamikändring, floran (`docs/vaxternas-livscykel.md` 3.1).* Användaren såg
tuvorna växa och krympa över årstiderna och ville att de skulle vissna i
stället. Modellen fällde förna i jämn takt året om och lade den direkt i
förnan, så en planta som växte långsammare än förnafallet krympte, och
bilden visade det.

**Mekanismen:** skottets del av förnafallet står nu kvar på plantan som
stående döda, en egen pool med massa, strukturmassa och kväve utanför
`mass`. Poolen faller till förnan med andelen `flora_dod_fall = 0,1` per
månad, en konvention utan källa. Roten går till förnan som förut. När
plantan dör faller hela poolen. Kvävebalansen räknar in poolen
(`invariants.py`), och båda vägarna delar uttrycket i skalet.

**Mätt:**
- `--verify-flora-growth` på `liten6`: högst 4e-16 relativt;
- rökprovet: invariantsviten godkänd;
- fem år i `oppen6-utan-fauna` mot HEAD: den levande floran är oförändrad
  till sista siffran, förnan är 2,4 % mindre och den fria näringen 0,2 %
  lägre;
- de stående döda planar ut på 8 700 kg, 28 % av det stående skottet i
  median, och toppar i slutet av den torra årstiden;
- med fauna ger slumpen ±1 %;
- en plantas största skott delat med dess minsta under ett år går från 1,35
  för det levande till 1,26 för levande plus döda.

**Förbehåll:**
- fallets takt är en konvention;
- de döda skuggar inte, äts inte och väger inte i anspråket;
- vissnandet följer inte årstiden: bladen dör i jämn takt (TODO.md).

### Cellnätet (0360)

*Klientpatch, P9 (`docs/bilden.md` 11.4).* Användaren ville kunna slå på ett
svagt nät som visar cellindelningen. Terrängens skuggare ritar en linje
längs mittnormalen mellan de två närmaste cellcentrumen. Linjen är omkring
en bildpunkt bred och tonas bort där cellerna blir mindre än omkring åtta
bildpunkter. Tangenten N slår på och av nätet, och HUD:en nämner den.
Självtestet OK. Bilder: `runs/bild3d/nat-hog.png` och `nat-lag.png`.

### Kronskiktets ljus (0359)

*Klientpatch, P9 C3 (`docs/bilden.md` 9.16).* Användaren bad om C3:s ljus
med Li & Strahler. Det byggdes i två delar.

**Kronskiktet bär den bladyta som inte ritas.** Första provet tog ljuset
bortom 120 m, och då syntes en grön skiva kring kameran. Marken nära bar
anspråkets ton (0352), som mättas vid anspråket 0,25, medan bladens
täckning ur Λ har median 0,18. Nu räknar klienten per cell den ritade
andelen av bladytan med hörnskuggarens uttryck, `min(1, K · bredMax / n)`
vägt med plantans bladyta. Kronskiktets täthet är `kΛ · (1 − andelen)`.
Det ersätter anspråkets ton på land och 0357:s övertoning mellan 15 och
120 m.

**Ljuset:** Li & Strahler (1992), fallet med slumpvis höjd:
- solbelyst mark ur ekv. 3, solbelyst krona ur ekv. 12–13, skuggad krona
  och skuggad mark som resten;
- kronornas b/R kommer ur 0358;
- de skuggade andelarna får bara himlens ljus.

**Mätt:**
- rakt uppifrån med sol 30° från zenit faller reflektansen från 0,161 på bar
  fuktig jord till 0,091 vid Λ 5,5 med styva blad;
- hotspotten syns i huvudplanet: 0,044 till 0,116 vid b/R 1;
- kostnaden mättes A/B i samma session: inom bruset på RTX 5060 Ti, och
  +0,6 ms av 74 på AMD;
- självtestet OK.

**Förbehåll:**
- albedoprovet är inte avgjort. Okes 0,18–0,25 är kortvågsalbedo, och en
  källa för synligt albedo saknas;
- skålformen och övergångstestet är inte gjorda;
- landskapet ser glesare ut än före 0359, eftersom anspråkets ton
  överskattade bladens täckning.

### Kronornas form och färg på tråden (0358)

*Instrumentpatch, P9 C3 (`docs/bilden.md` 10.3).* Li & Strahlers ljus
behöver kronornas form, och kronskiktets färg behöver deras struktur och
bladandel. `viewframe.kronskikt` räknar nu med `vaxtgeometri` och skickar
tre fält till i rutgruppen `flora`:
- **kronradien:** vägd med kronans yta, som log2;
- **strukturen och bladandelen:** vägda med kronans yta, som inom en cell är
  proportionell mot bladytan.

Λ och höjden är bitlika med 0356 (`runs/c1/kron_prov2.py`).

**Mätt** i `oppen6-utan-fauna` efter två år:
- 1,8 ms per anrop;
- kronradien har median 1,5 m (p5 0,16, p95 3,4);
- höjden delad med diametern, b/R, har median 0,2 (p95 1,7). Kronorna är
  alltså platta skivor, eftersom radien kommer ur täckningen och höjden ur
  skottets mekanik;
- strukturen har median 0,55, och bladandelen är 1 utan fauna;
- kvantiseringsfelet är högst 0,028 i log2 radie och 0,002 i struktur.

Bitprov på `liten6`: noll skillnad, invariantsviten godkänd.

### Kronskiktets höjd (0357)

*Klientpatch, P9 C3 (`docs/bilden.md` 9.15).* Marken lyfts till
medelhöjden av den yta man ser uppifrån: cellens bladviktade höjd gånger
täckningen `1 − e^(−kΛ)`, ur 0356, med k = 0,5. Lyftet ligger i en egen
textur och interpoleras bilinjärt i terrängens hörnskuggare. Nära kameran,
där de ritade skotten bär bladen, ligger marken kvar: lyftet tonas in mellan
15 och 120 m (konvention).

**Mätt** i `oppen6`:
- lyftet är 0,27 m i medel och högst 0,82 m;
- bilden ändras lite: 0,27 per bildpunkt i ögonhöjd och 1,1 från 25 m, av
  255. Världen är gles (Λ median 0,39);
- bilden tar 4,15–4,35 ms mot 3,95–4,3 ms utan på RTX 5060 Ti
  (omväxlande körningar), inom bruset;
- självtestet OK.

**Förbehåll:**
- djur och vatten står kvar på markens höjd;
- terrängskuggan räknas utan lyftet;
- C3:s ljus (Li & Strahler) och albedoprovet uppifrån återstår.

### Kronskiktet per cell på tråden (0356)

*Instrumentpatch, P9 C2 (`docs/bilden.md` 10.3).* För att kunna lyfta marken
mot vegetationens höjd behöver bilden två tal per cell, som
`viewframe.kronskikt` räknar med samma formler som `vaxtgeometri`:
- **bladarealindex Λ:** summan av cellens plantors bladyta
  `sla · blad / B_K` i cellareor, som ljuspasset räknar den;
- **den bladviktade medelhöjden:** plantornas höjd ur skottets mekanik,
  vägd med deras bladyta.

Båda går i rutgruppen `flora`, Λ i steg om 1/16 och höjden som log2 i steg
om 4 %.

**Mätt** i `oppen6-utan-fauna` efter två år (`runs/c1/kron_prov.py`):
- 1,5 ms per anrop;
- 3 767 av 3 997 celler har blad;
- Λ har median 0,39, 95:e percentilen 1,85 och största värde 5,5;
- höjden har median 0,50 m och 95:e percentilen 1,07 m;
- kvantiseringsfelet är högst 0,031 i Λ och 0,027 i log2 höjd.

I sidan med `oppen6`: Λ 0,52 och höjd 0,58 m i medel över cellerna med
blad, självtestet OK. Bitprov på `liten6`: noll skillnad, invariantsviten
godkänd.

### Plantornas skuggor (0355)

*Klientpatch, P9 C5 (`docs/bilden.md` 9.14).* Den andra delen av
skuggorna, efter terrängens egen i 0354:
- **kartan:** en skuggkarta från solen, 4096 × 4096 texlar över ±50 m kring
  kameran, låst till texelrutnätet;
- **kastare:** närbandets tre närmaste nivåer, ritade med samma
  hörnskuggare i en egen scen;
- **mottagare:** ljusfunktionen läser kartan för alla ytor. Punkten flyttas
  5 cm mot solen och jämförs i 3 × 3 texlar, och skuggan tonas bort mot
  kartans kant.

**Mätt** i `oppen6` med solen låst på 25°:
- skuggpasset tar 1,6 ms på RTX 5060 Ti och 12,5 ms på AMD, med 7,1–7,6
  miljoner trianglar;
- bilden tar 3,85 ms med skuggan mot 3,55 ms utan på NVIDIA, och 64,6 mot
  57 ms på AMD;
- bildtakten i sidan är 60/s på NVIDIA och 12/s på AMD;
- självtestet OK.

Bilden (`runs/bild3d/c5b-tva.png`): plantorna kastar långa skuggor på
marken, och snåren skuggar sig själva.

**Förbehåll:**
- bortom 50 m finns bara terrängens skugga;
- djuren kastar ingen skugga;
- på AMD är sidan för tung sedan 0353, och det är oprövat om det går att
  lösa med lägre tak eller lägre upplösning för den grafiken.

### Terrängens egen skugga (0354)

*Klientpatch, P9 C5 (`docs/bilden.md` 9.14).* Användaren ville ha skuggor
av markformerna. En skuggtextur med två texlar per cell räknas på
grafikkortet: för varje texel marscherar en stråle mot solen över samma
Catmull-Rom-yta som terrängen, med 48 steg från 2 m till omkring 1,6 km.
Synligheten är den andel av solskivan (0,53°) som står över horisonten.
Ljusfunktionen `ljusAv` dämpar solens direkta ljus med den, så terrängen,
vattnet, plantorna och djuren skuggas av markformerna. Texturen räknas om när
höjden ändras, eller när solen vridit sig 0,25° och en sekund gått.

**Mätt** i `oppen6`:
- passet tar 1,0 ms på RTX 5060 Ti och 18,6 ms på AMD (658 × 658 texlar);
- 9,5 % av ytan ligger i skugga vid solhöjden 3,8°, och ingen vid 30°;
- självtestet OK;
- bilder: med och utan skugga i samma ögonblick vid 6° sol
  (`runs/bild3d/c5-medutan.png`).

**Förbehåll:** solens höjd följer årstiden, som går fort i simuleringen. I
proven låstes solens riktning i sidan. Regionens sluttningar är flacka, så
skuggorna syns bara vid låg sol.

### Fler skott per planta (0353)

*Klientpatch, P9 (`docs/bilden.md` 9.12).* Med 0351:s tak (128, 32, 8 och 3
skott per planta) bar de ritade skotten 3–18 % av bladytan. Floran kostade
ändå bara cirka 1 ms av bildens 16,7 på RTX 5060 Ti, och användaren gav
fritt fram att ändra taken. Nu är nivåerna:

| nivå | skott | blad per skott | segment per blad |
|---|---|---|---|
| till 12 m | 1 024, mot 256 från 6 m | 6 | 4 |
| till 40 m | 256, mot 64 från 25 m | 4 | 3 |
| till 120 m | 64, mot 16 från 90 m | 3 | 2 |
| till 300 m | 16 | 3 | 1 |
| mellanbandet | 4 | 2 | 1 |

**Mätt** i `oppen6` från fyra kamerahöjder, med `runs/c1/ritad-yta.js` och
`runs/c1/matning6.js`:
- ritad andel av bladytan nivå för nivå: 79–83 %, 55–58 %, 18 %, 6 % och
  4 %;
- grafikkortet 1,8–2,4 ms per bild, mot 1,4–1,7 ms;
- 3,9–5,0 miljoner trianglar och 70–74 ritanrop;
- bildtakten 16,7 ms (60/s), både före och efter, enligt loopens tidtagning;
- självtestet OK.

HUD:ens bildtid visade 19–21 ms strax efter laddningen, eftersom det
glidande medlet ännu bar uppstarten. På AMD är taken inte mätta.

### Täckningen i marken under plantorna (0352)

*Klientpatch, P9 (`docs/bilden.md` 9.12).* Sedan 0320 tog terrängen bort
täckningens gröna ton inom plantornas band, eftersom plantorna skulle bära
den själva. Med 0351 bär de ritade skotten bara 3–18 % av bladytan, och
marken syntes bar där 89 % av cellerna är slutna. Nu ligger tonen kvar under
plantorna, med samma konvention som bortom banden, och skotten står ovanpå.

Utfall i `oppen6` (`runs/bild3d/mark-*.png`): landskapet är grönt där
modellen säger att det är slutet, och plantorna syns som tuvor och örter på
det. Självtestet OK.

**Förbehåll:** tonen ligger på marknivå, fast bladen sitter upp till h. Ett
kronskikt i höjden (C3) är inte byggt.

### Skotten i sin storlek (0351)

*Klientpatch, P9 (`docs/bilden.md` 9.12).* Användaren tyckte att 0346:s
plantor såg konstiga ut: strån som stack upp genom en grön platta. Plattan
var n/K skotts blad i en klump, och den blev platt eftersom dess yta skulle
täcka plantans fläck.

**Ny form:** varje ritat skott har nu modellens höjd, stjälkdiameter och
bladyta (0350). Konventionerna följer gräsplantans byggnad efter
Kelvinsongs schema, som användaren hittade:
- bladen sitter omväxlande, i två rader för böjliga skott och i spiral för
  styva;
- kvoten längd/bredd är 20 till 2,5, och formen är strå eller skiva;
- bladen böjer sig nedåt.

Skottens antal per planta har ett tak som faller med avståndet: 128, 32, 8
och 3. Skuggaren bygger skotten ur plantans tal och en mall som bara bär
hörnens nummer.

**Mätt** i `oppen6`, Firefox utan fönster:
- 1,4–1,7 ms per bild på RTX 5060 Ti, varav floran 0,7–1,2 ms;
- 19,3 ms på AMD, mot 27–28 ms med 0346;
- 2,8–3,4 miljoner trianglar;
- självtestet OK.

**Iakttaget:** modellens bladyta är fem gånger den täckta ytan, och plantorna
nära kameran har omkring tusen skott. De ritade skotten bär 18 % av
bladytan inom 15 m, 8 % till 60 m och 3 % längre bort, så marken syns bar
där 89 % av cellerna är slutna. Bladen ligger i flera skikt, och bara det
översta syns: täckningen är 1 − e^(−k·LAI) ≈ 0,92. Det som saknas i bilden
är alltså täckningen, inte alla blad.

### Skottets form på tråden (0350)

*Instrumentpatch, P9 (`docs/bilden.md` 10.3).* För att bilden ska kunna rita
riktiga skott i sin storlek skickar servern två tal per planta ur skottets
mekanik, `viewframe.skott_form` (0344):

- **bladytan per skott** med alla blad kvar: bladmassan P = M(h) · (1 − s(h))
  gånger bladytan per kilo, 2,2 cellareor/kg / B_K · 100 m² = 20 m²/kg som i
  ljuspasset (Wright m.fl. 2004);
- **stjälkens diameter**: tvärsnittet A = S / (ρ_torr · h), där S är
  stödmassan utan nerverna V = ω · P^1,75 (`phenotype.skott_stod`).

Båda räknas en gång över höjdens tabell och interpoleras sedan, eftersom
fixpunkten i `skott_stod` tar 80 varv. De går som log2 i 8 bitar (steg 8 %
respektive 4 %) i båda banden.

| höjd | bladyta per skott | stjälkens diameter |
|---|---|---|
| 0,05 m | 11 cm² | 0,46 mm |
| 0,2 m | 69 cm² | 1,1 mm |
| 0,5 m | 267 cm² | 2,3 mm |
| 1 m | 847 cm² | 4,3 mm |
| 3 m | 0,72 m² | 14 mm |

**Mätt:**
- i sidan med `oppen6`: bladyta 79, 268 och 1 541 cm² och diameter 1,2, 2,3
  och 6,0 mm i 5:e, 50:e och 95:e percentilen; självtestet OK;
- plantblocket fram och tillbaka: största fel 0,055 respektive 0,027 i log2;
- plantblocket växte från 10,2 till 11,8 byte per planta;
- bitprov på `liten6`: noll skillnad, invariantsviten godkänd.

### Bildtiden i HUD:en (0349)

*Instrumentpatch, P9 (`docs/bilden.md` 9.13).* HUD:ens sista rad visar:
- bildtiden som glidande medel över omkring 20 bilder;
- loopens JavaScript-tid;
- grafikkortet, som webbläsaren uppger det.

Firefox ger ett grovt namn, men det räcker för att skilja korten åt.

Mätt i Firefox utan fönster med vanliga inställningar, i `oppen6` från
startkameran:
- AMD Raphael: "bild 25.6 ms (39/s), varav JavaScript 0.8 ms  grafik:
  Radeon HD 3200 Graphics, or similar";
- RTX 5060 Ti med PRIME: "bild 16.7 ms (60/s) … NVIDIA GeForce GTX 980, or
  similar".

Självtestet OK på båda. Ritningen ändras inte.

### Florans konvention i HUD:en (0348)

*Rättelse, P9.* Texten skrevs innan 0346 fick sin detaljnivå, och den sade
"upp till 8 element (3 bortom 300 m)". Detaljnivån slutar vid 60 m
(`DETALJ_M`), så texten säger nu "upp till 8 element inom 60 m och 3 längre
bort". Inget annat ändras.

### Gallringen och bildens kostnad (0347)

*Prestandapatch, P9 (`docs/bilden.md` 9.13).* Före gallringen mättes var
bildens tid går, i `oppen6`, Firefox utan fönster, 1366 × 682 bildpunkter,
från tre kamerahöjder.

**Grafikkortet var den största skillnaden.** Användarens Firefox ritar på
processorns inbyggda AMD Raphael. Där kostar hela scenen 23–33 ms per bild,
mot 1,4–1,7 ms på RTX 5060 Ti med PRIME. Grafikkortets tid mättes som 30
bilder i följd med en synkronisering efteråt, eftersom en synkronisering
kostar 70–90 ms utan fönster.

På AMD följer florans tid upplösningen: 21,8, 11,8 och 8,4 ms vid full,
halv och kvarts upplösning. Kostnaden ligger alltså mest i bildpunkterna.
JavaScript tar 1–7 ms per bild, varav uppackningen av närbandet 1,4–5,6 ms
per bildruta från servern.

**Gallringen:** bara 21–39 % av plantorna låg i synfältet, men alla bands
hörn räknades. Nu är varje band delat i kvadratiska bitar (30, 75 och
250 m), var och en ett eget nät med en gränssfär. three.js hoppar över
bitarna utanför synfältet och ritar de synliga närmast först.

**Mätt:**
- trianglar per bild: 1,7–2,1 miljoner mot 2,8–3,5 utan gallring;
- tid per bild: RTX 5060 Ti 1,3–1,8 ms mot 1,6–2,0 ms, AMD oförändrat
  (27,5–28,7 mot 27,6–29,6 ms);
- bilden: noll avvikande bildpunkter mellan gallrat och ogallrat i alla tre
  kamerorna (`runs/c1/matning5.js`);
- självtestet OK.

Gallringen är grunden för plantor med fler hörn. Den hjälper inte AMD i dag,
eftersom kostnaden där ligger i bildpunkterna.

### Plantan som sina skott (0346)

*Klientpatch, P9 (`docs/bilden.md` 9.12).* `flora.js` ritar plantan som
en fläck av skott i stället för en krona eller en tuva:

- **Modellens:** höjden, antalet skott (0345) och den täckta ytan.
- **Konvention:** upp till 8 element (3 bortom 60 m och i mellanbandet) i en
  gyllene spiral över den täckta ytan, vart och ett för n/K skott och med
  radien r/√K. Formen följer styvheten: strån för böjliga skott, stjälkar
  med en bladklump från en tiondel av höjden till toppen för styva, som
  ljuspasset lägger bladen.
- **Borttaget:** kronan som ellipsoid, stammen under en lyft kronbas och
  tuvans höjd som krympte med bladandelen.

Den första versionen lade bladen i toppen, som mekaniken bär dem
(Givnish). Det gav parasoller på stjälkar, och dynamiken räknar med bladen
jämnt från marken, så klumpen sträcker sig nu längs skottet.

**Mätt** i `oppen6`, frö 1, tick 20 000–60 000, Firefox utan fönster:
22 000–33 000 plantor i närbandet, varav 800–1 000 inom 60 m; 3,2–4,0
miljoner trianglar skickade per bild mot 8,9 miljoner med en enda nivå om 8
element. Mellanbandet hoppar över det närbandet ensamt ritar. Självtestet
OK. Bilder: `runs/bild3d/skott-*.png`; före: `runs/c1/skott-fore.png`.

Inte mätt: bildtakten på arbetsstationen. Formen är grov: en styv planta
är en spetsig buske, och stråna är få.

Ny öppen punkt för floran, iakttagen i 0345: rotarean har faktorn (1 − s),
och `s` följer av skottets höjd sedan 0344.

### Plantans antal skott på tråden (0345)

*Instrumentpatch, P9 (`docs/bilden.md` 10.3).* Sedan 0344 är en planta n
skott av samma ärvda höjd, och användaren ville se höjden och utbredningen
i bilden. Höjden fanns redan i raderna. Antalet skott räknas nu som
skottmassan delad med massan hos ett skott av plantans höjd, ur skottets
optimum i `phenotype.skott_tabell` (`viewframe.skott_antal`). En planta som
väger mindre än ett helt skott har ett skott. Antalet går som log2 i 8 bitar,
0–16 i steg om 1/16 (4 % i antalet), i båda banden: `flora_nara_skott` i
bildrutan och `skott` i plantblocket.

**Mätt** i `oppen6-utan-fauna`, frö 1, efter två år (`runs/c1/skott_antal.py`):

| höjd | andel av plantorna | skott, median / 95:e percentilen |
|---|---|---|
| under 0,3 m | 24 % | 155 / 6 557 |
| 0,3–0,6 m | 36 % | 62 / 2 521 |
| 0,6–1 m | 23 % | 18 / 659 |
| 1–3 m | 17 % | 8 / 239 |

Ett skott väger 0,6–46 g (5:e–95:e percentilen), och 5 % av plantorna har
ett enda skott. Rotarean (floran 3.3) följer antalet skott, med korrelationen
0,88 i log–log, eftersom båda växer med massan. Den har radien 1,1 m i
median och 6,8 m i 95:e percentilen.

I sidan med `oppen6`: 1, 42 och 2 302 skott i 5:e, 50:e och 95:e
percentilen; självtestet OK. Avrundningsfelet är högst 0,031 i log2 (2 %).
Bitprov på `liten6`: noll skillnad, invariantsviten godkänd.

**Iakttaget för floran:** rotarean har faktorn (1 − s), och sedan 0344
följer `s` av skottets höjd, så rötternas upptagande yta per kilo beror på
skottens höjd: (1 − s) är 0,62 i median under 0,3 m och 0,20 över 1 m.

### Skottets höjd som drag (0344)

*Dynamikändring, P6 punkt 5 steg 3; användarens beslut 3 december: `s`
följer av höjden, och säkerhetsfaktorn är 1.* Före 0344 var höjden
Greenhills pelare av hela plantans strukturmassa (0341). Varje tung planta
blev därför hög, och höjden förklarades till 98 % av massan. Strukturandelen
var ett eget locus utan samband med storleken.

**Mekanismen** (floran 10.11b–c, `phenotype.py` vid `skott_tabell`):

- En planta är n skott. Ett skott är en stjälk av höjden h som bär sina
  blad P i toppen (Euler) och sin egen vikt (Greenhill), linjärt kombinerade
  som i Givnish 1982 ekv. A8, med säkerhetsfaktorn 1 (0343).
- Nerverna håller ut bladen, `V = Ω·P^(7/4)` (Givnish ekv. A13).
- Skottets storlek P* är det som ger störst bladandel (Givnish ekv. 2). Utan
  nerverna lönar sig ett enda skott, och plantan blir en pelare igen.
- Stödandelen `s(h) = (S + V)/(P* + S + V)`, med styvheten ur förvedningen
  `VF = 100 s`, löst som fixpunkt.
- Höjden är locus `_T_SKOTT_HOJD` (index 45, genomet 46 långt),
  log-likformigt mellan 1 cm och 10 m, med startintervallet 0,2–1,6 m. Det
  intervallet ger samma strukturandelar som strukturlocus startade med.
  Floran bär `_T_STRUCTURE` neutralt.
- `s(h)` och skottets massa `M(h)` ligger i en tabell som numpy-vägen och
  kärnan delar. Höjden läses tillbaka ur `s` (monoton), så store:n får inget
  nytt fält. En planta som väger mindre än ett skott står på `M⁻¹(skott)`.
- **Ω = 82 kg^(−3/4) är kalibrerad** mot bladmassan per skott hos Givnishs
  18 försommarörter (fig. 3, avläst ur figur; `runs/c2/skott_optimum.py`). Ur
  den stödvävnad mekaniken inte förklarar blir den oberoende 65.
- **Kontroll, inte anpassning:** bladandelen blir `0,874 − 0,0093·h` mot
  uppmätta `0,832 − 0,0082·h` (h i cm), och P* ∝ h^1,41 mot uppmätta 1,39.

**Kontroller:**
- Den skalära vägen och batchvägen ger bit för bit samma strukturandel och
  energi för 20 000 slumpade genom. Höjden räknas som ln h, linjär i locus,
  utan exponential och logaritm.
- `--verify-flora-growth 50` på `liten6`: numpy mot numba inom 4·10⁻¹⁶
  relativt.
- Rökprovet godkänns, och invariantsviten godkänns i båda långkörningarna.

**Mätt**, f6-256-utan-fauna-jamvikt, frö 1 och 2, 50 år mot 0343, medel
över de sista tio åren och plantorna vid slutet (`runs/p344`,
`runs/p344/analys.py`):

| | 0343 | 0344 |
|---|---|---|
| florans massa, t | 2 621 / 2 618 | 3 345 / 3 312 |
| plantor | 267 000 / 264 200 | 344 300 / 346 700 |
| plantans massa, median, kg | 2,68 / 2,90 | 3,59 / 3,34 |
| förnafall per månad, t | 24,5 / 24,7 | 27,3 / 27,2 |
| strukturandel, medel | 0,552 / 0,551 | 0,609 / 0,606 |
| strukturandel p5–p95 vid slutet | 0,35–0,78 | 0,37–0,83 |
| höjd p5/p50/p95 vid slutet, m | 1,10 / 3,5 / 7,9 | 0,23 / 0,58 / 1,39 |
| plantor under 0,3 m | 0 % | 15 % (19 % av bladen) |
| plantor 0,3–1 m / 1–3 m / över 3 m | 3 / 43 / 53 % | 66 / 19 / 0 % |
| korrelation log massa mot log höjd | 0,98 | 0,18 |
| korrelation log massa mot s | 0,05–0,07 | 0,11–0,12 |
| bladarea per bevuxen cell, median | 2,27–2,29 | 2,19–2,23 |
| ljusbundna | 0,844 / 0,853 | 0,843 / 0,845 |

(Med 0341:s pelare och säkerheten 4, alltså 0342, var höjden 0,39 / 1,26 /
2,81 m.)

- **Höjden lossnar från storleken.** En stor planta är många skott och inte
  en hög stam. Plantor på 30 kg står nu på samma höjder som plantor på
  100 g, och en sjättedel av beståndet står under 0,3 m.
- **Massan stiger med 27 %.** Strukturandelen är högre, och struktur
  omsätts tio gånger långsammare än blad.
- **Selektionen har inte hunnit verka.** Höjdfördelningen vid slutet är
  nästan startens (0,22 / 0,56 / 1,44 m). Strukturandelens medel stiger
  stadigt, från 0,567 vid år 5 till 0,61 vid år 50, alltså mot högre skott,
  och har inte planat ut. I 0342 låg den still på 0,551. Om de låga
  strategierna står kvar eller trängs ut går inte att säga efter 50 år.
- Takten var 161 ms/tick med fyra körningar samtidigt, mot 141–146 för
  0343. Skillnaden följer de 30 % fler plantorna.

**Förbehåll:**
- Ω kommer ur örternas nerver, inte ur trädens grenar. Vid 20 m blir
  bladandelen 0,4 % mot 2–5 % i verkliga träd, så höga skott blir för dyra.
- Bladens färskvikt per torrvikt antas lika med stjälkens (2,4), och
  stjälkens torrdensitet är vedens 500 kg/m³. Örtstjälkens saknar källa.
- En planta under ett skotts massa har den stödandel som höjden kräver,
  alltså en överbyggd ungplanta.
- Säkerhetsfaktorn 1 gör höjden billigare än i naturen; vindlasten saknas.
- Två frön och 50 år visar riktningen, inte jämvikten.

### Säkerhetsfaktorn blir 1 (0343)

*Dynamikändring på papperet, P6 punkt 5; användarens beslut 3 december.*
`STJALK_SAKERHET` var 4, uppmätt för träd (McMahon 1973; Niklas 1992). Den
är ingen mekanism utan ett förhållande: riktiga stammar står på en bråkdel
av den höjd där de knäcks av sin egen vikt, och Niklas 1992 skriver att
överskottet är barlast mot vindlasterna. Faktorn står alltså för laster som
modellen saknar. Hos örterna faller den med höjden (`H^−0,34` i både Niklas
1995 och Givnish 1982), medan träd håller omkring 4. I modellens värld finns
bara tyngdkraften, och där är gränsen 1. Med 1 och bladen som last ger
mekaniken Givnishs örter (floran 10.11c); med 4 krävdes 2,7 gånger för mycket
stjälk. Skälet står vid konstanten i `phenotype.py`, och
`flora_growth.py` fick en kommentar så att numba-cachen kompileras om.

**Mätt**, f6-256-utan-fauna-jamvikt, frö 1 och 2, 50 år mot 0342
(`runs/p343`, `runs/p344/analys.py`):

| | 0342 | 0343 |
|---|---|---|
| florans massa, t (sista tio åren) | 2 621 / 2 618 | 2 621 / 2 618 |
| plantor | 265 700 / 264 200 | 267 000 / 264 200 |
| strukturandel, medel | 0,553 / 0,551 | 0,552 / 0,551 |
| höjd p5/p50/p95 vid slutet, m | 0,39 / 1,24–1,28 / 2,81 | 1,10 / 3,47–3,61 / 7,95 |

- **Dynamiken ändras inte.** Frö 2 är bit för bit densamma som 0342 (267 610
  plantor, samma percentiler), och frö 1 skiljer sig bara som avrundning.
  Ljuset i skikt (0342) beror bara på höjdernas förhållanden: skalas alla
  höjder med samma faktor är `Λ(z)` och varje plantas fångst desamma. Med
  0341:s pelare skalar faktorn alla höjder lika (`f^(−3/4)`, 4 → 1 ger 2,83).
- **Bilden ändras:** medianhöjden går från 1,24 till 3,5 m.
- Säkerhetsfaktorn får betydelse för dynamiken först när den avgör hur
  mycket stjälk en höjd kräver, alltså med skottets höjd som drag (0344).

**Förbehåll:** höjden blir billigare än i naturen. Örterna har omkring 1,5
gånger den stjälk gränsen kräver. Den marginalen ska komma ur vindlasten.

**Kontroller:** rökprovet godkänns; `--verify-flora-growth 50` numpy mot
numba inom 1,2·10⁻¹⁵ relativt; invariantsviten godkänd i båda körningarna.

### Ljuset i skikt efter höjden (0342)

*Dynamikändring, P6 punkt 5 steg 2.* Skuggan var Beer i cellens hela
bladarea, dämpad av en relativ rang `r = höjd / (höjd + h_ref · h̄)`.
Höjden var strukturmassan i kg och `light_height_ref` = 1,0 saknade källa
(granskningens H18). Nu har plantan höjden i meter ur stjälkens mekanik
(0341). Dess blad ligger jämnt från marken till toppen, och den får det ljus
som bladen ovanför släpper igenom:
`a_i = ∫₀^H_i k · (blad_i / H_i) · exp(−k Λ(z)) dz` (Monsi & Saeki 1953).

Integralen löses i sluten form. Mellan två höjder är bladtätheten konstant,
och skiktet fångar `exp(−k Λ_topp) · (1 − exp(−k ρ Δh))`, som delas efter
plantornas täthet. Cellens fångst är oförändrad, `Σ a = 1 − exp(−k Λ)`,
eftersom skikten teleskoperar. Lika höga plantor ger ett skikt med
tjockleken noll och påverkar inte resultatet.

Numpy-vägen (`population._ljus_i_skikt`) går rang för rang, vektoriserat
över cellerna. Kärnan grupperar plantorna per cell och sorterar dem stabilt
efter fallande höjd, så att summorna går i samma ordning i båda vägarna.
`light_height_ref` och cellbufferten `hsum` utgick.

**Kontroller:**

- Fångsten summerar till `1 − exp(−kΛ)` på 3·10⁻¹⁶ när.
- Varje planta stämmer med en numerisk integration av `Λ(z)` till sex
  siffror.
- `--verify-flora-growth 200` på `liten6`, med omkring 90 plantor per
  cell: numpy mot numba högst 2,9·10⁻¹⁵ relativt.
- Rökprovet godkänns.

**Mätt**, f6-256-utan-fauna-jamvikt, frö 1 och 2, 50 år mot 0341, medel
över de sista tio åren (`runs/p342`):

| | 0341 | 0342 |
|---|---|---|
| stående massa, g/m² (slutet) | 452 / 445 | 498 / 492 |
| florans massa, t | 2 367 / 2 358 | 2 621 / 2 618 |
| plantor | 269 400 / 265 500 | 265 700 / 264 200 |
| plantans massa, median, kg | 0,97 / 1,00 | 2,78 / 2,90 |
| plantans massa, p90, kg | 28,1 / 28,2 | 28,5 / 28,6 |
| förnafall per månad, t | 22,4 / 22,4 | 24,5 / 24,7 |
| strukturandel, medel | 0,545 / 0,542 | 0,553 / 0,551 |
| rotandel, medel | 0,445 / 0,445 | 0,453 / 0,454 |
| ljusbundna | 0,857 / 0,867 | 0,844 / 0,853 |
| höjd p5/p50/p95 vid slutet, m | 0,38 / 0,99 / 2,78 | 0,39 / 1,24–1,28 / 2,81 |
| korrelation log massa mot s | 0,060 / 0,064 | 0,064 / 0,051 |

- **Massan och omsättningen stiger** med omkring tio procent.
- **Mellanstorleken fylls ut:** medianplantan blir tre gånger tyngre
  medan p90 står still.
- **Strukturen delar sig inte.** Medlet stiger 0,008–0,009, och sambandet
  mellan storlek och struktur är oförändrat. Med bladen ända ned till marken
  skuggar en hög planta bara en del av en låg plantas blad. Kapprustningen
  får skärpa först när kronans bas finns (steg 3, 10.3).
- Takten var 158–162 ms/tick mot 147–149 med fyra körningar samtidigt. Det
  är ingen ren mätning; skillnaden är högst omkring 7 %.

**Förbehåll:** två frön och 50 år visar riktningen, inte jämvikten.
Bladen ligger från marken tills kronans bas finns.

### Höjden ur stjälkens mekanik (0341)

*Instrumentpatch, P6 punkt 5.* Användaren beslutade 3 december att bygga
in de mekanismer litteraturen pekar på (floran 10.11a), utan någon ny axel
för vedens densitet. Första steget är höjden i meter som modellens egen
formel i `phenotype.py`, med bilden som enda läsare. Dynamiken läser den
inte förrän ljuset delas efter höjd, vilket är nästa patch.

`stjalk_hojd(skott, s)` ger `L = [4 C³ (E/ρg) · s · skott / (π f³ ρ_d)]^(1/4)`,
alltså Greenhills likformiga pelare löst för en given stjälkmassa:

- C = 0,79 med diametern (Niklas 1995 eqn 1);
- `E/ρg = 10^3,67 · (100 s)^0,98` m, styvheten ur förvedningen (Niklas 1995
  tabell 2);
- säkerhetsfaktorn f = 4 (Niklas 1992 kap. 8, McMahon 1973);
- torrdensiteten ρ_d = 500 kg/m³ (Chave 2009 tabell 2).

`viewframe.vaxtgeometri` läser den i stället för `2,58 · M^0,264`.
`NIKLAS_A` och `NIKLAS_B` utgick.

**Bitprov:** ren HEAD mot arbetsträdet, `liten6` 400 tick frö 1, med
tidtagningsraderna bortfiltrerade. Noll skillnad, och invariantsviten
godkänns. Simuleringen anropar inte funktionen.

**Mätt** på de sparade plantorna från 10.11a (f6-256-utan-fauna-jamvikt,
frö 1, tio år): höjden p5–p95 är 0,35 / 0,59 / 0,90 / 1,63 / 2,52 m, mot
0,87 / 1,47 / 2,22 / 4,22 / 6,16 m med Niklas & Enquist.

**Förbehåll:** stjälken bär bara sin egen vikt, inte kronans. Örtstjälkens
torrdensitet saknas i källorna. Klassningen buske eller tuva (`s ≥ 0,5`) är
fortfarande bildens konvention.

### Den öppna regionen startar ur jämvikten (0340)

*Scenarioändring, P10.* Användaren såg att `oppen6` bär 434 000 plantor
på 3 997 celler, 108 per cell, och att närbandet i webbläsaren därför får
359 000 plantor per bildruta. Orsaken är sådden: `oppen6` ärvde
`sadd: bordighet` från `liten6`, den överfulla sådden från före P1, som ger
71–112 plantor per cell och 1,0–1,5 kg/m². `f6-256-utan-fauna-jamvikt`
startar ur jämviktsmodellen (0272) och har 4–8. Användaren föreslog att
skala sådden till jämviktsvärldens täthet. Jämviktsstarten är den
mekanismen, så scenarierna byter till den i stället för en måltäthet.

Jämviktsstarten fungerar på den öppna regionen: dess värld för markvattnet
utan växter byggs med regionens parametrar, alltså också öppen.

**Mätt**, frö 1, 1 460 tick (fyra år):

| | `bordighet` (förut) | `jamvikt` |
|---|---|---|
| plantor vid start → år 4 | 449 728 → 406 236 | 16 163 → 26 426 |
| florans massa vid start → år 1–4 | 591 → 448–307 t | 33 → 46, 48, 44, 43 t |
| plantor per cell vid start (`oppen6-utan-fauna`) | 112 | 4,0 (6,1 efter två år) |
| faunan vid start → år 4 | 40 → 19 (16,0 kg) | 40 → 20 (6,7 kg) |
| vattenbundna plantor år 4 | 0,11 | 0,88 |
| ms/tick | 34 | 17 |

Invariantsviten godkänns i båda. Den gamla sådden var en transient som
föll mot hälften på fyra år. Jämviktsstarten står nära sin nivå i massa,
men antalet plantor stiger.

**Förbehåll:** jämviktsmodellen varnar för att markvattnet utan växter
(W, median 1,38) ligger utanför träningens 0,41–0,55 i alla landceller vid
30° N, och skattningen klämmer W. Starten är alltså nära jämvikten men
inte skattad inom modellens giltighet. Det är P1 punkt 5, att bredda
träningen över latitud. Djuren blir mindre (0,33 kg mot 0,84 i medel) med
en tiondel så mycket flora; om faunans nivå håller är inte mätt längre än
fyra år.

### Den öppna regionen är en sexhörning (0339)

*Användarens beslut 3 december: "Ingen mätning, vi gör förändringen."
Förslaget och skälen står i varldens-skala 5.3 punkt 1b.*

**Byggt:**
- **`Grid(radie=R, rand="oppen")`** är cellerna inom hexavståndet R från
  mittcellen, 3R² + 3R + 1 celler, i en ruta om (2R + 1)² platser.
- **Cell-ID** räknas radvis genom regionens celler. `cell_row`, `cell_col`,
  `rc_cell` och `region_mask` översätter mellan cell och plats.
  `cell_of`, `cell_of_many`, `cell_from_rowcol`, `rowcol_of`,
  `cells_within(_many)` och banden läser dem.
- **Speglingen** `_spegla_rc` är på rektangeln som förut. På sexhörningen
  är den en glidspegling i kubkoordinater, (x, y, z) → (2R + 1 − x,
  −z − R − 1, −y − R) för sidan x = R, permuterad för de andra sidorna.
  Ringens rad avbildas på randraden cell för cell.
- **Terrängen** (`plan_xy`) och **omlandet** (`drainage.omland`, ett
  rektangulärt fönster kring rutan) läser cellernas rad och kolumn.
- **Scenariot** anger `varld.radie`. `bredd` och `hojd` är fel på den öppna
  regionen. `oppen6` och `oppen6-utan-fauna` har R = 36 (3 997 celler).
- **Invariantsvitens rutnätsprov** tar sina celler vid randen ur
  grannmatrisen.
- **Bilden (protokoll 20):** `frame_from_pop` sprider cellfälten i rutan och
  räknar om anspråkens tabell och plantornas celler till platser. Den
  statiska posten bär `radie` och `region_mask`. Webbklienten skriver bara
  regionens platser över omlandet, randlinjen är en sexhörning och HUD:ens
  andelar räknas över regionen. Mellanbandets rutor räknas om till celler
  med `rc_cell` (`viewer_server`).

**Mätt:**
- Geometrin (R = 1, 2, 5, 36):
  - cellantalet är 3R² + 3R + 1, grannarna är symmetriska och 6R celler
    ligger på avståndet R;
  - ringen har 6(R + 1) celler, och var och en speglas på randraden;
  - `cell_of` på cellcentrum ger cellen;
  - `cells_within_many` och `cells_within` ger samma celler;
  - punkter upp till tio radier ut speglas in.
- Fröregnet (`runs/oppen-vatten/froprov_hex.py`, R = 36, jämnt bestånd):

  | | spridning 1,5 | spridning 4 |
  |---|---|---|
  | randen, avstånd 0–5 | 0,998–1,002 | 0,998–1,003 |
  | sidorna utom hörnen | 0,993–1,008 | 0,973–1,033 |
  | de sex hörncellerna, medel | 0,92 | 0,87 |
  | inom två celler från hörnen | 1,000 | 1,001 |
  | tappade frön vid randen | 0,746 | 0,639 |

  Rektangelns sicksack gav 0,90 och 1,09 radvis längs två hela sidor. Nu är
  avvikelsen samlad i sex celler. Hörnen är 120°, och där sluter sig
  speglingarna inte som i 90°-hörnen.
- `oppen6` 400 tick (frö 1): invariantsviten godkänns, näringsdriften är
  −4,6·10⁻¹² och faunan står på 25 djur (rektangeln: 63). Ett enda frö säger
  inte om skillnaden är formens.
- `oppen6-utan-fauna` 100 tick: invariantsviten godkänns.
- Torusen `liten6` (400 tick) är bitidentisk mot 0338, och självtestet är
  OK på torusen (989 arrayer och block).
- På sexhörningen är självtestet OK (1 064), och bilderna finns i
  `runs/hex/`.

**Förbehåll:** `viewer_pygame` och `platsbild` får bildrutor i rutan men är
inte prövade på sexhörningen. De skrivs om när torusen tas bort (steg 8).

### Ätandets tidiga retur ger tio värden (0338)

*Rättelse av den öppna punkten från 0335.*

`Agent._perform_feeding` returnerade sex nollor när `allow_eat <= 0,20`,
men anroparen i `execute_action_plan` packar upp tio värden: massa,
energi, assimilerad massa, assimilerad energi och kväve, för levande föda
och för detritus. Nu ger den tidiga returen tio nollor, och typen och
docstringen räknar upp alla tio.

**Mätt:**
- Grenen kraschar när den nås, så en körning som gått klart har aldrig nått
  den. Bitprovet på `liten6` (400 tick, frö 1) mot 0337 ger noll skillnad.
- Webbklientens körning av `oppen6` med servern (0337) kraschade efter
  omkring 2 000 tick på just den här uppackningen. Med rättelsen går
  `oppen6` 3 000 tick (frö 1), och invariantsviten godkänns.
- Att grenen faktiskt nåddes i den körningen är inte kontrollerat.

### Bilden på den öppna regionen: omlandet bortom randen (0337)

*P10 steg 7, webbklienten. Användarens beslut 3 december: bortom randen
ritas terrängen med hav och sjöar men utan biologi, luftperspektivet som i
dag och randen svagt markerad.*

**Byggt:**
- **Omlandet sparas.** `drainage.Omland` sparar hela fönstrets höjd, fyllda
  yta och hav, och `World.omland` håller det.
- **Den statiska posten** (`WorldStatic`, protokoll 19) bär `rand`,
  `omland_m` och fönstrets höjd och vattenyta (uint16 i samma skala som
  `elevation01`) samt våtklassen. Höjdspannet täcker hela fönstret.
- **Webbklienten** har texturer över fönstret. Uppslaget `texel(r, c)`
  klampas på den öppna regionen och viks på torusen.
- **Bortom randen** finns ingen biologi, och marken där får regionens
  medelfukt på land (konvention).
- **Omlandets kant** tonas till himlen (`uKant`).
- **Randen** är en ljus linje, ungefär en pixel bred.
- **Kameran, djuren och plantorna** viks bara på torusen
  (`geometri.periodM`).

**Mätt:** bilderna i `runs/bild-oppen/`, med `oppen6`.
- Regionens höjd ur fönstret stämmer med regionens egen höjd inom
  kvantiseringen (7,6·10⁻⁶ av spannet).
- Den statiska posten väger 227 kB.
- Självtestet är OK på den öppna regionen (965 arrayer och block) och på
  torusen `liten6` (1 027). Torusens bild är oförändrad.
- Omlandets sjöar står vid bräddnivån, 14,6 % av fönstret.
- Regionen ritas som en skogsruta i en kal slätt. Reliefen är 11–17 m på
  3,4 km.

**Förbehåll:**
- `viewer_pygame` och `platsbild` viker fortfarande. De rättas när torusen
  tas bort (steg 8).
- Körningen med servern kraschade efter omkring 2 000 tick på den kända
  felaktiga returen i `_perform_feeding` (6 värden mot 10). Den rättas i
  nästa patch.

### Faunan vid randen: invandringen (0336)

*Dynamikändring på den öppna regionen, P10 steg 6, andra delen.
Användarens beslut 3 december: invandringen är en Poissonprocess längs
randen i utvandringens glidande medeltakt, med arvsmassa ur randbandets
fördelning.*

**Byggt** (`Population._step_invandring`, `_invandra`):
- **Takten** är utvandringens glidande medel, med fönstret
  `invandring_fonster_man` = 1 månad (valt). Medlet startar från noll och
  biaskorrigeras därför, genom att delas med 1 − (1 − α)ⁿ. Antalet per tick
  är Poissonfördelat.
- **Platsen** är en randcell vald jämnt längs randen, och en ny om cellen
  står under vatten.
- **Förlagan** är randbandets fördelning, alltså de djur som nyss gått ut.
  Invandraren är en spegelbild av en slumpvis vald utvandrare från
  fönstret: samma ålder, massa, reserv, slitage och skada, arvsmassan
  muterad som hos en avkomma, ett nytt id och könet draget på nytt.
- **Kontot:** kroppens kväve bokförs som tillfört
  (`World._nutrient_invandrat`, en del av `_nutrient_added_total`).

**Mätt** (`runs/oppen-vatten/utvandring.py`, `oppen6` frö 1):
- Utan biaskorrektionen gick 30 av 40 djur ut på fem tick medan takten bara
  nådde 0,9 per tick, och utbytet höll sedan 2–9 djur. Korrektionen är
  därför med i patchen.
- Med den står populationen på 40–68 djur i 400 tick. Takten är 10,5–11,5
  per tick, med 4 367 ut, 4 455 in och 65 döda. Uppehållstiden i regionen
  är omkring fem tick.
- `oppen6` 400 tick godkänns av invariantsviten, med näringsdrift
  −2,8·10⁻¹² (torusens `liten6` med fauna: 1,7·10⁻¹¹). Rökprovet `liten6`
  godkänns.

**Förbehåll:** i 64² är nästan varje djur en genomresande. Utbytet är så
stort att populationens egen dynamik, med födslar och selektion, knappt
syns. Det kräver större regioner.

### Faunan vid randen: utvandringen (0335)

*Dynamikändring på den öppna regionen, P10 steg 6, första delen. Torusens
väg är oförändrad.*

**Byggt:**
- **Utvandringen.** Ett djur vars förflyttning slutar utanför regionen
  (`Agent.execute_action_plan`) står kvar på sin sista plats under resten av
  ticken, så att allt som läser dess cell läser en riktig cell. Det betar
  inte. Efter rörelsen lämnar det modellen (`Population._utvandra`): inget
  kadaver, och kroppens kväve bokförs som förlorat över randen
  (`World._nutrient_utvandrat`, med invariantsvitens halter). En diande unge
  följer med sin mor. Delstegen i rörelsen hoppar över vattenprovet utanför
  regionen.
- **Synen bortom randen.** Sektorfälten (flora, kadaver, kostnad), strålarna
  och temperaturen läser spegelcellen (`Grid.cell_of_many_spegel`,
  `cell_of_spegel`, `cells_within_many(spegel=True)`). Sökningen efter en
  artfrände att möta är klippt, eftersom en spegelbild inte går att möta.
  Avstånd och striden (`cKDTree`) tar raka avstånd på den öppna regionen.
- **Spärren** i `seed_fauna` är borta, och nya djur placeras aldrig utanför
  regionen (`_ar_vatten` svarar ja där).
- **Scenariot** `oppen6`, som `oppen6-utan-fauna` men med 40 djur.

**Mätt** (`runs/oppen-vatten/utvandring.py`, `oppen6` frö 1):

| tick | djur | döda | utvandrade |
|---|---|---|---|
| 1 | 31 | 0 | 9 |
| 5 | 14 | 0 | 26 |
| 20 | 2 | 2 | 36 |
| 50 | 0 | 2 | 38 |

Regionen är 640 m bred, och djuren går 100–280 m per dygn. Utan invandring
töms den på ett par veckor, så det är invandringen som ska bära
populationen. `oppen6` 400 tick godkänns av invariantsviten (näringsdrift
−9,9·10⁻¹⁴), och rökprovet `liten6` godkänns.

**Funnet:** `Agent._perform_feeding` returnerar sex värden i sin tidiga
retur, men anroparen packar upp tio. Det är latent och står som en öppen
punkt. Utvandraren hoppar över betet utan att gå den vägen.

### Fröspeglingen speglar cellen (0334)

*Rättelse av 0333, efter användarens fråga om speglingen koncentrerar fröna
vid randen.*

**Mätt före** (`runs/oppen-vatten/froprov.py`): en moder i varje cell, 400
frön var, och modellens spridningskärna. Antal frön per cell och moder:

| | randen | inne i regionen |
|---|---|---|
| tappade frön | 0,746 | 1,000 |
| 0333, punkten speglad i rektangeln, medel | 0,991 | 1,000 |
| — vänsterkantens udda rader | 1,14 | |
| — högerkantens udda rader | 0,71 | |

Ingen koncentration uppstod alltså i medel. Men varannan rad är förskjuten
en halv cell, och en rektangel följer inte radernas kanter. Knuffen mot
mitten, för punkter i kanternas halva celler, lade dessutom deras area på
randcellen.

**Ändrat:** `cell_of_many_speglad` ger punkten dess cell i det obegränsade
rutnätet och speglar cellens rad och kolumn över randen
(`Grid._spegla_index`). Varje cell utanför motsvarar därmed exakt en cell
innanför, och knuffen behövs inte längre.

**Mätt efter:**
- Randens medel är 0,999 frön per moder, och över- och underkanten 1,002.
- Vänster- och högerkanten växlar radvis mellan 0,90 och 1,09. Kanten är
  sicksackformad, och ingen spegling av hexrutnätet avbildar en sådan kant
  på sig själv. Medlet längs kanten är rätt.
- `oppen6-utan-fauna` 400 tick godkänns, med drift 2,8·10⁻¹⁴, och
  rökprovet `liten6` godkänns.

### Floran vid randen (0333)

*Dynamikändring på den öppna regionen, P10 steg 5. Torusens väg är
oförändrad.*

- **Rotanspråken:** en planta med rotarea över en cell lägger överskottet på
  de sex grannarna. Vid randen pekade grannmatrisen ut i ringen, och
  numba-kärnan hade skrivit utanför `claimed` utan att någon märkt det.
  `Grid.neighbor_idx_spegel` ersätter en randgranne med cellen själv, alltså
  spegelbilden över randen, som har samma halt. Båda vägarna läser den.
- **Fröna:** de som landar utanför speglas in i regionens rektangel
  (`Grid.cell_of_many_speglad`). Vid kanternas halva celler flyttas punkten
  en halv cellbredd i taget mot mitten.
- **Spärren:** `Population` tar nu den öppna regionen. Bara
  `seed_fauna(n > 0)` vägrar, tills steg 6.
- **Startförrådet:** `Scenario.jamviktsfaktor` får havsandelen ur
  terrängfältet i ett urval om 4 096 celler (`terrain.havsandel_klot`).
- **Scenariot** `oppen6-utan-fauna` (64², 30° N, 8,5° O, omland 128).

**Mätt:**
- Inga spegelgrannar pekar ut i ringen, och 200 000 punkter upp till tre
  världsbredder utanför hamnar alla i regionen.
- `oppen6-utan-fauna`, 400 tick frö 1: invariantsviten godkänns och
  näringsdriften är 2,8·10⁻¹⁴. Floran har 451 671 plantor, mot
  `liten6-utan-fauna` på torusen 295 839, i en region med mindre hav.
- Rökprovet `liten6` godkänns.

### Näringens diffusion vid randen (0332)

*Dynamikändring på den öppna regionen, P10 steg 4. Torusens väg är
oförändrad.*

`World.transport_pass` vägrade den öppna regionen. Nu har diffusionen
nollgradient mot randen, enligt varldens-skala 5.3 punkt 5. Randcellen har
samma halt som cellen innanför, så paret bidrar inte. Laplacianen tas över
grannarna i regionen (`_grad_i_regionen`, antalet sådana per cell), och
varje par inom regionen bidrar lika och motsatt.

**Mätt** (128² vid −44,75°, −65,25°):
- 2 000 pass på ett slumpfält med en tung rand ändrar massan med 1,9·10⁻¹⁶
  relativt, och spridningen jämnas ut (sd 1,04 → 0,56).
- Ett konstant fält står helt still.
- Ett år med `World.step` på den öppna regionen går igenom, och 6,9
  enheter näring rinner ut över randen.
- Rökprovet `liten6` på torusen klarar invariantsviten.

### Erosionsförsöket (0331)

*Försök vid sidan av modellen; inget i simuleringen ändras.* Tabeller i
geologin 2.2.

**Fråga:** formar en erosionshistoria planetens landskap så att det blir
utskuret av vattnet? Efter skorpan (0330) har landskapet 20–33 % slutna
sänkor, mot verklighetens 3,8 %.

**Försöket:** `erosion_forsok.py` tar planetens höjd vid de tre platserna
från 0330 (61 km i 30 m). Strömkraftslagen löses implicit (Braun & Willett
2013) tillsammans med diffusion på sluttningarna, K = 10⁻⁵ per år och D =
0,005 m²/år.

**Utfall:**
- Utan lyftning töms sänkorna (kusten 2,3 % vid 1 miljon år), men reliefen
  blir bara hälften av landskapets.
- Med fältet som lyftning (styrka 1 per miljon år, 2 miljoner år) blir
  sänkorna 1,9/11,9/5,3 %, reliefen 5,7–6,9 m på 1 km och 18–22 m på 10 km,
  och spektrumet 3,8–3,9/2,9–3,0. Landskapet har 3,8 %, 5,3/18,3 m och
  3,70/2,79.
- Förbehåll: läget är inte i jämvikt, medelhöjden flyttar sig 40–170 m,
  konstanterna är valda och bara frö 1 är prövat.

**Två fel rättades i försöket och ska inte göras om:**
- Tillflöden som skär ned till sjöns botten ger sänkor som växer igen. En
  sjös yta är basnivån.
- En fast kant mot ett inre som sjunker (fältets långa vågor) ger
  jättebassänger. Kanten ska följa tektoniken.

**Beslut:** användaren pausar topografin och erosionen. Fortsättningen
står som P11, och erosionen avgörs efter att landskapet setts i viewern.

### Skorpan (0330)

*Strukturpatch, P10 3c (`docs/geologin-och-vattnet.md` 2.2). Rör bara den
öppna regionen.*

**Byggt:** `terrain.skorpans_hojd` räknar ett eget fält på klotet med
våglängder på 3 000–20 000 km och egen slumpföljd. Fältets ytfördelning tas i
200 000 Fibonaccipunkter, och varje punkts andel slås upp på jordens
hypsografiska kurva. `data/hypsometri-etopo2022.csv` räknas av
`topografi_analys.py hypsometri` ur ETOPO 2022 och ger land 29,09 %, mot
källans 29,05 %. Höjden är skorpan plus det fraktala fältet. `medelhojd` är
borttagen. Scenariot sätter fönstret så att positionen är regionens mitt,
och `fonster_rad`/`fonster_kol` är fel i scenariot.

**Mätt** (tabell i geologin 2.2): planeten med frö 1 har fem kontinenter
och 28,6 % land. Kurvans översta procent blir en platå i den största
kontinentens inre, som väntat. Vid tre platser, 56–947 km från kusten, är den
regionala lutningen 0,4–2,2 m/km, sjöandelen 18–38 % och de slutna sänkorna
20–33 %, mot landskapets 3,8 %. Provet klaras inte; beslut väntar om
erosionen. Inga brott mot `check_drainage`, och vattnet går ihop på
4·10⁻¹⁴.

**Bitprov:** avrinningsnäten i fyra scenarier på torusen är bitvis lika
mot 0329 (referensen byggd på nytt under `runs/bitprov/`). Rökprovet
`liten6` 400 tick frö 1 ger noll skillnad.

### Terrängen som fält på klotet (0329)

*Strukturpatch, P10 3c del-steg 1 (`docs/geologin-och-vattnet.md` 2.2). Rör
bara den öppna regionen.*

**Byggt:** `terrain._modes_klot`, `_synth_klot`, `klot_punkter`, `hojd_klot`
och `generate_elevation_klot` ersätter fältet över planet (0324). Moderna
har vågvektorer i rummet med likformig riktning. Regionens celler ligger i
tangentplanet vid `latitud`/`longitud` och projiceras centralt på klotet,
med jordens radie. Amplituden normeras så att standardavvikelsen i bandet
200 m – 1 km är `sd_ref`, och Hurstkurvan läses inte. Scenariot: positionen
är `varld.latitud` och den nya `varld.longitud`. Under den öppna regionen
krävs `lambda_max` och `sd_ref`, och `hurst`, `noise_sd` och `lambda_ref` är
fel. `topografi_analys.py modell` mäter fältet genom `hojd_klot`.

**Mätt** (tabell i geologin 2.2), konstanterna ur 0328: γ 3,76 / 2,89 /
2,62 i banden 0,1–1 / 1–10 / 10–50 km, mot landskapets 3,70 / 2,79 / 2,72.
Relief 5 / 16 m på 1 / 10 km, mot 5,3 / 18,3. Variationskoefficienten är 0,20
mot 0,74, eftersom amplitudfältet saknas. Slutna sänkor 32 % mot 3,8 %, som
0328 förutsade. Tre 256²-fönster är bitvis lika med 1024² vid samma
position. Med medelhöjd 500 m och omland 512 är 256² 37,5 % sjö, och omlandet
har konvergerat (37,6 % vid 1 024). Inga brott mot `check_drainage`, och
vattnet ett år går ihop på 2·10⁻¹⁴. Kostnaden är 14 s för höjden i 1024²,
och 67 s för omlandet 512 runt den.

**Förbehåll:** utan skorpan förskjuter de långa vågorna höjden omkring
100 m, och regionen hamnade under havet tills medelhöjden lyftes. Omlandets
kostnad är för hög för uppstarten.

**Bitprov:** avrinningsnäten bit för bit oförändrade i fyra scenarier på
torusen. Rökprovet `liten6` 400 tick frö 1 ger noll skillnad mot 0328, och
invariantsviten är godkänd.

### Topografins statistik ur Copernicus (0328)

*Analys, P10 3c (geologin 2.2). Rör ingen simuleringskod.*

**Byggt:** `topografi_analys.py` hämtar Copernicus DEM i rutor om 1°×1° från
AWS med vattenmasken och mäter spektrum (Perron m.fl. 2008), relief mot
skala, strukturfunktioner, sjöandel och slutna sänkor. Samma mått körs på
modellens fält över planet.

**Mätt** (`rapporter/2026-12-03-topografins-statistik.md`): fyra
typlandskap i 30 m (Bergslagen, Alperna, Appalacherna, Kansas) och sextio
slumpvisa landrutor i 90 m. H ur relief mot skala är 0,66 i median, som
Gagnon m.fl. 2006, och modellens `hurst` 0,64 håller. Spektrumet fortsätter
som potenslag till rutans storlek utan brott vid 5 km. Landskapets knäck går
åt andra hållet än modellens: γ 3,7 under 1 km och 2,8 över, mot modellens
`beta` 2,4 över 240 m och 1,4 under. Amplituden spänner 22 gånger mellan
landskap, och formen är okorrelerad med den. Slutna sänkor täcker 3,8 % i
median mot 35 % i modellens fält.

**Förbehåll:** Copernicus är en ytmodell med skogens kronor. Det långa
bandet är begränsat till rutan, och planetens skala är inte mätt. Läsningen
med PIL prövades: 30 m och 90 m för samma ruta korrelerar 0,9995.

**Felsökning under arbetet:** den första slumpkörningen tolkade alla
rutnamn som 0°, 0° (fel index i namnet) och prövade tusentals tomma
hämtningar. Rättat före körningen som rapporten bygger på.

### Omlandets avrinning (0327)

*Strukturpatch, P10 3b (`docs/geologin-och-vattnet.md` 2.1).*

**Byggt:** `drainage.omland` kör prioritetsfloden över ett fönster i samma
fält som är `TerrainParams.omland` celler bredare åt alla håll. Floden
startar i det större fönstrets rand. Randcellerna får därur sin bräddhöjd,
och regionens hav blir det som hänger ihop med omlandets yttre rand.
`drainage.build` tar emot omlandet och startar floden i randcellerna på
bräddhöjden. Omlandet prövar att det större fönstret har regionens höjd i
regionens celler. Världen bygger omlandet när `omland` är större än noll;
nyckeln gäller bara den öppna regionen.

**Mätt** (tabell i geologin 2.1): sjöandelen i 256² vid (384, 384) växer med
omlandet, från 14,6 % utan omland till 50,0 % vid 512 och 54,6 % vid 1536,
och stabiliseras inte. Havet (7,1 %) försvinner från omlandet 128. Med
omlandet 512 ger fyra 256²-fönster samma sjöar och samma hav som
1024²-fönstret runt dem, utom i högst 5 celler. Kostnaden är 11 s för 256²
och 31 s för 1024², och 78 s med omlandet 1536. Inga brott mot
`check_drainage`, och vattnet i fem år går ihop på 1·10⁻¹⁴.

**Det mätningen visar om terrängen:** omlandet fungerar, men fältet håller
inte. Ett stationärt fält med mindre än hälften under noll har bara
ändliga fläckar under noll, alltså inget hav. Fylld till sin bräddhöjd mot
oändligheten står varje sänka vid nivån där sänkorna perkolerar, och
sjöandelen går mot ungefär hälften. Det verkliga landskapet har en
storskalig struktur (kontinentalplattorna; land som lutar mot kusten),
erosion och avdunstning från slutna bassänger. Beslut väntar om den första.

**Bitprov:** avrinningsnäten bit för bit oförändrade i fyra scenarier på
torusen; rökprovet `liten6` 400 tick frö 1 noll skillnad mot 0326,
invariantsviten godkänd.

### Avrinningen och vattnet på den öppna regionen (0326)

*Strukturpatch, P10 steg 3 (`docs/geologin-och-vattnet.md` 2.1).*

**Byggt:**

- **Nätet.** `drainage.build` tar randcellernas höjd. Prioritetsfloden
  startar i havet och i varje randcell, med en rad per randcell i
  grannmatrisen för floden (`_ring_rader`, grannen på motsatt plats). En
  regioncell vars väg går in i ringen är en mynning (`flow_to` −1,
  `mynning` sann), och en sjö med bräddpunkt i en mynning spiller ut över
  randen. Havet är det som ligger under noll och hänger ihop med en
  randcell under noll. Fälten har regionens längd.
- **Kärnorna.** `route_reservoirs`, `leach_pass` och `sediment_pass` får
  grenen för mynningen bredvid havets och nya fack i sina ackumulatorer.
  Vattnet som rinner ut bokförs i `_water_lost_total` och `_water_ut_rand`,
  näringen i `_nutrient_lost_total` och `_nutrient_ut_rand`.
- **Världen.** `WorldParams.rand` och scenarionyckeln `varld.rand`. På den
  öppna regionen delas höjden i `elevation` och `elevation_rand`, och
  gradienten läser randens höjd. Terrängnycklar som bara den ena randen
  läser är fel i den andra (`hav_andel`, `hav_lutning`, `lambda_max_frac`
  mot `lambda_max`, `medelhojd`, fönstret).
- **Spärrar.** Näringens diffusion (steg 4), populationen (steg 5–6) och
  jämviktsfaktorn i scenariot, som läser `hav_andel`, säger ifrån på den
  öppna regionen i stället för att tyst läsa cell −1.
- **Invarianten.** `check_drainage` godtar mynningen som ändstation och
  kräver att den är land, saknar riktning inom regionen och inte finns på
  torusen.

**Mätt** (`runs/oppen-vatten/`, världen ensam: temperatur, tillförsel,
hydro, urlakning, sediment och nedbrytning i fem år, utan växter och utan
diffusion; `lambda_max` 5 km, frö 1). Tabell i geologin 2.1. Noll brott mot
`check_drainage`, vattenbalansens rest högst 3·10⁻¹⁴. Ut över randen går
1–14 % av regnet; resten avdunstar eller når havet. 1024² har 12,6 % hav och
19,8 % sjö, största sjön 136 055 celler.

**Förutsägelsen föll.** Geologin 2.1 förutsade sjöar dämda mot randen,
som i landskapet skulle ha runnit vidare. Jämfört med 1024²-fönstret runt
dem saknas ingen sjöcell i fyra 256²-fönster; i stället är samma celler
50–52 % sjö i 1024² mot 15–16 % i 256² (och 31 % mot 16 % i två fönster med
medelhöjden 30 m). Randen skär genom slutna bassänger och dränerar dem på
randcellens höjd. Sjöarna, och allt som räknas ur avrinningen, beror därmed
på fönstrets storlek och läge. Det saknade är omlandets avrinning, som ger
randcellerna deras verkliga bräddhöjd; beslut väntar.

**Bitprov:** avrinningsnäten bit för bit oförändrade i `liten6`, `f6-256`,
`f5-terrang` och `geo-d-placerad-sjo`. Rökprovet `liten6` 400 tick frö 1
mot ren HEAD: noll skillnad utom tidtagningen och två radnummer i
`population.py` som loggen skriver ut (spärren flyttade dem), invariantsviten
godkänd.

### Sjöns utlopp får inte leda tillbaka in i sjön (0325)

*Rättelse, P8 0, före P10 steg 3 eftersom samma kod skrivs om.* Funnen i
0296: vid 2048² fick avrinningsnätet en cykel på 9 celler i två sjöar. En
cell som ligger en float32-ULP (4,8·10⁻⁷) under sjöns bräddnivå räknas inte
som sjö, eftersom `LAKE_EPS` är 1e-6. Prioritetsfloden behandlar den ändå
som en del av samma platta yta: dess fyllda höjd är sjöns nivå, och dess väg
nedströms följer flodträdet tillbaka in i sjön. Utloppet valdes bland
sjöceller som pekar ut ur sjön, och när det hamnade på en sådan cell pekade
hela sjön mot ett utlopp som pekade tillbaka in.

**Rättelsen:** en utloppskandidat godtas bara om vägen nedströms från dess
mål lämnar sjön. Vägen följs så länge den fyllda höjden ligger på sjöns nivå
(inom `LAKE_EPS`). Den fyllda höjden avtar aldrig längs `flow_to`, så en väg
som kommit under nivån kan inte vända tillbaka. Den cell floden först nådde
i sjön är alltid en giltig kandidat, eftersom dess väg till havet går
utanför sjön. Finns kandidater men ingen giltig är det ett fel och inte en
ändstation.

Regeln för valet bland de giltiga (brantast, sedan cellindex) är
oförändrad. Ett ogiltigt utlopp ger alltid en cykel och stoppar bygget, så
varje nät som gick att bygga före 0325 är oförändrat.

**Mätt:** `f6-2048-utan-fauna-jamvikt` frö 1 bygger nätet på 11 s (terrängen
23 s): 16,7 % hav, 22,6 % sjö och 30 273 sjöar. Hela världen är inte
startad; minnet var 7,4 GB vid 1024² och pekar på omkring 30 GB vid 2048²,
vilket är maskinens hela minne.

**Bitprov:** avrinningsnätens alla fält bit för bit desamma före och efter i
`liten6`, `f6-256`, `f5-terrang`, `geo-d-placerad-sjo` och
`f6-1024-utan-fauna-jamvikt` (12 220 sjöar). Rökprovet `liten6` 400 tick
frö 1 mot ren HEAD: noll skillnad utom tidtagningen, invariantsviten
godkänd.

### Terrängen som fält över planet (0324)

*Strukturpatch, P10 steg 2 (`docs/geologin-och-vattnet.md` 2.1).* När
`Grid` är öppen väljer `generate_elevation` det nya
`generate_elevation_plan`. Torusens väg är orörd.

**Fältet:** `max_modes` moder med fria vågvektorer, våglängden
log-likformig i [`lambda_min`, `lambda_max`] och riktningen och fasen
likformiga. Vikten `a(λ) · k` ger samma spektrum som torusens gitter, där
`a(λ)` är den knäckta potenslagen. Spridningen över planet är Hurstkurvans,
`noise_sd · (lambda_max / lambda_ref)^hurst`, med landskapets band. Nya
parametrar i `TerrainParams`: `lambda_max` (längdenheter, måste anges),
`medelhojd` (längdenheter över havet), `fonster_rad` (jämn) och
`fonster_kol`. Formernas positioner är längdenheter i fältet och måste
anges; `_shapes` delar formmatematiken med fältet genom `_shapes_at`.
`Grid` får `ring_row` och `ring_col`, eftersom fältet räknar positionerna ur
cellens heltaliga rad och kolumn: `cell_center_x` är float32 och skulle ge
olika bitar för samma punkt i två fönster. Kärnan `_synth_plan` saknar
fastmath av samma skäl.

**Mätt:**

- *Fönstret:* 256² vid rad och kolumn 384, 64 × 255 vid rad 2 och kolumn
  101 och 300 × 323 vid rad 700 ur ett 1024²-fönster med samma frö: bit för
  bit samma höjd i alla gemensamma celler (66 562, 16 960 och 97 823),
  randcellerna inräknade. 1024² med ring tar 5,9 s.
- *Bandets övre ände* (`runs/terrang-plan/`, tabell och bild i geologin
  2.1): från 1,9 km till 20 km växer spridningen över planet från 4,1 till
  18,5 m, men brantaste fallet sjunker från 0,035 till 0,012, och havet i ett
  256²-fönster går från 11–24 % till 0–100 % beroende på var fönstret
  ligger. Vid 1,9 km är sänkorna en jämn textur av innanhav; från 5 km har
  landskapet landformer större än fönstret.
- *Spänningen i konstanterna:* normeringen följer Hurstkurvan (H = 0,64),
  men spektret över knäcken har `beta` 2,4 (H = 1,4). Ett längre band flyttar
  därför energi från de korta vågorna till de långa. `beta` kalibrerades för
  dräneringen i en liten torusvärld.

**Inte kopplat ännu:** världen bygger fortfarande torusen. Fältets längd är
`n_total`, och avrinningen tar emot det i steg 3. Validering av
scenarionycklar som bara gäller den ena randen (`hav_andel`, `hav_lutning`,
`lambda_max_frac` mot `lambda_max`, `medelhojd`, fönstret) kommer med
scenarionyckeln.

**Bitprov:** torusens höjd bit för bit oförändrad i `liten6`, `f6-256`,
`f5-terrang` och `geo-d-placerad-sjo` (den sista med placerade former).
Rökprovet `liten6` 400 tick frö 1 mot ren HEAD: noll skillnad utom
tidtagningen, invariantsviten godkänd.

### `Grid` med spökring (0323)

*Strukturpatch, P10 steg 1 (`docs/varldens-skala.md` 5.3).* `Grid` får
parametern `rand`, `"torus"` (förval, som förut) eller `"oppen"`. Den öppna
regionen omges av en ring av randceller, en cell bred, numrerade efter
regionens celler (`n_cells` till `n_total`), med centrum i `ring_center_x/y`.
Ringen är 2(W + H) + 2 celler, 1 026 vid 256².

**Mätningen före bygget:** vilka fält läses genom grannmatrisen? Fyra pass:
höjden (gradienten i `world.py` och avrinningen i `drainage.py`), näringen
(diffusionen i `world.transport_pass`), avrinningens egna arrayer, och
florans anspråk, vars överskott skrivs till grannceller (`flora_growth.py`
och numpyvägen i `population.py`). Inget annat. Därför behåller
`neighbor_idx` formen `(n_cells, 6)`: randcellerna har inga egna rader, men
regionens rader pekar in i ringen. De fält som läses genom grannmatrisen får
längden `n_total` när deras pass görs om (steg 2–5); alla andra behåller
`n_cells`.

**Utanför regionen** är `-1`: `cell_of`, `cell_of_many`, `cell_from_rowcol`
och `cells_within_many` (som behåller sin form). `cells_within` klipps vid
regionen i samma ordning, och dess offset tas fram ur en sökning i
axialrummet med grannmatrisens ordning. Ingenting wrappar: `wrap_pos` lämnar
positionen orörd, `torus_delta_pos` är den raka skillnaden och `distance`
den direkta hexvägen. `random_position` drar om tills punkten ligger i
regionen, eftersom de halva cellerna vid vänster och höger kant hör till
ringen. Kravet på jämnt radantal gäller bara torusen.

**Inte kopplat ännu:** världen bygger fortfarande sin `Grid` utan `rand`, och
scenarionyckeln `varld.rand` kommer först när världen kan köras på den öppna
regionen (steg 2–3). Ingen konsument använder alltså den öppna regionen i
dag. `cells_within_many` med `-1` måste sållas av anroparen, eftersom ett
negativt index tyst läser den sista cellen; det gäller faunans och florans
steg.

**Invarianten** `check_grid_reference` prövar nu båda randerna: grannens
centrum ligger ett grannavstånd bort i den riktning `neighbor_dx/dy` anger
(också till randcellerna), varje randcell är någon regioncells granne och
inget randcentrum är en position i regionen, grafavståndet genom regionens
celler är hexavståndet, och `cells_within_many` ger samma celler i samma
ordning som `cells_within` vid hörn och kanter. Den anropas ingenstans i
körningen (så var det före 0323 också) och kördes för hand: noll brott för
torus 64×256, 256², 7×6 och 33×10 och för den öppna regionen i samma
storlekar plus 5×7, 12×9 och 1×4.

**Bitprov:** alla 116 utdata från `Grid` på torusen (grannar, centrum,
`cell_of` och `cell_of_many` på 20 000 punkter inom tre världsbredder,
`cells_within` och `cells_within_many` till radie 15, avstånd, wrap,
rektangel, cirkel, slumpade positioner, rad och kolumn) är bit för bit
desamma före och efter, i fyra storlekar. Rökprovet `liten6` 400 tick frö 1
mot ren HEAD: noll skillnad utom tidtagningen, invariantsviten godkänd.

### Världen ritas en gång (0322)

*Klientpatch, P9 (`docs/bilden.md` 11.3).* Användaren såg landskapet
upprepa sig i ett regelbundet mönster från hög höjd, eftersom terrängens
nät når 65 km och sikten är 30 km i en värld på 2,75 × 2,4 km. Användaren
frågade om världen borde läggas på ett klot.

**Klotet förkastat:** med 256²-världens yta blir radien 720 m, horisonten
från ögonhöjd 50 m bort och marken 62 m lägre på 300 m. Vid 1024² är
radien 2,9 km och horisonten 100 m bort, mot jordens 4,7 km. Användaren
höll med och mindes att torusen ska ersättas av omlandet
(`docs/varldens-skala.md` 6).

**Byggt:** `iLuft`, luftperspektivet som mark, vatten, plantor och djur
delar, ersätter ytan bortom halva världens minsta utsträckning (`uVarldR`,
1,19 km vid 256²) med himlens ljus vid horisonten i samma riktning, tonat
över de sista 30 %. Konventionen står i HUD:en. Koschmieder-provet stänger
av gränsen, eftersom det mäter luften.

**Mätt:** från 800 m syns samma sjö om och om igen före
(`runs/bild3d/fore-hogt.png`) och världen en gång efter (`en-hogt.png`);
bilder också från 150 m, 25 m och ögonhöjd. Koschmieder 0,8776 på 1 km och
0,7755 på 2 km mot 0,8777 och 0,7704. Självtestet OK. Bildtakten är inte
mätt; skuggaren gör ett uppslag till i himlens tabell per pixel bortom
0,7 `R`.

### Koschmieder-provet döljer allt utom himlen (0321)

*Rättelse i provet, P9 B4 (`docs/bilden.md` 12).* Provet ställer svarta
tavlor på 1 och 2 km och läser kontrasten mot himlen bakom dem. Det dolde
terrängen och vattnet, men inte plantorna. Efter 0320 står mellanbandets
plantor ute till 1,5 km, och de skymde tavlorna: på HEAD blev kontrasten 0
på båda avstånden (avvikelsen −100 %). Upptäckt när världens gräns provades.
Provet döljer nu allt i scenen utom himlen och visar det igen efteråt.

**Mätt** i `f6-256-utan-fauna-jamvikt`, klockan 12, två körningar:
kontrasten 0,8776 och 0,8778 på 1 km och 0,7755 och 0,7753 på 2 km, mot
Koschmieders 0,8777 och 0,7704. Avvikelsen är högst 0,7 %, som i 0310.
Plantorna syns igen efter provet.

### Mellanbandet i webbläsaren (0320)

*Klientpatch, P9 C4 (`docs/bilden.md` 9.11).*

`web/js/flora.js` ritar nu två band ur samma tal. Närbandet kommer i
bildrutan som förut. Mellanbandet kommer i plantrutorna (0318–0319): sidan
ber om rutorna inom 1,5 km och ritar varje planta i dem med färre
trianglar, kronan som ikosaeder och tuvan med tre strån, utan stam. Banden
byts av med dithering över 240–300 m, så att varje pixel ritas av precis
ett band, och mellanbandet tonas ut över 1,3–1,5 km. Terrängens band för
täckningens ton blir `vec4` med toningens bredd.

**Tuvan** är ny i båda banden (användarens önskan): en planta ritas som
krona med sannolikheten `s_styv` och annars som tuva, valt ur tonen.
Tuvan är strån som böjer sig utåt från basen.

**Mätt** i `f6-256-utan-fauna-jamvikt`, Firefox utan fönster:

- 440 000–460 000 plantor i mellanbandet, alltså hela världen, och
  13 000–15 000 i närbandet. Självtestet OK.
- Att bygga om mellanbandets instanser tar 2 ms. Markhöjden kostar 0,1 µs
  per planta, 46 ms för alla rutor på en gång. Rutorna packas därför upp ur
  en kö, högst 4 ms per bild.
- Bilder: `runs/bild3d/c4-ogonhojd.png`, `c4-kulle.png`, `c4-ovanfran.png`
  och `c4-kvall.png`. Ingen ring syns vid 300 m.

Inte mätt: bildtakten på arbetsstationen, med omkring 11 miljoner hörn per
bild i mellanbandet, och planens övergångstest (medelluminansen per cell
lika i båda banden). Impostorer byggdes inte: samma former med färre
trianglar räckte i den här skalan.

**Vad bilden visade:** plantor i havet. Frön gror i havsceller, och efter
300 dygn står 0,76 % av plantorna där (2 300, median 39 g). Öppen punkt,
P6.

### Plantans ton i båda banden (0319)

*Instrumentpatch, P9 C4.* Sidans konventioner för färg och form (tuva eller
krona) läser ett tal per planta. I närbandet räknades det ur id, men
mellanbandet bär inget id, och samma planta skulle då byta färg och form när
man går fram till den. Servern räknar nu tonen ur id med stillbildens
`hash01` (salt 3) och skickar den i 8 bitar i båda banden:
`flora_nara_ton` i bildrutan och `ton` i plantblocket (protokoll 18).

**Mätt:** hela 256²-världen 2,21 MB mot 1,97 (9,4 byte per planta mot 8,4);
tonens största fel efter avkodning 0,002. Bitprov på `liten6`: noll
skillnad. Provat med en ansluten sida: självtestet OK, och tonen kommer
fram som en byte per planta.

### Mellanbandets plantor i rutor (0318)

*Instrumentpatch, P9 C4 (`docs/bilden.md` 9.6, 10.3).* Användaren ville se
varje planta också bortom närbandet, förenklad på avstånd, i stället för
en slät grön matta bortom 300 m. Det är planens mellanband, och det tas
därför före cellstatistiken (C2) och fjärranbandet (C3).

Plantraderna går i rutorna om 64×64 celler, i en egen grupp `plantor` med
eget blockformat: antalet plantor och, per planta, plats räknad från
rutans första kolumn och rad, höjd och kronradie i 16 bitar och bladandel
och struktur i 8 (`PLANT_SPEC`). Raderna tas med samma funktion som
närbandets (`_nara_flora`). Sidan begär rutorna med `plantrutor`. Servern
tar en ny ögonblicksbild av plantorna i de begärda rutorna högst var 4:e
sekund (`PLANTOR_VAR_S`), och genast när en ny ruta begärs. Varje täckt
ruta får då en ny version, och en klient får bara block vars version den
inte har. pygame-viewerns rutsammansättare hoppar över gruppen, och sidan
avkodar den (`protokoll.js`) men ritar den ännu inte.

**Mätt** i `f6-256-utan-fauna-jamvikt` vid tick 10, alla 16 rutor:

- 235 897 plantor i 1,97 MB, 8,4 byte per planta.
- Största fel efter avkodning: platsen 5,5 mm, höjden och
  kronradien under 0,5 mm, strukturen 0,002.
- Ögonblicksbilden kostar 21 ms i simuleringens tråd (mot 1 ms för en
  bildruta utan den), alltså omkring 5 ms per sekund vid en bild var 4:e
  sekund. Rutgenerationen 6 ms och packningen 32 ms i packartråden.
- En generation utan ny bild skickar ingenting nytt.

Provat med en ansluten sida, vilket 0315 saknade: plantblocken kommer fram
och självtestet är OK över 1 966 arrayer och block. Bitprov på `liten6`:
noll skillnad, invariantsviten godkänd.

### Närbandet i webbläsaren (0317)

*Klientpatch, P9 C1 (`docs/bilden.md` 9.10).*

`web/js/flora.js` ber om en cirkel på 325 m när kameran flyttat sig 25 m
(`nara`, 0315) och ritar varje planta inom 300 m som en instans: en krona
och en stam, med platsen, marken, höjden, kronradien, bladandelen, struktur
och en ton ur id som attribut. Formen väljs steglöst ur talen (konvention):
ellipsoid krona, tuva till buske efter styvheten, krona på stam vid hög
struktur och höjd, och färg från grönt mot brunt med bladandelen. Kanten
tonas ut med dithering över 60 m. Inom bandet ritar terrängen inte
täckningens gröna ton (`uNara` i `terrang.js`), eftersom plantorna bär den.

**Rättat under provet:** kronornas undersidor var helt svarta, eftersom
markens ljus bara har sol och himmel ovanifrån. Kronorna får nu markens
återkast på nedåtvända ytor med albedo 0,2 (konvention).

**Mätt** i `f6-256-utan-fauna-jamvikt`, Firefox utan fönster:

- 6 000–15 000 plantor inom 300 m beroende på plats, 131–320 kB per bildruta.
- Ombyggnaden av instanserna tar 0,9 ms per bildruta för 6 077 plantor.
- Självtestet är OK. Bilder: `runs/bild3d/c1-ogonhojd.png`, `c1-oppet.png`,
  `c1-ovanfran.png`, `c1-kvall.png` och `c1-nara.png`.

Bildtakten med 40 000 plantor på arbetsstationen, kravet i bygginstruktionen,
är inte mätt: Firefox utan fönster ritar i mjukvara här.

### Närbandets cirkel i klientens slots (0316)

*Följdrättelse till 0315.* `_Client` har `__slots__`, och 0315 satte
`self.nara` i `__init__` utan att lägga namnet i listan. Varje anslutning
föll då med AttributeError i accept-tråden, efter att servern rapporterat
att den lyssnade, vilket kommentaren över listan varnar för. Provet i 0315
byggde bildrutan direkt och anslöt aldrig en klient, så felet syntes inte där.
Efter rättelsen ansluter sidan, plantraderna kommer fram och självtestet är
OK. Bitprov på `liten6`: noll skillnad.

### Närbandets plantor på tråden (0315)

*Instrumentpatch, P9 C1 (`docs/bilden.md` 9.6, 10.3).*

En klient ber om en cirkel kring kameran med `{"cmd": "nara", "x", "y", "r"}`
i längdenheter, högst 100 (1 km). Servern tar unionen av klienternas
cirklar (`Grid.cells_in_circle`, ny) och lägger varje planta vars cell ligger
i den i bildrutan: organism-id, plats, höjd, kronradie, bladandel och
struktur (`flora_nara_*`, protokoll 16). Höjd, krona och bladandel är
`vaxtgeometri`. Cirkeln tar hela celler, så cellens täckning räknas över alla
dess plantor.

Plantans plats i cellen är en konvention ur id. Den låg i `platsbild.py` och
flyttas till `viewframe.plats_i_cellen` med `hash01`, så att stillbilden och
vyn i realtid ställer samma planta på samma ställe. Stillbilden ur
`runs/bild/f6-s1-t4566.npz` är byte för byte lika före och efter flytten.

**Mätt** i `f6-256-utan-fauna-jamvikt` vid tick 30, 241 000 plantor (3,7 per
cell), en cirkel på 300 m kring det tätaste stället:

- 2 839 celler och 13 425 plantor. Höjden är 1,2/2,0/4,3 m (p10/50/90) och
  kronradien 0,17/0,48/1,9 m.
- Raderna är lika geometrin räknad över alla plantor utan avvikelse, i höjd,
  krona, bladandel och plats.
- 221 kB per bildruta komprimerat, 16 byte per planta.
- Kostnad per bildruta i simuleringens tråd: 1,4 ms för raderna och 0,7 ms
  för cirkelns celler. Den betalas bara när en klient bett om en cirkel.

Bitprov på `liten6`: noll skillnad, invariantsviten godkänd. Rot och
underskott, som planen tog med för klickningen, skickas inte; de hör till D1,
där servern svarar på en förfrågan med id.

### Fåratröskeln ur årets nederbörd (0314)

*Dynamikändring, P2. Användaren såg i webbläsaren att ett regn översvämmade
hela landskapet och att vattnet sedan snabbt försvann.*

Gränsen mellan fåra och sluttning är `q_min = 20 ·` cellernas
medelnederbörd per tick. Den räknades ur dagens tillskott av regn, vilket
var medlet så länge regnet föll jämnt varje dag. Sedan 0277 faller regnet
på 134 slumpade dagar per år. Då blev tröskeln noll de torra dagarna, så
varje cell med något grundvattenflöde räknades som fåra med några cm
vatten. Regndagarna blev tröskeln 2,7 gånger för hög. Nu räknas den ur
`nederbord_mm_ar · dt / year_len`, alltså årets medel per landcell och
tick, som tröskelns dokumenterade avsikt ("cellers medelavrinning") säger.

**Mätt**, frö 1, 3 653 tick, varje dygn, 0313 mot rättelsen:

| | före | efter |
|---|---|---|
| `f6-256-utan-fauna-jamvikt`: fåra, största andel av landet | 100 % | 18,1 % |
| dygn med mer än 10 % / 30 % av landet som fåra | 7,0 % / 3,0 % | 1,8 % / 0 % |
| fåror med under 20 celler uppströms | 53 % | 2 % |
| fårans djup, median | 2,7 cm | 21 cm |
| största dagliga språng i fårandel, p99 | 58 procentenheter | 8,6 |
| markfukt, flora vid slutet | 0,455, 5,16e5 kg | 0,455, 5,16e5 kg |
| `f6-256`: fåra, största andel av landet | 100 % | 18,7 % |
| fåror med under 20 celler uppströms | 48 % | 1 % |
| fauna lägsta / vid slutet | 14 / 4 876 | 3 / 8 192 (taket) |
| flora vid slutet | 5,38e5 kg | 4,74e5 kg |

Fårorna ligger nu i dalarna, och djupet är fårornas eget i stället för en
tunn hinna över sluttningarna. Fårnätet växer efter blöta perioder (upp
till 18 % av landet) och krymper under torra. Markfukten och floran utan
fauna är oförändrade, eftersom fårans djup bara läses av faunan och
etableringen. Med fauna slår populationen i taket `max_antal` 8 192 och
floran blir 12 % lägre. Det är det kända regleringsproblemet (boom utan
tak), och taket mäter inte regleringen. Ett frö.

Rökprovet på `liten6` är godkänt.

### Sjönivån i rätt enhet (0313)

*Dynamikändring, P2. Beslutad av användaren 3 december.*

`hydro.lake_levels` räknar sjöns nivå som den sista dränkta tröskelns höjd
plus restvolymen delad med den dränkta ytan. Magasinet och höjdkurvan är i
mm · celler sedan 0275, men höjden är i längdenheter om 10 m, och restvolymen
lades till utan omräkning. Sjöarna stod därför 10 000 gånger för högt över
tröskeln. Nu delas restvolymen med `MM_PER_LANGDENHET`, som skickas in till
kärnan i stället för att importeras (numba-cachen bakar in importerade
konstanter). Felet syntes i bilden som platåer med lodräta kanter (0309).

**Mätt**, frö 1, 3 653 tick (tio år), sampel var 30:e tick, HEAD (0312) mot
rättelsen:

| | före | efter |
|---|---|---|
| `f6-256-utan-fauna-jamvikt`: våta sjöceller | 49 % | 18,5 % |
| sjödjup medel / största | 70 m / 1 375 m | 0,08 m / 1,05 m |
| sjöar över bräddpunkten, största antal | 435 av 435 | 0 |
| markfukt median, tioårsmedel | 0,455 | 0,455 |
| flora vid slutet | 5,10e5 kg | 5,16e5 kg |
| `f6-256`: våta sjöceller | 45 % | 17 % |
| sjödjup medel / största | 54 m / 1 348 m | 0,08 m / 1,05 m |
| fauna, lägsta / vid slutet | 0 / 0 (död år 2–5) | 14 / 4 876 |
| flora vid slutet | 5,76e5 kg | 5,38e5 kg |

Sjöarna är nu grunda, och de torkar ofta helt mellan regnen. I `f6-256` dog
faunan ut före rättelsen, och nu överlever den hela körningen. Vattendjupet
läses av rörelsen och etableringen, så meterdjupa sjöar över halva
sjöytan stängde stora delar av landet. Det är en körning med ett frö. Att
faunan sedan växer till 4 876 djur och fortfarande ökar är det kända
regleringsproblemet (boom utan tak), inte mätt vidare här.

Rökprovet på `liten6` är godkänt (invariantsviten). Banan skiljer sig från
HEAD, som väntat för en dynamikändring.

### Djuren i webbläsaren (0312)

*Klientpatch, P9 B5 (`docs/bilden.md` 13.1 och 18).*

- **Kroppen** (`web/js/djur.js`) är en ellipsoid med längden `0,33 · M^(1/3)` m
  ur den våta massan (0311). Bredden är 0,45 och höjden 0,55 av längden, och
  färgen är stillbildens brunt (konvention). Den ritas i ett instansat nät
  med markens ljus och luft och står på terrängens yta.
- **Uppspelningen** går på en egen klocka i tick. Klockan följer tickfarten
  över de åtta senaste rutorna och styrs mot den senaste ticken minus en och
  en halv ruta, eller ända fram när servern är pausad. Djuren interpoleras
  per organism-id mellan de rutor som omger klockan, längs torusens
  kortaste väg, och ritas i den kopia av världen som ligger närmast
  kameran. Ett djur som föds ritas där det först syns, och ett som dör
  försvinner.

**Falsifierat:** uppspelning efter rutornas ankomsttid, med en fördröjning
på en och en halv gång medelavståndet. Rutorna kommer i skurar när sidan
avkodar flera i taget, och då tog ett djur ett helt rutsteg på en bild:
112 m mot medianen 1,8 m, över 122 tick.

**Mätt** i `f6-256` (Firefox utan fönster, serverns 5 bildrutor per sekund,
3–14 tick per sekund): ett djur följdes över 183 tick i 1 870 bilder.

| | största | p99 | median |
|---|---|---|---|
| ritat steg per bild | 19,1 m | 9,2 m | 1,0 m |
| rutornas steg | 229 m | — | 58 m |

En kortare inspelning jämfördes punkt för punkt. Den ritade banan avviker
0,0 m från den räta linjen mellan rutorna, klockan gick aldrig bakåt, och
vägen per rutsegment är densamma (245 mot 256 m, 96 mot 99 m, 164 mot
160 m, där skillnaden är segmentets ofullständiga ände). Bild:
`runs/bild3d/b5-djur.png`, från 3,5 m med servern pausad. Självtestet är
OK. Faunan i `f6-256` dör ut kring tick 5 000, vilket är modellens eget
förlopp.

### Djurens massa på tråden (0311)

*Instrumentpatch, förarbete till P9 B5 (`docs/bilden.md` 10.3 och 13),
protokoll 15.*

Bildrutan bär `fauna_massa_kg`, djurets våta massa utan foster
(`Body.M_wet`) i float32. Det är samma storhet som stillbilden ritar kroppen
efter (`0,33 · M^(1/3)` m). Tidigare fanns bara `fauna_mass_frac`, som är
torrmassan delad med modellens `M0`, och den kan klienten inte räkna om utan
modellens parametrar. Det kostar fyra byte per djur.

**Prövat:** i `f6-256` efter 30 tick är massan lika med `M_wet` för alla 42
djur och lika efter tråden. Den är 0,27–5,28 kg med median 1,60 kg, vilket
ger kroppslängden 0,39 m. Webbsidans självtest OK. Bitprov `liten6` 400
tick: noll skillnad, invariantsviten godkänd.

### Himlen och luften (0310)

*Klientpatch, P9 B4 (`docs/bilden.md` 12.1 och 18).*

- **Atmosfären** (`web/js/atmosfar.js`) är Hillaires (2020): luft, aerosol
  och ozon över en sfärisk planet. Transmissionen och flerspridningen
  räknas en gång. Himlens tabell och markens instrålning från himlen räknas
  varje bild. Aerosolens täthet vid marken är satt så att sikten blir 30 km
  enligt Koschmieder, vilket är en konvention. Talen för luft och ozon är
  skrivna ur minnet av Hillaires och Brunetons kod och inte kontrollerade mot
  artikeln, som saknas i `refs/`.
- **Luftperspektivet** räknas per pixel längs siktlinjen i 8 steg som tätnar
  mot kameran, med källan integrerad analytiskt per steg. Det ersätter
  0307:s utsläckning mot en fast färg.
- **Ljuset på mark och vatten** är solen dämpad genom luften och himlens
  instrålning. Vattnet speglar himlen. Exponeringen är automatisk ur markens
  instrålning, och tonmappningen är ACES. Himlen är klar, eftersom molnen
  inte modelleras, så solskenskvoten visas men används inte. `sol.js` räknar
  nu bara riktningen.
- `web/js/prov.js`: `koschmieder()` ställer svarta tavlor på givna avstånd,
  med samma luftperspektiv som marken, döljer terrängen (horisonten i en
  torusvärld är alltid land) och läser kontrasten linjärt mot himlen bakom.

**Mätt** i Firefox utan fönster mot `f6-256-utan-fauna-jamvikt`, med
kontrasten i grön kanal (550 nm):

| solhöjd | 1 km | 2 km | 5 km |
|---|---|---|---|
| 21,5° | 0,881 | 0,771 | 0,524 |
| 5,8° | 0,876 | 0,772 | 0,525 |
| Koschmieder, V = 30 km | 0,878 | 0,770 | 0,521 |

Avvikelsen är högst 0,7 %, mot kravet 5 % (`docs/bilden.md` 18). Luminansen
ger samma sak inom 0,2 %. Bilder: `runs/bild3d/b4-middag.png`,
`b4-morgon-ogonhojd.png` och `b4-skymning.png` (solen 6° under horisonten).
Självtestet är OK och konsolen utan fel. **Ej mätt:** bildtakten på riktigt
grafikkort. Luftperspektivet kostar 8 steg med två tabelluppslag per pixel.

### Vattnet i webbläsaren (0309)

*Klientpatch, P9 B3 (`docs/bilden.md` 11.2 och 18).*

- **Ytan** (`web/js/vatten.js`) är medlet av de våta grannarnas vattenyta
  (0308), viktat som markens färg. Torra celler räknas inte, så en sjö är
  plan ut till stranden. Vattnet ritas där ytan ligger över terrängens yta,
  så stranden går där terrängen möter vattnets nivå.
- **Nätet** är terrängens nio nivåer med samma uniformobjekt (centrum, steg,
  kamera och ljus). Per pixel räknas ytan och marken om, och pixeln kastas
  där djupet inte är positivt.
- **Färgen.** Botten räknas ur markens färg i samma skuggare och dämpas
  ned och upp genom vattnet, per färgkanal. Till det kommer en volymfärg,
  Fresnel mot luften (F0 ≈ 0,020 ur n = 1,33) och solens glitter. κ, volymfärgen
  och glittret är konventioner och står i HUD:en.
- Terrängens GLSL delades i delar som vattnet återanvänder (gittret, höjden,
  nivåns hörnpunkt, markens färg och ljuset). Terrängen ritar som förut.

**Prövat** i Firefox utan fönster mot `f6-256-utan-fauna-jamvikt`:
självtestet OK och inga konsolfel. Havet får ton efter djupet. Stranden är
mjuk i ögonhöjd, och solens glitter står mot väster klockan 17.30. Bilder:
`runs/bild3d/b3-havet.png`, `b3-strand.png` och
`b3-sjon-over-bradden.png`. Servern pausades från sidan för sjöbilden.

**Bilden visade två fel i modellens vatten** (öppna punkter i tabellen):

1. **Sjönivån.** Sjöarna stod som platåer med lodräta kanter. Mätt i
   demovärlden: 428 av 435 sjöar står över sin bräddpunkt (lägsta randcell),
   med nivåer på 3–76 längdenheter i en värld som är 3,4 hög. I
   `hydro.lake_levels` är nivån `z + (V − vol)/k`. V och vol är i mm·celler
   sedan 0275, men z är i längdenheter om 10 m, så restvolymen blir
   10 000 gånger för hög. Vattendjupet (`world.water`) läses av faunan
   (`agent.py`), etableringen (`population.py`) och markpasset, så felet
   påverkar dynamiken. Det rättas inte här: rättelsen är en dynamikändring
   och väntar på beslut.
2. **Fåratröskeln.** `q_min` räknas ur dagens tillskott av regn. En torr dag
   efter regn är tröskeln noll, och all avrinning blir fåra. Mätt var 61:a
   dygn över 3 000 dygn: oftast 0 %, men 28–60 % av cellerna vissa dagar,
   med 1–4 cm djup. I bilden syns det som en glans över landet i flack
   vinkel.

Sjöarna torkar dessutom ut helt under torrperioder och fylls igen
(HUD:ens sjö 0 % ↔ 1,7 %). Det är modellens årstid och inget fel i sidan.

### Vattenytan på tråden (0308)

*Instrumentpatch, förarbete till P9 B3 (`docs/bilden.md` 10.3 och 11),
protokoll 14.*

Rutgruppen `mark` bär nu `vattenyta01`: marken plus det stående vattendjupet
(`world.water`, härlett i `hydro.derive_water`), i samma skala som
`elevation01` och i 16 bitar. Där inget vatten står, under samma tröskel som
`wet_kind`, är den noll. Havet står vid sin nivå, sjön vid magasinets nivå
och fåran vid sitt Manningdjup. Klienten behöver inte gissa någon nivå ur
klassen.

**Ytan, inte djupet, går på tråden.** Mätt med `rutprov` i
`f6-256-utan-fauna-jamvikt`, första tre tick, hela världen på nivå 0:

| fält | rutor nivå 0 | andra ticket |
|---|---|---|
| utan (0307) | 266,1 kB | 37,8 kB |
| djupet | 301,6 kB | 72,2 kB |
| ytan | 273,2 kB | 43,5 kB |

Sjöns nivå ändras varje dygn, och då ändras djupet i varje sjöcell. Ytan är
ett och samma tal över hela sjön och packas till nästan ingenting.

**Prövat:** våta celler enligt ytan och enligt `wet_kind` är desamma
(15 757, ingen skillnad). Efter tråden har havet en enda yta och sjöarna 31.
Fårornas djup är 0,19–0,46 m, och det minsta överlever kvantiseringen
(0,1904 m). Sjöarna är 0,7–25,5 m djupa. `rutprov` och `natprov` är
godkända, och webbsidans självtest OK (515 arrayer och block). Bitprov på
`liten6`, 400 tick: noll skillnad, invariantsviten godkänd.

### Terrängen i webbläsaren (0307)

*Klientpatch, P9 B2 (`docs/bilden.md` 11.1 och 18).*

- **Höjden** (`web/js/terrang.js`) ligger som flyttal i meter i en textur, en
  texel per cell. Ytan mellan cellcentrum är Catmull-Rom längs varje rad i
  radens egen kolumnkoordinat och sedan mellan fyra rader, i hörnskuggaren
  och i JavaScript. Kameran går på samma yta 1,7 m upp.
- **Nätet** är nio nivåer om 128² rutor, steget 2 m till 512 m, med
  geomorfning vid varje nivås kant (indexet morfas, så att hörnen får samma
  bitar som grannnivåns). Den grövre nivåns hörn inom den finares område
  trycks ned under ytan.
- **Solen** (`web/js/sol.js`) räknas ur 0306:s latitud och deklination vid en
  klocka som är konvention. `[` och `]` ändrar klockan, och solhöjden,
  dagslängden och solskenet står i HUD:en. Norr är −z.
- **Markens färg** tas ur markfukt, förna och anspråk, och luften är
  Koschmieder vid 30 km sikt. Båda är konventioner och står i HUD:en.
- **Rutorna** begärs efter avstånd från kameran, nivå 0 inom 1,5 km, och
  begäran förnyas varje halv sekund.

**Falsifierat:** att kasta den grövre nivåns pixlar där den finare nivån
ligger, efter var strålen träffar. I flyktig vinkel passerade strålen under
den grövre ytan där den finare låg lägre, och det gav korta streck av himmel
vid horisonten. De syntes mot röd himmel utan dis och fanns kvar med de
grövre nivåerna tryckta bakåt i djupled. Nedtryckningen av hörnen tog bort
dem.

**Prövat** i Firefox utan fönster mot `f6-256-utan-fauna-jamvikt`:
självtestet OK och inga konsolfel. Noll bakgrundspixlar under horisonten i
tre vyer (ögonhöjd, 30 m och 200 m), mätt i sidan genom att rita samma bild
mot två bakgrundsfärger. Rakt ned över torusens hörn syns ingen söm. Bilder:
`runs/bild3d/b2-terrang.png`, `b2-ogonhojd.png` och `b2-torusranden.png`.
**Ej mätt:** bildtakten på riktigt grafikkort, eftersom Firefox utan fönster
ritar i mjukvara. Provet med en dold nivå visade att räkningen bara fångar
genomsikt till bakgrunden, inte fel yta: en saknad nivå syns som en grop,
inte som ett hål.

### Solen i bildrutan (0306)

*Instrumentpatch, P9 A7 (`docs/bilden.md` 12 och 18), protokoll 13.*

Bildrutan bär latituden, solens deklination, timvinkeln vid solnedgången,
dygnets strålning vid atmosfärens topp och vid marken (MJ/m²) och
solskenskvoten, räknade ur `klimat.py` vid världens tid. Klienten ritar
solen ur dem och bär ingen egen solmodell. Tiden på dygnet är klientens
konvention, eftersom modellens minsta steg är dygnet.

Deklinationen och solnedgångsvinkeln bröts ut ur
`extraterrestrisk_stralning` som `solens_deklination` och
`solnedgangsvinkel`, med samma uttryck, så att formeln finns en gång.

**Prövat:** `extraterrestrisk_stralning` ger samma tal bit för bit som före
utbrytningen, för varje dygn i ett år på nio latituder (−80° till 89°). Vid
30° N och sommarsolståndet: deklination 23,44° och dagslängd 13,9 h. Mot
FAO-56:s räkneexempel (`refs/allen-1998.pdf`, exempel 10 och 15): Rio de
Janeiro 15 maj ger Ra 25,1 MJ/m² och N 10,9 h (boken 25,1 och 10,9), Lyon 15
juli Ra 40,6 (boken 40,6). Bitprov 400 tick på `liten6` och `f6-256-utan-fauna-jamvikt`:
noll skillnad. Rökprovet godkänt.

### Klientens skelett (0305)

*Klientpatch, P9 B1 (`docs/bilden.md` 10.5 och 18).*

- **three.js r187** (npm `three@0.187.0`, MIT) ligger i
  `web/vendor/three-0.187.0/`: de två moduler sidan laddar, licensen och
  `KALLA.txt` med kontrollsummorna. Sidan laddar den genom en importkarta,
  utan byggsteg och utan nätet.
- **Världen i meter** (`web/js/geometri.js`): en kolumn är 10,75 m, en rad
  9,31 m, cellens yta 100 m², y uppåt. Cellens mittpunkt och cellen under en
  punkt räknas som i `grid.py`.
- **Kameran** (`web/js/kamera.js`): klick låser musen; W A S D, mellanslag
  och C, skift springer, hjulet ändrar farten, G växlar mellan att gå
  (1,7 m över marken) och att flyga. Positionen tas modulo världen (torus).
  `set` ställer en fast kamera utifrån.
- **HUD:en** har pygame-viewerns rader, kamerans läge och en rad med de
  konventioner som ritas just nu. Utan terräng ritas ett rutnät per km på
  havsnivån, och det står som konvention.
- `webbprov.py` fick steget `vila:MS` mellan satser.

**Prövat** i Firefox utan fönster mot `f6-256-utan-fauna-jamvikt`: sidan
ritar (121 bilder på de första sekunderna), självtestet är OK (515 arrayer
och block), W i 1,5 s flyttar kameran 60 m i 40 m/s, inga fel i konsolen.
Bild: `runs/bild3d/b1-skelett.png`.

### WebSocket och första sidan (0304)

*Instrumentpatch, P9 A6 (`docs/bilden.md` 10.4 och 18), protokoll 12.*

- **Samma port, två slags klienter.** Servern läser första raden: JSON är
  pygame-klienten som förut; `GET /ws?protocol=N` uppgraderas till en
  WebSocket (RFC 6455, handskakningen är en SHA-1), där varje meddelande går
  som en binär ram och kommandona som text; varje annan `GET` serveras som en
  fil ur `web/` (bara under katalogen). Handskakningen går i en tråd per
  anslutning. SSH-tunneln är oförändrad.
- **Protokoll 12.** Buffertarna i bildrutan ligger på 8-byte-gränser och bär
  sin plats (`o`); huvudet fylls ut med blanksteg. I ett rutblock fylls varje
  fält ut till en multipel av åtta. En webbläsare läser då varje buffert som
  en typad array utan kopia.
- **Självtestet** (`--serve-selftest`): varje array och rutblock bär sin
  Adler-32 över byten på tråden. `viewframe.check_frame` och
  `TileAssembler` prövar dem i Python, sidan i JavaScript.
- **Sidan** (`web/index.html`, `web/js/`): avkodaren (`protokoll.js`, med
  `DecompressionStream("deflate")` för zlib), världen ur rutorna som de
  heltal som kom på tråden (`varld.js`), anslutningen med återanslutning och
  omskickad rutförfrågan (`anslutning.js`), och HUD:en med pygame-viewerns
  rader (`main.js`).
- **`webbprov.py`** styr Firefox utan fönster över WebDriver BiDi, skriven
  med standardbiblioteket: laddar en sida, väntar in ett villkor, läser
  uttryck och konsolen och sparar en bild. Maskinen har Firefox 156 och
  WebGL2 i det fönsterlösa läget, så klientens steg kan prövas här och inte
  bara med självtestet.

**Prövat** (`f6-256-utan-fauna-jamvikt`, servern i `run_headless --serve`):

- Sidan i Firefox: **avkodning OK**, 338 arrayer och block med rätt
  Adler-32, inga fel i konsolen.
- Med körningen pausad från en Python-klient, så att båda ser samma
  bildruta: sidans fyra HUD-rader är **tecken för tecken** desamma som
  pygame-viewerns formler ger (tid, tick, djur, temperatur, flora, bar mark,
  slutna celler, höjd, hav, sjö, fåra, markfukt).
- pygame-klienten mot protokoll 12: 25 s utan fel. Rutprovet (nivå 0 bit för
  bit som protokoll 10, nivåerna, torus, en värld 100×70) godkänt.
- Bitprov 400 tick på `liten6`: noll skillnad. Rökprovet godkänt.

### Rutorna (0303)

*Instrumentpatch, P9 A5 (`docs/bilden.md` 10.2 och 18), protokoll 11.*

Cellfälten går i rutor om 64×64 celler i stället för i bildrutan.

- **Grupper efter takt:** `hojd` (höjden, 16 bitar, versionen står still),
  `mark` (`wet_kind`, markfukt, temperatur, förna) och `flora`
  (skottmassa, anspråk). Varje grupp och ruta har en version som stiger när
  rutans kvantiserade nivå 0 ändras; jämförelsen är vektoriserad över hela
  världen.
- **Nivåer 0–6** (64 till 1 cell per sida): medel för kontinuerliga fält,
  vanligaste klassen för `wet_kind` (lika många: land före vatten). Nivåerna
  räknas ur nivå 0:s kvantiserade byte, så att en ruta som inte ändrats har
  samma byte på varje nivå och dess packade block kan återanvändas.
- **Förfrågan:** klienten skickar `{"cmd": "tiles", "rects": [[tx0, ty0, tx1,
  ty1, nivå], …]}`, halvöppna rektanglar i rutor som får gå över randen;
  finaste nivån vinner. Servern skickar före varje bildruta de block vars
  nivå eller version skiljer från det klienten har. Inga rutor förrän
  klienten frågat, och en förfrågan under paus besvaras direkt.
- **Packningen:** generationen (kvantisering och versioner) byggs i
  packartråden tillsammans med bildrutan; blocken packas när en klient ber om
  dem och cachas, så en andra klient kostar en socketskrivning.
- **Bildrutan** bär inga cellfält längre. `claim_starts` skickas som de
  celler som har rader och deras antal (den var n_cells + 1 heltal, 16,8 MB
  vid 2048² även tom). Den statiska posten bär bara mått och höjdspann.
- **pygame-klienten** sätter ihop rutorna till hela världens fält
  (`TileAssembler`) och ger viewern samma bildruta som förut; den ber om hela
  världen i den nivå där en grov cell blir en pixel, och utsnittet i den nivå
  zoomen upplöser. Förfrågan skickas om vid ny anslutning.

**Prövat:**

- På nivå 0 är varje cellfält efter rutorna **bit för bit** detsamma som
  efter protokoll 10:s kvantisering, i `liten6` och vid 256². Nivåerna 1–6
  går att lägga in. En värld som inte är en multipel av 64 (100×70) ger
  exakt nivå 0. Torusranden och regeln om finaste nivån fungerar.
- Över nätet (256², servern i `run_headless --serve`): inga cellfält före
  förfrågan, sedan hela världen; nivå 0 1,8 MB första gången, därefter bara
  det som ändrats; nivå 3 39 kB; inga rutor efter en tom förfrågan.
  pygame-klienten körde 40 s mot servern utan fel.
- Bitprov 400 tick på `liten6`: noll skillnad. Rökprovet godkänt.

**Mätt vid 1024²** (`bildmatning.py`, `runs/bildmatning/a5-1024.log`), mot A1
(0296):

| | A1 (protokoll 10) | A5 (protokoll 11) |
|---|---|---|
| bildrutans packning | 58 ms | 0,8 ms (inga cellfält) |
| bildrutans storlek | 2,08 MB | 0,00 MB (inga djur, inga anspråk) |
| rutornas generation i packartråden | — | 20 ms |
| hela världen på nivå 0, första gången | — | 4,42 MB, 57 ms (höjden ingår) |
| hela världen på nivå 0, en vecka senare | 2,08 MB per ruta | 2,47 MB, 37 ms (256 mark- och 254 flora-rutor nya) |
| kamera i mitten (nivå 0 3×3, nivå 2 7×7, nivå 4 resten), kall | — | 0,20 MB, 50 ms |

Hela världen på nivå 0 är **19 % större** per uppdatering än den gamla
bildrutan: zlib över ett block om 16 kB komprimerar sämre än över hela
fältet. Det är priset för att kunna skicka delar; en vy som inte ser hela
världen i full upplösning (den i 3D, och pygame vid 2048²) betalar en bråkdel.
Måttet `packning oavbrutet` i A1 betyder inte längre något: bildrutan packas
nu på under en millisekund, och tråden snurrar och tar GIL:en (2 175
packningar/s). Tiderna per tick drev från 1,9 till 3,0 s under körningen,
alltså delad maskin; ingen slutsats om ticken dras.

Funnet på vägen: pygame-klienten skickar inte om anspråksutsnittet efter en
ny anslutning (öppen punkt).

### Bildrutan får ticken (0302)

*Instrumentpatch, bilden (funnen i 0299).*

`frame_from_pop` läste `getattr(pop, "tick", 0)`, men populationen räknar
ticken i `_tick` och har inget `tick`; rutan bar därför alltid 0. Rutornas
versioner (A5) och klientens interpolation av djuren (B5) behöver ett tick
som stämmer. `Population.tick` är nu en egenskap som läser `_tick`; `step`
är fortfarande dess enda skrivare. Ingen annan kod läste `pop.tick`.

**Prövat:** efter fem tick på `liten6` bär rutan `tick` 5, också efter
`pack`/`unpack`. Bitprov 400 tick på `liten6`: noll skillnad. Rökprovet
godkänt.

### Jämviktsskattningen återanvänder terrängen (0301)

*Prestandapatch, P8 (`docs/varldens-skala.md` 9.1), användarens beslut 2
december.*

`jamvikt._markvatten_utan_vaxter` byggde en egen värld ur samma parametrar
för att köra in markvattnet utan växter, och genererade då terrängen och
dräneringsnätet en gång till: omkring 11 s av uppstarten vid 1024². `World`
tar nu `terrang_fran`, en färdig värld vars höjd och nät kopieras
(`np.array(copy=True)` och `copy.deepcopy`) i stället för att genereras. De
är statiska och skrivs aldrig efter bygget (sökt: inga tilldelningar och
inga `out=` mot dem), så kopian är samma terräng som en ny generering gav.
Världarna delar ingen array. Parametrarna som bestämmer terrängen (bredd,
höjd, storlek, terräng, havsnivå) måste vara lika; annars kastas ett fel.

**Prövat:** drivarna ur `jamvikt.drivare` (11 arrayer, markvattnet utan
växter inräknat) bit för bit lika vid 256². Tillståndet efter uppstarten
(55 arrayer) bit för bit lika vid 256² och 1024². Bitprov 400 tick på
`liten6` och `f6-256-utan-fauna-jamvikt`: noll skillnad. Rökprovet godkänt.

**Mätt**, en uppstart i taget mot 0300: 256² 2,2 → 1,7 s (två körningar
var), 1024² 36,7 → 28,0 s. (0300 mätte 48 s vid 1024² när en annan körning
delade maskinen; 36,7 är samma kod på ledig maskin.) Kvar: 730 hydropass för
markvattnet (omkring 11 s) och huvudvärldens terräng och avrinning.

### Jämviktssådden som arrayer (0300)

*Prestandapatch, P8 (`docs/varldens-skala.md` 9.1), användarens beslut 2
december.*

Uppstarten vid 1024² tog 124 s, och 93 % var sådden, som satte upp tre
miljoner plantor en och en i Python: `init_organism_traits`,
`_init_flora_slot` och fenotypens skalärfunktioner per planta. Nu sås de i
block om omkring 250 000 plantor:

- **Slumptalen** dras med ett `rng.random` per block, i samma ordning som
  förut: per cell först massornas n tal, sedan varje plantas 57 (45 loci
  och 12 florans överskrivningar). `init_flora_traits_batch` räknar
  `uniform(lo, hi)` som `lo + (hi − lo) · next_double`, alltså samma uttryck
  som numpy. Florans intervall och dragningsordning står i `_FLORA_INIT`, som
  den skalära `init_organism_traits` nu också läser, så de två vägarna inte
  kan glida isär.
- **Fenotypen** räknas av `phenotype.flora_fenotyp_batch`, uttryck för
  uttryck som de skalära funktionerna. Exponentialfunktionen i sigmoiden tas
  med `math.exp` element för element: numpy:s `exp` kan gå genom en
  SIMD-rutin (AVX-512 på den här maskinen) som inte garanterat ger libm:s
  sista bit.
- **Slotarna, id:na och lagrets tillväxt** tas i samma ordning och med samma
  steg (`_init_flora_slots`), och varje fält skrivs med samma omvandlingar.
  Livslängden går genom samma njit-hjälpare (`lifespan_of_stored_array`).

**Prövat:**

- Hela store:n (`[:n]` för varje array), världens näring och förna,
  slumptalsgeneratorns tillstånd, nästa organism-id och lagrets kapacitet
  efter uppstarten: 55 arrayer **bit för bit lika** vid 256² och 1024².
- Bitprov 400 tick på `f6-256-utan-fauna-jamvikt` (sådden) och `liten6` (den
  omskrivna skalära vägen): noll skillnad utöver radnummer i en
  källradsrapport. Rökprovet godkänt.

**Mätt**, uppstarten utan profil, en körning i taget: 256² 9,2 → 2,2 s (två
körningar var), 1024² 120 → 48 s.

**Vad som återstår** (profil vid 1024², 42 s under profilen,
`runs/prof/uppstart-1024-0300.*`): själva sådden omkring 6 s;
jämviktsskattningens markvatten utan växter 22 s, som bygger en egen värld
med terräng och avrinning (11 s) och kör 730 hydropass (11 s); huvudvärldens
terräng och avrinning omkring 11 s; bokföringen av startnäringen 3 s
(`nutrient_content` per planta).

### Packningen i serverns tråd (0299)

*Instrumentpatch, P9 A4 (`docs/bilden.md` 18).*

`ViewerServer.publish` lägger rutan i ett fack och väcker en packartråd;
packningen, stämplingen och väckningen av klienterna sker där. En ny ruta
som kommer innan den förra packats ersätter den: den senaste vinner, som i
sändningen. Omstämplingen vid paus (`_republish`) går genom samma tråd, så
att samma ruta aldrig stämplas och packas samtidigt. Rutan är redan en kopia
(`frame_from_pop` bygger nya arrayer), så simuleringen kan gå vidare medan
den packas. `frame_from_pop` stannar i simuleringens tråd; vid 1024² är den
15 ms mot 58 för packningen (0296).

**Mätt** med en ansluten `FrameReceiver` och samma bana, ren HEAD mot
patchen (`f6-256-utan-fauna-jamvikt` frö 1, 350 tick, två par): 51,9 och
51,9 mot 51,1 och 51,1 ms/tick, alltså 0,8 ms eller 1,6 % mindre, vilket
stämmer med 3,4 ms packning per ruta och en ruta per florasteg. Vid 1024²
(28 tick) blev det 3 084 mot 3 160 ms/tick, men körningen med patchen
delade maskinen med andra mätningar, och den väntade vinsten (omkring 2 %)
ligger inom bruset. **Inte mätbart vid 1024².**

**Prövat:** paus och återupptagning från en klient stämplas rätt genom
packartråden (rutan visar `paused` med vem, tiden står still och går sedan
vidare). Bitprov på `liten6`: noll skillnad. Rökprovet godkänt.

Funnet på vägen: `ViewFrame.tick` är alltid 0 (öppen punkt).

### Plantans geometri får en ägare (0298)

*Instrumentpatch, P9 A3 (`docs/bilden.md` 18).*

`vaxtgeometri` (höjd ur Niklas & Enquist, kronradie ur cellens täckning,
bladandel), längdskalan `METER_PER_ENHET` och `CELLAREA_M2`, och
Niklas-konstanterna flyttas från `platsbild.py` till `viewframe.py`.
Stillbilden importerar dem därifrån, och vyn i realtid ska göra detsamma, så
att båda ritar samma planta. Formen skickas som talen; klassningen buske
eller tuva (`STYV_RITGRANS`) stannar i stillbilden som dess egen
ritkonvention.

**Prövat:** två stillbilder ur `runs/bild/f6-s1-t4566-0268.npz` (en från
marken, en uppifrån) före och efter är byte för byte lika. Bitprov på
`liten6`: noll skillnad. Rökprovet godkänt.

### Djurens id och höjden i 16 bitar (0297)

*Instrumentpatch, P9 A2 (`docs/bilden.md` 18). Protokoll 10.*

- **`fauna_id`** bär varje djurs organism-id (`Agent.id`, samma som
  `store.id[slot]`). Klienten behöver det för att följa ett djur mellan två
  bildrutor och interpolera rörelsen; radordningen följer slotarna, och
  slotindex återanvänds.
- **Höjden kvantiseras till uint16** i stället för uint8 (`_WIRE_U16`).
  Uppackningen skalar efter typen, 255 eller 65535. Höjden går i den
  statiska posten, en gång per anslutning: 65 kB extra vid 256², 4 MB vid
  2048².

**Prövat:**

- Bitprov på `liten6` (400 tick, frö 1): noll skillnad.
- Rundtur genom `pack` och `unpack`: största höjdfel 7,6·10⁻⁶ av spannet,
  0,1 mm, mot 2,8 cm med 8 bitar. Id:na är unika och stämmer mot store:n.
- Över nätet (`--serve`, `FrameReceiver`): protokoll 10, 3 943 olika
  höjdnivåer på 4 096 celler.
- pygame-viewern ritar FLORA, CB och TEMP ur den mottagna rutan utan fel.

### Skalmätningen för bilden (0296)

*Mätning, P9 A1 (`docs/bilden.md` 18). Inget i simuleringen ändras.*

`bildmatning.py` bygger en population ur ett scenario, kör 7 tick och mäter
sedan utanför ticken: uppstarten, minnet, tiden per tick (medel över 14
tick, eftersom floran går i veckotakt), `frame_from_pop` med cellfälten men
inga plantrader, kopian av de cellfält en ögonblicksbild skulle ta, `pack`,
och samma 14 tick med en tråd som packar oavbrutet respektive två gånger i
sekunden. Scenarierna `f6-1024-` och `f6-2048-utan-fauna-jamvikt` är
`f6-256-utan-fauna-jamvikt` med större rutnät; terrängens våglängder är
andelar av världen. Frö 1, `runs/bildmatning/`.

```
                              256²          1024²
uppstart                      9,1 s         124 s
plantor vid start             245 587       2 993 051
minne efter uppstart / högst  0,31 / 0,75   2,0 / 7,4 GB
tid per tick                  49 → 61 ms    2 837 → 3 792 ms
frame_from_pop                1,2 ms        15,4 ms
kopian av cellfälten          0,2 ms        3,0 ms
pack                          3,4 ms        57,7 ms
rutan komprimerad             0,15 MB       2,08 MB
rutan okomprimerad            0,66 MB       10,5 MB
```

- **Bildrutan kostar 2–3 % av ticken** i båda storlekarna, eftersom servern
  bygger en ruta högst en gång per tick. Packningen i serverns tråd (A4) är
  fortfarande rätt, men den är inte bråttom.
- **Trådens inverkan gick inte att mäta.** Ticken steg under hela mätningen
  (floran ställer in sig efter jämviktsstarten), och driften är större än
  effekten. A4 mäts i stället med två körningar efter varandra från samma
  tillstånd.
- **Ticken kostar 3,6 gånger mer per cell vid 1024² än vid 256²**
  (2,7 mot 0,75 µs). Det är ett fynd för P8 steg 1, och profilen av ticken
  vid 1024² ska visa var.
- **Uppstarten skalar ungefär linjärt** (×13,6 för 16 gånger fler celler).
- **Den syntetiska rutan i `docs/bilden.md` 8.2 överskattade:** den verkliga
  rutan vid 1024² är 2,08 MB komprimerad, vilket pekar på omkring 8 MB vid
  2048², nära den nedre ändan av intervallet 1,7–22,4 MB.
- **2048² gick inte att starta.** Avrinningsnätet fick en cykel på 9 celler
  i två sjöar. En cell som ligger en float32-ULP (4,8·10⁻⁷) under sjöns
  bräddnivå räknas inte som sjö, eftersom `LAKE_EPS` är 1e-6, men
  prioritetsflodens träd går genom den: från sjön, ut i cellen och in i
  sjön igen. Sjöns utlopp väljs bland celler som pekar ut ur sjön och hamnar
  på den vägen. Fler celler ger fler sådana jämnhöjder. Öppen punkt, egen
  rättelse.

Förbehåll: underlaget efter 0295 kördes samtidigt i bakgrunden, så tiderna
kan vara något för höga.

### Röterisken ersätter livslängden som klocka (0295)

*Dynamik, H14 steg 2 (`docs/vaxternas-livscykel.md` 10.9), användarens
beslut 2 december.*

Livslängden `6 · 40^s` månader (0,6–11 år, utan källa) ersätts med en
röterisk utan åldrande, vilket är formen för växter med obestämd tillväxt
(Jones m.fl. 2014):

- **Nivån** är 0,5 % per år för vedartad vävnad (s = 0,85), medianen av 21
  trädarters dödlighet (Lines m.fl. 2010, `refs/lines-2010.pdf`, tabell 1).
- **Risken skalas med vävnadens nedbrytbarhet**, samma som förnans (Loehle
  1988: försvar och rötresistens ger lång livslängd). Den blir 1,7 % per år
  för ren labil vävnad.
- **Klimatet** skalar risken som förnans nedbrytning
  (`Population._rot_klimat`).
- **Livslängden vid 10 °C** blir 58–200 år, och `store.flora_lifespan` bär
  den.
- Storleksberoendet (den stigande änden av Lines U-kurva) saknar källa för
  lutningen och finns inte med.

Båda vägarna är byggda: `--verify-flora-growth` ger exakt `alive` och
massa. Rökprovet är godkänt.

**Mätt** (`runs/p0295`, två frön, 100 år, veckotakt, mot 0294), år 90–100:

```
                              0294          0295
produktion g/m²·år            176–181       231–233
ovan jord                     97–99         123–125
stående g/m²                  295–313       448–451
bladarealindex                1,03          1,83–1,86
vattenbundna / ljusbundna     0,26 / 0,52   0,11 / 0,48
strukturandel                 0,64–0,66     0,54
kväve på land g/m²            19,6          25,1–26,2
transpiration / markavd. mm   144–160 / 382–391   242–258 / 281–286
döda per post: ålder/röta     1 320         52
               svält          167           378
etablerade per post           236           75
per kvartal (frö 1)           380/168/122/55   443/226/168/85
```

- **Döden har flyttat** från klockan till svälten och skuggan, som avsett.
- **Floran blir tätare och täcker marken,** så transpirationen tar över
  från markavdunstningen.
- **Strukturandelen sjunker,** eftersom lite struktur inte längre kostar
  livslängd. Det enda skälet för struktur är nu rötskyddet och kvävet.
- **Färre men större plantor, och fler mogna** (34 % mot 26 %).

**Kostnad:** tiden per tick blev 67 ms mot 31. Profilen (`runs/prof/p0295.prof`)
visar att spridningen dominerar (0,3 s per florapass), eftersom fler mogna
plantor sätter fler frön, och varje frö får landningscell och
etableringschans. Det är en öppen punkt för P8: frön som inte etablerar sig
bör sållas innan landningen räknas, vilket ändrar slumptalens ordning och
alltså är en dynamikändring som ska mätas.

### Svälten (0294)

*Dynamik, 10.8 punkt 4.*

När underhållsrespirationen överstiger bruttoproduktionen betalar plantan
underskottet med vävnad: den krymper proportionellt i alla fack (massa, rot
och bladunderskott), strukturandelen står kvar, och den förbrukade
vävnadens kväve går till reserven, eftersom kvävet inte andas bort. En
planta som krymper under svältgränsen dör genom den befintliga regeln. Båda
vägarna är byggda, och `--verify-flora-growth` ger reserven 2e-16 och
massan exakt. Rökprovet är godkänt.

**Mätt** (`runs/p0294`, två frön, 100 år, mot 0293), år 90–100: produktionen
176–181 g/m²·år mot 171–186, och resten är inom frönas spridning (rotandel
0,45, ljusbundna 0,52, kväve 19,6). Få plantor går med underskott i
medel; vinterns korta underskott betalas med lite vävnad. Mekanismen är
nu på plats för att avveckla `ESTABLISH_CROWD` (H16) och livslängden som
klocka (H14), var för sig och sist (CLAUDE.md).

### Kolets inkomst och respirationen ur MOD17 (0293)

*Dynamik, H12 (`docs/vaxternas-livscykel.md` 10.8), användarens beslut 2
december: MOD17 som helhet.*

Ljusutnyttjandet ε = 2,4 g TS/MJ (Ruimy 1995) var dagtida nettoutbyte, och
plantorna hade ingen respiration. Nu gäller MOD17 för gräsmark (Running &
Zhao 2015, `refs/running-2015.pdf`, tabell 2.2 och ekv. 1.1–1.13):

- **Bruttoproduktionen** är 0,86 g C per MJ APAR, omräknad till vävnad med
  kolandelen 0,44 (Vergutz tabell 2), gånger `World.gpp_faktor` =
  f(TMIN) · f(VPD). f(TMIN) är linjär från −8 till 12,02 °C i dygnets
  minimitemperatur (ur `klimat.dygnsspann`), och f(VPD) linjär från 650 till
  5 300 Pa, ur fuktigheten (0284) på dygnsmedlets mättnadstryck.
- **Underhållsrespirationen** per planta: bladen (skottets labila del minus
  bladunderskottet) med 0,0098 per dygn vid 20 °C och Q10 = 3,22 − 0,046 T,
  och de fina rötterna (rotens labila del) med 0,00819 och Q10 2,0.
  Strukturen andas inte.
- **Nettot** `(GPP − Rm) / 1,25` (tillväxtrespirationen 25 %, Ryan 1991)
  begränsas sedan av vattnet, eftersom WP* avser biomassa. Ett underskott
  ger noll i den här ändringen; svälten är 0294.
- `light_use_efficiency` är borta.

Båda vägarna är byggda, och `--verify-flora-growth` ger massan exakt och
markvattnet 9e-16. Rökprovet är godkänt.

**Mätt** (`runs/p0293`, två frön, 100 år, veckotakt, mot 0292), år 90–100:

```
                              0292          0293
produktion g/m²·år            234–237       171–186
ovan jord                     99–102        92–103
stående g/m²                  402–417       291–314
rotandel                      0,57          0,45–0,46
ljusbundna / vattenbundna     0,18 / 0,19   0,52 / 0,26
fritt kväve g/m²              9,4–9,5       10,9–11,8
förna g/m²                    2 200         1 530–1 560
per kvartal (frö 1)           322/177/221/227   387/175/126/57
```

- **Produktionen får facits årstid** (Wingler & Hennessy 2016): högst på
  våren och försommaren, lägre på sommaren och nästan noll på vintern, där
  kylan dämpar bruttoproduktionen och respirationen tar resten. Det är
  första gången sedan 500-årsförsöket.
- **Rötterna blir dyra att hålla**, så rotandelen sjunker till 0,45, och
  ljuset binder hälften av de växande plantorna.
- **Ovan jord står produktionen kvar.** Den totala faller, eftersom
  respirationen är en verklig kostnad som dagens ε inte bar.

### Nedbrytningens klimat (0292)

*Dynamik, P4 steg 3, H9 (utan humus och immobilisering).*

Förnan bröts ned med konstant takt året runt. Nu blir takten
`detritus_decay · f(T) · f(W)` (`World._nedbrytningens_klimat`):

- **f(T)** är Lloyd & Taylors kurva (ekv. 11, `refs/lloyd-1994.pdf`), 1 vid
  10 °C: 0,30 vid 0 °C, 0,58 vid 5, 1,57 vid 15 och 2,30 vid 20.
- **f(W)** är fuktfunktionen efter Bauer m.fl. 2008 i Sierra m.fl. 2015
  (tabell 2, `refs/sierra-2015.pdf`): `4W(1 − W)` för W ≤ 0,5 och 1
  därutöver, där W är markvattnets andel av TAW. Den har inga fria
  parametrar.
- Dränkta celler räknas som blöta.
- `detritus_decay` = 0,077 per månad blir takten vid 10 °C och fuktig mark,
  märkt okällad.
- Kadavren har ingen klimatfaktor än.

Rökprovet är godkänt.

**Mätt** (`runs/p0292`, två frön, 100 år, mot 0291), år 90–100:

```
                              0291          0292
förna g/m²                    1 413         2 187–2 217
fritt kväve g/m²              10,6–11,1     9,4–9,5
kväve på land g/m²            19,8–20,3     21,3–21,4
produktion g/m²·år            264–265       234–237
ovan jord                     118–120       99–102
per kvartal (frö 1)           359/176/250/272   322/177/221/227
```

I medel går nedbrytningen långsammare: vintern är kall (f 0,3 vid 0 °C),
och marken torkar under halva TAW på sommaren. Förnan växer med hälften och
binder kväve, så det fria kvävet sjunker och produktionen med det. Mer
kväve stannar på land, eftersom en större del ligger i förnan och inte lakas
ut. Hösten och vintern får lägre produktion, eftersom mineraliseringen följer
värmen.

### Kväveåtertagning vid bladens förnafall (0291)

*Dynamik, P4 steg 2, H8.*

Vid förnafallet återtar plantan andelen `flora_kvave_atertagning = 0,621`
av bladens labila kväve till reserven. Det är det globala medlet över 948
observationer (Vergutz m.fl. 2012, s. 211; gräs 74,6 %). Bladdelen är
skottets andel av det proportionella förnafallet, minus det bladunderskott
som följde med. Rötternas förnafall och rotåtergången behåller sitt kväve,
eftersom levande och döda fina rötter har samma halt (Gordon & Jackson
2000). Förnan får sitt verkliga kväve genom `excrete_cells(..., n_kg)`
(0289). Båda vägarna är byggda: `--verify-flora-growth` ger reserven 2e-16
och förnans kväve 2e-16. Rökprovet är godkänt.

**Mätt** (`runs/p0291`, två frön, 100 år, mot 0290): produktionen steg från
257 till 264–265 g/m²·år, ovan jord från 110–115 till 118–120, och
bladarealindex från 1,10 till 1,16. Vattenbundna och ljusbundna steg till
0,21–0,23, och kvävet på land och det fria kvävet är oförändrade. En liten
effekt, eftersom bladens labila del är en liten del av förnafallet när
rotandelen är 0,55.

### Växtvävnadens kväve ur Vergutz (0290)

*Dynamik, P4 steg 2 (geologin 7.10), granskningens H7.*

`NUTRIENT_PER_KG_LABILE` var 1/30 = 3,3 %, motiverat som "C:N 30:1" men
tillämpat på torrsubstansen. Med 44 % kol ger C:N 30 bara 1,5 %. Talet blir
0,020, alltså 2,0 %, eftersom gröna blad hos örter har 2,12 % och gräs 1,94 %
(Vergutz m.fl. 2012, `refs/vergutz-2012.pdf`, tabell 2 s. 210). Fina rötter
har 1,1 % (Gordon & Jackson 2000), och att ge rot och skott var sin halt är
en egen ändring. Strukturens 0,2 % står kvar och är märkt utan källa.
Faunans vävnad har sitt eget kväve (0216). Numba-cachen måste tas bort
efter en sådan ändring (CLAUDE.md, e07c4a8). Rökprovet är godkänt.

**Mätt** (`runs/p0290`, två frön, 100 år, veckotakt, mot 0289 = `runs/takt`
t7), år 90–100: produktionen steg från 209–211 till 257 g/m²·år, ovan jord
från 76–79 till 110–115, och bladarealindex från 0,77–0,78 till 1,09–1,11.
Rotandelen föll från 0,63 till 0,55–0,57, transpirationen steg från 127–140
till 160–179 mm, förnan från 1 145 till 1 397 g/m², och det fria kvävet
ligger kvar på 10,4–10,8 g/m². Varje kilo vävnad kostar 40 % mindre kväve,
så samma kväve bär mer växt, och den bär mer skott än rot.

### Förnans kväve som eget fält (0289)

*Bokföring, P4 steg 1 (`docs/geologin-och-vattnet.md` 7.10). Bitidentisk.*

Förnans och kadavrens kväve var implicit: massa gånger näringshalten för
strukturandelen. Nu har världen `detritus_n` och `carcass_n` (kg per cell).

- **Struktur och labilt:** strukturfraktionens kväve är fast per kg
  (`NUTRIENT_PER_KG_STRUCT`, som CENTURY:s strukturpool med fast C:N), och
  den labila fraktionen bär resten.
- **Nedbrytningen** frisätter `d_str · N_STRUCT + d_lab · N_lab / lab`.
- **Sedimentkärnan** flyttar kvävet per fraktion, och det som når havet
  bokförs ur fältet (`acc[3]`).
- **Ätandet:** när faunan äter kadaver tas kvävet i proportion till massan.
- **Skrivarna:** `excrete_cells`, `excrete_at`, `add_carcass` och
  `_pool_add` tar ett valfritt kväveargument. Utan argument används massan
  gånger näringshalten, så alla nuvarande anropare ger samma tal som förut.
- **Läsarna:** invariantsviten, näringsbalansen och världsloggens
  `nutrient_in_*` läser fälten. `detritus_n` ingår i
  `--verify-flora-growth`.

**Bitprov:** `liten6` frö 1 i 400 tick och frö 2 i 3 000 tick gav samma
utskrift som 0288, bortsett från källkodsradnummer, och näringsbalansens
drift var densamma. Stegen 2 och 3 (stökiometrin och nedbrytningens klimat)
skriver nu kväve som inte följer strukturandelen.

### Veckotakt som förval (0288)

*Dynamik, användarens beslut 1 december. Utfallet är mätt i `runs/takt`
(`docs/varldens-skala.md` 2.4).*

`PopParams.flora_takt_dygn` får förvalet 7. `--flora-takt` utan värde
lämnar förvalet orört, och `--flora-takt 1` ger dygnstakt. Mot dygnstakt
(tre frön, 150 år, år 140–150):

- Tiden per tick är 2,2 gånger kortare.
- Vattnet, bindningen, rot- och strukturandelen och årstidens form flyttar
  sig inom frönas spridning.
- Produktionen är 5 % lägre och kvävet på land 10 % lägre (det fria 15 %).

Korta mätningar per ändring jämför ändringar med samma takt och körs med
förvalet. Milstolpar och mätningar av kvävets nivå körs med dygnstakt.
Rökprovet på `liten6`: 16 ms per tick på ledig maskin, och invariantsviten
är godkänd.

### Florans takt som parameter (0287)

*Prestanda, P8 steg 2. Bitidentisk vid förvalet.*

Profilen vid 0286 (`docs/varldens-skala.md` 2.4) visar att florans två pass
tar fyra femtedelar av ticken. `PopParams.flora_takt_dygn` (`--flora-takt`)
kör tillväxt- och spridningspasset var N:e dygn med N dygns tidssteg, för
alla plantor samtidigt. Taket på frön per tick skalas med N
(`_fro_tak`), och spatialindexet byggs bara om efter ett florapass.
Floragångarnas tidssteg kommer ur `_dt_flora`.

**Bitprov:** `liten6` med N = 1 gav samma utskrift som 0286, bortsett från
radnummer i källkodsreferenserna. **Med N = 7** på `liten6` med fauna: 35
ms per tick mot 89 (2,6 gånger), florans massa 1,8 % lägre efter 400 dygn,
och invariantsviten godkänd. Förvalet står kvar på 1 tills försöket i
`runs/takt` (tre frön, 150 år, dygns- mot veckotakt) har visat hur mycket
vatten- och kvävebudgeten och facit flyttar sig.

### Grundvattnet som linjärt magasin (0286)

*Dynamik, H4.*

Basflödet tog 25 % av hela rotzonens vatten per månad (`baseflow_frac`, utan
källa), alltså också under fältkapaciteten, där FAO-56 inte låter något
dränera. Nu perkolerar vattnet över fältkapaciteten till
`World.grundvatten` (mm per cell), som töms som ett linjärt magasin,
`Q = κ · G` (Beck m.fl. 2013, `refs/beck-2013.pdf`, ekv. 1 s. 7845).
κ = 0,08 per dygn är medianen för Köppen Cf ur 3 394 avrinningsområden
(tabell 4, s. 7856). Tickens andel är `1 − exp(−κ · dygn)`, exakt för
magasinet och oberoende av dt. Grundvattnet ingår i `water_stock` och
vattenbalansen (4e-16). Rökprovet är godkänt.

**Mätt** (`runs/p0286`, två frön, 100 år, mot 0285), år 90–100:

```
                              0285          0286
produktion g/m²·år            192–195       219–226
ovan jord                     68–71         79–85
stående g/m²                  359–381       397–429
bladarealindex                0,68–0,70     0,80–0,84
vattenbundna                  0,11–0,12     0,15
kväve på land g/m²            13,7–13,8     22,8–23,8
transpiration, mm             117–129       129–146
till havet, mm                4–8           3–6
```

Marken håller sitt vatten under fältkapaciteten i stället för att dräneras
varje månad, och transpirationen stiger. Kvävet stiger med två tredjedelar,
eftersom urlakningen följer avrinningen ur cellen: den kommer nu bara ur
grundvattnet, när marken har varit mättad, och inte ur rotzonen varje
tick. Floran är den rikaste hittills. Ovan jord är produktionen omkring en
sjättedel av Scurlocks medel, mot en tiondel efter 0279.

### Transpirationen ur bladtäckningen (0285)

*Dynamik, H3 och H5. Båda hör till FAO-56:s dubbla Kc.*

Plantornas vatten var en andel av markvattnet, 0,25 per månad
(`water_extract_rate`, utan källa), delad efter rotarean, och det
transpirerades bara för det kol som användes. Nu:

- Cellens potentiella transpiration är `Kcb · täckning · ET₀`, med
  `kcb_full = 0,90`, mitten av betesmarkens 0,80–1,00 (FAO-56 tabell 17,
  s. 140). Täckningen är bladens fångst `1 − exp(−k Λ)`.
- Rotzonens stress är `Ks = markvatten / ((1 − p) · TAW)`, högst 1, med
  `uttomning_p = 0,60` för betesmark (tabell 22, s. 165; ekv. 84).
- Plantans del följer blad · skugga, som ljuset, och den transpireras
  oavsett om plantan växer. Kolet som vattnet räcker till är `Tr / pris`.
- Numpy-vägen och kärnan stämmer (markvattnet relativt 6e-16), och
  `soil_water` ingår nu i `--verify-flora-growth`.

**Konsekvens:** rötterna har ingen roll för vattnet längre. Inom en cell
delar alla plantor samma hink, och vattnet tas av bladen. Rötternas fördel
kommer med ett rotdjup, som inte finns.

**Mätt** (`runs/p0285`, två frön, 100 år, mot 0284), år 90–100:

```
                              0284          0285
transpiration, mm             43–44         117–129
markavdunstning, mm           395–409       396–405
till havet, mm                64–78         4–8
produktion g/m²·år            194–198       192–195
ovan jord                     65            68–71
vattenbundna                  0,07          0,11–0,12
rotandel                      0,66–0,67     0,64–0,65
per kvartal (frö 1)           205/173/198/200   253/138/186/202
```

Transpirationen tredubblas, eftersom en näringsbunden planta nu också
transpirerar. Det vattnet togs förut av avrinningen. Produktionen får en
vårtopp (253 i kvartalet efter vårdagjämningen) och en sommarsvacka (138),
som i Wingler & Hennessy. Rotandelen sjunker något, nu när rötterna inte
längre ger vatten.

### Luftfuktighet och vind ur CRU (0284)

*Dynamik, H6 (delvis).*

Penman–Monteith fick två av FAO:s nödlösningar: ångtrycket ur Tmin
(ekv. 48) och vinden 2 m/s. Nu ger två nya parametrar indata per
kalendermånad, med förval ur CRU CL 2.0 för läget (median för 46–50°N,
k 0,45–0,65; New m.fl. 2002):

- `luftfuktighet_manad`, RH 65–86 %, ger `ea = RH/100 · es` (ekv. 19).
- `vind_10m_manad`, 3,0–4,1 m/s på 10 m höjd (New 2002, s. 6), räknas om
  till 2 m med ekv. 47 (× 0,748).

`klimat.et0_dygn` tar `rh_procent` och `u2`. ET₀ blir 849 mm/år mot 865:
den fuktigare luften och den starkare vinden tar nästan ut varandra.
Rökprovet är godkänt. Årsmedlet och amplituden (17 stationer) står kvar,
eftersom en omanpassning ändrar k:s definition för alla anpassningar.

**Mätt** (`runs/p0284`, två frön, 100 år, mot 0283): markavdunstningen föll
från 416–430 till 395–409 mm, och avrinningen till havet steg från 42–56 till
64–78 mm. Floran är oförändrad (194–198 g/m²·år).

### Orografin som absolut gradient (0283)

*Dynamik, H2.*

`rain_oro_gain = 0,6` gav `oro = 1 + 0,6 · z/z_max`, alltså +60 % på världens
högsta punkt oavsett om den låg 53 m eller 3 000 m över havet. Nu är det en
absolut gradient, `nederbord_hojdgradient = 0,038` per 100 m. Dura m.fl.
2024 (`refs/dura-2024.pdf`, s. 2592 och tabell 3 s. 2593) mätte 4,7 % per
100 m på vintern och 2,8 % på sommaren, i medel över 23 massiv i de franska
Alperna. 0,038 är medlet. I f6-256 är skillnaden mellan topp och strand nu
omkring 2 %. Rökprovet är godkänt.

**Mätt** (`runs/p0283`, två frön, 100 år, mot 0282): helheten är oförändrad
inom frönas spridning. Produktionen är 195–198 g/m²·år, och de vattenbundna
är 0,07. Antalet fåror föll från 26–484 till 28–384 celler. Det som ändras
är rummet: fuktgradienten mellan höjd och dal som orografin skapade finns
inte längre. Den gradient som är kvar kommer ur dräneringen.

### Nederbördens årstid ur CRU (0282)

*Dynamik, granskningens H1 (`rapporter/2026-11-30-heuristik-granskning.md`).*

Nederbörden fördubblades per tio grader över årsmedlet (`rain_T_doubling`,
"Clausius–Clapeyron"). Det gav en kvot på 5,4 mellan blötaste och torraste
månad, med toppen i juli, mot CRU:s 2,0 för läget. Clausius–Clapeyron styr
luftens vattenkapacitet, inte nederbördens årstid. CRU CL 2.0 `pre` förklarar
inte profilen ur latitud och kontinentalitet (restfel 0,58 mot 0,36 med
rutans egen harmoniska; `runs/nederbord/anpassa.py`), så årstiden blir
världens egen parameter, som årssumman: `nederbord_manadsandel`, tolv andelar
januari–december med medel 1. Förvalet är medianprofilen för 46–50°N och
k 0,45–0,65 (4 817 rutor): 0,89, 0,80, 0,73, 0,90, 1,15, 1,47, 1,27, 1,10,
0,93, 0,74, 0,99 och 1,05. Andelarna står mitt i sin kalendermånad och
interpoleras linjärt (`World._manadsvarde`). Månadsbasen normeras mot
profilens årsintegral. Rökprovet är godkänt.

**Mätt** (`runs/p0282`, två frön, 100 år från jämviktsstarten, mot 0280), år
90–100:

```
                              0280          0282
produktion g/m²·år            104–125       195–198
ovan jord                     37–45         65–66
stående g/m²                  205–248       379–388
vattenbundna                  0,45–0,51     0,07–0,08
ljusbundna                    0,18–0,19     0,14
bladarealindex                0,36–0,42     0,65–0,66
markavdunstning, mm           483–494       419–431
transpiration, mm             21–25         44–45
till havet, mm                5–9           41–55
markvattnets median, mm       2–17          141–143
```

Med CRU:s profil faller mer av regnet under vinterhalvåret, när
avdunstningsbehovet är litet, och det sparas i marken till våren. Med den
gamla profilen föll det mesta på sommaren och avdunstade. Floran växer med
60–90 %, och vattnet binder bara 7 % av plantorna. Vattendragen kommer
tillbaka. Produktionen per kvartal (frö 1) är 206, 175, 197 och 201 från
vårdagjämningen, så sommaren har fortfarande en svacka.

### Kolförrådet som andel per tick — avvisat (0281)

*Dynamik, byggd och mätt men inte införd. Patchen ligger i
`runs/p281/patch.diff`, och skissen står i `docs/vaxternas-livscykel.md`
10.7.*

**Det som byggdes:**
- Varje planta fick ett kolförråd `flora_storage`, med taket `0,25 · m`
  (Gallagher m.fl. 2015; BASGRA mätte 0,15 g/g).
- Kolinkomsten gick in i förrådet. Det som inte rymdes togs aldrig upp och
  kostade inget vatten.
- Inbyggnaden blev `f(T) · min(S, näring, rum)`, med Peacocks kurva
  `f(T) = (−2,16 + 3,19 e^(0,14 T))/32,2`, klämd till [0, 1].
- Båda vägarna byggdes, och numpy-vägen och kärnan skilde sig med 4e-16.

**Mätt** (`runs/p281`, två frön, 100 år från jämviktsstarten, mot 0280), år
90–100:

```
                              0280          0281
produktion g/m²·år            105–125       99–119
vattenbundna                  0,45–0,51     0,54–0,59
ljusbundna                    0,18–0,19     0,14–0,15
per kvartal (Q1 = vår)        120/109/135/136   135/106/110/125   (frö 1)
```

Årstiden per månad (ett frö, år 30–40, `arstid_s1.jsonl`): lägst 20
december–20 januari (4,6 g/m²·mån), toppen 20 februari–20 april (19,3 och
15,6) vid 2–8 °C, sommaren låg (8,4). Förrådet låg på 0,17–0,21 av massan,
högst på vintern.

**Varför formen avvisas:** `f(T)` tar en andel av lager (förrådet och
näringsreserven) per tick, inte en andel av en takt. Vid 2 °C är f 0,06, men
6 % av ett fullt vinterförråd per dygn räcker till en vårtopp i februari.
Utfallet beror dessutom på `dt`, samma felklass som vattenuttaget per tick
hade före 0250. Granskningen (`rapporter/2026-11-30-heuristik-granskning.md`)
kom till samma slutsats. Förrådet byggs om med en egen takt efter
respirationen (H13).

### Temperaturens eftersläpning ur CRU (0280)

*Dynamik, punkt 3 i ordningen före M1 (`TODO.md` §1).*

`klimat.faseftersläpning` var ansatt till 2,0 månader vid kusten och 1,0 i
inlandet. CRU CL 2.0 `tmp` (410 213 landrutor, 15–70°, viktade efter area,
fasen ur en harmonisk anpassning; `runs/tfas/anpassa.py`) ger något annat:
eftersläpningen är 0,83–0,96 månader i alla k-band, och kontinentaliteten
förklarar ingenting (R² 0,00). Latituden förklarar en fjärdedel. Den nya formen
är `lag = L0 + L1 k + L2 p + L3 k p`, med p = |φ|/100, och funktionen tar nu
latituden. Restfelet är 0,28 månader, mot 0,62 för den gamla formen, som låg
0,47 månader för sent i medel. Vid 48° och k 0,55 blir eftersläpningen 1,01
mot CRU:s 0,97 (förut 1,45).

Årsmedlet kontrollerades samtidigt. Vid havsnivå ger CRU 10,5 °C mot
modellens 10,9 för läget, så det står kvar. Skillnaden mot de 7,4 °C som
nämndes vid 0278 var bergsrutornas höjd. Amplituden stämmer (12,1 mot 12,2).

Rökprovet är godkänt.

**Mätt** (`runs/p280`, två frön, 100 år från jämviktsstarten, mot 0279),
år 90–100:

```
                              0279          0280
produktion g/m²·år            140–161       105–125
ovan jord                     49–57         38–45
stående g/m²                  275–314       205–248
vattenbundna                  0,33–0,41     0,45–0,51
ljusbundna                    0,17–0,19     0,18–0,19
transpiration, mm             28–33         21–25
avdunstning från marken, mm   470–478       483–494
```

Floran krymper med en knapp fjärdedel. Värmen kommer nu en halv månad
tidigare och sammanfaller bättre med strålningens topp, så
avdunstningsbehovet är som störst när ljuset är som starkast, och vattnet
binder oftare. Produktionen saknar fortfarande årstid (106–136 per kvartal),
och det är förrådets uppgift (0281).

### Vattnets pris ur avdunstningsbehovet (0279)

*Dynamik, P3 steg 2 andra halvan. P3 är därmed klart.*

Transpirationskvoten var en konstant, 1 176 kg vatten per kg torrsubstans,
omräknad från ett kalibrerat tal. Nu följer den luftens avdunstningsbehov
enligt AquaCrops normaliserade vattenproduktivitet, där biomassan är
`WP* · Σ Tr/ET₀`. Kvoten blir `ET₀ · 1000 / WP*` kg/kg, med
`vattenproduktivitet_g_m2 = 17`, mitten av C3:s 15–20 (FAO 66).

- Priset blir omkring 180–290 kg/kg på sommaren och omkring 35 på vintern.
- `Population._water_per_kg_effective` läser `World.et0_mm_dygn`.
- **Förbehåll:** WP* gäller biomassan ovan jord, men här betalar hela
  plantan med den (rotandelen är ~0,7).

Rökprovet är godkänt och `--verify-flora-growth` utan avvikelse.

**Mätt** (`runs/p279`, två frön, 100 år från jämviktsstarten), år 90–100:

```
                              0275     0277     0278     0279
produktion g/m²·år            87–88    39–45    2–6      140–161
stående g/m²                  150      67–78    4–11     275–314
plantor (tusen)               349–364  361–375  44–105   535–544
vattenbundna                  0,73     0,92–95  0,93     0,33–0,41
ljusbundna                    0,04     0,01     0,05     0,17–0,19
rotandel                      0,70     0,70     0,69     0,65
avdunstning från marken, mm   373      450–459  512–528  470–478 (≈ 90 %)
transpiration, mm             153      62–74    3–9      28–33
avrinning till havet, mm      0        0–0,1    0        8,6–14,7
sjöceller med vatten          2 260    2 220    1 570    1 980–2 070
```

- **Floran är den rikaste hittills.** Produktionen är 1,7 gånger 0275:s, och
  för första gången binder ljuset (17–19 %) nästan lika ofta som vattnet.
- **Rotandelen sjunker** från 0,70 till 0,65. Det är den broms som 6.1
  förutsade när ljuset börjar binda.
- **Avrinningen och sjöarna** kommer tillbaka: 9–15 mm per år når havet.
- **Transpirationen är bara 28–33 mm.** Varje kilo är nu billigt, men den
  bara marken avdunstar fortfarande nästan 90 % av regnet. Bladfångsten är
  omkring en tredjedel (stående ovan jord ~105 g/m²), mot gräsmarkens LAI
  2–4.
- **Produktionen saknar årstid.** Förutsägelsen att den skulle förskjutas
  mot våren höll inte: takten är 140–177 g/m²·år i alla fyra kvartalen.
  Orsaken är att kolets inkomst ur ljuset saknar temperaturgrind (bara
  näringsupptaget grindas), så plantorna bygger på vintern ur lagrad näring.
  Det är den öppna punkten "temperaturgrinden verkar inte på kolet" under
  P6.

### Avdunstningsbehovet ur klimatet (0278)

*Dynamik, P3 steg 2 första halvan.*

Markens och sjöarnas avdunstning drevs av `g(T) · et_max`, alltså
tillväxtens temperaturgrind gånger en konstant omräknad från den enhetslösa
skalan. Nu drivs de av referensavdunstningen ET₀, mm per dygn, ur FAO-56
Penman–Monteith (`klimat.et0_dygn`, ekv. 6–48):

- **Indata:** världens lufttemperatur och dygnsspannet. Spannet är anpassat
  mot CRU CL 2.0 `dtr` på samma sätt som solskenet (`klimat.dygnsspann`;
  restfel 2,0 °C i årsmedlet, R² 0,48; `runs/dtr/anpassa.py`).
- **Ersättningar för saknade mätningar:** ångtrycket tas ur Tmin (ekv. 48)
  och vinden sätts till 2 m/s.
- **Strålningen** kommer ur Ångström med den anpassade solskenskvoten.
- `World.et0_mm_dygn` räknas i `_update_temperature`.
- Den bara marken avdunstar `Kc_max · ET₀ · Kr · (1 − bladtäckning)` med
  `kc_max_mark = 1,20` (ekv. 72).
- Sjöarna avdunstar `1,05 · ET₀` (tabell 12, öppet vatten under 2 m).
- `et_max` och temperaturgrinden i `hydro.soil_pass` är borta.

**Kontroll mot CRU** (`runs/dtr/et0_mot_cru.py`): vid 48° och k 0,55 ger
formeln 736 mm/år med CRU:s temperatur, spann och luftfuktighet, och 779 mm
med ångtrycket ur Tmin (+6 %). Modellens eget klimat ger 865 mm, eftersom
modellens temperatur ligger över CRU-rutornas på hösten (september 19,9 mot
14,0 °C). Det är en egen öppen punkt om temperaturens fas och nivå.

**Mätt** (`runs/p278`, två frön, 100 år från jämviktsstarten), år 90–100, mot
0277:

```
                              0277          0278
avdunstning från marken, mm   450–459       512–528 (97–99 %)
transpiration, mm             62–74         3–9
produktion g/m²·år            39–45         2–6
stående g/m²                  67–78         4–11
plantor (tusen)               361–375       44–105
sjöceller med vatten          2 210–2 230   1 500–1 640
```

Ett mellanläge, som väntat: med ET₀ blir den bara markens potentiella
avdunstning omkring 1 000 mm per år mot 530 mm regn, och floran betalar
fortfarande 1 176 kg vatten per kilo. Den har inte råd att täcka marken.
Priset ur samma ET₀ (180–290 kg/kg) byggs i 0279.

### Regn i skurar (0277)

*Dynamik, P3 steg 1 forts.*

Nederbörden föll som duggregn varje dygn, och då verkar inte ytskiktet i 0276,
eftersom ytan aldrig torkar. Nu regnar det på slumpvisa regndagar med
sannolikheten `regndagar_per_ar / 365,25`, förval 134 (CRU CL 2.0 `rd0`,
dagar med minst 0,1 mm, median för 46–50°N och k 0,45–0,65; p10–p90
101–162). Dagens mängd är dygnets medelmängd delad med regndagsandelen, så
årssumman och årstiden står kvar. Det ger 3–6 mm per regndag och mer på
sommaren, i linje med CRU:s 3,1–5,7 mm. Samma väder gäller i hela världen.
`World._regn_idag` drar ur `World._vader_rng`, vars frö `WP.vader_fro`
Population sätter ur sitt eget, så att populationens slumptal inte rubbas.
Dagarna dras oberoende; regnperioder (en Markovkedja) saknar källa.
Rökprovet är godkänt.

**Mätt** (`runs/p277`, två frön, 100 år från jämviktsstarten), år 90–100, mot
0275 (gammal markavdunstning) och 0276 (ytskikt, duggregn):

```
                              0275        0276        0277
avdunstning från marken, mm   373 (71 %)  505 (92 %)  450–459 (85 %)
transpiration, mm             153         42          62–74
produktion g/m²·år            87–88       27          39–45
stående g/m²                  150         46          67–78
vattenbundna                  0,73        0,99        0,92–0,95
```

- **Skurarna hjälper mot ytskiktet ensamt, men inte förbi den gamla
  formeln.** Ett regn på 3–6 mm stannar i ytskiktet (upp till 19 mm) och
  avdunstar från den bara marken under de följande dagarna. Bara de största
  regnen och vinterns regn når djupare. Med en bladtäckning kring 10 % är det
  fysikaliskt rätt för ett glest bestånd. Den gamla formeln gav mer
  produktion, men den var en kalibrerad förenkling utan källa.
- **Åren skiljer sig** nu. Floran varierar mellan 350 och 520 ton med blöta
  och torra år, och vattendragen kommer tillbaka under blöta år
  (avrinningen till havet är 0–44 mm per år).
- **Floran är gles** eftersom vattnet är dyrt, 1 176 kg/kg mot verkliga
  180–300. Billigare vatten ger mer täckning och mindre bar mark. Det är P3
  steg 2.

### Markavdunstningen ur ytskiktet (0276)

*Dynamik, P3 steg 1 (`TODO.md`).*

`hydro.soil_pass` avdunstade ur hela rotzonen med `g · et_max · s/kapacitet`
och tog 81 % av regnet (geologin 7.1a). Nu följer markavdunstningen FAO-56:s
ytskikt (ekv. 71–74, tabell 19, s. 144):

- `World.ytans_underskott` är ytskiktets uttorkning i mm.
- Regnet väter ytan.
- Avdunstningen sker med full takt till `ytans_rew_mm = 9` och avtar sedan
  linjärt till noll vid `ytans_tew_mm = 19` (lerjord, mitten av intervallen).
- Den sker bara från den bara marken, `1 − World.bladtackning`, där
  `bladtackning` är bladens ljusfångst `1 − exp(−k Λ)`. Floran skriver den
  efter tillväxten (`Population._skriv_bladtackning`, båda vägarna), och
  markpasset läser den nästa tick.

Rökprovet är godkänt, med vattenbalansen 2e-15. Budgetsonden
(`runs/p2-budget/probe_vatten.py`) läser nu `acc` som sextonde argument.

**Mätt** (`runs/p276`, två frön, 100 år från jämviktsstarten, mot `runs/p275`),
år 90–100:

```
                              0275          0276
avdunstning från marken, mm   373 (71 %)    505 (92 %)
transpiration, mm             153           42
produktion g/m²·år            87–88         27
stående g/m²                  150–151       45–46
vattenbundna                  0,73          0,99
fåror                         0             0
```

**Sämre, och av ett förutsett skäl.** Nederbörden faller som duggregn varje
dygn (551 mm jämnt fördelat, 1,5 mm per dag). Ytskiktet väts då varje dag och
avdunstar med full takt från den nästan helt bara marken (fångsten ~10 %). Den
gamla formeln dämpade med markens fuktkvot. FAO:s ytskikt verkar genom att ytan
torkar mellan regnen, och det kräver regn i skurar: 134 regndagar per år för
läget (CRU `rd0`). Det byggs i 0277. Hjälper det inte tas 0276 tillbaka.

### Vattnet i millimeter (0275)

*Dynamik, P2 i `TODO.md`. Skissen och mätningen står i
`docs/geologin-och-vattnet.md` 7.1a–b.*

Vattnet saknade enhet. Markvattnet, nederbörden, avdunstningen och sjöarnas
magasin räknas nu i mm vattenpelare. Terrängen, sjöarnas nivåer och
djupfältet `water` står kvar i längdenheten 10 m.

- **`nederbord_mm_ar = 551`** (CRU-normalen för läget) ersätter
  `rain_base`. Månadsbasen räknas ur temperaturprofilen och landets orografi
  (`World._berakna_rain_bas_mm`).
- **`soil_capacity = 150` mm**, som är TAW enligt FAO-56 ekv. 82 med tabell 19
  och 22. Den var 59 mm i skalan ur nederbörden, så det är den enda nivå som
  flyttas med avsikt.
- **`et_max` och `reinfiltration_max`** räknas om med skalan 98 mm per enhet.
  `channel_k` räknas om med 98^−0,4, så att fårornas djup står still. De är
  märkta som omräknade och ersätts i P3.
- **Sjöarnas `lake_cap` och `lake_vol`** räknas om till mm · celler med
  `MM_PER_LANGDENHET = 10 000` när världen skapas. Magasinet och nivåerna
  följer.
- **`transpirationskvot = 1 176` kg/kg** ersätter `water_per_kg`. Det är samma
  pris i enhet, och kärnan får `kvot / 100` mm per kg.
- **Jämviktsstarten** räknar om markvattnet med `W_mm_per_enhet = 98`
  (`jamvikt_parametrar.yaml`) i väntan på omträningen.

Rökprovet är godkänt, med vattenbalansen 5e-16 och näringsbalansen 3e-11.
`--verify-flora-growth` ger 4e-16.

**Mätt** (`runs/p275`, två frön, 100 år från jämviktsstarten, mot
`runs/p2-budget`), år 90–100:

```
                              före     0275
produktion g/m²·år              58     87–88
stående g/m²                    94     150–151
plantor (tusen)                406     349–364
vattenbundna                  0,93     0,73
ljusbundna                    0,01     0,04
avdunstning från marken, mm    434     373 (81 → 71 % av regnet)
transpiration, mm               95     153 (18 → 29 %)
avrinning till havet, mm       2,3     0
fåror (celler)                 302     0
```

Kapaciteten buffrar regnet mellan skurarna, och floran växer med hälften. Men
marken mättas nästan aldrig, och vattendragen försvann. Det beror på att
markavdunstningen tar ur hela rotzonen med full takt, och det rättas i P3.
Sjöarna står fullare som en transient: deras volymer i verkliga mm töms
mycket långsamt. Jämviktsstarten klämmer (markvattnet utan växter ligger över
träningens intervall), så starten är ungefärlig.

### Loggarnas takt utan glidning (0274)

`BaseObserver.allow` (`simlog/base.py`) schemalade nästa post från den tid
posten faktiskt skrevs: `_next_t = t + every_s`. En post kan bara skrivas på ett
helt tick, så avrundningen lades på varje intervall. En månad är 30,44 tick
men blev alltid 31, och tre månader är 91,31 men blev 92. Posterna gled därför
mot årstiden, 0,0227 månader per post vid tre månaders takt. Det gav två
artefakter som syntes i november:

- årsfönster med elva världsposter i stället för tolv, alltså dippar på 8 %
  vart fjärde–femte år i årssummor (rättat i analysen i fa07703);
- en svävning med 33 års period, `3 / 0,0227 · 3` månader, i de bundna
  andelarna, som är ögonblicksbilder med stark årstid
  (`rapporter/2026-11-30-floran-500-ar.md`).

Nu flyttas `_next_t` fram med steget tills det passerat `t`, så att schemat
ligger fast och intervallen växlar mellan närmaste hela tick. Det gäller alla
observatörer med `every_s` (världs- och poploggen).

**Bitprov:** `liten6`, 400 tick, frö 1, med världslogg varje månad och poplogg.
Konsolen är identisk, så banan är orörd. Världsloggen får 14 poster i stället
för 13, med intervallen 0,9856 och 1,0185 månader (medel 0,998), mot förut
alltid 1,0185. Loggar skrivna före 0274 har glidningen; årssummor ur dem ska
delas med fönstrets verkliga tid.

### Florans utfall live (0273)

`live_world_plot.py` fungerar fortfarande, men läser en fil i taget, har
tiden i månader och saknar produktionen, bindningen och strukturandelen som
absolut tal. Den fria näringen räknas över hela världen och dominerar
näringspanelen. Det nya `live_flora_plot.py` följer en eller flera
världsloggar och läser bara de rader som tillkommit. Det visar sex paneler
med en färg per körning: stående massa (log), produktion (skuggans integral
delad med den verkliga tiden, glidande ett år), strukturandel och rotandel,
plantor (log), kväve på land totalt och fritt, och andelen vatten- och
ljusbundna (glidande ett år, eftersom samplingen var tredje månad annars ger
svävningar med årstiden). `--save` ritar en bild utan fönster. Ytan tas ur
`--land-celler` (förval f6-256).

    python live_flora_plot.py runs/p500/*.world.jsonl

### Starten ur modellen för jämvikten (0272)

*Dynamik i starten, steg 3 av P1 i `TODO.md` (`docs/vaxternas-livscykel.md`
10.4).*

`flora.sadd: jamvikt` ersätter sådden till näringen tar slut med en start ur
modellen för jämvikten. `jamvikt.skatta` räknar väntevärdena per cell ur
drivarna och de anpassade parametrarna i den nya, spårade filen
`jamvikt_parametrar.yaml`: massa `a · (W − w_c)^b`, plantor, fri näring och
förna mot markvattnet utan växter `W`, med ursprung och träningens
intervall. `Population._seed_flora_jamvikt` drar ett Poisson-antal plantor
per landcell, med massor ur den uppmätta storleksfördelningen (51 kvantiler;
en lognormal med samma spridning gav 25 % för lite efter klämningen),
klämda vid vuxenmassan. Cellen får också förna och fri näring. Egenskaperna
dras som vid vanlig sådd. Startläget bokförs som vid all start. Ny scenariofil
`f6-256-utan-fauna-jamvikt.yaml`. Utanför träningens `W` klämmer skattningen
och varnar. `liten6` (`W` 0,24) ligger helt utanför. Rökprovet med
`liten6` och vanlig sådd är godkänt, och en kopia av `liten6` med
`sadd: jamvikt` driver 4e-15 i näringsbalansen.

**Mätt** (`runs/p272`, fem frön, 300 månader, `drift.py`, mot `runs/p271/trana`
med samma dynamik och gammal sådd):

```
avvikelse från den gamla jämvikten, månad 0–100   start ur skattningen   gammal sådd
stående massa                                           49 %                 165 %
produktion                                              47 %                  69 %
kväve totalt                                            10 %                  12 %
fri näring                                               8 %                  45 %
antal plantor                                           24 %                 480 %
```

Starten är 403 000 kg i 218 000 plantor (3,7 miljoner förut), uppstarten tar
14 s (130), och körningen går på 58 ms per tick (217).

**Men körningen hamnar inte i den gamla jämvikten.** Massan faller från 64 till
33 g/m² på fem år och stiger sedan till 76 vid år 22. Produktionen slutar på 50
g/m² och år (38), med 344 000 plantor (204 000), strukturandel 0,58 (0,69) och
fri näring 9,7 g/m² (18). Den gamla jämvikten var formad av startens
transient: den överfulla såddens avdöing valde seg vävnad, och en lugn start
behåller den snabba. Raset i början har samma orsak: jämviktens massa men
startens egenskaper. Efter 25 år driver körningen fortfarande.

**Följder (TODO.md P1):** modellen måste skatta egenskaperna också;
träningsdatan ska komma från körningar som startat ur skattningen; och
historieberoendet ska mätas (ny öppen punkt).

### Instrument för jämvikten (0271)

*Instrument, steg 1 av P1 i `TODO.md` (`docs/vaxternas-livscykel.md` 10.4).*

Startläget ska räknas fram av en modell för jämvikten med några få
parametrar, gemensamma för alla celler och världar, som lärs ur tidigare
körningars utfall. Den här patchen sparar träningsdatan. `jamvikt.py`:

- `drivare(world)` räknar ur världen innan den körs: PAR per år
  (`klimat.par_dygn`), höjd, lutning, uppströmsarea, hav och sjö, orografi,
  temperaturens höjdavdrag, kvävets tillförsel per cell och år (vittringen
  med sin vikt och kvävet ur luften), och **markvattnet utan växter**.
  Det sista är ett årsmedel efter 24 månader av bara temperatur- och
  vattenpassen i en ny värld, byggd ur samma `WorldParams`. En kopia går
  inte, eftersom världen bär krokar in i populationen. Terrängen har sitt
  eget seedade slumptal och blir densamma.
- `JamviktsLogg` samlar vid varje månadsskifte i ett slutfönster, förval 12
  månader, cellernas massa, antal plantor, rotmassa, bladarea, strukturens
  massa, kväve i floran, förna och dess struktur, fri näring och markvatten,
  och sparar tidsmedlen med drivarna och metadata (scenario, frö, tick,
  fönster, git-version). Plantornas medianmassa per cell tas ur det sista
  provet.
- `run_headless.py --jamvikt-ut FIL [--jamvikt-fonster 12]`.

Utfallet är träningsdata och aldrig ett startvärde.

**Bitprov:** `liten6`, 400 tick, frö 1, med och utan `--jamvikt-ut`, med pop-
och världslogg. Konsolen och båda loggarna är identiska. Den extra världen och
dess vatteninlopp kostar omkring 12 s i `liten6`.

### Vattnet begränsar kolet (0270)

*Dynamik, steg 1 i `docs/vaxternas-livscykel.md` 10.6.*

Selektionsmätningen efter 0269 visade att rotandelen inte var under
selektion, eftersom vattnet bara begränsade kroppens tillväxt medan fröna
betalades ur ljusets kol och näringsupptaget. Nu begränsar vattnet kolets
inkomst: `A = min(ljus, w_avail / water_per_kg)`. A går till kolpoolen och
kroppen, och vattnet för allt kol som används (fröets och vävnadens) dras ur
marken. Koden för vad som binder blir vatten när vattnet satte A. I
numpy-vägen räknas vattnets tillgång nu före kolet. `--verify-flora-growth
200` på `liten6` ger högst 1,6e-15 relativt i kolpoolen, där
transpirationens summa har en annan ordning, och 8e-16 i övrigt. Rökprovet
är godkänt med drift 1e-11.

**Selektionen** (`runs/selektion/probe_selektion.py` på frö 1, månad
288–300, 219 000 plantor, 52 000 etableringar; β för överlevnad plus
rekryter):

```
                 rotandel (0269 → 0270)   strukturandel   fortplantning
alla               0,008 → 0,037             −0,051          0,076
torrast            0,001 → 0,028             −0,076          0,099
mitten             0,004 → 0,044             −0,064          0,071
blötast            0,008 → 0,011             +0,047          0,008
```

Rotandelen väljs positivt i alla kvintiler. Via rekryteringen ensam är
gradienten 0,161 (0,046 förut), störst i den blötaste kvintilen. Rötterna
tar upp näring också, så delningen för dem är inte ren. Strukturandelen byter
tecken längs gradienten, och det är modellens första splittrande selektion.

**Floran, `f6-256-utan-fauna`, fem frön, 300 månader (`runs/p270/ny` mot
`runs/p269/ny`), månad 240–300:** produktionen 62 → 38 g/m² och år, stående
massa 122 → 79 g/m², plantor 335 → 206 tusen, vattenbundna 0,65 → 0,83,
ljusbundna 0,10 → 0,03, fri näring 87 000 → 96 000 kg. Samma vatten ska nu
räcka till både fröets kol och vävnaden. Produktionen saknar fortfarande
årstid.

**Med fauna (`runs/p270-fauna`, stoppad efter 60 minuter):** frö 5 dör ut vid
månad 32. Frö 1–4 boomar till 6 494, 8 197, 4 546 och 8 196 djur, och frö 2
och 4 når taket `max_antal`. Vid stoppet hade de 4 319, 4 565, 2 417 och
8 193 djur, vid månad 124, 62, 127 och 73. Körningarna stoppades eftersom en
körning vid taket mäter taket och inte regleringen (ny öppen punkt).

### Kvävet ur luften (0269)

*Dynamik. Underlaget och skissen står i `docs/geologin-och-vattnet.md` 7.9;
användarens beslut 29 november: alternativ B, med jämvikten som
startförråd.*

Kvävets enda källa var vittringen, 0,027 g/m² och år. Kväve vittrar inte. Nu
lägger `World.nutrient_input_pass` dessutom `WorldParams.kvave_ur_luften =
0,3` g N per m² och år som löst näring på varje cell som inte är hav. Talet
är fixeringen i tempererad gräsmark, 0,23–0,31 och mest icke-symbiotisk
(Cleveland m.fl. 1999, tabell 5b), plus förindustriellt nedfall på 0,05–0,10
(Galloway m.fl. 2004, s. 172). Tillförseln bokförs i
`_nutrient_added_total`, så näringsbalansen håller (drift 1e-11 i
rökprovet). `Scenario.jamviktsfaktor` skalar `nutrient_init` och
`detritus_init` med den totala tillförseln delad med vittringen: 11,9 för
f6-256. Antagandet att jämvikten är linjär i tillförseln är detsamma som
bördigheten redan gör.

**Mätt, `f6-256-utan-fauna`, fem frön, 300 månader (`runs/p269`,
`kvave_bana.py`, `jamfor_flora.py` mot `runs/p268/ny`):**

```
månad   N g/m²   stående g/m²   produktion g/m²·år   vattenbundna   ljusbundna
   1     23,5        714              114                0,84          0,00
  24     16,6        275               98                0,90          0,00
  97     19,2        141               89                0,69          0,00
 201     21,3        120               63                0,56          0,24
 251     20,5        117               64                0,46          0,28
```

Månad 240–300, medel över fem frön (fröna skiljer sig mindre än 1 %):
produktionen 25 → 62 g/m² och år, stående massa 47 → 122 g/m², plantor 255
→ 335 tusen, fri näring 800 → 87 000 kg, kväve i floran 3 000 → 7 150 kg,
vattenbundna 0,27 → 0,65 och ljusbundna 0,06 → 0,10 (i medel över fönstret).

- **Startförrådet låg inte i jämvikt.** Sådden lade ut 714 g/m², och massan
  föll till 120 på 200 månader. Linjäriteten bryts när vattnet tar över.
- **Vattnet är den nya gränsen**, som 7.9 förutsade. `water_per_kg` är
  kalibrerad mot det ljustak som föll i 0267 och saknar enhet.
- **Kvävet samlas löst.** 17 g/m² ligger fritt i marken, och förlusten
  (3 200 kg/år) är dubbelt så stor som tillförseln (1 700), så förrådet
  sjunker långsamt. En verklig mark håller den mineraliska poolen liten genom
  mikroberna och humusen. Det är nästa steg för kvävet (7.9 A).
- **Produktionen har ingen årstid.** Den är högst kring vårdagjämningen och
  vintern och lägst på sommaren, som en vattengräns ger.
- **Kostnaden:** sådden gav 3,7 miljoner plantor och 0,68 s per tick på ledig
  maskin under starten. Vid jämvikt fanns 335 000 plantor. Se
  `docs/vaxternas-livscykel.md` 10.4.

**Med fauna, `f6-256`, fem frön, 150 månader (`runs/p269-fauna` mot
`p268-fauna`):** frö 1, 2 och 5 dör ut vid månad 61, 84 och 62, och
grundarna hinner bara få 18–35 ungar. Förut dog bara frö 5 ut. Frö 3 och 4
boomar till taket `max_antal` 8 192 (förut 854 och 3 008) och har 2 462 och
4 070 djur kvar vid månad 150. De två körningarna tog 1,5 och 2,7 s per tick.
Varför grundarna dör i tre frön är inte undersökt. Florans fall från 714 till
275 g/m² under de första två åren är en kandidat.

### Bladytan ur Wright (0268)

*Dynamik, steg 6.4 i `docs/vaxternas-livscykel.md` 10.2.*

`leaf_area_per_kg` sänks från 20 till 2,2 cellareor per B_K, alltså från 182
till 20 m² per kg blad. Det nya värdet är LMA kring 50 g/m² för örter, inom
Wrights spektrum på 0,7–70 m²/kg (Wright m.fl. 2004). Det gamla värdet var
kalibrerat så att en groddplanta skulle hinna växa snabbare än sitt förnafall
mot det gamla ljustaket (0061). Det taket föll i 0267. Skuggans "Wright-fält"
är nu detsamma som modellens.

**Mätt, `f6-256-utan-fauna`, fem frön, 300 månader (`runs/p268` mot
`runs/p267/ny`), månad 240–300:**

```
                         0267            0268
ljusfångst             0,295–0,296  →  0,050–0,051
ljusbundna plantor     0,00         →  0,05–0,06
vattenbundna           0,28–0,29    →  0,26–0,27
produktion g/m²·år     24,9–25,3    →  24,9–25,1
stående g/m²           47,1–48,8    →  46,8–47,5
plantor (tusen)          258–264    →    253–257
strukturandel          0,663–0,675  →  0,660–0,667
```

Under de första 36 månaderna är utfallet detsamma inom 0,5 %. Groddplantans
problem, som det gamla talet löste, kommer alltså inte tillbaka: med ljuset
ur instrålningen räcker en verklig bladyta. Produktionen är orörd, eftersom
näringen fortfarande binder. Produktionen har ingen årstid.

**Med fauna (`runs/p268-fauna` mot `p267-fauna`, fem frön, 150 månader):**
frö 1 överlever nu, med en topp på 196 djur vid månad 138 och 162 kvar vid
månad 150; förut dog det ut vid månad 73. Frö 5 dör ut som förut (månad
41). Frö 2–4 boomar till 489, 854 och 3 008 djur (mot 1 963, 489 och 1 694),
och vid månad 150 finns 208, 46 och 42 kvar. Variationen mellan fröna är
större än signalen.

### Ljuset ur instrålningen (0267)

*Dynamik, steg 6.3 i `docs/vaxternas-livscykel.md` 10.2.*

Cellens ljusinkomst var `light_input · dt · min(1, Σ blad · skugga)`, ett tak
på 1,5 kg vävnad per cell och månad som var konstant över året och
kalibrerat mot jämvikten. Nu följer den Monteiths samband:
`I_full · (1 − exp(−k Λ))`, där `I_full = ε · PAR · dygn · 100 m² / 1000`.
Fångsten delas efter blad gånger skugga, som förut. PAR kommer ur
`klimat.par_dygn` (0266). ε = 2,4 g torrsubstans per MJ absorberad PAR ur
Ruimy m.fl. 1995, tabell 2.2 (användarens beslut). Modellens kg vävnad läses
som torrsubstans. `WorldParams.light_input` ersätts av
`light_use_efficiency`. Båda vägarna är ändrade: numpy äger semantiken, och
`--verify-flora-growth 200` på `liten6` ger högst 4e-16 relativt.

**Mätt, `f6-256-utan-fauna`, fem frön, 300 månader med dygnstick
(`runs/p267`, `jamfor_flora.py`). Referensen är ren 0266 i en egen worktree.
Månad 240–300, intervallet över fröna:**

```
                         0266          0267
produktion g/m²·år     24,5–24,8  →  24,9–25,3
stående g/m²           45,7–47,0  →  47,1–48,8
plantor (tusen)          236–243  →    258–264
ljusbundna plantor     0,17–0,18  →  0,00
vattenbundna           0,21–0,22  →  0,28–0,29
fri näring kg          1 070–1 096 → 749–836
strukturandel          0,658–0,666 → 0,663–0,675
ljusfångst             0,30       →  0,30
```

Ljuset binder inte längre någon planta, inte heller på vintern. Näringen och
vattnet håller floran, och utslaget i produktion och massa är några procent,
som 10.2a förutsade. Produktionen har fortfarande ingen årstid (2,6 g/m² per
månad kring vårdagjämningen och 1,9 vid midsommar), eftersom inget som binder
följer solen.

**Med fauna, `f6-256`, fem frön, 150 månader (`runs/p267-fauna` mot `p263`):**
samma mönster som förut. Frö 1 och 5 dör ut tidigt (månad 73 och 45, mot 53
och 60). Frö 2–4 boomar till 1 963, 489 och 1 694 djur (mot 2 527, 508 och
2 324), och vid månad 150 finns 51, 39 och 1 638 kvar (mot 1, 85 och 14).
Skillnaderna ryms i den variation som boom och krasch ger.

**Förbehåll:** `water_per_kg` kalibrerades så att vatten och ljus skulle binda
jämförbart (10.2 punkt 4). Med ljuset borta som gräns binder vattnet fler
plantor, och kalibreringen gäller inte längre. `ESTABLISH_CROWD` och
förnafallets takt är orörda.

### Solskenskvoten och PAR ur läget (0266)

*Instrument inför steg 6.3. Mätningen bakom står i
`docs/vaxternas-livscykel.md` 10.2c och i `runs/solsken`.*

`klimat.solskenskvot(latitud, kontinentalitet, t)` ger `n/N` ur läget och
årstiden: `m + A cos(ωt) + B sin(ωt)`, med t räknat från den lokala
vårdagjämningen. Årsmedlet `m` har samma form som temperaturens, och `A` och
`B` har sex termer i `|φ|/100` och `k`. Talen är anpassade mot CRU CL 2.0
(New m.fl. 2002) och utmärkta som sådana, på samma sätt som temperaturen.
`klimat.par_dygn` ger PAR vid marken: `PAR_ANDEL · Rs`, med
`PAR_ANDEL = 0,433` ur Moreno-Cuenca m.fl. 2025 och `Rs` ur Ångström
(0265). Skuggan i `Population._skugga_monteith` läser `par_dygn`.
Antagandena om PAR-andelen 0,48 och solskenskvoten 0,40 utgår.

Profilen vid 48° och k 0,55 går från 0,37 i januari till 0,60 i juni–juli
(observerat 0,22–0,61). PAR blir 2 043 MJ/m² och år.

**Bitprov:** `liten6`, 400 tick, frö 1, ren HEAD mot arbetsträdet. Poploggen
är identisk, och världsposterna är identiska utom skuggfälten. PAR över
intervallet ändras från 359 till 403 MJ/m². Konsolen skiljer bara i två
radnummer i diagnostiken.

### Monteiths inkomst i skugga (0265)

*Instrument, steg 6.2 i `docs/vaxternas-livscykel.md` 10.2.*

`klimat.py` får instrålningen: `extraterrestrisk_stralning` (FAO-56 ekv. 21–25,
`refs/allen-1998.pdf`, s. 46) ur latitud och modelltid, med t = 0 som
vårdagjämning, och `globalstralning` med Ångström (ekv. 35, 0,25 och 0,50).
Solkonstanten och Ångströms tal har källa; axellutningen fanns redan.
Kontroll vid 48°: 9 187 MJ/m² och år, 41,9 MJ/m² per dygn vid
sommarsolståndet och 8,6 vid vintersolståndet, samma som räkningen i 10.2a.

`Population._skugga_monteith` anropas efter tillväxten på båda vägarna och
integrerar, sedan förra världsposten, den infallande PAR per m² och den
absorberade PAR över alla celler, `PAR · (1 − exp(−k Λ)) · 100 m²`, med
ljuspassets `Λ` (modellens bladyta) och med `Λ · 20 / 182` (Wrights).
Dessutom integreras florans tillväxt, så att produktionen inte längre är ett
stickprov per tick. Fälten `skugga_tid_man`, `skugga_produktion_kg`,
`skugga_par_MJ_m2`, `skugga_apar_modell_MJ` och `skugga_apar_wright_MJ`
nollställs när posten skrivs. Inkomsten enligt Monteith blir ε gånger den
absorberade PAR, så ε kan sättas i efterhand när källan finns.

Skuggans tre antaganden står vid metoden och styr ingenting: PAR-andelen
0,48 (McCree 1972, saknas), solskenskvoten 0,40 för hela världen (hör till
klimatet) och Wrights 20 m²/kg.

**Bitprov:** `liten6`, 400 tick, frö 1, ren HEAD mot arbetsträdet med pop-
och världslogg. Poploggen och varje världspost är identiska utom de nya
fälten. Konsolen skiljer bara i två radnummer i diagnostiken, `population.py:5213 → 5275`,
eftersom koden flyttats. Numpy- och numba-vägen ger samma skuggvärden på
fyra decimaler (`liten6`, 120 tick).

### Mätning 6.1: florans inkomst och instrålningen

*Utan kodändring. Ur `runs/flora-utan-fauna` och `runs/flora-bindning`; full
redovisning i `docs/vaxternas-livscykel.md` 10.2a.*

Floran producerar omkring 28 g/m² och år (23 i kropp, 5 i frö) under ett
ljustak på 180. Scurlocks gräsmarker ligger på 69–1 072 ovan jord. Näringen
binder 63 % av plantorna, och tillgången i marken binder snarare än rötternas
förmåga. Kväveförrådet på land är 1,35 g/m² (0,19 fritt, 0,54 i floran, 0,62 i
förnan). En verklig gräsmark har hundratals g/m² organiskt kväve i marken;
det talet saknar källa i `refs/`. PAR vid 48° ur astronomin (FAO-56) blir
1 900–2 100 MJ/m² och år, och 10.2:s uppgift om 900 var fel med en faktor två.

Slutsatsen för steg 6: ljuset ur instrålningen och Wrights bladyta gör
geometrin rätt men höjer inte produktionen, eftersom ljuset inte binder.
Förutsägelsen att den stående massan stiger förutsatte motsatsen.

**Förbehåll:** körningen gick med `dt = 0,02`, före dygnsticket. Produktionen
är stickprov av tillväxten per tick, en post varannan månad, och ingen
integral. Bindningen kommer från en annan körning (`flora-bindning`, månad
288–300).

### Stillbilder från en vald plats (0264)

*Ett mätinstrument: ser floran ut som en flora?*

`platsbild.py` kör ett scenario, sparar underlaget — terräng, vatten,
markfukt, förna, plantorna en och en, djuren — och ritar stillbilder ur det
från valfri kamera: cell, ögonhöjd, riktning, lutning. Underlaget sparas för
sig så att samma tillstånd kan fotograferas från flera håll utan omkörning.
Modellens storheter ritas som de är; det modellen saknar (höjd i meter,
kronans bas, plats inom cellen) ritas efter uttalade konventioner som står i
bildtexten och i `docs/bilden.md` avsnitt 2–3. Täckningen är ljuspassets egen,
`1 − exp(−k Λ)`, och `--sla-m2` ritar samma tillstånd med en annan specifik
bladarea.

Det här är en fristående stillbild och inte viewern. Ett perspektiv i viewern
kräver nytt protokoll och ritning i realtid, och det väntar tills bilden visat
vad den mäter (användarens beslut 28 november).

**Mätt, `f6-256` frö 1, 4 566 tick (månad 150, mitt på året), utan djur — de
dog ut kring tick 3 000 i det här fröet:**

- 196 000 plantor, median 3 per landcell (p90 7), median stående massa 23
  g/m² (p90 135). Plantan väger median 0,26 kg, p90 2,6; strukturandelen
  p10–p90 0,51–0,78, så nio av tio ritas som buskar.
- **Uppifrån (80 m)** ser landet ut som ett glest buskland eller en torr
  savann: spridda kronor över bar jord. Ingen sluten grässvål någonstans.
- **Från marken** står kronor på 2–6 m och upp till tio meter breda: en
  planta på 37 kg tar ensam 95 % av sin cell. Med modellens 182 m²/kg blir
  kronorna platta och breda.
- **Med Wrights 20 m²/kg** på samma tillstånd sjunker täckningen kring
  kameran från 0,26–0,33 till 0,03–0,04, och plantorna blir smala pelare i
  bar jord. Det är inte steg 6:s jämvikt, eftersom massan står kvar på dagens
  låga nivå. Det visar bara att bladytan i dag är det som får landet att se
  bevuxet ut.

**Förbehåll:** inget djupbuffert, så målarordningen kan fela vid branta
kanter; plantor vars krona omsluter ögat utelämnas och räknas i bildtexten.
Höjden ur Niklas gör varje planta högre än ett djur når, i enlighet med
mätningen 4476988.

**Verifiering:** rökprovet godkänt. Inget i simuleringen är ändrat, så
banan är densamma; instrumentet läser bara `Population` efter sista ticken.

### Aptiten ur tarmen (0263)

*Dynamikändring, steg 5 i `docs/vaxternas-livscykel.md` 10.1. Underlag
`runs/p263`, fem frön, `f6-256`, 150 månader, mot `runs/p262`. Samma diff
som försök 0260 (`runs/p260/0260-forsok.diff`), nu med bladen som föda.*

`onskat_intag_kg` är det minsta av tarmens genomflöde,
`G · dygnet / (τ · (1 − aD/2))` (Müller m.fl. 2013), och energibehovet.
`eat_rate` (90 kg/mån, massfri) utgår.

**Proben** (`f6-256`, de första 90 tickarna): smältbarheten är 0,66 i median
(0,51–0,74), och underhållet i rå föda är 1,3 gånger tarmens tak med
`E_labile`, omkring 0,8 med rätt energitäthet. Före bladen var kvoten 3–5.

```
            antal (medianmassa kg) vid månad                       topp
            12          30          60           90          120         149
p263 frö 1  16 (0,38)   14 (0,18)    0                                    80
p263 frö 2  26 (0,21)   28 (0,10)  153 (0,34) 2 440 (0,09) 210 (0,01)   1  2 527
p263 frö 3  25 (0,41)   52 (0,34)   84 (0,47)   394 (0,22) 180 (0,39)  85    508
p263 frö 4  20 (0,57)   87 (0,45) 1 165 (0,22)  268 (0,24)  44 (0,18)  14  2 324
p263 frö 5  11 (0,35)   11 (0,51)    0                                    80
```

**Utfall:**
- Aptiten är 3,2–6,0 % av kroppen per dygn (p50 27–76 g). Tarmen binder i
  57–99 % av djurtickarna, mest under boomen.
- I frö 1 och 5 dör grundarna ut före månad 60 utan att populationen kommit
  igång. Det är grundarflaskhalsen: startdjuren har 6 % reserv (öppen rad,
  L6), och med ett tak på intaget kan de inte äta ikapp.
- Frö 2–4 boomar till 508–2 527 djur och kraschar. Vid månad 150 lever 1,
  85 och 14 djur.
- Dvärgningen står kvar under boomen: medianen 0,01 kg i frö 2 vid månad
  120.

Mot 0262 (fyra frön av fem levande, 157–637 djur) är faunan sämre på att
bestå. Taket på intaget reglerar alltså inte boomen. Det gör djuren sårbara i
början och lämnar kraschen som den var. Kraschen är scramble
(`docs/design-regleringen.md` §1): när floran är nedbetad svälter alla
samtidigt, och en realistisk aptit ändrar inte det.

**Behålls ändå**, eftersom aptiten nu har mekanism och källa. Före 0263 åt
djuren 25–35 % av kroppen per dygn, vilket ingen tarm medger. Tidssteget
(0262 i byggplanen, nu flyttad) och målet och färden ska byggas på den här
aptiten.

### Återväxten går till bladen (0262)

*Dynamikändring. Steg 3b i `docs/vaxternas-livscykel.md` 10.1. Underlag
`runs/p262`, fem frön, `f6-256`, 150 månader, mot `runs/p261`.*

**Ändringen.** Så länge plantan har ett bladunderskott byggs skottets del av
tillväxten som blad: `D` minskar med `(1 − ρ) · dm · s`. Det är den
funktionella jämvikten mellan blad och stam, samma form som rotens återgång
(Brouwer 1963, Bloom m.fl. 1985). Bladen är labila och kostar därför
`(1 − ρ) · s · ΔN` mer näring per kilo, både i reservens gräns för hur mycket
som kan byggas och i det som dras. Det lagrade `D` avrundas uppåt, så att de
bokförda bladen aldrig överstiger det reserven betalat. Numpy-vägen och
kärnan har samma uttryck.

**Ett läckage som rättades före körningen.** Kärnan minskar nu `D` i
tillväxten, efter förnafallet. Skalet läste `D` efter kärnan för att räkna
förnans sammansättning och fick därför med tillväxtens minskning. Förnan blev
för strukturrik, och näringen läckte 1,6 % på 400 tick i `liten6`. Kärnan
lämnar nu ut det underskott förnafallet tog (`dshed_out`). Därefter är driften
6e-10, och `--verify-flora-growth 300` visar ingen strukturell avvikelse.

```
            antal (medianmassa kg) vid månad
            30            60            90            120           149
p261 frö 1   86 (0,42)    322 (0,21)    856 (0,09)    396 (0,12)  1 003 (0,08)
p262 frö 1   53 (0,53)    556 (0,36)    174 (0,36)     63 (0,50)    157 (0,38)
p262 frö 2 1 312 (0,05)   509 (0,04)     50 (0,05)      1             0
p262 frö 3  189 (0,24)    280 (0,44)    163 (0,22)    109 (0,33)    637 (0,17)
p262 frö 4  471 (0,32)    109 (0,30)     19 (0,45)     32 (0,29)    164 (0,34)
p262 frö 5   39 (0,40)     26 (0,53)    104 (0,21)    164 (0,45)    470 (0,15)
florans massa vid slutet: p261 195 000–213 000 kg, p262 152 000–203 000 kg
```

**Utfall:**
- Fyra frön av fem lever vid månad 150.
- Frö 2 boomar tidigt, med 1 312 djur på 0,05 kg vid månad 30, och dör ut
  kring månad 120. Det är samma förlopp som före bladen, och det kommer ur
  dvärgningen.
- I de levande fröna är kropparna 0,15–0,38 kg vid slutet, mot 0,03–0,12 i
  0261, och djuren färre, 157–637 mot 579–1 779.
- Floran står lägre i tre frön. En betad planta växer nu tillbaka som blad,
  alltså som föda, i stället för som stam.

Skillnaden mot 0261 är tydlig i kroppsstorleken och ligger inom bruset i
antalet. Svält dominerar fortfarande som dödsorsak. Aptiten är den gamla.

### Betet tar bladen (0261)

*Dynamikändring. Steg 3a i `docs/vaxternas-livscykel.md` 10.1. Underlag
`runs/p261`, fem frön, `f6-256`, 150 månader, med `--budget-log`, mot
`runs/p259` (0260 är bitidentisk med den); prob `runs/p260-prob/prob.py`.*

**Ändringen.**
- **Betet tar bladen.** Det ätbara i en planta är bladen,
  `max(0, skott · (1 − s) − D)`, minus refugen `meristem · rot`. Stammen äts
  inte. Uttaget ökar bladunderskottet med `uttag · s`.
- **Födan är labil vävnad.** Värdet räknas med strukturandel 0, och
  sammansättningen ur det lagrade `D`, så att näringen som lämnar plantan är
  exakt den djuret får.
- **Förnafallet och döden deponeras med den faktiska sammansättningen**,
  `s + ΔD / förna` respektive `s + D / m`. `D` krymper i proportion till
  förnafallet, i båda vägarna.
- **Näringen i floran räknas** `m · nc(s) − D · ΔN`: i invarianten, i
  världsloggen och i startledgern.
- **Cellens födofält** `flora_cell_mass` blir bladen. Det läses av betet,
  perceptionen och viewern. `flora_cell_structure` utgick, eftersom bladen
  alltid har strukturandel 0.
- Budgeten i skugga läser de åtkomliga bladen.

Återväxten är oförändrad: nytt skott byggs med plantans sammansättning, så
`D` minskar bara med förnafallet (12–120 månaders uppehållstid). Att
återväxten går till bladen först är nästa patch.

**Kontroll:** numpy-vägen mot kärnan, `--verify-flora-growth 200` på `liten6`,
utan strukturell avvikelse, med `flora_leaf_deficit` tillagd bland de jämförda
fälten. Efter 60 tick i `f6-256` har 5 677 plantor `D > 0`, med 63 % av
bladen kvar i median. Näringsdriften är under 3e-8 i alla fem frön. Invarianten
och rökprovet är godkända.

```
            antal (median­massa kg) vid månad
            30            60            90            120           149
p259 frö 1  123 (0,37)     48 (0,21)      1             0             0
p261 frö 1   86 (0,42)    322 (0,21)    856 (0,09)    396 (0,12)  1 003 (0,08)
p261 frö 2  600 (0,15)    806 (0,07)  1 712 (0,03)  1 423 (0,03)  1 779 (0,03)
p261 frö 3  153 (0,31)    183 (0,50)    597 (0,19)    209 (0,34)    743 (0,12)
p261 frö 4   77 (0,38)     90 (0,43)    499 (0,07)    168 (0,21)    579 (0,03)
p261 frö 5   32 (0,28)     41 (0,38)    478 (0,11)    150 (0,35)    669 (0,05)
```

**Alla fem frön lever vid månad 150**, för första gången i serien. I p259
dog alla ut vid månad 93–132. Populationerna svänger med en period kring 30
månader men går inte under.

**Floran klarar betet.** I frö 1 står floran på 175 000–195 000 kg från
månad 65, mot 111 000–164 000 i p259, trots fler djur. En betad planta
behåller stam och rot och lever vidare.

**Födan är bättre.** Smältbarheten är 0,48 i median (p10–p90 0,16–0,74), mot
0,24–0,31 före. Underhållet räknat i rå föda är fortfarande 2,1–2,3 gånger
tarmens tak i median, eller 1,2–1,4 med rätt energitäthet (fälla 9).

**Kropparna krymper.** Medianmassan faller från 0,3–0,5 kg till 0,03–0,12 kg
när populationen växer. Det är skenandet i livshistorien
(`docs/design-regleringen.md` §1), nu i en population som lever. Enligt
`docs/metabolismen.md` beslut 10 byggs ingen motkraft. Om litenheten är
svaret eller en följd av den obegränsade aptiten prövas med tarmens tak.

**Kostnad:** 117–484 ms per tick, mot 43–80, eftersom djuren blir 600–1 800
i stället för att dö ut.

**Förbehåll:** aptiten är fortfarande den gamla, 3–9 % av kroppen per dygn
enligt skuggbudgeten och mer hos svältande. Tarmens tak (försök 0260) är
inte infört.

### Bladen blir ett tillstånd (0260)

*Instrument för floran, bitidentisk bana. Steg 2 i
`docs/vaxternas-livscykel.md` 10.1.*

Plantan får `flora_leaf_deficit`, `D` i kg: hur mycket bladmassa som fattas
mot `skott · (1 − s)`. Representationen är vald så att allt som inte rör betet
förblir rätt utan att röras: sådden, ungarna, krympningarna och döden ger
`D = 0`. Sammansättningen följer exakt:

```
blad             max(0, skott · (1 − s) − D)
labil massa      m · (1 − s) − D
strukturandel    s + D / m
näring           m · nc(s) − D · (N_L − N_S)
```

Ljuspasset läser bladen, `SLA · skott · (1 − s) / B_K − SLA · D / B_K`, i
numpy-vägen och i numba-kärnan. Termen dras av efteråt, så att `D = 0` ger
exakt samma tal. Invarianten `check_leaf_deficit` prövar `0 ≤ D ≤ skott · (1 − s)`.
Numret 0260 bars tidigare av ett tillbakadraget försök (aptiten ur tarmen,
se nedan). Det försöket committades aldrig.

**Bitprov:** ren HEAD (5b99966) mot arbetsträdet. `liten6` 400 tick frö 1:
konsollen identisk utom radnummer. `f6-256` frö 1 600 tick: konsollen och
poploggen identiska. Invariantsviten godkänd.

**Ingen skrivare än.** Betet sätter `D` i 0261. Fältet är skrivet för att den
patchen ska vara en ren dynamikändring.

### Försök: aptiten ur tarmen som dynamik (0260, tillbakadraget)

*Dynamikändring, prövad och tillbakadragen. Underlag `runs/p260`, fem frön,
`f6-256`, 150 månader, mot `runs/p259`; prob `runs/p260-prob/prob.py`. Diffen
ligger i `runs/p260/0260-forsok.diff`.*

**Ändringen.** `onskat_intag_kg` blev det minsta av tarmens genomflöde
(0259:s formel) och energibehovet. `eat_rate` utgick. Allt annat stod kvar,
också den svepta ytan och Hollings tak.

**Utfall:** alla 80 grundare svälter ihjäl inom 1,1 månad i alla fem frön, och
ingen unge föds. Med HEAD lever `liten6` med 21 av 40 vid månad 13, och med
försöket är populationen död före månad 3,3.

**Varför** (proben, `f6-256` och `liten6`, de första 90 tickarna):

```
                              f6-256 tick 0–5   tick 5–30     liten6 tick 30–60
kropp p50                     1,15 kg           0,92 kg       0,41 kg
skenbar smältbarhet aD p50    0,24              0,31          0,38 (p10–p90 0,30–0,47)
underhåll i rå föda / tak p50 5,1               3,6           2,1
```

Underhållet är räknat med `E_labile` (fälla 9) och är därför ~1,7 gånger för
högt. Rättat är kvoten 1,2–3, och tarmen räcker ändå inte. Kontroll vid
0,92 kg:

```
Kleibers BMR                         275 kJ/dygn
modellens förbränning                358 kJ/dygn = 1,30 BMR   (inte överdriven;
                                                              fältmetabolism är 2–3 BMR)
genom tarmen vid aD = 0,30           33 g/dygn -> 158 kJ = 0,57 BMR
genom tarmen vid aD = 0,65           41 g/dygn -> 432 kJ = 1,57 BMR
```

**Slutsatsen:** kostnaderna är inte för höga, och tarmen är inte för liten,
eftersom Müllers tal är uppmätta. Det som skiljer är födans kvalitet. Djuren
äter plantans medel, strukturandel 0,57–0,68, alltså ved, och får ut en
tredjedel. Små växtätare äter blad, skott och örter med smältbarheten
0,6–0,7. Faunan har hittills klarat sig genom att äta 3–17 % av kroppen per
dygn (`runs/bete-och-fart`), vilket bara går med en obegränsad tarm. Det är
det Jarman–Bell-principen säger att ett litet djur inte kan: det måste välja.

**Den saknade mekanismen är troligen urvalet.** Plantans skott är redan delat
i modellen: bladarean följer `skott · (1 − s)` och höjden `skott · s`
(`docs/vaxternas-livscykel.md` 3.6). Ett djur som betar tar bladen först. Det
kräver att bladen blir ett eget tillstånd hos plantan, på samma sätt som
roten, eftersom strukturandelen i dag är en egenskap och inte en
sammansättning som betet kan ändra. Det är florans område, och formen är
användarens beslut. Urval mellan plantor ger lite: strukturandelen varierar
bara 0,65–0,68 mellan p10 och p90.

**0260–0262 i byggplanen är blockerade** tills födans kvalitet har en
mekanism. Betet ur tuggan (0262) begränsar intaget ytterligare och skulle ge
samma svält.

### Aptiten ur tarmen i skugga (0259)

*Instrument, bitidentisk bana. Underlag `runs/p259`, fem frön, `f6-256`,
150 månader, med `--budget-log`; analys `runs/p259/analys.py`.*

Budgeten i skugga (0252) räknar nu också behovet som tarmens genomflöde under
ticken, `G · dygnet / (τ · (1 − aD/2))` med `G = 0,028 · M^0,909` kg och
`τ = 22,8 · M^0,297` h (Müller m.fl. 2013; `docs/metabolismen.md` §3). `aD`
är djurets senast uppmätta assimilerade massa per intagen. Behovet ur tarmen
är det minsta av taket och energibehovet utan munnens tak. Betestiden räknas
med det behovet, i egen cell och vid det mål som väljs om med det.

**Bitprov:** `liten6` 400 tick frö 1, konsollen och budgetloggens tidigare
fält identiska med ren HEAD (9087f93). `f6-256`, fem frön: pop- och
life-loggarna är byte för byte lika med `runs/p258`.

```
                                 mån 0–20       mån 20–60      mån 60–150
behov p50, dagens aptit          246–326 g      376–879 g      643–2 205 g
behov p50, tarmens               37–48 g        27–47 g        35–54 g
  i % av kroppen per dygn p50    2,7–3,2 %      2,8–3,6 %      2,6–3,3 %
tarmen binder (mot energin)      100 %          100 %          100 %
åtkomligt i egen cell p50        5,4–8,6 g/m²   0,0–0,2 g/m²   0,0 g/m²
bete ryms ej i egen cell
  dagens aptit                   97–98 %        99–100 %       98–100 %
  tarmens                        53–63 %        82–92 %        89–96 %
färd och bete ryms ej vid bästa målet (födosök och svält)
  dagens aptit                   93–100 %       94–100 %       95–100 %
  tarmens                        0 %            0–52 %         3–22 %
```

**Tarmen binder alltid.** Energibehovet räknar in reservens lediga utrymme som
en stock, och tarmen är det som håller tillbaka. Det är hyperfagin efter
svält, som förslaget förutsåg. Aptiten hamnar på 2,6–3,6 % av kroppen per
dygn, mot Müllers 4,5 % vid 1 kg i fångenskap på bättre föda.

**Med tarmens aptit ryms betet** vid målet inom synvidden i nästan alla
djurtick under boomen och i 48–100 % därefter. I egen cell ryms det sällan:
djuren står på avbetad mark och måste flytta. Det är den täthetsberoende
regleringen som 0262–0263 ska ge verkan. Med dagens aptit ryms det nästan
aldrig, någonstans.

**Kostnad:** oförändrad i stort, 1–5 ms per tick med flaggan på.

### Uppehållstiden ur Müller m.fl. 2013 (0258)

*Dynamikändring. Underlag `runs/p258`, fem frön, `f6-256`, 150 månader, mot
`runs/p250`. Ingen dynamik har ändrats mellan 0250 och 0257; 0251 rättade en
spegling som inte påverkar banan.*

`retention_time_h` blir `22,8 · M^0,297` h. Källan är Müller m.fl. 2013,
*Comp. Biochem. Physiol. A* 164: 129–140, tabell 5, OLS för arter under
10 kg (n = 36, exponentens 95 %-intervall 0,22–0,37, `refs/muller-2013.pdf`).
Den gamla formen, `20 h · (M/2 kg)^0,25`, var Jarman–Bell härledd ur M¹ mot
M^0,75 och 25–30 % kortare. Över hela materialet är exponenten 0,16, så
formeln gäller bara modellens storleksområde.

Uppehållstidens enda läsare är jäsningen i `_digest`. Jäsningstakten var
kalibrerad mot kaninens 15–25 % jäst fiber (26 % vid 2 kg och 20 h) och
kalibreras om mot samma mål: `k = 0,3 / τ(2 kg)` = 0,0107/h. Vid 2 kg är den
jästa andelen därför oförändrad. Det som ändras är massberoendet:

```
kropp     τ före    τ efter    jäst andel före    efter
0,1 kg     9,5 h    11,6 h        13,2 %          11,7 %
0,25 kg   11,9 h    15,3 h        16,3 %          15,1 %
1 kg      16,8 h    22,8 h        22,3 %          21,6 %
2 kg      20,0 h    28,0 h        25,9 %          25,9 %
```

**Utfall:** inom bruset. Banorna skiljer sig från första ticken, eftersom
smältningen ändras något för varje djur som inte väger 2 kg.

```
            frö 1        frö 2        frö 3        frö 4        frö 5
topp p250   225 (44)     384 (32)     235 (43)   1 397 (33)      80 (0)
     p258 1 055 (44)     383 (92)     151 (54)     262 (66)   1 015 (33)
utdöd p250   98,8        lever        115,1        100,9         46,9
      p258   92,7        132,4        116,1        129,4         94,8
```

Ändringen är ett förarbete. Det som räknas är att aptiten (0259–0260) läser
en uppehållstid med källa. Svält är fortfarande den helt dominerande
dödsorsaken. **Rökprov:** `liten6` 400 tick, invariantsviten godkänd. Alla
fem frön godkända med kontroll var 1 000:e tick.

### Mätning: plantgeometrin vid munnen

*Prob utan stegning, `runs/atplats-geometri/probe.py`, `f6-256` frö 1, tick 0.*

0252 drog slutsatsen att födan sitter i kompakta plantor, så att munnen fyller
tuggan vid en planta. Proben prövar det mot florans egen geometri. Plantan
har massan 1,30 kg (p50), varav 0,56 kg åtkomligt, och bladarean 46 m². En
bebodd cell har 5 plantor och bladareaindexet 2,35, och 90 % av cellerna har
Λ > 1. Kronorna täcker alltså cellen, och ljusmodellen lägger bladen över
hela cellen. Åtkomlig massa är 27 g/m² (p10–p90 12–41). En kompakt tuva som
fyller munnen vid 2 kg skulle kräva ett bladareaindex på omkring sex inom
kronan.

**Slutsats:** mattan, räknad mot cellens åtkomliga massa per yta, är rätt vid
den här tätheten. Det som fällde budgeten i 0252 var aptiten: med 250–350 g
per dygn tar betet 28–40 timmar även på orörd mark, och med 3–5 % av
kroppsvikten 3–6 timmar. Ätandet och den omritade byggplanen står i
`docs/synens-axlar.md` §10b.

**Bifynd:** 72 698 av 314 752 floraslotar har massan noll vid tick 0 men är
levande. Det är de sådda plantor som svälter vid första ticken (raden om
sådden).

### Mätning: florans första 36 månader med dygnstick

*`runs/flora-start`, `f6-256-utan-fauna` frö 1, 1 100 tick, HEAD 2590b61.*

Frågan var om faunan bör vänta en kort tid så att floran hinner "komma igång".
Floran saknar en sådan fas:

```
månad          0       4      10      20      36
flora (kg) 313 000 290 000 262 000 234 000 214 000
plantor    242 000 221 000 198 000 174 000 151 000
massa p50     1,30    1,32    1,27    1,15    0,83
```

23 % av sådden svälter vid första ticken. Därefter dör 80–180 plantor av
ålder per halvmånad medan 10–70 etablerar sig, så beståndet faller jämnt.
Förloppet är detsamma som vid `dt = 0,02` (`runs/flora-utan-fauna`). En väntan
ger faunan mindre föda i samma transient. Transienten accepteras (användaren,
28 november), och faunan sätts in vid start som i dag.

### Mätning: jämviktsdjupet offline

*`runs/markdjup/hstjarna.py` och `hstjarna_utjamnad.py`, `f6-256`, terrängfrö
1–5, ingen simulering.*

Markmodellens steg 1 (`docs/geologin-och-vattnet.md` 7.7). Med Heimsaths
`h* = h0 · ln(P0 / (K · κ))` över litteraturens intervall:

- **Konvexiteten byter tecken varannan cell.** `h*` korrelerar 0,32 med
  grannen och −0,15 två celler bort, finare än fröspridningen (median
  0,28–1,35 celler, p90 1,6–7,5). Krav (b) faller.
- **49 % av landet** är konkavt eller plant och saknar jämvikt.
- **`h*` blir 1–4 m** på nästan all konvex mark, så
  `W_max = min(h, rotdjup) · θ` mättas vid rotdjupet. Berg i dagen finns bara
  vid den grundaste kombinationen.
- Grövre mönster ger bara en krökning räknad på en utjämnad yta (σ 3–5
  celler), vilket vore ett nytt modellval.

Detaljerna står i 7.8. Steg 3–5 i 7.7 byggs inte som de står.

### Skadan från ett annat djur har en väg (0257)

*Omstrukturering, bitidentisk bana. Funnen av Ultrareview 10 oktober.*

Samma följd stod tre gånger: i `_strid_om_betet` och på båda sidor av
anfallet i `_step_predation`. Skadan läggs på med tak vid `D_max`, ytan
skrivs till store:n, och når skadan taket sätts dödsorsaken, `alive` blir
falsk och speglas till store:n. Skillnaden var bara skadetermen och
dödsorsaken (`strid`, `predation`, `försvar`). Nu gör `_tillfor_skada(djur,
dD, orsak)` det, och kommentarerna om varför orsaken måste sättas där står
kvar vid anropen.

**Bitprov:** ren HEAD mot arbetsträdet, `liten6` frö 1. Med 400 tick är
konsollen identisk. Med 3000 tick och life- och pop-logg är båda loggarna
identiska byte för byte, och konsollen skiljer sig bara i radnumren i
källhänvisningarna, eftersom koden flyttat. Körningen har 16 dödsfall av
predation, men inga av strid eller försvar.

**Det som inte gick att mäta i en körning:** dödsgrenarna för strid och
försvar nås inte i någon körning sedan dygnsticket. I `runs/p250`
(`f6-256`, fem frön, 150 månader) finns inget sådant dödsfall; de finns
bara i p247–p249, före 0250. De är därför provade direkt
(`runs/bitprov-0257/prov.py`): efter 50 tick får ett djur icke-dödlig
skada och lever, med `store.damage` lika med `D`; ett annat får tio gånger
`D_max` och har sedan `D = D_max`, dödsorsaken `försvar` och
`store.alive` falsk.

### Målets avstånd utan död gren (0256)

*Städning i instrumentet, bitidentisk bana. Funnen av Ultrareview 10 oktober.*

I `_budget_i_skugga` (0252) byggs `d_m` ur sektortabellen för en strållängd
gånger cellsteget, en skalär, och har därför alltid formen `(1, N)` oavsett
hur många djur gruppen har. Villkoret `d_m.shape[0] == 1` var alltid sant;
den andra grenen, `d_m[rows, j]`, kunde inte nås och hade gett `IndexError`
med fler än ett djur i gruppen om formen någon gång ändrats. Kvar står
`d_m[0, j]`.

**Bitprov:** ren HEAD mot arbetsträdet, `liten6` 400 tick frö 1 med
`--budget-log`: konsollen identisk; budgetloggen identisk utom tidtagningen
`ms_per_tick`, och blocket `foda`, som bär avstånden, identiskt över alla
483 målval.

### Dygnet har en ägare (0255)

*Städning, bitidentisk bana. Funnen av Ultrareview 10 oktober.*

`scenario.py` skrev ut `1.0 / 30.436875` som standard för `VarldSpec.dt`
med en kommentar om att det var samma som `world.DYGN`. Nu importeras
`DYGN`, så att en ändring av dygnets längd bara görs på ett ställe.
`run_headless.py` och `render_frame.py`, de enda som importerar `scenario`,
importerar redan `world`, så ingen ny import tillkommer i praktiken.
Scenariofilerna bär fortfarande talet som decimal; de är data och skrivs
till körningens katalog som den körningens utgångsläge.

**Bitprov:** `VarldSpec().dt == world.DYGN` gäller exakt; `liten6` 400 tick
frö 1 identisk med ren HEAD, invariantsviten godkänd.

### Budgetloggens sista månad (0254)

*Instrumenträttelse, bitidentisk bana. Funnen av Ultrareview 10 oktober.*

`--budget-log` (0252) skriver en rad per månad, och den sista först när
`budget_logg_stang` anropas. Anropet låg inne i `if not a.quiet:`, så med
`--quiet` föll den sista månaden tyst bort, och vid ett avbrott i
tickloopen gick den förlorad oavsett flagga. Nu delas `_run_inner` i
uppstarten och `_run_loop`, och loggen stängs i ett `finally` runt loopen.

**Bitprov:** ren HEAD mot arbetsträdet, `liten6` 400 tick frö 1: konsollen
identisk utan och med `--budget-log`; budgetloggen identisk fält för fält
utom tidtagningen `ms_per_tick`. Med `--quiet` gav HEAD 13 rader, arbetsträdet
14, och de 14 är desamma som utan `--quiet`.

### Bildrutan tar tidssteget från scenariot (0253)

*Rättelse i ett verktyg, funnen av Ultrareview 10 oktober.*

`render_frame.py` läste bredd, höjd, näring och terräng ur scenariot men
inte `varld.dt`, så bildrutan räknades med CLI-standarden `--dt 0.02`. Så
länge alla scenarier hade 0,02 syntes det inte; sedan 0250 har de dygnet,
1/30,436875 ≈ 0,0329 månad, och bildrutan gick med 61 % av rätt tidssteg.
Nu sätts `a.dt` ur scenariot på samma sätt som `run_headless.py` gör.
Utan scenario gäller `--dt` som förut.

**Prov:** `render_frame.py --scenario scenarios/liten6.yaml --ticks 100`
går igenom; rökprovet rör inte filen och är godkänt.

### Tidsbudgeten i skugga (0252)

*Instrument, bitidentisk bana. Underlag `runs/p252`, fem frön, 150 månader,
med `--budget-log`; analys `runs/p252/analys.py`.*

`Population._budget_i_skugga` räknar efter besluten, före rörelsen, fram
varje djurs dygnsbudget utan att tillämpa den: sömn, vaken tid, behovet
(`onskat_intag_kg`), den åtkomliga biomassan i egen cell ovanför
meristemrefugen, tuggan, intagstakten, betestiden till mättnad och
strövfarten; för djur där födosök eller svält vinner väljs målet fritt inom
synvidden som den cell där färd och bete tar kortast tid. Storheterna med
källor ligger i `phenotype.py` (sömn, munnens bredd, räckvidd, ätplatsens
vinkel, tuggans tak och tuggningen, travfarten). Flaggan `--budget-log` slår
på den och skriver en JSON-rad per månad.

**Bitprov:** `liten6` 400 tick frö 1 identisk med och utan flaggan mot ren
HEAD; `f6-256` fem frön, 150 månader, identisk med `runs/p250` i fyra frön,
och i frö 3 utöver de två rader som rapporterade invariantbrottet som 0251
rättade. Kostnad 1–5 ms per tick när flaggan är på.

**Med ätplatsmodellen som den ritades kan faunan inte äta:**

```
                          mån 0–20        mån 20–60       mån 60–150
åtkomlig biomassa, egen   6–8 g/m²        0,0–0,4 g/m²    0,0 g/m²
tugga p50                 0,3–0,5 mg      ~0              ~0
intagstakt p50            0,02–0,03 g/min ~0              ~0
behov p50 (p90)           240–340 g       230–1 130 g     800–1 770 g
                          (1 200–1 900)   (1 150–2 960)   (2 690–2 960)
betet ryms ej i vaken tid 89–98 %         99–100 %        98–100 %
målet för föda            aldrig egen cell; 63–94 m bort, 0,8–1,4 min färd;
                          ryms ej ens vid bästa målet i 86–100 %
```

Tre fynd:

1. **Aptiten är för stor.** Behovet är reservens lediga utrymme plus tickens
   förbränning, och ligger på 250–350 g per dygn redan i början för djur på
   omkring en kilo; hos svältande djur når det taket `eat_rate · dt` = 2,96 kg.
   En verklig växtätare äter i storleksordningen fem procent av kroppsvikten
   per dygn.
2. **Djuren står på avbetad mark**, som mätningen av målavstånden redan
   visade; det bästa betet ligger 60–95 m bort.
3. **Tuggan som biomassan under munnen i en jämn matta, ρ · b², stämmer inte
   med floran.** Modellens växter är individer på i snitt en kilo, ungefär fem
   per cell om 100 m²; födan är samlad i plantor, inte utbredd. Det är
   Shipleys regim för koncentrerad föda — vid en planta begränsar munnen
   tuggan — och tiden går till att gå mellan plantorna (Spalinger & Hobbs
   1992, process 2). Vid 2 kg blir intaget vid en planta omkring 0,48 g/min,
   nära tackornas 5,61 g/min skalad till 0,49.

Ätplatsmodellen i `docs/synens-axlar.md` §10b byggs alltså inte som den står;
tuggan ska räknas mot plantorna. Ingen dynamik är ändrad.

### Spegeln mellan kropp och store vid födseln (0251)

*Rättelse. Bitidentisk bana.*

När ungens askandel är lägre än moderns bär den mer kväve per kilo än fostret
gjorde, och skillnaden tas ur moderns cell (0216). Räcker cellen inte krymps
ungen: `child.body.M` sänks. Store:n hade fått massan när ungen skapades, och
`_flush_body_outputs`, som anropas direkt efter, skriver bara exkrement och
kväve till världen, inte massan. Store:n låg därför fel till nästa ticks
kroppspass, och invarianten `body_store_mirror` fångade det bara när en sådan
födsel föll på en kontrolltick — i 0250 frö 3, tick 500, två syskon med
store-massan 0,0245 mot kropparnas 0,0148 och 0,0117.

Rättelsen skriver kroppens yta till store:n efter krympningen, med
`_write_body_surface_to_store`.

**Bitprov:** `f6-256` frö 3, 600 tick, kontroll varje tick: före två
brottsrader, efter noll, och konsolen i övrigt identisk. `liten6` 400 tick frö
1: identisk utöver radnummer i diagnostiken.

### Tidssteget blir ett dygn (0250)

*Dynamikändring. Underlag `runs/p250`, fem frön, 150 månader (4 566 tick),
mot `runs/p249` — samma kod vid `dt = 0,02`, eftersom inget i dynamiken ändrats
sedan 0249.*

`dt = 0,02` månader fanns i den första versionen, då i sekunder, och följde
med när enheten blev månader (`38a0cb2`); fjorton och en halv timme per tick
var aldrig ett val. Nu är ticken ett dygn, `world.DYGN = 1/30,436875`
(gregoriansk medelmånad), i `WorldParams`, `AgentParams`, scenariots förval,
kommandoraden och de fem scenariofiler som angav 0,02. Skälet är
tidsbudgeten: med en dygnstick är budgeten djurets dygn
(`docs/synens-axlar.md` §10b).

```
                           frö 1   frö 2   frö 3   frö 4   frö 5
topp          0249           432     400     151     151     175
              0250           225     384     235    1397      80
toppens månad 0249          30,5    31,6    28,5    41,6    52,6
              0250          43,8    31,6    42,8    32,6     0
utdöd (månad) 0249         134,8    81,9    89,1   144,8   141,8
              0250          98,8   lever   115,1   100,9    46,9
födslar per djur och månad, månad 0–12
              0249         0,092   0,109   0,069   0,074   0,053
              0250         0,060   0,071   0,084   0,059   0,026
```

**Utfallet är inte tidsstegsinvariant.** Spridningen blev större åt båda
håll: ett frö lever för första gången vid månad 150, ett får en topp på 1 397,
ett dör ut vid månad 47 med 59 födslar. Födslarna per djur och månad första
året föll i medel från 0,079 till 0,060, en fjärdedel, vilket passar med att
parningen prövas i ändpunkterna 30,4 gånger per månad i stället för 50
(`docs/synens-axlar.md` §10: hälften av mötena sker mitt i ticken). Det är en
tolkning, inte en mätning; banorna är för olika för att isolera en orsak.

**Parametrar räknade i tick** byter innebörd och är inte rättade här:
`flora_max_seeds_per_tick` (64), `social_memory_ticks` (12),
`sense_idle_steps` (10), `sense_alert_steps` (3) och `flora_eq_window`
(1 000). Ändpunktsmötena är den stora tidsstegsberoende mekanismen, och
händelserna längs banan är den planerade rättelsen.

**Körtiden** för 150 månader föll från i medel 524 s till 303 s, −42 %.

**Invariantbrott** i frö 3, tick 500: spegeln mellan kropp och store för två
nyfödda syskon. Felet är äldre än 0250 (se raden om födseln och kvävet) och
rättas som 0251.

**Rökprov:** `liten6` 400 tick frö 1, nu 13 månader, invariantsviten godkänd.

### Mätning: den lösta näringens budget per cell

*Utan kodändring. `f6-256-utan-fauna`, frö 1, 15 000 tick, årsfönstret
månad 288–300; prob `runs/flora-urlakning/probe_budget.py`, analys
`analys.py`. Proben är bitidentisk (`liten6-utan-fauna`, 260 tick). Två
kontrafaktiska körningar: urlakningen avstängd (`PROBE_UTAN_URLAKNING=1`,
300 månader), och vattnet som resurs avstängt (`torr.py`, 24 månader), vilket
ger markvattnet som terrängen ensam ger det.*

Frågan var om urlakningen gör blöta celler fattiga. Världens pass omsluts, och
ändringen i den lösta näringen bokförs per cell och pass. Urlakningen delas i
in och ut genom att passets loop körs om på en kopia. Kontrollen mot passets
utfall ger högst 2e-15.

**Budgeten på land, kg per månad:**

```
vittring   mineralisering   urlakning in / ut   diffusion   förnans transport   växterna
   12           164           167 / −150           −5              −23             −187
```

Mineraliseringen är fjorton gånger vittringen. Växterna lever på sin egen
förna, och en cells tillförsel följer dess bestånd. Förnans nedbrytning ger 1–10
g per cell och månad, vittringen 0,2–0,3 g. Det förklarar varför bördigheten
inte syns: vittringen är för liten för att forma floran mot återföringen.

**Urlakningen är liten per cell.** Utflödet är 6–17 procent av tillförseln
(vittring, mineralisering och inflöde), och de flacka blöta cellerna tar emot
mer än de förlorar. Utan urlakning växer floran med 11 procent (243 000 → 270 000
kg), men mönstret står kvar.

**Mönstret är mest omvänd orsak.** I en värld där vattnet inte är en resurs
ligger markvattnet på 0,43–0,52 (p10–p90) och följer terrängen; det
korrelerar 0,90 med markvattnet i den vanliga körningen. Skillnaden mellan
de två är växternas uttorkning, och den korrelerar 0,92 med biomassan. Mot
terrängens markvatten är sambandet svagt:

```
                                 ρ biomassa ~ markvatten
                              eget (med växter)   terrängens
med urlakning                      −0,48             −0,16
utan urlakning                     −0,46             −0,11

biomassa per kvintil av terrängens markvatten (torr → blöt)
med urlakning      5,6  5,4  4,7  4,2  4,4
utan urlakning     6,0  5,7  5,1  5,2  5,0
```

Blöta platser har en femtedel mindre växtlighet, varav urlakningen står för
en liten del. Den starka korrelationen i förra mätningen var växterna som
torkade ut marken där de växte tätt.

**Sådden är inte orsaken.** Biomassan vid start är jämn (5,9–6,0 kg per cell i
varje grupp) och okorrelerad med den vid månad 300 (ρ 0,003).

**Slutsats.** Bördigheten styr inte floran för att näringen är florans egen.
Med mineraliseringen fjorton gånger större än vittringen följer tillförseln
beståndet, och fläckarna uppstår och försvinner i cellskala. För att platsen
ska kunna gynna olika växter måste något som platsen äger — tillförsel,
vatten, temperatur — väga tungt mot den återföring som beståndet äger.
Urlakningen är inte felet; den gör som docstringen säger och flyttar
näringen nedströms, men det är för lite för att ge en gradient.

### Mätning: vilken resurs binder floran per cell

*Utan kodändring. `f6-256-utan-fauna`, frö 1, 15 000 tick; prob
`runs/flora-bindning/probe_bindning.py`, rådata i `bindning_s1.jsonl` och
cellfälten i `bindning_s1.jsonl.npz`. Proben är bitidentisk (`liten6-utan-fauna`,
260 tick, noll skillnad i konsolen).*

Tillväxtkärnan omsluts. Var femte tick i tre årsfönster (månad 38–50,
138–150 och 288–300) klassas varje levande planta efter vad som höll tillbaka
den: kärnans egen kod (näring, ljus, vatten), plus vuxen, kyla och tom reserv.
Näringsfallen delas efter vad som begränsade upptaget: förmågan (rotarea ·
upptagstakt · temperaturgrind) eller tillgången (andelen av cellens fria
näring). Etableringen knyts till målcellen och räknas med och utan
trängselfaktorn. Siffrorna nedan gäller fönstret 288–300, efter insvängningen.

**Vad som binder, hela landet.**

```
                 näring  ljus   vatten   vuxen  kyla
andel plantor     0,63   0,17    0,20     0      0
andel massa       0,44   0,09    0,47     0      0
näringsfallen:  tillgången 0,83   förmågan 0,17
```

Marken är tömd. Den fria näringen är det som binder, inte rötternas
förmåga, och det har vuxit fram under insvängningen: vid månad 38–50 var
förmågan begränsande i 73 procent av fallen, vid 138–150 i 45. Vattnet
binder de stora plantorna.

**Mellan cellerna skiljer det sig mycket**, men det är den fria näringen som
avgör vad som binder, inte vittringen eller markvattnet:

```
kvintil fri näring    bio   näring  ljus  vatten   rotandel  struktur
fattigast            3,2     0,97   0,01   0,02     0,639     0,684
                     3,7     0,86   0,06   0,08     0,635     0,672
                     3,9     0,71   0,12   0,18     0,634     0,667
                     4,2     0,51   0,20   0,29     0,632     0,665
rikast               9,4     0,15   0,45   0,41     0,632     0,647
```

Den rikaste femtedelen är begränsad av ljus och vatten, den fattigaste av
näring. Det är utgångsläget för en avvägning mellan konkurrens om ljus och
konkurrens om näring. Men egenskaperna följer inte med: rotandelen är
densamma, och strukturandelen skiljer bara 0,04.

**Varför egenskaperna inte följer med: miljön varierar i cellskala.**
Autokorrelation längs raden, landceller:

```
avstånd (celler)      1     2     4     8    16    32
fri näring (log)    0,54  0,31  0,16  0,09  0,04  0,00
markvatten          0,85  0,82  0,79  0,74  0,62  0,35
biomassa            0,33  0,23  0,13  0,08  0,04  0,00
strukturandel       0,17  0,12  0,08  0,03  0,00 −0,01
```

Näringsfläckarna är en till två celler stora, alltså mindre än fröspridningen.
Med flera plantor per cell som föds och dör är fläckarna troligen en del av
dynamiken och inte en fast plats. En planta växer inte upp under samma villkor
som sin moder, och då finns ingenting för en lokal anpassning att följa.
Markvattnet är det enda fält som är grovkornigt.

**Blöta celler är fattiga.** Biomassa och fri näring efter lutning och
markvatten, i tredjedelar:

```
                  biomassa (torr → blöt)    fri näring (torr → blöt)
flack              10,6   5,4   3,5         0,069  0,022  0,025
mellan              8,3   3,5   2,3         0,028  0,005  0,004
brant               5,6   2,7   1,9         0,013  0,002  0,003
```

Både lutningen och vattnet sänker näringen, oberoende av varandra. Vittringen
följer lutningen, men näringen blir inte kvar där den sätts in. Troligen
urlakas den: vattnet som passerar en cell bär med sig det lösta, och
blöta celler har mest genomflöde. Transpirationen är för liten för att
förklara det omvända sambandet: ~0,05 per månad mot en potentiell avdunstning
på 1,15. Att urlakningen är orsaken är inte mätt.

**Temperaturen varierar inte i rummet.** Tillväxtgrinden ligger på 0,69–0,74 i
varje kvintil, eftersom 53 meters relief ger 0,2 °C. `temp_opt` kan bara
selekteras mot årstiden. Grinden verkar dessutom bara på upptagsförmågan,
och förmågan binder i en sjättedel av näringsfallen.

**Ingen planta når sin vuxenmassa.** Medelplantan väger 1,0 kg, vuxenmassan är
23 kg (0,7 kg i den fattigaste kvintilen, 1,8 kg i den rikaste). Plantorna dör av
ålder, 0,03–0,11 per cell och månad, mot 0,002–0,006 av svält. Takten för
vuxenmassan binder aldrig, så egenskapen syns inte för selektionen.

**Trängseln kostar etableringen** en faktor 0,26 i den flackaste
vittringskvintilen och 0,51 i den brantaste, alltså mest där det redan växer
mest.

**Slutsats.** Det finns olika begränsningar i olika celler, men de växlar
inom ett par cellbredder och följer beståndet, inte platsen. De fält som
skulle kunna bära olika villkor över längre avstånd verkar inte på plantorna:
vittringen sköljs bort, markvattnet verkar bara genom näringen, och
temperaturen är densamma överallt. Olika växtstrategier kräver en miljö som
varierar grövre än fröspridningen, med en avvägning som gynnar olika
egenskaper på olika platser.

### Mätning: florans insvängning, bördighet och mångfald

*Utan kodändring. `f6-256-utan-fauna`, frö 1, 30 000 tick; prob
`runs/flora-utan-fauna/probe_flora.py`, rådata i `flora_lang_s1.jsonl`.
Månad 600 fotograferades inte, eftersom proben tar bilden före ticken.*

Frågan kom från användaren: världen verkar skapas överfull, bördighet och vatten
ska avgöra hur mycket som växer, och växter av olika storlek och
näringsinnehåll ska växa fram genom anpassning.

**Insvängningen.** Sådden fyller marken tills den fria näringen tar slut:

```
månad          0       12       50      100      150      200      300      500
flora (kg) 313 000  257 000  213 000  217 000  243 000  248 000  244 000  238 000
plantor    315 000  194 000  143 000  152 000  197 000  226 000  248 000  258 000
```

Floran faller i 50 månader, slår över nedåt och landar kring 240 000 kg efter
200–300 månader. Starten ligger ungefär 30 procent över jämvikten. Alla
fem-frö-körningar i serien 0235–0249, 150 månader, har legat i dalen och
återhämtningen; scenariot säger självt att slutsatser ska vänta till efter
tick 15 000.

**Bördighet och vatten.** Biomassa per landcell, rangkorrelation och medel per
kvintil:

```
månad  ρ vittring  ρ markvatten   per kvintil vittring      per kvintil markvatten
                                  (låg → hög)               (torr → blöt)
  50      0,01        −0,34       4,1 4,5 4,2 3,9 3,7       7,6 4,6 3,3 2,5 2,3
 300     −0,09        −0,66       5,8 5,5 4,8 3,9 3,2      11,2 6,8 2,9 1,7 0,7
 500     −0,09        −0,33       5,8 5,4 4,6 3,8 3,1       7,9 5,9 3,9 2,5 2,4
```

Bördigheten saknar positiv verkan; vittringen följer lutningen, så sambandet
kan vara lutningens. De blötaste cellerna har minst växtlighet. Varför är inte
mätt.

**Mångfalden.**

```
månad  vuxenmassa p10–p90   struktur p50   rotandel p50   frömassa p50   tvåtoppighet massa / struktur
   0        10–37 kg            0,57           0,50          0,007              0,59 / 0,56
 500        11–37 kg            0,68           0,66          0,157              0,56 / 0,46
```

Vuxenmassan rör sig inte på 500 månader. Alla växter blir mer strukturella och
rotinriktade, och fröna tjugo gånger större; ingen uppdelning i strategier.

**Slutsats.** Något annat än näring och vatten bestämmer hur mycket som växer i
en cell, sannolikt ljus och utrymme, och då kan olika platser inte gynna olika
växtstrategier. Nästa steg är att mäta vilken resurs som binder per cell.

### Den uppenbart underlägsna underordnar sig direkt (0249)

*Dynamikändring. Underlag `runs/p249`, fem frön, 150 månader, mot 0248 i
`runs/p248`. Probmätning i `runs/p249/prob`, bitidentisk. Användarens krav:
när skillnaderna är stora ska den underlägsna underordna sig direkt.*

Vid ett första möte bedömer båda den andra på det som syns, som vid en
utmaning i 0247: storlek, vapen och skada, med motståndarens värdering antagen
lika med den egna per kilo. Den som skulle förlora **även om den stod ut till
hela sin marginal** mot `D_max` tar inte strid; den går bort med 0248:s regel
och minns mötet som en förlust. Ser båda sig underlägsna viker den med minst
chans. Ingen ny konstant: det är fysiken, skadetakterna mot marginalerna, som
avgör var de stora skillnaderna börjar.

```
                              frö 1   frö 2   frö 3   frö 4   frö 5
möten                           737     886     240     218     216
utan strid                     98 %    99 %    93 %    98 %    94 %
  viker (minne)                 117     172      32      31      47
  underordnar sig direkt        606     708     191     183     156
strider                          14       6      17       4      13
massförhållande i strider, p50 1,09    1,10    1,09    1,14    1,09
förlorarens skada, p50         0,43    0,78    0,27    0,15    0,30
utdöd (månad)
  0248                          121      80      74      82     107
  0249                          135      82      89     145     142
```

Nästan alla möten avgörs utan strid, och de strider som återstår sker mellan
jämbördiga, med ett massförhållande kring 1,1. De är hårda: förloraren tar i
median 15–78 procent av dödlig skada. Utdöendet kommer senare i fyra frön av
fem, men skillnaden ligger inom bruset, och alla fem dör ut.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Förloraren lämnar fläcken (0248)

*Dynamikändring. Underlag `runs/p248`, fem frön, 150 månader, mot 0247 i
`runs/p247`. Probmätning i `runs/p248/prob`, bitidentisk; proben genereras ur
den aktuella `_strid_om_betet` av `bygg_probe.py`.*

I 0246 betade vinnare och förlorare lika mycket per kilo kropp, eftersom
fläcken sällan var uppäten när förloraren kom fram. I naturen är det inte
förturen som gör en förlust dyr, utan att den underlägsna måste lämna och söka
bete någon annanstans. Det är också den minsta formen av täthetsberoende
utvandring, mekanism 5 i `docs/design-regleringen.md`.

`_lamnar_flacken` ger förloraren en plan med rubriken bort från vinnaren och
flyktens fart, `thrust` minst 0,95 som flyktanspråkets minimum. Det gäller
både efter en förlorad strid och när ett djur viker utan strid. Förloraren
betar sedan där den hamnar, eftersom betet sker efter förflyttningen i samma
tick.

```
                              frö 1   frö 2   frö 3   frö 4   frö 5
möten                           646   1 311     454     168     213
  viker utan strid              103     285      97      36      46
bete per kilo kropp,
  förlorare / vinnare          1,06    1,33    1,03    1,05    1,31
utdöd (månad)
  0247                          117      77     136     109     115
  0248                          121      80      74      82     107
```

**Förloraren betar lika mycket eller mer per kilo än vinnaren.** Att lämna
fläcken kostar ingenting, eftersom det finns lika bra eller bättre bete en bit
bort. Födan är alltså inte knapp på den plats och i den stund djuren strider,
och då kan contest inte fördela någon brist, hur striden än är utformad. Det är
det viktigaste fyndet för regleringen hittills; egen rad. Kraschen kommer ur
annat, till exempel att floran uttöms globalt. Populationsutfallet ligger inom
bruset.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Minne och utmaning (0247)

*Dynamikändring. Underlag `runs/p247`, fem frön, 150 månader, mot 0246 i
`runs/p246`. Probmätning i `runs/p247/prob`, bitidentisk. Sjunde steget i
rangordningen genom strid; se `docs/design-regleringen.md`, mekanism 1.*

Varje djur minns utfallet mot varje motståndare, `"vinst"` eller `"förlust"`,
keyat på id (`_rangminne`, `_minns`). Minnet avtar inte; poster om döda
motståndare rensas när det växer, vilket inte påverkar något utfall. Har paret
mötts förut viker den som förlorade utan strid, och ingen tar skada. Den
underordnade utmanar om den bedömer att den nu skulle vinna. Bedömningen
bygger på det som syns, storlek, vapen och skada, men inte motståndarens
hunger: den antar att motståndaren värderar betet som den själv per kilo kropp.
Vinnar- och förlorareffekten är utelämnad, eftersom den skulle kräva en ny
konstant.

```
                                  frö 1   frö 2   frö 3   frö 4   frö 5
möten                               639   2 416     448     625     436
viker utan strid                   27 %    29 %    25 %    28 %    23 %
strid vid första mötet              453   1 687     327     427     332
utmaningar                           13      36      11      20       3
  varav vände rangen                  3       4       3       5       1
förlorarens skada, median          0,34    0,20    0,27    0,34    0,27
utdöd (månad)
  0246                               80      93     101   lever (12)   95
  0247                              117      77     136     109     115
```

**En fjärdedel av mötena avgörs utan strid, och tre fjärdedelar är första
möten.** Djuren möter sällan samma individ två gånger: populationen byts snabbt
ut och djuren rör sig mellan flockar. En rangordning byggd på minne av
individer kräver att samma individer möts om och om igen, som i en stabil
grupp. Egen rad; alternativen i naturen är stabila grupper och statussignaler,
alltså rang utan individuell bekantskap.

Utmaningarna är sällsynta, och ungefär var femte vänder rangen. De strider som
återstår är första möten, och förlorarens skada är därför större än i 0246.
Populationsutfallet ligger inom bruset.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Strid om betet (0246)

*Dynamikändring. Underlag `runs/p246`, fem frön, 150 månader, mot 0245 i
`runs/p245`. Probmätning i `runs/p246/prob`, bitidentisk. Den första
versionens körningar ligger i `runs/p246/forsta`. Sjätte steget i
rangordningen genom strid; se `docs/design-regleringen.md`, mekanism 1.*

`Population._strid_om_betet` avgör före rörelsen och betet vilka djur som
strider. Två levande djur inom `attack_range` som båda betar, alltså där
födosök eller svält vann arbitreringen, paras med närmaste granne i disjunkta
par. Paren söks med ett periodiskt KD-träd.

**Uthållighetskriget.** Djur `i` tar skada i takten
`skada_per_anfall(vapen_j, M_j, M_i)` och är berett att ta skada upp till
betets värde i reparationsenergi. Den som först når sin gräns ger upp, båda tar
skadan och betalar rusningens energi, och vinnaren flyttas före förloraren i
ordningen och betar först. Inga nya konstanter: värdet, skadan och
reparationens kostnad fanns. För att varje formel ska ha en ägare bröts tre ut
till metoder, bitidentiskt: `Agent.onskat_intag_kg`, `betets_varde_J`,
`anfallets_energi_J` och `Body.reparationskostnad_per_D`.

**Den första versionen var fel.** Strid stod för 40–63 procent av dödsfallen,
med medianåldern tre dygn. Två orsaker: diande ungar bärs och står på moderns
position, så modern och kullsyskonen var deras närmaste motståndare; och
förloraren tar per konstruktion exakt sin gräns, som för en liten kropp med
billig reparation översteg den dödliga skadan. Tre rättelser, godkända av
användaren:

- diande ungar strider inte;
- ingen accepterar mer skada än den har kvar till `D_max`;
- striden förkortas med jämbördigheten, `t = t_min · (t_min / t_max)`, så att
  olikvärdiga avgör det nästan direkt och bara jämbördiga trappar upp.
  Formen är ett **modellantagande** som ger den sekventiella bedömningens
  mönster (Enquist och Leimar), inte en härledning.

```
                              frö 1   frö 2   frö 3   frö 4   frö 5
strider                         781   2 091     295   1 382   1 475
deltaganden per 1 000 djurtick  4,1     6,4     2,1     4,9     4,5
vinnaren tyngst                 87 %    93 %    87 %    91 %    94 %
vinnaren hungrigast             45 %    46 %    47 %    43 %    49 %
förlorarens skada, p50 / p90  0,19/0,75 0,15/0,66 0,18/0,79 0,14/0,69 0,15/0,71
vinnarens skada, p50 / p90    0,07/0,57 0,05/0,45 0,08/0,61 0,04/0,50 0,05/0,52
döda i strid                      0       0       0       0       0
utdöd (månad)
  0245                           71      69     107      96     102
  0246                           80      93     101   lever (12)   95
```

**Striden fungerar mekaniskt, men verkar ännu inte som reglering.** Varje djur
strider ungefär var tredje till tionde månad. Storleken avgör nästan allt;
hungern spelar ingen roll, trots att betets värde ingår i gränsen. Skadorna är
stora: förloraren tar i median 15–19 procent av dödlig skada och var tionde
över 65 procent, och även vinnaren skadas. Ingen dör i striden, men skadan
kostar reparation och sänker farten.

**Förturen ger nästan inget.** Vinnare och förlorare betar lika mycket per kilo
kropp. Fläckarna tycks sällan vara uppätna när förloraren kommer fram; contest
verkar bara där betet är knappt, och var det är det är inte mätt. Två egna
rader. Populationsutfallet ligger inom bruset.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Knuffen är grunden och vapnet en förstärkning (0245)

*Dynamikändring. Underlag `runs/p245`, fem frön, 150 månader, mot 0244 i
`runs/p244`. Femte steget i rangordningen genom strid; se
`docs/design-regleringen.md`, mekanism 1.*

Med skadan `D_max · vapen · M_a / M_b` skadade ett obeväpnat djur ingen. Efter
0241 driver betarna mot vapen nära noll, så två betare skulle aldrig kunna
avgöra en strid. I naturen knuffas och stångas de och tar blåmärken.

Knuffen är nu det fysiska grundfallet, arbetet överfört över en stor yta, med
verkan 1. Vapnet koncentrerar samma arbete och förstärker verkan till
`1 + k · vapen`. Normeringen behåller förankringen från 0242:

    dD = D_max · (1 + k · vapen) / (1 + k) · M_angripare / M_mottagare

`k = VAPEN_FORSTARKNING = 9` är förankrad, inte härledd. Kraften koncentreras i
förhållande till kontaktytorna, en faktor 100–1000 mellan panna och
hörntandsspets, men vävnad brister först över en tröskel, så ytförhållandet
ger bara en övre gräns. Förankringen är beteendet: knuffkamper mellan hovdjur
leder sällan till skador, bett mellan rovdjur ofta. Vid 9 gör en knuff en
tiondel av ett fullt vapen.

Skadan är en gemensam funktion, `phenotype.skada_per_anfall`, som predationen
och försvaret använder och striden om betet kommer att använda.

```
                         frö 1   frö 2   frö 3   frö 4   frö 5
döda av predation
  0244                      57     104      77      31      45
  0245                      76      38      30      18      78
döda av försvar
  0244                       0       1       0       0       0
  0245                       0       1       1       0       0
utdöd (månad)
  0244                      90      90      91      95      92
  0245                      71      69     107      96     102
```

Utfallet ligger inom bruset, som väntat: ändringen höjer verkan något för
halva vapen och ger obeväpnade byten en knuff tillbaka.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Bytet slår tillbaka (0244)

*Dynamikändring. Underlag `runs/p244`, fem frön, 150 månader, mot 0243 i
`runs/p242-243`. Fjärde steget i rangordningen genom strid; se
`docs/design-regleringen.md`, mekanism 1.*

Anfallet var ensidigt: bytet skadade aldrig angriparen. Nu följer bytets skada
på angriparen samma fysik åt andra hållet,

    dD_angripare = D_max · vapen_byte · M_byte / M_angripare

och tas även av ett byte som dör i samma anfall, eftersom stötarna växlas
under de minuter anfallet varar. En angripare som dör får dödsorsaken
`försvar`. Förenkling: båda slår fullt under hela anfallet; att ett djur ger
upp i förtid är uthållighetskriget, som kommer med striden mellan artfränder.

```
                         frö 1   frö 2   frö 3   frö 4   frö 5
döda av predation
  0242–0243                 59     196     110      64      30
  0244                      57     104      77      31      45
döda av försvar
  0244                       0       1       0       0       0
utdöd (månad)
  0242–0243                 93      71     110     128     117
  0244                      90      90      91      95      92
```

En angripare av fem körningar dog av att bytet slog tillbaka. Bytena är ungar,
i median en fjärdedel av angriparens massa, så ett anfall kostar angriparen
ungefär en tiondel av dödlig skada, och den hinner repareras mellan anfallen.
Antalet dödade minskar i fyra frön av fem; en trolig förklaring är att skadan
sänker angriparens fart, men det är inte mätt. Populationsutfallet ligger inom
bruset.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Falsifierat: bytet föder inte angriparen

*Mätning utan kodändring. Prob `runs/p244-matning/probe_bytet.py`, fem frön,
150 månader på 0243, bitidentisk med `runs/p242-243`.*

0243 påstod att bytet inte föder angriparen, därför att andelen kadaver i
födan var oförändrad trots att predationen nu dödar. Påståendet var fel.
Proben knyter varje dödande till den angripare som hade bytet som träff,
klarade jaktgrinden och stod närmast, och följer dess kadaverintag i tio tick
mot ett slumpvis valt djur med liknande kost.

```
              dödanden   bytenas massa   angriparen åt   andel   kontrollen åt
frö 1              59         8,7 kg         0,71 kg     8,1 %      0,19 kg
frö 2             196        29,2 kg         2,70 kg     9,2 %      0,52 kg
frö 3             110        20,3 kg         2,04 kg    10,0 %      0,41 kg
frö 4              64        13,4 kg         0,78 kg     5,8 %      0,07 kg
frö 5              30         3,8 kg         0,30 kg     7,9 %      0,16 kg
alla              459        75,4 kg         6,5 kg      8,7 %      1,3 kg
```

Angriparen åt något efter 72 procent av dödandena, mot 24 procent för
kontrollen, och fem gånger så mycket kadaver. Den oförändrade kadaverandelen
berodde på att bytena är få och små: 75 kilo kött på 150 månader mot tusentals
kilo bete och tusentals svältdöda kroppar. Bytet väger i median en fjärdedel av
angriparen.

Det som återstår är att angriparen bara äter 8,7 procent av bytet. Aptiten
begränsas av reservens plats, samma regel som för betare. Egen rad.

**Två fel i proben rättades innan resultatet gällde:** `_slot_distance` ger
oändligt avstånd till ett dött djur, så inget dödande knöts i första körningen;
och kontrollen drogs först ur modellens slumpgenerator, vilket ändrade banan.

### Anfallet kostar en rusning (0243)

*Dynamikändring. Mätt tillsammans med 0242 i `runs/p242-243`, fem frön, 150
månader, mot 0241 i `runs/p241`, på användarens beslut.*

Den gamla kostnaden, `attack_cost_per_s = 5,0` gånger energitaket och dt, gav
ungefär tio procent av energitaket per anfall: i storleksordningen en veckas
basal för några minuters jakt. Nu är kostnaden rusningens effekt gånger dess
längd, räknad på angriparens egen basal:

    E_anfall = anfall_effektfaktor · basal · anfall_minuter / MINUTER_PER_MANAD

`anfall_effektfaktor = 10` är förankrad i däggdjurs maximala aeroba effekt,
omkring tio gånger basalen (Weibel och Hoppeler), och `anfall_minuter = 5` i en
rusnings längd. `MINUTER_PER_MANAD` är ny, eftersom modellens tidsenhet är
månaden. Straffet `hunt_mismatch_cost` för att jaga med växtätarkost är
borttaget: det saknade mekanism, och efter 0240–0242 finns en, eftersom ett
trubbigt vapen betalar rusningen men skadar nästan inget.

**Utfallet av 0242 och 0243 tillsammans:**

```
                         frö 1   frö 2   frö 3   frö 4   frö 5
döda av predation
  0241                       0       0       0       0       0
  0242–0243                 59     196     110      64      30
  andel av dödsfallen      5 %    11 %    15 %     4 %     5 %
bytets ålder, median (mån) 0,5     1,3     0,3     0,9     0,2
anfallens kostnad, summa (J)
  0241                 8,9e8   1,8e8   4,4e8   1,4e8   1,8e8
  0242–0243            1,0e6   3,4e6   2,0e6   1,4e6   4,8e5
utdöd (månad)
  0241                    66      76   lever (8)   91     127
  0242–0243               93      71     110     128     117
predation hos födda, median, första → sista fönstret
  0242–0243        0,52→0,49 0,46→0,46 0,49→0,28 0,53→0,72 0,58→0,56
```

**Predationen dödar för första gången**, 4–15 procent av dödsfallen, och nästan
bara ungar: medianbytet är mellan en vecka och en dryg månad gammalt och väger
25–53 gram. **Anfallens kostnad föll 100–500 gånger.** Alla fem frön dör ut,
mot fyra av fem i 0241; utdödstiderna ligger inom bruset.

Vapnet selekteras inte längre nedåt: det sjunker i ett frö av fem, mot tre i
0241. Varför är inte mätt. Angriparen får ingen mat av sitt byte — andelen
kadaver i födan är oförändrad, 0,15–0,33 procent — så vinsten, om det finns
någon, är inte näring. En möjlighet är att det lönar sig att döda
konkurrenters ungar; en annan är drift. Egen rad om bytet som inte föder
angriparen.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Predationens skada följer arbetet i stöten (0242)

*Dynamikändring. Mätt tillsammans med 0243 i `runs/p242-243`, fem frön, 150
månader, mot 0241 i `runs/p241`, på användarens beslut. Mätningen står under
0243. Tredje steget i rangordningen genom strid; se
`docs/design-regleringen.md`, mekanism 1.*

Den gamla skadan var `0,3 · max(0,25; poäng) · jaktförmåga · M^0,5 · dt`, med
tre fel. Konstanten hette "per sekund" men gällde per månad, så ett helt tick
av anfall gav bytet under en procent skada; predationen hade inte dödat något
djur i någon mätning. Poängen är ett beslutsvärde och ingen fysik. Och bytets
storlek saknades.

Arbetet i en stöt är ∝ angriparens massa: muskelkraften ∝ M^(2/3) gånger
slaglängden ∝ M^(1/3). Vapnet koncentrerar arbetet, och skadan är en andel av
mottagarens vävnad:

    dD = D_max · vapen · M_angripare / M_mottagare      per anfall

Skalan är förankrad i beteendet: ett fullt beväpnat rovdjur dödar ett
jämstort byte i ett anfall. Ett anfall tar minuter och ryms i en tick.
`attack_damage_per_s` är borttagen. Beslutet att anfalla, med grinden på
jaktförmåga och poäng, är oförändrat.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Skärande tänder maler inte (0241)

*Dynamikändring. Underlag `runs/p241`, fem frön, 150 månader, mot 0240 i
`runs/p240`. Andra steget i rangordningen genom strid; se
`docs/design-regleringen.md`, mekanism 1.*

Tarmens mikrober når cellulosan bara i finmalda partiklar, och det är
kindtänderna som maler. Rovtänder skär som en sax men kan inte mala. Det är den
koppling mellan vapnet och betet som finns i naturen, och den går genom
tänderna, inte genom tarmen.

Fiberjäsningen i `_digest` får faktorn `1 − predation`. Ett djur med fullt
vapen jäser ingenting; ett med trubbiga tänder maler fullt. Den lättsmälta
delen och kadavret påverkas inte.

**Förenkling.** Malningen är linjär i vapnet, och tändernas form är samma
locus som vapnets storlek; hos rovdjur utvecklas de tillsammans.

```
                        frö 1   frö 2   frö 3        frö 4       frö 5
predation hos födda, median, första och sista 24-månadersfönstret
  0240              0,53→0,53  0,30→0,30  0,41→0,56   0,67→0,92   0,47→0,38
  0241              0,36→0,26  0,46→0,46  0,68→0,20   0,89→0,86   0,47→0,07
utdöd (månad)
  0240                    84     104   lever (92)  lever (3)      95
  0241                    66      76   lever (8)        91       127
djurmånader
  0240                 8 228  17 859  13 269      12 377      15 148
  0241                 6 489  11 859   9 403       8 226       7 379
```

**Vapnet selekteras nedåt** i tre frön av fem, den första selektion på locuset
som syns mot driften. I frö 4 dominerar en linje med fullt vapen, och den dör
ut. **Populationen blir fattigare under övergången:** grundarnas vapen ligger
kring 0,5, så de flesta förlorar ungefär halva fiberns energi tills
selektionen har sänkt det.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Vapnet bärs (0240)

*Dynamikändring. Underlag `runs/p240`, fem frön, 150 månader, mot 0239 i
`runs/p239`. Första steget i rangordningen genom strid; se
`docs/design-regleringen.md`, mekanism 1.*

`predation` var en gratis egenskap. Den avgjorde om djuret jagade och hur hårt
det skadade, men kostade bara energi i själva anfallet. Ett verkligt vapen är
vävnad: käkmuskler, förstärkt skalle, tänder och klor, som ska underhållas och
bäras även när det inte används.

Nu läser `predation` som vapnets storlek, och vid fullt vapen bär kroppen
`vapen_massandel = 0,03` av sin magra massa som vapenvävnad. Talet är förankrat
i käkmuskulaturen hos katt- och hunddjur, en till två procent av kroppsmassan,
plus skalle, tänder och framben; det är osäkert på en faktor två. Vävnaden
läggs till `M_carry` som fostret och de diande ungarna, så underhållet och
värmeförlusten följer av Kleiber och värmeledningen. Ingen kostnadskonstant
behövs utöver massandelen.

**Förenkling.** Vapnet finns inte som egen massa i bokföringen; bygget,
kvävet och kadavret räknar det inte. Rörelsekostnaden läser bara den magra
massan, även för fostret, så vapnet kostar inte där heller (öppen rad, 0215).

```
                        frö 1   frö 2   frö 3        frö 4       frö 5
utdöd (månad)
  0239                    81      94     136      lever (40)     127
  0240                    84     104   lever (92)  lever (3)      95
predation hos födda, median, sista 24-månadersfönstret med födslar
  0239                  0,55    0,23    0,54         0,03        0,59
  0240                  0,53    0,30    0,56         0,92        0,38
```

**Mekanismen verkar, men selektionen syns inte.** Vid `predation = 0,92`
kostar vapnet ungefär 2 procent av basalen, och det försvinner i driften:
locuset beter sig som en släktmarkör, och en linje fixeras genom flaskhalsarna
oavsett kostnaden. I frö 4 fixerades 0,92. Egen rad; samma mönster som
`bearer_p` i 0239.

Predationen är fortfarande verkningslös: noll dödsfall av predation i alla tio
körningarna, och jakten vinner 0,0–0,3 procent av tickarna. Populationsutfallet
ligger inom bruset.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Kön genom mendelsk nedärvning (0239)

*Dynamikändring med mätning som underlag. Mätningen i `runs/konskvot` (fem
frön, bitidentisk med `runs/p238`), utfallet i `runs/p239`, fem frön, 150
månader, mot 0238.*

**Mätningen.** Andelen bärare var 0,52–0,60 bland födda och lika stor bland
döda, så skevheten uppstod vid födseln och inte genom dödligheten. Kvoten
bland levande gick från 0 till 0,80 inom samma frö. Orsaken var locuset
`bearer_p` från 0187: grundarnas värden spred 0,13–0,90, locuset ärvdes nästan
oförändrat inom linjer och drev genom varje flaskhals. I frö 2 bar till slut
alla djur ≈ 0,12. Fishers frekvensberoende selektion hann inte verka på den
tidsskalan, och fram till 0238 fanns den inte ens, eftersom samma roll kunde
para sig. Det förklarar också varför 0187:s orakel aldrig gick igenom.

**Ändringen.** Varje unge och varje grundare får sitt kön genom ett eget
myntkast med sannolikheten ½, som mendelsk segregation av könsanlagen ger.
Kvoten är 1:1 med binomialt brus och kan varken ärvas eller driva. Det som
stängde 0187:s runaway står kvar: man kan inte ärva sig fri från sin roll.
`bearer_p` utgår ur fenotypen, och index 43 är reserverat som
`_T_RESERVERAD_43`, så att övriga loci behåller sina nummer. `--stats` visar
kvoten bland levande mot det binomiala bruset i stället för Fisher-oraklet.

Det som ges upp är 0187:s idé att två kön skulle kunna uppstå ur locuset.
Beslutet om två givna kön gör den idén överspelad.

```
                        frö 1   frö 2   frö 3   frö 4   frö 5
bärarandel bland födda
  0238                  0,555   0,563   0,542   0,521   0,595
  0239                  0,494   0,489   0,478   0,487   0,478
bärarandel bland levande, min–max (månader med minst 20 djur)
  0238              0,11–0,63 0,20–0,64 0,28–0,60 0,00–0,59 0,38–0,80
  0239              0,08–0,55 0,11–0,52 0,36–0,57 0,27–0,52 0,14–0,55
utdöd (månad)
  0238                    100     110  lever (258)   79      87
  0239                     81      94     136   lever (40)  127
```

Bland döda är andelen 0,48–0,49, alltså samma som vid födseln. Kvoten bland
levande faller under 0,35 bara i kraschen, månad 45–65: bärarna svälter först
när dräktighet och laktation ska betalas ur en krympande föda. Det är en
verklig moderskostnad och inget fel i könsbestämningen.

Populationsutfallet ligger inom bruset: ett frö av fem lever vid månad 150,
som i 0238.

**Förbehåll.** Samlat är andelen bland födda 0,4866 av 6 548, −2,2 SD från 0,5,
och alla fem frön ligger under. Dragningen är `rng.random() < 0.5`, och ingen
mekanism för en systematisk avvikelse är hittad. Egen rad.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd, bärarandel 0,500
av 54.

### Två kön (0238)

*Dynamikändring. Underlag `runs/p238`, fem frön, 150 månader, mot 0237 i
`runs/p237`.*

Rollerna dras vid födseln och är komplementära, men `_try_mating` läste dem
aldrig. Uppmätt skedde 52–64 procent av parningarna inom samma roll, och när
två icke-bärare parade sig blev initiativtagaren dräktig. Bärarrollen var en
styrsignal och inget kön. Kommentaren hänvisade till en `_find_best_mate` som
inte längre finns.

Nu avvisas par med samma roll innan kompatibiliteten prövas. Parning sker
mellan hane och hona.

```
                         frö 1        frö 2   frö 3        frö 4        frö 5
parningar per 1 000 redo-tick
  0237                    14,2         12,5    11,2         22,3          8,7
  0238                     4,1          4,2     3,8          2,8          5,8
utdöd (månad)
  0237               lever (116)         89   lever (3)    lever (48)   lever (108)
  0238                     100          110   lever (258)       79           87
```

Parningarna per redo-tick faller till ungefär en fjärdedel, och fyra frön av
fem dör ut igen. Det är väntat i riktning men större än läckans storlek
förklarar ensam: över hälften av parningarna var tidigare inom samma roll, så
en halvering var att vänta. Trolig medverkande orsak är könskvoten. Med två
kön blir en skev bärarandel direkt en brist på partner för det talrikare
könet. Den mättes bara hos överlevande (0,29 i frö 3); egen rad.

**Förbehåll.** Ändringen är en rättelse enligt beslutet om två kön, inte en
förbättring av utfallet. Den gör modellen känsligare för könskvoten och för
att hitta partner, vilket gör regleringsarbetet (`docs/design-regleringen.md`)
och Fishers jämvikt viktigare.

### Partnerkanalen kräver komplementär roll (0237)

*Dynamikändring. Underlag `runs/p237`, fem frön, 150 månader, mot 0236 i
`runs/p236`.*

`_acquire_neighbours` gav ett parningsberett djur närmaste **villiga**
artfrände som träff, oavsett roll. Uppmätt pekade träffen på en komplementär
partner i 7 procent av redo-tickarna, fast en sådan fanns inom synhåll i 36.
Djuret låste på någon med samma roll, som det inte kan para sig med. Samma
princip som 0177: ett djur ska inte styra mot det omöjliga.

Nu räknas en kandidat som villig bara om den är i parningsläge **och** har
den andra rollen. Övriga kandidater läggs efter, som förut.

```
                         frö 1        frö 2   frö 3       frö 4       frö 5
utdöd (månad)
  0236                      82           91   lever (3)      102         128
  0237               lever (116)         89   lever (3)   lever (48)  lever (108)
parningar per 1 000 redo-tick
  0236                    20,7         18,7    16,4        52,8        26,5
  0237                    14,2         12,5    11,2        22,3         8,7
```

**Fyra frön av fem lever vid månad 150**, vilket ingen tidigare version
klarat. Kraschen är densamma. Det som ändras är svansen: efter kraschen hänger
populationerna kvar på 10–40 djur i flera år och växer sedan igen, i frö 1 till
637 djur och i frö 4 till 2 563. Rätt målval betyder mest när det finns få att
välja mellan, så utfallet är en räddning ur Allee-fällan och ingen reglering.
Boomen och kraschen upprepas.

Parningarna per redo-tick faller. Trolig orsak, inte mätt: parningen läser
ännu inte rollen (0238), så före 0237 räknades också parningar inom samma roll,
och de blir färre när kanalen styr mot den andra rollen.

**Förbehåll.** Bärarandelen hos de överlevande är 0,21, 0,67, 0,34 och 0,55,
långt från Fishers 0,5.

### Parningsläget låser på (0236)

*Dynamikändring. Underlag `runs/p236`, fem frön, 150 månader, mot 0235 i
`runs/reglering`.*

Ekolokaliseringens andra halva: glesa ping när inget är på gång, täta när
djuret har ett mål. Pingschemat hade bara den första. Grenen i `build_inputs`
som skulle tvinga tät sensing i parningsläge nollade nedräkningen först efter
cachevägen, och schemat skrev sedan över den. Den ändrade aldrig kadensen.

Nu nollas nedräkningen sist i `_update_sensing_schedule` när djuret är i
parningsläge, och den döda grenen är borttagen. Ett parningsberett djur pingar
varje tick. Energikostnaden är oförändrad, eftersom sinnena kostar per tick
sedan 0232; beräkningskostnaden mättes i experiment C till ungefär 2 µs per
agenttick.

```
                         frö 1   frö 2   frö 3   frö 4   frö 5
parningar per 1 000 redo-tick
  0235                    12,7    14,9    11,8    13,2    47,9
  0236                    20,7    18,7    16,4    52,8    26,5
utdöd (månad)
  0235                      85      82      93      84     103
  0236                      82      91   lever (3)   102     128
```

Effektiviteten stiger i fyra frön av fem. Populationsutfallet ligger inom
bruset: boomen och kraschen är desamma, och frö 4 boomade till 3 411 djur.

### Mätning: populationens reglering

*Utan kodändring. Protokoll och siffror i `docs/arkiv/regleringen.md`; prob och
rådata i `runs/reglering`, fem frön, 150 månader, HEAD 0235. Proben ändrar
inte banan: frö 1–3 bitidentiska med `runs/p235b` utom tidtagningen.*

Frågan var varför populationen boomar och kraschar, när det i naturen är
undantaget. Fyra hypoteser prövades.

**Konkurrensen är scramble.** Under kraschen förskjuts hela fördelningen av de
vuxnas intag i förhållande till basalen. I den värsta månaden efter toppen
ligger 30–50 procent av de vuxna under underhåll samtidigt. Ingen grupp
behåller tillgången.

**Dräktighetens fördröjning förklarar inte kraschen.** Dräktigheten är
0,8–1,0 månader, och floran per djur sjunker bara 2–15 procent mellan parning
och födsel.

**Ungarnas överlevnad är täthetsberoende men slår till sent.** 47–68 procent
lever tre månader i de glesa fröna, 14 procent i frö 5 med 5 400 djur.
Regleringen verkar genom att ungar föds och dör, inte genom att färre föds.
Mödrarna har median `E_frac` 0,95–0,99 vid parningen även under kraschen: i
en scramble är det alltid någon som är mätt, och det är den som parar sig.

**Livshistorien skenar under boomen.** I frö 5 krymper medianmassan från 0,37
till 0,02 kg, föräldrar föder vid 1,8 månaders ålder och 95–99 procent av
populationen är yngre än sex månader. Floran betas ner till en tiondel.

Slutsatsen är att modellen saknar contest, och att fortplantningen inte
reagerar på trängsel. Båda är öppna rader.

### Räckviddstaket bort (0235)

*Dynamikändring. Underlag `runs/p235b`, tre frön, 150 månader, mot baslinjen
och mot experiment B i `runs/sens-B`.*

`_update_sensing_schedule` kapade räckvidden för artfränder till `j_det + 3`
celler när en granne var nära och till **tre celler så fort föda fanns nära**,
vilket i en frodig värld är nästan jämt. Taket kom från strålmodellen, där det
sparade strålmarsch. Sedan 0085 hämtar `_acquire_neighbours` kandidaterna ut
till `r_top` oavsett tak och filtrerar efteråt, så taket sparade ingenting.

Taket, fältet `_sense_m_eff` och parametern `m_eff` till `_run_full_sensing`
är borttagna. I stället gäller djurets egen `ray_len_front`, samma tal som
taket gav i tomgångsläget (`m_full · ray_step`).

**Utfallet.** Experiment B i mätningen var samma mekanism, men satte fältet
först i `build_inputs`, efter grannsökningen, så dess första tick gick med den
gemensamma `r_front`. Banorna skiljer sig därför från första ticken, och de två
körningarna är oberoende realiseringar av samma ändring:

```
                     frö 1   frö 2   frö 3
parningar per 1 000 redo-tick
  baslinje             7,8    11,9     9,4
  B                   13,7    20,3    12,5
  0235                12,7    14,9    11,8
"ser ingen alls"
  baslinje            55 %    53 %    57 %
  B                   21 %    17 %    24 %
  0235                19 %    18 %    29 %
utdöd (månad)
  baslinje             105   överlever (34)   106
  B                    124      83            134
  0235                  85      82             93
```

Perceptionen förbättras i alla sex realiseringarna. Populationsutfallet gör
det inte säkert: samma mekanism gav utdöende vid månad 124 och 85 i frö 1.
Antalet parningar är i 0235 ungefär som i baslinjen (801 / 1 264 / 479 mot
748 / 1 261 / 446); effektiviteten per redo-tick stiger delvis för att
redo-tickarna blir färre.

**Förbehåll.** Tre frön räcker inte för att avgöra populationens öde; bruset
mellan realiseringar är minst fyrtio månader i utdödstid. Ändringen motiveras
av att en rest utan mekanism tas bort och att perceptionen blir mätbart
riktig, inte av populationsutfallet.

**Funnet på vägen.** Sektorpercepten och grannsökningens yttre radie läser
`ray_len_front` från det första djuret i listan och använder den för alla.
Egen rad.

**Rökprov:** `liten6` 400 tick frö 1, invariantsviten godkänd.

### Mätning: sensingen mot rörelsen

*Utan kodändring. Protokoll, siffror och förbehåll i
`docs/arkiv/sensingen-mot-rorelsen.md`; prober i `runs/p235`, experiment i
`runs/sens-A` till `runs/sens-D`.*

Frågan var om djuren ser varandra alls. Pingschemat sattes i 0102, när djuren
gick kortare steg; sedan 0219 går de ungefär tre cellbredder per tick.

**Normaltillståndet är en ping var tredje tick med 3 cellers räckvidd.** Föda
nära gäller nästan jämt och kapar räckvidden för artfränder till 3 celler, mot
synvidden 7–12. Av alla episoder där ett djur är inom en annans synvidd får två
av tre en ping, men bara en av fyra en ping som når målet.

**Pingtakten har ingen biologisk kostnad.** Sinnena kostar per tick sedan 0232,
oberoende av hur ofta djuret pingar; takten är en ren prestandaheuristik.

Facitexperimenten, parningar per 1 000 redo-tick över tre frön och kostnad i
µs per agenttick:

```
baslinje                                        7,8 – 11,9     27,8
B   full räckvidd                              12,5 – 20,3     26,0
C   B + låsning i parningsläge                 12,1 – 17,9     29,9
D   C + låsning på komplementär roll           15,4 – 24,3     36,1
A   alla pingar varje tick, full räckvidd      18,0 – 20,7     66,9   facit
```

Räckviddstaket står för en stor del av förlusten och kostar ingenting att ta
bort. Låsning hjälper först med rätt målval, och når då facit till en femtedel
av facits merkostnad.

**Utdöendet är inte löst.** Alla femton körningar boomar kring månad 20–30 och
kraschar. Bättre parning ger en större boom, och kraschen kvarstår.

### Falsifierat: uppvaktningsbromsen tar inte (försök, tillbakadraget)

*Dynamikändring, prövad och tillbakadragen. Skrivs in så att den inte prövas
om i samma form. Underlag `runs/p235`, tre frön, 150 månader, mot baslinjens
tre; försökets diff i `runs/p235/0235-forsok.diff`.*

**Hypotesen.** 0234 mätte att bara 0,88 procent av redo-tickarna har en
behörig partner inom `PP.mating_radius = 3,0`, och att parningen läser
`_cached_agent_hit`, den enda träffen från senaste sensingsvepet. Två klara
djur kan därför passera varandra innan något svep hittar. Närhet räcker inte,
de måste dröja kvar. Försöket lät farten skalas med `1 − närhet`, samma
närhetsfaktor som graderar parningsanspråket: full fart bortom fem celler,
halv vid tre, stillastående inom `attack_range`. Villkoret var att parningen
vunnit arbitreringen.

**Utfallet blev sämre eller oförändrat:**

```
                 baslinje                       uppvaktningsbroms
frö 1    utdöd 105 mån, topp 520, 748 parn.     utdöd  78 mån, topp 854, 1 126 parn.
frö 2    överlever (34), topp 662, 1 261        överlever (5), topp 573, 951
frö 3    utdöd 106 mån, topp 401, 446           utdöd  99 mån, topp 396, 566
```

Fler parningar i två frön, men utdöendet kom tidigare i alla tre, och i frö 1
följdes den högre toppen av en djupare krasch.

**Varför: bromsen sitter bakom en grind som nästan aldrig öppnas.**
Parningsanspråket vinner fortfarande 0,1 procent av tickarna, med
oförändrad medianstyrka 0,033. En probmätning på ren HEAD (samma scenario,
tre frön, 1 500 tick, `runs/p235/probe_parning.py`) visar att parningen
vinner i bara **5–9 procent** av de tick då en redo komplementär partner
står inom parningsavstånd. Flocken tar 35–42 procent och termoregleringen
28–39. Orsaken är närhetsrampen: den går från `attack_range` 1,5 till 5
celler, så vid parningsradien 3,0 är närheten 0,57. Med medeldriften 0,49
får anspråket poängen ≈ 0,56 mot flockens median 0,78.

Att dröja kvar lönar sig däremot. 74–76 procent av episoderna med en
komplementär partner inom tre celler varar en enda tick; av de episoder som
varar minst tre tick leder 49–79 procent till parning. Hypotesen håller alltså,
men mekanismen måste nå mötena, inte bara de tick parningen redan vinner.
Probmätningen fann därtill att sensingen och partnerkanalen tappar de flesta
mötena innan arbitreringen alls ställs inför dem; se mätningen av sensingen.

### Falsifierat: närhetsfaktorn var inte det bindande (försök, tillbakadraget)

*Dynamikändring, prövad och tillbakadragen. Skrivs in så att den inte prövas
om. Underlag `runs/p234`, tre frön, 150 månader, mot baslinjens tre.*

**Hypotesen.** 0233 mätte att parningsanspråket bär en närhetsfaktor som går
till noll vid fem celler medan partnern upptäcks ut till synvidden, 7–12
celler, och att medelavståndet till den upptäckta partnern är 9,36 celler.
Djuret såg alltså en partner och fick noll drivkraft att gå dit. Argumentet för
att ta bort faktorn var modellens eget: `narhet` hör till styrkan bara när
avståndet ändrar hur **brådskande** saken är, och födosöket är redan undantaget
på den grunden — *"avstånd till en födosignal minskar inte hungern"*. Avstånd
till en partner minskar inte heller parningslusten.

**Mekaniskt gjorde ändringen exakt vad den skulle.** Anspråkets styrka steg
från median 0,032 till 0,365, och det vann 0,5 procent av tickarna mot 0,1.

**Utfallet blev sämre.**

```
                     baslinje (0233)            0234 (utan närhetsfaktor)
  frö 1      utdöd 105 mån, topp 520        utdöd  97 mån, topp 364
  frö 2      ÖVERLEVER, 34 kvar, topp 662   utdöd  74 mån, topp 655
  frö 3      utdöd 106 mån, topp 401        utdöd  82 mån, topp 341
```

Alla tre dör ut, och tidigare. Inom frö 2, där allt annat är lika:

```
  parningar                 1 261  ->  1 030      −18 %
  utanför parningsradie      36,9 %  ->  45,3 %
  flockanspråket vann        48,2 %  ->  52,5 %
```

**Fler anspråk, mer styrning mot partners — och färre parningar.** Flockningen
trängdes inte undan; den vann till och med oftare.

**Varför.** Den faktiska parningen sker inom `PP.mating_radius = 3,0` celler,
inte inom de fem som närhetsrampen slutade vid. Med faktorn borta styr djuret
mot partners på upp till tolv cellers håll, och mediansteget är 2,06 celler —
en jakt på fyra till fem tick mot ett mål som självt rör sig. Tiden med
"partner upptäckt men utanför parningsradien" steg från 37 till 45 procent.
Förut levererade **flockningen** djuren till varandra inom parningsavstånd;
nu jagar de i stället och missar.

**Det pekar på nästa kandidat.** Parningsradien är 3,0 celler medan steget har
median 2,06 och p90 **10,6**: vart tionde steg är mer än tre gånger radien, så
ett par som borde mötas kan hoppa förbi varandra inom en enda tick.
Parningsprövningen sker en gång per tick, på slutpositionerna. Det är samma
fälla som 0219 fann för terrängen — steget var längre än synvidden — och som
där löstes med delsteg inom ticken. Egen rad i kön.

### Instrument: parningsanspråkets faktorer (0233)

Instrumentpatch, bitidentisk bana. Frågan kom ur baslinjen: faunan dör ut genom
parningsmisslyckande, och hypotesen var att den höjda farten brutit flockningen.

**Hypotesen är falsifierad.** Flockningen är bättre än någonsin, mätt i samma
scenario över tre versioner:

```
                          p219        p224      baslinje
  medelavstånd            10,58        5,76        6,06
  mot slumpfördelning     17,42       11,54       22,28
  klustring                1,6x        2,0x        3,7x
  någon inom synhåll      38,9 %      88,6 %      63,6 %
  mot slump               11,9 %      57,2 %       7,5 %
  förbättring mot slump    3,3x        1,5x        8,5x
  flockanspråkets styrka   0,623       0,711       0,781
```

Men parningsanspråket är det svagaste av åtta i alla tre, med oförändrad
styrka: 0,035 / 0,034 / 0,032, och vinner 0,1 procent av tickarna. Nio av tio
möten mellan klara djur ger ingen parning.

Anspråket är en produkt,
`styrka = tidsfaktor · min(massöverskott, reservandel) · närhet(avstånd)`,
och instrumentet loggar de råa insignalerna per tick — summan ägs fortfarande
av `styrning.parningsdrift`, så formeln finns på ett ställe. Ackumulering per
tick och inte ögonblicksbild, eftersom anspråket finns i 0,7 procent av
agenttickarna.

**Utfall**, `f6-256` frö 1 till utdöendet vid månad 104 (`runs/p233`):

```
  99 680 redo-tick, varav 4 819 med upptäckt partner        4,8 %
    medelavstånd till partnern      9,36 celler
    medelnärhet                     0,156
    medeldrift (inre)               0,491
    medelstyrka                     0,074
```

**Närheten stryper, inte driften.** Den inre drivkraften ligger på 0,49 — halv
kraft, rimligt. Men närhetsfaktorn ligger på 0,156, och den är noll så fort
partnern är längre bort än fem celler.

Och partnern **upptäcks ut till synvidden**: `best_mate` sätts ur sensingens
träff utan något avståndsfilter, alltså ut till 7–12 celler beroende på
sinnesnivå. `narhet(dist, attack_range=1,5, mate_search_radius=5,0)` går till
noll vid fem.

```
   avstånd    1,5    2,0    3,0    4,0    5,0   6–12
   närhet    1,000  0,857  0,571  0,286  0,000    0
```

Medelavståndet till den upptäckta partnern är 9,36 celler. **Djuret ser en
partner och får noll drivkraft att gå dit** i det stora flertalet fall — mellan
fem celler och synvidden finns en död zon där partnern är synlig men
ointressant. Namnet `mate_search_radius` antyder en sökradie, men den begränsar
ingen sökning: den är bara nollpunkten i närhetsrampen. Samma sorts
namn-mot-beteende-glapp som `weakness()` och `M_crit` i 0230.

Det andra ledet står kvar: **95,2 procent av alla redo-tick ser ingen behörig
partner alls.** Beredskapen är 14 procent och rollerna måste vara
komplementära, så kvadreringen biter före geometrin. Båda behöver åtgärdas,
men den döda zonen är ett mekaniskt fel och tas först.

**Bitprov:** ren HEAD mot arbetsträdet, `liten6` 400 tick frö 1. Världsloggen
bitidentisk, pop-loggens samtliga tidigare fält identiska, konsollen skiljer sig
bara på etiketten `rad population.py:4754` mot `4781` — samma antal anrop,
samma kilotal, samma andel.

### Baslinje: tre frön, 150 månader (mätning)

*Utan kodändring, efter 0232. `runs/baslinje`: `f6-256`, tre frön, 7 500 tick.
Syftet var att ge vattenarbetet ett referenstillstånd och att pröva om de
senaste patcharnas utfall håller i mer än ett frö.*

```
  frö 1: utdöd vid 105 mån   topp 520   2 417 döda   livslängd median 3,58
  frö 2: överlever, 34 kvar  topp 662   3 752 döda   livslängd median 2,98
  frö 3: utdöd vid 106 mån   topp 401   1 498 döda   livslängd median 4,40
```

**Två av tre frön dör ut.** Det är det viktigaste resultatet, och det syns inte
alls i de 36-månaderskörningar hela serien har mätt med.

#### Vad som håller och vad som inte gör det

```
  locus              frö 1   frö 2   frö 3    omdöme
  repair_capacity     1,50    1,30    1,37    reproducerbart
  sinnenas nivå          1       1       1    reproducerbart
  M_target            2,82    1,38    2,26    inte reproducerbart
```

`repair_capacity` landar i 1,30–1,50 i alla tre — åldrandeoptimumet från 0226,
0227 och 0230 håller. Sinnena landar på nivå 1 i alla tre, så 0232:s
stabiliserande selektion håller också.

**`M_target` gör det inte.** Spannet 1,38–2,82 mellan frön är större än
skillnaden mellan 0231 (2,97) och 0232 (2,10) som vi resonerade om. **Båda de
talen var brus.** Varje slutsats om kroppsstorlekens jämvikt som dragits ur ett
enskilt 36-månadersfrö i den här serien måste därmed betraktas som obekräftad.

#### Utdöendet är parningsmisslyckande, inte svält

Floran är riklig hela tiden och *återhämtar sig*: 241 000 plantor faller till
~125 000 vid månad 50 och stiger sedan till 157 000–171 000 vid månad 150.
Världen har mat.

Nedgångens form i frö 1:

```
   t= 60,6  pop= 42  föd/mån  5,0  död/mån  2,0   M median 0,535
   t= 72,7  pop= 54  föd/mån 16,7  död/mån  9,8   M median 0,491
   t= 85,0  pop= 17  föd/mån  4,9  död/mån  2,9   M median 0,650
   t= 90,1  pop=  9  föd/mån  0,0  död/mån  6,9   M median 0,756
   t= 96,2  pop=  2  föd/mån  0,0  död/mån  0,0   M median 0,806
   t=103,3  pop=  1  föd/mån  0,0  död/mån  1,0   M median 1,050
```

**Under sjutton djur upphör födslarna helt**, tjugo månader före det sista
dödsfallet, medan de överlevande är de största och fetaste i hela körningen.
De svälter inte — de hittar inte varandra.

Talen bekräftar det. `mate_search_radius = 5,0` celler mot medelavståndet till
närmaste artfrände vid slumpmässig fördelning i 65 536 celler:

```
   520 djur (toppen)    5,6 celler     precis inom radien
   200 djur             9,1            utanför
    50 djur            18,1            fyra gånger radien
    17 djur            31,0            sex gånger
```

Beståndet är alltså **bara vid parningstäthet i sina toppar**. Flockningen
räddar det däremellan, men under ett par hundra individer räcker inte den
heller. Det är en Allee-effekt, och den förklarar varför boom-bust-cykeln inte
är stabil utan en absorberande vägg: varje dal är en chansning, och två av tre
frön förlorar den.

Det kopplar ihop tre rader som legat öppna sedan p97: att den effektiva
populationsstorleken mättes till fem, att 48 procent av de reproduktivt klara
tickarna är "utanför parningsradie", och att 20 procent inte ser någon alls.

#### Vad mätningen inte kan säga

**Om utdöendet är nytt.** `runs/p224-lang` överlevde 150 månader, men det var
ett frö och före åldrandeserien. Utan samma trefrökörning på 0224 går det inte
att avgöra om 0226–0232 orsakade det eller om mönstret fanns hela tiden och
p224-lang bara hade tur. Den kontrollen kostar tio minuter och bör göras före
någon slutsats dras om serien.

### Sinnenas kostnad härleds (0232)

Dynamikändring. `sense_cost_L1..L3 = 0,2 / 0,5 / 1,0` var i joule per kilo och
tidsenhet, mot en basal på 9e6 J per kg^0,75. Nivå 3 kostade därmed **0,000013
procent av basalomsättningen** — ett enhetsfel på sju tiopotenser, och sinnena
var i praktiken gratis.

**Härledningen.** Sinnesapparaten är nervvävnad, vars massaspecifika
ämnesomsättning ligger omkring tjugo gånger kroppens genomsnitt. En
uppgradering som fyrdubblar provtagningen motsvarar i storleksordningen en
fjärdedels hjärna extra, alltså ~0,25 procent av kroppsmassan, och
`0,25 % · 20 = 5 %` av basalen. Det är ankaret för nivå 3. Nivåerna emellan
skalar med vad de faktiskt köper — antalet prov per skanning, strålar gånger
räckvidd, räknat som tillägg över nivå 0:

```
   nivå 0   12 strålar x  7,0 celler =  84 prov   tillägg    0    0,00 %
   nivå 1   16 x  8,0                = 128        tillägg   44    0,73 %
   nivå 2   24 x 10,0                = 240        tillägg  156    2,60 %
   nivå 3   32 x 12,0                = 384        tillägg  300    5,00 %
```

Tabellen räknas ur samma tal som `_apply_sense_to_AP` sätter, så kostnaden och
förmågan kan inte glida isär. Att uttrycka den som **andel av basalen** rättar
också massberoendet: nervvävnad skalar som `M^0,75` (Jerison), inte som `M^1`.
Den gamla formen gjorde sinnena relativt dyrare för stora kroppar, alltså åt
fel håll.

**Rättelse av vad jag sa efter 0230.** Jag skrev att `sense_strength` nålas mot
nivå 3. Det stämde i p230 men inte i p231:

```
  sense_strength per fjärdedel
    p230 (gratis)   0,462  0,462  0,958  0,957
    p231 (gratis)   0,503  0,222  0,156  0,096
    p232 (kostar)   0,480  0,378  0,370  0,377
```

Två körningar utan kostnad, två **motsatta** riktningar. Det är inte nålning
utan **fri drift**, vilket är den riktiga signaturen för en trait utan
selektion. Med kostnaden på plats stabiliseras den i stället på 0,377 och
ligger still genom tre fjärdedelar — alltså nivå 1, den blygsamma
uppgraderingen. Stabiliserande selektion, inte en vägg och inte brus.

**Utfall**, `f6-256` frö 1 till månad 36 (`runs/p232`) mot 0231:

```
                        0231        0232
  bestånd                128         158
  toppbestånd            750         520
  dödsfall             1 535       1 220
  livslängd median      3,86 mån    4,08 mån
  kroppsmassa p50       0,561       0,487
  M_target              2,968       2,095
```

`M_target` ligger dessutom helt still på 2,095 från första fjärdedelen, mot
0231:s vandring upp till 2,968.

I `liten6`: 2 018/1 373/1 751 djurmånader mot 0231:s 2 003/2 014/1 169, utdöd i
alla tre frön.

Invariantsviten godkänd i alla fyra körningar.

### Fostret bärs (0231)

Dynamikändring. Raden fanns men läste en konstant som aldrig lades till:

```python
    _gest_burden = float(getattr(AP, "gestation_mass_burden", 0.0))
    M_carry += _gest_burden * max(0.0, self.M_fetus_wet())      # alltid 0
```

`M_wet()` räknar uttryckligen "utan foster", så **en dräktig hona bar ingenting
extra** i basal, värmeledning eller termoreglering. Uppmätt i p230 var en full
kull 1,179 kg våt mot en mor på 0,924 vid reproduktionströskeln — **128 procent
av hennes egen kropp, buren gratis.**

Ingen konstant återinförs: buren massa är buren massa, faktorn är ett. Samma
princip som reserven fick, och samma som kväveförrådet fick i 0222.

**`gestation_P_overhead_per_kg` återinförs inte heller.** Går fostret in i
`M_carry` får det sitt underhåll via Kleiber på summan, och en egen post vore
samma vävnad två gånger — samma dubbelbokföring som 0212 rättade i
termoregleringen och 0226 i omsättningen. Kleiber på (mor + foster) är dessutom
rätt form: exponenten 0,75 gör fostret billigare att underhålla inuti en större
kropp än fristående, vilket är vad delad cirkulation och delad värmebalans
innebär.

**Utfall**, `f6-256` frö 1 till månad 36 (`runs/p231`) mot 0230:

```
                        0230        0231
  bestånd                164         128
  toppbestånd          1 192         750
  dödsfall             5 605       1 535
  livslängd median      1,58 mån    3,86 mån
  kroppsmassa p50       0,112       0,561
```

**Jämviktsmassan nära fördubblas.** `M_target` bland födda:

```
  0227 (med den falska bromsen)  2,008  2,773  2,954  2,952
  0230 (bromsen borttagen)       2,021  1,579  1,571  1,574
  0231 (fostret bärs)            1,998  2,773  2,968  2,968
```

Mekanismen är allometrisk och inte en motkraft: `child_M` är absolut, så ett
foster av given massa är en **mindre andel** av en större mor. Den lilla modern
krossas av att bära 128 procent av sig själv; den stora bär proportionellt
mindre. Att neonatmassan skalar underlinjärt mot moderns är ett av de klassiska
skälen till stor kroppsstorlek i verkligheten, och här faller trycket ut av sig
självt. `child_M` följer med uppåt, 0,236 → 0,391.

**Noterbart:** 0231 landar på 2,968 och 0227 på 2,952. Den falska bromsen och
den riktiga mekanismen ger alltså samma jämvikt — men bara den ena är
försvarbar. Att talen sammanfaller kan vara en slump på ett frö, och det ska
prövas i baslinjekörningen.

I `liten6`: 2 003/2 014/1 169 djurmånader mot 0230:s 1 788/2 853/1 069, utdöd i
alla tre frön.

Invariantsviten godkänd i alla fyra körningar.

### `weakness()` mäter mot kroppens egen topp (0230)

Dynamikändring, rättelse funnen i 0229. Funktionen hette kondition men var det
inte:

```
    weakness() = clamp(M / M_crit, 0, 1)        M_crit = 0,50
```

**`M_crit` är en absolut konstant, så det här är ett storleksmått och inte ett
konditionsmått.** Varje kropp under tröskeln var permanent "svag" oavsett hur
välnärd den var: en frisk nyfödd på 25 gram gick i 28,7 procent av full fart
medan en utsvulten vuxen på 1,9 kg gick i full.

Konstanten bar dessutom ett **enhetsfel sedan 0216**: `AgentParams` massor är
våt levande massa, men jämförelsen gjordes mot `self.M`, som är torrsubstans.
Tröskeln var alltså 0,50 kg torrt, alltså 1,85 kg vått — nära fyra gånger det
avsedda. `weakness()` missades när kroppen blev torrsubstans.

Referensen är nu kroppens egen topp, samma som svältskadan använder sedan p179,
och samma ramp: full kondition vid och över `starve_mass_ok_frac`, noll vid och
under `starve_mass_crit_frac`. Formen ägs av `styrning.massunderskott`, så de
två kan inte glida isär. `M_crit` är borttagen.

**Utfall**, `f6-256` frö 1 till månad 36 (`runs/p230`) mot 0229:

```
                        0229        0230
  bestånd                131         164
  toppbestånd            407       1 192
  dödsfall             1 139       5 605
  därav skada            4,7 %       0,8 %
  livslängd median      2,82 mån    1,58 mån
  kroppsmassa p50       0,528      0,112
```

**Felet var en dold broms på storleksaxeln.** `M_target` bland födda:

```
  0227   2,008  2,773  2,954  2,952
  0229   1,945  2,021  2,749  2,546
  0230   2,021  1,579  1,571  1,574
```

Med den absoluta tröskeln på plats straffades varje liten kropp med nedsatt
rörelseförmåga, vilket sköt jämvikten uppåt. Utan den landar `M_target` på
**1,574** — och stannar där från andra fjärdedelen, alltså ett inre värde och
inte en vägg. Jämviktsmassan halveras, omsättningen mångdubblas och livslängden
faller.

**Det gör inte bromsen försvarbar.** Den var en konstant som dokumenterades som
kondition och verkade som storlek, och den hörde till samma familj som
`docs/arkiv/revision-storleksskalningen.md` katalogiserade. Men resultatet visar att
modellens jämviktsmassa hängde på den, och frågan om vad som *ska* sätta nivån
är därmed öppen igen — egen rad i kön.

**Åldrandet är opåverkat.** `repair_capacity` ligger på 1,25 mot 0229:s 1,43
och 0227:s 1,21 — samma granne i tre körningar med tre olika omgivningar. Det
optimumet är robust.

I `liten6`: 1 788/2 853/1 069 djurmånader mot 0229:s 1 711/1 294/820, utdöd i
alla tre frön. Frö 2 sticker ut med 897 födslar mot 195.

Invariantsviten godkänd i alla fyra körningar.

### Skadan sänker farten: åldrandet dödar genom svälten (0229)

Dynamikändring, steg 3 och sista i `docs/arkiv/aldrandet.md`. Efter 0226 bar `A`
åldrandet men rörde ingenting utom dödströskeln — alltså just den väg verkliga
djur inte tar. Vilda djur dör nästan aldrig av ålderdom; de dör av svält eller
predation, **för att åldrandet gjorde dem sämre på att undvika det.**

Ny accessor `Body.funktionell_andel() = 1 − (D + A)/D_max`. Formen är härledd
och inte kalibrerad: `D` och `A` *är* den andel av vävnaden som inte gör sitt
jobb, och `D_max` är per definition den andel som är oförenlig med liv. Vid
dödströskeln är faktorn noll, samma villkor som dödsvillkoret läser — de två
kan inte glida isär.

Faktorn sänker både marschfarten och födosökets bansträcka, och bansträckan
sätter betesytan sedan 0223. Kedjan går därmed hela vägen i den kanal som redan
bär nästan alla dödsfall:

```
   skada upp -> fart ned -> bansträcka ned -> betesyta ned -> svält
```

**Mätningen hittade ett fel på vägen.** Första försöket lät bansträckan läsa
hela `move_factor()`, alltså avmagring gånger skada. Men `weakness()` jämför
massan med den **absoluta** konstanten `M_crit = 0,5 kg` torrsubstans — det är
inte ett avmagringsmått utan ett dolt storleksmått, och varje kropp under
1,85 kg våt är permanent "svag". En nyfödd på 25 gram fick 28,7 procent av
bansträckan. Uppmätt föll medianlivslängden från 3,82 till **1,03 månader**
medan dödsfallen fyrdubblades till 3 936. Bansträckan läser därför
`funktionell_andel()` ensam. Att `weakness()` är ett storleksmått förklätt till
konditionsmått är en egen rad i kön — den ska mäta mot kroppens egen topp, som
svältskadan gör sedan p179.

**Utfall**, `f6-256` frö 1 till månad 36 (`runs/p229`) mot 0227:

```
                        0227        0229
  bestånd                122         131
  toppbestånd            485         407
  dödsfall               976       1 139
  därav skada           10,8 %       4,7 %
  livslängd median      3,82 mån    2,82 mån
  A p90                 0,595       0,078
```

**Åldrandet syns nu i svältkanalen i stället för i tröskeln.** Andelen dödsfall
märkta "skada" halveras, och `A` slutar ackumuleras till höga värden — ett djur
vars vävnad börjar svikta betar mindre och svälter innan skadan hinner nå taket.
Det är precis vad steget skulle åstadkomma.

**Och Gompertz-formen faller ut som utfall.** Åldersspecifik dödsrisk per månad:

```
  ålder            0–2    2–4    4–6    6–9   9–12  12–18  18–24  24–60
  p224 utan        0,284  0,169  0,248  0,245  0,124  0,101  0,160  0,175
  p227 tröskel     0,211  0,165  0,243  0,196  0,099  0,114  0,270  0,242
  p229 nedsättning 0,270  0,219  0,209  0,246  0,102  0,157  0,236  0,313
```

Efter ungdomsfasen stiger risken **monotont** i 0229 — 0,102 → 0,157 → 0,236 →
0,313, alltså tre gånger från botten — medan p224 utan åldrande är platt och
brusig och p227 stiger men faller tillbaka i sista intervallet. Ingen
Gompertz-formel är inmatad någonstans; kurvan är vad mekanismen producerar.

I `liten6` ligger utfallet inom frönas spridning: 1 711/1 294/820 djurmånader
mot 0227:s 1 538/1 332/1 147, utdöd i alla tre frön.

Därmed är `docs/arkiv/aldrandet.md` genomförd i sin helhet.

Invariantsviten godkänd i alla fyra körningar.

### Omsättningskapacitetens intervall ankras om (0227)

Dynamikändring, följdrättelse till 0226. Locus bytte innebörd — från en absolut
reparationstakt till **andelen av den proteinomsättning kroppen behöver** — men
intervallet 0,10–1,50 följde med oförändrat och betydde därför plötsligt något
annat. Ett värde under ett är ett djur som kroniskt underhåller sig för lite.

Golvet härleds ur livscykeln. Åldrandeklockan vid kapacitet `c < 1` är
`1 / (Φ · (1 − c·(1 − f_irr)))`:

```
   kapacitet   tid till A = 1
     0,85          6,9 mån     hinner inte mogna
     0,90         10,3         knappt, bara den tidigast mogna
     0,95         20,0         mognad (median 12) plus dräktighet (2)
     0,97         32,1
```

**0,95 är den snabbaste åldrandeklocka som fortfarande låter medianindividen
reproducera sig.** Under den är genotypen inte en strategi utan ett dödfall.
Taket 1,60 ligger över det uppmätta optimumet: ovanför ett äts kapaciteten upp
av slitaget, och `ln(c)/(repair_W_decay · wear_a0)` ger 13,8 månader orörd vid
1,281 och 26,1 vid 1,60.

**Utfall.** `liten6`, tre frön, djurmånader:

```
  0224 (före åldrandet)   1 640 / 1 505 / 1 589
  0226                      205 /   228 / 1 071     utdöd 22 och 28 mån
  0227                    1 538 / 1 332 / 1 147
```

Beståndet är tillbaka på nivån före åldrandet. Det bekräftar diagnosen: 0226:s
ras i `liten6` var grundaruppsättningen och inte mekanismen.

`f6-256` frö 1 till månad 36:

```
                        0226        0227
  bestånd                139         122
  toppbestånd            406         485
  dödsfall               470         976
  därav skada           17,7 %      10,8 %
  livslängd median      3,62 mån    3,82 mån
  u                     0,990       0,963
  A p90                 0,127       0,595
```

**Optimumet bekräftas från ett annat håll.** `repair_capacity` går
1,276 → 1,267 → 1,218 → **1,207** och stannar där — inte vid taket. I 0226,
med intervallet 0,10–1,50 och en helt annan startfördelning, landade den på
1,281. Två olika avbildningar, samma granne. Det är starkare belägg för ett
verkligt inre optimum än en enskild körning kan ge, och farhågan att ett smalt
intervall skulle nåla axeln mot taket besannades inte.

`A` i p90 stiger från 0,127 till 0,595: åldrandet syns nu i den övre svansen,
alltså hos de gamla, vilket är där det hör hemma.

Invariantsviten godkänd i alla fyra körningar.

### De två flödena: omsättningen och den irreversibla skadan (0226)

Dynamikändring, steg 2 i `docs/arkiv/aldrandet.md`. Kroppen bär nu två flöden i
stället för ett.

**Omsättningen ligger inom basalen.** `k_basal` är Kleiber och innehåller redan
proteinomsättningen, så en egen post ovanpå vore samma dubbelbokföring som 0212
rättade i termoregleringen. I stället:

```
    Φ = andel · basal / (M · E_synt)          andel = 0,11 av BMR
    u = min(1, repair_capacity · e^(−repair_W_decay · W))
    out_basal *= (1 − andel · (1 − u))
    dA        = dt · Φ · (1 − u · (1 − f_irr))       f_irr = 0,0031
```

`repair_capacity` är **dimensionslöst** sedan nu: andel av den omsättning
kroppen behöver, inte en absolut takt. Det tar bort skalkrocken 0225 mätte, där
taket 0,10–1,50 var ett omsättningstal medan inflödet 0,0013 var ett
åldrandetal. Den som utför mindre omsättning betalar mindre basal och betalar i
stället med skada som aldrig lagas — *disposable soma*, med avvägning åt båda
håll.

**`A` är ett nytt tillstånd.** `D` är akut, reparerbar skada — ansträngning,
svält, kyla — och återställs som förut. `A` återställs aldrig. Dödströskeln
läser summan. `dD_age` utgår: den var en andra, parallell åldrandeklocka.

**Utfall**, `f6-256` frö 1 till månad 36 (`runs/p226`) mot 0224:

```
                           0224        0226
  bestånd vid månad 36      128         139
  toppbestånd               436         406
  dödsfall totalt         1 530         470
  därav skada                 3          83   (0,2 % -> 17,7 %)
  livslängd median         3,00 mån    3,62 mån
  Φ                           —        0,945 /mån
  u                           —        0,990
  A median / p90              —        0,023 / 0,128
```

**Åldrandet biter, och beståndet bär det.** Antalet dödsfall faller till en
tredjedel medan beståndet är oförändrat — djuren lever längre — och nästan var
femte dödsfall är nu skada i stället för ett av femhundra. Φ landar på 0,945
per månad, mitt i vad härledningen förutsade.

**Avvägningen fungerar, och den har ett inre optimum.** `repair_capacity` går
från 0,863 till **1,281** och stannar där — inte vid taket 1,50. Under 1,0
sparar man basal men ackumulerar skada; över 1,0 betalar man full basal och
köper tid innan slitaget eroderar kapaciteten under ett. Vid 1,281 dröjer det
`ln(1,281)/0,018 ≈ 14 månader` innan nedgången börjar. Det är första gången en
livshistorieaxel i modellen hittar ett inre optimum i stället för en vägg.

**Priset syns i `liten6`:** 205/228/1 071 djurmånader mot 0224:s
1 640/1 505/1 589, och utdöd i två frön inom 22 respektive 28 månader.
Orsaken är att `repair_capacity`-intervallet 0,10–1,50 numera betyder *andel av
behövd omsättning*, så grundare under ~0,9 är icke-livsdugliga genotyper som
slås ut de första månaderna. I `f6-256` med 80 grundare överlever tillräckligt
många för att selektionen ska hinna arbeta; i `liten6` med 40 gör den inte
alltid det. Intervallet ska ankras om — egen rad i kön, egen patch.

`k_age0`, `k_age1` och `k_ageD` har inga läsare kvar. Städas separat.

Invariantsviten godkänd i alla fyra körningar.

### Instrument: slitage, skada och reparation per massakvintil (0225)

Instrumentpatch, bitidentisk bana. Steg 1 i `docs/arkiv/aldrandet.md`. Loggen bar
`D` som aggregat och `W` inte alls, och kunde därför inte svara på *varför*
ingenting lagas. Nu skrivs, när en pop-logg är kopplad:

- `median_W`, `p10_W`, `p90_W` — slitaget fanns inte i loggen alls.
- Per massakvintil: `qN_n`, `qN_M`, `qN_D`, `qN_W`, `qN_alder` och de fem
  skadetermerna. Kvintilerna behövs för allometrin — klockan ska gå som
  `M^−0,25`, alltså fortare hos små kroppar, och ett aggregat över ett bestånd
  som domineras av nyfödda döljer det.
- `rep_R_onskad`, `rep_R_max_dt`, `rep_R_gjord`, `rep_E_behov`,
  `rep_E_betald`, `rep_tak_band`, `rep_skada_band` — reparationens tre
  kapningar var för sig.

**Instrumentet svarade direkt på frågan det byggdes för.** Första körningen,
`liten6` 400 tick:

```
  rep_R_onskad   8,05        efterfrågan före kapning
  rep_R_max_dt   1,43        kapad mot taket        -> band i 100,0 % av kropparna
  rep_R_gjord    0,185       kapad mot befintlig skada -> band i 95,5 %
  rep_E_behov = rep_E_betald                        -> energin band aldrig
```

Efterfrågan överstiger taket 5,6 gånger, och taket överstiger det som faktiskt
görs 7,7 gånger — för att det inte finns något att laga. **Den bindande
restriktionen är skadan själv.** Energi och kapacitet är båda rikliga. Det
bekräftar diagnosen: systemet är inflödessvultet, inte kapacitets- eller
energibegränsat, och det är inflödet steg 2 ska rätta.

Kvintilerna visar också att `W` följer åldern som avsett (0,149 i minsta
kvintilen mot 1,705 i största) och att `dD_met` per djur faller med massan
medan `dD_age` stiger — den senare för att den drivs av ålder och de stora
djuren är gamla, vilket är just den dubbla ägarskapet skissen vill bort ifrån.

**Bitprov:** ren HEAD mot arbetsträdet, `liten6` 400 tick frö 1, med pop- och
världslogg på båda sidor. Världsloggen bitidentisk, pop-loggens samtliga
tidigare fält identiska över alla åtta poster, och konsollen skiljer sig på en
enda rad: etiketten `rad population.py:4682` mot `4748` i reservuttagstabellen,
som namnger ett anropsställe med sitt radnummer. Samma antal anrop, samma
kilotal, samma andel. Instrumentet ligger bakom `_emit_wanted`, så det kostar
ingenting när ingen pop-logg är kopplad.

### 150 månader i `f6-256`, och varför skadesystemet aldrig biter (mätning)

*Två mätningar utan kodändring efter 0224. Underlag `runs/p224-lang` — ett frö,
7 500 tick = 150 månader, full loggning — plus läsning av skade- och
reparationsvägen i `agent.py`.*

**Beståndet överlever, men genom en flaskhals som nästan tog det.**

```
  mån    0– 36:  pop  78–436,  median 221    M median 0,261
  mån   36– 72:  pop   9–198,  median  59    M median 0,501
  mån   72–111:  pop   7– 36,  median  17    M median 0,467
  mån  111–150:  pop  25–178,  median 121    M median 0,259
```

Fyra faser: boomcykler med årsperiod, ett långt fall till **sju individer** vid
månad 76, tre år i flaskhalsen, och därefter återhämtning till 178 och
stigande. I mittfasen stiger medianmassan till 0,95 kg och medianenergin till
27 MJ — de som blir kvar är stora, feta vuxna som inte reproducerar sig nog.
**Detta falsifierar raden om att faunan inte bär sig i `f6-256`.**

**Floran når jämvikt.** 241 838 → 112 647 plantor vid månad 76, sedan tillbaka
till 135 806 och stabilt kring 168 000 kg; fri näring planar ut kring 3 500 kg.
Det är första körningen i serien som når något stationärt, och tidsskalan
60–75 månader är den `f6-256-utan-fauna.yaml` förutsade för såddrelaxationen.

**`M_target` går till 3,645 och fryser** — men p10–p90 spänner 0,02 kg efter
månad 75. Det är en flaskhals på sju individer, alltså drift och inte
selektion. Frågan om optimum eller spegelvänd rusning kan inte avgöras på ett
frö.

#### Dödligheten har en kanal

```
  dödsorsak, 150 månader      svält  3 188      skada  4      hazard  0
  livslängd                   median 2,86 mån   p90 10,47    max 72,54
```

Hela skade- och reparationsapparaten — åldrande, kyla, metabol stress,
svältskada, reparation, smärta — dödar **fyra djur av 3 192**. `D` har medianen
0,0000 genom hela körningen och når som mest 0,1437 av taket 1,0. Tre öppna
rader har pekat på detta från var sitt håll sedan 0179 utan att kopplas ihop.

Talen visar att det inte är marginellt:

```
  skadeinflöde per agenttick    median 2,7e−05   max 3,2e−05
    -> per månad                median 0,0013    max 0,0016    (D_max = 1,0)
  reparationens tak per månad   0,10 – 1,50      (traitintervallet)
```

**Den svagast möjliga genotypen reparerar 77 gånger snabbare än skadan
uppstår.** Och med reparationen helt avstängd tar det **745 månader** att nå
`D_max` vid medianinflödet. Uppmätt medianlivslängd är 2,86 månader.

Orsaken är att klockan är kalibrerad för fel tidsskala. Kommentaren vid
`repair_capacity` säger att kalibreringen siktade på död vid 153 månader vid
`repair_capacity` 0,15–0,80. Djuren lever 2,86 månader i median och 10,5 i
p90 — **klockan är 53 gånger för långsam** mot den livslängd världen faktiskt
ger.

Dessutom: `death_h_base = 0` och `death_h_age = 0`, så den stokastiska
hazarden drivs **enbart** av `D` (`death_h_D = 0,01 · d_norm`). Med `D ≈ 0,001`
är den ~1e−5 per månad. **Det finns alltså ingen åldersberoende dödlighet alls
i modellen** — varken via skada eller via hazard.

#### Följden för storleksserien

`docs/arkiv/revision-storleksskalningen.md` har rättelse 3 som "åldrandet skalar med
massan, `k_age1 ∝ M^−0,25`". **Den kan inte mätas i det här läget.** Att skala
en term som bidrar med fyra dödsfall av 3 192 ger inget utfall oavsett hur rätt
skalningen är.

Det förklarar troligen också varför storleksaxeln rusar åt båda hållen. Dör man
aldrig av ålder sätts livslängden enbart av om man kan fortsätta äta, och då
saknar kroppsstorleken sin viktigaste avvägning: ett stort djur ska betala med
långsam mognad och vinna på långt liv. Här finns bara den ena sidan i taget,
beroende på vilka termer som råkar skala rätt.

**Ordningen ändras därför:** dödligheten före rättelse 3 och 4. Frågan att
besvara först är vilken av de tre som ska bära ålderdomen — skadeinflödet,
reparationens tak, eller en egen ålderstermin i hazarden — och den ska
besvaras med härledning och inte med en faktor 53.

### Fosterbygget skalar med moderns ämnesomsättning (0224)

Dynamikändring, rättelse 2 av 4 ur `docs/arkiv/revision-storleksskalningen.md`.
`gestation_growth_kg_per_s = 0,085` var massfri, och dräktighetens längd är
`M_foster / takt`. Fostermassan följer `child_M`, som skalar med moderns
storlek, så **dräktigheten gick som `M^1`**: halverad kropp gav halverad
dräktighet, mot sexton procents förkortning hos verkliga däggdjur. Fosterbygget
är anabolt arbete ur moderns budget, så takten följer nu den budgeten:

```
    takt(M) = gestation_growth_kg_per_s · (M_mager_våt / 1,2 kg)^0,75
```

Med fostermassa `∝ M` blir dräktigheten `∝ M^0,25`. Referensmassan är densamma
som 0223 gav bansträckan, så dräktigheten är oförändrad vid mediankroppen.
Storheten har två läsare — fosterbygget i `Body.step` och avsvalningens längd i
`Population._avsvalning` — och båda går genom `Body.gest_rate()`; annars skulle
en liten hona få sin avsvalning räknad på en kropp hon inte har.

```
   M (ts)   M (våt)   takt kg/mån   dräktighet    (förut)
    0,011    0,041      0,0067         7,73 mån     0,61
    0,050    0,185      0,0209         3,82         0,94
    0,150    0,556      0,0477         2,52         1,41
    0,500    1,852      0,1177         1,95         2,71
    1,000    3,704      0,1979         1,77         4,12
```

**Utfall**, `f6-256` frö 1 till månad 36 (`runs/p224`), hela serien:

```
                      p219 baslinje    0222      0223      0224
  bestånd vid mån 36        ~50        5 935      492       128
  toppbestånd                350       5 935*     983       436
  kroppsmassa p50          0,485 kg    0,011     0,013     0,493
  kroppsmassa p90          0,786 kg    0,042     0,558     0,876
  energi, median            9,3 MJ      0,2       0,35       8,7
  bete per kg djur          10,6        31,8      14,2      10,5
  median mellan kullar     10,72 mån    1,44      1,60     10,92
                                   * steg fortfarande
```

**Allt är tillbaka på baslinjens skala — men nu av mekanism och inte av
artefakt.** Medianmassan 0,493 mot baslinjens 0,485, betet per kilo 10,5 mot
10,6, energin 8,7 MJ mot 9,3. Skillnaden mot 0219 är att talen nu följer av
allometri i stället för av en kvävepool som rymde två tick.

**Och storleksglidningen vänder.** `M_target` bland födda stiger i stället för
att falla:

```
  f6-256, median per fjärdedel        0223                    0224
    M_target       1,266  1,666  0,358  0,359    1,635  2,021  2,077  3,013
    M_repro_min    0,350  0,489  0,057  0,057    0,350  0,478  0,405  0,670
    child_M        0,187  0,237  0,053  0,052    0,214  0,293  0,293  0,402
```

Det är den starkaste bekräftelsen hittills på att gradienten nedåt var
modellens egen: en enda term rättad efter allometrin, och riktningen byter
tecken.

**Men det är inte en seger att fira än.** `M_target` står på 3,013 av taket 4,0
och steg fortfarande i sista fjärdedelen. Antingen är det ett optimum som ännu
inte nåtts, eller så är det den **spegelvända rusningen** — och de två
kvarvarande rättelserna är just de som skulle göra stora kroppar dyra respektive
billiga: åldrandet är fortfarande massfritt, så en stor kropp får inte den
längre livslängd den ska ha, och mognadsåldern är ett fritt locus. Frågan avgörs
av rättelse 3 och 4 plus en körning som är längre än tre år. Egen rad i kön.

I `liten6` ligger utfallet inom frönas spridning: 1 640/1 505/1 589 djurmånader
mot 0223:s 2 204/1 323/1 431, utdöd i alla tre frön men senare i två av dem
(54/37/57 mot 48/43/40 månader). Scenariot relaxerar fortfarande från sin sådd
och säger ingenting om bärkraften.

Invariantsviten godkänd i alla fyra körningar.

### Födosökets bansträcka skalar med kroppen (0223)

Dynamikändring, rättelse 1 av 4 ur `docs/arkiv/revision-storleksskalningen.md`.
`forage_path_rate = 4 340` lu/månad var massfri — en fyrtiogramsunge vandrade
lika långt som en tvåkilos vuxen — och matade både betesytan och
rörelsearbetet. Nu

```
    L(M) = forage_path_rate · dt · (M_mager_våt / 1,2 kg)^0,25
```

efter dagsvandringens allometri hos växtätare (Garland 1983). Referensmassan är
den `forage_path_rate` en gång kalibrerades vid, så banan är oförändrad vid
1,2 kg. Båda läsarna går genom `Agent._bansträcka`, så att de inte kan glida
isär — det var just det de hade gjort sedan 0219, när marschfarten härleddes
till `M^0,2` medan den större av modellens två sträckor lämnades som ett tal.

Betesyta per enhet underhåll:

```
   M (ts)   yta/basal före   efter
    0,011       144,1         61,9
    0,050        76,7         48,1
    0,150        48,5         40,0
    0,500        29,4         32,8
    1,000        22,0         29,2
   exponent     M^−0,415     M^−0,167
```

**Utfall**, `f6-256` frö 1 till månad 36 (`runs/p223`), mot 0222:

```
                            0222        0223        (0219 baslinje)
  bestånd vid månad 36      5 935         492            ~50
  toppbestånd               5 935*        983
  kroppsmassa p90          0,042 kg    0,558 kg       0,786 kg
  bete                     4 260 kg/mån  833          243
  bete per kg djur          31,8         14,2          10,6
  ms/tick vid månad 36     1 950          244            70
                                    * steg fortfarande
```

**Överskjutningen är i allt väsentligt borta.** Beståndet vänder vid 983 i
stället för att fortsätta uppåt, och **vuxna finns igen**: p90 för kroppsmassan
går från 0,042 till 0,558 kg, alltså tillbaka till baslinjens skala. Betet per
kilo djur faller från 31,8 mot baslinjens 10,6. Körtiden vid månad 36 faller
från 1,95 s/tick till 0,24.

**Men storleksglidningen är kvar, och går djupare än förut.** Medianen för
`M_target` bland födda faller till 0,359 (0222: 0,529), och `A_mature` till 6,4
månader:

```
  f6-256, median per fjärdedel     0222                    0223
    M_target       1,227  0,531  0,531  0,529    1,266  1,666  0,358  0,359
    M_repro_min    0,314  0,100  0,097  0,084    0,350  0,489  0,057  0,057
    A_mature      12,940 12,940 12,633  7,119   11,193 11,092  6,383  6,406
```

Det är väntat och inte ett misslyckande: **de två tyngsta termerna är ännu inte
rättade.** Dräktigheten går fortfarande som `M^1` i stället för `M^0,25`, och
åldrandet är fortfarande massfritt, så dvärgen lever lika länge som den stora
kroppen och förökar sig snabbare. Rättelse 2 och 3 tar dem.

I `liten6` ligger utfallet inom frönas spridning — 2 204/1 323/1 431 djurmånader
mot 0222:s 2 068/1 351/1 430, och utdöd i alla tre frön. Det säger ingenting
om bärkraften: scenariot relaxerar fortfarande från sin sådd, se
betningsmätningen ovan.

Invariantsviten godkänd i alla fyra körningar.

### Faunans storleksskalning (revision) och betningen mot kontroll

*Två mätningar utan kodändring, efter 0222. Full revision i
`docs/arkiv/revision-storleksskalningen.md`; underlag `runs/betning`, `runs/p219`,
`runs/p222`.*

**Betningen mot kontroll.** `liten6` kördes 3 000 tick med och utan fauna,
samma frö. Kontrollscenariot `scenarios/liten6-utan-fauna.yaml` är identiskt
med `liten6` så när som på noll djur.

```
                        t=0      t=60 utan fauna    t=60 med fauna
  plantor             15 118          7 494             3 952
  floramassa (kg)     19 576          6 648             1 308
  kväve i flora          302             86                18
  fri näring             156            159               306
  frön per loggpunkt     948          1 088               168
```

**Halva nedgången sker utan en enda betare.** `liten6` är inte i jämvikt — den
relaxerar från sitt såddtillstånd, och förnans strukturfraktion har en
halveringstid på ~60 månader, alltså fyra gånger körningens längd. Scenariots
eget huvud säger dessutom att den inte är ett ekologiskt scenario. **Slutsatser
om faunans bärkraft får inte dras ur `liten6` ensam.** Betningen står för den
andra halvan och är brutal: 6 648 → 1 308 kg, och fröskörden faller till en
sjättedel.

**Storleksskalningen.** Frågan var om `M_target`-fallet i 0222 är en verklig
fitnessgradient eller modellens egen konstruktion. Mönstret är systematiskt:
*varje term som härletts skalar rätt; varje term som är en konstant kalibrerad
vid en kroppsstorlek är massfri — och samtliga sådana gynnar det lilla djuret.*
Elva termer är riktiga (Kleiber, yta, Taylor, marschfart, reservtak, fastetid,
uppehållstid, mjölktak, endogent kväve, kroppsskala, kvävepool). Fem är det
inte:

```
  term                     modellen   biologin       effekt
  födosökets bansträcka      M^0      M^0,25         gynnar litet
  fosterbyggets takt         M^0      M^0,75         gynnar litet, starkt
  åldrandets takt            M^0      M^-0,25        gynnar litet
  mognadsåldern              M^0      M^0,25         gynnar litet
  synvidden                  M^0      växer          gynnar litet
```

Ingen pekar åt andra hållet. Betesyta per enhet underhåll skalar därför som
**M^−0,42**: ett fyrtiogramsdjur får 4,9 gånger mer bete per joule underhåll än
baslinjens median. Dräktigheten går som M^1 i stället för M^0,25, vilket är
varför kullintervallet föll till 1,44 månader när kvävet slutade strypa bygget.
Och åldrandet är massfritt, så dvärgen lever lika länge som den stora kroppen
och förökar sig sju gånger snabbare.

**Det är också internt motsägelsefullt sedan 0219:** modellen har två mått på
hur långt ett djur rör sig, och bara det mindre — den riktade färden, 1 200
lu/mån · M^0,2 — är härlett. Födosökets bana, 4 340 lu/mån, är en konstant
kalibrerad vid 1,2 kg.

**Dvärgarna svälter inte.** Skadeinflödet är 81,7 % metabol stress, 0,6 %
svält, 2,6 % kyla. De når sitt program exakt; programmet är litet. En regel av
typen "dö om du inte når din programmerade storlek" skulle därför inte röra
dem — och den prövades redan en gång, som svältskada mot `expected_mass(age)`,
och gav den motsatta rusningen (p179, se `Body._uppdatera_topp`).

**Ordningsföljd för rättelserna**, en per körning: bansträckan, fosterbyggets
takt, åldrandet, mognadsåldern, därefter synvidd och munkapacitet om de binder.
Ingen är en motkraft — var och en låter en kalibrerad konstant följa kroppen
som de elva riktiga termerna redan gör. **Efter varje steg körs om och
evolutionen får svara.** Drivs massan fortfarande mot golvet när allt skalar
rätt, då är litenhet svaret i den här världen och ska stå som resultat.

### Kväveförrådet blir labilt kroppsprotein (0222)

Dynamikändring, mekanism 2 ur dödlighetsmätningen. Förrådet var konstanten
`N_POOL_CAP_FRAC = 0,02`, alltså bara den fria aminosyrapoolen. Den rymde
**två tick**, och 58–80 procent av det intagna kvävet deaminerades samma steg
som det åts: energi gick att lagra i veckor, kväve inte alls. Nu spänner
locus `_T_N_POOL` från den fria poolen ensam (0,01) till fri pool plus en
labil proteindepå (0,10) — lever, tarmslemhinna och plasmaproteiner, som
verkliga djur mobiliserar vid kvävebrist. Depån är vävnad och hydratiseras som
sådan, så den bärs i `M_wet` och kostar basal, rörelse och värmeförlust: vid
taket är kroppen tio procent tyngre och basalen sju procent högre. Det är
avvägningen.

**Utfallet är motsatt på de två skalorna.**

```
f6-256, avbruten vid tick 1 850   p219/0221        0222
  födslar t.o.m. månad 36               862      39 817
  mödrar                                183       7 443
  median mellan kullar             10,72 mån    1,44 mån
  bestånd vid månad 36                  ~50       6 169
  flora, plantor                    222 000     137 000
  median ålder vid död              3,7–5,1     0,64 mån

liten6, 3 000 tick, tre frön      p219/0221                 0222
  födslar                          627 / 167 / 206     343 / 171 / 157
  djurmånader                     2547 / 1462 / 1584  2068 / 1351 / 1430
  utdöd                            39 / 55 / 48 mån    38 / 46 / 46 mån
  median ålder vid död             2,00 mån            3,50 mån
```

**Dräktighetsintervallet är det som ändras, och det ändras till det riktiga.**
Kullarna kom med 10,7 månaders mellanrum för en kropp på två kilo; nu kommer
de med 1,4. En kanin föder ungefär varje månad. Dräktigheten var alltså
kvävestrypt, inte tidsstyrd, och strypningen satt i en pool som rymde två
tick. Att ta bort den är rätt — men den var samtidigt den enda broms
reproduktionen hade.

**`f6-256` skjuter över.** Beståndet går från 80 till 6 169 djur på 36
månader, floran faller 38 procent, och djuren blir små: 147 kg fördelat på
6 169 individer är 24 gram styck, alltså en population av nyfödda. 64 procent
dör före en månads ålder, mot 3,7–5,1 månaders medianålder i 0219. Det är en
klassisk överskjutning, och den kostar körtid: 1,9 s/tick vid 6 000 djur, mot
0,07 vid 50. Körningen stoppades därför vid tick 1 850 och jämförelsen
flyttades till `liten6`, som är sexton gånger mindre. **Serien om tre frön på
f6-256-skala gick alltså inte att slutföra, och slutbestånd och eventuell krasch
är omätta.**

I `liten6`, som dör ut i varje version som mätts, blir utfallet något sämre
räknat i djurmånader och något bättre räknat i livslängd: medianåldern vid död
stiger 2,00 → 3,50 månader medan födslarna halveras. Den extra vävnaden kostar
i en fodermager värld vad kvävet ger i en riklig.

**Locus nålas mot taket.** Medianen går till 0,093 av 0,10 redan i första
fjärdedelen av körningen och stannar där. Bärkostnaden — sju procent basal —
väger lätt mot att slippa kasta fyra femtedelar av sitt kväve, så axeln bär
ingen information i den här världen. Taket är dock en **fysisk** gräns och inte
en ratt: mer än en tiondel av kroppsproteinet kan inte vara labilt. Att
selektionen står vid en verklig vägg är ett riktigt utfall, men det betyder att
locus tills vidare är en konstant förklädd till gen.

**Vad mätningen därmed pekar ut som nästa fråga.** Reproduktionen har ingen
broms kvar utom födan, och födobristen slår igenom först efter att beståndet
redan mångdubblats. Det saknas alltså en täthetsberoende mekanism — eller så är
ungarnas dödlighet den enda regulatorn, och då är beståndet en churn där mödrar
förvandlar bete till dödsdömda nyfödda. Båda alternativen går att skilja åt med
en mätning, och den ska göras före mekanism 3.

### `fartskala` kopplad till farten igen (0221)

Rättelse funnen i 0220. Scenariernas `fartskala` implementerades som
`drag_lin = 220 / s`, alltså genom kraftbalansens linjära dragterm. 0219 tog
bort kraftbalansen och 0220 tog bort konstanten, så multiplikatorn har inte
haft någon verkan sedan dess — `liten6` och `f6-256` bad om halv fart och fick
hel, tyst, i hela 0219:s mätunderlag. Nu skalar den `AgentParams.v_travel_ref`,
talet `Body.marschfart()` läser, och `Scenario.drag_lin` ersätts av
`Scenario.v_travel_ref_skala`.

**Vad 0,5 hade betytt**, tre frön (`runs/p221`) mot 0219/0220, där skalan
ignorerades:

```
f6-256, 2 400 tick    födslar           djurmånader            vid slutet
  skala 1,0 (körd)    1018 / 740 / 850  8185 / 6883 / 6259     42 / 54 / 49 djur
  skala 0,5            318 / 342 / 308  3208 / 3167 / 2732     21 / 27 / 24 djur
liten6, 3 000 tick
  skala 1,0 (körd)     627 / 167 / 206  2547 / 1462 / 1584     utdöd 39/55/48 mån
  skala 0,5            411 / 200 / 120  1709 / 1310 / 1124     utdöd 35, 1 kvar, 58
```

Halv marschfart halverar beståndet och tar bort två tredjedelar av
rekryteringen, men faunan överlever fortfarande i `f6-256` i alla tre frön.
Mediansteget faller 1,76 → 1,18 cellbredder och det längsta 36 → 22; andelen
tick i vatten stiger 10,4 → 13,5 %, alltså motsatt riktning mot 0219 — ett
långsammare djur hinner inte ut ur vattnet inom ticken.

**Scenariernas 0,5 sätts till 1,0.** Talet kalibrerades mot kraftbalansens
jämviktsfart, som gav 37–44 cellbredder per tick; det var en motvikt mot en
mekanism som inte finns kvar. `v_travel_ref = 1200` är i stället härlett ur
energimodellens egen bansträcka, och ett scenario ska inte tyst halvera en
härledd konstant. Vill vi ha långsammare djur ändras härledningen, inte en
multiplikator vid sidan om — och frågan om världen blir för trång hör till den
öppna raden om ticklängd, synvidd och fart, som är samma fråga sedd från tre
håll.

Därmed är banan **bitidentisk** med HEAD: enda skillnaden i utskriften är
scenariots egen rad, som nu skriver `fartskala 1`. Mätningen ovan står kvar som
underlag för vad skalan gör, den dagen någon vill använda den.

### Städning efter kraftbalansen (0220)

Städning, bitidentisk bana. Borttaget ur `AgentParams`: `F0`,
`force_mass_exp`, `drag_lin`, `drag_quad`, `v_max`, `lat_accel_max`,
`turn_gain` och `turn_rate_max`. De fyra första hörde till kraftbalansen som
0219 ersatte; `v_max` var det arkitektoniska farttaket; de tre sista hörde
till kursrelaxationen, som togs bort när kursen blev ett beslut per tick.
Flaggorna `--drag-lin`, `--drag-quad` och `--v-max` faller med dem.

`Body._add_N` hade ingen anropare — intaget skriver samma logik inline — och
är borttagen. `store.mobility` speglade `AP.v_max` och speglar nu kroppens
marschfart; fältet har fortfarande ingen läsare och hör till Steg 6b, där
kapacitetsfälten får sina kostnader. De tre hänvisningarna till
`docs/tidens-skalor.md`, som aldrig skrevs, pekar nu på raden i kön.

**Städningen hittade ett fel.** Scenariernas `fartskala` implementerades via
`drag_lin` — `220 / fartskala` — och har därför ingen verkan sedan 0219. Både
`liten6` och `f6-256` sätter `fartskala: 0,5`, så halveringen har ignorerats
tyst i 0219:s mätningar. Det rättas i nästa patch, som en dynamikändring med
egen körning.

### Marschfarten härleds biomekaniskt (0219)

Dynamikändring, väg A ur mätningen. Kraftbalansen `F_prop = c₁v + c₂v²`
utgår. Marschfarten sätts i stället av kroppsstorleken,

```
v = v_travel_ref · (M_mager_våt / 2 kg)^0,2      v_travel_ref = 1200 cb/mån
```

alltså 0,39 km/dygn för en vuxen på 2 kg och 0,18 för en unge på 40 gram — en
faktor 2,2 där kraftbalansen gav fyrtio. Talet är härlett ur energimodellens
egen bansträcka: den betalar för 4 340 cellbredder per månad, 1,4 km/dygn, och
en födosökande bana är slingrande, så nettoförflyttningen är omkring en
tredjedel. Motståndet — vatten och lutning — sänker nu farten **och** höjer
kostnaden per meter, vilket är vad ett motstånd gör. Ansträngningen normeras
mot djurets egen marschfart i stället för mot `v_max`, som var ett
arkitektoniskt tak.

**Sträckan gås i delsteg.** Första körningen visade varför det behövs: med
11–28 cellbredder per tick mot en synvidd på 7 och en vägkostnad som ser 6 gick
djuren blint, och andelen tick i vatten steg från 12 till **53 procent**.
Nu vandrar djuret längs sin kurs i steg om högst halva vägkostnadens räckvidd
och stannar där vattnet blir djupare än det självt. Kursen omprövas inte —
det är fortfarande ett beslut per tick — men foten sätts ned med ögonen
öppna. Energin betalar för den sträcka som faktiskt gicks.

**Utfall**, tre frön, HEAD (0218) mot 0219 (`runs/p219`):

```
f6-256, 2 400 tick   födslar             djurmånader              vid slutet
  HEAD               57 / 149 / 75       760 / 1467 / 699         utdöd 32/36/23 mån
  0219               1018 / 740 / 850    8109 / 6833 / 6225       45 / 57 / 54 djur
liten6, 3 000 tick
  HEAD               108 / 66 / 41       515 / 434 / 385          utdöd 34/35/47 mån
  0219               627 / 167 / 206     2510 / 1462 / 1580       utdöd 40/56/49 mån
```

**Faunan överlever i `f6-256` för första gången** — i alla tre frön, med
201–350 djur som mest och 45–57 kvar efter fyra år. Ungarnas medianålder vid
död stiger från 0,8–3,7 till 3,7–5,1 månader. I `liten6` dör den fortfarande
ut, men tre till sex gånger senare. Andelen tick i vatten föll till 8 procent,
och tiden i vatten är nu ett val och inte en olycka.

Det bekräftar mätningen efter 0218: rekryteringen föll på att ungar inte kunde
lämna en betad fläck. Med en fart som skalar biologiskt — och en kropp som
inte går blint — bär beståndet sig.

**Kvar att ta upp.** Steget är fortfarande 11–28 cellbredder per tick mot en
synvidd på 7, och delstegen löser bara hindren, inte beslutet: djuret kan inte
ändra sig inom ticken. Ticklängd, synvidd och fart är samma fråga sedd från tre
håll, och världen på 2,56 km korsas nu på sex dygn. Kraftbalansens konstanter
— `F0`, `drag_quad`, `v_max`, `lat_accel_max` — har inga läsare kvar.

### Fartens massberoende och skala (mätning)

*Sond i scratchpad mot `f6-256`, frö 2, 400 tick, plus läsning av
kraftbalansen. Ingen kodändring.*

**Hur farten bestäms i dag.** `_integrate_motion` löser en kvasistatisk
kraftbalans `F_prop = c₁v + c₂v²` med

```
F_prop = u · F0 · M^(2/3)      F0 = 5e4, u = gaspådrag × trötthet × svaghet
c₁ = 440, c₂ = 1,2             dragkonstanter, oberoende av massan
v_max = 100                    klampning, cellbredder per månad
```

Draget beror alltså inte på kroppsstorleken. I det linjära området ger det
`v ∝ M^(2/3)`, och med klampningen blir den teoretiska kurvan `M^0,47` över
0,05–4 kg.

**Uppmätt:**

```
massa (våt)        fart, median (cellbredder/månad)
0,00–0,10 kg        0,86
0,15–0,40           3,19
0,40–1,0            7,88
1,0–2,0            18,80
2,0–10             34,72
uppmätt exponent: fart ~ M^0,95        biologi: M^0,17–0,24
```

**Två fel, och de är av olika slag.**

1. **Massberoendet är fyra till fem gånger för brant.** Verklig löphastighet
   skalar som M^0,17–0,24: en unge på 0,1 kg ska röra sig ungefär hälften så
   fort som en vuxen på 2 kg, inte en fyrtiondel. Modellen gör små djur
   närmast orörliga — 0,86 cellbredder per månad är 8,6 meter per månad,
   alltså 0,3 m/dygn.
2. **Skalan är fyrtio gånger för låg, och modellen säger emot sig själv.**
   Energimodellen betalar för bansträckan `forage_path_rate = 4340`
   cellbredder per månad, alltså 43 km/månad eller 1,4 km/dygn — vilket är
   rätt storleksordning för en liten växtätare. Kinematiken förflyttar samtidigt
   djuret högst `v_max = 100` cellbredder per månad, 33 m/dygn. Djuret betalar
   för att gå 1,4 km om dagen och kommer 33 meter.

**Motiveringen saknas, och koden säger det själv.**
`docs/arkiv/rorelsens-arkitektur.md` skriver rakt ut att `v_max = 100` "är en
klampningsgräns och ingen biologisk fart", och kommentaren till
`forage_path_rate` säger att dragets konstanter behöver "prövas mot en verklig
transportkostnad" och hänvisar till `docs/tidens-skalor.md` — ett dokument som
refereras på tre ställen men aldrig har skrivits.

**Varför det är viktigt nu.** Mätningen efter 0217 visade att ungarnas intag
kollapsar till noll i en utbetad omgivning medan de vuxna fortsätter äta.
Ett djur som rör sig 0,3 meter om dygnet kan inte lämna en betad fläck. Det är
en trolig huvudorsak till att rekryteringen aldrig lyckas, och den ligger före
mätningens mekanism 2 och 3.

**Vägar framåt**, att välja mellan:

- **A. Farten härleds biomekaniskt.** Marschfarten sätts av kroppsstorleken,
  `v = v_ref · (M/M_ref)^0,2`, med `v_ref` valt så att en vuxen på 2 kg
  förflyttar sig i den storleksordning energimodellen redan betalar för.
  Kraftbalansen och dragkonstanterna utgår. Energin ligger kvar på Taylors
  transportkostnad, så de två sidorna talar samma språk.
- **B. Kraftbalansen behålls** men draget får skala med massan så att
  exponenten blir rätt, och `F0` höjs så att skalan stämmer. Mer maskineri,
  samma utfall.
- **C. Två rörelseregimer**, som `docs/arkiv/rorelsens-arkitektur.md` redan
  föreslår: lokalt sök till bansträckans takt, riktad färd till marschfart,
  och valet mellan dem som beteende. Det är den fullständiga formen och
  förutsätter A eller B.

Rekommendation: **A**, sedan **C** när regimerna ska bli ett val. Ändringen
rör allt som beror på rörelse — spridning, möten, betestryck — så tidigare
kalibreringar måste mätas om.

### Laktation (0218)

Dynamikändring, den första av mätningens tre mekanismer. Modern överför mjölk
till sina ungar varje tick inom en liten radie; ungen bärs av henne tills den
är avvand; avvänjningen är massbaserad.

**Mjölken** har förbestämd sammansättning efter kaninmjölk: 40 % protein,
45 % fett och 15 % laktos av torrsubstansen, alltså 26,4 MJ/kg TS och 7,9 per
kg färsk mjölk mot kaninens uppmätta ~8. Den bär därmed både energi **och**
protein, vilket var mätningens poäng: ungen föds med tom kvävepool. Modern
betalar materialet ur reserv och kvävepool plus syntesarbetet (kl = 0,65),
mjölkar högst 2 × sin basalmetabolism och aldrig under 10 % av sitt reservtak.

**Ungen bärs.** Första mätningen visade varför det behövs: modern rör sig 5,0
cellbredder per tick och ungen 0,93, så bara **14 %** av de diande tickarna
skedde inom radien — ungen kan inte hålla jämna steg. Med bärandet är
andelen **92 %**. Modern betalar med ungens våta massa i `M_carry`, alltså i
basal, värmeledning och rörelse.

**Avvänjningen blev massbaserad efter mätning.** Med tidskriteriet
0,15 · `A_mature` avvandes ungen vid ~5 % av vuxenmassan och dog sedan vid
4–6 månader med tom reserv och ett intag på 0–28 kJ mot ett behov på ~32.
Verklig avvänjningsvikt är 20–40 % av vuxenvikten. Nu avvänjs ungen vid 25 %
av sin vuxenmassa, med 0,6 · `A_mature` som tidsspärr.

**Utfall**, tre frön, HEAD (0217) mot 0218 (`runs/p218`):

```
f6-256, 2 400 tick   födslar          djurmånader          döda ungar < 1 mån
  HEAD               48 / 474 / 78    885 / 2646 / 852     17 / 26 / 21 %
  0218               57 / 149 / 75    760 / 1467 / 699     53 / 19 / 32 %
liten6, 3 000 tick
  HEAD               255 / 53 / 47    915 / 460 / 415      37 / 32 / 19 %
  0218               108 / 66 / 41    515 / 434 / 385      48 / 53 / 24 %
```

**Mekanismen fungerar men vänder inte rekryteringen.** Ungarna växer 6–9
gånger medan de dias — från 4,1 till 26–36 g torrsubstans — men nästan ingen
når vuxen ålder, varken före eller efter. De vuxna dör lika mycket i båda
(240 mot 240 över tre frön). Utfallet är oförändrat till något sämre;
mödrarnas kostnad för att bära och mjölka tas ut mot ungarnas vinst.

**Vad mätningen pekar på i stället.** I individspåren kollapsar ungarnas intag
till noll medan de vuxna fortsätter äta. Ungen rör sig 1,2 cellbredder per
tick mot moderns 13 — en faktor tio vid åtta gångers masskillnad, medan
verklig löphastighet skalar som M^0,2, alltså 1,5 gånger. Ett litet djur som
inte kan förflytta sig ur en betad fläck svälter där. Det är nästa rad i kön,
och den ligger före mekanism 2 och 3.

### Varför faunan inte bär sig (mätning efter 0217)

*`runs/dod`: `f6-256`, tre frön, 2 400 tick med livs- och poplogg, plus fyra
sonder i scratchpad som läser kropparna direkt. Ingen kodändring.*

**De vuxna är mätta; det är ungarna som dör.** Bland de levande ligger
reservens median **på taket** genom hela körningen, kvävepoolen på 82–88 % och
bara 0–5 % har energiunderskott. Ändå faller beståndet. Dödsorsaken är svält i
126 av 128 fall (frö 1), 549 av 550 (frö 2) och 158 av 158 (frö 3) — och de
döda är unga: medianålder 2,8–3,7 månader för dem som föds i körningen, med
tom reserv och en massa långt under vuxenstorlek.

**Nyfödda har varken mjölk eller kväveförråd.** En unge på `M_birth_min` utan
föda tappar **1,9 % av kroppsmassan per tick** och dör på tio tick — fem
dygn — trots att reserven är 61 % full. Det är inte energin som tar slut utan
kvävet: den obligatoriska förlusten måste tas ur den egna vävnaden, eftersom
ungen föds med tom pool och laktationen är ren väntetid (revisionen L4). Med
full pool undviks katabolismen i **en enda tick**: poolen rymmer ~2 tick av
den obligatoriska förlusten. Av 45 ungar i frö 2 dog åtta inom två tick, med
intag/basal 0,08 — de hann aldrig äta.

**Kvävet är inte brist i miljön — det slängs bort.** Per agenttick:

```
klass     N in mg    obligatorisk förlust mg    deaminerat bort
unge       168,7              28,4                   98,2   (58 %)
vuxen      836,2             144,2                  672,1   (80 %)
```

Intaget är sex gånger den obligatoriska förlusten, men poolen rymmer bara 2 %
av den magra torrsubstansen och tillväxten kan inte förbruka mer än
tillväxtkurvan tillåter. Resten deamineras och går ut som urea. Djuren kan
alltså inte spara det kväve de faktiskt får i sig, och varje tick utan föda
kostar vävnad.

**Hungern ser bara energi.** 38 % av ungarnas agenttick är energirika men
kvävefattiga (reserv > 70 %, pool < 20 %). De äter ändå i 99 % av tickarna, så
hungergrinden stoppar dem inte — men det finns ingen drift som söker protein,
och en mätt unge har ingen anledning att söka den föda den behöver.

**Slutsats.** Faunan är inte födobegränsad i genomsnitt: de vuxna är mätta och
kastar fyra femtedelar av kvävet. Beståndet faller på **rekryteringen** —
ungar som ska försörja sig själva från tick ett, med två tick kväve i lager
och fem dygns marginal utan föda. Tre mekanismer saknas, i den ordning de
troligen betyder mest:

1. **Laktation.** Modern överför mjölk — energi och protein — under en period
   efter födseln. I dag är laktationen bara en väntetid i honans cykel.
2. **Ett kväveförråd som är värt namnet.** Labilt kroppsprotein, inte bara den
   fria aminosyrapoolen, så att ett djur kan bära kväve mellan måltider i
   stället för att deaminera 58–80 % av det.
3. **Hunger som ser kvävet.** Födodriften bör kunna drivas av proteinbehov och
   inte bara av energiunderskott.

En städrad kom också ur mätningen: `Body._add_N` har ingen anropare, eftersom
intaget skriver samma logik inline.

### Födans sammansättning och matsmältningen (0217)

Dynamikändring, steg 2 i `docs/arkiv/sammansattning-och-vatten.md`. Revisionens F1:
floran räknas i torrsubstans men värderades med `E_labile = 9,3 MJ/kg`, som är
våt kroppsvävnad, och strukturmaterialet gav noll. Ett kilo torrt bete gav
3,2 MJ mot verklighetens ~10 smältbara.

Födans torrsubstans har nu en sammansättning. Ligninandelen härleds ur
strukturandelen — `lignin = 0,35·s²`, alltså 0,1 % av torrsubstansen vid
`s` = 0,05, elva procent vid 0,57 och tjugofem vid 0,85, vilket är vedens
nivå — och resten av strukturen är jäsbar fiber. Varje del behandlas för sig:

- **labilt** smälts med tarmens verkningsgrad gånger kostpreferensen och ger
  17,2 MJ/kg, kemins tal för socker, stärkelse och protein;
- **fibern** jäses till den andel som hinner brytas ned under uppehållstiden,
  `1 − exp(−0,015·τ)`, och ger cellulosans 17,5 MJ/kg minus 20 % i metan och
  jäsningsvärme;
- **ligninet** passerar orört.

**Uppehållstiden är Jarman–Bell som mekanism:** tarmvolymen växer som M¹ och
behovet som M^0,75, så `τ = 20 h · (M/2 kg)^0,25`. Det ger 8 timmar vid 100 g,
20 vid 2 kg och 80 vid 500 — och jäst fiberandel 11 %, 26 % respektive 70 %,
mot uppmätta 15–25 % hos kanin och 50–60 % hos nöt. Små djur kan alltså inte
leva på fiber och måste välja labilt bete; stora kan.

Kvävet följer materialet: det labila bär `N_L`, resten `N_S`, och exkrementets
strukturandel väljs så att kvävet stämmer. Ligger den utanför vad `s` kan
uttrycka bokförs skillnaden mot cellens fria näring. Kadaver jäses inte —
animalisk vävnad har ingen fiber — och dess labila del värderas ännu med
växtens tal, vilket underskattar fettet; raden står kvar i kön.

**Uträknat för medianfloran** (`s` = 0,567, djur på 2 kg, ren herbivor):
labilt ger 5,96 MJ per kg torrsubstans och fibern 1,65, alltså 7,6 mot
tidigare 3,2 — **2,4 gånger mer**, varav fibern är 22 %.

**Utfall**, tre frön, HEAD (0216) mot 0217 (`runs/p217`):

```
f6-256, 1 200 tick   födslar          djurmånader         intag/basal   ätet kg
  HEAD               52 / 82 / 36     775 / 1045 / 565    1,31–1,33     7 985 / 9 157 / 5 469
  0217               45 / 215 / 78    813 / 1819 / 835    1,81–1,90     5 134 / 7 151 / 4 913
liten6, 3 000 tick   utdöd vid mån
  HEAD               13 / 21 / 13     359 / 370 / 190     1,23–1,30     3 164 / 2 765 / 1 431
  0217               53 / 35 / 52     915 / 460 / 415     1,68–1,71     2 890 / 1 822 / 1 684
```

Djuren äter **mindre massa och får mer energi**: betestrycket faller 20–35 %
medan intaget per basalomsättning stiger från 1,3 till 1,8. `liten6`-faunan
lever två till fyra gånger längre, och i `f6-256` frö 2 står beståndet på 48
djur efter 24 månader mot 2 på HEAD. **Men den bär sig ännu inte:** alla tre
`liten6`-körningar dör ut inom 60 månader, och två av tre f6-körningar slutar
på ett fåtal djur.

Näringsinvarianten driver 8e-9 relativt över rökprovet och 0210:s energirest
är högst 2e-12. Kvar i serien: växternas vatten, vätskebalansen, törsten och
avdunstningskylningen, samt delpatch 1e (inlagringseffektiviteten), som drar
åt andra hållet.

### Kroppens kemi (0216)

Dynamikändring, steg 1b–1d i `docs/arkiv/sammansattning-och-vatten.md` **slagna i
en patch**. Uppdelningen höll inte: vävnad byggdes av reservmassa ett kilo per
kilo, och med verkliga tätheter är det kemiskt omöjligt — ett kilo fett bär
37,7 MJ och ett kilo mager torrsubstans 17,2, och fett innehåller inget kväve
att bygga protein av. Materialets kemi binder alltså ihop tätheterna och
kvävet.

**Tillstånden är torrsubstans per komponent.** `M` är mager vävnad (protein
och aska), `M_fast` glykogen, `M_slow` lipid, `gest_M` fostervävnad, och
`N_pool` är fria aminosyror i proteinekvivalent. Den våta massan härleds med
vattenhalterna i `phenotype.py` — mager vävnad 73 % vatten, glykogen 3 kg
vatten per kg, fettväv 85 % lipid, foster 80 % vatten — och det är den
allometrin läser. Genomets massor (`M_target`, `child_M`, `M_repro_min`) och
`AgentParams` massor är våt levande massa och räknas om vid läsning.
`reserve_cap` och `E_cap_per_M` är J per kg **våt** mager massa.

**Kemin.** Glykogen 17,2 MJ/kg, lipid 37,7, protein 17,2 metaboliserbart
(23,6 brutto; skillnaden är urean). Djurens `s` är askandelen i den magra
torrsubstansen, och kvävet per kilo är `0,16·(1 − s)`. `fast_frac` fördelar
numera **energi** mellan poolerna, inte massa: ett kilo glykogen väger nio
gånger mer än ett kilo fett per lagrad joule, vått räknat, och den kostnaden
gör axeln till en verklig avvägning.

**Kvävet.** Födans kväve blir aminosyror i kvävepoolen så långt den rymmer
(2 % av den magra torrsubstansen); överskottet deamineras direkt, energin
stannar och kvävet går ut som urea till cellen. Tillväxt och foster bygger
protein ur poolen — **de är kvävebegränsade** när den är tom. Den
obligatoriska kväveförlusten är Brodys ~2 mg N per kcal basalmetabolism och
tas ur poolen, annars ur mager vävnad; utan den har ett vuxet djur inget
kvävebehov och Liebigs lag kan aldrig binda. Katabolismen ger proteinets
energi till reserven och kvävet som urea.

**Tre förenklingar, uttalade i koden.** Askan har ingen källa — mineraler är
ingen valuta i modellen, bara kvävet — och den lämnar modellen i stället för
att hamna i förnan, eftersom växtkonstanterna annars hade gett den kväve ur
ingenting. Reservöverskott över taket **oxideras** i stället för att
utsöndras, av samma skäl. Och kadavret läggs in som torrsubstans med sitt
kväveöverskott mineraliserat direkt i cellen; dess energi för asätare räknas
fortfarande med förnans konstant och underskattar fettet — det rättas i
steg 2.

**Utfall.** Kroppens sammansättning blir biologisk: fettandelen 4–12 % av
den våta massan (`liten6`, median över beståndet vid tick 200–600), glykogenet
några gram, och **kvävepoolen står tom hos ungefär en tredjedel av djuren** —
kvävebegränsningen binder.

Tre frön per scenario, HEAD (0215) mot 0216 (`runs/p216`):

```
f6-256, 1 200 tick   födslar        djurmånader        största energirest
  HEAD               23 / 62 / 45   707 / 951 / 600    9e-15
  0216               52 / 82 / 36   775 / 1045 / 565   3e-14
liten6, 3 000 tick   utdöd vid mån
  HEAD               33 / 35 / 16   382 / 354 / 175    8e-13
  0216               13 / 21 / 13   359 / 370 / 190    7e-13
```

Fler födslar i `f6-256`, tidigare utdöende i `liten6`, djurmånaderna
oförändrade inom frönas spridning: **faunan bär sig fortfarande inte.** Det
är väntat — födans energi är kvar på steg 2:s felaktiga konstant, och nu
tillkommer kvävebegränsningen.

**Bokföringen stänger.** Näringsinvarianten driver 5e-9 relativt över 400
tick i rökprovet, och 0210:s energipost har en rest på högst 7e-13 i alla
körningar. Under arbetet fångade balansen fyra fel i patchen: askan i förnan,
kvävet i nyföddas pool, ett teckenfall när ungen är mindre askrik än modern,
och att jag skrev över 0210:s mätvariabel vid födseln.

**En observation utan slutsats:** `cell_idx`-brottet som står som öppen rad
sedan p194 inträffade en gång på tolv körningar med den här koden och noll på
HEAD, båda `liten6` 400 tick. Tolv körningar räcker inte för att skilja
orsak från slump, och raden står kvar.

### Accessorer för våt massa (0215)

Refaktor, bitidentisk. Första delpatchen i steg 1 av
`docs/arkiv/sammansattning-och-vatten.md`: `Body` får `M_lean_wet`,
`M_reserve_wet`, `M_fetus_wet` och `M_wet`, och de ställen där fysiken läser
massan går genom dem — `M_carry` i steget, predationens massjämförelse och
skada, kroppsdjupet, rörelsekostnaden, betesräckvidden och kadavret.
Vattenhalten är ett i den här patchen, så talen är oförändrade; i 1b blir
tillstånden torrsubstans och accessorerna räknar om.

**Bitprovet fångade tre ställen där jag hade ändrat innebörden**, och de tre
är samtidigt kartan över vad koden faktiskt gör:

- `store.mass` speglar `body.M` exakt, prövat av invarianten
  `body_store_mirror`. Spegeln bär alltså mager vävnad, inte hela kroppen.
  Vad den ska bära när `M` blir torrsubstans avgörs i 1b, tillsammans med
  invarianten.
- Mobiliseringstaket läser reserven som den såg ut när uttaget började, inte
  den som är kvar sedan `M_fast` tömts.
- **Reserven ingår inte överallt.** `M_carry` räknar med den — basal,
  värmeledning och termoreglering bär den — men rörelsekostnaden,
  kroppsdjupet, betesräckvidden och predationens massjämförelse läser `M`
  ensam, trots att kommentaren i steget säger att reserven ska belasta
  rörelsen. Det är en egen fråga och ligger som öppen rad.

Bitprov mot `a4b5cf4`: utskrifterna identiska, och alla tillståndsarrayer och
ledgersummor bitvis lika efter `liten6` 3 000 tick och `f6-256` med fauna
600 tick.

### Fostret efter underhållet (0214)

Dynamikändring, en rättelse. Fostret byggdes i (2C), före dräneringarna, och
saknades reserven kataboliserades moderns vävnad ned till `M_min` = 0,01 kg —
utan `k_cat_dmg`-skada och förbi avmagringsdödens tröskel 0,65 · `M_peak`
(revisionen L2). En diskretionär utgift låg bland de obligatoriska; samma
fälla som tillväxten hade innan den flyttades till (3B).

Fostrets byggande ligger nu i (3A), efter underhållet och katabolismen och före
moderns egen tillväxt: underhåll, foster, egen tillväxt. Det byggs bara när
underhållet är fullt betalt. Modern får mobilisera egen vävnad för fostret, som
verkliga mödrar gör, men med katabolismens vanliga skada och bara ned till
strikt ovanför tröskeln där avmagringen dödar. Dräktighetens overhead ligger
kvar bland dräneringarna.

**Utfall**, tre frön, HEAD (0213) mot 0214 (`runs/p214`):

```
f6-256, 1 200 tick   födslar        djurmånader       döda dräktiga / döda
  HEAD               24 / 57 / 46   715 / 879 / 607   4/102  5/135  9/124
  0214               23 / 62 / 45   707 / 951 / 600   1/102  4/140  7/124
liten6, 3 000 tick   utdöd vid mån
  HEAD               25 / 22 / 19   378 / 285 / 212   6/86   4/66   1/62
  0214               33 / 35 / 16   382 / 354 / 175   5/73   5/73   2/56
```

Andelen döda som var dräktiga ändras knappt, och faunans öde ligger inom
frönas spridning. Mödrar dör fortfarande dräktiga — av svält i underhållet,
inte av att fostret tömmer dem. En rättelse, inte en orsak.

Öppen fråga: en graviditet som avstannar, när modern inte har något över,
fortsätter i väntan i stället för att avbrytas. Verkliga däggdjur resorberar
eller aborterar vid svår svält; det är en ny mekanism och egen patch.
Invariantsviten godkänd i alla tolv körningar.

### Mobiliseringstaket per tick (0213)

Dynamikändring, en rättelse. Taket på hur mycket av `M_slow` som får
mobiliseras strypt, `mobil_max_x_basal · P_basal · dt`, räknades om i varje
anrop till `_take_reserve_mass`. Underhållet, efterbetalningen efter
katabolism, reparationen, byggarbetet och avgifterna utanför steget fick
därför var sitt tak — uppmätt 7,7 × basal per tick mot avsedda 2 ×
(revisionen M5). `Body` bär nu `_slow_mobil_used`, som nollställs i början av
`step` och delas av alla strypta uttag i ticken; uttag senare i samma tick —
parning, attack, reproduktionens avgift — delar på det som steget lämnar.
Isolerat: fyra uttag ger tillsammans exakt 2,0 × basal.

**Utfall**, tre frön, HEAD (0212) mot 0213 (`runs/p213`):

```
f6-256, 1 200 tick        födslar        djurmånader       attackkostnad strypt
  HEAD                    52 / 63 / 44   847 / 1059 / 595   0,0 %
  0213                    24 / 57 / 46   715 / 879 / 607    8,1 %
liten6, 3 000 tick        utdöd vid mån
  HEAD                    20 / 23 / 20   502 / 334 / 239
  0213                    25 / 22 / 19   378 / 285 / 212
```

Underhållet, som tas först i ticken, stryps i högst 0,3 % av anropen både
före och efter; det är de senare uttagen som nu möter taket. Skillnaden i
faunans öde ligger inom spridningen mellan fröna. Rättelsen är alltså en
korrekthetsfråga, inte en av orsakerna till att faunan inte bär sig.

Kvar från revisionen (A6): byggarbetet tas strypt medan materialet tas
ostrypt, fast docstringen säger att byggande inte ska strypas. Det rör inte
taket och lämnas till en egen patch. Invariantsviten godkänd i alla tolv
körningar.

### Den metaboliska värmen värmer kroppen (0212)

Dynamikändring. Revisionen (M1) fann att termoregleringen betalade hela
värmeförlusten `K·(Tb_set − Tenv)` ovanpå basal, beräkning, sensing och
rörelse, fast all den energin blir värme i kroppen. Värmen från
ämnesomsättningen försvann, och termoposten var 0,6–1,2 × basal vid 15 till
−5 °C.

Nu täcker den metaboliska värmen — basal, beräkning, sensing och rörelse,
kända när termoregleringen räknas — värmebehovet först, och bara det som
fattas produceras särskilt: `P_gen = min(P_need − min(P_met, P_need), Pmax)`.
Temperaturekvationen får `P_gen + P_met_used` som värmetillförsel, så kroppen
hålls vid börvärdet som förut. Den nedre kritiska temperaturen hamnar där
basalvärmen möter förlusten, ~5 °C vid 2 kg.

Två förenklingar, båda uttalade i koden: överskottsvärme avges fritt, som den
i praktiken gjorde förut (modellen har inget övre regleringssvar; avgivningen
blir en vattenkostnad med vätskebalansen i `docs/arkiv/sammansattning-och-vatten.md`),
och byggarbetets värme räknas senare i steget och ingår inte.

**Utfall**, tre frön per scenario, HEAD mot 0212, med 0210:s energiflöden
(`runs/p212`):

```
f6-256, 1 200 tick     termo/basal   födslar         utdöd vid mån       djurmånader
  HEAD                 0,50–0,53     14 / 34 / 42    22 / 20 / 19        485 / 698 / 437
  0212                 0,02–0,03     52 / 63 / 44    lever (6 / 2 / 1)   847 / 1059 / 595
liten6, 3 000 tick
  HEAD                 0,32–0,37     728 / 28 / 17   42 / 11 / 11        1028 / 207 / 170
  0212                 0,00–0,01     142 / 33 / 23   20 / 23 / 20        502 / 334 / 239
```

Faunan lever längre i fem av sex jämförelser; `liten6` frö 1 på HEAD var en
avvikare (42 månader, 728 födslar mot 11 månader i de andra fröna). Men den
bär sig inte: beståndet krymper i alla körningar. Termoregleringen var en av
revisionens tre stora poster; de två andra — växtfödans energi och fettets
täthet — hör till serien i designskissen.

`isolering_max` och `isolering_halv` härleddes mot den gamla termokostnaden
och är inte omprövade. Rökprovet och invariantsviten godkända i alla tolv
körningar.

### Populationens energi stänger (0210)

Instrumentering, ingen dynamikändring. Revisionen av faunans balans
(`docs/arkiv/revision-faunans-balans.md`, I1) fann att poploggens energifält summerade
varje djurs `last_flux` — flödena i **den senaste ticken** — och såg ut som
flöden över loggintervallet utan att vara det. En första läsning gav därför en
basalmetabolism femtio gånger under Kleiber. Populationens energi gick inte
heller att stänga: födslar, död och allt som ändrar reserven utanför
`Body.step` saknades.

Nu summeras flödena varje tick, för varje djur som fullföljde sitt steg, och
posten nollställs först när den faktiskt levereras (`_emit_wanted`); byggs den
inte fortsätter summeringen. Reservens förändringar bokförs som poster, mätta
som `E_total` före och efter på varje ställe där reserven ändras:
`E_step_store` (steget, fullföljt), `E_step_store_dying` (steget, djuret dog i
det — odelat, eftersom döden lämnar steget före ledgern), `E_mating`,
`E_birth_parent` (påfyllning, gåva och reproduktionskostnad), `E_newborn`,
`E_attack`, `E_founders` och `E_death`. `E_unaccounted` är förändringen av
`E_store_sum` minus posternas summa. Därtill ledgerns egna termer som
`last_flux` saknade: `E_store`, `E_out_drain`, `E_material` och
`E_overflow`, samt `flow_ticks`.

**Utfall.** `liten6` 3 000 tick (födslar, parningar, attacker) och `f6-256`
1 200 tick (utdöende), post varje månad:

```
populationens rest, relativt                       6e-15 / 9e-15
ledgerformeln mot E_step_store                     3e-15
dräneringen mot förlustposternas summa             2e-15
```

`E_material` var det som saknades mellan flödena och reservens förändring —
71 MJ första månaden i `f6-256` — och `E_overflow`, överskottet över
reservtaket som utsöndras, var 192 MJ, 7 % av intaget. Hoppet i
`E_store_sum` första månaden (112 → 468 MJ) är startdjuren som fyller sina
reserver: `E_step_store` +368 MJ.

Skadetermerna (`dD_*`, `effort`, `rest`, `speed_n`) är fortfarande den
senaste tickens; de rör inte energin och lämnas till en egen patch om de
behövs. `genopheno_analyze.py` beskrev redan fälten som "MJ per djur och
loggsteg", vilket nu stämmer.

Bitprov mot `8accae8`: utskrifterna identiska; alla 87 tillståndsarrayer och
ledgersummor bitvis lika i `liten6` 400 och 3 000 tick och `f6-256` med
fauna 600 tick. Poplogg-posten byggs nu bara när den efterfrågas.

### Livslängden räknas vid födseln (0209)

Prestanda. Tillväxtkärnan räknade `_lifespan(s) = L_min · (L_max/L_min)^s`
för varje planta varje tick, och `pow` kostade 1,4 av kärnans 15,0 ms vid
214 000 plantor (p208). Strukturandelen den beror på skrivs bara i
`_init_flora_slot` och är fast under plantans liv. Livslängden räknas nu där
och lagras i det nya slotfältet `store.flora_lifespan` (float64), som kärnan
läser; en faunaslot får noll. Fältet har en skrivare och en läsare.

Värdet räknas av `flora_growth.lifespan_of_stored` med samma njit-hjälpare
som kärnan använde — strukturandelen som float64, klippt till [0, 1] — så
att det blir samma bitar; `pow` i Python och i numba behöver inte ge samma
sista bit. Numpy-vägen räknar fortfarande livslängden själv och är orörd.

**Bitprov** mot `997e44d`: utskrifterna identiska, och alla 86 gemensamma
tillståndsarrayer och ledgersummor bitvis lika efter `liten6` 400 och 3 000
tick och `f6-256-utan-fauna` 300 tick; det nya fältet är det enda som
tillkommer.

**Utfall**, `f6-256-utan-fauna` tick 200–700 (204 000 plantor), omväxlande:

```
                    HEAD           0209
totalt         34,1 / 34,7    32,8 / 32,6   ms/tick
växtkärnan     14,3 / 14,3    13,1 / 12,9
uppstart       10,3 / 10,2 s  10,4 / 10,4 s
```

−1,6 ms, 4,5 %. Sådden anropar hjälparen en gång per planta, vilket kostar
~0,1 s i uppstarten.

### Tickens delar efter 0208 (p208)

*Mätning, `runs/p208-jamvikt`: samma skript som p205 — `f6-256-utan-fauna`
till tick 15 000, tre fönster om 1 000 tick vid ~248 000 plantor, ledig
maskin. Ingen kodändring.*

```
pass                          p205     p208    skillnad   andel
totalt                        43,2     35,5     −7,7
tillväxtkärnan                17,1     17,8     +0,7       50 %
tillväxtskalet (rest)          7,9      4,4     −3,5       12 %
spridningen                    7,25     4,9     −2,3       14 %
  etableringsloopen            1,6      1,5
spatialindexet                 7,2      4,6     −2,6       13 %
världen                        3,6      3,6      0         10 %
```

Mot baslinjen 49,6 ms är ticken 28,5 % snabbare; samma skript ger −29 % vid
varje avläst tick under inkörningen. Till målet ~25 ms återstår ~10,5 ms,
och kärnan är nu hälften av ticken.

**Kärnans egna delar**, mätta på kopior av kärnan med identiska indata vid
214 000 plantor (15,0 ms): `pow` i livslängden 1,4 ms, `exp` i
temperaturgrinden ~1,0, `exp` i skuggan ~1,0, resten ~11,7 — tolv
tillfälliga n-arrayer, radarrayerna och indirekta läsningar över åtta svep.
Livslängden beror bara på strukturandelen, som är fast under en plantas liv,
och en förberäknad livslängd ger **bitidentiska** utdata när den räknas med
samma njit-hjälpare. De två `exp` beror på tickens temperatur respektive
grannarnas bladarea och går inte att förberäkna.

**Bedömning.** Bitidentiska patchar som syns härifrån — livslängden,
`excrete_cells`, etableringsloopen, världens transport — räcker till
uppskattningsvis ~30 ms. De sista ~5 ms kräver antingen att kärnans svep
struktureras om, eller att kärnans aritmetik får avvika från numpy-vägen i
sista biten; det senare är ett principbeslut och inte en prestandapatch.

### Spridningens helsvep i kärnor (0208)

Prestanda. `_dispersal_system_flora` gjorde nästan allt arbete över hela
floran, fast bara några hundra mödrar sår: ett tiotal gathers, grindarna två
gånger (för urvalet och för redovisningen), trängselfältet via `flatnonzero`
och `bincount`, och `nutrient_content_array` över alla plantors struktur utan
att resultatet lästes. Uppmätt vid 214 000 plantor: gathers och härledda
1,36 ms, trängselfältet 0,88, grindredovisningen 0,46, urvalet 0,43.

Två kärnor i `flora_growth.py` gör nu helsvepen: `dispersal_gates` ger
urvalet och de fem grindräkningarna i ett svep över `fl`, och `flora_crowd`
bygger trängselfältet i slotordning. Numpys semantik följs exakt —
`np.maximum(a, b)` som `a if a >= b else b` med NaN i `b` genomsläppt,
`np.minimum` på samma sätt, och `bincount`:s summering i indataordning från
noll. Frödelen läser sedan bara de behöriga mödrarna; indexen i `fl` byts mot
index i deras egna arrayer. Den döda `cost_all` är borttagen. Utan numba
används numpy-vägen.

**Bitprov** mot `5406303`: utskrifterna identiska, och alla 86
tillståndsarrayer och ledgersummor bitvis lika efter `liten6` 400 och 3 000
tick och `f6-256-utan-fauna` 300 tick. `liten6` 3 000 tick prövar
frödelen — 490–930 frön per tick och etableringar — vilket f6-256 vid tick
300 inte gör, eftersom ingen moder där är behörig än. Numpy-vägen utan numba
ger samma tillstånd som HEAD:s numpy-väg över 3 000 tick.

**Utfall**, `f6-256-utan-fauna` tick 200–700 (204 000 plantor), omväxlande:

```
                          HEAD           0208
totalt               36,0 / 36,0    34,0 / 34,0   ms/tick
_dispersal_system     7,9 / 8,0      6,1 / 6,1
```

−2,0 ms, 5,5 %. Det som återstår i passet i det här tidiga tillståndet är
främst frödelen, som skalar med fröregnet och inte med beståndet.

### Spatialindexet i en kärna (0207)

Prestanda. `rebuild_spatial_index` byggde CSR-layouten och florafälten i ett
femtontal numpy-svep över alla levande organismer varje tick. Uppmätt steg
för steg vid 214 000 plantor (5,7 ms för helheten): florafältens gathers och
masker 1,3 ms, två `reduceat` 1,0, sorteringens gathers och skrivningen till
`cell_slots` 0,6, counting sort 0,36, cellernas gathers 0,32.

Allt från celltillhörigheten till florafälten görs nu i
`_csr_and_flora_fields`: counting sort direkt över de levande slotarna med
`cell_idx` som nyckel och skrivning rakt in i `cell_slots`, grupperna ur
räknarna i stigande cellordning, och florans skottmassa och massa gånger
struktur summerade per cell. Id-uppslaget och nollningen av förra byggets
fält står kvar i numpy (~0,4 ms). Utan numba används numpy-vägen med stabil
argsort; `_counting_sort_order` har inget anrop kvar och är borttagen.

**Summeringsordningen.** `np.add.reduceat` summerar inte sekventiellt: den
initierar med segmentets första element och lägger till `pairwise_sum` av
resten, som från åtta element använder åtta ackumulatorer — och en cell har
upp till tio plantor. `_pairwise_sum` återskapar numpys algoritm för float64
med steg ett. Verifierad isolerat: 0 av 460 000 summor skiljer bitvis, för
segment om 1–1 000 element, numpy 2.4.2. Algoritmen är numpys interna; en
framtida version som ändrar den fångas av bitprovet.

**Bitprov** mot `360ad38`: utskrifterna identiska, och alla 86
tillståndsarrayer och ledgersummor — inklusive `cell_slots`, `idx_cells`,
`idx_starts` och florafälten — bitvis lika efter `liten6` 400 tick och
`f6-256-utan-fauna` 300 tick. Numpy-reserven ger samma tillstånd; enda
skillnaden är skrivbufferten `_csr_cursor`, som den inte använder.

**Utfall**, `f6-256-utan-fauna` tick 200–700 (204 000 plantor), omväxlande:

```
                            HEAD           0207
totalt                 38,0 / 38,2    36,1 / 36,2   ms/tick
rebuild_spatial_index   5,8 / 5,8     3,7 / 3,8
```

−2,0 ms, 5 %. Kvar i kärnan är främst att läsa plantorna i cellordning,
alltså spridda åtkomster över fyra slotarrayer.

### Tillväxtkärnan läser store:n på plats (0206)

Prestanda. Skalet i `_growth_system_flora_numba` gathrade femton
store-arrayer över florans slots, allokerade sex utdata-arrayer och strödde
tillbaka dem efter kärnan — 21 svep över ~250 000 plantor utöver kärnans
egna, uppmätt som ~4,9 ms skaltid i p205. Kärnan tar nu `fl` och store:ns
arrayer och indexerar via `s = fl[i]`.

Det är säkert för att varje planta läser sina indata i svep 1 innan dess
utdata skrivs på samma index, och de senare svepen läste redan utdata. För
döende plantor läses reserven och poolen i det seriella svepet innan de
nollas, som förut. Tre tilldelningar i svep 1 (`energy_out = energy`,
reservens, poolens och kolets kopior) blir identiteter och försvinner.
Numpy-vägen är orörd. `cells` och `struct32` gathras fortfarande, eftersom
skalet behöver dem för temperaturen och förnafallet.

**Bitprov** mot `aa62e8a`: utskrifterna identiska, och alla 86
tillståndsarrayer och ledgersummor bitvis lika efter `liten6` 400 tick och
`f6-256-utan-fauna` 300 tick. `--verify-flora-growth` visar samma avvikelse
mot numpy-vägen som tidigare, ~2e-16 mot skalan.

**Utfall**, `f6-256-utan-fauna` tick 200–700 (204 000 plantor), omväxlande:

```
                         HEAD            0206
totalt              40,6 / 40,5     38,2 / 38,0   ms/tick
_growth_system_flora 20,5 / 20,4    18,1 / 18,0
  växtkärnan         13,6 / 13,5    14,3 / 14,2
```

Skalet blev 3,1 ms billigare, men kärnan 0,7 ms dyrare: den läser nu
indirekt i stället för ur sammanhängande kopior. Netto −2,4 ms, 6 %, mot
uppskattade 3–5. Kvar av skalets egen tid är ~1 ms.

### Florapassens inre vid jämvikt (p205)

*Mätning med 0205:s passtidtagning, `runs/p205-jamvikt`: `f6-256-utan-fauna`
till tick 15 000, sedan tre fönster om 1 000 tick vid ~248 000 plantor, ledig
maskin. Fönstren ligger inom 0,1 ms/tick av varandra. Ingen kodändring.*

```
pass                                     ms/tick   andel
totalt                                     43,2
_growth_system_flora                       25,0     58 %
  flora_growth.growth_kernel               17,1     40 %
  world.excrete_cells (3 anrop)             2,0      5 %
  _release_flora_slot (83 anrop)            0,5      1 %
  world.temperature_of_cells                0,3      1 %
  store.set_flora_claims                    0,2      0 %
  skalets egen tid (rest)                  ~4,9     11 %
_dispersal_system_flora                     7,25    17 %
  _add_or_create_flora_in_cell (85 anrop)   1,6      4 %
  passets egen tid (rest)                  ~5,6     13 %
store.rebuild_spatial_index                 7,2     17 %
  _clear_prev_id_entries                    0,3      1 %
world.step                                  3,6      8 %
  transport 1,4 · nedbrytning 0,8 · hydro 0,6 · sediment 0,5
```

Skalets egen tid är gathers av femton store-arrayer över florans slots,
sex scatters tillbaka, tio `np.empty` och slumptalen. Spatialindexet bygger
om hela CSR-layouten och florafälten varje tick i ett femtontal
numpy-svep, eftersom florans massa ändras varje tick.

**Amdahl, från 43,2 ms mot målet ~25.** Tillväxtskalet (inklusive
`excrete_cells`, 6,9 ms) och spatialindexet (7,2 ms) är båda svep över
samma slots som kan slås ihop, och bör gå att göra bitidentiskt —
uppskattningsvis 7–10 ms tillsammans. Spridningens egen kod (5,6 ms) är
inte läst. Tillsammans räcker de till ~30–33 ms; målet kräver också
kärnan, 17,1 ms eller 69 ns per planta, och där äger numpy-vägen
semantiken — en ändring av aritmetiken är en fråga om accepterad
avvikelse, inte en ren prestandapatch.

### Passtidtagningen ser in i florapassen (0205)

Instrumentering, ingen dynamikändring. Efter 0204 är tillväxten 58 % av
ticken, spridningen och spatialindexet 17 % var, och Amdahl-räkningen kräver
att veta vad i dem som kostar innan något byggs. Anropen inuti passen
wrappas nu under sina föräldrar i `--pass-timing`:

- `_growth_system_flora`: `flora_growth.growth_kernel`,
  `world.temperature_of_cells`, `world.excrete_cells`,
  `_release_flora_slot`, `store.set_flora_claims`, `_flora_cell_buffers`;
- `_dispersal_system_flora`: `_add_or_create_flora_in_cell`,
  `world.add_nutrient`, `world.take_nutrient`;
- `store.rebuild_spatial_index`: `_clear_prev_id_entries`.

Kärnan slås upp som modulattribut vid varje anrop, så omslaget träffar den
men inte gathers i argumentlistan: skalets egen tid — gathers, scatters,
allokeringar och slumptal — är föräldern minus raderna under den. Metoder
som anropas från flera pass står under det första och summerar alla anrop.
Ingen kod i `population.py` eller `organism_store.py` är rörd.

Bitprov mot `901a590`: noll skillnad utan flaggan; med flaggan identisk bana.

### Hydrokärnorna blir seriella (0204)

Prestanda. `hydro.soil_pass` och `hydro.derive_water` var kompilerade med
`parallel=True`, och `kor.sh` sätter sedan 0117 inte trådantalet — numba tog
maskinens alla 24.

**Baslinjen och trådsvepet** (`runs/p203-trad`). `f6-256-utan-fauna` med
0202 kördes till tick 15 000 (~248 000 plantor, jämvikt) på ledig maskin,
och därefter mättes fem fönster om 1 000 tick med olika trådantal i samma
körning, via `numba.set_num_threads`:

```
pass (ms/tick)                24 trådar  1 tråd  4 trådar  12 trådar  24 igen
totalt                            49,6    43,4     43,6      44,0      51,0
_growth_system_flora              25,4    25,1     25,3      25,4      25,7
_dispersal_system_flora            7,3     7,3      7,2       7,2       7,2
store.rebuild_spatial_index        7,3     7,3      7,3       7,4       7,4
world.step                         9,5     3,6      3,6       3,9      10,5
  hydro_pass                       6,2     0,65     0,61      0,83      7,2
  transport_pass                   1,4     1,4      1,4       1,4       1,4
```

Parallelliseringen gav ingenting vid något trådantal, och med standardens
24 kostade trådstarten tio gånger svepet. Processen höll dessutom ~6 kärnor
sysselsatta i väntan (568–638 % CPU), vilket stör varje annan körning på
maskinen. Kontrollfönstret med 24 trådar sist ligger nära det första;
mätningen har inte drivit.

**Amdahl, från 43,4 ms:** tillväxten 58 %, spridningen 17 %, spatialindexet
17 %, hela världen 8 %. Målet ~25 ms kräver ytterligare ~18 ms; tillväxten
är enda pass som räcker ensamt, och bara om den blir 3,7 gånger snabbare.
Realistiskt är en kombination — tillväxten halverad och spridning plus index
ned 40 %.

**Bitarna berodde på maskinen.** Sluttillståndet efter `liten6` 400 tick
skilde sig mellan 24 och 1 tråd på ren HEAD: markvattnet i 4 av 4 096
celler, relativt 1,8e-16. Med `fastmath` avrundas en cell olika i
vektorkroppen och i den skalära svansen, och var gränserna hamnar beror på
hur loopen delas mellan trådarna. **Banan från ett givet frö var alltså
beroende av kärnantalet** — sandlådan med en kärna och den här maskinen med
24 gav olika banor i sista biten.

Bitprovet görs därför mot HEAD med en tråd, och där är banan identisk: alla
85 tillståndsarrayer bitvis lika efter `liten6` 400 tick och `f6-256-utan-
fauna` 300 tick, och 0204 ger samma bitar vid 1 och 24 trådar. Mot HEAD med
standardens 24 skiljer de fyra cellerna. Den enda utskrivna skillnaden är
vattenbalansens residual i rökprovet, 2,6e-16 mot 1,3e-16: `soil_pass`
summerar nederbörden i loopen, och med `fastmath` vektoriseras den
reduktionen olika i den parallella och den seriella kärnan. Vattenledgerns
tillförda summa skiljer en ulp (1,5e-16 relativt i f6-256); alla fält och
all näringsbokföring är identiska.

**Utfall**, `f6-256-utan-fauna` tick 200–700 (204 000 plantor), omväxlande:

```
                 HEAD          0204
totalt        47,8 / 46,8   40,5 / 40,4   ms/tick
hydro_pass     6,9 / 6,2    0,64 / 0,64
```

−6,8 ms/tick, 14 %. Rökprovet godkänt.

### Passtidtagningen ser in i världspasset (0203)

Instrumentering, ingen dynamikändring. Utan fauna är `_step_world_and_flora`
i praktiken hela ticken, och `--pass-timing` sade då bara att allt gick åt
till ett ställe. Passet delas nu upp: `world.step` och dess åtta delpass,
`_drift_system`, `_growth_system_flora`, `_dispersal_system_flora` och
`store.rebuild_spatial_index`. Metoderna wrappas på instanserna precis som
systempassen, så att anropen inifrån `world.step()` träffar omslagen;
raderna indenteras under sin förälder och deras andelar summerar inte.
Kostnaden är tolv klockavläsningar per tick.

Bitprov mot `55aebef`: noll skillnad utan flaggan, och med `--pass-timing`
påslaget är banan identisk — enda skillnaden är tidtagningsblocket.

**Första fyndet, under last.** Maskinen delades med ett tiotal externa
processer (load 13–16 av 24 kärnor). `liten6`, 150 tick efter uppvärmning:

```
NUMBA_NUM_THREADS    hydro_pass    tick totalt
        1              0,10 ms      12,5 ms
        4              0,22 ms      12,1 ms
       24 (standard)  11,07 ms      24,2 ms
```

Hydrokärnorna `soil_pass` och `derive_water` är kompilerade med
`parallel=True`, och `kor.sh` sätter sedan 0117 inte längre trådantalet.
Med maskinens alla trådar och kärnorna upptagna av andra väntar varje
parallell region på trådar som inte får köra — samma patologi som 0118
beskrev för tillväxtkärnan. Hur stor den är på ledig maskin och vid f6-256
är **inte mätt**; det är nästa mätning, och den avgör om något ska byggas.

### Utgångsläget sås vid jämvikten (0202)

Dynamikändring. `_NUTRIENT_INIT_BASE` och `_DETRITUS_INIT_BASE` i
`scenario.py` — och motsvarande standardvärden i `WorldParams` — kalibreras
mot den uppmätta jämvikten i p201 i stället för att härledas ur 0086:s
identitet, som bara kände mineraliseringens förlustväg:

```
                          före     0202
nutrient_init (bas)      0,117    0,0280   fri + flora vid jämvikt, per cell och bördighet
detritus_init (bas)      21,16    2,69     förna vid jämvikt, kg per cell och bördighet
detritus_structure_init   0,93    0,91     förnans sammansättning i p201
```

Florans andel läggs i den fria poolen som i 0086, eftersom sådden betalas
därifrån; sådden krymper därmed av sig själv, 1,38e6 → 3,13e5 kg i f6-256.
Konstanterna är markerade som kalibrerade, och förbehållen står i
kommentaren: förlusten per varv bestäms av terrängens hydrologi, så värdena
är jämvikt för f6-256:s terräng, och att de skalar linjärt med bördigheten
är antaget.

**`f6-256-utan-fauna`, 20 000 tick (`runs/p202`):**

```
mån     N tot   fri  flora  förna  förlust/mån  plantor   M_flora    p201 samma mån: N, plantor
   0   10 739 2 494  4 842  3 403      —        241 617   3,13e5        53 930  1 048 668
  60   10 624 2 271  4 675  3 679    13,96      139 519   2,13e5        50 932    343 924
 180   10 487 1 530  5 463  3 494    13,05      216 079   2,49e5        44 287    216 929
 396   10 341 1 010  5 994  3 337    12,53      251 224   2,37e5        29 780    331 677
```

Den totala näringen ligger inom 1–3 % av p201:s jämviktsbedömning
(10 300–10 600 kg) från första ticken och rör sig 0,1 % per år; förlusten är
4 % över tillförseln vid slutet, mot 22 % efter 1 600 månader i p201.
Förlustvägarna står redan i jämviktens fördelning — 57 % sediment, 29 %
löst, 14 % mineralisering. **Inkörningen av näringen är borta.**

Floran landar nära men inte inom fem procent: 2,37e5 kg mot p201:s 2,56e5
(−7 %) och 251 000 plantor mot ~266 000 (−6 %), med en dal till 140 000
plantor vid månad 60. Sådden lägger ut plantor på 1,32 kg medan jämviktens
median är 0,3, och storleksfördelningen byggs om genom fröregn och
etablering. Den genetiska sammansättningen relaxerar dessutom på egen
tidsskala och startar om från utgångsgenotypen: frömassan är 0,156 vid
slutet mot p201:s 0,212, och fröregnet 912 per tick mot 220. **Näringen är
i jämvikt; floran har kvar sin evolutionära inkörning**, och den går inte
att så bort med näringsparametrar.

**`liten6`, 20 000 tick (`runs/p202l`):** 672 kg sådd näring planar ut kring
~200 kg, förlusten 15 % över tillförseln vid slutet. 0202 sår alltså
fortfarande omkring tre gånger för högt i den terrängen, mot omkring
sjutton gånger före (3 370 kg, räknat ur de gamla basvärdena) —
terrängberoendet syns, som förutsagt.

**Faunan.** I `liten6` dog faunan ut vid månad 36–48. Referensen på ren HEAD
höll faunan vid liv över 3 000 tick (78 djur), men bara på en sådd flora
fyra gånger större som själv rasade 86 600 → 6 700 kg på 60 månader.

`f6-256` med fauna, 5 000 tick, samma frö:

```
mån      0202 (p202f)          ren HEAD (p202f-ref)
        djur  plantor           djur  plantor
 12        4  193 090             23  802 935
 24        0  165 261             10  625 965
 48        0  142 594              3  408 516
 84        0                       0  264 441
```

93 av 94 döda i p202f dog av svält, vid en flora på 2,5e5 kg — samma som
världen bär på lång sikt. **Faunan bär sig inte i `f6-256` med eller utan
0202;** den har levt på den övergående överskottsfloran, och 0202 flyttar
bara utdöendet från månad ~84 till ~24. Det är samma fråga som den öppna
raden om `f6-256-mager` efter 0197, när förnan slutade vara föda — och den
är nu nästa punkt i kön.

Sådden skapar fortfarande plantor som inte bär sig: 72 965 av 314 752,
23 %, dör av svält vid första ticken (20 % före).

Rökprov `liten6` 400 tick, seed 1: invariantsviten godkänd.

### Floran står still, näringen inte (p201)

*Analys av `runs/p201`: `f6-256-utan-fauna`, 80 000 tick = 1 600 månader,
seed 1, 0201-koden. Konsol och världslogg var tolfte månad, alltså samma
årsfas i varje rad. Ingen kodändring.*

Banan är tick för tick densamma som p198 fram till tick 40 000 (antalet
plantor identiskt i varje jämförd rad), eftersom 0199–0201 inte rör
dynamiken.

**Näringen, ur ledgern.** Totalen räknas som tillfört minus förlorat —
världsloggens `nutrient_in_flora` visade sig vara enbart vävnaden, se nedan.

```
mån    N tot   fri   flora  förna   förlust kg/mån   löst  förna  miner
 240   40 018 22 575 10 495  6 947       77,8          78 %   17 %    5 %
 601   21 322  5 736 10 345  5 241       47,6          64 %   30 %    6 %
 961   14 643  2 337  8 232  4 075       24,5          49 %   42 %    9 %
1322   12 308  1 513  7 201  3 594       16,8          38 %   51 %   11 %
1562   11 570  1 257  6 879  3 434       14,7          34 %   54 %   12 %
```

Förlusten och vägarnas andelar gäller de senaste tio åren före raden.
Tillförseln är 12,06 kg/mån genom hela körningen.

**Jämvikten är inte nådd efter 133 år.** Förlusten ligger fortfarande 22 %
över tillförseln. p198:s extrapolation — 11 200 kg, tidskonstant 335 månader
— höll väl i första halvan (14 804 förutsagt mot 14 777 uppmätt vid månad
948) men svansen är långsammare: anpassningen ger asymptot 10 940, 10 790
och 10 570 kg och tidskonstant 353, 379 och 429 månader när den startas vid
månad 600, 800 respektive 1 000. Relaxationen är alltså inte en enda
exponential. Bästa bedömning: jämvikten ligger kring **10 300–10 600 kg**,
och sådden på 53 930 kg är **drygt fem gånger** den.

**Förlustvägarna byter plats under förloppet.** Så länge den sådda förnan
mineraliseras och fyller den fria poolen dominerar urlakningen, 78 % vid
månad 240. När poolen tömts tar sedimentet över: 54 % sediment, 34 % löst
och 12 % mineralisering vid slutet. **Mineraliseringsvägen, den enda
0086:s identitet räknade med, har aldrig burit mer än 12 %.** Näringen går
omkring tolv mineraliseringsvarv per förlust vid slutet, inte de hundra
identiteten förutsätter.

**Floran står nästan still.** Över de sista 360 månaderna: biomassan
2,63e5 → 2,59e5 kg (−1,5 %), antalet plantor 277 000 → 270 000 (−2,6 %).
Asymptoterna ligger nära: 2,56e5 kg och ~266 000 plantor. Florans näring
är 6 840 kg, varav **56 % i reserv och reproduktionspool** och resten i
vävnad.

**Fröregnet bottnade — p198:s förutsägelse var fel.** p198 såg frön per
tick halveras på omkring hundra månader och förutsade att antalet plantor
skulle börja falla på allvar. Uppmätt bottnar fröregnet kring 220 per tick
från månad ~1 000 och ligger sedan still (219, 225, 256), etableringen
ligger kring 95 per tick mot dödlighetens ~90. Fallet var en del av
relaxationen, inte en trend.

Mognadsandelen ligger kvar på 11–12 % och storleksgrinden binder fortsatt;
95 % av reproduktionspoolen ligger hos omogna. Selektionen har nästan
planat ut: frömassan 0,207 → 0,212 över de sista 500 månaderna,
temperaturoptimum stilla på 11,0 °C, vuxenmassan sjunker långsamt 24,3 →
24,0 kg och rotallokeringen kryper 0,639 → 0,646.

**Jämviktens sammansättning**, anpassad från månad 1 000 (vid slutet inom
parentes):

```
fri näring     ~1 000 kg     (1 234)
flora           6 375 kg     (6 839)   2,58e5 kg biomassa, ~266 000 plantor
förna           3 224 kg     (3 410)   7,06e5 kg, strukturandel 0,91
```

Mot sådden: fri 9 240, flora 21 390 (1,38e6 kg i 1,3 miljoner plantor),
förna 23 270 kg (5,55e6 kg). Förnan såddes drygt sju gånger för hög,
floran drygt tre gånger.

**Mätfel på vägen.** Världsloggens `nutrient_in_flora` summerar bara
vävnaden (`mass · nutrient_content(structure)`). Ledgern räknar dessutom
`flora_reserve` och `flora_repro_pool`, och med dem stänger summan mot
tillfört minus förlorat på 3e-8 kg. Loggfältet saknar alltså 56 % av
florans näring vid slutet; läsare som summerar loggens pooler får en värld
som förlorat en tredjedel av sin näring. Samma familj som 0190:s
"instrument som tyst rapporterar noll".

**Körtidsbaslinjen.** Uppstarten tog 40,8 s på den här maskinen, mot 135 s
i sandlådan (0199). Maskinen delades med tre externa processer från tick
~33 000, och ms/tick därefter (72–77) duger inte som baslinje; fram till
dess ligger p201 och p198 inom en procent av varandra, median 70 ms/tick
vid ~320 000 plantor.

### Förlusten har tre vägar (0201)

Instrumentering, ingen dynamikändring. `_nutrient_lost_total` var en summa
av tre sänkor som inte gick att skilja åt i efterhand, och p198 kunde därför
inte säga vilken som bestämmer jämvikten. Vägarna ackumuleras nu var för sig
vid samma skrivställen som summan:

- **löst** — urlakningen till havet och havscellernas tömning
  (`hydro.leach_pass`),
- **förna** — sediment som transporteras ut i havet (`sediment_pass`),
- **mineralisering** — `nutrient_loss_frac` av det som frigörs vid
  nedbrytningen.

Summan är orörd och förblir den bokförda storheten; balansen och
invarianterna läser den. Vägarna skrivs till världsloggen
(`nutrient_lost_dissolved`, `_sediment`, `_mineral`), till
`nutrient_balance()` och till sammanfattningen.

I samma ärende rättas sammanfattningens näringstakt, som delade `pop.t` med
3 600 som om den vore sekunder: "+2713 kg/h" var 0,754 kg/mån, och
"tidskonstant 0 h" var 108 månader. Omsättningsraden antog att all förlust
gick via `nutrient_loss_frac` och skrev därför alltid "100 varv innan
förlust"; den härleds nu ur mineraliseringsvägen ensam och delas med den
uppmätta totala förlusten. Slutradens "urlakat" var summan av alla tre
vägarna och heter nu "förlorat".

`liten6` 400 tick, seed 1:

```
förlust   löst 46,16 (19 %)  förna 187,30 (78 %)  mineralisering 5,61 (2 %)
omsättning 0,022 varv/mån, 2 varv innan förlust
```

**Sedimentet dominerar, och näringen hinner bara två varv.** Det är en
enda körning i den lilla världen under dess inkörning, inte ett
jämviktsvärde — men det säger att 0086:s identitet, som härledde
utgångstillståndet ur mineraliseringsvägen ensam, räknade med en sänka som
står för två procent. f6-256-fördelningen mäts i mättnadskörningen som
följer.

Bitprov mot `bd87b78`: loggraderna identiska utom de tre avsedda raderna i
sammanfattningen; världsloggen identisk fält för fält utöver de tre nya.
Vägarnas summa skiljer sig från den bokförda summan med 3e-13 kg
(avrundning). Invariantsviten godkänd.

### Mättnaden låg längre bort än scenariot trodde (p198)

*Analys av `runs/p198`: `f6-256-utan-fauna`, 40 000 tick = 800 månader,
seed 1, 0198-koden. Ingen kodändring.*

Frågan scenariot ställdes för: var ligger florans jämvikt och hur lång tid
tar den. **Svaret är att ingenting ligger still efter 800 månader.** Världen
avvecklar det överskott den såddes med, och relaxationen är ungefär fyra
gånger långsammare än förutsägelsen i scenariofilen.

**Samplingen är aliaserad mot årstiden.** Världsloggen skrevs var hundrade
månad (8 år 4 mån) och konsolen var tjugonde (1 år 8 mån); båda slår bara
tre faser av året. Jämförelser görs därför mellan rader med samma fas, i
konsolen var tredje rad. Världsloggens fält är dessutom ögonblicksbilder av
en enda tick.

```
mån    N totalt   fri     flora   förna   förlust kg/mån
 20     52 776   9 278   22 981  20 517        58
200     42 945  26 217    9 679   7 049        82
500     24 789   7 704   11 296   5 789        52
800     16 794   3 290    9 034   4 470        30
```

Tillförseln är konstant 12,06 kg/mån (`nutrient_input · bördighet ·
celler`, exakt). Förlusten har aldrig understigit den och är fortfarande
2,5 gånger större. Den fria poolen steg först till 26 000 kg när den sådda
förnan mineraliserades, och har sedan fallit.

**Jämvikten, extrapolerad.** En exponentiell anpassning av den totala
näringen från månad 300 och från månad 400 ger samma svar: tidskonstant
**335 månader (28 år)**, asymptot **11 200 kg**. Anpassningen förutsäger
förlusten vid månad 500 och 800 inom en kilo per månad. Sådden lade in
53 930 kg — **4,8 gånger jämvikten** — och vid slutet återstår 33 % av
överskottet. Inom 5 % av asymptoten når världen först kring **78 000 tick**,
ungefär 130 simulerade år.

**Förutsägelsen i scenariofilen höll inte.** Den sa att förnan låg 3,5
gånger över sin flödesjämvikt och att strukturfraktionens halveringstid,
~60 månader, satte relaxationen. Uppmätt ligger förnans näring 7–9 gånger
över sin asymptot och förnans massa relaxerar med 390–470 månader. Det som
bestämmer takten är inte nedbrytningen utan systemets förlust: näringen går
många varv mellan förna, fri pool och flora innan den lämnar världen.

**Floran följer näringen i massa men inte i antal.** Biomassan faller
4,6e5 → 2,9e5 kg med tidskonstant ~320 månader mot ~2,4e5 kg. Antalet
plantor planade ut kring 330 000 vid månad 300–440 och sjunker sedan jämnt,
10 % på 360 månader, utan krökning att anpassa.

**Reproduktionen rasar medan beståndet står still.** Frön per tick i samma
fas: 12 700 → 956 (vinter, månad 300 → 600) och 4 325 → 550 (sommar, 400 →
700). Plantor som passerar alla grindar faller från 23 000 till 323.
Storleksgrinden binder: 11 % av beståndet är moget, p90 av massan faller
3,3 → 1,9 kg, och medelvärdet för vuxenmassan står kvar på ~24,7 kg utan att
selektionen rör det. 96 % av reproduktionspoolen ligger vid slutet hos
omogna plantor, mot 79 % i 0198:s rökprov. Etableringen, ~100 per tick,
bär fortfarande dödligheten, men fröregnet som bär etableringen halveras på
omkring hundra månader — antalet bör börja falla på allvar.

**Genetiskt stationär är floran inte heller.** Frömassan fyrdubblas och
stiger fortfarande (0,043 → 0,196), rotallokeringen går 0,50 → 0,63 i takt
med att näringen tunnas ut, och temperaturoptimum går 15 → 11 °C, vilket är
breddgradens årsmedel.

**Fynd på vägen.**

- Sådden skapar plantor som inte bär sig: 265 900 av 1 315 216, 20 %, dör
  av svält vid första ticken.
- Sammanfattningens näringstakt delar `pop.t` med 3 600 som om den vore
  sekunder. "+43411 kg/h" är 12,06 kg/mån och "tidskonstant 0 h" är
  meningslös. Omsättningsraden antar att all förlust går via
  `nutrient_loss_frac`, vilket inte stämt sedan urlakningen och
  sedimenttransporten kom. Samma familj som 0199: instrument med fel
  enhetsetikett.
- `nutrient_lost` är en summa av tre förlustvägar — urlakning till havet,
  sediment till havet och förlustandelen vid mineralisering — och går inte
  att dela upp i efterhand. Därför går varken den dominerande vägen eller
  jämvikten att härleda mekanistiskt ur den här körningen.
- Massakvoten flora/fauna blir 2,9e17 och omsättningsraden säger "ingen
  omsättning alls" när faunan är noll.

**Förbehåll.** Asymptoten är extrapolerad över de sista 400–500 månaderna.
Långsammare moder — evolutionen och det fallande fröregnet — kan flytta
den. Att den totala näringen inte når jämvikt före ~78 000 tick står sig
ändå: förlusten ligger 2,5 gånger över tillförseln vid slutet.

**Följd för planen.** Varje f6-256-körning kortare än så mäter en
övergång, inte ett tillstånd — samma slutsats som 0086 drog och åtgärdade,
men identiteten därifrån kände bara `nutrient_loss_frac`. Ordningen blir
0201 (förlustvägarna och enheterna), en ny mättnadskörning med
årsfasad världslogg, och sedan 0202 (utgångstillståndet härlett ur de
uppmätta förlustvägarna).

### Id-nollningen växte med historien (0200)

`rebuild_spatial_index` nollställde id-uppslaget med `fill(-1)` över hela
uppslagsvidden — som dimensioneras efter **högsta id någonsin**. Id
återanvänds aldrig, så kostnaden växte med ackumulerade födslar i stället
för med de levande: 0,35 ms per miljon utdelade id och bygge i sandlådan,
utan tak. En 80 000-tickskörning med ~130 födslar per tick slutar vid ~10
miljoner id; kostnaden är liten i dag och obegränsad i morgon. Mönstret ur
taxonomin: en struktur som skalar med historien i stället för med nuet.

Nu nollas i stället förra byggets poster — samma `_prev`-mönster som
florafälten redan använder, med induktionen dokumenterad vid anropsplatsen:
varje bygge nollar exakt förra byggets poster innan det skriver sina egna,
och ingen annan kod skriver tabellen. Metodvalet är en uppmätt hybrid:
sekventiell `fill` växer ~0,35 ms per miljon id, riktad nollning i
slotordning är flat ~2,4 ms vid 350 000 poster, så kurvorna korsas vid
ungefär tjugo gånger posterna och tröskeln ligger där. Ett ärligt
förbehåll: vid dagens id-tal är skillnaden ände mot ände inte mätbar över
sandlådans brus (±5 ms mellan omgångar vid 30–45 ms per bygge) — talen ovan
är isolerade mätningar av de två operationerna, och patchens värde är taket,
inte millisekunderna i dag.

Verifierat i tre steg: egenskapstest med 300 churnrundor inklusive ett
id-hopp till 5 miljoner som tvingar båda grenarna och kapacitetsväxten,
tabellen bitlik `fill(-1)`-referensen i varje runda; bitidentisk bana mot
0199 i `liten6` 400 tick seed 1; invariantsvit godkänd.

### Klockan svarade på fel fråga (0199)

`SLUT`-raden mätte tickloopen och kallade det körtid. Vid liten skala är det
nästan samma tal; vid f6-256 är det inte det: uppstarten — terränggenerering,
sådd av 1,3 miljoner plantor och invariantprovet vid tick 0, som körs
ovillkorligt över hela beståndet — tog 135 sekunder i sandlådan mot loopens
3,3 för en tick. p198-körningens `SLUT: 40000 tick på 2848.4s` utelämnade
alltså någon minut som faktiskt förflöt.

Raden redovisar nu tre tal: `uppstart`, loopens tid som förr (pausjusterad
när servern kört), och `totalt` som deras summa. Tolkstart och importer,
ett par sekunder, ligger utanför vad filen kan mäta om sig själv. Stämpeln
sitter i `_run_inner`, så `--seeds 1,2,3` får en riktig uppstartstid per
frö i stället för en delad.

I samma ärende — körskriptets självrapportering — rättas
`--world-every`-hjälpens enhet: den sade *simulerade sekunder*, enheten är
simulerade **månader**. Felet är inte kosmetiskt; p198 kördes med
`--world-every 100` i tron att talet var tick och fick 8 världsloggrader i
stället för 400. Mönstret är taxonomins "instrument med fel enhetsetikett",
och instrument som tyst levererar en femtiondel av sin data är släkt med
instrument som tyst rapporterar noll.

### Etableringens mätpunkter (0198)

Instrumentering inför florarevisionen, ingen dynamikändring — banan verifierad
bitidentisk mot 0197 i `liten6` 400 tick, seed 1.

Tre saker som revisionens frågor inte gick att svara på ur befintliga loggar:

- **Trängseln där fröna landar**, som fröviktade kvantiler
  (`flora_seed_crowd_p10/median/p90`). Etableringens halvmättnad växer med
  `exp(2·crowd)`, och spridningsskalan är ett par cellbredder, så fröregnet
  möter beståndens täthet och inte världsmedlets. Uppmätt i rökprovet: median
  2,34 mot ett världsmedel under 1 — halvmättnaden i landningscellerna är
  alltså `0,05·e^4,7 ≈ 5 kg`, inte de 0,05 formeln lovar på öppen mark.
- **Etablerarnas frömassa** (`flora_est_seed_mass`, summa). Tillsammans med
  det redan derivable flödesmedlet `dispersed_mass/seeds` (0,88 g i p197, mot
  beståndsmedlets 47 g — fröregnet domineras totalt av småfröna) ger den
  selektionens tre viktningar på samma axel.
- **Poolerna hos omogna** (`flora_pool_immature`, `flora_reserve_immature`,
  `flora_carbon_immature`). Allokeringen viks av från inkomsten oavsett
  mognad; i rökprovet låg 79 % av reproduktionspoolens näring hos plantor som
  inte passerar storleksgrinden och alltså inte kan tömma den.

Kvantilerna glesas med jämn stride över 20 000 frön så att partitioneringen
inte kostar i varje tick; overhead ej mätbar mot baslinjen i `liten6`.

Scenariot `f6-256-utan-fauna` läggs till för mättnadsmätningen: samma värld
som `f6-256` men noll djur, eftersom ingen körning hittills nått stationärt
tillstånd och florans jämviktsläge och jämvikts*tid* är okända.

### Förnan var inte föda (0197)

`detritus` är nedbrytningssubstrat: dött organiskt material på väg mot
`nutrient`, vars konsumenter är nedbrytare som modellen inte har. Djuren åt det
ändå, och det var **81,8 procent av allt som ingesterades**.

**Hur det smög sig in.** `prefer_detritus=True` var rimligt när `detritus` betydde
kadaver. Sedan floran fick mortalitet och exkretionen började koncentrera
strukturmaterial blev poolen förna, och matgrenen följde med utan att någon
prövade om den hörde hemma. `c3b2cf2` noterade själv att *"flaggan var rimlig när
detritus betydde kadaver"* och ersatte den med värdestyrt val; `b7ecd09` skilde
kadavret från förnan, löste asätarnischen och skrev uttryckligen *"förnan är
fortfarande ätbar; felet var att kadavret drunknade i den"*. Båda rättade rätt sak
och lämnade grenen kvar. Det är ett fält som bytte innebörd medan dess läsare stod
still — samma familj som `graze_search_a`, fast på en pool i stället för en
konstant.

Kadaver är något annat och stannar. Asätande är en verklig nisch, `carcass` är
dess resurs, och `diet` är fortfarande en avvägning mellan verkningsgraderna.

**Mätt före.** `f6-256-mager`, 500 tick, 51 373 födoanrop:

```
                     ingesterat    andel    värde per kilo (median)
levande flora           8 665 kg    18,2 %        0,195
förna                  39 000 kg    81,8 %        0,030
kadaver                    23 kg     0,0 %        0,533
```

Förnans strukturandel har medianen 0,929, så den assimileras till tre procent.
Djuren fyllde alltså magen med material de inte kunde tillgodogöra sig och
exkreterade nästan allt tillbaka till samma pool — precis den självförstärkande
slingan som `c3b2cf2` beskrev och trodde sig ha brutit.

**Uppmätt utfall.** Samma scenario och frö efter borttagningen:

```
                       före        efter
ingesterat          47 700 kg     7 962 kg      −83 %
därav flora            18,2 %       99,8 %
assimilerat ur flora  1 687 kg     1 776 kg      +5 %
```

Djuren får alltså **mer** näring ur en sjättedel av materialet. Hela skillnaden
var passage.

800 tick mot 0196: beståndet 36 → 15, födslar 109 → 52, dödsfall 153 → 117.
Massförlusten vid död är oförändrad (37,1 mot 37,6 procent) och invariantsviten
godkänd med drift 3,80e-10, den lägsta hittills.

**Beståndet faller, och det är väntat.** Den magra världen har 250 000 kg flora
mot 1,3 miljoner kg förna. Att ta bort fem sjättedelar av födan i en värld valt
för att vara knapp ger färre djur; det säger ingenting om ändringen är rätt.
`M_min` binder nu i 15,5 procent av dödsfallen mot 6,6 före, alltså fler mycket
små djur som svälter. Om `f6-256` med fyra gånger tätare flora bär det är en fråga
för nästa körning.

Det är också först nu som Fas 2:s hypotes går att pröva: fram till den här
patchen formade konsumenterna inte växtligheten, de levde på ett lager som
primärproduktionen fyllt på i förväg.

### Reparationen lagade skada som inte fanns (0196)

Två fel i samma post, och de förstärkte varandra.

**Efterfrågan tog aldrig hänsyn till hur mycket skada som fanns.** `R_des` sattes
av kapaciteten och smärtan, och `R_max` band i 99,2 procent av tickarna medan `D`
hade medianen 0,0000 i varje massakvintil. Djuret betalade alltså full kapacitet
varje tick för att laga skada det inte hade. Uppmätt på `f6-256-mager` över 41 708
agenttick: 375 enheter reparationsförmåga köptes, 81 användes — **77 procent av
energin köpte ingenting.** Efter rättelsen är siffran 100,0 procent, 100,2 enheter
köpta och 100,2 använda.

**Kostnaden skalade inte med kroppen.** `repair_E_per_D = 2,0e6 J` per enhet `D`
var oberoende av massan medan allt annat underhåll går som `M^0,75`. Uppmätt
kostade reparationen 41,5 procent av basalomsättningen för den minsta
massakvintilen och 3,5 för den största — en faktor tolv, åt fel håll, i en
population som dvärgat. Talet var dessutom uttryckligen fittat: kommentaren löd
*"var 0.02 → sänkt: billigare reparation gör det evolutionärt lönsamt"*.

**Reparation är anabolism av skadad vävnad.** Att laga andelen `R` av en kropp på
`M` kilo är att bygga om `R · M` kilo vävnad, till samma syntesarbete per kilo som
tillväxten betalar sedan 0191:

```
E_per_D = M · E_labile · (1/anabolism_eff − 1)
```

Ingen ny konstant. `repair_E_per_D` faller.

De två hänger ihop av konstruktion: formändringen ensam hade femdubblat kostnaden
medan 77 procent slösades, och skadegränsen ensam hade lämnat massaskalningen fel.
Tillsammans går aggregatet 7,4 → 5,1 procent av basalen medan formen blir rätt åt
båda hållen.

**Uppmätt utfall.** `f6-256-mager`, 800 tick, frö 1, mot 0194:

```
                                 0194        0196
reparationens andel av basalen   7,4 %       5,1 %
andel av energin som köpte något  23,4 %     100,0 %
kostnad/basal, minsta kvintil    0,415       0,018
kostnad/basal, största kvintil   0,035       0,053
bestånd vid t=800                  22          36
födslar / dödsfall             58 / 116   109 / 153
massförlust vid död, median      37,8 %      37,1 %
D vid död, median                0,037       0,038
```

Massförlusten och skadan vid död är oförändrade, vilket är vad som ska hända:
0194:s mekanism är orörd.

**Vad rättelsen avslöjar.** Med efterfrågan bunden av skadan binder nu `D/eta` i
97,7 procent av tickarna och `repair_capacity` i drygt två. Den genetiska axeln
har därmed nästan ingen konsekvens — men felet ligger inte i gränsen utan i att
det inte finns någon skada att laga. `D` har medianen 0,0000, medianen vid död är
0,038 av en budget på 1, ingen individ har någonsin nått `D_max`, och `dD_starve`
kan inte döda ens vid full svält. **Hela skade- och reparationssystemet är nästan
inert.** Det är nästa sak att undersöka, och det är en mätning innan det är en
patch.

### Sammandraget läser dödsposten (0195)

Instrument, ingen mekanism. `sammandrag.py` läste bara orsak, tid och ålder ur
`life.jsonl`. Dödsposten bär sedan 0190 verkliga `M`, `M_reserve`, `M_fetus` och
`D`, och de fälten var det som fattades för att kunna svara på två frågor som
0193 och 0194 lämnade öppna.

Nytt i utdata: `dodsmassa_per_fonster`, `dodsreserv_per_fonster` och
`dodsskada_per_fonster` som kvantiler per tidsfönster, samt tre korstabeller mot
årstid — `dodsalder_per_manad`, `andel_med_fett_per_manad` och
`dod_per_manad_och_aldersband`.

De två frågorna:

**Binder mobiliseringstaket i kylan?** 0194 gav p90 0,18 kg reserv vid död mot
3e-18 i 0193. Klumpar de fettrika dödsfallen sig i vintermånaderna gör taket från
0193 vad det ska; ligger de jämnt över året är två basalomsättningar för lågt satt.
`andel_med_fett_per_manad` räknar dödsfall där reserven översteg en procent av
kroppsmassan.

**Skriver vintern om vad kroppen är?** `M_peak_tau = 12` månader mot en uppmätt
medianlivslängd på 15,9. Är svältdödsfallen koncentrerade till andra levnadsåret
hos djur som klarade första vintern har den gamla toppen följt med och tau är för
lång. `dod_per_manad_och_aldersband` delar dödsfallen på 0–1, 1–6, 6–12, 12–24 och
över 24 månader, satt mot `A_mature` som ligger på 6–12 i körningarna.

`M_peak` finns inte i posten, men eftersom `M_waste_frac` binder i 99,1 procent av
svältdödsfallen är toppen `M / M_waste_frac` för dem.

Ändringen rör bara läsaren, så den kan köras mot p193 och p194 utan att
simuleringarna görs om.

### Dödströskeln och svältskadans ramp sätts ihop (0194)

Två konstanter mätte samma storhet mot oförenliga trösklar. Döden inträffade vid
`M_waste_frac = 0,075` av toppmassan; svältskadans ramp gick 0,85 → 0,55 och nådde
alltså full svårighetsgrad i ett spann som djuret passerade och sedan levde vidare
i under hela sin nedgång.

**0,075 var det gamla absoluta villkoret omskrivet, inte fysiologi.** 0,14 kg mot
en `M_target` kring 2 kg ger 0,07, och andelen bevarade magnituden i stället för
att införa den riktiga storheten. Uppmätt dog djuren vid 6,9 procent av sin
toppmassa — efter **93 procents massförlust**. Inget däggdjur når i närheten.

Förlust av mager vävnad vid svältdöd ligger på 30–40 procent hos däggdjur.
Modellens `M` *är* mager vävnad — reserven ligger utanför — så 0,65 svarar mot 35
procents förlust och är den storhet litteraturen mäter. Totalmassans 30–50
procent går inte att använda som ankare, eftersom modellens reservtak tillåter upp
till 74 procent fett av `M` mot däggdjurens 5–15. `starve_mass_crit_frac` flyttas
till samma tal, så att full svårighetsgrad sammanfaller med döden i stället för
att ligga i ett spann som inte går att befinna sig i.

**Mätt före.** Referensen ska vara toppmassan och inte den förväntade:
populationen lever stadigt på 0,86 av `expected_mass` i median och 0,35 vid p10,
så en tröskel vid 0,65 mot den storheten hade dödat en fjärdedel av alla levande
agenttick mot tolv procent mot toppen. Att vara liten är inte att svälta — samma
slutsats som p148 drog, och samma som 0180–0182 byggde på.

Tröskeln dödar inte överlevare. Av 144 individer dippade 119 under 0,65 av sin
topp; **åtta kom tillbaka över 0,85, och fyra av dem dog ändå.** Nedgången är i
praktiken enkelriktad.

**Uppmätt utfall.** `f6-256-mager`, 800 tick, frö 1, mot 0193:

```
                              0193       0194
massförlust vid död, median   92,8 %     37,8 %      p10 35,6  p90 43,6
M/M_peak vid död              0,069      0,622
svältfas, median              0,82 mån   0,12 mån
D vid död, median             0,199      0,037
medianålder vid död            6,3 mån   15,9 mån
dödsfall / födslar            97 / 83   116 / 58
bestånd vid t=800               66         22
kadavermassa                  1,33 kg   12,10 kg
```

Massförlusten ligger nu mitt i litteraturens band, och `M_waste_frac` är den
bindande grinden i 99,1 procent av dödsfallen mot `M_min` i 0,9.

**Individerna lever mer än dubbelt så länge, och beståndet är mindre.** Det är
inte en motsägelse: den vandrande döden är borta. Ett djur som tidigare red ut en
vinter på tio procent av sin kroppsmassa och sedan växte tillbaka dör nu, vilket
är vad ett däggdjur gör. Beståndets känslighet för säsong har ökat därför att
den tidigare okänsligheten var ett artefakt.

Nyföddas dödlighet är inte problemet jag befarade: 2,6 procent dör före en
månads ålder. Golvet `M_min` binder bara i 0,9 procent av dödsfallen.

**Två bieffekter att följa.** Kadavermassan niodubblades, eftersom djuren nu dör
med kropp kvar i stället för att ha bränt den. Och tio procent av dödsfallen sker
med fett kvar — p90 för reserven vid död gick 3e-18 → 0,18 kg — vilket är
mobiliseringstaket från 0193 som binder när dräneringen överstiger två
basalomsättningar, alltså i kyla. Det är avsiktligt men bör mätas mot vintern.

**Vad som blir läsbart först nu.** `M_peak_tau = 12` månader skulle enligt sin
kommentar vara "kort mot ett liv". Uppmätt var medianlivslängden 6,3 månader före
patchen och är 15,9 efter, och `M_peak / max(M) någonsin` har medianen 1,0000 —
avklingningen är i praktiken avstängd. Med dödströskeln på 0,075 spelade det
ingen roll; med 0,65 avgör den om en vinterkrympning blir en dödsdom. Den ska
mätas härnäst, inte gissas.

### Fettet gick inte att komma åt (0193)

Taket för mobilisering ur den långsamma reservpoolen var
`M_slow · slow_mobil_frac · dt`, alltså proportionellt mot **det fett som är
kvar**. En sådan takt kollapsar precis när den behövs: ju tommare depån blir,
desto långsammare rinner den, och den sista fjärdedelen är asymptotiskt
oåtkomlig. Djuret svälter ihjäl ovanpå sitt eget fett.

Uppmätt på `f6-256-mager` över 48 181 agenttick:

```
M_slow 0,00–0,05 kg   taket täckte   6,9 % av behovet
M_slow 0,05–0,20 kg                 18,8 %
M_slow 0,20–0,50 kg                 31,7 %
M_slow 0,50–2,00 kg                 50,0 %
M_slow över 2,00 kg                 68,3 %
```

**Taket band i 83 procent av agenttickarna trots att fettet fanns kvar.** 0189
räknade 136 procents täckning, men mot reservtaket 1,18 kg; populationen lever på
medianen 0,33 kg. Deklarerat tak är inte realiserat innehåll — samma mönster som
`traits_clip` och `E_cap`, fast på en tillståndsvariabel.

**Ny form, härledd ur fysiologin.** Lipolysens takt sätts av enzymatisk kapacitet,
som skalar med ämnesomsättningen och inte med depåns storlek, och ett svältande
däggdjur tömmer sitt fett nästan helt. Maximal fettoxidation hos däggdjur når 3–4
gånger basalomsättningen; taket är satt till två, den försiktiga änden:

```
tak = mobil_max_x_basal · k_basal · M_carry^0,75 · dt / E_labile
```

Dräneringen ligger på 1,58 basalomsättningar i median och 1,93 vid p90, så ett
djur i vila kan täcka hela sin dränering ur fettet medan ett kallt eller mycket
aktivt inte kan det. Det är där svälten hör hemma. Gradvisheten ligger kvar men i
depåns storlek i stället för i en avtagande takt. `slow_mobil_frac` faller.

**Alla betalare möter nu samma tak.** Reparationen, trimningen och reproduktionen
anropade `take_energy` **utan `dt`** och fick därför ett femtio gånger generösare
tak än underhållet vid dagens kadens — de stryptes aldrig. Trimningen och
barnöverföringen får `strypt=False`, eftersom den ena är utsöndring och den andra
bygger avkomma; reparationen, reproduktionsavgiften och predationens attackkostnad
får `dt` och möter taket. De hänger ihop av konstruktion: det är ett tak och en
pool.

**Uppmätt utfall.** `f6-256-mager`, 800 tick, frö 1, mot 0192:

```
                              0192       0193
reserv vid död, median     0,0108 kg    0,0000 kg      p90 0,105 -> 3e-18
svältfas, median              1,4 mån     0,82 mån
D vid död, median            0,070       0,199
dödsfall                      121          97
födslar                        83          83
bestånd vid t=800              42          66
M_fauna                      31,8 kg     54,7 kg
byten                        24,0 %      12,8 %
underhåll strypta (liten6)   15,3 %       0,3 %
```

Det som patchen skulle åstadkomma är den första raden: **djuren tömmer nu tanken
innan de dör**, exakt och i alla tre frön av mätningen. Att beståndet stiger är en
följd och inte ett mål; det som betyder något är att svälten nu inträffar när
fettet är slut och inte medan det finns kvar.

Anropen till `underhåll: efter katabolism` föll 79 procent på `liten6` — den
futila cykeln där strypt underhåll tvingade fram katabolism av egen vävnad är
i allt väsentligt borta.

**Ett mätfel i 0190 rättas samtidigt.** Strypningskriteriet i
`instrument_reserv` läste reserven **efter** uttaget och krävde att den räckte
till hela begäran även efter att ha gett vad den kunde. Det underskattade
strypningen grovt: raden rapporterade 18 procent i en körning där den verkliga
siffran var 83. Kriteriet läser nu reserven före uttaget.

**Vad som blir läsbart först nu.** Dödströskeln var konfunderad av det här:
djuren dog med oåtkomligt fett, så `M_waste_frac` gick inte att bedöma. Efter
0193 dör de med tom tank, och mätningen av dödströskeln blir ren. Den är nästa
patch — döden inträffar fortfarande vid 6,9 procent av toppmassan, alltså efter
93 procents massförlust, mot 30–40 procent hos verkliga däggdjur och 60–70
procent enligt kodens egen kommentar. Ingen individ nådde `D_max`:
svältskadan står för en femtedel av skadebudgeten vid dödsögonblicket och kan
inte döda.

### Näringsbalansen sluter sig (0192)

Två fel i samma bevarandelag, ett i modellen och ett i mätningen. Ingen mekanism
i övrigt ändras.

**Golvet skapade massa.** `init_newborn_state` klämde upp den nyföddas massa till
`M_birth_min` utan att någon betalade mellanskillnaden — samma fel som
kommentaren till `M_birth_min` säger att `M_min` gjorde, bara flyttat en rad ner.
Bäraren fyller nu på ur sin egen reserv; räcker den inte föds ungen på den massa
som faktiskt byggdes.

Läckan skalar med födslarna, vilket är varför den var osynlig i de korta magra
körningarna och dominerande i de långa täta. På `f6-256` med 76 378 födslar gav
den 5,52 kg obokförd näring och en monoton drift till **1,09e-04 relativt**,
hundra gånger toleransen. **Samtliga sex referenskörningar i p190b och p191 föll
på invariantsviten**, med fyra till sex brott var och drift som växte monotont
med tiden — 1,49e-06 vid tick 1000 och 1,09e-04 vid tick 3000 i p190b/s3.

**Mätningen såg inte hela modellen.** `Body` har ingen världsreferens och bokför
sina utflöden i egna buffertar som body-passet tömmer till cellen. Predationen
ligger **efter** body-passet och hinner därför fylla på efter tickens sista
tömning: vid tickens slut låg den näringen i ingen pool alls. Eftersom buffertens
innehåll skalar med beståndet såg det ut som en drift som växte med
populationen. `nutrient_balance` räknar nu `in_transit`, och posten skrivs ut i
näringsblocket så att den inte kan hålla massa i tysthet.

**Uppmätt utfall.**

```
                       före 0192    efter 0192
liten6 400 tick         5,82e-07      4,49e-09
f6-256-mager 800 tick   2,60e-07      1,86e-09
```

Faktor 130 respektive 140, och båda ligger nu på float64-brus. `liten6` över 299
tick: balansen drev −7,773e-04 kg medan buffertarna växte +7,816e-04 kg, och
summan var +4,3e-06 kg med största enskilda tick 7,5e-08.

**Så här hittades de.** Ett per-pass-prov visade att world- och florapassen är
exakta till 4e-11 kg över 200 tick, alltså att hela läckan satt i faunan.
`_step_births` gick från +1,18e-03 kg per 200 tick till −5,0e-11 när golvet fick
sin betalare — det var beviset att rättelsen var rätt, och det var precis den
mätning som saknades när samma rättelse förkastades i 0190. Passmätningens övriga
poster visade sig vara artefakter av att mäta mitt i en tick: `_step_deaths` såg
ut att skapa +7,10e-03 kg i en körning där **inget djur dog**. Det var buffertarna.

Beteendeeffekten är liten, som väntat av en påfyllning på några gram per klämd
födsel. `f6-256-mager` 800 tick frö 1: 39 → 42 djur, 72 → 83 födslar, 113 → 121
dödsfall.

**Konsekvens för tidigare körningar.** p190b och p191 bär båda läckan. Den är
liten i absoluta tal — 0,14 till 5,5 kg näring av 5,1e+04 — och slutsatserna om
0191 står, men körningarna är inte bevarandelagsrena och bör inte återanvändas
som baslinje för något som mäter näring.

### Syntesarbetet härleds ur anabolismens verkningsgrad (0191)

Reserven är ren labil massa med `E_labile` per kilo, och materialkravet är ett
kilo per byggt kilo. Verkningsgraden är då per definition kilo vävnad per kilo
bunden reserv:

```
kg reserv per kg vävnad  =  1 / anabolism_eff        =  1,4286
byggarbete               =  E_labile · (1/eff − 1)   =  3,987e6 J/kg
```

Talet som stod där var 10 000 J/kg för både `growth_E_per_kg` och
`gestation_E_per_kg`, alltså **0,107 procent av det labila innehållet i det som
byggdes** och en faktor 399 fel.

**Det var inte fittat utan ärvt.** Kommentaren motiverade det med *"0,002 kg/s ×
10 000 J/kg = 20 J/s ≈ 2/3 av basalmetabolismen"* — en kalibrering mot en
`k_basal` som sedan flyttade 2,6 miljoner gånger vid bytet till månadsskalan.
`growth_E_per_kg` är klass C och rördes korrekt inte vid kadensbytet; det var
dess *referens* som var klass A. Det är en ny variant av en känd fälla, och den
är nu skriven in i `docs/metabolismen.md`: **ett klass C-tal vars härledning
innehåller ett klass A-tal måste räknas om även om det självt inte skalar.**

Rätt konstant fanns redan i filen. `_build_E_kg = E_body_J_per_kg /
anabolism_eff` beräknades varje kroppssteg och **lästes aldrig**;
`anabolism_eff = 0,70` hade därmed noll läsare. 0,70 ligger mitt i däggdjurens
0,5–0,75, och patchen väljer alltså inget nytt tal — den ger ett befintligt en
mottagare.

Tre konstanter faller ur mekaniken: `growth_E_per_kg`, `gestation_E_per_kg` och
`E_body_J_per_kg`. Den sistnämnda ersattes redan av `(1 − s)·E_labile` i 0175 och
hade sedan dess två läsare kvar — det aldrig lästa `_build_E_kg` och
pop-loggens `E_body_equiv`, som överskattade kroppsenergin drygt två gånger vid
den strukturandel populationen faktiskt bär. Diagnostiken följer nu individens
egen sammansättning.

**Mätt före, och det ändrade vad patchen är.** `f6-256-mager`, 400 tick, frö 1:
materialgrinden `M_reserve / kg_per_kg` binder i **0,4 procent** av
tillväxtstegen, före såväl som efter. Begärd tillväxt faller 126,08 → 126,01 kg,
alltså 0,06 procent. Patchen bromsar alltså inte tillväxten — den prissätter
den. Utan den mätningen hade jag skrivit ett commitmeddelande om en broms som
inte finns.

**Uppmätt utfall.** `f6-256-mager`, 800 tick, frö 1, mot 0190 som baslinje:

```
                        0190      0191
bestånd vid t=800        52        39
massa fauna kg         33,85     38,26      medelmassa 0,651 -> 0,981 kg
födslar / dödsfall     81/109    72/113
agenttick              64709     61717
tillväxt: material     203,1     204,9      per agenttick +6 %
tillväxt: byggarbete    0,218     86,69      3,3 % strypta
trimning               276,9     259,4      -6 %
underhåll strypta      25,0 %    25,7 %
uttag per agenttick   0,0493    0,0541      +9,8 %
näringsdrift         2,92e-07  2,60e-07
```

Kvoten byggarbete/material är 0,4286 på fyra värdesiffror, alltså exakt
`1/eff − 1`. Invariantsviten godkänd; `liten6` 400 tick likaså.

Byggkostnaden är nu sjätte största posten och 2,6 procent av alla reservuttag.
Att den stryps i 3,3 procent av anropen är nytt och hör ihop med `slow_mobil_frac`
— den betalas via `take_energy(..., dt=dt)` och möter därför samma
mobiliseringstak som underhållet.

**Det som inte gick att avgöra.** Beståndet faller från 52 till 39 men
medelmassan stiger 51 procent, och båda körningarna är på väg mot utdöende.
Skillnaden i antal ligger nästan helt i födslarna (−9) och knappt alls i
dödsfallen (+4), medan dräktighetens material *steg* 4,22 → 4,71 kg på fler
anrop — alltså fler dräktigheter som inte fullföljdes. Den högre medelmassan är
sannolikt urvalsartefakt: färre överlevare, och de tyngsta överlever.

Ett frö i en värld som kollapsar i båda fallen avgör ingenting. `f6-256` med tre
frön och minst 2 000 tick är den prövning som gäller, och den är utestående.

### Instrumenten som rapporterade fel (0190)

Ingen mekanism ändras. Patchen rättar två mätfel som gjorde varje efterföljande
mätning otillförlitlig, och körningen är bitidentisk mot HEAD: `liten6` 400 tick
frö 1 ger 28 387 agenttick och näringsdrift 5,82e-07 både före och efter.

**Reservuttagen namngavs efter fel bildruta.** `take_energy` gör uttaget åt sina
egna anropare, så varje betalning som gick den vägen registrerades på raden inne
i `take_energy` och fick etiketten "underhåll". I den posten låg reparationen,
tillväxtens och dräktighetens byggkostnader, katabolismens efterbetalning,
reproduktionens överföring och predationens attackkostnad — sex sänkor under ett
namn. Bindningen hade dessutom en tyst offsetbugg: `getsourcelines` på en
**modul** returnerar radnumret 0 och inte 1, vilket doldes av att både `n` och
`n + 1` registrerades.

Uttrycket klassas nu på hela anropet, avgränsat av när parenteserna balanserar —
ett treradsfönster lät dräktighetens byggkostnad läsa materialradens
`strypt=False` och byta namn. Nyckeln bär filen, eftersom `population.py` också
betalar ur reserven. En anropsplats som inte känns igen får namnet `rad fil:N` i
stället för att falla igenom till "underhåll": en okänd post ska synas som okänd.

`f6-256-mager`, 300 tick, frö 1:

```
post                          anrop   strypta   begärt kg   givet kg
underhåll                     28547     18,2 %        1263       1211
trimning                       6176      0,0 %       151,7      151,7
tillväxt: material            27778      0,0 %       89,71      89,71
reparation                    28547      0,0 %       64,48      63,85
underhåll: efter katabolism    5379      0,0 %       51,71      51,71
predation: attackkostnad        409      0,0 %       20,06      17,16
dräktighet: material           1517      0,0 %       2,562      2,562
reproduktion: överföring         57      0,0 %      0,6979     0,6979
tillväxt: byggarbete          27778      0,0 %     0,09644    0,09644
dräktighet: byggarbete         1517      0,0 %    0,002754   0,002754
```

Tre tal som blandningen dolde:

**Strypningen är 18,2 procent av de verkliga underhållsbetalningarna**, inte 7,3.
Reparationen anropas lika många gånger som underhållet men stryps aldrig,
eftersom den anropar `take_energy` **utan `dt`** — samma sak gäller trimningen och
reproduktionen, som därmed får ett femtio gånger generösare mobiliseringstak än
underhållet vid `dt = 0,02`. Det är en egen patch.

**Tillväxtens byggarbete är 0,096 kg mot materialets 89,7** — en faktor 930.
`growth_E_per_kg = 10 000 J/kg` är 0,107 procent av det labila innehållet i det
som byggs. `_build_E_kg = E_body_J_per_kg / anabolism_eff` beräknas varje
kroppssteg och **läses aldrig**; `anabolism_eff = 0,70` har därmed noll läsare
trots att den är rätt tal. Nästa patch.

**Predationens attackkostnad var osynlig** och är 20 kg på 300 tick, med 14
procents strypning.

**Dödsposten rapporterade noll.** `records.death_record` läser `body.M` och
`body.E_total()`, och `_step_deaths` nollställde dem innan posten skrevs.
Uppmätt var `M` och `E` exakt 0,0 i **748 dödsfall av 748** över p189m:s tre
frön. Posten skrivs nu före nollställningen och bär också `M_reserve` och
`M_fetus`, så att `M + M_reserve + M_fetus == carcass_amount` går att pröva —
vilket den gör exakt.

Första gången posten kunde läsas visade den ett dödsfall som ingen tidigare
mätning kunde se: en dräktig individ som svalt ihjäl på `M = M_min` med
0,0109 kg kvar i reserven och ett foster på 0,0153 kg, alltså större än dess
egen återstående vävnad. Den dog med 101 kJ i tanken. Det är
`slow_mobil_frac`-taket som binder, och det är samma fynd som strypningstalet
ovan pekar på.

**Vad som lyftes ur patchen, och varför.** `M_birth_min` klämmer upp nyföddas
massa till golvet utan att någon betalar mellanskillnaden, alltså skapas massa ur
ingenting. På `f6-256-mager` över 800 tick skapade 33 klämda födslar 0,175 kg
massa och 0,003827 kg näring, mot en rapporterad drift på 2,92e-07 relativt av
13 201,77 kg — alltså 0,003855 kg, **99,3 procent av driften**. Rättelsen
förbereddes: bäraren fyller på ur sin egen reserv i stället för att golvet skapar
massan.

Den prövades och **misslyckades**. På `liten6` gick driften från +5,82e-07 till
−1,11e-06 med bara påfyllningen och −1,49e-06 med hela ändringen, alltså förbi
toleransen åt andra hållet. Bokföringen av själva överföringen går ihop på
papperet — reservens 1/30 lämnar, vävnadens `nutrient_content(s)` anländer,
mellanskillnaden släpps som `d_nut` — så det finns en andra, motsatt term i
`_try_birth` som klämmans skapade massa hittills maskerade. Den ska hittas innan
klämman rättas. En uppmätt försämring är data.

### Reserven fungerade inte som reserv (0189)

Frågan var varför faunan svälter när det finns hundra till sjuhundra gånger mer
växt per djur än i en verklig ekologi och Hollings tak ligger 6,6 gånger över
behovet. Svaret visade sig vara tre kopplade fel i reservens hantering, och
**inget av dem går att rätta ensamt** — det prövades och beståndet föll varje
gång.

**Ett: aptiten kände inte till utrymmet.** `eat_rate · dt · (0,25 + 0,75 ·
hunger)` är rent motivationsstyrd. Ett tugg vid full hunger ger 0,384 kg labil
massa mot ett reservtak på 0,319 — **ett mål kan fylla hela reserven 1,2 gånger**
— och överskottet töms i `Body.step` som `Et > Ecap`. Uppmätt fyrtiofem procent
av allt som togs upp, alltså dubbelt betestryck på floran utan nytta.

**Två: taket enforcerades bara en gång per tick.** Uppmätt reservfyllnad före
rättelsen:

```
E_total / E_cap    p10 1,000   median 1,000   p75 1,344   p90 3,677
```

Djuren bar alltså **1,3 till 3,7 gånger sitt nominella tak** mellan passen, upp
till 61 procent av kroppen som fett. Nominellt tak och verklig kapacitet var två
olika tal, och `Body.step` slängde skillnaden.

**Tre: fettet gick inte att ta ut.** `M_fast` är **noll i median** — den snabba
poolen är en genomströmning som fylls och töms varje tick — så hela reserven
ligger i `M_slow`. Med `slow_mobil_frac = 0,25` per månad blir uttaget 0,0013 kg
per tick mot ett underhåll på 0,026:

```
taket täckte fyra procent av behovet
```

**Organismen svalt med full tank.** Det märktes inte, därför att överätandet
skyfflade 0,29 kg per tick genom den snabba poolen — genomströmningen *var*
bufferten. Så snart aptiten begränsades föll den bort och taket blev synligt.
Konstantens motivering blandade dessutom ihop en uttagstakt med en varaktighet:
0,25 per månad betyder inte att fettet räcker fyra månader, utan att högst en
fjärdedel får tas ut per månad.

**Rättelserna, som en enhet.**

Aptiten blir återstående utrymme plus ticken förbrukning, omräknat med den
senast uppmätta assimilationsandelen; `eat_rate · dt` står kvar som tak — hur
fort munnen hinner — i stället för som drivkraft.

Reservtaket sätts ur verkligt fett. `M` innehåller inte reserven, så
`reserve_cap` är fett per kilo **stomme**:

```
reserve_cap    per kg stomme    andel av kroppen
0,5e6              0,054              5,1 %     mager gnagare
4,0e6              0,430             30,1 %     jordekorre — gamla taket
1,1e7              1,183             54,2 %     sjusovare före dvala
```

Taket vid femtiofyra procent gör en dvalande strategi nåbar utan att göra den
påbjuden. Golvet står kvar.

Uttagstakten blir 1,5 per månad, alltså full mobilisering på omkring tre veckor
— långsamt mot glykogenets tick, snabbt mot strukturens sista utväg. Vid det nya
taket täcker det 136 procent av underhållet; vid det gamla bara en fjärdedel,
vilket är varför de två inte går att flytta var för sig.

**Utfallet i `liten6`, 300 tick, tre frön:**

```
                bestånd        underhåll strypt   spill
baslinje        81  88 126     2,9 3,5 4,2 %      1249 kg
0189           101 103 114     4,4 4,0 4,1 %        91 kg
```

Spillet faller med en faktor fjorton och beståndet stiger. Reservfyllnaden blir
median 0,971 med p10 0,779 och fyra promille tomma — en reserv som används i
stället för en som svämmar över.

### Bärarrollen blir en ärftlig allokering (0187)

Rollen avgjordes av massa: `if best.body.M > agent.body.M` — den tyngre bär.
Regeln är rimlig i en modell utan kön men är **en runaway utan jämvikt**.
Fitness beror inte på att vara liten i absolut mening utan på att vara *lättare
än sin partner*: en genotyp under populationsmedelvärdet slipper alltid
dräktigheten, medelvärdet sjunker, och den nya undre halvan vinner igen.

Uppmätt i p185: `M_target` gick rakt genom det gamla golvet 0,653 och landade på
median 0,278 med **p10 0,269** mot det nya golvet 0,268 — hela spridningen
kollapsad mot väggen, i båda fungerande frön.

`bearer_p` är nu ett locus: sannolikheten att **den här organismens avkommor**
blir bärare. Barnet drar sin roll ur bärarförälderns benägenhet, en gång vid
födseln, och behåller den livet ut. Parning kräver komplementära roller, och
`_find_best_mate` släpper bara igenom sådana par — annars styr djuren mot
partner de inte kan para sig med, precis det 0177 rättade för säsongen.

**En första form prövades och föll.** Att låta benägenheten styra den *egna*
rollen ger en direkt individuell fördel: en icke-bärare slipper dräktighet,
laktation och avsvalning och betalar bara fem procent av energitaket. Uppmätt
gick bärarandelen till 0,333 efter 1 200 tick och `bearer_p` till 0,238 och
fortsatte falla — samma flyktväg som massregeln, bara ometiketterad. Fishers
argument gäller när egenskapen styr avkommornas roll, inte den egna.

**Huvudresultatet.** `liten6`, frö 2:

```
tick 1200        M_target  p10 / median / p90    djur   litter
0186 massregel     0,335 / 0,431 / 2,000          149    4,02
0187 bärarroll     0,669 / 0,711 / 1,484          586    5,08
```

**Undre kvartilen är exakt dubbel och står stilla** — 0,676 vid tick 600 och
0,669 vid 1 200 — medan massregelns p10 sjunker mot golvet. Populationen är
fyra gånger större. Runawayen är stängd.

**Men oraklet går inte igenom, och det ska sägas rakt ut.** Fishers princip
säger att bärarandelen måste gå mot 0,5 när de två rollerna kostar lika mycket
att producera, vilket de gör här — samma ungmassa. Uppmätt efter 700 tick, frö 2:

```
lactation_k = 0,0    bärarandel 0,705   bearer_p 0,888   356 djur
lactation_k = 1,0    bärarandel 0,44                     272 djur (vid 800)
lactation_k = 3,0    bärarandel 0,462   bearer_p 0,489   171 djur
```

**Andelen beror på bärarens kostnad, och det borde den inte göra.** Antingen är
körningarna för långt från demografisk jämvikt — populationen fyrdubblas under
mätningen, och Fishers ESS är ett jämviktspåstående — eller så finns en
asymmetri jag inte hittat. Talen är dessutom förvirrade av att tätheten skiljer
sig, vilket ändrar partnersökningen och därmed frekvensberoendet.

Andelen rapporteras i `--stats` tillsammans med `bearer_p`s kvartiler, så den går
att följa. **Skiljer sig genotypens fördelning från utfallet — en population av
0,3- och 0,7-genotyper ger också 0,5 i utfall — är det början till två kön.**

Patchen levereras trots att oraklet faller, därför att den löser det den byggdes
för och den gamla regeln bevisligen inte har någon jämvikt alls. Men
bärarandelen är inte en löst fråga.

### Kustmätningen hör inte hemma i modellen (0186)

`Agent._dir_vatten` — andelen sektorer som pekar mot vatten två cellbredder fram
— infördes i 1015 för att skilja kustdjur från inlandsdjur i kustkontrollen.
Den läses **bara** av `run_headless._mat_riktning`, alltså är den mätning i båda
ändar; bara beräkningen låg i `agent.py`.

0184 upptäckte att den kostade sex celluppslag per djur och tick, nio procent av
alla `cell_of`-anrop, för ett tal ingen mekanism läser — och stängde av den med
`AgentParams.mat_dir_vatten = False`.

**Det var fel form, och felet växte i tre steg.** En avstängd mätning kräver ett
sätt att slå på den; ett sätt att slå på den kräver antingen en ny flagga eller
ett generellt överstyrningsmaskineri; och ett sådant maskineri låter en körnings
tillstånd glida isär från dess `scenario.yaml` — vilket är precis det
`docs/scenariers-anatomi.md` säger att scenariosystemet finns för att förhindra.

Beräkningen flyttar därför till `_mat_riktning`, som är den enda läsaren.
Uppmätt: `--stats` av ger 45,8 ms/tick, `--stats` på ger 97,8. **Mätningen kostar
när man mäter och ingenting annars**, vilket är hela poängen med att den ligger i
instrumenteringen.

`AgentParams.mat_dir_vatten` och fältet `Agent._dir_vatten` tas bort.

### Genomklämman gjorde det deklarerade spannet onåbart (0185)

I p182 landade `M_target` på **0,653 i alla tre frön, ner till tredje
decimalen**. Det är ingen konvergens: `logit((0,653 − 0,20)/3,80) = −2,0000`
exakt, och `genetics.traits_clip` stod på 2,0.

Fenotypen fås som `_lerp(min, max, sigmoid(x))`, och `sigmoid(±2)` ger
`u ∈ [0,119, 0,881]` — alltså **76 procent av det deklarerade spannet**,
centrerat. Det gällde alla fyrtiotre loci:

```
axel          deklarerat      nåbart vid 2,0    nåbart vid 4,0
M_target      0,20–4,00       0,653–3,547       0,268–3,932
A_mature      5,0–20,0        6,79–18,21        5,27–19,73
child_frac    0,08–0,20       0,094–0,186       0,082–0,198
```

Tre axlar låg hårt mot den i p182: `M_target` i alla frön, `A_mature` på 6,81 i
ett, `child_frac` i två.

**Att en axel pinnar vid sin gräns ska betyda att biologin tagit slut.** Med
klämman på 2,0 betydde det i stället att representationen gjorde det, och de två
ser likadana ut i loggen. Vi kunde se riktningen men inte om 0,653 kg är ett
optimum eller en vägg.

Att bredda `M_target_min` flyttar bara klämman — med 0,05 blir nåbara golvet 0,52
i stället för 0,653. Det är klämman själv som måste flyttas.

Mappningens form är oförändrad: sigmoidens derivata vid `±clip` är fortfarande
omkring 2,4 gånger lägre än i mitten, så gränsen förblir mjuk och ett
mutationssteg nära kanten flyttar fenotypen mindre än ett i mitten.
`traits_sigma` och `traits_p` rörs inte.

Uppmätt i `liten6`, 400 tick, tre frön: 75/82/100 mot 0184:s 72/70/73. Det säger
ingenting om selektionen — fyrahundra tick räcker inte — bara att modellen bär
det bredare spannet.

**Nästa körning är ett experiment med ett svar.** Stannar `M_target` någonstans
över 0,268 är det ett optimum; går den till golvet finns ingen kostnad för att
vara liten, och det är nästa knut. Följ dess median över tid.

### Kostnadsproven batchas (0184)

`_kostnad_vag` provade sex punkter per bäring över upp till åtta kandidater, med
ett `grid.cell_of` per punkt. Det gjorde celluppslaget till modellens största
enskilda post: uppmätt **791 489 anrop på tjugofem tick med 482 djur**, alltså
sextiofem per djur och tick, och sjutton procent av tickens tid kumulativt.

Uttrycket är oförändrat — värsta provet, avståndsviktat — men punkterna slås upp
tillsammans med `cell_of_many`, som funnits hela tiden. Fyrtioåtta anrop blir
ett.

`Agent._dir_vatten` stängs av som förval. Den är ren diagnostik från 1015 —
andelen sektorer som pekar mot vatten, för att skilja kustdjur från inlandsdjur
i `--stats` — och kostade sex celluppslag per djur och tick för ett tal ingen
mekanism läser. `AgentParams.mat_dir_vatten` slår på den när kustkontrollen ska
mätas.

Uppmätt, 482 djur, 25 tick:

```
                      cell_of-anrop   tottime   ms/tick   µs/djur
före 0183                  791 489     2,679       931      1936
efter 0183                 791 489     2,679       862      1789
efter 0184                 164 585     0,722       785      1629
```

**Bitidentiskt tillstånd efter trettio tick** mot 0183: floramassa
83341,492188 kg, 64 672 plantor, 39 djur, summerad kroppsmassa 55,79001747.

`rebuild_spatial_index` lämnas orörd trots att den anropas två gånger per tick.
Det andra anropet är `with_flora_fields=False` och behövs: efter faunapassen kan
medlemskapet ha ändrats av rörelse, födslar och dödsfall. Anteckningen i den
gamla statusanalysen om ett dubbelarbete är alltså inaktuell.

**Vad som återstår.** 0183 och 0184 tillsammans ger sexton procent, och därefter
är kurvan platt: `Body.step`, betningen och kostnaden ligger nu på ungefär en
sekund var per tjugofem tick, och `getattr` ensam står för 1,67 miljoner anrop.
Det är per-agent-Python, och det finns ingen mer frukt på den nivån.

Nästa steg är manifestets Fas 4 och 5: flytta `Body`:s tillstånd till
store-arrayer och köra fysiologin som ett Numba-pass. Det bör inte påbörjas
förrän livshistorien slutat röra sig — sex av dess fält har bytt betydelse under
0174–0182 — annars migreras fält som ännu ändrar innebörd.

### Betningen tar hela grannskapet i ett svep (0183)

Uttaget var en nästlad Python-loop: för varje cell i grannskapet, för varje
planta i cellen, `min(edible, amt)` med ett tiotal `float()`-omvandlingar per
besök.

Så länge betet var glest räckte det — kommentaren i koden noterade 1,22 plantor
per anrop. **Den siffran gäller inte längre.** När betestrycket stiger ligger
plantorna vid sin meristemrefug, `edible` är noll, och loopen skannar hela
grannskapet utan att ta något. `cell_avail` kan inte fånga det, eftersom den bär
skottmassan `max(0, m − rot)` medan det ätbara är `m − rot · meristem_keep`: en
cell kan ha skott men inget ätbart.

Kostnaden växte alltså **med** betestrycket, vilket är precis fel håll.

Uppmätt på `liten6` med 482 djur, 25 tick:

```
                              tottime/anrop   kumulativt   ms/tick
före                              322 µs         472 µs      931
cellvis vektorisering             235 µs         459 µs        —
hela grannskapet i ett svep        94 µs         281 µs      854
```

**Cellvis vektorisering gav bara en tredjedel.** Med ett tjugotal plantor per
cell är numpy-anropens fasta kostnad — omkring trettiofem mikrosekunder per cell
— större än arbetet. Sju celler i ett svep gör den kostnaden till en sjundedel,
och det är den formen som gäller.

`OrganismStore.slots_in_cells` slår upp flera celler med ett `searchsorted` och
en konkatenering, i cellernas ordning. Ordningen är densamma som den gamla
nästlade loopens, eftersom `cells_within` ger ringarna inifrån och ut, så
girigheten fyller tuggan ur samma plantor i samma följd. Uttaget blir en
`cumsum` med ett `searchsorted`.

**Bitidentiskt tillstånd efter trettio tick**: floramassa 83341,492188 kg,
64 672 plantor, 39 djur, cellsumma 41346,750000 — samma tal före och efter.

Tickvinsten är åtta procent. Det låter lite och är rätt: betningen var
tjugotvå procent av tiden och är nu elva. **Det som blev störst i stället är
`cell_of` med 791 489 anrop på 25 tick — sextiofem per djur och tick**, alltså
tolv procent av tottime och sjutton kumulativt. Den står näst i tur.

### Mognaden blir ett utfall (0182)

Villkoret var `age >= A_mature`. Det gjorde **tidig mognad gratis**: den gav
tidigare reproduktion utan att kräva att kroppen faktiskt vuxit.

0180 tog bort *straffet* för ett obetalt tillväxtlöfte — svältskadan mättes mot
en utlovad kurva — men lät *belöningen* stå kvar. Uppmätt i p181 föll
`A_mature` därför mot golvet 5,0 i **två frön av tre igen**, precis som i p179.
Att rätta straffet utan att rätta belöningen räckte inte, och det borde ha stått
i 0180 i stället för förutsägelsen att axeln skulle plana ut.

Massan är kvar som grind och är sedan 0181 allometrisk, `M_repro_frac ·
M_target`. Att mogna tidigt kräver därmed att ha vuxit fort, och att växa fort
kräver mat. En kropp som svultit som ung mognar sent och får färre kullar —
**kostnaden är fysisk i stället för deklarerad, och den betalas när den
uppstår.**

`A_mature` styr efter detta bara tillväxtkurvans branthet via `growth_k`. En
brant kurva är fortfarande en fördel, men bara i den mån kroppen kan finansiera
den. Uppmätt i `liten6`:

```
faktisk mognadsålder   p10  1,2   median  7,4   p90 35,2 månader
deklarerad A_mature    p10  7,4   median 12,0   p90 17,9
korrelation                                     0,59
```

Mognaden följer alltså genotypen till hälften och världen till hälften, vilket
är vad ett utfall ska göra. Spannet 1,2–35,2 mot det deklarerade 7,4–17,9 visar
hur mycket av variationen som nu kommer från vad kroppen faktiskt fick i sig.

Den mjuka grinden läser samma villkor som den hårda, av samma skäl som i 0177:
ett djur ska inte vara motiverat till det som är omöjligt.

Uppmätt i `liten6`, 400 tick, tre frön: 64/73/92 mot 0181:s 49/81/59, med 142
födslar mot 100.

**Kvar att mäta:** finns någon kostnad för att vara liten? Underhållet skalar som
`M^0,75` och betesytan som `M^⅓`, så kvoten yta genom behov förbättras när
kroppen krymper. Motvikten borde vara termoregleringen — värmeförlust `M^⅔` mot
produktion `M^0,75` — men om den inte biter kan `M_target` rasa mot golvet 0,2.
I p181 gick frö 3 redan 1,54 → 0,66.

### Livshistoriens massor blir andelar av vuxenmassan (0181)

`M_target` spänner 0,2–4,0 kg, alltså tjugo gångers skillnad i kroppsstorlek.
`child_M` och `M_repro_min` var **absoluta** och oberoende av den:

  en kropp med `M_target = 0,20` investerade 0,16–0,40 kg i en kull, alltså upp
  till **tvåhundra procent av sin egen vuxenmassa**, och nådde
  fortplantningsmassan 0,3–0,9 kg först efter att ha passerat den. Den kunde
  aldrig reproducera sig.

  en kropp med `M_target = 4,00` investerade fyra till tio procent och mognade
  vid åtta till tjugotvå. Den hade det för lätt.

Uppmätt investerade **åtta procent av populationen mer än halva sin egen
vuxenmassa** i en kull. Kroppsstorleken var därmed inte en livshistoriestrategi
utan bara en underhållskostnad — den gav ingen billigare reproduktion tillbaka,
och det förklarar varför `M_target` kunde drivas uppåt i p179 utan att betala.

Andelarna är valda så att medianen ligger kvar där de absoluta talen låg vid
`M_target ≈ 2,0`: `child_frac` 0,08–0,20 ger 0,16–0,40 kg och `M_repro_frac`
0,15–0,45 ger 0,30–0,90 kg. **Bevarad storlek, rättad form** — samma mönster som
`E_move` i 0174 och betningen i 0176.

Uppmätt i `liten6`, 400 tick, tre frön: 49/81/59 mot 0180:s 78/54/47. Spridningen
mellan frön är stor och riktningen otydlig vid de talen; det som är verifierat är
att axeln blivit skalfri.

**En öppen post.** `M_repro_frac` 0,15–0,45 betyder att ett djur föder vid
femton till fyrtiofem procent av sin vuxenmassa. Ett verkligt däggdjur gör det
vid sextio till åttio. Talet är bevarat och inte härlett, av samma skäl som
`M_waste_frac`: hela mortalitets- och tillväxtkalibreringen vilar på de gamla
absoluta värdena och måste flyttas som en enhet.

### Avmagring mäts mot kroppens egen topp (0180)

`expected_mass(age)` är vad genomet har **lovat** att kroppen ska väga —
von Bertalanffy från `child_M` mot `M_target` vid `A_mature`. Svältskadan mättes
som `M / M_expected` mot 0,55, hungermåttet mot samma tal, och sedan 0179 även
dödströskeln.

**Det gjorde tillväxtkurvan till ett löfte som fenotypen straffades för att
bryta, medan vinsten av att lova mycket betalades ut först.** Sänkt `A_mature`
ger tidigare mognad och därmed tidigare reproduktion omedelbart; skadan kommer
efter att genen är vidarebefordrad.

Selektionen tog den affären. Uppmätt i p179, `f6-256` över 10 000 tick, tre frön:

```
             A_mature    M_target   litter   krävd tillväxt
s2 start       12,1        2,07      3,4      0,165 kg/mån
s2 slut         6,8        3,28      5,4      0,475
s3 start       13,2        1,54      3,9      0,111
s3 slut         6,8        2,00      4,9      0,285
```

`A_mature` föll mot golvet 5,0 medan `M_target` steg, så att den krävda
tillväxttakten nästan tredubblades utan att världens födotillgång ändrats.
**Alla tre frön dog ut** — nittio procent svält, med en dödsålder som sjönk mot
den nya mognadsåldern. Födelsetakten hade samtidigt fyrdubblats, från 0,010 till
0,040 per individmånad, så reproduktionen var löst; det var evolutionen som tog
beståndet.

Att magra ihjäl sig är att ha förlorat **mot sig själv**, inte att ha misslyckats
med en plan. Referensen blir därför kroppens högsta uppnådda massa, med en
avklingning på tolv månader — lång mot en säsong och kort mot ett liv, så att en
vinter inte skriver om vad kroppen är men ett år av tillbakagång gör det.

Tre följder:

  * **Ett löfte kan inte längre löna sig**, eftersom ingen mäter mot det.
  * **Straffet för långsam tillväxt blir det riktiga** — senare mognad och därmed
    färre kullar per liv, automatiskt och utan konstant.
  * **En juvenil straffas inte längre hårdast av alla** för att växa långsamt.
    Den är liten, inte svältande.

För en vuxen i jämvikt sammanfaller topp och förväntan, så
`starve_mass_ok_frac` och `starve_mass_crit_frac` behåller sin innebörd.
Skillnaden ligger nästan helt hos de unga.

`expected_mass` beräknas fortfarande — tillväxtens målkurva behöver den — men
den mäter inte längre kondition och delar inte längre ut skada.

Uppmätt i `liten6`, 400 tick, tre frön: 78/54/47 mot 0179:s 63/50/51, med 3/2/5
dödsfall mot 6/5/12. **Den evolutionära effekten syns inte där** — runawayen tog
10 000 tick i terrängvärlden — så det som är verifierat är mekanismen och
riktningen på dödligheten. Följ `A_mature`s median över en lång körning; den ska
sluta falla mot golvet.

### Kullstorleken blir en axel (0179)

Reproduktionen hade bara en sida: en förälder kunde välja hur mycket den
investerade, aldrig hur investeringen delades. En unge per parning och en
parning per avsvalning gav två till tre kullar per liv, alltså ett strukturellt
tak på **en till tre avkommor**, mot 1,0 som krävs bara för att hålla ett
bestånd.

**`child_M` blir kullens totala massa och `litter` delar den.** Massa per unge är
`child_M / litter`.

Den andra formen — `child_M` per unge och `litter` som multiplikator — byggdes
först och **prövades**: den gav en total fetal massa på 1,02 kg i en 1,2-kilos
kropp, dräktighet på tolv månader och **noll födslar i tre frön av tre**. Med
delningsformen är totalen oförändrad, så dräktighet, energikostnad och avsvalning
ligger kvar där 0178 satte dem.

Massan per unge blir 0,095 kg mot en vuxenmassa på 1,93, alltså **4,9 procent** —
mitt i vad en nyfödd hos ett litet däggdjur väger. Med en unge per kull var den
16 procent i median och över halva vuxenmassan för åtta procent av populationen.

**Och då dog varenda unge.** Trettionio av trettionio, av svält, vid ålder 0,0
månader. Orsaken var att `M_min = 0,14` inte bara är ett golv utan **själva
dödströskeln**: `if float(self.M) <= _M_min`. En unge på 0,095 kg föddes under
den.

Absolutformen var fel även för vuxna. En kropp med `M_target` 0,20 kg och en med
4,00 kg dog vid samma 0,14 — den ena vid sjuttio procent av sin vuxenmassa, den
andra vid tre och en halv.

Att magra ihjäl sig är att väga för lite **mot vad man borde väga**, och den
storheten finns redan: `_M_expected`, von Bertalanffy-kurvan från `child_M` mot
`M_target` vid `A_mature`. Tröskeln blir `M_waste_frac · M_expected(ålder)`. En
nyfödd väger per definition sin förväntade massa och klarar sig.

Uppmätt i `liten6`, 400 tick, tre frön:

```
          bestånd      födslar   dödsfall
0178      49 45 45     14  8 10   5  3  5
0179      63 50 51     29 15 23   6  5 12
```

**Födslarna fördubblades igen och beståndet växer i samtliga frön.**

**Två poster lämnas öppna, och båda är av samma sort.**

`M_waste_frac = 0,075` är valt så att den vuxna tröskeln blir 0,145 mot den gamla
0,140 — alltså **bevarad storlek, rättad form**. Sjuttiofem tusendelar av
förväntad massa är inte fysiologiskt; ett verkligt djur dör vid sextio till
sjuttio procent. Att sätta det värdet skulle döda beståndet, vilket prövades:
vid 0,50 föll det till 21/34/25. Hela mortalitetskalibreringen vilar på den gamla
absoluta 0,14 och måste flyttas som en enhet.

`child_M` är fortfarande **absolut** där den borde vara en andel av `M_target`:
0,16–0,40 kg oavsett om vuxenmassan är 0,20 eller 4,00. Åtta procent av
populationen investerade mer än halva sin egen vuxenmassa i en kull. Med
delningen är följden mildare än förut men axeln är fortfarande skev.

**Och en risk att mäta över lång tid.** Dödsfallen steg bara måttligt, alltså är
en unge på 0,095 kg fortfarande livskraftig. Motvikten mot stora kullar är därmed
svag, och `litter` kan pinna i taket. Följ dess median tillsammans med `child_M`
och `M_target` — tre axlar som frigjorts samtidigt kan driva åt håll ingen
förutser.

### Avsvalningen härleds ur dräktighet och laktation (0178)

`repro_cooldown_s = 8,0` månader bar **tre olika storheter**:

  *ålder vid könsmognad*, satt på den nyfödda. Den band mot `A_mature`, som
  spänner 5–20 månader, så **den nedre delen av den ärftliga mognadsaxeln var
  död** — arton procent av populationen bar ett värde under åtta och mognade
  vid åtta ändå.

  *intervall mellan kullar*, satt på den dräktiga föräldern vid födsel.

  *återhämtning efter parning*, satt på den andra föräldern — åtta månader för
  en part som inte bär fostret. **Den togs bort helt**, och det visade sig vara
  patchens tyngsta ändring; se nedan.

Dräktigheten är redan en härledd storhet, `child_M / gestation_growth_kg_per_s`,
så avsvalningen behöver ingen egen tidsskala. Den blir dräktighet plus laktation,
med laktationen som en multipel av dräktigheten (`lactation_k = 1,0`; för små
däggdjur ligger de i samma storleksordning).

```
child_M      dräktighet   avsvalning    (var 8,00 för alla)
0,16 kg          1,88        3,76
0,28 kg          3,29        6,59
0,40 kg          4,71        9,41
```

Uppmätt fördelning i populationen: p10 4,70, median 6,43, p90 8,91 månader.

**Och det är den intressanta följden.** Avsvalningen blir nu en **funktion av
ungens storlek**, som är ärftlig. En förälder som bygger en stor unge betalar
inte bara i massa utan också i tid — vid `child_M = 0,40` är avsvalningen längre
än den gamla konstanten. `child_M` går därmed från att vara en ren kostnad till
att vara en axel med två sidor.

Nyfödda får ingen avsvalning alls; `A_mature` är mognadsgrinden och är nu ensam
om det.

**Partnerns avsvalning togs bort, och det var den tyngsta ändringen.** Den bär
inget foster och ammar inte; dess kostnad är energin — fem procent av
energitaket — och den är redan tagen. Åtta månaders spärr hade ingen fysiologisk
motsvarighet.

Följden var värre än den såg ut. Parning kräver att **två** samtidigt är klara,
så att låsa båda parterna kvadrerar effekten på hur ofta det kan ske. Uppmätt i
`liten6`, 400 tick, tre frön:

```
                        bestånd      födslar   parningar
0177                    42 39 38      8  3  3   8  3  5
0178 med partnerlås     38 43 39      7  5  4   9  6  4
0178 utan partnerlås    49 45 45     14  8 10  15  9 10
```

**Födslarna mer än fördubblades — fjorton mot trettiotvå — och beståndet växte
över utgångsläget i samtliga frön.** Det är den första ändringen i hela serien
som flyttar reproduktionen, och kvoten födslar mot dödsfall gick från omkring
0,3 till över 2.

**Men taket är inte lyft, och en ny väg ut har öppnats.** Bäraren väljs på massa
— `if best.body.M > agent.body.M` — vilket är rimligt i en modell utan kön, men
blir en strategi nu när partnern inte längre låses: ett djur som håller sig lätt
hamnar alltid i partnerrollen, för sina gener vidare för fem procent av
energitaket, och blir aldrig dräktigt. **Selektionen mot `M_target` är därmed
något att mäta och inte att anta.**

Ett villkor som beror på **kondition** i stället för på ärftlig massa skulle
stänga vägen, eftersom kondition fluktuerar och inte går att ärva sig fri från.
Det är ett eget beslut och görs inte här.

Och fönstret är fortfarande två till tre kullar per liv à **en unge**.
Kullstorleken som ärftlig axel står näst i tur.

### Parningen kunde inte vinna, och sökte i fel säsong (0177)

Två fel som båda är samma sak: **ett tal som bär två storheter**.

**Motivationens tidskonstant lånade avsvalningstiden.** `parningsdrift` bygger
upp sig som `t/(t+τ)`, och `τ` var `repro_cooldown_s` — åtta månader. Ett djur
nådde alltså halv drivkraft först efter att ha gått oparat lika länge som hela
avsvalningen. Uppmätt blev tidsfaktorns median **0,188** medan kapacitetstermen
låg på **1,000**: anspråket hölls nere av tiden och av ingenting annat.

Följden är aritmetisk. Vid `λ = 2` och nivå 5 mot vardagens 6 måste parningen ha
styrkan **0,305** för att slå födosökets uppmätta 0,611. Medianen var **0,044**.
Anspråket kunde inte vinna, och det förklarar de 3 586 tillfällen i p176 då ett
djur såg en partner och betade i stället.

Avsvalningen är fysiologisk, motivationen beteendemässig och byggs upp över
brunstcykeln — ett par veckor för ett litet däggdjur. `repro_motivation_tau =
0,5 månader` är den storheten. Styrkan steg till 0,07–0,45 i median och
vinstandelen från 0,4 till 4–7 procent.

**Men det räckte inte, och mätningen sa varför.** Med starkare anspråk gick
"såg partner men parade inte" från 210 till 337 utan en enda extra parning.
Djuren närmade sig — *utanför parningsradie* föll från 48 till 36 procent — men
parade sig inte.

Skälet är att **styrningen och biologin läste olika villkor**.
`_mating_mode_slot` styr mot partner; `_ready_to_reproduce_slot` avgör om parning
sker, och den senare har tre villkor till. Uppmätt:

```
mjuk grind (styr mot partner)     23,4 % av agenttickarna
hård grind (tillåter parning)      7,7 %
båda i ett par samtidigt           0,59 %

av dem som styrde mot partner föll
  på säsongen                     65,4 %
  på massan                        8,9 %
  på energin                       0,0 %
```

**Två av tre djur som sökte partner gjorde det utanför sin parningssäsong.**
Säsongen är dessutom det enda av villkoren som är helt känt i förväg och som
inte kan ändras under en tick. Ett djur ska inte vara motiverat till det som är
omöjligt.

Säsongsgrinden bryts därför ut till `_i_parningssasong` och läses av båda. Efter
det faller noll procent på säsongen, och den mjuka grinden går på 7,7 procent i
stället för 23,4.

De två ändringarna hör ihop och kan inte göras var för sig: att höja styrkan utan
att smalna grinden ökade bara den bortkastade ansträngningen, vilket är mätt
ovan.

**Utfallet kan `liten6` inte upplösa.** Fyrahundra tick ger tre till åtta
parningar per körning, och skillnaden 42/39/38 mot 34/38/39 med 8/3/3 födslar mot
6/4/4 ligger under brusnivån. Det som är verifierat är mekanismen, inte effekten;
`f6-256` över tre frön och 3 000 tick krävs för det senare.

**Två poster lämnas öppna.** `repro_cooldown_s` bär fortfarande två storheter:
den sätts vid födsel, där den betyder *ålder vid könsmognad*, och efter parning,
där den betyder *intervall mellan kullar*. Åtta månader är rimligt för det
första och omkring fyra gånger för långt för det andra — dräktighet plus laktation
för en tvåkilos kropp är två till tre månader.

Och anspråkens styrkor spänner **0,044 till 0,955** i median på en deklarerad
0–1-skala: flykt och jakt ligger på 0,955 och graderar alltså inte alls, medan
parningen låg på 0,044. Modulens egen inledning förutsade precis det felet —
*"går en styrka 0–50 medan en annan går 0–1 gör trappan bara det skalskillnaden
redan gjorde"*. De deklarerade intervallen kontrollerades; de **realiserade**
fördelningarna mättes aldrig.

### Betningen skalade som `dt²` (0176)

Hollings typ II stod som `dt · a · B / (1 + a·h·B)` med `a` i enheten 1/månad
och `B` massan inom räckhåll. **Sedan 0172 är `B = täthet · svept yta` och ytan
växer med `dt`**, så uttrycket växer som `dt²`. Tiden räknades två gånger: en
gång i `dt` och en gång i den yta söktiden hunnit täcka.

Härledd ur tidsbudgeten med svept yta som sökmekanism blir formen

```
N = φ·B / (1 + h·φ·B/dt)
```

där `φ` är den **andel av beståndet inom den svepta ytan som betas av under en
passage** — dimensionslös, och därmed en egenskap hos djuret och inte hos
tidssteget. Vid liten `B` går intaget mot `φ·B`, vid stor mot `dt/h`, och båda
skalar som `dt¹`.

`φ = dt · a = 0,09` gör uttrycket **algebraiskt identiskt** med det gamla vid
`dt = 0,02`; verifierat till sista biten utom en avrundning på 2,2e-16 vid stora
`B`. Provet:

```
dt        intag normerat till dt = 0,02
        gammal     ny
0,020   1,1340   1,1340
0,010   0,8274   1,1340
0,005   0,5370   1,1340
```

Att halvera tidssteget tog tjugosju procent av intaget, att fjärdedela det
femtiotre. **Ett kadensbyte hade svultit populationen utan att någon mekanism
ändrats.**

Utfall i `liten6`, 400 tick, tre frön: 34, 38, 39 mot 0175:s 37, 40, 37, med
massa per individ 1,26, 1,34, 1,38 mot 1,36, 1,30, 1,49. Skillnaden är
flyttalsbrus som omfördelar banorna, inte en mekanismändring.

**Och ett dubblerat tal noterat.** `graze_handle_h` och `eat_rate` är samma
storhet: `1/90 = 0,0111` exakt, och kommentaren sade det själv — *h är satt så
att taket blir 1,8 kg per tick, vilket är den uppmätta maximala aptiten*.
Mättnadsasymptoten är alltså inte en hanteringstid utan aptiten skriven en andra
gång, och de två kan inte motsäga varandra eftersom den ena härleddes ur den
andra.

En verklig hanteringstid för ett litet betesdjur är omkring en timme per kilo —
bett på ungefär ett gram, ett bett i sekunden, plus tuggning. 0,0111 månader är
**8,1 timmar** per kilo. Rättas den blir hanteringstaket 14,6 kg per tick och
binder aldrig; djuret blir söktidsbegränsat över hela det relevanta intervallet
och aptiten blir det enda taket. Det är sannolikt rätt fysiologi — ett betesdjur
på god mark är magbegränsat, inte tuggbegränsat — men det är en beteendeändring
och hör ihop med `eat_rate` i en egen patch.

### Assimilationen straffade segheten två gånger (0175)

`assimilated_fraction` var `(1 − s) · digestion_efficiency(s) · d`. Den första
faktorn har redan tagit bort strukturmaterialet; att sedan sänka verkningsgraden
på det som återstår *därför att substratet var segt* är samma påstående en gång
till. De två sade dessutom oförenliga saker om samma material: `(1 − s)` att
strukturmaterial ger noll, `digestion_efficiency(s)` att rent strukturmaterial
ger 0,45.

```
s        (1−s)·dig(s)   (1−s)·0,80
0,000       0,800         0,800
0,500       0,313         0,400
0,567       0,260         0,346      <- florans uppmätta median
0,750       0,134         0,200
```

En herbivor tillgodogjorde sig **16 procent** av det den åt, mot 45–70 procent
för ett verkligt betesdjur på gräs. Det gjorde behovet till 0,54 kg per tick,
alltså sjuttiotre procent av kroppsvikten per dygn — och **hela födobudgeten är
kalibrerad mot det talet**: aptiten, den funktionella responsen, betesytan.

Rättat blir andelen 0,213 och behovet 0,40 kg per tick, alltså 55 procent av
kroppsvikten per dygn. Fortfarande högt, men det som återstår ligger i aptiten
och i den funktionella responsen, inte i magen.

Uppmätt i `liten6`, 400 tick, tre frön:

```
                bestånd        massa per individ     svält vinner
0174            34 37 41       1,28 1,24 1,30        16,7 12,2 12,9 %
0175            37 40 37       1,36 1,30 1,49        12,0  9,1  9,9 %
```

**Svälten faller med en fjärdedel till en tredjedel** och konditionen stiger.

**Och den fullständigare formen kunde inte tas i bruk.** `digestion_efficiency(s)`
är i själva verket redan tvåpoolsblandningen — `0,80·(1−s) + 0,45·s` är exakt
"av det labila tas 80 procent, av det strukturella 45" — och den ger 0,371, alltså
ett behov på 32 procent av kroppsvikten per dygn, mitt i det rimliga.

Den provades och föll på en premiss någon annanstans: **reserven är modellerad
som ren labil massa** och bokförs med `NUTRIENT_PER_KG_LABILE` per kilo. Så snart
upptaget innehåller strukturmaterial stämmer det inte, och näringsbalansen drev
2,1e-03 relativt mot invariantens 1e-06. Dessutom bygger `_excrete` på att allt
strukturmaterial passerar orört, vilket bara gäller när upptaget aldrig kan
överstiga den labila andelen — vid `s = 0,75` tar en generalist annars upp 0,331
av massan medan bara 0,25 är labil, och strukturmassa försvinner ur bokföringen.

Att låta magen komma åt segt material kräver alltså att reserven får en
strukturandel. Det hör till Steg 6, där matsmältningen blir en kapacitet med egen
underhållskostnad — och först då blir specialisering på segt material ett verkligt
val i stället för en universell nackdel.

### Rörelsen kostar transport, inte dragdissipation (0174)

`E_move` var `dt · F_prop · v / η`, alltså den effekt kraftbalansen dissiperar.
Det är rätt mekanik för en kropp i en vätska vid terminalfart och fel fysiologi
för ett djur som går: ett gående djurs kostnad domineras av inre arbete och är i
god approximation proportionell mot **massa gånger sträcka**, nästan oberoende av
farten.

**Formen hade fel tecken för allt som hindrar rörelse.** Höjt motstånd sänker
farten och därmed energin. Uppmätt vid full drivkraft:

```
fall               gammal J     ny J
platt, torrt        454 764     10 765
uppför (r = 1)      206 185     26 580     gammal: 55 % billigare än platt
vadande (w = 0,5)   134 057     42 372     gammal: 71 % billigare än platt
```

Vadandet hade fått en lapp för detta — ett additivt tillägg med kommentaren
*"den metabola kostnaden för rörelse sätts av muskelarbetet, inte av sträckan man
faktiskt tillryggalägger"*, alltså exakt den här principen tillämpad på
symptomet. **Lutningen hade samma fel och fick aldrig någon lapp.** Att gå uppför
var billigare än att gå på platt mark, och terrängens riktning för faunan pekade
åt fel håll sedan den infördes.

Formen är nu Taylor, Heglund och Maloiy (1982):

```
E = COT(M) · M · sträcka        COT = 10,7 · M^(-0,316)  J per kg och meter
```

och motståndet **höjer COT** i stället för att sänka farten. Kraftbalansen är
orörd och sätter fortfarande farten, så `fartskala`, `water_drag_gain` och
lutningstermerna fungerar som förut för rörelsen — de har bara slutat bestämma
energin.

Sträckan är **bansträckan**: födosökets vandring plus den riktade färden, samma
storhet som betesytan läser sedan 0172. Bägge skalar därmed med `dt` på samma
sätt.

Talen är metabola och inte mekaniska, så de divideras inte med en verkningsgrad
en gång till. `locomotion_eff` och `wade_cost` har därmed inga läsare kvar och är
borttagna.

Uppmätt föll `E_move` från 34 450 till 20 380 J per agenttick, alltså från
10,9 till 6,5 procent av underhållet — inom det spann en aktivt födosökande
organism lägger på rörelse. Fem meters gång för en tvåkilos kropp kostade 34 450 J
där fysiken säger omkring 60; nu betalas 873 meter.

Beståndet i `liten6`, 400 tick, tre frön: 34, 37, 41 mot 0172:s 37, 42, 37, med
massa per individ 1,28, 1,24, 1,30 mot 1,17, 1,17, 1,37. **Neutralt inom brus.**
Det var inte poängen: `E_move` låg i facket *fel form, rätt storlek*, och
patchen rättar formen utan att flytta storleken nämnvärt.

### Scenariers anatomi (0173)

`docs/scenariers-anatomi.md`. Vad ett scenario är, vilka sektioner det består
av, och vad som gör en körning ogiltig.

Den bärande regeln skrivs ut för första gången: **filen anger avsikter, koden
härleder tal.** Prövningen om något hör hemma i ett scenario eller i
parameterklasserna är om två olika värden kunde vara samtidigt riktiga i två
körningar — bördighet ja, cellarea nej.

Dokumentet bär också fyra planerade ändringar som alla följer av arbetet i
0169–0172:

- **`dt` ska stå i varje fil**, även när den är förvalet. Ticklängden är den
  enda parameter som ändrar innebörden av varje annan, och efter ett
  dygnstickbyte blir samma filnamn annars två olika världar.
- **Ett kalibreringsblock.** Fem kalibrerade tal flyttades under en enda
  arbetssession och inget av dem kan sättas per scenario. Det tvingar fram
  kodredigering för varje prov, alltså precis det kommandoradsflaggorna gjorde.
- **`fysiologi` delas.** Att skala en fysikkonstant och att låsa en ärftlig
  egenskap är olika ingrepp; `sociability` låser just den axel som skulle avgöra
  om flockningen är adaptiv, och det ska inte gå att göra av misstag.
- **`f6-256-mager`.** Vid `bordighet 4.0` är varje landcell sluten — `bar`
  20,1 % mot `hav` 20,0 % — och perceptets toppandel ligger på 0,185 mot
  jämnfördelningens 0,167. Bördigheten har ingen härledning i någon fil.

### Betesytan blir bansträcka gånger räckvidd (0172)

0171 satte betesgrannskapet till en cellradie. Det mätte bäst men var fortfarande
ett cellantal, alltså ett tal utan enhet som måste sättas om vid varje
geometri- eller kadensändring. 0172 ger det en enhet.

**Bansträcka och nettoförflyttning är olika storheter.** Ett betesdjur går ett
par kilometer på ett dygn och hamnar några hundra meter bort. Modellen känner
bara förflyttningen: `path_len` summerar per-tick-steg, så rakheten *inom* ett
tick är 1,0 per konstruktion medan den uppmätta över ett liv är 0,069. Allt som
skalar med sträcka var därför underprissatt — betesytan, mötesfrekvensen,
rörelsearbetet — och allt som skalar med förflyttning var rätt. Det är därför
felet kunnat sitta osynligt: halva modellen är korrekt.

Betesytan blir nu en kapsel:

```
A = 2 · r · L  +  π · r²
r = graze_reach_k · body_depth(M, struktur)      kroppsskalad, 40 cm vid 1,2 kg
L = forage_path_rate · dt                        868 m per tick = 1,4 km/dygn
```

och tillgången blir **täthet gånger yta** i stället för en summa över en
cellmängd. Grannskapet finns kvar men bara som fönstret tätheten skattas ur.

Talet är valt så att `A` blir 7,0 cellareor för den uppmätta medianmassan
1,2 kg, alltså 0171:s regim. Uppmätt i `liten6`, 400 tick, tre frön: 37, 42, 37
mot 40, 40, 40, med massa per individ 1,17, 1,17, 1,37 mot 1,30, 1,26, 1,29.
**Neutralt inom vad tre frön upplöser**, marginellt på den låga sidan.

Det som vunnits är inte beteende utan att ytan nu **följer av `dt`**: ett
dygnstick ger 1,64 gånger längre bana och därmed 1,64 gånger ytan, utan att någon
konstant sätts om. Dessutom en allometrisk axel som saknats — ytan växer som
`M^⅓` medan behovet växer som `M^¾`, vilket är varför stora betare behöver större
hemområden.

**Rörelsearbetet fick inte samma behandling, och det är patchens viktigaste
fynd.** `E_move = dt · F_prop · speed / η` är förflyttningens arbete. Uppmätt är
det redan **10,9 procent av underhållet** vid 0,476 cellbredders förflyttning per
tick. Skalat med bansträckans faktor 154 blir det tiodubbla hela budgeten och
allt dör.

Formen är alltså fel men storleken ligger rätt: fem till tjugofem procent på
rörelse är vad ett aktivt födosökande djur lägger. **Rätt storlek, fel form.**
Kommentaren om vadandet tio rader längre ner säger redan exakt detta — *"den
metabola kostnaden för rörelse sätts av muskelarbetet, inte av sträckan man
faktiskt tillryggalägger"* — men bara om korrektionstermen, inte om grundtermen.

Att rätta formen kräver att dragets konstanter prövas mot en verklig
transportkostnad; en tvåkilos kropp som går fem meter borde kosta omkring 60 J
och kostar 34 450. Det är ett eget arbete och står som öppen post.

### Betesgrannskapet är en räckvidd och inte en väg (0171)

0170 lät betningen följa organismens väg under ticket i stället för en cirkel
kring slutpunkten. Argumentet var att cirkeln var en heuristik och vägen en
fysisk storhet, och att den skärpta lokala utarmningen skulle göra världen
fläckig.

**Det höll inte, och två försök att rädda det höll inte heller.**

Uppmätt i `f6-256`, 3 000 tick, tre frön: beståndet gick från 22, 20, 21 till
**14, 9, 6**. Dödsorsakerna var oförändrade — omkring tre fjärdedelar svält —
men kroppen var kroniskt sämre: massa per individ 1,24 mot 1,05 och en reserv
som gick från 1,09 till 0,88 i stället för att plana ut. Ett tillförselunderskott,
inte en olyckshändelse.

Två hypoteser prövades i `liten6` över tre frön och föll båda:

```
variant                                bestånd      massa per individ
skiva, radie ceil(fart·dt)  (7024)     41 39 38     1,24 1,39 1,33
vägen                       (0170)     37 37 38     1,05 1,07 1,24
vägen + graze_search_a × 6             34 36 38     1,05 1,03 1,10
täthet × svept kapselyta               28 37 38     0,94 1,01 1,14
skiva, radie 1              (0171)     40 40 40     1,30 1,26 1,29
```

**Hollings tak var inte det bindande.** Att sexfaldiga `graze_search_a`, så att
halvmättnaden hamnade rätt i vägens geometri, ändrade ingenting i konditionen.
Aptiten är hungerstyrd, så en höjd gräns efterfrågas inte av den mätta medianen
— och den räddade inte heller svansen.

**Och den svepta ytan gjorde det sämre**, trots att den var räknad så att arean
motsvarade skivans sju cellareor. Skälet syns i utarmningsmätningen: den egna
cellen ligger på **0,54** av landets median och grannringen på **0,63**. En
täthet vägd mot vägen vägs mot den mest utarmade cellen av alla. Organismen betar
ner sig själv och lever på marginalen den når utanför.

Det skivan bar var alltså inte en tidsräckvidd utan en **rumslig**. Ett betande
djur sträcker sig efter födan; det äter inte bara det det trampar på. Radien blir
därför en egen deklarerad storhet, `graze_reach_cells`, i stället för
`ceil(fart · dt)` — den ska inte följa farten, och det var kopplingen till farten
som gjorde 0170 möjlig att tänka.

Att radien måste vara en hel cell när en tvåkilos kropps fysiska räckvidd är en
halv meter är **rörelsedeficitet uttryckt i födobudgeten**: organismen sveper
fem meter per tick där ett verkligt betesdjur går ett par kilometer per dygn, och
aptiten är kalibrerad mot den för höga ytan. Två fel som tar ut varandra, och de
hör hemma i kadensarbetet.

0169 står kvar orörd och mår bra av det: `toppandel` 0,205 och vid kust 0,232 med
det återställda grannskapet.

### Betningen följer vägen (0170)

`reach = ceil(fart · dt)` gav en cirkel med heltalsradie kring **slutpunkten**.
Den var fel åt två håll samtidigt: för stor, eftersom ett steg på en halv
cellbredd avrundades upp till radie ett och alltså sju celler, och osymmetrisk,
eftersom cirkeln låg kring slutpunkten och inte längs vägen.

Betningen läser nu organismens **uppehållsfördelning**: banan under ticket är en
sträcka från utgångspunkten till den skrivna positionen, och tiden i en cell är
sträckans andel i den. Vikterna summerar till ett av konstruktion — samma regel
som all annan transport i modellen, en uppdelning av ett lager.

Det är den första verkliga konsumenten av fördelningsrepresentationen, och det
gör betningen **mer** lokal, inte mindre. Farhågan var motsatt: en fördelning som
smetas ut betar medelfältet och förstör den lokala utarmning som driver rörelse.
Med ett halvt cellsteg täcker vägen en till två celler mot cirkelns sju, så
riktningen är den omvända.

**Men Hollings funktionella respons räknar sitt tak över den tillgängliga massan
inom räckhåll**, och räckhållet krympte sjufalt. `graze_search_a` och
`graze_handle_h` kalibrerades mot cirkeln. Uppmätt faller `toppandel` med
ungefär 0,011 i samtliga tre frön och `svält` vinner oftare — 18,7 mot 17,2
procent av tickarna i frö 1. Beståndet: 37, 37, 38 mot 0169:s 32, 39, 39.

**Geometrin är rättad, kalibreringen är det inte.** Talen ovan ska inte läsas
som att ändringen är dålig utan som att den frilade ett tal som var bundet till
en form som inte längre finns. Rätt plats att sätta det är mot betningens egen
mätning av intag per tick, och det hör till en egen patch.

### Driften blir en uppehållstid (7024)

Farten `Q/djup` hade tre fel som följde av varandra: den är obegränsad när
djupet går mot noll, den kräver därför ett tak, och taket är inte en parameter
utan en förbindelse. Uppmätt band taket i **varje** fårhändelse — formeln bidrog
med ingenting utom sin mättnad.

Värre var att steget lades ut som ett **rakt streck** mot nedströmscellens
centrum. Riktningen gäller en cell, längden gällde hundra. Det är den
kombinationen som slängde djuren rakt ut i havet flera celler från land: havet är
aldrig med i flödesgrafen — `flow_to` är -1 där, verifierat 13 107 av 13 107
havsceller — så de hamnade utanför nätet i en riktning nätet inte pekade. Den
tidigare diagnosen "havet behandlas som en fortsättning på fåran" var alltså
fel; havet var redan en sänka, och felet låg i geometrin hos steget.

Storheten är nu cellens **uppehållstid**, `τ = V/Q` med `V = djup · area` och
cellarean 1. `discharge` är en volym per tick, så τ är ett antal tick och
behöver ingen omräkning. Kroppen får en tidsbudget skalad med `buoyancy` och
vandrar längs `flow_to` medan budgeten räcker.

Uppmätt i `liten6`, 400 tick, tre frön, jämfört med samma instrument:

```
                   steg max      slutade
frö   före  7023   7024      hav  strand  lugn  budget    bestånd
 1    142,8 142,8  12,9     10,0   28,5   23,5   38,0     40 -> 41
 2    143,1 143,1  16,1      5,1   37,0   23,9   34,1     40 -> 39
 3    141,2 138,9   6,9      3,9   37,9   26,2   32,0     40 -> 38
```

**Maxsteget faller från 143 till 13 cellbredder utan att något tak finns kvar.**
`drift_max` är borttagen och `drift_gain` är en dimensionslös etta i stället för
en felaktig enhetsomräkning. Längsta vandring 11–18 celler mot skyddsnätets
4 096; nätet är acykliskt och gränsen nåddes aldrig.

**Tre fysiska utfall uppstår utan att kodas.** Ungefär en tredjedel av
vandringarna **strandar** — fåran blir grundare än kroppen nedströms och den
lämnas där, alltså sköljs i land utan en regel om det. En fjärdedel slutar i
**lugnvatten**, som är sjöarna: stort magasin mot måttligt genomflöde ger lång τ
och budgeten tar slut nästan direkt. Fyra till tio procent når **havet**, och då
vid mynningen, eftersom vandringen bryter där nätet gör det.

Beståndet gick 41, 39, 38 mot 7023:s 30, 38, 38 och utgångsläget 35, 36, 30. Tre
frön räcker inte för en slutsats, men riktningen är åtminstone inte fel, och
`liten6` kollapsar av egen kraft.

**Det som inte är gjort.** Vandringen är deterministisk och använder
uppehållstiden som väntevärde snarare än att dra ur `p = 1 − exp(−r·dt)`.
Skillnaden syns först om spridningen mellan individer i samma fåra ska betyda
något. Formen är den samma och bytet är lokalt.

### Kroppen får ett djupmått (7023)

`water_drag_depth_ref` stod på 0,20 längdenheter, alltså **två meter** — den
djuplek där en tvåkilos organism först räknades som helt nedsänkt. Fårorna i
modellen är sjutton centimeter djupa, så mättnaden nåddes aldrig. Samtidigt
grindade driften på `submerged_threshold`, 1e-6, alltså en mikrometer. **Samma
kropp mötte vattnet på två skalor som skilde tvåhundratusen gånger.**

Skalan är nu härledd och inte vald: `phenotype.body_depth` ger `L = (M/ρ)^(1/3)`
ur massa och täthet, som båda redan fanns. För modellens median — 2 kg vid
strukturandel 0,567, relativ täthet 1,177 — blir djupet 0,0119 längdenheter,
alltså **tolv centimeter**. Det skalar rätt: ett åtta gånger tyngre djur behöver
dubbelt så djupt vatten. `LENGTH_UNIT_M = 10.0` får samtidigt ett namn; talet har
funnits som text i `docs/varldens-skala.md` och som underförstådd omräkning i
kommentarer.

Tre läsare delar måttet, och det är patchens hela innehåll: draget och
värmeledningen i `_water_factor`, styrningens kostnadsterm i `_kostnad_vag`, och
driftens flytkraftsgrind i `_drift_system`.

**Sjökantens singularitet är borta vid källan.** En strandcell har per definition
djup mot noll, och `q/djup` gav där uppmätt 51 106 cellbredder per tick. En cell
grundare än kroppen kan nu inte drifta alls, och divisorns golv är en fysisk
storhet i stället för ett epsilon.

Uppmätt i `liten6`, 400 tick, samma frön före och efter:

```
frö   flytande        steg median      bestånd
      före  efter     före  efter      före      efter
 1    0,802 0,435     6,0   23,0       40 -> 35  40 -> 30
 2    0,914 0,381     9,6   22,9       40 -> 36  40 -> 38
 3    0,972 0,277     3,8   13,5       40 -> 30  40 -> 38
```

**Driften halveras till en tredjedel.** Andelen agenttick med drift faller från
0,80–0,97 procent till 0,28–0,44.

**Men medianen på steget stiger, och det är komposition och inte försämring.**
De händelser grinden tar bort är de grunda, och grunt vatten i den här världen är
sjöar där genomströmningen är noll — alltså små steg. Kvar står fårorna, där `q`
är stort. Maxsteget är oförändrat 143 cellbredder, eftersom taket binder både
före och efter. **7023 gör driften sällsyntare, inte mindre.** Magnituden hör till
uppehållstidspatchen och är orörd här.

Beståndet är inte avgjort: 35→30, 36→38, 30→38 över tre frön. Vattnet blir
genuint farligt när mättnaden nås sjutton gånger tidigare, och `liten6` kollapsar
dessutom av egen kraft. Talet ska tas i `f6-256` över flera frön innan något
påstås.

### 7009 fungerar men har inget att verka på

Tätheten härleds ur strukturandelen, `buoyancy` får sin första skrivare och läsare, och draget i vatten skalas med `(1 − buoyancy) · djup`. Kalibrerat mot faunans **uppmätta** strukturspann — p5 0,211, median 0,567, p95 0,684 — vilket ger flytförmåga från 0,885 till 0,255 över den fördelning som faktiskt finns. Ett första försök med ändpunkterna 0,97 och 1,90 gav flytförmåga exakt noll för varje strukturandel över 0,5, alltså en död halva av axeln.

**Men noll av fyra djur befinner sig i vatten efter 4 000 tick.** Vattnet är 22 procent av världen, men merparten är polarhav där klimatet ändå är obeboeligt; sjöar och fåror är omkring tre procent. Läsaren finns alltså men fyrar aldrig, och mekanismen går inte att döma.

**Och faunan bär inte terrängvärlden.** Uppmätt i `f5-terrang` vid 64x128: 20 grundare blir 1 till 4 individer efter 4 000 tick, mot 28 i den platta `f4-start20` vid tick 1 200. Det är en större sak än vattenaxeln och bör redas ut först — vattnet kan inte differentiera en population som inte finns.

### Terrängen fick en riktning för faunan

Höjdens gradient är statisk och förberäknas en gång, så den kostar två uppslag och en skalärprodukt per djur och tick. `Grid` exponerar grannarnas riktningar som enhetsvektorer — ett geometriskt faktum som hör hemma där — och gradienten tas som en viktad summa över grannringen, giltig för vilken cellform som helst.

Uppmätt medelfart mot lutning i färdriktningen:

```
lutning        n      fart
< -0,035     1 721    55,2
-0,035..-0,009  3 440    46,7
-0,009..+0,011  3 441    39,2
+0,011..+0,028  3 441    32,4
+0,028..+0,053  3 440    26,8
> +0,053     1 721    19,7
```

Korrelation −0,573. Asymmetrin mellan `climb_gain` 1,5 och `descend_gain` 0,5 är fysiologi och inte en avvägning: koncentriskt muskelarbete uppför kostar ungefär tre gånger excentriskt nedför.

**En mätfälla värd att veta om.** Ett första försök mätte andelen tick som djuren pekade nedför och fick 40,5 procent *med* kostnaden mot 51,6 utan — alltså till synes tvärtemot. Det är ett samplingsartefakt: ett långsamt djur bidrar med fler mätpunkter medan det pekar uppför. Tidsviktade och sträckviktade mått på rörelse går isär så snart farten beror på riktningen, och det gäller varje framtida mått på var djuren befinner sig.

### Vattnet fick två element med var sin kostnad

7009 gav bara halva asymmetrin. Tre fel rättade:

**Vatten var en fälla, inte en fara.** `E_move` är dragkraftens dissipation vid kraftbalans, alltså proportionell mot den *uppnådda* farten. Höjt drag sänkte farten och därmed energin — ett landdjur som vadade brände mindre per tick än ett som sprang. Den metabola kostnaden för rörelse sätts av muskelarbetet, inte av sträckan, så vadandet har nu ett eget tillägg proportionellt mot pådraget och nedsänkningen.

**`water_heatloss_gain` deklarerades i 7009 och kopplades aldrig.** En parameter utan läsare, införd av samma slags förbiseende som projektet gång på gång hittar hos sig självt. Nu multiplicerar den värmeledningen: vatten leder värme tjugofem gånger snabbare än luft, vilket är det verkliga skälet att nedsänkning dödar en jämnvarm organism.

**Passiv drift ger den flytande änden sin nedsida**, och den behövde inte uppfinnas: strömmen går till havet, och havet ligger vid noll grader.

**Strömhastigheten kommer ur kontinuitetsvillkoret**, `Q = A · v`. Cellarean är 1, så tvärsnittet är vattendjupet och hastigheten blir `Q / djup` i cellbredder per tick — `discharge` är redan en volym per tick, så ingen `dt` ska in en gång till. Ett mellanliggande försök skalade i stället med lutningen; det gav rätt kvalitativt utfall men ersatte en bevarandelag med en heuristik, och dolde att `dt` räknades två gånger.

Utfallet faller ut utan att kodas:

```
fåror   60 celler   hastighet median 2,00 (mättar mot taket)
sjöar  153 celler   hastighet median 0,34
faunans egen fart               0,48 cellbredder/tick
```

**Sjöar är simbara, floder är enkelriktade.** Och eftersom sjöarna är sedimentfällor sedan 7008 ligger födan just där vattnet står stilla. Den akvatiska nischen är alltså sjöar; floderna är rutschbanor till havet.

Taket på 2,0 binder i fåror och är inte ett numeriskt undantag utan en utsaga om det som ligger under cellskalan: en verklig flod har stränder och bakvatten där en organism kan hålla position, och en cellmedelhastighet överdriver hur obönhörligt strömmen sveper.

### Världens skala är fastställd — och latituden faller

Se `docs/varldens-skala.md`. **En cell har arean 100 m², längdenheten är 10 m.**

Tre oberoende mått på cellstorleken: florans biomassa säger 2,6–26 m, faunans täthet 4,1–18 m, faunans fart 1 250–6 250 m. De två första kommer från skilda delar av modellen och överlappar; farten är den ensamma avvikaren och är omkring tvåhundra gånger för låg.

Konsekvenserna, som alla är verkliga:

**Latituden är död.** Jordens meridionella gradient är 0,003 °C/km. Över 4096 rader, alltså 38 km, ger det 0,11 grader. Modellen har trettio. Klimatbanden, polarhavet och kontinentallutningen vilar alla på ett antagande som inte håller.

**Årstiden överlever oförändrad.** Den beror inte på skalan. Det som försvinner är att dess amplitud varierar med latitud.

**Höjdgradienten och kalluftsdräneringen överlever och är starkare.** Vid 6,5 °C/km ger 300–500 meters relief två till tre grader, alltså tjugo gånger latitudens bidrag. Kalluft som samlas i sänkor ger inversioner på 5–10 grader och har dessutom *motsatt* tecken mot lapse rate, vilket lapse rate inte kan ersätta.

**Havet överlever.** Det definieras av basnivån och inte av polen: allt annat dräneras till det, det dräneras ingenstans. Den definitionen är skalfri, och `_ocean_mask` klassar redan efter höjd. Bara *placeringen* var latitudberoende. Uppmätt med havet placerat som bred bassäng och ingen latitud alls: 27 % hav, 6,7 % sjö, floder på 2 012 celler, noll strandade celler. Bassängens mjuka kant är dessutom den regionala lutningen, så kontinentallutningen generaliseras från "mot polerna" till "mot basnivån" — vilket är vad den alltid var. Näringssänkan består; den döps om från export till sedimentation.

**Faunans fart är inte löst.** Att höja den tvåhundra gånger går inte — taket är omkring en cellbredd per tick, alltså femtio gånger, och även det är tio gånger under det realistiska. Antingen kortas tidssteget, eller så accepteras att faunan är långsammare än sin kropp motiverar, eller så byts kroppsstorleken. Det är den viktigaste öppna frågan i modellen.

**Lapse rate kan inte sättas förrän skalorna är ense.** Patch 7010 var påbörjad och lades åt sidan av det skälet: att kalibrera ett tal mot en enhet vi vet är trasig är samma fel som lutningen hade så länge höjden saknade enhet.

### Klimatet blev en tidsprofil (7013)

Latituden är borta ur världsmodellen. `T_band` med längd `n_bands` är en skalär `T_air`, och `T(t) = T_mean + T_amp · sin(2π t / year_len − season_phase0)`. Bandmaskineriet i klimatet, `g_band`, `_cell_bands` och soil-kärnans två arrayargument föll med den.

**Årstiden hade följt med i fallet om formen bara kollapsat.** Säsongstermen var `lat · sin(fas)`, alltså proportionell mot latituden, så en konstant latitud hade tagit årstiden med sig. Amplituden är därför en egen parameter nu, vilket den alltid borde ha varit.

**Grindvektorn per band hade noll läsare.** Den räknades varje tick och skrevs till `g_band`; varje faktisk läsare gick via `_gate_from_T()`, eftersom grinden behövs per cell så snart höjdmodifieraren finns. Samma sorts fynd som `water_heatloss_gain` och `cold_aversion`: en storhet som beräknas och aldrig konsumeras.

**Nivån är ett val, och den valdes till ett tempererat inlandsklimat**: årsmedel 11 grader, januari −1, juli 23. Alternativet var att bevara den gamla världens landmedel på 20,1 och därmed dess produktivitet. En värld där tillväxten aldrig stannar har ingen vinter att överleva, och årstiden blir en modulering i stället för en ekologisk kraft.

Priset är mätt och verkligt:

- **Termokostnaden stiger 53 procent i medel.** `P_need = K · (Tb_set − T_env)` är linjär i skillnaden, som går från 16,9 till 26,0 grader. På vintern är den 124 procent över dagens medel.
- **Fröbanken saknas fortfarande**, vilket gör en vinter farligare än den vore i en färdig modell. Vid amplitud 12 bottnar tillväxtgrinden på 0,42 och stannar aldrig helt, vilket är den försiktiga vägen tills fröbanken finns.

**Florans respons hänger inte på klimatets nivå.** Den är gaussisk kring individens `temp_opt`, en evolverande trait med spannet −5 till 35 grader, medan `T0/T1`-grinden i praktiken bara styr evapotranspirationen. Uppmätt i `f5-terrang`, seed 2, 3 000 tick: 64 025 plantor i det kalla klimatet mot 53 118 i det gamla. Floran klarar sig alltså **bättre**, tvärtemot vad en kalkyl på tillväxtgrinden skulle förutsagt.

**Nederbördens referens var en kvarleva.** `rain_T_ref = 25` låg nära den gamla världens beboeliga mitt; i en dalgång på 11 grader hade samma referens halverat regnet utan att någon valt det. Referensen är nu världens årsmedel, och `rain_base` satt så att **ariditeten bevaras**, alltså P/PET och inte P: ett kallare klimat har lägre potentiell avdunstning, och att hålla nederbörden konstant medan PET faller vore att smyga in en våtare värld i en klimatpatch. Talet är `0,494 · 0,532/0,821 = 0,320`.

Uppmätt vid 3 000 tick, `f5-terrang`, seed 2:

```
rain_base    fåror    sjömagasin   markfukt   flora    fauna
0,65 (före)  0,58 %      3,23        0,81     53 118     2
0,494        3,06 %      7,09        1,00     66 740     0
0,400        0,22 %      0,42        0,97     65 978     0
0,320        0,00 %      3,92        0,84     64 025     0
```

**Sjömagasinet är icke-monotont i nederbörden** — 0,42 vid 0,400 mot 3,92 vid 0,320 — så en ögonblicksbild av ett tröskelberoende mått skiljer inte kandidaterna. Talet står därför på principen och inte på mätningen, och räknas om när 7014 ger klimatet sin nivå.

**Faunan dog i alla fyra körningarna, referensen inräknad** — den gick från 20 grundare till 2 individer. Klimatsänkningen påskyndade det men orsakade det inte: `f5-terrang` bar inte faunan innan heller. Se den öppna frågan nedan.

**Bitidentiteten för `f4-start20` upphör här, och det är riktigt.** Kravet gällde att en platt värld inte ska påverkas av terrängburna mekanismer, och det står. Men klimatet är inte terrängburet: latituden var fel i varje värld, inte bara i dem med höjdskillnader. Att behålla den för platta scenarier vore att bevara just det maskineri som ska dö. Ersättningen är ett **ekvivalenstest**: med klimatet gjort rumsligt och tidsmässigt konstant i båda ändarna — `dT_pole = A_eq = A_pole = 0` före, `T_amp = 0` efter, samma medeltemperatur — är 1 500 tick av `f4-start20` bitidentiska, samma `md5` på `life.jsonl` och identisk konsolutskrift. Det visar att ingen annan väg än klimatets form har rubbats. `f4-start20` behöver en ny baslinje; de gamla talen i det här dokumentet är förklimatkollaps.

### Klimatet fick en position (7014)

`T_mean` och `T_amp` var valda tal. De är nu följder av **var världen ligger på en jordlik planet**: `latitud` och `kontinentalitet`, två tal i scenariot. Regeln ligger i `klimat.py`, som är fysiklager — den äger inget tillstånd och rör inga cellfält. Världslagret tillämpar den en gång vid världens tillkomst, och därefter är klimatets tre tal konstanter under hela körningen.

Det är inte en återkomst av latitudgradienten. Världen ligger *på* en breddgrad — den spänner inte över flera — så latituden är en `WorldParams`-skalär och inte ett cellfält. `Grid` skulle aldrig ha ägt `cell_lat`.

**Anpassningen.** Sjutton stationer från Singapore till Jakutsk, var och en höjdkorrigerad till havsnivå med 6,5 grader per kilometer innan anpassningen — utan den skulle Ulan Bators tolvhundra meter räknas två gånger när modellens egen lapse rate lägger på höjden.

```
T_mean = 25,93 - 49,20*(phi/100)^2 + k*(4,83 - 50,35*(phi/100)^2)    residual 1,96 °C
T_amp  = (4,51 + 21,73*k) * sin|phi|                                  residual 2,13 °C
eftersläpning = 2,0 - 1,0*k månader
```

Residualen är storleken på det en position inte kan veta: havsströmmar, molnighet, regnskuggor. Utfallet:

```
 lat      k=0,0            k=0,5            k=1,0        (T_mean / T_amp)
   0    25,9 /  0,0      28,3 /  0,0      30,8 /  0,0
  20    24,0 /  1,5      25,4 /  5,3      26,8 /  9,0
  40    18,1 /  2,9      16,4 /  9,9      14,8 / 16,9
  55    11,0 /  3,7       5,8 / 12,6       0,6 / 21,5
  66     4,5 /  4,1      -4,1 / 14,0     -12,6 / 24,0
```

**Kontinuiteten föll ut av sig själv.** 7013:s handvalda 11,0 / 12,0 motsvarar latitud 47,9 och kontinentalitet 0,54. Förvalet är därför 48,0 / 0,55, vilket ger 10,9 / 12,2 — patchen ändrar klimatets *härledning* utan att flytta dess *värde*. Med de tre talen tvingade till 7013:s och eftersläpningen till noll är 800 tick av `f4-start20` bitidentiska, samma `md5` på `life.jsonl`.

**Tre saker som faller ut utan att kodas:**

- **Södra halvklotet.** Negativ latitud inverterar årstiden, exakt sex månader förskjuten. Det följer av latitudens tecken och kostar en multiplikation.
- **Termisk eftersläpning.** Varmaste månaden ligger efter solståndet, en månad i inlandet och två vid kusten, eftersom underlaget lagrar värme. Den gör `t = 0` till astronomisk vårdagjämning i stället för till termiskt medel: startklimatet är nu 2,6 grader och stigande i stället för 10,9. Sådden sker alltså i sen vinter, vilket är rätt tid att så.
- **Nederbördens referens.** `rain_T_ref` var ett fast tal och är nu världens egen årsmedeltemperatur. Ett fast tal var det som gjorde 25 grader till en kvarleva; flyttas världen norrut utan att referensen följer med torkar den ut av ett tal ingen valt.

**Vad som medvetet inte gjordes.** Fotoperioden och dygnsamplituden hör hit fysiskt men saknar läsare, och en mekanism utan konsument är precis det fel projektet hittat hos sig självt fyra gånger — `water_heatloss_gain`, `cold_aversion`, `nutrient` som allokerades och aldrig rördes, `g_band`. Longitud ger dessutom ingenting utan en karta över planeten och infördes inte alls.

**Kända svagheter i formeln**, dokumenterade i `klimat.py` så att de inte upptäcks på nytt: maritim amplitud på hög latitud underskattas — Bergen har 6,8 där formeln ger 3,9, eftersom få stationer är både kustnära och nordliga — och kontinentalitet nära 1 vid ekvatorn extrapolerar utanför underlaget.

### Lapse rate blev fysik (7015)

`lapse_rate` var 16,0 grader per höjdenhet. Den är nu **0,065**, alltså jordens 6,5 grader per kilometer uttryckt i modellens längdenhet om tio meter. Skillnaden är tvåhundrafemtio gånger.

Det gick inte att veta förrän skalan fanns. Talet valdes mot vad det gjorde med tillväxtgrinden inom ett latitudband — alltså mot en storhet inuti modellen — eftersom höjden saknade enhet och det inte fanns något utanför att jämföra med. Det är precis den fällan manifestets nya avsnitt 7 beskriver: en storhet utan enhet går inte att sätta fel på ett sätt som märks.

**Referensytan mot bandets landmedel är borttagen.** Den var en lapp på att terrängens kontinentala lutning följde latituden och därmed åt upp klimatgradienten — mätt mot rå höjd tappade ekvatorn 7,3 grader medan rad 32 tappade 2,1, och klimatet inverterades. Med latituden borta finns varken gradienten att äta upp eller banden att mäta mot, och referensen är havsnivån. Det tar också bort `_build_T_offset`s sista beroende till `Grid`s bandmaskineri; kvar är bara terränggeneratorns `cell_lat`, som dör i 7017.

**Höjdgradienten är nu försumbar, och det är riktigt.** Uppmätt i `f5-terrang`: −0,1 grader på högsta punkten mot −7,0 före. Dagens relief är omkring två längdenheter, alltså tjugo meter, och tjugo meter *ska* inte kyla mätbart. Att den gjorde det förut var felet, inte att den slutat.

Verkan kommer med 7016. Ett kuperat landskap på tio till fyrtio kilometer har tre- till femhundra meters relief, och då blir bidraget två till tre grader — tjugo gånger mer än latituden någonsin kunde ge vid den här storleken.

### Regionen och omlandet (7016)

Se `docs/arkiv/regionen-och-omlandet.md`. Frågan var vad världens rand ska vara när
den har en position på en planet och därmed inte gärna kan wrappa in i sig
själv. Svaret är att frågan var fel ställd: det som saknas är inte en rand utan
ett **omland**.

Den detaljerade världen blir en **region** i ett grovt rutnät av regioner utan
inre upplösning. Det är one-way nesting, som klimatmodeller gjort i decennier.
Tiotusen regioner med tio fält vardera är åttahundra kilobyte — lagret är
gratis, det är kopplingen som kostar.

Tre saker det löser:

**Hydrologin har inget uppströms.** Regionen är i dag hela sitt eget
avrinningsområde, och en flod kan därför aldrig bli större än regionens egen
nederbörd. För ett landskap på tio kilometer är det nästan alltid osant. Ett
tal per randcell rättar det.

**Latituden återuppstår på rätt skala.** Tre grader kräver tusen kilometer, och
hundra gånger hundra regioner à 1024² är elvahundra. Latituden dog som
cellfält, vilket var rätt, och kan komma tillbaka som regionfält, vilket också
är rätt.

**Genflödet.** Effektiv populationsstorlek fem är projektets tystaste problem.
En migrant per generation räcker enligt Wrights tumregel för att hindra
delpopulationer från att driva isär — flödet får alltså vara mycket glest och
ändå verka.

Fyra faror, alla dokumenterade: två biologier om grovregioner får evolvera
(gränsen dras vid *produktivitet, inte population*), tvåvägskoppling som ger
artefakter, massbalansen som kräver konton och inte bara egenskaper, och nya
skalfel — en region är 1 048 576 gånger en cell, och varje flöde över gränsen
måste bära den kvoten.

**Ordning:** statiskt omland envägs → konton → migration → tvåvägs endast om
mätning kräver det.

**Två följder för arbetet som pågår.** Torusen behålls tills nivå 1 — ett
periodiskt randvillkor är ett ärligare provisorium än en kant utan andra sida.
Och havet i 7018 blir delvis ett provisorium, eftersom basnivån med ett omland
ligger utanför regionen; det ska därför byggas som **en form bland andra** och
inte som ett antagande inbakat i dräneringskoden. Skillnaden avgör om flytten
senare kostar en parameter eller en ombyggnad.

### Landformerna och regionens form (7017)

Två riktningar fästa i dokumentation innan de hinner glida. Ingen kod.

**Sjöar styrs genom sin tröskel, inte genom sin grop.** En sjös yta bestäms av
var den spiller över, så att höja tröskelcellen breder ut sjön längs den
omgivande terrängens egna nivåkurvor. Mekanismen blir *hitta och förstärk*:
generera bruset, kör dräneringen som ändå körs, läs ut sänkorna, välj den som
bäst matchar och höj dess tröskel mjukt. Det är styrning av något emergent i
stället för en form kodad uppifrån, och det är billigt — några celler i stället
för hundratals.

Önskemålet uttrycks i **hektar**, som är fysiskt och skalfritt. Uppmätt vad
bruset gör av sig självt i `f5-terrang`: elva sänkor på 4,15, 2,39, 1,11 och
0,33 hektar plus sju små. Generatorn ska kunna **säga nej** när önskemålet
överstiger vad bandet kan bära, och fröval är en legitim del av mekanismen.

**Kusten genereras redan men syns inte.** Formerna adderas till bruset i stället
för att maskera det, så kustlinjen är en brusstörd kurva — men korrugeringen är
uppmätt till 1,09, alltså praktiskt taget en cirkel, eftersom bassängkantens
lutning är 0,150 mot brusets 0,019. Kustens karaktär är kvoten mellan de två:
under en femtedel ger cirkel, över ett ger vikar och öar. **En flack och bred
bassäng ger bättre kust än en djup och smal**, och talet ska i 7018 väljas mot
korrugeringen och inte bara mot havsandelen.

**Regionerna sitter i ett hexagonalt gitter men är romber.** En hexagon kaklar
inte av hexagoner — rot-7-hierarkin vrider drygt nitton grader per nivå. En
60-graders romb i axialkoordinater kaklar exakt och bildar ett triangulärt
gitter, som har sex likvärdiga grannar. Formen är en romb, mönstret är
hexagonalt, och det är mönstret som bär isotropin. Omlandet blir därmed
bokstavligen ett `Grid` till.

**Bedömt mot Numba och GPU innan beslutet**, eftersom en geometri som bryter
accelerationen inte är värd sin isotropi. Romben är sannolikt *snabbare*: med
`id = q + r*m` blir grannarna sex konstanta förskjutningar, radpariteten
försvinner, och `neighbor_idx` — 24 byte per cell, alltså 6,3 MB vid 262 144
celler och därmed större än L2 — behöver inte längre läsas i `transport_pass`.
Florans GPU-väg berörs inte alls. Påståendet ska mätas och inte antas, av samma
skäl som parallelliseringen av tillväxtkärnan drogs tillbaka.

**Reliefen fick sin fysik rättad på vägen.** Ett tidigare förslag var att låta
amplituden skala med världens storlek vid fast lutning. Det är fel: verkliga
landskap är självaffina och inte självsimilära. Skandinaviska halvön är 1 800 km
lång och 2,5 km hög, alltså 1:700 i medellutning, medan en enskild dalsida är
1:3. Anpassning mot relief-mot-skala ger **Hurstexponenten H = 0,64** och 37
meters relief per kilometer.

Modellen ligger i dag på motsatt ytterlighet: den analytiska normeringen tvingar
fältets standardavvikelse till `noise_sd` oavsett vilka våglängder som ingår,
alltså **H = 0**. En värld på hundra kilometer får samma tjugo meters relief som
en på en kilometer.

```
     värld    λ_max km   H=0 (idag)   H=0,65   H=1 (förkastat)
    64x128       0,52       10 m        10 m        10 m
   512x512       4,13       10 m        39 m        80 m
 1024x1024       8,25       10 m        61 m       160 m
 4096x4096      33,0        10 m       149 m       640 m
```

Följden är att **skaldokumentets löfte om två till tre graders höjdgradient inte
kan bäras av bruset** — inte ens 4096² ger mer än 0,97 grader. Det är riktigt:
femhundra meter på tio kilometer är en tektonisk struktur och inte en eroderad
yta. Höjdgradienten kommer därför från en placerad form med en höjd i meter, och
**placerade former skalar inte med världen** — ett berg blir inte högre för att
kartan blir större. Radien ska av samma skäl inte normeras; positionen är var på
kartan, radien är hur stor i meter.

### Havet placerat efter höjd (7018)

Polarsänkan och kontinentallutningen är borta. Båda var funktioner av
`grid.cell_lat`, och terrängen är därmed det sista stället i simuleringen som
läste latituden. Kvar står **en enda förvald form: havet**.

**Havsandelen styr, inte radien.** En radie är inte skalfri: som andel av
bredden gav den 21 procent hav vid 64x128 men bara 12 vid 64x256, eftersom en
cirkel inte når hörnen i en avlång värld. Radien löses därför fram med bisektion
mot det färdiga brusfältet så att den angivna andelen träffas — ett tjugotal
svep över `hypot` i världens engångsuppbygge.

**Bassängen är elliptisk och följer världens form.** Avståndet normeras mot
utsträckningen i varje led, så havet blir en cirkel i en kvadratisk värld och
ett avlångt hav i en avlång. Med en rund bassäng blev sjöandelen 14 procent vid
64x256 mot 1,5 vid 64x128, eftersom landet längst från mitten saknade väg till
havet. Formtypen `bassang` tar därför `radie_x` och `radie_y` vid sidan av
`radie`; en landform har ingen anledning att vara elliptisk och anger bara den
senare.

Uppmätt över tre frön och fyra världsformer, `hav_andel = 0,20` och djup 2,0:

```
  värld      hav %        sjö %         största sjö    största flod
 64x128    20,0–20,0    1,57–2,00        51–124        1 059–1 404
 64x256    18,8–20,0    3,41–5,87       155–332        3 261–4 319
128x128    19,3–20,0    3,30–4,38        99–265        1 830–3 634
256x256    19,3–19,7   10,57–14,00      465–854        9 137–10 704
```

Havsandelen träffas i varje form och storlek. Sjöandelen vid 256x256 är däremot
över målet på tio procent — och det är **inte havets fel utan bandets**:
`lambda_max` är fast 48 celler medan världen är fyra gånger bredare, så
landskapet blir en slätt med krusningar där varje sänka blir sin egen
ändstation. Det är precis vad 7019 ska rätta.

**Kusten lever nu.** Kusttalet — kustlinjens längd delad med omkretsen hos en
cirkel med samma havsarea — är 1,32 till 1,48 mot den tidigare kandidatens 1,05
till 1,09. Den flackare och bredare bassängen gör bruset synligt i kustlinjen,
precis som 7017 förutsade. Batymetrin bär samma brus, spridning 1,5–1,8 meter,
så botten är inte en slät skål.

Havsandelen 20 procent ligger nära vad polarhavet gav (19,3 %), så landytan är i
praktiken oförändrad — bytet flyttar havet, det krymper inte världen.

`f4-start20` är oförändrad. En platt värld har ingen terräng och berörs inte.

**Vad som står kvar.** `Grid.cell_lat`, `band_lat`, `n_bands`, `band_of_cell`
och `bands_of_cells` har inga läsare i simuleringen längre, men lever kvar i
viewerns backljus och i `calibrate.py`s gruppering. De rivs när de två flyttats,
som egen patch — det är en städning och inte en del av den här ändringen.

### Bandet och amplituden skalar med världen (7019)

Två fel med samma rot: terrängen visste inte hur stor världen var.

**Bandets övre ände var 48 cellbredder oavsett värld.** Det är 0,75 av sidan vid
bredd 64 men 0,09 vid 512, så en större värld blev *finkornigare* i stället för
större — en slätt med krusningar där varje sänka blir sin egen ändstation.
`lambda_max_frac` ersätter `lambda_max`; `lambda_min` står kvar i celler,
eftersom den är upplösningens gräns och inte världens.

**Amplituden var oberoende av bandet.** Den analytiska normeringen tvingade
fältets standardavvikelse till `noise_sd` oavsett vilka våglängder som ingick,
alltså Hurstexponent noll: en värld på hundra kilometer fick samma tjugo meters
relief som en på en kilometer. `hurst = 0,64` är anpassad mot relief-mot-skala
för verklig topografi, och den siffran är den som gör att Skandinavien är 1 800
km lång och 2,5 km hög i stället för tiotals kilometer.

**Amplitudskalan gäller hela basnivån**, alltså bruset, grundhöjden och
havsdjupet — men inte de placerade formerna, som är tektonik med storlek i
meter. Att skala bara bruset gav ett hav som dränktes i det: vid 512x512 föll
den sammanhängande havsmassan till 10,8 procent av begärda 20 medan sjöandelen
steg till 21,3 och största sjön till 21 486 celler. Bassängen upphörde att vara
en basnivå.

Uppmätt, tre frön per storlek:

```
   värld     λ_max   skala    relief      hav %        sjö %       största flod
 64x128         48    1,00      22 m    20,0–20,0    1,57–2,00     1 059–1 404
128x128         96    1,56      33 m    20,0–20,0    0,11–0,78     1 577–2 076
256x256        192    2,43      53 m    20,0–20,0    0,00–2,31     6 087–8 775
```

Sjöandelen vid 256x256 föll från 7018:s **10,6–14,0 procent till 0,0–2,3**, och
havsandelen träffas nu i varje storlek. Reliefen växer från 22 till 53 meter
medan lutningen p95 sjunker från 0,077 till 0,047 — landskapet blir större och
flackare på samma gång, vilket är precis vad en Hurstexponent under ett betyder.

**Vad som återstår: sjöarna blir för få i breda band.** Noll procent vid 256x256
och frö 1 är inte ett bättre utfall än fjorton, bara ett annat. Orsaken är att
bandet blir logaritmiskt bredare när `lambda_min` står stilla, så `beta` flyttar
mer vikt till de långa vågorna och landskapet blir väldränerat. `beta` är
sjöreglaget och behöver sänkas när bandet breddas — uppmätt vid 256x256, tre
frön:

```
beta 1,8   sjö 2,49 / 7,04 / 5,42 %     368 / 516 / 497 sjöar
beta 2,0   sjö 0,57 / 4,30 / 2,29 %      74 / 265 / 194
beta 2,2   sjö 0,07 / 2,82 / 0,90 %      13 /  95 /  37
beta 2,4   sjö 0,00 / 2,31 / 0,38 %       2 /  24 /   6
```

Det talet sätts när en stor värld faktiskt ska köras, inte nu — det vore
kalibrering mot en världsstorlek som väntar på florans GPU-väg.

`f5-terrang` är bitidentisk: 0,75 av 64 celler är just de 48 som gällde förut,
och amplitudskalan är då exakt ett. Verifierat med `md5` på renderad PNG före
och efter.

### Havet blev en nivå i stället för en form (7020)

Kustlinjen såg utklippt ut — en blå form lagd ovanpå landskapet — och mätningen
visade varför.

Kustlinjen är nivåkurvan `z = 0`, så dess krokighet är brusets amplitud delad
med formens lutning just där. Uppmätt vid 256x256: **bassängens lutning vid
kustlinjen 0,0248 mot landskapets typiska 0,0135**, alltså nästan dubbelt så
brant. Kusten följde formens kant och inte terrängen; den vandrade sjutton
celler av en våglängd på 192, alltså nio procent.

**Havet är därför inte längre en form utan en nivå.** Det som läggs är bara en
regional lutning som gör en del av världen systematiskt lägre, och havsnivån
sätts som den kvantil av det färdiga fältet som ger den begärda andelen.
Kustlinjen blir då per konstruktion en nivåkurva i hela höjden — brus, lutning
och placerade former tillsammans.

Tre följder:

- **Bisektionen på radien försvinner.** En kvantil är exakt och kostar
  ingenting, medan bisektionen dessutom blev icke-monoton så snart formen var
  flackare än bruset.
- **`base` faller som parameter.** Den satte var vattenlinjen hamnade, och det
  gör `hav_andel` nu direkt. Två rattar för samma sak låter den ena tyst vinna.
- **Lutningens styrka är dimensionslös**, uttryckt som multipel av landskapets
  egen typiska lutning, och därmed skalfri.

Avvägningen blir synlig i ett enda tal. Uppmätt vid 256x256:

```
kvot 0,5   kust 2,11   hav  9,7 %   sjö 14,70 %   största sjö 6 855
kvot 1,0   kust 1,91   hav 19,4 %   sjö  3,42 %                2 077
kvot 2,0   kust 1,27   hav 20,0 %   sjö  2,82 %                1 627
kvot 3,0   kust 1,19   hav 20,0 %   sjö  0,18 %                   37
```

Under ungefär ett ligger de lägsta punkterna utspridda i landskapets egna
sänkor i stället för samlade, och det som skulle vara hav blir insjöar. Över två
tar den regionala lutningen över och kusten blir en cirkel igen. 1,0 är den
svagaste lutning som fortfarande ger ett hav.

**Det räckte inte, och fröberoendet avslöjade varför.** Kusttalet blev 1,22 för
frö 1 men 2,15 för frö 2 med identiska parametrar. Orsaken är spektrallutningen
och inte havet: vid `beta = 2,4` har landskapet nästan ingen kortvågig energi,
alltså *är* ytan slät lokalt, och då kan ingen kustlinje bli fransig hur havet än
läggs. Se 7021.

### Spektret knäcker (7021)

7020 gjorde havet till en nivå men kusten blev ändå slät för hälften av frön.
Fröberoendet avslöjade orsaken: den låg i spektret och inte i havet. Vid
`beta = 2,4` har landskapet nästan ingen kortvågig energi — ytan **är** slät
lokalt, och då kan ingen kustlinje bli fransig hur havet än läggs.

Amplitudkurvan knäcker därför vid `lambda_bryt`: `beta` för de långa vågorna,
`beta_kort` för de korta, kontinuerlig i knäcken. Verklig topografi har en sådan
knäck, där tektonikens formgivning slutar och erosionens tar över.

**Det som gjorde uppdelningen värd att bygga:** största sjön är praktiskt taget
oförändrad genom hela svepet — 1039 mot 954, 2622 mot 2402 — oavsett hur flackt
kortvågsspektret är. De stora sjöarna styrs av de långa vågorna, alltså av
dräneringens organisation, och den rörs inte. Det som växer är antalet små
sjöar. Med en enda lutning måste ett tal göra båda jobben, och det kan det inte.

Uppmätt, tre frön:

```
β_kort    64x128 kust / sjö %        256x256 kust / sjö %     lutning p95
  1,0   2,86/4,10/3,61  15,3/13,6   1,55/5,03/1,81   7,6/15,8   0,164 / 0,082
  1,2   2,41/3,55/3,00  12,4/11,4   1,41/4,06/1,45   5,2/13,2   0,136 / 0,067
  1,4   2,01/3,12/2,52   9,9/ 9,5   1,32/3,42/1,36   3,7/10,8   0,114 / 0,057
  1,6   1,85/2,57/2,19   7,5/ 7,3   1,28/2,93/1,29   2,7/ 9,1   0,098 / 0,051
```

**1,4 valt**: kusttalet stiger från 7020:s 1,43–1,90 till 2,01–3,12 vid 64x128,
och sjöandelen landar på 8,6–9,9 procent, alltså omkring tio.

**Brytpunkten är absolut och skalar inte med världen.** Erosionens finstruktur
bestäms av jordart och nederbörd, inte av kartans storlek — samma argument som
gör placerade former skalfria. Följden är att den lilla världen blir strävare
än den stora, eftersom en större del av dess band ligger under knäcken: lutning
p95 0,114 vid 64x128 mot 0,057 vid 256x256.

**Ett för flackt kortvågsspektrum bryter dräneringen.** Vid `beta_kort = 0,6`
kraschade `drainage.build` med en cykel — den topologiska ordningen täckte
65 532 av 65 536 celler, sannolikt plana partier där grannar blir exakt lika
höga i float32. Under ungefär 0,8 existerar ingen dräneringsordning. Golvet bör
fångas med ett begripligt fel i stället för en RuntimeError om nätet.

**Faunans framkomlighet måste mätas om.** Lutningen p95 går från 0,077 till
0,114 vid 64x128. `climb_gain 1,5` mot `descend_gain 0,5` kalibrerades mot
lutningar kring ±0,05, och korrelationen −0,573 mättes där.

**Målvärdet för sjöandel skrivs om** från "median under tio procent" till
"median omkring tio". Det gamla sattes när sjöar var en artefakt av att
dräneringen inte samlade sig, inte när de var en nisch — och Sverige har omkring
nio procent sjöyta.

### Riktningsfördelningen är en cosinus, inte ett fält (1013)

Bakgrunden är att representationen av djuren ska bli en fördelning i stället för
en punkt — uppehållsplats plus sannolikhet för rörelse — eftersom ett tick på
fjorton timmar är längre än djurets perceptuella horisont och positionen därför
inte är en punkt utan ett revir. Se raden om ticklängd, synvidd och fart i kön.

Argumentet för att det skulle bli billigt var att fördelningen redan finns:
`_valj_anspravk` utvärderar `styrka · cos(Δ) − vikt · kostnad(b)` i varje
kandidatbäring och kastar allt utom `argmax`. Patchen sparar uttrycket i
`Agent._dir_prof` — samma loop, samma aritmetik, bitidentiskt utfall verifierat
mot orörd HEAD — och mäter det i `--stats`.

**Argumentet höll inte.** Uppmätt på 64x64, 300 tick, frö 1, 5 998 agenttick:

```
spridning    p10 1,904   median 1,947   p90 1,989     (i styrkeenheter)
marginal     p10 0,010   median 0,051   p90 0,092
likvärdiga   1,05 sektorer av 6,0 inom marginalen från toppen
```

Spridningen ligger på 1,95 av teoretiskt högsta 2,0. **Det är cosinus, inte
världen.** Sex sektorer spänner hela varvet, så en pekar mot vinnarens bäring
och en rakt bort; spannet blir `2 · styrka` oavsett vad som finns där ute.
Kostnadstermen rör den med några procent.

Följden är strukturell och avgör hur 0169 ska byggas: **fördelningen är en
entoppig lob runt ett `argmax` som redan tagits.** Multimodaliteten förstördes
uppströms, i `_samla_anspravk`, där varje anspråk kollapsar sina sektorer till
en bäring innan arbitreringen ser dem. Två goda fläckar i olika riktningar kan
inte representeras här, hur mycket av uttrycket man än sparar. En
utnyttjandefördelning måste byggas ur perceptet, inte ur arbitreringen.

Och perceptet bär den informationen: `_W["tvekan"]` mäter att näst bästa
sektorn i födoperceptet är **97 procent** av bästa i median. Profilen före
kollapsen är alltså nästan platt — precis den flerkantighet arbitreringen sedan
kastar.

**Marginalen ger en andra sak.** Medianen 0,051 ligger under `baring_marginal`
0,15, alltså under hysteresens tröskel. Riktningen avgörs oftare av att den
redan var vald än av att den är bäst. Det är vad "Bäringen binds" installerade,
och nu finns talet.

`_dir_prof` har inga läsare i simuleringen och kan därför inte påverka utfallet.
Läsordningen är bindande: plats 0 är anspråkets egen bäring, plats 1 till och
med `n_sektor` är sektormitterna, en eventuell bunden bäring ligger sist.

### Kanalerna får var sitt läge, och uppehållsfördelningen finns redan (1016)

`D` stegar i stället för att slå av och på, och **kulören bär kanalen och inte
anspråket**. Alla sex kilarna på ett djur fick förut samma färg, vilket lät
bilden se ut som om den kodade riktning när den kodade individ. Anspråket flyttar
till visaren, där det är ett attribut hos valet.

**Objektet är återställt.** Samtalet började i att djuret ska bäras som en
fördelning över var det uppehåller sig. 1014 och 1015 ritade perceptet — en
indata — med en grammatik motiverad av utdatan. `UPPEHALL` ritar nu det som
faktiskt efterfrågades: övergångsfördelningen över celler.

**Och den var inte för liten att se.** Ett tidigare påstående i det här arbetet
var att fördelningen är degenererad vid dagens tick. Det gällde utsträckningen i
planet men inte övergången mellan celler. Steget är 0,5 cellbredder mot
hexagonens inradie 0,537 — djuret kommer knappt halvvägs till granncellens
centrum, vilket är långt från noll. Uppmätt i `liten6` efter 40 tick:

```
stannar i egen cell:     p10 0,00   median 0,21   p90 1,00
celler med massa:        median 2   max 5
brusets vidd:            median 0,24 rad
```

Varken "stannar alltid" eller "lämnar alltid" — den enda regim där en
cellfördelning bär information. Objektet finns alltså vid dagens tick, och
0169 behöver inte vänta på 7027 för att ha något att representera.

**Två kanaler visas för första gången, och den ena är tom.** `_temp_sectors` och
`_soc_sectors` har beräknats varje tick utan att någonsin ha lästs för visning.
Uppmätt spann i `liten6`:

```
fauna_dir_temp     min 0,5666   max 0,5767      över alla djur och sektorer
fauna_dir_flock    min 0,0000   max 0,1624
```

Temperaturkanalen spänner **en hundradel** av sin normerade skala över hela
populationen. Den bär ingen riktningsinformation alls, vilket är väntat i en värld
med försumbar höjdgradient — men det betyder att `nedkylning` får sin bäring ur
ett fält som är konstant, och att anspråkets riktning därmed är brus. Det hör
ihop med samma fynd som `toppandel`: världen har nästan inga rumsliga gradienter
för djuren att navigera efter.

Fördelningen räknas i viewern och inte i `viewframe`: talen skickas råa —
steglängd, medelriktning före brusdraget, brusets vidd — eftersom en omräkning i
sändaränden vore ett andra exemplar av rörelselagen. Kvadraturen är
deterministisk och inte dragen, så bilden står still mellan bildrutor.

Cellerna ritas som skivor och inte som hexagoner. **Viewern känner inte
hexagonens hörn och ska inte göra det** — `Grid` exponerar cellcentrum, inte
hörn, och att konstruera hörnen i ritkoden vore precis den geometriläcka
manifestet förbjuder. Arean bär sannolikheten, samma grammatik som kilarna.

Klienten fick en `erfinv` i stället för ett beroende till scipy;
`requirements-viewer.txt` är fyra filer och två paket och ska förbli det.

### Kilarna får form, och floran täcker allt (1015)

1014:s bild såg jämnt blek ut oavsett vad djuret stod på. Skälet var
aritmetiskt och mitt: med sex sektorer får en jämn profil en sjättedel av
alfaskalan var, alltså allt i den blekaste sjättedelen, och en måttligt toppig
profil skiljer sig med några få steg av 255. **Regeln som skulle bevara bläcket
komprimerade bort dynamiken.**

Nu bär **radien** fördelningen och **opaciteten** mängden. `r_k = R·sqrt(andel·S)`
ger arean proportionell mot andelen, så totalarean är `π R²` oavsett form —
bläcket är bevarat i geometrin i stället för i alfakanalen. Verifierat exakt:
summan av `r²/S` är 1,000000 per djur. Uppmätt radiespann i `liten6` 0,75–1,19
av synvidden mot jämnfördelningens 1,00, alltså ±20 procent i form där 1014 gav
±4 procent i alfa.

`R` är djurets **verkliga synvidd**, skickad per djur i protokoll 8 eftersom
sensingnivån gör den olika mellan individer (7, 8, 10 eller 12 cellbredder). En
halo som inte går att lägga mot terrängen säger bara att djuret ser något.

Kulörerna följer nu behovstrappans nivå: nödlägena i den röda bågen, vardagen i
grönt och blått. 1014 satte `nedkylning` i blått, vilket är semantiskt lockande
men bryter grammatiken — den ligger på nivå 3.

**Kustkontrollen faller, och det avgör frågan.** Ett djur med tre sektorer mot
land och tre mot hav kan inte ha en jämn profil. Uppmätt i `liten6`, 400 tick,
frö 1, med 36,7 procent av tickarna inom två cellbredder från vatten:

```
toppandel    median 0,181     (jämn fördelning = 0,167)
  vid kust   median 0,186
```

Kusten flyttar toppandelen med **en halv procentenhet**. Perceptet reagerar
alltså knappt ens på världens skarpaste kant.

Skärmbilderna visar varför, och det står i HUD:en: `bar=20,1 %` mot
`hav=20,0 %`. **Den bara marken är havet.** Varje landcell är sluten, 873 814
plantor på 52 429 landceller är sjutton per cell, och landet är en jämn matta
ända ut till strandlinjen. Femtioåtta djur kan inte göra hål i en gräsmatta som
växer igen fortare än de betar.

Min tidigare gissning — att synvidden är större än fläckstorleken — var alltså
fel. **Det finns inga fläckar.** Det är B4:s monotona floratillväxt igen, nu med
ett näringstak som finns men som vid `bördighet 4.0` ligger över vad som krävs
för sluten mark överallt.

Följden för 0169 är att frågan inte är hur rörelsekärnan byggs. Den är **om
världen har någon struktur att röra sig mot.** En kärna i en sluten matta ger
diffusion hur väl den än är byggd, och det är billigare att pröva en lägre
bördighet i ett scenario än att bygga kärnan och upptäcka det efteråt.

### Perceptet ritas, och det är nästan platt (1014)

`D` ritar födoperceptet per riktningssektor som kilar kring varje djur.
Opaciteten är sektorns **andel** av profilens summa och inte dess värde, så
bläcket är bevarat: två djur bär alltid lika mycket färg och det enda som
skiljer är hur samlad den är. Ett entoppigt djur får en ljus kil, ett platt får
sex bleka, och en flock blir sex överlagrade moln. Kulören är vinnande anspråk.

Att det är perceptet och inte arbitreringens uttryck följer av 1013.

Profilen produceras i `Agent` med samma dietviktning som `_food_local`, inte
omräknad i `viewframe` — två exemplar av samma uttryck är hur styrningen och
fysiken glider isär. Fältet har inga läsare i simuleringen; bitidentitet
verifierad mot orörd HEAD.

**Och den nya siffran är obekväm.** `toppandel` mäter bästa sektorns andel av
perceptets summa. Uppmätt på 64x64, 300 tick, frö 1:

```
toppandel    p10 0,155   median 0,176   p90 0,197   (jämn fördelning = 0,167)
```

Bästa riktningen bär **17,6 procent mot jämnfördelningens 16,7**. Perceptet är
alltså inte bara flerkantigt utan i praktiken *isotropt* — riktningen bär nästan
ingen information alls. Det är samma sak `tvekan` sa med 97 procent, nu som ett
tal med en teoretisk referens att jämföra mot.

Den troliga orsaken är en skala och inte en bugg: **synvidden är större än
födofältets fläckstorlek.** Djuret medelvärdesbildar över så stor yta att varje
sektor ser samma sak. Det är den rumsliga motsvarigheten till att ticket är
längre än den perceptuella horisonten — samma motsättning, andra axeln — och det
hör till raden om ticklängd, synvidd och fart i kön.

Följden för 0169 är hård: en rörelsekärna byggd på det här perceptet blir nästan
isotrop, alltså diffusion och inte födosök. **Kärnan kan inte rätta det.**
Kvoten mellan synvidd och fläckstorlek måste mätas först, och det är den kvoten
som avgör om en fördelningsrepresentation ger något alls.

Talet ska mätas om i en terrängvärld innan slutsatsen dras: `f6-256` har hav,
sjöar och en näringsgradient på 12x mellan rygg och dal, och där kan fläckigheten
vara verklig.

### Höjdkurvor i viewern (1012)

`K` lägger bruna höjdkurvor ovanpå kartan, med jämn ekvidistans och var femte
som tjockare huvudkurva.

**De ritas ovanpå vattnet och inte under.** Det är avsiktligt och hela poängen:
en kurva som löper ut i en sjö visar vilken nivå sjöytan står på. Över vatten
dämpas linjen till knappt halva styrkan så att vattnet fortfarande läses som
vatten.

Kurvorna är **linjesegment i världskoordinater**, inte färgade celler. Ett
första försök målade celler som låg på en nivågräns, med motiveringen att cellen
är kartans upplösning. Det var fel: höjden är ett *sampel* vid cellcentrum och
inte ett styckvis konstant fält, och med den tolkningen är en kurva mellan
celler både meningsfull och tunnare än en cell.

**Hexgittrets dual är ett triangelnät**, vilket gör interpolationen entydig: tre
inbördes grannar spänner en triangel, inom vilken fältet är linjärt, och
nivåkurvan blir ett rakt segment. Marching squares tvetydiga fall uppstår inte.
Två trianglar per cell täcker planet — (i, öst, sydost) och (i, sydost,
sydväst). Trianglar som wrappar över sömmen hoppas över; ett segment ritat rakt
över världen skulle se ut som ett fel.

Segmenten räknas ur `Grid`s grannmatris och cellcentra, alltså utan att någon
kod vet vad en rad är, och cachas med terrängen. Vid 256x256 blir de 14 036
stycken vid 2,5 meters ekvidistans.

Ekvidistansen väljs ur världens relief så att kartan får ungefär tolv kurvor,
och avrundas till ett tal som får stå på en karta — 0,5, 1, 2, 2,5, 5, 10, 20,
25, 50, 100 eller 200 meter. En kurva var 3,7 meter är ingenting en människa
läser av. Den står i HUD:en, eftersom kurvor utan ekvidistans inte går att läsa,
och `render_frame.py --kurvsteg` sätter den explicit.

**Färgen fick mätas mot underlaget och inte mot papper.** Ett första försök
använde orienteringskartans tryckfärg, 0,55 / 0,33 / 0,13. Den syntes utmärkt i
havet och försvann fullständigt på land — terränglagret är redan brungrönt, och
11,3 procent av landcellerna låg på en kurva utan att en enda av dem gick att
se. Mörk sepia i stället.

**Ekvidistansen bör väljas grövre i det strävare landskapet efter 7021.**
Automatvalet siktar på tolv kurvor, vilket ger 2,5 meter vid 256x256 — och då
blir kurvorna korta virriga fragment som ögat inte läser som linjer. Vid 5 meter
framträder de som kurvor. Talet relief genom tolv sattes före 7021 och bör
sannolikt bli relief genom sex eller åtta.

### Fotoperioden som senare steg (7022)

Modellen har i dag **ingen säsong i ljuset alls**, bara i temperaturen, medan floran redan har ljuskonkurrens via Beer–Lambert. Vid 55 grader är vinterdagen 6,9 timmar och sommardagen 17,1 — en faktor 2,5 i ljustillgång, helt oberoende av temperaturen. Dagslängd och insolation är exakt astronomi ur latituden och kostar ingen kalibrering.

Dagslängd är dessutom en **brusfri kalender**: ett varmt februaridygn lurar inte en organism som räknar timmar. Faunans häckningsfas läser i dag temperaturen, vilket är den svaga signalen; med fotoperiod finns en ärlig, och vilken dagslängd som utlöser häckning blir en trait att evolvera.

**Dygnet kan däremot inte vara en cykel.** `dt` är 14,6 timmar, alltså längre än dygnet, och en dygnsvariation som tidsserie skulle aliasa — samma klass av fel som det CFL-begränsade hydroschemat. Dygnets *amplitud* är en legitim statisk parameter och hör ihop med kalluftsdräneringen, som är ett nattfenomen och skalar med den.

### Öppna frågor efter Steg 7

**Vad ska den akvatiska axeln heta och kosta?** `flood_tolerance` är ett symtomnamn — det beskriver ett utfall, inte en kroppsegenskap — och projektets egen erfarenhet säger att det spelar roll: `structure` blev modellens bästa trait därför att den är en materialegenskap med fem konsumenter. Kandidaterna är rörelseform (drag i vatten ned, drag på land upp, som säl och utter), täthet (fett och luft mot förtätat skelett, den enda med ett *inre* optimum), och värmeledning vid nedsänkning (vatten leder värme tjugofem gånger snabbare än luft, vilket är det verkliga skälet att nedsänkning är farligt för en jämnvarm organism). Beslut krävs innan 7009 byggs.

**`nutrient_loss_frac` gör i praktiken ingenting** sedan urlakningen finns — 11 kg mot 1 081 över 20 000 tick. Den representerar gasformig förlust, alltså något fysiskt skilt, så den togs inte bort. Bör antingen motiveras skriftligt eller nollställas i terrängvärldar.

**Inkörningen är nu omkring 15 000 tick** i en terrängvärld: näringsstocken faller från 3 395 till 2 824 kg medan systemet går från jämnt sådd till urlakad jämvikt. Det påverkar hur långa körningar som krävs innan differentieringsmått betyder något.

**Kausaliteten mellan fukt och biomassa är omvänd i mätningen.** Den torraste fuktkvartilen har högst biomassa, 7,68 kg per cell mot 1,88 till 2,90 i de blötare. Tät växtlighet transpirerar marken torr, så markfukten är ett utfall lika mycket som en drivkraft. Varje framtida mått som använder markfukt som förklarande variabel måste ta hänsyn till det.

**Terränggenereringen kostar 24 s vid 262 144 celler**, seriellt. Engångskostnad som parallelliserar, men vill man ner en storleksordning är modsumman separabel i x och y.

### Världen är för smal för orografi

Tre oberoende mätningar pekar åt samma håll.

Kontinentallutningen måste vara ungefär brusamplitud gånger radantal delat med `lambda_max` för att dominera bruset. Vid 64x256 ger det 2,7, vid 64x128 blir det 1,3 och vid 512x512 endast 0,67. Följden är att den lokala reliefen bara är ±0,25 höjdenheter mot lutningens tre — **kontinenten är en ramp med krusningar, inte ett landskap med berg.** Höjdgradienten i 7005 fick därför mätas mot bandets landmedel i stället för mot havsnivån, eftersom rå höjd lät lutningen äta upp latitudgradienten och invertera klimatet.

Samma sak gör att vattnet inte kan fragmentera landet, och samma sak begränsar hur mycket topografisk struktur ekologin kan få.

En bredare värld är alltså inte bara en skalfråga. Vid 512x512 räcker en fjärdedels lutning, och den lokala reliefen blir dominerande i stället för marginell. Det är förutsättningen både för verklig orografi och för att vatten ska bli geografi.

## Steg 8 — Acceleration

Profilera fasmodellen under blandad realistisk belastning. Numba för sensing, CuPy för fältpass om de dominerar. Rustkärna endast om mätvärden motiverar det.

---

# Del E — Vad som ska mätas

| Steg | Mätpunkt | Målvärde |
|---|---|---|
| 0 | Invariantsvit över 10 000 tick | 0 brott |
| 0 | Fält med två skrivare | 0 |
| 1 | Referenser till rad, kolumn eller `[y, x]` utanför `Grid` | 0 |
| 2 | Filer ändrade vid hexbytet | endast `grid.py` och viewer |
| 3 | Världspass vid 1 000 000 celler | ~10 ms/tick, från 26 |
| 3 | Nollskilda värden i inaktiva celler i glesa fält | 0 |
| 4 | Floran når ett stationärt antal | ja |
| 4 | Stationärt antal vid dubblad `capacity` | oförändrat ±10 % |
| 4 | Överlevnadsskillnad mellan hög och låg `uptake_capacity` | statistiskt skild |
| 4 | Näringsbalans i ledgern | hård invariant vid 1e-6; uppmätt 1e-7 vid 8 000 tick, växer linjärt |
| 4 | Populationsdifferentiering mellan klimatband | mätbar, annars är världen för smal |
| 5 | Kostnad per floraindivid och tick | < 1 µs |
| 5 | 10 000 flora | < 10 ms/tick |
| 5 | `n_cells`-beroende termer i spatialindexet | 0 |
| 5h | Rakhet: nettoförflyttning ÷ bansträcka per livstid | högre än 0,069 och tillståndsberoende |
| 5h | Rakhet vid halverat `dt` | oförändrad |
| 5i | Dödsorsakernas fördelning | oförändrad regim; uppmätt 43/45 mot baslinjens 58/32 |
| 5i | Skadeinflödets termer | kända, inte gissade |
| 6a | Sensing-kostnad för organism med `sense_radius → 0` | 0, och koden aldrig berörd |
| 6a | Spridning i `sense_radius` med kostnad kontra utan | differentierar mot nisch kontra neutral drift |
| 6c | Beteendetraits utan läsare | 0; i dag 3 |
| 6c | Predationsdödsfall per 100 000 tick | > 0; i dag 0 i tre av tre |
| 6c | Spridning i `sociability` med predation kontra utan | differentierar kontra neutral drift |
| 6c | Korskorrelation i födelsetakt mellan latitudband | < 0,3; i dag 0,45–0,67 |
| 6c | Andel av styrvektorn ur MLP:ns fria kanal | följs över tid, inget målvärde |
| 6b | Kapacitetsfält utan läsare | 0 |
| 6b | Kostnad per fauna och tick | mät baseline, tillåt ej regression |
| 7 | Massbevarande i hydro över 10 000 tick | drift < 1e-6 relativt |

Att floran över huvud taget når ett stationärt tillstånd, och att det tillståndet är okänsligt för `capacity`, är den viktigaste enskilda mätningen i planen. Den avgör om ekologin har tagit över från arkitekturen.

**Baseline:** 2,50 ms/tick vid 22 fauna och 149 flora, `size=64`, seed 1, 12 000 tick.

---

## Överlämning — läget i Steg 4

*Skrivet för att tråden ska vara utbytbar. Uppdatera när något av nedanstående ändras.*

### Preliminära värden som behöver kalibreras tillsammans

`WorldParams.nutrient_input = 2.0e-10` sattes efter mätning att det ursprungliga värdet var fyra tiopotenser för generöst. Floran är nu näringsbegränsad — massan är i praktiken platt över 24 000 tick — men näringen ackumulerar fortfarande långsamt, så tillförseln är något högre än omsättningen.

**Floratätheten är för låg för att konkurrensen ska bita.** Uppmätt: 596 individer över 575 celler, som mest 4 i samma cell. De flesta frön landar i tomma celler. Innan differentieringsmätningarna säger något måste floran bli tät nog att faktiskt trängas, och det kräver att `nutrient_input`, spridningstakten och `flora_mortality` justeras i samma svep.

`PopParams.flora_seedling_mort_mult = 20.0` är satt på känsla och inte mätt.

**Titta på `shared_cell_frac` först.** Det är andelen floraindivider som delar cell med någon annan, och den enda siffra som säger om konkurrensen alls biter. Är den nära noll mäter differentieringssiffrorna ingenting, hur länge körningen än pågår.

### Kända gap med känd lösning

**Faunaläckan är stängd.** Kvar står kalibreringen, som den blockerade.

Läckan var två storleksordningar värre än den först beskrivna kadaverfaktorn. Uppmätt före stängningen, 6 000 tick och tolv agenter: assimilerad massa 8,2e-05 kg mot ett netto på +2,175 kg i `Body.step()`. **Kvoten skapad mot assimilerad massa var 26 500×**, och faunan bar 0,182 kg näring mot 1,10e-03 kg i hela resten av systemet. Kadavrets 1,6 gånger högre näringsinnehåll per kilo var en riktig men underordnad term.

Den dominerande mekanismen var att materialet aldrig bokfördes. `growth_E_per_kg = 10 000 J/kg` är ett medvetet val och inget dimensionsfel — byggkostnaden är syntesarbetet, inte den lagrade energin, precis som kommentaren vid `gestation_E_per_kg` säger. Men utan ett materialkrav byggde tillväxten vävnad ur enbart det arbetet, och `growth_rate_per_s = 0,008` mot `eat_rate = 1e-4` lät massan skapas åttio gånger snabbare än den maximalt kunde ätas.

Vad som gjordes:

- **Assimilationen på ett ställe.** `phenotype.assimilated_fraction(struktur, dietverkningsgrad)` är den enda definitionen, och den verkar på massan: `(1 − struktur) × matsmältning × diet`. `_perform_feeding()` avgör upptaget och exkreterar resten; `Body.step()` får den upptagna massan färdig. Dietverkningsgraden är därmed inte längre en separat multiplikator på energin — det var hålet som lät 38 % av en generalists föda bli varken kropp eller exkrement. Energimängden är oförändrad, exkretionen ökar.
- **Materialet är 1:1.** Tillväxt och gestation drar ett kilo reservmassa per byggt kilo vävnad, och syntesarbetet ovanpå. De två är termer, inte alternativ. Byggkostnadens kalibrering är därmed orörd; det är materialkravet som tillkommit.
- **Förbränningen utsöndrar.** `take_energy()` bokför den brända massans näring; kolet lämnar modellen som koldioxid. `take_energy(..., burn=False)` används när massan i stället överförs till en avkomma. Vid syntes utsöndras skillnaden mellan reservens labila näringsinnehåll och vävnadens, eftersom strukturmaterial binder mindre per kilo.
- **Katabolismen följer strukturen.** `Body._catabolize()` mobiliserar bara den labila fraktionen och exkreterar resten. Vid `s = 0,25` ger det samma energiutbyte som konstanten `E_body_J_per_kg`, vilket inte är en slump: 7,0e6 ≈ 9,302e6 · (1 − 0,25). Utbytet följer nu individens egen sammansättning.
- **Kadavret.** `M + reserv + eventuellt foster`, med massviktad strukturandel. Divisionen med `(1 − struktur)` är borta — det var den som skalade upp reserven till kadaverekvivalenter.
- **`Body` bokför, passet placerar.** Kroppen har ingen världsreferens och har inte fått en. Den ackumulerar `out_excreta_kg`, `out_excreta_struct_kg` och `out_nutrient_kg`, som `_flush_body_outputs()` tömmer till rätt cell efter body-passet, vid död och efter födsel.

**Uppmätt efter stängningen.** Näringsbalansen sluter sig till 1,4e-08 till 2,3e-07 relativt över 8 000 tick i seed 1, 2 och 3; energiledgern har 0 av 72 000 steg utanför tolerans med `max_rel` 6,4e-16. Faunan går från tolv till nio individer och stabiliseras där, floran stiger från 128 till omkring 150. `python run_headless.py --ticks 12000 --check-every 500` kör grönt.

**Kvarvarande gap i just den här delen:**

- Toleransen i `check_nutrient_balance()` är 1e-6 relativt, inte planens 1e-9. `detritus` och `detritus_structure` flyttades till float64 i samma patch, men **det var inte golvet** — driften låg kvar på ~1e-7. Bisektion per pass lokaliserar restposten till `_growth_system_flora` (systematiskt +1,1e-11 per tick) och `_dispersal_system_flora` (enstaka händelser kring 8e-9). Ackumulationen är linjär i tid: ~2,4e-12 absolut per tick, alltså omkring 1e-6 relativt vid 10⁵ tick. **Det betyder att långa körningar kan slå i toleransen.** Rätt plats att åtgärda är Steg 5, där båda passen ändå skrivs om som vektoriserade arraypass och aritmetiken byter form. Ett försök att korrigera float32-avrundningen i skrivningen till store:n gjorde driften konsekvent sämre och är återställt.
- Överskott över `E_cap` exkreteras i stället för att begränsa intaget vid källan. Biologiskt sämre, men födosöket är faunans mest kalibrerade beteende och ska inte röras i samma svep. Flyttas när kalibreringen är stabil.
- `anabolism_eff = 0,70` är fortsatt död kod. Materialutbytet vid syntes är 1,0. Att aktivera den nu lägger en broms till på en fauna som redan har smal marginal; den kan införas när svältmarginalen är mätt.

### Massaskalan — designfel, rättat

Svepet över täthet och näringstillförsel hittade något annat än det letade efter. Uppmätt vid den gamla skalan: **konsumentbiomassan var 138 gånger primärproduktionen** — 6,68 kg fauna mot 0,048 kg flora, med flora på 0,86 % av cellerna. Förhållandet är omvänt mot varje verklig ekologi, och ingen kalibrering av täthet eller näringstillförsel rättar en inversion i den storleksordningen. Hundrafaldigad `nutrient_input` flyttade floran från 0,048 till 0,075 kg: floran var inte näringsbegränsad utan begränsad av sin egen massaskala.

`B_K` var 5e-4, vilket gjorde en vuxen planta till en halv gram mot faunans kilo. Den är nu 5e-2, och florans sådd är massastyrd i stället för antalsstyrd: `PopParams.flora_init_mass_ratio = 10.0` sår tills floran väger tio gånger faunans initiala massa. Antalet faller ut ur skalan i stället för att sättas separat, och utgångsläget förblir invariant när `B_K` eller `init_pop` ändras. `uptake_rate_max` uttrycks relativt `B_K` — ett absolut tak hade blivit hundrafalt hårdare bundet vid höjningen.

Utfall vid 64×256: 2 150 floraindivider, 73,5 kg flora mot 7,36 kg fauna, stabilt över 3 000 tick. **Dödsfallen går till noll** — svälttrycket är borta.

**Två latenta fel blev synliga först vid rätt skala**, båda i näringsbokföringen:

- `_growth_system_flora` drog näring *före* att massan kapades mot vuxenmassan. Det som trunkerades var redan taget ur cellen. Felet var proportionellt mot hur nära vuxenmassan individerna låg, och vid den gamla skalan kom de aldrig dit.
- `_dispersal_system_flora` flyttade massa från moder till frö utan att avräkna att fröet ärver *muterad* struktur. Ett kilo seg vävnad binder en bråkdel av vad ett kilo labil gör, så näring skapades eller förstördes vid varje spridning, proportionellt mot spridningsaktiviteten.

Dessutom avrundas florans massa nu alltid nedåt vid skrivningen till store:n. Rundar den uppåt binder massan mer näring än som betalats, och cellen är ofta redan tömd av just det upptaget så skulden inte går att driva in; nedåt är felet i stället alltid ett överskott som kan återföras.

Näringsdriften faller därmed från 2,7e-06 till 4,9e-09 relativt mätt per pass. Restposten ligger nu i fauna­passen och är omkring 2e-11 per tick.

**Kostnaden var prestanda.** 34 ms/tick vid 2 200 flora mot 5,5 ms vid 150. Det var Steg 5:s argument i konkret form, och Steg 5 har sedan tagit ner samma punkt till 6,7 ms.

### Tidsskalan omskalad till månader — se `docs/metabolismen.md`

Modellens tidsenhet var sekunder, vilket gav en livstidsomsättning på 2,4e-04 kroppsinnehåll mot verkliga 30–100. Ämnesomsättningen var komprimerad nio gånger och livslängden tvåhundratusen; följden var att det tog 568 livstider att bygga sin egen kropp, och att ett rovdjur hann konsumera en procent av vad det dödade.

Enheten är nu månader. `k_basal = 9,0e6` är Kleiber uttryckt i den, ett tick är 14,4 timmar, `year_len = 12` ger fyra vintrar per liv. Eftersom omsättningen beror på massan som M⁻⁰·²⁵ väljer tidsenheten också kroppsmasseskalan — månader ger djur på ett par kilo.

Utfallet över serien 0049–0052, seed 1:

```
                         median livslängd   max pop   födslar
utgångsläge                     0,7 mån        12        0
omskalning (0049)               0,3            12        0
biologiska invarianter (0050)   9,9            12        2
evolverbar reserv (0051)       13,2            12        3
kalibrering (0052)             61,6            29       32
```

**Populationen växer och reproducerar sig för första gången.** Den kollapsar fortfarande vid 101 månader, men beteendet ser ut som boom-bust: beståndet växer till 29, betar ner födobasen och faller. Det är ekologi utan reglering, inte en trasig mekanism. Nästa fråga är vad som ska dämpa svängningen, och där finns kandidater i modellen som ännu inte fått verka — framför allt att `sense_radius` och rörelse gör betningen rumsligt ojämn så att fläckar hinner återhämta sig. Det hör till Steg 6a.

`docs/metabolismen.md` beskriver hela metabolismen, de tre valutorna och deras olika lagar, samt de sex fällor som kostade mätbar tid under omskalningen.

Kvar på listan: den newtonska rörelseintegrationen är numeriskt brus vid femton timmars tick — relaxationen mot terminalhastighet är sekunder — och bör förenklas till kvasistatisk form.

### Näringens ekonomi — granskad, se `docs/arkiv/naringens-ekonomi.md`

`flora_init_mass_ratio = 10.0` visade sig inte vara en ekologisk kvot utan systemets bärkraft. `nutrient_init = 0`, så den sådda biomassan **är** hela näringsbudgeten — extern tillförsel över en 400-sekunderskörning är 0,13 % av stocken. Fördubblad sådd ger fördubblad stående gröda, och kausaliteten går fel väg: primärproduktionen härleds ur faunans massa.

Den större felkalibreringen sitter dock i `nutrient_loss_frac = 0.10`, som säger att en näringsatom klarar tio varv genom levande vävnad innan den försvinner. I verkligheten är talet hundratals till tusentals. Uppmätt vid 12 fauna:

```
loss_frac = 0,100    tillfört 0,0118 kg/h   förlorat 0,1244 kg/h   netto -0,1126 kg/h
loss_frac = 0,002    tillfört 0,0118 kg/h   förlorat 0,0028 kg/h   netto +0,0090 kg/h
```

Vid 0,100 dräneras världen med tidskonstant kring elva simulerade timmar, vilket är precis horisonten för långkörningar. Vid 0,002 ackumulerar den.

Designskissen lägger fyra påståenden som var för sig går att motivera utan att fittas mot en önskad populationsstorlek: källan är en takt per cell och inte en stock, stocken sås och representerar prebiotisk ackumulation, den interna cirkulationen är nästan förlustfri, och sänkan är rumslig — begravning vid havsranden när hydron finns, inte en tiondels skatt på varje nedbrytning överallt.

Den visar också varför lokaliteten i upptag, exkretion och kadaverdeponering är bärande och inte bara en prestandaprincip: vatten flyttar näring strikt utför, och den biotiska kedjan är det enda som flyttar den uppför.

**Att göra i Steg 4:s kalibrering:**

- `nutrient_loss_frac` till storleksordningen 10⁻³.
- `nutrient_input` blir ett per-cell-fält i stället för en skalär, så punktkällor blir möjliga.
- Näringsbudgeten sätts explicit; flora sås ur budgeten och fauna ur floran, i stället för tvärtom.

### Födsloproblemet — orsakskedjan kartlagd

Uppmätt vid 100 agenter, 8 000 tick: 45 påbörjade gestationer, 0 födslar, 44 slutade med att bäraren dog. Samtliga dödsfall i körningen var dräktiga. De dog inte av svält i vanlig mening utan vid `D_max`: median D = 0,998 med massan på 0,858 kg, långt över `M_min` = 0,07, och reserven på noll.

Kedjan visade sig ligga tre led före gestationen.

**1. Djuren åt sopor.** `_perform_feeding` anropade `consume_food` med `prefer_detritus=True`, hårdkodat. Uppmätt gick 98,1 % av intaget till detritus vid härledd strukturandel 0,958, som assimileras till 1,2 %, medan levande flora gav 17,2 %. Total assimilation 1,5 %. Det var rimligt när detritus betydde kadaver, men sedan floran fick mortalitet och exkretionen koncentrerar strukturmaterial består poolen av nästan osmältbar förna — och slingan förstärker sig själv, eftersom det de äter blir det de exkreterar.

  **Åtgärdat:** födovalet maximerar värde i stället för att följa en fast preferens. Värdet är `assimilated_fraction(struktur, verkningsgrad) × E_labile`, alltså joule per ingesterat kilo för just det djuret och det substratet — talet fanns redan, det som saknades var att någon läste det före valet. Den bästa födan tas först och den näst bästa rörs bara med det som återstår. Assimilationen gick från 1,5 % till 15,8 % och överskottet från −1,2e-06 till +6,8e-06 kg/s.

  Preferensen behöver därmed inte lagras. `diet` är bara en avvägning mellan verkningsgrader, och beteendet härleds. Den styrde tidigare verkningsgraden men inte valet, så en herbivor med `herb_eff = 1,0` åt ändå detritus där hennes `scav_eff` var noll — traiten kunde straffa men aldrig löna sig. Nu är den en levande axel:

  ```
  diet-kvartil   andel detritus   assimilation
   0,03–0,27          0,1 %          24,1 %
   0,27–0,48          0,4 %          19,0 %
   0,48–0,74         16,6 %          13,9 %
   0,74–0,98         74,2 %           7,9 %
  ```

  **Men asätarnischen är inte livskraftig, och orsaken är poolningen.** En ren asätare får 0,087 ur detritus vid strukturandel 0,80 medan en ren betare får 0,258 ur flora vid 0,57. Verkliga asätare lever på kadaver, som är strukturfattiga och rika — men kadaver hälls i samma `detritus`-fält som förna och exkrement, och strukturandelen massviktas. Ett kadaver vid 0,25 som landar i en cell med ett kilo förna vid 0,83 blir 0,80. Asätaren ser aldrig ett rikt kadaver.

  Det är en representationsfråga, inte en substratfråga: kadaver och förna behöver hållas isär, antingen som skilda pooler eller genom att inte massvikta strukturen. Tas som eget beslut.

**2. Tillväxtdrivet går i futil cykel. Återstår.** Ledgern per djur och sekund: intag 100 J, obligatoriska dräneringar 33 J, men `E_material` 2 694 J och `E_from_M` 1 670 J. Tillväxten begär alltså tjugosju gånger mer material än födan ger och finansierar det med katabolism av den egna kroppen. Materialet återvänder som kroppsmassa, så nettomassan ändras knappt — men varje varv kostar 32 % i katabolismens utbyte och lägger på skada via `k_cat_dmg`.

  Orsaken är att `out_growth` behandlas som en obligatorisk dränering i `Body.step()`, så när reserven inte räcker täcker katabolismen även tillväxten. Tillväxten skapar då själv det underskott den finansieras ur. Rätt regel är att tillväxt bara får ta av det som återstår när de obligatoriska dräneringarna är betalda, och aldrig utlösa katabolism.

**3. Gestationstakten är fortfarande fyrtio gånger intaget.** `gestation_growth_kg_per_s = 0,004` mot `eat_rate = 1e-4`. Reservtaket på 3,2 % av kroppsmassan töms på sju sekunder, varefter modern kataboliserar sig själv. Takten kalibrerades när fostermassa kostade 10 kJ/kg och inget material.

  Den ska bli en evolverbar axel, men intervallet går inte att sätta förrän punkt 2 är åtgärdad — vilket överskott som helst äts upp av den futila cykeln. Storleken hjälper inte heller: andelen av fostret som kan ätas in under gestationen är 2,5 % oavsett `child_M`, eftersom det är takten och inte massan som är fel.

**Ordning:** tillväxtcykeln först, sedan mät om budgeten, och sätt gestationsintervallet mot ett verkligt överskott.

### Vad kalibreringen ska sikta på

Efter stängningen stannar faunan på nio individer i seed 1. Det talet är **inte** ett flödesjämviktstal. Uppmätt över 12 000 tick: tolv unika individer totalt, alltså enbart den warm-startade kohorten, tre dödsfall och **noll födslar**. De nio är samma nio.

Efter att massaskalan rättats är svälttrycket borta — noll dödsfall över 4 000 tick — men födslarna är fortfarande noll, och nu av en enda anledning. Fysiologin är inte grinden: `reproduktion.py` visar att **67 % av alla agenttick är reproduktionsklara**. Av dem faller 91 % på att agenten inte har någon giltig sensingträff alls — den ser ingen — och ytterligare 3 % på att den den ser ligger utanför `mating_radius`. Det är mötesfrekvensen som binder, inte energin.

Bekräftat genom täthet, seed 1:

```
värld      agenter   täthet/1000 celler   ser ingen   utanför radie   parningar
64×256          12                 0,67       91,2 %           3,3 %      2/4000 tick
64×64           12                 1,95       90,8 %           8,8 %      4/4000 tick
64×64           60                 9,03       57,5 %          16,0 %     25/2000 tick
```

Parningsfrekvensen stiger ungefär tjugofemfaldigt med fjortonfaldig täthet, och andelen som inte ser någon faller från 91 till 58 %. Vid den högsta tätheten binder däremot födan i stället — faunan går från 60 till 37 på 2 000 tick.

Det ger ordningen: **hitta först den täthet där mötesfrekvensen räcker, och kalibrera födobasen mot den tätheten.** Med `nutrient_loss_frac` korrigerad bär världen omkring trettio djur mot dagens tolv, och de hundra som mötesfrekvensen kräver ligger ungefär fyra till fem gånger dagens tillförsel bort — mot åttio gånger räknat med det gamla läckaget. Se `docs/arkiv/naringens-ekonomi.md`. Att skruva på `nutrient_input` och floras produktivitet vid 0,67 agenter per 1000 celler mäter något som ändå inte reproducerar sig. Kandidatreglagen är `init_pop` mot världsstorlek, `mating_radius` och `sense_radius` — och den sista hör till Steg 6a, vilket är ett argument för att ta 6a före den ekologiska finjusteringen.

Med rätt massaskala står alltså Allee-effekten kvar ensam som blockerare: agenterna är mätta, reproduktionsklara och hittar inte varandra. Det gör `sense_radius` till nästa verkliga reglage, alltså Steg 6a.

Anmärkning: mötesproblemet är inte skapat av näringsstängningen. Före den fanns också bara enstaka födslar; skillnaden är att faunan då bar sig själv på manufakturerad massa och därför inte behövde reproducera sig för att synas som stabil.

**Följa en körning:** `run_headless.py --pop-log pop.jsonl --world-log world.jsonl` skriver samma loggar som `run_population.py`, utan pygame. `live_pop_plot.py` ritar faunans demografi och kroppstillstånd, `live_world_plot.py` floran och näringskretsloppet. Båda tar `--save FIL` för en stillbild utan GUI, vilket är vägen som fungerar över ssh. Vid långa körningar på fjärrmaskin kan loggen strömmas till den lokala maskinen och plottas där — plottrarna tail:ar filen och märker ingen skillnad.

**Verktyg:** `run_headless.py --stats` ger allt detta i en körning — bestånd, massakvot flora mot fauna, omsättning i unika individer, var reproduktionen fastnar uppdelat på ser-ingen mot utanför-radie, näringsbalansens termer och takt. `--seeds 1,2,3` för spridning mellan körningar, `--size` och `--init_pop` för täthetssvep, `--flora-ratio` för att skala primärproduktionen. `measure_leak.py` finns kvar för faunans massaflöden och energiledgern, som ligger utanför det `--stats` visar.

**Kroppen har tre fraktioner, inte två.** `structure` beskriver *sammansättningen* och avgör näringsinnehåll och kadavrets egenskaper. `E_cap` beskriver hur mycket som är *fritt mobiliserbart*, och tillåter en reserv på 3,2 % av kroppsmassan. Kvoten mot den labila fraktionen på 75 % är 23 gånger, och båda är riktiga: strukturell vävnad mobiliseras aldrig, funktionell vävnad bara vid svält, reserven fritt. Den nuvarande tvåstegskatabolismen — först energilagren, sedan kroppsmassa ner till `M_min` — motsvarar reserv först och funktionell vävnad sedan, och är alltså biologiskt riktig snarare än godtycklig.

**Strukturratchen.** Exkretion driver detritusens strukturandel uppåt, eftersom det labila tas ut och det sega passerar. Riktningen är korrekt — gammalt material *är* ligninrikt — men den dämpas bara av färsk förna från floramortaliteten. Håll ett öga på `detritus_structure` när mortaliteten kalibreras.

**Ljuskonkurrens.** `structure` saknar sin främsta verkliga fördel: höjd. Designen är utredd och nedskriven i `docs/arkiv/substratets-struktur.md` med referens, men medvetet inte byggd — två begränsande resurser samtidigt gör kalibreringen oattribuerbar. Bygg den först om näringskonkurrensen ensam visar sig inte differentiera `structure`.

**Diffusionen är Steg 8:s tydligaste mål.** 0,77 ms vid 16 384 celler, 61 ms vid en miljon. `nutrient` är tätt dynamiskt och har inget glest stöd, så kostnaden är oundviklig utan acceleration.

### Beslut fattade under vägen som inte syns i koden

- `digestibility` utgår ur manifestets floraloci. Ingen organism vinner på att vara lättare att äta, så axeln kollapsar. Ersatt av `structure`.
- Kategorin växt kontra kadaver finns kvar i *anskaffningen* men inte i energiomvandlingen. Skillnaden i energitäthet faller ut ur strukturandelen.
- Kriteriet för Steg 4 är näringsbalans, inte massbalans. Total massa kan aldrig sluta sig: flora bygger ur luft, fauna växer ur en energibudget.
- Varje ny trait ska ha motverkande konsekvenser. En trait med en enda konsekvens är ett reglage, inte en anpassning.
- `uptake_capacity` har eget locus i stället för att härledas ur autotrofin. Autotrofin initieras högt för att göra flora till flora, vilket lämnade upptaget klustrat i övre änden med 18 % av sitt intervall utnyttjat. Att vara växt och att vara effektiv på upptag är olika egenskaper. Genomet är därmed 34 loci mot manifestets avsedda 8–16 — avvikelsen är medveten och bör antingen accepteras skriftligt eller åtgärdas genom att skära någon annanstans.

---

## Om ordningen ändå ska vara en annan

Vill man hålla fast vid hydro tidigt är det försvarbart — men gör Steg 4:s floradödlighet och konkurrens ändå först, som ett minimalt ingrepp. Utan dem mäter man hydro i en värld där floran växer obehindrat.

Vill man skjuta hex till efter ekologin är också det försvarbart, men räkna då med att kalibrera diffusion, spridning och celltäthet två gånger.

Det som däremot inte bör flyttas är Steg 1. Cellindexerade fält är den enda ändringen i planen som blir strikt dyrare för varje pass som byggs innan den är gjord.
