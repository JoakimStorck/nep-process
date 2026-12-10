# Växterna: livscykel, resurser och egenskaper

*Reviderad 25 september 2026. **Det här dokumentet är den gällande sanningen
om floran:** kroppen, tickens livscykel, resurserna (näring, ljus, vatten),
allokeringen, fortplantningen, spridningen, etableringen, sådden och de
ärftliga egenskaperna. Där ett annat dokument säger något annat gäller det
här. Markens och vattnets fysik — markvatten, vittring, urlakning, förnans
nedbrytning — ägs av `docs/geologin-och-vattnet.md` och upprepas inte här;
betningen sedd från djuret ägs av faunans dokument.*

*Varje avsnitt bär sin status:*

- **Byggt** — koden som den är på HEAD, med fil och parameter.
- **Mätt** — uppmätt utfall, med körning och commit eller patch.
- **Beslutat** — låst inriktning som inte öppnas under implementationen.
- **Förslag** — ännu inte beslutat; användaren avgör form och konstanter.
- **Falsifierat** — prövat och förkastat; ska inte prövas om.

*Ersätter: den ursprungliga designskissen med samma filnamn (juli 2026,
underlag för Steg 4b), `docs/arkiv/substratets-struktur.md` (juli 2026),
`docs/arkiv/statusanalys-vaxtcykeln.md` (juli 2026, efter 0067) och växtdelen av
`docs/arkiv/sammansattning-och-vatten.md` (september 2026). Skissen finns i
git-historiken, de två andra i `docs/arkiv/`; det som fortfarande gäller står
här.*

---

## 1. Principerna — *Beslutat*

1. **Inkomst skild från allokering.** Vad plantan tjänar bestäms av dess
   rotarea, bladarea och den lokala tillgången, inte av vad den vill bygga.
   Inkomsten går till förråd; förråden fördelas på kropp och frön.
2. **Arean är massan.** Rot- och bladarea härleds varje tick ur aktuell
   kropp, lagras inte och bokförs inte. En betad planta tappar mark; ett frö
   gör anspråk på nästan ingenting.
3. **`B_K = 11` kg är florans massaskala** (`WorldParams.B_K`): massan hos en
   planta vars rotsystem täcker en cell vid standardsammansättningen.
   Vuxenmassan är 0,25–4 gånger den.
4. **Livslängden härleds ur strukturandelen**, inte ur ett eget locus. Ett fritt
   livslängdslocus låter selektionen välja långt liv utan att betala i långsam
   tillväxt.
5. **En egenskap med en enda konsekvens är ett reglage, inte en anpassning.**
   Varje ny trait prövas mot frågan: kan olika selektionstryck dra den åt
   båda håll? Och: **en axel behöver något att svara på, inte bara en
   kostnad** — rot–skott och apparatandelen låg döda med fullt rimliga
   avvägningar tills det de svarar på blev verkligt (0059, 0065).
6. **En axel `s` för sammansättningen.** Strukturandelen är den bärande,
   icke omsättbara andelen av torrsubstansen i båda riken. Ligninet härleds ur
   `s`; ingen ny axel (beslut 19 september).
7. **Tal som kan sterilisera en population ska vara loci, inte konstanter.**
   En linje som inte reproducerar sig försvinner; en konstant gör hela floran
   steril (w1, 0059).
8. **Näringen definieras som kväve; kväve och fosfor delas inte** förrän en
   fråga kräver det (beslut 19 september, se `docs/geologin-och-vattnet.md`
   7.4 för vad det kostar vittringen).

---

## 2. Kroppen — *Byggt*

Floran lever i `OrganismStore` med `kind == 1`. All massa är torrsubstans i
kg. Per planta:

```
fält                   enhet        ägare / skrivare
mass                   kg, float32  tillväxtpasset, betningen
flora_root_mass        kg           tillväxtpasset (rot ⊂ mass; skott = mass − rot)
flora_reserve          kg näring    tillväxtpasset; återförs till cellen vid död
flora_repro_pool       kg näring    tillväxtpasset → spridningen
flora_carbon_pool      kg vävnad    tillväxtpasset → spridningen; har tak
flora_dod              kg           tillväxtpasset; stående döda, utanför mass (0361)
flora_dod_struktur     kg           tillväxtpasset; de dödas strukturmassa
flora_dod_n            kg näring    tillväxtpasset; de dödas kväve
flora_lifespan         månader      räknas en gång vid födseln (0209)
härledda ur traits     —            _init_flora_slot, fasta under livet
energy                 J            härledd diagnostik, inte tillstånd
```

**Sammansättningen.** Strukturandelen `s` delar vävnaden i labilt och
strukturellt (`phenotype.py`):

```
näring per kg        (1−s)/30 + s/500          C:N ~30 i blad, ~500 i ved
lignin               0,35 · s²                  0,1 % vid s=0,05, 25 % vid 0,85
jäsbar fiber         s − lignin
förnafall per mån    0,083·(1−s) + 0,0083·s     uppehållstid 12 resp. 120 mån
livslängd, mån       6 · 40^s                   7 mån vid s=0,05, 138 vid 0,85
```

Lignin och fiber läses av faunans matsmältning (0217), inte av floran själv.
Seg vävnad är alltså billig i näring, långlivad och omsätts långsamt, men bär
mindre blad och rot per kilo (avsnitt 3.3) och är sämre föda.

**Platsen i cellen** (*Byggt* 0416–0417, 0498). Plantan har en cell och en
plats i den, `store.pos_x`/`pos_y`. Platsen skrivs bara vid födseln, och
varje planta står likformigt över cellens sexhörning, ur sitt id
(`grid_karnor.plantans_plats`, 0416). Cellen är paketets där fröet landade
(avsnitt 4). Spridningen utgår från moderns plats, så frön sprids inte från
cellernas mittpunkter.

Plantan flyttar sig aldrig, och platsen ligger alltid i den egna cellen
(invarianten `check_cell_idx`; ett frö på en cellgräns som float32 för
över dras mot mitten). Floran själv läser inte platsen utöver spridningen:
ljuset, vattnet, näringen och rotarean räknas per cell (3.3, och 10.12 om
vad en plats skulle kunna bära). Bilden ritar plantan på platsen. Före 0416
var platsen bildens konvention, en skiva som nådde in i grannens cell.

---

## 3. Tickens livscykel — *Byggt*

**Två pass sedan 0385** (`docs/varldens-skala.md` 2.3), var och ett i sin
takt, båda en vecka som förval:

- **Tillväxtpasset** (`flora_takt_dygn` = 7): förnafall och rotens återgång
  (3.1), kolskulden (3.8), död (3.2), allokeringen ur kolförrådet (3.5) och
  tillväxt (3.8). Därefter spridningen (4).
- **Inkomstpasset** (`flora_inkomst_takt_dygn` = 7): anspråk (3.3), näringens
  inkomst (3.4) och dess delning (3.5), ljus (3.6), vatten (3.7) och
  underhållsrespirationen, med nettot till kolförrådet. Det ändrar ingen
  vävnad, så spatialindexet står still mellan tillväxtpassen. Det går efter
  tillväxtpasset samma dygn. Floran räknas alltså inte oftare än före
  delningen (användaren 5 december); inkomsten i dygnstakt (1) är ett val
  för milstolparna.

`Population._tillvaxt_flora_numpy` och `_inkomst_flora_numpy` **äger
semantiken**; `flora_growth.tillvaxt_kernel` och `inkomst_kernel` (numba, standard
via `PopParams.flora_growth_backend`) ger samma utfall med dokumenterad
avvikelse kring 1e-16 per element. Ändras ett pass ändras båda vägarna.
Före 0385 gick allt i ett pass i veckotakt, och fotosyntat som inte byggdes
in samma pass gick förlorat. Ordningen inom passen:

### 3.1 Förnafall och rotens återgång

Plantan fäller `rate(s) · dt · m` till cellens förna, proportionellt ur rot och
skott. En planta med mer rot än sin egen `flora_root_alloc` (typiskt efter
betning) fäller överskottet med högst `flora_root_dieback = 0,1` per månad
(0124). Massan avrundas nedåt till float32 och det faktiskt fällda är det
som deponeras, så näringen stämmer exakt.

**Stående döda (0361).** Skottets del av förnafallet faller inte till
förnan. Den står kvar på plantan som döda blad och strån, i en egen pool
utanför `mass`, och faller till förnan med andelen `flora_dod_fall = 0,1`
per månad. Det ger en uppehållstid på tio månader. Värdet är en
**konvention**, inte förankrad i en källa; storleksordningen ska prövas mot
mätningar av stående dött i gräsmark.
- **Sammansättningen:** skottets fall `x` har strukturmassan `s · x + D`,
  eftersom bladunderskottet D (betade blad) följde med, och kvävet
  `x · nc(s_x) − återtaget`. Kvävet som återtas ur bladen (0291) går som förut
  till reserven.
- **Det andra:** roten och rotens återgång går till förnan som förut,
  tillsammans med det som faller av de döda. Kvävet i förnan och poolen är
  tillsammans detsamma som när allt gick till förnan, eftersom nc är linjär
  i s.
- **När plantan dör** faller hela poolen till förnan.
- **Det de döda inte gör än:** de skuggar inte, de äts inte, och de väger
  inte i anspråket. De är förnafall som väntar, och bilden ritar dem som
  bruna skott (`docs/bilden.md` 9.12).

Numpy-vägen och skalet kring kärnan delar uttrycket
(`Population._forna_och_staende_dod`). Skottets del räknas i skalet ur
massan före kärnan, med samma uttryck som numpy-vägen. `--verify-flora-growth`
ger högst 4e-16 relativt i poolens kväve.

**Mätt** i `oppen6` under fem år mot HEAD (`runs/c1/dod_prov.py`):
- utan fauna är den levande floran oförändrad: plantor, massa och blad är
  lika till sista siffran;
- förnan är 2,4 % mindre och den fria näringen 0,2 % lägre;
- de stående döda planar ut på 8 700 kg mot 9 300 kg levande blad. De är
  28 % av det stående skottet i median, och i medel över cellerna 0,34–0,40
  av den levande skottmassan, med toppen i månad 6–7, i slutet av den torra
  årstiden;
- med fauna ger slumpen ±1 % i floran;
- en plantas största skott delat med dess minsta under ett år är 1,35 i
  median för det levande skottet och 1,26 för levande plus döda
  (`runs/c1/arstid3.py`). Det mesta av pendlingen är alltså plantor som
  verkligen växer och krymper.

### 3.2 Död

- **Ålder:** hazard `dt / flora_lifespan` per tick.
- **Svält:** massan under `max(flora_min_mass_frac · B_K, 0,5 · fröets massa)`
  (`1e-4 · B_K`, `flora_seedling_floor`). Den som inte växer snabbare än sitt
  förnafall krymper dit. Groddplanterisken är emergent, inte påslagen.

Kroppen går till förna; reserv och reproduktionspool återförs som löst näring
till cellen **före** anspråksberäkningen, så grannarna kan ta upp den samma
tick.

### 3.3 Anspråk: rotarean

*Ursprung (användaren 5 december):* regeln är en heuristik från florans
första bygge, inte en vetenskapligt förankrad konkurrensmodell. Den skulle
begränsa hur många plantor som får plats i en cell och frigöra utrymme när
en planta dör. Den antar dessutom att rotarean lägger sig kant i kant utan
överlapp tills cellen är full, vilket är ett antagande om plantornas
läge; se 10.12 för vad platserna (0417) gör möjligt. Delningen är
storlekssymmetrisk, lika per rotarea, och det har stöd i fält (10.12,
8 december). Det som saknar stöd är formen och kant-i-kant-antagandet.
Kant i kant ersätts av medelfältet i varje lager (10.12, beslut 10).
Sedan 0552 delas näringen efter rotlängden (3.4; beslut 11 och 14), och
anspråken nedan bär inte längre någon näring. De står kvar som marken
bilden ritar som upptagen, och invarianten prövar dem.

```
A_rot = SRA · rot · (1 − s) / B_K               SRA = root_area_per_kg = 6,7
andel = min(A, 1) / max(1, Σ A i cellen)
```

Överskjutande area (`A > 1`) sprids jämnt över de sex grannarna; med
vuxenmassan högst `4 · B_K` räcker en ring. Under `ΣA = 1` finns obesatt mark
och outnyttjad näring; över den späds alla lika. Samexistens är normalfallet.
Fördelningen sparas i `store.set_flora_claims` och får inte härledas på nytt
någon annanstans.

### 3.4 Inkomst: näring — *Byggt i 0552*

Beslut 14 (10.12). Plantan har en post per cell där den har rötter, ur
förra utdragets rötter i sidled (0540); en planta som inte var med där
har alla sina rötter i den egna cellen. Per post och pass:

```
L_v       = Σ finrotslängd i cellen / (cellens yta · rotzonens djup)
R₁        = (π L_v)^−½,  ρ = R₁/R₀            R₀ längdvägd rotradie
k         = D / (R₀² Θβ G(ρ,0))                D = 0,1 cm²/d, Θβ = 0,3
diffusion = l/Σl · (1 − e^(−k Δt)) · pool
massflöde = vatten postens rötter tagit sedan utdraget / markvattnet · pool
tillgång  = Σ över posterna (diffusion + massflöde)
behov     = (vuxenmassa − m) · näring_per_kg(s) − reserv
upptag    = min(grind(T) · tillgång, behov)
grind(T)  = exp(−½ ((T − T_opt)/T_bredd)²)
```

- G(ρ,0) är de Willigen & van Noordwijk 1987 ekv. 9.19, och k är deras
  nollsänkas tidskonstant (ekv. 12.8; `jordar.nollsankans_takt`).
- Markvattnet är `soil_water` plus vattnet under vissningsgränsen i
  rotzonen (`jordar.vatten_under_vissning_mm`).
- Vattnet per post skriver markpasset i `world.rot_wp` (Fisher m.fl.
  2010 ekv. 2a).
- Blir cellens andelar tillsammans över 1 skalas de ned, så att poolen
  aldrig överdras.
- Upptaget dras ur cellerna i proportion till posternas tillgång.
- Båda vägarna räknar näringen med samma funktion
  (`Population._naringens_upptag`), och kärnan får upptaget färdigt.

Temperaturgrinden verkar **bara på upptaget**, inte på ljuset. Den står
kvar från rotareans tak och är en heuristik: diffusionen och massflödet
har ingen temperatur i sig.

### 3.5 Allokering

`alloc = repro_alloc · repro_capacity`. Andelen `alloc` av upptaget går till
`flora_repro_pool`, resten till reserven, i inkomstpasset.

**Kolförrådet (0385).** Kolinkomsten `A` (3.7) går i inkomstpasset till
plantans förråd `flora_kol` av icke-strukturella kolhydrater. Tillväxtpasset
delar förrådet: andelen `alloc` till kolpoolen, med tak vid
`flora_max_seeds_per_tick · fröets massa` (64 frön), och resten till kroppen
(3.8). Det som inte byggs in står kvar i förrådet.

```
förråd  += A                                  inkomstpasset, om ljus ≥ andning
förråd  −= andning − ljus                     inkomstpasset, annars (kan bli negativt: skulden)
förråd  ≤ kolforrad_tak · m                   kolforrad_tak = 0,20
```

- **Taket** är en storleksordning ur källor: vallens vattenlösliga
  kolhydrater är 13–28 % av biomassan i december–januari och 0,15 i medel
  (BASGRA, Höglind m.fl. 2016, `refs/hoglind-2016.pdf`), och över alla
  växtformer omkring 10 % i medel med säsongens minimum vid 46 % av
  maximum, örterna högre (Martínez-Vilalta m.fl. 2016,
  `refs/martinezvilalta-2016.pdf`). 0,20 är mitten av vallens
  vinterintervall. Kol som inte ryms tas inte upp, eftersom ackumulerat
  socker hämmar fotosyntesen (10.7); vattnet transpireras ändå.
- **Vid död** går förrådet förlorat som kol, utan näring, som kolpoolen.
- **Massan:** förrådet räknas inte i `m`, och faunan äter det inte.
- **Det förrådet inte gör än:** plantan håller det inte över ett golv
  (källan säger att det sällan töms), och inbyggnaden bromsas inte av
  kylan (10.7).

**Utfallet — *Mätt* 5 december** (`runs/p0385`, `oppen6-256-utan-fauna`,
frö 1–3, 20 år från jämviktsstarten, år 10–20, båda passen i veckotakt mot
HEAD 0384 i veckotakt; `runs/p0385/jamfor.py`):

```
                          0384     0385
produktion g/m²·år        66,4     83,2    +25 %   (frö för frö +23, +29, +25 %)
stående massa g/m²       136,5    170,5    +25 %
bladarealindex            0,38     0,48    +25 %
plantor/m²               0,075    0,081     +8 %
kväve g/m², fritt         32,5     31,1     −4 %   (frönas sd 6,5 %)
kväve g/m², allt          39,0     38,8      0 %
rotandel, strukturandel  0,455    0,455, 0,584 → 0,582
produktion per kvartal   52 47 78 89 → 76 68 87 103   (från vårdagjämningen)
```

Spridningen mellan frön är stor (sd 38 % av produktionen), men skillnaden
går åt samma håll med samma storlek i alla tre fröna. Mest ökar våren och
försommaren (+45 %): kol som förut gick förlorat när tillväxten var
begränsad av reserven eller den vuxna storleken står nu kvar och byggs in
när näringen räcker. Kvävet är oförändrat, och egenskaperna rör sig inte.

### 3.6 Ljus

```
bladarea   = SLA · skott · (1 − s) / B_K         SLA = leaf_area_per_kg = 2,2 (20 m²/kg, 0268)
höjd H     = skott_hojd(skott, s), m             skottets höjd h(s), lägre tills ett skott är fullt (0344, 10.11b)
Λ(z)       = Σ blad_j · max(0, H_j − z) / H_j    bladen jämnt från marken till H (0342)
a_i        = ∫₀^H_i k · (blad_i / H_i) · exp(−k · Λ(z)) dz      light_extinction k = 0,5
I_full     = ε · PAR(läge, t) · dygn · 100 m² / 1000       light_use_efficiency = 2,4
ljus       = I_full · a_i                        Σ a_i = 1 − exp(−k · Λ(0))
```

**Ljuset i skikt efter höjd (0342).** Varje planta får det ljus som bladen
ovanför släpper igenom, enligt Beer i bladarean ovanför varje höjd (Monsi &
Saeki 1953, `refs/monsi-1953.pdf`). Integralen har en sluten form: mellan
två plantors höjder är bladtätheten konstant, och skiktet fångar
`exp(−k Λ_topp) · (1 − exp(−k ρ Δh))`, delat efter plantornas täthet där.
Cellens fångst är densamma som förut, men den fördelas efter höjden i meter
i stället för efter den relativa rangen `r = höjd / (höjd + h_ref · h̄)`.
Rangen hade `light_height_ref` = 1,0 utan källa och höjden i kg. Bladen
ligger från marken tills kronans bas finns (10.3): varje planta är en
buske.

Sedan 0267 kommer ljuset ur instrålningen (Monteith): cellen fångar
`1 − exp(−k Λ)` av PAR, och fångsten delas i skikt efter höjden (0342). PAR ur
latitud, kontinentalitet och årstid ägs av `klimat.par_dygn` (0266). ε är g
torrsubstans per MJ absorberad PAR, ur Ruimy m.fl. 1995 (10.2). Taket
`light_input` på 1,5 kg vävnad per cell och månad, konstant över året, utgick.
Konkurrensen om ljus är storleksasymmetrisk, om näring symmetrisk — den
uppdelning litteraturen stöder (Schwinning & Weiner 1998, Weiner 1990).
Sedan 0385 går kolet till kolförrådet (3.5); före det lagrades det bara i
kolpoolen, och fotosyntat som varken byggdes in eller avsattes samma pass
gick förlorat.

### 3.7 Vatten

```
markpasset, varje dygn (0511):
Tr_cell   = Kcb · (1 − exp(−k Λ)) · ET₀ · dygn · Ks        mm, Ks = markvatten/((1 − p)·TAW) ≤ 1
N_cell   += Tr_cell / ET₀                                  normerad transpiration, dygn
inkomstpasset, varje vecka:
kol_i     = WP* · ΔN_cell · cellarea · blad·skugga_i / Σ blad·skugga
A         = min(ljus, kol_i)                               kolets inkomst (0270)
```

Vattnet begränsar kolets inkomst, inte tillväxten direkt (0270, 10.6).
Transpirationen dras ur markvattnet oavsett om plantan växer (FAO-56
dubbla Kc, 0285). Kcb 0,90 och p 0,60 för betesmark. Bara egen cell.
Sedan 0511 dras den i markpasset, varje dygn med dygnets ET₀ och Ks, och
inte en gång i veckan med veckans första. Kolet är AquaCrops
`B = WP* · Σ Tr/ET₀` (`refs/steduto-2012.pdf`, ekv. 5), räknat per dygn.
Den gamla formen delade med inkomstpassets ET₀ (0279). Blad och skugga
gäller vid veckans slut, men vattnet transpirerades under veckan innan.
Kolet ur vattnet ligger alltså en vecka efter, medan ljuset räknas för
veckan framåt. Hav
och sjöceller har inget markvatten, och det är hela regeln för att växter
inte står i vatten. Regeln är fel mekanism: i vatten saknas syre, inte vatten
(förslag i 10.10). I en värld utan terräng är vattnet ingen resurs
(`_water_per_kg_effective`). Rötterna har ingen roll för vattnet förrän ett
rotdjup finns. Utredningen om lager och rotdjup står i 10.12 (beslut 10).

### 3.8 Tillväxt

```
dm = min(vuxenmassa − m,  reserv / näring_per_kg(s),  förråd − kol_till_fröpoolen)
```

Tillväxten går i tillväxtpasset ur kolförrådet (0385). **Kolskulden:** ett
förråd som inkomstpassens andning gjort negativt betalas i tillväxtpasset med
vävnad, som svälten i 0294: plantan krymper proportionellt i alla fack,
strukturandelen står kvar, och vävnadens kväve går till reserven. Skulden
betalas före svältgolvets prov (3.2).

Liebigs minimumlag. Tillskottet delas `ρ : 1 − ρ` på rot och skott enligt
`flora_root_alloc`; kroppens sammansättning är integralen av besluten.
Plantor vid vuxenmassan tar ingenting men behåller sin mark.

---

## 4. Fortplantning, spridning och etablering — *Byggt*

`Population._dispersal_system_flora`; grindarna och trängselfältet i
numba-kärnor (0208).

**Grindarna**, alla tre krävs:

```
näring   repro_pool ≥ fröets massa · näring_per_kg(0,15)     SEED_STRUCTURE
kol      carbon_pool ≥ fröets massa
storlek  m ≥ max(3 · fröets massa, mognadsandel · vuxenmassa)  FLORA_REPRO_MASS_MULT
```

Fröet har egen sammansättning, `s = 0,15`, oavsett moderns — moderns struktur
gav den vedartade 4,5 gångers rabatt (0062). Antalet frön per florapass är
`min(64 · takt i dygn, pool/kostnad, kol/massa)`.

**Paketen** (0498). En moders frön landar i `K = min(antal frön, 4)` paket,
jämnt delade. Varje paket landar enligt kärnan nedan, som ett frö gjorde
förut. K är ett beräkningsval: det väntade antalet etableringar beror inte
på K. Över 40 år med tre frön låg K_max 1, 4, 16 och 64 inom bruset mellan
frön, mot spridningen frö för frö. K_max = 4 är valt som marginal inför
blomningen, som samlar fröfallet (10.13), och prövas då igen
(`PopParams.flora_fro_paket_max`).

**Avståndet** dras per paket i kontinuerligt rum och slås upp med
`grid.cell_of_many_speglad`:

```
L = 0,6 · vuxenmassa^(1/3) · apparat^(1/3) / fröets massa^(1/6)    DISPERSAL_SCALE
d = L · E^(1/0,7),  E ~ Exp(1),  vinkel likformig
```

Frigöringshöjd ur vuxenmassan, apparat vars massa växer brantare än sin area.
Korrelationen "stora frön faller nära" kodas inte in; syndromet ska uppstå ur
kostnaderna om de är rätt.

**Paketen landar i fröbanken** (0501), inte direkt som plantor. Modern
betalar fröna när hon sår; ingen massa går till förnan vid landningen.
Etableringen sker när fröet har grott (nedan).

**Etableringen** dras för de grodda innan sloten allokeras:

```
förråd  = fröets massa · (1 − apparat)
h       = 0,05 · exp(2 · trängsel)           ESTABLISH_HALF, ESTABLISH_CROWD
p       = förråd² / (förråd² + h²)
trängsel = Σ min(1, m / B_K) i målcellen
```

Hillexponent 2 ger ett inre optimum för fröstorleken exakt vid `h` (Smith &
Fretwell 1974). Att `h` växer med trängseln låter stora frön vinna där det är
trångt och små där det är öppet. Antalet som etablerar sig ur en plats i
banken är `binomial(grodda, p)`, med fröets massa ur platsen och
vingandelen ur moderns rad. Grodda frön som inte etablerar sig blir förna i
cellen med `s = 0,15`.

**Avkomman** är asexuell: moderns traits muterade med `σ = 0,05`, `p = 0,10`
och klämma `±4,0` i logitrymden (genetikens `traits_clip`, som faunans, sedan
0482; före den `±2,5`). Plantan startar med fröets hela massa och
rotandel `ρ`; skillnaden i näringsinnehåll mot det betalda regleras mot
målcellen. Generationstiden räknas från moderns fröfall (radens `r_fodd`).

### 4.1 Fröbanken och groningen — *Byggt i 0501*

`frobank.py` (klassen `Frobank` och dess numba-kärnor), världens summor i
`hydro.groningens_summor` (geologin 7.11), anropen i
`Population._dispersal_system_flora` och `_frobankens_vecka`. Designen och
källorna står i 10.13; utredningen av sammanslagningen i
`rapporter/2026-12-07-frobankens-sammanslagning.md`.

**Ägarskap.** Världen äger tröskelsummorna och mognadssumman och skriver
dem i världspasset, en gång per dygn med förvalet `takt_varld_dygn` = 1
(rättat 8 december; här stod "varje timme"). Banken äger sina arrayer och skrivs bara av florapasset,
i veckotakt. Den läser världens summor som skillnad mot sina egna förra
värden.

**Arrayerna**, täta över celler × kullar × platser:

| array | form | innehåll |
|---|---|---|
| `n` | cell × kull × S | antal frön på platsen (int32) |
| `mor` | cell × kull × S | moderns rad, −1 för tom plats |
| `m` | cell × kull × S | platsens frömassa, kg |
| `f` | cell × kull × S | andelen av platsens frön som grott (F_förra) |
| `theta` | cell × kull × 12 | groningens progress per tröskel ψ_k |
| `mognad` | cell × kull | efterkantsmognaden, °C·dygn över T_L |

- **Kullarna:** tolv månadskullar i en ring och tre årsklasser (1, 2 och
  3+ år). Vid varje månadsskifte slås den kull som ska ta emot månadens
  frön ihop med första årsklassen; vid årsskiftet 2 → 3+ och 1 → 2.
  Progress och mognad vägs med fröantalen.
- **S = 5 platser** per cell och kull (`flora.frobank_platser`).
- **Moderns rad** är en kopia av generna och de tal fröna bär: frömassa,
  vingandel, Ψb50, årets överlevnad och fröfallets tid. Raden frigörs när
  ingen plats pekar på den.

**Sammanslagningen (regel D).** Ett paket från samma moder läggs till hennes
plats; annars tar det en ledig plats. Är platserna fulla väljs en plats
slumpvis, och den tar paketets genotyp med sannolikheten
`m_nytt / (m_gammal + m_nytt)`. Antalet räknas om ur massan: `x = M / m_w`
med vinnarens frömassa `m_w`, och `n = golv(x) + Bernoulli(x − golv(x))`.
Ett frö väger `M / n`.
- Väntevärdet: E[n] per genotyp = nᵢ, eftersom P(i) · M / mᵢ = nᵢ. Massan
  är exakt. Blir n noll går massan till förna i cellen.
- Det är weighted ensembles kombination (Zhang m.fl. 2010 s. 7,
  `refs/zhang-2010.pdf`) med massan som vikt. Villkoret är Doucs
  (2005 ekv. 3, `refs/douc-2005.pdf`). Härledningen med massan
  som vikt är vår egen.
- Driften är en koalescent med Σwᵢ² per sammanslagning (Koskela m.fl. 2020
  Remark 3, `refs/koskela-2020.pdf`). S avgör den, inte
  väntevärdet.
- *Falsifierat 7 december:* vinnaren efter antal med platsens medelmassa.
  Små frön fick de stora frönas förråd; frömassans median föll från 55 till
  17 g på 40 år, och syntetiskt fick de minsta fröna 2,2–2,5 gånger så
  många etablerade som utan sammanslagning, de största 0,21 gånger.
- Andelen grodda `f` vägs med antalen och läses sedan med vinnarens Ψb50.
  Det är ungefärligt och inte mätt.

**Veckan**, i florapasset före spridningen:
1. **Kullarnas ålder** (rotationen ovan) och städningen av raderna.
2. **Progressen.** Dvalan per cell och kull är
   `δ = max(0, δ0 − DLR · mognad)` (Bair m.fl. 2006 ekv. 5–6). Veckans
   tillskott vid tröskel ψ_k är världens tillskott vid ψ_k + δ, linjärt
   interpolerat i rutnätet.
3. **Dödligheten:** `binomial(n, 1 − s_år^(Δt/år))`. De dödas massa blir
   förna i cellen med fröets strukturandel.
4. **Groningen.** ψ* är den högsta tröskeln där `theta ≥ θHT`,
   interpolerad. Andelen grodda är `F = Φ((ψ* − Ψb50)/σ)` med `math.erf`,
   och nya groningar `binomial(kvar, (F − f)/(1 − f))`.
5. **Etableringen** av de grodda (avsnitt 4 ovan). Vinnarna får moderns
   gener muterade och en slumpvis plats i cellen.

**Årets överlevnad** följer fröets form och massa (beslut 3b):

```
logit(s_år) = 1,735 − 7,6 · (vinge − 0,245) − 0,127 · (ln m + 4,58)
```

Kalibrerad konstant (`phenotype.frobank_overlevnad_ar`): nivån och
spännvidden ur Saatkamp m.fl. 2009 (median 0,85, p10 0,58, p90 0,96),
formen ur Thompson m.fl. 1993 (platta och avlånga frön består inte), över
grundarnas spridning i vinge och massa.

**Groningens tal** (beslut 8; Ψb50 ärftligt, resten gemensamt):

| tal | värde | källa |
|---|---|---|
| Tb | 6 °C | Dürr m.fl. 2015, öppna data (PANGAEA 829536): median 6,4 °C, p10 1,0, p90 13,0 för träd, foder och vilda arter (n = 181) |
| θHT | 40 MPa·°C·d | Meyer & Allen 2009 tabell 1, *Bromus tectorum*: 22–52, median 39 (sex samlingar). Dürr: \|Ψb\| · TT50 median 66 (n = 13) |
| σ | 0,3 MPa | Meyer & Allen 2009 tabell 1: 0,31–0,60, median 0,32. Bradford fig. 3: 0,2 som exempel. Finch-Savage s. 517: σ ändras lite, dvalan flyttar Ψb50 |
| Ψb50, mogna frön | ärftligt, −2,0 till −0,4 MPa (locus 43, `phenotype.flora_grobas_cols`); grundarna kring −1,2 | intervallet: Dürr p10–p90 (−2,0 och −0,5, n = 37). Grundarna: *B. tectorum* −0,81 till −1,27 (Meyer & Allen tabell 1); Dürr median −1,5 |
| δ0, dvalan vid fröfallet | 1,0 MPa | Meyer & Allen tabell 1, 10/20 °C: Ψb50 från −0,15–+0,12 vid skörden till −1,1–−1,2 som moget |
| DLR, mognadens takt | 0,006 MPa per °C·vecka | Meyer & Allen tabell 2: 0,0052–0,0064 |
| T_L, mognadens bastemperatur | 10 °C | Meyer & Allen tabell 2: 7 och 13 |
| trösklarna ψ_k | tolv, −0,1 till −2,85 MPa var 0,25 MPa | täcker Ψb50 ± 2σ |
| k, dvalan under bladverk | 0 | beslut 4; källorna i `refs/README.md` §17 |

Locus 43 var reserverat och är nu Ψb50; genomets längd och grundarnas
dragningar är oförändrade. Mognaden räknas på bara temperaturen; ytskiktet
når inte de torra värden (−400 till −150 MPa) som Bair m.fl. mätte på.
Talen kommer från en vinterannuell; modellens plantor är fleråriga.

**Vatten (0502).** I hav och under sjöns yta gror inget frö: cellen får
ingen progress i världens summor, bara mognad. Fröna ligger kvar och dör
med bankens dödlighet, som förna i cellen. Sjunker vattnet under
`submerged_threshold` får cellen progress igen, och fröna kan gro. Före
0502 hade en cell under vatten Ψ = 0 och gav full progress. Fröna flyttas
inte av vattnet; spridning med strömmar och floder (hydrokori) finns inte.

**Budgeten.** Bankens massa gånger fröets näringshalt är en pool i
invariantsvitens näringsbalans (`in_frobank`). Massan går moderns pool →
banken → förnan eller plantan. Rökprovet: drift 3e-10.

**Referensvägen för groningen** (`runs/p13-f2/referens.py`): frö för frö
med dragna Ψb, mot rutnätet och Φ, ett år syntetiskt väder i en cell.
Veckan då 5 % grott är densamma för Ψb50 −1,6, −1,2 och −0,8, och
slutandelen skiljer högst 0,002. Under förloppet skiljer det upp till
0,10 vid Ψb50 = −0,8, där rutnätets steg (0,25) ligger nära σ.

**Mätt, 40 år** i `oppen6-256-utan-fauna`, tre frön, mot F1 (0498):
medel över fröna, halva spännvidden inom parentes (`runs/p13-f2/analys.py`).

| år | | F1 | F2+G1 |
|---|---|---|---|
| 0–10 | plantor | 431 000 (15 000) | 399 000 (13 000) |
| | etableringar per pass | 915 (13) | 807 (25) |
| | frömassans median | 27 g (2) | 23 g (2) |
| 25–40 | plantor | 662 000 (114 000) | 622 000 (111 000) |
| | etableringar per pass | 1 720 (413) | 1 542 (307) |
| | frömassans median | 55 g (8) | 49 g (7) |
| | floramassa | 1 215 t | 1 181 t |

- Banken: 28 miljoner frön (32 t) år 0–10, 35 miljoner (37 t) år 25–40;
  1,1–1,5 miljoner grodda per veckopass. 70 000–138 000 moderrader vid
  år 40.
- Ψb50:s median flyttar från −1,23 till −1,25 MPa.
- Under de första tio åren är skillnaden mot F1 större än spännvidden:
  8 % färre plantor, 12 % färre etableringar och 16 % mindre frön. Det
  passar med att fröna väntar i banken och dör där, och att små frön
  överlever längre i banken (Thompsons form), men de två är inte skilda åt.
  År 25–40 ligger allt inom spännvidden.
- Tiden: 40 år tog 1 150–1 350 s mot 994 s för F1, tre körningar
  samtidigt på en belastad maskin.

**Öppet:**
- Årsklasserna slår ihop tolv månaders mödrar; hur många som ryms är inte
  mätt.

### 4.2 Blomningen och frömognaden — *Byggt i 0505*

Plantan sår inte längre året runt. Hon har en utvecklingsklocka, Wilczeks
fototermiska klocka (Wilczek m.fl. 2009, `refs/wilczek-2009.pdf`
och `-som.pdf`), och tre faser: vegetativ, blommar och mognar. Poolerna
fylls som förut hela året. Frön sätts bara i blomningsfönstret och faller
samlat när de mognat. Koden: `Population._blomningens_vecka` och början av
`_dispersal_system_flora`; världens summor i `hydro.groningens_summor`
(geologin 7.11).

**Klockan.** Världen summerar varje tick i varje cell:

```
A += (T − 3)⁺ · (dl/24) · Δt_dygn                 graddygn dagtid
B += (T − 3)⁺ · h(dl) · (dl/24) · Δt_dygn         h = 0 under 10 h, 1 över 14 h, linjär mellan
```

Plantans framsteg sedan klockan startade är `D_SD · ΔA + (1 − D_SD) · ΔB`,
vilket är Wilczeks `Phot · Thrm` (tillägget ekv. 4–5) med den brutna linjen
skriven som `D_SD + (1 − D_SD) · h`. Två summor per cell räcker därför för
alla genotyper.
- Tb = 3 °C, CSDL 10 h och CLDL 14 h är fasta, ur tillägget (s. 6,
  tabell S3). Rättelsen 2012 rör dem inte.
- Wilczek räknar bara dagens timmar (s. 12). Modellens temperatur har
  ingen dygnsrytm, så dagens andel av dygnet är dl/24.
- Vernaliseringen (`Vern`) är inte med.

**De ärftliga talen** (`phenotype.flora_blom_cols`, loci 46–48; genomet
växte från 46 till 49):

| locus | tal | intervall | grund |
|---|---|---|---|
| 46 | D_SD, takten vid kort dag | 0–2, linjärt | Wilczek 0,63–0,69, mutanterna 1; över 1 är takten högre vid kort dag, en kortdagsväxt |
| 47 | tröskeln | 100–8 000 graddygn dagtid, log | Wilczeks tröskel, 2392–2604 gradtimmar, är omkring 100; 8 000 är två års summa vid 30° |
| 48 | fönstret | 7–84 dygn | Eriksson & Ehrlén 1991 s. 465: blomningen varade 28,6 dygn i medel (sd 10,8) |

Årets summa A ur modellens klimat vid havsnivån: 4 381 vid 15°, 3 516 vid
30°, 2 113 vid 45° och 949 vid 59°.

**Faserna**, en övergång per planta och vecka:
1. **Vegetativ → blommar** när framsteget når tröskeln och plantan är mogen
   (samma storleksgrind som fröna: massan minst mognadsandelen av
   vuxenmassan och tre fröns massa).
2. **Blommar → mognar** när fönstrets längd har gått. Under fönstret sätts
   frön varje vecka med samma regel som förut, `min(64 · dygn, pool/kostnad,
   kol/massa)`, och poolerna debiteras då. Fröna är *bundna*
   (`flora_bundna`) tills de faller.
3. **Mognar → fröfall** när A har vuxit med `MOGNAD_GRADDYGN` = 610 sedan
   fönstret stängde. Då sprids de bundna fröna som paket (avsnitt 4), och
   klockan startar om.
- **Mognadens summa** är en kalibrerad konstant: Eriksson & Ehrléns median
  73 dygn från blomma till mogen frukt (bilagan s. 468–469, 31 arter,
  36–118 dygn) räknad om med modellens klimat vid studieplatsens 59° från
  10 juni. Vid 30° tar mognaden då omkring 40 dygn på sommaren och 140 på
  vintern.
- **Klockan startar** vid groningen (Wilczek) och om efter varje fröfall.
  Grundarna har en slumpad del av tröskeln avverkad, likformigt mellan 0
  och 1, så att de inte blommar samtidigt första året.

**Budgeten.** De bundna fröna är betalda ur poolen men inte spridda. Deras
kväve räknas i invariantsvitens flora (`Population._bundna_naring`). Dör
modern blir de förna i hennes cell med fröets strukturandel.

**Mätt, 40 år** i `oppen6-256-utan-fauna`, tre frön, mot 0502:
medel över frön, halva spännvidden inom parentes (`runs/p13-b1/`,
`kprov.py`, `analys.py`):

| | 0501 år 25–40 | B1 år 25–40 | B1 år 0–10 mot 0501 |
|---|---|---|---|
| plantor | 622 000 (111 000) | 631 000 (109 000) | −7 % |
| biomassa | 1 181 t (267) | 1 394 t (224) | +8 % |
| etableringar per pass | 1 542 (307) | 1 509 (270) | −11 % |
| frömassans median | 49 g | 50 g | 20 mot 23 g |
| frön i banken | 34,9 M | 22,8 M | −52 % |
| spridda frön per pass | 1,68 M | 1,29 M | −39 % |

- **Beståndet** ligger inom bruset efter tio år. Färre frön ger inte färre
  etableringar; etableringen begränsas av annat än fröfallet.
- **Urvalet på blomningen är svagt på 40 år.** Medianerna står nära
  grundarnas: D_SD 0,99 (start 1,00), tröskeln 806 graddygn (start 894),
  fönstret 45 dygn (start 45,5).
- **Fröfallet har ingen säsong vid 30°.** Andelen spridda frön per månad
  efter vårdagjämningen, år 30–40, ligger på 6–11 %. Groningen toppar fem
  till åtta månader efter vårdagjämningen (12, 18 och 12 %), och 63 % av
  etableringarna faller i de tre månaderna. Cohens prov ger alltså ingen
  koppling än. Vid 30° är årets summa A omkring 3 500, och med tröskelns
  median runt 850 hinner en planta flera varv om året. Klockan går även
  på vintern, eftersom temperaturen sällan faller under 3 °C.

**Öppet:**
- **Kolets tak** är en veckas frön (`c_cap` i florapasset,
  `_tillvaxt_flora_numpy`). Det sattes när fröna föll varje vecka. Nu kan
  plantan inte spara kol till fönstret, och fönstret begränsas av veckans
  kol. Det kan vara en orsak till att fröfallet sjönk, med 23 % år 25–40
  och 39 % de första tio åren; det är inte mätt.
- **Vernaliseringen** saknas. Utan den kan en vinterannuell vid 30° inte
  vänta in våren.
- **K_max och S** prövas igen nu när fröfallet är samlat.

#### Vattengrinden — *Byggt i 0559* (B2, beslut 9a)

När klockan når tröskeln är knoppen **anlagd**. Med sannolikheten w vilar
den (fas 3) tills vattnet släpper den; annars slår den ut direkt, som i
B1. Vikten w och torrgränsen S är ärftliga (loci 49–50; genomet växte
från 49 till 51):

| locus | tal | intervall | grund |
|---|---|---|---|
| 49 | vikten w | 0–1, linjärt; grundarna 0,02–0,20 | beslut 9a: grundarna kring 0 |
| 50 | torrgränsen S | −1,5 till −0,2 MPa, linjärt | vissningsgränsen och släppgränsen (10.13 del 5) |

**Signalen.** Efter varje markpass räknar världen per planta i utdraget,
med Ψ_p ur passets gryning (0547; `World._vattensignalen`):
- en planta som är **torr** och vars Ψ_p stiger över −0,2 MPa får ett
  **släpp** och är inte längre torr (Borchert 1994);
- en planta vars Ψ_p faller under S blir torr.

Läget och släppen förs till plantan (`flora_torr`, `flora_slapp`) när
utdraget byts och när blomningens vecka börjar
(`Population._vattensignalen_till_plantorna`). En vilande knopp slår ut
den vecka plantan har ett släpp. Bara släpp efter veckan då knoppen
anlades räknas, och fladdret i början av regntiden (0548) spelar ingen
roll, eftersom knoppen slår ut vid det första.

**Byggets val:** en vikt mellan 0 och 1 verkar som en sannolikhet per
anlagd knopp. Det ger 0 och 1 exakt som beslutet säger, och däremellan
en jämn gradient för urvalet. Slumptalet dras ur populationens generator.

**Mätt, tio år** på de fem platserna utan fauna, frö 1, år 5–10, mot
8ba62af (`runs/p13-r10`, `kor.py`):

| plats | öppnade knoppar per planta och år | vilande plantor | massa | plantor | säsongen |
|---|---|---|---|---|---|
| Af | 1,06 → 0,39 | 36 % | −6 % | −6 % | jämn som förut |
| Aw | 1,32 → 1,21 | 5 % | −1 % | +1 % | toppen flyttar till månad 3 (0,09 → 0,14 av årets), regntidens början |
| Csa | 0,75 → 0,70 | 2,5 % | 0 % | 0 % | som förut, oktober–december |
| Cfb | 0,47 → 0,26 | 25 % | −2 % | −4 % | som förut, vår och sommar |
| BSh | 0,73 → 0,55 | 11 % | 0 % | −5 % | ny topp i månad 7 (0,07 → 0,13), efter oktoberregnen |

- **Säsongen ur vattnet syns redan** där det finns en torrtid: i Aw i
  början av regntiden och i stäppen efter höstregnen. Grundarnas vikt är
  bara omkring 0,1, så effekten är liten än.
- **I de fuktiga klimaten fastnar knopparna.** Där blir plantan nästan
  aldrig torr (0,1–2 % av plantorna), så en vilande knopp släpps inte. Den
  står kvar tills plantan dör. Var tionde anlagd knopp vilar, och efter
  några cykler vilar en fjärdedel till en tredjedel av plantorna.
  Massan och antalet påverkas lite, eftersom etableringen och inte
  fröfallet begränsar (4.2 ovan).
- **Urvalet hinner inte på tio år.** Vikten sjönk från 0,110 till
  0,106–0,109, och torrgränsens median står vid −0,85 MPa. Det avgörs vid
  milstolpen (150 år, TODO avsnitt 0 punkt 4).
- Körtiden är oförändrad (777–968 s mot 799–958 s per tio år).

**Öppet:** den vilande knoppen har ingen ände. Om en knopp som aldrig
släpps ska kunna dö eller slå ut ändå saknar källa här. Det läggs fram
som en fråga (TODO), och milstolpen visar om urvalet ensamt tar bort
vikten där vattnet inte bär någon säsong.

---

## 5. Sådden — *Byggt*

`_seed_initial_flora`. Med `flora.sadd: bordighet` (standard) sås plantor om
`flora_init_plant_mass = 1,32` kg ±30 % i slumpade celler med återläggning,
tills den fria näringen är slut. Varje planta **betalas ur markens fria
näring**; en cell som inte kan betala krymper plantan. Bördigheten ligger i
`nutrient_init` och `detritus_init`, kalibrerade mot jämvikten i p201 (0202,
`scenario.py`). Traits dras ur `init_organism_traits(mode="flora")`.

**Mätt:** sådden fyller marken tills näringen tar slut och ligger ~30 % över
jämvikten (6cdabf2). 23 % av de sådda plantorna svälter ihjäl vid första
ticken (0202).

---

## 6. Egenskaperna — *Byggt*

Traits lagras i logitrymden; fenotypen är `lerp(min, max, sigmoid(x))` i
`phenotype.py`. Med klämman `±4,0` (0482) är `u ∈ [0,018, 0,982]` nåbart —
**en axel vid 0,02 eller 0,98 av sitt intervall är pinnad, inte optimerad.**
Före 0482 var florans klämma `±2,5` (`u ∈ [0,076, 0,924]`), under grundarnas
största värden (3,9): 11,5 % av varje barns locus klämdes i första
generationen, och spridningen per locus var 8 % mindre efter 20 år
(sd 1,24 mot 1,35, `oppen6-utan-fauna`, tre frön).

```
locus              fenotyp                 intervall             drar upp / drar ned
_T_SKOTT_HOJD      skottets höjd h         1 cm–10 m, log        ljus i skikt / stödandel s(h),
                   (0344)                                        mindre blad och rot per kg
                   strukturandel s = s(h)  ur skottets mekanik   liv, billig näring (10.11b–c)
_T_ROOT_ALLOC      rotandel ρ              0,02–0,98             näring, vatten / ljus
_T_SEED_MASS       fröets massa            1e-4–0,5 kg, log      etablering / antal
_T_DISPERSAL       apparatandel            0–0,5                 avstånd / förråd
_T_GROWTH          repro_alloc             0–0,9                 frön nu / reserv, tillväxt
_T_MATURITY        mognadsandel            0,01–0,50             — (se 8)
_T_ADULT_MASS      vuxenmassa              0,25–4 · B_K          — (se 8)
_T_UPTAKE          neutralt sedan 0553     —                     — (bar uptake_capacity)
_T_TEMP_OPT        T_opt                   −5–35 °C              årstiden
_T_TEMP_WIDTH      T_bredd                 4–18 °C               ingen kostnad
_T_SEXUAL_MODE     repro_capacity = 1 − u  —                     bara kostnad
```

`growth_capacity` och `flood_tolerance` sätts till noll och har ingen läsare.

---

## 7. Nuläget — *Mätt*

Källor: `runs/flora-utan-fauna` (6cdabf2, 30 000 tick), `runs/flora-bindning`
(968a195) och `runs/flora-urlakning` (118b2e4), alla `f6-256-utan-fauna`, frö
1, utan kodändring. Tal för fönstret månad 288–300 om inget annat sägs.

### 7.1 Insvängningen

```
månad          0       12       50      100      200      300      500
flora (kg) 313 000  257 000  213 000  217 000  248 000  244 000  238 000
plantor    315 000  194 000  143 000  152 000  226 000  248 000  258 000
```

Floran landar kring 240 000 kg efter 200–300 månader. **Alla fem-frö-körningar
i serien 0235–0249 (150 månader) har legat i dalen och återhämtningen.**
Näringen står däremot i jämvikt från start sedan 0202.

### 7.2 Vad som binder

```
                 näring  ljus   vatten   vuxen  kyla
andel plantor     0,63   0,17    0,20     0      0
andel massa       0,44   0,09    0,47     0      0
näringsfallen:  tillgången 0,83   förmågan 0,17
```

Marken är tömd: det är den fria näringen som binder, inte rötternas förmåga,
och det har vuxit fram — förmågan band i 73 % av näringsfallen vid månad
38–50. Vattnet binder de stora plantorna. `uptake_capacity` och
temperaturgrinden, som bara verkar på förmågan, betyder därför lite.

Mellan cellerna skiljer det mycket: i femtedelen med minst fri näring binder
näringen 97 %, i den rikaste binder ljus och vatten 86 %. **Men egenskaperna
följer inte med:** rotandelen är 0,632–0,639 i alla kvintiler, strukturandelen
0,647–0,684.

### 7.3 Varför: miljön varierar i cellskala och följer beståndet

Fri näring korrelerar 0,54 med grannen och 0,16 fyra celler bort, biomassan
0,33 och 0,13 — fläckarna är en till två celler, mindre än fröspridningen.
Mineraliseringen ur förnan är fjorton gånger vittringen, så varje cell göds av
sitt eget bestånd. **Förbehåll (28 november):** att fläckarna är mindre än
fröspridningen gäller en planta vid vuxenmassan, 23 kg (median 1,35, p90 7,5
celler). För en faktisk planta på 1 kg med fröet 0,157 kg ger kärnan median
0,28 och p90 1,6 celler. Talen är räknade ur kärnan, inte avlästa ur en
körning (`docs/geologin-och-vattnet.md` 7.8). Markvattnet är grovkornigt men svagt och drivs mer av
växternas uttorkning än av terrängen. Temperaturen är densamma överallt
(grinden 0,69–0,74 i varje kvintil). Ingen planta växer upp under samma
villkor som sin moder. Detaljerna och markens sida står i
`docs/geologin-och-vattnet.md` 4–6.

### 7.4 Ingen planta når sin vuxenmassa

Medelplantan väger **1,0 kg mot vuxenmassan 23 kg** (0,7 kg i den fattigaste
näringskvintilen, 1,8 i den rikaste). Plantorna dör av ålder, 0,03–0,11 per
cell och månad, mot 0,002–0,006 av svält. Vuxenmassan binder aldrig, så
egenskapen uttrycks inte och kan inte selekteras. Om tillväxten är för
långsam eller livet för kort är **inte mätt**.

Etableringen: trängseln kostar en faktor 0,26 i de flackaste cellerna och 0,51
i de brantaste, alltså mest där det växer mest (968a195). Fröregnet möter
median trängsel ~2,3, där `h ≈ 5` kg i stället för 0,05 (0198).

### 7.5 Axlarna

```
månad       vuxenmassa p10–p90   struktur p50   rotandel p50   frömassa p50   tvåtoppighet massa/struktur
   0            10–37 kg             0,57           0,50           0,007            0,59 / 0,56
 500            11–37 kg             0,68           0,66           0,157            0,56 / 0,46
```

- **Frömassan** har ett inre optimum (Smith–Fretwell bekräftat sedan 0056)
  och följer trängseln: 0,212 kg i p201 efter 1 600 månader.
- **Rotandelen** har ett inre optimum och svarar på vilken resurs som binder
  (0065); 0,646 i p201.
- **Strukturandelen kryper uppåt**, 0,57 → 0,68 på 500 månader. Den har en
  uppsida under vardera resursregimen: binder ljuset vinner den på höjd,
  binder näringen på billig vävnad. Motkraften är `(1 − s)` på blad- och
  rotarea.
- **Vuxenmassan står stilla** (7.4). Ingen uppdelning i strategier.
- **Mognadsandelen** låg på sitt initieringsvärde i 0066; 11–12 % av plantorna
  är mogna och 95 % av reproduktionspoolen ligger hos omogna (p201).
- **Apparatandel, `repro_alloc`, `uptake_capacity`** är inte mätta efter 0202.

---

## 8. Falsifierat

Ska inte prövas om.

- **"Ljus gör struktur dyrt och storlek lönsamt"** (0061–0066). Ljuset gav
  strukturandelen en ny uppsida via höjden; axeln bromsades men vändes inte.
- **Mognadströskeln som broms på strukturen** (0066). Den straffar kort liv,
  inte seg vävnad: 0,595 utan tröskel, 0,692 med.
- **Skalfria reproduktionsgrindar** (70 % eller 20 % av egen vuxenmassa).
  Gav steril flora och låste 944 kg näring i pooler (w1, 0059).
- **Linjär trängselterm i etableringen.** Vid `ΣA = 1,44` etablerade ett frö
  på 0,15 kg med 60 %; verkningslös (0059).
- **Bladarea lika med rotarean.** Groddplantan växer långsammare än sitt
  förnafall och floran dör ut (0061).
- **Upptag fördelat efter tillväxtunderskott** (före 0054). `uptake_capacity`
  band i noll individer, och en hög deklarerad vuxenmassa gav inkomst.
- **Betningsrefug mätt mot skottet** (0124). Krymper geometriskt och rundas
  till noll; refugen mäts mot roten.
- **Vattenuttag per tick.** Fel skalningsklass och `dt`-beroende; nu per
  månad.
- **"Fröregnet halveras på 100 månader"** (p198). Det bottnar kring 220 frön
  per tick (p201); fallet var relaxation.
- **"Blöta celler är fattiga för att urlakningen tömmer dem"** (968a195).
  Mest omvänd orsak: växterna torkar ut sin egen mark (118b2e4).

---

## 9. Metod — *Beslutat*

- **Ingenting bedöms före mättnad.** Floran svänger in på 200–300 månader;
  kriteriet är att fri näring och antal båda ligger still. Transienter har
  lästs som jämvikt minst fem gånger, två gånger med fel tecken.
- **Florans fördelningar är alltid sneda.** Poolens medel var åtta gånger
  medianen (0067); läs kvantiler, inte summor.
- **Att lossa en fastnaglad axel ogiltigförklarar kalibreringen bakom den.**
  Förnafallet var satt vid `s = 0,78` och blev fel när axeln släppte (0063).
- **`ESTABLISH_CROWD` är protes** för saknad underhållsrespiration. Den
  avvecklas sist, efter respirationen, en ändring per körning.
- **Växternas vatten blir ett eget tillstånd per planta**, så att plantor där
  det finns fukt växer bättre och torkan når betets värde (beslut 19
  september). Inte byggt.

---

## 10. Förslag

*Inget av det här är beslutat.*

- **Underhållsrespiration.** En löpande kostnad per levande massa som sjunker
  med strukturandelen och stiger med `uptake_capacity` — den motkraft
  kapaciteten saknar, och den som ska ersätta `ESTABLISH_CROWD`. Form och
  konstanter öppna.
- **Fröbank.** Frön som inte etablerar sig läggs i en per-cell-pool med
  förlusttakt och prövar igen. Ger pionjärstrategin något att bygga på och
  fröstorleken en andra konsekvens (stora frön lever kortare i banken). Utredd
  med källor i 10.13 (fenologin, 7 december).
- **Temperaturgrinden på kolet**, inte bara på upptaget.
- **Rotdjup** som egenskap med kostnad, läsare till jorddjupet i
  `docs/geologin-och-vattnet.md` 7.6. Avvägningarna rot mot skott (vatten mot
  ljus) och rotdjup mot jorddjup ska stå här innan något byggs.
- **Fotoperioden** som ljusbudgetens tidsprofil (7022).
- **Sådd mot lokal bärförmåga**, eller fauna insatt efter insvängningen
  (`insatts_vid: jamvikt` finns).
- **Strukturandelens motkraft.** Ingen kandidat är mekanism ännu. Förutsätter
  enligt 7.3 att platsen äger något; utan det finns ingen plats där en annan
  strategi lönar sig.

---

### 10.1 Bladen, stammen och höjden — *Förslag* (28 november)

**Varför.** Försök 0260 (KRONIKA) visade att faunan svälter med en tarm av
verklig storlek, eftersom den äter plantans medel. Det medlet är ved
(strukturandel 0,57–0,68) och ger en skenbar smältbarhet på 0,24–0,38. Små
växtätare äter blad och skott, med smältbarheten 0,6–0,7, och lämnar stammen.
Användaren (28 november): växter som är olika höga har bladen på olika höjd,
och alla växter är inte åtkomliga för små djur. Växtlighetens skikt blir
habitat, med gräs och små växter under träden.

**I dag** delas skottet bara implicit. Bladarean följer `skott · (1 − s)`,
höjden `skott · s` i kg, och betet tar `m − rot · (1 + meristem)` som om
plantan vore homogen. Strukturandelen `s` är en egenskap, inte en
sammansättning, så betet kan inte ändra den.

**1. Bladen blir ett tillstånd.** Plantan får `flora_leaf_mass` (kg), med
tillväxtpasset och betningen som ägare, på samma sätt som
`flora_root_mass`. Stammen är `skott − blad`.

```
tillväxt      skottets tillskott delas blad : stam = (1 − s) : s,
              men går först till bladen tills blad / skott = 1 − s
              (kompensatorisk återväxt, samma funktionella jämvikt som
              rot mot skott, Brouwer 1963, Bloom m.fl. 1985)
bladarea      SLA · blad / B_K        (i dag SLA · skott · (1 − s) / B_K)
förnafall     ur blad och stam i proportion, som i dag ur rot och skott
```

En planta som inte betas har `blad = skott · (1 − s)` hela livet, och banan
ändras inte. Steget kan därför byggas och provas bitidentiskt. Betet gör
plantan bladfattig. Den förlorar ljus tills den vuxit tillbaka, och det är
växtens kostnad för att bli betad, som i dag saknas.

**2. Betet tar bladen.** Föda från levande plantor är de åtkomliga bladen
ovanför meristemrefugen. Bladen är labil vävnad, alltså strukturandel 0 i
matsmältningen, och smältbarheten blir `0,80 · diet_eff`, omkring 0,7 för en
ren betare. Stammen äts inte i första steget, eftersom barkgnag och ved är en
egen nisch.

**3. Höjden i meter och bladens läge.** Höjden ur stammens massa genom en
allometri med källa, `H = a · stam^b` (kandidat: Niklas & Enquist 2001,
höjden ∝ M^¼ över växter; Moles m.fl. 2009 för fördelningen). Bladen sitter
i en krona från `H · (1 − c)` till `H`, där `c` är kronans andel av höjden.
Djuret når upp till `z_r`, i första steget huvudets räckvidd som redan finns
(`phenotype.rackvidd_m`, ∝ M^⅓, 16 cm vid 2 kg). Den åtkomliga andelen av
bladen är kronans del under `z_r`:

```
åtkomlig = blad · clamp((z_r − H(1 − c)) / (H · c), 0, 1)
```

En ört under `z_r` är helt åtkomlig. Ett träd vars krona börjar ovanför `z_r`
går inte att nå, och höjden blir ett försvar som faller ut ur geometrin.
**Öppet:** `c`. Antingen en konstant med källa (kronkvot), eller härledd ur
ljuset: de nedre bladen fälls där de står i för djup skugga. Det senare är
mekanism men kräver bladens fördelning i höjd också i ljuspasset.

**4. Skikten som habitat.** Ljuspasset ger redan asymmetrisk konkurrens efter
relativ höjd (3.6). Med höjden i meter kan det läsa samma höjd som betet:
- låga plantor under höga står i skugga och är de enda små djur når;
- öppen mark med bara låga plantor betas hårt överallt;
- där träd står är födan liten och skyddad.

Skogsfläckar och öppna fläckar blir en rumslig struktur som floran själv bär.
Den är grövre än cellen om träden lever länge och står tätt, och det är just
den sortens skillnad mellan platser som saknas (7.3). Det är inte platsens
egenskap i markmodellens mening (`docs/geologin-och-vattnet.md` §6), men den
ger olika strategier något att svara på: att bli hög och oåtkomlig mot att
bli liten, snabb och tålig mot bete.

**5. Bladens tyngd — ett fynd som måste hanteras samtidigt.**
`leaf_area_per_kg = 20` cellareor per `B_K`, gånger `skott · (1 − s)`, är
`20 / 11 · 100 m²` = 182 m² per kg blad. Talet är kalibrerat så att en groddplanta hinner växa snabbare
än sitt förnafall, och är inte uppmätt. Verklig specifik bladarea är
5–50 m²/kg, median kring 15 (Wright m.fl. 2004). Modellens blad är alltså
4–36 gånger för tunna. Vid Λ = 2,35 (`docs/synens-axlar.md` §10b) väger bladen
bara ~13 g/m². Med bladen som föda blir tuggan därefter: 0,7 mg vid 1 kg och
omkring 3 g/h. **Kvaliteten löses av bladen, men mängden blir då florans
stående massa, som redan ligger på 46 g/m² mot gräsmarkens 100–400**
(`docs/varldens-skala.md` §9). En SLA med källa kräver att `light_input`
förankras om, mot verklig primärproduktion. Det är en egen patch i floran.

**Ordning, en ändring per commit:**

1. ~~**Mätning:** bladmassa per yta under dagens formler.~~ Klart 28 november,
   se nedan. Den åtkomliga andelen efter höjd kan mätas först med steg 4.
2. ~~**Bladen som tillstånd**~~ (0260, bitidentisk). Representationen är
   bladunderskottet `D`, se KRONIKA.
3a. ~~**Betet tar bladen**~~ (0261): alla fem frön lever vid månad 150, och
    kropparna krymper. Se KRONIKA.
3b. ~~**Återväxten går till bladen**~~ (0262): fyra frön av fem lever, och
    kropparna krymper mindre. Se KRONIKA.
4. **Höjden i meter, kronan och djurets räckvidd.** Dynamik. Kräver källor
   för `a`, `b` och `c`.
5. ~~**Försök 0260 igen:** aptiten ur tarmen.~~ Klart som 0263: aptiten är
   3–6 % av kroppen per dygn, grundarna är sårbara, och boomen och kraschen står
   kvar. Se KRONIKA.
6. **I floran, parallellt eller före 4:** SLA ur Wright m.fl. 2004 och
   `light_input` mot primärproduktion. Ljuspasset läser höjden i meter.

**Mätt (steg 1)**, `runs/atplats-geometri/probe.py`, `f6-256` frö 1, tick 0,
blad = `skott · (1 − s)`, refugen `meristem · rot` tagen ur bladen:

```
per planta        blad p50 0,25 kg (p10–p90 0,12–0,47), stam 0,34 kg
                  bladandel av skottet 0,43 (0,23–0,62)
                  åtkomliga blad 0,19 kg, mot dagens åtkomliga 0,56 kg
per bebodd cell   blad 12,9 g/m² (5,5–19,3), åtkomliga blad 9,8 g/m²
tugga och intag   1 kg: 0,7–0,9 mg, 2,9–3,5 g/h;  2 kg: 1,2–1,4 mg, 4,7–5,7 g/h
```

Med bladen som föda (smältbarhet ~0,7) behöver ett djur på 0,92 kg omkring
32 g per dygn för förbränningens 358 kJ. Vid 3 g/h tar det ~11 h av 14,5
vakna, på orörd mark vid start. Det ryms men knappt, och mängden blir det som
binder (punkt 5).

**Mätt inför steg 4 (29 november)**, samma prob, tick 0. Höjden ur Niklas &
Enquist 2001, `L = 2,58 · M^0,264` m med M i kg torrsubstans (figur 1B,
`refs/niklas-2001.pdf`; träd för sig `3,71 · M^0,345`). Bladen läggs jämnt från
marken till toppen, det mest generösa antagandet för djuren:

```
plantans höjd ur hela massan     p50 2,77 m (2,57–2,94)
              ur skottets massa  p50 2,28 m (1,98–2,56)
fröets höjd (7 g / 157 g)        0,70 / 1,58 m
kropp   räckvidd   åtkomlig andel av bladen   åtkomliga blad per bebodd cell
0,3 kg  0,09 m     3,1–3,7 %                  0,30–0,36 g/m²
1 kg    0,13 m     4,6–5,6 %                  0,45–0,53 g/m²
2 kg    0,16 m     5,8–7,1 %                  0,57–0,67 g/m²
```

**Med en uppmätt allometri når djuren nästan inga blad**, en tjugondel av det
0261–0263 bygger på. Orsaken är att modellens planta inte är en verklig planta:
en planta på 1,3 kg med 46 m² bladarea (specifik bladarea 182 m²/kg, punkt 5)
har en verklig växts massa men tio gånger dess bladyta. Höjd, massa och bladarea
är inte kalibrerade mot varandra. Steg 4 kan därför inte byggas med källor
förrän steg 6 (bladarean och ljusinkomsten ur källor) har gett plantan
verkliga proportioner. Annars blir höjden antingen fiktiv eller dödlig för
faunan. **Ordningen bör vändas: steg 6 före steg 4.** Användarens beslut.

**Mätt efter 0344 (4 december):** blockeringen är borta. Höjden kommer
nu ur stjälkens mekanik och skottets höjdlocus (10.11), inte ur Niklas &
Enquists massallometri. Mätt i slutläget i `runs/p344` (frö 1 och 2,
omkring 343 000 plantor): höjden är 0,27 / 0,58 / 1,2 m (p10 / p50 / p90).
Bladen ligger jämnt från marken till toppen som i ljuspasset (`c = 1`, ingen
krona än). Andelen av bladen, viktad efter bladmassa, under djurets
räckvidd blir:

```
kropp    z_r = r_n (vågrät räckvidd)   z_r = huvudet sträckt (förlagan)
0,3 kg   0,09 m   19 %                 0,22 m   48 %
1 kg     0,13 m   28 %                 0,33 m   67 %
2 kg     0,16 m   36 %                 0,43 m   76 %
```

Mot 3–7 % före 0344 är det en verklig begränsning men inte dödlig. Hur
högt djuret når (`z_r`) är anatomi och står i `docs/djurens-anatomi.md` 3,
och betet som läser det i `docs/synens-axlar.md` §10b, *Räckvidden uppåt*.
Kvar på florans sida:

- **Var betet har tagit.** Formeln ovan ger en andel men minns inte att de
  nedre bladen redan är uppätna. Om de korta djuren ska lämna toppen åt de
  höga behöver plantan veta hur högt den är avbetad, en storhet per planta
  med betet som skrivare. Kanske kan bladunderskottet `D` bära den, om
  underskottet läggs nedifrån.
- **Höjden blir ett skydd mot betet** utöver ljuset. Det ändrar avvägningen
  i 10.11b och vad de låga strategierna kostar.

**Kronan härleds ur ljuset (användarens beslut 28 november).** Ingen
kronkvot som konstant. De nedre bladen fälls där de står i för djup skugga,
vilket kräver bladens fördelning i höjd också i ljuspasset (steg 4).

**Källor som behövs** (`refs/README.md`): Wright m.fl. 2004, Niklas & Enquist
2001, Moles m.fl. 2009, Poorter m.fl. 2012 (fördelningen mellan blad, stam och
rot mot plantans storlek).

### 10.2 Bladens yta och ljusets inkomst (steg 6) — *Förslag* (29 november)

**Varför först.** Steg 4 (höjden) kan inte byggas med källor förrän plantan
har verkliga proportioner (10.1, mätt 29 november). Två kalibrerade tal bär
florans geometri:

```
leaf_area_per_kg   182 m² per kg blad    verklighet 1/LMA: LMA 14–1 500 g/m² (Wright m.fl. 2004),
                                         alltså 0,7–70 m²/kg, för örter och gräs kring 15–25
light_input        1,5 kg vävnad per cell och månad, ett tak som delas efter bladarea;
                   180 g/m² och år, gräsmarkens låga ände
```

De två är satta mot varandra så att en groddplanta hinner växa snabbare än sitt
förnafall (kommentaren vid `leaf_area_per_kg`). Bladytan är alltså uppblåst
för att ljustaket per cell ska fyllas av lite massa.

**1. Bladens massa per yta ur Wright.** `SLA = 1 / LMA`, med LMA i
storleksordningen 50 g/m² för örter (Wright m.fl. 2004 ger intervallet
14–1 500 g/m². Medianen per växtform står i tilläggsmaterialet, som inte
finns i `refs/`). Det ger 20 m² per kg blad, nio gånger mindre än i dag.

**2. Ljuset ur instrålningen, inte ur ett tak per cell.** Florans inkomst i
kol följer Monteiths samband:

```
inkomst = ε · PAR · (1 − exp(−k · Λ))        delad på plantorna efter blad · skugga
PAR       fotosyntetiskt aktiv strålning ur världens position och årstid
          (latitud, solens höjd, dagslängd; ~45 % av globalstrålningen)
ε         ljusutnyttjandet, i storleksordningen 1–3 g torrsubstans per MJ PAR
          (Monteith 1977) — källa behövs
k         0,3–0,5 i gräsbestånd, över 0,7 i ört- och buskbestånd (Monsi & Saeki
          1953, tabell 5 och s. 553 i översättningen, `refs/monsi-1953.pdf`); dagens
          0,5 ligger i gräsgruppens övre ände
```

`light_input` utgår. Taket per cell blir instrålningen, som finns i världen
redan genom klimatet, och fotoperioden (förslag 7022) faller ut ur samma
astronomi. ~~Vid 48° är PAR omkring 900 MJ/m² och år~~ — fel med en faktor
två, se 10.2a: PAR är 1 900–2 100 MJ/m² och år.

**3. Vad det gör med floran.** Med nio gånger mindre bladyta per kilo måste en
planta bära nio gånger mer bladmassa för samma ljus. Med en inkomst som är
3–4 gånger högre bör den stående massan stiga från 46 g/m² mot gräsmarkens
100–400. Det är förutsägelsen att mäta. Groddplantans problem, som SLA-talet
löste, kommer tillbaka: med verklig SLA och samma fröstorlek är bladytan liten.
Det är verklighetens problem också, och fröets storlek (Smith–Fretwell, redan
byggt) är svaret. Utfallet ska mätas, inte kalibreras bort.

**4. Kalibreringar som faller.** Allt som satts mot `light_input` och
`leaf_area_per_kg`: `water_per_kg` (kalibrerad så att vatten och ljus binder
jämförbart), `ESTABLISH_CROWD`, förnafallets takt (satt vid s = 0,78),
insvängningen och sådden. Varje mätpunkt i avsnitt 13 måste mätas om. Steget
är därför florans största sedan 4b.

**5. Bladekonomin, senare.** Wright visar att bladets livslängd växer som
LMA^1,71 och att halten kväve och fotosyntesen per massa sjunker med LMA. Det
är en naturlig läsare för strukturandelen: sega blad har hög LMA, lever länge,
är fattiga på kväve och dålig föda. Modellen har i dag `s` som hela plantans
sammansättning och bladen som rent labila (10.1). Bladekonomin skulle ge
bladen en egen struktur. Det är ett eget steg efter 6.

**Ordning, en ändring per commit:**

1. **Mätning:** instrålningen ur världens position (finns klimatet redan?),
   och vad dagens ljuspass ger i kg per m² och år i jämvikt (`runs/flora-utan-fauna`).
   Ingen kod.
2. **Instrument:** inkomsten enligt Monteith i skugga, bredvid dagens, i
   `f6-256-utan-fauna` till jämvikt. *Byggt i 0265*: absorberad PAR med
   modellens och Wrights bladyta, och tillväxten som integral, i världsloggen.
3. **Dynamik:** ljuset ur PAR och ε, `light_input` utgår. *Byggt i 0267.*
4. **Dynamik:** SLA ur Wright. *Byggt i 0268*: 2,2 cellareor per B_K, alltså 20 m²/kg.
5. **Ommätning** av florans mätpunkter, 300 månader utan fauna, och sedan
   faunan.

Steg 3 och 4 ändrar båda ljusets nivå och kan var för sig ge en flora som
inte bär sig. **Beslutat (användaren, 28 november):** två commits, ljuset
först. ε ska förankras i en annan källa än Monteith 1977, och användaren
söker en.

**Källorna, lästa 28 november.**

- **Monsi & Saeki 1953** (`refs/monsi-1953.pdf`, engelsk översättning i
  *Ann. Bot.* 2005; sidorna nedan är översättningens). Ljuset avtar som
  `I = I0 · exp(−K F)` (ekv. 1). Tabell 5 har 40 bestånd: `K` 0,2–0,5 i
  gräsbestånden (*Miscanthus*, *Phragmites*), 0,5–0,9 i ört- och
  buskbestånden och över 1 i tätbladiga (*Petasites* 1,4). Bladarealindex 4–7
  i ört- och gräsbestånden, och 2–3 % av ljuset når marken (s. 553). Både
  `k` och skillnaden mellan gräs och örter har nu källa. Skillnaden följer av
  bladens lutning (Fig. 7), som modellen inte har.
- **Scurlock m.fl. 2002** (`refs/scurlock-2002.pdf`, tabell 6) ger målet för
  ovanjordisk nettoprimärproduktion i g/m² och år. Kall stäpp: 69–330,
  medel 188. Torr tempererad stäpp: 18–986, medel 388. Fuktig tempererad
  gräsmark: 197–1 072, medel 508, med Tullgarnsnäset vid Södertälje på 361.
  Med rötterna blir den totala produktionen 700–2 000. Andelen under jord
  ligger på 0,46–0,95 (tabell 5 och texten intill). Dagens tak på 180 ligger i den kalla stäppens
  nivå, och Monteith-räkningens 670 ligger inom den fuktiga gräsmarkens
  intervall.
- **Ljusutnyttjandet ε ur Ruimy m.fl. 1995** (`refs/ruimy-1995.pdf`), som
  ersätter Monteith 1977. Översikten ger tre tal:
  1. **Monteith 1977:s 3 g torrsubstans per MJ absorberad PAR.** Den är
     konstant över grödor och klimat i England, med årlig nettoproduktion
     mot årlig absorberad PAR (s. 17, andrahandscitat).
  2. **Naturlig vegetation har lägre och mer varierande ε än grödor**
     (s. 17, med hänvisning till Ruimy m.fl. 1994, som inte finns i `refs/`).
  3. **Mätta CO2-flöden över slutna bestånd.** De dagliga dataseten är
     linjära med lutningen 0,020 mol CO2 per mol fotoner (tabell 2.2, n = 66).
     Gräsmarkernas initiala lutning i timdata är 0,025 och grödornas 0,056
     (tabell 2.1). Med 4,57 mol fotoner per MJ PAR (McCree, enligt
     `refs/noriegagardea-2021.pdf`) blir 0,020 mol/mol lika med
     1,1 g kol per MJ, alltså omkring 2,4 g torrsubstans vid 45 % kol. Kolets
     andel saknar källa. Flödet är mest nettoutbytet över ekosystemet dagtid
     och alltså inte nettoprimärproduktion.

  ε för en naturlig gräsmark ligger alltså under grödornas 3 g/MJ.
  **Beslutat (användaren, 28 november): ε = 2,4 g torrsubstans per MJ
  absorberad PAR**, ur flödena i punkt 3, med deras förbehåll.
- **PAR-andelen av globalstrålningen** har nu källa i mätningar:
  - 0,433 ± 0,044 vid Lindenberg, 52°N, över åtta år
    (`refs/morenocuenca-2025.pdf`, sammanfattningen);
  - 0,446 i Grekland, med 0,462 på sommaren och 0,432 på hösten
    (`refs/proutsos-2022.pdf`);
  - 0,40–0,55 i översikten (`refs/noriegagardea-2021.pdf`).

  Alla tre är i energienheter. Skuggan i 0265 använder 0,48, alltså tio
  procent för högt, men det påverkar bara instrumentet.
- **Solskenskvoten** `n/N` i Ångströms formel är klimat. **Beslutat
  (användaren, 28 november):** den ska härledas ur världens läge i
  `klimat.py` innan 6.3 byggs, och inte vara en fri parameter. Det finns två
  vägar, och båda kräver underlag:
  1. **Anpassning mot klimatnormaler**, på samma sätt som temperaturen:
     solskenstimmar vid de sjutton stationerna i `klimat.py`. Anpassningen är
     samtidigt en prövning. Faller residualen lika stort som för nederbörden,
     som `klimat.py` avstår från att härleda eftersom spridningen inom en
     breddgrad är större än signalen, då bär läget inte solskenet.
  2. **Hargreaves strålningsformel** (FAO-56 ekv. 50, s. 60, `refs/allen-1998.pdf`):
     `Rs = kRs · √(Tmax − Tmin) · Ra`, med `kRs` ≈ 0,16 i inlandet och
     ≈ 0,19 vid kusten. `kRs` följer kontinentaliteten och har källa, men
     dygnets temperaturspann saknas i modellen och behöver en egen regel med
     källa.

### 10.2a Mätning 6.1: inkomsten i dag och instrålningen — *Mätt* (28 november)

Utan kodändring. Produktionen är läst ur `runs/flora-utan-fauna`
(`f6-256-utan-fauna`, frö 1, månad 400–600, `dt = 0,02` före dygnsticket;
0250 mätte samma förlopp med dygnstick). Världsloggens värden per tick
(`flora_dM_growth`, `flora_dispersed_mass`) är medel av en post var
annan månad. Det är ett stickprov, inte en integral. Bindningen är hämtad ur
mätningen av vad som binder floran per cell, `runs/flora-bindning` (KRONIKA.md).

**Floran använder en sjättedel av ljustaket.**

```
                                    g/m² och år (land)
ljustaket, light_input 1,5            180
tillväxt i kropp                       23
frömassa                                5
summa, ungefär nettoproduktionen       28
Scurlock 2002, ovan jord               69–1 072 (fuktig gräsmark, medel 508)
stående massa                          46 g/m²
```

Det som binder är näringen: 63 % av plantorna och 44 % av massan. Ljuset
binder 17 % av plantorna och vattnet 20 %. Bland näringsfallen är tillgången
i marken det som binder i 83 %, inte rötternas förmåga.

**Näringen i världen är två till tre tiopotenser för liten.** Näringen är i
praktiken kväve: 3,3 % i labil vävnad och 0,2 % i struktur, enligt
`NUTRIENT_PER_KG_LABILE` och `_STRUCT` i `phenotype.py`. På land ligger
0,19 g/m² fritt i marken, 0,54 i floran och 0,62 i förnan, sammanlagt
1,35 g/m². Upptaget är 0,43 g/m² och år, alltså 1,5 % av produktionen, och
det är en rimlig kvävehalt. En verklig gräsmark med 300 g/m² stående massa
bär 5–15 g kväve i växterna. Den har dessutom ett organiskt markförråd på
storleksordningen hundratals g/m² som mineraliseras med några procent om
året. Det förrådet ger 5–20 g/m² och år, alltså 10–50 gånger modellens
upptag. Dessa tal är inte lästa ur någon källa i `refs/` och behöver en
innan de används. Förnan på 130 g/m² organiskt material är modellens enda
markförråd. Humus saknas, vilket stämmer med markmodellens lista över det
som fattas (KRONIKA.md, markmodellen).

**Instrålningen ur astronomin vid 48°.** Den extraterrestriska strålningen
`Ra` ur FAO-56 (Allen m.fl. 1998, ekv. 21, inte i `refs/`) är 9 190 MJ/m² och
år, 8,6–41,9 MJ/m² per dygn. Med Ångström–Prescott `Rs = (0,25 + 0,5 · n/N) ·
Ra` (FAO-56 ekv. 35) och solskenskvoten 0,35–0,45 blir globalstrålningen
3 900–4 400 MJ/m² och år. PAR (48 % av den) blir 1 900–2 100, varav
1 300–1 500 under april–september. Solskenskvoten och PAR-andelen behöver
källor (FAO-56 och till exempel McCree 1972).

**Latituden är en parameter i scenariot** (`varld.latitud`; scenarierna
använder 25, 30, 48 och 60), och PAR ska räknas ur den, aldrig sättas fast.
Talen ovan gäller f6-256. Med samma solskenskvot 0,4 blir det:

```
latitud     Ra          PAR, år      PAR per dygn, min–max
           MJ/m²·år     MJ/m²·år     MJ/m²
   0       13 150        2 840        7,2–8,2
  15       12 710        2 750        6,1–8,3
  30       11 490        2 480        4,3–8,9
  48        9 190        1 980        1,9–9,0
  60        7 370        1 590        0,5–8,9
  70        6 120        1 320        0–9,2  (polarnatt)
```

Sommarens toppvärde per dygn är nästan detsamma på alla latituder. Det som
skiljer är vinterns djup och årets summa. Solskenskvoten är också klimat och
borde följa kontinentaliteten och latituden, inte vara en konstant. Det är
en fråga för klimat.py, som redan äger regeln för temperaturen.

**Vad det betyder för steg 6.** Förutsägelsen i punkt 3 ovan, att den
stående massan stiger när ljuset höjs, förutsätter att ljuset binder. Det gör
det för en sjättedel av plantorna. Med Wrights bladyta blir bladarealindex
omkring 0,1 vid dagens massa, ljusfångsten 5 % och Monteiths inkomst ungefär
`1,5 · 2 000 · 0,05 ≈ 150` g/m² och år. Det är fortfarande fem gånger det
floran producerar. Steg 6 gör alltså ljuset rätt, men det höjer inte
produktionen. Det är näringens kretslopp som håller floran på en tiondel av
en gräsmark. Den saknade mekanismen är troligen markens organiska förråd,
och den hör till markmodellen (`docs/geologin-och-vattnet.md` 7), inte till
bladen.

### 10.2b Skuggan i jämvikt (0265) — *Mätt* (28 november)

`f6-256-utan-fauna`, frö 1, 9 131 tick (300 månader) med dygnstick,
världspost varje månad (`runs/p265-skugga`, analys `analys.py`).
Invariantsviten är godkänd. Värdena är integraler, inte stickprov, normerade
med den verkliga tiden i årsfönstret (rättat 29 november: fönster med elva
poster gav för låga årsvärden).

```
år    produktion   PAR        fångst          fångst        stående   ljusbundna
      g/m²·år      MJ/m²·år   modellens SLA   Wrights SLA   g/m²      plantor
 0       29,3       2 003        0,61            0,11          54        0,10
 4       23,0       2 009        0,34            0,06          40        0,10
10       24,6       1 977        0,30            0,05          44        0,17
16       25,7       1 981        0,32            0,05          47        0,18
23       24,6       1 975        0,30            0,05          46        0,17
```

- **Produktionen är 23–26 g/m² och år.** Integralen bekräftar
  stickprovets 28 i 10.2a.
- **Ljusfångsten är 30 % med modellens bladyta och 5 % med Wrights.**
- **Det implicita ljusutnyttjandet** (produktionen delad med den absorberade
  PAR) är 0,04 g per MJ med modellens bladyta och 0,24 med Wrights. Verkliga
  bestånd ligger kring 0,5–1,5 g per MJ absorberad PAR. Det talet saknar
  källa i `refs/` och väntar på ersättaren för Monteith. Även med Wrights
  bladyta omsätter floran alltså en bråkdel av det ljus den fångar. Ljuset
  binder inte, och 10.2a står sig.
- **Produktionen har ingen årstid.** De sista fem åren ligger den på
  1,85–2,49 g/m² per månad året runt, högst kring vårdagjämningen och vintern
  och lägst vid midsommar, medan PAR varierar från 60 till 278 MJ/m² per
  månad. Ljustaket `light_input` är konstant över året, och ingen annan
  resurs följer solen. En verklig gräsmark vid 48° växer mest i april–juli.
  Steg 6.3 ger produktionen en årstid via PAR, men bara där ljuset binder.

### 10.2c Solskenskvoten ur läget — *Mätt* (28 november)

Utan kodändring. Underlaget är CRU CL 2.0 (New m.fl. 2002,
`refs/new-2002.pdf`): normaler för 1961–90 på ett rutnät med 10
bågminuters upplösning över land. Data ligger i `runs/hamtat-cru` och
skriptet i `runs/solsken/anpassa.py`. 427 698 rutor mellan 15° och 70°,
viktade efter area.

**Kontinentaliteten per ruta** räknas ur klimat.py:s egen amplitudformel,
inverterad: `k = (T_amp / sin|φ| − 4,51) / 21,73`. Därmed betyder `k`
samma sak i anpassningen som i modellen. En värld med ett givet `k` har
just den årsamplitud som rutorna med samma `k` har.

**Hargreaves väg är cirkulär.** Dai m.fl. 1999 (`refs/dai-1999.pdf`) visar
att molnen bestämmer dygnsspannets geografi. Dygnsspannet kan därför inte
ge molnigheten utan att molnigheten redan är känd.

**Solskenet bärs av läget, nederbörden inte:**

```
                         spridning   efter latitud   efter latitud + k
solskenskvot n/N           0,165      0,104 (R² 0,60)   0,092 (R² 0,69)
ln(årsnederbörd)           1,18       1,17  (R² 0,02)   1,02  (R² 0,26)
```

Restfelet 0,09 är storleken på det ett läge inte kan veta, på samma sätt
som temperaturens 2 °C. Med samma form som temperaturens årsmedel i
klimat.py, `n/N = 0,606 − 0,942 x + k (0,231 − 0,209 x)` där
`x = (φ/100)²`, ligger medelfelet per tiogradersband under 0,035. Former
med fler termer minskar restfelet bara från 0,092 till 0,091.

**Utfallet:**

```
latitud   k-tertil:  låg (<0,60)   mitten        hög (>0,83)
15–25°               0,62 ± 0,10   0,73 ± 0,11   0,78 ± 0,06
35–45°               0,56 ± 0,09   0,60 ± 0,10   0,63 ± 0,05
45–55°               0,39 ± 0,07   0,45 ± 0,08   0,53 ± 0,09
55–65°               0,33 ± 0,07   0,36 ± 0,05   0,40 ± 0,04
```

För f6-256 (48°, k 0,55) ger formen 0,49. Rutorna där visar 0,43 ± 0,07, så
västra Europa är molnigare än läget ensamt säger.

**Solskenet har en egen årstid på mellanbreddgrader.** Vid 48° och k 0,55
ligger kvoten på 0,22–0,27 i december och januari och på 0,60–0,61 i juli
och augusti, alltså nästan tre gånger högre. Vid 25–35° är den nästan
konstant. En konstant över året överskattar vinterns ljus och underskattar
sommarens. Årets globalstrålning blir 6 % lägre med konstanten än med
månadsprofilen (4 270 mot 4 540 MJ/m²).

**Förbehåll:** rutorna är inte höjdkorrigerade. Månadsmedlet av
solskensandelen är oviktat. Normalerna gäller 1961–90.

**Byggt i 0266** (användarens beslut 29 november: med årstid). Årsmedlet har
formen ovan. Årstiden är den första harmoniska svängningen, anpassad med sex
termer i `|φ|/100` och `k`, eftersom formen med fyra termer underskattade
amplituden med en faktor 2,5. Restfelet i månadsvärdena är 0,117, mot 0,137
utan årstid. Vid 48° och k 0,55 går profilen från 0,37 till 0,60, mot
observerade 0,22–0,61. Amplituden underskattas alltså fortfarande i maritimt
klimat. `klimat.solskenskvot` och `klimat.par_dygn`; PAR-andelen är 0,433.

### 10.3 Höjden efter steg 6 (steg 4, omskissad) — *Förslag* (29 november)

**Höjden ur Niklas & Enquist 2001**, `L = 2,58 · M^0,264` m (alla växter) och
`3,71 · M^0,345` för träd. Med verkliga proportioner ändras plantans
storlek, men inte nödvändigtvis åt rätt håll för djuren. En gräsmark på
300 g/m² består av många små plantor på gram, alltså 0,3–0,8 m enligt
sambandet. Det är fortfarande över räckvidden för ett djur på 0,3–2 kg
(0,09–0,16 m).

**Det som saknas är stjälkens styvhet.** Små växtätare betar högt gräs: de
drar ned stråna eller biter dem i basen. Höjden skyddar inte en ört, men den
skyddar ett träd. Höjden är alltså ett försvar bara för styva stammar, och
styvheten är strukturandelen.

**Två storheter, ingen växtklass** (användarens synpunkt 28 november).
Djuret måste nå upp till bladen på en planta med vedartad stam och krona,
men på gräs, örter och buskar vars bladverk börjar vid marken kan det börja
där det står. Busken är fallet som saknades i den första skissen: styv, men
med blad ända ned. Alla tre fallen ryms i stjälkens styvhet och kronans bas:

| | stjälken | kronans bas | djuret når |
|---|---|---|---|
| gräs, ört | böjs (låg `s`) | vid marken | allt; stjälken dras ned |
| buske | styv (hög `s`) | vid marken | bladen under `z_r` |
| träd | styv (hög `s`) | över `z_r` | ingenting |

```
åtkomlig andel = 1                                         om stjälken böjs
               = bladens andel mellan kronans bas och z_r  om den är styv
```

med bladen jämnt fördelade mellan kronans bas `z_b` och toppen `L`, alltså
`max(0, min(z_r, L) − z_b) / (L − z_b)` för en styv stam. En buske på 1 m med
blad från marken ger ett djur som når 0,15 m ungefär 15 % av bladen; ett träd
med kronan från 3 m ger noll.

Ingen av storheterna är ett nytt locus:

- **Styvheten** är strukturandelen, som redan ärvs. En gräns i `s` vore en
  heuristik. Mekanismen ur Niklas 1992 (`refs/niklas-1992.txt`, som är text
  utan sidnummer och vars tabeller och ekvationer delvis har fallit bort) har
  tre led:
  1. **Vävnadens styvhet som blandning.** Stjälkens elasticitetsmodul är en
     volymviktad blandning av hård och mjuk vävnad, med Voigt som övre gräns
     och Reuss som undre (kap. 7, ekv. 7.18–7.19). Strukturandelen `s` är
     den hårda vävnadens andel:
     `E(s) ≈ s · E_hård + (1 − s) · E_mjuk`.
  2. **Talen.** För mjuk vävnad mäter Niklas parenkym till 8 MN/m² vid
     turgortrycket 0,31 MPa och 19 MN/m² vid 0,67 MPa (kap. 6). Växande
     meristem ligger på 19–40 MN/m². För hård vävnad ger han
     ormbunksbladskaft på 5,1 · 10¹⁰ N/m², nära torr cellulosa. Trä längs
     fibrerna står i tabell 6.4, som saknas i textlagret. Skillnaden är tre
     tiopotenser, och det är den som gör `s` till en verklig strömbrytare
     mellan böjlig och styv.
  3. **Böjningen mot djuret.** En inspänd stjälk med längden `L` som dras
     i toppen med kraften `F` böjs `δ = F L³ / (3 E I)`, där
     `I = π R⁴ / 4` (kap. 3). Djuret når bladen om stjälken går att dra ned
     till räckhöjden, alltså om `δ ≥ L − z_r` vid den kraft djuret kan ta i
     med. Stammens radie `R` följer av att stammen ska bära sin egen vikt.
     Den kritiska längden växer som `(E/ρ)^(1/3) · R^(2/3)` (Greenhill
     1881, Niklas ekv. 8.10), och den formen mäts upp i 576 nordamerikanska
     träd, med en säkerhetsfaktor omkring 4 (kap. 8).

  Det som saknas för att bygga är djurets dragkraft mot kroppsmassan. Det
  kräver en källa i faunans mekanik och är ett tal att leta fram.
- **Kronans bas** följer av ljuset (nästa stycke). Blad i för djup skugga
  fälls, så en ensam buske behåller bladen ned till marken medan ett bestånd
  skuggar ut sina nedre grenar och får stam. Samma planta kan vara buske i
  det öppna och träd i skogen.

Klasserna behövs inte i dynamiken och sätts aldrig; vill man se dem, i en
logg eller en bild, kan de avläsas i efterhand ur `s` och `z_b`. Det följer
11 (inga artgränser).

**Kronan ur ljuset** (användarens beslut): ljuspasset delas i skikt efter
höjd. Bladen i ett skikt där ljuset understiger kompensationspunkten fälls.
Låga plantor under höga står i skugga, och det ger skiktningen och habitaten
i 10.1 punkt 4.

Källan är Monsi & Saeki 1953 (`refs/monsi-1953.pdf`). Den ger både talet och
mekanismen:

- **Talet.** Kompensationspunkten över ett dygn är 3,7 % av fullt ljus för
  solblad och 1,1 % för skuggblad. Per timme är den 1,3 % och 0,5 % (s. 559,
  Fig. 8; decimaltecknen har fallit bort i textlagret).
- **Mekanismen.** Under den höjd där bladens fotosyntes bara täcker deras
  andning bidrar bladen inte till produktionen, *"or they will be shed in
  time"* (s. 564). Bladarean ovanför den höjden är beståndets optimala
  bladarealindex `F_opt`, som bestäms ur ljuset, `K` och bladets ljusrespons
  (ekvationen före ekv. 13). Kronans bas är därför inte en konvention som
  läggs ovanpå modellen, utan det djup där ljuset når kompensationspunkten.

**Ordning efter steg 6:** mätning av höjd och åtkomlig andel med de nya
proportionerna, sedan kronan, sedan styvheten. Kronan går först eftersom
busken och trädet skiljs åt först när kronans bas finns. Utan den är varje
styv planta en buske med blad från marken, och det felet är det försiktiga:
djuren når hellre för mycket än för lite.

### 10.4 Antalet plantor: sådden, klonerna och kohorterna — *Förslag* (29 november)

**En planta är en genet, inte ett strå.** Medianplantan väger 0,4 kg, alltså
en tuva eller klon. Det är rätt nivå, eftersom selektionen verkar på
geneten. Skott och strån är moduler inom den och ska inte modelleras var
för sig.

**Antalet växer med sådden, inte med jämvikten** (0269, `runs/p269`). Med
tolv gånger större kväveförråd sådde `_seed_initial_flora` 3,7 miljoner
plantor på 1,3 kg, 0,68 s per tick på ledig maskin. Vid jämvikt, månad
240–300, fanns 335 000 mot 255 000 före 0269, alltså 32 % fler. Starten är
dyr och missvisande, eftersom massan faller från 714 till 120 g/m² på 200
månader.

**Starten ur en modell för jämvikten** (användarens beslut 29 november).
Startläget räknas fram ur världens förutsättningar av en egen modell. Det är
ingen sparad värld att starta om ifrån. Modellens parametrar lärs ur
tidigare körningars utfall och är desamma för alla celler och alla världar.
De multiplicerar fysiska drivare och är inga fasta tal per värld:

```
B_eq(cell) = min( a_L · ε · PAR · f(Λ),                    ljusets tak
                  a_W · vattentillförsel(cell) / water_per_kg,
                  a_N · kvävetillförsel(cell) · τ_N / kvävehalt )
```

- **Drivarna** räknas ur världen innan den körs. PAR kommer ur `klimat.py`.
  Vattentillförseln kommer ur nederbörd, uppströmsarea, lutning och
  vattenkapacitet. Kvävetillförseln är vittring plus kväve ur luften.
- **Parametrarna** `a_L`, `a_W`, `a_N` och några till, för plantstorlek,
  förna och fri näring, är få och dimensionslösa. Inga vikter per cell: det
  som skiljer cellerna åt är drivarna.
- **Lärandet:** efter en körning i jämvikt sparas sluttillståndet per cell
  med sina drivare som träningsdata. Det används aldrig som startvärde.
  Parametrarna anpassas mot alla celler i alla sparade körningar, och data
  från en äldre kodversion utesluts när dynamiken har ändrats. Parametrarna
  märks som anpassade, med ursprung: körningar och kodversion.
- **Prövningen:** driften under de första 100 månaderna i en körning som
  startar ur skattningen. Driften är också ett mätinstrument: driver en
  körning bort från sin skattning, finns det något modellen för jämvikten
  inte vet.
- Varje dynamikändring flyttar jämvikten, och parametrarna lärs då om.
  Strukturen visar direkt om ändringen flyttade vatten-, kväve- eller
  ljustaket.

**Ordning:**

1. **Instrument:** sluttillståndet per cell, alltså massa, antal plantor,
   storleksfördelning, förna, fri näring och markvatten, sparas tillsammans
   med drivarna. Det är bitidentiskt.
2. **Första anpassningen** mot fem frön av `f6-256-utan-fauna` efter 0270.
3. **Starten ur skattningen** i stället för sådden till näringen tar slut,
   mätt som drift.

**Mätt: första träningsdatan och anpassningen** (29 november, 0271,
`runs/p271/trana`, `anpassning/forsta.py`). `f6-256-utan-fauna`, fem frön,
300 månader, årsmedel för månad 288–300, 50 012 landceller utan sjö.

- **Massan i en enskild cell är nästan bara brus.** Samma cell korrelerar
  0,02 mellan fröna, eftersom omkring fyra plantor per cell och en eller två
  stora avgör massan. Det som går att förutsäga är väntevärdet givet
  drivarna och fördelningen kring det. Starten måste därför dra plantorna
  slumpvis ur skattningen, och modellen kan inte ge ett exakt värde per
  cell. Det stöder formen med gemensamma parametrar.
- **Vattnet är drivaren.** Rangkorrelationen med massan är 0,28 för
  markvattnet utan växter och 0,27 för höjd och orografi, som hänger ihop
  med vattnet. Kvävets vittring (−0,02) och uppströmsarean (0,02) betyder
  inget. Ljuset och kvävet ur luften är lika överallt i en värld och kan
  därför inte identifieras ur en enda värld.
- **Anpassningen av väntevärdet,** med `W` = markvattnet utan växter:
  `B = 20,45 · (W − 0,354)^0,41` kg per cell. Den träffar decilernas medel
  inom 1 % (6,5–10,0 kg) och totalmassan (412 000 kg per frö), och
  förklarar 2 % av variationen per cell, alltså taket. Formen är
  empirisk: tröskeln och exponenten är anpassade, inte härledda.
- **Det övriga utfallet:** den fria näringen följer vattnet åt andra hållet,
  3,5 kg per cell i torra celler och 1,0 i blöta, eftersom vattenbundna
  plantor inte tar upp kvävet. Antalet plantor är 3,8–4,7 per cell och förnan
  omkring 25 kg per cell, båda svagt beroende av vattnet.

**Byggt i 0272: starten ur skattningen** (`flora.sadd: jamvikt`,
`scenarios/arkiv/f6-256-utan-fauna-jamvikt.yaml`). `jamvikt.skatta` ger
väntevärdena per cell ur `jamvikt_parametrar.yaml`. `_seed_flora_jamvikt`
drar sedan ett Poisson-antal plantor per cell, med massorna ur den uppmätta
storleksfördelningen (51 kvantiler av massa genom medel, eftersom en
lognormal överskattar svansen, som redan är avhuggen vid vuxenmassan),
klämda vid vuxenmassan. Cellen får också skattad förna och fri näring.
Egenskaperna dras som vid vanlig sådd. Skattningen klämmer `W` till
träningens intervall och varnar utanför det. `liten6`, med sitt `W` på 0,24,
ligger helt utanför och får en skattning som inte gäller.

**Mätt** (`runs/p272`, `drift.py`; fem frön, 300 månader, mot `runs/p271/trana`
med samma dynamik och gammal sådd):

- **Starten** lägger ut 403 000 kg mot skattade 412 000 i 218 000 plantor, mot
  3,7 miljoner plantor förut. Uppstarten tar 14 s mot 130, och körningen går
  på 58 ms per tick mot 217.
- **Driften under månad 0–100,** avvikelse från den gamla jämvikten: massa
  49 % (165 % med gammal sådd), produktion 47 % (69), kväve 10 % (12), fri
  näring 8 % (45), antal plantor 24 % (480).
- **Körningen hamnar inte i den gamla jämvikten.** Massan faller från 64 till
  33 g/m² på fem år och stiger sedan till 76 vid år 22. Produktionen slutar på
  50 g/m² och år mot 38, med 344 000 plantor mot 204 000, och strukturandelen
  stannar på 0,58 mot 0,69. **Den gamla jämvikten var formad av startens
  transient:** den överfulla såddens avdöing valde fram seg vävnad, och en lugn
  start behåller den snabba. Floran har minst två tillstånd beroende på
  historien. Raset i början har samma orsak: jämviktens massa med startens
  egenskaper.
- Efter 25 år driver den nya körningen fortfarande (massan stiger, den fria
  näringen sjunker från 17,5 till 9,7 g/m²).

**Följder:**

1. Modellen för jämvikten måste skatta egenskaperna också, åtminstone
   strukturandel och rotandel, annars startar plantorna i fel tillstånd.
2. Träningsdatan ska komma från körningar som själva startat ur
   skattningen. En överfull sådd ger ett annat tillstånd, så p271 är inte rätt
   facit.
3. Att jämvikten beror på historien är ett fynd i sig. Det behöver mätas,
   till exempel om tillstånden konvergerar på längre sikt, innan modellen kan
   sägas skatta *en* jämvikt.

**Vad det betyder för lärandet:** fem frön av samma scenario delar terräng och
inställningar och ger ingen ny spridning i drivarna. För att parametrarna ska
kunna gälla i alla världar måste träningen spänna över inställningarna:
latitud, bördighet, kväve ur luften och terräng. Fröna behövs bara för att
skatta bruset.
4. **Klonal tillväxt för gräs och örter.** En genet breder ut sig genom skott
   in i grannceller i stället för att sätta frön, och blir en slot med
   anspråk på flera celler. Anspråksraderna (`flora_claims`) finns redan. Det
   minskar antalet slots där de är flest, och det är så gräs växer. Det ger
   också en strategiaxel (10.5) och berör frågan om vuxenmassan: en klon kan
   bli stor fast varje skott är litet.
5. **Superindivider** (en slot för n lika groddplantor; Scheffer m.fl. 1995,
   inte i `refs/`) bara om mätningen i punkt 1 visar att groddplantorna står
   för kostnaden. De kostar komplexitet i varje pass.

### 10.5 Hur olika strategier kan uppstå — *Förslag* (29 november)

**Varför floran blir en enda strategi** (7.4 och KRONIKA):

- Miljön varierar i fel skala. Näringsfläckarna är en till två celler, mindre
  än fröspridningen, och temperaturen är densamma överallt.
- Avvägningarna slår inte om. Egenskaperna räknas i en valuta, tillväxt, och
  strukturandelen kryper uppåt överallt (7.4).
- Vuxenmassan är död. Ingen planta når den: medianplantan väger 0,4 kg mot
  23 kg, så egenskapen kan inte väljas.

**Vad samexistens kräver:** olika strategier måste vinna på olika platser
eller vid olika tider, i en skala större än spridningen, eller så måste det
som är sällsynt få en fördel genom frekvensberoende.

**Vad 0269 ändrar:** vattnet binder 65 % av plantorna. Markvattnet varierar
i landskapets skala, med autokorrelationen 0,62 vid 16 celler och 0,35 vid
32 (KRONIKA, mätningen av vad som binder floran). Det är den första bindande
resursen som varierar grövre än fröspridningen. Topografin är flack (KRONIKA)
och kan bli en starkare betingelse senare.

**Mätt: egenskaperna längs vatten- och ljusgradienten** (29 november,
`runs/gradient`). `f6-256-utan-fauna`, frö 1, efter 0269, med sonden
`probe_gradient.py`, som omsluter kärnan och är bitidentisk. Ögonblicksbilder
togs av varje planta vid månad 288, 292 och 296 och jämförs med en nollnivå
vid månad 2. Nollnivån behövs eftersom höjden räknas ur rotandel och
strukturandel. Vid start förklarar höjdklassen därför 39 % av rotandelens
variation utan att någon selektion har verkat. Analysen ligger i `analys.py`.

*Vattnet delar bindningen men inte egenskaperna.* Månad 288, kvintiler av
cellens markvatten:

```
                 vattenbundna  näringsbundna  rotandel  strukturandel  frömassa
torrast              0,73          0,08         0,636       0,671        0,158
mitten               0,82          0,15         0,631       0,677        0,155
blötast              0,22          0,69         0,621       0,688        0,140
```

I torra celler binder vattnet och i blöta celler näringen, så gradienten finns
i landskapets skala. Egenskaperna rör sig åt rätt håll, med mer rot i torra
celler och mer struktur och mindre frön i blöta, men skillnaden är liten.
Gruppernas andel av variationen, η², är högst 0,006 för varje egenskap.
Rotandelen har gått från 0,50 till 0,63 överallt, oberoende av vattnet.

*Ljuset varierar knappt, eftersom beståndet är glest.* Cellens bladarealindex
är 0,25 i median, mot 2,9 vid start och 4–7 i Monsi och Saekis bestånd.
Skuggfaktorn är 0,83–0,98, och inom en cell får den lägsta plantan 93 % av
den högstas ljus (2,9 i bladarealindex gav 55 % vid start). Två tredjedelar
av plantorna är under halva cellens medelhöjd, med en medianmassa på 0,3 kg,
men de står inte i nämnvärd skugga. Ljuset binder 0–5 % av plantorna kring
vårdagjämningen och sommaren och 19 % vid månad 296, under vinterns låga PAR.
Det är den första årstid ljuset visar.

*Tolkning:* förutsättningen för vattnets del finns nu, en bindande resurs
som varierar grövre än fröspridningen, men selektionen svarar inte. Möjliga
skäl, inte mätta: spridningen blandar mer än gradienten skiljer,
egenskapernas inverkan på överlevnad och fröproduktion är svag, eller tiden
är för kort. Skuggans nisch kan inte uppstå förrän beståndet sluter sig. Det
kräver en produktion som vattnet och kvävet i dag inte bär, och därför
kommer kronan (10.3) och vattnets enheter före en skuggstrategi.

**Mätt: spridningen mot gradientens skala, och selektionen** (29 november,
`runs/selektion`). Samma körning som ovan, med sonden `probe_selektion.py`,
som är bitidentisk. Varje planta som levde vid månad 288 (367 000) följdes
till månad 300, med 88 000 etableringar knutna till sin mor.
Selektionsgradienterna β är Lande–Arnolds: relativ fitness, alltså
överlevnad plus antal rekryter, regresserad på standardiserade egenskaper
med log massa som kovariat, inom varje kvintil av markvattnet. Analysen
ligger i `analys.py`.

*Spridningen är kort, men markvattnet har mycket brus i cellskala.*
Avståndet från mor till barn är 1,0 cellbredd i median, 5,2 vid p90 och 14
vid p99. Markvattnets autokorrelation är 0,58 vid en cells avstånd, 0,30 vid
8 och 0,07 vid 32. 45 % av barnen hamnar i moderns vattenkvintil (slumpen
ger 20 %), men korrelationen mellan moderns och barnets markvatten är bara
0,24. Spridningen blandar alltså inte bort gradienten. Det som gör barnets
miljö svår att förutsäga är vattnets brus i cellskala, som till stor del är
växternas egen uttorkning (KRONIKA, mätningen av vad som binder floran).

*Selektionen är stark men lika överallt, och den gäller inte rötterna:*

```
β, överlevnad + rekryter     rotandel  struktur  fortplantning  log massa
torrast                        0,001    −0,055      0,112         0,418
mitten                         0,004    −0,070      0,114         0,335
blötast                        0,008    −0,001      0,045         0,177
```

- Storleken och fortplantningsandelen väljs starkt, starkare i torra celler.
- Strukturandelen är en avvägning: den sänker rekryteringen (β −0,43) och
  höjer överlevnaden (+0,06), lika i alla kvintiler.
- **Rotandelen är inte under selektion någonstans** (|β| < 0,02), varken i
  torra eller blöta celler. Det är därför egenskaperna inte delar sig.

*Trolig orsak, ur koden och inte mätt:* vattnet delas efter rotarea, så fler
rötter ger mer vatten. Men vattnet begränsar bara kroppens tillväxt.
Fortplantningen betalas ur näringsinkomsten (`flora_repro_alloc` av
upptaget) och kolpoolen (ljuset). En vattenbunden planta fortplantar sig
därför nästan som en obunden av samma storlek. Fler rötter ger en större
kropp, men inte fler frön per massa. Vattnet syns i fitness bara via
storleken, och den är redan kovariat. Det är en saknad koppling i
mekanismen, inte en brist i miljön: i en verklig växt begränsar vattnet
fotosyntesen och därmed hela kolbudgeten, även fröna.

*Övrigt:* 83 % av plantorna överlever ett år, och 11 % får minst en rekryt.
`store.age` räknades bara upp för faunan. Sedan 0483 åldras plantorna
med florapasset, och världsloggen bär `flora_generationstid` (moderns
medelålder vid etableringarna) och åldersfördelningen. Grundarna börjar
på noll och dominerar fröregnet i minst 17 år, så generationstiden går
att läsa först i långa körningar.

**Kandidater:**

| | mekanism | varför den kan dela floran | källa |
|---|---|---|---|
| 1 | bladekonomin (10.2 punkt 5) | LMA ger en axel mellan snabb och sparsam: tunna blad är kortlivade och kväverika, sega blad långlivade och fattiga. Vinsten slår om med näringen. | `refs/wright-2004.pdf` |
| 2 | kronan och höjden (10.3) | Ljuset i skikt, och skuggblad har lägre kompensationspunkt (1,1 mot 3,7 %). Det ger en nisch under kronorna och frekvensberoende genom skuggan. | `refs/monsi-1953.pdf` |
| 3 | symbiotisk fixering | Fixerare vinner där kvävet är knappt och kolet billigt, och de gödslar åt andra. | `refs/cleveland-1999.pdf`; kostnaden i kol fattas |
| 4 | bete och störning | Fläckvis bete gynnar antingen försvar och styvhet eller återväxt. Luckor ger en avvägning mellan spridning och konkurrens; fröstorleken finns redan. | — |
| 5 | klonal tillväxt (10.4) | Skott mot frön: att breda ut sig lokalt eller sprida sig långt. | — |

**Ordning:**

1. **Mätning.** Delar sig rotandel och strukturandel längs vattengradienten
   när vattnet binder? Med en sond på sluttillståndet efter 0269 jämförs
   egenskapernas fördelning per kvintil av markvattnet.
2. **Bladekonomin.** Den har källan, avvägningen slår om med näringen, och
   den ger bladen en egen strukturandel, vilket gör betet rikare.
3. **Kronan** (steg 4), som redan är beslutad.
4. **Fixering och klonal tillväxt.**

### 10.6 Vattnet och kolet — *Byggt i 0270 och 0279* (29–30 november)

**Det som saknas** (selektionsmätningen i 10.5): vattnet begränsar i dag bara
kroppens tillväxt. Kärnan räknar `dm_water = w_avail / water_per_kg` och tar
minimum av näring, ljus och vatten för tillväxten. Kolet som går till fröna,
`to_carbon = light · alloc`, räknas ur ljuset ensamt, och näringspoolen ur
upptaget. En vattenbunden planta sätter därför lika mycket frö som en obunden
av samma storlek, och rotandelen väljs inte (|β| < 0,02). I en verklig växt
stänger vattenbristen klyvöppningarna, och då går kolet förlorat både för
kroppen och för fröna.

**Mekanismen: vattnet begränsar kolets inkomst, inte tillväxten.** Plantans
kolinkomst blir det mindre av ljusinkomsten och det kol det tillgängliga
vattnet räcker till:

```
A_i = min(ljus_i, w_avail_i / water_per_kg)          kg vävnad per tick
```

`A_i` går till kroppen och kolpoolen, på samma sätt som ljuset gör i dag.
Vattnet som förbrukas är `A_i · water_per_kg`. Näringen begränsar kroppens
tillväxt som förut. Liebig gäller då mellan ljus och vatten för kolet och
mellan kol och näring för vävnaden, vilket är närmare fysiologin än tre
parallella tak.

**Vattnets pris i kol har en källa.** AquaCrop omvandlar transpiration till
biomassa med vattenproduktiviteten normerad mot avdunstningsbehovet:
`WP* = B / Σ(Tr / ET₀)` (Steduto m.fl. 2012, `refs/steduto-2012.pdf`, ekv. 5 på
s. 24). Den är nästan konstant för en art oavsett vattenstress när näringen
räcker: 14–20 g/m² för C3-växter och omkring 30 för C4 (s. 240). Den sjunker
vid kvävebrist (s. 24). Per kilo vatten blir det:

```
kg vatten per kg torrsubstans = ET₀ [mm/dygn] · 1000 / WP* [g/m²]
                              ≈ 180 vid ET₀ 3 mm/dygn,  ≈ 300 vid 5   (WP* 17)
```

Transpirationskvoten följer alltså avdunstningsbehovet. Den är lägre en sval
vår än en torr sommar, så vattnets pris får en egen årstid.

**ET₀ ur klimatet.** FAO-56:s Penman–Monteith (`refs/allen-1998.pdf`, ekv. 6)
kräver strålning, temperatur, luftfuktighet och vind:

- Strålningen finns (0266).
- Temperaturen finns (`klimat.py`).
- Luftfuktigheten kan tas ur dygnets lägsta temperatur (FAO-56 ekv. 48).
- Vinden kan sättas till FAO:s förval 2 m/s.
- Dygnets temperaturspann saknas. Det finns i CRU CL 2.0 (`refs/new-2002.pdf`)
  och kan anpassas mot läget som solskenet i 0266, med molnens inverkan enligt
  Dai m.fl. 1999.

**Ordning, en ändring per commit:**

1. **Kopplingen** med dagens kalibrerade `water_per_kg`: `A_i` som ovan, i
   båda vägarna av kärnan. Mät selektionen på rotandelen per vattenkvintil
   igen med `runs/selektion`.
2. **Vattnet i millimeter** (`docs/geologin-och-vattnet.md` 7.1), med
   markvattnet, nederbörden och avdunstningen i mm.
3. **ET₀ ur klimatet** (dygnsspannet anpassat mot CRU), och `water_per_kg`
   ersatt av `ET₀ · 1000 / WP*`, där WP* = 17 g/m² (C3). Skissad i detalj
   30 november (P3 i `TODO.md`):
   - **ET₀** per dygn ur FAO-56 Penman–Monteith (ekv. 6), med strålningen ur
     `klimat.globalstralning` (0266). Temperaturen kommer ur `klimat.py` med
     dygnets max och min, där dygnsspannet anpassas mot CRU CL 2.0 (`dtr`)
     på samma sätt som solskenet. Ångtrycket tas ur dygnets lägsta
     temperatur (FAO-56 ekv. 48), och vinden sätts till FAO:s förval 2 m/s.
     Höjdens avdrag per cell följer som i dag.
   - **Avdunstningen från marken** blir ET₀ gånger den bara markens andel,
     `1 − fångsten` (FAO-56:s dubbla koefficient, Ke, i förenklad form). Den
     ersätter `et_max` från P2.
   - **Transpirationen** blir `A · ET₀ · 1000 / WP*` för det kol plantan tar
     in (0270): billig en sval vår, dyr en torr sommar.
   - *Förutsägelse:* med priset 180–300 kg/kg i stället för 1 178 stiger
     produktionen, tills kvävet binder i stället (P4). Produktionen
     förskjuts mot våren och försommaren, och rotandelen får en broms om
     ljuset börjar binda. Mätningen av dessa förutsägelser är milstolpe M1.

**Förutsägelser:**

- I torra celler går kolpoolen ned, fröna blir färre, och rotandelen väljs
  positivt.
- I blöta celler binder näringen, och rötterna tar upp näring också, så
  rotandelen väljs positivt även där, men svagare. Delningen blir därför
  bara delvis. En verklig motvikt kräver att ljuset binder någonstans, där
  det är tätt, blött och bördigt, eller på vintern (10.5).
- Produktionen får en årstid, i steg 3, när vattnets pris följer ET₀.

**Byggt i 0270** (steg 1: kopplingen med dagens `water_per_kg`). Båda
vägarna är ändrade, och numpy och numba stämmer inom 1,6e-15. Vattnet räknas
nu före kolet. Transpirationen är vattnet för det kol som användes, alltså
fröets kol plus vävnaden.

**Mätt** (`runs/p270`, `f6-256-utan-fauna`, fem frön, 300 månader; selektionen
med `runs/selektion` på frö 1, månad 288–300):

```
β, överlevnad + rekryter    rotandel (0269 → 0270)   strukturandel   fortplantning
alla                          0,008 → 0,037             −0,051          0,076
torrast                       0,001 → 0,028             −0,076          0,099
mitten                        0,004 → 0,044             −0,064          0,071
blötast                       0,008 → 0,011             +0,047          0,008
```

- **Rotandelen väljs nu positivt i alla kvintiler.** Via rekryteringen ensam
  är gradienten 0,161, mot 0,046 förut, och störst i den blötaste kvintilen
  (0,288). I den samlade fitnessen är den svagast där. Delningen för
  rötterna är alltså inte ren, som förutsagt: rötterna tar upp näring också.
- **Strukturandelen byter tecken längs gradienten**, från −0,076 i torrt till
  +0,047 i blött. Det är modellens första splittrande selektion: snabb och
  billig vävnad lönar sig där vattnet binder, och seg och långlivad där
  näringen gör det.
- **Floran krymper.** Produktionen föll från 62 till 38 g/m² och år, den
  stående massan från 122 till 79 g/m², och antalet plantor med 39 %, eftersom
  samma vatten nu ska räcka både till fröns kol och till vävnad. Andelen
  vattenbundna steg från 65 % till 83 %, och de ljusbundna föll från 10 % till
  3 %. Den fria näringen ökade något, från 87 000 till 96 000 kg.
- **Produktionen har ingen årstid.** Den är högst på vintern, som i 0269.
  Vattnets pris följer inte avdunstningsbehovet förrän i steg 3.
- **Med fauna** (`runs/p270-fauna`, stoppad efter 60 minuter): frö 5 dör ut
  vid månad 32. De övriga fyra boomar till 4 546–8 197 djur, och två av dem
  når taket `max_antal`. Körningarna stoppades eftersom en körning vid taket
  mäter taket och inte dynamiken (KRONIKA).

**Förbehåll:** WP* gäller grödor med god kvävetillgång (150–250 kg N per ha,
s. 240) och sjunker vid brist. Att modellens kg vävnad är torrsubstans är
samma antagande som i 0267.

#### 10.6a Läget mot facit efter P3 — *Mätt* (30 november)

Facittabellen ur rapporten `rapporter/2026-11-30-floran-500-ar.md` (3.4), med
samma räkning (`runs/p279/facit.py`, utskriften i `facit.txt`). Kolumnerna är
två frön vardera, år 90–100 från jämviktsstarten, och p500:s jämviktsarm år
490–500.

| storhet | verklighet (källa) | p500 | 0275 | 0279 |
|---|---|---|---|---|
| produktion totalt, g/m²·år | 700–2 000 (Scurlock tab. 6) | 61 | 87–88 | 140–161 |
| produktion ovan jord | 197–1 072, medel 508 (Scurlock tab. 6) | 14 | 26–27 | 49–57 |
| rötternas andel | 0,46–0,95 (Scurlock tab. 5) | 0,77 | 0,70 | 0,65 |
| bladarealindex | 4–7 (Monsi & Saeki tab. 5) | 0,18 | 0,31 | 0,48–0,54 |
| ljus vid marken | 2–3 % (Monsi & Saeki s. 553) | 91 % | 86 % | 76–79 % |
| kväve på land, g/m² | ~700, mest organiskt (Booth s. 147) | 10,0 | 10,7 | 15,2–15,4 |
| vattnets pris, kg/kg | 180–300 (FAO 66) | — | 1 740–1 765 | 200–204 |
| plantor per m² | källa saknas (A9) | 0,08 | 0,07 | 0,10 |
| förna, g/m² | källa saknas (A9) | 318 | 464 | 857–902 |
| produktionens årstid | högst sen vår och försommar, avtagande under sommaren, låg på vintern (Wingler & Hennessy 2016 s. 2 och 4) | jämn | jämn | jämn |

- **Ovan jord har produktionen fyrdubblats** sedan 500-årsförsöket, men den
  är fortfarande omkring en tiondel av Scurlocks medel. Bladarealindex är en
  tiondel av det verkliga, och tre fjärdedelar av ljuset når marken.
- **Vattnets pris stämmer nu med källan.** Priset är räknat som
  transpirationen delad med produktionen. Det är 200–204 kg/kg i 0279. I
  0275 var det 1 740–1 765, högre än parametern 1 176, eftersom också kolet
  till fröna betalar vatten men inte räknas i produktionen.
- **Kvävet ökar** från 10 till 15 g/m², men det är en sjuttiondel av det
  verkliga, och hälften är fritt. Det är P4.
- **Plantorna är små.** Medianen är 0,27 kg mot en vuxenmassa på 32 kg, och
  13 % är mogna.

**Årstiden, mätt per månad** (`runs/tgrind/probe_arstid.py`, ett frö, år
30–40 från jämviktsstarten med 0279; `tabell.txt`). Tabellen visar produktion
och vad som binder de växande plantorna:

```
månad           T °C  PAR MJ/m²·d  grind  prod g/m²·mån  ljus  vatten  näring
20 mar–20 apr    5,1     6,5       0,88      15,4       0,08   0,26    0,66
20 maj–20 jun   17,2     9,8       0,80      11,6       0,01   0,35    0,65
20 jul–20 aug   23,0     8,6       0,71      11,7       0,00   0,38    0,61
20 sep–20 okt   16,6     4,3       0,91      15,8       0,09   0,33    0,59
20 nov–20 dec    4,6     1,8       0,72      12,3       0,48   0,07    0,46
20 jan–20 feb   −1,2     2,6       0,62      14,5       0,34   0,15    0,51
```

- **Produktionen är jämn och lägst på sommaren.** Sommaren binds av
  näringen, trots 12,7 g fritt kväve per m² i marken, så det är plantornas
  upptag och inte markens förråd som binder. Vintern binds av ljuset, men
  vinterljuset räcker till lika mycket som sommarens näring.
- **Temperaturgrinden** (plantans gaussiska grind, som bara verkar på
  upptaget) ligger på 0,61–0,91 hela året. Optimum har glidit till 12,3 °C och
  bredden till 13,8 °C. Bredden kostar inget och fortsätter mot taket på 18.
- **Att lägga samma grind på kolet är struket.** Formen är byggd för
  upptaget och inte för fotosyntesen. Den har ingen källa, och Ruimys ε
  (2,4 g/MJ) är ett säsongsmedel där temperaturen redan ingår, så grinden
  skulle räkna den två gånger. Fotosyntesens temperaturkurva hör till P6 och
  behöver en källa, ett ε som hör ihop med den, och en avvägning mellan bredd
  och topp.
- **Kylan begränsar tillväxten, inte fotosyntesen** (Wingler & Hennessy 2016,
  `refs/wingler-2016.pdf`, s. 2). Gräsmarkens CO₂-upptag fortsätter året
  runt i fuktigt tempererat klimat, också under 0 °C, men tillväxten hålls
  aktivt tillbaka av att celldelning och cellsträckning hämmas i kyla.
  Växten blir sink-begränsad i stället för source-begränsad, och
  fotosyntatet lagras (fruktaner). Bladen förlängs långsamt ned till 0 °C och
  allt snabbare över 5 °C. På våren är det markens temperatur på 5–10 cm
  djup som styr (tabell 1, s. 4). Två slutsatser för modellen:
  - Grinden hör till **kroppens tillväxt**, inte till kolinkomsten. Det
    stöder att grinden på kolet ströks.
  - Den frusna marken som stopp för vattnet har inget stöd i den här källan
    för fuktig gräsmark. Det källan pekar på är tillväxtens temperatur,
    räknad på marken.
- **Mot facit** är modellens sommarsvacka delvis rätt: källan har en topp på
  sen vår och försommar och en nedgång senare på sommaren. Det som är fel är
  vintern, där modellen bygger lika mycket som på sommaren.

---

### 10.7 Tillväxtens temperatur — *Förslag* (30 november)

**Det som saknas** (10.6a): kroppen byggs lika fort i kyla som i värme.
Kolinkomsten har ingen temperatur, och det är riktigt, eftersom fotosyntesen
fortsätter året runt (Wingler & Hennessy 2016, s. 2). Men tillväxten saknar
också temperatur, och det är fel: i kyla hämmas celldelning och
cellsträckning, växten blir sink-begränsad, och fotosyntatet lagras.

**Kurvan, ur Peacock 1975.** Bladförlängningen hos engelskt rajgräs i fält
följer dygnsmedeltemperaturen exponentiellt, `y = α + β e^(k T)` mm/dygn
(I, s. 107). Konstanterna står i tabell 3 (s. 110). Det finns ingen tröskel
(s. 111). Högsta takten är 32,2 mm/dygn (s. 111). Med luftens konstanter
(5 cm över marken: α −2,16, β 3,19, k 0,14) blir tillväxtens relativa
förmåga

```
f(T) = klämd till [0, 1] av (α + β e^(k T)) / 32,2
T °C    −2     0     5    10    12    15    17
f     0,01  0,03  0,13  0,33  0,46  0,74  1,00
```

Kurvan når 1 vid 17 °C, där Peacock också mätte sin högsta takt (dag/natt
22,9/12,0 °C). Över 17 °C antas full förmåga, eftersom optimum för dagtemperaturen
är 20–25 °C (Cooper 1964 och Silsbury 1971, citerade s. 111).

**Förbehåll ur källorna:**
- Temperaturen verkar vid stamspetsen, vid markytan hos gräs (II). Markytans
  kurva korrelerar bäst (r 0,96), men luftens följer nästan lika bra (r
  0,95), och modellen har bara luftens dygnsmedel. På våren släpar marken
  efter luften (Wingler & Hennessy tabell 1), så luften ger en något för
  tidig vår.
- Kurvan gäller bladförlängning hos ett gräs, inte torrsubstans hos alla
  växter. Den används som tillväxtens temperaturform för floran i stort.
- Vid samma temperatur växer bladen 20–100 % fortare på våren än på hösten
  (III, s. 688), av en endogen orsak kopplad till blomningen. Det modelleras
  inte.
- **Peacock 1976** (`refs/peacock-1976.pdf`, tabell 1, s. 229) visar att
  sambandet är *linjärt inom varje fas*: för *L. perenne* `−1,13 + 0,75 T`
  mm/dygn före blomanläggningen (noll vid 1,5 °C) och `−8,21 + 1,75 T` efter
  (noll vid 4,7 °C). 1975 års exponentiella kurva över våren är därför till
  en del bytet från den flackare vegetativa linjen till den brantare
  reproduktiva. I vegetativ fas skiljer arterna sig i lutning (0,52–0,86 per
  °C) och i nollpunkt (−1,7 till 4,5 °C), vilket är en ärftlig axel med källa
  för P6. Som säsongsform för floran duger 1975 års kurva. Om
  fortplantningsfasen en gång modelleras bör de två linjerna ersätta den.

**Vad kurvan begränsar, och två beslut som återstår.** `f(T)` gäller
inbyggnaden av vävnad, alltså sink-förmågan, och inte kolinkomsten.

1. **Vart kolet tar vägen när tillväxten bromsas.** *Förrådet byggt i 0385
   (3.5), utan bromsen `f(T)`; taket 0,20.* Före 0385 försvann kol som
   varken byggs in eller går till fröpoolen samma tick. Utan ett förråd
   betyder `f(T)` på inbyggnaden samma sak som en grind på kolet, och den är
   struken. Med ett kolförråd i plantan (källan: fruktaner som lagras under
   sommar och höst och bär återväxten på våren, Wingler & Hennessy s. 2)
   lagras vinterns fotosyntat och byggs in när det blir varmt. Det är
   mekanismen bakom vårtoppen. Förrådet blir ett nytt fält och behöver ett tak
   och en kostnad.
2. **Vad `f(T)` multipliceras med.** Sink-förmågan behöver en högsta takt:
   den relativa tillväxthastigheten vid optimum (RGRmax per kg och dygn), med
   källa. Det enklare alternativet, `f(T)` gånger dagens kolinkomst, är
   samma sak som en grind på kolet och har samma brist.

**Skissen: ett kolförråd och en bromsad inbyggnad** (30 november).
*Formen falsifierad i 0281 (byggd, mätt och avvisad):* `bygg = f(T) · min(S,
näring, rum)` tar en andel av lager per tick, så takten beror på `dt`, och
vinterns förråd byggs in redan vid 2 °C. Toppen kom i februari–april i
stället för sen vår och försommar. Strukturen (förråd, tak, Peacocks kurva)
står kvar. Ombyggnaden med en takt, `f(T) · RGR · m · dt` eller BASGRA:s
sänkor, är H13 i `rapporter/2026-11-30-heuristik-granskning.md`.

*Förrådet.* Varje planta får ett förråd `S` (kg kol i vävnadsekvivalenter)
av vattenlösliga kolhydrater, fruktaner hos gräs. Det fylls under sommar och
höst och bär återväxten på våren (Wingler & Hennessy s. 2, Pollock & Jones
1979 citerade där).

- **Förebild:** vallmodellen BASGRA (Höglind m.fl. 2016,
  `refs/hoglind-2016.pdf`) har samma struktur. Källan är fotosyntesen plus
  ett omfördelat förråd av vattenlösliga kolhydrater, och bladens sänka
  följer en temperaturberoende bladförlängning ur Peacock 1976. Skillnaden
  är att BASGRA:s sänkor har absoluta styrkor (skott per m², blad per skott,
  bladbredd), medan skissen tar en andel av det resurserna medger.
- **Tak:** `S ≤ s_max · m` med `s_max = 0,25`. BASGRA:s fältdata ger 0,15
  g/g i medel och 13–28 % av biomassan i december–januari (rad 335–337). Gräs håller 20–250 mg
  vattenlösliga kolhydrater per g torrsubstans i skottet på våren och
  109–163 i säsongsmedel (Gallagher m.fl. 2015, `refs/gallagher-2015.pdf`
  s. 2). Det är förädlade populationer, så 0,25 är en övre gräns.
- **Flödet per tick:**
  1. Kolinkomsten `A = min(ljus, vatten)` som i dag. Fröpoolens andel går
     till kolpoolen som i dag.
  2. Resten går in i `S`, upp till taket. Det som inte ryms tas aldrig upp:
     ackumulerat socker hämmar fotosyntesen (sink-återkoppling), och då
     betalas inte heller något vatten för det kolet.
  3. Inbyggnaden tar ur `S`:
     `bygg = f(T) · min(S, näring, rum)`. Det som inte byggs ligger kvar till
     nästa tick.
- **Vid död** går förrådet förlorat som kol, utan näring, precis som
  kolpoolen i dag.
- **Massan:** `S` räknas inte i plantans massa `m`, lika lite som kolpoolen
  gör i dag. Faunan äter inte förrådet.

*Varför `f(T)` gånger det möjliga och inte gånger en högsta tillväxttakt.*
En högsta takt per kilo vid optimum (RGRmax) finns i källor för
groddplantor: 113–356 mg/g·dygn (Poorter & Remkes 1990). Ett etablerat
bestånd växer en tiopotens långsammare. Gräsmarkens topp på 80 kg TS/ha·dygn
(AHDB, Grasscheck) mot en stående massa på några hundra g/m² ger omkring
0,03 per dygn, och modellens flora växer 0,0014 per dygn. Ett tak ur
groddplantornas RGR skulle aldrig binda, inte ens vid 0 °C (0,2 · 0,03 =
0,006 per dygn). Skissen antar därför att tillväxten vid optimum begränsas av
resurserna (source-begränsad, som källan säger om den varma säsongen) och att
kylan tar en andel `f(T)` av den. **Förbehåll:** det överskattar bromsen vid
mellantemperaturer om den verkliga sink-förmågan vid optimum är större än
resurserna medger. Med ett källbelagt tak för etablerade bestånd kan formen
bytas mot `bygg = min(S, näring, rum, f(T) · RGR_bestånd · m)`.

*Förväntat utfall.*
- På vintern är `f` 0,03–0,2, så förrådet fylls av vinterns svaga ljus,
  och produktionen faller.
- När det blir varmt byggs förrådet och vinterns näringsreserv in samtidigt,
  vilket ger en topp på våren.
- På sommaren binder näringen som i dag, och förrådet står vid taket.
- Den totala produktionen kan sjunka, eftersom vinterns kol bara delvis
  sparas.

*Mätning:* produktionen per månad mot Wingler & Hennessy (topp sen vår och
försommar), förrådets årsgång mot Pollock & Jones mönster (högst på vintern,
lägst tidigt på våren), och facittabellen.

Den gaussiska grinden på näringsupptaget står kvar tills vidare. Den saknar
också källa, och dess bredd är fri (10.6a, TODO under P6).

### 10.8 Respirationen och bruttoproduktionen — *Byggt i 0293–0294* (2 december)

*Användarens beslut 2 december: skissa respirationen och leta en källa för
bruttoproduktionen (granskningens H12).*

**Problemet.** Plantorna har ingen underhållsrespiration. Kolet går direkt
till vävnad, och inget kostar att hålla vid liv. Det är skälet till att
storleken aldrig binder, att döden är en klocka (`6·40^s`) och att
`ESTABLISH_CROWD` behövs som protes (CLAUDE.md). Men ljusutnyttjandet
ε = 2,4 g TS per MJ APAR (10.2) bygger på ekosystemets nettoutbyte dagtid
(Ruimy 1995, tabell 2.2). Respirationen är alltså delvis redan avdragen, och
en respiration ovanpå skulle räknas två gånger.

**Källan: MOD17** (Running & Zhao 2015, `refs/running-2015.pdf`). NASA:s
algoritm för brutto- och nettoproduktion ger en sammanhängande uppsättning
per biom, kalibrerad mot flödestorn och prövad mot NPP. För gräsmark
(tabell 2.2, s. 12):

```
GPP  = εmax · f(TMIN) · f(VPD) · APAR                      ekv. 1.1–1.2
       εmax = 0,86 g C per MJ APAR; APAR = 0,45 · globalstrålning · FPAR
       f(TMIN): linjär från −8 °C (0) till 12,02 °C (1), dygnets minimitemperatur
       f(VPD):  linjär från 650 Pa (1) till 5 300 Pa (0), dagens ångtrycksbrist
Rm   = blad  · 0,0098 · Q10^((T − 20)/10),  Q10 = 3,22 − 0,046 T (Tjoelker 2001)
     + fina rötter · 0,00819 · 2,0^((T − 20)/10)            kg C per kg C och dygn, ekv. 1.6–1.7, 1.11
NPP  = 0,8 · (GPP − Rm)                                     Rg = 25 % av NPP (Ryan 1991, Cannell 2000), ekv. 1.12–1.13
```

Rotkvoten (fina rötter mot blad) är 2,6 och SLA 37,5 LAI per kg C, alltså
omkring 17 m² per kg TS mot modellens 20. Gräsmarken har ingen levande ved
(`livewood_mr_base` 0).

**Mot dagens tal:**
- εmax 0,86 g C/MJ är 1,9 g TS/MJ, mot dagens 2,4, och den dras ned av
  f(TMIN) och f(VPD). I mol är det 0,016 mol C per mol foton, mot Ruimys
  0,020 för dagens nettoutbyte. MOD17 räknar absorptionen ur satelliternas
  FPAR och kalibrerar ε mot tornens GPP, så talen mäter inte samma sak.
  Därför tas MOD17 som helhet, ε och respiration tillsammans, och inte i
  delar.
- **Reich 2008** (`refs/reich-2008.pdf`) är en kontroll. Örters blad med
  2 % kväve andas 12 nmol CO₂/g/s vid 20 °C, alltså omkring 2,8 % av sitt kol
  per dygn. Det är 2,8 gånger MOD17:s 0,98 %. Reich mäter mörkrespirationen i
  unga, aktiva blad, så tillväxtrespirationen ingår. Formen per kväve är
  mekanismen bakom MOD17:s tal per kol. Den kan ersätta dem senare, när
  vävnaderna har var sin kvävehalt (7.10).
- **f(TMIN) är den temperaturkurva för fotosyntesen** som P6 efterfrågade
  (10.6a): gemensam för alla, med källa och inte ärftlig. Den är 0,4 vid
  0 °C, vilket stämmer med att upptaget fortsätter i kyla (Wingler &
  Hennessy).

**Formen i modellen:**
1. **Kolinkomsten blir bruttoproduktionen:** cellens fångst gånger εmax ·
   f(TMIN) · f(VPD), med TMIN = T − spann/2 (`klimat.dygnsspann`) och VPD ur
   ångtrycket (0284). Vattnet begränsar den som i dag (0270, 0285).
2. **Underhållsrespirationen dras per planta.** Bladen är skottets labila
   del, och de fina rötterna är rotens labila del. Strukturen andas inte, som
   gräsmarkens ved i MOD17.
3. **Det som är kvar** (`GPP − Rm`) går till fröpoolen och kroppen gånger 0,8.
   Tillväxtrespirationen är 25 %.
4. **När Rm överstiger GPP** betalas skillnaden med vävnad: plantan krymper,
   och det labila andas först. En planta som inte bär sin respiration svälter
   ihjäl. Det är mekanismen som ska ersätta `ESTABLISH_CROWD` och livslängden
   som klocka (H14, H16), var för sig och sist.

**Uppskattning för dagens flora** (räknad för hand, inte körd):
- **Bruttoproduktionen:** APAR är omkring 650 MJ/m² och år vid
  bladarealindex 1, vilket ger GPP ≈ 0,86 · 0,7 · 650 ≈ 390 g C.
- **Respirationen:** bladen är ~22 g C/m² och de labila rötterna ~32. Det ger
  Rm ≈ 90 g C per år vid årsmedlet.
- **Nettoproduktionen:** 0,8 · (390 − 90) ≈ 240 g C, alltså ~530 g TS, mot
  dagens 235 g TS. Kvävet och vattnet binder ändå.
- **Det som ändras är fördelningen:** stora plantor med mycket labil vävnad
  blir dyra att hålla, och vintern blir en förlust (Rm > GPP vid låg sol).

**Två beslut:**
1. **MOD17 som helhet:** ε, f(TMIN), f(VPD), Rm per kol och Rg 25 % i en
   ändring, mätt mot dagens. Alternativet är Reichs respiration per kväve
   med ett annat GPP-ε, men det saknar en kalibrerad källa som hör ihop.
2. **Svälten** (punkt 4) i samma ändring eller som en egen. Mitt förslag är
   en egen, eftersom den rör döden.

### 10.9 Livslängden: döden ur kolet, storleken och försvaret — steg 1–2 *Byggda i 0294–0295*, steg 3 *Förslag* (2 december)

*Användarens fråga 2 december: finns det en genetisk klocka för åldrandet,
och varför dör björkar unga av röta medan tallar och ekar lever mycket
längre? Ersättningen för livslängden som klocka (granskningens H14).*

**I dag.** Varje planta dör med den konstanta risken `dt / livslängd`, och
livslängden `6 · 40^s` månader följer strukturandelen (`FLORA_LIFESPAN_*`).
Formen är dödlighet utan åldrande. Det stämmer med växter i allmänhet, men
talen saknar källa, och risken är inte kopplad till något plantan gör.
Åldern dominerar dödsfallen, och ingen planta når sin vuxenmassa (7.4).

**Vad källorna säger:**
- **Det finns ingen allmän klocka för hela plantan.** Arter med obestämd
  tillväxt, som växer vidare efter mognaden, har ungefär konstant eller
  något sjunkande dödlighet med åldern (Jones m.fl. 2014,
  `refs/jones-2014.pdf`, manus s. 6). Organen har däremot program: bladen
  åldras och fälls, och deras livslängd följer LMA (Wright 2004). Det är
  modellens omsättning av vävnad.
- **Livslängden är en livshistorisk avvägning, inte ett försvagat
  immunförsvar** (Loehle 1988, `refs/loehle-1988.pdf`, s. 209):
  - Lång livslängd kräver försvar, som tjock bark, försvarskemi och
    rötresistent kärnved, och försvaret kostar tillväxt.
  - Snabb tillväxt kan ersätta försvaret, men ger snabb nedgång vid mognaden.
  - Hos lövträd följer livslängden vedens energiinnehåll, alltså mängden
    försvarsämnen. Hos barrträd följer den vedens rötresistens.
  - Tillväxttakt och livslängd är negativt korrelerade, och tidig mognad går
    med kort liv.

  Björken är pionjären: snabb tillväxt, tidig fröproduktion och ved med lite
  försvarsämnen, som lätt angrips av röta. Tallen försvarar sig med kåda och
  kådrik kärnved, och eken med garvämnen i en mycket rötresistent kärnved.
- **Storleken, inte åldern, begränsar livet** (Di Filippo m.fl. 2015,
  `refs/difilippo-2015.pdf`, s. 1–2). Långsamt växande träd lever längst, de
  äldsta har levt mest i skugga, och kärnrötan ökar med storleken och
  åldern.

**Förslaget, i tre steg, ett per commit:**
1. **Döden ur kolet** finns sedan 0294. En planta som inte bär sin
   respiration krymper och svälter.
2. **Risken ur röta och skada, som växer med storleken och dämpas av
   försvaret.** Strukturandelen `s` är redan modellens lignin: den gör
   vävnaden billig i kväve, och förnan av den bryts ned långsamt
   (`DECAY_SCALE_STRUCT` 0,15). Samma egenskap som skyddar förnan mot
   nedbrytare bör skydda den levande plantan mot röta. Risken per tick blir
   `h0 · (m / m_ref)^a · nedbrytbarhet(s) · f(T) · f(W)`. Nedbrytbarheten
   och klimatet är desamma som förnans (0292), så rötan går fortare i varmt
   och fuktigt. Den ersätter `6 · 40^s`. Det som saknar källa är `h0`, `a`
   och `m_ref`. Kandidater är bakgrundsdödligheten i gammelskog (en till
   två procent per år) och Loehles samband mellan tillväxt och livslängd
   (bilaga 1, per art). Avvägningen uppstår av sig själv: hög `s` ger långsam
   tillväxt men lång livstid, låg `s` det omvända.
3. **Monokarpin som ärftlig axel** (senare, P6): en planta som satsar allt på
   en fröproduktion dör efter den. Den knyts till `repro_alloc`, och då kan
   skillnaden mellan ettåriga och fleråriga uppstå. Thomas 2013 behövs först.

**Förväntat:** dödligheten flyttas från ålder till storlek och klimat. Små
plantor dör av svält och skugga, stora av röta, och de med mycket struktur
lever längst. Ingen klocka.

**Öppet:** formen för storleksberoendet (`a`) och skalan `h0`. Förslaget är
att `h0` sätts så att bakgrundsdödligheten för en planta vid `m_ref` blir
gammelskogens 1–2 % per år, med källa, och att `a` hämtas ur Loehle eller Di
Filippo om de ger en lutning. Annars märks den okällad.

### 10.10 Växter i vatten: rötternas syre — *Förslag* (3 december)

**Vad bilden visade.** I webbläsaren står små "träd" ute i sjöarna med kronan
till hälften under ytan (P9 C1). Mätt i `f6-256-utan-fauna-jamvikt`, frö 1,
över två år efter sjörättelsen (0313): andelen plantor i sjöceller växer från
0,5 % till 2,5 % (9 000 plantor). Vattnet där de står är oftast några cm djupt
och som mest omkring 1 m. Plantorna förblir små, med en medianmassa på
35–50 g mot 300–400 g på land. Sjöarna torkar ofta ut, plantorna gror på den
torra botten och tynar sedan när vattnet kommer tillbaka.

**Vad modellen gör.** En dränkt cell har inget markvatten (3.7), och det är
hela regeln för växter i vatten: plantan svälter av *torka* medan den står i
en sjö. Mekanismen är fel. I vatten är vattnet ingen brist. Bristen är syre
till rötterna: gas sprider sig långsamt i vatten, en vattenmättad mark blir
syrefri, och rötternas andning, som är modellerad sedan 0293, kan inte
fortgå. En landväxt kvävs alltså, och den torkar inte.

**Förslaget, utan artgräns (11):**

1. **Vattnet räcker** i en dränkt cell. Transpirationen begränsas inte av
   markvattnet där, för en planta vars blad når över ytan.
2. **Rötternas syre** begränsar rotandningen när marken står under vatten.
   Det syre rötterna får kommer då inifrån plantan, genom gasfyllda kanaler
   från de delar som står i luft. Utan det skadas och dör rötterna, och
   plantan förlorar sitt upptag; den vägen ut finns redan (svälten, 10.9).
3. **Ett ärftligt drag, rötternas porositet** (aerenkym): andelen gasfylld
   volym i roten. Den leder syre ned och skyddar mot syrebristen, men den
   kostar: mindre vävnad per rotvolym och svagare rot. Kostnaden ska tas ur
   källorna, inte väljas.
4. **Djupet mot höjden.** En planta vars blad står under ytan når inte
   luften. Därför hänger förslaget på höjden (10.3, steg 4): en planta måste
   nå över ytan för att leda syre ned och för att få ljus och kol.
   Helt nedsänkta vattenväxter, som tar kol och ljus ur vattnet, är ett
   senare steg och ingår inte här.

Med det kan våtmarks- och vattenformer *uppstå* där vattnet står ofta: hög
porositet och mjuk stjälk vid stranden och i grunda sjöar, medan
landformerna behåller sin fördel på torr mark, där porositeten bara kostar.
I bilden blir formen ett utfall av dragen: en planta med hög porositet och
låg struktur ritas som vass och inte som en krona (`docs/bilden.md` 9.10).

**Ordning när paketet byggs:** först en mätning av hur ofta och hur länge
cellerna står under vatten och vilka plantor som står där; sedan syret som
begränsning utan draget (väntat: sjöbottnarna koloniseras mellan
översvämningarna och dör tillbaka när vattnet kommer); sedan draget med sin
kostnad, en ändring per körning.

**Falsifierat om** inga våtmarksformer uppstår trots att cellerna står under
vatten tillräckligt ofta, eller om porositeten sprider sig också på torr
mark (då är kostnaden fel).

**Havet.** Bilden visade också plantor i havet (0320): frön gror i
havsceller och står kvar och svälter, och efter 300 dygn är det 0,76 % av
plantorna. Havsvatten är salt, och där ska ingen landväxt gro alls. Det hör
till samma paket men är en egen fråga: etableringen i salt vatten.

**Källor som behövs** (`refs/README.md` avsnitt 10): Armstrong 1979, Justin
& Armstrong 1987, Colmer 2003, Bailey-Serres & Voesenek 2008, Voesenek &
Bailey-Serres 2015. Inga tal förs in förrän de står där.

### 10.11 Gräs, buske och träd: höjden ur stjälkens mekanik — *Förslag* (3 december)

**Vad bilden visade.** I webbläsaren (P9 C4) växer alla plantor sig stora.
En del ritas som tuvor, men tuvorna blir lika höga som träden, och marken
mellan plantorna är tom. Det finns ingen matta av gräs och örter och inga
buskar mellan träden (användarens observation).

**Mätt** i `f6-256-utan-fauna-jamvikt`, frö 1, efter tio simulerade år
(`runs/c1/livsformer.py`):

- 425 000 plantor, sju per bevuxen cell i median (16 i 95:e percentilen).
- Massan: median 0,57 kg, 95:e percentilen 27 kg. Den största plantan i en
  cell väger 23 kg i median.
- Strukturandelen: 0,35–0,78 mellan 5:e och 95:e percentilen.
- **Strukturen och storleken hänger inte ihop:** korrelationen mellan
  log massa och strukturandel är 0,03, och massans fördelning är densamma i
  varje strukturklass.
- Biomassan är 0,43 kg/m², alltså gräsmarkens storleksordning och inte
  skogens.

Felet ligger i två lager.

1. **Bilden.** Höjden ritas ur plantans massa med Niklas & Enquists
   samband för alla växter (`docs/bilden.md` 2–3), oberoende av strukturen.
   En böjlig planta på 23 kg blir därför ett strå på 6 m. Gräsmarkens
   biomassa klumpas ihop till ett träd per cell. Tuvans strån täcker
   dessutom bara en liten del av den yta som modellens täckning säger att
   bladen skuggar.
2. **Modellen.** Floran har en strategi (7.4, 10.5), och höjden finns inte i
   modellen (10.3, steg 4).

**Förslaget, del 1: höjden i bilden ur stjälkens mekanik.** Konventionen
byts mot den mekanik som 10.3 redan har ur Niklas 1992
(`refs/niklas-1992.txt`):

- En stjälk som bär sin egen vikt har en kritisk längd
  `L_krit ∝ (E/ρ)^(1/3) · R^(2/3)` (Greenhill 1881; Niklas kap. 8, ekv.
  8.10), med en säkerhetsfaktor omkring 4 i uppmätta träd.
- Stjälkens volym är `V = π R² L`, och den ges av plantans strukturmassa,
  `V = s · m_skott / ρ`. Insatt blir höjden vid gränsen
  `L ∝ (E · V)^(1/4)`, alltså `L ∝ (E(s) · s · m_skott)^(1/4)`.
- **Kontroll, inte anpassning:** exponenten ¼ på massan ligger nära Niklas &
  Enquists 0,264 (`refs/niklas-2001.pdf`). Sambandet bilden använder i dag
  är alltså vad mekaniken ger vid konstant vävnadsstyvhet. Det nya är att
  `E(s)` och `s` kommer in.
- **Bladytan breder ut sig.** En planta som inte kan bära höjd får sin
  bladyta i en matta eller tuva nära marken, med samma yta som i dag
  (modellens täckning). Plantorna ska i bilden täcka precis den andel av
  marken som `1 − exp(−k Λ)` säger, och det mäts i bilden som andelen
  bildpunkter där marken syns.

Del 1 ändrar ingen dynamik och kan byggas före steg 4. Bilden läser modellens
höjd i stället när steg 4 bygger den, och samma formel kan då flyttas in i
`phenotype.py`.

**Den öppna frågan, som avgör om del 1 räcker: vad `s` betyder mekaniskt.**
10.3 blandar styvheten som `E(s) ≈ s · E_hård + (1 − s) · E_mjuk`
(Voigt, Niklas kap. 7, ekv. 7.18). Med populationens `s` i 0,35–0,80 ger
den blandningen `E` inom en faktor 2,3 (den mjuka vävnadens del är
försumbar). Med `s` också i volymen ändras höjden vid samma massa då bara
med en faktor 1,5 (`(2,3 · 2,3)^(1/4)`). Alla plantor blir styva, och bilden blir
densamma som i dag. Reuss undre gräns (ekv. 7.19) ger motsatsen: `E` nära
den mjuka vävnadens tills `s` närmar sig 1, och då blir alla plantor
böjliga. Ingen av gränserna gör `s` till den strömbrytare mellan gräs och
träd som 10.3 antar. Det som skiljer ett örtstrå från en vedstam är nog
inte bara hur mycket stödvävnad plantan har, utan också **hur styv och dyr**
den är (förvedningen, vedens densitet). I så fall behövs en andra axel,
vedens ekonomi, bredvid bladens (P6 punkt 1). Det är ett nytt locus och
användarens beslut. Talen för örtstjälkar och ved ska läsas ur källorna
innan något av detta byggs.

**Förslaget, del 2: livsformerna i modellen.** Med höjden ur mekaniken
blir höjd en kostnad som bara styva stjälkar kan bära, och ljuset (10.3,
kronan ur ljuset) gör den till en kapprustning: den som är högre skuggar
de andra (Givnish 1982, Falster & Westoby 2003). En böjlig planta kan då inte
vinna ljuset på höjd och måste vinna på annat: snabb omsättning, låg
kostnad per bladyta och spridning i sidled (klonal tillväxt, P6 punkt 3).
Det är så gräs, buske och träd kan uppstå utan artgräns (11), som punkter
längs axlarna höjd, bladekonomi och fröstorlek (Westobys LHS-schema 1998).
Bilden visar sedan livsformen som ett utfall av dragen.

**Träden ska in i modellen** (användaren 10 december, 0555), men senare.
Det var viewern som visade att de saknas. Med 0344:s skott kan inga träd
uppstå:
- **Höjden växer inte med åldern.** Skottets höjd är ärftlig och sätts
  vid födseln, och plantan växer genom fler skott av samma höjd. Ett träd
  bygger ved som står kvar och växer på höjden i decennier.
- **Massan har ett tak.** Den största vuxna plantan väger 4 · B_K = 44 kg,
  och ett skott på 10 m väger 46,5 kg. Ett träd väger ton.

Den högsta plantan i 150 år var 1,9 m (0507). Arbetet står i TODO P6
punkt 5.5. Det börjar med ett källpass om vedens uppbyggnad och höjdens
tillväxt med åldern, bland annat Iwasa m.fl. 1985, som saknas. Därefter
kommer ett förslag till beslut.

Med träden byggs också **torkstrategin** som ärftliga drag (beslut 15,
0557; 10.12, "Stressen på g1 och Vcmax"). Kostnaden är det hydrauliska
haveriet, och vedens tålighet hör ihop med dess täthet och därmed med
träden.

**Ordning:**

1. Läs talen ur källorna: `E` för örtstjälkar och ved, och säkerhetsfaktorn.
2. Mät höjden ur mekaniken på dagens plantor, med båda gränserna (Voigt och
   Reuss): hur fördelar sig höjden och den böjliga andelen? Ingen kod
   ändras.
3. Bilden: höjden ur mekaniken och mattan som täcker modellens yta
   (instrumentpatch i `viewframe.vaxtgeometri`; bitprov).
4. Beslut om vedens ekonomi som andra axel, om mätningen i punkt 2 visar
   att `s` inte skiljer formerna.
5. Modellen: höjden i `phenotype.py` (steg 4), sedan kronan ur ljuset,
   en ändring per körning.

**Falsifierat om** höjden ur mekaniken inte skiljer plantorna åt med någon
rimlig tolkning av `s` och `E` (då saknas axeln), eller om plantorna med
låg höjd inte uppstår ens med höjden och ljusets kapprustning i modellen.

**Källor som behövs** (`refs/README.md` avsnitt 11): Greenhill 1881,
McMahon 1973, Niklas 1995, Chave 2009, Givnish 1982, Falster & Westoby
2003, Westoby 1998. Inga tal förs in förrän de står där. Niklas 1995 och
Chave 2009 finns sedan 3 december; talen och mätningen står i 10.11a.

#### 10.11a Talen ur källorna och höjden på dagens plantor (punkt 1–2) — *Mätt* (3 december)

**Talen.**

- **Greenhills konstant.** Den likformiga pelaren ger
  `L_cr = 0,79 · (E/ρg)^(1/3) · D^(2/3)` (Niklas 1995 eqn 1; Greenhills
  `L³ = 7,837 · EI/w`). Textlagret i `refs/niklas-1992.txt` skriver
  ekv. 8.18a med 1,26 och `D`, men 1,26 hör till radien. Kontroll mot
  avskriften av Niklas 1995 tabell 1 (`runs/c1/niklas1995_tabell1.csv`): 0,79
  ger säkerhetsfaktorn 6,2 i medel (median 5,3), 1,26 ger 9,9, och artikeln
  anger 5,6. Avskriften återger tabell 2:s exponenter (0,98, 0,92, 1,52,
  1,18 mot 0,98, 0,93, 1,53, 1,19).
- **Örtstjälkar** (`refs/niklas-1995.pdf`, tabell 1, 76 arter med D ≤ 6 mm
  och H ≤ 0,55 m). E ligger på 0,049–1,96 GN/m² och den färska
  bulkdensiteten på 833–1 390 kg/m³ (median 1 206). Den lignifierade
  volymandelen VF är 0,86–64 % (median 19,5 %). **Styvheten per vikt är
  proportionell mot förvedningen:** `E/ρg = 10^3,67 · VF%^0,98` m (tabell 2,
  r² 0,89), alltså Voigt och inte Reuss. Säkerhetsfaktorn `H_crit/H` är 5,6
  i medel och faller som `D^−0,34` (s. 139). Alla stjälkarna har bestämd
  tillväxt och slutar växa under sin kritiska höjd (s. 141).
- **Ved.** E är 5,0–14,5 GN/m² för 33 arter (Niklas 1992 tabell 2.3), och för
  grön ved i böjning gäller `E = 1,36·10¹⁰ · g` N/m² (tabell 6.5), där g är
  den specifika vikten. E/ρ är alltså ungefär konstant (kap. 8; McMahon &
  Kronauer 1976). Vedens densitet är 0,1–1,5 g/cm³ torrt per grön volym och
  ~0,5 i tempererade regioner (`refs/chave-2009.pdf` tabell 1–2).
  Styvheten stiger med densiteten (fig. 3).
- **Örten möter veden.** Niklas 1995:s linje förlängd till VF = 100 % ger
  `E/ρg ≈ 4·10⁵` m. Grön ved med g = 0,5 och ρ_f ≈ 1 000 kg/m³ ger
  `7·10⁵` m. Linjen spänner alltså från mossa till ved inom en faktor två.
- **Vad vedens densitet köper.** Med E ∝ ρ faller densiteten ur
  `L_cr` vid given diameter. Vid given torrmassa ger lättare ved till och
  med högre stam, `L ∝ ρ_d^(−1/4)`. Chave 2009 finner sambandet mellan
  densitet och höjd blandat (avsnitt 3A). Det tät ved mätbart köper är
  överlevnad: lägre dödlighet, r² 0,13–0,19 för plantor 1–5 cm (fig. 5b),
  och motstånd mot embolier och röta. Kostnaden är volym per kg (avsnitt
  3C). Den rollen bär `s` redan, genom livslängden, nedbrytbarheten och
  röterisken (0295).

**Mätningen** (`runs/c1/mekanik_spara.py` och `mekanik_hojd.py`;
f6-256-utan-fauna-jamvikt, frö 1, tio år, 424 593 plantor). Stjälkens
torrmassa är `s · m_skott`, och höjden vid gränsen är
`L = [4 C³ (E/ρg) m / (π f³ ρ_d)]^(1/4)`. Torrdensiteten `ρ_d` saknas för
örtstjälkar i källorna och prövas därför på 100, 300 och 500 kg/m³:

```
höjd m                         p5     p25    p50    p75    p95
Niklas & Enquist (bilden)     0,87   1,47   2,22   4,22   6,16
Voigt (Niklas 1995), f 5,6    0,28–0,41  0,46–0,68  0,70–1,05  1,27–1,89  1,96–2,93
Reuss (8 MN/m² + 11,3 GN/m²)  0,08–0,12  0,14–0,20  0,21–0,32  0,38–0,57  0,60–0,89
ren ved (g 0,5), f 4          0,48–0,71  0,78–1,17  1,18–1,77  2,17–3,24  3,22–4,81
```

- **Med den uppmätta blandningen är alla plantor styva.** Läses `s` som
  VF, ger populationens `s` (0,35–0,78) VF 35–78 %. Det ligger över 90 % av örterna i
  tabell 1 (p90 40,5 %), och `E/ρg` hamnar på 1,5–3,3·10⁵ m, alltså nära
  veden.
- **Strukturen förklarar 4 % av höjdens spridning och skottmassan 95 %**
  (varianten av log L, Voigt). Mellan klasserna `s` < 0,45 och `s` ≥ 0,75
  skiljer höjden i median 0,65 mot 1,00 m.
- 72 % av plantorna blir högre än den högsta örten i tabell 1, och 97 %
  behöver en stjälk tjockare än 6 mm.
- Reuss gör alla plantor böjliga, men den motsägs av Niklas 1995: `E/ρ` följer
  VF isometriskt.

**Slutsatsen.** Kriteriet "falsifierat om" i 10.11 är uppfyllt för styvheten:
höjden ur mekaniken skiljer inte plantorna åt med någon tolkning av `s` och
`E` som källorna tillåter. Vedens densitet som andra axel ändrar inte det,
eftersom E/ρ är konstant i ved. Det som skiljer en ört från ett träd i källorna
är inte styvheten per vikt utan **storleken och varaktigheten**:

- örtstjälkarna har bestämd tillväxt, är högst 0,55 m och 6 mm tjocka och
  byggs om varje säsong;
- vedstammen ackumuleras.

I modellen når låga och höga `s` samma massa (korrelation 0,03). En planta
på 23 kg med `s` = 0,35 är mekaniskt en styv stam, inte en jättetuva. Om den
ska vara en ört måste dess massa sitta i många kortlivade skott, och det är
modulariteten och den klonala tillväxten (P6 punkt 3), inte styvheten.
Beslutet om axel, punkt 4 i ordningen, gäller därför en annan fråga än den
10.11 ställde (TODO 4).

#### 10.11b Höjden som val: skottet, bladens last och höjdens kostnad — *Byggt i 0344* (3 december)

**Målet** (användaren, 3 december): lägre växter som täcker marken. Kronans
bas (10.11, ordningens steg 3, beslut (a) samma dag) ger dem inte. I
slutläget efter 0342 (`runs/p342`, frö 1 och 2) är bladarean per bevuxen
cell 2,3 i median, 4,0 i 90:e och 5,2 i 99:e percentilen. Monsi & Saekis
kompensationspunkt 3,7 % nås först vid Λ = ln(1/0,037)/0,5 = 6,6, alltså i
0,05 % av cellerna. Ett överslag ur modellens egen kolbudget per blad (ε, `rm_blad_20`,
SLA) ger omkring 5 % en sommardag, nära källans tal. Kronans bas byggs när
beståndet sluter sig, och den ger ingen planta skäl att stanna låg.

**Vad källorna säger.**

- **Givnish 1982** (`refs/givnish-1982.pdf`). Höjden är en avvägning mellan
  en kostnad som alltid betalas och en vinst som beror på grannarna.
  - Kostnaden: andelen av ovanjordsmassan i blad sjunker linjärt med
    bladhöjden, `f(h) = 0,832 − 0,0082 · h` med h i cm (ekv. 5, 18
    försommarörter, r² 0,85, fig. 3). Det ger 0,75 vid 10 cm och 0,42 vid
    50 cm.
  - Vinsten: fotosyntesen per bladmassa `g(Δh)` beror svagt på den relativa
    höjden där bladen är glesa och brant där de är täta (fig. 1b).
  - ESS-höjden ges av `−f′(h*)/f(h*) = g′(0)/g(0)` (ekv. 4). I glesa
    bestånd vinner därför de låga.
  - Uppmätt längs en gradient: maxhöjden fördubblas för var sjunde
    procentenhet örttäckning, `log₂ h[dm] = −4,03 + 0,138 · täckning[%]`
    (fig. 2b, r² 0,986 över sex höjdklasser).
  - Klonen är `Z = n · (P + S + V)` (ekv. 1): massan delas på n skott med
    blad P, stjälk S och nerver V, och höjden gäller skottet, inte klonen.
- **Falster & Westoby 2003** (`refs/falster-2003.pdf`, accepterat manus).
  - Höjdens kostnad betalas oavsett grannarna, vinsten bara bland dem, så
    ESS-höjden stiger med beståndets bladarea (manus s. 5).
  - Bara en modell ger samexisterande höjder (Iwasa m.fl. 1985), och
    villkoret är att kostnaden för att hålla blad på en höjd växer
    accelererande med höjden (s. 6).
  - En blandning av strategier kräver fyra villkor (s. 7–8): (a) en resurs
    som kan förköpas, (b) en skala inom den, från fullt ljus till
    kompensationspunkten, (c) en hierarki, (d) en avvägning där den som
    vinner hierarkin kräver en högre basnivå för att bestå. Utan (d) tar
    den högsta allt.
- **Westoby 1998** (`refs/westoby-1998.pdf`). Höjden vid mognad är en av
  tre axlar (blad, höjd, frö) och uttrycker hur mycket tillväxt som hinns
  med mellan störningarna; loppet om ljuset startar om efter varje störning
  (s. 219).

**Vad modellen saknar** (läst i koden 3 december):

1. **Höjden är inget val.** `stjalk_hojd` ger den högsta pelare som hela
   plantans strukturmassa kan bära. Bladandelen `1 − s` är redan Givnishs
   `f`, men `s` och höjden hänger bara ihop genom `(s^1,98 · m)^(1/4)`. En
   planta med lågt `s` och stor massa blir därför både hög och bladrik.
   Stjälken bär bara sig själv (Greenhill); bladens tyngd ingår inte.
2. **Höjden kostar inget att hålla.** Strukturen omsätts med
   `FLORA_TURNOVER_STRUCT` = 0,0083 per månad och kg oavsett höjd, och den
   andas inte. Kostnaden per blad växer alltså inte med höjden, och varken
   Iwasas villkor eller villkor (d) är uppfyllt.
3. **Massan sitter i ett skott** (Givnishs n = 1).

**Förslaget: skottet är den mekaniska enheten, och höjden är dess drag.**

- **Ett nytt locus, skottets höjd `h`,** på logaritmisk skala. Arv och
  mutation i `genetics.py`, semantiken i `phenotype.py`.
- **Stjälken bär bladen.** En pelare med bladen som last i toppen (Euler,
  Niklas 1992 kap. 8) och sin egen vikt (Greenhill) behöver en stjälkmassa
  per bladmassa som växer snabbare än linjärt med höjden. Det är den
  accelererande kostnad som Iwasa kräver, och den kommer ur mekaniken utan
  någon ny konstant. Strukturandelen blir `s = s_krav(h)`. Eftersom
  styvheten följer förvedningen (`E(s)`, 10.11a) är det en implicit ekvation
  som löses en gång per planta och ändras bara vid födseln.
- **Plantan växer genom fler skott,** `n = m_skott / m_per_skott(h)`, inte
  genom att bli högre. Höjden i ljuset (0342) och i bilden blir `h`.
- **Hållkostnaden följer av sig själv.** Strukturens omsättning gäller
  stjälkmassan, som per bladmassa växer med `h`. Kopplingen mellan form
  och liv uppstår också utan nytt: högt `h` ger högt `s`, långsam
  omsättning och lång livslängd (0295); lågt `h` ger bladrik, snabb och
  kortlivad.

**Kontroll, inte anpassning:** `1 − s_krav(h)` ur mekaniken jämförs med
Givnishs ekv. 5 mellan 5 och 80 cm innan något byggs. Följer kurvan linjen
inom ±0,1 är mekaniken förankrad. Avviker den kraftigt saknas något,
troligen nerverna och bladskaften (Givnishs V).

**Beslutat 3 december (användaren):** `s` följer av höjden. Kontrollen mot
Givnish står i 10.11c.

**Byggt i 0344.** Skottets höjd är locus `_T_SKOTT_HOJD`, log-likformigt
mellan 1 cm och 10 m, med startintervallet 0,2–1,6 m. Skottets storlek är
Givnishs optimum (ekv. 2) med nerverna `V = Ω·P^(7/4)` (ekv. A13). Ω = 82
kg^(−3/4) är kalibrerad mot bladmassan per skott (fig. 3), och bladandelen
blir då `0,874 − 0,0093·h` mot uppmätta `0,832 − 0,0082·h`. Säkerhetsfaktorn
är 1 (0343). `s(h)` och skottets massa `M(h)` står i en tabell
(`phenotype.skott_tabell`) som numpy-vägen och tillväxtkärnan delar. Höjden
läses tillbaka ur `s`, så inget nytt fält behövs i store:n. En planta som
väger mindre än ett skott står på `M⁻¹(skott)`. Utfallet står i KRONIKA 0344.

**Mätt över 150 år (0488,** `rapporter/2026-12-07-floran-150-ar.md`).
`oppen6-256-utan-fauna`, frö 1 och 2 vid 30° och ett frö vid 45°, kod före
0476. De låga strategierna (0,1–0,3 m) står kvar men krymper:
- frö 1: 24 % av plantorna vid 50 år, 9 % vid 100 och 6 % vid 150;
- frö 2: 33, 14 och 10 %;
- 45°: 15, 9 och 7 %.

Klassen 1–3 m växer i samma takt, och ingen planta når över 3 m. Höjdens
fördelning har en topp kring 0,4–0,6 m (medianen 0,42 → 0,60 m i frö 1) och
smalnar utan att dela sig. Den slutar vid grundarnas övre gräns, 1,6 m.
Falsifieringsvillkoret nedan är därför varken uppfyllt eller avvisat. Det
som avgör det är om mutationen alls hinner pröva skott över 1,6 m, inte en
längre körning (rapporten 5.2).

**Mätt igen efter 0505 (0507,** `rapporter/2026-12-08-floran-150-ar-0505.md`).
Tre frön vid 30°, kod med fröbanken och blomningen och med 0482:s vidgade
klämma. De låga (0,1–0,3 m) är 25–33 % av plantorna vid 50 år och 6–11 %
vid 150, som i 0488. Höjdens median är 0,56–0,65 m vid 150 år, p99
1,50–1,53 m, och högsta plantan i någon körning är 1,90 m. Klämman höll
alltså inte den övre gränsen: höjden når knappt över grundarnas 1,6 m, och
fördelningen har fortfarande en topp.

**Ordning:**

1. Räkna `s_krav(h)` ur Niklas och jämför med Givnishs ekv. 5. Ingen kod
   ändras.
2. Höjden som locus och `s` ur mekaniken. Mät 50 år med frö 1 och 2: delar
   sig höjden i låga och höga strategier, och i vilka celler?
3. Kronans bas, när bladarean i cellerna når kompensationspunkten.

**Falsifierat om** höjden samlas i en enda strategi trots den accelererande
kostnaden. Då saknas villkor (d) på något annat sätt, till exempel genom
störningen (Westoby) eller etableringen.

**Källa som saknas:** Iwasa m.fl. 1985 (`refs/README.md` avsnitt 11), den
modell Falster & Westoby pekar ut som grunden.

#### 10.11c Kontrollen mot Givnish: mekaniken stämmer med säkerhetsfaktorn 1 — *Mätt* (3 december)

**Beslut 3 december (användaren):** `s` följer av skottets höjd. Användarens
utgångspunkt är att det spontana för en växt är att växa lågt och brett, och
högt bara om höjden lönar sig. Referenserna ska följas.

**Uppställningen** (`runs/c2/givnish_kontroll.py`):
- Data: Givnishs 18 försommarörter, avläst ur fig. 3. Höjd och bladandel `f`
  ur högra panelen och bladmassa per skott ur vänstra. Avläsningen ger
  medelavvikelsen 0,001 mot ekv. 5. Den uppmätta stjälkmassan per skott är
  0,01–1,7 g.
- Mekaniken är Givnishs bilaga A (ekv. A8), med exakta koefficienter. Bladen
  är last i toppen (Euler, π²/4) och stjälken bär sin egen vikt (Greenhill,
  7,837), linjärt kombinerade som i A8. Säkerhetsfaktorn ligger på längden,
  som i `stjalk_hojd`.
- Styvheten följer Niklas 1995, `E/ρg = 10^3,67 · VF^0,98` med `VF = 100 s`.
  Den färska densiteten är 1 206 kg/m³.
- Ur A8 härlett blir koefficienten i A9 τ och inte τ² som i trycket. Med τ
  stämmer A9 utan bladlast med Greenhill inom 12 %.

**Formen.** Stjälkmassan per skott följer
`S ∝ h^1,27±0,12 · P^0,65±0,07` (r² 0,987, 18 arter). Mekanikens exponenter
beror på säkerhetsfaktorn, eftersom den avgör vilken last som dominerar:
bladens last i toppen ger `S ∝ h² · P^½` (Euler) och egenvikten `S ∝ h⁴`
utan `P` (Greenhill). På samma skott och med torrdensiteten 500 kg/m³:

| säkerhet | mekanikens stjälk / örternas (median) | bladandel, mekanik − Givnish | linjen | stjälken skalar som |
|---|---|---|---|---|
| 4 (`STJALK_SAKERHET` före 0343) | 2,74 | −0,22 | 0,719 − 0,0126·h | h^2,37 · P^0,41 |
| 2 | 1,25 | −0,04 | 0,868 − 0,0112·h | h^1,81 · P^0,54 |
| **1** | **0,65** | **+0,09** | **0,934 − 0,0086·h** | **h^1,55 · P^0,61** |
| Givnishs örter | 1 | 0 | 0,832 − 0,0082·h | h^1,27 · P^0,65 |

(Tidigare stod här att mekaniken ger `h^1,87 · P^0,53`. Det gällde
säkerheten 2,2 och torrdensiteten 250 kg/m³, inte modellens konstanter.)

- Med säkerheten 1 ligger lutningen inom 5 % av Givnishs, bladandelen inom
  kriteriet ±0,1, och exponenterna närmast data.
- Kostnaden per blad växer mer än linjärt med höjden vid alla
  säkerhetsfaktorer, alltså den accelererande kostnad som Iwasa och
  Falster & Westoby kräver (10.11b).
- Förvedningen stiger med höjden även hos Niklas örter (`VF ∝ H^0,88`,
  korrelation 0,78), som modellens koppling `VF = 100 s` förutsätter.

**Med säkerheten 4 stämmer nivån inte.** Mekaniken kräver då 2,7 gånger
mer stjälk än örterna har, och kriteriet ±0,1 i 10.11b är inte uppfyllt. Det
som sades om avvikelsen innan säkerheten 1 prövades:

1. **Torrdensiteten.** 500 kg/m³ är ett vedtal. Räknade utan bladlast har
   Givnishs örter säkerhetsfaktorn 2,8 med 500, 3,6 med 250 och 3,8 med 200
   kg/m³. Niklas trend ger 4,1 vid samma höjd (0,24 m). Med en torrdensitet
   omkring 200–250 kg/m³ är de två källorna samstämmiga. Det motsvarar en
   torrhalt omkring 0,2 av Niklas färska 1 206. Den torrhalten är ett
   överslag och har ingen källa.
2. **Säkerhetsfaktorn är inte konstant hos örterna.** Den faller med
   höjden, och båda källorna ger samma exponent:
   - Niklas 1995 (76 arter, egenvikt): `fs ∝ H^−0,34`, korrelation −0,64.
     Median 6,5 under 15 cm, 4,4 vid 15–30 cm och 3,5 vid 30–60 cm. De låga
     örterna är överbyggda: stjälkens diameter är 2,1 mm i median under 15
     cm och 5,2 mm vid 30–60 cm (`D ∝ H^0,58`, mot Greenhills 1,5).
   - Givnish (med bladlasten): `fs ∝ h^−0,34`, och med modellens konstanter
     `fs = 1,02 · (h/1 m)^−0,34`.

   **Trenden kan inte förlängas till träd.** Niklas trend ger 1,5 vid 5 m
   och 0,9 vid 20 m, medan uppmätta träd håller omkring 4 (McMahon 1973;
   Niklas 1992, `refs/niklas-1992.txt` rad 638). Något annat än höjden
   sätter marginalen.

**Vad säkerhetsfaktorn är.** Den är ingen mekanism utan ett uppmätt
förhållande: riktiga stammar står på en bråkdel av den höjd där de knäcks av
sin egen vikt. Niklas 1992 skriver att trädens överskott troligen är barlast
mot dynamiska vindlaster (`refs/niklas-1992.txt` rad 638). Faktorn står
alltså för laster som modellen saknar: vinden mot bladen, regn och snö på
dem, skador. Att den inte är konstant (punkt 2) är vad man väntar sig av ett
tal som står för något annat. I modellens värld finns bara tyngdkraften, och
där är den mekaniska gränsen säkerheten 1: plantan står precis.

**Slutsats och beslut** (användaren, 3 december): stjälkens krav byggs med
säkerheten 1. Det är vad mekaniken ger i en värld med bara tyngdkraft, och
det stämmer med Givnish. Förbehåll:
- Höjden blir billigare än i naturen, med ungefär 1,5 gånger mindre stjälk
  än örterna har. Det drar mot höga plantor.
- Den skillnaden är platsen för vindlasten, som är nästa mekanism. Den ger
  marginalen ur en last och inte ur ett tal, och gör höjden dyr där vinden
  är stark och billig nära marken och under kronorna (Oke 1987,
  vindprofilen; Niklas 1992 kap. 9, luftmotståndet).

**Källor som behövs:**
- örtstjälkarnas torrhalt eller torrdensitet (torrdensiteten 500 kg/m³ är
  ett vedtal; med 200–250 är Givnish och Niklas samstämmiga, punkt 1);
- vindlasten på växter: vindprofilen i och över bestånd och
  luftmotståndet mot bladverk.

### 10.12 Rötterna i djup och bredd — *Beslutat* (5 och 8 december), inte byggt

*Ursprung.* Förslaget 5 december gällde rötterna åt sidorna: rotskivor kring
plantans plats (0417) i stället för rotarean i 3.3. Del 5 i 10.13 (0508)
visade sedan att både blomningens vattensignal (V1) och den falska starten
(K1) hänger på rötternas djup. Floran håller den gemensamma hinken nära
vissningsgränsen, så ingen planta ser regnet. Användaren 8 december: frågan
om rötterna måste hanteras först, och 10.12 tas med i samma utredning.
Källorna, 30 stycken, står i `refs/README.md` avsnitt 20. Några är bokens:
Jackson m.fl. 1996 (`refs/jackson-1996.pdf`), Canadell m.fl. 1996
(`refs/canadell-1996.pdf`) och Schenk & Jackson 2002 och 2002b
(`refs/schenk-2002.pdf`, `refs/schenk-2002b.pdf`).

**I dag.** Rötterna har ingen roll för vattnet (3.7). Cellen har en hink på
1 m med TAW 150 mm (för Gilat motsvarar det 0,92 m). Transpirationen dras ur den efter bladtäckningen, och
plantorna delar den efter blad och skugga. Ytskiktet på 10 cm är FAO-56:s
underskott D inne i samma hink (geologin 4). Det styr markavdunstningen och
groningen. Transpirationen ändrar inte D, så ingen planta torkar ytan. Rotmassan ger bara
näringsandelen, genom rotarean i 3.3.

#### Rötterna nedåt

- **Djupet följer storleken, men svagt.** Medel för maximalt rotdjup:
  örter 1,0 m, gräs 1,1 m, buskar 2,4 m och träd 3,6 m (Tumber-Dávila
  m.fl. 2022, `refs/tumberdavila-2022.pdf`, tabell 2, s. 6). Mot skottets
  höjd gäller `log₁₀ D = 0,05 + 0,39 · log₁₀ H` för örtartade och
  `0,08 + 0,28 · log₁₀ H` för vedartade (tabell 3, s. 8, D och H i m;
  R² 0,20 och 0,24). Att sambandet är log–log läser jag ur figur 5. Det ger
  [räknat] 0,50 m vid 10 cm höjd, 0,87 m vid 0,5 m och 1,4 m vid 1,9 m,
  den största höjden i dag (0507). Storleken förklarar omkring 10 % av
  djupet hos vedväxter (Schenk & Jackson 2002b s. 484). Ingen källa ger
  djupet mot rotmassan i kg.
- **Djupet följer vattnet.** I väldränerad mark följer rotdjupet
  infiltrationsdjupet (Fan m.fl. 2017, `refs/fan-2017.pdf`, s. 1 av 6).
  Rötterna växer "only as deeply as needed", som djupast i subhumitt klimat
  (Schenk & Jackson 2002b s. 481). D95 över 2,4 m förekommer bara under 39°
  latitud (Schenk & Jackson 2002 tabell 6, s. 321). Vid 30° kan alltså en
  meter vara för grunt för vedväxter.
- **Profilen.** Gale & Grigal, `Y = 1 − β^d` med d i cm: gräs β 0,952,
  träd 0,970, buskar 0,978 (Jackson m.fl. 1996 fig. 5, s. 394). Det ger
  [räknat] D50 14, 23 och 31 cm. Gräsen har 44 % av rötterna i de översta
  10 cm.
- **Djupt vatten betyder mer än de djupa rötternas andel.** Hos vete stod
  3 % av rötterna, de under 1 m, för 20 % av vattnet i torka (Canadell
  m.fl. 1996 s. 586, andrahand). Med rötterna samlade i ytan halverades
  transpirationen efter 30 dygn i ett modellförsök (Feddes m.fl. 2001,
  `refs/feddes-2001.pdf`, fig. 4, s. 2801).
- **Walters två lager** stöds av 25 av 36 studier. I torra savanner under
  650 mm är det 7 av 8 (Ward m.fl. 2013, `refs/ward-2013.pdf`, s. 621,
  fig. 2). Förvalens 551 mm och oppen6:s 316 mm ur planeten (0523) ligger där. Regn på 5–15 mm når bara gräsets
  översta centimetrar (s. 625). Unga trädplantor tar vatten grundare än
  gräset och måste växa förbi det (Sankaran m.fl. 2004,
  `refs/sankaran-2004.pdf`, s. 485–486).
- **Hur modellerna gör.** ED2.2 har en gemensam mark per lapp, och varje
  kohort når ned till sitt eget djup (Longo m.fl. 2019,
  `refs/longo-2019a.pdf`, s. 4317). Uttaget fördelas på lagren efter
  lagrets andel av det tillgängliga vatten kohorten når (ekv. 96,
  s. 4331). Stressen räknas över kohortens egen rotzon
  (`refs/longo-2019b.pdf`, ekv. S201–S203, s. S67). Djupet följer stammens
  diameter, `z = −1,114 · DBH^0,422` (ekv. S210, s. S69). Feddes fördelar
  sänkan efter rottätheten och skriver ned den med α(h) (ekv. 4–5,
  s. 2799–2800). Schenk 2008 tömmer lagren uppifrån och ned
  (`refs/schenk-2008.pdf`, s. 1120).
- **Rötternas fart nedåt saknas för vuxna**: "how quickly, if at all" är
  olöst (Schenk & Jackson 2002 s. 325).

#### Groddplantans rot (K1)

- **Fart.** Efter 42 dygn var rotdjupet 60–560 mm hos 42 arter, de flesta
  3–6 mm/dygn [räknat] (Reader m.fl. 1993, `refs/reader-1993.pdf`, s. 546,
  fig. 1). Gräsplantor i torkande sand växte 3–8 mm/dygn (Hanslin m.fl.
  2019, `refs/hanslin-2019.pdf`, fig. 1b, avläst). Medelhavsbuskar i fält
  nådde 16–60 cm på 153 dygn, alltså 0,4–3,3 mm/dygn [räknat] (Padilla &
  Pugnaire 2007, `refs/padilla-2007.pdf`, tabell 1, s. 492). Inget tal
  finns för de första två veckorna i jord.
- **Kapplöpningen.** De översta 5–10 cm torkar på 5–25 dygn i torrt klimat
  (Leishman & Westoby 1994, `refs/leishman-1994.pdf`, s. 256, andrahand).
  I Hanslins sand gick torkfronten omkring 13 mm/dygn, och rötterna hann
  inte med efter dag 17 (avläst).
- **Djupet avgör där det finns fuktig jord att nå.** Överlevnaden följde
  rotdjupet: 100 % för arter som nådde under 45 cm och 20–40 % kring
  22 cm. Den följde inte rot:skott-kvoten (Padilla s. 489, 492, fig. 2).
  Under ≈ 8 % markfukt etablerades inget, och över ≈ 18–20 % etablerades
  alla (s. 492–493; silt, procent och inte Ψ). Där ytan återfuktas ofta
  avgör i stället rotens andel och fröets massa (Lloret m.fl. 1999,
  `refs/lloret-1999.pdf`, s. 213; Markesteijn & Poorter 2009,
  `refs/markesteijn-2009.pdf`, tabell 4, s. 320).
- **Uthålligheten när vattnet är slut** följer fröets massa. Fyra dygn
  gamla plantor i grunda krukor levde 7,5–14,5 dygn, r 0,73 mot fröets
  massa (Larson m.fl. 2020, `refs/larson-2020.pdf`, fig. 4c, s. 975).
  Plantor utan vatten efter dag fyra levde omkring 6 dygn under 0,15 mg och
  upp till 110 dygn för 8–22 mg (Leishman fig. 9, s. 256, avläst). Torka
  av den längden är en fjärdedel av säsongens torrperioder i södra
  Kalifornien (Larson 2020 s. 977).
- **Dödsorsakerna** över 20 arter: herbivori 38 %, torka 35 %, svamp 20 %.
  Torkan dominerar i medelhavsklimat, svampen i fuktig tropik (Moles &
  Westoby 2004, `refs/moles-2004b.pdf`, s. 194, tabell 1).
- **Plasticitet.** Roten djupnade i torr jord hos 7 av 42 arter, blev
  grundare hos 5 som sedan dog, och var oförändrad hos 30 (Reader s. 543,
  548). Svaret syns i djupet, inte i mer rotmassa (Hanslin, tabell 1).

#### Rötterna åt sidorna

- **Rotkonkurrensen är storlekssymmetrisk.** Upptaget är proportionellt
  mot rotsystemets storlek, alltså lika per rotmassa (θ = 1). Ljuset
  konkurreras däremot asymmetriskt (Casper & Jackson 1997,
  `refs/casper-1997.pdf`, s. 560–561; Schwinning & Weiner 1998,
  `refs/schwinning-1998.pdf`, s. 449; Weiner 1990, `refs/weiner-1990.pdf`,
  fig. 3). Underlaget är mest krukförsök, och för vatten finns inget mätt:
  "nothing is known about the size symmetry" (Schwinning & Weiner s. 447).
  **Delningen i 3.3 gör redan just detta.** Formen saknar källa, men
  symmetrin har en.
- **Skivor med överlapp lägger till en asymmetri som inte är belagd.** I
  Weiners zone of influence, `A = cB^(2/3)` (Weiner m.fl. 2001,
  `refs/weiner-2001.pdf`, ekv. 1–2, s. 440), delas överlappet lika.
  Den större plantan vinner ändå, eftersom en mindre del av dess skiva
  ligger i överlappet (s. 440; Schwinning & Weiner fig. 1).
- **Den verksamma skivan är liten.** *Abutilon* nådde 32 cm, men zonen
  täckte 11 % av ytan inom den (Casper m.fl. 2003,
  `refs/casper-2003.pdf`, s. 2318). Med den största utbredningen som radie
  blir skivan omkring nio gånger för stor [räknat]. Sannolikheten för rot
  avtar exponentiellt med avståndet, med längdskalan 11–13 cm (ekv. 2–3,
  fig. 2).
- **Utbredningen** är i medel dubbla skottets bredd hos vedväxter
  (Tumber-Dávila s. 1, 9). För örtartade gäller
  `log₁₀ L = −0,1 + 0,56 · log₁₀ W` (tabell 3), så små örter når relativt
  längre.
- **Etablering under en vuxens rötter.** Rekryteringen lyckas bäst i
  luckor där de vuxnas rottäthet är lägst (Casper & Jackson s. 562). Det
  enda talet är en modellregel med antagna parametrar, `P = 1 − 2F` (Berger
  & Hildenbrandt 2000, `refs/berger-2000.pdf`, ekv. 8, s. 294). Inget
  samband mellan överlevnad och rottäthet är mätt.
- **Medelfältet utan parvisa ytor** [härlett]. Om skivorna ligger slumpvis
  och överlappet delas lika får plantan i i medel
  `A_i · (1 − e^(−μ_i)) / μ_i` av cellen, där `μ_i = Σ_(j≠i) A_j`. Det är
  proportionellt mot A_i (θ = 1), och summan blir `1 − e^(−ΣA)`. Dagens
  `min(A, 1) / max(1, ΣA)` är gränsfallet med plantor kant i kant.
  Vedväxter i torr mark ligger nära kanten-i-kanten-fallet, med rötter som
  undviker varandra (Casper 2003 s. 2319), och *Abutilon* nära slumpfallet.

#### Vad det betyder för modellen

1. **Det som saknas ligger på djupet, inte vid sidan.** Med en hink späds
   varje regn ut över en meter: 20 mm höjer en nästan tom hink med 12 %
   [räknat], men fyller nästan ytskiktet (TEW 18,9 mm). Regnet blir då en
   signal bara för den som har rötter i ytan. Det är därför ingen planta i
   del 5 når −0,2 MPa. Ytan ligger däremot över −0,5 MPa 34–58 timmar i
   veckan på sommaren vid 30° (J2, 0495).
2. **K1 blir en mekanism, inte en regel.** En groddplanta som bara når
   ytskiktet får inget kol när ytan torkar. Den betalar då sin respiration
   ur fröets reserv och svälter (döden ur kolet, 10.9, 0294). Larson och
   Leishman ger uthålligheten att pröva mot, i stället för att lägga in den.
3. **Åt sidorna har dagens delning stöd i symmetrin.** Det som saknar stöd
   är att rötterna ligger kant i kant. Skivor med parvist överlapp skulle
   lägga till en asymmetri som fältdata inte visar.

#### Modellen — *Beslutat* (8 december)

Användaren 8 december valde modellen i sju punkter efter två genomgångar.
Den första genomgången föreslog att vattnet skulle delas efter efterfrågan
och att delningen i 3.3 skulle stå kvar. Användaren påpekade att lagren och
sidleden hör ihop, och vid den andra genomgången föll tre saker:
- Veckotakten räcker inte för ett ytskikt på 16 mm.
- Med två lager betyder djupet nästan ingenting om plantan når hela det
  djupa lagret.
- Kant i kant motsäger modellens egna platser.

Timtakten godtogs. Användaren valde också bort en mätning av ΣA före
beslutet, eftersom det är mekanismerna som ska fastställas.

1. **Lager per cell:** ytan (Ze = 0,10 m) och lagren under den ned till
   rotzonens botten, i mm. Först två lager; sedan 0514 en lista
   (`lagergranser_m`), och användaren valde tre lager med gränsen 0,30 m
   (antalet lager, nedan). Markens sida står i geologin 4, "Två lager i
   rotzonen":
   - regnet fyller ytan först, och överskottet går till djupet;
   - markavdunstningen tas bara ur ytan;
   - plantorna når ytan ned till vissningsgränsen, 16,3 mm
     (`1000 · (θFC − θWP) · Ze` ur Gilats kurva), medan avdunstningen
     torkar den till TEW, 19 mm;
   - djupet rymmer resten av TAW, 150 − 16,3 = 133,7 mm. Med Gilats kurva
     motsvarar TAW 150 mm ett rotdjup Zr på 0,92 m, inte 1 m.
2. **Rotdjupet per planta:**
   - Målet är `log₁₀ D = 0,04 + 0,34 · log₁₀ H`, med D och H i m. Det är
     sambandet för alla livsformer (Tumber-Dávila tabell 3, s. 8). Modellen
     saknar livsformer som kategorier. Taket är rotzonens botten, Zr =
     0,92 m för Gilat (`phenotype.rotdjup_mal`).
   - Roten växer mot målet med 4 mm per dygn. Det valet ligger inom
     källornas 3–6 (Reader fig. 1; Hanslin fig. 1b) och är märkt som valt
     i koden.
   - Djupet minskar aldrig: ett betat skott lämnar rötterna kvar.
   - Groddplantan börjar på djupet 0. En sådd planta börjar på sitt mål.
   - Rotdjupet är `flora_rotdjup` och växer i inkomstpasset (0515).
3. **Profilen.** Rotarean fördelas på lagren efter Gale & Grigal med det
   globala β 0,966 (Jackson 1996, `refs/jackson-1996.pdf`, s. 391),
   avkortat vid D (`phenotype.rotprofil`): lagret mellan b och b′ får
   `(Y(min(b′, D)) − Y(min(b, D))) / Y(D)` med `Y(z) = 1 − β^(100 z)`, och
   en planta grundare än Ze har allt i ytan. *Strukit 8 december
   (användaren):* andelen `(D − Ze)/(Zr − Ze)` av det djupa lagret. Med
   Feddes per lager (punkt 5) verkar djupet genom profilen. Ett lager är ett
   jämnt fuktigt förråd med samma α för alla rötter, och andelen ändrar
   inte det. Förbehållet är att en grund rot dricker ur samma förråd som
   vattnet längre ned i lagret. Det rättas bara med fler lager.
4. **Åt sidorna gäller medelfältet i varje lager.**
   - Plantan når `a_i,k = A_i,k · (1 − e^(−μ_i,k)) / μ_i,k` av lagret k,
     där `A_i,k` är rotarean i lagret och `μ_i,k = Σ_(j≠i) A_j,k`.
   - Formeln följer av att plantorna står slumpvis i cellen (0498).
   - Vattnet under bar mark blir orört av plantorna. Ur ytan avdunstar det
     ändå.
   - Det som når över cellkanten sprids som i 3.3.
5. **Uttaget per lager i markpassets takt, efter Feddes** (*ändrat 8
   december, användaren:* stressen per lager i stället för samlad):
   - Efterfrågan kommer ur bladen som i dag (3.7): `Kcb · ET₀ · dygn ·
     täckning` per cell, och plantans del är `eff`, blad gånger skugga.
   - Den potentiella transpirationen fördelas på lagren efter cellens
     rotvikt, `Σ eff_i · rotandel_i,k / Σ eff_i`. Varje lager skrivs ned
     med sin egen stressfaktor, `α_k = W_k / ((1 − p) · TAW_k)` högst 1
     (FAO-56 ekv. 84 per lager). Det är Feddes ekv. 4–5
     (`refs/feddes-2001.pdf`, s. 2799–2800), med FAO:s linjära gren som
     α; Feddes 2001 ger inga tal för trapetsens hörn.
   - *Valt bort:* ED2:s samlade stress över plantans rotzon
     (`refs/longo-2019b.pdf`, S201). Den lät profilen avgöra bara
     åtkomsten. Med Feddes avgör profilen var plantan dricker. Feddes
     saknar ED2:s kompensation, och verkligheten ligger någonstans mellan
     de två.
   - Inom ett lager delas uttaget mellan plantorna efter `eff · rotandel`.
     α är densamma för alla rötter i lagret. Därför räcker en vikt per
     cell och lager, som floran skriver en gång i veckan (`World.rotvikt`),
     och ingen kärna per planta behövs.
   - Markpasset går ett dygn (`takt_varld_dygn` = 1), också med timtick.
     Det summerar `Tr/ET₀` per lager och cell. Floran gör kol av veckans
     summa med förra veckans andelar, eftersom det var med dem vattnet
     drogs. En planta som inte fanns då har inte transpirerat.
     `A = min(ljus, vatten/pris)` som förut.
6. **Den falska starten följer av punkt 2–5.** Groddplantan når bara ytan
   tills roten passerat 10 cm, vilket tar omkring 25 dygn. Torkar ytan
   får den inget kol och svälter ur fröets reserv (10.9). Uthålligheten
   ur Larson 2020 och Leishman 1994, 6–14 dygn för små frön, är provet,
   inte en regel.
7. **Näringen** ligger kvar i en pool per cell och delas efter hela
   rotarean, med samma medelfält i en egen ändring.

**Antalet lager** (användaren 8 december). Varje lager är ett omrört
förråd. Vattnet rör sig bara nedåt, över fältkapaciteten, och dygnet är
steget. Fler lager ger en finare profil och fronter, och beräkningen kostar
nästan inget. Men utan flöde under fältkapaciteten blir ett regn liggande
där det stannade, och upptaget beror på antalet lager: α är begränsad till
1, så ett tunt fullt lager ger mer än samma vatten utspätt i ett tjockt.
Många lager kräver Richards ekvation, alltså flöde efter vattenpotentialen
med van Genuchten–Mualem, och steg på timmar. Det är en annan modellklass.

Gränserna sätts därför där något läser dem eller en källa sätter dem:
- 0,10 m: FAO:s avdunstningsskikt och groningen;
- 0,30 m: Jackson 1996 tabell 1 redovisar rötterna i de översta 30 cm, och
  Borchert 1994 s. 1438 skriver att ytjordens 30–40 cm torkar inom en
  månad;
- Zr: rotzonens botten.

Ur profilen med tre lager (ytan, 0,10–0,30, 0,30–Zr):
- vid D = 0,50 m, en planta på 10 cm: 37 / 44 / 19 %;
- vid D = 0,92 m: 31 / 37 / 33 %.

Användaren valde tre lager, med en jämförelse mot sex. *Förval sedan
0516.* Mätt med koden i 0515 (`runs/p13-r1/`, `oppen6-256-utan-fauna`,
frö 1, år 5–10). Sex lager har gränserna 0,10, 0,20, 0,30, 0,45 och
0,65 m:

| lager | massa, kg | transpiration, mm/år | vattnet satte | Ψ p50, MPa | över −0,2 MPa |
|---|---|---|---|---|---|
| 2 | 2 975 113 | 169 | 0,447 | −0,96 | 4,1 % |
| 3 | 3 016 746 | 171 | 0,440 | −1,02 | 3,4 % |
| 6 | 3 004 833 | 170 | 0,433 | −0,97 | 4,5 % |

- **Utfallet skiljer högst 1,4 % i massan.** Antalet lager spelar alltså
  liten roll för beståndet när ytan är ett eget lager.
- Omfördelningen under fältkapaciteten, som hinkmodellen saknar, väger
  inte tungt i det här klimatet. Richards ekvation behövs inte för
  beståndets skull.
- Ψ här är hela rotzonens, `soil_water/TAW`. Ψ per planta över dess egna
  lager är mätningen för beslut 9.
- Med två lager (0512–0513) och samlad stress var utfallet ett annat:
  massan 1,9 miljoner kg och transpirationen 89 mm/år. Skillnaden kom ur
  Feddes per lager, inte ur antalet lager.

**Valt bort:**
- **Många lager:** utan flöde under fältkapaciteten lägger de inte till
  fysik (ovan).
- **Ett ärftligt djup:** kostnaden saknar tal.
- **Delningen efter efterfrågan inom lagret:** rötterna skulle inte få
  någon roll.
- **Kant i kant:** motsäger platserna.
- **Skivor med parvist överlapp:** en asymmetri utan stöd, och parvis
  kostnad.
- **En regel för den falska starten:** mekanismen finns.
- **Etablering i en annan plantas skiva:** saknar tal.

**Kända brister:**
- Formen för rotarean i 3.3 (SRA och 1 − s) saknar källa. Den blir ett
  eget steg, och Tumber-Dávila tabell 3 och Casper 2003 är kandidaterna.
- Det djupa lagret antas jämnt fuktigt.
- Rottillväxten är inte ärftlig.
- Näringen saknar lager.

**Ordning (TODO.md P13 R).** Varje steg är en dynamikändring med en egen
körning:
1. ~~Uttaget i markpassets takt ur dagens hink~~: *byggt i 0511.*
   Floran läser veckans summa av `Tr/ET₀` per cell (3.7). *Mätt*
   (`runs/p13-r1/`, `oppen6-256-utan-fauna`, frö 1, år 5–10, mot 0510):
   - Beståndet, massan, rotzonens Ψ och markvattnet är oförändrade inom
     bruset. Plantorna är 433 608 mot 434 032, och massan +0,6 %.
   - Vattnet sätter inkomsten för 79 % av plantorna i båda körningarna.
   - **Plantorna transpirerar 39 mm om året av 569 mm regn, alltså 7 %.**
     Markvattnet står på 3,7 mm i median av 150.
   - Orsaken är utspädningen i hinken. Avdunstningen läser ytskiktet, som
     ett regn väter så att Kr = 1. Transpirationen läser hela metern, så
     Ks ≈ 3,7 / 60 ≈ 0,06. Samma regn är alltså vått för avdunstningen och
     torrt för plantorna.
   - Steg 2–3 tar bort den asymmetrin.
2. ~~Två lager, där alla plantor når båda fullt~~: *byggt i 0512*
   (geologin 4). *Mätt* (`runs/p13-r1/`, som steg 1, år 5–10, mot 0511):
   - **Massan +34 %** (1 471 969 mot 1 099 162 kg), och plantorna +6,8 %.
   - **Transpirationen** steg till 61 mm om året (11 % av regnet), från 39.
   - Vattnet satte inkomsten för 72 % av plantorna, mot 79 %.
   - Rotzonens Ψ i median −1,16 MPa mot −1,26, och 1,8 % av cellerna
     ligger över −0,2 MPa, mot 1,3 %.
   - Mekanismen: avdunstningen når inte längre djupets vatten. I en hink
     tog avdunstningen ur hela förrådet, också det regn som runnit djupare
     än ytan.
   - Ks räknas fortfarande över båda lagren tillsammans, så en vuxen
     planta ser alltjämt regnet utspätt. Det avgörs i steg 3.
   - *Ordningen inom dygnet rättad i 0513* (geologin 4). Kr och Ks räknas
     ur samma läge, som i FAO-56. Mot 0512: massan +32 % (1 944 291 kg),
     plantorna +3,1 %, transpirationen 61 → 89 mm om året (16 % av
     regnet), och vattnet satte inkomsten för 63 % mot 72 %. Ψ i median
     −1,06 MPa, och 2,3 % av cellerna ligger över −0,2 MPa.
3. ~~Rotdjupet och profilen med Feddes per lager~~, och därmed den falska
   starten: *byggt i 0515*, med två lager. *Mätt* (`runs/p13-r1/ny5`, år
   5–10, mot 0513–0514):
   - **Massan +53 %** (2 975 113 kg), och plantorna +6,5 %.
   - **Transpirationen 89 → 169 mm om året, 30 % av regnet.**
   - Vattnet satte inkomsten för 45 % av plantorna, mot 63 %.
   - Rotzonens Ψ i median −0,96 MPa, och 4,1 % av cellerna ligger över
     −0,2 MPa.
   - Mekanismen: rötterna i ytan dricker med ytans egen stress. Ett regn
     som väter ytan når dem fullt, i stället för att spädas ut över hela
     rotzonen.
   - Rotdjupet är 0,66 / 0,83 / 0,92 m (p10/p50/p90). 0,3 % av plantorna
     är grundare än 0,10 m, alltså groddplantor som bara når ytan.
   - Körtiden steg från 143 till 220 s på tio år. Det är inte profilerat
     var tiden går.
4. ~~Medelfältet i sidled för vattnet~~: *struket 8 december* (användaren,
   beslut 10e). Lagren är omrörda, så medelfältet kan bara verka på två
   sätt, och inget av dem fungerar nu:
   - **Ett tak per planta, `a · W` per dygn,** binder nästan aldrig.
     Kvoten mellan tak och efterfrågan, `a · 0,4 · TAW / (T_p · rotandel)`,
     beror inte på vattnet och ligger omkring 30 för en medianplanta i det
     djupa lagret. Rotarean räknad ur de sparade plantorna efter 0505
     (`runs/p150-0505/`): A per planta 0,006 / 0,24 / 2,9 efter 150 år.
   - **Två fack per lager, med och utan rötter,** är rätt fysik, men
     effekten hänger helt på rotareans storlek, som saknar källa (3.3).
     Täckningen `1 − e^(−ΣA)` var 41 % efter 25 år och 92 % efter 150.
     Facken drar också med sig ytskiktet, så avdunstningen och groningen
     måste välja fack, och det är etableringen i punkt 1 ovan.

   Frågan tas upp igen när rotarean har en form ur källorna (beslut 11).
5. Medelfältet i sidled för näringen, efter beslut 11.
6. **Rotens omfång (beslut 11): *beslutat 10 december (användaren,
   0533)*.** För vattnet mäts roten som längd per lager (12 (a)), och för
   näringen delas cellen efter andelen av cellens rotlängd. Se "Beslut 11"
   nedan, med de öppna punkterna. Det som utreddes: ersätta
   `6,7 · rot · (1 − s)/11` i 3.3. Kandidaterna är rotsystemets utbredning
   mot skottets bredd (Tumber-Dávila tabell 3) och den verksamma zonen,
   omkring en tredjedel av den största utbredningen (Casper 2003 s. 2318).
   Förslaget läggs fram innan något byggs.
7. **Rotmassans roll för vattnet (beslut 12): *beslutat 10 december
   (användaren, 0532), alternativ (a)*, Gardners tak per planta och lager.
   Formen och det som behövs står under "Förslag till beslut 12" nedan.**
   Bakgrunden: I dag ger mer rot
   inget vatten: djupet följer höjden, och Feddes delar efter bladens
   efterfrågan. Rotandelen kostar alltså utan att ge något, och det
   förklarar troligen att den inte väljs (10.5). Kandidaten är ED2:s
   tillgång tillsammans med Feddes: finrotens massa gånger vattnet,
   `Ĝr · Cr · W*` (`refs/longo-2019b.pdf`, S201). Ĝr är en kalibrerad
   standard, 150–160 m²·kgC⁻¹·år⁻¹ för tempererade och 600–900 för tropiska
   typer (tabell S5–S6). Förslaget läggs fram innan något byggs.

   Källpasset i 0530 (nedan) ändrar kandidaterna för både 11 och 12.

#### Vad modellerna gör: rotmassan, rotlängden och delningen av lagrets vatten — *Förslag* (9 december, 0530)

Källpasset inför beslut 11 och 12. Fisher m.fl. 2018 (§3.9.3) pekade på
växthydrauliken. Källorna står i `refs/README.md` §22. Användaren hämtade
samma kväll Sperry 1998, Kennedy 2019, Scheiter 2013 och Jackson 1997, och
de är lästa i fulltext (0531; punkt 8 nedan). Olästa är Hickler 2006 och
Scheiter & Higgins 2009. aDGVM2:s ekvationer lästes i
`refs/langan-2025b.pdf` S3, eftersom Scheiter 2013 inte har några.

**1. De stora modellerna har samma lucka som vi.**
- LPJ (`refs/sitch-2003.pdf`) har två lager med fast rotandel per typ
  (tabell 1, s. 164). Tillgången är `E_max · Σ z_i w_i` med E_max = 5
  mm/d (s. 169, tabell 3).
- LPJ-GUESS (`refs/smith-2001.pdf`) delar uttaget efter typens rotandel
  per lager (supplement s. 2).
- Rotmassan är i båda bara en kostnad i en föreskriven balans mellan blad
  och rot (Sitch ekv. 2, Smith supplement ekv. 14). Urvalet kan alltså inte
  välja den där heller. Det är samma läge som hos oss (10.5).

**2. I växthydrauliken ger roten vatten genom sin längd.** SPA, CLM5,
TFS-Hydro, FATES-Hydro och aDGVM2 räknar alla rotlängden per lager som
finrotsmassan gånger specifik rotlängd (SRL). Längden bestämmer jordens
ledningsförmåga mot roten genom Gardners cylinder:
`R_s = ln(r_s/r_r) / (2π L K_jord)` med `r_s = (π L)^−½`
(`refs/williams-1996.pdf` ekv. A2, s. 927; aDGVM2 S66–S67; CLM5 2.11.2,
2.11.18). K_jord är jordens ledningsförmåga vid lagrets Ψ.
- Mer rot ger mer vatten, men med avtagande vinst. aDGVM2 säger det rakt
  ut: "root biomass is required for water uptake" (`langan-2025b`
  s. 27).
- När lagret torkar faller K_jord med flera tiopotenser, och uttaget
  flyttas av sig självt till fuktigare lager. Kompensationen följer av
  mekanismen (Xu 2023 supplement S4; CLM5 2.11.14) och behöver ingen egen
  regel.

**3. Ingen modell ger plantan en egen rotarea i sidled för vattnet.**
- TFS-Hydro och FATES-Hydro låter alla plantor i cellen dela lagrets
  rhizosfär. Rötterna är "well-mixed (regardless of the individual tree to
  which they belong)" (`christoffersen-2016-supplement-s1` s. 7).
  - Geometrin, r_s, kommer ur cellens samlade rotlängd i lagret (S20).
  - Varje plantas andel är dess rotlängd delad med cellens, `l_j/l_comm`
    (S25, S97; `xu-2023-supplement` S1, S5).
  - Författarna kallar delad och individuell rhizosfär "extremes on a
    spectrum" och valde den delade, "because water is not a directional
    resource" (S1 s. 23).
- aDGVM2 har en gemensam lagrad vattenpool per hektar
  (`kumar-2021-supplement` s. 2).
- Fisher 2018 (§3.9.3) sammanfattar: modellerna antar "perfectly
  symmetric competition" inom en jordvolym.

Vattnet som ingen rot når fick i beslut 10e två fack som förslag, och det
ströks. Här har det en annan form. Ett lager med lite rot har stort r_s och
låg ledningsförmåga, så vattnet nås långsamt i stället för inte alls.

**4. Plantans Ψ.**
- CLM5 kopplar en Ψ_root parallellt mot alla lager (2.11.23). Det ger
  samma sak som 9c: lagren väger efter vad de faktiskt ger.
- FATES-Hydro löser lagren i ordning efter fallande ledningsförmåga
  (supplement S4), vilket ger en underförstådd vikt efter ledningsförmåga.
- Couvreur 2012 har fasta vikter (SSF, ekv. 17) och lägger torkan i en
  kompensationsterm (ekv. 11).

Ψ_utt (9c) står sig med alla tre. Byggs alternativ (a) nedan blir vikterna
det verkliga uttaget per lager.

**5. Tal ur källorna.**

| storhet | värde | källa |
|---|---|---|
| SRL för finrötter (≤ 2 mm) | gräs 118 m/g, buskar 30, träd 12,2 | Jackson 1997 s. 7363 |
| finrotsdiameter | gräs 0,22 mm, buskar 0,44, träd 0,58 | Jackson 1997 s. 7363 |
| levande finrot per biom | 0,13–0,95 kg/m², 2,6–112 km/m², rotareaindex 4,6–79 | Jackson 1997, tabell 1, s. 7363 |
| rotradie i SPA | 0,35 mm | Williams 1996, tabell 1, s. 920 |
| lägsta bladpotential, ek och lönn | −2,5 MPa | Williams 1996, tabell 1 |
| finrotens vävnadsdensitet | gräs 0,21 g/cm³, buskar 0,22, träd 0,31 | Jackson 1997 s. 7364 |
| Ksat, sandy loam (Campbell) | 53,2 mol s⁻¹ MPa⁻¹ m⁻¹ ≈ 81 cm/d | Sperry 1998, tabell 2, s. 350 |
| rotradie i Sperrys modell | 0,1 mm | Sperry 1998 s. 352 |
| p50 och c_k för hela plantan, tropisk skog | −1,75 MPa och 2,95, kalibrerade | Kennedy 2019, tabell 1, s. 493 |
| srl i FATES | Gamma[1,70; 35,31] m/g | Xu 2023, tabell 1, s. 6271 (Iversen 2017) |

Jacksons tal hänger ihop: 0,95 kg × 118 m/g = 112 km, och 112 km × π ×
0,22 mm ≈ 77 m², nära 79.

**6. Överslag: när begränsar rotlängden?** Räknat av mig och inte mätt i
modellen (`runs/p13-r3/gardner_gilat.py`, utanför git).
- **Antaganden:**
  - Gilats van Genuchten–Mualem-kurva (`jordar.py`) med Gilats egen Ksat,
    660,1 cm/d. Den kommer ur samma tabell som kurvan (Assouline & Or
    2014, `refs/assouline-2014.pdf`, tabell 1, s. 4789).
  - Rotradie 0,25 mm.
  - Rotytan vid hinkens vissningsgräns, −1,5 MPa (Ψ_min, se "Byggets
    öppna tal").
  - Flödet räknat med matriskflödespotentialen över ett lager på 0,5 m.
- **Största tillgång, mm/d:**

| rotlängd | r_s | −0,1 MPa | −0,3 | −0,6 | −0,9 | −1,2 | −1,4 |
|---|---|---|---|---|---|---|---|
| 1 km/m³ (glest) | 18 mm | 800 | 67 | 13 | 4,0 | 1,2 | 0,31 |
| 10 km/m³ (skog) | 5,6 mm | 11 000 | 920 | 174 | 55 | 17 | 4,3 |
| 100 km/m³ (gräs) | 1,8 mm | 170 000 | 15 000 | 2 800 | 870 | 260 | 68 |

- **Slutsatser:**
  - Mot en efterfrågan på 3–5 mm/d binder glesa rötter under omkring
    −0,9 MPa. Skogens täthet binder först nära vissningsgränsen, och
    gräsets inte alls.
  - Taket verkar alltså mest där rötterna är glesa i förhållande till
    efterfrågan: groddplantor, plantor med låg rotandel, och torrtiden i
    Aw, Csa och BSh (0528). Det är där urvalet på rotandelen kan verka.
    Det som avgör är plantans rotlängd mot dess bladyta (Sperrys
    A_R:A_L), inte cellens täthet. Mätningen efter bygget får visa hur
    ofta det sker.
  - De första versionerna (0530–0531) räknade med 106 cm/d ur minnet och
    med Sperrys 81 cm/d för Campbells sandy loam, och med Ψ_min −2,5 MPa.
    De gav en gräns omkring −0,45 MPa för glesa rötter. Gilats eget tal
    flyttar den till omkring −0,9.
- **Förbehåll:**
  - Rotens eget radiella motstånd står i serie och är utelämnat. Det är
    dåligt belagt; Xu 2023 sätter det "empirically".

**7. Fällor i källorna.**
- TFS S23 och Xu ekv. 13 har π där Gardners formel har 2π. Sperry 1998
  har 2π (ekv. 6, s. 349, efter Campbell 1985), och 2π är den exakta
  lösningen för stationärt radiellt flöde mot en cylinder. Vi använder
  2π. Faktorn ändrar taket med en faktor två.
- Kennedy 2019 ekv. A8 (s. 507) är tryckt som ett motstånd,
  `(k_r + k_s)/(k_r k_s)`. Texten säger "two resistors in series", alltså
  `k_r k_s/(k_r + k_s)`.
- TFS S56 är tryckt som `(r_k − r_{k−1})²`.
- aDGVM2 summerar lagrens rot- och jordmotstånd i serie (S62, S65), inte
  parallellt. Det är fysikaliskt tveksamt och ska inte tas över.
- Sitchs tal i tabell 1 och 3 är OCR-lästa och bör kontrolleras mot
  pdf:en.

**8. Det fulltexten tillförde (0531).**
- **Sperry 1998: rotlängden ger vatten, med avtagande vinst.**
  - Modellen har en jordvolym utan lager. Rhizosfären är Gardners cylinder
    med `r_max = (π L)^−½` (ekv. 8, s. 350) och Campbells K(Ψ) (ekv. 5).
  - Ett tak i transpirationen, E_crit, nås när ledningsförmågan någonstans
    i kedjan faller mot noll (bilagan, s. 359).
  - Rotarea mot bladarea (A_R:A_L) prövades mellan 0,24 och 40. Vid låg
    kvot, grov jord eller tåligt xylem begränsar rhizosfären, och då ger
    mer rot mer vatten nästan linjärt.
  - Över en tröskel tar xylemet över, och "increases in A_R:A_L beyond
    the threshold confer progressively diminishing returns with respect
    to water uptake … a waste of root biomass" (s. 357).
  - Tröskeln ligger mellan "< 0,20 i fina jordar" och "> 40 för grova
    jordar och/eller tåligt xylem" (s. 347). Alla jordar finare än loam
    var xylembegränsade.
  - Tabell 3 (s. 352): 40 % mer rotlängd vid samma r_max gav E_crit
    +28,6 %, och 40 % mindre r_max vid samma längd gav +10,7 %. "Total
    root length was more important than density."
  - *Följd för (a):* utplaningen kommer hos Sperry från plantans eget
    xylem, inte från jorden. Ett tak per lager ur jorden planar aldrig ut
    av sig självt. I (a) planar vinsten ut när plantans efterfrågan är
    mött, men inte mot ett xylem. Ψ_min spelar Ψ_crits roll och är en
    växtegenskap.
- **Kennedy 2019 (CLM5): plantans Ψ är en löst nod.**
  - Lagren är kopplade parallellt mot Ψ_root, och varje lager har jord och
    rot i serie: `q_i = k_sr,i · RAI_i · (Ψ_soil,i − Ψ_root − ρ g z_i)`
    (A6, s. 506).
  - Ψ_root är det värde där Σ q_i möter flödet genom stammen (ekv. 16–19,
    s. 491–492). Hydraulisk omfördelning uppstår av sig själv, eftersom q_i
    får bli negativt.
  - RAI kommer ur bladens och stammarnas area, `f_root · (LAI + SAI) · r_i`
    (A7), och inte ur rotmassan. Det absoluta måttet ersätter den relativa
    rotandelen (s. 489).
  - Mot den gamla stressfaktorn ur jorden (SMS) blev transpirationen och
    jordfukten bättre på Caxiuanã: dagar med fel över 1 mm/d sjönk från 67
    till 23 av 414, och jordfuktens RMSE sjönk med 57 % (s. 493–494).
    Stressen under regntiden blev däremot för stark (s. 497).
  - *Egen slutsats:* utan gravitation ger kontinuiteten
    `Ψ_root = (Σ k_i Ψ_soil,i − T) / Σ k_i`. Vid T = 0 i gryningen är det ett
    ledningsvägt medel av jordens Ψ. Det är vad Borchert mätte, kvistens Ψ
    före gryningen. Med (a) finns k per lager, och Ψ_utt (9c) kunde vägas
    med k i stället för med uttaget. Båda väger det torra lagret lätt, så
    9c står kvar tills användaren tar ställning.
- **Scheiter 2013 (aDGVM2)** har inga ekvationer. Den säger att "water
  uptake of single plants is defined by the fraction of root biomass in
  different soil layers, the moisture content of these soil layers and by
  the plant's capacity to extract water" (s. 963). Rotallokering och
  rotdjup är ärftliga och binds av massbalansen (s. 963–965).
  Beräkningskostnaden var under 2 CPU-timmar per simulerat år på 6 222
  punkter (s. 966).

**Beslut 12, rotmassans roll för vattnet — *Beslutat* (10 december, 0532):
alternativ (a).** Alternativen som lades fram:
- **(a) Gardners tak per planta och lager. Valt.**
  - Efterfrågan fördelas som i dag, med rotandel och Feddes.
  - Varje plantas uttag ur lager k får ett tak:
    `q_jk = L_jk · 2π (Φ(Ψ_k) − Φ(Ψ_min)) / ln(r_s,k / r_r)`.
    - L_jk är plantans rotlängd i lagret, alltså finrotsmassan gånger SRL.
    - r_s,k kommer ur cellens samlade rotlängd i lagret, som i den delade
      rhizosfären i TFS och FATES.
    - Φ är matriskflödespotentialen ur van Genuchten–Mualem.
  - När taket binder flyttas resten till lager där plantan har marginal,
    och plantan stressas först när summan inte räcker.
  - Allt räknas explicit i markpassets dygnstakt, utan iteration.
  - Det som behövs:
    - Ksat per jordart, en ny parameter med konsument.
    - SRL och rotradie, Jackson 1997 per livsform eller ärftligt.
    - Ψ_min, till exempel −2,5 MPa (Williams) eller ur plantans P50 om
      den finns. Ψ_min motsvarar Sperrys Ψ_crit och kan senare bli
      ärftlig.
  - Gardners tak har stöd i Sperry 1998 och Williams 1996, och delningen
    i cellen efter rotlängd i TFS och FATES (punkt 3). Taket per planta och
    lager är vår förlängning. De källorna löser i stället plantans Ψ ur
    flödet.
- **(b) Full hydraulik som i CLM5 och FATES.** Ψ_root löses per planta
  med Newton över alla lager, och med kapacitans. Det är mekanistiskt
  komplett, men kräver iteration per planta och tick för hundratusentals
  plantor, och rotens radiella ledningsförmåga saknar bra källa.
- **(c) ED2:s `Ĝr · Cr · W*`.** Linjärt och kalibrerat, utan Ψ.
- **(d) Som LPJ: rotmassan förblir bara en kostnad.** Den väljs då inte,
  enligt 10.5.

**Byggets tal för (a) — *Beslutat* (10 december, 0535).** Lades fram i
0534. Användaren tog förslaget för alla fem:
- sidled (ii), en skiva med radien LR/3 kring plantans plats;
- Ksat 660,1 cm/d för Gilat;
- SRL och rotradie interpolerade i s ur Jackson 1997;
- Ψ_min −1,5 MPa;
- finrotsandelen `0,68 − 0,60 · s`.

Underlaget och alternativen står kvar nedan.

1. **Rotlängdens fördelning i sidled** (beslut 11, öppen punkt 2).
   - *Underlag:*
     - LR är rotsystemets största radie (Tumber-Dávila 2022 s. 3).
     - Sambandet med skottets höjd för alla livsformer är
       `log10 LR = 0,07 + 0,68 · log10 H` (tabell 3, s. 8; R² 0,45). Det
       är samma tabell och samma rad, "all observations", som rotdjupet
       redan tas ur (0515).
     - LR blir 0,25 m vid H 0,1 m, 1,2 m vid 1 m, 1,8 m vid 1,9 m (dagens
       högsta plantor) och 5,6 m vid 10 m.
     - Den verksamma zonen är omkring en tredjedel av den största radien
       (`refs/casper-2003.pdf` s. 2318).
     - Cellerna är sexkanter med 10 m mellan mittpunkterna, alltså 5 m
       från mitten till kanten. Plantorna har en plats i cellen sedan 0416.
   - *Alternativ:*
     - (i) all rotlängd i den egna cellen;
     - (ii) en skiva med radien `R = LR/3` kring plantans plats, där den
       del som går över en kant går till grannen bakom kanten. Delen räknas
       som cirkelsegmentets area bortom kanten, utan iteration;
     - (iii) som (ii) men med hela LR;
     - (iv) dagens regel, där rotarean över 1 sprids jämnt till sex grannar.
   - *Beslutat: (ii).* Den bygger på plantans plats och två källor. För
     dagens plantor är R högst 0,6 m, så nästan all rotlängd ligger i den
     egna cellen. Först träd på flera meter sprider sig tydligt. (iv)
     saknar källa och stämmer inte med att roten ligger kring plantan.
2. **Ksat för Gilat.**
   - *Underlag:* Assouline & Or 2014, tabell 1, s. 4789, ger
     **660,1 cm/d** för Gilat sandy loam, på samma rad som α, n, θs och
     θr i `jordar.py`. Samma artikel har Mualems form
     `K(Se) = Ks Se^0,5 [1 − (1 − Se^(1/m))^m]²`.
   - *Beslutat:* 660,1 cm/d som ett fält i `VanGenuchten`, bredvid
     kurvans övriga tal. Sperrys 81 cm/d gäller Campbells sandy loam och
     används inte.
3. **SRL och rotradie.**
   - *Underlag:* Jackson 1997 (s. 7363) per livsform:
     - gräs 118 m/g och 0,22 mm;
     - buskar 30,0 m/g och 0,44 mm;
     - träd 12,2 m/g och 0,58 mm.

     Modellen har ingen livsform. Strukturandelen s följer av skottets
     höjd och går från 0,03 vid 1 cm till 0,99 vid 10 m.
   - *Alternativ:*
     - (i) logaritmisk interpolation i s mellan gräs (s = 0) och träd
       (s = 1): `SRL = 118^(1−s) · 12,2^s` m/g och
       `d = 0,22^(1−s) · 0,58^s` mm. Vid s = 0,5 ger det 38 m/g och
       0,36 mm, mot buskarnas 30,0 (SE 11,0) och 0,44 (SE 0,055);
     - (ii) ett ärftligt locus för SRL. Det kräver en kostnad för tunna
       rötter, kortare livslängd enligt rotekonomins spektrum. Den källan
       är inte läst.
   - *Beslutat: (i)* nu, och (ii) först med en källa för kostnaden.
   - Rotradien r_r är halva d. Den verkar bara genom `ln(r_s/r_r)`, så
     felet är litet.
4. **Ψ_min.**
   - *Underlag:* markpassets lager räknar vattnet från vissningsgränsen,
     där 0 mm är −1,5 MPa (`jordar.py`, `rotzonens_psi_mpa`). Vatten
     under den finns inte i modellen.
     - Ett lägre Ψ_min, som Williams −2,5 MPa, ger alltså inget mer
       vatten.
     - Ett högre lämnar vatten oåtkomligt som FAO räknar till TAW.
   - *Beslutat:* Ψ_min = −1,5 MPa, hinkens vissningsgräns, fast. Ett
     ärftligt Ψ_min (Sperrys Ψ_crit) kräver att hinken förlängs under
     vissningsgränsen, och det är en senare fråga.
5. **Finrotsandelen** av rotmassan.
   - *Underlag:*
     - Levande finrot (Jackson 1997, tabell 1, s. 7363) delad med total
       rotmassa (Jackson 1996, `refs/jackson-1996.pdf`, tabell 1, s. 391)
       ger:
       - tempererad gräsmark 0,95/1,4 = 0,68;
       - savann 0,36;
       - tundra 0,28;
       - skogar 0,07–0,11: boreal 0,08, tempererad lövskog 0,10,
         tropisk städsegrön 0,07.
     - Kvoten är min sammanställning av två tabeller ur olika dataset. Den
       gäller hela bestånd, med undervegetationens finrötter i skogarna.
     - Modellens rotarea har i dag `(1 − s)` som absorberande andel. Det
       ger 0,8 vid s 0,2 men 0,01–0,03 vid trädens s 0,97–0,99, alltså tre
       till tio gånger under skogarnas kvot.
     - aDGVM2 antar 0,9 och 0,2 (`langan-2025b` s. 38), utan källa.
   - *Alternativ:*
     - (i) linjärt i s mellan Jacksons kvoter, `f_fin = 0,68 − 0,60 · s`,
       alltså 0,66 vid s 0,03 och 0,09 vid s 0,99;
     - (ii) `(1 − s)` som i dag;
     - (iii) aDGVM2:s antagande.
   - *Beslutat: (i)*, eftersom den är förankrad i data. (ii) ger träden för
     lite finrot.

Rotlängden per planta och lager blir då
`L_jk = f_fin · root_mass · SRL · rotandel_k`, där rotandelen per lager
kommer ur Gale & Grigal som i dag. r_s,k räknas ur cellens samlade L i
lagret delad med lagrets volym.

#### Mätning: Gardners tak före bygget — *Mätt* (10 december, 0537)

Mätt före bygget (grundprincip 2). Frågan var hur ofta taket i 12 (a)
skulle binda, och om rotandelen då ger vatten.

**Metod.**
- Sonden `runs/p13-r4/gardner_sond.py` och `gardner_sond2.py` ligger
  utanför git. Den körde de fem platserna från 0528 i tio år utan fauna
  med kod 0535, och medlet togs över år 5–10.
- Varje dygn, efter markpasset, räknar den per planta och lager:
  - efterfrågan d_jk, alltså det markpasset ger plantan i dag:
    `Kcb·ET₀·cover · andel · rotvikt · α`;
  - rotlängden L_jk och taket c_jk enligt "Byggets tal";
  - för jämförelse efterfrågan utan α, `d0_jk`.
- Med omfördelning mellan lagren blir upptaget `min(Σd, Σc)`.
- Tillståndet läses i slutet av dygnet.

**Utfall 1: taket ovanpå Feddes α, som beslutat, ändrar nästan inget.**
- **Det omötta av efterfrågan** är 0 % i Af, Aw, Csa och Cfb och 0,05 %
  i BSh, där den högsta månaden ger 0,6 %.
- **Taket binder i något lager under torrtiden** för 65–71 % av plantorna
  i Aw och 54–76 % i Csa. Omfördelningen till fuktigare lager täcker
  allt.
- **I BSh binder taket plantans hela upptag** hos 26–77 % av plantorna,
  men α har redan sänkt efterfrågan till några procent.
- **Rotandelen gör ingen skillnad.** Det omötta är 0,25–0,59 % i alla
  grupperna i BSh och noll i de andra klimaten.

**Rättelse (0539): bindningen i utfall 1 är ett fel i sonden.** Sonden
räknade Ψ_min som −1,5 MPa. Hinkens nolla ligger vid 15 atm, −1,52 MPa
(`jordar.VISSNING_MPA`). Mellan de två ligger 0,13 % av TAW, alltså 0,04
mm i mellanlagret och 0,13 mm i djupet, och där fick taket värdet noll
medan α fortfarande gav en liten efterfrågan. De torra lagren i BSh, Aw
och Csa under torrtiden står i det bandet: BSh-lagren har i medel 0,10
och 1,3 mm.
- En replik av kärnans prövning i Python, med hinkens −1,52 MPa, ger noll
  bindning i BSh och Csa år 5–6 (0539).
- Samma replik med −1,5 MPa ger att taket binder i något lager för 88 %
  av plantorna i BSh och 0,27 % omött. Det är sondens mönster.
- Slutsatsen står kvar och blir starkare: ovanpå α binder taket inte
  alls.
- I utfall 2 hade bandet tak noll, så andelarna för bara taket är där i
  underkant.

Skälet är att α = W/((1 − p)·TAW) skriver ned efterfrågan linjärt när
lagret torkar, oberoende av rotlängden. När Ψ är så lågt att taket binder,
omkring −0,9 MPa för glesa rötter, har α redan tagit nästan allt. Kennedy
2019 *ersätter* jordens stressfaktor (SMS) med växthydrauliken (s. 488–489)
i stället för att lägga hydrauliken ovanpå.

**Utfall 2: taket utan α**, uppskattat på samma tillstånd. Andel av den
ostressade efterfrågan som plantan får, med α respektive bara taket:

| | Af | Aw | Csa | Cfb | BSh |
|---|---|---|---|---|---|
| med α | 96 % | 59 % | 25 % | 99 % | 4,5 % |
| bara taket | 98 % | 98 % | 82 % | 99 % | 36 % |
| torraste månaden, med α | 94 % | 16 % | 5 % | 99 % | 1,1 % |
| torraste månaden, bara taket | 96 % | 97 % | 58 % | 99 % | 15 % |

Rotandelen, låg, mellan och hög:

| | Csa | BSh |
|---|---|---|
| med α | 43, 43, 41 % | 6,9, 5,5, 3,2 % |
| bara taket | 86, 90, 95 % | 45, 42, 34 % |

- I Csa ger mer rot mer vatten när α är borta.
- I BSh går det åt andra hållet. Troligen står plantorna med hög
  rotandel i torrare celler, men det är inte kontrollerat.
- Små plantor (under 0,1 kg) får mindre i båda fallen, eftersom deras
  rötter ligger i ytan.

**Förbehåll:**
- Utfall 2 är räknat på jordens tillstånd i banan med α. Utan α
  transpirerar plantorna mer och torkar ut jorden fortare, så den verkliga
  stressen blir större. Det kräver en körning med dynamiken.
- En körning per plats.

**Rötternas täthet i modellen.** Median per lager över alla klimat:
- ytan 1,7–12 km/m³;
- mellanlagret 1,0–7,4 km/m³;
- djupet 0,3–1,9 km/m³.

Det är i nivå med skogarna i Jackson 1997 och en till två tiopotenser
under gräsmarkerna.

**Sidled:** R = LR/3 har medianen 0,23 m och når högst 0,62 m. Nästan
all rotlängd ligger alltså i den egna cellen.

**Vägen för bygget — *Beslutat* (10 december, 0538): taket ersätter α,
och stressen kommer ur plantans Ψ.** Användaren valde den tredje av tre
vägar efter mätningen ovan:
- taket ovanpå α (beslutet i 0532), som enligt mätningen nästan aldrig
  binder;
- taket i stället för α, där plantorna transpirerar nästan fullt tills
  jorden närmar sig vissningsgränsen;
- **taket i stället för α, med en stress ur plantans Ψ. Vald.** Det är
  Kennedys uppdelning (2019, s. 488–489): jorden och rötterna sätter vad
  som kan levereras, och klyvöppningarna stängs efter plantans Ψ.

Ordningen, en dynamikändring per steg. CLAUDE.md förbjuder att α, en
heuristik ur FAO-56, tas bort innan mekanismen som ersätter den finns och
är mätt:
1. **Rotlängden och taket byggs ovanpå α.** Mätningen ovan säger att
   banan knappt rör sig, och det är provet att bygget gör det det ska.
2. **Plantans Ψ byggs**, gryningens jämvikt ur 9c (10.13 del 5), med
   rotlängden ur steg 1.
3. **α byts mot en stress ur plantans Ψ.** Stressfunktionen och dess
   tröskel läggs fram ur källor innan steget byggs. Kennedy 2019 och CLM5
   har en Weibullkurva i bladets Ψ med parametrar per växttyp.

**Sidledes spridning (tal 1 i 0535)** byggs som ett eget steg efter steg
1. Överslag: för en skiva med radien R i en sexhörning med omkretsen P
och ytan A ligger i medel `2PR / (3πA)` av rotlängden utanför den egna
cellen, eftersom en kant på avståndet x < R skär bort ett segment och
`∫₀^R seg(x) dx = 2R³/3`. Med P = 37,2 m och A = 100 m² blir det 1,8 %
vid medianen R = 0,23 m och 4,9 % vid R = 0,62 m.

#### Steg 1: rotlängden och taket ovanpå α — *Byggt* (10 december, 0539)

**Vad som byggdes.** Markpassets transpiration räknas per planta.
- **Veckopasset** (`Population._rotternas_vecka_efter`) lämnar varje
  vecka ett utdrag till världen (`World.satt_rotternas_utdrag`). Plantorna
  är sorterade efter cell, och utdraget har per planta och lager:
  - andelen av lagrets efterfrågan, som förut;
  - Gardners ledningstal `G_jk = 2π L_jk / ln(r_s,k / r_r)`.
- **Rotlängden** är `L_jk = f_fin(s) · rotmassa · SRL(s) · rotandel_k`
  (`phenotype.finrotslangd_m`, `rotradie_m`, med talen ur 0535).
  - r_s,k = (π L_v,k)^−½ ur cellens samlade rotlängd i lagret delad med
    lagrets volym. Tjockleken kommer ur `jordar.lagrens_tjocklek_m`: ytan
    0,10 m, mellanlagret 0,20 m och djupet 0,62 m till rotzonens botten.
  - `ln(r_s/r_r)` hålls över ln 2 som numeriskt skydd. Gränsen nås först
    vid 950–6 600 km/m³.
- **Markpasset** (`hydro.soil_pass`) beräknar varje dygn plantans
  efterfrågan per lager som cellens Feddes-efterfrågan gånger andelen.
  - Taket är `G_jk · ΔΦ_k`. ΔΦ = Φ(Ψ_k) − Φ(Ψ_min) slås upp i tabeller
    över lagrets fyllnad (`jordar.gardners_tabeller`, 4 097 punkter,
    felet högst 0,013 %).
  - Φ är integralen av Mualems K. Ksat 660,1 cm/d är ett fält i
    `VanGenuchten`.
  - Ψ_min är hinkens vissningsgräns, 15 atm, så att taket blir noll
    exakt där lagrets vatten tar slut.
- **Omfördelningen:** det som överstiger taket i ett lager flyttas till
  plantans lager med marginal, i proportion till marginalen. Räcker
  lagrets vatten inte skrivs plantorna ned i samma proportion.
- **Kolet:** upptaget summeras per planta i `World.rot_tr`, och plantans
  kol läses därifrån i stället för som cellens transpiration gånger
  andelen.

**Mätt** (runs/p13-r5, fem platser, tio år utan fauna, mot referensen
d8a599c).
- **Banan är densamma som referensens** på avrundningsnivå i alla fem
  klimaten. Antalet plantor är lika i varje rad. Massan skiljer högst
  7·10⁻¹⁵ relativt, transpirationen och lagrens vatten högst 8·10⁻¹³.
- **Taket binder aldrig**, enligt repliken i Python i BSh och Csa år
  5–6. Det stämmer med mätningen ovan efter rättelsen: α tar stressen
  innan taket når fram. Med taket nedskalat tusen gånger binder det för
  95 % av plantorna, och massan faller från 1,04 till 0,44 Mkg. Vägen
  verkar alltså.
- **Kolet per planta ur `rot_tr`** skiljer från den gamla formeln med
  högst 5·10⁻¹³ relativt. Det försvinner i massans float32.
- **Rökprovet** (oppen6, 2 160 tick) godkänns och är lika med
  referensen utom radnummer.
- **Kostnaden:** ett år i BSh utan fauna tar 12,5 s mot 10,1 s, alltså
  +24 %. Uppdelat:
  - markpasset +0,96 s per år (2,6 ms per dygn);
  - veckopassets utdrag +1,37 s per år (26 ms per vecka).

  Ingen optimering är gjord.

Steg 1 ändrar alltså inte banan. Det lägger rotlängden och Gardners tak
på plats för steg 3 och 4.

#### Steg 2: rötterna i sidled — *Byggt* (10 december, 0540)

**Vad som byggdes.** Tal 1 i 0535: plantans verksamma rotzon är en skiva
med radien `R = LR/3` kring dess plats. `LR = 10^0,07 · H^0,68` kommer ur
Tumber-Dávila 2022 (tabell 3, s. 8), och tredjedelen ur Casper 2003
(s. 2318). Funktionen är `phenotype.rotternas_radie_m`.
- **Delningen** (`Population._rotternas_sidled`): den del av skivan som
  ligger bortom en kant hör till grannen bakom kanten. Andelen är
  cirkelsegmentets area, eftersom kanten ligger mitt emellan två
  cellmitter. Grannar i havet eller utanför regionen får ingen del.
- **Hörnen:** där skivan når över två kanter räknade segmenten överlappet
  två gånger. En planta i ett hörn fick då 0,5 + 0,49 utanför i stället
  för en tredjedel till varje cell. Där tas andelarna i stället ur 256
  provpunkter i en solrosspiral, och varje punkt hör till den närmaste
  cellmitten. Sexhörningarna är Voronoiceller.
- **Utdraget** har en post per planta och cell där plantan har rötter. En
  post i en grannes cell drar sin andel av plantans efterfrågan med
  grannlagrets α. Bladens efterfrågan, cover och rotvikt, kommer ur den
  egna cellen. Taket räknas med grannens rottäthet, och grannens r_s
  bestäms av alla poster där.
- **Omfördelningen** när taket binder sker inom posten, inte mellan
  plantans celler.

**Mätt** (runs/p13-r6, fem platser, tio år, mot 0539):
- **Bitprovet:** med R = 0 är banan bitlik med 0539. Bara summan av
  `rot_tr` skiljer i sista biten, en gång, genom fastmath i kärnan.
- **Sidled efter två år** (Aw och BSh): 1,7–1,9 % av rotlängden ligger i
  grannceller, som överslaget i "Vägen för bygget" sa. 9,9 % av plantorna
  har något utanför, och det blir 1,10 poster per planta. R har medianen
  0,25 m och högst 0,59 m.
- **Massan år 5–10** skiljer mot 0539 med Af −0,3 %, Aw −0,2 %,
  Csa +0,1 %, Cfb 0,0 % och BSh +0,5 %. Tecknen är blandade, och banorna
  går isär från första veckopasset, så skillnaden ligger i det bruset. Det
  är inte mätt med flera frön.
- **Rökprovet** godkänns.
- **Kostnaden:** ett år i BSh utan fauna tar 18,2 s mot 12,5 s med 0539,
  alltså +46 %. Ökningen ligger i veckoutdraget, 134 ms per vecka mot
  40 ms, varav `_rotternas_sidled` 65 ms. Ingen optimering är gjord. Med
  fauna och timtick slås veckans kostnad ut på 168 tick.

#### Stressen ur plantans Ψ, steg 3 och 4 — *Byggt* (10 december, 0541; byggt i 0547)

Steg 3 (plantans Ψ) och steg 4 (α byts mot en stress ur Ψ) byggs som en
ändring. Plantans Ψ har ingen läsare förrän stressen finns, och ett fält
utan läsare får inte byggas (CLAUDE.md). Källpasset 10 december står i
`refs/README.md` §24.

**Vad som är Ψ_p.** Gryningens jämvikt ur 9c (10.13 del 5),
`Φ(Ψ_p) = Σ G_ek Φ(Ψ_k) / Σ G_ek`, summerat över plantans poster och lager
med Gardners ledningstal ur steg 1–2. Det är ett Ψ före gryningen.
- **Gryningens Ψ, inte bladets.** De stora sammanställningarna gäller
  bladets Ψ, mest mitt på dagen:
  - gs50 hos träd är −1,9 MPa i medel, med spannet −0,5 till −3,1
    (Klein 2014, s. 1317–1318);
  - stängningen Ψclose ligger mellan −1 och −4,3 MPa, nära Ψtlp
    (Martin-StPaul 2017);
  - gs50 och gs95 ligger omkring 0,3 MPa över respektive 0,45 MPa under
    Ψtlp (Bartlett 2016, SI tabell S7).

  Bladets Ψ ligger under gryningens med dygnets fall. I Bréda 1993 (s. 571)
  var det omkring 1 MPa: −3,0 mitt på dagen när gryningen låg på −1,7 till
  −2,0. Modellen har inget blad-Ψ, så de talen kan inte läggas på Ψ_p.
- **Källor som mäter mot gryningens Ψ**, alla för vedväxter:
  - Lu 1995 (s. 126, fig. 6), gran:
    - transpirationen `T/TM = 1,26 · 10^(0,76 Ψpd)`, hälften vid −0,53
      MPa;
    - kronans ledningsförmåga `gc/gcm = 2,47 · 10^(1,294 Ψpd)`, hälften
      vid −0,54 MPa.
  - Bréda 1993 (s. 577), ek: brant fall mellan −0,25 och −0,6 MPa, sedan
    gradvis till −2,0 MPa, där gs är 70 % lägre.
  - Zhou 2019 (fig. 2B, s. 5), sex arter: P50gs ur gryningens Ψ från
    omkring −0,45 MPa i fuktigt klimat till −1,5 MPa i det torraste,
    `P50gs = −(−0,598·MI + 1,311)` med MI = P/PET.
  - **De Kauwe 2015** (ekv. 3, tabell 1, s. 7505–7506): `exp(b Ψpd)` på
    stomatalparametern g1, med gryningens Ψ som jämvikt med jorden, vägd
    över lagren med Gardners ledningsförmåga (metod M3). Det är modellens
    egen konstruktion. b är 1,55, 0,82 och 0,46 MPa⁻¹ för hög, medel och
    låg känslighet, så g1 halveras vid −0,45, −0,85 och −1,51 MPa. M3 gav
    bäst utfall på alla platserna. Hög känslighet passade fuktiga platser
    och låg torra (s. 7510–7512).
- **Gräsen har inget mätt Ψ50 mot gryningen.**
  - Taylor 2014 (fig. 2a, s. 1997): gräs i fält har gasutbyte vid
    gryningens Ψ −1,35 (C4) och −1,75 MPa (C3).
  - Quirk 2019: C4-gräsens gs faller som en potens av ΨPD mellan −0,5 och
    −3 MPa, utan tröskel.
  - Ocheltree 2016: Ψtlp för C4-gräs är −1,1 till −1,85 MPa, mätt i bladet.
  - CLM4.5 (Oleson 2013, tabell 8.1, s. 185) har för gräs en linjär ramp i
    jordens Ψ från −0,73 till −2,70 MPa. För träd är rampen −0,34 till
    −2,20 eller −0,65 till −2,50, och för buskar −0,81 till −4,20. Källan
    till talen anges inte; troligen White m.fl. 2000, som inte är hämtad.

**Hinkens golv.** Ψ_p kan inte gå under −1,52 MPa, eftersom varje lager
slutar där. Ett tak på uttaget behövs ändå inte vid golvet: Gardners tak
går mot noll när ΔΦ gör det, så uttaget slutar vid vissningsgränsen genom
jorden. Stressen behöver därför inte skalas om till noll vid −1,52. För
de toleranta värdena är den kvar på 0,5–0,6 där, och då är det jorden som
stoppar plantan.

**Jämfört med dagens α** i Gilats hink (p = 0,6):

| W/TAW | Ψ MPa | α | exp(1,55 Ψ) | exp(0,82 Ψ) | exp(0,46 Ψ) | CLM4.5 gräs |
|---|---|---|---|---|---|---|
| 1,00 | −0,04 | 1,00 | 0,94 | 0,97 | 0,98 | 1,00 |
| 0,50 | −0,12 | 1,00 | 0,84 | 0,91 | 0,95 | 1,00 |
| 0,30 | −0,23 | 0,75 | 0,70 | 0,83 | 0,90 | 1,00 |
| 0,20 | −0,37 | 0,50 | 0,57 | 0,74 | 0,85 | 1,00 |
| 0,10 | −0,66 | 0,25 | 0,36 | 0,58 | 0,74 | 1,00 |
| 0,05 | −0,96 | 0,12 | 0,23 | 0,46 | 0,64 | 0,88 |
| 0,00 | −1,52 | 0,00 | 0,09 | 0,29 | 0,50 | 0,60 |

Tabellen är räknad med lagrets Ψ i stället för plantans Ψ_p. Där plantan
har rötter i flera lager drar det fuktigaste Ψ_p uppåt. Alla kandidater
stryper mildare än α vid måttlig torka. Utan α transpirerar plantorna mer
och torkar ut jorden fortare (0537, utfall 2).

**Ärftlighet.** Ett ärftligt b eller Ψ50 vore naturligt, eftersom Zhou
visar att känsligheten följer klimatet. Men i modellen kostar det inget
att hålla klyvöppningarna öppna: kolet följer transpirationen (AquaCrop),
och vatten som en planta sparar tar grannarna. Urvalet skulle driva b mot
noll. Kostnaden är skadan av låg Ψ, embolin i xylemet (Martin-StPaul 2017,
Bréda 2006 s. 633). Den finns inte i modellen.

**Beslut 13, stressen ur plantans Ψ:**
1. **Formen.**
   - (a) **exponentiell i Ψ_p, `f = exp(b Ψ_p)`**: De Kauwe, Zhou, Lu. En
     parameter, anpassad mot gryningens Ψ.
   - (b) logistisk, `f = 1/(1 + (Ψ_p/Ψ50)^a)`: Kleins form, anpassad mot
     bladets Ψ. Två parametrar.
   - (c) linjär ramp mellan ψo och ψc: CLM4.5, på jordens Ψ. Talen är
     modellparametrar utan anpassning till data.
2. **Talet.**
   - (i) **ett b för alla, 0,82 MPa⁻¹** (De Kauwes medel), med 1,55 och
     0,46 som känslighetsprov;
   - (ii) b interpolerat i s mellan gräs och träd. Det saknar källa för
     gräsen;
   - (iii) ärftligt b. Det kräver först en kostnad för låg Ψ.
3. **Lagrens delning** står kvar som i steg 1: efterfrågan delas efter
   rotandelen, och Gardners tak flyttar det som ett torrt lager inte kan
   ge till lager med marginal. Det enda nya i steget är att α tas bort ur
   efterfrågan och att plantans f(Ψ_p) läggs till.

**Förslaget är (a) med (i)**, mätt på de fem platserna mot 0540, med 1,55
och 0,46 som känslighetsprov. (iii) skjuts upp tills embolin finns som
mekanism.

**Beslut 13 — *Beslutat* (10 december, 0545): (a) med (i).** Stressen är
`f = exp(b Ψ_p)` med b = 0,82 MPa⁻¹ för alla plantor, De Kauwes medelvärde
(De Kauwe m.fl. 2015, tabell 1, s. 7506). Värdena 1,55 och 0,46 körs som
känslighetsprov.

**Användarens källor lästa (10 december, 0550).**
- **White m.fl. 2000** (`refs/white-2000.pdf`, avsnitt A.6.4 s. 52–53,
  tabell 1 s. 82) är källan till CLM4.5:s ψo och ψc. Alla åtta talen
  stämmer. Talen är bladets Ψ före gryningen, som White tar som jordens
  Ψ, och de är "subjectively extracted" ur spridningsdiagram.
- **Zhou m.fl. 2013** (`refs/zhou-2013.pdf`, ekv. 3 s. 207) och De Kauwe
  2015 (ekv. 3) lägger `exp(b Ψpd)` på **g1** i Medlyns ledningsmodell,
  `g_s ≈ g0 + 1,6 (1 + g1/√D) A/C_a`. De lägger den inte direkt på
  ledningsförmågan eller transpirationen.
  - 0547 lägger f direkt på transpirationen. Vid fast A och D blir g_s:s
    kvot `(1 + f g1/√D)/(1 + g1/√D)`, som ligger över f. *Omprövat i
    0556:* det gäller bara om A står still. Zhou visar att A också sjunker
    (Vcmax, ekv. 4–5), och med båda är 0547 varken genomgående hårdare
    eller mjukare än källan ("Stressen på g1 och Vcmax" nedan).
  - Talen 0,82 och 1,55 finns inte i Zhou. b i Zhous tabell 1 går från
    −0,4 till 2,07 över 22 dataset, och medianen är 0,475 (omräknad i
    0556 ur tabellens 22 tal). De Kauwes tre klasser är deras eget val
    (tabell 1).
- **Granier m.fl. 1999** (`refs/granier-1999.pdf`, s. 270–272): REW =
  (W − W_m)/(W_F − W_m). Transpirationens kvot mot PET faller linjärt under
  REW_c ≈ 0,4 (tabell 1: 0,4 för fyra bestånd, 0,3 för ett). Tröskeln
  gäller markens vatten, inte en vattenpotential, och linjen når inte noll
  vid REW = 0 (fig. 2 och 6, avläst).

**Bygget (10 december, 0547).** α är borta ur markpasset
(`hydro.soil_pass`). Före svepet räknar kärnan varje plantas Ψ i gryningen
ur lagrens läge vid dygnets början, innan regnet:
- Plantans `Σ G_ek ΔΦ_k / Σ G_ek` tas över alla dess poster och lager, med
  grannens lager och jordart för en post i en grannes cell.
- ΔΦ är Φ(Ψ) − Φ(Ψ_min). Φ_min tar ut sig i jämvikten, så samma tabeller
  som taket används.
- Ψ_p slås upp i en invers tabell per jordart
  (`jordar.gardners_invers`, 4 097 punkter jämnt i ln(−Ψ) från −1,52 MPa
  till fältkapaciteten). Uppslagningen ger tillbaka Ψ på fyra decimaler.
  En post i en grannes cell vägs in med grannens Φ men inverteras med den
  egna cellens jordart. Med en enda jordart spelar det ingen roll.
- Plantans efterfrågan skrivs ned med `f = exp(b Ψ_p)`
  (`phenotype.KLYV_B_MPA` = 0,82). Den delas på lagren efter rotandelen
  som förut, och Gardners tak flyttar det ett torrt lager inte kan ge.
- `world.rot_psi` (Σ G ΔΦ, Σ G, Ψ_p, f per planta) är kärnans mellanlager
  och sondernas mått. FAO-56:s uttömningsandel p (`uttomning_p`) är
  struken.
- Även vid fältkapaciteten är f = exp(0,82 · −0,037) = 0,97. Formen har
  ingen platå (De Kauwe ekv. 3), så de fuktiga platserna transpirerar 3 %
  mindre än utan stress.

**Mätt (runs/p13-r7, fem platser, tio år utan fauna, frö 1, år 5–10, mot
0540):**

| plats | massa b 0,82 | b 1,55 | b 0,46 | Ψ_p median | f medel | transpiration 0540 → 0547 |
|---|---|---|---|---|---|---|
| Af | −0,4 % | −2,3 % | +0,5 % | −0,04 MPa | 0,96 | 630 → 610 mm/år |
| Aw | −5,9 % | −4,3 % | −6,4 % | −0,44 | 0,77 | 616 → 628 |
| Csa | −2,7 % | −3,3 % | −1,1 % | −0,68 | 0,70 | 129 → 146 |
| Cfb | −0,1 % | −0,8 % | +0,1 % | −0,03 | 0,97 | 274 → 265 |
| BSh | **+132 %** | +43 % | +169 % | −1,20 | 0,43 | **23 → 102** |

Transpirationen är summan över landcellerna delad med 65 269 celler.
- **Stäppen förändras mest.** Där låg hinken nära vissningsgränsen nästan
  hela året, och α ≈ W/(0,4 TAW) höll transpirationen nära noll. Ψ_p
  ligger omkring −1,2 MPa, och f ≈ 0,4 låter plantan dra vattnet efter ett
  regn innan ytan hinner avdunsta det. Transpirationen går från 7 % till
  32 % av de 316 mm regnet. Om det ligger närmare fältet är inte prövat
  mot någon källa; transpirationens andel av avdunstningen i torra
  marker är inte läst. Lagren töms längre (0,4 mot 1,2 mm i medel i
  djupet).
- **Aw och Csa** förlorar 3–6 % massa. Plantorna transpirerar mer i
  början av torrtiden och har mindre kvar i slutet: djupets medel faller
  från 47 till 36 mm i Aw och från 15 till 6 mm i Csa.
- **De fuktiga platserna** ändras inom ±0,5 %. Där är f nära 1.
- **Känsligheten:** ju lägre b, desto mer transpiration och massa i
  stäppen. I Aw och Csa ger alla tre b ungefär samma utfall.
- **Rökprovet godkänns** (oppen6, 2 160 tick, 16,2 ms/tick), med
  invariantsviten och vattnets drift −4·10⁻¹⁰.
- **Kostnaden:** ett år BSh tar 23,9 s mot 19,7 för 0540 (+22 %), i samma
  maskin och en körning i taget. Det blandar kärnans extra pass med en
  flora som har dubbelt så stor massa, och det är inte profilerat.

*Förbehåll:* en körning och ett frö per plats, alltid samma jordart.

#### Upptagets tak ur rotlängden — *Förslag* (10 december, 0549)

Rötternas sista punkt är näringens delning efter andelen av cellens
rotlängd (beslut 11). Den kräver att också upptagets tak uttrycks i
rotlängd (beslut 11, öppen punkt 1). Annars hänger taket kvar på rotarean,
`uptake_capacity · 0,03 · A_rot` i 3.4. Talet 0,03 är kalibrerat så att en
medianplanta på 23 kg binder sina 0,36 kg näring på ungefär ett år
(`WorldParams.uptake_rate_per_area`). Källpasset 10 december står i
`refs/README.md` §25. Barber och Cushmans original är inte fria, men
modellen återges i de lästa filerna.

**Vad källorna ger:**
- **de Willigen & van Noordwijk 1987** (`refs/dewilligen-1987.pdf`, kap.
  12, s. 183–184; tabell 9.2, s. 123; läst ur sidbilden). Kapitlet gäller
  rötter som är jämnt fördelade i jorden, och varje rot är en nollsänka
  när transporten begränsar. Varje rot har en markcylinder med radien
  R₁ = (π L_rv)^−½, alltså Gardners r_s. Poolen avtar då exponentiellt
  (ekv. 12.7–12.8) med tidskonstanten Θβ G(ρ, 0) i dimensionslös tid
  DT/R₀², där ρ = R₁/R₀. Upptaget följer poolens medelkoncentration
  (ekv. 12.9).
  - Tabell 9.2 har för kväve: Θ = 0,3, Θβ = 0,3 (ingen adsorption),
    D = 0,1 cm²/dygn, R₀ = 0,025 cm och L_rv 0,5–5 cm/cm³.
  - Min omskrivning för stora ρ, med G(ρ,0) ur ekv. 9.19:

        k = 2π L_v D / (Θβ (ln ρ − 3/4))     (per dygn)

    Taket per cell är `k · pool`, nästan linjärt i rotlängden, med samma
    logaritm som i vattnets G.
  - Upptaget regleras av plantans behov så länge transporten räcker (kap.
    3, s. 24).
- **Barber–Cushman** har Michaelis–Menten per rotyta,
  `I = I_max (C − C_min)/(K_m + C − C_min)`, med diffusion och massflöde
  fram till roten (Roose m.fl. 2001, `refs/roose-2001.pdf`, ekv. 2.4–2.7
  och tabell 1; Yanai 1994, `refs/yanai-1994.pdf`, ekv. 12 med samma
  r_x = (π L_v)^−½). Det kräver markvattnets koncentration, som modellen
  inte har, och I_max, K_m och C_min per växtform. Talen ur Williams &
  Yanai 1996 (tabell 2) och Jackson & Caldwell 1996 (tabell 1) har agenten
  läst, men jag har inte kontrollerat dem.
- **LPJ-GUESS efter O-CN** (Smith m.fl. 2014, `refs/smith-2014.pdf`, ekv.
  C14–C15):
  - taket är `2 · N_up,root · f(N) · f(T) · f(NC) · C_root`, per kilo
    finrotskol och inte per rotlängd;
  - N_up,root är 2,8 g N per kg C och dygn för träd och 5,51 för gräs;
  - halvmättnaden är 1,48 och 1,19 g N/m³.
- **ELM-ECA** (Zhu m.fl. 2016, `refs/zhu-2016.pdf`): växter, mikrober och
  mineralytor tävlar om samma pool. Bärarna är proportionella mot
  finrotskolet, och k_NH4 är 120 per dygn ur V_max och bärarmängden
  (s. 346).
- **Massflödet** har inget fritt tal i de hämtade filerna. Andelen för
  nitrat är inte avgjord.

**Rottätheten i modellen** (mätt 10 december, ett år utan fauna, Af, Cfb
och BSh, kod 13abd05). L_v är cellens finrotslängd delad med rotzonens
volym, 100 m² × 0,92 m:

| | P5 | P25 | median | P75 | P95 |
|---|---|---|---|---|---|
| L_v, cm/cm³ | 0,002–0,003 | 0,018–0,019 | 0,053–0,059 | 0,13–0,14 | 0,32–0,36 |
| k ur de Willigens tal, per dygn | 0,001 | 0,009 | 0,029–0,032 | 0,08–0,09 | 0,23–0,26 |

- Modellens rottäthet ligger en till två tiopotenser under de Willigens
  intervall för odlade grödor. Det är ett medel över 0,92 m.
- Med medianens k töms en cells pool på omkring en månad, och de glesaste
  cellerna på år. Taket skulle alltså bita, till skillnad från vattnets
  Gardnertak ovanpå α.

**Beslut 14, upptagets tak i rotlängd:**
- (a) **de Willigens nollsänka.** Cellens upptag per dygn är högst
  `k(L_v) · pool`, och plantan tar sin andel `l_j / Σ l` av det (beslut
  11). Upptaget är det minsta av det och behovet. Det ersätter både
  andelen ur rotarean och taket i 3.4. Grannarnas andel kommer ur
  rötternas sidled (0540).
  - (i) **D och Θβ fasta**, med kvävets tal ur tabell 9.2.
  - (ii) D och Θ ur lagrens vatten, så att upptaget faller i torka. Det
    kräver en källa för D(θ).
  - Med (a) läser ingen `uptake_capacity` längre. Egenskapen stryks då, i
    en egen ändring, eller får bli I_max i (b).
- (b) **Barber–Cushman**: (a) som transportens tak, plus Michaelis–Menten
  per rotyta som rotens eget tak. Det kräver koncentrationen
  (poolen / lagrens vatten) och I_max, K_m och C_min, med tal som inte är
  kontrollerade.
- (c) **LPJ-GUESS:s form** per finrotskol, med tal för träd och gräs. Den
  är empirisk och saknar rotlängd och rottäthet.
- (d) **Dagens tak** på rotarean står kvar, och bara andelen byggs. Den
  öppna punkten står då kvar.

**Förslaget är (a)(i), och att `uptake_capacity` stryks i en egen
ändring.** De Willigens tak är samma geometri som vattnets Gardnertak och
har inga nya fria parametrar. Poolen har inga lager, så L_v räknas över
hela rotzonen. Det är en förenkling: näringen ligger mest i ytan.

**Användarens källor lästa (10 december, 0550).**
- **Massflödet:**
  - **McMurtrie & Näsholm 2018** (`refs/mcmurtrie-2018.pdf`, ekv. 1–13
    och tabell 3) räknar Barber–Cushman stationärt med mikrobernas
    fastläggning.
    - Utan fastläggning blir upptaget lika med tillförseln, oberoende av
      vattnet (s. 122).
    - Massflödet betyder mycket för glesa rötter med hög
      upptagskapacitet och lite för täta rötter (s. 127–128).
    - De föreslår att modeller räknar upptaget utan massflöde och lägger
      till vattenupptaget gånger en verkningsgrad (tabell 3). De kallar
      det likt Fishers passiva upptag.
  - **Fisher m.fl. 2010** (`refs/fisher-2010.pdf`, ekv. 2a–2c, s. 3) har
    det passiva upptaget `N_passive = N_soil · E_T / s_d`, alltså poolens
    koncentration i markvattnet gånger transpirationen, högst behovet
    och poolen. Det aktiva upptagets kostnad är
    `(k_N/N_soil)(k_C/C_root)` (ekv. 4, s. 4). k-talen är satta så att
    deras produkt är omkring 1, och de är inte härledda (s. 14).
  - **Brzostek m.fl. 2014** (`refs/brzostek-2014.pdf`, ekv. 1–3, s. 1687)
    gör kostnaden till en summa och tar finrotskolet som ersättning för
    rotytan. Inget uttryckligt tak.
  - **Siffror för massflödets andel av kvävet:**
    - Cramer m.fl. 2009 (`refs/cramer-2009.pdf`, s. 16) återger Barber
      1995: majs i bördig lerjord kunde få 79 % av kvävet med
      massflödet.
    - Oyewole m.fl. 2014 (`refs/oyewole-2014.pdf`, fig. 3–4) mätte 20 %
      för nitrat i lösning och 14 % för totalkvävet i en barrskogsjord,
      med en sond och i åtta timmar.
    - Matimati m.fl. 2014 (`refs/matimati-2014.pdf`) visar att plantor
      ökar transpirationen när kvävet ligger utom räckhåll för
      diffusionen, men de skiljer inte massflödet från diffusionen.
- **O-CN** (Zaehle & Friend 2010, `refs/zaehle-2010.pdf`, s. 4):
  upptaget följer markens mineralkväve, finrotsmassan och plantans
  behov, efter Kronzucker m.fl. 1995. Ekvationerna och talen står i
  bilagan Text S1, som inte är hämtad. Smith 2014 ovan återger formen.
- **Kinetiken:**
  - Kronzucker m.fl. 1995 (`refs/kronzucker-1995.pdf`, tabell I–III,
    s. 322–323), vitgran: K_m 14–21 µM och V_max 0,11–0,13 µmol per gram
    rotfärskvikt och timme, konstitutivt. Inducerat blir V_max omkring
    0,7.
  - Siddiqi m.fl. 1990 (`refs/siddiqi-1990.pdf`, s. 1427), korn: V_max
    0,34–9,4 och K_m 20–79 µM, beroende på induktionen.
  - Griffiths & York 2020 (`refs/griffiths-2020.pdf`, fig. 4) sammanställer
    sädesslag.
  - Alla anger talen per gram rot. Omräkningen till rotyta eller
    rotlängd saknas i filerna.
  - Itoh & Barber 1983 (`refs/itoh-1983.pdf`) gäller fosfor och ger
    inget kvävetal.

  Alternativ (b) har alltså inga kontrollerade tal per rotlängd för
  kväve.

**Vad läsningen ändrar i förslaget.** Modellens rötter är glesa (L_v
0,05 cm/cm³ i median), och det är där McMurtrie finner massflödet
viktigt. Ett femte alternativ följer av McMurtrie och Fisher:
- (e) **(a) plus massflödet:** plantans upptag är dess andel av de
  Willigens diffusionstak, plus det vatten plantan transpirerar gånger
  poolens koncentration i markvattnet (Fisher ekv. 2a). Vattnet per
  planta finns redan (`world.rot_tr`, 0539), och koncentrationen är
  poolen delad med rotzonens vatten. Alternativet har inga nya fria
  parametrar, men upptaget följer då vattnet i torka.

**Förslaget blir (e) med (a)(i):s fasta tal**, och `uptake_capacity`
stryks i en egen ändring. Utan massflöde skulle de glesa rötterna
underskatta upptaget där transpirationen är stor.

**Beslut 14 — *Beslutat* (10 december, 0551): (e).** Plantans upptag är
summan av två delar, och upptaget är högst behovet:
- dess andel efter rotlängd av de Willigens diffusion till cellens rötter
  som nollsänkor, med kvävets fasta tal;
- massflödet: det vatten plantan transpirerat ur cellen gånger poolens
  koncentration i markvattnet (Fisher 2010 ekv. 2a).

Det ersätter rotareans andel och tak i 3.3 och 3.4 för näringen.
Rotarean står kvar som anspråk på marken för bilden. `uptake_capacity`
stryks i en egen ändring efter bygget; *struket i 0553*, och locus 33 är
neutralt.

#### Bygget av beslut 14 — *Byggt* (10 december, 0552)

Formeln står i 3.4. Några val i bygget:
- **Takten** räknas med hela G(ρ,0) i ekv. 9.19, inte med approximationen
  för stora ρ, `ln ρ − 3/4`, så att den håller även när rötterna står
  tätt.
- **L_v** gäller hela rotzonen, inte lager för lager. Poolen har inget
  djup, så näringen kan inte ligga i ett visst lager.
- **Posterna** kommer ur förra veckans utdrag (0540), samma som vattnet.
  Massflödet läser det vatten posten faktiskt tagit sedan dess.
- **Ingen kopplad sänka mellan plantorna.** Varje cell har en takt k ur
  alla rötternas längd, och plantorna delar den efter längd. Två plantor
  med samma rötter får alltså samma, oavsett vem som kom först.
- **Kärnan** tar emot upptaget färdigt från skalet. Från samma tillstånd
  är näringen, reserven och fröpoolen bitlika mellan numpy- och
  numba-vägen (`runs/p13-r9/ettpass.py`). Före 0552 skilde de sig med
  1e-17. Ljusandelen skiljer med 1e-16 som förut, och det växer över
  några veckor till några mm i markvattnet. Så var det också på HEAD.

**Mätning (`runs/p13-r9`).** Fem klimattyper, tio år utan fauna, frö 1,
medel över år 5–10 mot c634f01 (samma kod som 0547):

| klimat | massa | transpiration | poolen i marken | reserven | plantor | massflödets del av tillgången | upptag / tillgång |
|---|---|---|---|---|---|---|---|
| Af  | +25 % | +22 % | −30 % | ×5,0 | −26 % | 10 % | 1 % |
| Aw  | +14 % | +11 % | −66 % | ×2,9 | −20 % | 17 % | 1 % |
| Csa | +35 % | +44 % | −80 % | ×6,5 | +2 %  | 11 % | 2 % |
| Cfb | +31 % | +26 % | −47 % | ×8,3 | −15 % | 6 %  | 2 % |
| BSh | +17 % | +24 % | −96 % | ×3,7 | −4 %  | 8 %  | 7 % |

- **Rotareans tak band.** Med det gamla taket, `0,03 · A_rot` per månad,
  hade plantorna 2–8 ton i reserven över hela regionen. Nu har de 16–29
  ton. Massan växer 14–35 % och transpirationen följer med.
- **Diffusionen binder sällan i summa.** Plantorna tar 1–7 % av vad
  diffusionen och massflödet kunde ge under passet. Det är behovet som
  sätter upptaget, och poolen sjunker tills tillförseln och upptaget
  möts. Hur stor andel av plantorna som binds av tillgången är inte mätt.
- **Massflödet är den mindre delen**, 6–17 % av tillgången, störst i Aw
  där regntiden ger mycket vatten.
- **Stäppens pool** sjunker från 86 till 3,4 ton, och där är kvoten
  störst (7 %). Det är där den glesa roten först skulle binda.
- **Färre plantor och tyngre plantor** i de fuktiga klimaten. Det har
  inte analyserats närmare.
- **Körtiden** är oförändrad (676–873 s per tio år mot 707–855).

**Strykningen (0553).** `uptake_capacity` (fältet i store, fenotypen,
`FloraRanges`) och `uptake_rate_per_area` med flaggan `--uptake-rate` är
borta, likaså kalibreringens kolumner för dem. Locus 33 (`_T_UPTAKE`)
står kvar, initierat som förut, men utan läsare. Då är genomets layout
och såddens slumptal oförändrade, och banan är bitlik med 0552.

**Beslut 11, rotens omfång — *Beslutat* (10 december, 0533).**
- **Vattnet:** roten mäts som längd per lager, med Gardners r_s som den
  verksamma zonen (12 (a)). Ingen area i sidled.
- **Näringen:** plantans andel av cellens näring är dess andel av cellens
  rotlängd, `l_j / Σ l`. Det ersätter `min(A,1)/max(1,ΣA)` i 3.3.
  - Delningen är storlekssymmetrisk per meter rot, i linje med Casper &
    Jackson 1997 och Schwinning & Weiner 1998.
  - Vattnet och näringen delas med samma mått.
- **Öppna punkter, som följer med beslutet:**
  1. **Upptagets tak.** I 3.4 är taket `uptake_rate_per_area · A_rot`,
     men andelen styr bara tillgången. Taket måste också uttryckas i
     rotlängd, som upptag per meter eller per rotyta. Annars hänger det
     kvar på rotarean utan källa, och en ensam liten planta får hela
     cellens näring som tillgång. Kandidaten är Barber–Cushman, som inte
     är läst; läses i tråd 3.
  2. **Rotlängdens fördelning i sidled över cellerna.** I dag sprids
     rotarean över 1 jämnt till de sex grannarna. Med en andel per cell
     måste en stor plantas rotlängd fördelas på egen cell och grannar.
     Det gäller vattnet i (a) lika mycket och behövs därför i bygget av
     (a). Kandidaten är rotsystemets utbredning mot kronans bredd
     (`refs/tumberdavila-2022.pdf`, tabell 3). Läggs fram med byggets
     öppna tal.
  3. **Massflödet.** Modellens näring är i praktiken kväve (geologin 7.9),
     och nitrat följer markvattnet till roten. Om massflödet dominerar
     följer upptaget transpirationen mer än rotlängden, och kvävet kunde
     delas efter plantans vattenupptag i (a). Det skiljer sig i torka. Ur
     minnet och inte läst: diffusionen avgör för ämnen som inte rör sig,
     som fosfor, med uttömningszoner på några millimeter. Läses i tråd 3,
     och delningen omprövas om källorna säger det.

Alternativen som lades fram (8–9 december):
- **För vattnet** svarar källpasset entydigt. Ingen modell har en rotarea
  i sidled, och roten mäts som längd per lager. Den verksamma zonen är
  Gardners r_s, och cellen är omrörd. Med (a) behövs ingen rotarea för
  vattnet.
- **För näringen** (3.3, `min(A,1)/max(1,ΣA)`) säger källorna ingenting;
  de handlar om vatten. Där är alternativen:
  - **(A), valt:** byta arean mot andelen av cellens rotlängd per lager redan nu,
    så att vatten och näring delas på samma sätt. Att näringsupptaget följer
    rotlängden har jag ur minnet (Barber–Cushman) och inte läst.
  - **(B)** låta näringen vänta på tråd 3 (jordmånen) och dess källpass.
  - **(C)** behålla en sidoarea ur Tumber-Dávila och Casper, enligt det
    tidigare förslaget.

#### Mätning: Ψ per planta efter rötternas modell — *Mätt* (8 december, 0517)

**Metod.** Sonden `runs/p13-r2/psi.py` (utanför git) körde koden i 0516,
alltså tre lager och Feddes, i `oppen6-256-utan-fauna` med frö 1 i tio år.
Varje dygn räknade den för varje planta:
- **Ψ_max:** Ψ i det fuktigaste lager plantan har rötter i. Vattnet i
  plantan står i jämvikt med den fuktigaste delen av rotzonen före
  gryningen, och modellen saknar ett eget förråd i plantan. Det är så Ψ
  jämförs med Borcherts stam-Ψ. Antagandet har ingen källa bland de lästa.
- **Ψ_med:** Ψ ur det rotandelsvägda relativa vatteninnehållet över
  plantans lager.

Ytans Ψ räknas ur underskottet, som för groningen, och lagren under ur
sitt vatten med Gilats kurva. Tabellen är medel över år 5–10 per månad
efter vårdagjämningen. Omkring 509 000 plantor; 0,9 % av dem är grundare
än 0,30 m.

| månad | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ψ_max p50, MPa | −0,69 | −0,84 | −0,89 | −1,07 | −1,11 | −0,95 | −0,97 | −0,45 | −0,09 | −0,06 | −0,06 | −0,22 |
| Ψ_med p50, MPa | −0,99 | −1,16 | −1,19 | −1,31 | −1,33 | −1,24 | −1,26 | −0,83 | −0,29 | −0,16 | −0,16 | −0,43 |
| plantdygn över −0,2 (Ψ_max) | 14 % | 12 % | 16 % | 10 % | 8 % | 11 % | 9 % | 37 % | 85 % | 94 % | 87 % | 55 % |
| plantdygn över −0,2 (Ψ_med) | 2 % | 0 | 0 | 0 | 0 | 0 | 0 | 3 % | 39 % | 65 % | 61 % | 31 % |
| plantor över −0,2 någon dag i månaden (Ψ_max) | 39 % | 32 % | 44 % | 36 % | 32 % | 36 % | 27 % | 86 % | 100 % | 100 % | 100 % | 64 % |
| grunda plantor (< 0,30 m) över −0,2 | 9 % | 4 % | 2 % | 1 % | 0 | 0 | 1 % | 8 % | 51 % | 71 % | 51 % | 18 % |

**Vad mätningen visar:**
- **Hinken nådde nästan aldrig −0,2 MPa, men plantornas egna lager gör
  det.** Med en hink låg högst 6 % av cellerna över −0,2 MPa i någon
  månad (del 5). Nu ligger 36 % av plantdygnen över, räknat med Ψ_max.
- **Säsongen är tydlig.** Under hösten och vintern (månad 8–10) ligger
  85–94 % av plantdygnen över −0,2 MPa, och alla plantor når dit någon dag.
  Under sommaren ligger 8–16 % av plantdygnen över, och en tredjedel av
  plantorna når dit någon dag i månaden. Det är pulserna efter regn i ytan
  och mittlagret.
- **Definitionen avgör mycket.** Rotandelsvägt (Ψ_med) når sommaren nästan
  aldrig −0,2 MPa, men hösten och vintern når det 39–65 % av plantdygnen.
- **Grunda plantor** når −0,2 MPa mer sällan än djupa. De är groddplantor
  som bara når ytan, och ytan torkar fortast.
- **V1 i beslut 9 går nu att pröva med Borcherts tal.** En utslagning när
  Ψ stiger över −0,2 MPa efter stress skulle ge blomning efter
  sommarregnen hos en del av plantorna och hos alla när hösten kommer.

#### Mätning: Ψ per planta på fyra platser på planeten — *Mätt* (9 december, 0525)

Samma sond körd med kod 0524, där klimatet kommer ur planetens geografi
(geologin 3.1). Fyra positioner på frö 1:s planet, tio år, medel över år
5–10 (`rapporter/2026-12-09-klimatet-pa-fyra-platser.md`, `runs/p14-r2`):

| plats | klimat | plantdygn över −0,2 (Ψ_max / Ψ_med) | Ψ_max p50 |
|---|---|---|---|
| tropik 2,8° N | 2 003 mm, 24,6 °C | 85 % / 83 % | −0,04 året om |
| hav 41,5° N | 1 063 mm, 11,0 °C, k 0,05 | 89 % / 87 % | −0,04 året om |
| syd 41,5° S | 807 mm, 0,9–24,5 °C, k 0,61 | 92 % / 80 % | −0,08 sommar, −0,04 vinter |
| oppen6 30° N | 316 mm, 15–24 °C | 3 % / 0,2 % | −1,17 vinter, −1,51 sommar |

Den blandade säsongen som mätningen ovan visade med förvalens klimat (36 %)
finns inte på någon av de fyra platserna. Där det är vått ligger plantan över
−0,2 MPa nästan alltid, och där det är torrt nästan aldrig. En vattengrind
som kräver stress och sedan återfuktning (V1) skulle sällan utlösas på någon
av dem. Syd, med sommartorka i rotzonen (−0,22 MPa), ligger närmast.

#### Mätning: Ψ per planta på fem klimattyper — *Mätt* (9 december, 0528)

Underlaget för 9c och 9a (TODO avsnitt 0, tråd 1). Fem platser på frö 1:s
planet, klassade med Köppens ordning med den torra klassen först. Kod 0527,
tio år utan fauna, medel över år 5–10. Sonden `runs/p13-r3/psi.py` och
analysen `analys.py` ligger utanför git.

| plats | klass | regn, temperatur |
|---|---|---|
| 2,8° N 355,4° Ö | Af | 2 003 mm, 24,6 °C |
| 13,8° N 95,6° Ö | Aw | 1 189 mm, torraste månaden 39 mm, våtast 193 |
| 36,0° S 275,6° Ö | Csa | 479 mm, 16,8 °C, torr sommar |
| 41,5° N 275,6° Ö | Cfb | 1 063 mm, 11,0 °C |
| 30° N 8,5° Ö (oppen6) | BSh | 316 mm, 20,3 °C |

**Fyra mått på plantans Ψ**, varje dygn och per planta:
- **Ψ_max:** det fuktigaste lagret plantan har rötter i.
- **Ψ_med:** Ψ ur rotandelsvägt relativt vatteninnehåll, som i 0517.
- **Ψ_rot:** rakt rotandelsvägt medel av Ψ.
- **Ψ_utt:** uttagsvägt medel. Vikten är `f_k · α_k`, där α_k är
  markpassets stressfaktor per lager, alltså plantans uttag ur lagret vid
  given efterfrågan.

**Borcherts villkor (V1):** en planta är stressad när Ψ ligger under S, och
utlöst när den sedan stiger över −0,2 MPa. Efter en utlösning kan den
stressas på nytt. Mätt för S = −0,5 och −1,0 MPa.

Andel plantdygn över −0,2 MPa, och utlösningar per planta och år med
S = −0,5 (−1,0 inom parentes):

| | Af | Aw | Csa | Cfb | BSh |
|---|---|---|---|---|---|
| över −0,2, Ψ_max | 85 % | 73 % | 58 % | 89 % | 4 % |
| över −0,2, Ψ_utt | 84 % | 61 % | 51 % | 89 % | 3 % |
| över −0,2, Ψ_rot | 79 % | 40 % | 22 % | 86 % | 0 |
| utlösningar, Ψ_max | 0,81 (0,50) | 3,51 (1,56) | 2,30 (1,66) | 0,59 (0,43) | 1,20 (0,94) |
| utlösningar, Ψ_utt | 0,71 (0,49) | 2,75 (1,44) | 2,18 (1,55) | 0,59 (0,43) | 1,18 (0,92) |
| utlösningar, Ψ_rot | 3,02 (1,69) | 2,24 (1,65) | 1,59 (1,25) | 0,67 (0,32) | 0,01 (0,01) |

**När utlösningarna kommer.** Andel plantor som utlöses i en månad, med
Ψ_utt och S = −0,5. Månad 0 är vårdagjämningen i mars.
- **Aw:** 45–50 % i månad 1–2, alltså april–maj, i början av regntiden.
- **Csa:** 55–59 % i månad 0–1 och 32 % i månad 11, alltså februari–april,
  vid höstens första regn på södra halvklotet.
- **BSh:** 37 % i månad 7, oktober, när regnet toppar.
- **Af och Cfb:** högst 12 % i någon månad, spritt.

**Vad mätningen visar:**
- **Den blandade säsongen finns i Aw och Csa.** Där är plantan stressad
  under torrtiden och återfuktas när regnet kommer. V1 utlöses då i
  början av regntiden hos de flesta plantorna, och det är det mönster
  Borchert beskriver.
- **Även stäppen får en utlösning.** Plantan ligger vid
  vissningsgränsen nästan hela året, och oktoberregnen lyfter det
  fuktigaste lagret över −0,2 MPa hos en tredjedel av plantorna.
- **I de våta klimaten är utlösningen sällsynt och spridd,** 0,4–0,8 per
  planta och år. En ärftlig vikt som urvalet kan stänga av (9a) behövs
  alltså inte för att signalen ska saknas där, men den kostar inget.
- **Ψ_utt följer Ψ_max** i tid och nästan i nivå. I torka ligger det något
  lägre, eftersom ett torrt lager med rötter väger med lite. Hela roten
  räknas, men vattnet kommer ur det fuktiga lagret.
- **Ψ_rot domineras av den torra ytan.** Ytans Ψ når −46 MPa vid full
  TEW, så medlet hamnar under vissningsgränsen: i stäppen −2,5 MPa i
  median och −8,7 i den torraste månaden. Utlösningen försvinner där
  (0,01 per år) och skjuts senare i Aw och Csa, eftersom regnet måste väta
  alla lager. I Af ger ytans korta torka tre utlösningar per år. Ett rakt
  medel av Ψ beskriver alltså inte vattnet i plantan.
- **S avgör storleken, inte tidpunkten.** S = −1,0 halverar ungefär
  utlösningarna i Aw och tar bort färre i Csa och BSh. Månaderna är
  desamma.

*Förbehåll:* en körning och ett frö per plats, och alltid samma jordart.
Ingen fauna. Ψ i plantan är jämvikten med jorden utan eget förråd, som i
0517. Utlösningarna räknas för alla plantor, också groddplantor som inte
kan blomma.

#### Stressen på g1 och Vcmax: källans hela svar — *Mätt* (10 december, 0556); beslut 15 *Beslutat* (0557)

Den öppna punkten från 0550 var att 0547 lägger `exp(b Ψ_p)` direkt på
transpirationen, medan källan lägger den på g1. Men Zhou m.fl. 2013
(`refs/zhou-2013.pdf`) säger i sammanfattningen (s. 204) att
fotosyntesen "almost universally" sjunker mer än g1:s minskning
förklarar. Vcmax sjunker alltså också, enligt
`f(Ψpd) = (1 + exp(S_f Ψ_f)) / (1 + exp(S_f (Ψ_f − Ψpd)))` (ekv. 5,
s. 207). De Kauwe 2015 bygger in båda (ekv. 3 och 4). Eftersom g_s i
Medlyns ekv. 1 är proportionell mot A, sänker också Vcmax
transpirationen.

**Räkningen** (`runs/p13-r9/zhou_e.py`):
- Medlyns modell ger `c_i/C_a = g1/(g1 + √D)`.
- A är Rubisco-begränsad, `Vcmax (c_i − Γ*)/(c_i + K)`. Γ* = 42,75 och
  K = 710 µmol/mol vid 25 °C, ur minnet efter Bernacchi 2001 och inte
  lästa.
- E = g_s D, och kvoten är E(Ψpd)/E(0).
- Talen är Zhous medianer per växttyp (tabell 1, s. 207: b, g1*, S_f,
  Ψ_f).

| Ψpd (MPa) | −0,3 | −0,5 | −0,8 | −1,0 | −1,2 | −1,5 |
|---|---|---|---|---|---|---|
| modellen, exp(0,82 Ψ) | 0,78 | 0,66 | 0,52 | 0,44 | 0,37 | 0,29 |
| ört (b 1,01, Ψ_f −1,01) | 0,73 | 0,57 | 0,34 | 0,19 | 0,09 | 0,02 |
| ört, bara g1 | 0,75 | 0,61 | 0,46 | 0,38 | 0,31 | 0,23 |
| malakofyllt träd | 0,82 | 0,72 | 0,58 | 0,50 | 0,41 | 0,28 |
| buske | 0,90 | 0,83 | 0,73 | 0,66 | 0,58 | 0,45 |
| sklerofyllt träd | 0,93 | 0,87 | 0,77 | 0,70 | 0,61 | 0,48 |

Det som syns:
- **Ångtrycksbristen spelar nästan ingen roll för kvoten.** Raderna är
  desamma vid D = 1 och 2,5 kPa inom 0,01.
- **0547 ligger inom källans spann:** mjukare än örterna, hårdare än
  buskarna och de sklerofylla träden, nära de malakofylla.
- **Modellens plantor är örtlika** (medianhöjden 0,6 m). För en ört
  stryper källan hårdare än 0547, nästan dubbelt vid −1 MPa (0,19 mot
  0,44). Med bara g1 blir det i stället något mjukare (0,38).
- **Kolets väg.** Kolet följer transpirationen genom AquaCrops fasta WP*,
  så den ökade vatteneffektiviteten när c_i sjunker fångas inte.

**Beslut 15, stressens form:**
- **(a) Behåll exp(0,82 Ψ_p) på transpirationen** och stäng den öppna
  punkten. Kurvan ligger inom källans spann, och skillnaden mot örterna
  dokumenteras. Ingen ny konstant.
- **(b) Zhous två begränsningar,** med talen interpolerade mellan ört och
  träd längs strukturandelen s, som `f_fin` (0535). Kvoten ovan läggs på
  transpirationen, och D tas ur klimatet. Det ger en torkstrategi ur
  formen: hårdare för örter, mjukare för vedartade. Men interpolationen
  längs s saknar källa, och Γ* och K behöver läsas (Bernacchi 2001).
- **(c) Som (b), men med b och Ψ_f som ärftliga drag,** så att urvalet
  avgör strategin. Det hör hemma i P6 tillsammans med livsformerna och
  träden (0555).

**Förslaget är (a) nu och (c) i P6.** Modellen har ännu inga livsformer
att knyta talen till. Formen hör ihop med träden, som ska in senare.

**Varför (c) inte kan byggas ensamt** (10 december, i dialogen om
beslutet). I modellen gör stressen bara en sak: den sänker
transpirationen och kolet. Ett lågt Ψ skadar inte plantan, och vatten som
en planta sparar tar grannen i samma lager. Ett ärftligt b utan kostnad
skulle därför drivas mot 0. Kostnaden i verkligheten är det hydrauliska
haveriet: luft i kärlen när vedens Ψ går under dess tålighet (P50),
förlorad ledning och död. Tålig ved leder sämre och är tätare. Det är
skrivet ur minnet och inte läst. Källor att läsa: Tyree & Sperry 1989,
Hacke m.fl. 2001, Choat m.fl. 2012, Urli m.fl. 2013, Brodribb & Cochard
2009.

**Beslut 15 — *Beslutat* (användaren 10 december, 0557):** (a). Kurvan
`exp(0,82 Ψ_p)` på transpirationen står kvar, och den öppna punkten från
0550 är stängd. Den ärftliga torkstrategin, med det hydrauliska haveriet
som kostnad, byggs samtidigt som träden (TODO P6 punkt 5.5, 10.11). Den
börjar med källpasset ovan.

#### Mätning: Borcherts villkor på plantans Ψ_p — *Mätt* (10 december, 0548)

Underlaget för 9a med det mått som 9c beslutade, gryningens jämvikt Ψ_p
(0547, `world.rot_psi`), i stället för Ψ_utt, som inte finns längre. Kod
ad1d64d, alltså med stressen exp(0,82 Ψ_p). Samma fem platser som ovan,
tio år utan fauna, år 5–10. Sonden `runs/p13-r8/sond.py` ligger utanför git.
Villkoret är detsamma: en planta är stressad när Ψ_p < S och utlöses när Ψ_p
sedan stiger över −0,2 MPa. Den dag floran skriver sitt veckoutdrag saknar
sonden värde, ungefär en dag av sju.

| | Af | Aw | Csa | Cfb | BSh |
|---|---|---|---|---|---|
| plantdygn över −0,2 MPa | 98 % | 58 % | 47 % | 98 % | 0 % |
| utlösningar per planta och år, S = −0,5 (−1,0) | 0,86 (0,62) | 5,01 (3,90) | 1,96 (1,70) | 0,51 (0,40) | 0,26 (0,25) |
| månader med flest utlösningar | 11–1 | 2–4 | 0–2 | 3–6 | 7–8 |
| Ψ_p median, torraste månaden | −0,05 | −1,52 | −1,52 | −0,04 | −1,52 |
| Ψ_p median, fuktigaste månaden | −0,04 | −0,04 | −0,05 | −0,04 | −0,98 |

Månad 0 är vårdagjämningen i mars. Utlösningar per planta i månaden, S =
−0,5:
- **Aw:** 1,22 i månad 2, 2,71 i månad 3 och 0,81 i månad 4, alltså maj–juli
  i början av regntiden. I övriga månader 0–0,05.
- **Csa:** 0,14, 1,17 och 0,65 i månad 0–2, alltså mars–maj, vid höstens
  regn på södra halvklotet. Under resten av året nästan noll.
- **BSh:** 0,16 i månad 7 och 0,07 i månad 8, alltså oktober–november.
- **Af:** 0,27 i månad 0, 0,21 i månad 11 och 0,10 i månad 10.
- **Cfb:** högst 0,17 i någon månad, utspritt över sommaren.

**Vad mätningen visar:**
- **Säsongen kommer ur samma villkor på olika platser.** I Aw och Csa
  utlöses nästan alla plantor i början av regntiden. Tidpunkten stämmer med
  0528, men nu ur plantans eget Ψ.
- **Villkoret fladdrar i början av regntiden.** I Aw fick en planta i
  genomsnitt 2,7 utlösningar i månad 3, eftersom skurarna lyfter Ψ_p över
  −0,2 och torrdagarna däremellan sänker det under −0,5. I B2 betyder det
  inget, om utslagningen bara kan ske en gång per anlagd knopp: den
  första utlösningen efter induktionen räknas. Ett villkor utan knopp
  skulle däremot fladdra.
- **Stäppen utlöses sällan.** Med 0547 tar plantorna regnet fortare, och
  Ψ_p når −0,2 MPa bara i 0,3 % av plantdygnen. 0528 hade 1,2 utlösningar
  per år med Ψ_utt, och nu är det 0,26. En vattengrind med vikt 1 skulle
  därför nästan stoppa blomningen där, och urvalet borde driva vikten
  mot 0 i stäppen, om inte en lägre släppgräns är ärftlig.
- **I de fuktiga klimaten** ligger Ψ_p på fältkapaciteten nästan hela året.
  Utlösningarna (0,5–0,9 per år) kommer efter korta torrperioder och är
  spridda.
- **S avgör storleken mer än tidpunkten,** som i 0528.

*Förbehåll:* en körning och ett frö per plats, och en jordart. Utlösningarna
räknas för alla plantor, också groddplantor som inte kan blomma.

### 10.13 Fenologin: blomning, frömognad, groning och fröbank — *Förslag* (7 december)

Användaren 7 december: verkliga växter fäller inte frön året runt utan i
bestämda perioder, och mekanismerna ska vara verklighetsförankrade och
grundade på utvalda källor. Inget här är beslutat. Avsnittet är underlaget
för en diskussion, och varje del kräver ett beslut innan något byggs.

**Läget i modellen.**
- **Inga årstider i fortplantningen.** Plantan lägger en ärftlig andel av
  näringsinkomsten i fröpoolen varje vecka. Den sätter frön så fort poolen
  räcker och plantan nått sin ärftliga mognadsandel av vuxenmassan, med
  högst 448 frön per vecka.
- **Fröet avgörs samma vecka:** det etablerar sig, eller dör och blir
  förna där det landade (avsnitt 4). Det finns ingen fröbank, ingen
  groningssäsong och ingen dvala. *(Läget före 0501; fröbanken och
  groningen står i 4.1.)*
- **Uppmätt i `oppen6-256-utan-fauna`** (sonden till 0490, frö 1):
  under år 2–27 ligger frönas antal per månad mellan 24 % under och 32 %
  över årsmedel. Toppen ligger 9–11 månader efter vårdagjämningen och
  botten efter 4–6. Under år 50–100 är variationen omkring ±10 %. Den
  kommer bara ur inkomsten.
- **Efter omslaget vid år 40** (0488) godtas bara 0,5–3 % av de frön som
  skulle passera etableringens tak. Beståndet är så tätt att nästan alla
  frön dör på grund av trängseln.

**Källorna,** lästa i fulltext 7 december (`refs/README.md` avsnitt 17;
filerna ligger i `refs/`):
- Cohen 1971 (`cohen-1971.pdf`)
- Rathcke & Lacey 1985 (`rathcke-1985.pdf`)
- Eriksson & Ehrlén 1991 (`eriksson-1991.pdf`)
- Bradford 2002 (`bradford-2002.pdf`)
- Finch-Savage & Leubner-Metzger 2006 (`finchsavage-2006.pdf`)
- Dürr m.fl. 2015 (`durr-2015.pdf`)
- Cohen 1966 (`cohen-1966.pdf`)
- Venable & Brown 1988 (`venable-1988.pdf`)
- Rees 1994 (`rees-1994.pdf`)
- Gremer m.fl. 2016 (`gremer-2016.pdf`)
- Thompson, Band & Hodgson 1993 (`thompson-1993.pdf`)
- Saatkamp m.fl. 2009 (`saatkamp-2009.pdf`)

Wilczek m.fl. 2009 (`wilczek-2009.pdf`) lästes 7 december, efter de
övriga. King & Roughgarden 1982 (graderat byte vid osäker säsong) gick
inte att nå och används inte nedan.

#### Del 1. När plantan blommar

**Källorna säger:**
- Bara tre fysiska signaler för blomningens start är kända: dagslängd,
  temperatur och fukt (Rathcke & Lacey s. 190).
  - Dagslängd styr främst kortlivade örter.
  - Värmesumma över en tröskel styr de flesta tempererade vedartade och
    många perenna örter, och gradtimmar förutsäger blomningen över
    breddgraderna (s. 188).
  - Regn styr i säsongstroperna.
- Många arter blommar först vid en resurströskel i storlek,
  "ripeness-to-flower" (s. 197). Hos träd och buskar styrs knoppen av
  förrådet och blomningen av en yttre signal, med månader emellan (s. 198).
- Perenner blommar senare än annueller (s. 199).
- Blomningstiden är ärftlig, ibland genom en eller få gener, och svarar på
  urval inom några generationer (s. 190–191).
- Blomningens fördelning är ofta högerskev, med tvär start och utdragen
  svans (s. 190).
- Hos 34 svenska arter varade blomningen 28,6 dygn i medel (sd 10,8;
  Eriksson & Ehrlén s. 465).
- **Teorin för en ettårig växt** (Cohen 1971):
  - Med känd säsongslängd lönar det sig att växa rent vegetativt och
    sedan byta helt till frö vid `t_r = t_s − 1/RL` (ekv. 17, s. 302).
    RL är 0,05–0,1 per dygn (s. 302–303), så bytet ligger 10–20 dygn
    före säsongens slut.
  - Med osäker säsongslängd blir bytet gradvis och ökar monotont med
    tiden (sats 2, ekv. 19–20, s. 303–304).
  - Begränsar vattnet säsongen sker bytet när markvattnet räcker 1/RL
    dygn (s. 305–306).
  - Cohen behandlar inte perenner.
- **En utvecklingsklocka med flera signaler** (Wilczek m.fl. 2009,
  *Arabidopsis thaliana*, fem fältplatser från Finland till Spanien):
  - Dagslängden (via GI och CO), värmen och gibberellinet främjar
    blomningen och löper samman i integratorgener som FT. FLC håller emot
    och trycks ned av vernaliseringen (s. 930–931).
  - Plantan blommar när en summa av *modifierade fototermiska enheter*
    når en tröskel: gradtimmar gånger en faktor för dagslängden och en för
    vernaliseringen. Tröskeln, 2604 enheter, är gemensam för alla miljöer
    och genotyper; genotyperna skiljer sig i hur känsliga takten är för
    signalerna (s. 932, fig. 2).
  - Dagslängdens faktor är styckvis linjär: en grundtakt under en kritisk
    kort dag (omkring 10 timmar hos Ler), stigande till ett tak vid
    mättande lång dag. Kort dag gav 63–69 % av den långa dagens takt;
    före vernaliseringen var utvecklingen 60–74 % långsammare (s. 932–933).
  - Klockan startar vid sådden (groningen), inte vid en fast dag i året.
  - Modellen förklarade 92 % av variansen i blomningsdag över nio
    sådder, och R² = 0,94 för upprepade sådder i Köln (s. 933, fig. 3–4).
  - Den förutsade ett tvärt byte: plantor som gror sent på sommaren går
    från höstblomning till vårblomning inom ett smalt fönster (fig. 4).
  - **Tillägget** (`wilczek-2009-som.pdf`, originalversionen; rättelsen
    2012 ändrade talen i S2–S3 något):
    - Takten är en produkt, `mptu = Vern · Phot · Thrm` (ekv. 3, s. 9),
      med motiveringen att blomningen styrs av ett biokemiskt system där
      massverkan ger en produkt (s. 7). Additiva och multiplikativa former
      har inte visat sig bättre än varandra.
    - `Thrm = T − Tb` över Tb = 3 °C (ekv. 4; Granier m.fl. 2002). Bara
      dagens timmar räknas: det var signifikant bättre än nattens eller
      dygnets (p ≪ 0,001 och p = 0,012; s. 12).
    - `Phot` är en bruten linje (ekv. 5): `D_SD` under CSDL = 10 h, 1
      över CLDL = 14 h, linjär mellan. `D_SD` = 0,626 (Col) och 0,687 (Ler),
      skattat ur fältdata (tabell S3, s. 33–34). Mätt i kammare:
      Ler blommade efter 70 dagar vid 6 h och 20 dagar vid 16 h; co-2,
      som saknar dagslängdens väg, efter 49 och 39 dagar (tabell S6, s. 37).
    - `Vern` stiger linjärt från `F_b` (0,26–0,40) till 1 med effektiva
      köldtimmar, en betafunktion mellan −3,5 och 6 °C, mättad vid 960
      timmar, 40 dygn vid 4 °C (ekv. 6–7, tabell S3).
    - Tröskeln Th = 2604 gradtimmar (Col) och 2392 (Ler), med CV 10,8 och
      8,5 % (tabell S3). Det är omkring 100–110 graddygn dagtid.
    - Känsligast är `F_b` (relativ känslighet −1,1) och `D_SD` (−0,5 till
      −0,9); Tb och CSDL ger 0,2–0,3 (tabell S3).
  - Förbehåll: en ettårig art.

**I modellen i dag** finns mognadsandeln, som motsvarar resurströskeln,
och dagslängd, temperatur och markvatten per cell. Det saknas en signal
som öppnar blomningen.

**Alternativ:**
- **(A1) En ärftlig signal och tröskel.**
  - Poolen fylls året runt, som förrådet hos träden.
  - Frön sätts bara medan ett blomningsfönster är öppet. Fönstret öppnas
    när en ackumulerad signal passerar ett ärftligt värde, till exempel
    en värmesumma över en bastemperatur sedan vintersolståndet,
    dagslängden eller markfukten. Det står öppet ett ärftligt antal
    veckor.
  - Signalens slag kan vara ett ärftligt val eller en viktning, eller så
    väljer vi en signal per klimat. Det måste avgöras.
- **(A2) Cohens regel som regel.** Avvisas: plantan kan inte veta när
  säsongen slutar, och regeln är ett optimum, inte en mekanism. Den
  används i stället som **prov på A1**: når urvalet i A1 fram till
  Cohens tidpunkt `t_s − 1/RL` där säsongen slutar av kyla eller torka?
- **(A3) Graderad omfördelning:** andelen av inkomsten till poolen växer
  med signalen. Det är närmare King & Roughgarden, som vi inte nått.
- **(A4) En fototermisk klocka som Wilczeks.** *Byggd i 0505* (4.2). En summa per planta med
  takten `(T − Tb)⁺ · g(dagslängd)`, där känsligheten för dagslängden är
  ärftlig (noll ger en ren värmesumma), mot en tröskel. Värme och
  dagslängd är då inte alternativ utan faktorer i samma takt. Klockan
  startar vid groningen och, för en flerårig planta, om efter fröfallet.

#### Del 2. Frömognaden och fröfallet

**Källorna säger:**
- Fruktens mognad styrs inifrån, av utvecklingens takt, och sällan av
  omvärlden. Värme kortar den. Själva fröfallet utlöses av torka,
  luftfuktighet eller brand (Rathcke & Lacey s. 196).
- Från blomma till mogen frukt tar det 36–118 dygn hos 34 svenska
  köttfruktiga arter. Fröets vikt förklarar 17 % av variationen
  (r² = 0,17; Eriksson & Ehrlén s. 465, bilagan s. 468–469).
  Fruktningsperioden var 74,6 dygn i medel (sd 60,7; s. 465).
- När fröet faller i förhållande till groningssäsongen avgör dess öde:
  - vindspridda tropiska arter släpper fröna i slutet av torrperioden;
  - hos *Daucus* gror bara de frön som sprids före eller under
    höstens groningssäsong (s. 192, 203).

**Alternativ:**
- **(B1) Mognaden som termisk tid efter blomningen,** med en ärftlig
  längd som är svagt kopplad till fröstorleken. Fröna som binds vid
  blomningen mognar som en kohort och faller när de är mogna.
  Erikssons tal är i dygn och inte i graddygn, så en översättning
  behövs.
- **(B2) En fast fördröjning.** Avvisas som heuristik.

#### Del 3. Groningen

**Källorna säger:**
- **Hydrotermisk tid** (Bradford ekv. 9, s. 253):
  `θHT = (Ψ − Ψb(g)) · (T − Tb) · t_g`.
  - Över optimum: ekv. 10–11, s. 254.
  - `θHT` och `Tb` är gemensamma för fröna. Fröets tröskel `Ψb` är
    normalfördelad med medianen `Ψb(50)` och spridningen `σΨb` (s. 251).
- **Dvalan är förskjutningar av samma tröskel.** Primär dormans,
  efterkantsmognad, sekundär dormans och dormanscykling är alla
  förskjutningar av `Ψb(50)` med oförändrad `σΨb` (Bradford s. 252–255;
  Finch-Savage & Leubner-Metzger s. 516–517, fig. 7).
  - Efterkantsmognaden kan själv drivas som termisk tid (Bradford s. 255).
  - En enda tillståndsvariabel per kohort bär alltså både groningens
    säsong och dvalan.
- **Uppkomst i fält:** modeller som ackumulerar termisk tid bara medan
  markens `Ψ > Ψb(50)` stämde väl för lök och morot, men utan mått på
  träffsäkerheten (Bradford s. 256–257).
- **Intervallen över 243 arter** (Dürr m.fl. s. 224–228, fig. 2–4).
  Talen gäller frön som inte är i dvala.
  - Tb: under 0 till omkring 13 °C, alla under 20 °C.
  - Topt: under 15 till över 35 °C.
  - Tmax: 35–40 °C för vilda arter.
  - Ψb: över −0,5 till under −1,6 MPa.
  - Termisk tid till 50 %: under 15 till över 75 graddygn.
  - Arter från svalt klimat har lägre Tb och gror vid torrare mark.
  - Groningen tar ändå 2–4 dygn överallt.
- **Dvalans klasser** (Baskin & Baskin enligt Finch-Savage &
  Leubner-Metzger s. 505): fysiologisk dvala är vanligast. Typ 1 vidgar
  temperaturfönstret mot värme (höstgroende vinterannueller), och typ 2
  vidgar det mot kyla (vårgroende sommarannueller).
- **Inducerad dvala under bladverk:** hos många gräsmarksarter framkallas
  dvala av det låga förhållandet mellan rött och fjärrött ljus under
  bladverk. Ljuskvaliteten följer det etablerade beståndet och
  konkurrensen (Rathcke & Lacey s. 183).

**Vad modellen saknar:**
- **Markens vattenpotential i MPa** finns inte i modellen, men den går att
  räkna ur det som finns (räknat 7 december, se nedan).
- **Marktemperaturen.** I dag finns bara luftens dygnsmedel per cell. På
  våren styr markens temperatur på 5–10 cm djup (10.7, Wingler & Hennessy
  2016, tabell 1). Att luften värms före marken och därför ger en för
  tidig groning är en tolkning, inte mätt. Luften räcker som första steg.

**Vattenpotentialen ur hinken och ytskiktet** (räknat 7 december; bokens
kapitel 15 beskriver hinken).
- **Hinken.** `soil_water` ligger mellan 0 och `soil_capacity` = 150 mm.
  Det är FAO:s tillgängliga vatten, `TAW = 1000 · (θFC − θWP) · Zr`
  (`allen-1998.pdf` ekv. 82; geologin). Noll mm är alltså
  vissningsgränsen, 15 atmosfärer ≈ −1,5 MPa (Richards 1954, s. 22–23,
  `refs/richards-1954.pdf`), och 150 mm är fältkapaciteten.
- **Ytskiktet.** Modellen har redan FAO:s ytskikt per cell:
  `ytans_underskott` D i mm (0276) med `tew` = 19 och `rew` = 9 mm. Enligt
  FAO ekv. 73 är `TEW = 1000 · (θFC − 0,5 · θWP) · Ze` med Ze = 0,10 m.
  Vid D = TEW är ytan alltså torrare än vissningsgränsen.
- **Kurvan däremellan.** Van Genuchtens retentionskurva
  `Se = [1 + (α|ψ|)^n]^(−m)`, m = 1 − 1/n. Assouline & Or 2014
  (`refs/assouline-2014.pdf`) ger parametrarna för 23
  jordar (tabell 1, s. 4789) och fältkapaciteten ur kurvan själv:
  `|ψFC| = (1/α) · ((n−1)/n)^((1−2n)/n)` (ekv. 2, s. 4789).
- **Två jordar stämmer med modellens tal**, av de 23 i tabellen:
  - Gilat sandy loam (α = 0,0115 cm⁻¹, n = 1,50, θs = 0,44, θr = 0,02):
    ψFC = −37 kPa, TAW 163 mm över 1 m rötter (modellen har 150) och TEW
    18,9 mm (modellen har 19).
  - Columbia silt (α = 0,0176, n = 1,34, θs = 0,40, θr = 0): ψFC = −31
    kPa, TAW 158 mm och TEW 18,8 mm.

  Tabellen nedan gäller Gilat. Columbia silt ger samma tal inom 1–4 mm i
  hinken och 1 mm i ytan. Valet är en anpassning till de tal modellen
  redan har, inte en mätning av en plats.

| Ψ (MPa) | hinken (mm av 150) | ytans underskott D (mm av 19) |
|---|---|---|
| −0,1 | 83 | 7,4 |
| −0,25 | 42 | 11,8 |
| −0,5 | 21 | 14,1 |
| −1,0 | 6,5 | 15,7 |
| −1,5 | 0 | 16,4 |

**Vad det betyder.**
- **Hinken avgör inte groningen.** Groningens trösklar (Ψb från −0,5 till
  under −1,6 MPa; Dürr) ligger i hinkens nedersta 14 %. Rotzonen är
  nästan alltid våt nog att gro. Över tabellens tretton lerjordar ligger
  −1,0 MPa vid 0–6,5 mm av hinken: kurvorna är branta.
- **Ytskiktet avgör.** Fröna gror vid ytan (Gremer m.fl. s. 1211). I
  ytskiktet faller Ψ från −0,1 till −1,5 MPa medan D går från 7 till
  16 mm. Med bokens torrperiod (kapitel 15: 4,8 mm avdunstat första och
  andra dygnet, 4,5 det tredje, en sommarvecka med 5 mm avdunstningsbehov
  per dygn) är ytan:
  - över −0,5 MPa i omkring tre dygn efter ett regn som väter den helt;
  - under vissningsgränsen efter fyra.
- **Pulser blir följden.** Med Bradfords exempel (θH = 40 MPa·h, Ψb(50) =
  −1,0 MPa) behöver medianfröet omkring 40 timmar på våt yta. Groningen
  kommer alltså i pulser efter regn, ur den hydrotermiska tiden och
  ytskiktet som redan finns, utan en ny kalender. Det är en tolkning ur
  räkningen och inte mätt i en körning.
- **Takterna skiljer.** Floran går i veckopass och ytskiktet i världens
  takt. Den hydrotermiska tiden måste summeras över veckans steg i
  världspasset, inte läsas av en gång per vecka.

**Alternativ:**
- **(C1) Full hydrotermisk tid per kohort.**
  - Varje fröpaket i banken bär ett ärftligt `Ψb(50)`, och kanske
    ärftligt `Tb`.
  - Paketet ackumulerar `θHT` när `Ψ > Ψb` och `T > Tb`, och en andel
    gror enligt normalfördelningen.
  - Dvalan efter fröfallet är ett `Ψb(50)` som sjunker med termisk tid.
  - Den inducerade dvalan under bladverk höjer `Ψb(50)` med cellens
    bladarea, som redan finns per cell.
- **(C2) Ett förenklat fönster:** gro när markvattnet ligger över en
  andel av fältkapaciteten och T > Tb. Tb är ärftlig. Detta behöver ingen
  retentionskurva och kan vara ett första steg mot C1.
- **(C3) Etablering direkt** som i dag.

Groning är inte etablering. Groddplantans chans ur förrådet och trängseln
(avsnitt 4) gäller efter groningen, som i dag.

#### Del 4. Fröbanken

**Källorna säger:**
- **Cohen 1966** (ekv. 4, s. 120): groningsandelen G optimerar det
  geometriska medelvärdet av tillväxten. Med två utfall är G ≈
  sannolikheten för ett gott år (s. 123). G och frönas dödlighet D
  samevolverar (s. 128).
- **Venable & Brown 1988:**
  - Riskspridning evolverar bara mot global variation över tid (s. 367).
  - Dvala lönar sig bara där den väntade skörden är mindre än fröets
    överlevnad i marken (s. 373).
  - Dvala, spridning och fröstorlek ersätter varandra delvis (s. 368,
    fig. 2–4). Flera fläckar ger mer spridning, och kortare
    spridningsradie ger mer dvala och större frön (fig. 5 och 7).
- **Rees 1994, för perenner:**
  - Riskspridningen mellan år är svag. Med varierande etablering stiger
    den bästa groningsandelen från 0,27 vid ett års livslängd till 0,91
    vid fem år (fig. 3, s. 54).
  - Frön som känner av en upptagen plats och väntar ger G = 1 på lediga
    platser, mot 0,1 utan den avkänningen (100 års livslängd, s. 54–55).
  - Empiriskt har 77 % av annuellerna och 47 % av perennerna i
    Sheffieldfloran en persistent fröbank (s. 61).
- **Gremer m.fl. 2016:** groningsandelen mellan år var 0,09–0,69 för tolv
  ökenannueller (tabell 1, s. 1210). Fröbankens överlevnad står i
  bilagan, som vi inte har.
- **Thompson m.fl. 1993:**
  - Kompakta frön under 3 mg är alltid persistenta (≥ 5 år), och för
    platta eller avlånga frön avgör formen. Gränsen är satt på ögat ur
    fig. 1 (s. 237–238).
  - Nedgrävningen skyddar mot predation (s. 240).
  - Formindexet mättes utan pappus (s. 237).
- **Saatkamp m.fl. 2009:** efter 2,5 år nedgrävda dog 3,5–100 % av
  fröna, beroende på art (38 åkerogräs, s. 718, fig. 2, bilagan).
  Dödligheten hade inget samband med livslängdsindex ur jordprover
  (R² = 0,02) eller med fröproduktionen (R² = 0,01). Index ska alltså
  inte användas för dödligheten.

**Vad det betyder här.** Modellens plantor är perenna, och världen saknar
mellanårsvariation utöver vädret i klimatets medel. Riskspridning mellan år
(Cohen) har därför lite att verka på. Det som har verkan är att vänta på en
lucka (Rees), och den mekanismen finns i källorna: dvala som framkallas
under bladverk (Rathcke & Lacey s. 183). Det knyter an till
`ESTABLISH_CROWD`, protesen för etableringens trängsel. Den får inte tas
bort på vägen, utan avvecklas i sin ordning (CLAUDE.md; 10.12).

**Alternativ:**
- **(D1) Fröbanken som kohorter per cell.**
  - Ett paket per moder och fröfall bär moderns gener, frönas antal och
    massa, cellen och sin groningsstatus.
  - Dödligheten i banken följer fröets massa och form: vingandelen (det
    ärftliga `apparatus`) står för formen, efter Thompson. Vingade frön
    lever då kortare i banken, och Venable & Browns utbyte mellan
    spridning och dvala kan uppstå av sig självt.
  - Dödlighetens nivå ur Saatkamps tal per art (bilagan, ska läsas ut).
  - Groningen enligt del 3.
- **(D2) Ingen fröbank,** som i dag.
- **(D3) En fröbank med bara massa och utan gener.** Avvisas: arvet går
  förlorat.

#### Hur delarna hänger ihop med P8 steg 4

Sållningen mot `p_max` (0490) bygger på att ett frö som inte etablerar sig
dör. Med D1 är det inte sant, så sållningen kan inte byggas som den står.
Det som håller med båda är alternativ (b) för förnans plats: paket per
moder som landar enligt spridningskärnan. Med D1 blir paketen bankens
kohorter. Antalet paket blir mödrar gånger fröfall, inte frön: med ett
blomningsfönster några veckor om året handlar det om hundratusentals per
år mot dagens omkring hundra miljoner frön.

#### Det som inte görs

- **En fast kalender** som IBC-grass: frön vecka 16–21, två fasta
  etableringsfönster, fröbank högst ett år (May m.fl. 2009, uppgiften ur
  litteratursökningen 7 december; inte läst i original, ingen åtkomst).
  Det vore en heuristik.
- **Reproduktionen som en fast andel av produktionen,** som LPJ-GUESS med
  10 % av NPP utan frön (Smith m.fl. 2014, bilaga B, s. 2047–2050). Den
  ger ingen fenologi.

#### Luckor

- Jordens kurva är vald för att stämma med hinkens och ytskiktets tal
  (del 3). Jorden är densamma överallt (bokens kapitel 15); en jordart
  per plats skulle ge kurvan per plats.
- Mognadstiden i graddygn (del 2).

#### Arraydesignen: tre takter utan loopar över frön — *Förslag* (7 december)

Användaren 7 december: fenologin ska byggas som snabba arrayer utan
Python-loopar. Arbetet delas efter takt:

| takt | vad som räknas | storlek |
|---|---|---|
| timme (världen) | löpande cellsummor i markpassets numbakärna: hur våt och varm ytan varit | 2–3 arrayer per cell |
| vecka (floran) | plantornas fas och fröbankens paket, som numpy-svep eller numbakärna | per planta, per paket |
| händelse | etableringen av grodda frön, som i dag | omkring 1–2 tusen per vecka |

**Jorden** står i geologin 7.11: `jord_id` per cell, tabellen `JORDAR` och
uppslagstabellen från D till Ψ.

**Groningen utan enskilda frön.** Bradfords progress för frö g är
`θ_g = Σ (Ψ_t − Ψb_g − δ_t)(T_t − Tb) Δt` över de timmar ytan är våt och
varm (ekv. 9). Den är linjär i fröets tröskel:

```
θ_g = A − C − Ψb_g · B
A = Σ Ψ_t (T_t − Tb) Δt      B = Σ (T_t − Tb) Δt      C = Σ δ_t (T_t − Tb) Δt
```

Fröet har grott när `Ψb_g ≤ (A − C − θHT)/B`. Med `Ψb ~ N(Ψb50, σ)` är
andelen som grott

```
F = Φ( ((A − C − θHT)/B − Ψb50) / σ )
```

Ett paket bär alltså tre tal i stället för ett tröskelvärde per frö.
- **När B växer** går `F` mot `Φ((Ψ̄ − δ̄ − Ψb50)/σ)`, där Ψ̄ är medlet
  över de våta timmarna. Det är Bradfords slutandel: frön med `Ψb > Ψ` gror
  aldrig.
- **Fröna framskrider som summan av de våta perioderna**, vilket Bradford
  också anger för frön som torkar och väts om (s. 256).
- **Felet.** Formen är exakt när ytan är våt för alla frön eller torr för
  alla. Annars räknas negativ progress för frön vars tröskel ligger över
  Ψ, där den verkliga progressen är noll.
  - *Falsifierat i 0495:* ytan dröjer i bandet −1,5 till −0,5 MPa i
    45–60 timmar per sommarvecka, inte ett dygn. Groningen byggs därför
    med cellsummor för ett rutnät av trösklar (mätningen J2 nedan).
  - Det mäts mot en referensväg som följer enskilda frön. Den vägen äger
    semantiken, enligt projektets mönster med två vägar.

**Fröbanken och groningen (F2 och G1)** är byggda i 0501 och står i
avsnitt 4.1: täta arrayer [cell, kull, S], cellsummor för ett rutnät av
trösklar, sammanslagningen efter massa (regel D) och groningens tal.

**Fröfallet och spridningen (F1)** är byggt i 0498 och står i avsnitt 4.
K ändrar hur syskonens öden hänger ihop: spridningen av risken (Venable &
Brown), syskonkonkurrensen och vilka celler en moders frön väntar i. När
blomningen (B1) samlar fröfallet prövas K_max = 4 igen.

**Blomningen och mognaden (B1)** är byggda i 0505 och står i avsnitt 4.2,
med Wilczeks fototermiska klocka (A4).

**Kostnad, uppskattad före mätning:**
- **Spridningen:** i dag omkring 2 miljoner frön per vecka året runt, 55 %
  av florans tick (0488). Med ett fröfall om året (B1) högst omkring
  260 000 mödrar per år; K_max avgör antalet paket.
- **Fröbanken:** täta arrayer som växer med cellerna, inte med fröna (se
  ovan).
- **Världen:** några additioner per cell och timme i en kärna som redan
  går över cellerna.

**Beslut före bygget av F1–B1:**
1. ~~**Tb**~~: *beslutat 7 december:* gemensamt för världen. Ärftligt Tb
   kan läggas till senare med ett rutnät över Tb.
2. ~~**K och plantornas plats**~~: *byggt i 0498.* K_max = 4; plantan står
   slumpvis i paketets cell.
3. ~~**Fröbankens dödlighet**~~: *beslutat 7 december.* Formen ur
   vingandelen och massan, nivån ur Saatkamp; S = 5.
4. ~~**k för dvalan under bladverk**~~: *beslutat 7 december:* G1 byggs
   med k = 0. Dvalan under bladverk blir ett eget steg när en kvantitativ
   källa är läst.
5. **Jordarten:** dagens tal eller talen ur kurvan, och vilka jordarter
   tabellen ska ha.
6. ~~**Blomningens signal**~~: *byggt i 0505* (avsnitt 4.2). Användaren
   valde A4, Wilczeks fototermiska klocka med ärftlig känslighet för
   dagslängden.
7. ~~**Kullarna före B1**~~: *beslutat 7 december:* månadsklasser första
   året och årsklasser därefter, 12 + 3 kullar. När blomningen samlar
   fröfallet kan klasserna glesas.
8. ~~**Groningens tal**~~: *byggt i 0501.* Ψb50 ärftligt; talen i
   avsnitt 4.1.
9. **Blomningens signal där vintern inte styr, och kostnaden för fel tid**
   (del 5, 8 december): (a) V0, V1 vattnet släpper utslagningen, eller V2
   avtagande dagslängd; (b) K1 falsk start, K2 svamp i fröbanken, eller
   ingen kostnad. Tas när mätningen efter steg 3 i 10.12 finns.
10. ~~**Rötterna i djup och bredd**~~: *beslutat 8 december* (10.12,
    "Modellen"): lagren, rotdjupet ur höjden med djupväxt, profilen ur
    Gale & Grigal och transpirationen per lager efter Feddes. Byggt i
    0511–0516. Medelfältet för vattnet ströks (10e, 8 december).
11. **Rotareans form ur källorna** (10.12 punkt 6): utreds. Förslaget
    läggs fram innan något byggs.
12. **Rotmassans roll för vattnet** (10.12 punkt 7): ED2:s tillgång
    tillsammans med Feddes utreds. Förslaget läggs fram innan något byggs.

#### Mätning J2: ytans vattenpotential över året — *Mätt i 0495* (7 december)

**Metod.** Sonden `runs/p13-j2/sond.py` lindar `World.hydro_pass` och läser
efter varje pass ytans underskott D, markvattnet och temperaturen per
landcell.
- Ψ räknas med `jordar.GILAT`: `ytans_psi_mpa` och `rotzonens_psi_mpa`.
- Scenariot är `oppen6-256-utan-fauna` med timtick, som scenarierna med
  fauna, frö 1, fem år. Det första året räknas inte, eftersom marken
  startar full.
- Vid 45° N och 8,5° O är regionen hav. Mätningen vid 45° har därför
  30°-regionens terräng och klimatet vid 45°: de tre klimatkonstanterna
  räknas om efter uppstart, och ET₀, dagslängden och PAR läser latituden
  varje tick.

**Timmar per vecka i varje Ψ-intervall,** medel över landcellerna. Månad 0
är månaden efter vårdagjämningen.

| månad | 30°: T °C | 30°: < −1,5 | 30°: −1,5…−0,5 | 30°: > −0,5 | 45°: T °C | 45°: < −1,5 | 45°: −1,5…−0,5 | 45°: > −0,5 |
|---|---|---|---|---|---|---|---|---|
| 0 | 18,9 | 82 | 51 | 34 | 8,5 | 21 | 45 | 102 |
| 2 | 26,7 | 83 | 48 | 37 | 19,8 | 78 | 51 | 40 |
| 4 | 28,5 | 64 | 52 | 52 | 23,3 | 52 | 49 | 67 |
| 6 | 22,6 | 51 | 59 | 58 | 15,7 | 16 | 35 | 118 |
| 8 | 14,8 | 1 | 7 | 161 | 4,4 | 0 | 0 | 168 |
| 10 | 13,0 | 7 | 41 | 120 | 0,8 | 0 | 0 | 168 |

**Vad mätningen visar:**
- **Årstiden kommer ur mekanismen.**
  - Vid 30° är ytan våt (över −0,5 MPa) större delen av veckan i månad
    7–11, alltså hösten och vintern med 13–18 °C. På sommaren är den torr
    halva tiden. Det är ett medelhavsmönster.
  - Vid 45° är ytan våt hela vintern, men då är det för kallt: med
    Tb = 5 °C är värmesumman nära noll i månad 8–11. Fönstren där ytan är
    både våt och varm ligger på våren (månad 0–1) och hösten (6–7).
  - Inget av detta är inlagt. Det följer av regnet, ET₀ och ytskiktet.
- **Ytan dröjer i bandet −1,5 till −0,5 MPa** i 45–60 timmar per vecka
  under våren och sommaren. Det motsäger antagandet i arraydesignen, att
  ytan passerar bandet på ungefär ett dygn.
  - Regnet kommer två till tre timmar per vecka, alltså var tredje dag.
  - Uttorkningen efter ett regn passerar bandet på omkring 1,4 dygn. FAO:s
    steg 2 är linjärt i D, så närmandet mot TEW går exponentiellt, med en
    tidskonstant på omkring två dygn vid sommarens ET₀ och en fjärdedel
    bladtäckning (räknat ur FAO:s ekvationer, inte mätt).
  - Den slutna formen för groningen räknar fel just i bandet, och där
    ligger en tredjedel av sommarveckan. Den håller alltså inte som den
    står (se revideringen nedan).
- **Regnet är detsamma vid båda latituderna,** 6–14 mm och 2–3 regntimmar
  per vecka, med topp i månad 3–4. Bara temperaturen, ET₀ och dagslängden
  följer latituden. Det hör till det väntande beslutet om nederbördens
  årsmängd per plats (TODO.md 4).
- **Under tätt bladverk är ytan alltid våt.** Med en täckning över 0,8 är
  ytan över −0,1 MPa 142–168 av veckans 168 timmar året runt. Det beror på att
  bara den bara marken avdunstar ur ytskiktet; rötterna tar sitt vatten ur
  rotzonen och rör inte ytskiktet. Det gäller 1–2 % av cellerna. Inför
  dvalan under bladverk är det värt att veta: där är ytan alltid våt.
- **Rotzonen** når −1,3 till −1,5 MPa på sommaren vid 30° (median av
  veckans minimum), alltså nära vissningsgränsen. Vid 45° når den högst
  −1,0 MPa.
- **Dagslängden** är 10,2–13,8 timmar vid 30° och 8,8–15,3 vid 45°.

**Revidering av groningen i arraydesignen (förslag).** De tre talen per
paket räcker inte, eftersom ytan dröjer i bandet. Rätt mekanism är
cellsummor för ett rutnät av trösklar:
- **Cellen** håller `S0_k = Σ (T − Tb)·1[Ψ > ψ_k]·Δt` och
  `S1_k = Σ Ψ·(T − Tb)·1[Ψ > ψ_k]·Δt` för K trösklar ψ_k mellan 0 och
  −1,6 MPa, till exempel K = 8 med 0,2 MPa mellan.
- **Ett frö med tröskeln ψ_k** har då progressen exakt:
  `θ_k = S1_k − ψ_k · S0_k`.
- **Mellan trösklarna** interpoleras θ linjärt. Gränströskeln Ψb\* där
  `θ(Ψb*) = θHT` ger andelen som grott, `Φ((Ψb* − Ψb50)/σ)`. Felet beror då
  bara på rutnätets täthet, inte på hur länge ytan dröjer i bandet.
- **Dvalan** förskjuter fröets tröskel med δ. Det blir en förskjutning av
  rutnätet per vecka: paketet tar veckans tillskott vid `ψ_k + δ` genom
  interpolation.
- **Varje paket** bär då K ackumulerade θ_k, 64 byte vid K = 8, i stället
  för tre tal.
- **Cellsummorna** blir 2K arrayer per cell med ett gemensamt Tb, och
  fler med ett ärftligt.

Den första versionen av G1 byggs så, och den slutna formen förs inte
vidare.

#### Del 5. Blomningens signal där vintern inte styr, och vad väntan kostar — *Förslag* (8 december)

**Varför.** Med Wilczeks klocka (4.2) saknar fröfallet säsong vid 30°: 6–11 %
av fröna faller varje månad. Klockan går också på vintern, eftersom
temperaturen sällan faller under 3 °C, och med årets summa på omkring
3 500 graddygn hinner plantan flera varv. Groningen har ändå en säsong,
eftersom fröbanken väntar in vattnet. Det kostar alltså nästan ingenting
att fälla frön vid fel tid, och urvalet på blomningens tid är svagt
(tröskelns median 894 → 806 på 40 år). Källorna, 21 stycken, står i
`refs/README.md` avsnitt 19.

**Vad källorna säger om blomningen:**
- **Flera cykler per år är vanligt i fuktig tropik.** Av 254 träd vid
  La Selva (10° N) blommar 55 % flera gånger om året, 29 % en gång, 7 %
  kontinuerligt och 9 % med flera års mellanrum (Newstrom m.fl. 1994,
  s. 152, fig. 9). Även där finns säsongsdrag. Vintern synkroniserar den
  tempererade zonen till en cykel per år (s. 143).
- **I säsongstorr tropik släpper vattnet blomningen.** Knoppen anläggs
  under växtsäsongen och vilar i månader (Reich & Borchert 1984 s. 65).
  Den slår ut när trädet återfuktas efter vattenstress, genom lövfällning
  eller regn (Borchert 1983 s. 81). Blomningen föregås av att stammens
  vattenpotential stiger till över −0,2 MPa, inom 48 timmar efter regn
  (Borchert 1994 s. 1444, 1446). 30 mm regn gav blomning inom 6 dygn i
  torrområdets kanter men inte i dess torra centrum (s. 1443). Ett träd
  som aldrig fick vattenstress blommade aldrig (Reich & Borchert 1984
  s. 66).
- **Trädets eget vattenförråd avgör när.** Lättvedsträd med stort
  vattenförråd i stammen blommar mitt i torrtiden, utan regn. Hårdvedsträd
  når −3,9 MPa och blommar först vid regnet (Borchert 1994, tabell 2,
  s. 1440).
- **Avtagande dagslängd inducerar en minoritet.** 30 minuter eller mindre
  räcker (Rivera & Borchert 2001 s. 1). Det gäller 16 % av 130 trädarter
  i Mexiko, 12 % av 113 i Guanacaste och 1 % på Barro Colorado (s. 18),
  och örter som annars dör i torrtiden (s. 15). Den kritiska dagslängden
  varierar mellan arter och ligger i subtropiken något över 12 timmar
  (s. 16). Det minsta beloppet är inte mätt (Borchert m.fl. 2005 s. 2).
- **Instrålningen** ovan atmosfären är föreslagen som signal (Calle m.fl.
  2010), men stödet är korrelationer. Den verkliga instrålningen förklarar
  *varför* träden blommar i den soligaste tiden när vattnet räcker
  (van Schaik m.fl. 1993 s. 366; Wright & van Schaik 1994), inte *vad*
  som utlöser blomningen.
- **Synkron massblomning** kräver en gemensam, sällsynt signal: en torka
  under 40 mm på 30 dygn (Sakai m.fl. 2006 s. 1135), eller ett fall i
  nattens minimum på omkring 2 °C i minst tre nätter (Ashton m.fl. 1988
  s. 64). Ett förråd med tröskel och utarmning styr storleken och
  känsligheten, inte tidpunkten (Sakai s. 1138; Kelly & Sork 2002 s. 431).
  Fördelen kräver en skalfördel, alltså vindpollinering eller fröätare
  (Kelly & Sork s. 432). Modellen har ingetdera.
- **Flykten från torkan** hos en ettårig ört i medelhavsklimat sker genom
  selektion på blomningens tid, inte genom plasticitet: omkring ett dygn
  tidigare efter fem torra år (Franks 2011, tabell 1 och fig. 1, s. 252).

**Vad källorna säger om väntan och fel tid:**
- **Groningen synkroniseras av fröet, inte av blomningen.** På Barro
  Colorado har 75 % av arterna sin mediangroning inom regntidens tre
  första månader (Garwood 1983 s. 159), oavsett när fröna föll. Väntan
  krymper ju närmare regntiden fröet faller (tabell 6, s. 172). Det är
  samma mönster som modellen ger.
- **Falsk start** är motivet för dvalan: ett frö som gror på ett ensamt
  regn dör av torkan efteråt (Garwood s. 175). Det är inte mätt. Ett
  exempel: av *Posoqueria*-frön sådda i september grodde 46 %, och ingen
  blev planta (s. 169).
- **Död i marken:** 30–67 % överlevde fem månader i fuktig tropisk mark
  utan leddjur, alltså omkring 0,80–0,93 per månad om risken är konstant
  (Gallery m.fl. 2007 s. 585; omräkningen är min). Svampen tar en stor del
  (fungicid +40–45 %, s. 582). Att svampen följer markens fukt och värme
  är en hypotes (Dalling m.fl. 2011 s. 93).
- **Predation** tar 10–90 % före spridningen (Janzen 1971 s. 468), och
  gnagare tar 45 % mot evertebraternas 24 % efter den (Hulme 1998
  s. 37). Ingen källa ger tal per tid eller per årstid.
- **Groddplantornas torkdöd** skiljer 0–100 % mellan 48 arter per
  torrtid och förklarar deras utbredning (Engelbrecht m.fl. 2007 s. 81).
  Inget tal per dygn, och inget för nygrodda plantor.

**Läget i modellen för en vattensignal.** Rotzonens vattenpotential finns
redan ur hinken (`jordar.VanGenuchten.rotzonens_psi_mpa`).
Mätt över tio år i `oppen6-256-utan-fauna`, frö 1 (`runs/p13-b2/`):
medianen per månad efter vårdagjämningen, år 5–10:

| månad | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ψ_rot, MPa | −1,33 | −1,38 | −1,40 | −1,47 | −1,46 | −1,47 | −1,48 | −1,28 | −1,04 | −0,84 | −0,92 | −1,19 |
| andel över −0,2 MPa | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 % | 5 % | 6 % | 1 % |

- **Rotzonen har en säsong.** Den är som torrast fyra till sju månader
  efter vårdagjämningen och som fuktigast efter nio. Groningen toppar
  fem till åtta månader efter vårdagjämningen (4.2).
- **Men den når nästan aldrig mättnad.** Floran håller hinken nära
  vissningsgränsen, −1,5 MPa, större delen av året. Högst 6 % av
  landcellerna kommer över −0,2 MPa i någon månad. De två första åren,
  innan floran tömt startens fulla hink, låg 29–67 % av cellerna över.
- **Borcherts −0,2 MPa gäller stammen, inte marken.** Djuprotade träd med
  vattenförråd i veden når mättnad efter regn när ytjorden fortfarande är
  torr. Modellen har varken stammens förråd eller rötternas djup per planta.

*Efter rötternas modell (0511–0516):* Ψ per planta över dess egna lager
når −0,2 MPa i 36 % av plantdygnen, säsongsbundet (mätningen i 10.12,
0517). Hinkens tabell ovan gäller koden före 0511.

**Alternativ för blomningen (beslut 9a):**
- **(V0) Ingenting nytt.** A4 står kvar. Säsongen måste då komma ur en
  kostnad för fel tid (9b).
- **(V1) Vattnet släpper utslagningen.** A4:s tröskel blir *induktionen*,
  alltså en anlagd knopp. Utslagningen kräver därefter att rotzonen varit
  under en ärftlig stressgräns och sedan stigit över −0,2 MPa (Borchert
  1994). En ärftlig vikt avgör om utslagningen kräver stress, så att både
  lättved (ingen) och hårdved (kräver) ryms. Har starkast stöd, men
  rotzonen når nästan aldrig −0,2 MPa (mätningen ovan), så med Borcherts
  tal skulle nästan ingen planta blomma. En ärftlig släppgräns, eller en
  höjning från årets lägsta, saknar källa. Saknar också: dos–respons och
  belägg för örter.
- **(V2) Avtagande dagslängd inducerar.** En ärftlig kritisk dagslängd, och
  induktionen sker när dagen kortas förbi den (Rivera & Borchert 2001). En
  minoritet av arterna, och örter. Ryms delvis redan i A4 med D_SD > 1,
  men som takt, inte som passage.
- **Inte:** instrålningen som signal (bara korrelationer), och massblomning
  (kräver fröätare eller vindpollinering).

**Alternativ för kostnaden (beslut 9b):**
- **(K1) Falsk start.** Groddplantan har sina rötter i ytskiktet tills
  roten nått rotzonen, och dör om ytskiktet torkar ut förbi en gräns
  innan dess. Mekanismen har stöd (Garwood, Engelbrecht). *Talen är
  lästa i 0509* (10.12): rotens djupväxt 3–6 mm/dygn och uthålligheten
  6–14 dygn för små frön. K1 följer av rotmodellen i 10.12 (beslut 10,
  steg 3).
- **(K2) Svamp i fröbanken** som följer markens fukt och värme. Ett tal
  från en plats och säsong (Gallery), riktningen är en hypotes (Dalling).
  Vid 30° straffar den väntan under den fuktiga vintern, inte under
  sommaren, och ger troligen liten kostnad för fel tid.
- **Inte:** en fast predation per månad. Predation kräver en konsument,
  alltså fauna som äter frön.

**Beslut 9 omarbetat för många världar (8 december).** Efter mätningen
(0517) påpekade användaren att modellen ska fungera för många världar på
olika delar av klotet. Förslaget blev:
- **9a:** Wilczeks klocka plus en ärftlig vattengrind, inte V1 i stället
  för klockan.
  - Klockans tröskel blir induktionen överallt.
  - Utslagningen grindas av vattnet i den grad en ärftlig vikt säger. Med
    vikt 0 blir det som i dag. Med vikt 1 krävs att Ψ legat under en
    ärftlig stressgräns och sedan stiger över −0,2 MPa (Borchert 1994).
  - Grundarna sprids kring 0, och urvalet avgör i varje värld.
  - Stressgränsen kan bara ligga mellan −1,5 och −0,2 MPa, eftersom
    lagren inte bokför vatten under vissningsgränsen.
- **9b:** K1, den falska starten, är redan byggd (0515) och gäller överallt.
- **9c:** plantans Ψ, det fuktigaste rotlagret eller rotandelsvägt,
  avgörs efter en kort källsökning (Améglio m.fl. 1999, Donovan m.fl.
  2001).
- **9d:** klimatet följer världens plats (geologin 3). Det är en
  förutsättning för att vattengrinden ska kunna bedömas. *Byggt* 0522–0524
  (geologin 3.1), och Ψ per planta är mätt på fyra platser (0525, ovan).
- **9e:** kortdagsväxter (en ärftlig riktning i dagslängdens svar) och
  vernaliseringen för kalla världar. Båda kräver källor och blir senare
  steg.
- **9f:** B2 prövas vid tre eller fyra placeringar: tempererat,
  medelhavsklimat, säsongstorr tropik och fuktig tropik. Blomningens
  säsong ska uppstå olika ur samma mekanism.

*Beslutat (användaren 8 december):* 9d görs först, som en ny
utvecklingscykel, med några korta körningar utan fauna och befintlig kod
innan något mer byggs. 9a–9c och 9e–9f väntar.

**Efter P14 (9 december, 0527).** 9d är byggt (0522–0524), och de fyra
platserna i 0525 saknade den blandade säsongen (tabellen i 10.12).
- *9a, beslutat (användaren 10 december, 0558), byggt i 0559 (4.2):* förslaget från 8
  december. Wilczeks klocka ger induktionen, och en ärftlig vattengrind
  avgör utslagningen.
  - Med vikten 0 slår knoppen ut när klockan når tröskeln, som i dag.
  - Med vikten 1 krävs att plantans Ψ_p (9c) legat under en ärftlig
    torrgräns S, mellan −1,5 och −0,2 MPa, och sedan stigit över
    −0,2 MPa (Borchert 1994).
  - Grundarnas vikt dras kring 0.

  Underlaget är mätningarna i 0528 och 0548. Bygget är B2.
- *9f, beslutat (användaren 9 december):* platserna fördelas om så att de
  representerar olika klimattyper. Det blir fem platser på frö 1:s planet:
  fuktig tropik, säsongstorr tropik eller monsun, medelhavsklimat,
  tempererat havsnära och stäpp (oppen6). Klimattypen kontrolleras med
  Köppens ordning innan platserna låses.
- *9c, omprövat och beslutat (användaren 10 december, 0532): gryningens
  jämvikt.* Plantans Ψ är det värde där inflödet från de fuktiga lagren tar
  ut utflödet till de torra vid noll transpiration:

      Φ(Ψ_p) = Σ g_k Φ(Ψ_k) / Σ g_k,   g_k = 2π L_k / ln(r_s,k / r_r)

  - Φ är matriskflödespotentialen ur van Genuchten–Mualem, och den växer
    monotont. Ψ_p fås alltså genom att Φ inverteras, utan iteration.
  - L_k är plantans rotlängd i lagret, och r_s,k kommer ur cellens samlade
    rotlängd. Båda finns i beslut 12 (a).
  - Det torra lagret väger nästan ingenting, eftersom Φ faller med flera
    tiopotenser, men hela roten räknas med sin längd.
  - Ψ_p är vad Borchert mätte: kvistens Ψ före gryningen.
  - Härledningen är min egen, ur Sperrys Kirchhoffform (ekv. 10–11, A4)
    och Kennedys kontinuitetsvillkor (10.12 punkt 8). Ingen källa skriver
    den så.
  - Gravitationen och de osmotiska krafterna är utelämnade. (a) har ingen
    omfördelning mellan lagren, så Ψ_p är en signal och inte ett flöde.
  - Kräver (a). Sonden får måttet när (a) byggs, bredvid Ψ_utt och Ψ_max,
    som kontroll av bygget.

  Det ersatta beslutet:
- *9c, beslutat 9 december (0529), ersatt 10 december: Ψ_utt.* Plantans Ψ är det
  uttagsvägda medlet över lagren, `Σ f_k α_k Ψ_k / Σ f_k α_k`. Här är f_k
  rotandelen och α_k markpassets stressfaktor per lager. Där Σ f α = 0 tas
  det rotandelsvägda medlet. Mätningen i 0528 (10.12, "fem klimattyper")
  låg till grund: Ψ_utt följer det fuktigaste lagret i tid, medan ett rakt
  medel av Ψ domineras av den torra ytan. Ändras uttagets fördelning
  (beslut 12) följer vikterna med, och definitionen står kvar.
  Bakgrunden till beslutet:
- *9c, inriktning (användaren 9 december):* hela roten arbetar, så Ψ ska
  vara vägt efter rötterna och inte tas ur det fuktigaste lagret.
  - **Förslaget** är att vikten blir uttaget per lager, alltså Feddes
    `rotandel · α_k`. Lagren är parallella ledningar, och den torra jorden
    leder dåligt. Ett rakt rotvägt medel av Ψ skulle domineras av ett
    uttorkat lager med många rötter, fast vattnet kommer ur det fuktiga.
    Uttagsvikten hamnar mellan Ψ_max och Ψ_med.
  - När plantan inte transpirerar faller vikten tillbaka på `rotandel ·
    α_k`.
  - Resonemanget följer de hydrauliska modellerna för rotupptag. Ingen
    sådan källa är läst i fulltext.
  - Beslutet tas med mätningen nedan.
- **Mätningen före 9a och 9c:** Ψ per planta på de fem platserna med tre
  mått (Ψ_max, rotandelsvägt, uttagsvägt), tio år utan fauna, med sonden
  från 0525 (TODO avsnitt 0, tråd 1).

#### Ordning (TODO.md P13)

1. **J1 jordtabellen** (geologin 7.11): en enda jordart med dagens tal.
   Bitlik.
2. ~~**J2 mätning**~~: *mätt i 0495* (ovan). Ytan dröjer i bandet, och
   G1 får rutnätet av trösklar.
3. ~~**F1 paket per moder**~~: *byggt i 0498* (avsnitt 4), K_max = 4.
4. ~~**F2 och G1 tillsammans**~~: *byggt i 0501* (avsnitt 4.1), med
   sammanslagningen efter massa och S = 5.
5. ~~**B1 blomningen och mognaden**~~: *byggt i 0505* (avsnitt 4.2), med
   A4. Cohens tidpunkt som prov står i mätningen där.
6. **R rötterna** (10.12, beslutat 8 december): uttaget i markpassets
   takt, två lager, rotdjupet och profilen, medelfältet för vattnet och
   för näringen, och därefter mätningen av Ψ per planta.
7. **B2 blomningens signal och väntans kostnad** (del 5), efter beslut 9,
   som tas när R:s mätning finns.

J1 och J2 kräver inga beslut. F1–B1 kräver besluten ovan och är
dynamikändringar, var och en med en egen körning och ett uppmätt utfall.

## 11. Vad som inte görs

- **Artgränser.** Ettårig och flerårig, ört och träd, faller ut ur
  allokeringen och strukturandelen.
- **Livslängd som eget locus.** Följer av princip 4.
- **Livslängd över 240 månader.** Eken ryms inte i ett simuleringsfönster och
  finns inte som en parameter som aldrig verkar.
- **Separata förnafält per ursprung.** Förnan bär massviktad strukturandel;
  ett typfält vore en artgräns.
- **Parallellisering av tillväxtkärnan.** 0117, tillbakadragen: en procent
  långsammare på tolv kärnor.

---

## 12. Motsägelser i koden — *Mätt*

Upptäckta vid revisionen, inte rättade:

- **Etableringens trängsel är inte upptagets anspråk.** `flora_crowd` räknar
  `Σ min(1, m / B_K)` — definitionen före 0063 — medan anspråket är
  `SRA · rot · (1 − s) / B_K`. Docstringen i `_dispersal_system_flora` säger
  att det är samma storhet.
- **Apparaten blir kropp.** Förrådet är `massa · (1 − apparat)`, men
  groddplantan startar med fröets hela massa.
- **`sexual_mode`** multiplicerar allokeringen med `1 − u` och har ingen
  uppsida hos floran, som är asexuell.
- **Världsloggens `nutrient_in_flora`** räknar bara vävnaden; reserv och
  pooler, 56 % av florans näring, saknas (p201).

---

## 13. Mätpunkter

| mätpunkt | målvärde | status |
|---|---|---|
| näringsbalansen | drift < 1e-6 | håller, 4,6e-10 över 40 000 tick |
| numpy-väg mot kärna | ~1e-16 per element | håller |
| florans del av ticken vid ~250 000 plantor | — | kärnan 17,8 ms av 35,5 (p208) |
| traits med inre optimum | fler än noll | 2: frömassa, rotandel |
| strukturandelens lutning vid mättnad | 0 | **nej**, 0,57 → 0,68 på 500 mån |
| andel plantor nära vuxenmassan | väsentligt över noll | **nej**, 1,0 kg mot 23 |
| resurserna binder alla | ingen inert | ja: näring 0,63, ljus 0,17, vatten 0,20 |
| egenskaper skiljer mellan platser | skild fördelning mellan ytterkvintiler | **nej**, rotandel 0,632–0,639 |
| tvåtoppighet i vuxenmassa eller struktur | ja | **nej** |
| sådden nära jämvikten | inom 10 % | **nej**, 30 % över; 23 % svälter första ticken |
| fält utan läsare | inga | `growth_capacity`, `flood_tolerance` |
| växternas vatten som tillstånd | byggt | **nej**, beslutat |
