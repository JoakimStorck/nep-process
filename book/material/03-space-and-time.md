# 03 Rum och tid — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

Varje simulering måste hacka rum och tid i bitar. Läsaren ska förstå varför
cellen är tio meter och sexkantig, varför ticken är en timme men inte allt
räknas varje timme, varför ett resultat inte får bero på hur tiden hackas,
och vad som händer vid världens kant.

---

## 3.1 Cellen och skalan

**I allmänhet.**

- Ekologin skiljer på *korn* (minsta upplösta enhet) och *utsträckning*
  (hela studerade ytan); vilka mönster man ser beror på båda, och det finns
  ingen "rätt" skala för ett system. [allmän kunskap — källa behövs; förslag:
  Levin SA (1992), "The problem of pattern and scale in ecology", *Ecology*
  73: 1943–1967; Wiens JA (1989), "Spatial scaling in ecology", *Funct. Ecol.*
  3: 385–397.]
- Hexagonala rutnät har sex likvärdiga grannar på samma avstånd och saknar
  kvadratnätets skillnad mellan kant- och hörngrannar; de ger mindre
  riktningsberoende i diffusion och spridning. [allmän kunskap — källa
  behövs; förslag: Birch CPD, Oom SP, Beecham JA (2007), "Rectangular and hexagonal grids used for observation, experiment and
  simulation in ecology",
  *Ecol. Model.* 206: 347–359.] Axial- och kubkoordinater är standardsättet att
  räkna i hexnät. [allmän kunskap — källa behövs; förslag: Patel A,
  "Hexagonal Grids", *Red Blob Games* (webb, 2013).]
- Enhetskonsistens: en modell med två längdenheter (en för höjd, en för
  avstånd) kan inte ha lagbunden fysik, eftersom en lutning blir ett tal utan
  innebörd. Dimensionsanalys är det klassiska verktyget för att upptäcka
  sådant. [allmän kunskap — källa behövs; förslag: Barenblatt GI (1996),
  *Scaling, Self-Similarity, and Intermediate Asymptotics*, Cambridge UP.]

**I modellen.**

- **En cell är 100 m², en ar.** Längdenheten är 10 m; cellcentrum ligger
  10,746 m isär (`docs/varldens-skala.md` 1, *Beslutat*, *Byggt*;
  `phenotype.LENGTH_UNIT_M = 10`; `grid.py` `COL_SPACING = sqrt(2/sqrt(3))`).
  "Arean är det runda talet och centrumavståndet dess följd, eftersom arean är
  vad ekologin räknar med: biomassa, näring och ljus per cell."
- **En enhet för allt:** höjd, vattendjup och vågrätt avstånd delar
  längdenheten sedan 7011. "Projektet levde med [två längdskalor] tills höjden
  fick sin enhet — och upptäckte då att faunans fart låg tvåhundra gånger
  fel" (`README.md` 6).
- **Cellen är en sexhörning** (spetsiga hexagoner, udda rader förskjutna en
  halv cell, "odd-r"; axialkoordinater internt, `grid.py`). Grannskapet
  inom ett steg är 6 celler, inom två 18 (`README.md`, "Hexagongeometri").
  *Byggt.*
- **Fälten är cellvisa, djuren kontinuerliga.** Djurens plats är `x`, `y` i
  längdenheter, så rörelse under en cellbredd finns; floran, fälten och
  terrängens höjd är per cell (1). Sedan 0416–0417 har också plantan en
  plats i cellen: fröets landningspunkt, eller för en sådd planta en
  likformig punkt i cellens sexhörning ur id (`grid_karnor.plantans_plats`).
- **`Grid` är den enda platsen där geometrin finns** (`grid.py`, klassens
  docstring; `README.md` 6): `neighbor_idx` (n × 6), `cell_of`,
  `cells_within`. Ingen het loop utanför `Grid` använder rad eller kolumn.

**Förankring.** Skalan valdes i augusti ur tre oberoende mått i
`f4-start20`: florans biomassa per cell gav en cellsida på 2,6–26 m,
faunans täthet 4,1–18 m och faunans fart 1 250–6 250 m. De två första
överlappar; farten var avvikaren (rättad i 0219) (`docs/varldens-skala.md`
1.1, *Mätt*).

**Friheter.** "Skalan står sig, men cellen är nu grövre än djurens värld"
(1.1): sikten i ängen når under 10 m (0375), och ett djur förflyttar sig
6–22 m per dygn. Siktlinjen genom bladen och terrängens buckla räknas per
cell, så terrängen skymmer grövre än den verkliga. Cellstorleken behålls när
världarna växer; skalningen ska komma ur takter och partitionering
(`TODO.md` P8).

**Vägval.** Kvadratnät först, hexnät när `Grid`-abstraktionen var ren
(`README.md`, Fas 1).

> **Formler för referens.**
> ★ Centrumavståndet ur arean för en regelbunden hexagon:
> `d = √(2A / √3)`; med A = 100 m² blir d = 10,746 m.
> Antalet celler i en sexhörning med radien R: `3R(R + 1) + 1`
> (R = 36 ger 3 997, R = 147 ger 65 269).

---

## 3.2 Ticken och takterna

**I allmänhet.**

- Processer i ett ekosystem har tidsskalor från sekunder (vatten i en fåra,
  ett djurs steg) till sekel (jordbildning, skogens succession). Ett enda
  tidssteg måste antingen följa den snabbaste processen och slösa på de
  långsamma, eller hoppa över de snabbaste.
- *Operatorsplittring* räknar delprocesserna var för sig i följd under ett
  steg; felet av splittringen är av första ordningen (Lie–Trotter) eller
  andra (Strang). [allmän kunskap — källa behövs; förslag: Strang G (1968),
  "On the construction and comparison of difference schemes", *SIAM J. Numer.
  Anal.* 5: 506–517; McLachlan RI & Quispel GRW (2002), "Splitting
  methods", *Acta Numerica* 11: 341–434.]
- *Flertaktsmetoder* (multirate) ger varje delsystem sitt eget tidssteg.
  [allmän kunskap — källa behövs; förslag: Gear CW & Wells DR (1984),
  "Multirate linear multistep methods", *BIT* 24: 484–502.]
- En process som är mycket snabbare än steget kan lösas till *jämvikt*
  (kvasistationär approximation) i stället för att integreras; ett explicit
  schema skulle annars begränsas av CFL-villkoret till ungefär en cell per
  steg. [allmän kunskap — källa behövs; förslag: Courant, Friedrichs & Lewy
  1928; för stela system Hairer E & Wanner G (1996), *Solving Ordinary
  Differential Equations II*, Springer.] I hydrologin motsvaras det av
  avrinning längs ett förberäknat dräneringsnät (D8). [allmän kunskap —
  källa behövs; förslag: O'Callaghan JF & Mark DM (1984), "The extraction of
  drainage networks from digital elevation data", *Comput. Vis. Graph. Image
  Process.* 28: 323–344.]

**I modellen.**

- **Tidsenheten är månaden.** Allt som räknas i takter, loggintervall och
  `--world-every` räknas i månader (`docs/varldens-skala.md` 2). `t = 0` är
  vårdagjämningen.
- **Ticken är en timme:** `world.TIMME = DYGN / 24`, med
  `DYGN = 1/30,436875` månad (gregoriansk medelmånad), alltså 730,5 tick per
  månad (`world.py`; 0398). Scenarierna utan fauna har kvar dygnet.
- **Takterna** (`docs/varldens-skala.md` 2.3, *Beslutat* 4 december, ändrat 5
  december; *Byggt* 0377 och 0385):

  | takt | vad | var |
  |---|---|---|
  | tick (timme) | djurens rörelse, syn, beslut, möten, parning, rop, sömn, tarm | `Population.step` |
  | dygn | världen: temperatur, tillförsel, vatten, transport, urlakning, sediment, nedbrytning | `PopParams.takt_varld_dygn = 1`, `World.step(dt)` |
  | vecka | floran: inkomsten (ljus, vatten, upptag, andning) och tillväxten (allokering, spridning, död) | `flora_inkomst_takt_dygn = 7`, `flora_takt_dygn = 7` |
  | månad | geologiska förlopp (vittring, sediment, erosion när den byggs) | planerad; i dag går de med världen |

  En takt i dygn översätts till tick (`Population._takt_tick`): passet går
  var n:e tick med tidssteget n · dt, i början av sin period.
- **Ordningen i en tick** (`Population.step`): fördröjd insättning av
  grundarna → diandet → världen och floran i sina takter → kroppens klockor
  (ålder, avsvalning) → natten och sömnen → tarmens tömning → synen →
  besluten → budgetens mål → rörelsen → kroppen → möten och predation →
  dödsfall → födslar → laktation → invandring → mätningar → store och
  loggar.
- **Vattnet löses till jämvikt varje dygn** (`docs/geologin-och-vattnet.md`
  1, *Beslutat*): vatten i en fåra hinner korsa världen på en tick, och ett
  explicit grannflöde "skulle låta en flod behöva tio simulerade månader på
  att nå havet — en fördröjning som är numerik utan biologisk motsvarighet".
  Mätt vid 256²: explicit grannflöde 2,83 ms, routing över dräneringsnätet
  0,18 ms. Allt som bara beror på terrängen räknas en gång (flödesordningen,
  lutningen, sjöarna).
- **Kadensklasser** för världsfälten (`docs/varldens-skala.md` 4, *Byggt*):
  statiska (höjden, dräneringsnätet), glest dynamiska (förna, kadaver: en
  aktiv mängd, inaktiva celler exakt noll), tätt dynamiska (näring,
  markvatten), nätverksdynamiska (`discharge`, varje cell en gång i
  `flow_order`) och härledda vid läsning (vattenytan). "En tom cell ska vara
  billig, av samma skäl som en organism utan en kapacitet inte ska kosta
  något för den."

**Förankring.** Takterna följer processernas tidsskalor, inte en källa.
Kostnaden avgör också: florans veckotakt gav 2,2 gånger snabbare tick
(`docs/varldens-skala.md` 2.4).

**Friheter.** Att alla plantor räknas samma tick ger en topp i tiden (370 ms
mot medianens 25 ms i `oppen6-256`). Att sprida veckopasset över cellblock
(T5) är *Förslag*; att sprida det cell för cell valdes bort därför att
"grannceller i olika fas konkurrerar om samma näring vid olika tider" (2.3,
2.4).

**Vägval.**

- `dt = 0,02` månader stod i den första versionen, då i sekunder, och
  behölls när enheten blev månader: "en tick blev därmed 14,4 timmar av en
  slump" (2). Dygnsticken (0250) gav djuren ett dygn som tidsbudget;
  timticken (0398) gav dem sömn, tarmens fyllnad och flockens möten, som
  bara finns när ticken är kortare än dygnet.
- Kostnaden: timticken kostade 5,8 gånger mer per simulerat dygn
  (`runs/timtick/forval`, 119 → 695 ms med åtta processer samtidigt); efter
  prestandapatcharna 0399–0412 omkring 290 ms per dygn i `oppen6-256`
  (2.5).

> **Formler för referens.**
> Takten i tick: `n = round(dygn · DYGN / dt)`, minst 1; passets tidssteg
> `n · dt`.

---

## 3.3 Tidsstegsinvarians

**I allmänhet.**

- En diskretisering är *konsistent* och *konvergent* om lösningen närmar sig
  den kontinuerliga när tidssteget krymper. Ett resultat som ändras
  kvalitativt med tidssteget mäter numeriken, inte modellen. [allmän kunskap
  — källa behövs; förslag: LeVeque RJ (2007), *Finite Difference Methods for
  Ordinary and Partial Differential Equations*, SIAM.]
- En takt (per tidsenhet) blir en sannolikhet per steg genom
  `p = 1 − exp(−r · dt)`; att skriva sannolikheten direkt per steg gör
  utfallet beroende av steget. [allmän kunskap — källa behövs; förslag:
  Gillespie DT (1977), "Exact stochastic simulation of coupled chemical
  reactions", *J. Phys. Chem.* 81: 2340–2361, för takternas
  sannolikhetstolkning.]
- Brus i en stokastisk differentialekvation skalar med `√dt` (Wienerprocessen),
  inte med `dt`. [allmän kunskap — källa behövs; förslag: Kloeden PE &
  Platen E (1992), *Numerical Solution of Stochastic Differential Equations*,
  Springer.]
- Individbaserade modeller har ofta händelser som prövas i stegets
  ändpunkter (möten, parning); de blir beroende av steget om inte händelser
  längs banan räknas. [allmän kunskap — källa behövs.]

**I modellen.**

- **Regeln:** varje nytt pass prövas mot `dt` (`docs/varldens-skala.md` 7.2),
  och "kadensbyte utan prov" gör en körning ogiltig
  (`docs/scenariers-anatomi.md` 4).
- **Exemplet som formade regeln (0176):** betningen skalade som `dt²`,
  eftersom tiden räknades två gånger — i `dt` och i den yta djuret hunnit
  svepa. "Att halvera tidssteget tog tjugosju procent av intaget, att
  fjärdedela det femtiotre. Ett kadensbyte hade svultit populationen utan
  att någon mekanism ändrats" (KRONIKA 0176). Den nya formen
  `N = φB / (1 + hφB/dt)` skalar som `dt¹` och är algebraiskt identisk med
  den gamla vid `dt = 0,02`.
- **Det som redan räknas i tid** (2.3): riskdöden `1 − exp(−h · dt)`, värmen
  `exp(−K · dt / C)`, skadorna, riktningsbruset `√dt`, betets intag,
  avsvalningen och dräktigheten.
- **Det som räknades i tick och skrevs om** (0378–0384): pingschemat och
  dödräkningens minne i dygn (0378); flockens affinitet som tidskonstanter
  7,6 och 19 dygn (0379); kontaktropet som en takt med sannolikheten
  `1 − exp(−takt · Δt)` (0383).
- **Kvar i tick:** `flora_eq_max_ticks` (40 000), florans
  jämviktsdetektors hårda gräns: 110 år vid dygnstick, 4,6 år vid timtick
  (KRONIKA 0398).
- **Mätt: dygnstick mot timtick** (`runs/timtick`, `oppen6` frö 1–4, 150
  dygn, och `runs/timtick/forval`, `oppen6-256` frö 1–4, 365 dygn):
  - kroppen och intaget är tidsstegsoberoende: assimilationen per djur och
    dygn och födslarna per djur är desamma i den första mätningen;
  - rörelsen är det inte: med beslut varje timme lämnar färre djur
    regionen och paren håller ihop längre, och beståndet fördubblas;
  - "Skillnaden är upplösningen, inte ett fel i någon av tickarna."
- **Mätt: florans takt** (2.4, `f6-256` utan fauna, tre frön per takt, 150
  år): veckotakt mot dygnstakt gav produktionen −5,1 % och kvävet −9,8 %,
  utanför frönas spridning (0,9 % respektive 2,2 %); vattnet och
  egenskaperna inom den.

**Förankring.** Formerna `1 − exp(−r dt)` och `√dt` är standard.
Mätningarna ovan är modellens egna.

**Friheter.** Ett beslut per tick: "ett djur i p90 går hundra meter blint"
vid dygnstick (2.2); med timtick är steget omkring en meter (1.1).

**Vägval.** 0281:s kolförråd tillämpades som en andel per tick och gav ett
utfall som berodde på tidssteget; det committades inte i den formen
(`rapporter/2026-11-30-heuristik-granskning.md` 4) och byggdes om med takt
(0385). 0250 mättes som dynamikändring: "Utfallet är inte
tidsstegsinvariant", och parametrar i tick listades för rättelse.

> **Formler för referens.**
> ★ En takt r som sannolikhet per steg: `p = 1 − exp(−r · dt)`.
> Betningen (0176): `N = φ·B / (1 + h·φ·B/dt)`, φ dimensionslös andel per
> passage.

---

## 3.4 Randen: ett fönster mot en större värld

**I allmänhet.**

- Randvillkor är fysik: *periodiska* (det som går ut på ena sidan kommer in
  på den andra; standard i molekyldynamik), *reflekterande*, *absorberande*,
  och för fält *Dirichlet* (fast värde) eller *Neumann* (fast gradient, ofta
  noll flöde). [allmän kunskap — källa behövs; förslag: Allen MP &
  Tildesley DJ (1987), *Computer Simulation of Liquids*, Oxford UP.]
- Numeriska scheman lägger ofta en ring av *spökceller* (ghost cells, halo)
  utanför domänen som bär randvillkoret, så att det inre schemat inte
  behöver specialfall. [allmän kunskap — källa behövs; förslag: LeVeque
  2002.]
- Regionala klimatmodeller *nästlas* i en grövre global modell som ger
  randvillkoren (envägs eller tvåvägs). [allmän kunskap — källa behövs;
  förslag: Giorgi F (2019), "Thirty years of regional climate modeling:
  where are we and where are we going next?", *J. Geophys. Res. Atmos.* 124:
  5696–5723.]
- I rumslig ekologi ger kanten artefakter (kanteffekter): individer vid
  kanten har färre grannar, och en sluten kant blir en vägg.

**I modellen.**

- **Från torus till öppen region** (`docs/varldens-skala.md` 5). Torusen var
  "ett provisorium, men ett ärligt" (5.1). Mätningen 3 december visade att
  sömmen var en vattendelare: havsbassängen i mitten nådde aldrig sin kant,
  så världen blev en skål, och 0 havsceller låg på sömmen i tre frön
  (5.2). Torusen bar då en sluten massbalans, ett genflöde som gick runt i
  sig självt och ett hav som skalade med världen.
- **Spökringen** (5.3 punkt 1, *Byggt* 0323–0336): en ring randceller, en
  cell bred, som ligger i grannmatrisen men inte simuleras. "De heta passen
  förblir fria från masker, eftersom varje cell i regionen fortfarande har
  sex grannar."
- **Sexhörningen** (1b, *Byggt* 0339): sidorna följer gittrets tre
  radriktningar, så en spegling avbildar cell på cell; omkretsen per yta är
  7 % kortare än kvadratens.
- **Vad som händer vid randen, per storhet:**
  - vatten, urlakning och sediment går ut där terrängen faller utåt
    (mynningar, `docs/geologin-och-vattnet.md` 2.1);
  - näringens diffusion: nollgradient (Neumann), massan bevarad exakt;
  - frön och rotanspråk: speglas tillbaka;
  - djuren: utbyte med omlandets randband (kapitel 2.3).
- **Planeten utanför** (5.4, *Beslutat*): "Ett frö är en planet." Regionen är
  ett plant utsnitt i tangentplanet; avvikelsen är av storleksordningen
  (d/R)², omkring 10⁻⁴ för hundra kilometer. "Planeten beskrivs, den
  simuleras inte": höjden räknas där den behövs, och omlandet för
  avrinningen är 128 celler i full upplösning (`varld.terrang.omland`).

**Förankring.** Mätt med ett jämnt bestånd (5.3): med spegeln får randcellerna
0,998–1,002 frön per cell och moder mot 1,000 inne i regionen; tappade frön
hade gett 0,746. De sex hörnen får 0,92 i medel, eftersom 120°-hörn inte
sluter speglingarna. Invariantsviten godkänns med näringsdrift −4,6·10⁻¹².

**Friheter.** Omlandet är "statistiskt likt randbandet"; ingen biologi
utanför regionen. Ett grovt rutnät av regioner (one-way nesting) är
*Förslag* (6). Sjöandelen beror på regionens storlek (15 % vid radie 147,
30 % vid 591), eftersom planetens landskap har för många slutna sänkor
(`docs/scenariers-anatomi.md` 3).

**Vägval.** Användarens beslut 3 december: torusen bort nu, utan krav på
bitidentitet mot den (5.3, "Ordningen").

> **Formler för referens.**
> Lägesfelet av att lägga regionen i tangentplanet: av storleksordningen
> `(d/R)²`, R = 6 371 km.

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 3.1 | Hexcellen: arean 100 m², centrumavståndet, sex grannar, grannskap med radie 1 och 2 (6 och 18 celler), odd-r-layouten | schema | `grid.py`; `README.md` "Hexagongeometri" | måste ritas |
| 3.2 | Tre mått som valde skalan: intervallen för cellsidan ur biomassa, täthet och fart på en logaritmisk axel | diagram | `docs/varldens-skala.md` 1.1 | går att göra |
| 3.3 | Kadensdiagrammet: tidslinje över ett dygn och en vecka med tick, dygnspass och veckopass, och vad som räknas i varje | schema | 2.3 (takttabellen), `Population._step_world_and_flora` | måste ritas |
| 3.4 | Flödesschema över en tick (passordningen) | schema | `Population.step`, `World._step_passen` | måste ritas |
| 3.5 | Kostnaden per tick över en vecka i `oppen6-256`: platt fauna, toppen vid veckopasset | diagram | `--pass-timing`; `runs/takter/prof2.py`, `andel.py` | går att göra |
| 3.6 | Betningen dt² mot dt¹: intaget mot tidssteget, gammal och ny form | diagram | KRONIKA 0176 (tabellen) | går att göra |
| 3.7 | Dygnstick mot timtick: bestånd, invandrare, par kvar inom 50 m | diagram | `docs/varldens-skala.md` 2.3; `runs/timtick/forval` | går att göra |
| 3.8 | Sömmen som vattendelare: torusen utvecklad som gitter av innanhav | bild/schema | 5.2; `docs/bilden.md` 11.3 | går att göra |
| 3.9 | Spökringen och speglingen: regionen, randcellerna, en spegelbild över en sida och ett hörn | schema | 5.3 1b; `Grid._spegla_rc` | måste ritas |
| 3.10 | Frön per cell vid randen: spegel mot tappade frön | diagram | `runs/oppen-vatten/froprov_hex.py` | går att göra |

## Ännu inte i modellen

- Månadstakten för geologiska förlopp (erosion är inte byggd).
- Spridda veckopass (T5) och partitionering i stora världar (P8).
- Omlandets biologi, konton och grovregioner (`docs/varldens-skala.md` 6).
- Händelser längs banan i stället för i stegets ändpunkter (0250, nämnt som
  planerad rättelse).
- Rumsliga temperatursignaler på landskapets skala (3.2, *Förslag*).

## Källor i kapitlet

- Från `refs/`: inga direkt; terrängens statistik i kapitel 13
  (`perron-2008`, `amante-2009`).
- Saknas och behövs (allmän kunskap): Levin 1992; Wiens 1989; Birch m.fl.
  2007; Patel (Red Blob Games); Barenblatt 1996; Strang 1968; McLachlan &
  Quispel 2002; Gear & Wells 1984; Courant, Friedrichs & Lewy 1928; Hairer &
  Wanner 1996; O'Callaghan & Mark 1984; LeVeque 2002, 2007; Gillespie 1977;
  Kloeden & Platen 1992; Allen & Tildesley 1987; Giorgi 2019.


---

# Kapitel 3 (rum och tid) — källpass 6 december 2026

Kapitel: `book/chapters/03-space-and-time.tex` (203 rader, `\asof{0425}`).
Underlag: `book/material/03-space-and-time.md`, `docs/varldens-skala.md`
(1.1, 2, 2.2, 2.3 punkt 3, 2.4, 5.1–5.4, 6), `docs/geologin-och-vattnet.md`
(1, rad 24–29). Arbetsfiler: `k03/` (Crossref-svar i `cr/`, OpenAlex i
`oa/`, pdf i `pdf/`, text i `txt/`, OCR av Courant i `ocr/`, hämtlogg
`hamtlogg.tsv`, sammanfattningar i `txt/_abstracts.txt`).
Inget i projektet är ändrat utom nio nya pdf:er i `refs/inkommande/`
(`courant-1928.pdf` låg där redan när jag skulle spara, bitvis lik min
hämtning från GDZ; den är inte överskriven). Inga simuleringar eller
projektskript har körts.

Läsnivåer inom hakparentes: [läst i fulltext], [läst sammanfattningen],
[bara bibliografiskt belagd], [egen räkning], [andra hand],
[ej verifierat mot källan]. "Läst i fulltext" betyder att jag har texten
och har läst sammanfattningen, inledningen och de ställen som anges med
sida; ingen källa är läst från pärm till pärm, och det jag påstår om dem
är bara det som står på de angivna ställena.

Utfall i korthet. Av kapitlets 14 citerade källor gick 2 att läsa i
fulltext (`segel-1989`, `courant-1928`), 4 bara i sammanfattning
(`levin-1992`, `wiens-1989`, `gillespie-1977`, `giorgi-2019`), 2 böcker
bara genom innehållsförteckning och förord som förlaget eller författaren
lägger ut (`leveque-2002`, `leveque-2007`) och 6 inte alls (`birch-2007`,
`gear-1984`, `strang-1968`, `hairer-1996`, `kloeden-1992`, `allen-1987`).
14 nya poster: 7 lästa i fulltext, 4 i sammanfattning, 3 bara som post.

---

## 1. De redan citerade källorna, ställe för ställe

Kontroll av listan mot .tex-filen: de 14 nycklarna i uppdraget är exakt de
som citeras (rad 22, 29, 69, 71, 113, 121, 122, 158, 161, 163);
`leveque-2007` citeras två gånger (113, 158).

### levin-1992 — rad 20–22
Läsnivå nu: **sammanfattning** (Crossref och OpenAlex, likalydande).
Fulltexten: Wileys `pdfdirect` svarade 403; ingen annan fri plats enligt
OpenAlex och Semantic Scholar. Se lista 8.

- Rad 20–21, "Simon Levin argued … that no single scale is the right one
  for an ecosystem": **STÄMMER** mot sammanfattningen: "there is no single
  natural scale at which ecological phenomena should be studied; systems
  generally show characteristic variability on a range of spatial,
  temporal, and organizational scales" [läst sammanfattningen]. Källan
  säger "natural scale at which ecological phenomena should be studied";
  "for an ecosystem" är kapitlets ord.
- Rad 21–22, "a leaf, a stand and a watershed each tell a different
  story": **GÅR INTE ATT FINNA** i sammanfattningen; **EJ PRÖVAD** mot
  fulltexten. Sammanfattningen säger bara "Examples are given from the
  marine and terrestrial literatures". Trion blad–bestånd–avrinningsområde
  är alltså obelagd som Levins exempel.
- Rad 20, "an influential essay": titeln säger att det är "The Robert H.
  MacArthur Award Lecture" (ett föredrag i tryck, inte en essä i egentlig
  mening). Crossref räknar 5 514 citeringar 6 dec 2026 [Crossref-posten];
  "influential" står alltså att försvara med ett tal, men ordet är
  kapitlets.
- Förnamnet "Simon": Crossref ger "Simon A." — belagt.

### wiens-1989 — rad 18–22
Läsnivå nu: **sammanfattning** — med förbehåll: artikeln har ingen
sammanfattning, och det OpenAlex lämnar ut är artikelns första stycke,
avhugget mitt i en mening. Fulltext: stängd (JSTOR/Wiley), ingen fri kopia.

- Rad 18–19, korn och utsträckning (*grain*, *extent*): **EJ PRÖVAD**; det
  lästa stycket nämner inte orden. Begreppsparet är belagt på annat håll,
  se 2.1 (`dungan-2002` s. 627 och 629), där det tillskrivs Turner 1989,
  inte Wiens.
- Rad 20–22, att ingen enda skala är den rätta: det lästa stycket säger
  snarast det omvända i ordalydelsen — "To understand the drama, we must
  view it on the appropriate scale" — och att många ekologer "have behaved
  as if patterns and the processes that produce them are insensitive to
  differences in scale"; Kareiva och Andersen (1988) fann enligt stycket
  att hälften av nära 100 fältförsök gjorts på ytor om högst 1 m i diameter
  [läst sammanfattningen/första stycket]. Ingen motsägelse i sak, men
  "ingen enda rätt skala" är Levins formulering, inte belagd hos Wiens på
  den nivå jag läst.
- Sidorna 385–397 bekräftas av referenslistan i `dungan-2002` (s. 640)
  [läst i fulltext]; Crossref har bara första sidan.

### birch-2007 — rad 24–29
Läsnivå nu: **post**. Elsevier, stängd; ingen sammanfattning hos Crossref
eller OpenAlex, ingen fri kopia. **EJ PRÖVAD.** Stället är i stället prövat
mot `holland-2007` (ny, fulltext), se 2.2. Utfallet där:

- "four neighbours across its edges and four more across its corners":
  stämmer (von Neumann fyra, Moore åtta; Holland s. 1980).
- "all at the same distance": stämmer (en enda steglängd i sexkantsnätet;
  Holland s. 1981).
- "spreads faster along the axes than along the diagonals": **AVVIKER**
  när meningen läses ihop med den föregående. Med bara de fyra
  kantgrannarna når spridningen längst längs axlarna (en romb); med alla
  åtta, som kapitlet just beskrivit, når den längst längs diagonalerna (en
  kvadrat, diagonalsteget 1,41 mot 1) (Holland s. 1981). Se avvikelse 1.
- "come out rounder": stämmer relativt, men sexkantsnätet ger en
  sexhörning, inte en cirkel (Holland s. 1981, figur 4 s. 1983).

### gear-1984 — rad 67–69
Läsnivå nu: **post**. Springer, stängd; ingen sammanfattning. IDEALS
(Illinois, där en teknisk rapport kan finnas) svarade 403. **EJ PRÖVAD.**
Titeln "Multirate linear multistep methods" bär ordet men inget mer. Vad
flertaktsmetoder är har jag läst i `gunther-2016` (ny), se 2.3.

### strang-1968 — rad 67–69
Läsnivå nu: **post**. SIAM, stängd; OpenAlex "sammanfattning" är i själva
verket referenslistan och sidans navigering, alltså ingenting. **EJ
PRÖVAD.** Men meningen den hänger på — "give each subsystem a step of its
own and let them exchange results at agreed moments" — beskriver
flertaktsmetoder. Underlaget (3.2) håller isär de två: operatorsplittring
"räknar delprocesserna var för sig i följd under ett steg" (Strang), och
flertaktsmetoder "ger varje delsystem sitt eget tidssteg" (Gear & Wells).
Kapitlet har slagit ihop dem till en mening med båda hänvisningarna. Att
Strang 1968 handlar om splittring och inte om olika steg är [ej verifierat
mot källan]; det enda jag läst är att `leveque-2002` har avsnitten "17.1
Fractional-Step Methods" (s. 377) och "17.4 Strang Splitting" (s. 387) i
innehållsförteckningen. Se avvikelse 3.

### segel-1989 — rad 69–71
Läsnivå nu: **fulltext** (Zenodo, post 1059052, 32 sidor; sparad).

- "not to follow it in time at all but to solve directly for the state it
  would settle into": **STÄMMER** i sak. S. 446: metoden "deals with
  kinetics described by systems of ordinary differential equations
  wherein, after an initial fast transient, one (or more) of the dependent
  variables can be regarded as in steady state with respect to the
  instantaneous values of the other dependent variables" [läst i
  fulltext].
- "for a process much faster than anything that depends on it":
  **STÄMMER**. S. 450: "An essential feature of the QSSA is that the
  duration of the pre-steady-state period is much shorter than the
  characteristic time for substrate change. A necessary condition is thus
  t_C ≪ t_S" [läst i fulltext].
- Förbehåll: artikeln är en fallstudie i enzymkinetik (Michaelis–Menten)
  och en approximation i analysen av differentialekvationer, inte en
  numerisk metod för tidssteg. Kapitlets "Numerical analysts have two ways
  out" täcks inte av den; Segel och Slemrod skriver om "an approach to ODE
  systems with an initial fast transient" (sammanfattningen, s. 446).

### hairer-1996 — rad 69–71
Läsnivå nu: **post**. Bok, stängd. **EJ PRÖVAD.** Titeln ("Stiff and
Differential-Algebraic Problems") säger att boken handlar om styva system;
att den skulle stödja "lös direkt för jämviktsläget" är [ej verifierat mot
källan]. Styva lösare följer den snabba processen implicit med långa steg,
vilket är något annat än att inte följa den alls — men det är min
förkunskap, inte läst.

### courant-1928 — rad 69–71
Läsnivå nu: **fulltext** (Göttinger Digitalisierungszentrum, bildskanning,
44 sidor; läst genom OCR och s. 61–62 som bild; tysk originaltext).

- **AVVIKER.** Artikeln säger ingenting om att lösa en snabb process till
  jämvikt. Det den säger om tidssteg står på två ställen:
  - S. 33 (inledningen): vid begynnelsevärdesproblemet för hyperboliska
    ekvationer gäller "daß die Konvergenz allgemein nur dann vorhanden
    ist, wenn die Verhältnisse der Gittermaschen in verschiedenen
    Richtungen gewissen Ungleichungen genügen, die durch die Lage der
    Charakteristiken zum Gitter bestimmt werden" [läst i fulltext].
  - S. 61 (II § 2): med tidsmaskan h och rumsmaskan κh ligger
    differensekvationens beroendeområde inom eller utanför
    differentialekvationens "je nachdem ob κ < 1 oder κ > 1 ist", och
    "Läßt man im Falle κ < 1 die Maschenweite h gegen Null abnehmen, so
    kann die Lösung der Differenzengleichung im allgemeinen *nicht* gegen
    die Lösung der Differentialgleichung konvergieren" [läst i fulltext,
    sidan sedd som bild].
- Villkoret är alltså ett konvergensvillkor på förhållandet mellan rums-
  och tidsmaska (information får inte behöva gå mer än en maska per steg).
  Det är belägget för underlagets bisats "ett explicit schema skulle
  annars begränsas av CFL-villkoret till ungefär en cell per steg" och hör
  därmed hemma vid rad 86–89 (floden som skulle behöva tio månader), inte
  vid meningen om jämviktslösning. Se avvikelse 2.
- Posten: artikeln är på tyska; den engelska översättningen finns redan
  som `courant-1967` i `book-extra.bib` (läsnivå fulltext enligt
  `kallor.tsv`, men ingen pdf i `refs/`). Författarna står "in Göttingen"
  på s. 32.

### leveque-2007 — rad 110–113 och 154–158
Läsnivå nu: **post** (plus innehållsförteckning och förord, som
författaren lägger ut på faculty.washington.edu/rjl/fdmbook/; lästa, ligger
i `k03/pdf/leveque-2007-toc.pdf` och `-preface.pdf`, inte sparade i
`refs/`).

- Rad 110–111, "as the step shrinks the answers should converge": boken
  har avsnitten 2.8 Consistency (s. 19), 2.9 Convergence (s. 20), kapitel
  6 "Zero-Stability and Convergence for Initial Value Problems" (s. 141)
  och 9.5 Convergence (s. 195) [innehållsförteckningen läst]. Ämnet finns;
  ordalydelsen **EJ PRÖVAD**.
- Rad 111–113, "A result that changes in kind when the step is changed
  measures the numerics, not the model": **GÅR INTE ATT FINNA** i det
  lästa (innehåll, förord). Det är kapitlets egen slutsats och bör inte
  bära hänvisningen ensam. Se avvikelse 5.
- Rad 157–158, fast värde eller fast flöde vid randen: avsnitten 2.2
  "Boundary conditions" (s. 14) och 2.12 "Neumann boundary conditions"
  (s. 30) finns [innehållsförteckningen läst]; ordalydelsen **EJ PRÖVAD**.
- Uppgifter i posten: författarens sida anger SIAM, Philadelphia, juli
  2007, xiv + 339 sidor, ISBN 978-0-898716-29-0 — stämmer med posten.

### gillespie-1977 — rad 114–121
Läsnivå nu: **sammanfattning** (OpenAlex). ACS, stängd, ingen fri kopia.

- Formeln p = 1 − e^(−rΔt): **GÅR INTE ATT FINNA** i sammanfattningen;
  **EJ PRÖVAD** mot fulltexten. Sammanfattningen säger tvärtom att
  algoritmen inte har något tidssteg: "unlike most procedures for
  numerically solving the deterministic reaction-rate equations, this
  algorithm never approximates infinitesimal time increments dt by finite
  time steps Δt" [läst sammanfattningen]. Artikeln är alltså belägg för
  att man kan slippa steget, inte för omräkningen av en takt till en
  sannolikhet per steg. Se avvikelse 4.
- Det som bär formeln är exponentialfördelningen av väntetiden, och den
  har jag läst hos Gillespie själv i `gillespie-2001` s. 1717 och i
  `higham-2008` s. 354 och 366; se 2.4.
- "stays below one however long the step and adds up to the same risk
  however short": stämmer som räkning: n delsteg ger överlevnaden
  (e^(−rΔt/n))^n = e^(−rΔt) för varje n, och 1 − e^(−rΔt) < 1 för alla Δt
  [egen räkning].

### kloeden-1992 — rad 121–122
Läsnivå nu: **post**. Bok, stängd. **EJ PRÖVAD.** Rotregeln är läst på
annat håll: `gillespie-2001` ekv. (12) s. 1718 och `higham-2008` s.
355–356; se 2.4.

### allen-1987 — rad 154–158
Läsnivå nu: **post**. Bok, stängd (Internet Archive har den bara som
lån, inte som fri fil; inte hämtad). **EJ PRÖVAD.** Hänvisningen står efter
en mening om fält ("fix the value at the edge or fix the flow across it"),
medan underlaget föreslog boken för de periodiska randvillkoren i
molekyldynamik. Att en bok om vätskesimulering skulle bära Dirichlet- och
Neumannvillkor för fält är [ej verifierat mot källan] och osannolikt
placerat; flytta hänvisningen till meningen om den periodiska randen (rad
155–156). Se avvikelse 6.

### leveque-2002 — rad 158–161
Läsnivå nu: **post** (plus förlagets frontmatter med innehållsförteckning
och utdrag ur kapitel 1 från assets.cambridge.org; lästa, ligger i
`k03/pdf/leveque-2002-front.pdf` och `-excerpt.pdf`).

- "a ring of ghost cells outside the domain that carry the boundary
  condition": **STÄMMER på rubriknivå**: kapitel 7 heter "Boundary
  Conditions and Ghost Cells" (s. 129), med 7.1 "Periodic Boundary
  Conditions" (s. 130) [innehållsförteckningen läst]. Att cellerna ligger
  "outside the domain" och att poängen är att "the rules inside need no
  special cases" är **EJ PRÖVAD** (kapitel 7 inte åtkomligt).
- "A common device": ej prövat.

### giorgi-2019 — rad 161–163
Läsnivå nu: **sammanfattning** (Crossref). AGU/Wiley `pdfdirect` svarade
403 (artikeln är fri för människa). Se lista 8.

- "nest the region in a coarser global model that supplies its edges":
  **GÅR INTE ATT FINNA** i sammanfattningen, som talar om RCM-forskningens
  framsteg och inte beskriver tekniken; **EJ PRÖVAD** mot fulltexten.
  Påståendet är belagt i `giorgi-2015` (ny, fulltext) s. 468 och 470; se
  2.5.
- Ur sammanfattningen, användbart: "The year 2019 marks the thirtieth
  anniversary of the development of the first regional climate model
  (RCM)" [läst sammanfattningen].

---

## 2. Löpande underlag ur nya källor, per ämne

### 2.1 Korn, utsträckning och skala (rad 18–22)

- Dungan m.fl. 2002 (`dungan-2002`), s. 627: "In landscape ecology, scale
  has the disjunctive definition of 'grain and extent' (Turner 1989)"
  [läst i fulltext]. Referenslistan (s. 640) visar att "Turner 1989" är
  Monica G. Turner, "Landscape ecology: the effect of pattern on process",
  *Annu. Rev. Ecol. Syst.* 20: 171–197 (`turner-1989`) [bara
  bibliografiskt belagd; att definitionen står där är andra hand genom
  Dungan]. Det är alltså inte Turner, O'Neill, Gardner och Milne 1989 i
  *Landscape Ecology* som uppdraget föreslog.
- Definitionerna, s. 629: "Extent is the total length, area or volume that
  exists or is observed or analyzed"; kornet återges efter Legendre och
  Legendre (1998): "grain size is the size of the elementary sampling
  units" [läst i fulltext]. Kapitlets "the smallest unit it resolves" och
  "the whole area it covers" stämmer med det.
- Samma artikel varnar för just det kapitlet gör i nästa andetag:
  sammanfattningen (s. 626) säger att begreppen "extent, grain,
  resolution, range, footprint, support and cartographic ratio are not
  interchangeable" och föreslår "that authors avoid the term 'scale' and
  instead refer to specific concepts" [läst i fulltext]. Och: "When scales
  of observation or analysis change, that is, when the unit size, shape,
  spacing or extent are altered, statistical results are expected to
  change" (s. 626) — ett belägg för kapitlets "The patterns one finds
  depend on both" [läst i fulltext].
- Storleksordningar: observationer spänner "over very small (10⁻⁹ m) to
  very large (10¹⁴ m) extents" (s. 626) [läst i fulltext].
- S. 639 (avslutningen): "not one 'problem of scale' (Levin 1992), but
  many" [läst i fulltext; meningen läst i sitt stycke, inte hela
  avsnittet].
- Schneider 2001 (`schneider-2001`), sammanfattningen (OpenAlex): begreppet
  skala slog igenom snabbt på 1980-talet "but the concept itself is far
  older"; problemet har tre delar, varav den tredje: "patterns measured at
  small scales do not necessarily hold at larger scales; nor do processes
  prevailing at small scales necessarily prevail at large scales";
  klassiskt exempel är artantalet, som "does not scale directly with area"
  [läst sammanfattningen]. Wiens 1989 och Levin 1992 nämns där som de
  arbeten som bar insikten. Oxford University Press svarade 403.

### 2.2 Cellens form (rad 24–29)

Holland, Aegerter, Dytham och Smith 2007 (`holland-2007`), fri hos PLoS,
[läst i fulltext] genomgående:

- S. 1980: rasternät använder "von Neumann … or Moore … neighbourhoods
  (four or eight neighbours, respectively)", och "the interaction
  strengths of orthogonal and diagonal neighbours in rasters are sometimes
  weighted"; andra använder sexkantsnät "because the strengths of all
  neighbourhood interactions are equal".
- S. 1981, steglängder mellan cellcentrum vid lika cellyta: "In the von
  Neumann and hexagonal landscapes, only one step length was ever
  possible, with lengths 1 km and 1.074 km, respectively. In the Moore
  landscape, two steps were equally probable, with lengths 1 km and 1.41
  km producing a mean step of 1.21 km". Talet 1,074 är samma förhållande
  som modellens 10,746 m för 100 m²: √(2/√3) = 1,0746 [egen räkning].
- S. 1981, räckvidd: att ta sig 100 km kräver i medel 125,9 steg med fyra
  grannar, 90,7 med åtta och 102,6 i sexkantsnätet, mot omkring 73 i
  oregelbundna mosaiker. Formen på det som nås på ett givet antal steg är
  "a diamond, a square, and a hexagon, respectively"; i de oregelbundna
  "always circular".
- Figur 4, s. 1983: standardavvikelsen över riktningar i antalet steg
  växer linjärt med avståndet d: 0,14d (fyra grannar), 0,09d (åtta), 0,05d
  (sexhörningar). Sexkantsnätet är alltså ungefär en tredjedel så
  riktningsberoende som fyrgrannsnätet och drygt hälften så som
  åttagrannsnätet [egen räkning på figurens tal] — "rounder", inte runt.
- S. 1987: "The hexagonal landscape is the optimum arrangement of circles
  packed in space", men eftersom antalet grannar är sex med variansen noll
  "directional movement must be restricted"; författarna förordar
  oregelbundna mosaiker (Dirichlet) för prediktiva modeller.
- Sammanfattningen (s. 1979): "The majority of spatial models use regular
  square geometry, although regular hexagonal landscapes have also been
  used."

Sahr, White och Kimerling 2003 (sexkantiga globala rutnät) och Carr, Olsen
och White 1992 (sexkantsmosaiker i kartor) är belagda hos Crossref och
lästa i sammanfattning, men ingen av dem säger något kapitlet säger; de är
inte medtagna som poster (se 7).

### 2.3 Tidssteg, takter och stabilitet (rad 64–71, 86–91)

- Flertaktsmetoder. Günther och Sandu 2016 (`gunther-2016`, läst som
  arXiv-förtryck 1310.6055v1; sidnumren nedan är förtryckets):
  sammanfattningen, s. 1: "Multirate schemes use different step sizes for
  different components and for different partitions of the right-hand side
  based on the local activity levels"; § 2.1, s. 2: "The slow component is
  solved with a large step H, and the fast one with M small steps
  h = H/M" [läst i fulltext]. Det är precis modellens takter: floran med
  H = 7 dygn, djuren med h = 1 timme. Att Gear och Wells 1984 var först
  eller vad de visade är [ej verifierat mot källan].
- CFL-villkoret: se `courant-1928` ovan (s. 33 och 61). Lax 1967
  (`lax-1967`), sammanfattningen: den del av Courant–Friedrichs–Lewy som
  gällde hyperboliska differensekvationer "is critically reviewed in terms
  of its basic contribution to the numerical solution of partial
  differential equations" [läst sammanfattningen]. IEEE lämnade inte ut
  filen (svar 202 utan innehåll).
- Att artikeln från 1928 inte skrevs för datorer, att villkoret fick namnet
  CFL senare, och vem som sade vad om det: inget av detta är läst;
  kapitlet påstår det inte heller.
- Lax och Richtmyer 1956 (`lax-1956`): ekvivalenssatsen (konsistens +
  stabilitet ⇔ konvergens) är det egentliga belägget för rad 110–111, men
  jag har bara posten [bara bibliografiskt belagd]; Wiley, stängd.
- Kostnaden för upplösning, ett tal ur klimatmodellernas värld som passar
  avsnittet: Giorgi och Gutowski 2015 (`giorgi-2015`), s. 471:
  beräkningstiden växer "roughly by a power of three with horizontal
  resolution …, i.e., a doubling of horizontal resolution implies a factor
  of about eight increase in computing time required by the model (four
  times more grid points and halving of the time step)" [läst i fulltext].
  Det är CFL-villkoret i praktiken: halverad maska tvingar fram halverat
  steg.

### 2.4 Tidsstegsinvarians (rad 108–122)

- Takt och sannolikhet. Gillespie 2001 (`gillespie-2001`), s. 1717, ekv.
  (2): benägenheten a_j definieras så att "a_j(x)dt ≡ the probability …
  that one R_j reaction will occur … in the next infinitesimal time
  interval [t, t+dt)"; ekv. (5) och (8a): tiden till nästa händelse har
  tätheten a₀(x)·exp(−a₀(x)τ) [läst i fulltext]. Därav sannolikheten för
  minst en händelse inom τ: 1 − exp(−a₀τ) [egen räkning ur (8a)].
- Higham 2008 (`higham-2008`), s. 354: väntetiden är "a continuous random
  variable with an exponential distribution. These exponential random
  variables arise universally in descriptions of the time elapsing between
  unpredictable events"; bilagan s. 366: för en exponentialfördelad X med
  parametern λ är P(a < X < b) = e^(−λa) − e^(−λb) [läst i fulltext]. Med
  a = 0 är det kapitlets formel ordagrant [egen räkning]. `higham-2008`
  är därmed det bästa lästa belägget för rad 114–121.
- Steget som approximation. Gillespie 2001, s. 1716 (sammanfattningen):
  τ-språnget är "an approximate procedure that in some circumstances can
  produce significant gains in simulation speed with acceptable losses in
  accuracy"; språngvillkoret (s. 1719): steget τ ska vara så kort att
  ingen benägenhet hinner ändras märkbart under det [läst i fulltext].
  Det är samma avvägning som modellens tick: ett fast steg är ett
  τ-språng.
- Rotregeln. Gillespie 2001, ekv. (12), s. 1718: brustermen i den kemiska
  Langevinekvationen är ν_ji·a_j^(1/2)(X(t))·N_j(t)·(dt)^(1/2), med N_j
  normalfördelade med medel 0 och varians 1 [läst i fulltext]. Higham
  2008, s. 355–356: Poissontalet för antalet händelser under τ har
  medelvärdet a_jτ och "The variance … is also a_j(X(t))τ", och ersätts
  med a_jτ + √(a_jτ)·Z_j [läst i fulltext]. Standardavvikelsen växer
  alltså som roten ur steget. `kloeden-1992` är inte läst; `higham-2001`
  (samme Highams introduktion till stokastiska differentialekvationer,
  *SIAM Review* 43: 525–546) är bara läst i sammanfattning, som inte
  nämner rotregeln, och är inte medtagen.
- Ett fall där tidens hackning bytte utfallet. Huberman och Glance 1993
  (`huberman-1993`, läst som arXiv-förtryck chao-dyn/9307017, 8 sidor;
  PNAS-sidorna 7716–7718 är inte sedda): Nowak och May (`nowak-1992`,
  [bara bibliografiskt belagd; innehållet andra hand genom Huberman och
  Glance]) hade visat att fångarnas dilemma på ett rutnät med synkron
  uppdatering ger bestående mönster av samarbetare och svikare. Med
  samma spel på ett rutnät om 99 × 99, en ensam svikare i mitten och
  fasta ränder, ger synkron uppdatering det symmetriska mönstret efter 217
  generationer (figur 1a, förtrycket s. 4–5); uppdateras spelarna en i
  taget blir utfallet ett annat: "Within a hundred generations or so, the
  array evolves into a fixed state in which all of the players are
  defecting" (s. 6) [läst i fulltext]. Skälet de ger (s. 3): i en synkron
  simulering "Nothing happens for times shorter than this unit time", och
  i naturen "a global clock that causes all the elements of the system
  update their state at the same time seldom exists" [läst i fulltext].
  Sammanfattningen: "the results of digital simulations regarding
  territoriality and cooperation differ greatly when time is discrete as
  opposed to continuous." Det är ett utomstående fall av precis det rad
  111–113 påstår, och det bär namn och tal.
- Förbehåll till fallet: jag har inte läst Nowak och Mays svar eller den
  senare litteraturen; att Huberman och Glance fick sista ordet är [ej
  verifierat mot källan].
- De ekologiska arbetena om uppdateringsordning (Ruxton 1996, Ruxton och
  Saravia 1998, Caron-Lormier m.fl. 2008, Schönfisch och de Roos 1999) är
  alla stängda hos Elsevier och saknar sammanfattning hos Crossref och
  OpenAlex; de är belagda som poster hos Crossref men inte medtagna, se 7.

### 2.5 Randen (rad 154–163, 200–203)

- Nästling. Giorgi och Gutowski 2015 (`giorgi-2015`, Zenodo), [läst i
  fulltext]:
  - S. 468: regionala klimatmodeller "originated in the late 1980s"; den
    vanliga strategin, "the so-called one-way nesting approach", består i
    att först köra globala modeller och sedan låta dem driva den regionala.
  - S. 470: "The one-way nesting technique consists of defining an RCM
    limited-area domain composed of a lateral buffer zone adjacent to the
    domain boundaries and an inner domain … The LBCs are applied only in
    the lateral buffer zone at each model time step, thus allowing the
    model equations to be freely integrated in the domain interior."
    Randvillkoren kan komma "either by global analyses of observations or
    by GCM simulations". Buffertzonen är klimatmodellens motsvarighet till
    modellens spökring och randband.
  - S. 470: "In most models, the LBCs are provided using a standard
    relaxation technique … by which a Newtonian term is applied to the
    model prognostic equations throughout the buffer zone to smoothly
    drive the numerical solution toward the forcing fields."
  - S. 470: felen ärvs: har den drivande modellen systematiska fel "these
    will be transmitted to the nested RCM".
  - S. 471: förhållandet mellan drivande och nästlad upplösning bör vara
    högst omkring 10.
  - S. 472: tvåvägsnästling, där regional och global modell körs samtidigt
    och byter information åt båda håll, har prövats i "a limited number"
    studier; tekniska svårigheter "have prevented a widespread use".
    Kapitlets förslag på rad 201–203 (ett grovt rutnät av regioner,
    *one-way nesting* i grunddokumentet 6) är alltså den vanliga formen.
- Relaxationsranden. Davies 1976 (`davies-1976`), sammanfattningen: "The
  method involves the relaxation of the interior flow in the vicinity of
  the boundary to the external fully prescribed flow" [läst
  sammanfattningen]. Giorgi och Gutowskis hänvisning 36 för
  relaxationstekniken är dock Davies och Turner 1977, inte Davies 1976
  [läst i fulltext, referenslistan].
- Randen som begränsning. Warner, Peterson och Treadon 1997
  (`warner-1997`), sammanfattningen: trots bättre fysik, upplösning och
  begynnelsedata "there is still a basic limitation to predictability with
  a LAM—lateral boundary conditions (LBC)" [läst sammanfattningen]. AMS
  svarade 403.
- Fasta ränder i ett rutnätsspel: Huberman och Glance 1993 använder "fixed
  boundary conditions" på sitt 99 × 99-nät (förtrycket s. 4) [läst i
  fulltext].
- Kanteffekter i ekologiska modeller (Haefner m.fl. 1991, Berec 2002):
  stängda hos Elsevier, ingen sammanfattning; inte medtagna, se 7.

### 2.6 Två längdenheter (rad 38–42)

Ett utomstående fall, om kapitlet vill ha ett: Mars Climate Orbiter Mishap
Investigation Board, *Phase I Report*, 10 november 1999 (NASA; ordförande
Arthur G. Stephenson; pdf sparad som `stephenson-1999.pdf`). Rotorsaken
(s. 6–7 och 16 i rapporten; jag har läst sammanfattningen och avsnittet om
rotorsaken): "Failure to use metric units in the coding of a ground
software file, 'Small Forces,' used in trajectory models"; data skulle
anges i newtonsekunder men lämnades i "English units of pound-seconds
(lbf-s)", så att effekten på banan underskattades "by a factor of 4.45"
[läst i fulltext, på de ställena]. Rapporten har ingen post hos Crossref;
se 7.

---

## 3. Nyckel, läsnivå, sparad pdf

### Redan införda (kapitlets 14)

| nyckel | läsnivå före | läsnivå nu | sparad pdf |
|---|---|---|---|
| allen-1987 | post | post | — |
| birch-2007 | post | post | — |
| courant-1928 | post | **fulltext** | `refs/inkommande/courant-1928.pdf` (GDZ; låg redan där, bitvis lik) |
| gear-1984 | post | post | — |
| gillespie-1977 | post | **sammanfattning** | — |
| giorgi-2019 | post | **sammanfattning** | — (fri för människa) |
| hairer-1996 | post | post | — |
| kloeden-1992 | post | post | — |
| leveque-2002 | post | post (innehållsförteckning och utdrag lästa) | — (`k03/pdf/leveque-2002-front.pdf`, `-excerpt.pdf`) |
| leveque-2007 | post | post (innehållsförteckning och förord lästa) | — (`k03/pdf/leveque-2007-toc.pdf`, `-preface.pdf`) |
| levin-1992 | post | **sammanfattning** | — (fri för människa) |
| segel-1989 | post | **fulltext** | `refs/inkommande/segel-1989.pdf` (Zenodo) |
| strang-1968 | post | post | — |
| wiens-1989 | post | **sammanfattning** (första stycket, avhugget) | — |

Övriga befintliga nycklar som berörs: `courant-1967` (engelska
översättningen; står som fulltext i `kallor.tsv`, ingen pdf i `refs/`;
IEEE lämnade inte ut filen till mig), `grimm-2020` (ODD; omläst i
`refs/inkommande/grimm-2020.pdf`: elementet "Entities, state variables and
scales" ska ange "The temporal and spatial resolution and extent of the
model", stycke 1.5 [läst i fulltext] — ett belägg för att korn och
utsträckning hör till en modells beskrivning).

### Nya

| nyckel | läsnivå | sparad pdf |
|---|---|---|
| holland-2007 | fulltext | `refs/inkommande/holland-2007.pdf` (PLoS) |
| dungan-2002 | fulltext | `refs/inkommande/dungan-2002.pdf` (Rothamsted Repository) |
| gillespie-2001 | fulltext | `refs/inkommande/gillespie-2001.pdf` (Zenodo 1231854) |
| higham-2008 | fulltext | `refs/inkommande/higham-2008.pdf` (Strathprints; SIAM:s sättning med tidskriftens sidnummer) |
| huberman-1993 | fulltext (arXiv-förtrycket) | `refs/inkommande/huberman-1993.pdf` (arXiv chao-dyn/9307017) |
| gunther-2016 | fulltext (arXiv-förtrycket) | `refs/inkommande/gunther-2016.pdf` (arXiv 1310.6055v1) |
| giorgi-2015 | fulltext | `refs/inkommande/giorgi-2015.pdf` (Zenodo 14448285) |
| davies-1976 | sammanfattning | — |
| lax-1967 | sammanfattning | — |
| schneider-2001 | sammanfattning | — |
| warner-1997 | sammanfattning | — |
| turner-1989 | post | — |
| lax-1956 | post | — |
| nowak-1992 | post | — |

Utan post: `refs/inkommande/stephenson-1999.pdf` (NASA-rapporten, se 7).

---

## 4. Kapitlets \note{...}

Kapitlet har inga `\note{...}` i löptexten. Ordet förekommer bara i
filhuvudets kommentar (rad 3). Övriga markörer:

| rad | markör | läge |
|---|---|---|
| 6 | `\asof{0425}` | underlaget är sammanställt vid 0417; grunddokumentets mätningar som kapitlet återger är från 0385–0397 |
| 31, 73, 149, 197 | `\figplaceholder` 03-1, 03-3, 03-6, 03-9 | figurerna ej gjorda |
| 35, 77, 165 | `inmodel[Built]` | — |
| 124 | `inmodel[Measured]` | se avvikelse 8 och 9 |
| 203 | `\status{Proposed}` | stämmer med `docs/varldens-skala.md` 6 (*Förslag*) |

---

## 5. Ställen där kapitlets text säger något källorna inte stöder

Litteraturen:

1. **Rad 24–27, kvadratnätets riktning.** Texten ger cellen åtta grannar
   och säger sedan att spridningen går "faster along the axes than along
   the diagonals". Det gäller bara med fyra grannar. Med åtta är det
   tvärtom: diagonalsteget är 1,41 cellbredder, och det som nås på ett
   givet antal steg är en kvadrat vars hörn pekar längs diagonalerna
   (`holland-2007` s. 1981). Förslag: skriv antingen "spreads at different
   speeds along the axes and along the diagonals", eller skilj de två
   grannskapen åt.
2. **Rad 71, `courant-1928`.** Källan handlar om ett konvergensvillkor för
   maskornas förhållande (s. 33, 61), inte om att lösa snabba processer
   till jämvikt. Flytta hänvisningen till rad 86–89, där kapitlet faktiskt
   använder villkoret ("passing it from cell to cell at each step"), eller
   lägg till en mening i den allmänna delen om att ett explicit schema
   bara kan föra information en cell per steg.
3. **Rad 67–69, `strang-1968`.** Meningen beskriver flertaktsmetoder;
   operatorsplittring (delprocesserna i följd inom ett och samma steg) är
   en annan sak enligt kapitlets eget underlag (3.2). Antingen får
   splittringen en egen mening — modellens passordning inom en tick är
   just en splittring — eller så stryks hänvisningen. Källan ej läst.
4. **Rad 114–121, `gillespie-1977`.** Sammanfattningen säger att
   algoritmen saknar tidssteg; formeln 1 − e^(−rΔt) står inte där.
   Lägg `higham-2008` (s. 354, 366) eller `gillespie-2001` (s. 1717) vid
   formeln; behåll Gillespie 1977 om texten säger att man kan simulera
   händelserna exakt utan steg alls.
5. **Rad 111–113, `leveque-2007`.** "measures the numerics, not the model"
   är kapitlets egen slutsats; en lärobok i differensmetoder belägger
   konvergensbegreppet (avsnitt 2.9, 6.1, 9.5), inte den meningen.
   `huberman-1993` är ett läst fall som faktiskt visar det.
6. **Rad 157–158, `allen-1987`.** Hänvisningen står vid fältens
   randvillkor; boken föreslogs i underlaget för periodiska ränder i
   molekyldynamik. Flytta den till rad 155–156. Källan ej läst.
7. **Rad 20–22, Levins tre skalor.** "a leaf, a stand and a watershed" är
   inte belagt som Levins exempel (bara sammanfattningen läst), och
   `wiens-1989` är inte belagd för "no single scale". Kornet och
   utsträckningen (rad 18–19) har ingen läst källa bland de två citerade;
   `dungan-2002` s. 627 och 629 bär dem, med Turner 1989 som upphov.
8. **Rad 67, "Numerical analysts have two ways out".** Den andra vägen
   beläggs med en fallstudie i enzymkinetik (`segel-1989`), som är
   tillämpad matematik om approximation, inte numerisk analys. Sakinnehållet
   stämmer; yrkesbeteckningen gör det inte riktigt.
9. **Rad 161–163, `giorgi-2019`.** Inte belagt i det lästa
   (sammanfattningen); `giorgi-2015` s. 468–470 bär meningen.

Modellens sida, mot grunddokumenten (ingenting kört):

10. **Rad 41–42, "the animals had been moving two hundred times too
    fast".** `docs/varldens-skala.md` 1.1 (rad 53–54): farten var
    "omkring tvåhundra gånger för låg"; 2.2 (rad 146–147): "faunans fart
    låg tvåhundra gånger under det realistiska". Djuren gick alltså för
    *långsamt*. Det stämmer också med rad 52 i kapitlet: en fart som
    antyder en cell på över en kilometer betyder att djuren rörde sig för
    få meter per steg om cellen är tio meter. Underlaget skrev "tvåhundra
    gånger fel", och översättningen har valt fel håll.
11. **Rad 134–139, dygnstick mot timtick.** Två mätningar är hopslagna.
    "Four worlds over a year" är `runs/timtick/forval` (`oppen6-256`, frö
    1–4, 365 dygn; grunddokumentet rad 457–474), och där *fördubblas*
    beståndet (209 → 409), men där är intaget per djur inte detsamma
    (35,3 → 28,0 g per djur och dygn; per kilo kropp 22,5 → 25,7) och
    födslarna tredubblas (102 → 343). "The body passed: what an animal
    assimilated per day and the births per animal were the same" kommer ur
    den första mätningen (`runs/timtick`, `oppen6`, frö 1–4, 150 dygn; rad
    240–262: födslar per djur 0,72 mot 0,75, assimilerat 27–41 mot 29–34 g),
    och där växte beståndet med 60 %, inte till det dubbla. Antingen
    "over 150 days … the population grew by 60 per cent", eller året med
    sina egna tal.
12. **Rad 86–89, vattnet.** `docs/geologin-och-vattnet.md` 1 (rad 24–28)
    säger att vatten i en fåra korsar världen "på ett tick" och skrevs när
    ticken var ett dygn; kapitlet säger "within an hour". Talet "ten
    simulated months" hör till en cell per *dygn* (världens takt); en cell
    per timtick skulle ge omkring 300 celler på knappt två veckor [egen
    räkning]. Meningen "passing it from cell to cell at each step" bör
    därför säga "at each daily step" eller liknande, så att tio månader
    och timticken på rad 78 inte motsäger varandra.
13. **Rad 139–141, "an animal that decides once a day walks a hundred
    metres blind".** Grunddokumentet 2.2 (rad 163): "Ett djur i p90 går
    hundra meter blint" — den tionde percentilen från toppen, inte det
    typiska djuret (medianen är 2,06 cellbredder, alltså omkring 22 m).
14. **Rad 100–102, "14.4 hours".** Grunddokumentet säger 14,4 timmar
    (0,02 × 30 × 24); med den gregorianska medelmånaden som modellen
    använder (30,436875 dygn) blir det 14,6 [egen räkning], och
    `docs/geologin-och-vattnet.md` säger "ungefär femton timmar".
    Kapitlet följer grunddokumentet; skillnaden är bara värd en blick.
15. **Rad 193–194, "about one part in ten thousand".** Grunddokumentet:
    "(d/R)², omkring 10⁻⁴ för hundra kilometer"; (100/6371)² = 2,5·10⁻⁴
    [egen räkning]. Storleksordningen stämmer; "a few parts in ten
    thousand" vore närmare.
16. **Rad 190–192, "128 cells outside the region".** Talet står inte i
    `docs/varldens-skala.md` 5.4; det står i underlaget
    (`varld.terrang.omland`) och i `docs/geologin-och-vattnet.md` rad 317.
    Inte en avvikelse, men beläggstället är ett annat än kapitlets område.

Prövat utan anmärkning mot grunddokumentet: 100 m² och 10,7 m (10,746);
2,6–26 m, 4,1–18 m, över en kilometer (1 250–6 250 m); under tio meters
sikt och 6–22 m per dygn; 730,5 tick per månad; takterna; "more than twice
as fast" (2,2 gånger); "fifteen times longer" (370 mot 24,8 ms = 14,9);
"nearly six times" (5,8); 27 och 53 procent (KRONIKA 0176); 5 och 10
procent (−5,1 och −9,8, mot frönas 0,9 och 2,2); 150 år, tre frön per
takt; 0,998–1,002, 0,75 (0,746) och 0,92 (medel av 0,82–1,04); spökringen,
en cell bred; torusen och sömmen.

---

## 6. Obelagda förnamn, yrken, nationaliteter och årtal i löptexten

- Rad 20: "Simon Levin" — förnamnet belagt (Crossref: Simon A. Levin).
  Inget yrke, ingen nationalitet, inget årtal i löptexten.
- Rad 18: "Ecologists distinguish" — kollektivet belagt genom
  `dungan-2002` s. 627 ("In landscape ecology, scale has the disjunctive
  definition…").
- Rad 67: "Numerical analysts" — se avvikelse 8; ingen av de fem källorna
  på rad 69 och 71 är läst som belägg för yrkesgruppen.
- Rad 20: "an influential essay" — värdeordet obelagt i källa; 5 514
  citeringar enligt Crossref; "essay" bör vara "lecture" eller "paper"
  (titeln: "The Robert H. MacArthur Award Lecture").
- Rad 158–159: "A common device" — vanligheten obelagd.
- Rad 161: "Regional climate models go a step further" — belagt i sak
  genom `giorgi-2015`.
- Kapitlet har i övrigt inga personnamn, orter eller årtal i löptexten
  utanför modellrutorna. Det finns alltså nästan ingenting att stryka —
  men heller inga fall: avsnitten om naturen och metoden består av
  allmänna satser. De lästa källorna erbjuder tre fall med namn och tal:
  Holland m.fl. 2007 (125,9, 90,7 och 102,6 steg för 100 km), Huberman och
  Glance 1993 mot Nowak och May 1992 (99 × 99, 217 generationer), och
  Courant, Friedrichs och Lewy 1928 (Göttingen; κ < 1).

---

## 7. Arbeten belagda utan post

- **Mars Climate Orbiter Mishap Investigation Board, *Phase I Report*, 10
  november 1999** (NASA; ordförande Arthur G. Stephenson, Marshall Space
  Flight Center). Hämtad från llis.nasa.gov, sparad som
  `refs/inkommande/stephenson-1999.pdf`, läst på ställena i 2.6. Ingen
  Crossref-post finns, så den står inte i `kap03.bib`; vill kapitlet
  använda fallet behövs en `@report`-post skriven för hand.
- **Belagda hos Crossref (DOI kontrollerad) men inte medtagna, eftersom
  jag inte kunnat läsa något som bär ett påstående:**
  - Ruxton GD (1996), *Ecol. Model.* 84: 311–314, doi
    10.1016/0304-3800(94)00145-6.
  - Ruxton GD & Saravia LA (1998), *Ecol. Model.* 107: 105–112, doi
    10.1016/s0304-3800(97)00179-8.
  - Caron-Lormier G, Humphry RW, Bohan DA, Hawes C & Thorbek P (2008),
    *Ecol. Model.* 212: 522–527, doi 10.1016/j.ecolmodel.2007.10.049.
  - Schönfisch B & de Roos A (1999), *Biosystems* 51: 123–143, doi
    10.1016/s0303-2647(99)00025-8.
  - Haefner JW, Poole GC, Dunn PV & Decker RT (1991), *Ecol. Model.* 56:
    221–244, doi 10.1016/0304-3800(91)90201-b.
  - Berec L (2002), *Ecol. Model.* 150: 55–81, doi
    10.1016/s0304-3800(01)00463-x.
  - Turner MG, O'Neill RV, Gardner RH & Milne BT (1989), *Landscape Ecol.*
    3: 153–162, doi 10.1007/bf00131534.
  - Jelinski DE & Wu J (1996), *Landscape Ecol.* 11: 129–140, doi
    10.1007/bf02447512.
  - Sahr K, White D & Kimerling AJ (2003), *Cartogr. Geogr. Inf. Sci.* 30:
    121–134, doi 10.1559/152304003100011090 [sammanfattningen läst].
  - Carr DB, Olsen AR & White D (1992), *Cartogr. Geogr. Inf. Syst.* 19:
    228–236, doi 10.1559/152304092783721231 [sammanfattningen läst].
  - Higham DJ (2001), *SIAM Rev.* 43: 525–546, doi
    10.1137/s0036144500378302 [sammanfattningen läst].
  - Chave J (2013), *Ecol. Lett.* 16 (s1): 4–16, doi 10.1111/ele.12048
    [sammanfattningen läst].
  - Giorgi F & Bates GT (1989), *Mon. Weather Rev.* 117: 2325–2347, doi
    10.1175/1520-0493(1989)117<2325:tcsoar>2.0.co;2 [sammanfattningen
    läst].
  - Dickinson RE, Errico RM, Giorgi F & Bates GT (1989), *Climatic Change*
    15 (3), doi 10.1007/bf00240465 (Crossref saknar sidor).
  - Tuckerman M, Berne BJ & Martyna GJ (1992), *J. Chem. Phys.* 97:
    1990–2001, doi 10.1063/1.463137 [sammanfattningen läst: flera
    tidsskalor i molekyldynamik].
  - Gidwani R & Russell LB (2020), *PharmacoEconomics* 38: 1153–1164, doi
    10.1007/s40273-020-00937-z, och Fleurence RL & Hollenbeak CS (2007),
    *PharmacoEconomics* 25: 3–6, doi 10.2165/00019053-200725010-00002
    (omräkning mellan takt och sannolikhet; inte lästa).
  - Railsback SF & Grimm V, *Agent-Based and Individual-Based Modeling*,
    2:a uppl. 2019, doi 10.2307/jj.28274141 (Crossref-post för boken;
    förstaupplagan 2012 har ingen post där; inte läst).
- **Fel och luckor i befintliga poster** (rapporteras här, inte i
  bib-filen):
  - `wiens-1989`: sidorna 385–397 bekräftas nu av en läst referenslista
    (`dungan-2002` s. 640); `verifiedat`-fältets "seen through search" kan
    bytas mot det.
  - `courant-1928`: saknar `langid = {german}`; artikeln är på tyska.
  - `strang-1968`, `gear-1984`, `birch-2007`: inga fel funna i posterna
    mot Crossref (titel, band, häfte, sidor, år stämmer).
  - `levin-1992`: Crossref daterar häftet december 1992; stämmer.
  - `giorgi-2019`: Crossrefs titel har versaler ("Thirty Years of Regional
    Climate Modeling: Where Are We and Where Are We Going next?");
    bib-posten har gemener — bara stil.
  - `courant-1967` står som fulltext i `kallor.tsv` men har ingen pdf i
    `refs/`; `verifiedat` anger en kopia på mesonet.agron.iastate.edu.
    Jag har inte rört den.

---

## 8. Fria för människa, hämtas för hand

Värden spärrade den automatiska klienten; filen är fri i en webbläsare
(eller bör vara det enligt OpenAlex). Ingen kringväg prövad.

| nyckel | vad | länk | svar |
|---|---|---|---|
| levin-1992 | Levin 1992, *Ecology* | https://onlinelibrary.wiley.com/doi/pdfdirect/10.2307/1941447 (bronze) | 403 |
| giorgi-2019 | Giorgi 2019, *JGR Atmospheres* | https://agupubs.onlinelibrary.wiley.com/doi/pdfdirect/10.1029/2018JD030094 (bronze) | 403 |
| huberman-1993 | PNAS-versionen (jag har förtrycket) | https://pmc.ncbi.nlm.nih.gov/articles/PMC47213/ | pdf-länken gav en html-sida; Europe PMC 403 |
| courant-1967 | engelska översättningen, *IBM J. Res. Dev.* | https://doi.org/10.1147/rd.112.0215 | IEEE 202, tomt |
| lax-1967 | Lax 1967, samma häfte | https://doi.org/10.1147/rd.112.0235 | inte prövad efter IEEE:s svar på föregående |
| warner-1997 | Warner m.fl. 1997, *BAMS* | https://journals.ametsoc.org/view/journals/bams/78/11/1520-0477_1997_078_2599_atolbc_2_0_co_2.xml | 403 |
| (giorgi-1989) | Giorgi & Bates 1989, *MWR* (bronze) | https://doi.org/10.1175/1520-0493(1989)117<2325:TCSOAR>2.0.CO;2 | 403 |
| schneider-2001 | Schneider 2001, *BioScience* | https://doi.org/10.1641/0006-3568(2001)051[0545:TROTCO]2.0.CO;2 | 403 |
| (gidwani-2020) | Gidwani & Russell 2020 | https://pmc.ncbi.nlm.nih.gov/articles/PMC7426391/ | inte hämtad (PMC lämnar html till klienten) |
| gear-1984 | ev. teknisk rapport hos IDEALS, Illinois | https://www.ideals.illinois.edu/ (sök titeln) | 403 på sökningen |

Stängda utan fri kopia (kräver bibliotek): `wiens-1989`, `birch-2007`,
`gear-1984`, `gillespie-1977`, `strang-1968`, `hairer-1996`,
`kloeden-1992`, `allen-1987`, `leveque-2002` och `leveque-2007` (utöver
innehållsförteckningarna), `davies-1976`, `lax-1956`, `nowak-1992`,
`turner-1989`, och Elsevierartiklarna i 7. De som mest skulle löna sig att
skaffa: `birch-2007` (rad 24–29 hänger på den ensam), `levin-1992` (för
att belägga eller stryka blad–bestånd–avrinningsområde), `gillespie-1977`
och `strang-1968` (för att avgöra avvikelse 3 och 4 mot källan själv).
