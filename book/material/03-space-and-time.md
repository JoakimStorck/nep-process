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
