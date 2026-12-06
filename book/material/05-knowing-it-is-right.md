# 05 Att veta att det stämmer — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

Hur vet man att en simulering räknar det man tror att den räknar? Läsaren
ska förstå skillnaden mellan att koden är rätt (verifiering) och att
modellen liknar världen (validering), och känna igen projektets verktyg för
det första: bokföringen som inte får läcka, invarianterna som prövas medan
körningen pågår, fröet som gör slumpen upprepbar, den bitidentiska banan som
avslöjar varje oavsiktlig ändring, och statistiken som skiljer en verkan från
brus.

---

## 5.1 Bokföringen: det som inte får försvinna

**I allmänhet.**

- Jordsystemmodeller redovisar budgetar för vatten, kol och kväve: varje
  pool, varje flöde in och ut, och en rest som ska vara noll. En budget som
  inte sluter är det första tecknet på ett fel. [allmän kunskap — källa
  behövs; förslag: för principen, Patankar 1980 eller LeVeque 2002; för
  kvävets budget i ekosystem, Galloway JN m.fl. (2004), "Nitrogen cycles:
  past, present, and future", *Biogeochemistry* 70: 153–226 — finns i
  `refs/` som `galloway-2004`.]
- Analogin med dubbel bokföring: varje transaktion bokförs på två konton, och
  summan är alltid noll. [allmän kunskap — källa behövs.]

**I modellen.**

- **Näringen (kvävet)** (`invariants.nutrient_balance`):
  - poolerna: fri näring i marken, floran (vävnad, reserv,
    reproduktionspool, stående döda, minus betade blad), faunan (protein i
    mager vävnad, kvävepoolen, foster), förnan och kadavren, och näring "på
    väg" i kroppens buffertar;
  - kontona: tillfört (vittring, kväve ur luften, invandrare) och förlorat
    (löst ut över randen, sediment, mineral, utvandrare: `lost_dissolved`,
    `lost_sediment`, `lost_mineral`, `ut_rand`);
  - resten `unaccounted = total − (tillfört − förlorat)`, prövad relativt
    mot totalen.
- **Historien om termen "på väg"** (`nutrient_balance`, kommentaren): kroppen
  har ingen världsreferens och lägger sina utflöden i buffertar som
  kroppspasset tömmer till cellen. Predationen ligger efter kroppspasset och
  fyller på efter tömningen. "Utan termen mätte invarianten tömningens
  tidpunkt och inte modellen": på `liten6` över 299 tick drev balansen
  −7,773·10⁻⁴ kg medan buffertarna växte +7,816·10⁻⁴ kg, och summan var
  +4,3·10⁻⁶ kg — "alltså float64-brus".
- **Vattnet** (`check_water_balance`): markvatten plus sjömagasin, tillfört
  (regn) och förlorat (avdunstning, hav, mynningar). Kanalvattnet lagras
  inte, "en modellutsaga och inte en approximation". Ett år i `oppen6`:
  2,3·10⁻¹⁶ relativt (logg 0417).
- **Energin** per djur (`Body`, `ledger_*` i `agent.py`): kroppens reserv och
  kvävepool mot intag, förbränning och överföring till foster, med
  toleranserna 1e-8 absolut och 1e-12 relativt.
- **Kolet och massan sluter inte**, med avsikt: floran tar kolet ur luften
  och djuren andas ut sitt. Kvävet är storheten som cirkulerar.
- **Lagringstypen är en del av bokföringen:** näringsfältet är float64 "just
  för att den termen inte ska dominera"; förnan är float32, och därför är
  näringens tolerans 1e-6 relativt (`check_nutrient_balance`).

**Förankring (mätt).** Den lösta näringens budget på land i
`f6-256-utan-fauna`, kg per månad (KRONIKA, mätningen efter 0250):
vittring 12, mineralisering 164, urlakning in 167 och ut −150, diffusion −5,
förnans transport −23, växternas upptag −187. "Mineraliseringen är fjorton
gånger vittringen. Växterna lever på sin egen förna." I `oppen6` under ett
år: vittrat 12 425 kg, förlorat 31 kg (logg 0417).

**Friheter.** Omlandet har inga konton ännu; det som går ut över randen
lämnar bokföringen som en förlust (`docs/varldens-skala.md` 5.3 punkt 6,
6.5).

> **Formler för referens.**
> ★ Rest = (lager nu − lager vid start) − (tillfört − förlorat); prövad
> relativt mot lagret.

---

## 5.2 Invarianter

**I allmänhet.**

- *Verifiering* frågar om koden löser modellens ekvationer rätt;
  *validering* om modellen beskriver verkligheten. Roache: "solving the
  equations right" mot "solving the right equations". [allmän kunskap —
  källa behövs; förslag: Roache PJ (1998), *Verification and Validation in
  Computational Science and Engineering*, Hermosa; Sargent RG (2013),
  "Verification and validation of simulation models", *J. Simulation* 7:
  12–24; Oreskes m.fl. 1994.]
- En *invariant* är ett påstående som alltid ska gälla; kontrollerade under
  körning blir de "design by contract". [allmän kunskap — källa behövs;
  förslag: Meyer B (1992), "Applying 'design by contract'", *Computer*
  25(10): 40–51.]
- Inom ekologisk modellering har dokumentationsramverket TRACE samlat
  verifiering, validering och modellens historia i ett dokument. [allmän
  kunskap — källa behövs; förslag: Grimm V m.fl. (2014), "Towards better
  modelling and decision support: documenting model development, testing,
  and analysis using TRACE", *Ecol. Model.* 280: 129–139.]

**I modellen.**

- **Invariantsviten** (`invariants.py`, `ALL_CHECKS`, *Byggt*): 17
  kontroller, läsande och utan sidoeffekter, körs med `--check-every`
  (rökprovet var 240:e tick) och ger exitkod skild från noll vid brott.
  Grupperade:

  | grupp | kontroller |
  |---|---|
  | bokföring av slotar och identitet | `check_slot_bookkeeping`, `check_identity`, `check_agent_store_binding`, `check_array_domains`, `check_body_store_mirror` |
  | geometri | `check_cell_idx`, `check_spatial_index`, `check_drainage` |
  | fysik och fält | `check_nutrient_balance`, `check_water_balance`, `check_sparse_fields`, `check_world_field_domains`, `check_finite_and_nonnegative` |
  | biologi | `check_flora_claims`, `check_leaf_deficit`, `check_damage_saturation`, `check_death_cause_set` |

- **En invariant som hittade en tyst nisch:** `check_death_cause_set` kräver
  att varje dödsfall har en orsak. Predationen satte ingen, och "alla 38
  dödsfall med orsak `unknown` över p75, p77 och p78 var predation, och
  nischen beskrevs därför som död kod i tre statusanalyser" (docstring).
  Kontrollen är kumulativ, eftersom en död agent tas bort i samma tick.
- **Glesa fält:** en cell utanför den aktiva mängden ska vara exakt noll;
  "Med kontrollen är den en prövbar egenskap" (`check_sparse_fields`). Den
  gäller bara förnan; kadavret har samma maskineri utan invariant
  (`docs/varldens-skala.md` 4, 9).
- **Rökprovet** före varje commit (CLAUDE.md): `oppen6`, 2 160 tick (90
  dygn), frö 1, invariantsviten var 240:e tick, omkring 40 s.
- **Validering** sker inte i sviten utan i facittabeller och rapporter
  (kapitel 1.2; `rapporter/`).

**Friheter.** Toleranserna är satta efter flyttalsbrus och lagringstyp, inte
efter modellen.

---

## 5.3 Determinism och frön

**I allmänhet.**

- En pseudoslumptalsgenerator ger samma följd från samma frö; numpy använder
  PCG64 och Pythons `random` Mersenne Twister. [allmän kunskap — källa
  behövs; förslag: O'Neill ME (2014), "PCG: A family of simple fast
  space-efficient statistically good algorithms for random number
  generation", Harvey Mudd College, HMC-CS-2014-0905; Matsumoto M &
  Nishimura T (1998), "Mersenne twister", *ACM TOMACS* 8: 3–30.]
- Reproducerbarhet kräver mer än fröet: samma kod, samma bibliotek, samma
  ordning på dragen och samma flyttalsoperationer. [allmän kunskap — källa
  behövs; förslag: Peng RD (2011), "Reproducible research in computational
  science", *Science* 334: 1226–1227; Sandve GK, Nekrutenko A, Taylor J,
  Hovig E (2013), "Ten simple rules for reproducible computational
  research", *PLoS Comput. Biol.* 9: e1003285.]
- Kaotiska system förstärker varje liten skillnad, så två banor som skiljer
  i sista biten skiljs snart åt helt (Lorenz 1963).

**I modellen.**

- **Två frön, två roller.** Scenariots `terrang.seed` (1 i alla gällande
  scenarier) bestämmer planeten; `--seed` på kommandoraden bestämmer allt
  slumpmässigt i populationen (`Population.__init__`: `random.seed(seed)` och
  `np.random.default_rng(seed)`). När dokumenten säger "frö 1–4" är det
  alltså samma planet och fyra olika befolkningar.
- **Ordningen på dragen är en del av modellen.** Kärnorna drar inga slumptal;
  anroparen drar dem i djurens ordning (`kropp_karna.py`, `rorelse_karna.py`).
  Att hoppa över sovande djur var inte bitlikt, eftersom de drar slumptal i
  synen och i rörelsens brus: "Att hoppa över dem flyttar slumptalsströmmen
  … alltså är det en dynamikändring" (`docs/varldens-skala.md` 2.3).
- **Slump utan ström:** plantans plats i cellen är en hash av id
  (splitmix64), så den förbrukar inget ur strömmen; därför kunde 0416 vara
  bitlik.
- **Körningen bär sitt ursprung:** `kor.sh` skriver `commit.txt`,
  `dirty.txt` och `scenario.yaml` till körningens katalog
  (`docs/scenariers-anatomi.md` 1). Men flaggor som överstyr scenariot hamnar
  inte i den dumpade filen; "den fullständiga sanningen är filen plus
  kommandoraden i `console.log`" (2.1).
- **Fällor som bryter determinismen utan att synas:** numba-cachen med
  inbakade konstanter (CLAUDE.md); tillstånd som bär över mellan världar när
  `--seeds` kör flera i samma process (`run_headless.py`, "fönstret får inte
  bära över").

**Friheter.** Att alla mätningar görs på samma planet är ett val som gör
jämförelser renare men döljer hur mycket terrängen betyder.

---

## 5.4 Den bitidentiska banan

**I allmänhet.**

- Regressionstest med "gyllene" utdata: kör samma indata före och efter en
  ändring och jämför. I klimatmodellering är bit-för-bit-tester (samma
  resultat efter omstart, efter byte av processorantal) etablerad praxis.
  [allmän kunskap — källa behövs.]
- Strategispel med lockstep kräver samma krav mellan maskiner (Bettner &
  Terrano 2001).
- Bitidentitet över kompilatorer och plattformar är svårt: x87 mot SSE,
  sammanslagen multiplikation–addition (FMA), olika libm. [allmän kunskap —
  källa behövs; förslag: Monniaux 2008.]

**I modellen.**

- **Principen** (CLAUDE.md 4): "Bitidentisk bana är måttstocken för
  instrument- och prestandapatchar." En dynamikändring får i stället en egen
  körning med uppmätt utfall. "Instrumentering och dynamikändring blandas
  aldrig i samma commit" (princip 3).
- **Bitprovet** (`runs/takter/bitprov.sh`): fyra körningar i referensträdet
  och fyra i arbetsträdet, parallellt —
  `oppen6` 2 160 tick frö 1, `oppen6` med dygnstick 400 tick,
  `oppen6-256` 720 tick frö 2, `oppen6-utan-fauna` 400 tick — och
  utskrifterna diffas med tidtagningsraderna bortfiltrerade (`ms/tick`,
  `uppstart`, `på …s`). Noll skillnad krävs.
- **Vid tvivel även sluttillståndet bitvis:** arrayerna sparas och jämförs
  (`runs/bitprov/fore-*.npz`, `nu-*.npz`).
- **Per pass, inte bara per bana:** jämförelseverktygen kör den gamla och den
  nya vägen på samma tillstånd och jämför fält för fält (`kroppkoll.py`:
  245 897 djurtick, noll avvikelser).
- **Varför så strängt:** banorna är kaotiska. En ändring i sista biten ger
  efter några hundra tick en annan bana, och då går det inte längre att
  skilja en avsedd effekt från en oavsiktlig. Exempel: 0176:s nya betningsform
  var algebraiskt identisk men gav "flyttalsbrus som omfördelar banorna";
  0417: "Banorna divergerar, och sex frön över ett år skiljer inte ut någon
  verkan där."
- **Det bitprovet inte ser** (CLAUDE.md): en ändring som bara gjorts i en av
  två vägar (referensväg och kärna), eftersom provet mot sig självt bara
  kör den valda vägen.

**Förankring (exempel på bitlika patchar).** 0395–0397 (betets uttag,
vägkostnaden och målet), 0399 (två spatialindex), 0405–0408 (kroppen och
rörelsen i kärnor), 0416 (plantans plats som funktion). 0413 var bitlik men
gav ingen vinst och drogs tillbaka.

---

## 5.5 Brus, transienter och statistik

**I allmänhet.**

- *Inkörning* (warm-up, spin-up): en simulering som startar långt från sitt
  stationära tillstånd behöver tid innan medelvärden betyder något; data
  från inkörningen kastas. Welchs metod är ett klassiskt sätt att hitta
  gränsen. [allmän kunskap — källa behövs; förslag: Law AM (2015),
  *Simulation Modeling and Analysis*, 5:e uppl., McGraw-Hill.] Vegetations-
  och klimatmodeller kör långa spin-up-perioder av samma skäl.
- Oberoende *replikat* (frön) ger variansen; antalet som krävs växer med
  kvadraten på kvoten mellan brus och sökt effekt. [allmän kunskap — källa
  behövs; förslag: Law 2015.]
- Signifikanstest på simuleringsutfall är missvisande: med tillräckligt
  många frön blir varje skillnad "signifikant". Effektstorlek och dess
  osäkerhet är det som bär. [allmän kunskap — källa behövs; förslag: White
  JW, Rassweiler A, Samhouri JF, Stier AC, White C (2014), "Ecologists should
  not use statistical significance tests to interpret simulation model
  results", *Oikos* 123: 385–388.]
- Sneda fördelningar sammanfattas bättre med percentiler än med medelvärden.

**I modellen.**

- **Vad som gör en körning ogiltig** (`docs/scenariers-anatomi.md` 4,
  *Beslutat*): inkörningen; ett enda frö ("populationstrender kräver minst
  tre frön, dynamikändringar fem"); medel över sneda fördelningar
  ("näringspoolens medel låg åtta gånger över medianen i ett mätfall");
  kadensbyte utan prov.
- **Inkörningen är lång:** floran ställer in sig på 75–140 år, och tidigare
  mätningar vid 25 år var transienter (`TODO.md` 1, M0,
  `rapporter/2026-11-30-floran-500-ar.md`). Starten ur jämviktsmodellen
  (0272) sänkte driften i massa från 165 % till 49 % och gjorde körningen
  fyra gånger snabbare (`TODO.md` P1).
- **Ett frö säger inget om faunan:** i 0236 dog populationen ut vid månad 82,
  91, 102 och 128 i fyra frön och levde i det femte
  (`docs/scenariers-anatomi.md` 4).
- **Faunans brus är stort** (`TODO.md` 2, mätt 0390): födslarna per frö har
  sd 13 kring ett medel på omkring 28. Över fyra frön har skillnaden mellan
  två varianter sd omkring 37 mot en summa på omkring 110; "bara effekter
  över ungefär 60 % syns då på två standardavvikelser, och en effekt på 10 %
  kräver omkring 150 frön". *Förslag:* minst tolv frön i `oppen6`, och "ett
  utfall 'inom bruset' skrivs med brusets storlek".
- **Florans brus är litet:** frönas sd för produktionen 0,9 %, för kvävet
  2,2 % (`docs/varldens-skala.md` 2.4). Därför syntes veckotaktens −5 % i
  produktionen.
- **Arbetssättet** (`TODO.md` 2): korta mätningar per ändring (två frön,
  50–100 år för floran; 400 tick och fyra frön för faunan), och en lång
  utvärdering med rapport vid milstolpar (omkring 150 år, minst tre frön).

**Förankring.** Talen ovan är modellens egna.

**Friheter.** Gränserna (tre frön, fem frön, 150 år) är valda tumregler,
inte härledda ur en effektanalys.

> **Formler för referens.**
> ★ Bruset i en skillnad mellan två summor över n frön, med sd σ per frö:
> `σ_diff = σ · √(2n)`. Med σ = 13 och n = 4 blir det omkring 37.

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 5.1 | Näringens sankey: vittring och luft in, mineralisering, upptag, förna, urlakning och sediment ut, randen | sankey | KRONIKA (mätningen efter 0250, kg per månad); `invariants.nutrient_balance` ur en ny körning med `--stats` | går att göra |
| 5.2 | Termen "på väg": balansens drift och buffertarnas växt över 299 tick, som tar ut varandra | diagram | kommentaren i `nutrient_balance` (bara slutvärden; kurvan kräver ny körning på arkiverade `liten6`) | går att göra delvis |
| 5.3 | Invariantsviten som en checklista i fyra grupper | tabell/schema | `invariants.ALL_CHECKS` | måste ritas |
| 5.4 | Bitprovet: två träd, fyra körningar var, filter, diff = 0 | schema | `runs/takter/bitprov.sh` | måste ritas |
| 5.5 | Två banor som skiljer i en bit: populationen över tid i två körningar med 1e-16 skillnad i ett tal | diagram | går att framställa med `oppen6` och en störd startbit | måste köras |
| 5.6 | Florans inkörning: massan över 500 år från två starter, konvergens efter 75–140 år | diagram | `rapporter/2026-11-30-floran-500-ar.md`; körningarna under `runs/` | går att göra |
| 5.7 | Brus mot effekt: antal frön som krävs för att se en effekt av given storlek i födslarna | diagram | `TODO.md` 2 (σ = 13, medel 28) | går att göra |
| 5.8 | Fyra frön i 0236: utdöendena vid månad 82, 91, 102, 128 och det femte som lever | diagram | KRONIKA 0236, `runs/` | går att göra om körningarna finns |

## Ännu inte i modellen

- Konton för omlandet, så att balansen sluter på systemnivå
  (`docs/varldens-skala.md` 6.5).
- Invariant för kadavrets glesa fält (9).
- Scenariofilen som hela utgångsläget (flaggorna i den dumpade filen,
  `docs/scenariers-anatomi.md` 5, *Förslag*).
- Ett formellt protokoll för modellbeskrivning (ODD) eller dokumentation
  av provningen (TRACE); projektets motsvarighet är grunddokumenten,
  KRONIKA.md och rapporterna.

## Källor i kapitlet

- Från `refs/`: `galloway-2004` (kvävets kretslopp, som exempel på en
  budget).
- Saknas och behövs (allmän kunskap): Roache 1998; Sargent 2013; Oreskes
  m.fl. 1994; Meyer 1992; Grimm m.fl. 2014 (TRACE); O'Neill 2014; Matsumoto
  & Nishimura 1998; Peng 2011; Sandve m.fl. 2013; Lorenz 1963; Monniaux
  2008; Bettner & Terrano 2001; Law 2015; White m.fl. 2014; Patankar 1980;
  LeVeque 2002.


---

# Kapitel 5 (Knowing That It Is Right) — källpass 6 december 2026

Kapitlet: `book/chapters/05-knowing-it-is-right.tex` (219 rader, radnummer
nedan avser den filen). Arbetsfiler: `k05/` (hämtat i `k05/dl/`, text i
`k05/txt/`, Crossrefposter i `k05/cr/`). Klientnamn vid all hämtning:
`kallpass/1.0 (bibliographic check)`. Modellrutornas tal är inte prövade.

Kapitlet citerar sexton nycklar; listan i uppdraget stämmer mot .tex-filen.
`white-2014` står i *Oikos* 123(4): 385–388 (Crossref, DOI
10.1111/j.1600-0706.2013.01073.x) — inte i PLoS ONE. Posten i
`book-extra.bib` är rätt.

## 1. De redan citerade källorna, ställe för ställe

### roache-1998a, roache-1998b, sargent-2013 — rad 14–19

Meningen: *Verification* frågar om programmet löser ekvationerna rätt,
*validation* om modellen liknar världen; "In a phrase that Patrick Roache
made standard, following Barry Boehm and Frederick Blottner, the first is
solving the equations right and the second is solving the right equations."

- **roache-1998a** (boken): läsnivå **post**. Ingen fri fulltext.
  **EJ PRÖVAD.** I andra hand: Oberkampf & Trucano (SAND2002-0529, s. 8)
  skriver "verification is primarily a mathematics issue; validation is
  primarily a physics issue [278]", där [278] är Roaches bok (referenslistan,
  samma rapport) [läst i fulltext hos Oberkampf & Trucano; Roache själv andra
  hand]. Det belägger åtskillnaden hos Roache, inte ordalydelsen "solving the
  equations right".
- **roache-1998b** (AIAA Journal): läsnivå **post**. arc.aiaa.org gav 403.
  **EJ PRÖVAD.** Postens `verifiedat` säger att orden "following Boehm and
  Blottner" setts "through search in a hosted copy" — det är inte belägg
  enligt det här passets regler. Kedjan Roache → Boehm/Blottner är alltså
  fortfarande oläst.
- **sargent-2013**: läsnivå höjd **post → sammanfattning**. Utgivarens sida
  (link.springer.com/article/10.1057/jos.2012.20) lämnar ut sammanfattning
  och referenslista; resten är betalvägg. Föregångaren med samma titel,
  Sargent 2010 (WSC, ny post `sargent-2010`), är läst i fulltext.
  - Åtskillnaden verifiering/validering: **STÄMMER** (i föregångaren, s. 166:
    "Model verification is often defined as 'ensuring that the computer
    program of the computerized model and its implementation are correct'
    … Model validation is usually defined to mean 'substantiation that a
    computerized model within its domain of applicability possesses a
    satisfactory range of accuracy consistent with the intended application
    of the model' (Schlesinger et al. 1979)") [läst i fulltext, sargent-2010].
  - Frasen "solving the equations right / the right equations" och namnen
    Roache, Boehm, Blottner: **GÅR INTE ATT FINNA.** Sargent 2010 innehåller
    inget av orden (hela texten sökt), och referenslistan till 2013 års
    artikel på utgivarens sida har varken Roache, Boehm eller Blottner
    [läst]. Sargent bär alltså första halvan av stycket, inte frasen.

### galloway-2004 — rad 30–34

Läsnivå **fulltext** (`refs/galloway-2004.pdf`, fanns).

- "The global nitrogen budget, with its entries for lightning, bacteria,
  fertiliser factories and rivers": **STÄMMER.** Tabell 1, s. 159–160,
  "Global Nr creation and distribution, Tg N yr⁻¹": Lightning 5,4;
  BNF-terrestrial 120/107/98; BNF-marine 121; Haber-Bosch 0/100/165;
  BNF-cultivation; Fossil fuel combustion; "Riverine fluxes" (1860 / tidigt
  1990-tal / 2050) [läst i fulltext].
- Förbehåll för meningen före (rad 30–32, "a remainder that should be
  nought"): Galloways budget sluts inte mot noll genom mätning. Det som
  inte återfinns i floderna *tilldelas* lagring och denitrifikation: "The
  remainder of the Nr inputs not accounted for in riverine export were
  stored, emitted to the atmosphere as N2, or transported to the oceans via
  the atmosphere" (s. 170) [läst i fulltext]. Se punkt 5.1 nedan.

### meyer-1992 — rad 75–78

Läsnivå höjd **post → fulltext** (författarens sida, skanning av
tidskriftens sidor 40–51; sparad).

- "Checking such statements while the program runs is an old idea in
  software, sometimes called design by contract": **STÄMMER, med två
  förbehåll.** (a) Körtidskontrollen finns: avsnittet "Monitoring
  assertions" (s. 46) beskriver kompileringsval från "no assertion checking"
  till "all assertions", och "Assertion monitoring, then, is a way to call
  the developer's bluff by checking what the software does against what its
  author thinks it does." Men hos Meyer är kontraktet i första hand en
  *specifikation*; övervakningen under körning är valfri ("assertions are
  monitored at runtime, depending on programmer wishes", s. 43). (b) "old
  idea": rutan om historiken (s. 43) för påståendena tillbaka till Floyd
  1967, Hoare 1969 och Dijkstra 1976, och säger att klassinvarianten "comes
  directly from Hoare's data invariants"; själva namnet *design by contract*
  är Meyers och Eiffels [läst i fulltext].

### grimm-2014 — rad 78–79

Läsnivå **post**. sciencedirect.com gav 403; ingen annan värd prövad.
**EJ PRÖVAD.** Crossref bekräftar bara titeln ("… documenting model
development, testing, and analysis using TRACE"), *Ecological Modelling*
280: 129–139 [bara bibliografiskt belagd]. Meningen i kapitlet säger inte
mer än titeln gör, så risken är liten, men "their own tradition" är en
skärpning som ingen läst text bär.

### oneill-2014, matsumoto-1998 — rad 104–107

- **oneill-2014**: läsnivå höjd **post → fulltext** (fanns i
  `refs/inkommande/`). **STÄMMER.** Tryckt s. 7 (pdf-s. 9): "because the
  algorithms that we are concerned with are deterministic, their behavior is
  governed by their inputs, thus they will produce the same stream of
  'random' numbers from the same initial conditions … This deterministic
  behavior is valuable in a number of fields, as it makes experiments
  reproducible. As a result, the parameters that set the initial state of
  the generator are usually known as the seed." [läst i fulltext]
- **matsumoto-1998**: läsnivå höjd **post → fulltext** (författarnas
  förtryck, 26 s., "to appear … Early in 1998"; sparad). **STÄMMER, svagt.**
  Artikeln handlar om perioden (2^19937 − 1, sammanfattningen) och
  ekvidistributionen; fröet nämns bara tekniskt: "sgenrand(seed) set initial
  values to the working area of 624 words" (bilaga C, förtryckets s. 22) och "the choice of an
  initial seed does not affect the randomness for the whole period"
  (förtryckets s. 10, strax före avsnitt 3) [läst i fulltext]. Som belägg för "long
  sequence" duger den; för "the same seed gives the same sequence" är
  O'Neill och L'Ecuyer & Simard (ny, nedan) de som säger det rakt ut.

### peng-2011, sandve-2013 — rad 107–110

Meningen: "Repeating a run also takes the same program, the same libraries,
the same order of the random draws and the same floating-point operations."

- **peng-2011**: läsnivå höjd **post → fulltext** (författarmanuskriptet i
  PMC, PMC3383002, via NCBI E-utilities; hela texten läst). **AVVIKER.**
  Peng handlar om att *publicera* kod och data ("The standard of
  reproducibility calls for the data and the computer code used to analyze
  the data be made available to others") och om tidskriftens
  reproducerbarhetsgranskning. Orden seed, random, library, version och
  floating point förekommer inte i texten [läst i fulltext]. Peng bär
  ingenting av meningens fyra led.
- **sandve-2013**: läsnivå höjd **post → fulltext** (fanns). **STÄMMER för
  två led, GÅR INTE ATT FINNA för två.**
  - samma program: regel 4, s. 2: "only that exact state of the script may
    be able to produce that exact output, even given the same input data
    and parameters" [läst].
  - samma bibliotek: regel 3, s. 2: "In order to exactly reproduce a given
    result, it may be necessary to use programs in the exact versions used
    originally … a given program may again have specific requirements to
    other installed programs/packages, or dependencies to specific operating
    system components" [läst]. ("Libraries" står inte; "programs/packages"
    gör det.)
  - fröet: regel 6, s. 2–3: "given the same initial seed, all random numbers
    used in an analysis will be equal, thus giving identical results every
    time it is run" [läst].
  - dragens ordning och flyttalsoperationerna: står inte i Sandve.
  Dessa två led bärs i stället av Salmon m.fl. 2011 (ordningen) och
  Monniaux 2008 / Goldberg 1991 (flyttalen), se avsnitt 2.

### cime-testing, rosinski-1997 — rad 136–138

Meningen: "In climate modelling it is established practice to demand
identical bits after a restart or a change in the number of processors."

- **cime-testing**: läsnivå höjd **post → fulltext** (sidan hämtad i dag,
  titel "System Testing — CIME master documentation"). **STÄMMER** för vad
  testerna kräver: ERS "Exact restart from startup"; ERP "PES counts hybrid
  (OPENMP/MPI) restart bit-for-bit test from startup"; PEM "Modified PE
  counts for MPI(NTASKS) bit-for-bit test"; PET "Modified threading OPENMP
  bit-for-bit test"; REP "Reproducibility: Two identical initial runs are
  bit-for-bit" [läst i fulltext]. Sidan är en infrastrukturs
  testförteckning (CESM och E3SM); att det är "established practice in
  climate modelling" står inte där. Det ledet bärs av Baker m.fl. 2015
  (ny): "achieving BFB identical results has been quite important to the
  climate community" (s. 2831).
- **rosinski-1997**: läsnivå **sammanfattning** (oförändrad;
  epubs.siam.org gav 403). **GÅR INTE ATT FINNA** i sammanfattningen:
  den handlar om hur avrundningsstora begynnelsefel växer i NCAR CCM2 och
  om en valideringsstrategi "for codes ported to new computing
  environments" — inte om omstart eller processorantal [läst
  sammanfattningen, Crossref]. Rosinski hör hemma vid nästa mening
  (kompilatorer och maskiner) eller vid kaosmeningen på rad 110–112.

### monniaux-2008 — rad 138–140

Läsnivå höjd **post → fulltext** (arXiv cs/0701192v5, fanns). **STÄMMER.**
Sammanfattningen (s. 1): "semantics may change according to many factors
beyond source-code level, such as choices made by compilers"; s. 14: "the
same program may give different results when compiled on 32-bit and 64-bit
'PCs' (or even the same machine, depending on whether one compiles in
32-bit or 64-bit mode) because of the difference in the default
floating-point subsystem used"; s. 12 om dubbel avrundning (x87:s 80 bitar
avrundade till double); s. 18 om att sin() ger olika svar på olika
processorer och bibliotek [läst i fulltext; sidorna är arXiv-versionens].

### law-2015, randall-2007 — rad 171–174

Meningen: inkörningens data kastas; "vegetation and climate models are spun
up for centuries for this reason".

- **law-2015**: läsnivå **post**. Boken finns inte fritt. **EJ PRÖVAD.**
  (Uppvärmningsperioden och Welchs metod är Laws kapitel om utdataanalys
  enligt uppdraget; ingen sida har setts.)
- **randall-2007**: läsnivå höjd **post → fulltext** (fanns). **STÄMMER för
  klimatmodellerna:** avsnitt 8.2.7, s. 607: "The model is integrated for a
  few centuries using constant pre-industrial radiative forcing, allowing
  the coupled system to partially adjust to this forcing … After this
  spin-up integration, the pre-industrial control is started" [läst i
  fulltext]. **GÅR INTE ATT FINNA för vegetationsmodellerna:** Randall
  säger inget om dem. Den införda `smith-2001` gör det (s. 627): "Each
  model was run from 'bare ground' for a period of 2000 simulation years,
  the maximum needed to achieve an equilibrium solution" [läst i fulltext, ur
  textfilen från ett tidigare pass]. Notera också att Randall säger "partially
  adjust" och att full jämvikt bedöms onödig — inkörningen är där inte
  "until the averages mean something" utan en vald kompromiss.

### white-2014 — rad 176–179

Läsnivå **post**. nsojournals.onlinelibrary.wiley.com gav 403. **EJ
PRÖVAD.** I andra hand: Lee m.fl. 2015, bilaga B: "A large sample size can
easily classify a minute difference as being significant. Thus, many (in
the ABM field and outside) argue for greater attention paid towards the
effect size itself … (Coe 2002; Ziliak & McCloskey 2008, 2009; Sullivan &
Feinn 2012; White et al. 2013; Troitzsch 2014)" [läst i fulltext hos Lee;
White andra hand]. Det stöder kapitlets återgivning i sak. Lee anger 2013
(nätpubliceringen); häftet är 2014.

### Utfallet i tal

Sexton källor. Läsnivå nu: nio i fulltext (cime-testing, galloway-2004,
matsumoto-1998, meyer-1992, monniaux-2008, oneill-2014, peng-2011,
randall-2007, sandve-2013), två på sammanfattningsnivå (rosinski-1997;
sargent-2013, vars föregångare sargent-2010 är läst i fulltext), fem
olästa (grimm-2014, law-2015, roache-1998a, roache-1998b, white-2014).

Domar per källa: STÄMMER 6 (galloway, meyer, oneill, matsumoto, cime,
monniaux; meyer och cime med förbehåll, matsumoto svagt); DELAD DOM 3
(randall: stämmer för klimatet, går inte att finna för vegetationen;
sargent: stämmer för åtskillnaden, går inte att finna för frasen; sandve:
stämmer för två led av fyra); AVVIKER 1 (peng); GÅR INTE ATT FINNA 1
(rosinski, i sammanfattningen); EJ PRÖVAD 5 (roache-1998a, roache-1998b,
grimm-2014, law-2015, white-2014).

## 2. Underlag ur nya källor, per ämne

### Verifiering och validering (rad 13–20)

- AIAA:s definitioner (AIAA G-077-1998), återgivna av Oberkampf & Trucano:
  "Verification: The process of determining that a model implementation
  accurately represents the developer's conceptual description of the model
  and the solution to the model. Validation: The process of determining the
  degree to which a model is an accurate representation of the real world
  from the perspective of the intended uses of the model." (SAND2002-0529,
  s. 14) [läst i fulltext]
- "verification is primarily a mathematics issue; validation is primarily a
  physics issue [278]" (s. 8), och "As Roache [278] lucidly points out,
  verification is a mathematics and computer science issue; not a physics
  issue" (s. 18) [läst i fulltext; Roache andra hand].
- "one cannot prove that complex computer codes have no errors. Likewise,
  models of physics cannot be proven correct, they can only be disproved.
  Thus, V&V activities can only assess the correctness or accuracy of the
  specific cases tested." (s. 15) [läst i fulltext] — bär kapitlets
  slutstycke (rad 214–219) bättre än något som nu citeras.
- Rapporten nämner varken Boehm eller frasen "solving the equations right"
  (hela texten sökt) [läst]. Frederick Blottner och Patrick Roache tackas
  som granskare: "Frederick Blottner … of Sandia National Laboratories,
  Patrick Roache consultant" (s. 5, Acknowledgements) [läst].
- Baker m.fl. 2015, s. 2829: "validation focuses on how well the model
  represents the real world phenomena that are being modeled, and
  verification involves determining whether the implementation of a model
  is correct and matches the intended description and assumptions for the
  model" [läst i fulltext].

### Fel som inte syns (rad 8–11)

- Hatton 1997, sammanfattningen: i experiment T2 (oberoende
  implementationer av samma algoritmer på samma indata, seismisk
  databehandling) "the degree of agreement gradually degenerated from 6
  significant figures to 1 significant figure during the computation", och
  orsaken läggs "squarely at the door of software failure". T1: fel i
  gränssnitt "at the rate of one in every 7 interfaces on average in
  Fortran, and one in every 37 interfaces in C". Experimenten gjordes
  1990–1994. [läst i fulltext, författarens version daterad 2 april 1997]
  Nio paket jämfördes i T2 ("The 9 individual packages", avsnittet om T2)
  [läst].

### Påståenden prövade under körning (rad 75–79)

- Wilson m.fl. 2014, s. 3: "Experienced programmers add assertions to
  programs to check their operation … An assertion is simply a statement
  that something holds true at a particular point in a program"; s. 4:
  "Assertions can make up a sizeable fraction of the code in well-written
  applications, just as tools for calibrating scientific instruments can
  make up a sizeable fraction of the equipment in a lab. These assertions
  serve two purposes. First, they ensure that if something does go wrong,
  the program will halt immediately … Second, assertions are executable
  documentation" [läst i fulltext]. Jämförelsen med kalibreringsverktyg
  ligger nära kapitlets "instrument".

### Fröet och generatorn (rad 104–107)

- L'Ecuyer & Simard 2007, s. 2 (artikel 22): slumptal är oftast "the output
  of a small computer program which, from a given initial value called the
  seed, produces a deterministic sequence of numbers that are supposed to
  imitate typical realizations of independent uniform random variables …
  Since they have a deterministic and periodic output, it is clear a priori
  that they do not produce independent random variables in the mathematical
  sense and that they cannot pass all possible statistical tests of
  uniformity and independence" [läst i fulltext]. Det är den rakaste källan
  till kapitlets två första meningar i avsnittet.
- O'Neill 2014, tryckt s. 5 (pdf-s. 7): "Any deterministic algorithm
  executed using finite memory must have finitely many states, and thus any
  random number generation algorithm must have a fixed period" [läst i
  fulltext].

### Dragens ordning (rad 107–110 och modellrutan rad 122–127)

- Salmon m.fl. 2011, s. 1: en konventionell generator är en
  tillståndsövergång s(n+1) = f(s(n)), och "the procedure is fundamentally
  serial: each value depends on the previous one"; s. 2: "Counter-based
  PRNGs are ideally suited to parallel computation because they break the
  sequential dependence between output values", och nyckel och räknare kan
  härledas ur tillämpningens eget tillstånd ("particle identifier, voxel
  number, data block identifier, grid index"); senare: "counter-based PRNGs
  can easily provide the same per-atom random forces on all the processors
  with copies of that atom by using the atom identifier and timestep value"
  [läst i fulltext]. Det är den etablerade formen av det modellrutan
  beskriver på rad 125–127 (platsen ur plantans identitetsnummer), och det
  belägger att ordningen spelar roll för en vanlig generator.

### Flyttalen (rad 107–110, 138–140 och modellrutan rad 159–161)

- Goldberg 1991 (införd nyckel, nu läst i Suns redigerade omtryck),
  avsnittet Languages and Compilers: "Due to roundoff errors, the
  associative laws of algebra do not necessarily hold for floating-point
  numbers. For example, the expression (x+y)+z has a totally different
  answer than x+(y+z) when x = 10^30, y = -10^30 and z = 1 (it is 1 in the
  former case, 0 in the latter)"; avsnittet Optimizers: "optimizers should
  be extremely cautious when applying algebraic identities that hold for
  the mathematical real numbers to expressions involving floating-point
  variables" [läst i fulltext, omtrycket]. Det är belägget för att en
  algebraiskt identisk omskrivning ändrar avrundningen (modellrutan, rad
  159–161).
- Goldberg, inledningen till Rounding Error: med IEEE-standarden gäller
  "when a program is moved from one machine to another, the results of the
  basic operations will be the same in every bit if both machines support
  the IEEE standard" [läst]. Det gäller de *enskilda* grundoperationerna;
  Monniaux (s. 12–18) visar varför hela program ändå skiljer sig.
- Hong m.fl. 2013, sammanfattningen: en global atmosfärsmodell prövad på
  "10 different computer systems having different central processing unit
  (CPU) architectures or compilers. There exist differences in the results
  for different compilers, parallel libraries, and optimization levels,
  primarily a result of the treatment of rounding errors by the different
  software systems"; spridningen mellan systemen är i säsongsprognoser
  "comparable to the ensemble spread due to the differences in initial
  conditions" [läst sammanfattningen, Crossref].

### Den bitidentiska banan i klimatmodellerna (rad 135–140)

Allt ur Baker m.fl. 2015 [läst i fulltext]:

- s. 2829: "CESM simulations are expected to produce BFB reproducible
  output on the same machine and processor counts when the CESM version and
  parameters are 'identical'." (Märk: "same … processor counts". CIME:s
  PEM- och ERP-tester kräver mer än så; de två källorna säger inte samma
  sak om processorantalet.)
- s. 2831: "achieving BFB identical results has been quite important to the
  climate community (Easterbrook and Johns, 2009; Pipitone and Easterbrook,
  2012). If changes in the source code or software and hardware environment
  yield BFB results to the previous version, then this verification step is
  trivial."
- s. 2831: "in the context of porting the code to a new machine
  architecture, machine-rounding level changes can propagate rapidly in a
  climate model (Rosinski and Williamson, 1997). In fact, changes in
  hardware, software stack, compiler version, and CESM source code can all
  cause round-off level or larger changes in the model simulation results".
- s. 2829–2830: när bitlikheten bryts (ny maskin) har förfarandet varit att
  köra "a climate simulation of several hundred years (typically 400)" på
  den nya maskinen, jämföra med en betrodd maskin och låta "a senior
  climate scientist" godkänna; artikeln ersätter det med ett
  ensemblebaserat test av statistisk likhet (CESM-ECT).
- Rosinski & Williamson 1997 enligt Baker (s. 2831): de sätter "tolerances
  for rounding accumulation growth based on the growth of a small
  perturbation in the atmospheric temperature after several days"
  [andra hand].
- Wilson m.fl. 2014, s. 4, om regressionstest: tester prövar "that the
  behavior of a program doesn't change when the details are modified
  (regression tests)" [läst i fulltext] — belägg för rad 135–136.

### Inkörningen (rad 171–174)

- Klimat: Randall m.fl. 2007, s. 607, "a few centuries" (se ovan) [läst].
- Vegetation: Smith m.fl. 2001, s. 627, 2000 år från bar mark (se ovan)
  [läst i fulltext].
- Baker m.fl. 2015, s. 2830 (se ovan): 400 år för att godkänna en flytt.
- Law 2015 och Welch 1983: inte lästa [ej verifierat mot källan].

### Antalet körningar, signifikans, sneda fördelningar (rad 174–181)

Allt ur Lee m.fl. 2015 [läst i fulltext, utgivarens html; styckenummer]:

- st. 2.13: minsta antal körningar "n_min ≥ 2 (s²/δ) (t_{ν,1−α/2} +
  t_{ν,1−β/2})²", där s är utfallets standardavvikelse och δ den minsta
  skillnad i medelvärde som ska kunna påvisas. (Så står formeln på sidan.
  Den vanliga formen har δ² i nämnaren, och det är den kapitlets "the
  square of the ratio between the noise and the effect" förutsätter; sidans
  skrivning utan kvadrat ser ut som ett tryckfel men jag har inte kunnat
  pröva det mot en annan källa [ej verifierat mot källan].)
- st. 2.2: snabba modeller lockar till "far greater sample counts thereby
  increasing the sensitivity of statistical tests possibly to the point of
  absurdity. That is, one might produce so many samples such that
  traditional tests expose extremely small and contextually inconsequential
  differences."
- bilaga B: "A large sample size can easily classify a minute difference as
  being significant" (med hänvisning bl.a. till White m.fl.).
- st. 2.11 och 2.14–2.16: utfallens fördelningar är ofta okända och sneda;
  t-testet är känsligt för snedhet ("the sensitivity of the traditional
  t-test to distributional skewness"), och ett rangtest (Wilcoxon,
  Mann–Whitney) föreslås som försiktigare. Att percentiler beskriver sneda
  fördelningar bättre än medelvärdet sägs inte med de orden.

## 3. Nycklar, läsnivå, sparad pdf

| nyckel | läsnivå nu | sparad fil |
|---|---|---|
| **gamla** | | |
| cime-testing | fulltext (webbsida) | — (text: `k05/txt/cime-testing.txt`) |
| galloway-2004 | fulltext | `refs/galloway-2004.pdf` (fanns) |
| grimm-2014 | post | — (403) |
| law-2015 | post | — |
| matsumoto-1998 | fulltext (förtryck) | `refs/inkommande/matsumoto-1998.pdf` (ny) |
| meyer-1992 | fulltext | `refs/inkommande/meyer-1992.pdf` (ny) |
| monniaux-2008 | fulltext (arXiv v5) | `refs/inkommande/monniaux-2008.pdf` (fanns) |
| oneill-2014 | fulltext | `refs/inkommande/oneill-2014.pdf` (fanns) |
| peng-2011 | fulltext (PMC-manuskript) | — (text: `k05/txt/peng-2011.txt`) |
| randall-2007 | fulltext | `refs/inkommande/randall-2007.pdf` (fanns) |
| roache-1998a | post | — |
| roache-1998b | post | — (403) |
| rosinski-1997 | sammanfattning | — (403) |
| sandve-2013 | fulltext | `refs/inkommande/sandve-2013.pdf` (fanns) |
| sargent-2013 | sammanfattning | — (betalvägg) |
| white-2014 | post | — (403) |
| goldberg-1991 (införd, ej citerad i kap. 5) | fulltext (omtryck) | — (text: `k05/txt/goldberg-1991.txt`) |
| smith-2001 (införd, ej citerad i kap. 5) | fulltext (oförändrad) | — |
| **nya** | | |
| baker-2015 | fulltext | `refs/inkommande/baker-2015.pdf` |
| lee-2015 | fulltext (html) | — (text: `k05/txt/lee-2015.txt`) |
| oberkampf-2002 | fulltext (rapporten) | `refs/inkommande/oberkampf-2002.pdf` |
| sargent-2010 | fulltext | `refs/inkommande/sargent-2010.pdf` |
| wilson-2014 | fulltext | `refs/inkommande/wilson-2014.pdf` |
| hatton-1997 | fulltext (författarens version) | `refs/inkommande/hatton-1997.pdf` |
| salmon-2011 | fulltext | `refs/inkommande/salmon-2011.pdf` |
| lecuyer-2007 | fulltext | `refs/inkommande/lecuyer-2007.pdf` |
| hong-2013 | sammanfattning | — (403) |

Nio nya poster, åtta lästa i fulltext. Nio nya pdf:er sparade (sju till nya
nycklar, två till gamla: meyer-1992, matsumoto-1998). Ingen befintlig fil
skrevs över. `galloway-2004` ligger i `references.bib` och har ingen rad i
`kallor.tsv`; den står ändå i `kap05-gamla.tsv`.

`oberkampf-2002` är postad som Sandiarapporten (det som lästs), inte som
tidskriftsartikeln med samma titel (*Progress in Aerospace Sciences* 38(3):
209–272, DOI 10.1016/S0376-0421(02)00005-2, Crossref) — se avsnitt 7.

## 4. Kapitlets \note{...}

| rad | noten | läge |
|---|---|---|
| 19–20 | "Boehm 1981 and Blottner 1990 not read; the chain rests on Roache's own attribution" | **Olöst, och svagare än noten säger.** Inte heller Roache är läst (boken ofri, AIAA 403, Annual Reviews 403). Kedjan vilar alltså på en sökträff, inte på Roaches text. Det som är belagt: åtskillnaden hos Roache i andra hand (Oberkampf & Trucano s. 8, 18); förnamnen Patrick och Frederick (samma rapport, s. 5); Sargent bär inte frasen. Förslag till ordalydelse i 5.1. |
| 70 | "measured at an early patch; rerun" | Projektets egen mätning; ingen källa kan lösa den. Orörd. |

Rad 2–3 (kommentaren om utkast) är ingen \note.

## 5. Ställen där texten säger mer än källorna bär

1. **Rad 16–19, frasen och "made standard".** Ingen läst källa innehåller
   "solving the equations right". Sargent bär den inte; Roache är oläst.
   "made standard" är en skärpning utan belägg. Håller tills Roache lästs:
   *"Verification asks whether the program solves the model's equations
   correctly; validation asks whether the model resembles the world
   \parencite{sargent-2013, oberkampf-2002}. The first is a question of
   mathematics and programming, the second of physics — or, in a phrase
   usually credited to Patrick Roache, solving the equations right as
   against solving the right equations \parencite{roache-1998a,
   roache-1998b}."* och behåll noten, omskriven till "Roache not read
   either". Vill man slippa noten: stryk frasen och namnen Boehm och
   Blottner.
2. **Rad 30–35, "a remainder that should be nought" intill Galloway.**
   Galloways globala budget har ingen rest som prövas mot noll; det
   oredovisade tilldelas lagring och denitrifikation (s. 170). Håller:
   *"…present budgets: every pool and every flow in and out. The global
   nitrogen budget … is a famous example \parencite{galloway-2004}. In
   nature the entries are estimates and the remainder is assigned to
   whatever cannot be measured; in a model every entry is known, and the
   remainder should be nought."*
3. **Rad 107–110, fyra led på Peng och Sandve.** Peng bär inget led; Sandve
   bär program, versioner av yttre program och fröet. Håller: *"Repeating a
   run also takes the same program and the same versions of everything it
   depends on \parencite{sandve-2013}, the same order of the random draws,
   since each number a generator gives depends on the one before
   \parencite{salmon-2011}, and the same floating-point operations
   \parencite{monniaux-2008}."* Peng kan stå kvar bara om meningen får ett
   led om att kod och data ska lämnas ut.
4. **Rad 110–112, kaosmeningen** har ingen hänvisning. `lorenz-1963` finns
   (sammanfattningsnivå) och underlaget nämner den; för simuleringsmodeller
   särskilt bär Baker m.fl. 2015 s. 2831 ("machine-rounding level changes
   can propagate rapidly in a climate model") och Rosinski & Williamson
   (sammanfattningen). "soon differ in everything" är starkare än källorna:
   Hong m.fl. finner att spridningen växer men blir jämförbar med
   begynnelsevillkorens spridning, inte obegränsad. Håller: *"soon follow
   different histories"*.
5. **Rad 136–138, Rosinski som belägg för omstart och processorantal.**
   Rosinski handlar om avrundningsfelens tillväxt och flytt till ny maskin.
   Håller: *"In climate modelling it has been usual to demand identical
   bits after a restart or a change in the number of processors
   \parencite{cime-testing, baker-2015}. The demand is hard to meet across
   compilers and machines, where the same formula may be rounded
   differently \parencite{monniaux-2008} and a difference the size of the
   rounding grows quickly \parencite{rosinski-1997}; where it fails,
   statistical likeness takes its place \parencite{baker-2015}."* Tänk på
   att Baker säger "same machine and processor counts": kravet vid ändrat
   processorantal belägger bara CIME-sidan.
6. **Rad 172–174, "vegetation and climate models are spun up for
   centuries".** Randall bär klimatet ("a few centuries", s. 607), inte
   vegetationen. Lägg till `smith-2001` (2000 år från bar mark, s. 627),
   eller skriv *"climate models are spun up for centuries
   \parencite{randall-2007} and vegetation models for longer still
   \parencite{smith-2001}"*. Law är oläst; meningen om att inkörningens
   data kastas står tills vidare utan läst belägg.
7. **Rad 174–176, kvadraten på kvoten** har ingen hänvisning. Lee m.fl.
   2015 st. 2.13 ger formeln, men som den står på sidan saknas kvadraten på
   δ (se avsnitt 2). Citera `lee-2015` för att antalet bestäms av
   standardavvikelsen och den sökta skillnaden; kvadratlagen själv är
   läroboksstoff som ingen läst källa här uttalar.
8. **Rad 176–179, White m.fl.** oläst. Sakinnehållet (stora urval gör
   småskillnader signifikanta; effektstorleken är det som räknas) stöds av
   Lee m.fl. 2015, st. 2.2 och bilaga B. "of little use" och "every
   difference becomes significant" är kapitlets ord; lägg `lee-2015` intill
   White tills White lästs. "every difference" förutsätter att skillnaden
   inte är exakt noll — "any difference, however small" är säkrare.
9. **Rad 179–181, percentilerna** har ingen källa, och Lee säger det inte
   rakt ut (bara att t-testet är känsligt för snedhet). Antingen står
   meningen som allmän kunskap utan hänvisning, eller så stryks "better".
10. **Rad 77–78, "an old idea … sometimes called design by contract".**
    Hos Meyer är *design by contract* namnet på hans metod (1992), och
    kontrollen under körning är en valfri följd av den; det gamla är
    påståendena själva (Floyd 1967, Hoare 1969). Håller: *"Stating such
    conditions in the program and having them checked as it runs is an old
    idea in software; Bertrand Meyer built a method on it and called it
    design by contract \parencite{meyer-1992}."* (Förnamnet står på
    artikelns första sida.)
11. **Rad 78–79, "their own tradition".** Grimm 2014 är oläst; titeln bär
    "documenting model development, testing, and analysis" men inte
    "tradition". Håller: *"Ecological modellers have a format, TRACE, for
    documenting how a model was tested alongside how it was built"*.
12. **Rad 8–11, öppningen** (modellen som räknar fel går vidare och ger en
    trovärdig äng) saknar belägg och behöver kanske inget, men Hatton 1997
    är det klassiska mätta exemplet (sex signifikanta siffror blev en) och
    kan citeras där.
13. **Rad 135–136, regressionstest** saknar hänvisning; Wilson m.fl. 2014
    s. 4 bär den.

## 6. Förnamn, yrken, nationaliteter och årtal i löptexten

Kapitlets allmänna text har inga årtal, yrken, nationaliteter eller orter.
Tre förnamn (rad 16–17):

- **Patrick** Roache: belagt i Oberkampf & Trucano, s. 5 ("Patrick Roache
  consultant") [läst] och i bibliotekposten för roache-1998a.
- **Frederick** Blottner: belagt på samma ställe ("Frederick Blottner … of
  Sandia National Laboratories") [läst] och i Crossrefposten blottner-1990.
- **Barry** Boehm: bara i bibliotekposten boehm-1981 ("Boehm, Barry W.")
  [bara bibliografiskt belagd].

Att Boehms formulering gällde "the product" och Blottners "the equations"
står i postens `verifiedat` men är inte läst av någon [ej verifierat mot
källan]; kapitlets "following Barry Boehm and Frederick Blottner" säger
inte mer än Roache uppges säga.

## 7. Arbeten belagda utan post

- Oberkampf WL & Trucano TG (2002), "Verification and validation in
  computational fluid dynamics", *Progress in Aerospace Sciences* 38(3):
  209–272, DOI 10.1016/S0376-0421(02)00005-2 [Crossref; ej läst —
  rapportversionen är den lästa och postade].
- Roache PJ (1997), "Quantification of uncertainty in computational fluid
  dynamics", *Annual Review of Fluid Mechanics* 29: 123–160 — uppgiften ur
  uppdraget, inte kontrollerad mot Crossref; annualreviews.org gav 403
  [ej verifierat mot källan].
- Schlesinger m.fl. 1979 (SCS-terminologin), Floyd 1967, Hoare 1969,
  Dijkstra 1976, Easterbrook & Johns 2009, Pipitone & Easterbrook 2012,
  Clune & Rood 2011, Stouffer m.fl. 2004: nämnda i lästa källor, inte
  slagna [andra hand].
- Lorscheid m.fl. 2012 (CMOT, DOI 10.1007/s10588-011-9097-3) och Merali
  2010 (*Nature* 467: 775–777): utgivarens sidor gav bara förhandsvisning;
  ingenting läst, ingen post.
- Thiele m.fl. 2014 (JASSS 17(3) 11): sidan hämtad (`k05/dl/`), men den bär
  inget kapitlet säger; inte läst, ingen post.
- Welch 1983, Railsback & Grimm 2012, L'Ecuyer 2001: inte sökta.

## 8. Spärrade för automatisk klient — hämtas för hand

Om filen är fri för en människa är inte prövat där det inte sägs.

| källa | länk | vad som hände |
|---|---|---|
| white-2014 | https://nsojournals.onlinelibrary.wiley.com/doi/10.1111/j.1600-0706.2013.01073.x | 403 |
| grimm-2014 | https://www.sciencedirect.com/science/article/pii/S0304380014000611 | 403 |
| roache-1998b | https://arc.aiaa.org/doi/10.2514/2.457 | 403 |
| rosinski-1997 | https://epubs.siam.org/doi/10.1137/S1064827594275534 | 403 |
| sargent-2013 | https://link.springer.com/article/10.1057/jos.2012.20 | betalvägg (sammanfattning och referenser syns) |
| hong-2013 | https://journals.ametsoc.org/view/journals/mwre/141/11/mwr-d-12-00352.1.xml | 403 |
| Roache 1997 | https://www.annualreviews.org/doi/10.1146/annurev.fluid.29.1.123 | 403 |
| Lorscheid m.fl. 2012 | https://link.springer.com/article/10.1007/s10588-011-9097-3 | förhandsvisning |
| Merali 2010 | https://www.nature.com/articles/467775a | förhandsvisning |

Viktigast att hämta för hand: **white-2014** (enda belägget för rad
176–179) och **roache-1998b** (löser noten på rad 19–20). Ofria böcker:
roache-1998a, law-2015.
