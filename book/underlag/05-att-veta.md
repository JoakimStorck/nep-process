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
