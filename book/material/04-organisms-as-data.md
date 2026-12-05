# 04 Organismer som data — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

Hur trehundratusen plantor och hundra djur ryms i en dator och räknas på en
bråkdel av en sekund: som kolumner av tal i stället för som objekt, med en
identitet som aldrig återanvänds, ett grannskap som slås upp lokalt, och en
långsam men begriplig referensväg bredvid en snabb kärna som måste ge samma
bitar. Och hur man vet var tiden går innan man försöker spara den.

---

## 4.1 En ontologi för växt och djur

**I allmänhet.**

- Objektorienterade simuleringar ger ofta varje art eller typ en egen klass.
  Alternativet är en gemensam beskrivning där skillnaden ligger i värdena på
  ett antal egenskaper — samma tanke som *egenskapsbaserad ekologi*
  (functional traits). [allmän kunskap — källa behövs; förslag: McGill BJ,
  Enquist BJ, Weiher E, Westoby M (2006), "Rebuilding community ecology from
  functional traits", *TREE* 21: 178–185; Violle C m.fl. (2007), "Let the
  concept of trait be functional!", *Oikos* 116: 882–892.]
- Spelmotorernas *entity-component-system* bygger en entitet ur
  komponenter i stället för ur en klasshierarki. [allmän kunskap — källa
  behövs; förslag: Martin A (2007), "Entity Systems are the future of MMOG
  development", blogg *T-machine*; Nystrom 2014, kapitlet "Component".]

**I modellen.**

- **Manifestets princip** (`README.md`, Grundprinciper 1): "Världen innehåller
  inte 'agenter och resurser'. Den innehåller organismer och abiotisk
  materia." Det som skiljer en växt från ett rovdjur "är inte vilken klass den
  tillhör. Det är värdet på dess kapacitetsprofil."
- **Delar som är gemensamma i dag:**
  - en store och en id-rymd för flora och fauna (`organism_store.py`,
    `_organism_id_counter`; två räknare "ger kollisioner som korrumperar
    id->slot-uppslag");
  - strukturandelen, samma tal för ved och ben (`store.structure`), som styr
    energitäthet, betningsutbyte och nedbrytning;
  - spatialindexet, invariantsviten och kadavret/förnan som dödsfallets mål.
- **Det som inte är gemensamt, ärligt sagt:**
  - `store.kind` (0 djur, 1 flora) står som "tillfällig migrationsflagga";
  - florans hela tillstånd ligger i store (*source of truth*), medan faunans
    ligger i objekt (`Agent`, `Body` i `agent.py`) som store speglar
    (`OrganismStore`, klassens docstring; invarianten
    `check_body_store_mirror`);
  - kapacitetsfälten (`mobility`, `uptake_capacity`, `attack_capacity` …) är
    till stor del skrivna men inte lästa. `mobility` "har fortfarande ingen
    läsare och hör till Steg 6b" (`write_agent`).
- **Arvet** (`README.md`, "Genomet"): traitsemantiken ägs av `phenotype.py`,
  mutation och arv av `genetics.py`. Floran förökar sig asexuellt med
  mutation, djuren sexuellt med rekombination. Store har plats för 32
  egenskaper per organism (`n_traits = 32`). Djurens beslut fattas av ett
  litet neuronnät per individ (`ParamBank`, `MLPGenome` i `population.py`).
- **Vad en modellplanta motsvarar** (genet, skott eller tuva) är ett öppet
  beslut (A8, `TODO.md`), och det avgör vad "plantor per m²" ska jämföras
  med.

**Friheter.** Att faunan bär sitt tillstånd i objekt är en kvarleva av
migrationen, inte ett val (P12 E5, kapitel 4.5–4.6).

**Vägval.** Faserna i `README.md` (Fas 0–5): store infördes som spegel av
objekten, floran flyttades in först, faunan "gradvis". E5, att faunans fält
flyttar till store, väntar på att besluten blir en kärna
(`docs/varldens-skala.md` 2.5).

---

## 4.2 Kolumner i stället för objekt

**I allmänhet.**

- *Array of structures* (AoS, ett objekt per individ) mot *structure of
  arrays* (SoA, en array per fält): ett pass som läser två fält över alla
  individer läser i SoA bara de två arrayerna, sammanhängande i minnet, och
  processorns cache och vektorinstruktioner (SIMD) kan användas fullt.
  [allmän kunskap — källa behövs; förslag: Drepper U (2007), "What every
  programmer should know about memory" (teknisk rapport); Fabian R (2018),
  *Data-Oriented Design*; Acton M (2014), "Data-Oriented Design and C++",
  CppCon.]
- Samma skäl ligger bakom kolumnorienterade databaser. [allmän kunskap —
  källa behövs; förslag: Stonebraker M m.fl. (2005), "C-Store: a
  column-oriented DBMS", *VLDB*.]
- I Python är skillnaden större än i kompilerade språk, eftersom varje
  attributläsning och varje funktionsanrop kostar tiotals nanosekunder;
  numpy flyttar slingan till C. [allmän kunskap — källa behövs; förslag:
  Harris CR m.fl. (2020), "Array programming with NumPy", *Nature* 585:
  357–362.]

**I modellen.**

- **`OrganismStore`** (`organism_store.py`) är en dataclass av arrayer, en
  per fält: `id`, `alive`, `pos_x`, `pos_y`, `cell_idx`, `mass`, `structure`,
  `traits` (n × 32), och florans egna (`flora_root_mass`, `flora_kol`,
  `flora_reserve`, `flora_leaf_deficit`, `flora_lifespan` …).
- **Fyra indexdomäner** (modulens kommentar `_NON_SLOT_ARRAYS`):
  slotindexerade (längd = kapaciteten), cellindexerade (längd = antalet
  celler), glest cellvisa (längd = antalet bebodda celler) och id-indexerade.
  "Nya fält som inte är slotindexerade MÅSTE läggas till här", och
  `check_array_domains` prövar det.
- **Regeln för heta pass** (CLAUDE.md): numpy-operationer över
  slotdelmängder, inga Python-slingor över `range(store.n)`. Loopar per
  organism tolereras bara för sällsynta händelser. Florans födslar och
  dödsfall är inte längre sällsynta (~160 och ~190 per tick i en profil,
  `docs/varldens-skala.md` 2.4).
- **Aktiva delmängder** byggs en gång per tick och är oföränderliga under
  ticken (`Population._flora_slots`, cachad; `README.md`, "Aktiva delmängder och
  ticksemantik").
- **"Enkla organismer är billiga"** (`README.md` 3): en organism utan en
  kapacitet ska inte ens beröra passet för den.

**Förankring (mätt).**

- Sådden vid 1024² gjordes planta för planta i Python och tog 93 % av en
  uppstart på 124 s; som arrayer i ett svep, med samma slumptal i samma
  ordning, 37 s och efter 0301 28 s, "bit för bit samma store"
  (`docs/varldens-skala.md` 9.1).
- Mikroprov 5 december (2.5): räkningen för ett djur kostar 0,45 µs i
  Python, 0,57 µs som kompilerad kärna anropad per djur och 0,012 µs som
  kärna över alla djur med tillståndet i arrayer — "arrayvägen är 40 gånger
  snabbare".
- Mikrobenchfynd värda att minnas (CLAUDE.md): `np.empty` är i praktiken
  gratis (lat allokering), `np.take(out=)` var långsammare än fancy
  indexing.

**Friheter.** Florans fält lagras i float32 där precisionen räcker och i
float64 där de är källa eller sänka i näringsbalansen (`flora_reserve`,
"float32 skulle kräva samma nedåtavrundningsdans som massan").

---

## 4.3 Identitet och plats

**I allmänhet.**

- Minnespooler återanvänder platser (slots) för att undvika allokering;
  då måste platsen skiljas från identiteten, annars förväxlas en ny individ
  med den som dog. Spelmotorer använder "generational indices" eller
  handtag med samma syfte. [allmän kunskap — källa behövs; förslag: Nystrom
  2014, kapitlet "Object Pool"; Gregory 2018.]
- En deterministisk hashfunktion av identiteten kan ge en individ stabila
  slumpmässiga egenskaper utan att förbruka slumptalsströmmen. [allmän
  kunskap — källa behövs; förslag: Steele GL, Lea D, Flood CH (2014), "Fast
  splittable pseudorandom number generators", *OOPSLA* (SplitMix64).]

**I modellen.**

- **Slot och id är två begrepp** (CLAUDE.md, princip 5; `README.md`, "Slotindex
  och organism-ID"): slotindex återanvänds, organism-id aldrig. "Kod som
  följer en individ över tid använder id." Lediga slotar ligger i
  `free_slots`; uppslaget id → slot (`id_to_slot_arr`) byggs först när det
  läses (0399), och "dess enda läsare är invariantsviten".
- **Invarianter** (`invariants.py`): `check_slot_bookkeeping` (lediga slotar
  unika och inte levande), `check_identity` (id unika bland levande),
  `check_agent_store_binding` (djurets objekt pekar på rätt slot).
- **Plats och cell:** `cell_idx` är en cache av positionen och "en invariant,
  inte ett fält som uppdateras opportunistiskt" (`README.md`), prövad av
  `check_cell_idx`.
- **Plantans plats** (0416–0417):
  - 0416: platsen blev en funktion av id, likformig i cellens sexhörning
    (`grid_karnor.plantans_plats`, splitmix64 med salter). "Id återanvänds
    aldrig, så plantan står still hela livet, och inget behöver skrivas vid
    födseln." Bitlik, eftersom ingen i modellen läste platsen.
  - 0417: fröet får sin landningspunkt i `pos_x`/`pos_y`; platsen lagras i
    float32, och en punkt som avrundningen för över en cellgräns dras mot
    mitten (`_flora_plats32`). Behövdes ingen gång på 400 000 provpunkter.
    Dynamikändring: plantorna blev 1,8 % fler, eftersom färre frön föll i
    moderns egen cell (27,5 % mot 32,9 %).
- **Över randen** får en invandrare nytt id; en utvandrare lämnar modellen
  med sitt (`docs/varldens-skala.md` 5.3).

**Friheter.** Plantans plats inom cellen påverkar ännu inte rotarean
(`docs/vaxternas-livscykel.md` 3.3, *Förslag* 10.12).

---

## 4.4 Grannskap och lokal perception

**I allmänhet.**

- Att hitta grannar genom att jämföra alla par kostar O(n²). Simuleringar
  delar rummet i celler (cellistor i molekyldynamik, spatial hashing i
  spel) eller använder träd (k-d-träd), så att sökningen bara rör de
  närmaste cellerna. [allmän kunskap — källa behövs; förslag: Allen &
  Tildesley 1987 (cellistor); Samet H (2006), *Foundations of
  Multidimensional and Metric Data Structures*, Morgan Kaufmann.]
- *CSR* (compressed sparse row) är det vanliga glesa formatet: en platt lista
  med medlemmar och en lista med startpositioner per grupp. [allmän kunskap —
  källa behövs; förslag: Saad Y (2003), *Iterative Methods for Sparse Linear
  Systems*, 2:a uppl., SIAM.]
- I agentbaserad modellering är lokal perception också en modellregel, inte
  bara en optimering: Reynolds boids reagerar bara på grannar inom en
  radie. [allmän kunskap — källa behövs; förslag: Reynolds 1987.]

**I modellen.**

- **Regeln** (`README.md` 8): "Det är förbjudet för biologiska pass att
  iterera globalt över alla organismer för att hitta bytesdjur, partners
  eller hot." "En predator hittar inte sitt byte för att den söker i en
  global lista — den hittar det för att de befinner sig i samma del av
  världen."
- **Spatialindexet** (`OrganismStore.rebuild_spatial_index`, 0207, 0399):
  - glest CSR över bebodda celler, ingen term som växer med antalet celler;
    uppslag med `searchsorted`;
  - två index sedan 0399, ett per rike: florans byggs bara om när floran
    ändrats (veckopasset, nya och döda plantor), faunans vid varje bygge.
    Faunans kostar 0,03 ms, florans omkring 1 ms för 270 000 plantor;
  - före 0399 sorterades 270 000 plantor om för ett hundratal djurs skull,
    1,3 ms per bygge, och bygget var "trettiotvå procent av takten vid
    256x256";
  - smutsflaggor: andra anropet per tick är en no-op när ingen flyttat
    (CLAUDE.md: "bryt inte de invarianterna");
  - `check_spatial_index` prövar att indexet stämmer med cellerna.
- **Perceptionen** (`Population._build_sector_percept`, `docs/synens-axlar.md`):
  varje cell inom räckvidden aggregeras till en av sex riktningssektorer, en
  per hexgranne, med mättnad `x / (x + K)` per cell och vikt som faller med
  avståndet. Det ersatte strålar (tolv riktningar gånger sju avstånd) som
  översamplade nära och undersamplade långt. Sikten skyms av blad och
  terräng (0375); kontaktropet når 47 m (0376, `refs/green-2020.pdf`).
- **Synvidden kostar**: budgetens mål räknar bara synvidden (0395); en
  organism utan sensing ska inte röra sensingkoden (`README.md`, "Aktiva
  delmängder").
- Speglade celler bortom randen syns i sektorfälten, men sökningen efter en
  artfrände "bara ser riktiga djur" (`docs/varldens-skala.md` 5.3).

**Friheter.** Sex sektorer är ett val som följer gittret; mättnadskonstanten
`B_sense_K` hör till `WorldParams`.

---

## 4.5 Att räkna snabbt: referensväg och kärna

**I allmänhet.**

- *Tvåspråksproblemet*: en långsam men läsbar implementation (Python) och en
  snabb (C, Fortran, eller JIT-kompilerad). Numba kompilerar en delmängd av
  Python till maskinkod via LLVM. [allmän kunskap — källa behövs; förslag:
  Lam SK, Pitrou A, Seibert S (2015), "Numba: a LLVM-based Python JIT
  compiler", *Proc. LLVM-HPC '15*.]
- Flyttalsaddition är inte associativ: summan beror på ordningen, och
  parvis summering (som numpy använder) ger mindre fel än sekventiell.
  Två korrekta implementationer kan därför skilja i sista biten. [allmän
  kunskap — källa behövs; förslag: Goldberg D (1991), "What every computer
  scientist should know about floating-point arithmetic", *ACM Comput.
  Surv.* 23: 5–48; Higham NJ (2002), *Accuracy and Stability of Numerical
  Algorithms*, 2:a uppl., SIAM; Monniaux D (2008), "The pitfalls of
  verifying floating-point computations", *ACM TOPLAS* 30(3).]
- *Differentiell testning*: två implementationer körs på samma indata och
  jämförs. [allmän kunskap — källa behövs; förslag: McKeeman WM (1998),
  "Differential testing for software", *Digital Technical Journal* 10(1).]

**I modellen.** Två mönster, båda *Byggt*:

- **Floran: numpy äger semantiken, numba ger samma resultat till 1e-16**
  (`flora_growth.py`, docstring; CLAUDE.md). Skillnaden är bibliotekens sista
  bit i `exp` och `pow` och summeringsordningen i tre skalärer. "Ändras
  passet ändras båda vägarna." `--verify-flora-growth` jämför
  (`run_headless.py`).
- **Faunan: Python äger semantiken, kärnan ska vara bitlik**
  (`kropp_karna.py` 0406, `rorelse_karna.py` 0408, `fauna_karnor.py`).
  Bitlikheten vilar på fyra saker (`kropp_karna.py`, docstring):
  1. samma operationer i samma ordning, uttryck för uttryck;
  2. `math.exp`, `math.log` och `**` går till samma libm i CPython och numba
     (`fastmath` av);
  3. Pythons `max(a, b)` och `min(a, b)` efterliknas exakt, också för NaN;
  4. slumpdragen görs utanför kärnan, i djurens ordning
     (`rng.random(k)` ger samma ström som k enskilda drag).
  Kroppens kärna tar 31 tillståndsfält, 75 parametrar och 17 indata per djur.
- **Spatialindexets kärna återskapar numpys summering bit för bit**
  (`organism_store._pairwise_sum`): under åtta element sekventiellt, upp till
  128 med åtta ackumulatorer, större block halverade. "Verifierad mot numpy
  2.4.2 på 460 000 segment"; "en framtida numpy som byter ordning fångas av
  bitprovet".
- **Jämförelseverktygen:** `runs/takter/kroppkoll.py` kör `Body.step` på
  kopior och jämför bitvis — 245 897 djurtick, 16 döda, noll avvikelser
  (`docs/varldens-skala.md` 2.5); `rorelsekoll.py`, `betekoll.py`
  (27 151 anrop, alla lika, KRONIKA 0397).
- **Fällan:** numba-cachen bakar in importerade konstanter och
  ogiltigförklaras bara när kärnans egen fil ändras. "Symptomet 1 december var
  en näringsläcka i takt med florapasset" (CLAUDE.md). Därför importerar
  kropps- och rörelsekärnan inga konstanter (`kropp_karna.py`).

**Förankring (mätt).** Kroppens kärna: 360 → 328 ms per dygn i
`oppen6-256` (0406); efterarbetet kolumnvis 369 → 355 (0407); rörelsen
392 → 363 (0408).

**Vägval.** Floran fick en kärna med 1e-16 som tolerans; faunan krävde
bitlikhet, eftersom djurens banor är kaotiska och minsta avvikelse skulle
göra bitprovet blint (kapitel 5).

---

## 4.6 Var tiden går

**I allmänhet.**

- *Amdahls lag*: om en andel p av arbetet kan snabbas upp N gånger blir hela
  vinsten `1 / ((1 − p) + p/N)`; den seriella resten sätter taket.
  [allmän kunskap — källa behövs; förslag: Amdahl GM (1967), "Validity of
  the single processor approach to achieving large scale computing
  capabilities", *AFIPS Conf. Proc.* 30: 483–485; Gustafson JL (1988),
  "Reevaluating Amdahl's law", *CACM* 31: 532–533.]
- "Förtida optimering är roten till allt ont" (Knuth), i sammanhanget: mät
  först, optimera de få procent som bär tiden. [allmän kunskap — källa
  behövs; förslag: Knuth DE (1974), "Structured programming with go to
  statements", *Comput. Surv.* 6: 261–301.]
- En profilerare som instrumenterar varje funktionsanrop förvränger tiden
  (cProfile tredubblar körtiden); andelarna är mer pålitliga än de absoluta
  talen. [allmän kunskap — källa behövs.]

**I modellen.**

- **Reglerna** (CLAUDE.md): "Mät före bygg"; "Optimera inget som inte först
  profilerats i realistisk skala"; prestandabeslut fattas på mätningar gjorda
  på den här maskinen.
- **Profilerna**, i tidsordning:
  - floran ensam, `f6-256` (0286): 127 ms per tick, varav tillväxtkärnan 43 %,
    spridningen 37 %, spatialindexet 10 % och världen 9 %
    (`docs/varldens-skala.md` 2.4);
  - `oppen6-256` med timtick efter 0398: 536 ms per simulerat dygn med 87
    djur, faunan omkring 90 %; förflyttningen 120, besluten 115, synen 77,
    kroppen 73 ms per dygn (2.3);
  - efter 0399–0412: omkring 290 ms per dygn (2.5, "Läget 5 december").
- **Världens pass är billiga:** `World.step` vid en miljon celler 0,047 ms
  (före tät näring och hydro); hydro vid 262 144 celler 0,68 ms (4, 4.1).
  Glesning av hydro är därför *Falsifierat som behov*.
- **Återvändsgränd 1 (0117–0119):** tillväxtkärnan parallelliserades med
  `prange`. Varje reduktion gjordes seriell för att bevara ordningen, och det
  lämnade fyra parallella loopar mot åtta seriella svep. "0117 gav
  ingenting. Parallellversionen är en procent långsammare än den seriella på
  tolv kärnor … Den räkningen gick att göra i förväg och gjordes inte"
  (KRONIKA 0118). Tillbakadragen i 0119.
- **Kvoter bär inte mellan maskiner** (0118): njit gav 1,27 gånger på
  referensmaskinen mot 2,12 i utvecklingsmiljön, eftersom numpys elementvisa
  operationer är SIMD-vektoriserade medan kärnan är skalär.
- **Mätordningen** (0118): vägarna kördes i samma ordning medan floran
  drev tre procent, vilket gynnade den sista med en procent — lika mycket som
  skillnaden som mättes. Ordningen alterneras sedan dess.
- **Återvändsgränd 2 (0413):** vägkostnaden samlad över alla djur. Sex
  omgångar före och efter: medel 300 mot 295 ms per dygn, "inom bruset".
  Kostnaden låg i Pythons urvalsslinga, inte i kärnanropet. Tillbakadragen;
  sektionen i KRONIKA "är hela patchen".
- **Återvändsgränd 3 (kalendern för de sovande):** att hoppa över sovande
  djur skulle spara 10–15 % och var inte bitlik, eftersom de sovande drar
  slumptal i synen och i rörelsens brus. Beslut 5 december: byggs inte
  (`docs/varldens-skala.md` 2.3).
- **E5 bedömt** (0413): en läsning genom store kostar 57–68 ns mot
  attributets 20; att flytta faunans fält till store lönar sig först när
  besluten är en kärna.

**Förankring.** Talen är modellens egna mätningar; `--pass-timing` och
`runs/takter/prof2.py`, `andel.py`, `cprof256.py`.

> **Formler för referens.**
> ★ Amdahl: `S = 1 / ((1 − p) + p/N)`. Med p = 0,5 och N = 12 blir S ≈ 1,85.
> I 0117 var den seriella andelen över hälften, alltså högst omkring 1,6
> gånger på kärnan; kärnan var halva passet, och trådstarten åt resten
> (KRONIKA 0118).

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 4.1 | Objekt mot kolumner: tre organismer som objekt och samma tre som rader i `OrganismStore`, med ett pass som läser två kolumner | schema | `organism_store.py` (fälten) | måste ritas |
| 4.2 | Slot och id: en slot som återanvänds över tid med tre olika id | schema | `alloc_slot`, `release_slot`, `_organism_id_counter` | måste ritas |
| 4.3 | Spatialindexet som CSR: bebodda celler, startpositioner, slotlista; två index per rike | schema | `rebuild_spatial_index` (docstring) | måste ritas |
| 4.4 | Sektorperceptet: hexgrannskap med sex sektorer, mot de gamla strålarna | schema | `_build_sector_percept` (docstring) | måste ritas |
| 4.5 | Referensväg och kärna: samla till arrayer → kärna → skriv tillbaka, och jämförelsen per djur och tick | schema | `docs/varldens-skala.md` 2.5 ("Vägen"); `kropp_karna.py` | måste ritas |
| 4.6 | Kostnaden per djur: Python 0,45 µs, kärna per djur 0,57, kärna över alla 0,012 | diagram | 2.5 (mikroprovet) | går att göra |
| 4.7 | Var tiden går i `oppen6-256`: staplad stapel per pass efter 0398 och vid 0412 | diagram | 2.3 (tabellen 536 ms), 2.5 | går att göra (0412 kräver uppdelning ur ny profil) |
| 4.8 | Amdahl-kurvan med 0117:s punkt | diagram | KRONIKA 0117–0119 | går att göra |
| 4.9 | Uppstartens fall vid 1024²: 124 → 37 → 28 s | diagram | `docs/varldens-skala.md` 9.1 | går att göra |

## Ännu inte i modellen

- Faunans fält i store (P12 E5) och besluten som kärna (E4).
- Kapacitetsfält med kostnader och läsare (manifestets "kapaciteter kostar",
  Steg 6b).
- Parallellism över rutor i stora världar (P8, *Förslag*).
- Plantans plats i rotarean (`docs/vaxternas-livscykel.md` 10.12).

## Källor i kapitlet

- Från `refs/`: `green-2020` (ropets räckvidd).
- Saknas och behövs (allmän kunskap): McGill m.fl. 2006; Violle m.fl. 2007;
  Martin 2007; Nystrom 2014; Drepper 2007; Fabian 2018; Acton 2014;
  Stonebraker m.fl. 2005; Harris m.fl. 2020; Steele, Lea & Flood 2014; Allen
  & Tildesley 1987; Samet 2006; Saad 2003; Reynolds 1987; Lam, Pitrou &
  Seibert 2015; Goldberg 1991; Higham 2002; Monniaux 2008; McKeeman 1998;
  Amdahl 1967; Gustafson 1988; Knuth 1974.
