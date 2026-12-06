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


---

# Kapitel 4 (Organisms as Data) — källpass 6 december 2026

Kapitlet: `book/chapters/04-organisms-as-data.tex` (224 rader, läget 0425).
Radnummer avser den filen som den stod vid passet. Arbetsfiler:
`/home/joc/.claude/jobs/67be954b/tmp/k04/` (`dl/` hämtat, `txt/` text, `cr/`
Crossref- och OpenAlex-svar, `hamtlogg.tsv` alla hämtningar med statuskod).
Klientnamn vid alla hämtningar: `kallpass/1.0 (bibliographic check)`.

Läsnivåer: **fulltext** = jag har själv läst texten på de ställen som anges
(inte nödvändigtvis hela verket); **sammanfattning** = bara abstract (eller
det inledande stycke som Crossref/OpenAlex/PubMed lämnar ut); **post** = bara
bibliografiskt belagd.

Kapitlet citerar 18 nycklar (kontrollerat mot .tex): acton-2014, allen-1987,
amdahl-1967, drepper-2007, fabian-2018, goldberg-1991, green-2020,
gregory-2018, harris-2020, higham-2002, knuth-1974, lam-2015, martin-2007,
mcgill-2006, nystrom-2014, reynolds-1987, samet-2006, violle-2007. Listan i
uppdraget stämmer med filen.

Utfall i korthet: 33 prövade ställen — 14 STÄMMER, 3 AVVIKER, 8 GÅR INTE ATT
FINNA, 8 EJ PRÖVAD. Tio av de arton källorna är lästa i fulltext, fyra i
sammanfattning, fyra är kvar som post.

**Två spärrar som styr resten.** (1) `dl.acm.org` svarade 403 (botkontroll)
på första försöket (Knuth 1974). Därmed är Knuth 1974, Amdahl 1967, Lam m.fl.
2015, Gustafson 1988, Kahan 1965, Wulf & McKee 1995 och Bentley & Friedman
1979 inte hämtade; ingen annan värd prövad för dem. (2) Internet Archives
skanning av Allen & Tildesley 1987 är utlåningsspärrad ("Item not
available" på sökningen i boken); Samet 2006 och Gregory (2:a uppl.) ligger
på samma villkor och prövades inte.

---

## 1. Redan citerade källor, ställe för ställe

### mcgill-2006 — McGill, Enquist, Weiher & Westoby, *TREE* 21: 178–185
Läsnivå nu: **sammanfattning** (PubMed E-utilities, PMID 16701083; sparad i
`k04/txt/mcgill-2006-pubmed.txt`). Elsevier, stängd enligt OpenAlex; ingen
fri kopia. Crossref har ingen sammanfattning.

| rad | kapitlets påstående | dom | källans ordalydelse |
|---|---|---|---|
| 22–25 | "the same thought as the *trait-based ecology* that describes a plant community not by its species but by …" | STÄMMER i sak, på sammanfattningsnivå | Sammanfattningen: "community ecology has lost its way by focusing on pairwise species interactions independent of the environment … should return to an emphasis on four themes …: how the fundamental niche is governed by functional traits within the context of abiotic environmental gradients". Obs.: sammanfattningen talar om samhällsekologi i allmänhet, inte särskilt om växtsamhällen. |
| 24–25 | exemplen "leaf thickness, seed size, wood density" | GÅR INTE ATT FINNA i sammanfattningen (fulltexten ej läst) | Inga enskilda egenskaper nämns i sammanfattningen. Se 2.1 för källor i `refs/` som bär exemplen. |

### violle-2007 — Violle m.fl., *Oikos* 116: 882–892
Läsnivå nu: **sammanfattning** (Crossref). Wiley, stängd enligt OpenAlex;
HAL-posten hal-02668772 har ingen öppen fil (`openAccess_bool: false`).

| rad | påstående | dom | källan |
|---|---|---|---|
| 22–25 | egenskapsbaserad ekologi som beskrivning genom egenskaper | STÄMMER i sak, på sammanfattningsnivå | "trait‐based approaches are now widely used in studies ranging from the level of organisms to that of ecosystems"; "“Functional traits” are defined as morpho‐physio‐phenological traits which impact fitness indirectly via their effects on growth, reproduction and survival, the three components of individual performance." Artikeln är en begreppsdefinition för *växters* egenskaper ("an unambiguous definition of plant trait"). |
| 24–25 | exemplen "leaf thickness, seed size, wood density" | GÅR INTE ATT FINNA i sammanfattningen | Inga enskilda egenskaper nämns. |

### martin-2007 — "Entity Systems are the future of MMOG development – Part 1"
Läsnivå nu: **fulltext** (hela inlägget). Hämtad från t-machine.org (200),
text i `k04/txt/martin-2007.txt`. Sidan: "By adam", "September 3, 2007" —
stämmer med posten. Efternamnet Martin står i kommentarfältet (andra som
hänvisar till "Adam Martin"), inte i en byline; postens anmärkning om det
står kvar.

| rad | påstående | dom | källan |
|---|---|---|---|
| 26 | "Game engines arrived at something similar from another direction" | STÄMMER | "A few years ago, entity systems (or component systems) were a hot topic. In particular, Scott Bilas gave a great GDC talk … on using them in the development of Dungeon Siege." |
| 26–28 | "building each entity from components instead of from a family tree of classes" | GÅR INTE ATT FINNA i del 1 | Del 1 beskriver inte vad ett entitetssystem är. Den räknar upp fördelar, bl.a. "Allows for easy implementation of game-design ideas that cross-cut traditional OOP objects", och säger sedan varför författaren tror på dem för MMO-spel. Själva beskrivningen står i **del 2** (11 november 2007, läst, `k04/txt/martin-2007-p2.txt`): "An ES provides a different model of class-inheritance to OOP … For any given entity-class you declare which aspects that class possesses, and the actual class is looked-up at runtime by piecing together all the different aspects." Hänvisningen bär alltså bara tillsammans med nystrom-2014; se lista 5.2. |

### nystrom-2014 — Nystrom, *Game Programming Patterns* (webbtexten)
Läsnivå: **fulltext** för kapitlen "Component", "Object Pool", "Spatial
Partition" (hämtade nu, 200, text i `k04/txt/nystrom-*.txt`) och "Data
Locality" (`k02/txt/nystrom-dataloc.txt`, från kapitel 2:s pass). Webbtexten
har inga sidnummer; ställen anges med kapitel och avsnitt.

| rad | påstående | dom | källan |
|---|---|---|---|
| 26–28 | komponenter i stället för klassträd | STÄMMER | "Component", avsnittet "The Pattern": "A single entity spans multiple domains. To keep the domains isolated, the code for each is placed in its own component class. The entity is reduced to a simple container of components." Samma kapitel, "Motivation": "Instead of sharing code between two classes by having them inherit from the same class, we do so by having them both own an instance of the same class" (arv mot sammansättning). Längre ned: "the game entity is just an ID, a number. Then, you maintain separate collections of components where each one knows the ID of the entity its attached to. These entity component systems take decoupling components to the extreme". |
| 93–94 | "Game engines, which recycle memory in the same way" | STÄMMER | "Object Pool" handlar om just detta: en pool av återanvända objekt; avsnittet "Reused objects aren’t automatically cleared": minnet för ett "nytt" objekt har redan hållit ett annat av samma typ. |
| 94–95 | "hand out separate handles for the same reason" | GÅR INTE ATT FINNA | Ordet handtag (handle) används inte i den meningen i något av de fyra kapitlen. Det närmaste i "Object Pool" ("If the pool reinitializes internally"): "This makes sure that other code doesn’t maintain references to objects that could be unexpectedly reused." — alltså risken, inte handtaget som bot. Se llopis-2010 i 2.3, som bär påståendet i klartext. |

Bär dessutom rad 118–122 (se 2.4): "Spatial Partition" beskriver både
kvadraten och rutnätet.

### drepper-2007 — Drepper, "What Every Programmer Should Know About Memory"
Läsnivå nu: **fulltext** (s. 16, 51, 53–54, 95–96 lästa; hela texten
genomsökt). Fil: `refs/inkommande/drepper-2007.pdf` (fanns redan; titelsidan
och pdf-metadata "What Every Programmer Should Know About Memory", 114 s. —
samma verk).

| rad | påstående | dom | källan |
|---|---|---|---|
| 55–58 | en beräkning som bara behöver två egenskaper läser bara dem, sammanhängande, och cachen utnyttjas | STÄMMER | s. 54 (avsnitt 6.2.1), exemplet `struct order` i en stor array där ett jobb summerar betalningar: "the memory used for the buyer and buyer_id fields is unnecessarily loaded into the caches. Judging from the data in Figure 3.11 the program will perform up to 5 times worse than it could. It is much better to split the order data structure in two pieces, storing the first two fields in one structure and the other fields elsewhere." |
| 57–58 | "its instructions for doing several additions at once" | STÄMMER | s. 51: "Most modern processors nowadays include special support for vectorization. Often branded as multi-media extensions, these special instructions allow processing of 2, 4, 8, or more values at the same time. These are often SIMD (Single Instruction, Multiple Data) operations". Tabell 6.2 s. 51: vektoriserad matrismultiplikation 9,47 % av ursprungstiden. |
| 52–55 | begreppen "array of structures" / "structure of arrays" | GÅR INTE ATT FINNA som begrepp | Drepper använder inte termerna (sökta; de två träffarna i texten gäller annat). Han beskriver delningen av en post i två, inte en array per fält. Termerna står hos fabian-2018. |

Bär dessutom tal om cachens hierarki, om kapitlet vill ha dem (2.2): s. 16,
Intels tal för Pentium M i klockcykler: register ≤ 1, L1d ~3, L2 ~14,
huvudminne ~240.

### fabian-2018 — Fabian, *Data-Oriented Design* (webbutgåvan)
Läsnivå nu: **fulltext** för kapitlet "Optimisations" (hela; `node9.html`),
"Component Based Objects" (`node5.html`, inledningen) och delar av
"Existential Processing" (`node4.html`). Hämtad från
https://www.dataorienteddesign.com/dodbook/ (200; 13 kapitelsidor, text i
`k04/txt/fabian-node*.txt`). Sidan säger om sig själv: "This is the free,
online, reduced version. Some inessential chapters are excluded"; daterad
2018-10-08. Inga sidnummer; ställen anges med kapitel och avsnitt.

| rad | påstående | dom | källan |
|---|---|---|---|
| 52–58 | AoS mot SoA; cachen och vektorinstruktionerna | STÄMMER, med ett förbehåll som kapitlet inte har | "Optimisations", avsnittet "Structs of arrays": "there is the opportunity to take advantage of structures of arrays rather than arrays of structures. SoA has been coined as a term to describe an access pattern for object data. It is okay to keep hot and cold data side by side in an SoA object as data is pulled into the cache by necessity rather than by accidental physical location." Om SIMD: "you can just use a naïve struct of arrays to prepare for SIMDification". **Förbehållet** (samma kapitel, före "Transforms"): "structs of arrays can be more cache-friendly if the data is not strongly related both for reading and writing. It's important to remember this is only true when the data is not always accessed as a unit … if you need to access the x,y, or z of an element in an array, then you more than likely need to access the other two axes as well. This means that for every element you will be loading three cache lines of float data, not one." Kapitlets "can be used to the full" gäller alltså när fälten läses var för sig. |

Bär dessutom rad 58–59 (kolumnorienterade databaser), som saknar hänvisning
i kapitlet; se 2.2.

### acton-2014 — Acton, "Data-Oriented Design and C++" (CppCon, video)
Läsnivå: **post**. Videoföredrag; ingen text att läsa, och jag har inte sett
det. **EJ PRÖVAD** (rad 58). Rad 52–58 bärs av drepper-2007 och fabian-2018
utan den.

### harris-2020 — Harris m.fl., *Nature* 585: 357–362
Läsnivå nu: **fulltext** (hela artikeln, 6 s.). Fil:
`refs/inkommande/harris-2020.pdf` (fanns redan; titel och sidfot "Nature |
Vol 585 | 17 September 2020 | 357" — samma verk).

| rad | påstående | dom | källan |
|---|---|---|---|
| 61–62 | "an operation on a whole array" | STÄMMER | s. 358: "Vectorization—operating on entire arrays rather than their individual elements—is essential to array programming." |
| 60–62 | "every visit to an object passes through the interpreter while an operation on a whole array runs in compiled code \parencite[p.~358]{harris-2020}" | AVVIKER (sidan; orden står inte där) | s. 358 säger varken "interpreter" eller "compiled". Där står: "NumPy handles looping over array elements near-optimally—for example, taking strides into consideration to best utilize the computer’s fast cache memory." Det som bär satsen står utspritt: s. 357 (om föregångaren Numeric): "It was written in C"; s. 359: "Python is an open-source, general-purpose interpreted programming language"; s. 360: NumPy "runs on machines ranging from embedded devices to the world’s largest supercomputers, with performance approaching that of compiled languages"; s. 361: "NumPy combines the expressive power of array programming, the performance of C, and the readability, usability and versatility of Python". Att *varje besök hos ett objekt går genom tolken* sägs ingenstans i artikeln. |
| 59–60 | "in a language like Python the gain is larger still" | GÅR INTE ATT FINNA | Artikeln jämför inte vinsten i Python med vinsten i kompilerade språk. Närmast kommer lam-2015 (sammanfattningen): "the performance of the interpreter is often a barrier when scaling to larger data sets." |

### gregory-2018 — Gregory, *Game Engine Architecture*, 3:e uppl.
Läsnivå: **post**. Ingen fri text; Internet Archive har bara 1:a och 2:a
upplagan, utlåningsspärrade, inte prövade efter spärren på Allen &
Tildesley. **EJ PRÖVAD** (rad 95). Kapitlets not om sidan står kvar olöst
mot Gregory; llopis-2010 (2.3) bär påståendet i stället.

### allen-1987 — Allen & Tildesley, *Computer Simulation of Liquids*
Läsnivå: **post**. Internet Archives skanning (`computersimulati0000alle_s4a2`,
Clarendon Press 1987) är utlåningsspärrad; sökningen i boken svarade "Item
not available". **EJ PRÖVAD** (rad 120–122).

### samet-2006 — Samet, *Foundations of Multidimensional and Metric Data Structures*
Läsnivå: **post**. **EJ PRÖVAD** (rad 120–122). Att boken handlar om
rumsliga datastrukturer framgår av titeln; att "programmers of games do the
same" är inte prövat mot den, och nystrom-2014 bär det bättre (se 2.4).

### reynolds-1987 — Reynolds, "Flocks, Herds, and Schools"
Läsnivå: **fulltext** (hela). Fil: `refs/inkommande/reynolds-1987.pdf`
(fanns redan; författarens egen omsatta version, 13 s., "Craig W. Reynolds,
Symbolics Graphics Division" — samma verk). Filen har inte tidskriftens
sidnummer (25–34); ställen anges med avsnitt.

| rad | påstående | dom | källan |
|---|---|---|---|
| 123–124 | "Craig Reynolds's simulated birds respond only to neighbours within a radius" | STÄMMER | Avsnittet "Simulated Perception": "The behaviors that make up the flocking model are stated in terms of "nearby flockmates." In the current implementation, the neighborhood is defined as a spherical zone of sensitivity centered at the boid's local origin. The magnitude of the sensitivity is defined as an inverse exponential of distance. Hence the neighborhood is defined by two parameters: a radius and exponent." (Känsligheten avtar alltså också med avståndet inom radien.) |
| 124–125 | "and that is why they flock" | STÄMMER | Samma avsnitt: "An interesting result of the experiments reported in this paper is that the aggregate motion that we intuitively recognize as "flocking" (or schooling or herding) depends upon a limited, localized view of the world." Föregås av: med en central kraftmodell drogs "all members of a widely scattered flock" samtidigt mot flockens mitt. |

Bär dessutom rad 118–121 i klartext, se 2.4: Reynolds egen algoritm var
kvadratisk, och han föreslår själv ett gitter av fack.

### green-2020 — Green m.fl., *Behaviour* (2020)
Läsnivå: **fulltext** (sammanfattning, metod s. 6–7, resultat s. 7–9,
diskussionens början). Fil: `refs/green-2020.pdf` (fanns).

| rad | påstående | dom | källan |
|---|---|---|---|
| 144–145 | "a call carries 47 metres \parencite{green-2020}" | AVVIKER | Talet 47 står inte i artikeln (sökt). Källan: sammanfattningen "signal active space is approximately 50 m"; resultat s. 9: "Signal amplitudes that were slightly higher than recorded background noise (26.3 ± 0.7 dB) were present at 50 m (26.6 ± 1.1 dB; Figure 2)"; diskussionen: "the lower end of this range (50 m) is a conservative estimate of signal active space". 47 m är modellens eget tal, räknat ur Greens källnivå, tröskel och dämpning (`docs/synens-axlar.md`). Stället står i en modellruta och talet är projektets, men hänvisningen ser ut att belägga 47. Se lista 5.5. |

### lam-2015 — Lam, Pitrou & Seibert, "Numba: a LLVM-based Python JIT compiler"
Läsnivå nu: **sammanfattning** (OpenAlex; Crossref har ingen). ACM 403; ingen
fri kopia enligt OpenAlex.

| rad | påstående | dom | källan |
|---|---|---|---|
| 152–153 | "A compiler that turns a subset of Python into machine code" | STÄMMER (sammanfattningen) | "Starting with the simple syntax of Python, Numba compiles a subset of the language into efficient machine code that is comparable in performance to a traditional compiled language." |
| 150–152 | "Scientific programmers know the two-language problem …" | GÅR INTE ATT FINNA i sammanfattningen | Uttrycket står inte där. Det står hos bezanson-2017 (2.5). |
| 153–154 | "softens the problem but does not remove it, since there are still two versions of the same computation" | GÅR INTE ATT FINNA | Sammanfattningen säger inget om två versioner. Påståendet är dessutom inte allmängiltigt: Numba kompilerar samma källtext som tolken kör, och två versioner uppstår först när man — som modellen — behåller en läsbar väg bredvid kärnan. Se lista 5.6. |

### goldberg-1991 — Goldberg, *ACM Computing Surveys* 23(1): 5–48
Läsnivå nu: **fulltext**, i Suns redigerade omtryck (Oracle, *Numerical
Computation Guide*, bilaga D; https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html,
200, text i `k04/txt/goldberg-oracle.txt`). Sidan säger: "This appendix is an
edited reprint of the paper … by David Goldberg, published in the March, 1991
issue of Computing Surveys. Copyright 1991, Association for Computing
Machinery, Inc., reprinted by permission." Omtrycket har inga sidnummer;
originalets sidor är inte kontrollerade. Tillägget sist i omtrycket
("Differences Among IEEE 754 Implementations") är inte Goldbergs och hör
inte till artikeln från 1991; inget i tabellen nedan är hämtat därifrån.

| rad | påstående | dom | källan |
|---|---|---|---|
| 155 | "Floating-point addition is not associative" | STÄMMER | Avsnittet "Languages and Compilers", under "Ambiguity": "Due to roundoff errors, the associative laws of algebra do not necessarily hold for floating-point numbers. For example, the expression (x+y)+z has a totally different answer than x+(y+z) when x = 10^30, y = -10^30 and z = 1 (it is 1 in the former case, 0 in the latter)." |
| 155–156 | "the sum of a long list depends on the order in which it is added" | STÄMMER i sak | Följer av föregående; avsnittet om Kahans summeringsformel (sats 8) handlar om felet i en lång summa och säger att användbara algoritmer "exploit the fact that (x + y) + z ≠ x + (y + z)". |
| 156–157 | "may differ in the last binary digit" | AVVIKER i nyans (för svagt) | Goldbergs eget exempel skiljer 1 från 0, "a totally different answer". Skillnaden *kan* stanna i sista siffran, men källan säger inte att den gör det. Se lista 5.7. |

### higham-2002 — Higham, *Accuracy and Stability of Numerical Algorithms*, 2:a uppl.
Läsnivå: **post** (oförändrad). `refs/inkommande/higham-2002.pdf` (fanns) är
bara MIMS EPrint 2006.75: titelblad och innehållsförteckning, 10 s. Av den
framgår att kapitel 4 heter "Summation" och börjar på s. 79 (4.1 Summation
Methods s. 80, 4.2 Error Analysis s. 81, 4.3 Compensated Summation s. 83).
Själva kapitlet är inte läst. **EJ PRÖVAD** (rad 155–157). En sidhänvisning
"chap. 4" går att försvara ur innehållsförteckningen; mer inte.

### amdahl-1967 — Amdahl, AFIPS SJCC 1967, s. 483–485
Läsnivå nu: **sammanfattning** (OpenAlex lämnar ut artikelns första stycke;
Crossref har ingen). ACM 403.

| rad | påstående | dom | källan |
|---|---|---|---|
| 188 | "Gene Amdahl … in 1967" | STÄMMER (posten) | Crossref: "Amdahl, Gene M.", 1967. |
| 188–190 | "if only part of a job can be speeded up, the part that cannot sets the limit: make half the work infinitely fast and the whole is merely twice as fast" | EJ PRÖVAD mot källan | Det enda jag läst av Amdahl är första stycket: "For over a decade prophets have voiced the contention that the organization of a single computer has reached its limits and that truly significant advances can be made only by interconnection of a multiplicity of computers …". Ur andra källor (2.6): Amdahls argument gällde *parallella processorer*, och den allmänna formen ("enhance a fraction f by a speedup S") kallas hos hill-2008 "the modern version of Amdahl’s law". Räkneexemplet stämmer med den formeln: f = 0,5, S → ∞ ger 1/(1 − f) = 2 [egen räkning ur hill-2008, s. 34]. Se lista 5.8. |

### knuth-1974 — Knuth, *ACM Computing Surveys* 6(4): 261–301
Läsnivå: **post** (oförändrad). ACM 403 på
https://dl.acm.org/doi/pdf/10.1145/356635.356640; ingen annan värd prövad.

| rad | påstående | dom | källan |
|---|---|---|---|
| 190–191 | "Donald Knuth's remark that premature optimisation is the root of all evil" | EJ PRÖVAD | Ordalydelsen och sidan gick inte att pröva. Postens `verifiedat` återger meningen efter en skanning som ett tidigare pass sett ("We should forget about small efficiencies, say about 97% of the time: premature optimization is the root of all evil. Yet we should not pass up our opportunities in that critical 3%"), med förbehållet att sidnumret inte kontrollerats. Det förbehållet står kvar. [ej verifierat mot källan] |
| 191–192 | "says the same thing as advice: measure first, and work on the few per cent of the program that carry the time" | EJ PRÖVAD | "the few per cent" svarar mot "that critical 3%" i meningen ovan [andra hand]. "Measure first" har jag inte sett i källan. Att Knuth "says the same thing" som Amdahl är kapitlets egen tolkning; se lista 5.9. |

---

## 2. Underlag per ämne ur nya källor

### 2.1 En ontologi: funktionella egenskaper (rad 19–28)

- Exemplen "leaf thickness, seed size, wood density" bärs inte av
  sammanfattningarna till mcgill-2006 och violle-2007. Tre källor som redan
  finns i `references.bib` med pdf i `refs/` bär dem, och en i
  `book-extra.bib`:
  - `westoby-1998` (*Plant and Soil*; `refs/westoby-1998.pdf`, s. 1):
    "A leaf-height-seed (LHS) plant ecology strategy scheme is proposed. The
    axes would be specific leaf area SLA …"; nyckelorden "seed mass, specific
    leaf area". [läst i fulltext, bara s. 1]
  - `wright-2004` (`refs/wright-2004.pdf`, s. 2): "Leaf mass per area (LMA)
    … Species with high LMA have a thicker leaf blade or denser tissue".
    Bladets massa per yta är alltså tjocklek *eller* täthet; "leaf thickness"
    är en förenkling. [läst i fulltext, bara s. 1–3]
  - `chave-2009` (`refs/chave-2009.pdf`, s. 2–3): avsnittet "Wood density as
    an integrator of wood properties". [läst i fulltext, bara s. 1–3]
  - `diaz-2016` (`refs/inkommande/diaz-2016.pdf`, s. 1): "six traits that
    together capture the essence of plant form and function: adult plant
    height, stem specific density, leaf size expressed as leaf area, leaf
    mass per area, leaf nitrogen content per unit mass, and" frömassan.
    [läst i fulltext, bara s. 1–3]
- Entitetssystemens historia: Martin del 1 pekar ut Scott Bilas GDC-föredrag
  om *Dungeon Siege* som utgångspunkt [läst i fulltext, martin-2007]; Fabian,
  "Component Based Objects": "Gas Powered Games' Dungeon Siege Architecture
  is probably the earliest published document about a game company using a
  component based approach." [läst i fulltext, fabian-2018]
  Bilas bilder själva gick inte att hämta (författarens sajt pekar numera
  till GitHub, 404). [ej verifierat mot källan]

### 2.2 Kolumner i stället för objekt (rad 52–62)

- **Kolumnorienterade databaser** (rad 58–59, utan hänvisning i kapitlet):
  - fabian-2018, "Optimisations", avsnittet "Structs of arrays": "Database
    technology was here first. In DBMS terms, it's called column-oriented
    databases and they provide better throughput for data processing over
    traditional row-oriented relational databases simply because irrelevant
    data is not loaded when doing column aggregations or filtering."
    [läst i fulltext]
  - `stonebraker-2005`, s. 553: "Most major DBMS vendors implement
    record-oriented storage systems, where the attributes of a record (or
    tuple) are placed contiguously in storage." … "a column store
    architecture, in which the values for each single column (or attribute)
    are stored contiguously, should be more efficient." … "With a column
    store architecture, a DBMS need only read the values of columns required
    for processing a given query, and can avoid bringing into memory
    irrelevant attributes." [läst i fulltext, s. 553–554]
  Kapitlets "It is the reasoning behind column-oriented databases" håller
  alltså, och fabian-2018 — som redan är citerad — räcker; stonebraker-2005
  är primärkällan från databassidan.
- **Cachens hierarki** (om kapitlet vill ha tal): drepper-2007, s. 16, Intels
  tal för Pentium M: register ≤ 1 cykel, L1d ~3, L2 ~14, huvudminnet ~240.
  [läst i fulltext] Kapitlet säger inga tal i dag, och inget behöver läggas
  till.
- **Python**: NumPys dokumentation och Harris bär "operation on a whole
  array"; att tolken kostar per objekt sägs i klartext i bezanson-2017
  (arXiv-versionen s. 4): "“Vectorization languages” like Python+NumPy, R,
  and Matlab hide their for loops and integer operations, but they are still
  there, inside the C and Fortran, lurking behind the thin veneer."
  [läst i fulltext]
- Wulf & McKee 1995 ("Hitting the memory wall") och Hennessy & Patterson
  prövades inte: kapitlet säger inget om minnesväggen eller om typiska
  tider som de skulle bära, och Wulf & McKee ligger bakom ACM-spärren.
  Albrecht 2009 nämns av Fabian ("in the Pitfalls of Object-Oriented
  Programming", "Optimisations", avsnittet om lat utvärdering) men är inte
  hämtad. [bara omnämnd i läst källa]

### 2.3 Identitet och plats: handtag (rad 90–95)

- `llopis-2010`, "Managing Data Relationships" (författarens sajt Games From
  Within, 27 juni 2010; "This article was originally printed in the
  September 2008 issue of Game Developer"), avsnittet "Handle-Ing The
  Problem": handtaget delas i index, räknare och typ. Om räknaren: "We want
  to make sure we can delete handles and reuse their indices when we need
  to. But if some part of the game is holding on to a handle that gets
  deleted—and eventually that slot gets reused with a new handle—how can we
  detect that the old handle is invalid? The counter field is the answer.
  This field contains a number that goes up every time the index slot is
  reused. Whenever the handle manager tries to convert a handle into a
  pointer, it first checks that the counter field matches with the stored
  entry. Otherwise, it knows the handle is expired and returns null."
  [läst i fulltext]
  Det är precis kapitlets påstående (rad 93–95). Obs. skillnaden mot
  modellen: spelens handtag är index + räknare och platsen återanvänds;
  modellens identitet är ett löpnummer som aldrig återanvänds. Kapitlets
  "separate handles for the same reason" håller; "in the same way" (rad 94)
  gäller återanvändningen av minnet, inte lösningen.
- fabian-2018, "Existential Processing": "Though this works, all the
  pointers to the old class are now invalid. Using handles would mitigate
  these worries, but add another layer of indirection in most cases".
  [läst i fulltext] (Handtag nämns, men inte räknaren.)

### 2.4 Grannskap (rad 118–125)

- **Kvadraten** (rad 118–119): nystrom-2014, "Spatial Partition",
  "Motivation": "the number of pairwise tests we have to perform each frame
  increases with the square of the number of units." [läst i fulltext]
  reynolds-1987, avsnittet "Natural Flocks, Herds, and Schools" (slutet):
  "The complexity of the flocking algorithm described is basically O(N²).
  That is, the work required to run the algorithm grows as the square of the
  flock's population." [läst i fulltext]
- **Celler med listor** (rad 119–121): nystrom-2014, samma kapitel, "A sheet
  of graph paper": "superimpose a grid of fixed-size squares onto it … Each
  cell stores the list of units whose positions are within that cell’s
  boundary." [läst i fulltext] reynolds-1987, "Algorithmic Considerations":
  "One is dynamic spatial partitioning of the flock; the boids are sorted
  into a lattice of “bins” based on their position in space. A boid trying
  to navigate inside the flock could get quick access to the flockmates that
  are physically nearby by examining the "bins" near its current position."
  [läst i fulltext] Reynolds säger att detta var "currently under
  investigation" 1987 — hans flockar i artikeln var alltså kvadratiska.
- **"programmers of games do the same"**: bärs av nystrom-2014 (ovan), inte
  av samet-2006 så långt jag kunnat pröva.
- **"physicists who simulate liquids"**: bärs bara av allen-1987, som inte
  gått att läsa. Titeln säger vätskor; cellistorna är inte belagda av mig.
  [ej verifierat mot källan]
- Teschner m.fl. 2003 (rumslig hashning; se lista 7) säger samma sak från
  datorgrafiken: utan rumslig uppdelning "complexity of the order of O(n²).
  The goal of our approach is to reduce this complexity to O(n)" (avsnitt 5,
  "Time Complexity"); sammanfattningen: "employs a hash function for
  compressing a potentially infinite regular spatial grid". [läst i fulltext]
  Ingen post, eftersom den inte gått att belägga hos Crossref eller utgivaren.
- Hockney & Eastwood 1981 och Bentley & Friedman 1979 prövades inte
  (bok utan fri text; ACM-spärren).

### 2.5 Referensväg och kärna (rad 150–158)

- **Tvåspråksproblemet** (rad 150–152): `bezanson-2017` (läst i
  arXiv-versionen 1411.1607v4; sidor avser den). Sammanfattningen, s. 1:
  Julia ifrågasätter att "One must prototype in one language and then rewrite
  in another language for speed or deployment". S. 4: "The Two Language
  Problem: As long as the developers’ language is harder than the users’
  language, numerical computing will always be hindered. … never force the
  programmer to resort to using C or Fortran. Julia solves the two language
  problem." [läst i fulltext] Det bär kapitlets första mening i stycket;
  lam-2015 gör det inte.
- **Numba**: lam-2015, sammanfattningen (se 1). harris-2020, s. 361: "Where
  extreme optimization is warranted, compiled languages can be used, such as
  Cython, Numba and Pythran; these languages extend Python and transparently
  accelerate bottlenecks." [läst i fulltext]
- **Summeringens ordning**: `higham-1993`, sammanfattningen (Crossref): "The
  usual recursive summation technique is just one of several ways of
  computing the sum of n floating point numbers. Five summation methods and
  their variations are analyzed here. … No one method is uniformly more
  accurate than the others". [läst sammanfattningen] NumPys egen
  dokumentation för `numpy.sum` (numpy.org, läst 2026-12-06, "Notes"):
  "often numpy will use a numerically better approach (partial pairwise
  summation) leading to improved precision in many use-cases." [läst i
  fulltext; webbsida utan post, se 7] — det är vad modellrutans sista mening
  (rad 176–177) lutar sig mot.
- **Differentiell testning** (rad 157–158, kapitlets not): `yang-2011`
  (författarnas förtryck, sidor 1–12 avser det; tryckt s. 283–294). S. 2,
  avsnitt 2.1: "Randomized differential testing [16] has the advantage that
  no oracle for test results is needed. It exploits the idea that if one has
  multiple, deterministic implementations of the same specification, all
  implementations must produce the same result from the same valid input.
  When two implementations produce different outputs, one of them must be
  faulty." S. 11: "In 1998, McKeeman [16] coined the term “differential
  testing.”" Litteraturlistan [16]: "W. M. McKeeman. Differential testing for
  software. Digital Technical Journal, 10(1):100–107, Dec. 1998."
  [läst i fulltext] McKeemans egen artikel gick inte att hämta (HP:s värd
  svarar inte) och har ingen post hos Crossref; uppgifterna om den är
  [andra hand].
  Obs.: Yang m.fl. säger att *en* av två som skiljer sig måste vara fel.
  Kapitlet säger strax före att "two correct versions need not agree"
  (flyttal). Det är ingen motsägelse men värt en halv mening: differentiell
  testning förutsätter att svaret är entydigt, och det är därför modellen
  måste göra summeringsordningen till en del av specifikationen.

### 2.6 Var tiden går (rad 188–192)

- `hill-2008`, s. 34: "The modern version of Amdahl’s law states that if you
  enhance a fraction f of a computation by a speedup S, the overall speedup
  is: Speedup_enhanced(f, S) = 1 / ((1 − f) + f/S)". "As S approaches
  infinity, speedup is bound by 1/(1 – f)." "Four decades ago, Gene Amdahl
  defined his law for the special case of using n processors (cores) in
  parallel when he argued for the single-processor approach’s validity for
  achieving large-scale computing capabilities. He used a limit argument to
  assume that a fraction f of a program’s execution time was infinitely
  parallelizable with no scheduling overhead, while the remaining fraction,
  1 – f, was totally sequential." Samma sida, följdsats: "Attack the common
  case: When f is small, optimizations will have little effect."
  [läst i fulltext] (Formeln är återgiven ur den satta texten; bråket är
  utläst ur pdf-textens ordning och stämmer med underlagets ★-formel.)
- `gustafson-1988`, inledningen (OpenAlex lämnar ut de första styckena):
  "Amdahl’s law, an argument put forth by Gene Amdahl in 1967 [1] that even
  when the fraction of serial work in a given problem is small, say, s, the
  maximum speedup obtainable from even an infinite number of parallel
  processors is only 1/s." … "Speedup = (s + p)/(s + p/N)". Därefter: tre
  tillämpningar vid Sandia med s = 0,4–0,8 procent nådde på 1024 processorer
  uppsnabbningar omkring tusen. [läst sammanfattningen/inledningen] Resten
  (det omräknade måttet) är inte läst. Kapitlet nämner inte Gustafson, och
  inget tvingar det; men modellrutans "Amdahl's sum could have been done in
  advance" (rad 211–212) står stadigare om läsaren vet att lagen gäller en
  *given* uppgift.
- Räkneexemplet "half the work infinitely fast → merely twice as fast":
  1/(1 − 0,5) = 2. [egen räkning ur hill-2008, s. 34]

---

## 3. Nyckel, läsnivå, sparad pdf

### Redan införda (kapitlets 18)

| nyckel | läsnivå före | läsnivå nu | fil / varifrån |
|---|---|---|---|
| acton-2014 | post | post | video, ej sedd |
| allen-1987 | post | post | — (IA utlåningsspärrad) |
| amdahl-1967 | post | sammanfattning | — (ACM 403); första stycket via OpenAlex |
| drepper-2007 | post | fulltext | `refs/inkommande/drepper-2007.pdf` (fanns) |
| fabian-2018 | post | fulltext | webbutgåvan, text i `k04/txt/fabian-node*.txt` |
| goldberg-1991 | post | fulltext (Suns omtryck) | webbsida hos Oracle, text i `k04/txt/goldberg-oracle.txt` |
| green-2020 | (references.bib) | fulltext | `refs/green-2020.pdf` (fanns) |
| gregory-2018 | post | post | — |
| harris-2020 | post | fulltext | `refs/inkommande/harris-2020.pdf` (fanns) |
| higham-2002 | post | post | `refs/inkommande/higham-2002.pdf` (fanns; bara titelblad och innehåll) |
| knuth-1974 | post | post | — (ACM 403) |
| lam-2015 | post | sammanfattning | — (ACM 403) |
| martin-2007 | post | fulltext | webbsida, text i `k04/txt/martin-2007.txt` (+ del 2) |
| mcgill-2006 | post | sammanfattning | — (PubMed) |
| nystrom-2014 | fulltext | fulltext (tre kapitel till) | webbtext, `k04/txt/nystrom-*.txt` |
| reynolds-1987 | fulltext | fulltext | `refs/inkommande/reynolds-1987.pdf` (fanns) |
| samet-2006 | post | post | — |
| violle-2007 | post | sammanfattning | — (Crossref) |

### Nya (7 poster i `kap04.bib`; 5 fulltext, 2 sammanfattning)

| nyckel | läsnivå | sparad pdf | varifrån | belagd mot |
|---|---|---|---|---|
| stonebraker-2005 | fulltext (s. 553–554) | `refs/inkommande/stonebraker-2005.pdf` | vldb.org (VLDB Endowments eget arkiv) | utgivarens sida; ingen DOI hos Crossref för konferensbidraget (Crossref har bara omtrycket 2018, 10.1145/3226595.3226638) |
| bezanson-2017 | fulltext (arXiv v4, s. 1 och 4) | `refs/inkommande/bezanson-2017.pdf` | arxiv.org/pdf/1411.1607 | Crossref 10.1137/141000671 |
| llopis-2010 | fulltext (hela) | — (webbsida, `k04/txt/llopis-2010.txt`) | gamesfromwithin.com (författarens sajt) | utgivarens sida |
| hill-2008 | fulltext (s. 33–34, slutet s. 37–38) | `refs/inkommande/hill-2008.pdf` | research.cs.wisc.edu (författarens institution) | Crossref 10.1109/MC.2008.209 |
| yang-2011 | fulltext (förtrycket s. 1–2, 5, 11–12) | `refs/inkommande/yang-2011.pdf` | users.cs.utah.edu/~regehr (författarsida) | Crossref 10.1145/1993498.1993532 |
| gustafson-1988 | sammanfattning (inledningen via OpenAlex) | — | johngustafson.net 403; ACM 403 sedan tidigare | Crossref 10.1145/42411.42415 |
| higham-1993 | sammanfattning (Crossref) | — | SIAM stängd; ingen fil hos MIMS EPrints | Crossref 10.1137/0914050 |

Dessutom sparad utan post: `refs/inkommande/teschner-2003.pdf` (se 7).

---

## 4. Kapitlets `\note{...}`

| rad | noten | läge |
|---|---|---|
| 95 | "handles: page in Gregory 2018 not checked" | **Olöst mot Gregory** (boken inte läsbar). **Löst i sak** genom llopis-2010, som säger det kapitlet säger, i klartext (2.3). Förslag: byt `gregory-2018, nystrom-2014` mot `llopis-2010` (ev. med gregory-2018 kvar som handbok utan sida), och stryk noten. Nystrom bär inte handtagen (1). |
| 158 | "source needed: McKeeman 1998, ``Differential testing for software''; could not be verified" | **Delvis löst.** McKeemans artikel gick inte att hämta och har ingen Crossref-post, så den får ingen bib-post. yang-2011 (läst) bär både definitionen och uppgiften att McKeeman myntade termen 1998, med full referens i sin litteraturlista (2.5). Förslag: `\parencite{yang-2011}` och formuleringen i 5.10; stryk noten. |
| 205–206 | "check against the current cost per day" | **Inte en källfråga.** Projektets eget mätvärde; inte prövat, enligt uppdraget. |

(Rad 3 nämner `\note` i en kommentar; den är ingen not.)

---

## 5. Ställen där texten säger mer än källorna stöder

1. **Rad 23–25**, exemplen "leaf thickness, seed size, wood density
   [mcgill-2006, violle-2007]". Sammanfattningarna nämner inga enskilda
   egenskaper, och McGill m.fl. talar om samhällsekologi i stort, inte om
   växtsamhällen. Förslag: behåll de två som källor för tanken och lägg
   exemplen på källor som bär dem: "… not by its species but by its
   traits \parencite{mcgill-2006, violle-2007}: leaf mass per area, seed
   mass, wood density \parencite{westoby-1998, wright-2004, chave-2009}."
   ("Leaf thickness" är inte samma sak som blad­massa per yta; wright-2004
   s. 2 säger "a thicker leaf blade or denser tissue".)
2. **Rad 26–28**, `martin-2007`. Del 1 beskriver inte uppbyggnaden; den gör
   del 2. Förslag: låt nystrom-2014 bära meningen ensam, eller lägg Martin
   på historien: "Game engines arrived at something similar from another
   direction \parencite{martin-2007}, building each entity from components
   instead of from a family tree of classes \parencite{nystrom-2014}."
3. **Rad 55–58**, "can be used to the full". Fabian varnar uttryckligen för
   att kolumner inte är cachevänliga i sig; vinsten finns när fälten läses
   var för sig. Kapitlets villkor ("a computation that needs two properties
   of every individual") står redan i meningen, så det räcker att mildra
   slutet: "… and the processor's cache and its instructions for doing
   several additions at once have something to work with". Acton 2014 är
   inte prövad och kan utgå utan förlust.
4. **Rad 59–62**, `\parencite[p.~358]{harris-2020}`. S. 358 bär "operating
   on entire arrays rather than their individual elements" och att NumPy
   sköter slingan; tolken och den kompilerade koden står inte där, och att
   vinsten är *större* i Python står ingenstans i artikeln. Förslag: "…
   and in a language like Python there is a second gain, because the loop
   over the elements moves out of the interpreter and into the array
   library \parencite[pp.~358, 361]{harris-2020}." (S. 361: "the performance
   of C".) Vill kapitlet säga att tolken kostar per objekt bär
   bezanson-2017 det bättre (2.2).
5. **Rad 144–145**, "a call carries 47 metres \parencite{green-2020}". Green
   m.fl. anger "approximately 50 m"; 47 är modellens räkning ur deras tal.
   Förslag: "and a call carries 47 metres, reckoned from the source level,
   hearing threshold and attenuation that \textcite{green-2020} measured;
   their own estimate is about 50".
6. **Rad 152–154**, "softens the problem but does not remove it, since there
   are still two versions of the same computation \parencite{lam-2015}".
   Lam m.fl. säger inte det, och det är inte sant i allmänhet: Numba
   kompilerar samma källtext. Två versioner finns hos den som behåller en
   läsbar väg bredvid. Förslag: "Scientific programmers know the
   two-language problem: a program is first written in a slow, readable
   language and then, when it must be fast, rewritten in another
   \parencite{bezanson-2017}. A compiler that turns a subset of Python into
   machine code softens the problem \parencite{lam-2015}: the fast version
   is still Python. But it is a narrower Python, written loop by loop, and
   whoever keeps the readable version beside it has two versions of the same
   computation."
7. **Rad 156–157**, "may differ in the last binary digit". Goldbergs exempel
   skiljer 1 från 0. Förslag: "two programs that add in different orders
   need not get the same sum; with well-behaved numbers they differ in the
   last binary digits, with ill-behaved ones in all of them". higham-2002 är
   inte läst (bara innehållsförteckningen); vill man ha en sida: "chap. 4".
8. **Rad 188–190**, Amdahl. Källan är inte läst. Efter hill-2008 och
   gustafson-1988 gällde Amdahls argument 1967 parallella processorer och
   den seriella resten; den allmänna formen är senare. Förslag: "Gene Amdahl
   argued in 1967 that when work is shared among many processors, the part
   that must still be done in sequence sets the limit
   \parencite{amdahl-1967}. In its modern form the law is general: make half
   the work infinitely fast and the whole is merely twice as fast
   \parencite[p.~34]{hill-2008}."
9. **Rad 190–192**, "says the same thing as advice". Knuths mening (efter
   postens återgivning) handlar om var programmerarens möda lönar sig;
   Amdahls om en övre gräns. De är besläktade — hill-2008 s. 34 drar själv
   följdsatsen "Attack the common case: When f is small, optimizations will
   have little effect" — men "the same thing" är för starkt, och "measure
   first" är inte belagt av mig. Förslag: "Donald Knuth's remark that
   premature optimisation is the root of all evil is the same arithmetic
   turned into advice: find the few per cent of the program that carry the
   time, and work there \parencite{knuth-1974}." Citatets ordalydelse och
   sida (268 enligt gängse hänvisning) måste prövas för hand, se 8.
10. **Rad 157–158**, "The remedy is differential testing: run both on the
    same input and compare." Belagt av yang-2011. Förslag: "The remedy is
    what compiler writers call differential testing, a term coined by
    William McKeeman in 1998: run both on the same input and compare
    \parencite{yang-2011}." — men **förnamnet William står inte i Yang
    m.fl.** (där "W. M. McKeeman" och i tacket "Bill McKeeman"); skriv "W. M.
    McKeeman" eller bara "McKeeman" om inte förnamnet beläggs på annat håll.
11. **Rad 121–122**, "physicists who simulate liquids and programmers of
    games do the same \parencite{allen-1987, samet-2006}". Ingen av de två är
    läst. Spelhalvan bärs av nystrom-2014 ("Spatial Partition"), och
    Reynolds föreslår själv gittret. Förslag: lägg till `nystrom-2014` i
    hänvisningen; allen-1987 står kvar som obelagd av mig tills boken lästs.

---

## 6. Förnamn, yrken, nationaliteter och årtal i löptexten

| rad | uppgift | läge |
|---|---|---|
| 123 | "Craig Reynolds" | Belagt: "Craig W. Reynolds" på artikelns första sida. |
| 123–124 | "simulated birds" | Belagt; Reynolds kallar dem "boids" ("bird-oid"). |
| 188 | "Gene Amdahl" | Belagt: Crossref "Gene M."; hill-2008 s. 34 och gustafson-1988 skriver "Gene Amdahl". |
| 188 | "in 1967" | Belagt (Crossref; hill-2008 ref. 1; gustafson-1988). |
| 190 | "Donald Knuth" | Belagt (Crossref "Donald E."). Årtalet 1974 står bara i hänvisningen. |
| 121–122 | "physicists who simulate liquids" | **Obelagt** som yrkesuppgift. Allen & Tildesleys bok är inte läst; att författarna eller metodens upphovsmän är fysiker (och inte kemister) har jag inte sett. Förslag: "those who simulate liquids molecule by molecule". |
| 150 | "Scientific programmers know the two-language problem" | Belagt i sak genom bezanson-2017 ("practitioners of numerical computing"). |

Inga nationaliteter, orter eller levnadsår förekommer i kapitlets löptext.

---

## 7. Arbeten belagda utan post

- **McKeeman WM (1998)**, "Differential testing for software", *Digital
  Technical Journal* 10(1): 100–107 — uppgifterna ur yang-2011:s
  litteraturlista [andra hand]. Ingen Crossref-post; HP:s värd svarade inte.
- **Teschner M, Heidelberger B, Müller M, Pomeranets D, Gross M (2003)**,
  "Optimized Spatial Hashing for Collision Detection of Deformable Objects",
  Proc. VMV, München 19–21 november 2003, s. 47–54 — läst i fulltext
  (författarens institutssida, cg.informatik.uni-freiburg.de; pdf sparad som
  `refs/inkommande/teschner-2003.pdf`). Ort och datum står i pdf:ens huvud,
  sidorna bara i institutets publikationslista. Ingen Crossref-post och
  ingen utgivarsida funnen, därför ingen bib-post.
- **Martin, del 2** (t-machine.org, 11 november 2007), "Entity Systems are
  the future of MMOG development – Part 2" — läst; samma sajt och signatur
  som martin-2007.
- **Bilas S (2002)**, GDC-föredrag om *Dungeon Siege* ("game objects") —
  omnämnt i martin-2007 och (spelet) i fabian-2018; bilderna gick inte att
  hämta. [andra hand]
- **NumPys dokumentation**, `numpy.sum`, avsnittet "Notes"
  (https://numpy.org/doc/stable/reference/generated/numpy.sum.html, läst
  2026-12-06) — partiell parvis summering.
- **Tillägget i Suns omtryck av Goldberg** ("Differences Among IEEE 754
  Implementations") — inte Goldbergs text; säger bl.a. att IEEE-standarden
  "does not guarantee that the same program will deliver identical results
  on all conforming systems". Läst men inte använt som belägg; den som vill
  citera det måste ange omtrycket, inte goldberg-1991.
- **Kahan 1965** (*CACM* 8(1): 40), **Wulf & McKee 1995** (*SIGARCH Comput.
  Archit. News* 23(1): 20–24), **Bentley & Friedman 1979** (*Comput. Surv.*
  11(4): 397–409) — bara OpenAlex-poster sedda; inte lästa, inte införda.
- I bibliografin sedan tidigare och användbara här: `westoby-1998`,
  `wright-2004`, `chave-2009`, `diaz-2016` (2.1); `monniaux-2008`
  (flyttalens fällor; inte läst i det här passet).

---

## 8. Fria för människa, hämtas för hand

| nyckel | verk | länk | vad som hände |
|---|---|---|---|
| knuth-1974 | Knuth 1974, *Comput. Surv.* 6(4) | https://dl.acm.org/doi/10.1145/356635.356640 (ACM:s sida säger "Free Access" enligt den text OpenAlex fångat) | ACM 403 (botkontroll). **Pröva: ordalydelsen "premature optimization is the root of all evil", sidan (268?), och om "measure" står i sammanhanget.** |
| amdahl-1967 | Amdahl 1967, AFIPS SJCC | https://dl.acm.org/doi/10.1145/1465482.1465560 | samma värd, inte försökt efter spärren. Pröva: vad Amdahl själv säger om den seriella andelen. |
| lam-2015 | Lam m.fl. 2015 | https://dl.acm.org/doi/10.1145/2833157.2833162 | samma värd (stängd enligt OpenAlex; oklart om fri) |
| gustafson-1988 | Gustafson 1988, *CACM* 31(5) | https://dl.acm.org/doi/pdf/10.1145/42411.42415 (bronze enligt OpenAlex); författarens kopia http://www.johngustafson.net/pubs/pub13/amdahl.pdf | författarens sajt 403; ACM inte försökt efter spärren |
| — | Kahan 1965; Bentley & Friedman 1979 | https://dl.acm.org/doi/pdf/10.1145/363707.363723 ; https://dl.acm.org/doi/pdf/10.1145/356789.356797 (bronze enligt OpenAlex) | samma värd, inte försökta |
| — | Wulf & McKee 1995 | https://dl.acm.org/doi/10.1145/216585.216588 | samma värd (stängd enligt OpenAlex) |
| acton-2014 | Acton, CppCon 2014 | https://www.youtube.com/watch?v=rX0ItVEVjHc | video; måste ses |
| allen-1987 | Allen & Tildesley 1987 | https://archive.org/details/computersimulati0000alle_s4a2 | utlåning (inloggning); sök "cell" / "linked list" |
| samet-2006 | Samet 2006 | https://archive.org/details/foundationsofmul00same | utlåning; inte försökt |
| gregory-2018 | Gregory, 3:e uppl. | (IA har bara 2:a uppl.: https://archive.org/details/gameenginearchit0000greg_d9n5) | utlåning; inte försökt. Sök "handle". |
| — | McKeeman 1998, *Digital Technical Journal* 10(1) | https://www.hpl.hp.com/hpjournal/dtj/vol10num1/vol10num1art9.pdf | värden svarade inte (ingen spärr, ingen fil) |
| — | Bilas 2002, GDC-bilder | http://scottbilas.com/files/2002/gdc_san_jose/game_objects_slides.pdf (länken i Martins inlägg) | sajten pekar om till GitHub, 404 |

Inte fria, så långt jag sett: `mcgill-2006` (Elsevier), `violle-2007`
(Wiley; HAL utan öppen fil), `higham-1993` (SIAM), `higham-2002` (SIAM; bara
innehållsförteckningen är fri hos MIMS).
