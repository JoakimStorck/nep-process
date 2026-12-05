# 01 Varför simulera en värld — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

## Kapitlets bärande fråga

Vad en modell är och vad den inte är, varför man bygger en värld underifrån
(organismer, vatten, näring) i stället för att skriva ned de mönster man vill
se, och vad en sådan värld kan bevisa. Läsaren ska efter kapitlet ha en karta
över hela nep-process: hur stor världen är, vad den består av, i vilken takt
den räknas och vad den i dag faktiskt gör.

---

## 1.1 Modell och verklighet

**I allmänhet.**

- En modell är en avsiktlig förenkling som svarar på en fråga; dess värde
  mäts mot frågan, inte mot hur mycket av verkligheten den innehåller. Den
  klassiska formuleringen är George Box "alla modeller är fel, men vissa är
  användbara". [allmän kunskap — källa behövs; förslag: Box GEP (1976),
  "Science and statistics", *J. Am. Stat. Assoc.* 71: 791–799, och Box
  (1979), "Robustness in the strategy of scientific model building", där
  den citerade frasen står.]
- Bilden av kartan som är lika stor som landet (Borges, "Om exakthet i
  vetenskapen") används ofta för att visa att en fullständig modell är
  oanvändbar. [allmän kunskap — källa behövs; förslag: Borges JL (1946),
  "Del rigor en la ciencia".] Korzybskis "kartan är inte terrängen" hör till
  samma tankefigur. [allmän kunskap — källa behövs; förslag: Korzybski A
  (1933), *Science and Sanity*.]
- Richard Levins beskrev en avvägning mellan generalitet, realism och
  precision i populationsbiologiska modeller: en modell kan sällan maximera
  alla tre. [allmän kunskap — källa behövs; förslag: Levins R (1966), "The
  strategy of model building in population biology", *American Scientist*
  54: 421–431.]
- Inom vetenskapsfilosofin behandlas simuleringen som något mellan teori och
  experiment: man "experimenterar" på en modell man själv byggt.
  [allmän kunskap — källa behövs; förslag: Winsberg E (2010), *Science in the
  Age of Computer Simulation*, University of Chicago Press; Peck SL (2004),
  "Simulation as experiment: a philosophical reassessment for biological
  modeling", *TREE* 19: 530–534; Morgan MS & Morrison M (red., 1999),
  *Models as Mediators*, Cambridge UP.]
- Ekologin har två traditioner: ekvationsmodeller över populationer
  (Lotka–Volterra och efterföljare) och individbaserade modeller, där
  populationens beteende uppstår ur individernas. Den senare växte fram
  under 1970–80-talen, med skogsmodellen JABOWA som ett tidigt exempel.
  [allmän kunskap — källa behövs; förslag: Botkin DB, Janak JF, Wallis JR
  (1972), "Some ecological consequences of a computer model of forest
  growth", *J. Ecol.* 60: 849–872; Huston M, DeAngelis D, Post W (1988), "New
  computer models unify ecological theory", *BioScience* 38: 682–691;
  DeAngelis DL & Gross LJ (red., 1992), *Individual-based Models and
  Approaches in Ecology*, Chapman & Hall.] Kapitel 10 tar upp historien.

**I modellen.**

- nep-process är en individbaserad modell: varje planta och varje djur är en
  egen organism med arvsmassa, kropp och plats (`organism_store.py`). Världen
  runt dem är cellfält: höjd, markvatten, sjöar, löst näring, förna och
  kadaver (`world.py`). *Byggt.*
- Modellen svarar inte på en enda fråga. Visionen i manifestet
  (`README.md`, "Vision") är en värld där "primärproduktionen är levande,
  inte ett bakgrundsfält", där "ekologiska strukturer uppstår underifrån,
  utan att kodas uppifrån", och där komplexitet har en kostnad. Det är en
  förklaringsmodell, inte en prognosmodell.
- Modellen är inte en avbildning av en verklig plats. Den ligger på en
  planet som fröet bestämmer (`docs/varldens-skala.md` 5.4), vid en vald
  latitud (30° N i de gällande scenarierna), och den har jordens fysik och
  litteraturens tal där de finns.
- Gränsen mellan modell och konvention hålls uttryckligt: varje grunddokument
  märker sina avsnitt *Byggt*, *Mätt*, *Beslutat*, *Förslag* eller
  *Falsifierat*, och bilden räknar upp de konventioner den ritar med
  (`docs/bilden.md` 2, 15). Kapitel 6 tar upp det.

**Förankring.** Inget tal i det här avsnittet; de förankrade talen står i
kapitel 13–24.

**Friheter.** Att en planet beskrivs men inte simuleras, och att regionen är
ett utsnitt (kapitel 3), är modellens största medvetna förenkling på
rumsskalan.

**Vägval.** Manifestet (april 2026) beskriver ett "prototypstadium" som
migrerades fas för fas till dagens form, utan att den fungerande koden
kastades (`README.md`, "Migrationsstrategi"). Det förklarar varför faunan
fortfarande bär sitt tillstånd i objekt (kapitel 4).

---

## 1.2 Mekanism och mönster

**I allmänhet.**

- En *fenomenologisk* modell beskriver ett samband (en kurva genom data); en
  *mekanistisk* modell bygger sambandet ur processerna bakom det. Den
  mekanistiska kan extrapoleras utanför sina data, den fenomenologiska
  sällan. [allmän kunskap — källa behövs; förslag: Levins 1966 ovan;
  Kirchner JW (2006), "Getting the right answers for the right reasons:
  linking measurements, analyses, and models to advance the science of
  hydrology", *Water Resour. Res.* 42: W03S04.]
- *Emergens* kallas det när ett mönster på systemnivå uppstår ur lokala
  regler utan att någon regel nämner det: flockar ur tre lokala regler,
  trafikköer ur enskilda förare. "Svag emergens" är det som bara går att
  härleda genom att köra simuleringen. [allmän kunskap — källa behövs;
  förslag: Bedau MA (1997), "Weak emergence", *Philosophical Perspectives*
  11: 375–399; Reynolds CW (1987), "Flocks, herds and schools: a
  distributed behavioral model", *Computer Graphics* 21(4): 25–34; Holland
  JH (1998), *Emergence: From Chaos to Order*.]
- *Mönsterorienterad modellering* (POM) är metoden att pröva en individbaserad
  modell mot flera oberoende mönster på olika nivåer samtidigt (storleksfördelning,
  rumslig struktur, tidsserier). En modell som återger ett mönster kan göra
  det av fel skäl; flera mönster på en gång utesluter de flesta felaktiga
  strukturer. [allmän kunskap — källa behövs; förslag: Grimm V, Revilla E,
  Berger U m.fl. (2005), "Pattern-oriented modeling of agent-based complex
  systems: lessons from ecology", *Science* 310: 987–991; Wiegand T,
  Jeltsch F, Hanski I, Grimm V (2003), "Using pattern-oriented modeling for
  revealing hidden information", *Oikos* 100: 209–222.]
- *Ekvifinalitet*: många parameteruppsättningar eller strukturer kan ge samma
  utfall, så ett gott anpassat utfall bevisar inte att mekanismen är rätt.
  [allmän kunskap — källa behövs; förslag: Beven K (2006), "A manifesto for
  the equifinality thesis", *J. Hydrol.* 320: 18–36.]

**I modellen.**

- **Principen** är den första i CLAUDE.md: "Kod ska modellera en process,
  inte producera ett önskat utfall." Kapitel 6 tar den i detalj.
- **Exempel på mönster som uppstår utan att kodas:**
  - bäckar, sjöar och fåror ur terrängen och regnet (`docs/geologin-och-vattnet.md`
    1–2; i `oppen6` 27 sjöar, 18 % av ytan, i loggen till 0417);
  - den första splittrande selektionen: strukturandelen väljs nedåt där
    vattnet binder och uppåt där näringen gör det (`TODO.md` 1, efter 0270);
  - flockarnas sammanhållning, som beror på hur ofta djuren fattar beslut
    (timticken: par kvar inom 50 m efter tio dygn 0,58 mot 0,42 vid
    dygnstick, `docs/varldens-skala.md` 2.3).
- **Mönster som prövas mot facit, flera samtidigt.** Florans facittabell
  (`docs/vaxternas-livscykel.md` 10.6a) ställer modellens produktion,
  rotandel, bladarealindex, ljus vid marken, kväve, vattnets pris och
  årstid mot verkligheten i en och samma tabell. Det är POM i praktiken, men
  projektet använder inte begreppet. Tabellen visar också hur mönstren kan
  gå isär: vattnets pris stämmer (200–204 kg/kg mot FAO:s 180–300), medan
  bladarealindex är en tiondel av det verkliga.

**Förankring.** Facittabellens källor: Scurlock (produktion, tab. 5–6),
Monsi & Saeki (bladarealindex och ljus, tab. 5, s. 553), Booth (kväve, s.
147), FAO 66 (vattnets pris), Wingler & Hennessy 2016 (årstiden), enligt
`docs/vaxternas-livscykel.md` 10.6a; filerna `scurlock-2002`,
`monsi-1953`, `booth-2005`, `steduto-2012` (FAO 66) och `wingler-2016`
finns i `refs/`.

**Friheter.** Ett mönster som uppstår är inte automatiskt rätt mönster.
Flera av modellens emergenta drag har visat sig bero på upplösningen snarare
än på biologin (timticken fördubblade beståndet, kapitel 3).

---

## 1.3 Vad en simulering kan visa, och vad den inte kan

**I allmänhet.**

- En simulering kan visa att en mekanism *räcker* för att ge ett mönster
  (tillräcklighetsbevis, "growing" ett fenomen), men inte att det är den
  mekanism som verkar i naturen. [allmän kunskap — källa behövs; förslag:
  Epstein JM & Axtell R (1996), *Growing Artificial Societies*, MIT Press;
  Epstein JM (1999), "Agent-based computational models and generative
  social science", *Complexity* 4(5): 41–60.]
- Den kan också visa att en mekanism *inte* räcker, och det är ofta det mest
  värdefulla utfallet.
- Den kan inte valideras i strikt mening: Oreskes m.fl. menar att numeriska
  modeller av öppna naturliga system bara kan bekräftas, inte verifieras
  eller valideras. [allmän kunskap — källa behövs; förslag: Oreskes N,
  Shrader-Frechette K, Belitz K (1994), "Verification, validation, and
  confirmation of numerical models in the earth sciences", *Science* 263:
  641–646; Rykiel EJ (1996), "Testing ecological models: the meaning of
  validation", *Ecol. Model.* 90: 229–244.] Skillnaden mellan verifiering och
  validering hör till kapitel 5.
- Kaotiska system har känsligt beroende av begynnelsevillkoren: banor skiljs
  åt, och bara statistiken över många banor bär information. [allmän
  kunskap — källa behövs; förslag: Lorenz EN (1963), "Deterministic
  nonperiodic flow", *J. Atmos. Sci.* 20: 130–141.]

**I modellen.** Vad den i dag kan och inte kan visa, enligt dokumenten:

- **Kan:** jämföra två varianter av en mekanism med samma frön och visa
  riktning och storlek (`TODO.md` 2: korta mätningar per ändring). Visa att
  en mekanism inte räcker: "Spegeln bär in det bestånd som finns och kan inte
  rädda ett som svälter" (`docs/varldens-skala.md` 5.3).
- **Kan inte (än):**
  - säga något om jämvikt innan floran svängt in: 75–140 år
    (`TODO.md` 1, M0) — kortare mätningar har visat sig vara transienter;
  - skilja små effekter i faunan: en effekt på 10 % i födslarna kräver
    omkring 150 frön (`TODO.md` 2, mätt efter 0390);
  - säga hur mycket växtlighet en verklig gräsmark vid samma klimat bär:
    floran är omkring en tiopotens för gles ovan jord
    (`docs/vaxternas-livscykel.md` 10.6a);
  - säga något om populationsreglering som inte är randens: beståndet i
    `oppen6-256` bars länge av invandrare (`docs/scenariers-anatomi.md` 3).
- **Ogiltigförklarade slutsatser** har en egen lista
  (`docs/scenariers-anatomi.md` 4): inkörningen, ett frö, medelvärden över
  sneda fördelningar, kadensbyte utan prov.

**Friheter.** Modellen är inte kalibrerad mot en plats och gör inga
prognoser.

---

## 1.4 Den här världen i korthet

En översikt för läsaren, med siffror. Alla tal från `oppen6` och
`oppen6-256` (de gällande scenarierna sedan 0367–0368).

**Platsen.** Ett utsnitt ur en planet med jordens radie. Fröet 1 bestämmer
planeten, och regionen ligger vid 30° N, 8,5° O, 166 km från kusten och 33 m
över havet (`scenarios/oppen6.yaml`, filhuvudet). Klimatet härleds ur
latituden och kontinentaliteten (0,55): årsmedel 21,7 °C, amplitud ±8,2 °C,
kallast 13,4 och varmast 29,9 °C, eftersläpning 0,8 månader (logg
`runs/p0417/ar-efter-s1.txt`). Nederbörden är världens egen parameter
(`README.md` 7). *Byggt.*

**Rummet.** En sexhörning av hexagonala celler, varje cell 100 m² (en ar),
cellcentrum 10,746 m isär (`docs/varldens-skala.md` 1):

| scenario | celler | yta | mått |
|---|---|---|---|
| `oppen6` (rökprovet) | 3 997 | 0,40 km² | 0,78 × 0,68 km |
| `oppen6-256` (referensvärlden) | 65 269 | 6,53 km² | 3,17 × 2,75 km |
| `oppen6-1024-utan-fauna` | 1 049 617 | 105 km² | 12,7 × 11,0 km |

"Det är ett landskap, inte en kontinent" (`docs/varldens-skala.md` 1.2).

**Tiden.** Tidsenheten är månaden; ticken en timme sedan 0398 (730,5 tick
per månad). Djurens snabba funktioner räknas varje timme, världens vatten
varje dygn och floran varje vecka (kapitel 3).

**Delarna**, med grunddokument:

| del | vad | grunddokument |
|---|---|---|
| planet och terräng | fraktal höjd över ett klot, skorpa, hav | `docs/geologin-och-vattnet.md` 2 |
| klimat | sol, årstid och temperatur ur latitud; regn, ET₀ (Penman–Monteith) | `docs/varldens-skala.md` 3; `klimat.py` |
| vatten | markvatten, grundvatten, sjöar, fåror; löses till jämvikt varje dygn | `docs/geologin-och-vattnet.md` 1, 7 |
| näring | vittring, kväve ur luften, förna, nedbrytning, urlakning | `docs/geologin-och-vattnet.md` 7 |
| flora | plantor som individer: ljus, vatten, kväve, kolförråd, rot och skott, frö | `docs/vaxternas-livscykel.md` |
| faunans kropp | energi, kväve, tarm, reserv, foster, åldrande | `docs/metabolismen.md` |
| faunans form | mått ur massan, munnen, benen | `docs/djurens-anatomi.md` |
| sinnen och rörelse | sektorperceptet, sikten, ropet, nätet, sömnen, flocken | `docs/synens-axlar.md` |
| population | två kön, parning, strid, rang, invandring | `docs/design-regleringen.md` |
| bilden | three.js-klient i förstaperson, som mätinstrument | `docs/bilden.md` |

**Siffror ur ett år i `oppen6`** (0417, frö 1, 8 766 tick,
`runs/p0417/ar-efter-s1.txt`):

- plantor 16 190 → 20 795; florans massa 33 → 46 ton;
- djur 40 → 77, med 67 födslar, 98 dödsfall och 376 unika individer;
- sjöar 18 % av ytan (27 stycken, den största 577 celler), hav 0 %;
- vattenbalansen sluter sig på 2,3·10⁻¹⁶ relativt;
- körtiden 210 s för året (23,9 ms per tick), uppstarten 23 s.

**Siffror ur `oppen6-256`:** omkring 300 000 plantor och 80–90 djur
(`docs/varldens-skala.md` 2.3, 2.5); omkring 290 ms per simulerat dygn
efter 0405–0412 (2.5, "Läget 5 december"). Djuren väger omkring 0,4–1,1 kg
i medel (1.1, 2.3).

**Koden i siffror** (radantal vid 0417): `population.py` 7 937,
`agent.py` 5 975, `world.py` 2 265, `phenotype.py` 2 054,
`run_headless.py` 2 319, `invariants.py` 1 302, `organism_store.py` 1 095,
`grid.py` 999, `flora_growth.py` 922, `kropp_karna.py` 1 034,
`rorelse_karna.py` 343; webbklienten i `web/js/` 3 767. Grunddokumenten
omkring 11 800 rader, KRONIKA.md 15 400.

**Arbetsformen**, som bok och läsare kan behöva veta om: en ändring per
commit, numrerad (0001–0417), med en rad och en sektion i KRONIKA.md; ett
rökprov på 90 simulerade dygn (omkring 40 s) med en invariantsvit före varje
commit (CLAUDE.md). Kapitel 5–6 och 27 tar upp det.

> **Formler för referens.** Inga i kapitlet.

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 1.1 | Världen i ett blad: regionen på planeten, sexhörningen, omlandet och randen, med skalstock | schema | `docs/varldens-skala.md` 1.2, 5.3–5.4; atlasverktyget enligt 5.4 punkt 6 | måste ritas |
| 1.2 | Delarna och deras kopplingar: klimat → vatten → näring → flora → fauna → förna, med pilar för flödena | schema | tabellen ovan; `world.py` `_step_passen`; `Population.step` | måste ritas |
| 1.3 | Landskapet i förstaperson (en stillbild ur webbklienten) | bild | `runs/bild3d/` (t.ex. `p0415/oga.png`, `p0416/ovanifran.png`) | finns |
| 1.4 | Ett år i `oppen6`: plantor, florans massa och djur per kvartal | diagram | `runs/p0417/ar-efter-s1.txt` … `s6.txt` | går att göra |
| 1.5 | Mönster mot facit: florans facittabell som stapelpar (modell/verklighet, logaritmisk axel) | diagram | `docs/vaxternas-livscykel.md` 10.6a; `runs/p279/facit.txt` | går att göra |
| 1.6 | Tre skalor: `oppen6`, `oppen6-256`, `oppen6-1024` som sexhörningar i samma skala | schema | `docs/varldens-skala.md` 1.2 | går att göra |

## Ännu inte i modellen

- Rovdjur som egen nisch: predationen finns i koden (`_step_predation`),
  men grundarna är växtätare (`fauna.kost: vaxtatare`, 0370).
- Omlandets biologi och ett grovt rutnät av regioner (*Förslag*,
  `docs/varldens-skala.md` 6).
- Humus och immobilisering i kvävets kretslopp, underhållsrespiration hos
  plantorna (`rapporter/2026-11-30-heuristik-granskning.md`, H9 och H12;
  P4 i `TODO.md`).
- Väder mellan åren; vind (fast 2 m/s i ET₀, `docs/bilden.md` 9.8).

## Källor i kapitlet

- Från `refs/`: `scurlock-2002`, `monsi-1953`, `booth-2005`, `steduto-2012`,
  `wingler-2016` (via facittabellen).
- Saknas och behövs (allmän kunskap): Box 1976/1979; Levins 1966; Grimm m.fl.
  2005 (POM); Oreskes m.fl. 1994; Rykiel 1996; Epstein & Axtell 1996; Bedau
  1997; Reynolds 1987; Beven 2006; Kirchner 2006; Lorenz 1963; Botkin m.fl.
  1972; Huston m.fl. 1988; DeAngelis & Gross 1992; Winsberg 2010; Peck 2004.
- Jämförbara helhetsmodeller som kan nämnas: Madingley, en allmän
  ekosystemmodell med kohorter av organismer [allmän kunskap — källa
  behövs; förslag: Harfoot MBJ m.fl. (2014), "Emergent global patterns of
  ecosystem structure and function from a mechanistic general ecosystem
  model", *PLoS Biol.* 12: e1001841; Purves D m.fl. (2013), "Time to model
  all life on Earth", *Nature* 493: 295–297].
