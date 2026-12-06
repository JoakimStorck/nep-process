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


---

# Kapitel 1 (varför simulera en värld) — källpass 6 december 2026

Kapitel: `book/chapters/01-why-simulate.tex` (248 rader, läget 0425).
Underlag: `book/material/01-why-simulate.md`. Arbetsfiler: `k01/`
(Crossref-svar i `cr/`, OpenAlex i `oa/`, text i `txt/`, pdf i `pdf/`,
hämtlogg `hamtlogg.tsv`, sammanfattningarna samlade i `txt/_abs.txt`).
Inget i projektet är ändrat utom tretton nya pdf:er i `refs/inkommande/`.
Inga simuleringar eller projektskript har körts.

Läsnivåer inom hakparentes: [läst i fulltext], [läst sammanfattningen],
[bara bibliografiskt belagd], [egen räkning], [andra hand],
[ej verifierat mot källan]. "Läst i fulltext" betyder att jag har texten
och har läst sammanfattningen, inledningen och de ställen som anges med
sida; ingen källa är läst från pärm till pärm, och det jag påstår om dem
är bara det som står på de angivna ställena. Sidor anges som pdf-sida i
den sparade filen där filen inte bär tidskriftens paginering (det gäller
`bedau-1997`, `beven-2006`, `oreskes-1994`, `reynolds-1987`, `grimm-2005`,
`epstein-2006` och `leutbecher-2008`, som alla är författar- eller
arkivversioner).

Utfall i korthet. Kapitlet citerar 18 källor på 12 ställen (listan i
uppdraget stämmer mot .tex-filen; därtill fem källor i modellrutan rad
120–121 som hör till projektets egna uppgifter och inte är prövade här).
Av de 18 är 5 lästa i fulltext (`bedau-1997`, `beven-2006`, `grimm-2005`,
`oreskes-1994`, `reynolds-1987`), 8 i sammanfattning (`botkin-1972`,
`box-1976`, `epstein-1996`, `epstein-1999`, `huston-1988`,
`kirchner-2006`, `lorenz-1963`, `winsberg-2010`) och 5 är kvar som post
(`borges-1946`, `box-1979`, `levins-1966`, `peck-2004`, `rykiel-1996`).
Nya poster: 16 (8 fulltext, 6 sammanfattning, 2 post).

Ett förbehåll om hämtningen. `lorenz-1963` spärrades hos AMS (403) och är
inte hämtad från annat håll. `kirchner-2006` spärrades hos Wiley
(Cloudflare) och är inte hämtad från annat håll. För `bedau-1997`,
`reynolds-1987` och `oreskes-1994` hämtade jag direkt från författarens
egen sida utan att först pröva förlaget; `grimm-2005` kommer ur CSIC:s
institutionsarkiv (medförfattaren Revillas deponering). Kopior som ligger
på tredje parts kurs- och läsgruppssidor (Levins hos UBC, Epstein 1999 hos
UVM, Rykiel hos Northwestern, Box hos gwern.net, Oreskes hos WHOI) har jag
inte rört; de står i lista 8.

---

## 1. De redan citerade källorna, ställe för ställe

Domar: STÄMMER / AVVIKER / GÅR INTE ATT FINNA / EJ PRÖVAD (källan inte
åtkomlig). Där en dom vilar på sammanfattningen står det.

### box-1976, box-1979 — rad 25–27

Läsnivå nu: `box-1976` sammanfattning (Crossref/OpenAlex), `box-1979`
post. Fulltexterna är stängda (Taylor & Francis, Elsevier); DTIC:s kopia
av 1979 års text som MRC-rapport svarade 403.

- Rad 25–27, "The statistician George Box put it in a phrase that has been
  quoted ever since: all models are wrong, but some are useful":
  **EJ PRÖVAD** mot fulltext. Sammanfattningen av 1976 års artikel
  innehåller inte frasen; den talar om att "devise parsimonious but
  effective models, to worry selectively about model inadequacies"
  [läst sammanfattningen]. Den befintliga bib-posten för `box-1979` anger
  att frasen är en avsnittsrubrik på s. 202, sedd av ett tidigare pass i
  en skanning som jag inte har hämtat [andra hand]. Att 1976 års text bara
  har första halvan ("Since all models are wrong the scientist cannot
  obtain a 'correct' one by excessive elaboration") och att hela frasen
  kommer först 1979 är vad sökträffarnas sammandrag säger och vad jag
  minns [ej verifierat mot källan]. Om det håller bär `box-1976` inte den
  citerade frasen, bara tanken; se lista 5 punkt 1.
- "The statistician": yrket står inte i det jag läst; sammanfattningen
  nämner bara Fishers statistik vid Rothamsted. Se lista 6.
- Epstein 2008 (ny, fulltext) citerar frasen i samma form: "As George Box
  famously put it, 'All models are wrong, but some are useful'" (stycke
  1.12) [läst i fulltext] — belägg för att den citeras, inte för var den
  står.

### borges-1946 — rad 27–30

Läsnivå nu: post. Originalet går inte att få fritt. Bibliografin är
omläst i Mascioto 2022 (*Anclajes* 26(3), sparad som `mascioto-2022.pdf`).

- Rad 27–30, fabeln om kartan: **EJ PRÖVAD**. Jag har inte läst Borges
  text i det här passet. Kapitlets återgivning (kartan lika stor som riket
  och sammanfallande med det punkt för punkt; senare släkten fann den
  onyttig och lämnade den åt vädret) stämmer med hur jag minns texten
  [ej verifierat mot källan].
- Mascioto s. 113 (pdf-sida 14): texten "había aparecido en el número 3 y
  poco después había integrado la Historia Universal de la Infamia de 1954
  y Cuentos breves y extraordinarios (1955)", och s. 104 (pdf-sida 5): avdelningen
  "Museo" i *Los Anales de Buenos Aires* gick "desde el número 3 al 11,
  bajo el seudónimo de B. Lynch Davis" [läst i fulltext]. Stycket
  publicerades alltså inte under Borges namn utan under en pseudonym som
  han delade med Bioy Casares. Kapitlets "Jorge Luis Borges made the same
  point as a fable" följer den vanliga tillskrivningen; se lista 5
  punkt 2.

### levins-1966 — rad 32–35

Läsnivå nu: post (JSTOR stängt). Prövad i andra hand mot Hasnes-Beninson
2024 (ny, fulltext, öppen hos Springer), som refererar och citerar Levins
med sida, och mot sammanfattningen av Orzack och Sober 1993.

- Rad 32–35, "argued in 1966 that a model can seldom be general, realistic
  and precise all at once, and that the modeller must choose which of the
  three to give up": **STÄMMER** [andra hand]. Hasnes-Beninson s. 4:
  "Levins then stated three desiderata to be maximized (generality,
  realism, and precision) ... since maximizing all three desiderata would
  result in unmanageable models ... one desideratum has to be sacrificed
  in order to maximize the other two" (med hänvisning till Levins 1966,
  s. 422). Orzack och Sober, sammanfattningen: Levins hävdar "that model
  building involves a necessary trade-off among generality, realism and
  precision" [läst sammanfattningen].
- "The population biologist": inte ordagrant i det jag läst.
  Hasnes-Beninson s. 2 ger födelseår 1930, Brooklyn, och grundexamen i
  matematik och jordbruk vid Cornell; s. 27 att han 1966 var vid
  University of Puerto Rico och året därpå flyttade till Chicago
  [läst i fulltext]. Rimligt men obelagt som yrkesbeteckning; lista 6.
- Rad 35–36, väderprognosen och lärobokens rovdjursekvation som exempel:
  **GÅR INTE ATT FINNA** i det jag läst. Hasnes-Beninson s. 4–5 återger de
  tre strategierna utan dessa exempel: (1) offra generalitet för realism
  och precision, "only applicable to particular situations"; (2) offra
  realism för generalitet och precision; (3) offra precision för realism
  och generalitet, Levins eget val (s. 5, med Levins 1966, s. 422). Att
  Levins själv ger Volterras ekvationer som exempel på (2) är vad jag
  minns [ej verifierat mot källan]. Väderprognosen är kapitlets eget
  exempel. Lägg märke till att (2) hos Levins vinner både generalitet och
  precision; kapitlets "gives up realism for generality" nämner bara det
  ena.
- Rad 38–39, "Levins's triangle": ordet triangel står inte i det jag
  läst; Hasnes-Beninson talar om "three desiderata" och "three modeling
  strategies". Se lista 5 punkt 4.

### botkin-1972, huston-1988 — rad 41–47

Läsnivå nu: `botkin-1972` sammanfattning (OpenAlex ger artikelns hela
inledande sammanfattning), `huston-1988` sammanfattning (bara ett utdrag
ur första sidan). Båda stängda hos JSTOR/OUP. Prövade också mot
`deangelis-2014` (finns, `refs/inkommande/deangelis-2014.pdf`, omläst
s. 1).

- Rad 42–46, "In 1972 Daniel Botkin, James Janak and James Wallis
  described a forest in which every tree on a small plot was tracked
  separately, shaded by its taller neighbours and growing according to its
  own light": **STÄMMER i sak, detaljerna EJ PRÖVADE mot Botkin.**
  Förnamnen stämmer med Crossref (Daniel B., James F., James R.).
  Botkins sammanfattning: "A computer simulation of forest growth is now
  developed that successfully reproduces the population dynamics of the
  trees in a mixed-species forest of north-east North America", byggd för
  Hubbard Brook, med tillståndsändringar som "a function of the present
  state and random components" [läst sammanfattningen]. Att varje träd
  följs för sig och skuggas av högre grannar står inte i sammanfattningen;
  det står i DeAngelis och Grimm 2014, s. 1: JABOWA beskrev successionen i
  luckor "(typically 1000 m2) by taking into account the differential
  effects of shading on trees of different species and different heights
  in relation to their neighbors", och "a tree is characterized by only
  one state variable, its stem diameter" [läst i fulltext]. "Small plot":
  DeAngelis och Grimm säger omkring 1000 m²; Botkins egen provyta har jag
  inte läst [ej verifierat mot källan].
- Rad 41, "grew up with the computer in the 1970s and 1980s":
  **STÄMMER** mot DeAngelis och Grimm 2014, s. 1: "They have been used in
  ecology for more than four decades" och "The first major use of an
  individual-based model was that of JABOWA" [läst i fulltext].
- Rad 46–47, "the behaviour of the population is not written down. It
  arises from the individuals": **STÄMMER** mot DeAngelis och Grimm 2014,
  s. 1: "individual-based models are bottom-up models in which
  population-level behaviors emerge from the interactions among autonomous
  individuals" [läst i fulltext]. Hustons utdrag säger det från andra
  hållet: de klassiska modellerna "combine many individual organisms and
  assume that they can be described by a single variable, such as
  population size" [läst sammanfattningen].

### winsberg-2010, peck-2004 — rad 47–49

Läsnivå nu: `winsberg-2010` sammanfattning (förlagets baksidestext hos
Crossref), `peck-2004` post (ingen sammanfattning, stängd).

- Rad 47–49, "something between a theory and an experiment: an experiment
  on a world one has built oneself": **EJ PRÖVAD** mot de citerade.
  Förlagstexten för Winsberg 2010 nämner bara att boken tar upp "the
  relationship between simulation and experiment" [läst
  sammanfattningen]. Närmast kommer sammanfattningen av Winsberg 2003
  (ny): "Many discussions of simulation, and indeed the term 'numerical
  experiments,' invoke a strong metaphor of experimentation. On the other
  hand, many simulations begin as attempts to apply scientific theories.
  This has lead many to characterize simulation as lying between theory
  and experiment" [läst sammanfattningen]. Winsberg återger alltså
  "mellan teori och experiment" som andras karakteristik och sätter sig
  att förlika de två synsätten; se lista 5 punkt 6.

### kirchner-2006 — rad 79–86

Läsnivå nu: sammanfattning (Crossref). Wiley svarade med botkontroll.

- Rad 82–86, den fenomenologiska modellen är pålitlig inom sina data och
  opålitlig utanför, den mekanistiska "can be taken to places where no one
  has measured, because what it carries there is the cause and not the
  curve": **GÅR INTE ATT FINNA** i sammanfattningen; fulltexten **EJ
  PRÖVAD**. Sammanfattningen handlar om något angränsande: Kirchner vill
  ha modeller "that are minimally parameterized and therefore stand some
  chance of failing the tests that they are subjected to", varnar för
  "increasingly elaborate and parameter-rich models that may succeed as
  mathematical marionettes, dancing to match the calibration data even if
  their underlying premises are unrealistic", och slutar: "not only
  developing theories that get the right answers but also testing whether
  they get the right answers for the right reasons" [läst
  sammanfattningen]. Orden phenomenological och mechanistic förekommer
  inte där. Kirchners ärende passar bättre vid rad 95–97 (rätt svar av fel
  skäl) än här. Påståendet på rad 82–86 bärs däremot av Evans 2012 och
  Stillman m.fl. 2015 (nya; avsnitt 2.3).

### bedau-1997, reynolds-1987 — rad 88–93

Läsnivå nu: båda fulltext. Bedau från författarens sida vid Reed College
(förtryck utan tidskriftens paginering, 28 sidor); Reynolds från
författarens sida red3d.com (13 sidor).

- Rad 88–89, definitionen av emergent: **STÄMMER** i sak. Bedau, pdf-sida
  4: mikrodynamiken är "local" i den meningen att en dels tillstånd följer
  av "nearby" delars tillstånd strax innan [läst i fulltext].
- Rad 89–90, "A flock of simulated birds arises from three rules about a
  bird's nearest neighbours": **STÄMMER, med en skärpning.** Reynolds,
  pdf-sida 6: "1. Collision Avoidance: avoid collisions with nearby
  flockmates 2. Velocity Matching: attempt to match velocity with nearby
  flockmates 3. Flock Centering: attempt to stay close to nearby
  flockmates". Reglerna gäller "nearby flockmates", och pdf-sida 8
  definierar grannskapet som "a spherical zone of sensitivity centered at
  the boid's local origin", alltså ett avstånd och inte de närmaste
  grannarna [läst i fulltext]. "Nearest neighbours" är en annan modell
  (det topologiska grannskapet hos Ballerini m.fl. 2008, som finns i
  `refs/`). Se lista 5 punkt 8.
- Rad 90–91, trafikstockningen "arises from drivers who each only watch
  the car in front": **GÅR INTE ATT FINNA** i någon av de två. Reynolds
  nämner trafik bara som tänkbar tillämpning, pdf-sida 10: "Traffic
  patterns, such as the flow of cars on a freeway, is a flock-like motion"
  [läst i fulltext]. Belägg finns i Sugiyama m.fl. 2008 och Nagel och
  Schreckenberg 1992 (nya; avsnitt 2.4).
- Rad 91–93, "Some emergent patterns can be derived in no other way than
  by running the simulation and looking": **STÄMMER.** Bedau, pdf-sida 4:
  "Macrostate P of S with microdynamic D is weakly emergent iff P can be
  derived from D and S's external conditions but only by simulation"
  [läst i fulltext]. Ett förbehåll som Bedau själv gör, pdf-sida 23: "I
  know no proof that the unlimited growth of the R pentomino and
  glider-spawning probability can be derived only by simulation; for all I
  know there is no such proof". Att något bara går att härleda genom
  simulering är alltså i de enskilda fallen empiriskt stött, inte bevisat.

### beven-2006 — rad 95–99

Läsnivå nu: fulltext (Lancasters arkiv, författarmanuskript, 31 sidor).

- Rad 95–99, många strukturer och många inställningar ger samma utfall,
  "The hydrologist Keith Beven calls this equifinality": **STÄMMER.**
  Sammanfattningen, pdf-sida 1: "the potential for multiple acceptable
  models as representations of hydrological and other environmental
  systems (the equifinality thesis)", och "equifinality of models and
  parameter sets in providing acceptable fits to observational data".
  Pdf-sida 4: "The term equifinality has a long history in geomorphology,
  indicating that similar landforms might arise as a result of quite
  different sets of processes and histories ... The term was also used in
  the text of General Systems Theory of von Bertalanffy (1968) and was
  adopted for the environmental modelling context by Beven (1993)"
  [läst i fulltext]. Kapitlets "calls this" är riktigt; ordet är inte
  Bevens eget. "Hydrologist" står inte som titel i texten (hemvisten är
  "Lancaster University, UK" och ämnet hydrologiska modeller); lista 6.

### grimm-2005 — rad 99–104

Läsnivå nu: fulltext. Filen är CSIC:s deponerade kopia (RTF med den
tryckta artikelns text, spalterna om varandra; omvandlad till pdf och
sparad). Sidnummer går inte att ange; jag anger avsnitt.

- Rad 99–103, pröva mot flera oberoende mönster på olika nivåer:
  **STÄMMER.** Inledningen: "in POM, multiple patterns observed in real
  systems at different hierarchical levels and scales are used
  systematically to optimize model complexity and to reduce uncertainty".
  Avsnittet "Patterns for Model Structure": "Ideally, the patterns used to
  design a model occur at different spatial and temporal scales and
  different hierarchical levels" [läst i fulltext].
- Rad 101–103, exemplen (individernas storlek, deras ordning i rummet,
  beståndets gång över tiden): kapitlets egna exempel, förenliga med
  artikelns. Grimms egna: bokskogens horisontella mosaik, lodräta
  skiktning och fallna stammar (figur 2), och rabiesvågen hos rödräv
  [läst i fulltext].
- Rad 103–104, "A wrong mechanism may pass one such test by luck; it
  seldom passes five": **AVVIKER** som hänvisat påstående; talet fem är
  inte artikelns allmänna sats. Det närmaste är rutan om mönster: "Useful
  patterns need not be striking; qualitative or 'weak' patterns can be
  powerful in combination ... Each of these characteristic patterns
  excludes many individuals", och ett fall där talet fem faktiskt står
  (avsnittet "Patterns for Parameters"): i en modell av brunbjörnens
  spridning från Slovenien in i Alperna "two data sets were used to
  identify five patterns ... The indirect modeling analysis started with
  557 random parameter sets ... The five observed patterns were used as
  filters: Only 10 of the 557 parameter sets reproduced all of them. This
  parameter filtering reduced the model's global sensitivity by a factor
  of 4" [läst i fulltext]. Fallet gäller parameteruppsättningar, inte
  mekanismer. Se lista 5 punkt 10.

### epstein-1996, epstein-1999 — rad 138–144

Läsnivå nu: båda sammanfattning (boken: förlagstexten; artikeln:
sammanfattningen hos OpenAlex). Båda stängda. Prövade mot Epstein 2006
(ny, fulltext i arbetsrapportens form, Brookings CSED WP 41), där Epstein
själv återger och preciserar 1999 års motto.

- Rad 140–142, "Joshua Epstein and Robert Axtell, who grew whole
  artificial societies in this way, made that the test of an explanation:
  can you grow it": **STÄMMER i sak; ordalydelsen EJ PRÖVAD.** Epstein
  2006, WP s. 1 (pdf-sida 3): "to explain macroscopic social patterns, we
  generate—or 'grow'—them in agent models ... The motto, in short, is
  [Epstein (1999)]: If you didn't grow it, you didn't explain it"
  [läst i fulltext]. Frågeformen "can you grow it?" ur boken (s. 20
  enligt bib-postens anteckning) har jag inte sett [andra hand]. Mottot
  hänförs av Epstein själv till 1999 års artikel, som han skrev ensam;
  boken är Epsteins och Axtells. Förlagstexten: beteenden "are seen to
  'emerge' from the interaction of individual agents following a few
  simple rules" i programmet Sugarscape [läst sammanfattningen].
- Rad 138–140, "If a few local rules, set running, produce the pattern,
  then nothing more is needed to explain it": **AVVIKER** från Epstein.
  WP s. 5 (pdf-sida 7): "It is important to note that we reject the
  converse claim. Merely to generate is not necessarily to explain (at
  least not well) ... generative sufficiency is a necessary, but not
  sufficient condition for explanation", och "there may be competing
  microspecifications with equal generative sufficiency ... The mapping
  from the set of microspecifications to the macroscopic explanandum might
  be many-to-one". WP s. 20 (pdf-sida 22): "A microspecification that
  generates the explanandum is a candidate explanation" [läst i
  fulltext]. Se lista 5 punkt 11.
- Rad 142–144, "What such a demonstration cannot show is that the
  mechanism is the one at work in nature. Sufficiency is not proof":
  **STÄMMER**, och det är Epsteins egen ståndpunkt (samma ställen), inte
  en invändning mot honom.

### oreskes-1994, rykiel-1996 — rad 150–154

Läsnivå nu: `oreskes-1994` fulltext (medförfattaren Shrader-Frechettes
sida vid Notre Dame; filen är en maskinframställd textutskrift ur Gale,
7 sidor, med den reservationen i sidhuvudet), `rykiel-1996` post (stängd,
ingen sammanfattning).

- Rad 150–154, ett öppet naturligt system kan inte verifieras "in the
  strict sense in which a proof is verified"; det mesta modellen kan få
  är bekräftelse; den stämmer med det som setts hittills och kan ännu
  falla: **STÄMMER** mot Oreskes. Sammanfattningen (pdf-sida 1):
  "Verification and validation of numerical models of natural systems is
  impossible. This is because natural systems are never closed and because
  model results are always non-unique. Models can be confirmed by the
  demonstration of agreement between observation and prediction, but
  confirmation is inherently partial." Pdf-sida 1: "only purely formal
  logical structures, such as proofs in symbolic logic and mathematics,
  can be shown to represent closed systems". Pdf-sida 4: "What typically
  passes for validation and verification is at best confirmation", och
  bekräftade teorier lever med "the prospect that future observations may
  call the theory into question". Slutet: "the primary value of models is
  heuristic" [läst i fulltext].
- "Naomi Oreskes and her colleagues": tre författare (Oreskes,
  Shrader-Frechette, Belitz) [bara bibliografiskt belagd, Crossref].
- Rykiel: **EJ PRÖVAD.** Min minnesbild är att Rykiel inte säger samma
  sak som Oreskes utan försvarar en operationell validering (modellen
  godtagbar för sitt ändamål) [ej verifierat mot källan]. Om det håller
  bör hänvisningen inte stå som stöd för samma mening; se lista 5
  punkt 12.

### lorenz-1963 — rad 154–159

Läsnivå nu: sammanfattning (OpenAlex). AMS svarade 403.

- Rad 155–157, "Edward Lorenz showed in 1963 that two solutions of a
  small model of convection, starting a hair apart, end up wholly
  different": **STÄMMER** [läst sammanfattningen]: "nonperiodic solutions
  are ordinarily unstable with respect to small modifications, so that
  slightly differing initial states can evolve into considerably different
  states ... A simple system representing cellular convection is solved
  numerically. All of the solutions are found to be unstable, and almost
  all of them are nonperiodic. The feasibility of very-long-range weather
  prediction is examined in the light of these results." Förnamnet och
  året stämmer med Crossref (Edward N., 1963).
- Rad 154–155, "where the system is chaotic, as weather is and as a
  population of wandering animals is": vädret bärs av Lorenz
  sammanfattning och av Leutbecher och Palmer (ny); för djurpopulationen
  finns ingen källa. Se lista 5 punkt 13.

---

## 2. Löpande underlag ur nya källor, per ämne

### 2.1 Modell och verklighet (rad 21–36)

**Levins avvägning och kritiken av den.** Hasnes-Beninson 2024
(`hasnesbeninson-2024`), *History and Philosophy of the Life Sciences*
46(4): 42:
- Levins utgångspunkt var att avvisa den modell som svarar ett till ett
  mot systemet: en sådan kräver ett mycket stort antal kopplade
  ekvationer, fler parametrar än någon kan mäta, saknar analytisk lösning,
  och lösningen kan bli meningslös även om den finns (s. 4, efter Levins
  1966, s. 421–422) [läst i fulltext]. Det är samma tanke som Borges
  karta, uttryckt av en modellbyggare.
- De tre strategierna med sidhänvisning till Levins står på s. 4–5; Levins
  eget val var att offra precisionen (s. 5–6) [läst i fulltext].
- Levins svar på att också de realistiska modellerna har konstgjorda
  antaganden, citerat ur Levins 1966, s. 423: behandla samma problem med
  flera modeller med olika förenklingar; ger de liknande resultat "we
  have what we can call a robust theorem which is relatively free of the
  details of the model. Hence our truth is the intersection of independent
  lies" (s. 5) [andra hand, citat ur Levins återgivet av
  Hasnes-Beninson].
- Artikeln har "been cited over 2500 times" (sammanfattningen)
  [läst i fulltext].
- Levins misstro mot datorn, s. 27: när han skrev artikeln var han vid
  University of Puerto Rico "and did not have access to computers", och
  han tog inte datorer i bruk förrän i mitten av 1970-talet; ur ett
  odaterat utkast: datorernas kraft ger lätt numeriska lösningar "but does
  not usually provide an understanding of the reasons for the observed
  dynamics" [läst i fulltext]. Det är ett konkret motstycke till kapitlets
  rad 38–41: den individbaserade simuleringen hör till det slags modell
  Levins själv valde bort.

Orzack och Sober 1993 (`orzack-1993`), sammanfattningen: "We clarify the
concepts of generality, realism and precision and argue that there is no
necessary conflict among them ... we believe that neither of Levins's
claims should be accepted" [läst sammanfattningen]. Kapitlet lägger fram
avvägningen som fastslagen; den är omstridd.

**Hararna och lodjuren (rad 40).** Elton och Nicholson 1942
(`elton-1942`), sammanfattningen: Hudson's Bay Companys böcker ger
lodjursskinnens antal i Kanada "for 206 years"; cykeln är "very violent
and regular" med "average period ... about 9.6 years", och lodjuren
"are dependent upon the snowshoe rabbit (Lepus americanus) for food, and
... starve when the rabbits disappear periodically" [läst
sammanfattningen]. Bytet är alltså snöskoharen; talet 9,6 år och 206 år
kan bära kapitlets "so many hares, so many lynxes".

**Att förklara och att förutsäga (rad 63–64, modellrutan).** Epstein 2008
(`epstein-2008`), *JASSS* 11(4) 12, numrerade stycken:
- 1.9: "I can quickly think of 16 reasons other than prediction ... to
  build a model" [läst i fulltext].
- 1.10: "Plate tectonics surely explains earthquakes, but does not permit
  us to predict the time and place of their occurrence. Electrostatics
  explains lightning, but we cannot predict when or where the next bolt
  will strike" [läst i fulltext].
- 1.5: "The choice, then, is not whether to build models; it's whether to
  build explicit ones" [läst i fulltext].
- 1.12: "Simple models can be invaluable without being 'right' ... all
  the best models are wrong. But they are fruitfully wrong", med
  Lotka–Volterra, Hookes lag och Kermack–McKendrick som exempel
  [läst i fulltext].

**Modellens roll, äldre formulering.** Rosenblueth och Wiener 1945
(`rosenblueth-1945`), *Philosophy of Science* 12(4): 316–321
[bara bibliografiskt belagd]. Det ofta citerade ordet om katten som sin
egen bästa modell har jag inte sett i källan [ej verifierat mot källan];
Crossrefs "sammanfattning" är bara artikelns första stycke.

### 2.2 De två traditionerna och den individbaserade modellen (rad 38–49)

- DeAngelis och Grimm 2014 (`deangelis-2014`, finns), s. 1: se avsnitt 1.
  Därtill: framgången med JABOWA "inspired many variations of forest gap
  models, for example, FORET, FORTNITE, and FORMIND" [läst i fulltext].
- DeAngelis och Mooij 2005 (`deangelis-2005`), sammanfattningen:
  individbaserade modeller "allow the explicit inclusion of individual
  variation in greater detail than do classical differential-equation and
  difference-equation models"; fem slag av variation (rumslig,
  ontogenetisk, fenotypisk, kognitiv, genetisk); "Theorists are currently
  divided on whether IBMs represent only a practical tool for extending
  classical theory to more complex situations, or whether individual-based
  theory represents a radically new research program" [läst
  sammanfattningen].
- Grimm m.fl. 2005 (`grimm-2005`), inledningen: "Ecology, in the past 30
  years, has produced as many individual-based models as all other
  disciplines together have produced agent-based models" [läst i
  fulltext].
- Simuleringen mellan teori och experiment: Winsberg 2003
  (`winsberg-2003`), se avsnitt 1 [läst sammanfattningen].

### 2.3 Mekanism mot kurva (rad 79–86)

- Evans 2012 (`evans-2012`), sammanfattningen: enkla analytiskt
  hanterliga modeller och modeller med statistiskt härledda samband
  "are excellent at describing the way in which a system has behaved,
  they are poor at predicting its future state, especially in novel
  conditions", och det som behövs är "models based on understanding the
  processes that result in a system behaving the way it does, rather than
  relying on a description of the system, as a whole, remaining valid
  indefinitely" [läst sammanfattningen].
- Stillman m.fl. 2015 (`stillman-2015`), *BioScience* 65(2):
  - s. 140: empiriskt skattade demografiska tal "are valid only for the
    environmental conditions under which they were observed and may not
    hold for the new circumstances for which predictions are required"
    [läst i fulltext].
  - s. 145: de individbaserade modellernas förutsägelser "are derived
    from fitness-based decisionmaking, which is more likely to persist
    when the birds encounter novel environments than are the empirical
    relationships within habitat association models" [läst i fulltext].
  - Ett konkret fall, s. 145–146: den första modellen gällde strandskata
    (*Haematopus ostralegus*) på blåmusslor i Exes mynning i England.
    Den byggdes så att den återgav dödligheten "over five calibration
    winters (1976–1977 through 1980–1981)"; sedan: "The model predicted
    that mortality would be density dependent, and this prediction was
    supported when the winter mortality rate was measured in 6 subsequent
    years ... density dependence was predicted by the model before its
    presence in nature had been demonstrated" [läst i fulltext]. Det är
    ett fall där en mekanistisk modell bar sin orsak till en plats där
    ingen hade mätt.

### 2.4 Emergens: flocken, trafiken och det som bara går att köra (rad 88–93)

**Trafikstockningen.** Sugiyama m.fl. 2008 (`sugiyama-2008`), *New
Journal of Physics* 10: 033001 (öppen):
- Försöket, s. 4: en rund bana, "The circumference is 230 m, and the
  number of vehicles is 22"; förarna ombads hålla omkring 30 km/h med
  jämna avstånd [läst i fulltext].
- Utfallet, sammanfattningen och s. 5: "Even a tiny fluctuation grows
  larger and then the homogeneous movement cannot be maintained. Finally,
  a jam cluster appears and propagates backward like a solitary wave with
  the same speed as that of a jam cluster on a highway"; bilarna i klungan
  står helt stilla, de utanför rullar i omkring 40 km/h, och klungan
  vandrar bakåt med "roughly 20 km h−1" [läst i fulltext].
- Mekanismen, s. 2: "a driver controls a vehicle so as not to collide with
  the vehicle in front"; den kritiska tätheten på motorväg är "nearly 25
  (vehicles km−1)" (s. 3) [läst i fulltext]. Egen räkning: 22 bilar på
  230 m är 96 bilar per kilometer [egen räkning].

Nagel och Schreckenberg 1992 (`nagel-1992`), *Journal de Physique I*
2(12): 2221–2229 (öppen hos HAL), s. 2222: modellen är en rad celler där
varje bil har en heltalsfart, och ett steg är fyra regler: öka farten med
ett om det finns plats, bromsa till luckan fram till nästa bil, sänk
farten med ett med sannolikheten p, flytta bilen. Sammanfattningen:
Monte Carlo-körningar av modellen visar "a transition from laminar
traffic flow to start-stop-waves with increasing vehicle density" [läst i fulltext]. Det är trafikens
motsvarighet till Reynolds tre regler: ingen regel nämner kön.

**Det som bara går att köra.** Wolfram 1985 (`wolfram-1985`), *Physical
Review Letters* 54(8): 735–738, s. 735: ett systems beteende kan alltid
räknas fram genom att stega igenom utvecklingen; frågan är om det finns
genvägar. Om datorn, som själv är ett fysiskt system, säger Wolfram:
"it can determine the outcome of its own evolution only by explicitly
following it through: No shortcut is possible. Such computational
irreducibility occurs whenever a physical system can act as a computer.
The behavior of the system can be found only by direct simulation or
observation" [läst i fulltext]. Det är fysikens formulering av det Bedau
tolv år senare kallar svag emergens, och den ger kapitlets rad 91–93 en
äldre källa.

**Segregationen som emergent mönster.** Schelling 1971 (`schelling-1971`,
finns), sammanfattningen: "there is no simple correspondence of individual
incentive to collective results ... Inferences about individual motives
can usually not be drawn from aggregate patterns" [läst
sammanfattningen]. Den sista meningen är samma varning som kapitlets rad
95–97, sagd 35 år före Beven.

### 2.5 Rätt mönster av fel skäl (rad 95–104)

- Grimm m.fl. 2005: brunbjörnsfallet (5 mönster, 10 av 557), se avsnitt 1
  [läst i fulltext].
- Grimm m.fl. 2005, figur 3: i en modell av fiskstim ställdes "11
  alternative theories of fish behavior" mot två mönster på stimnivå,
  polarisering och avstånd till närmaste granne; verkliga stim har en
  polarisering på 10–20° och ett närmaste avstånd som ofta är under en
  kroppslängd [läst i fulltext, figurtexten].
- Wiegand m.fl. 2003 (`wiegand-2003`, finns), sammanfattningen: mönster i
  tidsserier och i rummet "contain a great deal of data on scales,
  site-history, parameters and processes"; tre fall, bland dem en
  sårbarhetsanalys för brunbjörn i norra Spanien [läst sammanfattningen].
- Epstein 2006, WP s. 5: avbildningen från mikroregler till makromönster
  "might be many-to-one" [läst i fulltext] — ekvifinaliteten med
  samhällsvetarens ord.
- Oreskes m.fl. 1994, pdf-sida 2: "This situation is referred to by
  scientists as nonuniqueness and by philosophers as underdetermination
  ... Two or more constructions that produce the same results may be said
  to be empirically equivalent" [läst i fulltext].

### 2.6 Kaos, enskilda körningar och statistiken över många (rad 154–159)

- Leutbecher och Palmer 2008 (`leutbecher-2008`; läst som ECMWF Technical
  Memorandum 514, förtrycket av artikeln i *Journal of Computational
  Physics*):
  - Sammanfattningen (s. 1): "Numerical weather prediction models as well
    as the atmosphere itself can be viewed as nonlinear dynamical systems
    in which the evolution depends sensitively on the initial conditions"
    [läst i fulltext].
  - S. 1: "Over the past 15 years, ensemble forecasting became established
    in numerical weather prediction centres" [läst i fulltext].
  - S. 9: ECMWF:s ensemble "consists of 50 perturbed forecasts and one
    unperturbed forecast. Ensemble forecasts are generated twice daily",
    med omkring 50 km upplösning och 62 skikt [läst i fulltext].
  - S. 2: modellernas tillståndsrum har dimensionen 10⁶–10⁸
    [läst i fulltext].
  Det är praktikens svar på Lorenz: vädertjänsten kör inte en prognos
  utan 51 och läser fördelningen.
- Lorenz 1969 (`lorenz-1969`), sammanfattningen: två tillstånd som
  skiljer sig med ett litet observationsfel "will evolve into two states
  differing as greatly as randomly chosen states of the system within a
  finite time interval, which cannot be lengthened by reducing the
  amplitude of the initial error"; med modellens konstanter kan
  "'cumulus-scale' motions ... be predicted about one hour,
  'synoptic-scale' motions a few days, and the largest scales a few weeks
  in advance" [läst sammanfattningen].
- May 1976 (`may-1976`), *Nature* 261: 459–467 [bara bibliografiskt
  belagd]. Den vanliga hänvisningen för att också mycket enkla
  populationsekvationer kan ge kaos; stängd och utan sammanfattning hos
  Crossref, så vad den säger om djurpopulationer är [ej verifierat mot
  källan].

---

## 3. Tabell: nyckel, läsnivå, sparad pdf

Redan citerade i kapitlet:

| nyckel | läsnivå nu | var filen kom ifrån | sparad pdf |
|---|---|---|---|
| bedau-1997 | fulltext | författarens sida, Reed College (förtryck; filen låg i MacBinary-omslag som jag skalat av) | `refs/inkommande/bedau-1997.pdf` |
| beven-2006 | fulltext | Lancaster University eprints (manuskript) | `refs/inkommande/beven-2006.pdf` |
| borges-1946 | post | inte åtkomlig; bibliografin omläst i Mascioto 2022 | — (`mascioto-2022.pdf` sparad) |
| botkin-1972 | sammanfattning | OpenAlex | — |
| box-1976 | sammanfattning | Crossref/OpenAlex | — |
| box-1979 | post | DTIC 403 | — |
| epstein-1996 | sammanfattning (förlagstext) | Crossref | — |
| epstein-1999 | sammanfattning | OpenAlex | — |
| grimm-2005 | fulltext | digital.CSIC (RTF, omvandlad till pdf) | `refs/inkommande/grimm-2005.pdf` |
| huston-1988 | sammanfattning (utdrag) | OpenAlex | — |
| kirchner-2006 | sammanfattning | Crossref; Wiley botkontroll | — |
| levins-1966 | post (andra hand via hasnesbeninson-2024) | — | — |
| lorenz-1963 | sammanfattning | OpenAlex; AMS 403 | — |
| oreskes-1994 | fulltext | medförfattarens sida, Notre Dame (Gale-utskrift) | `refs/inkommande/oreskes-1994.pdf` |
| peck-2004 | post | — | — |
| reynolds-1987 | fulltext (omläst) | författarens sida, red3d.com | `refs/inkommande/reynolds-1987.pdf` |
| rykiel-1996 | post | — | — |
| winsberg-2010 | sammanfattning (förlagstext) | Crossref | — |

Andra befintliga nycklar som använts: `deangelis-2014` (fulltext, omläst
s. 1 i `refs/inkommande/deangelis-2014.pdf`), `wiegand-2003` och
`schelling-1971` (sammanfattning, höjda från post).

Nya:

| nyckel | läsnivå | var filen kom ifrån | sparad pdf |
|---|---|---|---|
| hasnesbeninson-2024 | fulltext | Springer, öppen | `refs/inkommande/hasnesbeninson-2024.pdf` |
| epstein-2006 | fulltext (arbetsrapporten) | Brookings CSED WP 41 | `refs/inkommande/epstein-2006.pdf` |
| epstein-2008 | fulltext | jasss.org (html) | — (html i `k01/txt/epstein-2008.html`) |
| sugiyama-2008 | fulltext | IOP, öppen | `refs/inkommande/sugiyama-2008.pdf` |
| nagel-1992 | fulltext | HAL | `refs/inkommande/nagel-1992.pdf` |
| leutbecher-2008 | fulltext (förtrycket) | ECMWF Technical Memorandum 514 | `refs/inkommande/leutbecher-2008.pdf` |
| stillman-2015 | fulltext | Bournemouth University eprints (förlagets pdf) | `refs/inkommande/stillman-2015.pdf` |
| wolfram-1985 | fulltext | författarens sida, content.wolfram.com | `refs/inkommande/wolfram-1985.pdf` |
| orzack-1993 | sammanfattning | OpenAlex | — |
| evans-2012 | sammanfattning | Crossref | — |
| winsberg-2003 | sammanfattning | Crossref | — |
| deangelis-2005 | sammanfattning | Crossref | — |
| elton-1942 | sammanfattning | OpenAlex | — |
| lorenz-1969 | sammanfattning | OpenAlex | — |
| may-1976 | post | — | — |
| rosenblueth-1945 | post | — | — |

Anmärkningar till posterna:
- `epstein-2006`: Crossref ger titeln med förledet "Chapter 34" och
  varken band eller redaktörer. Arbetsrapportens försättsblad säger
  "Handbook on Computational Economics, Volume II, K. Judd and L.
  Tesfatsion, eds." [läst]; band och redaktörer är inte införda i posten
  eftersom Crossref inte bär dem. Det jag läst är arbetsrapporten från
  juli 2005, inte den tryckta texten.
- `epstein-2008`: saknar DOI och finns inte hos Crossref; kontrollerad
  mot tidskriftens sida (vol. 11, no. 4, 12; publicerad 31 oktober 2008).
  `verifiedat` säger därför JASSS och inte Crossref.
- `lorenz-1969` och `elton-1942`: Crossref ger bara första sidan (289
  respektive 215); slutsidan är inte införd.
- `hasnesbeninson-2024`: artikelnummer 42 i stället för sidor; Crossref
  ger utgivningen 18 november 2024, häftet december 2024.
- `stillman-2015`: Crossref ger nätpublicering 12 december 2014 och tryck
  februari 2015; posten har 2015.

Fel eller oklarheter i befintliga poster:
- `botkin-1972`: Crossref ger fortfarande bara första sidan (849);
  slutsidan 872 vilar på LTER-posten, som bib-posten redan säger.
- `borges-1946`: `addendum` nämner bara *El hacedor* (1960). Mascioto
  s. 113 säger att texten dessförinnan togs in i *Historia universal de la
  infamia* (1954 års utgåva) och *Cuentos breves y extraordinarios*
  (1955); `verifiedat` nämner det förra men inte det senare.
- `epstein-1996`: `verifiedat` belägger "can you grow it?" i andra hand
  (en recension); det är fortfarande läget.
- `box-1979`: `verifiedat` hänvisar till en skanning hos gwern.net; den
  värden hör inte till dem det här passet får hämta från, och uppgiften
  om s. 202 är inte omprövad.

---

## 4. Kapitlets \note{...}

| rad | text | läge |
|---|---|---|
| 188–189 | "decision pending: the climate normals in use are those of 46–50° N; see material/contradictions.md" | öppet; projektets egen uppgift, inte prövad här. Löptexten säger 30° N och årsmedel omkring 22 °C. |
| 232–233 | "numbers from one run at patch 0417, seed 1; rerun before print" | öppet; projektets egen uppgift |
| 235 | "check against the current cost per day" | öppet; underlaget säger omkring 290 ms per dygn efter 0405–0412, löptexten "about a third of a second" |

Inga av noterna gäller källor.

---

## 5. Ställen där kapitlets text säger något källorna inte stöder

1. **Rad 25–27.** Frasen "all models are wrong, but some are useful"
   hänförs till både `box-1976` och `box-1979`. Enligt bib-postens egen
   anteckning står den som rubrik 1979 (s. 202); 1976 års sammanfattning
   har den inte, och enligt andra hand har 1976 års text bara första
   halvan. Ingen av de två är läst i fulltext. Säkrast: låt 1979 bära
   frasen och 1976 tanken, eller hämta båda för hand (lista 8).
2. **Rad 27–30.** Stycket trycktes 1946 under pseudonymen B. Lynch Davis
   (Borges och Bioy Casares) i avdelningen "Museo" (Mascioto s. 104, 113).
   Kapitlets "Jorge Luis Borges made the same point" är den vanliga
   tillskrivningen men inte vad originaltrycket säger. Fabelns innehåll är
   inte prövat mot texten.
3. **Rad 35–36.** Väderprognosen och lärobokens rovdjursekvation ges som
   exempel i direkt anslutning till Levinshänvisningen. Väderprognosen är
   kapitlets eget exempel. Hos Levins vinner den orealistiska strategin
   både generalitet och precision (Hasnes-Beninson s. 4); kapitlet nämner
   bara generaliteten.
4. **Rad 38–39.** "Levins's triangle": bilden av en triangel står inte i
   det jag läst om Levins text; där är det tre önskemål och tre
   strategier.
5. **Rad 38–41.** De två traditionerna sägs sitta i olika hörn hos
   Levins. Levins skrev före de individbaserade modellerna och avvisade
   uttryckligen den modell som avbildar systemet del för del och löses
   numeriskt (Hasnes-Beninson s. 4, 25, 27). Placeringen i "hörn" är
   kapitlets egen tolkning, och den går emot Levins eget omdöme om sådana
   modeller. Därtill bestrider Orzack och Sober 1993 att avvägningen är
   nödvändig; kapitlet nämner ingen kritik.
6. **Rad 47–49.** "Something between a theory and an experiment" står med
   hänvisning till Winsberg och Peck. Ingen av de två är läst. I
   sammanfattningen av Winsberg 2003 är "lying between theory and
   experiment" något andra säger, och Winsberg vill förena det med
   simuleringens ursprung som teoribygge. Tillskrivningen är alltså
   osäker.
7. **Rad 82–86.** Skillnaden fenomenologisk/mekanistisk och den
   mekanistiska modellens räckvidd utanför data finns inte i
   sammanfattningen av `kirchner-2006`. Kirchners poäng är snarare att
   parameterrika modeller, också fysikaliskt motiverade, kan ge rätt svar
   av fel skäl. Meningen bärs av `evans-2012` och `stillman-2015`; Kirchner
   passar vid rad 95–97. Påståendet att den mekanistiska modellen "can be
   taken to places where no one has measured" är dessutom starkare än
   källorna: Stillman säger "more likely to persist", och Oreskes
   (pdf-sida 3) att en modell som stämmer i dag inte har någon garanti för
   framtida förhållanden.
8. **Rad 89–90.** "Three rules about a bird's nearest neighbours":
   Reynolds regler gäller "nearby flockmates" inom en känslighetszon
   (pdf-sida 6, 8), inte de närmaste grannarna.
9. **Rad 90–91.** Trafikstockningen har inget belägg i `bedau-1997` eller
   `reynolds-1987`. Belägg: `sugiyama-2008`, `nagel-1992`. "Each only
   watch the car in front" stämmer med Sugiyama s. 2 och Nagel s. 2222.
10. **Rad 103–104.** "It seldom passes five": talet fem är inte Grimms
    allmänna sats. Artikeln har ett fall med just fem mönster (10 av 557
    parameteruppsättningar klarade alla), men det gäller parametrar, inte
    mekanismer. Meningen kan antingen stå som kapitlets egen eller bytas
    mot fallet.
11. **Rad 138–140.** "Then nothing more is needed to explain it" går
    längre än Epstein, som uttryckligen säger att det som går att odla
    bara är en kandidat till förklaring: "generative sufficiency is a
    necessary, but not sufficient condition for explanation" (Epstein
    2006, WP s. 5). Kapitlets egen fortsättning (rad 142–144) säger samma
    sak som Epstein, så de två meningarna säger emot varandra om inte den
    första mildras ("nothing more is needed to *produce* it").
    Hänvisningen: mottot hör till Epstein 1999 (ensam författare), frågan
    "can you grow it?" till boken; den senare är inte sedd i källan.
12. **Rad 150–154.** `rykiel-1996` står som stöd för samma mening som
    Oreskes men är inte läst; enligt min minnesbild argumenterar Rykiel
    för att validering i operationell mening är möjlig och meningsfull,
    alltså delvis mot Oreskes [ej verifierat mot källan]. Bör läsas innan
    hänvisningen står kvar på den platsen.
13. **Rad 154–155.** "As a population of wandering animals is" (kaotisk)
    har ingen källa. `may-1976` är den vanliga hänvisningen för kaos i
    enkla populationsekvationer men är inte läst, och den handlar om
    deterministiska differensekvationer, inte om vandrande djur.
14. **Rad 157–159 (modellens egen uppgift, inte prövad, men en
    begreppslig spänning mot källan).** Lorenz system är deterministiskt:
    banorna skiljs åt fast ingenting slumpas. Att två körningar som
    skiljer sig i ett slumptal går isär visar känslighet men är inte i
    sig samma sak som det Lorenz visade; "diverge in the same way" är ett
    påstående som behöver en egen mätning eller en försiktigare
    formulering.
15. **Rad 30.** "A model that leaves nothing out explains nothing" är
    kapitlets egen slutsats; ingen av källorna säger det så. Närmast
    kommer Levins skäl mot ett-till-ett-modellen (Hasnes-Beninson s. 4).

---

## 6. Obelagda förnamn, yrken, nationaliteter och årtal i löptexten

| rad | uppgift | läge |
|---|---|---|
| 25 | "The statistician George Box" | förnamnet belagt (Crossref: George E. P.); yrket inte i det jag läst |
| 27 | "Jorge Luis Borges" | namnet belagt; originalet under pseudonym (se 5.2) |
| 32 | "The population biologist Richard Levins" | namnet belagt (Hasnes-Beninson); yrkesbeteckningen inte ordagrant belagd |
| 33 | "in 1966" | belagt (Hasnes-Beninson; Orzack och Sober) |
| 41 | "in the 1970s and 1980s" | 1972 som första större användning belagt (DeAngelis och Grimm 2014); 1980-talet vilar på Hustons årtal 1988 |
| 42 | "In 1972 Daniel Botkin, James Janak and James Wallis" | belagt (Crossref) |
| 98 | "The hydrologist Keith Beven" | namnet belagt; yrket inte som titel i källan (ämnet är hydrologisk modellering, Lancaster University) |
| 100 | "Volker Grimm and his colleagues" | belagt (tio författare, Grimm först) |
| 140 | "Joshua Epstein and Robert Axtell" | belagt (Crossref: Joshua M., Robert L.) |
| 151 | "Naomi Oreskes and her colleagues" | belagt |
| 155–156 | "Edward Lorenz showed in 1963" | belagt (Crossref) |

Inga nationaliteter eller orter förekommer i kapitlets allmänna del.

---

## 7. Arbeten belagda utan post

- Mascioto 2022, "Volver sobre lo recortado: exposición y conservación en
  las secciones 'Museo' de Borges y Bioy Casares", *Anclajes* 26(3): 101–116, doi
  10.19137/anclajes-2022-2637 (uppgifterna ur den befintliga bib-posten
  för `borges-1946`; filen läst s. 104 och 113, sparad som
  `refs/inkommande/mascioto-2022.pdf`). Bär bara Borgesstyckets
  tryckhistoria.
- Ballerini m.fl. 2008 (`ballerini-2008`, finns i `references.bib` och
  `refs/`): nämnd som motbild till Reynolds avståndsgrannskap; inte omläst
  i det här passet [ej verifierat mot källan i detta pass].
- Winsberg, "Computer Simulations in Science", *Stanford Encyclopedia of
  Philosophy* (först 2013, omarbetad 19 februari 2026): hämtad och
  genomsedd (`k01/txt/sep-simulation.txt`) men inte använd; den nuvarande
  versionen lägger inte fram "mellan teori och experiment" som Winsbergs
  egen tes.
- Weisberg 2006, "Forty Years of 'The Strategy'", *Biology & Philosophy*
  21(5): 623–645, doi 10.1007/s10539-006-9051-9 [bara bibliografiskt
  belagd, Crossref]; författarens sida svarade 403. Ingen post.
- Evans m.fl. 2013, "Do simple models lead to generality in ecology?",
  *TREE* 28(10): 578–583, doi 10.1016/j.tree.2013.05.022 [bara
  bibliografiskt belagd, Crossref]; Newcastles arkiv svarade 202 utan
  fil. Ingen post.
- Slingo och Palmer 2011, *Phil. Trans. R. Soc. A* 369: 4751–4767, doi
  10.1098/rsta.2011.0161: bara delar av texten gick att få ur NCBI; inte
  använd. Ingen post.
- Humphreys 2009, Judson 1994, Uchmański och Grimm 1996, Railsback 2001,
  Mayr 1961, Tinbergen 1963: prövade enligt förslagslistan; alla stängda
  och utan sammanfattning hos Crossref (Tinbergen har en tysk
  sammanfattning som inte rör kapitlets ämne). `judson-1994` och
  `uchmanski-1996` finns redan som poster och är oförändrat på nivån
  post. Mayr och Tinbergen bär en annan distinktion (närorsak mot
  funktion) än kapitlets mekanism mot mönster och är inte införda.

---

## 8. Fria för människa, hämtas för hand

Källor där värden spärrade den automatiska klienten eller där den enda
fria kopian ligger hos tredje part som det här passet inte får hämta
från:

| nyckel | var | utfall här |
|---|---|---|
| lorenz-1963 | https://journals.ametsoc.org/view/journals/atsc/20/2/1520-0469_1963_020_0130_dnf_2_0_co_2.xml (AMS, fri läsning) | 403 |
| kirchner-2006 | https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2005WR004362 (fri hos AGU) | Cloudflare |
| box-1979 | https://apps.dtic.mil/sti/pdfs/ADA070213.pdf (MRC Technical Summary Report, DTIC) | 403 |
| box-1976 | https://doi.org/10.1080/01621459.1976.10480949 (betalvägg; kopior på tredje parts sidor) | inte försökt |
| levins-1966 | https://www.jstor.org/stable/27836590 (JSTOR; en kopia ligger på en läsgruppssida vid UBC) | inte försökt |
| epstein-1999 | https://doi.org/10.1002/(SICI)1099-0526(199905/06)4:5<41::AID-CPLX9>3.0.CO;2-F (Wiley; kopia på en läsgruppssida vid UVM) | inte försökt |
| rykiel-1996 | https://doi.org/10.1016/0304-3800(95)00152-2 (Elsevier; kopia på en personlig sida vid Northwestern) | inte försökt |
| botkin-1972 | https://www.jstor.org/stable/2258570 | inte försökt |
| huston-1988 | https://doi.org/10.2307/1310870 | inte försökt |
| peck-2004 | https://doi.org/10.1016/j.tree.2004.07.019 | inte försökt |
| borges-1946 | *El hacedor* (1960) eller *Collected Fictions*; ett stycke | bibliotek |
| epstein-1996 | boken, s. 20 för "can you grow it?" | bibliotek |
| winsberg-2010 | boken | bibliotek |
| weisberg-2006 | https://www.sas.upenn.edu/~weisberg/ (författarens sida) | 403 |
| evans-2013 | https://doi.org/10.25405/ncl.34214886 (Newcastles arkiv) | 202 utan fil |
| slingo-2011 | https://pmc.ncbi.nlm.nih.gov/articles/PMC3270390/ | Europe PMC 403 |
| lorenz-1969 | https://doi.org/10.3402/tellusa.v21i3.10086 (Tellus, öppen) | ingen förbindelse |
| may-1976 | https://doi.org/10.1038/261459a0 (betalvägg) | inte försökt |

Störst värde att hämta för hand, i ordning: `box-1979` och `box-1976`
(var frasen står), `levins-1966` (exemplen och "triangeln"),
`rykiel-1996` (om den alls stöder rad 150–154), `kirchner-2006` (om
fulltexten har distinktionen på rad 82–86), `epstein-1996` s. 20.
