# 09 Kroppar, hjärnor och flockar — underlag

*Sammanställt 6 december 2026. Underlag, inte sanning. Källorna verifierade
mot webben 6 december 2026; se bib-posternas note-fält.*

Bib-posterna ligger tills vidare i
`book/book-extra.bib` (införda 6 december); kontrollsidan står i
fältet `verifiedat`. Märket **[ej verifierat]** står vid det som inte gick att
belägga; **[ej läst]** vid källor där bara den bibliografiska posten är
kontrollerad, inte innehållet.

## Kapitlets bärande fråga

Hur lite behövs för att något på en skärm ska se levande ut — och vad
händer när man slutar rita beteendet och i stället låter det uppstå ur
kopplingar, grannregler och urval? Läsaren ska efter kapitlet känna de fyra
idéer som nep-process fauna ärvt (koppling i stället för avsikt, flock utan
ledare, kropp och hjärna ur urval, nät i arvsmassan) och se var modellen
följer traditionen och var den medvetet lämnar den.

---

## 9.1 Braitenberg's vehicles

**I allmänhet.**

- Valentino Braitenberg gav 1984 ut *Vehicles: Experiments in Synthetic
  Psychology* på MIT Press (`braitenberg-1984`). Boken är en serie
  tankeexperiment: farkoster i fjorton nivåer av stigande komplexitet, var
  och en byggd av sensorer, motorer och trådar emellan. (Antalet fjorton
  bekräftas av `yaeger-1994`, avsnitt 2, som talar om "level number 2 (of
  14)".) [Uppgiften att Braitenberg var direktör vid Max-Planck-institutet
  för biologisk kybernetik i Tübingen har jag bara ur sekundära sidor —
  **ej verifierat** mot boken eller institutet.]
- De enklaste farkosterna är de som bär kapitlet. Två sensorer, två hjul.
  Kopplas varje sensor *eggande* till hjulet på samma sida vänder farkosten
  bort från källan och saktar in när den kommit undan; korsas trådarna
  vänder den mot källan och ökar farten tills den kör in i den. Görs
  kopplingen *hämmande* blir det tvärtom: okorsad hämning ger en farkost
  som vänder sig mot källan, saktar in och blir stående intill den; korsad
  hämning en som vänder bort och drar iväg (`shaikh-2020`, avsnittet om
  grundfarkosterna och figur 1). Braitenberg gav beteendena namn — rädsla,
  aggression, kärlek, utforskare — och det är poängen: betraktaren ser
  avsikt där det bara finns fyra trådar. [Namnen och numreringen
  2a/2b/3a/3b enligt Wikipedia-artikeln "Braitenberg vehicle"; kontrollera
  mot boken innan de citeras.]
- Bokens metodtes kallar Braitenberg "the law of uphill analysis and
  downhill invention": det är lättare att bygga en mekanism som ger ett
  beteende än att sluta sig till mekanismen ur beteendet (`shaikh-2020`,
  inledningen, som återger uttrycket; sidan i boken saknas).
- Redan vid farkost 4 för Braitenberg in ett slags naturligt urval, och
  längre fram en tråd som lär sig, "mnemotrix" — det är Yaegers läsning, och
  han säger uttryckligen att PolyWorld tog det steget på allvar: låt urvalet
  dra trådarna i stället för handen (`yaeger-1994`, avsnitt 2). Det ger
  kapitlet dess röda tråd från 9.1 till 9.3.
- Föregångare i metall: neurofysiologen W. Grey Walter beskrev sina
  "sköldpaddor", små robotar som söker ljus, i *Scientific American* i maj
  1950 (`walter-1950`) **[ej läst]**. [Byggåren 1948–49, namnen Elmer och
  Elsie, den roterande fotocellen och artnamnet *Machina speculatrix* står i
  sekundärkällor som sökningen gav (Holland 2002; IEEE Spectrum) men som
  inte är lästa — **ej verifierat**.]

**Var nep-process står.** Braitenbergs läxa gäller modellen åt två håll.
Dels som varning: ett djur som går mot gräset *ser* hungrigt ut vare sig det
finns en hunger i modellen eller inte, och därför räcker bilden inte som
belägg (kapitel 5 och 25). Dels som arv: behovsstegen i kapitel 22 är i
grunden Braitenbergs koppling i större skala — varje intryck lämnar ett
anspråk med styrka och riktning, och det starkaste får benen. Skillnaden är
att stegens styrkor är skrivna för hand och inte vuxna ur urval
(`chapters/22-senses-and-decisions.tex`, "The network and the ladder of
needs").

---

## 9.2 Boids

**I allmänhet.**

- Craig Reynolds arbetade vid Symbolics grafikavdelning när han 1986 skrev
  en modell av fågelflockar och presenterade den på SIGGRAPH 1987
  (`reynolds-1987`; årtalet 1986 ur `reynolds-nd`). Problemet var
  animatörens: att rita banan för varje fågel i en flock för hand är
  mödosamt, och resultatet går inte att ändra utan att göras om
  (`reynolds-1987`, inledningen). Hans svar var att ge varje fågel ett eget
  beteende och låta flocken bli summan; flocken beskrivs som en utbyggnad av
  ett partikelsystem där partiklarna är fåglar (`reynolds-1987`,
  sammanfattningen).
- Namnet: en fotnot i inledningen talar om "bird-oid objects", förkortat
  *boids* (`reynolds-1987`).
- De tre reglerna, i artikelns ordning efter avtagande företräde
  (`reynolds-1987`, avsnittet "Simulated Flocks"):
  1. *Collision avoidance* — undvik att krocka med de närmaste.
  2. *Velocity matching* — försök hålla samma hastighet som de närmaste.
  3. *Flock centering* — försök hålla dig nära de närmaste.

  På sin egen sida använder Reynolds de namn som sedan blivit standard:
  *separation* ("steer to avoid crowding local flockmates"), *alignment*
  ("steer towards the average heading of local flockmates") och *cohesion*
  ("steer to move toward the average position of local flockmates")
  (`reynolds-nd`).
- Det avgörande är att varje boid bara ser sin närhet. Grannskapet är en
  sfärisk zon kring boiden, med känslighet som avtar med avståndet. Reynolds
  berättar att en tidigare version, där varje boid drogs mot *hela* flockens
  mittpunkt, gav uppenbart fel beteende, och drar slutsatsen att det vi
  uppfattar som flock hänger på en begränsad, lokal bild av världen
  (`reynolds-1987`, avsnittet "Simulated Perception"). På webbsidan anges
  grannskapet med ett avstånd och en vinkel räknad från flygriktningen
  (`reynolds-nd`).
- Priset: programmet var skrivet i Symbolics Common Lisp på en Symbolics
  3600. Med 80 boids och den naiva algoritmen där alla jämförs med alla
  (6 400 jämförelser) tog en bildruta omkring 95 sekunder; ett tio sekunders
  rörelseprov på 300 rutor tog ungefär åtta timmar (`reynolds-1987`,
  avsnittet "Algorithmic Considerations"). Kostnaden växer med kvadraten på
  antalet, O(N²); med en rumslig datastruktur går den ned mot O(N)
  (`reynolds-nd`).
- Reynolds var inte först med flockar på film, och säger det själv:
  *Eurythmy* av Susan Amkraut, Michael Girard och George Karl vid Ohio State
  visades på SIGGRAPH 1985, gjord med en helt annan teknik
  (`reynolds-1987`, inledningen).
- Var det användes: kortfilmen *Stanley and Stella in: Breaking the Ice*,
  gjord av Symbolics grafikavdelning och Whitney/Demos Productions, visades
  på Electronic Theater vid SIGGRAPH '87. Den första långfilmen var Tim
  Burtons *Batman Returns* (1992), med simulerade fladdermussvärmar och
  pingvinflockar. Reynolds nämner också gnuflocken i *Lejonkungen* (1994)
  (`reynolds-nd`).
- Reynolds fick 1998 ett av filmakademins vetenskapliga och tekniska pris
  för sina bidrag till tredimensionell datoranimation. [Belagt bara i
  sekundära källor som sökningen gav (SMPTE Journal, ASC:s tidskrift);
  prisnivån och motiveringens ordalydelse är inte kontrollerade mot
  oscars.org — **ej verifierat**.]
- Några månader efter artikeln höll Reynolds ett informellt föredrag vid
  Christopher Langtons ALife-workshop (`reynolds-nd`) — boids blev fältets
  skolexempel på ett mönster som finns i helheten utan att stå i någon
  regel (knyter an till kapitel 7).
- Fysikerna och biologerna tog över idén. Tamás Vicsek och medarbetare
  beskrev 1995 en fasövergång i ett system av självdrivna partiklar
  (`vicsek-1995`) **[ej läst]**, och Iain Couzin och medarbetare
  publicerade 2002 den modell som kapitel 23 efterlyser som källa för
  avståndszonerna (`couzin-2002`) **[ej läst; att zonerna står där är inte
  kontrollerat i texten]**. Mätningarna på riktiga starar
  (`ballerini-2008`, i `references.bib`) visade sedan att fåglar räknar
  sex–sju grannar, inte ett avstånd; se kapitel 23.

**Var nep-process står.** Det här är den del av traditionen som modellen
använder rakt av. När flockens anspråk vinner i behovsstegen blandas tre
regler: bort från närmaste artfrände om den är närmare än en kroppslängd,
mot artfrändernas mittpunkt (vägt med den ärvda sällskapligheten) och samma
kurs som de andra (vägt med släktskapet) — Reynolds tre, med vikter som går
i arv. *Byggt.* Men kapitel 23 redovisar också vad som inte höll: det som
höll samman flocken var inte en ny regel utan timticket; ett försök att
blanda in flockens kurs i födosöket föll; och beslutet är fattat att boids
krafter inte hör hemma i modellen utan står kvar tills ersättningen
(följandet efter Pillots får) är mätt (`chapters/23-day-and-herd.tex`, "The
herd"). Kapitel 9 kan alltså lova läsaren en fortsättning: reglerna som
räckte för Batmans fladdermöss räcker inte för betande djur.

**Friheter.** Reynolds boids hade ingen kropp som kostar energi och ingen
föda; målet var att det skulle se rätt ut. Det är samma skiljelinje som i
kapitel 2.

> **Formler för referens.** Inga formler behövs i löptexten. De tre reglerna
> ger var sitt riktningsbidrag; i originalet avgörs konflikter efter
> företräde, inte med medelvärde (`reynolds-1987`, avsnittet "Arbitrating
> Independent Behaviors") — samma hållning som behovsstegens "välj en, väg
> inte samman två" i kapitel 22.

---

## 9.3 Evolved creatures

**I allmänhet.**

- Karl Sims arbetade vid Thinking Machines Corporation när han 1994 visade
  *Evolved Virtual Creatures* på SIGGRAPH (`sims-1994a`). Varelserna är
  byggda av stela delar förbundna med leder. Både kroppen och styrsystemet
  beskrivs av riktade grafer i arvsmassan: en nod är en kroppsdel med mått
  och ledtyp, en förbindelse säger var nästa del sitter, och en nod kan peka
  på sig själv så att en del upprepas (`sims-1994a`, avsnitt 2).
- Hjärnan är också en graf. Sensorerna är ledvinklar, kontaktgivare och
  ljussensorer; "neuronerna" är inte bara summerande enheter utan ett
  bibliotek av funktioner — summa, produkt, tröskel, integrering,
  derivering, minne, oscillatorer (`sims-1994a`, avsnitt 3 och 3.2).
- Världen är en fysiksimulering: dynamik för ledade kroppar efter
  Featherstones metod, kollisioner, och valfritt ett trögt medium som
  vatten (`sims-1994a`, avsnitt 4).
- Urvalet är avel mot ett mått. Fyra prövades: simning (sträcka per tid,
  med premie för rak kurs och för fortsatt rörelse), gång, hopp och att
  följa en ljuskälla (`sims-1994a`, avsnitt 5.1–5.4). Populationen var
  typiskt 300 med en överlevnadsandel på en femtedel (avsnitt 6); en körning
  på 100 generationer tog omkring tre timmar på en Connection Machine CM-5
  med 32 processorer, där en nod skötte den genetiska algoritmen och delade
  ut varelser till de andra för prov (avsnitt 6.3).
- Två citat som bär. Evolutionen hittar varje fel i fysiken: "Any bugs that
  allow energy leaks from non-conservation, or even round-off errors, will
  inevitably be discovered and exploited by the evolving creatures"
  (`sims-1994a`, avsnitt 4). Och slutsatsen att ett styrsystem som en dag
  ger intelligent beteende kan bli "a complex mess beyond our
  understanding" (`sims-1994a`, avsnitt 9).
- I en andra artikel samma år lät Sims varelserna tävla parvis, så att
  motståndaren och inte ett fast mått blev miljön (`sims-1994b`) **[posten
  verifierad, artikeln ej läst; att tävlingen gällde herraväldet över en
  kub står på Sims egen sida, karlsims.com/evolved-virtual-creatures.html,
  liksom att filmen är 4:08 lång]**.
- Larry Yaeger vid Apple presenterade *PolyWorld* i den tredje
  ALife-volymen (`yaeger-1994`). Det är den närmaste släktingen till
  nep-process fauna och värd ett eget stycke:
  - Världen är en platt yta med fritt växande föda och ibland ogenomträngliga
    barriärer. Varje organism *ser*: världen renderas ur organismens
    synvinkel, och pixlarna matas in i dess neuronnät "as if it were light
    falling on a retina" (`yaeger-1994`, avsnitt 3).
  - Nätet styr sju primitiva beteenden: äta, para sig, slåss, gå framåt,
    svänga, ställa in synfältet och tända färgen på den egna kroppen
    (`yaeger-1994`, avsnitt 3 och 6).
  - Allt kostar energi, också tänkandet: nätets energikostnad räknas linjärt
    ur antalet neuroner och synapser. Den som dör blir föda (`yaeger-1994`,
    avsnitt 5).
  - Arvsmassan bär kroppens drag (storlek, styrka, högsta fart, färg,
    livslängd, andel energi till avkomman, till och med mutationstakten)
    och nätets *arkitektur* — antal synneuroner per färg, antal grupper,
    kopplingstäthet mellan grupperna, inlärningstakter (`yaeger-1994`,
    tabell 1, avsnitt 4). **Vikterna ärvs inte**: de formas under livet av
    en hebbsk inlärningsregel (avsnitt 6).
  - Det finns ingen målfunktion utom överlevnad — när en population väl
    förökar sig av egen kraft, det Yaeger kallar en "Successful Behavior
    Strategy". Fram till dess hålls världen vid liv av en genetisk algoritm
    i bakgrunden med ett ad hoc-mått som belönar att äta, para sig, leva
    livet ut och röra sig; somliga världar kommer aldrig dit (`yaeger-1994`,
    avsnitt 3).
  - Utfallet: återkommande "arter" som Yaeger gav namn. *Frenetic joggers*
    springer rakt fram och vill alltid äta och para sig. *Indolent
    cannibals* står i klungor, parar sig, slåss och äter varandra — och var
    vanligast innan föräldrarna tvingades ge av sin egen energi till
    avkomman: de "were exploiting an essentially free energy source".
    *Edge runners* springer runt världens kant. I den senaste körningen
    uppstod små svärmar som liknar flockar, utan någon flockregel
    (`yaeger-1994`, avsnitt 10).
  - Skalan: över 300 organismer med upp till omkring 200 neuroner var tog
    omkring 13 sekunder per tidssteg på en Silicon Graphics Iris 4D/240-GTX;
    500 generationer tog ungefär en vecka (`yaeger-1994`, avsnitt 3).
- *Framsticks*, av Maciej Komosiński och Szymon Ulatowski, är en simulator
  för tredimensionella varelser och deras evolution (`komosinski-1999`)
  **[posten verifierad, artikeln ej läst]**. [Att projektet började 1996,
  att författarna hör till Poznańs tekniska universitet och att varelserna
  är byggda av pinnar med nät som styrsystem kommer ur söksammanfattningar
  av deras bokkapitel från 2009, doi:10.1007/978-1-84882-285-6_5, som inte
  gick att öppna — **ej verifierat**.]
- Steget ut ur datorn: Hod Lipson och Jordan Pollack beskrev år 2000
  automatisk konstruktion och tillverkning av robotar (`lipson-2000`)
  **[ej läst]**.

**Var nep-process står.** Faunan i modellen är byggd som PolyWorlds: en
kropp som kostar energi, ett litet nät som hjärna, drag och nät i samma
arvsmassa, ingen målfunktion utom att leva och få avkomma, och en hjärna
vars kostnad växer med antalet kopplingar
(`chapters/22-senses-and-decisions.tex`). Tre skillnader är värda att säga
rakt ut:

1. I PolyWorld ärvs nätets byggnad och vikterna lärs; i nep-process ärvs
   vikterna (och de två dolda lagrens bredd) och ingenting lärs under
   livet. Stommens "genom med vikter och drag" stämmer om nep-process, inte
   om PolyWorld.
2. PolyWorlds energi är en abstrakt storhet och födan en grön polygon;
   nep-process kropp är ett bokslut med härledda konstanter, och födan är
   plantor med egen livscykel (del III).
3. Sims varelser får sin form ur urvalet. I nep-process varierar kroppen
   längs mått och proportioner (kapitel 21); ingen kropp byggs del för del.

Sims varning om energiläckor, och Yaegers kannibaler som levde på gratis
energi, är däremot direkt tillämpliga: bevarandeproven i kapitel 5 finns
bland annat för att urvalet annars hittar läckan först. Och en likhet att
vara ärlig om: PolyWorld behövde en bakgrundsalgoritm som höll liv i världen
tills en bärkraftig population uppstått. Nep-process har ingen sådan regel,
men den har invandring ur omlandets randband (kapitel 2), och det bör sägas
i samma andetag.

---

## 9.4 Neuroevolution

**I allmänhet.**

- Att låta urval ställa in ett neuronnät är lika gammalt som fältet;
  PolyWorld och Sims är två exempel, och Randall Beer och John Gallagher
  evolverade 1992 dynamiska nät för adaptivt beteende (`beer-1992`)
  **[ej läst; bara posten är kontrollerad]**.
- Svårigheten när också nätets *byggnad* ska utvecklas är korsningen. Två
  nät kan räkna samma sak med de dolda enheterna i olika ordning; korsas de
  rakt av får avkomman dubbletter av somligt och saknar annat. Kenneth
  Stanley och Risto Miikkulainen kallar det "the competing conventions
  problem" (`stanley-2002`, avsnitt 2.2).
- Deras svar 2002 var NEAT, NeuroEvolution of Augmenting Topologies, med
  tre delar (`stanley-2002`, sammanfattningen):
  1. **Historiska märken.** Varje gång en ny gen uppstår genom
     strukturmutation räknas ett globalt *innovationsnummer* upp och ges åt
     genen; numret följer sedan genen genom alla arv och ändras aldrig. Vid
     korsning ställs gener med samma nummer mot varandra. Numren blir en
     kronologi över varje gens ursprung (`stanley-2002`, avsnitt 3.2).
  2. **Artbildning.** Populationen delas i arter efter hur lika genomen
     är, så att en strukturell nyhet tävlar med sina likar och hinner
     trimmas innan den möter resten (`stanley-2002`, avsnitt 2.3 och 3.3).
  3. **Börja minimalt.** Första generationen har inga dolda noder alls —
     ingångarna är kopplade rakt till utgångarna — och struktur läggs bara
     till, så att bara det som lönar sig blir kvar (`stanley-2002`, avsnitt
     3.4). Mutationerna lägger till en koppling eller en nod (avsnitt 3.1).
- Provet var att balansera två stänger på en vagn. Med 150 nät i
  populationen löste NEAT uppgiften med hastighetsinformation på i medeltal
  3 600 utvärderingar, och den svårare utan hastigheter med 25 gånger färre
  utvärderingar än Gruaus Cellular Encoding och 5 gånger färre än ESP
  (`stanley-2002`, avsnitt 4.3, tabell 1 och 2). Artikelns argument förs
  med ablationer: ta bort en del i taget och visa att alla tre behövs
  (avsnitt 5).
- Samma grupp flyttade metoden in i ett spel: i NERO tränar spelaren lag av
  virtuella robotar vars nät utvecklas med en realtidsvariant, rtNEAT,
  medan spelet pågår (`stanley-2005`, sammanfattningen) — en bro till
  kapitel 11.
- En översikt över neuroevolutionen i de djupa nätens tid finns i
  `stanley-2019` **[ej läst]**.

**Var nep-process står.** Modellens nät är neuroevolution i den äldsta
meningen: vikterna är gener, de muteras och rekombineras, och urvalet är
liv och död i världen, inte ett prov. Nätet läser 23 observationer och åtta
tal det skickade till sig självt timmen före, har två dolda lager vars
bredd ärvs, och ger fem utsignaler (`chapters/22-senses-and-decisions.tex`).
Det har *inte* NEAT:s innovationsnummer eller artskydd — strukturen
varierar bara i lagerbredd. Och det ska sägas som kapitel 22 säger det:
nätet styr inte. Kursen sätts av behovsstegen; nätet håller i farten,
grindarna för att röra sig och äta, och uthålligheten. Kapitel 9 kan lämna
frågan öppen till kapitel 26: om stegens logik ska flytta in i nätet är
NEAT:s tre problem — korsning, skydd av nyheter, växande struktur — just de
som måste lösas, och i en värld utan målfunktion.

**Friheter.** Två lager och 23 + 8 ingångar är ingenjörsval (kapitel 22).

---

## Figurer

| id | figur | typ | bredd | underlag | läge |
|---|---|---|---|---|---|
| 9.1 | Fyra farkoster: okorsad/korsad, eggande/hämmande koppling, med banan kring en ljuskälla | schema | 2 spalter | `shaikh-2020` figur 1 som förlaga; går att simulera med några rader kod | går att rita själv |
| 9.2 | Reynolds tre regler: separation, likriktning, sammanhållning, med grannskapets avstånd och vinkel | schema | 1 spalt | `reynolds-nd`; bildidén är syskon till 23-5 (metriskt mot topologiskt grannskap) | går att rita själv |
| 9.3 | Sims varelse: genotypens riktade graf bredvid kroppen den ger | schema | 1 spalt | `sims-1994a` figur 1–2 som förlaga | rita om själv; originalfigurer och stillbilder ur filmen kräver Sims (och ACM:s) tillstånd |
| 9.4 | PolyWorld: organismens synfält som pixelrad in i nätet, och utgångarna äta/para/slåss/gå/svänga | schema | 1 spalt | `yaeger-1994` avsnitt 3 och 6 | går att rita själv; skärmbilder ur originalet kräver tillstånd (koden är öppen på github.com/polyworld/polyworld; licensen inte kontrollerad) |
| 9.5 | NEAT: två genom ställda mot varandra efter innovationsnummer, med matchande, skilda och överskjutande gener | schema | 2 spalter | `stanley-2002` avsnitt 3.2 med figur som förlaga | rita om själv |

## Ännu inte i modellen

- Inlärning under livet (PolyWorlds hebbska regel har ingen motsvarighet).
- Struktur som växer i nätet, och korsning som tål olika struktur.
- Syn som bild; modellens djur ser sektorer, inte pixlar (kapitel 22).
- Flockens ersättning för boids krafter (*Beslutat*, kapitel 23).

## Källor i kapitlet

- Nya, i `partII-0911.bib` (16): `braitenberg-1984`, `walter-1950`,
  `shaikh-2020`, `reynolds-1987`, `reynolds-nd`, `vicsek-1995`,
  `couzin-2002`, `sims-1994a`, `sims-1994b`, `yaeger-1994`,
  `komosinski-1999`, `lipson-2000`, `beer-1992`, `stanley-2002`,
  `stanley-2005`, `stanley-2019`.
- Redan i `references.bib`: `ballerini-2008`.
- Lästa i fulltext i passet: `reynolds-1987`, `sims-1994a`, `yaeger-1994`,
  `stanley-2002`. Övriga bara som post, sammanfattning eller webbsida.
- Saknas och behövs: Braitenbergs bok i handen (beteendenas namn, citatet
  om uppförsbacken med sida, författarens ställning); Holland O (2002) om
  Grey Walters sköldpaddor; filmakademins egen post om Reynolds pris;
  Komosinski & Ulatowski 2009 för Framsticks historia; redaktörsnamnet för
  *Artificial Life III* mot boken.
- Rättat mot stommen: (1) Sims har två artiklar 1994 — SIGGRAPH-artikeln
  och "Evolving 3D Morphology and Behavior by Competition" — inte en.
  (2) PolyWorld bär inte vikterna i arvsmassan: generna anger nätets
  byggnad och inlärningstakter, vikterna lärs. (3) Yaegers bidrag heter
  "Computational Genetics, Physiology, Metabolism, Neural Systems, Learning,
  Vision, and Behavior or PolyWorld: Life in a New Context", s. 263–298 i
  *Artificial Life III* (workshopen 1992, boken 1994). (4) Framsticks
  första artikel är från 1999 (ECAL); "från 1996" är inte belagt i
  primärkälla. (5) Hänvisningen "`docs/synens-axlar.md` §11" för
  flockningen är inte kontrollerad i det här passet; underlaget hänvisar
  till kapitel 23 i stället.


---

# Kapitel 9 (kroppar, hjärnor och flockar) — källpass 6 december 2026

Kapitel: `book/chapters/09-bodies-and-flocks.tex` (212 rader, `\asof{0425}`).
Arbetsfiler: `k09/` (pdf i `pdf/`, text i `txt/`, OCR av Beer & Gallagher i
`ocr/`, Crossref-svar i `cr/`, OpenAlex i `oa/`, hämtlogg `hamtlogg.tsv`).
Inget i projektet är ändrat utom åtta nya pdf:er i `refs/inkommande/`
(se tabell 3). Inga simuleringar eller projektskript har körts.

Läsnivåer inom hakparentes: [läst i fulltext], [läst sammanfattningen],
[bara bibliografiskt belagd], [egen räkning], [andra hand],
[ej verifierat mot källan]. "Läst i fulltext" betyder att jag har texten och
har läst de ställen som anges (avsnitt eller sida); ingen källa är läst från
pärm till pärm. Sidnummer anges bara där filen bär tidskriftens paginering
(Couzin, Ballerini, Aoki, Beer); för författarnas egna upplagor (Reynolds
1987, Sims, Yaeger, Stanley 2002/2005) anges avsnitt, eftersom filernas
sidor inte är tryckets.

Utfall i korthet. Kapitlet citerar 15 källor. 12 är nu lästa i fulltext
(`shaikh-2020`, `reynolds-1987`, `reynolds-nd`, `vicsek-1995`, `couzin-2002`,
`ballerini-2008`, `sims-1994a`, `sims-1994b`, `yaeger-1994`, `beer-1992`,
`stanley-2002`, `stanley-2005`), 1 i sammanfattning (`stanley-2019`) och 2
bara som post (`braitenberg-1984`, `walter-1950`). 64 domar över de
prövade ställena (ett ställe kan bära flera): 51 STÄMMER (flera med
förbehåll eller bara i andra hand), 6 AVVIKER, 4 GÅR INTE ATT FINNA,
3 EJ PRÖVAD. 4 nya poster:
3 lästa i fulltext, 1 bara som post.

De avvikelser som väger tyngst:
1. Rad 83–84: Vicsek m.fl. 1995 "tog inte Reynolds idé vidare" — artikeln
   nämner varken Reynolds eller boids.
2. Rad 172–173: "as old as the field" med Beer & Gallagher 1992 som belägg —
   källan själv hänvisar till föregångare 1989–1991.
3. Rad 185–186: "many times fewer trials than earlier methods" gäller den
   svårare polvarianten; på den lättare är skillnaden mot ESP inte
   signifikant.
4. Rad 76–77: "went straight to the cinema" — fem år (1987 → 1992).
5. Rad 30: namnet "fear" är inte funnet i något jag läst; andrahandskällan
   ger "Coward", "Aggressive", "Love". Boken själv är inte läst.
6. Prioritet (rad 14–15, 65–72): Aoki 1982 hade tre lokala regler och en
   grupp utan ledare fem år före Reynolds; Couzin 2002 nämner Aoki först.

---

## 1. De redan citerade källorna, ställe för ställe

Kontroll av listan mot .tex-filen: 15 nycklar, 18 hänvisningar (rad 21, 29,
40, 59, 68, 72, 76, 79, 84 ×2, 86, 107, 118, 124, 128, 173, 178, 190, 191).
`reynolds-1987` citeras tre gånger, `reynolds-nd` och `sims-1994a` två.

### braitenberg-1984 — rad 19–21, 30–37
Läsnivå nu: **post**. Boken är inte fritt läsbar: Internet Archives skanning
`vehiclesexperime00brai` är märkt `access-restricted-item: true` (utlåning),
och MIT Press sida svarade 403. Naturerecensionen 1984 (312:573) gav bara
en html-sida, ingen pdf. Allt nedan vilar på andra hand.

- Rad 19, "In 1984": **STÄMMER** [andra hand]: Shaikh & Rañó 2020,
  sammanfattningen ("reported his seminal thought experiment in 1984") och
  litteraturlistan; Reynolds 1987, ref. [6] ("The MIT Press. Cambridge.
  Massachusetts. 1984"); Yaeger 1994, ref. 3.
- Rad 19, "the neuroscientist": **GÅR INTE ATT FINNA**. Shaikh & Rañó
  avsnitt 1.1 säger "the eminent cyberneticist Valentino Braitenberg".
  Ingen läst källa kallar honom neuroscientist.
- Rad 19–20, "a small book of thought experiments": **STÄMMER** [andra
  hand]: Reynolds 1999, avsnittet "Related work": "In the early 1980s
  Valentino Braitenberg extrapolated Walter's prototypes into thought
  experiments about a series of fanciful 'vehicles' with progressively more
  complex behaviors". "small" är kapitlets ord.
- Rad 21, "Its fourteen vehicles rise in complexity": **STÄMMER** [andra
  hand]: Yaeger 1994 avsnitt 2: "implemented vehicles through only level
  number 2 (of 14)"; "progressively more complex" hos Reynolds 1999.
- Rad 29–31, "Braitenberg gave the behaviours names: fear, aggression,
  love": **EJ PRÖVAD** mot boken. Andra hand: Dvoretskii m.fl. 2022
  (arXiv-versionen, tabellen efter fig. 8 och figurtexterna 7–8) kallar
  2a "Coward", 2b "Aggressive", 3a "Love". "fear" står inte i något jag
  läst, och numreringen 2a–3b mot kopplingarna (vilken som är okorsad osv.)
  går inte att pröva utan boken. Shaikh & Rañó numrerar sina fyra fordon
  1–4 (fig. 1) och använder inga av namnen.
- Rad 34–37, "the law of uphill analysis and downhill invention":
  **STÄMMER** som benämning [andra hand]: Shaikh & Rañó avsnitt 1.1 har
  den inom citattecken. Sidan i boken: **GÅR INTE ATT FINNA**.

### shaikh-2020 — rad 22–29 (och 34–37)
Läsnivå nu: **fulltext** (`refs/inkommande/shaikh-2020.pdf`, låg redan där;
Frontiers, öppen). Läst: sammanfattning, avsnitt 1.1, 2 och 2.1, fig. 1.

- Rad 22–24, "a cart with two sensors in front and two wheels behind …
  more light means more speed": **STÄMMER** i sak (avsnitt 2: "one or more
  sensor(s) such as light, sound, chemical … two independent motorized
  wheels"; excitatorisk koppling: "the stronger the stimulus … the stronger
  the excitation of the connected motor"). "in front" och "behind":
  **GÅR INTE ATT FINNA** i texten (bara i fig. 1). "lamp" är kapitlets;
  källan säger "stimulus source".
- Rad 24–25, okorsad och excitatorisk → "turns away from a lamp and slows
  down once it has escaped": **STÄMMER** (avsnitt 2.1: "turns right, away
  from the stimulus source … decelerates as it moves further away from the
  source and eventually stops").
- Rad 25–26, korsad → "turns towards the lamp and speeds up until it rams
  it": **STÄMMER** ("The closer this vehicle gets to the source, the more
  it accelerates … Ultimately, this vehicle will collide with the source").
- Rad 26–29, hämmande: "one cart approaches the lamp and comes to rest
  beside it while the other turns away and hurries off": **STÄMMER**
  (hämmande, samma sida: "the closer this vehicle gets to the source the
  more it decelerates … eventually stops when it gets close enough to the
  source"; hämmande, korsad: "turns right, away … accelerates and further it
  gets from the source, the faster it moves").
- Rad 34–37, lagens innebörd: **STÄMMER** med förbehåll. Shaikh & Rañó
  skriver att lagen "proposes that attempting to create the internal
  mechanisms underlying a behavior makes it easier to understand the same,
  rather than simply observing the behavior externally". Kapitlets
  formulering (lättare att bygga än att sluta sig bakåt) är den gängse
  läsningen men inte ordagrant vad den här källan säger.

### walter-1950 — rad 38–40
Läsnivå nu: **post** (Crossref: Scientific American 182(5):42–45, maj 1950).
Betalvägg hos utgivaren; inte hämtad. Se lista 8.

- Rad 38, "The neurophysiologist Grey Walter": **STÄMMER** [andra hand]:
  Reynolds 1999, "Related work": "During the late 40s neurophysiologist
  Grey Walter constructed autonomous robotic turtles [Walter 50] which
  embodied several of the steering behaviors described here and were among
  the first machines to exhibit emergent life-like behavior". Yaeger 1994
  avsnitt 2: "Walter's early work with simple electronic 'turtle' nervous
  systems".
- Rad 38–39, "light-seeking robots of metal": **GÅR INTE ATT FINNA** i det
  lästa. Ljussökandet och materialet står varken hos Reynolds eller Yaeger.
- Rad 39, "a generation earlier": 1950 mot 1984 är 34 år [egen räkning];
  Reynolds 1999 säger "the late 40s".
- Rad 39–40, "described them in Scientific American": **EJ PRÖVAD** mot
  artikeln; posten finns, och både Reynolds 1999 och Yaeger 1994 hänvisar
  till just den artikeln för sköldpaddorna [andra hand].

### reynolds-1987 — rad 57–63, 68–72, 74–76
Läsnivå: **fulltext** (`refs/inkommande/reynolds-1987.pdf`, författarens
reprint, 13 sidor; låg redan där). Läst: sammanfattning, Introduction,
fotnoterna, Simulated Flocks, Simulated Perception, Algorithmic
Considerations, Acknowledgments.

- Rad 57–58, "working in the graphics division of the computer maker
  Symbolics": **STÄMMER** (författarraden: "Symbolics Graphics Division";
  Algorithmic Considerations: "produced on a Symbolics 3600 Lisp Machine";
  Acknowledgments: "Symbolics, Inc., who employ me").
- Rad 58, "in 1986, he wrote a model of a flock of birds": **STÄMMER**
  (Algorithmic Considerations: "the initial version of the flock model …
  was accomplished in the ten days before the SIGGRAPH '86 conference";
  `reynolds-nd`: "In 1986 I made a computer model of coordinated animal
  motion such as bird flocks and fish schools").
- Rad 58–59, "presented it at the SIGGRAPH conference the following year":
  **STÄMMER** (posten; `reynolds-nd`: "a technical paper on boids published
  at the same conference", SIGGRAPH '87).
- Rad 60–62, animatörens problem: **STÄMMER** (Introduction: "Scripting the
  path of a large number of individual objects … would be tedious … a flock
  scripted in this manner would be hard to edit"). Källan säger "hard to
  edit", inte att allt måste göras om.
- Rad 62–63, "give each bird a behaviour of its own and let the flock be
  the sum": **STÄMMER** ("a flock is simply the result of the interaction
  between the behaviors of individual birds").
- Rad 63, "boids, for bird-oid objects": **STÄMMER** (fotnot **: "these
  simulated bird-like, 'bird-oid' objects generically as 'boids'").
- Rad 69–72, den tidigare versionen: **STÄMMER** med nyansskillnad
  (Simulated Perception: "Before the current implementation of localized
  flock centering behavior was implemented, the flocks used a central
  force model. This leads to unusual effects such as causing all members
  of a widely scattered flock to simultaneously converge toward the flock's
  centroid. An interesting result … is that the aggregate motion that we
  intuitively recognize as 'flocking' … depends upon a limited, localized
  view of the world"). "just plain wrong" säger Reynolds i meningen före,
  om att ge varje boid fullständig information — inte ordagrant om
  centralkraftsmodellen. Se lista 5.
- Rad 74–76, kostnaden: **STÄMMER** (Algorithmic Considerations: "With a
  flock of 80 boids, using the naive O(N²) algorithm (and so 6400
  individual boid-to-boid comparisons), on a single Lisp Machine … about 95
  seconds per frame. A ten-second (300 frame) motion test took about eight
  hours of real time"). Reynolds tillägger att programmet "has not been
  optimized for speed".

### reynolds-nd — rad 65–68, 76–82
Läsnivå nu: **fulltext** (webbsida, författarens egen,
https://www.red3d.com/cwr/boids/, läst 2026-12-06; sparad som text i
`k09/txt/reynolds-nd.txt`).

- Rad 65–68, de tre reglerna: **STÄMMER**, nästan ordagrant ("Separation:
  steer to avoid crowding local flockmates; Alignment: steer towards the
  average heading of local flockmates; Cohesion: steer to move toward the
  average position of local flockmates").
- Rad 65–66, "which Reynolds later named": **STÄMMER**. 1987 heter de
  "Collision Avoidance", "Velocity Matching", "Flock Centering" (Simulated
  Flocks); de nya namnen står i Reynolds 1999 (avsnittet om
  gruppbeteenden, fig. 14–16) — det är den daterade källan för namnen.
- Rad 68–69, "a boid sees only its neighbourhood": **STÄMMER** ("flocking
  requires that it reacts only to flockmates within a certain small
  neighborhood … characterized by a distance … and an angle").
- Rad 76–78, "went straight to the cinema: the swarms of bats and the
  flocks of penguins in Batman Returns (1992) were boids": sakuppgiften
  **STÄMMER** ("The 1992 Tim Burton film Batman Returns was the first. It
  contained computer simulated bat swarms and penguin flocks which were
  created with modified versions of the original boids software developed
  at Symbolics"). "went straight to": **AVVIKER** — fem år mellan artikeln
  och filmen, och sidan säger att filmen var den första tillämpningen.
- Rad 79–80, Langtons workshop: **STÄMMER** ("Chris Langton organized the
  original ground-breaking Artificial Life Workshop a few months after the
  boids paper was published in 1987 … he let me give an informal
  presentation on boids at the Workshop"). Reynolds säger "informal
  presentation".
- Rad 81–82, "the field's textbook case": **STÄMMER** i sak ("The boids
  model has become an oft-cited example of principles of Artificial Life.
  Flocking is a particularly evocative example of emergence"). "textbook
  case" är kapitlets ord.

### vicsek-1995 — rad 83–84
Läsnivå nu: **fulltext** (`refs/inkommande/vicsek-1995.pdf`, låg redan där;
det är arXiv-versionen cond-mat/0611743v1, inlagd 2006, bitvis lik min
hämtning från arXiv). Läst: hela (kort), inklusive litteraturlistan.

- Rad 83–84, "Physicists and biologists took the idea further": för Vicsek
  **AVVIKER**. Artikeln nämner varken Reynolds eller boids; de 17
  referenserna är fysik och bakteriekolonier. Modellen motiveras så:
  "Biological subjects have the tendency to move as other subjects do in
  their neighborhood [9]. In addition to such trivial examples as schools
  of fish, herds of quadrupeds or flocks of flying birds, our model can be
  applied to the less known phenomena during bacterial colony growth".
  Regeln är en enda (anta grannskapets medelriktning plus brus) med
  konstant fart; resultatet en fasövergång. Att fysikerna *tog upp samma
  fråga* stämmer; att de tog *Reynolds idé* vidare säger källan inte.

### couzin-2002 — rad 83–84
Läsnivå nu: **fulltext** (fanns redan lokalt som
`refs/inkommande/Couzin_20et_20al_20JTB.pdf` — samma verk, J. theor. Biol.
218:1–11; ingen fil med nyckelnamnet finns, och jag har inte kopierat den).
Läst: sammanfattning, s. 1–2.

- Rad 83–84: **STÄMMER**, med ett tillägg som spelar roll för prioriteten:
  s. 2: "Following the approach of Aoki (1982), Reynolds (1987) and Huth &
  Wissel (1992), we simulate the behaviour of individuals as resulting
  from local repulsion, alignment and attractive tendencies". Couzin m.fl.
  ställer alltså Reynolds bredvid en tidigare biolog, inte först.

### ballerini-2008 — rad 84–86
Läsnivå nu: **fulltext** (`refs/ballerini-2008.pdf`, låg redan där; PNAS).
Läst: sammanfattning (s. 1232), Results kring fig. 3, Discussion (s. 1235).

- Rad 84–86, "measurements on real starlings later showed that birds count
  six or seven neighbours rather than a distance": **STÄMMER**
  (sammanfattningen: "each bird interacts on average with a fixed number of
  neighbors (six to seven), rather than with all neighbors within a fixed
  metric distance"; stararna: "2,600 European Starlings (Sturnus
  vulgaris)"). "count" är kapitlets ord: källan säger "interacts on average
  with" och resonerar i Discussion om en "prenumeric … 'subitizing'
  ability" som förklaring, inte som mätresultat.

### sims-1994a — rad 106–116, 120–124
Läsnivå: **fulltext** (ny fil `refs/inkommande/sims-1994a.pdf` från
författarens sida karlsims.com, 8 sidor). Läst: avsnitt 2, 4, 5, 6.

- Rad 106, "In 1994 Karl Sims, then at Thinking Machines Corporation":
  **STÄMMER** (författarraden).
- Rad 106–107, "showed a film of creatures that no one had designed":
  **STÄMMER** med förbehåll. Hänvisningen går till artikeln; filmen är ett
  eget verk (författarens sida: "Evolved Virtual Creatures, Karl Sims, 1994,
  4:08"). "no one had designed": avsnitt 6: "no hand-designed seed
  genotypes were used in the examples shown here".
- Rad 107–108, "built of rigid blocks joined by hinges": **AVVIKER** lätt.
  Avsnitt 2: "a hierarchy of articulated three-dimensional rigid parts";
  lederna är sju slag: "rigid, revolute, twist, universal, bend-twist,
  twist-bend, or spherical". "hinges" täcker bara revolute.
- Rad 108–111, genomet som grafer: **STÄMMER** (avsnitt 2: "a directed
  graph of nodes and connections … Each node in the graph contains
  information describing a rigid part. The dimensions determine the
  physical shape"; noder kan koppla "to themselves or in cycles to form
  recursive or fractal like structures"; avsnitt 3.4 om att hjärnan också
  är en graf).
- Rad 111–112, fysiken: **STÄMMER** (avsnitt 4 och 5.1: vatten "by turning
  off gravity and adding the viscous water resistance effect").
- Rad 113–114, måtten "distance swum, distance walked, height jumped, or
  success in following a light": **AVVIKER** lätt. Avsnitt 5.1–5.2:
  "Swimming speed is used as the fitness value … measured by the distance
  traveled by the creature's center of mass per unit time"; gång: "Again,
  speed is used". Hopp: "maximum height above the ground of the lowest
  part". Följa: farten mot ljuskällan över flera försök. Hastighet, inte
  sträcka.
- Rad 114–116, tal: **STÄMMER** (avsnitt 6: "population sizes were
  typically 300, and the survival ratio was 1/5"; "an evolution with
  population size 300, run for 100 generations, might take around three
  hours to complete on a 32 processor CM-5").
- Rad 121–124, citatet: **STÄMMER** ordagrant, avsnitt 4 (sista stycket).
  Fortsättningen kan vara värd att ha: "Although this can be a lazy and
  often amusing approach for debugging a physical modeling system, it is
  not necessarily the most practical."

### sims-1994b — rad 116–118
Läsnivå nu: **fulltext** (ny fil `refs/inkommande/sims-1994b.pdf` från
karlsims.com: det är konferensversionen, Artificial Life IV Proceedings,
10 sidor, samma titel; tidskriftsversionen i Artificial Life 1(4) är inte
läst). Läst: sammanfattning, avsnitt 1–3.

- Rad 116–118: **STÄMMER** (sammanfattningen: "Pairs of individuals enter
  one-on-one contests in which they contend to gain control of a common
  resource"; avsnitt 1: "The fitness of an individual is highly dependent
  on the specific behaviors of other individuals currently in the
  population"). Resursen är en kub. "in a second paper the same year":
  stämmer för båda versionerna (1994).

### yaeger-1994 — rad 126–143 (och 164–166 i modellrutan)
Läsnivå: **fulltext** (ny fil `refs/inkommande/yaeger-1994.pdf` från
shinyverse.org/larryy, författarens version, 25 sidor). Läst: avsnitt 2,
3, 4 (delar), 5, 7, 8, 10.

- Rad 126–127, "Larry Yaeger, at Apple": **STÄMMER** (författarraden:
  "Apple Computer, Inc.").
- Rad 126, "The same year … presented": **EJ PRÖVAD**. Bokens år (1994)
  står i posten; när arbetet *presenterades* (workshopen Artificial Life
  III) står inte i texten. Säkrare: "published".
- Rad 128–131, världen och synen: **STÄMMER** (avsnitt 3: "a simple flat
  world … inhabited by a variety of organisms and freely growing 'food'";
  "by rendering an image of the world from each organism's point of view,
  and using the resulting pixel map as input to the organism's brain, as
  if it were light falling on a retina").
- Rad 131–133, sju handlingar: **STÄMMER** (avsnitt 5: "eating, mating,
  fighting, moving, turning, focusing, and lighting"; focusing = det
  horisontella synfältets vidd, lighting = "the brightness of a few of the
  polygons on their bodies").
- Rad 133–134, energin: **STÄMMER** (avsnitt 3: "Organisms expend energy
  with each action, including neural activity"; "When an organism dies,
  its carcass turns into food").
- Rad 134–136, genom och lärande: **STÄMMER** (avsnitt 4: "only the
  architecture and some initial values are encoded in the genes; hence
  evolution in PW is purely Darwinian, not Lamarckian"; Hebbsk inlärning
  under livet).
- Rad 136, "There is no goal but survival": **STÄMMER** med förbehåll
  (avsnitt 3: "Once an SBS has emerged, there is no fitness function
  except survival" — före dess en "ad hoc fitness function").
- Rad 136–139, arterna: **STÄMMER** (avsnitt 10). Källan säger "has been
  referred to as", inte att Yaeger namngav dem; ordningen där är joggers,
  cannibals, edge runners.
- Rad 139–142, kannibalerna och energin: **STÄMMER** i sak; ordalydelsen
  är "the organisms of these worlds were exploiting an essentially free
  energy source", inte "free source of energy". Yaeger tillägger att den
  främsta vinsten var "the ready availability of mates, rather than the
  'cannibalistic' food supply".
- Rad 142–143, tal: **STÄMMER** (avsnitt 3: "over 300 organisms, with up to
  approximately 200 neurons each … about 13 seconds per time-step on a
  Silicon Graphics Iris 4D/240-GTX … 500 generations can be run at this
  complexity in about 1 week").
- Rad 164–166 (modellrutan, uppgift om PolyWorld): **STÄMMER** (avsnitt 3:
  "During this stage, a minimum number of organisms may be guaranteed to
  populate the world"; vissa körningar behöver aldrig steget).

### beer-1992 — rad 172–173
Läsnivå nu: **fulltext** (ny fil `refs/inkommande/beer-1992.pdf` från
författarens sida rdbeer.pages.iu.edu, 32 sidor skannade utan textlager;
OCR med tesseract i `k09/txt/beer-1992.txt`). Läst: sammanfattning (s. 91),
avsnittet om genetiska algoritmer (s. 94–95; sidfot i OCR-texten), Discussion (delar).

- Rad 172–173, "Letting selection tune a neural network is as old as the
  field": **AVVIKER** som belägg. Beer & Gallagher visar att en genetisk
  algoritm kan ställa in vikterna i kontinuerliga rekurrenta nät
  (kemotaxi, sexbent gång), men de gör inget anspråk på ursprunget:
  s. 95: "There has recently been a great deal of interest in combining
  neural networks and GAs. Much of this activity has centered on
  feedforward neural networks (Belew, McInerney, and Schraudolph, 1991) …
  There has also been some work using GAs to set the parameters of
  discrete-time recurrent neural networks (e.g., Wieland, 1990; de Garis,
  1990; Werner and Dyer, 1991). To the best of our knowledge, GAs have not
  previously been applied to continuous-time recurrent neural networks."
  Stanley & Miikkulainen 2002 (avsnitt 2.2) nämner Montana & Davis 1989.
  Vilket "fält" som avses sägs inte.

### stanley-2002 — rad 173–187
Läsnivå: **fulltext** (`refs/inkommande/stanley-2002.pdf`, låg redan där).
Läst: sammanfattning (s. 99), avsnitt 2.2, 3.1–3.4, 4.2, 5.

- Rad 173–177, korsningens problem: **STÄMMER** (avsnitt 2.2 och fig. 1:
  "The two networks compute the same exact function even though their
  hidden units appear in a different order"; "crossing [A, B, C] and
  [C, B, A] can result in [C, B, C], a representation that has lost one
  third of the information").
- Rad 177–178, namn och år: **STÄMMER**.
- Rad 178–181, numren: **STÄMMER** (avsnitt 3.2: "Whenever a new gene
  appears (through structural mutation), a global innovation number is
  incremented and assigned to that gene"; "genes in both genomes with the
  same innovation numbers are lined up").
- Rad 181–183, arterna: **STÄMMER** (avsnitt 3.3: "Speciating the
  population allows organisms to compete primarily within their own
  niches").
- Rad 183–185, minimal start: **STÄMMER** (avsnitt 3.4; avsnitt 4: "The
  initial generation consisted of networks with no hidden units").
- Rad 185–186, "NEAT needed many times fewer trials than earlier methods":
  **AVVIKER** delvis. På den svårare uppgiften (två poler utan
  hastigheter, tabell 2): "NEAT takes 25 times fewer evaluations than
  Gruau's original benchmark … NEAT is also 5 times faster than ESP". På
  den lättare (med hastigheter, tabell 1): "the difference between NEAT
  and ESP is not statistically significant".
- Rad 186–187, ablationerna: **STÄMMER** (avsnitt 5, tabell 3: "the system
  performs significantly worse (p ≤ 0.001) for every ablation"). Det är
  fyra ablationer (utan tillväxt, slumpad startstruktur, utan arter, utan
  parning), inte tre.

### stanley-2005 — rad 187–190
Läsnivå nu: **fulltext** (ny fil `refs/inkommande/stanley-2005.pdf` från
nn.cs.utexas.edu, författarnas version, 41 sidor). Läst: sammanfattning,
avsnitt 1.

- Rad 187–190: **STÄMMER** (sammanfattningen: "the real-time
  NeuroEvolution of Augmenting Topologies (rtNEAT) method for evolving
  increasingly complex artificial neural networks in real time, as a game
  is being played … In NERO, the player trains a team of virtual robots
  for combat against other players' teams"). "The same group": Stanley,
  Bryant, Miikkulainen; projektet startade i oktober 2003 vid University of
  Texas at Austin (avsnitt 1).

### stanley-2019 — rad 190–191
Läsnivå nu: **sammanfattning** (forskargruppens sida
nn.cs.utexas.edu/?stanley:naturemi19; länken till pdf går till Nature,
betalvägg). Se lista 8.

- Rad 190–191, "a later review follows the idea into the age of deep
  networks": **STÄMMER** mot sammanfattningen ("Much of recent machine
  learning has focused on deep learning … This Review looks at several key
  aspects of modern neuroevolution, including large-scale computing, the
  benefits of novelty and diversity, the power of indirect encoding, and
  the field's contributions to meta-learning and architecture search")
  [läst sammanfattningen].

### Fel och oklarheter i befintliga poster
- `ballerini-2008` (references.bib rad 219): författare "Ballerini, M. and
  others", titeln saknar ": Evidence from a field study", häfte 4 och doi
  10.1073/pnas.0711437105 saknas, journaltitle "PNAS". Crossref: Proc.
  Natl. Acad. Sci. 105(4):1232–1237, 29 jan 2008. Posten saknar rad i
  `kallor.tsv`.
- `sims-1994b`: posten är tidskriftsversionen (Artificial Life 1(4):
  353–372). Det som är läst är konferensversionen (Artificial Life IV, red.
  Brooks & Maes, MIT Press 1994, s. 28–39 enligt författarens sida).
- `stanley-2019`: forskargruppens sida ger titeln "Designing Neural
  Networks through Evolutionary Algorithms"; Crossref "… through
  neuroevolution". Posten följer Crossref, vilket är rätt.
- `vicsek-1995`: den sparade filen är arXiv-versionen, inte PRL-sättningen.
- `couzin-2002`: filen heter `Couzin_20et_20al_20JTB.pdf`, inte
  `couzin-2002.pdf`.
- `yaeger-1994`: redaktören fortfarande inte belagd ur något jag läst.

---

## 2. Underlag ur nya källor, per ämne

### Fiskstim före boids (rad 14–15, 65–72, 83–84)
Ichiro Aoki simulerade 1982 ett fiskstim där varje individs riktning beror
på grannarnas läge och kurs, med tre växelverkningar: "approach, avoidance,
and parallel orientation movements" (`aoki-1982`, s. 1081, sammanfattningen)
[läst i fulltext]. Slutsatsen: "group movements in unity could occur despite
each individual lacking knowledge of movement of the entire school, and in
the absence of a consistent leader" (s. 1081) [läst i fulltext]. Det är
samma tre slags regler och samma poäng (ingen ledare, bara lokal kunskap)
fem år före Reynolds [egen räkning]. Reynolds 1987 citerar inte Aoki;
hans biologiska källa är Partridge 1982 (ref. [23]) [läst i fulltext].
Couzin m.fl. 2002 ställer dem i rad: "Following the approach of Aoki
(1982), Reynolds (1987) and Huth & Wissel (1992)" (s. 2) [läst i fulltext];
Ballerini m.fl. 2008 har både Reynolds 1987 (ref. 10) och Aoki (ref. 26) i
listan [läst i fulltext].

### Reglernas namn och Reynolds egen historik (rad 38–40, 65–68, 79–82)
Namnen separation, cohesion och alignment står i Reynolds föredrag vid Game
Developers Conference 1999 (`reynolds-1999`, avsnittet om gruppbeteenden,
fig. 14–16): "The next three steering behaviors: separation, cohesion, and
alignment, relate to groups of characters" och "the separation, cohesion
and alignment behaviors can be combined to produce the boids model of
flocks, herds and schools [Reynolds 87]" [läst i fulltext]. Samma text ger
en kort linje bakåt: "During the late 40s neurophysiologist Grey Walter
constructed autonomous robotic turtles [Walter 50] … In the early 1980s
Valentino Braitenberg extrapolated Walter's prototypes into thought
experiments about a series of fanciful 'vehicles'" ("Related work") [läst i
fulltext]. Reynolds 1987 har Braitenbergs bok i litteraturlistan (ref. [6])
[läst i fulltext]; Yaeger 1994 nämner Walter och Braitenberg först bland
sina inspirationskällor (avsnitt 2) [läst i fulltext]. Kapitlets tråd från
Walter över Braitenberg till Reynolds och PolyWorld är alltså belagd i
aktörernas egna texter.

### Braitenbergs fordon i andra hand (rad 21, 30)
Dvoretskii m.fl. (`dvoretskii-2022`; läst är arXiv-versionen 2003.07689,
inte tidskriftens sättning) kallar fordon 2a "Coward", 2b "Aggressive", 3a
"Love" och 4a "Instinct" (figurtext 7: "Vehicle 2a (coward)"; figurtext 8:
"Vehicle 2b (aggressive)"; tabellen därefter) [läst i fulltext; andra hand
om Braitenberg]. Yaeger 1994: fordonen är 14 nivåer, och "by as early as
Vehicle 4, Braitenberg invoked a form of natural selection" (avsnitt 2)
[läst i fulltext; andra hand].

### Grey Walter
Owen Hollands genomgång i Philosophical Transactions 2003 (`holland-2003`)
är den källa som borde bära meningen om Walter om originalartikeln inte
läses [bara bibliografiskt belagd]. Stängd hos utgivaren enligt OpenAlex;
inte hämtad.

---

## 3. Nyckel, läsnivå, sparad pdf

| nyckel | läsnivå | fil |
|---|---|---|
| braitenberg-1984 | post | — (utlåning på IA; MIT Press 403) |
| shaikh-2020 | fulltext | refs/inkommande/shaikh-2020.pdf (fanns) |
| walter-1950 | post | — (betalvägg) |
| reynolds-1987 | fulltext | refs/inkommande/reynolds-1987.pdf (fanns) |
| reynolds-nd | fulltext (webbsida) | k09/txt/reynolds-nd.txt |
| vicsek-1995 | fulltext | refs/inkommande/vicsek-1995.pdf (fanns; arXiv-versionen) |
| couzin-2002 | fulltext | refs/inkommande/Couzin_20et_20al_20JTB.pdf (fanns, annat namn) |
| ballerini-2008 | fulltext | refs/ballerini-2008.pdf (fanns) |
| sims-1994a | fulltext | refs/inkommande/sims-1994a.pdf (NY) |
| sims-1994b | fulltext (konferensversionen) | refs/inkommande/sims-1994b.pdf (NY) |
| yaeger-1994 | fulltext | refs/inkommande/yaeger-1994.pdf (NY) |
| beer-1992 | fulltext (OCR) | refs/inkommande/beer-1992.pdf (NY) |
| stanley-2002 | fulltext | refs/inkommande/stanley-2002.pdf (fanns) |
| stanley-2005 | fulltext (författarversion) | refs/inkommande/stanley-2005.pdf (NY) |
| stanley-2019 | sammanfattning | — (betalvägg) |
| **aoki-1982** (ny) | fulltext | refs/inkommande/aoki-1982.pdf (NY; J-STAGE, öppen) |
| **reynolds-1999** (ny) | fulltext | refs/inkommande/reynolds-1999.pdf (NY; författarens sida) |
| **dvoretskii-2022** (ny) | fulltext (arXiv-versionen) | refs/inkommande/dvoretskii-2022.pdf (NY; arXiv 2003.07689) |
| **holland-2003** (ny) | post | — |

`refs/inkommande/brooks-1986.pdf` finns men saknar textlager; kapitlet
nämner inte Brooks, så den är inte läst.

---

## 4. Kapitlets \note{...}

Kapitlet har tre \note (uppdraget angav fyra; rad 2–3 är en kommentar).

| rad | not | läge |
|---|---|---|
| 30–31 | "check the names and the numbering 2a--3b against the book" | **Olöst.** Boken går inte att få fritt. Andra hand (Dvoretskii 2022): 2a Coward, 2b Aggressive, 3a Love. "fear" är inte belagt. Se förslag 5.1. Noten bör stå kvar tills boken är i handen. |
| 37–38 | "page in Braitenberg 1984 needed; here after Shaikh & Rañó 2020" | **Olöst.** Ingen läst källa ger sidan. Benämningen är belagd hos Shaikh & Rañó avsnitt 1.1. Hänvisningen bör tills vidare gå till `shaikh-2020`, vilket meningen i dag inte gör (den saknar \parencite). |
| 40–41 | "Walter 1950 not read" | **Delvis löst.** Fortfarande oläst, men "neurophysiologist", sköldpaddorna, årtiondet och hänvisningen till just Scientific American-artikeln är belagda hos Reynolds 1999 och Yaeger 1994 i andra hand. "light-seeking" och "of metal" är obelagda. Se förslag 5.2. |

---

## 5. Ställen där texten säger mer än källorna, med förslag

1. **Rad 29–31** (namnen). Förslag som håller sig inom det lästa:
   "Braitenberg gave the vehicles names that belong to psychology; later
   writers list them as the coward, the aggressive one and the one that
   loves \parencite{dvoretskii-2022}." Eller, om boken läses, hans egna
   ord med sida. Stryk "fear" tills det är belagt.
2. **Rad 38–41** (Walter). "The neurophysiologist Grey Walter had built
   autonomous robot `turtles' in the late 1940s and described them in
   \emph{Scientific American} \parencite{walter-1950}; Reynolds counts
   them among the first machines to show emergent, lifelike behaviour
   \parencite{reynolds-1999}." ("light-seeking" och "of metal" utgår tills
   artikeln är läst.)
3. **Rad 19** ("the neuroscientist"). Den lästa källan säger
   cyberneticist: "In 1984 the cyberneticist Valentino Braitenberg …
   \parencite{braitenberg-1984, shaikh-2020}".
4. **Rad 34–37** (lagen). Sätt hänvisningen: "… than to infer the mechanism
   from the behaviour \parencite[sec.~1.1]{shaikh-2020}."
5. **Rad 69–72** (centralkraften). "Reynolds reports that an earlier
   version, in which each boid was drawn towards the centre of the
   \emph{whole} flock, gave `unusual effects', a scattered flock converging
   all at once on its centroid, and concludes that what we recognise as
   flocking `depends upon a limited, localized view of the world'
   \parencite{reynolds-1987}."
6. **Rad 76–78** ("went straight to the cinema"). "Five years later the
   technique reached the cinema: the bat swarms and penguin flocks of
   \emph{Batman Returns} (1992) were made with modified versions of the
   boids software, the first of many such uses \parencite{reynolds-nd}."
7. **Rad 79–80** (workshopen). "… Reynolds gave an informal presentation at
   Christopher Langton's first workshop on artificial life".
8. **Rad 83–86** (fysiker och biologer). "Biologists had been there before
   him: Ichiro Aoki's simulated fish school of 1982 already moved as one
   with three local interactions and no consistent leader
   \parencite{aoki-1982}. Physicists reached the same question from their
   own side, with particles that take on the average heading of their
   neighbours \parencite{vicsek-1995}, and biologists built on Aoki and
   Reynolds together \parencite[2]{couzin-2002}. Measurements on real
   starlings later showed that each bird interacts with a fixed number of
   neighbours, six to seven on average, rather than with all those within
   a fixed distance \parencite{ballerini-2008}."
   Följdändring rad 14–15 och 65: "a flock without a leader" är då inte
   Reynolds ensam.
9. **Rad 107–108** ("joined by hinges"). "built of rigid blocks joined by
   joints of several kinds".
10. **Rad 113–114** (måtten). "Selection is breeding towards a measure:
    speed of swimming, speed over ground, height jumped, or success in
    following a light."
11. **Rad 126–127** ("presented"). "The same year saw the publication of
    the nearest relative … Larry Yaeger, at Apple, described
    \emph{PolyWorld}".
12. **Rad 136–137** ("named them"). "Yaeger describes recurring `species'
    that had acquired names:".
13. **Rad 141–142** (citatet). Antingen ordagrant inom citattecken — they
    had been exploiting ``an essentially free energy source''
    \parencite[sec.~10]{yaeger-1994} — eller utan "in Yaeger's words".
14. **Rad 172–173** ("as old as the field"). "Letting selection tune the
    weights of a neural network was an active line of work by the turn of
    the 1990s; Beer and Gallagher, who evolved controllers for chemotaxis
    and six-legged walking, could already speak of `a great deal of
    interest in combining neural networks and GAs'
    \parencite[95]{beer-1992}."
15. **Rad 185–187** (polerna och ablationerna). "On the harder version of a
    standard test, balancing two poles on a cart without velocity inputs,
    NEAT needed five times fewer evaluations than the best fixed-structure
    method and twenty-five times fewer than an earlier structure-evolving
    one, and the paper shows by removing one part at a time that each is
    needed \parencite[secs.~4--5]{stanley-2002}."

---

## 6. Obelagda förnamn, yrken, institutioner och årtal i löptexten

- Rad 19: "neuroscientist" (Braitenberg) — obelagt; källan säger
  cyberneticist. "Valentino": belagt (Shaikh).
- Rad 38: "neurophysiologist" (Walter) — belagt i andra hand (Reynolds
  1999). "Grey Walter": posten ger "W. Grey".
- Rad 38–39: "of metal", "light-seeking" — obelagda.
- Rad 57: "Craig" — belagt. "computer maker" (Symbolics) — belagt indirekt
  (Symbolics 3600 Lisp Machine).
- Rad 80: "Christopher Langton" — Reynolds sida säger "Chris Langton";
  "first" svarar mot "the original".
- Rad 78: "(1992)" — belagt (Reynolds sida).
- Rad 106: "Karl Sims", "Thinking Machines Corporation", 1994 — belagda.
- Rad 126–127: "Larry Yaeger, at Apple" — belagt. Året för framläggandet —
  obelagt (bara bokens år).
- Rad 177: "Kenneth Stanley and Risto Miikkulainen", 2002 — belagda.
- Rad 10: "In the 1980s and 1990s a handful of people" — Aoki 1982 passar
  ramen; Walter (1940-talet) faller utanför men nämns som föregångare.
- Rad 116: "a parallel computer with 32 processors" — belagt; maskinen
  heter Connection Machine CM-5 om namnet önskas.

---

## 7. Arbeten belagda utan post

- Partridge, B. L., "The Structure and Function of Fish Schools",
  Scientific American, juni 1982, s. 114–123 — Reynolds 1987 ref. [23],
  hans biologiska källa [andra hand, ingen post].
- Huth & Wissel 1992 — nämns av Couzin 2002 bredvid Aoki och Reynolds
  [andra hand, ingen post].
- Sims film "Evolved Virtual Creatures" (1994, 4:08; Connection Machine
  CM-5) — författarens sida
  https://www.karlsims.com/evolved-virtual-creatures.html, läst 2026-12-06;
  kapitlet talar om filmen men citerar artikeln.
- Reynolds kortfilm "Stanley and Stella in: Breaking the Ice" (SIGGRAPH
  '87 Electronic Theater; Symbolics Graphics Division och Whitney/Demos
  Productions) — `reynolds-nd` [läst i fulltext].
- Montana & Davis 1989 — nämns av Stanley & Miikkulainen 2002 avsnitt 2.2
  för korsningsproblemet [andra hand, ingen post].
- Gruau m.fl. 1996 (Cellular Encoding) och Gomez & Miikkulainen 1999
  (ESP) — de "earlier methods" rad 186 [andra hand, ingen post].

---

## 8. Fria för människa, hämtas för hand

- Braitenberg 1984: Internet Archive, utlåning (inloggning):
  https://archive.org/details/vehiclesexperime00brai . Behövs för not 1
  och 2 (namnen, numreringen 2a–3b, sidan för lagen).
- Walter 1950: https://doi.org/10.1038/scientificamerican0550-42
  (betalvägg; JSTOR/bibliotek).
- Stanley m.fl. 2019: https://doi.org/10.1038/s42256-018-0006-z
  (betalvägg; Nature brukar ha en läslänk för människor).
- Holland 2003: https://doi.org/10.1098/rsta.2003.1260 (stängd enligt
  OpenAlex).
- Naturerecensionen av Braitenbergs bok 1984:
  https://www.nature.com/articles/312573a0 (gav html, ingen pdf).
- MIT Press sida för Vehicles: https://mitpress.mit.edu/9780262521123/vehicles/
  (403 för automatisk klient).
- En träff hos Durham Research Online
  (durham-repository.worktribe.com/OutputFile/1619187) svarade 403; inte
  identifierad och inte prövad vidare.
