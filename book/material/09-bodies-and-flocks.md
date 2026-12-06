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
