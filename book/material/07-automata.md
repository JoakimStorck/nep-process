# 07 Maskiner som gör sig själva — underlag

*Sammanställt 6 december 2026. Underlag, inte sanning. Källorna verifierade
mot webben 6 december 2026; se bib-posternas note-fält.*

Bib-posterna ligger i `book/book-extra.bib` (införda 6 december; kontrollsidan i fältet `verifiedat`, inte i
`references.bib`). Märket **[ej verifierat]** betyder att uppgiften inte har
belagts i det här passet och inte får bära något i kapitlet förrän den är
kontrollerad. Där källans egen text har lästs anges sida eller avsnitt; där
bara den bibliografiska posten är kontrollerad står "(post)".

## Kapitlets bärande fråga

Kan en maskin göra en kopia av sig själv, och vad krävs i så fall? Läsaren
ska förstå von Neumanns svar (en beskrivning som både *tolkas* och
*kopieras*), hur cellautomaten blev den värld där svaret kunde bevisas, hur
Conways Life visade att nästan inga regler räcker för obegränsad rikedom,
och hur Langton gjorde detta till ett forskningsprogram — "artificial life"
— med en hypotes om var i regelrymden det intressanta händer.

---

## 7.1 Von Neumann's automaton

**I allmänhet.**

- **Arbetena i ordning.** John von Neumann började i slutet av 1940-talet på
  en teori för automater som skulle gälla både datorer och levande system.
  Arthur Burks räknar upp fem arbeten: (1) "The General and Logical Theory
  of Automata", läst vid Hixon-symposiet i Pasadena den 20 september 1948
  och tryckt 1951; (2) fem föreläsningar vid University of Illinois i
  december 1949, "Theory and Organization of Complicated Automata"; (3)
  föreläsningar vid Caltech i januari 1952 om tillförlitliga organismer av
  otillförlitliga delar; (4) manuskriptet "The Theory of Automata:
  Construction, Reproduction, Homogeneity", påbörjat hösten 1952 och
  bearbetat i ungefär ett år; (5) *The Computer and the Brain*, skriven
  1955–56, tryckt 1958 (`vonneumann-1966`, Burks förord; datum och ort för
  Hixon-föredraget i bokens bibliografi och s. 53; `vonneumann-1951`).
- **Frågan så som Burks formulerar den:** vilken logisk organisation räcker
  för att en automat ska kunna styra sig själv så att den reproducerar sig?
  Von Neumann ville inte efterbilda cellens kemi utan lyfta ut den logiska
  formen (`burks-1969`, avsnitt 1; citerat i `langton-1984`, s. 135).
- **Den första modellen var kinematisk, inte cellulär.** En automat av
  kopplings- och fördröjningselement, en "muskel", skär- och
  sammanfogningselement och styva balkar (girders) flyter på en sjö full av
  lösa delar, plockar upp dem och sätter ihop dem efter en beskrivning på
  ett band. Bandet självt är en kedja av balkar där en utstickande balk
  betyder ett och ingen balk noll (`burks-1969`, avsnitt 1). Modellen
  beskrivs i den femte Illinoisföreläsningen, och von Neumann tänkte på den
  "at least by 1948" (`vonneumann-1966`, s. 94).
- **Kärnan i lösningen** (femte föreläsningen, `vonneumann-1966`,
  s. 84–86): tre delar och en beskrivning.
  - *A*, en allmän konstruktör: får den en beskrivning φ(X) bygger den X.
  - *B*, en kopierare: gör två exemplar av en beskrivning.
  - *C*, en styrenhet: låter B kopiera beskrivningen, låter A bygga efter
    den ena kopian, binder ihop det byggda med den andra kopian och släpper
    det fritt.
  - Väljer man X = A + B + C får man en maskin (A + B + C) + φ(A + B + C)
    som framställer sig själv med beskrivning och allt.

  Poängen är att beskrivningen används på två sätt: den *tolkas* som
  instruktioner och den *kopieras* otolkad som data. Langton påpekar att
  det är vad molekylär självreproduktion gör, översättning och avskrift
  (`langton-1984`, s. 137). Föreläsningarna hölls 1949, före Watson och
  Cricks dubbelspiral 1953 [årtalet 1953 är allmän kunskap — källa behövs].
- **Mutation och evolution följer med.** Lägg till en godtycklig del D som
  maskinen också bygger. En slumpvis ändring i A, B eller C är oftast
  dödlig; en ändring i beskrivningen av A, B eller C ger en steril
  avkomma; men en ändring i beskrivningen av D ger en avkomma som
  fortplantar sig och bygger D′ i stället för D — "the normal pattern of an
  inheritable mutation" (`vonneumann-1966`, s. 86–87). Von Neumann föreslog
  därför att självreproduktion ska definieras så att den innefattar förmågan
  till ärftliga mutationer; annars räknas växande kristaller dit (s. 86).
- **Komplexitetens tröskel.** I samma föreläsningar: under en viss kritisk
  storlek är syntesen degenerativ (en maskin kan bara bygga enklare
  maskiner), över den kan den bli "explosive", så att automater bygger
  automater som är mer komplexa än de själva (`vonneumann-1966`, femte
  föreläsningen; citatet återgivet i `langton-1990`, s. 35–36).
- **Ulams förslag.** Den kinematiska modellen var svår att göra rigorös:
  rörelsen, avkänningen och sammanfogningen drog in fysik som inte hörde
  till frågan. Stanisław Ulam föreslog under en diskussion om den
  kinematiska modellen att en cellulär ram skulle vara lättare att behandla
  logiskt och matematiskt (`vonneumann-1966`, s. 94; `burks-1969`,
  avsnitt 2). Ulam hade själv skisserat cellulära ramar 1950 (s. 94–95).
- **Den cellulära modellen.** Ett oändligt rutnät av kvadratiska celler.
  Varje cell innehåller samma ändliga automat med **29 tillstånd** och talar
  med de fyra grannar som den delar sida med (`vonneumann-1966`, s. 94;
  `burks-1969`, avsnitt 3). De 29 tillstånden (`burks-1969`, avsnitt 3):
  - 1 vilande ("unexcitable") tillstånd, den tomma cellen;
  - 4 vanliga och 4 särskilda transmissionselement (ett per riktning), vart
    och ett vilande eller exciterat: 16 tillstånd;
  - 1 konfluent element med fyra tillstånd: 4 tillstånd;
  - övergående ("sensitized") tillstånd som används när en tom cell byggs
    om till ett element: 8 stycken (antalet följer av 29 − 1 − 20; Burks
    anger de 20 och totalen).

  En särskild signal kan också riva ett element tillbaka till tomt, så att
  en automat kan både bygga och radera i rutnätet.
- **Manuskriptet blev aldrig klart.** Klara von Neumann uppgav att det
  påbörjades i slutet av september 1952 och att arbetet pågick till mitten
  eller slutet av 1953; därefter gjorde han "little or nothing" med det.
  Två kapitel var färdiga och ett långt tredje ofullständigt
  (`vonneumann-1966`, s. 94). Han beskrev modellerna i Vanuxem-föreläsningarna
  i Princeton 2–5 mars 1953; John Kemeny skrev på dem artikeln "Man Viewed
  as a Machine" i *Scientific American* 1955 (s. 95–96; `kemeny-1955`,
  post). Von Neumann dog 1957 (`taylor-2015`, s. 1). Burks redigerade och
  fullbordade konstruktionen, och boken kom 1966 på University of Illinois
  Press (`vonneumann-1966`, post).
- **Storlek och efterföljare.** Maskinen omfattar tiotusentals celler
  (`tempesti-1995`, avsnitt 2.1). Uppgiften "omkring 200 000 celler", som
  brukar tillskrivas Kemeny, är **[ej verifierad]**. E. F. Codd visade i
  sitt doktorsarbete vid University of Michigan att 8 tillstånd per cell
  räcker för en universell konstruktör (`langton-1984`, s. 136; `codd-1968`,
  post). Så sent som 1984 hade, såvitt känt, varken von Neumanns eller Codds
  maskin körts i en verklig simulering (`langton-1984`, s. 136). En
  implementering av von Neumanns maskin publicerades 1995
  (`pesavento-1995`, post; detaljerna i den **[ej verifierade]**).

**Var nep-process står.** Von Neumann ställde frågan om *logiken* i
fortplantningen och fick till svar skillnaden mellan beskrivning och
byggd kropp. Den skillnaden finns i modellen som arvsmassa och kropp: varje
planta och varje djur bär ett genom som ärvs med mutation och en kropp som
räknas ur det (kapitel 1: "every plant and every animal is an organism of
its own, with a genome, a body and a place"). Men modellen *förutsätter*
fortplantningen; den visar inte hur en maskin kan kopiera sig. Dess fråga
är ekologisk, inte logisk.

**Friheter i framställningen.** Jämförelsen med DNA är Langtons och
senare läsares; von Neumann själv talade om mutationer i allmänna ordalag
(s. 86–87). Skriv inte att han "förutsåg DNA" utan förbehåll.

---

## 7.2 Cellular automata and Conway's Life

**I allmänhet.**

- **Vad en cellautomat är.** Ett rutnät av celler, ett ändligt antal
  tillstånd per cell, och en regel som ger cellens nästa tillstånd ur dess
  eget och grannarnas; alla celler uppdateras samtidigt och med samma regel
  (`burks-1969`, avsnitt 2). Begreppet går tillbaka på Ulam och von Neumann
  i slutet av 1940-talet (`langton-1990`, s. 15–16).
- **Conways mål.** John Horton Conway, matematiker vid Gonville and Caius
  College i Cambridge (`gardner-1970`), sökte regler som var så enkla som
  möjligt men ändå oförutsägbara. Enligt en senare redogörelse ville han ha
  ett universellt system som var "spectacularly simple" jämfört med von
  Neumanns 29 tillstånd, och hans grupp prövade regler i över två år, på
  go-bräden (`thomas-2002`).
- **Reglerna** så som Martin Gardner tryckte dem i oktober 1970
  (`gardner-1970`): varje cell har åtta grannar (fyra längs sidorna, fyra
  diagonalt).
  - *Överlevnad:* en bricka med två eller tre grannar lever vidare.
  - *Död:* en bricka med fyra eller fler grannar dör av trängsel, en med en
    eller ingen granne av ensamhet.
  - *Födelse:* en tom ruta med exakt tre grannar får en bricka i nästa drag.

  Alla födslar och dödsfall sker samtidigt.
- **Spalten.** "The fantastic combinations of John Conway's new solitaire
  game 'life'" stod i Gardners spalt Mathematical Games, *Scientific
  American* 223(4), s. 120–123, oktober 1970 (`gardner-1970`, post och
  transkription). Gardner rådde läsarna att spela med brickor på ett
  schack- eller go-bräde; Conway själv använde ibland en PDP-7 med skärm,
  med program av M. J. T. Guy och S. R. Bourne. Spalten visar *glidaren*
  (fem brickor som förflyttar sig diagonalt) och r-pentominon, som Conway
  hade följt i 460 drag utan att veta hur den slutar.
- **Priset.** Conway förmodade att inget ändligt mönster kan växa utan
  gräns och utlyste 50 dollar till den som före årets slut bevisade eller
  motbevisade det (`gardner-1970`). En grupp vid MIT ledd av R. W. (Bill)
  Gosper fann *glidarkanonen*, ett mönster som skickar ut en ständig ström
  av glidare (`thomas-2002`); Gardner återkom till Life i spalten i februari
  1971 (`gardner-1971`, post — *Sci. Am.* 224(2), s. 112–117). Att priset
  togs i november 1970, att kanonen har perioden 30 och att den visas på
  s. 113 i februarispalten står i LifeWiki och Wikipedia men är
  **[ej verifierat]** mot Gardners text.
- **Universell beräkning.** Med glidare som signaler går det att bygga
  logiska grindar (OCH, ELLER); inom ett par veckor efter kanonen hade både
  Conways grupp och MIT-gruppen visat att Life är universellt
  (`thomas-2002`). Beviset skisseras i kapitel 25, "What is Life?", i
  *Winning Ways for Your Mathematical Plays*, band 2, 1982
  (`berlekamp-1982`; posten kontrollerad mot MathWorld, kapitlet inte
  läst). Paul Rendell publicerade 2002 "Turing Universality of the Game of
  Life" (`rendell-2002`, post).
- **Vad Life visade.** Två tillstånd och tre regler mot von Neumanns 29
  tillstånd — och ändå en värld som i princip kan räkna vad som helst. Det
  är samma lärdom som kapitel 1 kallar emergens, och den nådde en bred
  publik genom en tidskriftsspalt.
- **Wolframs elementära automater.** Stephen Wolfram gick åt andra hållet:
  i stället för en sinnrik regel undersökte han *alla* regler av enklaste
  slag. En elementär cellautomat är en rad celler med två tillstånd där
  regeln bara ser cellen och dess två närmaste grannar; tre celler har
  2³ = 8 lägen, och varje läge ger 0 eller 1, alltså 2⁸ = 256 regler,
  numrerade efter utfallens åttabitarstal (definitionen efter MathWorld,
  som hänvisar till `wolfram-1983` och `wolfram-2002`, s. 23–60; själva
  uppsatsen 1983 kontrollerad som post). 1984 föreslog han fyra klasser av
  beteende (`wolfram-1984`, post; klasserna så som de återges i
  `mitchell-1993`, s. 91–92):
  1. nästan alla starttillstånd går till samma fixa tillstånd;
  2. de går till en fix eller periodisk struktur;
  3. de går till kaotiskt beteende;
  4. somliga starttillstånd ger komplexa, lokala strukturer, ibland
     långlivade.

  Klass 4 är inte strikt definierad, och Wolfram förmodade att dess regler
  klarar universell beräkning (`mitchell-1993`, s. 92). För regel 110
  bevisades det av Matthew Cook, som assistent åt Wolfram under arbetet med
  *A New Kind of Science*; förmodan var Wolframs från 1985 (`cook-2004`,
  sammanfattningen; `wolfram-2002`, post). Regel 30 är standardexemplet på
  en enkel regel med kaotiskt utfall (`wolfram-2002`, s. 871 enligt
  MathWorld).

**Var nep-process står.** Modellens värld är också celler med lokala
regler: en mosaik av sexhörniga celler där vatten och näring rör sig
mellan grannar (kapitel 1; underlaget för kapitel 2, avsnitt 2.2). Men det
är en fysikalisk bokföring med reella tal och bevarandelagar, inte en
automat med ett fåtal tillstånd, och organismerna är individer som rör sig
över cellerna, inte mönster i dem. Släktskapet med Life ligger i
inställningen: inget mönster skrivs in uppifrån, och det som syns i stort
ska följa av det lokala.

---

## 7.3 Langton and life at the edge of chaos

**I allmänhet.**

- **Slingan.** Christopher Langton, då vid Department of Computer and
  Communication Sciences vid University of Michigan — samma institution som
  Burks rapport kom från och där Codd doktorerade — publicerade 1984
  "Self-reproduction in cellular automata" (`langton-1984`, *Physica D* 10:
  135–144). Hans invändning: kravet på universell konstruktion utesluter
  triviala fall, men det utesluter också allt levande, eftersom inget
  naturligt system har visats vara en universell konstruktör, och rimligen
  inte heller de första självkopierande molekylerna (s. 136). Han föreslog
  ett "liberalare" kriterium: kopian ska byggas *aktivt av strukturen
  själv*, och den lagrade informationen ska användas på von Neumanns två
  sätt, tolkad och kopierad (s. 136–137).
- **Hur slingan fungerar.** Den bygger på en komponent i Codds maskin, den
  "periodiska sändaren": en fyrkantig bana omgiven av ett hölje, där en
  följd av signaler cirkulerar. Beskrivningen ligger alltså i en dynamisk
  *slinga* i stället för på ett statiskt *band* (`langton-1984`,
  sammanfattningen). Signalerna skjuter ut en konstruktionsarm som svänger
  vänster tre gånger och sluter sig till en ny slinga, varefter armen dras
  tillbaka (`tempesti-1995`, avsnitt 2.2). Tal: 8 tillstånd per cell, 5
  cellers grannskap, 86 celler i startmönstret (`tempesti-1995`,
  avsnitt 2.2), och efter **151 tidssteg** finns en exakt kopia
  (`langton-1984`, s. 140–141 och fig. 9).
- **Kolonin.** Kopiorna kopierar sig i sin tur. En slinga som är omgiven
  får sina instruktioner raderade och blir tom, "död", så att kolonin växer
  "much like the growth of a coral reef": en fortplantande kant kring en
  kärna av tomma slingor (`langton-1984`, s. 141–143). John Byl förenklade
  slingan 1989 genom att ta bort det inre höljet (`byl-1989`, post;
  `tempesti-1995`, avsnitt 2.2).
- **"Artificial life".** 1986 använde Langton uttrycket i en tidskriftstitel:
  "Studying artificial life with cellular automata" (`langton-1986`,
  *Physica D* 22: 120–149). Tanken: biokemin studerar hur liv uppstår ur
  samspelet mellan livlösa molekyler; cellautomater ger logiska universum
  där man kan pröva om "livets molekylära logik" går att bygga av
  konstgjorda molekyler (sammanfattningen, s. 120). Samma uppsats innehåller
  hans "vants", virtuella myror: en myra går rakt fram, svänger höger på en
  blå cell och färgar den gul, svänger vänster på en gul och färgar den blå
  — två regler som ger en invecklad bana därför att myran hela tiden
  korsar sitt eget spår (avsnitt 11.2). [Att detta är det som i dag kallas
  Langtons myra är allmän kunskap — källa behövs.]
- **Los Alamos, september 1987.** Langton ordnade den första arbetskonferensen
  om artificiellt liv vid Los Alamos National Laboratory i september 1987,
  med Center for Nonlinear Studies, Santa Fe Institute och Apple Computer
  som värdar och omkring 160 deltagare (`langton-1989`, förlagets och
  bibliotekskatalogens beskrivning). Handlingarna kom 1989: *Artificial
  Life: Proceedings of an Interdisciplinary Workshop on the Synthesis and
  Simulation of Living Systems*, Santa Fe Institute Studies in the Sciences
  of Complexity, band VI, Addison-Wesley (`langton-1989`, post). Langtons
  eget inledningskapitel "Artificial Life" (s. 1–47 enligt referenslistan i
  `ray-1991`; en annan källa anger 1–48) är programförklaringen.
  Formuleringen att fältet studerar "life-as-it-could-be" vid sidan av
  "life-as-we-know-it" brukar citeras därifrån: **[ej verifierat]** mot
  kapitlets text. Richard Dawkins talade vid samma konferens (kapitel 8).
- **Lambda.** I "Computation at the edge of chaos" (`langton-1990`,
  *Physica D* 42: 12–37) frågar Langton under vilka villkor ett fysiskt
  system kan bära beräkning, alltså överföra, lagra och ändra information
  (s. 12). Han ordnar cellautomaternas regler efter en parameter λ: välj ett
  tillstånd som "vilande"; λ är andelen utfall i regeltabellen som är något
  *annat* än vila (definitionen efter `mitchell-1993`, s. 93–94).
  Experimenten gjordes med endimensionella automater med 4 tillstånd och 5
  grannar och tvådimensionella med 8 tillstånd och 5 grannar på 64 × 64
  celler (`langton-1990`, avsnitt 3–4).
- **Fasövergången.** När λ ökar från noll passerar det genomsnittliga
  beteendet fix punkt → periodiskt → "komplext" → kaotiskt, alltså Wolframs
  klasser i ordningen 1, 2, 4, 3 (`mitchell-1993`, s. 94). Nära ett kritiskt
  värde blir transienterna allt längre, och där finns långlivade strukturer
  som varken är periodiska eller slumpmässiga. Langton jämför med
  övergången mellan fast och flytande fas och drar slutsatsen att de bästa
  villkoren för information finns "in the vicinity of a phase transition"
  (`langton-1990`, s. 12–13).
- **Livet på kanten.** Uppsatsens näst sista avsnitt gör steget till
  biologin: levande system är exempel på den "beräkning" som kan uppstå nära
  en fasövergång, och evolutionen är den process genom vilken sådana system
  lärt sig hålla sig där, mellan "too much order and too much chaos, the
  Scylla and Charybdis of dynamical systems" (`langton-1990`, s. 35). Han
  knyter uttryckligen an till von Neumanns tröskel och lägger till en övre
  gräns: över en viss "komplexitet" är syntesen också degenerativ
  (s. 35–36).
- **Kritiken.** Norman Packard hade 1988 låtit en genetisk algoritm
  utveckla cellautomater för en beräkningsuppgift och tolkat utfallet så att
  de drogs mot kritiska λ-värden (`packard-1988`, post; så som det återges i
  `mitchell-1993`, s. 89). Melanie Mitchell, Peter Hraber och James
  Crutchfield gjorde om försöket 1993 och fick "quite different results";
  de menade att tolkningen av det ursprungliga försöket inte höll
  (`mitchell-1993`, *Complex Systems* 7: 89–130, sammanfattningen). De
  påpekar också att Langtons medelvärden inte visar någon skarp övergång
  (s. 95). "Kaosets kant" är alltså en hypotes och en bild, inte ett
  fastslaget resultat — och boken bör säga det.

**Var nep-process står.** Av Langtons program har modellen ärvt
*hållningen*: bygg nedifrån, med lokala regler, och se vad som uppstår
("in which ecological structure arises from below without being written in
from above", kapitel 1). Den har inte ärvt *abstraktionen*. Langton ville
studera livet som det kunde vara, i vilket medium som helst; nep-process
frågar om verklighetens mekanismer, med litteraturens tal, räcker för att
ett ekosystem ska bära sig (stommen `07-12-part-II.md`, kapitel 12). Därför
har modellen jordens fysik och statusord på varje del, och därför prövas
den mot fältmätningar och inte mot frågan om något är "levande". Modellen
har heller ingen λ: ingen enskild ratt som ställer världen mellan ordning
och kaos.

---

## Figurer

| id | figur | typ | bredd | underlag | läge |
|---|---|---|---|---|---|
| 7.1 | Von Neumanns schema: A (konstruktör), B (kopierare), C (styrenhet) och beskrivningen φ(A+B+C), med pilar för "tolkas" och "kopieras"; bredvid cellens DNA → protein och DNA → DNA | schema | 2 spalter | `vonneumann-1966`, s. 84–86 | måste ritas; går att rita själv, ingen rättighet |
| 7.2 | De 29 tillstånden som en tavla: tom cell, 8 transmissionselement i två lägen, konfluent element, övergående tillstånd | schema | 1 spalt | `burks-1969`, avsnitt 3 och fig. 15 | går att rita själv efter beskrivningen; Burks figur kräver rättighet om den återges |
| 7.3 | Life: reglerna i tre små rutor, glidarens faser och Gospers glidarkanon | diagram | 1–2 spalter | reglerna i `gardner-1970`; mönstren är matematiska objekt | går att rita själv (räknas med ett litet skript); Gardners originalfigurer kräver rättighet |
| 7.4 | Langtons slinga vid t = 0 och t = 151, och kolonin efter sju generationer | diagram | 2 spalter | `langton-1984`, fig. 9–10; startmönstret finns i siffror i `tempesti-1995`, fig. 2 | går att räkna fram själv om regeltabellen hämtas; originalfigurerna kräver rättighet (Elsevier) |
| 7.5 | Fyra rum–tid-diagram för elementära automater (en per klass; regel 30 för klass 3 och regel 110 för klass 4) och under dem en axel för λ med ordningen 1, 2, 4, 3 | diagram | 2 spalter | reglerna är definierade av sina nummer | går att rita själv med ett kort skript; exempelregler för klass 1 och 2 väljs och kontrolleras mot `wolfram-2002` |

## Ännu inte belagt

- Kemenys uppgift om maskinens storlek (200 000 celler) och detaljerna i
  Pesaventos implementering.
- Underrubriken på Gardners februarispalt 1971, och datum och period för
  Gospers kanon (kontrollera mot spalten själv eller Gardners samlingsvolym).
- Citatet "life-as-it-could-be" och sidorna (1–47 eller 1–48) för Langtons
  inledningskapitel.
- Sidorna för Packard 1988 (Wikipedia anger 293–301).
- Langtons biografi (vägen till Michigan och Los Alamos) står i Levy 1992
  (`levy-1992`), som inte har lästs i det här passet utom utdraget om Ray.

## Källor i kapitlet

Verifierade, i `partII-0708.bib`: `vonneumann-1951`, `vonneumann-1966`,
`burks-1969`, `kemeny-1955`, `codd-1968`, `pesavento-1995`, `taylor-2015`,
`gardner-1970`, `gardner-1971`, `thomas-2002`, `berlekamp-1982`,
`rendell-2002`, `wolfram-1983`, `wolfram-1984`, `wolfram-2002`, `cook-2004`,
`langton-1984`, `langton-1986`, `langton-1989`, `langton-1990`, `byl-1989`,
`tempesti-1995`, `packard-1988`, `mitchell-1993`, `ray-1991` (för en
sidhänvisning).

Lästa i fulltext i passet: `vonneumann-1966` (archive.org), `burks-1969`,
`gardner-1970` (transkription), `langton-1984`, `langton-1986`,
`langton-1990`, `mitchell-1993`, `tempesti-1995`, `thomas-2002`. Övriga är
kontrollerade som bibliografiska poster (Crossref, förlag, katalog).

Vägvisare som inte räknas som belägg: Wikipedia ("Langton's loops",
"Gun (cellular automaton)"), LifeWiki, MathWorld (använd för definitionen
av elementära automater och för posten `berlekamp-1982`).
