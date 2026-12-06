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


---

# Kapitel 7 (Machines That Make Themselves) — källpass 6 december 2026

Kapitlet: `book/chapters/07-automata.tex` (192 rader, läget vid läsningen).
Arbetsfiler: `k07/` (textutdrag i `k07/txt/`, hämtlogg `k07/hamtlogg-k07.tsv`, Crossref-svar i `k07/cr/`, råfiler i `k07/dl/`).
Sidnummer är källans tryckta sidor; där jag räknat om från pdf-sida står pdf-sidan inom parentes.
Inget under projektträdet är ändrat utom fem nya pdf:er i `refs/inkommande/`.

Kapitlet citerar 18 nycklar (uttagna ur .tex-filen): vonneumann-1951, vonneumann-1966, burks-1969,
langton-1984, tempesti-1995, thomas-2002, gardner-1970, gardner-1971, berlekamp-1982, wolfram-1983,
wolfram-1984, cook-2004, wolfram-2002, langton-1986, langton-1989, langton-1990, packard-1988, mitchell-1993.

Läst av mig i fulltext i det här passet: 9 (vonneumann-1966, tempesti-1995, thomas-2002, wolfram-1983,
wolfram-1984, wolfram-2002, cook-2004, langton-1990 [förtrycket], mitchell-1993).
Inte åtkomliga inom reglerna: 9 (se varje källa och avsnitt 8).

---

## 1. Redan citerade källor, ställe för ställe

### vonneumann-1966 — läsnivå: fulltext (på de ställen som anges)
Fil: University of Illinois egen skanning hos Internet Archive
(`https://archive.org/details/theoryofselfrepr00vonn_0`, bidragsgivare University of Illinois Urbana-Champaign,
inte utlåningsspärrad), sparad som `refs/inkommande/vonneumann-1966.pdf` (35 MB, 417 pdf-sidor; tryckt sida = pdf-sida − 24
i huvudtexten). Läst: titelsidan, förordet s. xv–xix, inledningen s. 1 och 19, femte föreläsningen s. 74–87,
del II s. 93–94, 102, 106–108, 130, litteraturlistan s. 301.
Titelsidan: "JOHN VON NEUMANN / edited and completed by Arthur W. Burks / University of Illinois Press / URBANA AND LONDON 1966" — posten stämmer.

- **Rad 19–20** ("In the late 1940s John von Neumann set out to found a theory of automata that would hold for computers and living things alike") — **STÄMMER.** Förordet s. xv: "In the late 1940's John von Neumann began to develop a theory of automata. He envisaged a systematic theory which would be mathematical and logical in form and which would contribute in an essential way to our understanding of natural systems (natural automata) as well as to our understanding of both analog and digital computers (artificial automata)." [läst i fulltext]
- **Rad 20–22** ("He first presented it at a symposium in Pasadena in September 1948") — **STÄMMER i ort och datum, AVVIKER i "first".** S. xv: "(1) 'The General and Logical Theory of Automata.' Read at the Hixon Symposium in September, 1948; published in 1951." Litteraturlistan s. 301: "The paper was read on September 20, 1948." Pasadena: Burks brev till Gödel, s. 53: "Johnny's Hixon Symposium talk at Pasadena in 1948". Men s. 81: "In June of 1948 von Neumann gave three lectures on automata at the Institute for Advanced Study to a small group of friends. He probably did this in preparation for the Hixon Symposium which took place in September of that year." Hixonföredraget var alltså det första *offentliga*, inte det första. [läst i fulltext]
- **Rad 21–22** ("and developed it in five lectures at the University of Illinois in December 1949") — **STÄMMER.** S. xv: "(2) 'Theory and Organization of Complicated Automata.' Five lectures delivered at the University of Illinois in December, 1949. This is Part I of the present volume." [läst i fulltext]
- **Rad 23–26** (Burks fråga; hänvisningen är burks-1969) — burks-1969 har jag inte kunnat läsa om (se nedan). Samma fråga, i Burks egna ord, står i vonneumann-1966, Editor's Introduction s. 19: "What kind of logical organization is sufficient for an automaton to be able to reproduce itself?" Kapitlets ordalydelse ("to control itself in such a way that it reproduces") står *inte* där; den är **EJ PRÖVAD** mot burks-1969. "his editor Arthur Burks" STÄMMER (titelsidan). [läst i fulltext]
- **Rad 26–27** ("Von Neumann did not want to imitate the chemistry of the cell. He wanted its logical form.") — ingen hänvisning. Stöd i von Neumanns egen text, s. 102 (§1.3.1.1): listan över det som ska undvikas "progressed from geometry, to kinematics, to mechanics … it can be continued … to physics, to chemistry, and finally to the analysis of the specific physiological, physico-chemical structures. All these should come in later … but a first investigation might best avoid them all". Han säger alltså *senare*, inte *aldrig*. [läst i fulltext]
- **Rad 29–31** ("His first model was mechanical. An automaton floats on a lake full of loose parts, girders, switches, a muscle, picks them up and joins them according to a description on a tape") — **AVVIKER i "lake"; resten STÄMMER.** Ordet *lake* finns inte i boken (sökt i hela texten). Von Neumanns egna ord, s. 75: "Imagine that there is a practically unlimited supply of these parts floating around in a large container. One can then imagine an automaton functioning in the following manner: It also is floating around in this medium; its essential activity is to pick up parts and put them together". Burks rekonstruktion, s. 82: "The constructing automaton floats on a surface, surrounded by an unlimited supply of parts." Delarna: s. 81 räknar upp åtta slag (stimulus organ, coincidence organ, inhibitory organ, stimuli producer, rigid member = "an insulated girder", fusing organ, cutting organ, muscle); s. 93: "logical (switch) and memory (delay) elements … girders … sensing elements … kinematic (muscle-like) elements … joining (welding) and cutting elements". Bandet: s. 83, "any automaton description could be punched on a piece of tape", och därefter en kedja av stela element (fig. 2). Förbehåll som källan gör: listan på delar kommer ur Burks rekonstruktion av föreläsningarna i juni 1948 "from the notes and memories of the audience" (s. 81), inte ur Illinoisföreläsningarna. Burks namn på modellen är "kinematic model" (s. 82). [läst i fulltext]
- **Rad 31–38** (konstruktör, kopierare, kontroll; `\parencite[pp.~84--86]`) — **STÄMMER.** S. 84: "a universal machine tool A which, when furnished with such a chain φ(X), will take it and gradually consume it, at the same time building up the automaton X from the parts floating around freely in the surrounding milieu"; "an automaton B which has this property: If you provide B with a description of anything, it consumes it and produces two copies of this description." S. 85: "The control C will first cause B to make two copies of φ(X). The control C will next cause A to construct X at the price of destroying one copy of φ(X). Finally, the control C will tie X and the remaining copy of φ(X) together and cut them loose from the complex (A + B + C)." … "Now choose the aggregate (A + B + C) for X. … Hence auto-reproduction has taken place." Orden *constructor*, *copier*, *controller* är kapitlets; källan säger "general constructive automaton A", "general copying automaton B", "control automaton C" (s. 85–86). Kopieraren gör *två* kopior, varav konstruktören förbrukar den ena. [läst i fulltext]
- **Rad 40–42** (beskrivningen används på två sätt, tolkad och kopierad) — ingen egen hänvisning; **STÄMMER i sak** (A bygger ur beskrivningen, B kopierar den, s. 84–85). Orden "interpreted/uninterpreted" står inte hos von Neumann; de är langton-1984 (ej prövad). [läst i fulltext]
- **Rad 46–52** (mutationerna; citatet; `\parencite[pp.~86--87]`) — **STÄMMER, citatet ordagrant.** S. 86: "If an element is changed at random in one of the automata A, B, or C, the system will usually not completely reproduce itself. … Such a mutation is lethal. If there is a change in the description φ(A + B + C + D), the system will produce, not itself, but a modification of itself. … If the change is in A, B, or C, the next generation will be sterile. If the change occurs in D, the system with the mutation is exactly like the original system, except that D has been replaced by D′. This system can reproduce itself, but its by-product will be" (s. 87) "D′ rather than D. This is the normal pattern of an inheritable mutation." D är i källan en *biprodukt* som automaten bygger vid sidan av sig själv ("it creates byproducts in addition to reproducing itself", s. 86), inte "some further part" av maskinen. [läst i fulltext]
- **Rad 58–60** ("The mechanical model was hard to make rigorous, since motion and sensing drew in physics that did not belong to the question") — ingen hänvisning; **STÄMMER i huvudsak, men skälet är skärpt.** Det källan säger: Ulam menade att ett cellramverk "would be more amenable to logical and mathematical treatment than the framework of the kinematic model" (s. 94), och von Neumann själv (s. 102) att en första undersökning bör undvika "geometrical, kinematical, or mechanical complications". Den kinematiska modellen *bortsåg* redan från kraft och energi (s. 82, 93). Att "physics … did not belong to the question" står inte; von Neumann säger att den ska komma in senare. [läst i fulltext]
- **Rad 60–63** ("The mathematician Stanisław Ulam suggested a cellular framework instead \parencite[p.~94]: an endless grid of squares, each containing the same simple automaton and speaking only to the four neighbours it shares a side with") — **STÄMMER, med två förbehåll.** S. 94: "Von Neumann's second model of self-reproduction is his cellular model. It was stimulated by S. M. Ulam, who suggested during a discussion of the kinematic model that a cellular framework would be more amenable to logical and mathematical treatment … Von Neumann chose, for detailed development, an infinite array of square cells. Each cell contains the same 29-state finite automaton. Each cell communicates directly with its four contiguous neighbors with a delay of at least 1 unit of time." (1) Källan skriver "S. M. Ulam" och "Stan Ulam" (s. xix); "Stanisław" och "mathematician" står inte i boken ("the mathematician Stan Ulam" står i tempesti-1995 s. 1). (2) Uppgiften vilar på Burks: "Of necessity, much of what we say here is based on personal communications from people with whom von Neumann discussed his models" (s. 93); i von Neumanns eget manus saknas hänvisningen ("Von Neumann was going to refer to S. Ulam here", not 17, s. 102). Fotnot 5, s. 94: "In his 'Random Processes and Transformations,' presented in 1950, Ulam described a cellular framework briefly and stated that it had been considered by von Neumann and him." [läst i fulltext]
- **Rad 63–66** (29 tillstånd; hänvisningen är burks-1969) — **STÄMMER mot vonneumann-1966**, som kan bära stället. S. 107: "The 29 states each cell is capable of assuming fall into three categories: unexcitable (1), excitable (20), and sensitized (8). … There are 4 confluent states … 8 ordinary transmission states … and 8 special transmission states … The sensitized states are transient in nature, each lasting exactly 1 moment of time." Kapitlets uppräkning (tomt, signalförande element med riktning, övergångstillstånd) hoppar över de fyra *confluent states*. [läst i fulltext]
- **Rad 66–68** ("In this world he designed a pattern … that builds a copy of itself") — **AVVIKER i "designed".** S. 94: "Von Neumann never completed the design of his cellular self-reproducing automaton; I indicate how to do this in Chapter 5 below." Kapitlet säger själv två rader längre ner att han inte blev färdig. [läst i fulltext]
- **Rad 68–69** ("He began the manuscript in the autumn of 1952, worked on it for about a year and never finished it") — **STÄMMER.** S. xv: "Von Neumann started this manuscript in the fall of 1952 and continued working on it for about a year." S. 94, Klara von Neumanns brev: "started by him in late September 1952 and … he continued working on it until sometime in mid late 1953"; "The manuscript as left by von Neumann had two completed chapters and a long but incomplete third chapter." [läst i fulltext]
- **Rad 69–71** ("He died in 1957; Burks completed the construction and published it in 1966") — **STÄMMER.** S. 1: "died in Washington, D.C., February 8, 1957"; titelsidan "edited and completed by Arthur W. Burks … 1966"; förordet daterat "Ann Arbor, 1965" (s. xix). [läst i fulltext]
- **Rad 121** ("where Burks worked", om University of Michigan) — stöds indirekt: förordet undertecknat "Arthur W. Burks, Ann Arbor, 1965" (s. xix) och litteraturlistan hänvisar till University of Michigan-rapporter (s. 300). [läst i fulltext]

### vonneumann-1951 — post (oförändrad)
Internet Archives två exemplar av *Cerebral Mechanisms in Behavior* är utlåningsspärrade ("access-restricted-item: true"); inte hämtad.
- **Rad 20–23** — belagd i andra hand genom vonneumann-1966 (s. xv och s. 301: "Pp. 1-41 in Cerebral Mechanisms in Behavior — The Hixon Symposium, edited by L. A. Jeffress. New York: John Wiley, 1951. Collected Works 5.288-328. The paper was read on September 20, 1948."). Sidor, förlag, år och redaktörens initialer stämmer med posten; förnamnet "Lloyd" är fortfarande obelagt. [andra hand]

### burks-1969 — fulltext enligt kallor.tsv, INTE omläst av mig
DTIC (`apps.dtic.mil/sti/pdfs/AD0688840.pdf`) svarade 403; ingen annan värd prövad. Postens tidigare läsning skedde på en kurssida (fab.cba.mit.edu), som det här passets regler inte tillåter.
- **Rad 23–26** — **EJ PRÖVAD** i ordalydelsen; frågan i sak belagd i vonneumann-1966 s. 19 (ovan).
- **Rad 63–66** — **EJ PRÖVAD** mot burks-1969; belagd i vonneumann-1966 s. 107 (ovan).

### langton-1984 — fulltext enligt kallor.tsv, INTE omläst av mig
University of Michigans arkiv Deep Blue (`deepblue.lib.umich.edu/handle/2027.42/24968`) svarade 403; ingen annan värd prövad. Postens tidigare läsning skedde i en kurskatalog (york.ac.uk/~gt512/BIC/).
- **Rad 42–44** (Langtons anmärkning om translation och transkription, s. 137) — **EJ PRÖVAD.**
- **Rad 71–72** ("As late as 1984 the machine had, as far as anyone knew, never actually been run", s. 136) — **EJ PRÖVAD.** Stöd av samma slag elva år senare i tempesti-1995 s. 2 (författarens sidnumrering): "while parts of the machine have been successfully simulated, the task of simulating the whole automaton remains virtually impossible given current technology". [andra källa läst i fulltext]
- **Rad 121–125** (Langton vid University of Michigan; invändningen mot universell konstruktion; kristallen; "no natural system has been shown to be a universal constructor", s. 136) — **EJ PRÖVAD.** I sak stöds huvuddraget av tempesti-1995 s. 1: "By dropping the requirements of computational and constructional universality, Langton created an automaton capable of non-trivial self-replication, that is an automaton where the replication is actively directed by the automaton itself, rather than being a mere consequence of the transition rules." Kristallexemplet står hos von Neumann själv (vonneumann-1966 s. 86: "certain organizations, such as growing crystals, are self-reproductive by any naive definition"). Langtons hemvist har jag inte kunnat belägga i något läst.
- **Rad 125–135** (det friare kriteriet; slingan; korallrevet) — **EJ PRÖVAD** mot langton-1984; talen prövade mot tempesti-1995 (nedan). "much like a coral reef" och "a loop that is hemmed in goes blank" är inte belagda i något jag läst (Tempesti säger att slingan till slut "die[s] by losing the information within the loop").

### tempesti-1995 — fulltext
Fil: författarens egen sida (`https://www-users.york.ac.uk/~gt512/BIC/tempesti95.pdf`), sparad som `refs/inkommande/tempesti-1995.pdf` (10 sidor, författarens sidnumrering 1–10; tryckt 555–563). Läst s. 1–3.
- **Rad 66–68** ("a pattern of tens of thousands of cells") — **STÄMMER.** S. 2: "The automaton developed by von Neumann used tens of thousands of 29-state cells and a 5-cell neighborhood (the cell itself plus its four cardinal neighbors)." Tempesti ger ingen källa för talet. [läst i fulltext]
- **Rad 127–132** ("A square path enclosed in a sheath carries a circulating sequence of signals; the signals push out an arm that turns left three times and closes into a new loop. It needs eight states per cell and 86 cells, and after 151 steps there is an exact copy") — **STÄMMER.** S. 2: "essentially a square loop, with internal and external sheaths, where the data necessary for the construction of a duplicate loop circulate counterclockwise. Duplication is achieved by extending a constructing arm which will be forced to turn 90 degrees to the left at regular intervals … After three such turns the arm will have folded upon itself." … "Langton's loop uses 8 states for each of the 86 non-quiescent cells making up its initial configuration, a 5-cell neighborhood, and a few hundred transition rules". Talet 151 står bara i figur 2 ("TIME = 151", sista rutan); att kopian då är *exakt* säger inte Tempesti i ord. [läst i fulltext]
- Fel i posten: Tempestis egen sidhuvudrad anger "Lecture Notes in Artificial Intelligence 929" och "Proc. 3rd European Conf. on Artificial Life, Granada, Spain, June 4-6, 1995"; posten har `series = {Lecture Notes in Computer Science}`. (LNAI är en underserie; bandnumret 929 är detsamma.)

### thomas-2002 — fulltext (höjd från post)
Text: utgivarens sida `https://plus.maths.org/content/games-life-and-game-life` (Plus Magazine, University of Cambridge), läst 2026-12-06, sparad som text i `k07/txt/thomas-2002.txt`. Sidan anger "Rachel Thomas / 1 May, 2002" och "For this article Rachel interviewed mathematician John Conway." Inga sidnummer.
- **Rad 78–80** ("John Horton Conway, a mathematician at Cambridge, went looking for rules that were as simple as possible and yet unpredictable") — **AVVIKER i målet; personuppgifterna delvis obelagda.** Thomas: "Conway's original aim was entirely mathematical - he was trying to find a so-called universal system, that is, a system capable of carrying out arbitrary computations"; "Conway's aim was to find a 'spectacularly simple' universal system." Målet var alltså *universalitet*, inte oförutsägbarhet. "Horton" står inte; "mathematician" står; Cambridge nämns bara i förbigående ("the mathematics department at Cambridge", om Go-mästaren) — att Conway *var* i Cambridge när Life kom till sägs inte uttryckligen. [läst i fulltext]
- **Rad 80–81** ("His group tried rules for more than two years, on Go boards") — **STÄMMER om Go-brädena, AVVIKER lätt i tiden.** "Conway's research group used Go boards to develop Life"; "Over two years of tea and coffee breaks Conway and a group of graduate students and colleagues experimented with the life and death rules." "Over two years" läses närmast "under två år", inte "mer än två år". [läst i fulltext]
- **Rad 94–96** ("Conway conjectured that no finite pattern could grow without limit, and offered fifty dollars to whoever proved or disproved it before the end of the year") — **STÄMMER om beloppet; resten GÅR INTE ATT FINNA här.** Thomas: "a prize of $50 was offered for a configuration whose population tended towards infinity." Förmodan och tidsgränsen står inte hos Thomas (de hör till gardner-1970, ej prövad). Thomas ger dessutom ett annat skäl än en förmodan: glidkanonen var det som saknades i universalitetsbeviset — "the one thing still missing was an initial source of gliders … 'I sort of advertised for it', says Conway." [läst i fulltext]
- **Rad 96–98** ("A group at the Massachusetts Institute of Technology led by Bill Gosper found the glider gun") — **STÄMMER; "Bill" obelagt.** "very quickly a glider gun was discovered by a group at MIT led by R.W. Gosper." "an endless stream of gliders" står inte i ord; Thomas kallar den "an initial source of gliders". [läst i fulltext]
- **Rad 99–101** ("With gliders as signals one can build logical gates, and within weeks both groups had shown that Life can in principle compute anything a computer can") — **STÄMMER, med omkastad ordning.** "In a matter of weeks the group had built nearly all the necessary configurations for arbitrary computations: AND gates, OR gates, and so on" (det var *före* kanonen); "Within two weeks of the discovery of the glider gun, both Conway's group and the group at MIT showed that the system was universal". [läst i fulltext]
- **Rad 101–103** ("against von Neumann's twenty-nine") — stöds också av Thomas: "Von Neumann's system was incredibly complicated - requiring 29 states". Thomas lägger till ett förbehåll kapitlet kan ha nytta av: von Neumanns system var på ett sätt enklare, fyra grannar mot Lifes åtta ("In one way von Neumann's system was simpler …"). [läst i fulltext]

### gardner-1970 — post (oförändrad)
Scientific American är stängd; inte hämtad. Postens tidigare läsning skedde i en avskrift hos ibiblio, inte hos utgivaren.
- **Rad 83–92** (reglerna, brädet med brickor, glidaren, femcellsmönstret följt i 460 drag) — **EJ PRÖVAD.** Det enda jag kan belägga i något läst är att kolumnen fanns och när: Thomas ("He wrote to Martin Gardner suggesting Life for his Mathematical Games column in the Scientific American") och Crossref-posten (okt. 1970, 223(4), 120–123, enligt bib-posten).
- **Rad 94–96** (förmodan, femtio dollar, "before the end of the year") — **EJ PRÖVAD** (beloppet belagt hos Thomas, ovan).

### gardner-1971 — post (oförändrad)
- **Rad 96–98** — **EJ PRÖVAD.** Stängd källa.

### berlekamp-1982 — post (oförändrad)
- **Rad 99–101** — **EJ PRÖVAD.** Boken inte fritt tillgänglig. Mitchell m.fl. 1993 s. 93 hänvisar till samma verk för konstruktionen: "Conway's Game of Life [1] is such a CA; one construction for universal computation in the Game of Life is given in [1]." [andra hand]

### wolfram-1983 — fulltext (höjd från post), på det ställe som anges
Fil: författarens egen sida (`https://content.wolfram.com/sw-publications/2020/08/statistical-mechanics-cellular-automata.pdf`), sparad som `refs/inkommande/wolfram-1983.pdf`. Det är omtrycket i *Cellular Automata and Complexity* (sidorna 3–; "Originally published in Reviews of Modern Physics, volume 55, pages 601-644 (July 1983)"), så sidnumren nedan är omtryckets, inte tidskriftens. Läst: sammanfattningen och avsnitt 2.
- **Rad 108–111** ("he examined *all* rules of the simplest kind: a row of cells with two states, where the rule sees only a cell and its two nearest neighbours. There are 256 of them") — **STÄMMER om 256; "all" kräver förbehåll.** Avsnitt 2 (omtryckets s. 8): "Since any eight-digit binary number specifies a cellular automaton, there are 2^8 = 256 possible distinct cellular automaton rules in one dimension with a three-site neighborhood. Two inessential restrictions will usually be imposed on these rules. … These restrictions leave 32 possible 'legal' cellular automaton rules". Den närmare analysen i 1983 års artikel gäller alltså de 32 "legala" reglerna. Sammanfattningen kallar dem "'elementary' cellular automata". [läst i fulltext]

### wolfram-1984 — fulltext (höjd från post)
Fil: författarens egen sida (`https://content.wolfram.com/sw-publications/2020/07/universality-complexity-cellular-automata.pdf`), skanning av tidskriftsartikeln (Physica 10D (1984) 1–35), sparad som `refs/inkommande/wolfram-1984.pdf`. Läst: s. 1–2, 5, 30–31.
- **Rad 111–115** ("In 1984 he proposed that their behaviour falls into four classes: …") — **AVVIKER i "their".** De fyra klasserna och deras beskrivning STÄMMER, s. 5: "1) Evolution leads to a homogeneous state … 2) Evolution leads to a set of separated simple stable or periodic structures … 3) Evolution leads to a chaotic pattern … 4) Evolution leads to complex localized structures, sometimes long-lived". Men klasserna ställdes inte upp för de 256 enklaste reglerna. De bygger på större regelrum (totalistiska regler med k = 2, r = 2 m.fl.), och om de enklaste säger samma sida: "Patterns generated by all possible k = 2, r = 1 cellular automata were given in ref. 1, and are found to lie in classes 1, 2 and 3." Sammanfattningen (s. 1): "Evidence is presented that all one-dimensional cellular automata fall into four distinct universality classes." Året 1984 STÄMMER. [läst i fulltext]
- **Rad 115–116** ("He conjectured that rules of the fourth class can compute anything") — **STÄMMER.** S. 1: "The fourth class is probably capable of universal computation"; s. 2: "Cellular automata of the fourth class … are conjectured to be capable of universal computation, so that their evolution may implement any finite algorithm." [läst i fulltext]
- **Rad 116–117** ("and for one of them, rule 110, this was later proved") — **AVVIKER mot 1984 års text; se cook-2004.** S. 31: "k = 2, r = 1 cellular automata are too simple to support universal computation". Regel 110 är just en k = 2, r = 1-regel; 1984 räknade Wolfram den alltså inte till fjärde klassen och höll den för för enkel. Det som bevisades var en *senare* förmodan (1985). [läst i fulltext]

### cook-2004 — fulltext (höjd från sammanfattning), på de ställen som anges
Fil: `refs/inkommande/cook-2004.pdf` (fanns). Läst: s. 1–2 och noterna s. 37–40.
- **Rad 116–117** — **STÄMMER om beviset; årtalet för förmodan är 1985, inte 1984.** S. 1: "The purpose of this paper is to prove a conjecture made by Stephen Wolfram in 1985, that an elementary one dimensional cellular automaton known as 'Rule 110' is capable of universal computation. I developed this proof of his conjecture while assisting Stephen Wolfram on research for A New Kind of Science". Not [14], s. 40: "Stephen Wolfram suggested that 'class 4' cellular automata might be capable of universal computation in Universality and Complexity in Cellular Automata, in Physica D, volume 10, 1984"; not [15]: "Stephen Wolfram notes that some simple cellular automata are 'class 4', but does not yet notice any as simple as (k = 2, r = 1), in Undecidability and Intractibility in Theoretical Physics … 1985". [läst i fulltext]

### wolfram-2002 — fulltext (höjd från post), på de sidor som anges
Text: utgivarens fria nätutgåva `https://www.wolframscience.com/nks/` (sidorna 235, 675, 678, 691–692 och noten "History [of universality in 1D cellular automata]", s. 1115), läst 2026-12-06, sparad som text i `k07/txt/nks-*.txt`.
- **Rad 111–115** — s. 235: "I originally discovered these four classes of behavior some nineteen years ago by looking at thousands of pictures" (2002 − 19 = 1983; publiceringen 1984 stämmer med wolfram-1984). [läst i fulltext; subtraktionen egen räkning]
- **Rad 115–117** — **STÄMMER.** S. 678: "in the case of rule 110 it took several years of work to develop the necessary ideas and tools. But finally it has turned out to be possible to show that the rule 110 cellular automaton is in fact universal." S. 692 (bildtext): "I strongly suspect that all class 4 rules, like rule 110, will turn out to be universal." Noten s. 1115: "Following my ideas about class 4 cellular automata I had come by 1985 to suspect that rule 110 must be universal. … I asked a young assistant of mine named Matthew Cook to investigate them. … Using this he was then in 1994 successfully able to find the main elements of the proof. Many details were filled in over the next year, some mistakes were corrected in 1998, and the specific version in the note below was constructed in 2001." [läst i fulltext]
- Postens verifiedat säger att sidhänvisningarna är MathWorlds; sidorna ovan är nu lästa hos utgivaren.

### langton-1986 — fulltext enligt kallor.tsv, INTE omläst av mig
Deep Blue (`deepblue.lib.umich.edu/handle/2027.42/26022`) svarade 403; ingen annan värd prövad.
- **Rad 140–144** (titeln; biokemin och de "konstgjorda molekylerna") — **titeln och året STÄMMER i andra hand** (langton-1990, förtryckets litteraturlista [19]: "C.G. Langton. Studying artificial life with cellular automata. Physica D, 22:120-149, 1986"; bib-postens Crossref-uppgift). Innehållsreferatet på rad 141–144 är **EJ PRÖVAT**. [andra hand]

### langton-1989 — post (oförändrad)
Boken är inte fritt tillgänglig. Utgivarens nuvarande sida (Routledge, `https://www.routledge.com/…/9780367152772`, läst 2026-12-06, text i `k07/txt/langton-1989-routledge.txt`) säger bara: "This book is an outcome of workshop on Artificial Life held at the Los Alamos National Laboratory in 1987", "Copyright 1989", "700 Pages".
- **Rad 144–147** ("In September 1987 he organised the first workshop on artificial life, at Los Alamos, with some 160 participants; its proceedings appeared two years later") — Los Alamos och 1987 **STÄMMER** (utgivarens sida); september står i bokens titel ("Held September, 1987", enligt posten); utgivningsåret 1989 **STÄMMER**. **"the first", "he organised" och "some 160 participants" GÅR INTE ATT FINNA** i något jag läst; bib-posten anger själv att talet kom "via search results". [utgivarens sida läst; resten bara bibliografiskt belagt]

### langton-1990 — fulltext, MEN filen är förtrycket
Fil: `refs/inkommande/langton-1990.pdf` (fanns). Det är **inte** Physica D-artikeln utan Los Alamos-rapporten LA-UR-90-379 ("SUBMITTED TO: Physica D", daterad "January 25, 1990", 77 pdf-sidor, förtryckets sida = pdf-sida − 2), samma fil som OSTI lämnar ut (`https://www.osti.gov/servlets/purl/7264125`, prövat 2026-12-06). Postens verifiedat säger "full text read at zenodo". Ordalydelser och sidor nedan gäller förtrycket; den tryckta artikeln (s. 12–37) kan avvika.
- **Rad 149** ("His best-known idea came in 1990") — **AVVIKER i årtalet för idén; "best-known" obelagt.** Förtrycket s. 6: delrummet är "characterized by the parameter λ [19,18]", och s. 31: "In my initial investigations with the λ parameter [19], I suggested that Wolfram's Class IV CA's constituted a transition between Class II and Class III, that is, between periodic and chaotic dynamics." [19] är 1986 års artikel. Parametern och tanken om övergången fanns alltså 1986; 1990 är den utförda framställningen. [läst i fulltext]
- **Rad 149–151** ("Under what conditions can a physical system support computation, that is, transmit, store and modify information?") — **STÄMMER.** S. 2: "Under what conditions will physical systems support the basic operations of information transmission, storage, and modification constituting the capacity to support computation?" [läst i fulltext]
- **Rad 151–153** (en enda parameter, "roughly the share of a rule's outcomes that are something other than rest") — **STÄMMER.** S. 6: "We pick an arbitrary state s … and call it the quiescent state s_q. Let there be n transitions to this special quiescent state in a transition function Δ. Let the remaining K^N − n transitions in Δ be filled by picking randomly and uniformly over the other K − 1 states". Mitchell m.fl. s. 94: "The λ of a given CA rule is the fraction of nonquiescent output states in the rule table." [läst i fulltext]
- **Rad 153–156** (fast → periodiskt → komplext → kaotiskt; transienterna växer nära ett kritiskt värde) — **STÄMMER.** Förtrycket s. 13–14 (λ ≈ 0,35: "Transient length has grown significantly"; λ ≈ 0,45: "Transient length has increased to almost 1,000 time steps"; därefter "the previous trend of transient length increasing with increasing λ is reversed"). Mitchell m.fl. s. 94 sammanfattar: "fixed point ⇒ periodic ⇒ 'complex' ⇒ chaotic"; "As λ reached a 'critical value' λc, rules tended to have longer and longer transient phases. Additionally, the behavior in this regime exhibited long-lived, 'complex' patterns — nonperiodic, but nonrandom." [läst i fulltext]
- **Rad 156–157** ("He compared it to the transition between solid and fluid") — **STÄMMER.** S. 3: "a phase-transition between highly-ordered and highly-disordered dynamics, analogous to the phase transition between the solid and fluid states of matter." [läst i fulltext]
- **Rad 157–160** ("living systems are examples of the computation that can arise near such a transition, and evolution has taught them to stay there, between 'too much order and too much chaos'") — **STÄMMER, citatet ordagrant i förtrycket.** S. 33: "The point of view advocated here would suggest that we ourselves are examples of the kind of 'computation' that can emerge in the vicinity of a phase-transition given enough time. … the early extended transient systems that were the precursors of life as we now know it had to gain control over their own dynamical state. They had to learn to maintain themselves on these extended transients in the face of fluctuating environmental parameters, and to steer a delicate course between too much order and too much chaos, the Scylla and Charybdis of dynamical systems. … Evolution has been the process by which such systems have managed to gain local control over more and more of the environmental variables". Citatet behöver jämföras med den tryckta artikeln innan det får en sida. [läst i fulltext, förtrycket]
- **Rad 168–169** ("a hypothesis and an image, not an established result") — Langton säger det själv, förtrycket s. 30: "this interpretation, although strongly supported by evidence, is only a conjecture at this point; many details remain to be worked out"; s. 3 kallar han det "the following hypothesis". Uttrycket "edge of chaos" står i titeln och på s. 34: "we can locate computation within the spectrum of dynamical behaviors at a phase-transition here at the 'edge of chaos'". [läst i fulltext]
- **Rad 163–165** (Packards försök) — förtrycket s. 31: "Packard has also performed an interesting series of experiments in which he 'adapts' CA rules by selecting for certain behaviors [23]. He finds an initially random population of rules will drift towards the phase-transition region." [läst i fulltext]

### packard-1988 — post (oförändrad)
Inte fritt tillgänglig; inte hämtad. Crossref svarade 429 på sidfrågan; sidorna fortfarande obelagda.
- **Rad 163–165** — **STÄMMER i andra hand** genom mitchell-1993 s. 89 och langton-1990 (ovan). Originalet inte läst. Förnamnet "Norman" står i langton-1990 (förtrycket s. 31: "Norman Packard and Wentian Li"). [andra hand]

### mitchell-1993 — fulltext
Fil: tidskriftens egen (Complex Systems, `https://content.wolfram.com/sites/13/2018/02/07-2-1.pdf`), sparad som `refs/inkommande/mitchell-1993.pdf` (skanning, 43 sidor; tryckt sida = pdf-sida + 88). Läst s. 89–95.
- **Rad 163–165** ("Norman Packard had reported that cellular automata evolved for a computational task were drawn towards the critical values") — **STÄMMER.** S. 89: Packard "interpreted the results of his experiment as giving evidence for two hypotheses: (1) CA rules that are able to perform complex computations are most likely to be found near 'critical' λ values … (2) When CA rules are evolved to perform a complex computation, evolution will tend to select rules with λ values close to the critical values." [läst i fulltext]
- **Rad 165–167** ("Melanie Mitchell, Peter Hraber and James Crutchfield repeated the experiment in 1993 and got, as they wrote, quite different results") — **STÄMMER; "repeated" är något starkare än källan.** S. 89: "We present results from an experiment similar to one performed by Packard … Our experiment produced quite different results, and we suggest that the interpretation of the original results is not correct." Namnen: "Melanie Mitchell, Peter T. Hraber … James P. Crutchfield". [läst i fulltext]
- **Rad 167–168** ("they noted, too, that Langton's averages show no sharp transition") — **STÄMMER, med ett förbehåll som källan själv gör.** S. 95: "Langton's Monte Carlo samples showed that there was some correlation between the statistics and λ. But the averaged statistics did not reveal a sharp transition in average behavior, a basic property of a phase transition in which macroscopic highly averaged quantities do make marked changes. We note that Wootters and Langton [33] gave evidence that the transition region narrows in the limit of an increasing number of states." [läst i fulltext]
- **Rad 115–116** (Wolframs förmodan) — Mitchell m.fl. s. 93 har ett omdöme som bär kapitlets försiktighet: "Wolfram speculated that all Class 4 rules have the capacity for universal computation [31]; however, given the informality of the definition of Class 4 … this hypothesis is impossible to verify." [läst i fulltext]

---

## 2. Löpande underlag ur nya källor och ur nyläst text

### Von Neumann och genen (löser rad 45–46)
- Jämförelsen med genen är von Neumanns egen. Femte föreläsningens innehållsrad (december 1949): "Self-reproduction combined with synthesis of other automata: The enzymatic function. Comparison with the known major traits of genetic and mutation mechanisms." (vonneumann-1966 s. 74) [läst i fulltext]
- I manuset 1952–53, §1.7.4.1 "E_F and the gene-function", s. 130: "Another physiological analog worth pointing out is the similarity of the behavior of automata of the E_F type with the typical gene function. Indeed, E_F reproduces itself and also produces a prescribed F. The gene reproduces itself and also produces — or stimulates the production of — certain specific enzymes." [läst i fulltext]
- Varken von Neumann eller Burks nämner DNA, nukleinsyra, Watson eller Crick någonstans i boken (sökt i hela texten). [läst i fulltext]
- Watson & Crick, "Molecular Structure of Nucleic Acids: A Structure for Deoxyribose Nucleic Acid", Nature 171(4356):737–738, 25 april 1953 (Crossref). [bara bibliografiskt belagd]
- Från föreläsningarna i december 1949 till 25 april 1953 är det tre år och fyra månader, inte fyra år; från Hixonföredraget 20 september 1948 är det fyra år och sju månader. [egen räkning]

### Ulams andel
- Ulam beskrev själv ett cellramverk 1950 och sade att han och von Neumann hade övervägt det (vonneumann-1966 s. 94, fotnot 5, om "Random Processes and Transformations"; litteraturlistan anger Proceedings of the International Congress of Mathematicians, 1950, vol. II, s. 264–275). [andra hand]
- Burks jämför med Ulams senare arbeten om figurers tillväxt i cellautomater med enkla regler ("On Some Mathematical Problems Connected with Patterns of Growth of Figures", "Electronic Computers and Scientific Research"), s. 94–95. [andra hand]

### Wolframs klasser och regel 110
- 1984 fann Wolfram de 256 enklaste reglerna i klasserna 1–3 och höll dem för för enkla för universell beräkning (wolfram-1984 s. 5, 31). [läst i fulltext]
- 1985 hade han kommit att misstänka att regel 110 är universell (wolfram-2002 s. 1115; cook-2004 s. 1). [läst i fulltext]
- Matthew Cook, då hans assistent, fann huvuddragen av beviset 1994; fel rättades 1998; beviset trycktes 2004 (wolfram-2002 s. 1115; cook-2004 s. 1). [läst i fulltext]

### Kantens föregångare och kritik
- Uttrycket "edge of chaos" står i en titel hos Packard 1988, två år före Langtons artikel (langton-1990, förtryckets litteraturlista [23]; mitchell-1993 litteraturlista [24]). [andra hand]
- Wootters & Langton 1990, "Is there a sharp phase transition for deterministic cellular automata?", Physica D 45:95–104: enligt Mitchell m.fl. s. 95 "evidence that the transition region narrows in the limit of an increasing number of states". [andra hand; posten Crossref-belagd]

### Förslagen i uppdraget som inte togs med
Ermentrout & Edelstein-Keshet 1993, Hogeweg 1988, Toffoli & Margolus 1987, Ulam 1962, Burks 1970: kapitlet säger ingenting om cellautomater som biologisk eller ekologisk modell (utanför modellrutan, som inte prövas) och ingenting om cellautomatmaskiner, så de bär inget påstående i texten. Inte hämtade, inga poster.

---

## 3. Nycklar, läsnivå, sparad pdf

| nyckel | läsnivå nu | sparad fil |
|---|---|---|
| vonneumann-1951 | post (andra hand via vonneumann-1966) | — |
| vonneumann-1966 | fulltext | `refs/inkommande/vonneumann-1966.pdf` (ny) |
| burks-1969 | fulltext enligt kallor.tsv; ej omläst (DTIC 403) | — |
| langton-1984 | fulltext enligt kallor.tsv; ej omläst (Deep Blue 403) | — |
| tempesti-1995 | fulltext | `refs/inkommande/tempesti-1995.pdf` (ny) |
| thomas-2002 | fulltext (höjd från post) | webbtext, `k07/txt/thomas-2002.txt` |
| gardner-1970 | post | — |
| gardner-1971 | post | — |
| berlekamp-1982 | post | — |
| wolfram-1983 | fulltext, avsnitt 2 (höjd från post) | `refs/inkommande/wolfram-1983.pdf` (ny; omtrycket) |
| wolfram-1984 | fulltext (höjd från post) | `refs/inkommande/wolfram-1984.pdf` (ny) |
| cook-2004 | fulltext, s. 1–2, 37–40 (höjd från sammanfattning) | `refs/inkommande/cook-2004.pdf` (fanns) |
| wolfram-2002 | fulltext, s. 235, 675, 678, 691–692, 1115 (höjd från post) | webbtext, `k07/txt/nks-*.txt` |
| langton-1986 | fulltext enligt kallor.tsv; ej omläst (Deep Blue 403) | — |
| langton-1989 | post | — |
| langton-1990 | fulltext (förtrycket LA-UR-90-379) | `refs/inkommande/langton-1990.pdf` (fanns) |
| packard-1988 | post | — |
| mitchell-1993 | fulltext | `refs/inkommande/mitchell-1993.pdf` (ny) |
| **watson-1953** (ny) | post | — |
| **wootters-1990** (ny) | post | — |

---

## 4. Kapitlets \note{...}

| rad | noten | läge |
|---|---|---|
| 45–46 | "source needed: Watson & Crick 1953. Do not write that von Neumann foresaw DNA without reservation" | **Löst till hälften.** Posten watson-1953 är Crossref-belagd (Nature 171:737–738, 25 april 1953), men artikeln är inte läst (nature.com lämnade bara ut sidan utan text). Förbehållet går att skriva ur läst källa: jämförelsen med genen är von Neumanns egen (vonneumann-1966 s. 74, 130), och DNA nämns ingenstans i boken. "Four years" bör bli "more than three years" (se avsnitt 5, punkt 5). |

Rad 2–3 (utkastmärkningen) är ingen källnot.

---

## 5. Ställen där texten säger mer än källorna, med förslag

1. **Rad 20–22, "He first presented it".** Tre föreläsningar i juni 1948 vid Institute for Advanced Study gick före. Förslag:
   *"He presented it publicly at the Hixon Symposium in Pasadena in September 1948, having tried it that June on a small group of friends at the Institute for Advanced Study, and developed it in five lectures at the University of Illinois in December 1949 \parencite[pp.~xv, 81]{vonneumann-1966}."*

2. **Rad 23–26, Burks fråga.** Ordalydelsen är inte prövad mot burks-1969. Inom det lästa:
   *"The question, as his editor Arthur Burks put it, was what kind of logical organisation is sufficient for an automaton to be able to reproduce itself \parencite[p.~19]{vonneumann-1966}."*

3. **Rad 29–31, "floats on a lake".** Ordet finns inte i källan. Förslag:
   *"An automaton floats on a surface among an unlimited supply of loose parts, girders, switches, a muscle, picks them up and joins them according to a description on a tape \parencite[pp.~81--83]{vonneumann-1966}."*
   (Vill man ha von Neumanns eget ord: "floating around in a large container", s. 75.)

4. **Rad 33–34, kopieraren.** Källan: två kopior, varav en förbrukas. Kapitlets "makes a duplicate" håller, men den som vill vara exakt kan skriva *"A \emph{copier} makes two copies of a description"* och i nästa mening *"has the constructor build from one of them"* \parencite[pp.~84--85]{vonneumann-1966}.

5. **Rad 44–46, "the lectures were given four years before the double helix".** Tre år och fyra månader. Förslag, som också löser noten:
   *"The comparison with the gene was von Neumann's own \parencite[pp.~74, 130]{vonneumann-1966}; the lectures were given more than three years before Watson and Crick published the structure of DNA \parencite{watson-1953}."*
   Skriv inte att han förutsåg DNA: boken nämner inte molekylen.

6. **Rad 49–50, "a change in the description of some further part".** D är en biprodukt, inte en del av maskinen. Förslag:
   *"But a change in the description of something the machine builds besides itself gives offspring that reproduce the change:"* \parencite[pp.~86--87]{vonneumann-1966}.

7. **Rad 58–60, skälet till cellmodellen.** Förslag:
   *"The mechanical model was hard to treat rigorously. Von Neumann wanted a first investigation to avoid even geometry and kinematics, and to let mechanics, physics and chemistry come in later \parencite[p.~102]{vonneumann-1966}."*

8. **Rad 60–61, "The mathematician Stanisław Ulam suggested".** Uppgiften är Burks, efter samtal med dem som var med. Förslag:
   *"According to Burks, it was Stan Ulam who suggested a cellular framework instead \parencite[p.~94]{vonneumann-1966}"* — och "mathematician" kan bäras av \parencite[p.~1]{tempesti-1995} om det behövs.

9. **Rad 63–66, de 29 tillstånden.** Kan bäras av en läst källa och bli fullständig:
   *"Von Neumann's cell has 29 states: one empty, twenty that carry or combine signals, and eight transitional states, each lasting a single moment, used when an empty cell is being built into an element \parencite[p.~107]{vonneumann-1966}."*

10. **Rad 66–68, "he designed a pattern".** Han blev inte färdig. Förslag:
    *"In this world he set out to design a pattern that builds a copy of itself; as completed it takes tens of thousands of cells \parencite[p.~94]{vonneumann-1966}; \parencite{tempesti-1995}."*

11. **Rad 71–72, "As late as 1984".** Ej prövad; en läst källa ger ett senare år:
    *"As late as 1995 only parts of the machine had been simulated; running the whole was still held to be out of reach \parencite{tempesti-1995}."*
    (Tempesti s. 2 i författarens numrering.)

12. **Rad 78–81, Conways mål och tiden.** Förslag:
    *"John Conway, a mathematician, went looking for a spectacularly simple system that could still carry out any computation. He and a group of graduate students and colleagues tried rules over two years of tea and coffee breaks, on Go boards \parencite{thomas-2002}."*
    ("Horton" och "at Cambridge" behöver en annan källa; "unpredictable" hör i så fall till gardner-1970, som inte är prövad.)

13. **Rad 94–98, förmodan och priset.** Thomas bär beloppet och Gosper, inte förmodan eller tidsgränsen, och ger ett skäl kapitlet saknar. Förslag inom det lästa:
    *"What his group still lacked was a source of gliders. Conway advertised for it: the column carried a prize of fifty dollars for a pattern whose population grows without limit. A group at MIT led by R.~W. Gosper found the \emph{glider gun} \parencite{thomas-2002}."*
    (Behålls den nuvarande texten måste "conjectured" och "before the end of the year" prövas mot gardner-1970 för hand.)

14. **Rad 99–101, "within weeks".** Förslag:
    *"Conway's group had already built logical gates out of gliders, and within two weeks of the gun's discovery both groups had shown that Life can in principle compute anything a computer can \parencite{thomas-2002}."*

15. **Rad 108–117, Wolfram.** Det sakligt tyngsta felet i kapitlet. Förslag:
    *"There are 256 of them \parencite{wolfram-1983}. In 1984, from a larger sample of one-dimensional rules, he proposed that the behaviour of cellular automata falls into four classes: everything dies down to one state; it settles into fixed or repeating structures; it becomes chaotic; or, in the fourth class, it produces complex, localised structures, some of them long-lived \parencite[p.~5]{wolfram-1984}. He conjectured that rules of the fourth class can compute anything, and at the time he thought the 256 simplest rules too simple for it \parencite[pp.~2, 31]{wolfram-1984}. By 1985 he suspected otherwise of one of them, rule 110, and his assistant Matthew Cook proved it \parencite[p.~1]{cook-2004}; \parencite[p.~1115]{wolfram-2002}."*

16. **Rad 144–146, "the first workshop … some 160 participants".** Inget av det är belagt i läst källa. Inom det lästa:
    *"In September 1987 a workshop on artificial life was held at Los Alamos; its proceedings, edited by Langton, appeared two years later \parencite{langton-1989}."*
    ("the first", "he organised" och "160" kräver bokens förord, för hand.)

17. **Rad 149–153, "His best-known idea came in 1990 … Langton ordered the rules … by a single parameter".** Parametern är från 1986. Förslag:
    *"The idea he is most often cited for was set out in full in 1990 \parencite{langton-1990}; the parameter it rests on he had introduced in the 1986 paper."*
    ("best-known"/"most often cited" är kapitlets eget omdöme; ingen läst källa bär det. Säkrast: *"He set the idea out in full in 1990"*.)

18. **Rad 157–160, citatet.** Ordagrant i förtrycket (s. 33); lägg sidan först när den tryckta artikeln jämförts. "evolution has taught them to stay there" kan stå kvar; närmare källan: *"the precursors of life had to learn to stay there"*.

19. **Rad 162, "The phrase, the edge of chaos".** Läses som att frasen är Langtons. Packards titel från 1988 har den redan. Förslag:
    *"The phrase, the edge of chaos, which Norman Packard had used in a title two years earlier \parencite{packard-1988}, travelled further than the evidence. Packard had reported …"*

20. **Rad 165–168, "repeated the experiment … Langton's averages show no sharp transition".** Förslag:
    *"Melanie Mitchell, Peter Hraber and James Crutchfield ran a similar experiment in 1993 and got, as they wrote, 'quite different results' \parencite[p.~89]{mitchell-1993}; they noted, too, that Langton's averaged statistics showed no sharp transition, though later work suggested the transition narrows as the number of states grows \parencite[p.~95]{mitchell-1993}."*

21. **Rad 8–11, ingressen: "it was first answered … by a mathematician" och "The answer turned out to describe living cells before anyone had seen how they do it".** Ingen läst källa bär "first answered", och den andra meningen är just det noten på rad 45 varnar för. Förslag:
    *"…and it was answered with pencil and paper, by a mathematician who wanted to know what was logically required. He compared his answer to what was then known of genes; the molecule that carries them out was described a few years later."* (vonneumann-1966 s. 74, 130; watson-1953.)

---

## 6. Obelagda förnamn, yrken, nationaliteter, institutioner och årtal i löptexten

| rad | uppgift | läge |
|---|---|---|
| 9–10 | "a mathematician" (von Neumann) | belagt: vonneumann-1966 s. 2 ("Von Neumann the Mathematician") |
| 24 | "Arthur Burks", "his editor" | belagt (titelsidan) |
| 42 | "Christopher Langton" | förnamnet i bib-posterna (Crossref) och på Routledges sida; langton-1990 skriver "Chris Langton" |
| 60 | "The mathematician Stanisław Ulam" | "S. M. Ulam"/"Stan Ulam" i vonneumann-1966; "the mathematician Stan Ulam" i tempesti-1995 s. 1; **"Stanisław" obelagt** |
| 78–79 | "John Horton Conway, a mathematician at Cambridge" | "mathematician John Conway" belagt (Thomas); **"Horton" obelagt; "at Cambridge" bara antytt** |
| 83–84 | "Martin Gardner … Scientific American in October 1970" | namn och tidskrift belagda (Thomas); månad och år bara ur posten |
| 96–97 | "Massachusetts Institute of Technology", "Bill Gosper" | "MIT", "R.W. Gosper" belagt (Thomas); **"Bill" obelagt** |
| 108 | "Stephen Wolfram" | belagt (wolfram-1984 s. 1; där "The Institute for Advanced Study, Princeton") |
| 111 | "In 1984" | belagt |
| 116–117 | regel 110 "later proved" | belagt; beviset är Matthew Cooks (namnet saknas i kapitlet) |
| 121 | "Christopher Langton, at the University of Michigan, where Burks worked" | Burks i Ann Arbor belagt (vonneumann-1966 s. xix); **Langtons hemvist obelagd i läst källa** (står rimligen på langton-1984 s. 135, ej omläst) |
| 140 | "In 1986" | belagt i andra hand |
| 144–146 | "September 1987", "the first workshop", "Los Alamos", "some 160 participants", "two years later" | Los Alamos, 1987, 1989 belagda; september ur titeln; **"first", "organised", "160" obelagda** |
| 149 | "in 1990" | artikeln 1990 belagd (förtrycket daterat 25 januari 1990); idén 1986 |
| 163 | "Norman Packard" | belagt (langton-1990 förtrycket s. 31, 34) |
| 165–166 | "Melanie Mitchell, Peter Hraber and James Crutchfield … in 1993" | belagt (s. 89) |

Inga nationaliteter anges i kapitlet.

---

## 7. Arbeten belagda utan post

- S. M. Ulam, "Random Processes and Transformations", Proceedings of the International Congress of Mathematicians, 1950, vol. II, s. 264–275 (Providence) — enligt litteraturlistan i vonneumann-1966 (s. 301–302); Crossref har ingen post och svarade sedan 429. Inte läst.
- S. M. Ulam, "On Some Mathematical Problems Connected with Patterns of Growth of Figures" och "Electronic Computers and Scientific Research" — nämnda i vonneumann-1966 s. 94–95; inte kontrollerade.
- E. F. Moore, "Machine Models of Self-Reproduction" — upphov till namnet "tessellation model" enligt vonneumann-1966 s. 94, fotnot 6.
- W. Li & N. H. Packard, "Structure of elementary cellular automata rulespace" (Complex Systems, "submitted, 1990") — langton-1990, förtryckets [21].
- Wolfram (red.), *Theory and Applications of Cellular Automata* (World Scientific, 1986) och *Cellular Automata and Complexity* (Addison-Wesley, 1994) — cook-2004 not [13]; det senare är den bok wolfram-1983-filen är tagen ur.
- von Neumanns föreläsningar i juni 1948 vid Institute for Advanced Study (otryckta; rekonstruerade av Burks, vonneumann-1966 s. 81–82).
- codd-1968, pesavento-1995, byl-1989, rendell-2002, kemeny-1955 och wolfram-1985 finns redan i `book-extra.bib` men citeras inte i kapitlet. Tempesti s. 2 nämner Codd ("Codd [3] and others managed to reduce the complexity of von Neumann's machine") och Byl; cook-2004 not [15] nämner wolfram-1985.

Fel och oklarheter i befintliga poster (inget ändrat):
- **langton-1990**: verifiedat säger "full text read at zenodo"; filen i `refs/inkommande/` är LANL-förtrycket LA-UR-90-379 (OSTI 7264125). Sidhänvisningar till Physica D kan inte tas ur den.
- **tempesti-1995**: serien enligt författarens egen sidhuvudrad är Lecture Notes in Artificial Intelligence 929; konferensorten Granada.
- **wolfram-2002**: sidhänvisningarna är nu lästa hos utgivaren, inte MathWorld.
- **gardner-1970**, **burks-1969**, **langton-1984**: tidigare läsningar gjorda i avskrift respektive på kurssidor; inte omlästa här.
- **vonneumann-1951**: redaktörens förnamn fortfarande obelagt ("L. A. Jeffress" i vonneumann-1966).

---

## 8. Fria för människa, hämtas för hand

| källa | länk | vad som hände |
|---|---|---|
| burks-1969 | https://apps.dtic.mil/sti/pdfs/AD0688840.pdf | 403 för automatisk klient |
| langton-1984 | https://deepblue.lib.umich.edu/handle/2027.42/24968 | 403 (botspärr) |
| langton-1986 | https://deepblue.lib.umich.edu/handle/2027.42/26022 | 403 (botspärr) |
| watson-1953 | https://www.nature.com/articles/171737a0 | sidan lämnas ut, texten inte |
| vonneumann-1951 | https://archive.org/details/cerebralmechanis0000jeff | utlåningsexemplar (inloggning) |
| gardner-1970 | https://doi.org/10.1038/scientificamerican1070-120 | betalvägg; inte prövad |
| gardner-1971 | https://doi.org/10.1038/scientificamerican0271-112 | betalvägg; inte prövad |
| langton-1989 (förordet, för "first" och "160") | bibliotek | ingen fri utgåva |
| berlekamp-1982, kap. 25 | bibliotek | ingen fri utgåva |
| packard-1988 | bibliotek | ingen fri utgåva |
| wootters-1990 | https://doi.org/10.1016/0167-2789(90)90176-P | inte prövad (Elsevier) |

Det som återstår att pröva för hand, i angelägenhetsordning: (a) langton-1984 s. 135–137 (hemvist, translation/transkription, "never been run", kriteriet, korallrevet); (b) gardner-1970 (reglernas ordalydelse, brickorna, 460 drag, förmodan, tidsgränsen); (c) langton-1989, förordet ("first", 160); (d) den tryckta langton-1990 för citatets sida.
