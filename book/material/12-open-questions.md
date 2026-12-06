# 12 Open Questions — underlag

*Sammanställt 6 december 2026. Underlag, inte sanning. Källorna verifierade
mot webben 6 december 2026; se bib-posternas note-fält.*

Bib-posterna ligger i `book/book-extra.bib` (kontrollsidan i fältet `verifiedat`). Märket [ej verifierat] betyder att
uppgiften inte gick att belägga i det här passet och inte får bäras in i
texten utan kontroll. "Bara bibliografiskt belagd" betyder att posten är
kontrollerad mot förlag eller Crossref men att texten inte är läst.

## Kapitlets bärande fråga

Vad fältet konstgjort liv fortfarande inte kan: få en simulerad evolution att
fortsätta hitta på nytt. Läsaren ska förstå vad "öppen evolution" betyder och
varför den är svår att ens mäta, vad de kontinuerliga cellautomaterna lade
till, vart fältet söker i dag, och till sist varför nep-process ställer en
annan fråga än "kan liv uppstå".

---

## 12.1 Open-ended evolution

**I allmänhet.**

- **Listan från år 2000.** Den sjunde internationella konferensen om
  konstgjort liv [ej verifierat: Portland, Oregon, augusti 2000; artikeln
  anger inte ort] slutade med
  ett rundabordssamtal där panelen lade fram utmaningar ur en längre lista,
  och arrangörerna arbetade sedan om materialet till en artikel: Mark
  Bedau, John McCaskill, Norman Packard, Steen Rasmussen, Chris Adami,
  David Green, Takashi Ikegami, Kunihiko Kaneko och Thomas Ray, "Open
  problems in artificial life" (`bedau-2000`, s. 363–364). Förebilden var
  Hilberts problem (s. 364).
- **Fjorton problem under tre frågor** (`bedau-2000`, s. 364–365):
  - *Hur uppstår liv ur det icke levande?* (1) Framställ en molekylär
    protoorganism in vitro. (2) Nå övergången till liv i en konstgjord kemi
    i datorn. (3) Avgör om i grunden nya levande organisationer kan finnas.
    (4) Simulera en encellig organism över hela dess livscykel. (5) Förklara
    hur regler och symboler uppstår ur fysikalisk dynamik i levande system.
  - *Vad är levande systems möjligheter och gränser?* (6) Avgör vad som är
    oundvikligt i livets öppna evolution. (7) Bestäm minimivillkoren för
    evolutionära övergångar från specifika till generiska svarssystem. (8)
    Skapa ett formellt ramverk för att bygga dynamiska hierarkier på alla
    skalor. (9) Avgör hur förutsägbara de evolutionära följderna är av att
    manipulera organismer och ekosystem. (10) Utveckla en teori för
    informationens behandling, flöde och uppkomst i system som utvecklas.
  - *Hur hänger livet ihop med sinne, maskiner och kultur?* (11) Visa hur
    intelligens och sinne uppstår i ett konstgjort levande system. (12)
    Bedöm maskinernas inflytande på livets nästa stora övergång. (13) Ge en
    kvantitativ modell av samspelet mellan kulturell och biologisk
    evolution. (14) Fastställ etiska principer för konstgjort liv.
- Författarna kallar listan "tio utmaningar och fyra undersökningsområden"
  och menar att betydande framsteg på de tio första var möjliga inom ett
  årtionde (`bedau-2000`, s. 364). De noterar själva att frågan om vad liv
  *är* saknas i listan, liksom robotik, spel och konst (s. 365).
- **Problem 6 är kapitlets nav.** Två frågor: vilka drag är gemensamma för
  alla evolutionära förlopp, och har olika förlopp i grunden olika
  potential? Artikeln skriver att en nyckelutmaning är om digitala system
  rymmer samma potential för evolutionär förnyelse som fysiska, att en
  första utmaning är att "låsa upp evolutionens fulla potential i digitala
  medier", och att många menar att digitalt liv i dag är långt ifrån det
  (`bedau-2000`, avsnitt 3.6). Kapitel 8 (Tierra och Avida) bär beläggen för vad som
  avses.
- **Problem 9** är det som ligger närmast ekologin: förutsägbarheten hos
  följderna av att manipulera organismer och ekosystem.
- **Vad "öppen" betyder.** Biologisk evolution har pågått i miljarder år och
  fortsätter frambringa nytt; fältet kallar den skapande produktiviteten
  *open-ended evolution*, OEE (`packard-2019b`, inledningen). En första
  workshop hölls i York i juli 2015 under konferensen ECAL, och rapporten
  har 25 författare med Tim Taylor som den förste (`taylor-2016`). Dess två
  slutsatser: det finns mer än en intressant sorts öppen evolution, och man
  måste skilja de iakttagbara *kännetecknen* hos ett system som har den
  från de *mekanismer* man tror förklarar dem (`taylor-2016`,
  sammanfattningen).
- **York-kategorierna** (återgivna i `packard-2019b`, avsnitt 2): (1)
  fortgående frambringande av adaptiv nyhet: nya anpassningar, nya slags
  entiteter, stora övergångar, evolution av evolverbarheten; (2)
  fortgående tillväxt av komplexitet, hos entiteterna och i deras
  växelverkan.
- **Tokyo-kategorierna.** Efter workshopar i Cancún 2016 och Tokyo 2018
  gav tidskriften *Artificial Life* ut två specialnummer 2019 (25:1 och
  25:2; `packard-2019a` och `packard-2019b`). Redaktörerna förenklade
  listan till fyra sorters fortgående frambringande: (1) intressanta nya
  slags entiteter och växelverkan, (2) evolution av evolverbarheten, (3)
  stora övergångar, (4) semantisk evolution. De säger öppet att de inte
  nådde enighet om bästa indelning, och att ordet "intressanta" i den
  första är ett problem (`packard-2019b`, avsnitt 2). Stommen talade om
  "tidskriftsnumret"; det är två nummer.
- **Mätproblemet.** Hur vet man att ett system är öppet? Förslagen är
  flera: verktygslådan MODES mäter fyra kännetecken (förändring, nyhet,
  komplexitet och ekologisk potential) och prövades på Avida
  (`dolson-2019`, sammanfattningen); andra har sökt formella definitioner
  och krav (`banzhaf-2016`, `adams-2017`; bara bibliografiskt belagda);
  Alastair Channons system Geb är det som oftast nämns som godkänt i ett
  äldre test (`channon-2006`; bara bibliografiskt belagd, påståendet om
  testet [ej verifierat]). Susan Stepney och Simon Hickinbotham gav 2024
  en artikel titeln "On the open-endedness of detecting open-endedness"
  (`stepney-2024`; bara bibliografiskt belagd).
- **Sök efter nyhet, inte efter mål.** Joel Lehman och Kenneth Stanley
  vände 2008 på frågan (`lehman-2008`; utbyggd som `lehman-2011`). En
  målfunktion kan *lura* sökningen in i återvändsgränder. De lät i stället
  evolutionen belöna beteenden som skiljer sig från allt som setts
  tidigare, och struntade i målet. I en labyrint byggd för att lura löste
  nyhetssökningen uppgiften i 39 körningar av 40, mot 3 av 40 för sökning
  efter målet (`lehman-2011`, avsnittet om den svåra labyrinten; samma tal
  i `lehman-2008`). Slutsatsen i sammanfattningen: somliga problem löses
  bäst av metoder som bortser från målet.
- Stanley och Lehman gjorde 2015 en bok för allmän läsare av tanken, *Why
  Greatness Cannot Be Planned: The Myth of the Objective* (`stanley-2015`;
  bara bibliografiskt belagd; stommens ordning "Stanley och Lehman" gäller
  boken, artiklarna är Lehman & Stanley). Stanleys korta inlägg "Why
  open-endedness matters" stod i *Artificial Life* 2019 (`stanley-2019b`;
  bara bibliografiskt belagd). Soros och Stanley sökte 2014 nödvändiga
  villkor för öppen evolution i en egen värld, Chromaria (`soros-2014`;
  bara bibliografiskt belagd).
- **Läget.** Inget av de fjorton problemen räknas som löst. [ej verifierat
  i källa som lästs: uppgiften kom ur ett sökresultat om en översikt från
  2021.] `aguilar-2014` är en bred översikt över fältets förflutna och
  framtid (bara bibliografiskt belagd).

**Var nep-process står.** Modellen är inte ett försök att lösa problem 6. Den
har arv och urval, och somligt nytt har uppstått som ingen skrev in, till
exempel en splittrande selektion på plantornas strukturandel (underlaget
till kapitel 1, avsnitt 1.2). Men dess genom är en fast uppsättning drag och
nätvikter; det kan inte uppfinna ett nytt organ eller en ny sorts
växelverkan, och med Tokyo-kategorierna når den som bäst den första i svag
form. Det är ett medvetet byte: där Tierra och Avida ger evolutionen fritt
spelrum i en värld utan fysik, ger nep-process den en trång repertoar i en
värld med vatten, kväve och ljus. Dess mätproblem är också ett annat. Fältet
frågar om nyheten fortsätter; nep-process frågar om beståndet alls
överlever, och mäter mot verklighetens tal.

---

## 12.2 Continuous worlds

**I allmänhet.**

- **Från rutor till fält.** Game of Life (kapitel 7) har två tillstånd, åtta
  grannar och hela tidssteg. Stephan Rafler visade 2011 en generalisering
  till en kontinuerlig domän, SmoothLife (`rafler-2011`; förtryck på arXiv).
- **Lenia.** Bert Wang-Chak Chan i Hongkong beskrev Lenia i ett förtryck i december 2018 och i tidskriften *Complex
  Systems* 2019 (`chan-2019`). Namnet kommer av latinets *lenis*, mjuk.
  Lenia är en tvådimensionell cellautomat där rum, tid och tillstånd är
  kontinuerliga och den lokala regeln är generaliserad: varje punkt har ett
  värde mellan 0 och 1, grannskapet är en mjuk ring (en kärna), och en
  tillväxtfunktion med två parametrar, μ och σ, avgör om värdet ökar eller
  minskar (`chan-2019`, sammanfattningen och avsnittet om regeln).
- **Vad som finns där.** Mer än 400 "arter" i 18 familjer, ordnade i en
  taxonomi med latinska namn; den mest kända är *Orbium*, en glidande skiva
  (`chan-2019`, sammanfattningen). Många hittades genom *interaktiv
  evolution*: människan muterar och väljer, eftersom ingen målfunktion kan
  känna igen en intressant varelse (`chan-2019`, avsnittet om interaktiv
  evolutionär beräkning). Mönstren beskrivs som geometriska, segmenterade,
  suddiga, tåliga och anpassliga. Artikeln knyter själv an till problem 3 i
  Bedaus lista (inledningen). Stommen skrev "Bert Chan, 2019"; förtrycket är
  från 2018.
- 2020 byggde Chan ut Lenia till fler dimensioner, flera kärnor och flera
  kanaler, och rapporterade bland annat självkopiering och "virtuella
  eukaryoter" med inre arbetsdelning (`chan-2020`, sammanfattningen).
- **Lenias gräns.** Varelserna finns bara i en liten del av
  parameterrummet, och varje varelse lever i en värld med sin egen regel.
  Två arter kan därför inte mötas (`plantec-2023`, sammanfattningen). Utan
  möten finns ingen ekologi och ingen evolution inifrån.
- **Flow-Lenia.** Erwan Plantec och kolleger i gruppen Flowers vid Inria
  i Bordeaux, med Chan som medförfattare, lade 2022–2023 till
  en bevarandelag: värdet tolkas som materia som flyttas men aldrig skapas
  eller försvinner. Då kan regelns parametrar bäras av materian själv, och
  varelser med olika regler kan leva i samma värld och blandas
  (`plantec-2023`; tidskriftsversionen `plantec-2025` mäter den
  evolutionära dynamiken som uppstår). Författarna beskriver det som ett
  steg mot evolution som sker inom systemet, inte utanför det.
- **Växande neurala cellautomater.** Alexander Mordvintsev, Ettore Randazzo
  och Eyvind Niklasson vid Google och biologen Michael Levin vid Tufts
  publicerade den 11 februari 2020 "Growing neural cellular automata" i
  nättidskriften *Distill* (`mordvintsev-2020`). Varje cell bär 16 tal: tre
  färger, ett "levande"-värde och tolv dolda kanaler. Regeln är ett litet
  neuralt nät på omkring 8 000 parametrar som ser cellens närmaste grannar
  genom fasta gradientfilter. Nätet tränas med gradientnedstigning så att
  en enda frö-cell växer till en given bild; exemplet är en ödle-emoji.
  Cellerna uppdateras slumpvis, utan gemensam klocka.
- **Tre steg i artikeln** (`mordvintsev-2020`): först lär sig automaten att
  växa, men mönstret är instabilt efteråt; sedan tränas den så att bilden
  blir en attraktor och består; till sist tränas den med skador, och då
  läker den också skador den aldrig sett. Motivet är biologins
  morfogenes: hur ett cellkollektiv "vet vad det ska bygga och när det ska
  sluta", med salamanderns ben och plattmasken som förebilder.
- **Skillnaden mot Lenia.** I Lenia letar man efter vad en given regel råkar
  kunna; i den neurala automaten tränas regeln mot ett mål. Det första är
  naturhistoria, det andra ingenjörskonst. Ingetdera är evolution: Lenias
  arter hittas av en människa eller en sökalgoritm, och ödlan är ritad i
  förväg.
- **Vad kontinuiteten lade till.** Varelser som ser organiska ut, tål
  störningar och rör sig mjukt, i system som går att derivera och därmed
  att optimera med maskininlärningens verktyg. Det senare är bron till
  12.3.

**Var nep-process står.** Också nep-process är en kontinuerlig värld i en
enkel mening: plantor och djur har positioner i meter, kroppar i kilogram
och tid i timmar. Men riktningen är den motsatta. I Lenia är "fysiken" en
fri uppfinning som väljs för att något livaktigt ska uppstå; i nep-process
är fysiken bunden till jordens (Penman–Monteith för avdunstningen,
Beer–Lamberts lag för ljuset, allometri för kroppen), och det som uppstår
får bli vad det blir. Flow-Lenias upptäckt har däremot en direkt motsvarighet:
bevarande. Det som gjorde Lenia till en möjlig ekologi var att materian
började bokföras, och nep-process vilar på samma sak, med en vattenbalans
som sluter sig på omkring 10⁻¹⁶ relativt och en invariantsvit som körs
före varje ändring (underlaget till kapitel 1, avsnitt
1.4).

---

## 12.3 What the field is looking for today

**I allmänhet.** Fem riktningar som gick att belägga; urvalet är detta
underlags, inte fältets egen lista.

- **Automatiserat sökande efter livaktighet.** Akarsh Kumar och sex medförfattare
  (MIT, Sakana AI, OpenAI och IDSIA) lät 2024 en
  bild- och språkmodell, CLIP, bedöma simuleringar i människans ställe
  (`kumar-2025`; förtryck december 2024). Metoden, ASAL, söker på tre
  sätt: efter simuleringar som ger ett beskrivet fenomen, efter
  simuleringar som fortsätter ge nyhet över tiden, och efter en hel
  uppsättning olika simuleringar. Den fungerar på Boids, Particle Life,
  Game of Life, Lenia och neurala cellautomater, och hittade nya
  Lenia- och Boids-former och cellautomater som är öppna på samma sätt som
  Game of Life (sammanfattningen). Det den sätter i människans ställe är
  just ordet "intressant" från Tokyo-listan: nyhet mäts i en modell som
  tränats på människors bilder och text.
- **Individer som uppstår, inte förutsätts.** Gautier Hamon och kolleger
  frågade om en cellautomat kan fås att bilda robusta "individer" ur ett
  tillstånd utan kropp, sinnen eller handling. Med mångfaldssökning,
  läroplan och gradientnedstigning fann de regler där avgränsade strukturer
  rör sig, reagerar sammanhängande på hinder och behåller sin form
  (`hamon-2025`, sammanfattningen). Tillsammans med Flow-Lenia
  (`plantec-2025`) är det försöket att få kropp, ämnesomsättning och arv
  ur samma substrat.
- **Självkopierare ur brus.** Blaise Agüera y Arcas och sju medförfattare
  (de flesta vid Google) fyllde 2024 en "soppa" med slumpmässiga program i enkla
  programspråk, utan målfunktion. Självkopierande program tenderar att
  uppstå, genom programmens växelverkan och självändring, med eller utan
  bakgrundsmutation, och dynamiken blir sedan alltmer sammansatt
  (`aguera-2024`; förtryck, sammanfattningen). De visar också ett
  motexempel: ett språk där självkopierare är möjliga men inte har setts
  uppstå. Det är problem 2 i Bedaus lista, tjugofyra år senare.
- **Öppenheten flyttar till maskininlärningen.** POET lät 2019 en algoritm
  samtidigt hitta på uppgifter och lösa dem, så att lösningar blir trappsteg
  mellan uppgifter (`wang-2019`; förtryck). 2024 hävdade en grupp vid
  Google DeepMind i ett ställningstagande vid konferensen ICML att
  öppenhet är nödvändig för övermänsklig artificiell intelligens, och gav
  en definition: ett system är öppet, sett från en betraktare, om följden
  av det som frambringas är både *ny* och *läraktig* för betraktaren
  (`hughes-2024`, avsnitt 2.1). Definitionen gör betraktaren till en del av
  begreppet, vilket är samma eftergift som Tokyo-listans "intressant".
- **Måtten.** Arbetet med att mäta fortsätter (`dolson-2019`,
  `stepney-2024`), och Flow-Lenias författare använder Bedaus och Packards
  mått "evolutionär aktivitet" på sitt system (`plantec-2025`,
  sammanfattningen).

**Det gemensamma.** Fältet söker i dag efter *substrat*: en fysik där
individer, arv och ekologi uppstår av sig själva, och efter *mått* som säger
när något nytt har hänt. Nästan ingen av de här världarna har vatten, mark
eller årstider. De frågar vad som räcker för liv i princip.

**Var nep-process står.** Här ställer nep-process sin egen fråga, och
kapitlet bör sluta i den. Modellen frågar inte om liv kan uppstå; den
förutsätter organismer, med kropp, arv och en hjärna av ett litet neuralt
nät. Den frågar om verklighetens mekanismer, rätt skalade, räcker för att
ett ekosystem ska bära sig: om plantor som fångar ljus enligt Monsi och
Saeki, förlorar vatten enligt Penman och Monteith och tar upp kväve ur en
mark med vittring och nedbrytning, och djur som betar, smälter och rör sig
enligt litteraturens allometri, tillsammans ger en växtlighet som står kvar
och ett bestånd som varken dör ut eller växer utan gräns. Svaret är hittills
"inte än", och det är ett mätt svar: floran är omkring en tiopotens för gles
ovan jord (underlaget till kapitel 1, avsnitt 1.3), faunan går upp och
kraschar i varje körning, och platsen äger ingenting som kan göra olika
strategier lönsamma på olika ställen (kapitel 26). Det är en fråga av samma
slag som problem 9 i listan från 2000, förutsägbarheten hos ekosystem, och
dess metod är ekologins, mönster mot facit (kapitel 10), snarare än
ALife-fältets. Det modellen har gemensamt med fältet är förbudet: ingen
motkraft får byggas för att nå ett önskat utfall (kapitel 6 och 26).
Skillnaden är var friheten ligger. ALife gör fysiken fri och hoppas på liv;
nep-process binder fysiken och ser efter om livet håller.

**Friheter.** Urvalet av "aktuella riktningar" är gjort ur det som gick att
belägga under en dags sökning och är inte en översikt över fältet. Två av
källorna är förtryck som inte genomgått granskning (`aguera-2024`,
`wang-2019`).

---

## Figurer

| id | figur | typ | bredd | underlag | läge |
|---|---|---|---|---|---|
| 12.1 | De fjorton problemen från 2000 som en tavla i tre kolumner, med nummer 6 och 9 markerade | schema | 2 spalter | `bedau-2000`, s. 364–365 | går att rita själv (egen sättning av listan; kort citat) |
| 12.2 | Öppen och avstannad evolution: två tänkta kurvor över ackumulerad nyhet mot tid, en som planar ut och en som fortsätter | schema | 1 spalt | principskiss efter `packard-2019b` | måste ritas (egen; ingen data) |
| 12.3 | Nyhetssökning i den svåra labyrinten: var sökning efter målet hamnar och var nyhetssökningen hamnar | schema | 1 spalt | `lehman-2011`, labyrintfigurerna | kräver rättighet för originalet; en egen förenklad teckning går att göra |
| 12.4 | Från Life till Lenia: en glidare i Game of Life bredvid *Orbium*, med kärnan (ringen) och tillväxtfunktionen | bild + schema | 2 spalter | `chan-2019`; Lenias kod är öppen | går att göra själv genom egen körning (regeln är publicerad); artikelns bilder kräver att licensen kontrolleras |
| 12.5 | En neural cellautomat som växer och läker: fyra rutor ur förloppet | bild | 1 spalt | `mordvintsev-2020` | *Distill* publicerar under CC BY 4.0 [ej verifierat för just den här artikelns figurer]; kontrollera licensraden före bruk |
| 12.6 | Två frågor: "fri fysik, uppstår liv?" (ALife) mot "bunden fysik, bär sig ekosystemet?" (nep-process) | schema | 1 spalt | avsnitt 12.3 | måste ritas (egen) |

## Ännu inte i modellen

- Ett genom som kan växa eller byta form (nya drag, nya organ); modellens
  repertoar är fast.
- Arter och partnerval, och därmed artbildning (kapitel 26, förslagslistan).
- Ett mått på evolutionär nyhet i modellens egna körningar; i dag mäts
  bestånd, flöden och drag, inte nyhet.

## Rättat i stommen

- Bedau m.fl. 2000 har nio författare och fjorton problem; sidorna är
  363–376 i *Artificial Life* 6(4).
- Nyhetssökningen är Lehman & Stanley (2008 och 2011); boken 2015 är
  Stanley & Lehman, utgiven av Springer.
- "Tidskriftsnumret om open-endedness i *Artificial Life* (2019)" är två
  specialnummer, 25(1) och 25(2), med var sin redaktionell inledning;
  workshoprapporten som de bygger på är Taylor m.fl. 2016.
- Lenia: författaren heter Bert Wang-Chak Chan; förtryck december 2018,
  tidskrift 2019 (*Complex Systems* 28(3): 251–286).
- Mordvintsev m.fl. 2020 har fyra författare (Mordvintsev, Randazzo,
  Niklasson, Levin); *Distill* 5(2), publicerad 11 februari 2020.

## Källor i kapitlet

Nya, i `partII-1012.bib`: `bedau-2000`, `taylor-2016`, `packard-2019a`,
`packard-2019b`, `banzhaf-2016`, `adams-2017`, `dolson-2019`,
`stepney-2024`, `channon-2006`, `soros-2014`, `lehman-2008`, `lehman-2011`,
`stanley-2015`, `stanley-2019b`, `aguilar-2014`, `rafler-2011`, `chan-2019`,
`chan-2020`, `plantec-2023`, `plantec-2025`, `mordvintsev-2020`,
`hamon-2025`, `kumar-2025`, `aguera-2024`, `wang-2019`, `hughes-2024`.

Nyckeln `stanley-2019` är upptagen i `partII-0911.bib` (Stanley, Clune,
Lehman & Miikkulainen i *Nature Machine Intelligence*); därför
`stanley-2019b` här.

Inte belagt och utanför bib-filen: ort och datum för ALife VII; Bedau,
Snyder & Packard 1998 och Bedau & Packard 1992 (evolutionär aktivitet;
Crossref gav ingen post); påståendet att Geb klarade aktivitetstestet;
uppgiften att inget av de fjorton problemen är löst; licensen för *Distill*-figurerna.
