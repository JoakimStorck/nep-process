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


---

# Kapitel 12 (Open Questions) — källpass 6 december 2026

Kapitlet: `book/chapters/12-open-questions.tex` (185 rader, läget vid läsningen, `\asof{0425}`).
Arbetsfiler: `k12/` (textutdrag i `k12/txt/`, hämtlogg `k12/hamtlogg-k12.tsv`, Crossref-, arXiv- och Unpaywall-svar i `k12/cr/`, hämtade råfiler i `k12/dl/`).
Sidnummer är källans tryckta sidor där pdf:en är tidskriftens; där jag läst ett arXiv-förtryck står "arXiv-s." och det är förtryckets egen sidräkning.
Inget under projektträdet är ändrat utom sex nya pdf:er i `refs/inkommande/` (se tabellen i avsnitt 3).

Kapitlet citerar 22 nycklar (uttagna ur .tex-filen). Modellrutan rad 146–174 är inte prövad (projektets egna uppgifter).

---

## 1. Redan citerade källor, ställe för ställe

### bedau-2000 — fulltext
Fil: `refs/inkommande/bedau-2000.pdf` (fanns; tidskriftens sättning, s. 363–376).

- **Rad 18–20** ("In 2000 the seventh international conference on artificial life ended with a round table, and its organisers worked the result into a paper modelled on Hilbert's famous list") — **STÄMMER**, med två små förbehåll. S. 364: "Authors at the Seventh International Conference on Artificial Life were explicitly invited …"; "The conference concluded with a round table discussion at which panelists (including all the authors of this document) presented challenges chosen from a larger list … Subsequently, all of this information was restructured and significantly extended by the conference organizers (in consultation with the other panelists)". Hilbert: s. 363, "At the dawn of the last century, Hilbert proposed a set of open mathematical problems. They proved to be an extraordinarily effective guideline". Förbehåll: (a) artikeln anger varken år, ort eller datum för konferensen; årtalet 2000 står bara i litteraturlistans post för konferensvolymen (ref. 1, s. 374: "Artificial life VII: Proceedings of the Seventh International Conference … Cambridge, MA: MIT Press", 2000). (b) "famous" är kapitlets ord; källan säger "extraordinarily effective guideline". [läst i fulltext]
- **Rad 20–22** ("Mark Bedau and eight colleagues, Thomas Ray and Chris Adami among them") — **STÄMMER.** Nio författare på titelsidan, s. 363; Ray och Adami bland dem. Not på s. 363: "The first four authors shared the primary responsibility for writing this document" (Bedau, McCaskill, Packard, Rasmussen — samma fyra som redigerade konferensvolymen). [läst i fulltext]
- **Rad 22–25** ("fourteen open problems under three questions: how life arises from the non-living, what the potentials and limits of living systems are, and how life is related to mind, machines and culture") — **STÄMMER.** S. 364–365: "A. How does life arise from the nonliving?", "B. What are the potentials and limits of living systems?", "C. How is life related to mind, machines, and culture?"; sammanfattningen s. 363: "fourteen open problems". Författarna säger själva (s. 364) att listan "may best be viewed as ten challenges plus four areas of investigation". [läst i fulltext]
- **Rad 25–26** ("simulating a single-celled organism over its entire life") — **STÄMMER.** Problem 4, s. 364: "Simulate a unicellular organism over its entire lifecycle." [läst i fulltext]
- **Rad 26–28** ("The sixth …: to determine what is inevitable in the open-ended evolution of life") — **STÄMMER**, ordagrant: s. 365 och rubriken 3.6, s. 369. [läst i fulltext]
- **Rad 28–30** ("A key challenge, the authors wrote, is whether digital systems hold the same potential for evolutionary innovation as physical ones, and many believed that digital life was then far from it") — **STÄMMER.** S. 369: "A key challenge is whether digital systems based on symbolic logic harbor the same potential for evolutionary innovation as physical systems. A preliminary challenge is to unlock the full potential of evolution in digital media. Many believe that digital life today falls far short in this regard, and this issue is starting to be approached quantitatively." Kapitlet utelämnar "based on symbolic logic". [läst i fulltext]
- **Rad 31** ("They thought substantial progress on the first ten problems possible within a decade") — **STÄMMER i sak, något skärpt.** S. 364: "the potential exists for some significant progress on at least the first ten in the next decade." Källan säger "the potential exists" och "some significant", inte att de trodde på väsentliga framsteg. [läst i fulltext]
- **Rad 127–129** ("It is the second problem on the list of 2000") — problem 2 lyder (s. 364) "Achieve the transition to life in an artificial chemistry in silico" (rubrik 3.2, s. 366: "Demonstrate an Artificial Chemistry in Which the Transition to Life Occurs in Silico"). Kopplingen till Agüera y Arcas m.fl. är **kapitlets egen**; se aguera-2024 nedan. [läst i fulltext]
- **Rad 176–177** ("the ninth on the list of 2000, the predictability of what follows from manipulating ecosystems") — **AVVIKER i innehåll.** Problem 9 (s. 365): "Determine the predictability of evolutionary consequences of manipulating organisms and ecosystems." Avsnitt 3.9, s. 371: "This is part of a larger issue involving the predictability of the effects of manipulating ecosystems of all sizes and kinds … Although such manipulations have effects on both relatively short and relatively long time scales, the present challenge focuses specifically on evolutionary consequences." Kapitlet har strukit både "evolutionary" och "organisms"; källan avgränsar uttryckligen problemet till de evolutionära följderna, och dess exempel är föroreningar, klimatändring, monokultur och genmodifierade organismer. Det kapitlet beskriver är den "larger issue" som problemet sägs vara en del av. Se förslag 5.1. [läst i fulltext]

### taylor-2016 — fulltext (höjd från sammanfattning)
Fil: `refs/inkommande/taylor-2016.pdf` (fanns; förlagets slutversion ur Syddansk Universitets forskningsportal, CC BY, med ett försättsblad; s. 408–423).

- **Rad 36** ("A workshop in York in 2015, reported by Tim Taylor and 24 others") — **STÄMMER.** S. 408: "First Workshop on Open-Ended Evolution: Recent Progress and Future Milestones (OEE1), held during the ECAL 2015 conference at the University of York, UK, in July 2015"; 25 författare. Not s. 408: artikeln skrevs "primarily" av de tre första (Taylor, Bedau, Channon). [läst i fulltext]
- **Rad 37–40** ("concluded that there is more than one interesting kind of open-endedness, and that the observable hallmarks … must be kept apart from the mechanisms believed to explain them") — **STÄMMER.** Sammanfattningen s. 408 och s. 414: "One was pluralism about OEE. It seems clear that there is more than one interesting and important kind of OEE"; "the importance of distinguishing observable behavioral hallmarks of systems undergoing OEE from hypothesized underlying mechanisms that explain why a system exhibits those hallmarks". [läst i fulltext]
- **Rad 35–36** ("What it means more exactly proved hard to say", utan hänvisning) — stöds av s. 409: "Understanding open-ended evolution remains a holy grail in ALife—and yet there remains little agreement within the community on precise definitions and measures." [läst i fulltext]

### packard-2019a — sammanfattning (höjd från post; fulltexten spärrad)
Ingen fil. Crossref ger sammanfattningen (`k12/cr/packard-a.json`); Unpaywall pekade på Keeles arkiv, som svarade 403. Se avsnitt 8.

- **Rad 40–44** (hänvisas tillsammans med packard-2019b för de två specialnumren) — **STÄMMER för det den bär.** Sammanfattningen: "This article introduces the first of two special issues on current research on OEE and on the more general concept of open-endedness. Most of the papers presented in these special issues are elaborations of work presented at the Third Workshop on Open-Ended Evolution, held in Tokyo as part of the 2018 Conference on Artificial Life." De fyra sorterna står **inte** i sammanfattningen; de är belagda i packard-2019b. Om 2019a (tre sidor) alls tar upp dem är **EJ PRÖVAT**. [läst sammanfattningen]

### packard-2019b — fulltext
Fil: `refs/inkommande/packard-2019b.pdf` (fanns; tidskriftens sättning, s. 93–103).

- **Rad 33–35** ("Biological evolution has gone on for billions of years and still brings forth new things; the field calls that creative productivity open-ended evolution"; ingen hänvisning på meningen) — **STÄMMER.** S. 94: "Natureʼs creative productivity is generally assumed to be ongoing, not only at work over the past 4 billion years, but also at work presently in the biosphere … This has historically led us to call the study of the creative production of ongoing novelty open-ended evolution"; sammanfattningen s. 93: "this has led lifeʼs creative productivity to be called Open-Ended Evolution (OEE) in the field". Meningen bör få hänvisningen. [läst i fulltext]
- **Rad 40–44** ("Two special issues of the journal Artificial Life in 2019 reduced the hallmarks to four kinds of continual production: of interesting new kinds of entities and interactions, of evolution of evolvability itself, of major transitions, and of new meanings") — **STÄMMER i sak, två ordval att se över.** S. 95: "Our revised categories of OEE consist of the ongoing generation of the following four kinds: 1. Interesting new kinds of entities and interactions 2. Evolution of evolvability 3. Major transitions 4. Semantic evolution. We call these the Tokyo categories of OEE"; s. 96: "two special issues, 25(1) and the current issue 25(2)". (a) Det är redaktörernas översikt som gör förenklingen, inte numren, och källan kallar dem "categories" eller "kinds of OEE", inte "hallmarks" (York-rapporten kallar sin lista "behavioral hallmarks", s. 415 i taylor-2016, så ordet är försvarligt). (b) "new meanings" är kapitlets omskrivning av "semantic evolution", som s. 99 beskriver som "the evolution of semantic relationships within an evolving system"; exemplen där är märkord i webbtjänster och nyckelord i patent, och källan tillägger att kategorin kanske är ett specialfall av den första. Ordet "reduced" motsvarar källans "simplified and modified revision" (s. 94) och "simpler in that the York hierarchical structure is flattened and some York categories have been merged" (s. 95); semantisk evolution är däremot ny ("one brand-new category", s. 95), så listan är inte bara en reduktion. [läst i fulltext]
- **Rad 44–46** ("The editors say openly that they did not reach agreement, and that the word 'interesting' in the first is a problem") — **STÄMMER.** S. 94: "The authors of this overview reached no consensus about the best way to categorize OEE, and we expect the Tokyo categories to be superseded in the future"; s. 95: "The term 'interesting' … deserves special mention, because it makes type 1 OEE vague and subjective"; s. 97: "quantification has been elusive because of the vague and subjective term 'interesting.'" [läst i fulltext]

### dolson-2019 — fulltext (höjd från post)
Fil: `refs/inkommande/dolson-2019.pdf` (fanns; tidskriftens sättning, s. 50–73).

- **Rad 48–50** ("One toolbox measures four hallmarks, change, novelty, complexity and ecological potential, and was tried on Avida") — **STÄMMER.** Sammanfattningen s. 50: "a set of metrics that allow us to measure a systemʼs ability to produce commonly-agreed-upon hallmarks of open-ended evolution: change potential, novelty potential, complexity potential, and ecological potential … we test them on two very different experimental systems: NK landscapes and the Avida digital evolution platform." Verktygslådan prövades alltså på två system; kapitlet nämner bara Avida. Samma fyra mått står i packard-2019b s. 100. [läst i fulltext: s. 50–52 och avsnitt 4.1–4.2]

### banzhaf-2016 — sammanfattning (höjd från post; fulltexten inte hämtad)
Ingen fil. Springer är stängt (Unpaywall: closed); författarkopian i Manchester Metropolitans arkiv svarade 202 med tom kropp. Sammanfattningen läst via NCBI E-utilities (PMID 27194550, `k12/txt/banzhaf-2016-abstract.txt`).

- **Rad 51–52** ("others have sought formal definitions") — **STÄMMER på sammanfattningens nivå.** "The open-endedness of a system is often defined as a continual production of novelty. Here we pin down this concept more fully by defining several types of novelty that a system may exhibit, classified as variation, innovation, and emergence. We then provide a meta-model …" Hur formella definitionerna är går inte att bedöma utan fulltexten. [läst sammanfattningen]

### adams-2017 — fulltext (höjd från post)
Fil: `refs/inkommande/adams-2017.pdf` (fanns; Scientific Reports, öppen). Obs: `refs/inkommande/adams-2017b.pdf` är ett annat verk (Sevanto m.fl., trädens torkdöd) och hör inte hit.

- **Rad 51–52** ("others have sought formal definitions") — **STÄMMER.** Titeln, och sammanfattningen s. 1: "providing simple criteria for open-ended evolution based on two hallmark features: unbounded evolution and innovation. We define unbounded evolution as patterns that are non-repeating within the expected Poincare recurrence time of an isolated system, and innovation as trajectories not observed in isolated systems." Definition 1 och 2 står på s. 3. [läst i fulltext: s. 1–3]

### stepney-2024 — sammanfattning (höjd från post; fulltexten spärrad)
Ingen fil. direct.mit.edu svarade 403; Unpaywall: closed. Sammanfattningen läst ur Crossref (`k12/cr/stepney.json`).

- **Rad 52–53** ("a paper of 2024 bears the title 'On the open-endedness of detecting open-endedness'") — **STÄMMER** (titel, år, Artificial Life 30(3): 390–416 enligt Crossref). Sammanfattningen säger mer än titeln och kapitlet kan bära det: "We argue that attempting to quantify open-endedness misses the point: The nature of open-endedness is such that an open-ended system will eventually move outside its current model of behavior, and hence outside any measure based on that model." Se förslag 5.4. [läst sammanfattningen]

### lehman-2008 — fulltext
Fil: `refs/inkommande/lehman-2008.pdf` (ny i refs; författarnas pdf med konferensvolymens sidfot "Artificial Life XI 2008", s. 329–336, hämtad i ett tidigare pass).

- **Rad 55–58** ("An objective, they argued, can deceive a search into dead ends. They let evolution reward behaviour that differed from anything seen before, and ignored the goal altogether") — **STÄMMER.** Sammanfattningen s. 329: "A major problem with the objective function in machine learning is that through deception it may actually prevent the objective from being reached … the idea is to simply search for novelty. Even in an objective-based problem, such novelty search ignores the objective and searches for behavioral novelty." "Dead ends" står i lehman-2011 (sammanfattningen, s. 189: "may actively misdirect search toward dead ends"). Nyheten mäts mot den nuvarande populationen och ett arkiv av tidigare nya beteenden, så "anything seen before" är en rimlig förenkling. [läst i fulltext]
- **Rad 58–60** (39 av 40 mot 3 av 40) — **STÄMMER.** S. 334: "On the hard map, fitness-based NEAT was only able to evolve a successful navigator in three out of 40 runs … novelty search was able to solve the same map in 39 out of 40 runs". [läst i fulltext]

### lehman-2011 — fulltext
Fil: `refs/inkommande/lehman-2011.pdf` (ny i refs; tidskriftens sättning, s. 189–223).

- **Rad 58–60** (39 av 40 mot 3 av 40, "In a maze built to deceive") — **STÄMMER.** S. 203: "On the hard map, fitness-based NEAT was only successful in three out of 40 runs, while NEAT with random selection fared marginally better, succeeding in four out of 40 runs … However, novelty search was able to solve the same map in 39 out of 40 runs". Värt att veta: slumpmässigt urval klarade 4 av 40, alltså marginellt bättre än målsökningen. [läst i fulltext]
- **Rad 60–61** ("Some problems are best solved by methods that disregard the objective") — **STÄMMER**, nästan ordagrant: s. 189, "suggesting the strange conclusion that some problems are best solved by methods that ignore the objective". Källan kallar det själv en "strange conclusion" och säger "suggesting". [läst i fulltext]

### stanley-2015 — post (boken inte läst; förlagets sida läst)
Ingen fil. Springers sida för boken sparad som text (`k12/txt/stanley-2015-springer-sida.txt`, läst 2026-12-06).

- **Rad 61–63** ("the two later made a book of the thought for the general reader") — **STÄMMER enligt förlagets sida, i andra hand.** Sidan återger en recension (Leonardo Trujillo, *Genetic Programming and Evolvable Machines* 16, 2015): "a very nicely written and enjoyable book, aimed at a general readership"; förlagets beskrivning: "Stanley and Lehman begin with a surprising scientific discovery in artificial intelligence that leads ultimately to the conclusion that the objective obsession has gone too far." Författarordningen på boken är Stanley, Lehman. [bara bibliografiskt belagd; förlagets sida läst]

### rafler-2011 — fulltext (höjd från sammanfattning)
Fil: `refs/inkommande/rafler-2011.pdf` (ny; arXiv:1111.1567v2, 4 sidor).

- **Rad 67–69** ("Conway's Life has two states, eight neighbours and whole steps of time. In 2011 Stephan Rafler showed a generalisation to a continuous domain") — **STÄMMER, med ett förbehåll om prioritet.** Titeln och sammanfattningen (arXiv-s. 1): "We present what we argue is the generic generalization of Conway's 'Game of Life' to a continuous domain." Inlämnat 7 november 2011 (arXiv-API), v2 7 december 2011. Rafler var inte först med en kontinuerlig Life och säger det själv, arXiv-s. 1: gränsfallet med oändlig radie "has been done by Pivato [3] and investigated mathematically. He has called this model 'RealLife'". Kapitlet påstår ingen prioritet, och "a generalisation" håller. Åtta grannar: arXiv-s. 1, "Instead of 8 neighbors"; chan-2020 s. 1 (figur 1): "8 surrounding sites as its Moore neighborhood". [läst i fulltext]

### chan-2019 — fulltext
Fil: `refs/inkommande/chan-2019.pdf` (fanns; arXiv:1812.05433v3, 49 sidor; sidorna nedan är arXiv-sidor, inte *Complex Systems* 251–286).

- **Rad 69–70** ("in 2018 Bert Chan, in Hong Kong, described Lenia, from the Latin for smooth") — **STÄMMER.** arXiv v1 inlämnad 13 december 2018 (arXiv-API, `k12/cr/arxiv2.xml`); titelsidan: "Bert Wang-Chak Chan … Hong Kong"; sammanfattningen: "Lenia (from Latin lenis 'smooth')". Hänvisningen går till tidskriftsversionen från 2019, så årtalet i texten (2018) och i hänvisningen (2019) skiljer sig; det är riktigt men kan förbrylla. Källorna säger dessutom att Lenia och SmoothLife är **oberoende**: chan-2019 arXiv-s. 3 (tabell 1, not): "SmoothLife and Lenia, being independent developments, exhibit striking resemblance … an instance of 'convergent evolution'"; chan-2020 s. 2: "SmoothLife (Rafler, 2011a), an earlier independent discovery similar to Lenia, was the first to report solitons (called 'smooth gliders') in a continuous 2D CA." Kapitlets "In 2011 … and in 2018 …" kan läsas som en följd; se förslag 5.5. [läst i fulltext]
- **Rad 70–73** ("In Lenia space, time and state are all continuous. Every point has a value between nought and one, its neighbourhood is a soft ring, and a growth function with two parameters decides whether the value rises or falls") — **STÄMMER.** Sammanfattningen: "a two-dimensional cellular automaton with continuous space-time-state and generalized local rule". Tillstånd i [0, 1] (arXiv-s. 7, klippfunktionen i ekv. 9); kärnan "creates a uniform ring around the site" (arXiv-s. 7); "The growth mapping G : [0, 1] → [−1, 1] is any unimodal, nonmonotonic function with parameters µ, σ ∈ R (growth center and growth width)" (arXiv-s. 8). Förbehåll: tabell 1 (arXiv-s. 3) skiljer "Discrete Lenia" (bråkdelssteg) från "Continuous Lenia" (gränsfallet); det som körs i datorn är det förra. Kärnan kan också ha flera koncentriska ringar. [läst i fulltext]
- **Rad 73–75** ("Chan catalogued more than 400 'species' in 18 families, with Latin names") — **STÄMMER i tal; "Latin" står inte i källan.** Sammanfattningen: "More than 400 species in 18 families have been identified". Namnen (arXiv-s. 20): "each Lenia species was given a binomial name that describes its geometric shape (genus name) and behavior (species name)", efter Theo Jansens bruk; ändelserna är lånade från bakterier, grundämnen och djurtaxa. Källan säger "binomial name", inte latinska namn. [läst i fulltext]
- **Rad 75** ("the best known is Orbium, a gliding disc") — **GÅR INTE ATT FINNA** ("best known"). Orbium nämns som en av de former som uppstår spontant ur slumpmässiga starttillstånd (arXiv-s. 12: "naturally occurring lifeforms would emerge from the primordial soup, for example Orbium, Scutium, Paraptera") och används som försöksdjur i figur 6 och 7; familjen Orbidae beskrivs (arXiv-s. 19) som "'disk bugs', disks with central stalk". Att den är den mest kända sägs inte. Se förslag 5.6. [läst i fulltext]
- **Rad 75–78** ("Many were found by interactive evolution, a person mutating and choosing as with Dawkins's biomorphs, since no objective function can recognise an interesting creature") — **AVVIKER (skärpt) och GÅR INTE ATT FINNA (Dawkins).** arXiv-s. 11: "Interactive evolutionary computation (IEC) [35] is the major force behind the generation, mutation and selection of new species. In evolutionary computation (EC), the fitness function is usually well known and can be readily calculated. However, in the case of Lenia, due to the non-trivial task of pattern recognition, as well as aesthetic factors, evolution of new species often requires human interaction." Källan säger "non-trivial" och "often", inte att ingen målfunktion *kan*; den beskriver också en automatisk utforskning av parameterrummet (arXiv-s. 12–13), och chan-2020 (s. 1) använder "semi-automatic search e.g. genetic algorithm". Dawkins och biomorferna nämns ingenstans i chan-2019 (referens 35 är en översikt över interaktiv evolutionär beräkning); jämförelsen är kapitlets egen och bör inte stå som om den kom ur källan. Kumar m.fl. (rad 113–118) är dessutom just ett försök att låta en modell känna igen det intressanta, så "no objective function can" säger emot kapitlets eget avsnitt 12.3. Se förslag 5.2. [läst i fulltext]

### chan-2020 — fulltext (höjd från sammanfattning)
Fil: `refs/inkommande/chan-2020.pdf` (fanns; arXiv:2005.03742v1, 9 sidor).

- **Rad 78–79** ("A later version with more dimensions and channels showed self-replication") — **STÄMMER.** Sammanfattningen s. 1: "The rule of Lenia was generalized into higher dimensions, multiple kernels, and multiple channels … we discovered new phenomena like polyhedral symmetries, individuality, self-replication, emission, growth by ingestion, and saw the emergence of 'virtual eukaryotes' that possess internal division of labor and type differentiation." Kapitlet utelämnar "multiple kernels". [läst i fulltext: s. 1–3]

### plantec-2023 — fulltext
Fil: `refs/inkommande/plantec-2023.pdf` (fanns; arXiv:2212.07906v2, 9 sidor).

- **Rad 85–87** ("Each creature exists only in a small corner of the space of parameters, and lives in a world with a rule of its own, so that two species can never meet") — **STÄMMER.** Sammanfattningen s. 1: "those creatures are found in only a small subspace of the Lenia parameter space … each of these creatures exist only in worlds governed by specific update rules and thus cannot interact in the same one"; s. 2: "different creatures (governed by different update rules) cannot exist in the same world (i.e the same simulation) and thus cannot interact." [läst i fulltext]
- **Rad 87–88** ("Without meetings there is no ecology and no evolution from within") — kapitlets slutledning; källan säger det svagare (s. 2): flerartssimuleringar "might set the stage for evolution to occur in populations of patterns each with their own update rule. However, achieving it in CAs like Lenia is still an open-problem." **STÄMMER som tolkning.** [läst i fulltext]
- **Rad 88–92** ("removed the limit by adding a conservation law: the value is read as matter that is moved but never created or destroyed. The parameters of the rule can then be carried by the matter itself, and creatures with different rules can live in one world and mix") — **STÄMMER för grundmodellen.** S. 3: "By mass-conservative, we mean that the sum of activations across all cells and for each channel is constant over time … We propose for this system to interpret activations as concentrations of 'matter'"; s. 7: "Then parameters can be moved along with matter"; sammanfattningen: "allowing for multi-species simulations, with locally coherent update rules … that can be mixed with neighbouring rules". Två förbehåll: (a) författarnas egen slutsats är försiktig: "We argue that this paves the way for the intrinsic evolution" (s. 1), och att visa sådan evolution "has been left out of the scope of this paper" (s. 8). "Removed the limit" gäller mötet mellan arter, inte att evolution inifrån är visad. (b) I varianten med föda (s. 8, ekv. 11) *bryts* bevarandet avsiktligt: "we let matter decay at a fixed rate ρdecay … food is transformed into matter". [läst i fulltext]

### plantec-2025 — fulltext (höjd från sammanfattning)
Fil: `refs/inkommande/plantec-2025.pdf` (fanns; arXiv:2506.08569v1, det antagna manuskriptet, 27 sidor; arXiv-sidor nedan).

- **Rad 88–92** (samma mening som ovan) — **STÄMMER.** Sammanfattningen (arXiv-s. 1): "Flow-Lenia, a mass conservative extension of Lenia … allows us to embed the parameters of the model, defining the properties of the emerging patterns, within its own dynamics thus allowing for multispecies simulations. By using the evolutionary activity framework as well as other metrics, we shed light on the emergent evolutionary dynamics". Värt att veta för modellrutans påstående på rad 156–158 (inte prövat här): i tidskriftsversionen jämförs grundmodellen med en dissipativ variant och en födovariant, och arXiv-s. 21: "in the case of the food and dissipative models, total mass in the environment is not ensured to stay constant"; slutsatsen (arXiv-s. 24) är att Flow-Lenia "represents an important step towards the realization of open-ended evolutionary dynamics in silico", alltså ett steg, inte ett resultat. [läst i fulltext: s. 1–4, 13–14, 20–24]

### mordvintsev-2020 — fulltext
Ingen pdf (webbartikel). Text sparad som `k12/txt/mordvintsev-2020.txt` ur https://distill.pub/2020/growing-ca/ (läst 2026-12-06). Radnummer nedan är textfilens.

- **Rad 94–96** ("In 2020 Alexander Mordvintsev and colleagues published a cellular automaton whose rule is a small neural network of about eight thousand parameters") — **STÄMMER.** "Published Feb. 11, 2020"; "The network parametrizing this update rule consists of approximately 8,000 parameters." Fyra författare (tre vid Google, en vid Allen Discovery Center, Tufts). [läst i fulltext]
- **Rad 94** ("A different continuous world") — **förbehåll.** Den neurala automaten har kontinuerliga *tillstånd* ("a vector of 16 real values") men ett vanligt rutnät och hela tidssteg ("Our CA runs on a regular 2D grid"); den är inte kontinuerlig i rum och tid som Lenia. Se förslag 5.7. [läst i fulltext]
- **Rad 97–98** ("Each cell carries sixteen numbers and sees only its nearest neighbours") — **STÄMMER.** "We will represent each cell state as a vector of 16 real values"; "the result of this operation can only depend on the small (3x3) neighborhood of the cell". [läst i fulltext]
- **Rad 98–101** ("trained so that a single seed cell grows into a given picture, a lizard in their example; trained further, the picture persists; trained with damage, it heals wounds it has never seen") — **STÄMMER.** Experiment 1–3: "Learning to grow", "What persists, exists", "Learning to regenerate"; "models that were exposed to damage during training are much more robust, including to types of damage not experienced in the training process (for instance rectangular damage as above)". Ödlan är en av flera emojier ("a few different models, trained to generate different emoji patterns"), men den artikeln återkommer till ("the lizard"). En nyans: redan utan skadeträning läker somliga modeller delvis ("'the lizard' develops quite strong regenerative capabilities, without being explicitly trained for it!"). [läst i fulltext]
- **Rad 101–102** ("The motive is the biology of form, how a collective of cells knows what to build and when to stop") — **STÄMMER**, nästan ordagrant: "The biggest puzzle in this field is the question of how the cell collective knows what to build and when to stop." [läst i fulltext]

### kumar-2025 — fulltext
Fil: `refs/inkommande/kumar-2025.pdf` (fanns; arXiv:2412.17799v2, 30 sidor; arXiv-sidor nedan).

- **Rad 113–118** ("In 2024 Akarsh Kumar and colleagues let a model trained on people's pictures and captions judge simulations in a person's place, searching for simulations that show a described phenomenon, that go on producing novelty, or that differ from one another; it found new forms in Lenia and in boids") — **STÄMMER.** Förtrycket v1 är från 23 december 2024 (arXiv-API); tidskriftsversionen 2025. arXiv-s. 4: "we use CLIP, an image-language embedding model trained with contrastive learning to align text-image representations on an internet-scale dataset". De tre sökningarna (arXiv-s. 2): "Supervised Target", "Open-Endedness … thereby discovering worlds that are persistently interesting to a human observer", "Illumination Searching for a set of interestingly diverse simulations". Sammanfattningen (arXiv-s. 1): "the discovery of previously unseen Lenia and Boids lifeforms, as well as cellular automata that are open-ended like Conway's Game of Life". "People's pictures and captions" är kapitlets ord för "internet-scale dataset" av bild–text-par; se radford-2021 i avsnitt 2 för talet. Observera att författarna själva kallar de funna cellautomaterna "open-ended like Conway's Game of Life", vilket skaver mot kapitlets inledning (rad 8–12); se förslag 5.3. [läst i fulltext: s. 1–8]
- **Rad 118–119** ("What it puts in the human's place is exactly the troublesome word 'interesting'") — kapitlets tolkning, och källan bär den: figur 1 (arXiv-s. 1) "searches for interesting ALife simulations"; arXiv-s. 2: "quantifying human notions of complexity". [läst i fulltext]

### hamon-2025 — fulltext (höjd från sammanfattning)
Fil: `refs/inkommande/hamon-2025.pdf` (fanns; arXiv:2402.10236v1 från 14 februari 2024, 24 sidor; tidskriftsversionen i *Science Advances* 2025 är inte läst).

- **Rad 121–123** ("rules under which bounded structures form in a cellular automaton, move, respond coherently to obstacles and keep their shape") — **STÄMMER.** Sammanfattningen s. 1: "localized structures that move around with the ability to react in a coherent manner to external obstacles and maintain their integrity, hence primitive forms of sensorimotor agency"; frågan: "whether it is possible to find environment rules that self-organize robust 'individuals' from an initial state with no prior existence of things like 'bodies', 'brain', 'perception' or 'action'". Reglerna hittas med "diversity search, curriculum learning and gradient descent". [läst i fulltext: s. 1–2]

### aguera-2024 — fulltext (höjd från sammanfattning)
Fil: `refs/inkommande/aguera-2024.pdf` (ny i refs; arXiv:2406.19108v2, 20 sidor).

- **Rad 124–127** ("Blaise Agüera y Arcas and colleagues filled a 'soup' with random programs in simple languages, with no objective at all, and found that self-copying programs tend to arise from the programs' interactions") — **STÄMMER.** Sammanfattningen s. 1: "when random, non self-replicating programs are placed in an environment lacking any explicit fitness landscape, self-replicators tend to arise. We demonstrate how this occurs due to random interactions and self-modification, and can happen with and without background random mutations." "Soup" är källans ord (s. 3–4: "which we informally call 'primordial soup'"; "a large number of programs (usually 2^17) form a 'primordial soup'. Each program consists of 64 1-byte characters"). Källan redovisar också ett motexempel (s. 1 och 3): språket SUBLEQ, "where self-replicators are possible, but so far have not been observed to arise". [läst i fulltext: s. 1–6]
- **Rad 127–129** ("It is the second problem on the list of 2000, twenty-four years later") — **GÅR INTE ATT FINNA i källan; kapitlets egen koppling.** Artikeln hänvisar inte till Bedau m.fl. 2000 (ingen träff i texten). Sakligt ligger den nära: problem 2 är "Achieve the transition to life in an artificial chemistry in silico", och Agüera y Arcas m.fl. talar om "this transition from pre-life to life" (s. 3). Men kapitlets "It is" säger mer än "it bears on"; ingen av källorna säger att problemet därmed är löst eller ens att det är samma problem. Se förslag 5.8. [läst i fulltext]

### wang-2019 — fulltext (höjd från sammanfattning)
Fil: `refs/inkommande/wang-2019.pdf` (ny; arXiv:1901.01753v3, 28 sidor).

- **Rad 131–133** ("algorithms that invent tasks and solve them together") — **STÄMMER.** Sammanfattningen s. 1: frågan är "whether the problems themselves can be generated by the algorithm at the same time as they are being solved"; POET "pairs the generation of environmental challenges and the optimization of agents to solve those challenges". Prövat på en tvåbent gångare i 2D. [läst i fulltext: s. 1–4]

### hughes-2024 — fulltext
Fil: `refs/inkommande/hughes-2024.pdf` (ny i refs; arXiv:2406.04268v1, 20 sidor; arXiv-sidor nedan, PMLR-sidorna är 20597–20616).

- **Rad 133–134** ("the argument that open-endedness is essential for artificial intelligence beyond the human level") — **STÄMMER.** Titeln, och sammanfattningen s. 1: "such open-endedness is an essential property of any artificial superhuman intelligence (ASI)". [läst i fulltext]
- **Rad 134–137** ("a system is open-ended, seen by an observer, if what it produces is both novel and learnable to that observer") — **STÄMMER**, nära ordagrant. arXiv-s. 2: "Definition: From the perspective of an observer, a system is open-ended if and only if the sequence of artifacts it produces is both novel and learnable." Källan säger "the sequence of artifacts" och "if and only if". [läst i fulltext]

---

## 2. Underlag per ämne ur nya och nylästa källor

### 2.1 Kapitlets inledning: "one thing the field still cannot do" (rad 8–12, utan hänvisning)

Inledningen bär tre påståenden utan belägg: att fältet inte kan få en simulerad evolution att fortsätta uppfinna, att varje digital värld har gett parasiter, kapprustningar och genvägar, och att den sedan har stannat av.

- Att det öppna är olöst: "so far a full understanding of the creative productivity of evolution (biological or non-biological) has remained out of reach" (packard-2019b, s. 93) [läst i fulltext]. "Loosely defined, an open-ended evolutionary system is one that is capable of producing a continual stream of novel organisms rather than settling on some quasi-stable state beyond which nothing fundamentally new occurs" (taylor-2016, s. 409) [läst i fulltext] — här finns ordet "settling", som kapitlet använder.
- Stanley, Lehman och Soros skrev 2017 en lång populär text hos O'Reilly (`stanley-2017`, ny): evolutionära algoritmer har blivit bättre på givna problem, men "the open-ended inventiveness of nature is still nowhere in sight. Modern EAs simply don't keep inventing new things you never imagined in perpetuity." Om de klassiska världarna (Tierra, Avida, Polyworld, Geb, Division Blocks, Evosphere): "it was plain to anyone watching that all these systems are still a far cry from nature. Yes, you could see creatures learning to chase each other or grow faster, but beyond that, little of excitement was immediately obvious." Och om nyhetssökning och liknande metoder: "they are destined to stop producing anything interesting within days of launching". Slutsatsen: "creativity on the level of complexity of nature remains still far beyond our reach." [läst i fulltext; webbtext utan sidor, publicerad 19 december 2017]
- Samma text belägger det som underlaget (material/12) hade som [ej verifierat] om Geb: "in 1992 Mark Bedau introduced a set of measurements called 'activity statistics' … For example, Alistair Channon's world Geb scored well and was said to 'pass' the highest bar of the activity statistics test." [läst i fulltext; uppgiften om testet i andra hand, originalet channon-2006 inte läst]
- Parasiterna: Ray 1991 (`ray-1991`, finns i bib; `refs/inkommande/ray-1991.pdf` läst på dessa ställen) beskriver hur "Genetic parasites evolve" i Tierra och figur 1 visar "ancestor, parasite, hyper-parasite" (pdf-s. 11–12). [läst i fulltext på de ställena] Kapitel 8 bär detta; här räcker en tillbakahänvisning.
- Genvägarna: Lehman m.fl. 2020 (`lehman-2020`; posten är föreslagen i kap08.bib av källpasset för kapitel 8, pdf i `refs/inkommande/lehman-2020.pdf`) samlar fallen: "it is often functionally simpler for evolution to exploit loopholes in the quantitative measure than it is to achieve the actual desired outcome" (arXiv-s. 6). [läst i fulltext på det stället] Ingen ny post här; nyckeln delas med kapitel 8.
- Motvikt som texten bör tåla: "Every digital world … and then settled" är en allsats. Dolson m.fl. noterar att "fitness in Avida increases indefinitely" (dolson-2019, resultatdelen om Avida, med hänvisning till ref. 51, Wisers avhandling från 2015) [läst i fulltext]; Stepney och Hickinbotham beskriver körningar som visar "a range of innovative, and possibly open-ended, behaviors" (stepney-2024) [läst sammanfattningen]; Kumar m.fl. talar om cellautomater "that are open-ended like Conway's Game of Life" (kumar-2025, arXiv-s. 1) [läst i fulltext]; och stanley-2017 medger att "some alife worlds yielded open-ended dynamics, at least according to activity statistics". Fältets egen bild är alltså att frågan är olöst *och* att måtten inte räcker för att avgöra det, inte att alla system bevisligen stannar. Se förslag 5.3.

### 2.2 Vad modellen CLIP är tränad på (rad 114–115)

- Radford m.fl. 2021 (`radford-2021`, ny): modellen lär sig genom "predicting which caption goes with which image", på "a dataset of 400 million (image, text) pairs collected from the internet". [läst sammanfattningen; arXiv:2103.00020 och PMLR 139: 8748–8763] Kapitlets "trained on people's pictures and captions" håller; talet 400 miljoner par finns om texten vill ha det.

### 2.3 Metoden "patterns held against the field" (rad 177–179, utan hänvisning)

- Grimm m.fl. 2005 (`grimm-2005`, finns i bib, läsnivå fulltext sedan källpasset för kapitel 1; `refs/inkommande/grimm-2005.pdf`) är källan för mönsterorienterad modellering och bär meningen. Jag har inte läst om den här; kapitel 10 och kapitel 1 har sidorna (s. 987–989 enligt `kallor.tsv`). [ej verifierat mot källan i det här passet]

### 2.4 Uppdragets övriga förslag

Uppdraget nämnde Adami, Ofria & Collier 2000, McShea 1996, Lenski m.fl. 2003, Evans m.fl. 2013 och Levins 1966 (komplexitetens kostnad, mekanism mot kalibrering). **Kapitlet säger ingenting om komplexitetens trend eller om avvägningen enkelhet–generalitet**, så de källorna bär inget i texten som den står och är inte prövade eller tillagda. Närmast kommer modellrutans "deliberate exchange" (rad 151–154), som är projektets egen uppgift. Banzhaf m.fl. 2016 är redan citerad (se avsnitt 1).

---

## 3. Läsnivå och filer

| nyckel | läsnivå nu | före | sparad pdf |
|---|---|---|---|
| bedau-2000 | fulltext | fulltext | `refs/inkommande/bedau-2000.pdf` (fanns) |
| taylor-2016 | fulltext | sammanfattning | `refs/inkommande/taylor-2016.pdf` (fanns) |
| packard-2019a | sammanfattning | post | — (Keele 403) |
| packard-2019b | fulltext | fulltext | `refs/inkommande/packard-2019b.pdf` (fanns) |
| dolson-2019 | fulltext | post | `refs/inkommande/dolson-2019.pdf` (fanns) |
| banzhaf-2016 | sammanfattning | post | — (Springer stängt; MMU 202 tom) |
| adams-2017 | fulltext | post | `refs/inkommande/adams-2017.pdf` (fanns) |
| stepney-2024 | sammanfattning | post | — (MIT Press 403) |
| lehman-2008 | fulltext | fulltext | `refs/inkommande/lehman-2008.pdf` (**ny**) |
| lehman-2011 | fulltext | fulltext | `refs/inkommande/lehman-2011.pdf` (**ny**) |
| stanley-2015 | post | post | — (bok; förlagets sida läst) |
| rafler-2011 | fulltext | sammanfattning | `refs/inkommande/rafler-2011.pdf` (**ny**) |
| chan-2019 | fulltext | fulltext | `refs/inkommande/chan-2019.pdf` (fanns) |
| chan-2020 | fulltext | sammanfattning | `refs/inkommande/chan-2020.pdf` (fanns) |
| plantec-2023 | fulltext | fulltext | `refs/inkommande/plantec-2023.pdf` (fanns) |
| plantec-2025 | fulltext | sammanfattning | `refs/inkommande/plantec-2025.pdf` (fanns) |
| mordvintsev-2020 | fulltext | fulltext | — (webbartikel; text i `k12/txt/`) |
| kumar-2025 | fulltext | fulltext | `refs/inkommande/kumar-2025.pdf` (fanns) |
| hamon-2025 | fulltext (förtrycket) | sammanfattning | `refs/inkommande/hamon-2025.pdf` (fanns) |
| aguera-2024 | fulltext | sammanfattning | `refs/inkommande/aguera-2024.pdf` (**ny**) |
| wang-2019 | fulltext | sammanfattning | `refs/inkommande/wang-2019.pdf` (**ny**) |
| hughes-2024 | fulltext | fulltext | `refs/inkommande/hughes-2024.pdf` (**ny**) |
| **stanley-2017** (ny) | fulltext | — | — (webbtext; text i `k12/txt/stanley-2017.txt`) |
| **radford-2021** (ny) | sammanfattning | — | — (inte hämtad; fritt hos PMLR och arXiv) |

Av de sex nya pdf:erna kommer fyra (lehman-2008, lehman-2011, hughes-2024, aguera-2024) ur ett tidigare pass arbetskatalog (`tmp/pdf/`), kontrollerade mot titel och författare innan de kopierades; rafler-2011 och wang-2019 hämtades från arXiv i det här passet.

Sammanräknat för de 22 gamla: 18 fulltext, 3 sammanfattning, 1 post.

---

## 4. Kapitlets noter

| rad | not | läge |
|---|---|---|
| 127–128 | `\note{preprint, not peer-reviewed}` (efter aguera-2024) | **Bekräftad, står kvar.** arXiv-API 2026-12-06: v2 från 2 augusti 2024, inget journal-ref och ingen DOI angiven; Crossrefs titelsökning ger ingen publicerad version. Noten kan lösas i texten i stället för i marginalen, se förslag 5.8 ("in a preprint"). Samma sak gäller wang-2019 (arXiv, inget journal-ref) och rafler-2011 (arXiv), som kapitlet inte har någon not för. |
| 2–3 | (filhuvudets kommentar nämner `\note{...}`) | Ingen not; bara en kommentarrad. Kapitlet har alltså **en** not, inte två. |

---

## 5. Ställen där texten säger något källorna inte stöder, med förslag

1. **Rad 176–178, det nionde problemet.** Källan gäller de *evolutionära* följderna av att manipulera organismer och ekosystem, och avgränsar sig uttryckligen till dem. Förslag:
   > It is a question akin to the ninth on the list of 2000, which asks how predictable the evolutionary consequences of manipulating organisms and ecosystems are, and which its authors place within a larger issue, the predictability of the effects of manipulating ecosystems of all sizes and kinds \parencite[365, 371]{bedau-2000}. Its method is ecology's, patterns held against the field \parencite{grimm-2005}, rather than artificial life's.

2. **Rad 75–78, den interaktiva evolutionen.** "No objective function can" är starkare än källan, och Dawkins står inte i den. Förslag:
   > Many were found by interactive evolution, a person mutating and choosing much as with Dawkins's biomorphs (Chapter~\ref{ch:evolution-in-silico}): recognising a new creature is, in Chan's words, a ``non-trivial task of pattern recognition'' with ``aesthetic factors'' in it, so that the evolution of new species ``often requires human interaction'' \parencite[arXiv version, p.~11]{chan-2019}.

   (Etiketten `ch:evolution-in-silico` är kontrollerad mot kapitel 8, rad 5.)

3. **Rad 8–12, inledningen.** Allsatsen "Every digital world so far … and then settled" och "one thing the field … still cannot do" saknar belägg och är starkare än fältets egen bild (se 2.1). Förslag:
   > Seventy years after von Neumann there is one thing the field of artificial life has not managed: to make a simulated evolution go on inventing. Its digital worlds have produced parasites, arms races and clever shortcuts (Chapter~\ref{ch:evolution-in-silico}), but, as three of its researchers put it in 2017, ``the open-ended inventiveness of nature is still nowhere in sight'' \parencite{stanley-2017}; an open-ended system would be one that keeps producing novel organisms ``rather than settling on some quasi-stable state beyond which nothing fundamentally new occurs'' \parencite[409]{taylor-2016}.

4. **Rad 52–53, Stepney och Hickinbotham.** Kapitlet citerar bara titeln; sammanfattningen bär en poäng som passar stycket. Förslag (inom sammanfattningen):
   > …and a paper of 2024, under the title ``On the open-endedness of detecting open-endedness'', argues that trying to quantify open-endedness misses the point, since an open-ended system will sooner or later move outside any measure built on a model of its behaviour \parencite{stepney-2024}.

5. **Rad 68–70, SmoothLife och Lenia.** Ordningen antyder en härledning; källorna säger oberoende utveckling. Förslag:
   > In 2011 Stephan Rafler showed a generalisation to a continuous domain \parencite{rafler-2011}, and in 2018 Bert Chan, in Hong Kong, working independently, described \emph{Lenia}, from the Latin for smooth \parencite{chan-2019}.

   (Belägg: chan-2019, arXiv-s. 3, tabell 1; chan-2020, s. 2.)

6. **Rad 73–75, "with Latin names; the best known is Orbium, a gliding disc".** Källan säger "binomial name" och säger inte att Orbium är mest känd. Förslag:
   > Chan catalogued more than 400 ``species'' in 18 families and gave each a two-part name in the manner of biology; among those that arise unprompted from a random start is \emph{Orbium}, a moving disc with a central stalk \parencite[arXiv version, pp.~12, 19--20]{chan-2019}.

7. **Rad 94, "A different continuous world".** Den neurala automaten är kontinuerlig bara i tillståndet. Förslag:
   > A different world with continuous states came from machine learning.

   Rubriken "Continuous worlds" kan stå kvar; meningen på rad 104 ("The two differ in kind") bär resten.

8. **Rad 124–129, självkopierarna och det andra problemet.** Lös noten i texten och gör kopplingen till listan till kapitlets egen. Förslag:
   > Blaise Agüera y Arcas and colleagues, in a preprint of 2024, filled a ``soup'' with random programs in simple languages, with no objective at all, and found that self-copying programs tend to arise from the programs' interactions and self-modification, with or without random mutation; in one of the languages they tried, they did not see it happen \parencite{aguera-2024}. It bears on the second problem on the list of 2000, the transition to life in an artificial chemistry in the computer, twenty-four years later.

9. **Rad 31, "substantial progress".** Förslag: "They saw the potential for some significant progress on at least the first ten within a decade \parencite[364]{bedau-2000}."

10. **Rad 40–42, "reduced the hallmarks".** Förslag: "The editors of two special issues of the journal \emph{Artificial Life} in 2019 simplified the list to four kinds of ongoing generation: of interesting new kinds of entities and interactions, of evolvability itself, of major transitions, and of meaning, which they call semantic evolution \parencite[95]{packard-2019b}." (packard-2019a kan stå kvar för numret 25(1), men listan står i 2019b.)

11. **Rad 88–92, Flow-Lenia.** Sakligt rätt, men "removed the limit" kan läsas som att evolution inifrån därmed är uppnådd. Förslag på tillägg efter rad 92: "The authors claim no more than that this ``paves the way'' for evolution within the system \parencite{plantec-2023}." Tänk också på att deras varianter med föda och dissipation avsiktligt bryter bevarandet (plantec-2023, s. 8; plantec-2025, arXiv-s. 21), vilket rör modellrutans mening på rad 156–158.

12. **Rad 48–50, MODES.** Litet: verktygslådan prövades på NK-landskap och Avida. Förslag: "…and was tried on NK landscapes and on Avida \parencite{dolson-2019}".

---

## 6. Förnamn, yrken, nationaliteter, institutioner och årtal i löptexten

Belagda i lästa källor: Mark Bedau, Thomas Ray, Chris Adami (bedau-2000, s. 363); Tim Taylor och antalet 24 medförfattare (taylor-2016, s. 408); Joel Lehman, Kenneth Stanley (lehman-2008, s. 329); Stephan Rafler (rafler-2011, s. 1; där "Nürnberg, Germany"); Bert Chan och Hong Kong (chan-2019 och chan-2020, titelsidorna: "Bert Wang-Chak Chan", "Hong Kong"); Erwan Plantec (plantec-2023); Alexander Mordvintsev (mordvintsev-2020); Akarsh Kumar (kumar-2025); Blaise Agüera y Arcas (aguera-2024); York 2015 (taylor-2016).

Obelagda eller bara delvis belagda:
- **Rad 18, "In 2000"** för den sjunde konferensen: artikeln anger inget årtal för konferensen; 2000 är konferensvolymens utgivningsår (bedau-2000, ref. 1). Ort och datum (underlaget: Portland, augusti 2000) är fortfarande [ej verifierat] och står inte i kapitlet.
- **Rad 8, "Seventy years after von Neumann"**: inte prövat här (kapitel 7:s sak). 2026 − 70 = 1956; vonneumann-1951 och vonneumann-1966 finns i bib. Vilken händelse som avses bör framgå av kapitel 7.
- **Rad 76–77, "Dawkins's biomorphs"**: ingen hänvisning i kapitlet; dawkins-1986 finns i bib och kapitel 8 har avsnittet. Jämförelsen är kapitlets egen (se 5.2).
- **Rad 165–167, Monsi och Saeki, Penman och Monteith**: i modellrutan, inte prövat.
- **Rad 62, "the two later made a book"**: boken är Stanley & Lehman (omvänd ordning mot artiklarna), 2015; "for the general reader" är belagt bara genom en recension citerad på förlagets sida.

Inga yrken eller nationaliteter anges i kapitlet.

---

## 7. Arbeten belagda utan post

- Pivato, "RealLife" (kontinuumgränsen av Larger than Life, före SmoothLife) — omnämnd i rafler-2011, arXiv-s. 1, och chan-2019, tabell 1 (ref. 26). Inte slagen i Crossref.
- Bedau & Packard 1992/1996 och Droop & Hickinbotham 2012 (evolutionär aktivitet) — omnämnda i taylor-2016, s. 415, plantec-2025 och stanley-2017. Inte slagna.
- Hickinbotham & Stepney 2015, "Conservation of matter increases evolutionary activity" (titeln avläst ur plantec-2023:s litteraturlista, s. 9, där den anförs för att bevarande ger "an important evolutionary pressure") — skulle bära modellrutans tanke på rad 156–158 om den behöver en källa. Inte slagen, inte läst.
- Bedau, McCaskill, Packard & Rasmussen (red.) 2000, *Artificial Life VII* (MIT Press) — konferensvolymen, ur bedau-2000, ref. 1.
- Wiser 2015, doktorsavhandling vid Michigan State University (att fitness i Avida ökar utan gräns) — ur dolson-2019, ref. 51. Inte slagen.

Fel i befintliga poster: inga funna. Två anmärkningar: (a) `hamon-2025` är läst som förtrycket från februari 2024 (arXiv:2402.10236), vilket posten inte nämner; (b) `kumar-2025`, `chan-2019`, `plantec-2025` och `hughes-2024` är lästa som arXiv-versioner, så sidhänvisningar i kapitlet bör antingen ange "arXiv version" eller kontrolleras mot tidskriftens sidor.

---

## 8. Fria för människa, hämtas för hand

- **stepney-2024** — https://doi.org/10.1162/artl_a_00399 (direct.mit.edu svarade 403 för klienten; Unpaywall känner ingen öppen kopia, så den kan kräva abonnemang).
- **packard-2019a** — https://doi.org/10.1162/artl_e_00282 ; Unpaywall anger en arkivkopia hos Keele: https://eprints.keele.ac.uk/9930/1/artl_e_00282.pdf (svarade 403 för klienten).
- **banzhaf-2016** — https://doi.org/10.1007/s12064-016-0229-7 (Springer, stängt); författarkopia i Manchester Metropolitans arkiv: https://e-space.mmu.ac.uk/615007/6/OEE_main_20160502_header.pdf (svarade 202 med tom kropp); enligt en sökträff finns också en post hos HAL, hal-01323108 (inte prövad efter spärren).
- **stanley-2015** — boken, https://doi.org/10.1007/978-3-319-15524-1 (köp eller bibliotek).
- **radford-2021** — http://proceedings.mlr.press/v139/radford21a/radford21a.pdf (fri; inte hämtad eftersom sammanfattningen räcker för det kapitlet säger).
- Tidskriftsversionen av **hamon-2025** — https://doi.org/10.1126/sciadv.adp0834 (inte prövad; förtrycket är läst).
