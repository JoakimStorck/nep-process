# 10 Ecology in the Computer — underlag

*Sammanställt 6 december 2026. Underlag, inte sanning. Källorna verifierade
mot webben 6 december 2026; se bib-posternas note-fält.*

Bib-posterna ligger i `book/book-extra.bib` (införda 6 december; kontrollsidan i fältet `verifiedat`, inte i bokens
bib-filer). Nycklar som redan finns används som de är och dubbleras inte:
`parton-1987`, `running-2015`, `hoglind-2016` i `references.bib`, och
`botkin-1972`, `huston-1988`, `grimm-2005`, `grimm-2006`, `epstein-1996`,
`epstein-1999`, `watson-1983` i `book-extra.bib`. "Bara bibliografiskt
belagd" betyder att posten är kontrollerad men texten inte läst. Märket
[ej verifierat] betyder att uppgiften inte gick att belägga i det här passet
och inte får bäras in i texten utan kontroll.

## Kapitlets bärande fråga

Hur ekologin kom att räkna individer i stället för populationstal, och vilka
sorters datormodeller av levande system som finns: liknelsen (Daisyworld),
det konstgjorda samhället (Sugarscape), skogen träd för träd (luckmodellerna),
jordens växtlighet i rutor (vegetationsmodellerna) och hela ekosystem
(Madingley). Läsaren ska efter kapitlet kunna placera nep-process bland dem
och veta vad ODD och mönsterorienterad modellering kräver av en sådan modell.

---

## 10.1 From equations to individuals

**I allmänhet.**

- **Lotka.** Alfred J. Lotka kom till rovdjur och byte från kemin. 1920
  visade han att två kopplade "arter" enligt massverkans lag ger svängningar
  som inte dör ut (`lotka-1920`; samma år i en kemisk tidskrift, *J. Am.
  Chem. Soc.* 42: 1595–1599, "Undamped oscillations derived from the law of
  mass action"). [ej verifierat mot fulltexten: att PNAS-artikelns exempel
  är en växt och en växtätare.] 1925 byggde han ut det i boken *Elements of
  Physical Biology*, där värd–parasit och rovdjur–byte behandlas som fall av
  en allmän "fysikalisk biologi" (`lotka-1925`). Stommen angav bara 1925;
  ekvationerna är från 1920.
- **Volterra och Adriatiska havet.** Vito Volterra fick frågan av zoologen
  Umberto D'Ancona, som gifte sig med hans dotter Luisa 1926. D'Ancona hade
  statistik över fiskmarknaderna i Trieste, Fiume (Rijeka) och Venedig för
  1905–1923, och den visade att andelen rovfisk (hajar och rockor) i
  fångsten steg 1915–1920, när kriget höll fiskebåtarna i hamn
  (`ginoux-2017`, avsnitt 1.3). D'Ancona trodde att fisket rubbade en
  naturlig balans och bad Volterra om ett matematiskt belägg.
- Volterra svarade 1926, först i en italiensk avhandling ("Variazioni e
  fluttuazioni del numero d'individui in specie animali conviventi",
  Lincei-akademiens *Memorie*, s. 31–113 [ej verifierat: volym och serie
  anges olika i sekundärkällorna]) och den 16 oktober samma år i en kort
  engelsk artikel i *Nature* (`volterra-1926`). En fullständig engelsk
  översättning kom 1928 (`volterra-1928`).
- **Vad ekvationerna säger.** Bytet växer exponentiellt utan rovdjur,
  rovdjuret dör ut utan byte, och mötena mellan dem är proportionella mot
  produkten av de två talen ("mötenas metod", `ginoux-2017`, avsnitt 1.3).
  Ur det följer bland annat lagen om medelvärdenas rubbning, som är svaret
  till D'Ancona: om båda arterna dödas i proportion till sitt antal ökar
  bytets medeltal och rovdjurets minskar. Fiske gynnar alltså bytet, och ett
  fiskestopp gynnar rovfisken (`ginoux-2017`, avsnitt 1.3, som citerar
  `volterra-1928`, s. 20).
- **Prioriteten.** Lotka påpekade i ett brev till *Nature* 1927 (119: 12)
  att han hade ekvationerna först; Volterra svarade på samma sidor
  (`ginoux-2017`, ref. 19 och 30). Därav dubbelnamnet. Ginoux, som följer
  historikern Giorgio Israel, ger Volterra förtjänsten av den första
  modellen tillämpad på ett biologiskt fall. Historien finns utförligt hos
  Kingsland (`kingsland-1985`; boken inte läst i det här passet, bara
  bibliografiskt belagd).
- **Det ekvationerna förutsätter.** En population är ett tal. Alla individer
  är lika, och alla möter alla. Det är styrkan (två rader räcker för en
  svängning) och gränsen.
- **Den individbaserade vändningen.** 1988 skrev Michael Huston, Donald
  DeAngelis och Wilfred Post vid Oak Ridge National Laboratory en artikel i
  *BioScience* med titeln "New computer models unify ecological theory"
  (`huston-1988`). Deras invändning mot de gängse modellerna var att de
  bryter mot biologins grundsatser. Den första: modellerna slår ihop många
  organismer till en variabel, som populationens storlek, fast varje individ
  är olik de andra, med beteende och fysiologi som följer av en egen
  kombination av arv och miljö (`huston-1988`, sammanfattningen). Den andra
  gäller att modellerna inte skiljer organismerna åt efter var de finns;
  [ej verifierat i ordalydelse: sammanfattningen var avklippt i den post
  som lästes].
- Uppföljare: en workshop 1990 blev antologin *Individual-based Models and
  Approaches in Ecology* (`deangelis-1992`); Olivia Judson skrev 1994
  översikten "The rise of the individual-based model in ecology"
  (`judson-1994`); Uchmański och Grimm frågade 1996 vad som egentligen gör
  skillnaden (`uchmanski-1996`); Volker Grimm gick 1999 igenom tio års
  modeller (`grimm-1999`) och fann enligt en senare översikt att de flesta
  var byggda för ett särskilt bestånd och ett förvaltningsproblem
  ("pragmatiska"), få för att pröva teori ("paradigmatiska")
  (`deangelis-2014`). Den första monografin är Grimm och Railsback,
  *Individual-based Modeling and Ecology* (`grimm-2005book`; så beskriven i
  `deangelis-2014`).
- Fiskeribiologin var tidigt ute; DeAngelis och Mooij räknade över hundra
  individbaserade fiskmodeller (`deangelis-2014`).
- **Superindivider.** När individerna blir för många räknas en modellindivid
  som representant för många verkliga (`scheffer-1995`; bara titel och
  bibliografi belagda). Madingleys kohorter (10.4) är samma grepp.

**Var nep-process står.** Modellen hör hemma på den individbaserade sidan av
den här skiljelinjen, och fullt ut: varje planta och varje djur är en egen
organism med arvsmassa, kropp och plats, och det finns ingen ekvation för
populationen någonstans. Det finns ingen logistisk term, inget tak och ingen
bärförmåga som parameter (kapitel 26, "What the model leaves out on
purpose"). Svängningar av Lotka–Volterra-typ är därför något modellen får
visa eller inte visa: i dag går faunan upp och kraschar i varje körning, och
det som saknas är just regleringen (kapitel 24 och 26). Superindivider
används inte; omkring 300 000 plantor och 80–90 djur räknas var för sig i
referensvärlden (underlaget till kapitel 1, avsnitt 1.4).

**Friheter.** Avsnittet återger historien om Lotka och Volterra via en
sekundärkälla (`ginoux-2017`); originalens sidor är inte lästa.

> **Formler för referens.**
> ★ `dN₁/dt = N₁(ε₁ − γ₁N₂)`, `dN₂/dt = −N₂(ε₂ − γ₂N₁)` (byte N₁, rovdjur
> N₂; `ginoux-2017`, ekv. 3). Medelvärdena över en cykel är ε₂/γ₂ för bytet
> och ε₁/γ₁ för rovdjuret.

---

## 10.2 Daisyworld

**I allmänhet.**

- **Bakgrunden.** James Lovelock hade sedan 1972 hävdat att livet håller
  jordens yta beboelig (`lovelock-1972`; med Lynn Margulis `lovelock-1974`;
  båda bara bibliografiskt belagda). Invändningen var att en planet som
  reglerar sig själv tycks kräva avsikt. Daisyworld infördes som försvar mot
  kritiken att Gaia kräver teleologisk styrning: regleringen skulle visas
  vara en egenskap som uppstår (`wood-2008`, sammanfattningen). [ej
  verifierat: att kritikerna var W. Ford Doolittle 1981 och Richard Dawkins
  1982 står i allmän litteratur men belades inte här.]
- **Modellen** (Andrew Watson och Lovelock, *Tellus* 1983; först beskriven av
  Lovelock 1982 enligt artikelns egen sammanfattning). En tänkt planet med
  två arter tusenskönor, svarta och vita. Den bara marken reflekterar hälften
  av ljuset (albedo 0,5), de svarta en fjärdedel (0,25), de vita tre
  fjärdedelar (0,75). Tillväxten är en parabel i den lokala temperaturen:
  noll vid 5 och 40 °C, störst vid 22,5 °C. Dödstalet är 0,3 per tidsenhet
  (`watson-1983`, ekv. 1–3 och figurtext 1).
- **Mekanismen.** Svarta blommor är varmare än sin omgivning och gynnas när
  planeten är kall, men ju fler de blir, desto varmare blir planeten. Vita
  blommor är svalare och gynnas när det är varmt, och kyler. Ingen blomma
  "vet" något om planeten, och ingen referenstemperatur finns någonstans i
  systemet (`watson-1983`, avsnitt 3–4).
- **Utfallet.** När solens styrka ökas långsamt håller sig planetens
  temperatur nära blommornas optimum över ett brett intervall, där en död
  planet bara blir varmare. Med båda arterna *sjunker* temperaturen till och
  med något medan solen blir starkare (`watson-1983`, fig. 1d och avsnitt
  3). Systemet har hysteres: vägen upp och vägen ned skiljer sig (figurtext
  1c). [Intervallets gränser i solstyrka avläses ur fig. 1; inte avläst
  här.]
- **Författarnas egen varning.** "Vi försöker inte modellera jorden, utan en
  påhittad värld som tydligt visar en egenskap vi tror är viktig för
  jorden" (`watson-1983`, inledningen, s. 284; fritt översatt). Titeln säger
  *parable*, liknelse. Resultatet beror enligt sammanfattningen på
  tillväxtkurvans toppform, inte på hur blommorna antas påverka
  temperaturen.
- **Efterspelet.** Modellen blev undervisningsexempel och grund för mer
  sammansatta studier av återkoppling, med en växande mängd exakta
  analytiska resultat (`wood-2008`, sammanfattningen); `lenton-2001` är
  Lovelocks egen återblick med Timothy Lenton, och James Kirchners kritik av
  Gaia-hypotesens prövbarhet står i *Reviews of Geophysics* 1989
  (`kirchner-1989`). De två sista är bara bibliografiskt belagda.
- **Lärdomen för modellbyggare.** En återkoppling som ingen har ritat in kan
  uppstå ur två lokala samband.

**Var nep-process står.** Daisyworld är den medvetet minsta modellen;
nep-process är motsatsen i storlek men delar frågan om organismer som formar
sin egen miljö. I nep-process finns sådana återkopplingar som mätta utfall,
inte som konstruktion: näringen ligger i fläckar som plantorna själva har
skapat, och plantorna ändrar markvattnet mer än terrängen gör (kapitel 26,
"Soil that owns something"). Det visade sig vara ett problem snarare än en
reglering: platsen äger ingenting som plantorna inte ändrar, och därför kan
urvalet inte göra olika strategier på olika platser. Daisyworld visar att
återkoppling kan räcka för stabilitet; i nep-process har den hittills inte
räckt för mångfald.

> **Formler för referens.** Tillväxtfaktorn
> `β = 1 − 0,003265 · (22,5 − T)²` (`watson-1983`, ekv. 3; T lokal
> temperatur i °C).

---

## 10.3 Sugarscape and agent-based societies

**I allmänhet.**

- **Förlagan.** Thomas Schelling publicerade 1971 "Dynamic models of
  segregation" (`schelling-1971`; bara bibliografiskt belagd). [allmän
  kunskap — ej verifierat mot artikeln: brickor på ett rutnät, där skarp
  segregation uppstår ur milda individuella preferenser.] Epstein och
  Axtell nämner Schellings arbete som upphov till linjen (Leigh Tesfatsions recension av
  boken, se källistan).
- **Boken.** Joshua Epstein och Robert Axtell, *Growing Artificial Societies:
  Social Science from the Bottom Up*, 1996, utgiven av Brookings Institution
  Press och MIT Press inom 2050-projektet (Santa Fe Institute, World
  Resources Institute och Brookings) (`epstein-1996`). Programmet skrevs i
  Object Pascal, och boken såldes också som cd-rom med animationer. Stommen
  angav ingen förläggare.
- **Världen.** Ett rutnät där varje ruta bär socker upp till en kapacitet på
  0–4, ordnat som två sockerberg med en dal emellan och öken runt om. Enligt
  en noggrann sekundärkälla, som hänvisar till bokens s. 33, är rutnätet
  50 × 50 och sluter sig som en torus; Wikipedia anger 51 × 51. [ej
  verifierat mot boken: rutnätets exakta storlek.]
- **Agenterna.** Var och en har syn (1–6 rutor, bara längs rader och
  kolumner), ämnesomsättning (1–4 socker per steg) och ett startförråd. De
  två första reglerna räcker för det mesta av kapitel II: *G*, sockret växer
  tillbaka med en enhet per steg upp till rutans kapacitet, och *M*, agenten
  ser sig om, går till den närmaste lediga ruta med mest socker, äter och
  drar av sin förbränning; den som når noll dör. Med regeln *R* dör agenter
  också av ålder (60–100 steg) och ersätts av nya slumpade. [Sekundärkälla:
  Alan Isaacs kursanteckningar, American University; se källistan.]
- **Vad som växer fram.** En sned förmögenhetsfördelning (få rika, de flesta
  nära startnivån), vandringsmönster och en bärförmåga som hänger på
  sockrets kapacitet och återväxt, utan att någon av dem står i reglerna. I
  kapitel III tillkommer sexuell fortplantning med arv, kulturell
  överföring och strid; i kapitel IV en andra vara, krydda, med byteshandel
  mellan grannar till lokalt förhandlade priser, och kredit (Tesfatsions
  recension och Brookings beskrivning av boken; se källistan).
- **Metodfrågan.** Epstein formulerade programmet 1999 som *generativ*
  samhällsvetenskap (`epstein-1999`; bara bibliografiskt belagd): att
  förklara ett mönster är att visa hur det kan växa fram ur individers
  regler, och provfrågan blir "kan du odla det?" ("can you grow it?", återgiven i
  Tesfatsions recension; posten `epstein-1999` i `book-extra.bib` belägger
  mottot "If you didn't grow it, you didn't explain its emergence"). Det är ett tillräcklighetsbevis, inte
  ett bevis för att det gick till så (underlaget till kapitel 1, avsnitt
  1.3).
- **Släktingar**, bara bibliografiskt belagda: samma författares modell av
  Anasazi-befolkningens tillväxt och kollaps i Long House Valley
  (`axtell-2002`), och John Hollands *Hidden Order* (1995), där stommen
  placerar modellen Echo (`holland-1995`; [innehållet ej verifierat]).
- **Varför det hör hemma i en bok om ekologi.** Sugarscape är en betesmark:
  en resurs som växer tillbaka, individer med olika syn och förbränning, död
  av svält. Det som skiljer den från ekologins modeller är anspråket.
  Sockret är en metafor, och inget tal i modellen är mätt.

**Var nep-process står.** Reglerna *G* och *M* finns i nep-process, men som
uppmätta processer: växtligheten växer tillbaka ur ljus, vatten och kväve
(kapitel 17–19), och djuret ser, går och betar med en syn som skyms av blad
och terräng och en förbränning som följer av kroppsmassan (kapitel 20–23).
Arvet delar modellen med Sugarscapes senare kapitel. Skillnaden är principen
"mekanism före heuristik": varje konstant ska ha en källa eller vara märkt
som vald, och därför kan modellen ha fel på ett sätt som Sugarscape inte
kan. Den delar Epsteins provfråga men ställer den hårdare: inte "kan det
växa fram" utan "växer det fram med verklighetens tal".

---

## 10.4 Forest gap models and vegetation models

**I allmänhet.**

- **Luckan.** Alex Watt, "Pattern and process in the plant community", 1947
  (`watt-1947`; bara bibliografiskt belagd). [allmän kunskap — ej
  verifierat mot artikeln: växtsamhället som en mosaik av fläckar i olika
  faser, där en fläck öppnas, växer igen och åldras.] I skogen är fläcken
  luckan efter ett fallet träd.
- **JABOWA.** Sommaren 1970 samarbetade Yale-ekologer från Hubbard
  Brook-studien i New Hampshires vita berg med IBM:s forskningsavdelning.
  Daniel Botkin, James Janak och James Wallis skrev ett program som lät den
  olikåldriga blandskogen växa på studiens provytor om 10 × 10 meter
  (`botkin-1972ibm`, sammanfattningen; namnet är författarnas initialer).
  Varje träds årliga tillväxt beror på art, storlek och det ljus trädet får
  när ytans träd delar på det; ståndorten kommer in genom värmesumman
  (graddagar), markfukten under växtsäsongen och hur stenig ytan är.
  Den ekologiska uppföljningen kom i *Journal of Ecology* samma
  år (`botkin-1972`).
- **Det listiga i konstruktionen.** Träden har ingen plats inom ytan. Ytan
  är vald så liten att allt på den är grannar, och konkurrensen räknas i
  höjdled: bladytan summeras per höjdklass, och ljuset på varje höjd följer
  Beer–Lamberts lag (`huston-1992`). Modellen var byggd för att ge samma
  slags tal som skogsinventeringen: diametrar och tillväxt hos enskilda
  träd.
- Huston skrev tjugo år senare att modellen "beskrevs i en stor tidskrift
  och sedan ignorerades av de flesta ekologer", att den skilde sig radikalt
  från tidens låd- och pilmodeller, och att den hade hyllats som ett stort
  bidrag om den uppfunnits på nytt 1991 (`huston-1992`, inledningen; läst i
  förtrycket). Den räknas som den första stora individbaserade modellen
  (`deangelis-2014`).
- **FORET och släktet.** Herman Shugart och Darrell West vid Oak Ridge
  flyttade 1977 idén till Appalachernas lövskog och prövade den på
  kastanjedödens följder (`shugart-1977`; titeln säger det, artikeln är
  bara bibliografiskt belagd via två referenslistor, se noten). Stommen
  angav "FORET (Shugart)" utan år och medförfattare. Deras översikt 1980
  beskriver klassen *gap models*: konkurrensen räknas i en begränsad
  rumsenhet, en lucka efter ett kronträd eller en provruta, trädens läge
  följs inte, och skuggningen räknas ur bladytans höjdprofil
  (`shugart-1980`, s. 310; försök med bestånd om 1/12 hektar i fig. 2).
  Bara bibliografiskt belagda: Shugarts bok *A Theory of Forest Dynamics*
  (`shugart-1984`), Bugmanns översikt (`bugmann-2001`) och SORTIE, med
  parametrar skattade ur fältmätningar (`pacala-1996`).
- **Från provyta till planet.** *Dynamiska globala vegetationsmodeller*
  räknar jorden i rutor, och i varje ruta ett litet antal *funktionella
  växttyper* i stället för arter. LPJ (Lund–Potsdam–Jena; `sitch-2003`) har
  tio växttyper; fotosyntes, avdunstning och markvatten räknas per dygn,
  växtlighetens struktur och typernas tätheter per år, och hela jorden i
  rutor om en halv grad (`sitch-2003`, sammanfattningen). Belagda
  till titel och bibliografi: IBIS (`foley-1996`), jämförelsen av sex
  sådana modeller (`cramer-2001`) och *Nature*-artikeln om att kolets
  återkoppling skyndar på uppvärmningen i en kopplad klimatmodell
  (`cox-2000`).
- **Individerna kommer tillbaka.** Ben Smith, Colin Prentice och Martin
  Sykes ställde 2001 två modeller med samma fysiologi mot varandra: LPJ,
  som räknar populationer av växttyper över rutans yta utan enskilda
  plantor, och GUESS, som låter enskilda träd växa och skugga varandra på
  tio oberoende småytor, var och en ungefär så stor som ett stort träds
  inflytande på grannarna (`smith-2001`, sammanfattningen och modellbeskrivningen; tio ytor enligt försöksuppställningen).
  Gräs räknas inte som individer ens där. Det är luckmodellen inuti
  vegetationsmodellen (LPJ-GUESS; kväve tillkom 2014, `smith-2014`).
  Ecosystem Demography-modellen (`moorcroft-2001`) och översikten av
  växtdemografi i jordsystemmodeller (`fisher-2018`) hör hit.
- **Mark- och produktionsmodeller** som nep-process lånar ur: CENTURY för
  markens organiska material i präriens gräsmarker (`parton-1987`),
  MODIS-algoritmen MOD17 för produktion (`running-2015`) och
  gräsmarksmodellen BASGRA (`hoglind-2016`). De behandlas där de används, i
  kapitel 16–19. [Stommens "FAO:s grödmodeller" preciseras inte här; FAO 56
  och FAO 66 finns i `references.bib` som `allen-1998` och `steduto-2012`.]
- **Madingley.** 2013 skrev Drew Purves och sex kolleger i *Nature* att det
  var dags att modellera allt liv på jorden (`purves-2013`): ekologin
  behövde *allmänna ekosystemmodeller*, motsvarigheten till
  klimatforskningens cirkulationsmodeller. Prototypen byggdes av Microsoft
  Researchs grupp för beräkningsekologi i Cambridge tillsammans med FN:s
  miljöprograms övervakningscentrum UNEP-WCMC. (Innehållet belagt via
  förlagets sammanfattning och Microsofts pressmeddelande 17 januari 2013,
  inte via fulltexten.) Året därpå kom modellen (`harfoot-2014`):
  - Djuren räknas som *kohorter*: en grupp organismer i samma ruta med
    identiska egenskaper. Att följa varje individ vore ogörligt. Varje ruta
    såddes med omkring tusen kohorter, och kohorter slås ihop när de blir
    fler än ett valt tak.
  - Det finns inga arter. En kohort har ett födosätt (växtätare, allätare,
    köttätare), är jämnvarm eller växelvarm, förökar sig en eller flera
    gånger, och har en kroppsmassa mellan 10 mikrogram och 150 ton.
  - Växterna är *förråd*, inte individer: blad på land, växtplankton i
    havet.
  - Processerna är ätande, ämnesomsättning, tillväxt, fortplantning,
    spridning och död. Tidssteget är en månad i tusenårskörningarna,
    rutorna en eller två grader.
  - Ur det uppstår en vanlig biomassapyramid på land (växtätarnas biomassa
    0,98 procent av växternas i fokusrutan, mot uppmätt 0,93) och en omvänd
    i havet.
  - Författarna räknar själva upp bristerna: ingen människa, inget
    sötvatten, inga nedbrytare, ingen stökiometri, för hög dödlighet hos
    stora djur och ont om data att pröva mot. (Allt enligt `harfoot-2014`.)
  - Modellen används, till exempel för vad som händer när stora rovdjur
    (över 21 kg) tas bort (`hoeks-2020`), och finns som R-paket
    (`hoeks-2021`). [ej verifierat: namnets ursprung.]

**Var nep-process står.** Här finns de närmaste släktingarna. Av
luckmodellerna har nep-process själva greppet: plantor som individer som
skuggar varandra i höjdled med Beer–Lamberts lag (kapitel 17), och modellens
cell är av en händelse lika stor som JABOWA:s provyta, 100 kvadratmeter. Mot
vegetationsmodellerna skiljer sig nep-process i tre avseenden: den har
varken arter eller funktionella växttyper utan ärvda drag hos varje planta,
den räknar ett landskap på 6,5 kvadratkilometer och inte en planet, och den
är inte byggd för prognos. Mot Madingley är skillnaden nästan spegelvänd:
Madingley har djuren som kohorter och växterna som förråd över hela jorden
i månadssteg, nep-process har både plantor och djur som individer med arv i
ett landskap i timsteg, med vatten och kväve som egna kretslopp. Madingley
saknar stökiometri; nep-process har kväve men bara kväve. Det nep-process
lägger till är ALife:s ambition: kategorier som ettårig och flerårig, ört
och träd, ska falla ut ur allokering och struktur, inte deklareras
(kapitel 26).

**Friheter.** Jämförelsen är med publicerade modeller i den form källorna
beskriver; senare versioner kan ha fyllt luckor som nämns här.

---

## 10.5 ODD: describing a model

**I allmänhet.**

- **Problemet.** En ekvationsmodell ryms på en rad. En individbaserad modell
  är ett program, och beskrivningarna i artiklarna var svåra att skriva och
  läsa och ofta ofullständiga, så att modellen inte gick att bygga om. Det
  bryter mot kravet att material och metod ska anges så att resultatet kan
  upprepas (`grimm-2020`, 1.2–1.3).
- **Protokollet.** 2006 föreslog Volker Grimm och 27 medförfattare ett
  standardprotokoll, ODD: *Overview, Design concepts, Details*
  (`grimm-2006`). Det utvecklades och prövades av de 28 modellerarna, och
  nitton exempel låg i en nätbilaga (artikelns sammanfattning). Det
  uppdaterades 2010 (`grimm-2010`), då byggt på bruket i mer än femtio
  publikationer, och 2020 (`grimm-2020`); den senare står i *JASSS*, inte i
  *Ecological Modelling*.
- **De sju delarna** (`grimm-2020`): översikten är (1) syfte och mönster,
  (2) entiteter, tillståndsvariabler och skalor, (3) processöversikt och
  schemaläggning; sedan (4) designbegreppen; och detaljerna är (5)
  initiering, (6) indata och (7) delmodeller. Designbegreppen är elva;
  bland dem emergens, anpassning, mål, lärande, förutsägelse, förnimmelse
  och kollektiv. [De återstående fyra står i artikelns figur 1 och lästes
  inte ut här.]
- **Vad 2020 års version lade till:** "mönster" i del 1, en valfri
  motivering under varje del, en sammanfattande ODD för artikelns
  huvudtext, nästlade ODD för stora delmodeller, och råd om att koppla
  beskrivningen till koden (`grimm-2020`). En typisk ODD är 5–10 sidor, en
  stor över 30–40.
- **Genomslaget.** Den 6 november 2019 hade 2006 års artikel 2 258
  citeringar i Google Scholar och 2010 års 1 783; starkast är bruket i
  ekologin (`grimm-2020`).
- **Mönsterorienterad modellering.** I *Science* 2005 beskrev Grimm och nio
  medförfattare en samlad strategi för att bygga, pröva och analysera
  modeller underifrån, hämtad ur ekologin (`grimm-2005`,
  sammanfattningen). Man börjar med en uppsättning mönster iakttagna på
  flera skalor och nivåer; en modell ur vilken de uppstår bör innehålla
  rätt mekanismer. Mönstren används för att avgöra vilka skalor, entiteter
  och processer modellen behöver, för att välja mellan alternativa
  delmodeller och för att hitta parametervärden (`grimm-2012`,
  sammanfattningen; `wiegand-2003` är en föregångare, bara bibliografiskt
  belagd).
- **Framtiden enligt DeAngelis och Grimm:** standardiserade, prövade
  delmodeller som byggstenar, och efter uppbyggnaden en "nedmontering" där
  modellen förenklas för att se vilka processer som bar utfallet
  (`deangelis-2014`). Deras slutrad travesterar Dobzhansky: ingenting i
  ekologin är begripligt utom i ljuset av individen.

**Var nep-process står.** Projektet använder inte ODD (underlaget till
kapitel 6). Samma arbete görs av andra dokument: ett grunddokument per
område med statusord på varje avsnitt (*Byggt*, *Mätt*, *Beslutat*,
*Förslag*, *Falsifierat*), scenariofilens anatomi och en krönika över varje
ändring. Mätt mot ODD:s sju delar finns det mesta av 2–7 men utspritt, och
del 1 ("syfte och mönster") är den svagaste: modellen svarar inte på en
enda fråga. Mönsterorienterad modellering görs däremot i praktiken utan att
kallas så: florans facittabell ställer produktion, rotandel,
bladarealindex, ljus vid marken, kväve, vattnets pris och årstid mot
verkligheten i en och samma tabell (underlaget till kapitel 1, avsnitt 1.2),
och den visar just det metoden är till för: vattnets pris stämmer medan
bladarealindex är en tiondel av det verkliga. En ODD för nep-process är
oskriven.

**Friheter.** Bedömningen mot ODD:s delar är gjord i det här underlaget,
inte i något grunddokument.

---

## Figurer

| id | figur | typ | bredd | underlag | läge |
|---|---|---|---|---|---|
| 10.1 | Lotka–Volterra: byte och rovdjur mot tiden, och samma bana som sluten kurva i fasplanet; en andra kurva med "fiske" som visar att bytets medeltal stiger | diagram | 1 spalt | ekvationerna ovan (`ginoux-2017`, ekv. 3) | går att rita själv (räknas på några rader) |
| 10.2 | Daisyworld: planetens temperatur och de två blommornas yta mot solens styrka, med den döda planetens kurva streckad | diagram | 1 spalt | `watson-1983`, ekv. 1–7 och parametrarna i figurtext 1 | går att rita själv ur ekvationerna; originalets fig. 1d kräver rättighet |
| 10.3 | Sugarscape: de två sockerbergen med agenter, och förmögenhetens sneda fördelning som staplar | schema + diagram | 1 spalt | reglerna G, M och R | går att rita själv efter egen körning; bokens bilder kräver rättighet |
| 10.4 | Luckmodellens provyta: 10 × 10 m sedd från sidan, träd i höjdklasser, ljuset som avtar nedåt | schema | 1 spalt | `botkin-1972ibm`, `huston-1992` | måste ritas (egen teckning) |
| 10.5 | Vad som är individ och hur stor världen är: Lotka–Volterra (ingen individ), LPJ (växttyp per ruta), JABOWA och GUESS (träd), Madingley (djurkohorter, växtförråd), nep-process (plantor och djur), mot rumslig skala från provyta till planet | schema | 2 spalter | avsnitt 10.1–10.4 | måste ritas (egen) |
| 10.6 | ODD:s sju delar som en spalt, med nep-process dokument bredvid | schema | 1 spalt | `grimm-2020`; dokumenttabellen i CLAUDE.md | måste ritas (egen; ODD-artikelns figur 1 bör inte kopieras utan att licensen kontrollerats) |

## Ännu inte i modellen

- En ODD-beskrivning och en uttalad lista över de mönster modellen ska
  återge (ODD del 1).
- Rovdjur som egen nisch, så att Lotka–Volterra-frågan alls kan ställas
  (underlaget till kapitel 1).
- Reglering av faunan (kapitel 26).

## Rättat i stommen

- Lotka: ekvationerna är från 1920 (`lotka-1920`), boken från 1925.
- Volterra 1926 är två publikationer (Lincei-avhandlingen och
  *Nature*-artikeln 16 oktober); den engelska fulltexten kom 1928.
- JABOWA är två artiklar 1972 (IBM-tidskriften och *J. Ecol.*).
- "FORET (Shugart)" är Shugart & West 1977.
- Sugarscape-boken: Brookings Institution Press *och* MIT Press.
- ODD 2020 står i *JASSS* 23(2): 7, inte i *Ecological Modelling*.
- "CENTURY (Parton 1987)" är Parton, Schimel, Cole & Ojima 1987
  (`parton-1987`, redan i `references.bib`).
- Purves m.fl. 2013 har sju författare; Harfoot m.fl. 2014 nio.

## Källor i kapitlet

Nya, i `partII-1012.bib`: `lotka-1920`, `lotka-1925`, `volterra-1926`,
`volterra-1928`, `ginoux-2017`, `kingsland-1985`, `huston-1992`,
`deangelis-1992`, `judson-1994`, `uchmanski-1996`, `grimm-1999`,
`grimm-2005book`, `grimm-2010`, `grimm-2012`, `grimm-2020`,
`deangelis-2014`, `scheffer-1995`, `wiegand-2003`, `lovelock-1972`,
`lovelock-1974`, `wood-2008`, `lenton-2001`, `kirchner-1989`,
`schelling-1971`, `axtell-2002`, `holland-1995`, `watt-1947`,
`botkin-1972ibm`, `shugart-1977`, `shugart-1980`, `shugart-1984`,
`bugmann-2001`, `pacala-1996`, `sitch-2003`, `smith-2001`, `smith-2014`,
`foley-1996`, `cramer-2001`, `cox-2000`, `moorcroft-2001`, `fisher-2018`,
`purves-2013`, `harfoot-2014`, `hoeks-2020`, `hoeks-2021`.

Redan i `references.bib`: `parton-1987`, `running-2015`, `hoglind-2016`,
`allen-1998`, `steduto-2012`, `monsi-1953`. Redan i `book-extra.bib`:
`botkin-1972` (*J. Ecol.*-artikeln), `huston-1988`, `grimm-2005`
(*Science*-artikeln), `grimm-2006`, `epstein-1996`, `epstein-1999`,
`watson-1983` (fulltexten läst i det här passet).

Sekundärkällor på webben som bär sakuppgifter om Sugarscape och Madingley
(inte bib-poster):

- Leigh Tesfatsions recension av Epstein & Axtell:
  https://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/epaxrev.pdf
  (kapitelinnehåll, Object Pascal, cd-rom, "can you grow it?"; anger xv +
  208 s.).
- Brookings sida om boken:
  https://www.brookings.edu/books/growing-artificial-societies/ (förläggare,
  2050-projektet, 1 oktober 1996).
- Alan Isaacs kursanteckningar:
  https://subversion.american.edu/aisaac/notes/sugarscape.html (rutnät,
  parametrar, reglerna G, M, R; hänvisar till bokens s. 33).
- Microsofts pressmeddelande 17 januari 2013:
  https://blogs.microsoft.com/green/2013/01/17/microsoft-research-tackles-ecosystem-modeling/

Inte belagt och utanför bib-filen: Volterras Lincei-avhandling (volym);
Lotkas och Volterras brev i *Nature* 1927 (119: 12–13; Crossref har posten
doi 10.1038/119012b0 under Volterras namn); D'Anconas egen avhandling 1926
och hans procenttal; Doolittle 1981 och Dawkins 1982 som Gaia-kritiker;
Lovelock 1982 (Daisyworlds första beskrivning); Madingley-namnets ursprung;
Sugarscapes rutnätsstorlek mot boken; Echos innehåll.
