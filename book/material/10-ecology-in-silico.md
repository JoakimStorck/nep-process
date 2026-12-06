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


---

# Kapitel 10 (Ecology in the Computer) — källpass 6 december 2026

Kapitlet: `book/chapters/10-ecology-in-silico.tex` (243 rader, läget vid läsningen).
Arbetsfiler: `k10/` (textutdrag i `k10/txt/`, hämtlogg `k10/hamtlogg-k10.tsv`, Crossref- och OpenAlex-svar i `k10/cr/`, hämtade filer i `k10/dl/`).
Sidnummer är källans tryckta sidor där inget annat sägs. Inget under projektträdet är ändrat utom sex nya pdf:er i `refs/inkommande/` (lotka-1925, huston-1992, sitch-2003, cramer-2001, smith-2001, shugart-2018).

Kapitlet citerar 40 nycklar (uttagna ur .tex-filen). Modellrutorna (rad 178–201, 226–238) är inte prövade.

Lokala filer som redan fanns i `refs/inkommande/` under annat namn än nyckeln och som är samma verk (kontrollerat mot titelsidan):

| nyckel | fil i `refs/inkommande/` |
|---|---|
| huston-1988 | `New_computer_models_unify_ecological_the.pdf` (JSTOR-kopia, BioScience 38(10):682–691) |
| watson-1983 | `Biological homeostasis of the global environment the parable of Daisyworld.pdf` (Tellus 35B:284–289) |
| botkin-1972 | `Some_Ecological_Consequences_of_a_Comput.pdf` (JSTOR-kopia, J. Ecol. 60(3):849–872) |
| grimm-2006 | `1-s2.0-S0304380006002043-main.pdf` (Ecol. Modelling 198:115–126) |
| epstein-1999 | `epstein-complexity-1999.pdf` (Complexity 4(5):41–60) |

`Lotka-ELEMENTSPHYSICALBIOLOGY-1926.pdf` är **inte** boken utan en recension i Science Progress 21(82), 1926, s. 341–343; den är inte använd.

---

## 1. Redan citerade källor, ställe för ställe

### lotka-1920 — post (PNAS; Europe PMC svarade 403, inte hämtad)
- **Rad 19–21** ("Alfred Lotka came to predators and prey from chemistry. In 1920 he showed that two coupled 'species' obeying the chemist's law of mass action give oscillations that do not die out") — **EJ PRÖVAD mot originalet.** Det som går att belägga i andra hand, ur Lotkas egen bok (lotka-1925, läst):
  - s. 90, not 8: "The purely periodic solutions have been discussed by the author in Proc. Natl. Acad. Sci., 1920, vol. 7, p. 410. The writer, however, at that time overlooked the existence also of the other types of solution, and also stated that the period of oscillation is independent of initial conditions. This is an error which he takes the present opportunity to correct." (Lotka skriver "vol. 7"; Crossref har vol. 6, vilket är rätt för 1920.) [läst i fulltext, andra hand om 1920 års artikel]
  - s. 92: "Another case, leading to equations of the same form, had been previously treated by the writer, namely the following: A species S₂ feeds on a species S₁, which, in turn feeds on some source presented in such large excess that the mass of this source may be considered constant". Det är alltså en art som äter en annan som äter ur ett överflöd; "rovdjur och byte" i kapitlets mening är det inte uttryckligen. [läst i fulltext, andra hand]
  - Orden "law of mass action" och "undamped" hör till titeln på en **annan** artikel från samma år: Lotka, "Undamped oscillations derived from the law of mass action", J. Am. Chem. Soc. 42(8):1595–1599 (Crossref 10.1021/ja01453a010; ny post `lotka-1920b`, bara bibliografiskt belagd). Kapitlets mening beskriver den artikeln men hänvisar till PNAS-artikeln. [bara bibliografiskt belagd]
  - "came … from chemistry": **GÅR INTE ATT FINNA** i någon läst källa. Förordet i lotka-1925 säger bara "the first plan of the work was laid about 1902, in the author's student days in Leipzig" och att arbetet slutfördes vid Johns Hopkins, Department of Biometry and Vital Statistics. [läst i fulltext]

### lotka-1925 — fulltext (höjd från post; lästa ställen: titelsida, förord, s. 88–92)
Fil: Internet Archives egen skanning `elementsofphysic0000alfr` (inte åtkomstbegränsad), sparad som `refs/inkommande/lotka-1925.pdf` (24,8 MB); OCR-texten i `k10/txt/lotka-1925.txt`.
- **Rad 21–22** ("in 1925 he built the idea into a book") — **STÄMMER.** Titelsidan: "ELEMENTS OF PHYSICAL BIOLOGY by ALFRED J. LOTKA, M.A., D.Sc. … Baltimore, Williams & Wilkins Company, 1925 … Published February, 1925". Kapitel VIII ("Fundamental equations of kinetics"), s. 88–90: värd och parasit hos insekter, ekv. (27) och (29): dN₁/dt = N₁(r₁ − αN₂), dN₂/dt = N₂(k′αN₁ − d₂); "a family of closed curves is obtained … The course of events represented by these curves is evidently a cyclic or periodic process" (s. 89–90). [läst i fulltext]
- Förbehåll som boken själv gör, s. 92: när termerna av högre grad tas med "the system of closed curves in figure 13 is replaced by a spiral winding about the second equilibrium point … The process is still oscillatory, but, in general, it is the nature of a damped oscillation." "Oscillations that do not die out" gäller alltså den förenklade behandlingen. [läst i fulltext]
- Bokens fall är värd–parasit (efter W. R. Thompson, s. 92) och "a species S₂ feeds on a species S₁"; orden predator/prey står på andra ställen i boken (s. ej genomgångna). [läst i fulltext]

### ginoux-2017 — fulltext
Fil: `refs/inkommande/ginoux-2017.pdf` (fanns; arXiv:1808.05117v1, sidnumren nedan är arXiv-versionens).
- **Rad 22–23** ("Vito Volterra arrived at the same equations from a question about fish") — **STÄMMER.** S. 3: "Volterra's interest in problems of equilibria between animal species in ecosystems was prompted by his son-in-law, zoologist Umberto D'Ancona, who for some years had been dealing with statistics on fishing in the northern Adriatic Sea." [läst i fulltext]
- **Rad 23–24** ("The zoologist Umberto D'Ancona, who was to marry Volterra's daughter") — **GÅR INTE ATT FINNA** vad gäller tidsordningen. Ginoux säger bara "his son-in-law" (sammanfattningen och s. 3), inget årtal för giftermålet och inget namn på dottern. Underlagets "gifte sig med hans dotter Luisa 1926" har ingen läst källa. [läst i fulltext]
- **Rad 24–27** ("statistics from the fish markets of the upper Adriatic for 1905–1923 … the share of sharks and rays in the catch had risen during the war, when the fishing boats lay in harbour") — **STÄMMER i sak, skärpt på tre ställen.** S. 3: "These data involved the percentage of predatory fish (Selachians) caught in three Italian ports, Trieste, Fiume (now Rijeka) and Venice, during the period 1905-1923. They proved that during the period 1915-1920, when fishing was less intense because of the war, there had been a relative increase in the Selachians." (a) Källan säger fångst i tre hamnar, inte "fish markets". (b) Den säger "less intense", inte att båtarna låg i hamn. (c) Den säger "Selachians"/"predatory fish"; "sharks and rays" är en riktig men egen översättning. Perioden 1915–1920 sträcker sig förbi kriget. [läst i fulltext]
- **Rad 27–28** ("He asked Volterra for a mathematical explanation") — **AVVIKER lätt.** S. 4: "According to D'Ancona's hypothesis, fishing disturbed the natural balance between species … D'Ancona turned to Volterra, asking him to find a mathematical proof of his hypothesis." D'Ancona hade alltså redan förklaringen och bad om ett matematiskt bevis för den. [läst i fulltext]
- **Rad 28–30** ("Volterra answered in 1926, at length in Italian and briefly in Nature", med volterra-1926, volterra-1928) — **STÄMMER, i andra hand.** S. 4: "In 1926 Volterra published a reply in Italian [29] … He then presented his results in English and, in more detailed and complete form, in French [30, 31, 32]." S. 10: "While the original Italian version of Volterra's study [29] comprised 84 pages, the very first English translation published in the prestigious journal Nature [30] was only two pages long … by 1928 there was an integral English translation of the original Italian text by Volterra [31]". Ref. 29: "Variazioni e fluttuazioni del numero d'individui in specie animali conviventi, Mem. Acad. Lincei III, 6, 31-113 (1926)"; ref. 30: Nature CXVIII, 1926, s. 558–560; ref. 31: Journal du Conseil III(1), 1928, s. 3–51, översatt av Mary Evelyn Wells. Observera: nyckeln volterra-1928 är 1928 års engelska översättning, inte den italienska avhandlingen från 1926, som saknar post (se avsnitt 7). Ginoux säger "two pages" i texten men ger s. 558–560 i referensen. [läst i fulltext; originalen ej lästa]
- **Rad 32–34** (bytet växer utan gräns, rovdjuret dör ut, mötena proportionella mot produkten) — **STÄMMER.** S. 4: "the prey N₁(t), would undergo a Malthusian growth if it were alone. The second, the predator N₂(t), feeds exclusively on the first and in the absence of prey will gradually wear out and disappear … the number of encounters between them is proportional to the product of the number of individuals composing them". Ekv. (3). [läst i fulltext]
- **Rad 35–38** (lagen om medelvärdenas rubbning; "Fishing favours the prey, and a halt to fishing favours the sharks") — **STÄMMER.** S. 4, citat ur volterra-1928 s. 20: "If an attempt is made to destroy the individuals of the two species uniformly and in proportion to their number, the average of the number of individuals of the species that is eaten increases and that of the individuals of the species feeding upon the other diminishes". S. 5: "A decrease in fishing favours the more voracious species at the expense of the other." [läst i fulltext; Volterra-citatet andra hand]
- Prioriteten, som kapitlet inte tar upp men underlaget gör: s. 3: "The paternity of the first model … was the subject of a quarrel between Alfred J. Lotka [18] and Vito Volterra … It has been established that the merit of the development of the first model of predator-prey type applied to a biological situation is Volterra's." Detta är Ginoux bedömning (efter Giorgio Israel); lotka-1925 s. 88–92 har ekvationer av samma form för värd och parasit, utgivna i februari 1925. [läst i fulltext; jämförelsen egen iakttagelse]

### volterra-1926, volterra-1928 — post (Nature och OUP stängda enligt OpenAlex; inte försökta)
- **Rad 28–30** — se ginoux-2017 ovan. **Originalen EJ PRÖVADE**; räknas som ett ställe med domen STÄMMER i andra hand.

### huston-1988 — fulltext (höjd från sammanfattning)
Fil: `refs/inkommande/New_computer_models_unify_ecological_the.pdf` (fanns). Lästa ställen: s. 682–683 och referenslistan.
- **Rad 42–49** ("In 1988 Michael Huston, Donald DeAngelis and Wilfred Post, at Oak Ridge National Laboratory, argued under the title 'New computer models unify ecological theory' that such models break the first principles of biology: they lump many organisms into one variable, although every individual differs from the others, with a behaviour and a physiology that follow from its own combination of inheritance and environment") — **STÄMMER.** S. 682: "Most mathematical models in ecology … are based on assumptions that violate two of the basic tenets of biology. First, models often combine many individual organisms and assume that they can be described by a single variable, such as population size. This procedure violates the biological principle that each individual is different, with behavior and physiology that result from a unique combination of genetic and environmental influences. Second, most models do not distinguish among organisms' locations. Each individual is assumed to have an equal effect on every other individual. This assumption violates the biological principle that interactions are inherently local." Författarrutan s. 682: "research staff members of the Environmental Sciences Division, Oak Ridge National Laboratory, Oak Ridge, TN". [läst i fulltext]
- Den andra grundsatsen (lokala växelverkningar) är precis det kapitlets rad 42 säger med "everyone meets everyone"; underlagets "[ej verifierat i ordalydelse]" är därmed löst. [läst i fulltext]
- **Rad 49–50** ("The models they pointed to instead followed individuals") — **STÄMMER.** S. 682: "Here we present a synthesis of recent work using models based on individual organisms rather than on populations or more highly aggregated state variables." [läst i fulltext]

### deangelis-1992, judson-1994, grimm-1999 — post (bok; Elsevier stängt)
- **Rad 50–51** ("A workshop, an anthology and a series of reviews followed") — **STÄMMER i andra hand för workshopen och antologin; översikterna bara belagda till titel.** deangelis-2014 s. 2: "began to increase rapidly in the 1990s, especially following a 1990 workshop that reviewed these models [8]" med ref. 8 = DeAngelis & Gross, *Individual-Based Models and Approaches in Ecology*, 1992. huston-1992 (förtrycket) bär konferensnumret CONF-9005211, alltså maj 1990. judson-1994 och grimm-1999 är inte lästa; grimm-1999 återges i deangelis-2014 s. 2 ("Grimm [30] noted the preponderance of pragmatic individual-based models"). [andra hand]

### grimm-2005book — post
- **Rad 51–52** ("in 2005 the first monograph") — **STÄMMER i andra hand.** deangelis-2014 s. 3: "the publication of the first monograph on individual-based modeling and ecology [45]". Grimm är medförfattare till både boken och omdömet. [andra hand]

### deangelis-2014 — fulltext
Fil: `refs/inkommande/deangelis-2014.pdf` (fanns). Hela artikeln läst (6 sidor).
- **Rad 52–54** ("Fisheries biology was early; a later count found more than a hundred individual-based models of fish") — **STÄMMER.** S. 2: "One area of early use of individual-based models was modeling the recruitment in fish populations … DeAngelis and Mooij [15] counted over 100 fish-oriented individual-based models in a review of the literature." Räkningen är alltså DeAngelis & Mooij 2005 (nyckeln `deangelis-2005` finns redan i book-extra.bib). [läst i fulltext]
- **Rad 134–135** ("It is now counted as the first major individual-based model") — **AVVIKER lätt.** S. 1: "The first major use of an individual-based model was that of JABOWA [1], a 'gap-phase replacement' model, which described a succession of tree communities in gaps created in forests due to the death of a canopy tree (typically 1000 m2)". Källan säger första större *användningen*. Se också shugart-2018 i avsnitt 2: skogsbruket hade individträdsmodeller från 1964. Källans "typically 1000 m2" gäller luckan, inte JABOWA:s provyta (100 m², se botkin-1972). [läst i fulltext]
- **Rad 240–242** ("DeAngelis and Grimm end a survey of the field by adapting a famous line about evolution: nothing in ecology makes sense except in the light of the individual") — **AVVIKER lätt i ordföljden; saken stämmer.** S. 4, artikelns sista mening: "Paraphrasing Dobzhansky [66], it can be said that: 'Nothing makes sense in ecology except in the light of the individual'." Kapitlet har "nothing in ecology makes sense" (Dobzhanskys ordföljd, inte DeAngelis och Grimms). Kapitlet sätter inga citattecken, men ordföljden bör följa källan om meningen ska läsas som deras. "Famous" står inte i källan. [läst i fulltext]

### lovelock-1972, lovelock-1974 — post (Elsevier stängt; Tellus-värden svarade inte)
- **Rad 58–59** ("James Lovelock had argued since 1972 that life keeps the surface of the Earth habitable") — **EJ PRÖVAD.** Bara titlarna är belagda ("Gaia as seen through the atmosphere", 1972; "Atmospheric homeostasis by and for the biosphere: the Gaia hypothesis", 1974).

### wood-2008 — sammanfattning (Southamptons arkiv svarade 401)
- **Rad 59–62** ("The objection was that a planet which regulates itself seems to require a purpose. Daisyworld was his reply, a model made to show that regulation can be a property that simply arises") — **STÄMMER mot sammanfattningen.** "Its original form was introduced by James Lovelock as a defense against criticism that his Gaia theory of the Earth as a self-regulating homeostatic system requires teleological control rather than being an emergent property." (Crossref, `k10/cr/wood-2008-abstract.txt`.) [läst sammanfattningen]

### watson-1983 — fulltext (höjd från post)
Fil: `refs/inkommande/Biological homeostasis of the global environment the parable of Daisyworld.pdf` (fanns). Hela artikeln läst (s. 284–289).
- **Rad 64–65** ("Andrew Watson and Lovelock imagined a planet with two kinds of daisy, black and white") — **STÄMMER, med förbehåll om vem som var först.** Sammanfattningen s. 284: "we chose to develop a model of an imaginary planet having a very simple biosphere. It consisted of just two species of daisy of different colours and was first described by Lovelock (1982)." Modellen är alltså Lovelocks, tidigare beskriven av honom ensam; referenslistan (s. 289) har posten som "Lovelock, J. E. 1983. Gaia as seen through the atmosphere. In *Biomineralization and biological metal accumulation*" (årtalen 1982/1983 skiljer sig inom artikeln). S. 285: "we will refer to them as 'black' and 'white' though the black daisies need not be perfectly black". [läst i fulltext]
- **Rad 65–66** (albedo en halv, en fjärdedel, tre fjärdedelar) — **STÄMMER.** S. 285: "with values typically 0.75, 0.5 and 0.25"; figurtext 1 (s. 287): "albedo of bare ground, 0.5 … black daisies, albedo 0.25 … white daisies, albedo = 0.75". [läst i fulltext]
- **Rad 66–67** ("The daisies grow best at 22.5 °C and not at all below 5 or above 40") — **STÄMMER.** Ekv. (3), s. 285: β = 1 − 0.003265 (22.5 − T)², "which is zero when the local temperature T is 5 °C and 40 °C and has a maximum value of one when T equals 22.5 °C". Det är den *lokala* temperaturen vid blomman. [läst i fulltext]
- **Rad 67–70** (svarta varmare, gynnas i kyla, värmer; vita tvärtom) — **STÄMMER.** S. 287, avsnitt 4: "Black daisies are warmer than white, and tend therefore to be favoured by cooler mean temperatures, yet an increase in the numbers of black daisies tends to warm the planet. The same goes in reverse for the white daisies." [läst i fulltext]
- **Rad 70–72** ("nowhere in the system is there a temperature to aim at") — **STÄMMER.** S. 286: "the daisies will respond to a perturbation by restoring their local temperatures to prefixed values, despite the fact that no physically real reference temperature exists within the system." [läst i fulltext]
- **Rad 72–74** ("as the sun is slowly made brighter the planet's temperature stays near the daisies' optimum over a wide range, where a dead planet would simply grow hotter") — **STÄMMER.** S. 286: "the curves show the effect of increasing the luminosity slowly … the dotted curves show the temperature of the planet without life"; s. 287: "the daisies can successfully homeostat the temperature over a wide range of luminosities". Källan går längre än kapitlet: med båda arterna *sjunker* planetens temperatur när solen blir starkare (s. 286–287: "verifies our prediction of a decrease in effective temperature with increasing luminosity"). Intervallets gränser står bara i fig. 1 och är inte avlästa. [läst i fulltext]
- **Rad 79–82** ("They were not trying to model the Earth, they wrote, but a fictional world that displays clearly a property they believed important for the Earth; the title of the paper calls it a parable") — **STÄMMER, nästan ordagrant.** S. 284: "But let the reader be warned in advance: we are not trying to model the Earth, but rather a fictional world which displays clearly a property which we believe is important for the Earth." Titeln: "… the parable of Daisyworld". S. 288: "Extrapolation from daisyworld to the earth is, to say the least, rather tenuous at this stage." [läst i fulltext]

### epstein-1996 — sammanfattning enligt kallor.tsv (boken ej läst, ingen fri fil)
- **Rad 87–88** ("In 1996 Joshua Epstein and Robert Axtell published *Growing Artificial Societies*") — **STÄMMER** (post; Crossref). [bara bibliografiskt belagd]
- **Rad 88–95** (rutnätet, två sockerberg med en dal, syn, metabolism och förråd, återväxt en enhet per steg, går till närmaste fria ruta med mest socker, dör vid noll) — **EJ PRÖVAD.** Boken är inte läst. Det enda som en läst källa bär är synen: epstein-1999 s. 47: "vision (the distance they can see in foraging for sugar)". [andra hand för synen; resten ej verifierat mot källan]
- **Rad 98–100** ("a skewed distribution of wealth, with a few rich agents and most near where they started, patterns of migration, and a carrying capacity that depends on the sugar") — **STÄMMER i andra hand för förmögenhetsfördelningen, resten EJ PRÖVAD.** epstein-1999 s. 42 och 46: "right-skewed wealth distributions (Epstein and Axtell, 1996)". "Most near where they started", vandringsmönstren och bärförmågan är inte belagda i någon läst källa. [andra hand]
- **Rad 101–102** ("Later chapters add sexual reproduction with inheritance, culture, combat and trade") — **STÄMMER i andra hand för innehållet, inte för kapitelindelningen.** epstein-1999 s. 47: "in the agent-based model Sugarscape (Epstein and Axtell, 1996), each individual agent has simple local rules governing movement, sexual reproduction, trading behavior, combat, interaction with the environment, and the transmission of cultural attributes and diseases"; arvet (av socker) s. 47: "inheritance—the social convention of passing on accumulated sugar wealth to offspring"; synen ärvs "by strictly Mendelian (one locus-two allele) genetics". [andra hand]

### epstein-1999 — fulltext (kallor.tsv har "sammanfattning"; höjd)
Fil: `refs/inkommande/epstein-complexity-1999.pdf` (fanns). Lästa ställen: s. 41–47 och not 8–9.
- **Rad 102–104** ("Epstein made the programme explicit as *generative* social science: to explain a pattern is to show how it can grow from the rules of individuals") — **STÄMMER.** S. 41: "a distinctive approach to social science, one for which the term 'generative' seems appropriate"; s. 42: "Situate an initial population of autonomous heterogeneous agents in a relevant spatial environment; allow them to interact according to simple local rules, and thereby generate—or 'grow'—the macroscopic regularity from the bottom up"; s. 43: "the motto of generative social science, if you will, is: If you didn't grow it, you didn't explain its emergence." (Mottot står på s. 43 i min utdragning, pdf-sida 3; ett tidigare pass anger s. 42 — kontrollera vid citat.) Ordet "generative" är enligt s. 44 "inspired by Chomsky's (1965) early usage". [läst i fulltext]

### schelling-1971 — sammanfattning enligt kallor.tsv (T&F stängt)
- **Rad 104–105** ("The line goes back to Thomas Schelling's model of segregation") — **STÄMMER i andra hand.** epstein-1999 s. 42: "In fact, this type of experiment is not new⁸"; not 8: "Though he does not use this terminology, Schelling's (1971) segregation model is a pioneering example"; not 9: "In fact, Schelling did his early experiments without a computer." S. 46: "Schelling's (1971) pioneering models of racial segregation". [andra hand]

### axtell-2002 — post (PNAS; Europe PMC svarade 403)
- **Rad 105–107** ("it was later applied to a real case, the growth and collapse of a prehistoric population in a valley in Arizona") — **STÄMMER mot titeln och i andra hand; originalet EJ PRÖVAT.** Titeln: "Population growth and collapse in a multiagent model of the Kayenta Anasazi in Long House Valley". epstein-1999 s. 44: "the Kayenta Anasazi of Long House Valley, a small region in northeastern Arizona, over the period 800 to 1300 AD, at which point the Anasazi mysteriously vanished from the Valley". Förbehåll ur samma källa (om 1999 års version, Dean m.fl.), s. 44–45: reglerna "generate a precipitous decline in population around 1300. However, they do not generate the outright disappearance that occurred"; kurvan är "qualitatively encouraging … but quantitatively inaccurate, generally overestimating population levels". "Later" håller mot 1996, men projektet pågick redan 1999. [andra hand]

### botkin-1972ibm — sammanfattning (IEEE stängt)
- **Rad 118–122** ("In the summer of 1970 ecologists from Yale who were studying a forest in New Hampshire worked with IBM's research division … a program that grew a mixed forest on plots of ten metres by ten") — **STÄMMER mot sammanfattningen.** "A cooperative agreement between Yale University and the 1970 summer program of the IBM Research Division resulted in a flexible computer program to simulate the growth of the uneven-aged, mixed-species stands of trees on the 10-meter by 10-meter experimental plots of the Hubbard Brook Ecosystem Study in the White Mountains of northern New Hampshire." (OpenAlex, `k10/cr/botkin-1972ibm-abstract.txt`.) [läst sammanfattningen]
- **Rad 122–125** ("Each tree's yearly growth depends on its species, its size and the light it receives when the trees of the plot share it; the site enters through warmth, soil moisture and stoniness") — **STÄMMER mot sammanfattningen, nästan ordagrant.** "Annual increments of tree growth are based on species, tree size, and allocation of available light among the competing trees of the plot. Site quality differences between plots are assigned primarily by the concept of tree-growing degree-days, although soil moisture storage during the growing season and plot rockiness are also considered." [läst sammanfattningen]

### botkin-1972 — fulltext (höjd från sammanfattning)
Fil: `refs/inkommande/Some_Ecological_Consequences_of_a_Comput.pdf` (fanns). Lästa ställen: s. 849–853 och 872 (tack och sammanfattning).
- **Rad 118–122** — **STÄMMER.** Titelsidan s. 849: Botkin vid "School of Forestry and Environmental Sciences, Yale University", Janak och Wallis vid "IBM Thomas J. Watson Research Center, Yorktown Heights". Av de tre är alltså bara Botkin från Yale; "ecologists from Yale … worked with IBM's research division" håller, men programmets tre författare är en ekolog och två IBM-forskare. S. 850: "recorded on each of 208 10 x 10 m plots distributed uniformly over a small watershed"; "a flow chart for the main program, called JABOWA, is given in Fig. 1". S. 849: "a mixed-species, mixed-aged forest". [läst i fulltext]
- **Rad 122–125** — **STÄMMER.** S. 851: "Direct competition among individuals is restricted to competition for light (taller trees shade smaller ones …)"; subrutinen GROW: "this growth rate is decreased by factors taking into account shading and shade tolerance, soil quality, and average climate as measured by the number of growing degree days"; miljön: "an elevation, a soil depth, soil moisture-holding capacity, percentage rock in the soil". [läst i fulltext]
- **Rad 122** ("It was named JABOWA after its authors") — står inte i någon av Botkins två artiklar som jag läst (programmet "called JABOWA"). **STÄMMER enligt shugart-2018** s. 3: "which they called the JABOWA model for the initials of its developers". Hänvisningen i kapitlet bär alltså inte påståendet; shugart-2018 gör det. [läst i fulltext]

### huston-1992 — fulltext av förtrycket (höjd från post)
Fil: hämtad från OSTI, `https://www.osti.gov/servlets/purl/5467288`, sparad som `refs/inkommande/huston-1992.pdf` (CONF-9005211-3; skannat, OCR med luckor). Sidnumren nedan är manuskriptets ("Forest Succession Models 3–7"), inte bokens 408–420. Lästa ställen: ms. s. 2–8.
- **Rad 127–130** ("The trees have no position within the plot. The plot is chosen so small that everything on it is a neighbour, and competition is reckoned vertically: leaf area is summed by height, and light fades downwards through it") — **STÄMMER.** Ms. s. 5: "the JABOWA model, which does not keep track of the locations of any of the hundreds of individual trees in a single simulation … Local spatial interactions are handled in the JABOWA model simply by limiting the size of the simulated plot to an area small enough to be considered a 'neighborhood'." Ms. s. 6–7: "the creators of JABOWA explicitly modeled the height growth of each individual tree, summed the leaf areas of all individuals of a given height class, and used a simple Beer-Lambert extinction equation to calculate the amount of light available at each height in the forest stand." [läst i fulltext, förtrycket]
- **Rad 131–133** ("Twenty years later Huston wrote that the model had been described in a major journal and then ignored by most ecologists, and that it would have been hailed as a great contribution had it been invented afresh in 1991") — **AVVIKER lätt i styrkan.** Ms. s. 3: "a fundamentally new type of ecological model was described in a major journal and subsequently ignored by most ecologists." Ms. s. 4: "If the JABOWA model were reinvented in 1991, it might be hailed as a major new contribution to plant ecology." Källan säger "might be", inte "would have been", och "a major new contribution to plant ecology", inte "a great contribution". [läst i fulltext, förtrycket]
- Uppgift som rör rad 127–138 och som kapitlet inte har: det var Shugart och West som fann att provytans storlek avgör. Ms. s. 5–6: "The original JABOWA model was designed to model trees growing on a 10 x 10 m plot. However, further work with the model demonstrated that the size of the plot had a critical effect on the model's behavior (Shugart and West 1977). Specifically, when the plot size was scaled to the canopy size of a full-grown individual of the largest species, the model reproduced the phenomenon known as 'gap dynamics'". [läst i fulltext, förtrycket]
- Ms. s. 4: "The JABOWA model was one of the first individual-based computer simulation models" — "one of the first", inte den första. [läst i fulltext, förtrycket]

### shugart-1977 — post (ingen DOI, ingen fil)
- **Rad 135–136** ("Herman Shugart and Darrell West carried the idea to the forests of the Appalachians") — **STÄMMER mot titeln** ("Development of an Appalachian deciduous forest succession model …"); artikeln EJ PRÖVAD. huston-1992 ms. s. 4 kallar FORET JABOWA:s "offspring". Förnamnet "Herman" står i shugart-2018; "Darrell" står inte i någon läst källa (se avsnitt 6). [andra hand]

### shugart-1980 — fulltext enligt kallor.tsv (ingen lokal fil; inte omläst i det här passet)
- **Rad 137–138** ("and named the class: *gap models*, after the gap a fallen tree leaves in the canopy") — **STÄMMER i andra hand.** shugart-2018 s. 3: "In 1980, Shugart and West introduced the term 'gap model,' to describe this class of models. The gap model designation emphasized that a principal simplifying assumption in these models … related to the classic 'gap dynamics' concept of A.S. Watt (1925, 1947)." huston-1992 ms. s. 6: "the 'gap' created by the death of a large tree". [andra hand; originalet inte omläst]

### sitch-2003 — sammanfattning (fil sparad, men brödtexten går inte att läsa ur den)
Fil: hämtad från HAL, `https://hal.science/hal-01757605/document`, sparad som `refs/inkommande/sitch-2003.pdf` (26 sidor). Titelsida och sammanfattning är läsbara; brödtextens typsnitt saknar teckentabell, så textutdraget blir oläsligt. Läsnivån står därför kvar på sammanfattning.
- **Rad 145–148** ("The model LPJ has ten such types; photosynthesis, evaporation and soil water are reckoned daily and the structure of the vegetation yearly, over the whole Earth in squares of half a degree") — **STÄMMER mot sammanfattningen.** "Ten plants functional types (PFTs) are differentiated by physiological, morphological, phenological, bioclimatic and fire-response attributes … Photosynthesis, evapotranspiration and soil water dynamics are modelled on a daily time step, while vegetation structure and PFT population densities are updated annually. Simulations have been made … globally on a 0.5° × 0.5° grid." Källan har "evapotranspiration"; "evaporation" i kapitlet är snävare. [läst sammanfattningen]

### foley-1996 — sammanfattning (höjd från post; Crossref-sammanfattningen), cox-2000 — post, cramer-2001 — fulltext (höjd från post)
Fil cramer-2001: hämtad från HAL, `https://hal.science/hal-01757651/document`, sparad som `refs/inkommande/cramer-2001.pdf` (18 sidor; sidnumren nedan är pdf-sidor, inte tidskriftens 357–373). Lästa ställen: sammanfattning, modellbeskrivning, försöksuppläggning, diskussion.
- **Rad 148–151** ("Such models were coupled to models of climate, where the carbon in vegetation and soil turned out to feed back on the warming", med foley-1996, cramer-2001, cox-2000) — **AVVIKER för cramer-2001.** Pdf-s. 7: "They were run 'off-line', i.e. biogeophysical and biogeochemical feedbacks from biospheric changes to climate and CO2 concentration … were not included." De sex modellerna drevs alltså av ett färdigt klimatscenario (HadCM2-SUL, IS92a) och kopplades inte till klimatmodellen; artikeln visar ingen återkoppling. Den bär däremot att tre av modellerna var byggda för koppling (pdf-s. 4: "IBIS, TRIFFID and VECODE … are designed directly for inclusion in coupled atmosphere–biosphere models") och att markens sänka minskar med klimatändringen (sammanfattningen: sänkan 0,3–6,6 Pg C per år om ett sekel mot 3,7–8,6 utan klimatändring). [läst i fulltext]
- foley-1996: sammanfattningen säger att ramverket "can be directly incorporated within atmospheric models" — byggd för koppling, inget resultat om återkoppling. [läst sammanfattningen]
- cox-2000: bara titeln belagd ("Acceleration of global warming due to carbon-cycle feedbacks in a coupled climate model"); den bär meningen till sin lydelse, men artikeln är **EJ PRÖVAD**. [bara bibliografiskt belagd]

### smith-2001 — fulltext
Fil: hämtad från institutionens egen sida, `https://web.nateko.lu.se/lpj-guess/smith2001_withappendix.pdf`, sparad som `refs/inkommande/smith-2001.pdf`. Lästa ställen: s. 621–624.
- **Rad 151–156** ("Ben Smith, Colin Prentice and Martin Sykes set two models with the same physiology against each other, one reckoning populations of plant types and one letting single trees grow and shade one another on small patches, each about the size of one large tree's influence") — **STÄMMER.** S. 621: "Model (a) (GUESS) simulates explicitly growth and competition among individual plants … Model (b) (LPJ) incorporates a 'dynamic global vegetation model' (DGVM) architecture, simulating growth of populations of plant functional types (PFTs) over a grid cell … Individual plants are not simulated … The models are identical in their representation of core physiological and biogeochemical processes." S. 622: "replicate patches, corresponding in size approximately to the maximum area of influence of one large adult individual on its neighbours". Författarnamnen på titelsidan: Benjamin Smith, I. Colin Prentice, Martin T. Sykes. Jämförelsen gjordes "within European climate space" (titeln), inte globalt. [läst i fulltext]

### smith-2014 — fulltext på angivet ställe (höjd från post); moorcroft-2001 — post; fisher-2018 — fulltext på angivna ställen (höjd från post)
Filer: `refs/inkommande/smith-2014.pdf` och `fisher-2018.pdf` (fanns). Lästa ställen: smith-2014 sammanfattning och bilaga B1 (s. 2047); fisher-2018 s. 35–38.
- **Rad 156–157** ("the gap model inside the vegetation model") — **STÄMMER, med ett förbehåll om "single trees".** smith-2014 s. 2047: "Vegetation dynamics in LPJ-GUESS are based on the gap-phase dynamics theory as conceptualised in so-called forest gap models (Bugmann 2001) … Patches (0.1 ha) correspond to the maximum expected area of influence, in terms of competition for light and soil resources, of a large individual tree on its neighbours." Men samma sida: "All model description and results in the present paper refer to 'cohort mode', in which, for woody PFTs, each average individual is associated with a cohort (age class) of individuals that are born in the same year". fisher-2018 s. 36: "many groups have developed 'cohort-based' models, whereby individual plants with similar properties (size, age, functional type) are grouped together (… Moorcroft et al., 2001 … Smith et al., 2014 …)"; s. 38: "The Ecosystem Demography (ED) concept is also a cohort-based representation of vegetation dynamics (Hurtt et al., 1998; Moorcroft et al., 2001)". Av de tre hänvisningarna räknar alltså två med kohorter, inte med enskilda träd. moorcroft-2001 själv är **EJ PRÖVAD**. [läst i fulltext]
- fisher-2018 s. 36 ger också skälet till att individerna kom tillbaka: de första modellerna "do not capture many demographic processes considered important for the accurate prediction of ecosystem composition and function, including canopy gap formation, vertical light competition, competitive exclusion, and successional recovery from disturbance". [läst i fulltext]

### purves-2013 — post (Sussex arkiv svarade 202 med tom fil)
- **Rad 159–162** ("In 2013 Drew Purves and colleagues wrote in *Nature* that it was time to model all life on Earth: ecology needed *general ecosystem models*, counterparts of the climate scientists' circulation models") — **STÄMMER mot titeln och i andra hand; originalet EJ PRÖVAT.** Titeln: "Time to model all life on Earth". harfoot-2014 s. 19: "Our model is the first step towards the development of a more ecologically refined GEM (and GEMs) that … is more akin to the global climate models that inform global climate science and policy [8]" med ref. 8 = Purves m.fl. 2013. Källan säger "global climate models", inte "circulation models". [andra hand]

### harfoot-2014 — fulltext
Fil: `refs/inkommande/harfoot-2014.pdf` (fanns). Lästa ställen: s. 1–5, 10–12, 19.
- **Rad 162–163** ("The model followed the year after, named Madingley") — **STÄMMER.** S. 2: "We present the first process-based, mechanistic General Ecosystem Model (GEM) (called the Madingley Model)." [läst i fulltext]
- **Rad 163–166** (kohorter, "groups of identical organisms in the same square, since following each individual on a planet would be impossible") — **STÄMMER.** S. 3–4: "simulating every individual separately would have been computationally intractable given the vast number of individuals in global ecosystems. Therefore, we adopted a computational approach based on cohorts. A cohort consisted of a group of organisms occurring within the same grid cell, with identical traits". [läst i fulltext]
- **Rad 166–168** ("There are no species. A cohort is a herbivore, an omnivore or a carnivore, warm- or cold-blooded, with a body mass anywhere between ten micrograms and 150 tonnes") — **STÄMMER, med två förbehåll.** S. 3: "Taxonomic identity of individuals is ignored"; tabell 2 (s. 5): Herbivore/Omnivore/Carnivore × Endotherm/Ectotherm (dessutom iteropar/semelpar och i havet planktonisk/rörlig). Sammanfattningen s. 1: "all organisms with body masses between 10 µg and 150,000 kg (a range of 14 orders of magnitude)". (a) I pdf:ens textlager står "10 mg" (µ-tecknet faller bort); "14 orders of magnitude" kräver mikrogram (1,5·10⁸ g / 10⁻⁵ g ≈ 10¹³), så kapitlets tio mikrogram är rätt. (b) Den nedre gränsen gäller havets plankton: s. 2: "We generally represented only macroscopic organisms (>1×10⁻³ g), except that we included plankton in the marine realm". På land börjar alltså modellen vid omkring ett milligram. [läst i fulltext; omräkningen egen räkning]
- **Rad 168** ("Plants are stocks, not individuals") — **STÄMMER.** S. 3: "Autotrophs were represented as stocks—that is, the total biomasses of such organisms". [läst i fulltext]
- **Rad 168–170** ("The cohorts eat, respire, grow, reproduce, disperse and die, in steps of a month, on squares of a degree or two") — **STÄMMER.** S. 2: "eating, metabolism, growth, reproduction, dispersal, and mortality for heterotrophs"; s. 4: "simulations for individual 1°×1° grid cells, or a 2°×2° grid covering the whole globe"; s. 11: "we ran 10 model simulations for 1,000 y at a monthly time step". [läst i fulltext]
- **Rad 170–172** ("the herbivores weighed 0.98 per cent of the plants against a measured 0.93 in the square examined") — **AVVIKER.** S. 12: "For the four focal grid cells, terrestrial ecosystems exhibited a pyramid of biomass across the different trophic levels (Figure 4A) … The predicted herbivore biomass as a proportion of producer biomass (0.98%) was consistent with empirical terrestrial estimates (median value = 0.93%) (Table S5) [73]." Talet 0,93 är medianen av empiriska skattningar för landekosystem ur litteraturen, inte en mätning i den simulerade rutan. Samma stycke fortsätter: "However, predicted biomass of large-bodied herbivores was four to six times higher than estimated from a field study [72]." [läst i fulltext]
- **Rad 172–173** ("an inverted pyramid in the sea") — **STÄMMER.** S. 12: "marine ecosystems exhibited an inverted pyramid of biomass structure [73,82], with the highest biomasses in the highest trophic levels (Figure 4C)". Räknat i antal individer är pyramiden inte omvänd i något av rikena (s. 12). [läst i fulltext]
- **Rad 173–174** ("The authors list what is missing themselves: no people, no fresh water, no decomposers, no chemistry beyond carbon") — **STÄMMER för tre av fyra; det fjärde är skärpt.** S. 2: "We modelled both marine and terrestrial environments but excluded freshwater ecosystems … we did not include chemoautotrophs and detritivores … we consider a world without any human impacts, except that we used modern-day climatic conditions." Tabell 7 (s. 10), punkt Ecology 6: "Capture varying organismal ecological stoichiometry to account for biochemical limitations on performance"; s. 19: "ecological stoichiometry". Källan säger att stökiometrin saknas och räknar i våt biomassa; "no chemistry beyond carbon" är kapitlets tolkning. [läst i fulltext]

### hoeks-2020 — sammanfattning (höjd från post; Radbouds arkiv svarade 403)
- **Rad 174–176** ("The model is in use, for instance to ask what happens when the large carnivores are removed") — **STÄMMER mot sammanfattningen.** "we applied a mechanistic global ecosystem model to investigate the influence of large-carnivore removal from undisturbed ecosystems … the removal of top–down control exerted by large carnivores (> 21 kg) can trigger large trophic cascades, leading to an overall decrease in autotroph biomass globally." Sammanfattningen nämner inte Madingley vid namn. [läst sammanfattningen]

### grimm-2006 — fulltext (höjd från post)
Fil: `refs/inkommande/1-s2.0-S0304380006002043-main.pdf` (fanns). Lästa ställen: s. 115–117.
- **Rad 205–208** ("the descriptions of such models in papers were hard to write, hard to read and often incomplete, so that the model could not be rebuilt by anyone else") — **STÄMMER.** S. 116: beskrivningarna är "often hard to read, incomplete, ambiguous, and therefore less accessible … not easily reproduced". "Hard to write" står i grimm-2020 §1.1: "the descriptions of early ABMs were difficult to write and read because no one knew where to place or expect different kinds of information … ABM descriptions were often incomplete, so that a complete understanding of the model sufficient enough to allow reimplementation was not possible." [läst i fulltext]
- **Rad 208–209** ("In 2006 Volker Grimm and 27 co-authors proposed a standard protocol, ODD, for Overview, Design concepts and Details") — **STÄMMER.** Titelsidan har 28 författare (räknade: Grimm, Berger, Bastiansen, Eliassen, Ginot, Giske, Goss-Custard, Grand, Heinz, Huse, Huth, Jepsen, Jørgensen, Mooij, Müller, Pe'er, Piou, Railsback, A. M. Robbins, M. M. Robbins, Rossmanith, Rüger, Strand, Souissi, Stillman, Vabø, Visser, DeAngelis). Sammanfattningen s. 115: "a proposed standard protocol, ODD, for describing IBMs and ABMs, developed and tested by 28 modellers … three blocks (Overview, Design concepts, and Details), which are subdivided into seven elements: Purpose, State variables and scales, Process overview and scheduling, Design concepts, Initialization, Input, and Submodels." [läst i fulltext]

### grimm-2010 — post (Elsevier stängt)
- **Rad 209–210** ("it was revised in 2010 and 2020") — **STÄMMER i andra hand.** grimm-2020, titeln: "A Second Update"; §1.2: "Grimm et al. 2006, 2010". [andra hand]

### grimm-2020 — fulltext
Fil: `refs/inkommande/grimm-2020.pdf` (fanns). Lästa ställen: §1.1–1.4, fig. 1–2.
- **Rad 210–215** ("It has seven parts. The overview gives the purpose and the patterns the model is meant to reproduce, its entities, variables and scales, and the order in which its processes run. The design concepts ask how the model handles such things as emergence, adaptation and sensing. The details are how it is started, what data it is fed, and its submodels") — **STÄMMER för 2020 års version.** §1.3: "ODD consists of seven elements (Figure 1) … divided into the three categories 'Overview,' 'Design concepts,' and 'Details'"; §1.4: "In its first element '1. Purpose and patterns' the purpose of the model and the patterns that serve as model evaluation criteria are briefly described (the new aspect 'patterns' is defined below). The element '2. Entities, state variables and scales' … '3. Process overview and scheduling'". "Patterns" är nytt 2020; 2006 hette första delen bara "Purpose" och den andra "State variables and scales". Källan säger "patterns that serve as model evaluation criteria", inte mönster modellen ska återge. [läst i fulltext]
- **Rad 215–216** ("By late 2019 the first paper had been cited more than two thousand times") — **STÄMMER.** Figurtext 2: "In Google Scholar, the 2006 article was cited 2258 times, the 2010 one 1783 (November 6, 2019)." Räkningen är Google Scholars. [läst i fulltext]

### grimm-2005 — fulltext; grimm-2012 — post (Europe PMC svarade 403)
Fil: `refs/inkommande/grimm-2005.pdf` (fanns). Lästa ställen: s. 987–988.
- **Rad 218–219** ("The same group described the companion method, pattern-oriented modelling") — **STÄMMER.** S. 987: "recent advances in ecological modeling have come together in a general strategy we call pattern-oriented modeling". Av tio författare är fem också författare till grimm-2006 (Grimm, Berger, Mooij, Railsback, DeAngelis). POM är äldre än ODD (2005 mot 2006), så "companion" ska inte läsas som "senare". grimm-2012 **EJ PRÖVAD**; deangelis-2014 s. 3 citerar dess definition: "multi-criteria design, selection and calibration of models of complex systems". [läst i fulltext; grimm-2012 andra hand]
- **Rad 219–223** ("One starts from a set of patterns observed at several scales and levels; a model from which they all emerge is likely to contain the right mechanisms. The patterns decide which entities and processes the model needs, choose between alternative submodels and narrow its parameters") — **STÄMMER.** S. 987: "We describe here how observed patterns can be used to optimize model structure, test and contrast theories for agent behavior, and reduce parameter uncertainty"; "multiple patterns observed in real systems at different hierarchical levels and scales"; s. 988: "When designed to reproduce multiple patterns, models are more likely to be 'structurally realistic'". deangelis-2014 s. 3: mönstren används "to optimize model complexity, to select among alternative submodels representing key behaviors of individuals, and to inversely determine entire sets of unknown parameters". [läst i fulltext]

---

## 2. Underlag ur nya källor

### Skogens modeller före och efter JABOWA (shugart-2018, läst s. 1–5)
Fil: hämtad från utgivaren (IOP, öppen), `https://iopscience.iop.org/article/10.1088/1748-9326/aaaacc/pdf`, sparad som `refs/inkommande/shugart-2018.pdf`.
- Skogsbruket räknade träd för träd före JABOWA: "The first such model (Newnham 1964) was developed for Douglas-fir (Pseudotsuga menziesii) forests and predicted tree growth and stand yield for forest in which trees had non-regular spacing and were of different sizes." (s. 3) [läst i fulltext]
- De tidiga skogsbruksmodellerna var mer detaljerade än JABOWA, inte mindre: "the competition among individual trees was typically simulated by crown interactions involving the three-dimensional geometry of each individual tree crown … The most detailed early model, FOREST (Ek and Monserud 1974) … mapped the exact locations of trees … It exceeds the complexity of virtually all modern forest IBMs." (s. 3) [läst i fulltext]
- JABOWA var en förenkling: "In 1972, Botkin et al 1972 produced an important simplification of the earlier forestry work using IBMs, which they called the JABOWA model for the initials of its developers … Botkin et al (1972) did not cite any of the antecedent forestry models." (s. 3) [läst i fulltext]
- Namnet på klassen: "In 1980, Shugart and West introduced the term 'gap model,' to describe this class of models." Antagandet som namnet pekar på: konkurrensen på en liten yta är "homogeneous in the horizontal dimension across a small area but spatially explicit in the vertical dimension", knutet till A. S. Watts luckdynamik (1925, 1947). (s. 3) [läst i fulltext]
- Provytans storlek: "In practice, the plot size used in these models has been around 0.04 to 0.10 hectares depending on sizes and heights of trees." (s. 3) JABOWA:s 10 × 10 m (0,01 ha) ligger alltså under det senare spannet; jfr huston-1992 ms. s. 5–6 om att Shugart och West skalade om ytan. [läst i fulltext; jämförelsen egen iakttagelse]
- ED:s ursprung: Kohyamas storleksfördelningsmodeller (1992, 1993) "was subsequently used as the computational engine for the ecosystem demography or ED model (Moorcroft et al 2001)". (s. 3) [läst i fulltext]
- Omfånget i dag: "Currently, there are hundreds of gap models in use". (s. 4) [läst i fulltext]

### Lotkas två artiklar 1920 (lotka-1920b, bara post)
- Titeln "Undamped oscillations derived from the law of mass action", J. Am. Chem. Soc. 42(8):1595–1599, augusti 1920 (Crossref). Det är den titeln kapitlets rad 19–21 återger. Innehållet är inte läst. [bara bibliografiskt belagd]

### Dobzhanskys rad (dobzhansky-1973, bara post)
- "Nothing in Biology Makes Sense except in the Light of Evolution", The American Biology Teacher 35(3):125–129, 1973 (Crossref). Det är deangelis-2014:s ref. 66 och den "famous line" kapitlets rad 240 syftar på. Titeln har "in Biology" före verbet; DeAngelis och Grimms omskrivning har "in ecology" efter. [bara bibliografiskt belagd]

---

## 3. Läsnivå och sparade filer

### Redan citerade (40)

| nyckel | läsnivå nu | fil |
|---|---|---|
| lotka-1920 | post | — (Europe PMC 403) |
| lotka-1925 | fulltext (titelsida, förord, s. 88–92) | `refs/inkommande/lotka-1925.pdf` **ny** |
| ginoux-2017 | fulltext | `refs/inkommande/ginoux-2017.pdf` |
| volterra-1926 | post | — |
| volterra-1928 | post | — |
| huston-1988 | fulltext (höjd) | `refs/inkommande/New_computer_models_unify_ecological_the.pdf` |
| deangelis-1992 | post | — |
| judson-1994 | post | — |
| grimm-1999 | post | — |
| grimm-2005book | post | — |
| deangelis-2014 | fulltext | `refs/inkommande/deangelis-2014.pdf` |
| lovelock-1972 | post | — |
| lovelock-1974 | post | — |
| wood-2008 | sammanfattning | — (Southampton 401) |
| watson-1983 | fulltext (höjd) | `refs/inkommande/Biological homeostasis … Daisyworld.pdf` |
| epstein-1996 | sammanfattning (enligt kallor.tsv) | — |
| epstein-1999 | fulltext (höjd; s. 41–47, not 8–9) | `refs/inkommande/epstein-complexity-1999.pdf` |
| schelling-1971 | sammanfattning (enligt kallor.tsv) | — |
| axtell-2002 | post | — (Europe PMC 403) |
| botkin-1972ibm | sammanfattning | — |
| botkin-1972 | fulltext (höjd; s. 849–853, 872) | `refs/inkommande/Some_Ecological_Consequences_of_a_Comput.pdf` |
| huston-1992 | fulltext av förtrycket (höjd; ms. s. 2–8) | `refs/inkommande/huston-1992.pdf` **ny** |
| shugart-1977 | post | — |
| shugart-1980 | fulltext enligt kallor.tsv; inte omläst, ingen lokal fil | — |
| sitch-2003 | sammanfattning (brödtexten oläslig i filen) | `refs/inkommande/sitch-2003.pdf` **ny** |
| foley-1996 | sammanfattning (höjd) | — |
| cramer-2001 | fulltext (höjd) | `refs/inkommande/cramer-2001.pdf` **ny** |
| cox-2000 | post | — |
| smith-2001 | fulltext (s. 621–624) | `refs/inkommande/smith-2001.pdf` **ny** |
| smith-2014 | fulltext (höjd; sammanfattning, s. 2047) | `refs/inkommande/smith-2014.pdf` |
| moorcroft-2001 | post | — |
| fisher-2018 | fulltext (höjd; s. 35–38) | `refs/inkommande/fisher-2018.pdf` |
| purves-2013 | post | — (Sussex 202, tom fil) |
| harfoot-2014 | fulltext | `refs/inkommande/harfoot-2014.pdf` |
| hoeks-2020 | sammanfattning (höjd) | — (Radboud 403) |
| grimm-2006 | fulltext (höjd; s. 115–117) | `refs/inkommande/1-s2.0-S0304380006002043-main.pdf` |
| grimm-2010 | post | — |
| grimm-2020 | fulltext | `refs/inkommande/grimm-2020.pdf` |
| grimm-2005 | fulltext | `refs/inkommande/grimm-2005.pdf` |
| grimm-2012 | post | — (Europe PMC 403) |

Summa: 17 fulltext (varav shugart-1980 inte omläst), 7 sammanfattning, 16 post.

### Nya (3)

| nyckel | läsnivå | fil |
|---|---|---|
| shugart-2018 | fulltext (s. 1–5) | `refs/inkommande/shugart-2018.pdf` **ny** |
| lotka-1920b | post | — |
| dobzhansky-1973 | post | — |

### Fel och luckor i befintliga poster
- `grimm-2006`: författarlistan slutar med "and others" efter tolv namn; hela listan (28) står ovan under grimm-2006 och kan föras in.
- `huston-1992`: det lästa är förtrycket (OSTI, CONF-9005211-3); bokens sidor 408–420 är inte kontrollerade mot boken, och citat bör anges med manuskriptsida eller prövas mot boken.
- `lotka-1925`: Lotkas egen not (s. 90) anger PNAS "1920, vol. 7"; posten `lotka-1920` har vol. 6, vilket är Crossrefs uppgift. Ingen ändring behövs, men den som citerar Lotkas not ska inte ta över hans volymnummer.
- `watson-1983` använder fältet `journal` i stället för `journaltitle`; uppgifterna (Tellus 35B(4):284–289) stämmer med filen.
- `epstein-1999` står som "sammanfattning" i kallor.tsv men noten där säger fulltext; nu höjd.
- `volterra-1928` är den engelska översättningen från 1928; kapitlets "at length in Italian" har ingen egen post (se avsnitt 7).

---

## 4. Kapitlets \note{...}

| rad | noten | läge |
|---|---|---|
| 38–39 | "the history is told after Ginoux 2017; the originals and Kingsland 1985 are not read" | **Delvis löst.** Lotkas bok är nu läst på de ställen som gäller (lotka-1925 s. 88–92) och bär att ekvationerna står där 1925 och att de periodiska lösningarna behandlades 1920. Lotkas artikel 1920, Volterras två texter och Kingsland är fortfarande olästa (PNAS-kopian spärrad för automatisk hämtning, Nature och OUP stängda). Noten kan skrivas om till: "Lotka 1925 read at pp. 88–92; Volterra after Ginoux 2017; Lotka 1920, Volterra 1926/1928 and Kingsland 1985 not read". |
| 95–96 | "rules and numbers after secondary sources (course notes and a review); the book itself is not read" | **Olöst.** Boken går inte att hämta fritt. epstein-1999 (läst) bär synen, den skeva förmögenhetsfördelningen och listan över senare regler (s. 42, 46–47), men inte rutnätet, de två bergen, återväxten med en enhet, flyttregeln eller döden vid noll. De uppgifterna står kvar på andrahandskällor som inte är lästa i det här passet. |

---

## 5. Ställen där texten säger mer än källorna, med förslag

1. **Rad 19–22 (Lotka 1920).** Meningen beskriver JACS-artikeln men hänvisar till PNAS-artikeln, ingen av dem är läst, och "came … from chemistry" har ingen läst källa. Förslag som håller sig inom det lästa:
   > Alfred Lotka had the equations first. In *Elements of Physical Biology*, published in February 1925, he wrote two coupled equations for a host and its parasite and showed that their solutions circle endlessly around an equilibrium; the periodic solutions, he noted, he had already discussed in 1920 \parencite[88--92]{lotka-1925}.

   Vill författaren behålla kemin: `\parencite{lotka-1920b}` bär titelns ord "undamped oscillations derived from the law of mass action", men bara titeln är belagd.
2. **Rad 23–24 ("who was to marry Volterra's daughter").** Tidsordningen är inte belagd. Förslag: "The zoologist Umberto D'Ancona, Volterra's son-in-law, had statistics …" `\parencite{ginoux-2017}`.
3. **Rad 24–28 (fiskstatistiken och frågan).** Förslag:
   > … had statistics on the catch landed in three ports of the northern Adriatic, Trieste, Fiume and Venice, for 1905--1923, and they showed that the share of predatory fish, the sharks and rays, had risen in 1915--1920, when the war reduced fishing. D'Ancona believed that fishing shifted the balance towards the prey, and he asked Volterra for a mathematical proof \parencite{ginoux-2017}.
4. **Rad 131–133 (Huston).** Förslag: "… and that, were it reinvented in 1991, it 'might be hailed as a major new contribution to plant ecology' \parencite{huston-1992}." (Citatet är ur förtrycket, ms. s. 4; pröva mot boken om sidnummer ska anges.)
5. **Rad 134–135 ("the first major individual-based model").** Förslag:
   > It is now counted as the first major use of an individual-based model in ecology \parencite{deangelis-2014}, though foresters had been simulating stands tree by tree since 1964, with models that mapped every crown; JABOWA's contribution was to simplify them \parencite{shugart-2018}.
6. **Rad 122 ("named JABOWA after its authors").** Hänvisningen bör vara `\parencite{shugart-2018}` ("for the initials of its developers", s. 3); Botkins artiklar säger det inte.
7. **Rad 135–138 (Shugart och West).** Kapitlet kan lägga till det som gör namnet begripligt, ur huston-1992 (ms. s. 5–6): "Shugart and West found that the size of the plot mattered: scaled to the crown of one full-grown tree, the model reproduced the burst of saplings in the gap a dead tree leaves \parencite{huston-1992}." Namnets år bärs av `shugart-2018` s. 3 om shugart-1980 inte läses om.
8. **Rad 148–151 (kopplingen till klimatet).** cramer-2001 visar ingen återkoppling; modellerna kördes frikopplade. Förslag:
   > Six such models, driven by one scenario of climate change, agreed that the land's uptake of carbon would weaken as the climate warmed \parencite{cramer-2001}; coupled into a climate model, the same carbon fed back on the warming \parencite{cox-2000}.

   (Andra halvan vilar på cox-2000:s titel; artikeln är inte läst. foley-1996 bär bara att modellen var byggd för att kopplas.)
9. **Rad 151–157 ("single trees … the gap model inside the vegetation model").** smith-2014 och ED räknar kohorter. Förslag till slutet: "… the gap model inside the vegetation model, in practice usually with cohorts of like-sized trees standing in for single ones \parencite{smith-2014, fisher-2018}."
10. **Rad 159–162 ("counterparts of the climate scientists' circulation models").** Belagt bara i andra hand och med andra ord. Förslag: "… counterparts of the global climate models \parencite{purves-2013}"; eller hänvisa till `\parencite{harfoot-2014}` (s. 19: "more akin to the global climate models that inform global climate science and policy").
11. **Rad 166–168 (kroppsmassan).** Förslag på tillägg: "… between ten micrograms, for the plankton of the sea, and 150 tonnes; on land the model starts at about a milligram \parencite{harfoot-2014}."
12. **Rad 170–172 ("against a measured 0.93 in the square examined").** Förslag:
    > … the pyramid of biomass on land, in which the herbivores weighed 0.98 per cent of the plants in the model, against a median of 0.93 per cent in field estimates \parencite{harfoot-2014}, …

    Samma stycke i källan säger att de stora växtätarnas biomassa blev fyra till sex gånger större än en fältstudie ger; den som vill ha förbehållet kan lägga till det.
13. **Rad 173–174 ("no chemistry beyond carbon").** Förslag: "no people, no fresh water, no decomposers, and no account of the chemical make-up of bodies" (tabell 7: "ecological stoichiometry").
14. **Rad 210–215 (ODD:s sju delar).** Beskrivningen är 2020 års. Förslag på en bisats: "In its 2020 form it has seven parts." "The patterns the model is meant to reproduce" kan bli "the patterns against which it is judged" (§1.4: "patterns that serve as model evaluation criteria").
15. **Rad 215–216.** Lägg till räknaren: "By late 2019 Google Scholar counted more than two thousand citations of the first paper \parencite{grimm-2020}."
16. **Rad 240–242.** Följ källans ordföljd om raden ska läsas som deras: "… adapting Dobzhansky's line about evolution: nothing makes sense in ecology except in the light of the individual \parencite{deangelis-2014}." Dobzhansky kan få egen hänvisning (`dobzhansky-1973`, bara post).
17. **Rad 64–65 (Daisyworlds upphov).** Artikeln säger själv att modellen först beskrevs av Lovelock ensam. Förslag: "Lovelock, and then Andrew Watson with him, imagined a planet …" `\parencite{watson-1983}`.

---

## 6. Obelagda förnamn, yrken, institutioner och årtal i löptexten

| rad | uppgift | läge |
|---|---|---|
| 19 | "Alfred Lotka" | belagt (lotka-1925, titelsidan) |
| 19 | "from chemistry" | **obelagt** i läst källa |
| 22 | "Vito Volterra" | belagt (ginoux-2017) |
| 23–24 | "zoologist Umberto D'Ancona" | belagt (ginoux-2017 s. 3) |
| 24 | "who was to marry Volterra's daughter" | svärson belagt; **tidsordningen obelagd** |
| 25 | "fish markets" | **obelagt** (källan: fångst i tre hamnar) |
| 26–27 | "the fishing boats lay in harbour" | **obelagt** (källan: "fishing was less intense because of the war") |
| 43–44 | "Michael Huston, Donald DeAngelis and Wilfred Post, at Oak Ridge National Laboratory" | belagt (huston-1988 s. 682) |
| 58 | "James Lovelock … since 1972" | förnamnet belagt (wood-2008, sammanfattningen); "since 1972" vilar på en oläst posts årtal |
| 64 | "Andrew Watson" | belagt (watson-1983) |
| 87 | "Joshua Epstein and Robert Axtell", 1996 | belagt (post) |
| 104 | "Thomas Schelling" | belagt (epstein-1999, referenslistan: Schelling, T. C.; förnamnet ur posten) |
| 107 | "prehistoric … a valley in Arizona" | belagt i andra hand (epstein-1999 s. 44: nordöstra Arizona, 800–1300) |
| 118 | "summer of 1970", "Yale", "New Hampshire", "IBM's research division" | belagt (botkin-1972ibm, sammanfattningen) |
| 119–120 | "Daniel Botkin, James Janak and James Wallis" | belagt (botkin-1972, titelsidan) |
| 131 | "Twenty years later" | förtrycket är från konferensen maj 1990 och tryckt 1992; "twenty years" är källans egen räkning ("over 20 years ago") |
| 135 | "Herman Shugart" | belagt (shugart-2018) |
| 135 | "Darrell West" | **obelagt**: alla lästa källor har "D. C. West" |
| 152 | "Ben Smith, Colin Prentice and Martin Sykes" | belagt (smith-2001: Benjamin Smith, I. Colin Prentice, Martin T. Sykes) |
| 159 | "Drew Purves", 2013, *Nature* | belagt (post; harfoot-2014 ref. 8) |
| 208 | "Volker Grimm and 27 co-authors" | belagt (grimm-2006, räknat) |

Prioritetspåståenden: "the first monograph" (rad 51–52) vilar på medförfattarens eget omdöme; "the first major individual-based model" (rad 134) bör mjukas (punkt 5 ovan); "named the class" (rad 137) är belagt i andra hand av Shugart själv 2018.

---

## 7. Arbeten belagda utan post

- Volterra, V. (1926): "Variazioni e fluttuazioni del numero d'individui in specie animali conviventi", Mem. Acad. Lincei III, 6, 31–113 — så i ginoux-2017 ref. 29; det är den text kapitlets "at length in Italian" avser. Inte kontrollerad mot bibliotekspost. [andra hand]
- Lotka, A. J. (1927), brev i Nature 119:12 under samma titel som Volterras artikel, med Volterras svar s. 12–13 — ginoux-2017 ref. 19 och 30. [andra hand]
- Volterra, V. (1931): *Leçons sur la théorie mathématique de la lutte pour la vie*, Gauthier-Villars, Paris — ginoux-2017 ref. 32. [andra hand]
- Lovelock, J. E. (1982/1983): "Gaia as seen through the atmosphere", i *Biomineralization and biological metal accumulation* (red. Westbroek & de Jong), Reidel, Dordrecht, s. 15–25 — Daisyworlds första beskrivning enligt watson-1983 (sammanfattningen säger 1982, referenslistan 1983). [andra hand]
- Dean m.fl. (1999), den första rapporten om Artificial Anasazi — epstein-1999 s. 44–45; fullständig referens inte utskriven här. [andra hand]
- Newnham (1964), den första individträdsmodellen i skogsbruket; Ek & Monserud (1974), FOREST; Watt (1925, 1947), luckdynamiken — shugart-2018 s. 3; inte kontrollerade. [andra hand]
- Siccama m.fl. (1969), en tidigare Hubbard Brook-simulering — botkin-1972 s. 849 och shugart-2018 s. 3 ("seems to be a different, more statistical approach"). [andra hand]
- DeAngelis & Mooij (2005) har post (`deangelis-2005`) men citeras inte i kapitlet; det är den som räknade fiskmodellerna.

---

## 8. Fria för människa, hämtas för hand

| nyckel | länk | vad som hände |
|---|---|---|
| lotka-1920 | https://pmc.ncbi.nlm.nih.gov/articles/PMC1084562/ | Europe PMC:s pdf-tjänst svarade 403; ingen annan värd prövad |
| axtell-2002 | https://pmc.ncbi.nlm.nih.gov/articles/PMC128597/ | samma |
| grimm-2012 | https://pmc.ncbi.nlm.nih.gov/articles/PMC3223804/ | samma |
| wood-2008 | https://eprints.soton.ac.uk/272881/ (även fri hos utgivaren: https://doi.org/10.1029/2006RG000217) | Southamptons arkiv svarade 401 |
| purves-2013 | http://sro.sussex.ac.uk/id/eprint/44027/ | 202 med tom fil |
| hoeks-2020 | https://doi.org/10.1111/ecog.05191 (öppen hos utgivaren) | Radbouds arkiv svarade 403 på filen |
| grimm-2010 | https://hdl.handle.net/11250/4501141 | norska vitenarkivets post är en skriptsida; om filen är öppen är inte kontrollerat |
| lovelock-1974 | https://doi.org/10.3402/tellusa.v26i1-2.9731 | Tellus-värden svarade inte; OpenAlex anger stängd |
| sitch-2003 | https://hal.science/hal-01757605 | filen hämtad, men brödtexten går inte att dra ut som text; läs på skärm |

Inte försökta därför att OpenAlex anger dem som stängda eller därför att de är böcker: volterra-1926, volterra-1928, judson-1994, grimm-1999, lovelock-1972, schelling-1971, botkin-1972ibm, shugart-1977, shugart-1980, foley-1996, cox-2000, moorcroft-2001, deangelis-1992, grimm-2005book, epstein-1996.

---

## Sammanräkning

58 prövade ställen: 47 STÄMMER (varav 14 bara i andra hand eller mot sammanfattning, titel eller post), 6 AVVIKER (rad 27–28, 131–133, 134–135, 148–151, 170–172, 240–242), 1 GÅR INTE ATT FINNA (rad 23–24), 4 EJ PRÖVAD (rad 19–21, 58–59, 88–95, delar av 98–100).
