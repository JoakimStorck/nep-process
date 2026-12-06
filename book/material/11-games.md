# 11 Spelen — underlag

*Sammanställt 6 december 2026. Underlag, inte sanning. Källorna verifierade
mot webben 6 december 2026; se bib-posternas note-fält.*

Bib-posterna ligger tills vidare i
`book/book-extra.bib` (införda 6 december); kontrollsidan står i
fältet `verifiedat`. Märket **[ej verifierat]** står vid det som inte gick att
belägga; **[ej läst]** vid källor där bara posten är kontrollerad.

## Kapitlets bärande fråga

Spelen förde konstgjort liv ut ur laboratoriet och hem till miljoner
människor, och somliga av dem räknade mer än forskarnas egna program. Men
ett spel ska vara värt att spela. Läsaren ska efter kapitlet se vad tre
slags spel — planeten, husdjuret, evolutionen — faktiskt räknade, och var
vart och ett gav upp något för spelbarheten. Kapitlet är fortsättningen på
kapitel 2:s fråga (bevarande, inga spawnregler, fast tid, bilden som
instrument), nu prövad mot verkliga spel.

---

## 11.1 Simulated planets

**I allmänhet.**

- *SimEarth: The Living Planet* gavs ut av Maxis 1990. Manualens
  upphovsrad lyder: "Concept and Design: Will Wright and Fred Haslam.
  Design Assistance: James Lovelock" (`bremer-1990`, upphovssidan;
  `wright-1990`). Manualen, skriven av Michael Bremer, öppnar med en
  inledning av Lovelock själv under rubriken "What is Gaia?", och säger på
  första sidan att spelet "is based on the Gaia theory by James Lovelock"
  (`bremer-1990`, inledningen).
- Vad som räknas: planeten som helhet — "life, climate, the atmosphere, and
  the planet itself — from dirt and rock to the molten core — all affect
  each other" (`bremer-1990`, inledningen). Fyra tidsskalor avlöser
  varandra: geologisk, evolutionär, civiliserad och teknologisk. I den
  geologiska är en simuleringscykel tio miljoner år, och skalan sträcker
  sig över det som på jorden var tiden från 4,5 miljarder till 570 miljoner
  år sedan (`bremer-1990`, "Time Scales" och referensdelen om den
  geologiska tidsskalan).
- Livet är förenklat till ett schema: 15 klasser av liv med 16 arter var,
  240 möjliga former. En symbol på kartan står för en stor population, inte
  ett djur. Den livsform som når ett "IQ" på 100 blir kännande, och då
  börjar civilisationen (`bremer-1990`, "Life" och fönstret för
  livsformerna).
- Daisyworld finns med som ett eget scenario, "the original, simpler
  version of the SimEarth simulation": åtta livsformer, tusenskönor i olika
  nyans, byggt på den modell Lovelock gjorde för att förklara
  Gaia-hypotesen (`bremer-1990`, inledningen och kapitlet "Scenarios").
  Förlagan är Watson och Lovelocks artikel från 1983 (`watson-1983`), som
  kapitel 10 behandlar. [I förlagan finns två slags tusenskönor, svarta och
  vita — allmänt känt men inte kontrollerat i artikeln i det här passet.]
- Manualen är ovanligt ärlig om gränserna, och det är kapitlets bästa
  citat: "As a simulation of a real planetary system, SimEarth is a rough
  caricature — an extreme simplification." Evolutionen "closely follows
  Earth's evolution", och den art som blir intelligent bygger städer som
  människans. Under rubriken "Biases" står att Gaia-teorin "is
  controversial, and not an accepted truth in all scientific circles", och
  att spelet antar att intelligens är en evolutionär fördel — "we might
  just be flattering ourselves" (`bremer-1990`, inledningen, "Biases").
- Maxis kallade det inte spel utan *software toy*: ett tennisspel har en
  början, ett mål och ett slut; en boll kan man göra vad som helst med.
  Det närmaste ett sätt att vinna är händelsen Exodus (`bremer-1990`,
  "Software Toys" och referensdelen).
- Spelaren har en budget: energi som byggs upp med en enhet per cykel i den
  geologiska skalan och förbrukas av ingrepp (`bremer-1990`, referensdelen
  om tidsskalorna). Det är en kran i kapitel 2:s mening.
- *SimLife* kom 1992. I Maxis eget pressmaterial från april 1992 står att
  det är "the first evolutionary simulator scaled to personal computers",
  att spelaren kan ändra varje miljöfaktor och bygga organismernas arvsmassa
  från grunden för att sedan se dem utvecklas eller dö ut, och att det är
  "designed by Ken Karakotsios", planerat till mitten av 1992 för Macintosh
  med IBM- och Windows-versioner efter. En referensbok om tekniken bakom
  konstgjort liv följde med (`maxis-1992`; `karakotsios-1992`). En samtida
  recension beskriver sex färdiga scenarier, katastrofer att släppa lös, en
  laborationsbok för egna försök och en manual med litteraturlista
  (`fishkind-1993`).
- Hur SimLife räknade: enligt Grand, Cliff och Malhotra simulerades
  ekosystemet "using cellular automata techniques, and so makes little use
  of autonomous agent techniques" (`grand-1997`, avsnitt 2.2; de anger
  utgivningsåret 1993). [Någon primär teknisk beskrivning av SimLifes
  genom har jag inte funnit; manualen på engelska gick inte att få fram.
  Undertiteln "The Genetic Playground" och att Wright bistod med designen
  står i en odaterad Stanford-kursida,
  web.stanford.edu/class/sts129/Alife/html/Wright2.htm — sekundärt.]
- *Dwarf Fortress* hör hit som den procedurella världens ytterpunkt. Tarn
  och Zach Adams (Bay 12 Games) släppte den första offentliga versionen i
  augusti 2006; en ny utgåva kom på Steam genom Kitfox Games den 6 december
  2022 (`harris-2008`; `adams-2006`). Tarn Adams beskriver världsbygget så:
  höjdkartan görs med mittpunktsförskjutning; en temperaturkarta vägs med
  höjd och latitud; nederbörden justeras för orografiskt regn och
  regnskugga; dräneringen är "just another fractal"; biomen är inte
  grundstenar utan *uppstår* ur temperatur, nederbörd, höjd och dränering;
  erosionen skär fåror från bergens fot mot havet innan floderna läggs ut;
  och det hela "gives you a canvas for world history" (`harris-2008`).
  Spelets egen sida utlovar en värld med civilisationer och sekler av
  historia, över 200 berg- och mineralarter på geologiskt rimliga platser
  och ett väder med vind, fukt och luftmassor (`adams-2006`,
  bay12games.com/dwarves/features.html).

**Var nep-process står.** SimEarth och nep-process delar ambitionen att
låta mark, vatten, luft och liv räknas i samma värld, och SimEarths manual
säger själv var skillnaden ligger: en karikatyr, avvägd för en persondator
och "including a gaming aspect". Mot kapitel 2:s fyra skillnader:

- *Bevarande.* SimEarths spelare får energi per cykel att göra ingrepp
  med; nep-process har ingen spelare och inga kranar — näringen har
  konton (kapitel 16).
- *Inga spawnregler.* I SimEarth följer livet ett förutbestämt schema av
  klasser och arter; i nep-process finns inga arter i koden, bara individer
  med ärvda drag.
- *Fast tid.* SimEarth byter tidsskala för att hålla spelet i rörelse
  (tio miljoner år per cykel när det händer lite). Nep-process håller
  timticket och betalar för det i körtid (kapitel 3).
- *Skalan.* SimEarth räknar en hel planet grovt; nep-process räknar en
  enda region noga (kapitel 3). Dwarf Fortress bygger sitt
  landskap procedurellt, som en duk för historien; i modellen är terrängen
  randvillkoret för vattnet (kapitel 13 och 15). [Hur modellens terräng
  görs är inte kontrollerat i det här passet — jämför mot kapitel 13 innan
  likheten dras längre.]

---

## 11.2 Creatures to care for

**I allmänhet.**

- Hösten 1996 kom två konstgjorda husdjur nästan samtidigt. *Tamagotchi*
  släpptes av Bandai i Japan 1996: ett ägg med tre knappar och en liten
  LCD-skärm, ett djur som ska matas, lekas med, städas efter, få medicin
  och sova, som blir sjukt eller dör om det försummas, och som inte går att
  pausa. Idén kom från Akihiro Yokoi vid WiZ, som 1995 föreslog en bärbar
  husdjursleksak för Bandai, och utformades med Aki Maita på Bandai.
  Omkring 20 miljoner såldes i Japan första året och ungefär lika många i
  resten av världen (`strong-2025`). [Dagen 23 november 1996 står i flera
  sekundärkällor men inte i museets text — **ej verifierat** mot Bandai.]
  Tamagotchin har inget inre: det är en tillståndsmaskin med klocka. Det
  är omsorgen som är spelet.
- Det andra var *Creatures*, och där var det inre hela poängen. Spelet
  utvecklades av Millennium Interactive i Cambridge med Stephen Grand som
  upphovsman till tekniken (kallad CyberLife), gavs ut av Warner
  Interactive och Inscape, och kom i Europa sent 1996 och i USA och Japan i
  mitten av 1997 (`grand-1997`, fotnot s. 1; `cliff-1999`,
  sammanfattningen; `grand-1996`). Det är ett av få spel vars teknik är
  beskriven i en vetenskaplig artikel av dem som byggde det: Grand, Dave
  Cliff (University of Sussex) och Anil Malhotra, vid den första
  konferensen om autonoma agenter 1997 (`grand-1997`).
- Vad varelserna — nornerna — har inuti, enligt den artikeln
  (avsnittsnummer ur rapportversionen):
  - **En hjärna** på omkring 1 000 neuroner i 9 lober, förbundna med
    ungefär 5 000 synapser. En värld med tio varelser kräver omkring
    20 000 neuroner och 100 000 synapser per sekund, och det skulle gå på
    en 486:a (`grand-1997`, avsnitt 3.1). Loberna sköter uppmärksamhet,
    perception och val av handling; nätet lär sig under livet med en hebbsk
    mekanism.
  - **En biokemi.** Kemikalierna är "just arbitrary numbers in the range 0
    to 255" utan inneboende egenskaper; *emittrar* släpper ut dem när något
    i kroppen eller hjärnan ändras, *reaktioner* omvandlar dem, och
    *receptorer* läser halterna och ställer om något annat. Reaktionerna
    "are not defined by immutable chemical laws but by genes"
    (`grand-1997`, avsnitt 3.2).
  - **Drifter som kemi.** Varje drift — hunger, smärta, trötthet — är en
    kemikalie; händelser i världen ger driftshöjare eller driftssänkare.
    När en drift sänks bildas en belöningskemikalie som stärker de synapser
    som nyss var aktiva; när den höjs bildas en bestraffningskemikalie.
    Användarens klapp och dask på nornen verkar genom samma kanal
    (`grand-1997`, avsnitt 3 och 3.1 "Learning").
  - **Ett genom.** En sträng av byte, uppdelad i gener med skiljetecken, i
    en enda haploid kromosom. Vid förökning korsas föräldrarnas genom vid
    gengränserna; fel i korsningen ger tappade och dubblerade gener, och
    mutationer läggs till. Varje byte får mutera till vilket värde som
    helst utan att programmet kraschar. Generna kodar för strukturer —
    receptorer, reaktioner, lober — inte för yttre egenskaper
    (`grand-1997`, avsnitt 3.3).
  - Till och med sjukdomarna utvecklas: bakterier i världen bär antigener,
    muterar och ger en förenklad immunreaktion (`grand-1997`, avsnitt 3.2).
- Utfallet: över 500 000 skivor sålda 1999, och med fem till tio norner
  per installation uppskattade Cliff och Grand att uppemot fem miljoner
  norner fanns i världen — de kallar det ett globalt digitalt ekosystem och
  jämför uttryckligen med Yaegers PolyWorld och Rays Tierra (`cliff-1999`,
  sammanfattningen). Författarna prövade tanken att nornerna är "strong"
  artificial life (`grand-1997`, avsnitt 4).
- Före Creatures: PF.Magics *Dogz* och *Catz*, husdjur på skärmen som kan
  lära sig trick, nämns av Grand och medförfattare som närmaste kommersiella
  släkting (`grand-1997`, avsnitt 2.2). [Utgivningsåret 1995 för Dogz är
  **ej verifierat**.]
- Grand skrev senare en bok om tankarna bakom (`grand-2000`) **[posten
  kontrollerad; boken ej läst, inget påstående här vilar på den]**.

**Var nep-process står.** Creatures är det spel som ligger modellens fauna
närmast i uppbyggnad: nät, kemi och genom i varje individ. Tre skillnader
bär jämförelsen.

- Creatures kemikalier är tal utan egenskaper, och reaktionerna bestäms av
  generna. I nep-process är kroppens förråd massa av något bestämt — en
  kvävepool i proteinet, en kvävefri reserv av fett och glykogen — och
  omsättningen följer samband ur litteraturen som inte kan mutera
  (`material/20-animal-body.md`; kapitel 20). Det som ärvs är drag, inte
  kemins lagar.
- Nornen lär sig under livet, genom belöning och straff. Modellens djur lär
  sig ingenting; nätets vikter är gener (kapitel 22). Här är spelet
  rikare än modellen.
- Nornens värld är en kuliss, omkring femton skärmar bred och fyra hög,
  med föremål som leksaker och mat som bär egna skript (`grand-1997`,
  avsnitt 3). Nornen behöver inte bära sig ekologiskt; spelaren sköter om
  den. Det är precis den omsorg kapitel 2 säger att en simulering måste
  klara sig utan.

---

## 11.3 Evolution as a game mechanic

**I allmänhet.**

- *Spore* (Maxis, utgivet av Electronic Arts 2008, design Will Wright;
  `maxis-2008`) är det mest omtalade spelet med evolutionen som tema, och det
  tydligaste exemplet på skillnaden mellan evolution som berättelse och som
  process. Spelet har fem stadier — cell, varelse, stam, civilisation,
  rymd. Efter varje framgång får spelaren poäng att köpa kroppsdelar för och
  ritar själv om sin varelse i en redigerare (`kushner-2008`).
- Det som Spore verkligen räknade var något annat än urval, och det var
  svårt nog: *procedurell animation*. Eftersom spelaren kan bygga en
  varelse med vilket antal ben som helst måste gång, fotrytm och hållning
  räknas fram ur kroppens mått i stunden; Maxis kallade verktyget "an
  artist in a box", och varelser sparas som bygginstruktioner snarare än
  färdiga modeller (`kushner-2008`). Tekniken är publicerad av dem som
  gjorde den (`hecker-2008`) **[posten verifierad, artikeln ej läst]**.
  Spelarnas skapelser laddas upp och sprids till andras världar; Wright
  kallade det "a massively single-player experience" (`kushner-2008`).
  Redan före utgivningen hade spelare byggt över tre miljoner varelser
  (`zimmer-2008`).
- Biologernas dom. Carl Zimmer lät evolutionsbiologer pröva spelet inför
  utgivningen. Richard Prum vid Yale: "The mechanism is severely messed
  up", och "There's no progressive arrow that dominates nature". Neil
  Shubin i Chicago var mildare: "The differences between Spore and nature
  do not bother me." Charles Ofria vid Michigan State — som stommen för
  kapitel 8 nämner bland Avidas upphovsmän — hoppades att spelet inte skulle förvirra folk om vad
  evolution är. Wright svarade att han ville förmedla hur evolutionen kan
  ge "a surprising diversity of weird, interesting, strange things"
  (`zimmer-2008`).
- I oktober 2008 lät *Science*-reportern John Bohannon forskare betygsätta
  spelet under rubriken "Flunking Spore" (`bohannon-2008`) **[posten
  verifierad; artikeln bakom betalvägg, innehållet bara ur andra hand]**.
  Evolutionsbiologen T. Ryan Gregory sammanfattade felet i tre punkter som
  är användbara för kapitlet: ingen gemensam härstamning (varje varelse går
  tillbaka på sin egen cell från rymden), ingen variation (artfränderna är
  kopior av en själv) och inget urval ("There are no consequences for
  dying, since you just reappear at your nest") — citerat hos Zimmer i
  bloggposten "Bad Grades for Spore", 23 oktober 2008
  (carlzimmer.com/bad-grades-for-spore/). [Betygen i enskilda ämnen och
  Bohannons formulering att spelet får det mesta av biologin "badly,
  needlessly, and often bizarrely wrong" finns bara i andrahandsåtergivning
  (Slashdot) — **ej verifierat** mot artikeln.]
- Bryggan från forskningen: i NERO (kapitel 9) är evolutionen verkligen
  mekaniken — spelaren ställer upp övningar, och robotarnas nät utvecklas
  med rtNEAT medan spelet går (`stanley-2005`, sammanfattningen).
- De senare, små spelen gör det Spore inte gjorde:
  - *Species: Artificial Life, Real Evolution* (Quasar, Steam Early Access
    28 september 2018) beskriver sig som "a scientifically-grounded,
    emergent simulation of natural selection": varje varelse definieras av
    sina gener, avkomman är en slumpvis ändrad kopia av föräldrarna, och
    livets träd "constructs itself from a single species" (`quasar-2018`).
  - *The Bibites: Digital Life* (Léo Caussan, påbörjat 2017; Omnia Studios,
    Steam Early Access 4 mars 2025): varje bibit har "a unique brain and
    genetic information that evolves over generations", hjärnan är ett
    neuronnät som spelaren kan inspektera, och simuleringen omfattar
    energiöverföring, metabolism och matsmältning (`caussan-2025`). [Att
    hjärnorna bygger på NEAT är **ej verifierat**; sidorna säger bara
    "custom" algoritmer.]
  - *Equilinox* (ThinMatrix, 23 november 2018) är motpolen: ett stillsamt
    ekosystembygge där spelaren placerar ut växter och djur och "genetically
    modify your species"; att "evolve" en art är att låsa upp nästa
    (`thinmatrix-2018`). Evolutionen är här ett teknikträd.
- Mönstret: ju närmare ett spel kommer verkligt urval, desto mindre finns
  det för spelaren att göra. Species och Bibites är i praktiken akvarier
  med instrument. Spore gav spelaren pennan, och betalade med processen.

**Var nep-process står.** Modellen ligger på akvariesidan, och längre ut:
ingen ritar någon varelse, det finns inga poäng och inga stadier, och
urvalet är inget annat än att somliga djur hinner få ungar innan de svälter
(kapitel 24). Gregorys tre punkter är en bra checklista att låta läsaren
pröva modellen mot. Gemensam härstamning: ja, varje individ har ett id som
aldrig återanvänds och föräldrar. Variation: ja, drag och nätvikter muterar
och rekombineras. Urval: ja, döden är slutgiltig. Vad modellen däremot inte
kan visa är Spores ärende — de stora övergångarna. Den börjar med färdiga
växtätare och färdiga plantor, och dess evolution är finjustering av drag
över generationer, inte livets historia (kapitel 26).

**Friheter.** Jämförelsen är orättvis åt ett håll som bör sägas: spelen
måste gå på en hemdator i realtid och vara begripliga utan manual.
Nep-process får ta omkring tio timmar på sig för 150 år i den större
referensvärlden (CLAUDE.md, tidsåtgång; kapitel 3).

---

## Figurer

| id | figur | typ | bredd | underlag | läge |
|---|---|---|---|---|---|
| 11.1 | Tidslinje 1990–2025: SimEarth, SimLife, Tamagotchi och Creatures, Dwarf Fortress, Spore, Species, Equilinox, Bibites, med forskningens milstolpar från kapitel 8–9 ovanför (Tierra, PolyWorld, Sims, NEAT) | diagram | 2 spalter | årtalen i detta underlag och i 09 | går att rita själv |
| 11.2 | SimEarths skärm med Gaia-fönstret, eller Daisyworld-scenariot | bild | 1 spalt | skärmbild ur spelet eller figur ur manualen (`bremer-1990`) | kräver rättighet (Electronic Arts äger Maxis); alternativ: rita Daisyworlds återkoppling själv, delat med kapitel 10 |
| 11.3 | Nornens inre: lober, kemikalier, emittrar och receptorer, och slingan drift → belöning → synaps | schema | 2 spalter | `grand-1997` figur 3 och 5 som förlaga | rita om själv; skärmbild av en norn kräver rättighet |
| 11.4 | Två sätt att "utvecklas": Spores redigerare (spelaren köper delar för poäng) mot mutation, variation och urval i en population | schema | 1 spalt | `kushner-2008`; Gregorys tre punkter | går att rita själv; skärmbild ur Spore kräver rättighet (Electronic Arts) |
| 11.5 | Tabell: vad räknas och vad offras — SimEarth, Creatures, Spore, Species/Bibites, nep-process mot kapitel 2:s fyra skillnader | tabell | 2 spalter | detta underlag | går att göra |

## Ännu inte i modellen

- Inlärning under livet (Creatures har den).
- Någon spelare: modellen har ingen ingång för ingrepp under körning, och
  ska inte ha det (kapitel 2).
- Livets stora övergångar; modellen börjar med färdiga livsformer.

## Källor i kapitlet

- Nya, i `partII-0911.bib` (22): `bremer-1990`, `wright-1990`,
  `watson-1983`, `maxis-1992`, `karakotsios-1992`, `fishkind-1993`,
  `grand-1997`, `grand-1998` (tidskriftsversionen, ej läst, ej använd i
  texten), `cliff-1999`, `grand-1996`, `grand-2000`, `strong-2025`,
  `kushner-2008`, `zimmer-2008`, `bohannon-2008`, `hecker-2008`,
  `maxis-2008`, `harris-2008`, `adams-2006`, `quasar-2018`,
  `caussan-2025`, `thinmatrix-2018`. Dessutom `stanley-2005` ur kapitel 9.
- Lästa i fulltext i passet: SimEarths manual (`bremer-1990`), Maxis
  pressmaterial (`maxis-1992`), rapportversionen av `grand-1997`. Övriga som
  webbsida, sammanfattning eller post.
- `watson-1983` hör egentligen till kapitel 10; samordna nyckeln med det
  kapitlets underlag så att posten inte dubbleras.
- Saknas och behövs: Bohannons artikel i fulltext; SimLifes engelska manual
  (för genomets uppbyggnad); en primärkälla för Spores utgivningsdag i
  september 2008 och för Wrights föredrag "The Future of Content" vid GDC
  2005 (bara belagt i spelpressen); Bandais egen uppgift om Tamagotchins
  första dag; en källa för Dogz utgivningsår.
- Rättat mot stommen: (1) SimEarth är Wrights *och Fred Haslams* design,
  med Lovelock som namngiven medhjälpare — inte bara "Maxis". (2) SimLife
  är Ken Karakotsios spel, inte Wrights. (3) Creatures är inte Grands
  ensamverk i litteraturen: den tekniska källan är Grand, Cliff & Malhotra
  1997, och spelet kom i Europa 1996 men i USA först 1997. (4) "Senare"
  spelen har fått år och upphov: Species 2018 (Early Access), Equilinox
  2018, Bibites 2025 på Steam (projektet från 2017), Dwarf Fortress 2006.
  (5) Stommens formulering om Spore håller, och har nu belägg i Zimmer 2008
  och (i andra hand) Bohannon 2008.


---

# Kapitel 11 (The Games) — källpass 6 december 2026

Kapitelfil: `book/chapters/11-games.tex` (187 rader, läst i sin helhet).
Radnummer avser den filen. Arbetsfiler: `k11/dl/` (hämtat), `k11/txt/`
(text), `k11/bin/h2t.py` (html till text). Klientnamn vid all hämtning:
`kallpass/1.0 (bibliographic check)`.

**Det viktigaste förbehållet först.** SimEarths manual (`bremer-1990`), som
bär nästan hela avsnittet "Simulated planets" (r. 18–39, två ordagranna
citat, och r. 60–66 i modellrutan), har **inte** kunnat prövas. Den enda
fria kopian hos Internet Archive (`Mac_SimEarth_manual`) är en
tredjepartsuppladdning (uppladdare en privatperson, samling *folkscanomy*),
alltså varken arkivets egen skanning eller utgivarens uppladdning, och
reglerna tillåter då inte hämtning. Arkivets egen skanning
(`simearthlivingpl0000unse`, Maxis 1993, 230 bilder) är utlåningsspärrad
och svarade 401. Alla ställen som vilar på manualen står därför som EJ
PRÖVAD; där en annan läst källa säger samma sak anges det.

---

## 1. De redan citerade källorna (17 nycklar)

### 1.1 bremer-1990 — SimEarth, manualen
Läsnivå nu: **post** (oförändrad). Inte hämtad, se ovan. Biblioteksposten
hos Internet Archive för arkivets egen skanning ger: titel "SimEarth the
living planet", utgivare "Orinda, CA : Maxis", år 1993 (en senare
Macintosh-upplaga). Författarnamnet Michael Bremer och året 1990 står inte i
den posten.

| rad | kapitlet säger | dom |
|---|---|---|
| 18 | SimEarth gavs ut av Maxis 1990 | EJ PRÖVAD (Maxis och Orinda belagt i biblioteksposten; året 1990 inte) |
| 19–20 | upphovsraden: Wright och Haslam, "design assistance" Lovelock | EJ PRÖVAD. Förenligt med Kelly 1994, kap. 13: Wright är "the author of SimCity and coauthor of SimEarth" [läst i fulltext] |
| 20–22 | inledning av Lovelock; spelet bygger på hans Gaia-teori | EJ PRÖVAD. Kelly 1994, kap. 13: "SimEarth was meant to model Lovelock's and Margulis's Gaia hypothesis" [läst i fulltext] — observera *och Margulis* |
| 22–26 | planeten räknas som helhet; fyra tidsskalor; tio miljoner år per cykel | EJ PRÖVAD |
| 26–28 | femton klasser om sexton arter; en symbol är en population | EJ PRÖVAD |
| 28–30 | Daisyworld ingår som scenario | EJ PRÖVAD |
| 32–34 | citatet "As a simulation of a real planetary system, SimEarth is a rough caricature---an extreme simplification." | EJ PRÖVAD (ordalydelsen okontrollerad) |
| 34–37 | "Biases": Gaia omstridd; intelligens som fördel; "we might just be flattering ourselves" | EJ PRÖVAD (ordalydelsen okontrollerad) |
| 37–39 | Maxis kallade det *software toy*; tennismatchen och bollen | Tennis- och bolliknelsen EJ PRÖVAD. Själva begreppet STÄMMER mot två andra lästa källor: grand-1997 avsnitt 2.2 (rapporten s. 2): "Maxis pioneered the concept of 'software toys' as opposed to 'computer games'… a game is usually played in one (extended) session, until an 'end condition' is reached, and a score or high-score is awarded; in contrast, use of a toy does not imply a score or an aim"; Kelly 1994 kap. 13: "Because Sim games are so hard to control, he likes to call them Software Toys… You don't win, any more than you might win at gardening." |
| 60–61 (modellrutan) | spelaren får energi varje cykel | EJ PRÖVAD |

### 1.2 watson-1983 — Watson & Lovelock, Daisyworld
Läsnivå nu: **fulltext** (s. 284 läst). Filen fanns redan:
`refs/inkommande/Biological homeostasis of the global environment the parable of Daisyworld.pdf`
(Taylor & Francis nyutgåva, samma artikel; filnamnet följer inte
nyckelregeln — byt gärna till `watson-1983.pdf`, jag har inte rört den).

- r. 28–29, "Lovelock's own toy model, Daisyworld": **STÄMMER** i sak.
  Sammanfattningen s. 284: modellen "was first described by Lovelock
  (1982)". Ordet "toy model" är kapitlets; artikeln kallar den "parable".
- Postens DOI 10.1111/j.1600-0889.1983.tb00031.x finns hos Crossref
  (Tellus B 35B(4):284–289, september 1983). Pdf:en bär den nyare DOI:n
  10.3402/tellusb.v35i4.14616 för samma artikel. Inget fel i posten.

### 1.3 maxis-1992 — Maxis pressmaterial april 1992
Läsnivå nu: **fulltext** (`refs/inkommande/maxis-1992.pdf`, 19 s., skannat
arkivdokument; brevet s. 1 och bladet "SimLife Background" s. 2–3 lästa;
resten av filen gäller SimAnt-utställningen).

- r. 41, "designed by Ken Karakotsios": **STÄMMER**. "Designed by Ken
  Karakotsios, a well-known Apple developer." (s. 3)
- r. 41–45, "Maxis announced it as the first evolutionary simulator scaled
  to personal computers…": **STÄMMER**. "SimLife is the first evolutionary
  simulator scaled to personal computers." "Every environmental and
  biological factor is open to change…" "The genetic makeup of the organisms
  within the system can be created from scratch so players can observe the
  evolution and mutation of their uniquely imagined creatures." "…species
  that evolve - or become extinct" (s. 2).
- r. 41, "SimLife followed in 1992": **AVVIKER / inte belagt**. Bladet säger
  bara "scheduled for release in mid-1992" och "Now in beta format, SimLife
  will be released in mid-1992 for Macintosh computers"; brevet (20 april
  1992) säger "plans to release … this summer". Det är en plan, inte en
  utgivning. Grand m.fl. anger "SimLife by Maxis, released in 1993"
  (grand-1997, avsnitt 2.2), och recensionen i COMPUTE! är från augusti
  1993. Se förslag 5.1.

### 1.4 fishkind-1993 — COMPUTE! nr 155
Läsnivå nu: **fulltext** (webbtext hos atarimagazines.com, hela
recensionen; sparad `k11/txt/fishkind-1993.txt`). Sidhuvudet: "COMPUTE!
ISSUE 155 / AUGUST 1993 / PAGE 93", rubrik "SimLife", "by Beth C.
Fishkind". Posten stämmer.

- r. 41–45 (samciterad med maxis-1992): **STÄMMER** för det den bär: "You
  build an ecosystem and fill it with life, then test your world by changing
  genetics and/or messing with the laws of physics." Orden "first
  evolutionary simulator" och "from scratch" står bara i maxis-1992.
  Recensionen ger undertiteln "The Genetic Playground", sex färdiga
  scenarier, laborationsbok och litteraturlista.

### 1.5 adams-2006 — Dwarf Fortress (spelet)
Läsnivå nu: **fulltext** av utgivarens sidor (bay12games.com/dwarves/ och
features.html, sparade som text). r. 47–49: se 1.6; utvecklingsloggen på
huvudsidan har rubriken "2006 Log" som äldsta år. Sidan features.html bär
dessutom: "A dynamic weather model tracks wind, humidity and air masses…"
och "Over two hundred rock and mineral types … placed in their proper
geological environments."

### 1.6 harris-2008 — intervjun med Tarn Adams
Läsnivå nu: **fulltext** (gamedeveloper.com, hela intervjun; daterad
"February 27, 2008", "John Harris, Contributor").

- r. 47–48, "the brothers Tarn and Zach Adams": **STÄMMER** ("programmer
  Tarn 'Toady One' Adams and his brother Zach").
- r. 48, "first released in 2006": **STÄMMER** ("I finally got it out in
  August 2006").
- r. 50–53, höjdkarta, temperatur, regn, erosion: **STÄMMER**. "First, it
  uses midpoint displacement to make an elevation map. It also makes a
  temperature map (biased by elevation and latitude) and a rainfall map
  (which it later biases with orographic precipitation, rain shadows, that
  sort of thing)." "It picks out the bases of the mountains … then it runs
  temporary river paths out from there … until it get to the ocean … This
  will generally leave some good channels to the ocean, so it runs the real
  rivers after this."
- r. 53–54, biomen uppstår: **STÄMMER**. "The biomes are not the basics,
  they arise, at least in DF, from several factors: temperature, rainfall,
  elevation, drainage."
- r. 54–55, "a canvas for world history": **STÄMMER**. "At this point, it
  looks at the biomes available in each region and sets up plant and animal
  populations. This gives you a canvas for world history." (Sägs alltså
  efter att växt- och djurpopulationerna lagts ut, inte bara om terrängen.)

### 1.7 strong-2025 — The Strong, Tamagotchi
Läsnivå nu: **fulltext** (museumofplay.org, hela sidan; "Inducted: 2025",
"Published on: March 6, 2025").

- r. 74, "In the autumn of 1996": **GÅR INTE ATT FINNA** här; museet säger
  bara "First released in Japan in 1996". Belagt i ny källa, se 2.3.
- r. 75, "the Japanese toy maker Bandai": **STÄMMER** ("Japanese toy maker
  Bandai").
- r. 75–76, ägg, tre knappar, liten skärm: **STÄMMER** ("three input buttons
  and a small non-backlit LCD screen"; "iconic egg-shape").
- r. 76–78, mata, leka, städa, lägga; sjukdom och död; ingen paus:
  **STÄMMER** ("snack time, meal time, play time, bathroom visits,
  time-outs, general attention, medicine and care, and nap time";
  "could result in sickness and death"; "a Tamagotchi's lifecycle could not
  be paused").
- r. 78–79, tjugo miljoner i Japan och ungefär lika många i övrigt:
  **STÄMMER** ("Within its first year, about 20 million units of the toy
  were sold in Japan alone and another 20 million in other markets").
  Observera att "första året" hos museet gäller båda talen.
- r. 79–80, "A Tamagotchi has no insides. It is a clock and a table of
  states": **GÅR INTE ATT FINNA**. Museet säger inget om hur leksaken är
  byggd inuti; det talar tvärtom om "the complex life cycle of the cyber
  creature". Påståendet har ingen källa (se 5.4).

### 1.8 grand-1997 — Grand, Cliff & Malhotra
Läsnivå nu: **fulltext**, i rapportversionen (Millennium Technical Report
9601 / Sussex CSRP 434, 8 s., © 1996), hämtad från universitetets rapport-
arkiv och sparad som `refs/inkommande/grand-1997.pdf`. Den tryckta
konferensversionen hos ACM svarade 403. Sidor nedan är rapportens.

- r. 83–84, "developed by Millennium Interactive in Cambridge":
  **STÄMMER** (fotnot 1, s. 1; adress "Quern House, Mill Court, Cambridge").
- r. 84, "with Stephen Grand as the originator of its technology": **GÅR
  INTE ATT FINNA**. Rapporten säger "The core Artificial Life techniques
  developed by Millennium for use in Creatures are referred to as
  CyberLife" (fotnot 1); Grand är förstaförfattare, mer står inte.
- r. 84–86, "one of few games whose workings are described in a scientific
  paper by those who built it": **STÄMMER** ("Publications in the scientific
  literature describing commercial interactive entertainment software
  products are rare", avsnitt 2.2, s. 2).
- r. 86, "a *norn*": **GÅR INTE ATT FINNA** i den här källan — ordet "norn"
  förekommer inte i rapporten, som genomgående säger "creatures". Det står
  i cliff-1999 (sammanfattningen: "The agents, known as 'norns'").
- r. 86–88, omkring tusen neuroner i nio lober, omkring fem tusen synapser,
  lär under livet: **STÄMMER** ("approximately 1,000 neurons, grouped into 9
  lobes, and interconnected through roughly 5,000 synapses", 3.1, s. 3; "A
  Hebbian learning mechanism allows the neural network to adapt during the
  lifetime", sammanfattningen).
- r. 88–91, kemikalier, emittrar, reaktioner, receptorer: **STÄMMER**
  ("Chemicals. These are just arbitrary numbers in the range 0 to 255 …
  Chemicals have no inherent properties", 3.2, s. 6).
- r. 91–92, "Every drive, hunger, pain or tiredness, is a chemical":
  **STÄMMER** ("Each creature maintains a set of chemicals representing
  'drives', such as 'the drive to avoid pain', 'the drive to reduce
  hunger'"; tiredness nämns i duschexemplet; 3.1.2 "Learning", s. 6).
- r. 92–95, belöning och straff: **AVVIKER (lätt)**. Källan: "DriveReducer +
  Drive → Reward", "DriveRaiser → Drive + Punishment"; "Drive reduction
  therefore increases the weights of excitatory synapses while drive
  increase reinforces inhibitory ones." Straffet gör alltså inte "the
  opposite" på samma synapser utan förstärker de *hämmande*. Om handen:
  "stroking it (which generates a positive, 'reward' reinforcement signal)
  or slapping it (to generate a negative, 'punishment' reinforcement
  signal)" (s. 2) — källan säger "stroking", inte "pat", och säger inte
  uttryckligen att handen går via drifterna. Se förslag 5.5.
- r. 95–96, genomet: **STÄMMER** ("The genome is a string of bytes, divided
  into isolated genes by means of 'punctuation marks'"; "parental genes are
  crossed and spliced at gene boundaries … A small number of random
  mutations", 3.3, s. 7).
- r. 96–97, "The genes code for structures … not for outward traits":
  **AVVIKER (lätt)**. Källan: "Some of our genes simply code for outward
  characteristics … However, the vast majority code for structure, not
  function. … Genes in our creatures' genomes therefore code for structures
  such as chemo-receptors, reactions and brain lobes, rather than outward
  phenomena such as disease-resistance, fearlessness or strength." (s. 7).
  Kapitlets "not" är för absolut. Se förslag 5.6.
- r. 98–99, "defined not by immutable chemical laws but by genes":
  **STÄMMER** ("Reactions are not defined by immutable chemical laws but by
  genes", s. 6).
- r. 116–117 (modellrutan, men om spelet), "a stage set a few screens
  wide": **AVVIKER**. "the world measures approximately 15 screens
  horizontally by 4 screens vertically" (avsnitt 3, s. 2). Se förslag 5.7.
- Upplysning: rapporten (skriven före lanseringen) säger "available in
  North America and Europe from late 1996"; cliff-1999 rättar till Europa
  sent 1996, USA och Japan mitten av 1997.

### 1.9 cliff-1999 — Cliff & Grand, Artificial Life 5(1)
Läsnivå nu: **sammanfattning** (Crossref; oförändrad). MIT Press svarade
403 (botkontroll); OpenAlex anger ingen öppen kopia.

- r. 99–100, "By 1999 more than half a million copies had been sold":
  **STÄMMER** ("Over 500,000 Creatures CD-ROMS have now been sold").
- r. 100–101, fem till tio norner, mot fem miljoner: **STÄMMER** ("each
  installed copy of Creatures can support 5 to 10 simultaneously existing
  individual norns, it seems reasonable to estimate that there are up to 5
  million norns"). Källan säger "up to", kapitlet "approaching".
- r. 102, "a global digital ecosystem, as they called it": **STÄMMER**
  (titeln; "the Creatures digital ecosystem").
- Allt i artikelns löptext är EJ PRÖVAT.

### 1.10 maxis-2008 — Spore (spelet)
Läsnivå nu: **fulltext** av Steams butikssida (utvecklare "Maxis™",
utgivare "Electronic Arts", Steam-datum 19 dec 2008).

- r. 123, "designed by Will Wright and published in 2008": **STÄMMER**, men
  butikssidan nämner inte Wright; det gör kushner-2008 ("Wright's Spore")
  och zimmer-2008 ("Spore's designer, Will Wright"). Utgivningsdagen finns
  nu i primärkälla, se 2.5.
- r. 126–127, de fem stadierna: **STÄMMER** ordagrant: "Play through Spore's
  five evolutionary stages: Cell, Creature, Tribe, Civilization, and Space."

### 1.11 kushner-2008 — IEEE Spectrum
Läsnivå nu: **fulltext** (spectrum.ieee.org, hela artikeln).
**Posten kan fyllas i:** Crossref ger IEEE Spectrum 45(9):36–40, september
2008, doi 10.1109/MSPEC.2008.4607929.

- r. 126–129: fem stadier **STÄMMER** ("The game unfolds through five
  stages"). Poängen: "a single-celled organism that gobbles up microbes and
  plants to accrue DNA points. Once the spore collects enough DNA, an
  editing palette pops up that lets you design the next evolutionary stage
  of the creature's body." Att poängen används till att *köpa delar* står
  tydligare hos Zimmer ("it gains DNA points, which the player can use to
  add parts like tails for swimming or spikes for defense"). "After each
  success" står i ingen av dem. **STÄMMER i sak**; lägg till zimmer-2008.
- r. 131–134, gång och hållning räknas fram ur kroppens mått: **STÄMMER**
  ("each creature can have any number of features and appendages";
  "The animation algorithms start by looking at the number of legs, the
  length of each leg, and the creature's bodily symmetry to calculate
  something called a walking ratio … The algorithms will also compute the
  rhythm of a creature's footfalls … The overall gait takes all these
  factors into account, along with the dimensions of the torso and head").

### 1.12 hecker-2008 — ACM TOG 27(3)
Läsnivå nu: **post** (oförändrad). ACM: ingen öppen kopia enligt OpenAlex;
författarens sida (chrishecker.com) svarade "The site is temporarily down"
vid tre försök under passet. r. 131–134: **EJ PRÖVAD** mot den här källan
(stället bärs av kushner-2008).

### 1.13 zimmer-2008 — "Gaming Evolves"
Läsnivå nu: **fulltext** (författarens återgivning, carlzimmer.com; "The
New York Times, September 1, 2008", "Reprinted with permission").

- r. 135–136, Zimmer lät evolutionsbiologer pröva spelet före utgivningen:
  **STÄMMER** ("Dr. Near and Dr. Prum have spent a few evenings testing out
  Spore … the game goes on sale Friday"; bloggposten 23 okt: "I had a couple
  evolutionary biologists play around with it").
- r. 136–137, Prum-citatet, "Richard Prum of Yale": **STÄMMER**
  ("'The mechanism is severely messed up,' Dr. Prum said"; Near är
  "assistant professor at Yale" och "The chairman of Dr. Near's department,
  Richard Prum").
- r. 137–138, Shubin: **STÄMMER** ("Neil Shubin, a paleontologist at the
  University of Chicago"; "The differences between Spore and nature do not
  bother me."). Upplysning: Shubin hörde inte till dem Zimmer lät spela;
  "Mr. Wright came to show off Spore to him".
- r. 134–135, "The biologists' verdict was mixed": **STÄMMER** (bloggposten:
  "positive–though decidely mixed–marks").

### 1.14 bohannon-2008 — "Flunking Spore", Science
Läsnivå nu: **post** (oförändrad). science.org svarade 403. PubMed-posten
(18948523): "The Gonzo Scientist. Flunking Spore", Science 24 oktober 2008,
322(5901):531.

- r. 139–141, "A report in *Science* that autumn … 'Flunking Spore'":
  titel, tidskrift och datum **STÄMMER** (post). Att forskarna *betygsatte*
  spelet är bara belagt i andra hand: Zimmers bloggpost 23 oktober 2008
  ("In today's issue of Science, John Bohanon describes the reactions of a
  number of other biologists … a wiki Bohanan set up for an in-depth report
  card") [andra hand].
- r. 143–146, Gregorys tre punkter: **STÄMMER mot Zimmers bloggpost**, som
  citerar artikeln: "There's no shared common descent between species,
  since every single creature in Spore can trace its lineage back to a
  different single-celled organism that arrives from space." "When you run
  into other members of your species, they are always identical clones of
  you." "There are no consequences for dying, since you just reappear at
  your nest." [andra hand]. Bloggposten skriver "Ryan Gregory" utan
  initial och utan yrke; "T. Ryan" är belagt i Crossref-posten för
  bohannon-2010. "the biologist" står i ingen läst källa om just honom.
  Att det är *tre* punkter är kapitlets uppställning; Gregory säger själv
  "virtually none of the key ingredients of evolution".

### 1.15 quasar-2018 — Species
Läsnivå nu: **fulltext** (Steams butikssida; utvecklare och utgivare
"Quasar", 28 sep 2018, Early Access). r. 148–151: **STÄMMER** ("a
scientifically-grounded, emergent simulation of natural selection"; "Every
creature is uniquely defined by its genes."; "the tree of life constructs
itself from a single species"). Sidan bär en anmärkning om att senaste
uppdateringen är över fyra år gammal.

### 1.16 caussan-2025 — The Bibites
Läsnivå nu: **fulltext** (Steams butikssida, Omnia Studios, 4 mars 2025;
thebibites.com). r. 152–154: **STÄMMER** ("Each Bibite has a unique brain
and genetic information that evolves over generations"; "Analyze their
Neural Network brains and genetic information"; thebibites.com: "From
energy transfer and conservation, to physics, to metabolisms and
digestion"; "created by Léo Caussan in 2017").

### 1.17 thinmatrix-2018 — Equilinox
Läsnivå nu: **fulltext** (Steams butikssida, 23 nov 2018; equilinox.com).
r. 155–157: **STÄMMER** ("a relaxing nature game"; "evolve your current
wildlife to unlock more exotic plants, trees and creatures"; equilinox.com:
"More exotic species can be unlocked by genetically modifying and evolving
your species!"). "evolution as a technology tree" är kapitlets tolkning.

---

## 2. Löpande underlag ur nya källor

### 2.1 SimEarth och "software toys" (r. 18–39)
- Kevin Kelly, *Out of Control* (1994), kap. 13 "God Games", avsnittet
  "Electronic godhood" (författarens webbutgåva, ch13-b): "SimEarth has no
  narrative or fixed goals -- a nonstarter for many adults." [läst i
  fulltext]
- Samma avsnitt: "SimEarth was meant to model Lovelock's and Margulis's
  Gaia hypothesis, which it succeeded in doing to a remarkable degree.
  Fairly serious changes in the simulated Earth's atmosphere and geology are
  compensated by convoluted feedback loops in the system itself. For
  instance, overheating the planet increases biomass production, which
  reduces CO2 levels, which cools the planet." [läst i fulltext]
- Samma avsnitt, om styrbarheten: "Players sometimes complain that SimEarth
  appears to run without regard to human control." Johnny Wilson ("a gaming
  expert and author of a SimEarth handbook") säger att SimCity "is much
  more satisfying as a game, because you get more instant and clear
  feedback". [läst i fulltext] — ett belägg för kapitlets fråga om vad som
  ges upp för spelbarheten, åt motsatt håll: här är det simuleringen som
  kostar spelet.
- Samma avsnitt: "Will Wright, the author of SimCity and coauthor of
  SimEarth … Because Sim games are so hard to control, he likes to call
  them Software Toys. You diddle with them, explore, try out fantasies, and
  learn. You don't win, any more than you might win at gardening." [läst i
  fulltext]
- Webbutgåvan har inga sidnummer; hänvisa till kapitel.

### 2.2 SimLife (r. 41–45)
- Kelly 1994, kap. 17 "An Open Universe" (ch17-h): "Ken Karakotsios, a
  former Apple employee, recalled, 'Every time I met a computer I tried to
  program the Game of Life into it.' This eventually led to a remarkable
  Macintosh a-life program called SimLife. In SimLife you create a hyperlife
  world and set loose little creatures into it to coevolve into a
  complexifying artificial ecology." [läst i fulltext]
- Kelly 1994, kap. 22 "Prediction Machinery" (ch22-i): Karakotsios värld
  "(which eventually became the game of SimLife) provides tools to
  god-players who can then create up to 32 virtual species of animals and
  32 species of plants. The artificial animals and plants interact,
  compete, prey upon each other and evolve. 'What's the longest you've had
  your world running?' I asked him. 'Oh,' he moans, 'only a day. You know
  it's really hard to keep one of these complex worlds going.'" [läst i
  fulltext] — ett konkret fall för kapitlets tes: den som byggde SimLife
  fick inte sin värld att hålla mer än ett dygn.
- grand-1997 avsnitt 2.2 (s. 2): SimLife "was simulated using cellular
  automata techniques, and so makes little use of autonomous agent
  techniques"; "One of the first pieces of entertainment software explicitly
  promoted as drawing on Artificial Life research was SimLife by Maxis,
  released in 1993". [läst i fulltext]

### 2.3 Hösten 1996 (r. 74–80, 82–86)
- Bandais egen historiksida: "Tamagotchi was released on November 23, 1996.
  This 'handheld care toy' became a big fad mainly among high school girls."
  "Over 100,000,000 units have been shipped worldwide since 1996. (As of
  July 2025)". [läst i fulltext, bandai-2025]
- Gamasutra 22 maj 1998, ingressen till intervjun med Toby Simpson
  (CyberLife): "After 4 years in development, and more than 20 years of
  previous research the CyberLife team was able to unleash Creatures to the
  general public on November 11th 1996." "Published by GT Interactive the
  title was a world wide success". I intervjun: "Work on the underlying
  systems that eventually made up Creatures started back in 1993, although
  the genetically specified brain model we used in Creatures was not
  developed until early 1995." "There have been millions of Norns out there
  now!" [läst i fulltext, jenkins-1998]
- Tillsammans: 11 och 23 november 1996, tolv dagar isär [egen räkning].
  "almost at once" håller. (Utgivaren anges olika: Warner Interactive och
  Inscape i grand-1997 fotnot 1, GT Interactive i jenkins-1998. Kapitlet
  nämner ingen utgivare; låt det vara så.)

### 2.4 Dwarf Fortress i en vetenskapligt utgiven text (r. 47–55)
- Tarn Adams, "Simulation Principles from Dwarf Fortress", *Game AI Pro 2*
  (adams-2015, finns redan i book-extra.bib; pdf i refs/inkommande, text i
  k02/txt), s. 519: "The process begins with an elevation map, generated
  based on a randomized fractal. Next, it creates several map layers, which
  include temperature, rainfall, drainage, vegetation, and salinity. … In
  the next phase of the simulation, temporary rivers wear down the
  mountains, followed by permanent rivers that flow from high ground to low
  ground." s. 520: "it is tempting to spawn particular biomes or allow a
  fractal to directly define the biomes. However, Dwarf Fortress achieved
  much better results by handling fields separately: temperature, rainfall,
  elevation, drainage, etc. The interplay of those fields determined the
  final biome"; "the world maps improved greatly when rain shadows were
  taken into consideration". [läst i fulltext]
- Förslag: citera `\parencite{harris-2008}` och `\parencite[519--520]{adams-2015}`
  tillsammans på r. 55; den senare är Adams egen text och har sidor.
  (Crossref ger kapitlets sidor som 519–522; posten har 519–521.)

### 2.5 Spore (r. 123–146)
- Electronic Arts pressmeddelande 14 augusti 2008: Spore "has gone gold and
  will be available for the Mac and PC at retailers September 5 in Europe
  and September 7 in North America and Asia Pacific"; rubrik "Long-
  Anticipated Game from Gaming Luminary, Will Wright". [läst i fulltext,
  ea-2008; pdf sparad]. Uppföljningen 24 september 2008: "sold through more
  than one million copies at retail worldwide … since shipping worldwide on
  September 7th"; "more than 25 million creatures, vehicles and buildings"
  [läst i fulltext; samma utgivare, ingen egen post].
- Bohannon, Gregory, Eldredge & Bainbridge (2010), "Spore: Assessment of the
  Science in an Evolution-Oriented Game" (Springer): bokkapitlet där
  betygsättningen från *Science* är utvecklad, med Gregory som
  medförfattare. Sammanfattningen: spelets upphovsmän "consistently implied
  that it realistically depicted the biological and cultural evolution of
  species from the cellular stage"; "Wright has called The Sims a 'software
  toy,' rather than a game". [läst sammanfattningen, bohannon-2010].
  Kapitlets text bakom betalvägg; Gregorys tre punkter är **inte**
  kontrollerade där.
- Zimmer 2008 bär mer som kapitlet kan använda: "Winning Spore's DNA points
  does not work even as a remote metaphor" (Zimmers egen mening); Ofria:
  "I do hope that it doesn't confuse people as to what evolution is all
  about"; Wright: "It's manure to seed future scientists"; "So far, people
  have built more than three million creatures." [läst i fulltext]

---

## 3. Nycklar, läsnivå, sparad fil

| nyckel | läsnivå | fil |
|---|---|---|
| bremer-1990 | post | — (fri kopia är tredjepartsuppladdning; arkivets egen skanning 401) |
| watson-1983 | fulltext (s. 284) | fanns: `refs/inkommande/Biological homeostasis … Daisyworld.pdf` |
| maxis-1992 | fulltext (s. 1–3) | fanns: `refs/inkommande/maxis-1992.pdf` |
| fishkind-1993 | fulltext (webbtext) | `k11/txt/fishkind-1993.txt` |
| adams-2006 | fulltext (utgivarens sidor) | `k11/txt/bay12-main.txt`, `bay12-features.txt` |
| harris-2008 | fulltext (webbtext) | `k11/txt/harris-2008.txt` |
| strong-2025 | fulltext (webbtext) | `k11/txt/strong-2025.txt` |
| grand-1997 | fulltext (rapportversionen) | **ny:** `refs/inkommande/grand-1997.pdf` |
| cliff-1999 | sammanfattning | — (MIT Press 403) |
| maxis-2008 | fulltext (butikssida) | `k11/txt/steam-spore.txt` |
| kushner-2008 | fulltext (webbtext) | `k11/txt/kushner-2008.txt` |
| hecker-2008 | post | — (författarens sida nere) |
| zimmer-2008 | fulltext (webbtext) | `k11/txt/zimmer-2008.txt`, `zimmer-2008-badgrades.txt` |
| bohannon-2008 | post | — (science.org 403) |
| quasar-2018 | fulltext (butikssida) | `k11/txt/steam-species.txt` |
| caussan-2025 | fulltext (butikssida, egen sida) | `k11/txt/steam-bibites.txt`, `bibites.txt` |
| thinmatrix-2018 | fulltext (butikssida, egen sida) | `k11/txt/steam-equilinox.txt`, `equilinox.txt` |
| adams-2015 (införd, kap. 2) | fulltext | fanns: `refs/inkommande/adams-2015.pdf` |
| **kelly-1994** (ny) | fulltext (kap. 13 b, 17 h, 22 i) | `k11/txt/kelly-1994-ch13.txt`, `-ch17-h.txt`, `-ch22-i.txt` |
| **bandai-2025** (ny) | fulltext (webbtext) | `k11/txt/bandai-2025.txt` |
| **jenkins-1998** (ny) | fulltext (webbtext) | `k11/txt/jenkins-1998.txt` |
| **ea-2008** (ny) | fulltext | **ny:** `refs/inkommande/ea-2008.pdf`; `k11/txt/ea-2008.txt` |
| **bohannon-2010** (ny) | sammanfattning | — (Springer, betalvägg) |

Gamla: 13 fulltext, 1 sammanfattning, 3 post. Nya: 4 fulltext, 1
sammanfattning.

---

## 4. Kapitlets \note{...}

Filen har **en** `\note` (inte två); därtill två arbetsmärken som inte är
noter: kommentaren r. 2–3 och `\openingimage`-textens "(rights to be
cleared)" r. 4.

| rad | not | läge |
|---|---|---|
| 141–143 | "Bohannon 2008 not read; Gregory's three points are from Zimmer's blog post 'Bad Grades for Spore', 23 October 2008" | **Olöst, men bekräftad som riktig.** Science svarade 403; artikeln är fortfarande oläst. Bloggposten är läst och bär de tre citaten ordagrant (1.14). Posten bohannon-2008 är bekräftad mot Crossref och PubMed (24 okt 2008, s. 531). Två vägar: (a) hämta artikeln för hand (avsnitt 8) och stryk noten; (b) citera öppet i andra hand, se förslag 5.8. Bloggposten har ingen egen bib-post; den ligger på samma webbplats som zimmer-2008 (carlzimmer.com/bad-grades-for-spore/) och behöver en om väg (b) väljs — se avsnitt 7. |
| 4 | bildtexten "(rights to be cleared)" | utanför källpasset |

---

## 5. Ställen där texten säger mer än källorna — med förslag

**5.1 (r. 41) SimLifes år.** Källan bär en plan för mitten av 1992, inte en
utgivning; Grand m.fl. säger 1993.
> \emph{SimLife} followed, designed by Ken Karakotsios. In April 1992 Maxis
> announced it for release that summer as the first evolutionary simulator
> scaled to personal computers, …

(belägg: maxis-1992, s. 1–3). Vill man ha ett år i texten måste manualens
eller förpackningens copyrightrad läsas; det är inte gjort.

**5.2 (r. 18–39) Allt ur SimEarths manual är okontrollerat i det här
passet.** Inget förslag till ändrad ordalydelse — texten kan vara riktig —
men de två ordagranna citaten (r. 32–34, 36), talen (fyra tidsskalor, tio
miljoner år, femton klasser, sexton arter) och upphovsraden måste läsas mot
manualen för hand innan de trycks. Vill man under tiden ha ett läst belägg
för två av påståendena:
> … the game, it says, is based on his Gaia theory \parencite{bremer-1990};
> Kevin Kelly, who watched it played, wrote that it ``was meant to model
> Lovelock's and Margulis's Gaia hypothesis'' and had ``no narrative or
> fixed goals'' \parencite[ch.~13]{kelly-1994}.

och för r. 37–39:
> Maxis did not call it a game at all but a \emph{software toy}. The
> difference, as the makers of \emph{Creatures} later put it, is that a
> game is played until an end condition is reached and a score awarded,
> while a toy implies neither \parencite{grand-1997}.

(grand-1997, avsnitt 2.2; rapporten s. 2). Tennis- och bolliknelsen kan stå
kvar först när manualen är läst.

**5.3 (r. 74) "In the autumn of 1996".** Stämmer, men inte ur
strong-2025. Lägg till beläggen:
> In November 1996 two artificial pets appeared within a fortnight of each
> other. The \emph{Tamagotchi}, from the Japanese toy maker Bandai, went on
> sale on 23 November \parencite{bandai-2025}; …

och vid r. 82: "The other was \emph{Creatures}, released in Europe on 11
November \parencite{jenkins-1998, cliff-1999}". (Cliff och Grand:
"released in Europe in late 1996 and in the United States and Japan in
mid-1997".) Vill man inte ha datum räcker "late in 1996".

**5.4 (r. 79–80) "A Tamagotchi has no insides. It is a clock and a table of
states".** Ingen läst källa beskriver leksakens inre. Inom det lästa:
> A Tamagotchi asks for care and nothing else: neglect any of its needs and
> the pet sickens and dies \parencite{strong-2025}. The caring is the game.

**5.5 (r. 92–95) Belöning och straff.**
> When a drive is reduced a reward chemical forms and strengthens the
> excitatory synapses that were recently active; when it is raised, a
> punishment chemical strengthens the inhibitory ones. The player's
> stroking or slapping hand gives the same two signals
> \parencite{grand-1997}.

**5.6 (r. 96–97) Vad generna kodar för.**
> A few genes code directly for outward traits, but the great majority
> code for structures---receptors, reactions and lobes---and the reactions
> themselves, the authors note, are defined not by immutable chemical laws
> but by genes.

**5.7 (r. 116–117, modellrutan) "a stage set a few screens wide".**
> And the norn's world is a stage set, some fifteen screens wide and four
> high \parencite{grand-1997}, with toys and food.

**5.8 (r. 139–146) Science och Gregory.** Om artikeln inte hämtas:
> A report in \emph{Science} that October carried the heading ``Flunking
> Spore'' \parencite{bohannon-2008}. As Zimmer quoted it, the biologist
> Ryan Gregory found ``virtually none of the key ingredients of
> evolution'': no common descent, since every creature goes back to its own
> cell from space; no variation, since one's fellows ``are always identical
> clones of you''; and no selection, since ``there are no consequences for
> dying''.

("that October": Science 24 oktober 2008. "T. Ryan" kan stå kvar — namnet
är belagt i Crossref-posten för bohannon-2010 — men "had researchers grade
the game" bör då bytas mot något Zimmer faktiskt säger, t.ex. "set up a
report card".)

**5.9 (r. 84) "with Stephen Grand as the originator of its technology".**
Inte belagt i grand-1997 eller i sammanfattningen av cliff-1999.
> It was developed by Millennium Interactive in Cambridge, and it is one of
> few games whose workings are described in a scientific paper by those who
> built it: Stephen Grand and Anil Malhotra of Millennium, with Dave Cliff
> of the University of Sussex \parencite{grand-1997}.

(Tillhörigheterna står i rapportens författarrad.)

**5.10 (r. 86) "a norn" med hänvisning till grand-1997.** Ordet står inte
där. Flytta `\parencite{cliff-1999}` fram eller lägg till den vid ordet:
"Each creature, a \emph{norn} \parencite{cliff-1999}, has a brain …".

**5.11 (r. 127–129) Poängen i Spore.**
> As it eats and grows the creature earns ``DNA points'', which the player
> spends on new parts in an editor \parencite{kushner-2008, zimmer-2008}.

("After each success" står i ingen av dem.)

**5.12 (r. 8–10) Öppningsmeningen.** "into millions of homes" bärs av
talen längre ned (Tamagotchi, Creatures) men "some of them computed more
than the researchers' own programs did" har inget belägg i någon läst
källa. Närmast kommer Grand m.fl.: "probably the only commercial product
available that allows home users to interact with artificial autonomous
agents whose behavior is controlled by genetically-specified neural
networks interacting with a genetically-specified biochemical system"
(s. 7), och Cliff och Grands jämförelse med PolyWorld och Tierra
(sammanfattningen). Förslag:
> … into millions of homes, and one of them put a learning brain, a
> chemistry and a genome into every creature it sold.

**5.13 (r. 184–186) "be understood without a manual".** Kapitlet citerar
själv SimEarths manual två gånger, och fishkind-1993 beskriver SimLifes
manual med handledning, referensdel och litteraturlista. Förslag:
> The games had to run in real time on a home computer and be worth an
> evening to someone who had paid for them.

**5.14 (r. 20–22) "his Gaia theory".** Kelly skriver "Lovelock's and
Margulis's Gaia hypothesis". Om manualen bara nämner Lovelock är kapitlets
ordalydelse en riktig återgivning av manualen; kontrollera när den läses.

---

## 6. Obelagda förnamn, yrken, nationaliteter, institutioner och årtal

| rad | uppgift | läge |
|---|---|---|
| 18 | SimEarth "1990" | obelagt i det här passet (manualen oläst) |
| 19 | "Fred Haslam" | obelagt i det här passet (manualen oläst) |
| 41 | SimLife "1992" | bara som plan; grand-1997 säger 1993 (5.1) |
| 48 | "Zach" Adams, "brothers" | belagt (harris-2008) |
| 74 | "autumn of 1996" | belagt i nya källor (2.3), inte i den citerade |
| 75 | "Japanese toy maker" | belagt (strong-2025) |
| 83–84 | "in Cambridge" | belagt (grand-1997, adressen) |
| 84 | "Stephen Grand as the originator of its technology" | obelagt (5.9) |
| 100 | "Dave Cliff" | belagt (författarrad) |
| 123 | Spore "2008" | belagt (ea-2008: 5 och 7 september 2008) |
| 136–137 | "Richard Prum of Yale" | belagt (zimmer-2008) |
| 137 | "Neil Shubin of Chicago" | belagt ("University of Chicago") |
| 143 | "the biologist T. Ryan Gregory" | "T. Ryan" belagt (Crossref, bohannon-2010); "biologist" och hans lärosäte inte lästa i någon källa |
| 139–140 | "that autumn" | belagt (24 oktober 2008, Crossref/PubMed) |

---

## 7. Arbeten belagda utan post

- Zimmer, C. (2008). "Bad Grades for Spore". Bloggpost 23 oktober 2008,
  carlzimmer.com/bad-grades-for-spore/ [läst i fulltext]. Behöver en post
  (förslag till nyckel: `zimmer-2008b`) om noten på r. 141 löses genom
  öppen andrahandshänvisning. Jag har inte skrivit posten eftersom valet är
  författarens; uppgifterna står här.
- Electronic Arts (24 september 2008). "Spore Begins With a Big Bang! One
  Million Games Sold and 25 Million Creations Uploaded". Pressmeddelande
  [läst i fulltext; `k11/txt/ea-2008-million.txt`].
- Starr, P. (1994). "Seductions of Sim: Policy as a Simulation Game". *The
  American Prospect*, 1 april 1994 (prospect.org) [läst i de delar som
  nämner SimEarth och SimLife]: "In SimEarth and SimLife, the object is to
  create sustainable environments and avoid extinctions." Gäller annars
  SimCity, som kapitlet inte tar upp.
- Donovan, T. (2011). "The Replay Interviews: Will Wright". Gamasutra 23
  maj 2011 [läst]: frågan nämner att SimEarth byggde på "James Lovelock's
  Gaia theories"; Wright säger inget eget om SimEarth där. Bär inget.
- Kelly, K. (1994). "Will Wright: The Mayor of SimCity". *Wired* 2.01
  [läst]: nämner SimEarth och SimLife bara i en fråga om skolor. Bär inget.
- Lovelock (1982), första beskrivningen av Daisyworld, enligt watson-1983
  s. 284 [andra hand; ej uppsökt].

---

## 8. Fria för människa, hämtas för hand

| källa | länk | vad som hände |
|---|---|---|
| bremer-1990, SimEarths manual (viktigast) | https://archive.org/details/Mac_SimEarth_manual | fri, men tredjepartsuppladdning — inte hämtad enligt regeln |
| samma, arkivets egen skanning (1993) | https://archive.org/details/simearthlivingpl0000unse | 401, utlåningsspärrad |
| bohannon-2008 | https://www.science.org/doi/10.1126/science.322.5901.531b | 403 |
| cliff-1999 | https://direct.mit.edu/artl/article/5/1/77/2311/The-Creatures-Global-Digital-Ecosystem | 403 (botkontroll) |
| grand-1997, tryckta versionen | https://dl.acm.org/doi/pdf/10.1145/267658.267663 | 403 (rapportversionen läst i stället) |
| hecker-2008 | https://www.chrishecker.com/Real-time_Motion_Retargeting_to_Highly_Varied_User-Created_Morphologies | "site temporarily down" (ingen spärr; pröva igen) |
| bohannon-2010 | https://link.springer.com/chapter/10.1007/978-1-84882-825-4_6 | bara sammanfattningen fri |
| Gingold 2016, *Play Design* (avhandling, UC Santa Cruz) | https://escholarship.org/uc/item/4g35s1hn (länken okontrollerad) | escholarship.org 403 på alla anrop; inte sökt på annan värd |
| Pearce 2002, "Sims, BattleBots, Cellular Automata God and Go" (Game Studies 2:1) | https://www.gamestudies.org/0102/pearce/ | ingen anslutning (tidsgräns tre gånger) |
| Wright-intervjun i Discover | https://www.discovermagazine.com/discover-interview-will-wright-15892 | 403 |

Inte sökta, eftersom kapitlet inte säger något de skulle bära: Forrester
1969 och kritiken, Bogost 2007, Wardrip-Fruin, Bedau, Lobo 2007, Adams &
Adams 2006– utöver det ovan. SimCity nämns inte i kapitlet.
