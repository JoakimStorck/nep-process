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
