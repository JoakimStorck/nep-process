# 24 Populationen — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller (här `docs/design-regleringen.md`; randen
och invandringen `docs/varldens-skala.md` 5.3; scenarierna
`docs/scenariers-anatomi.md`).*

## Kapitlets bärande fråga

Hur förs egenskaper vidare mellan generationer i modellen, och vad avgör
hur många djur det blir? Läsaren ska förstå tre saker:

1. Fortplantning, strid och rang går att bygga ur fysik och kroppens
   kapital, utan ett tak på antalet.
2. Modellens populationer **boomar och kraschar ändå**. Det är olöst.
3. Den centrala lärdomen: striden om betet reglerar inte, eftersom
   förloraren betar lika mycket per kilo som vinnaren.

**Förbehåll som gäller hela kapitlet.**

- *Regleringen mättes i den gamla världen.* Serien 0235–0249 mättes på
  torusvärlden `f6-256`, som nu är arkiverad, med ticken 14,6 timmar och
  under florans insvängning. Ingenting av det är ommätt i den öppna
  regionen med timtick.
- *Bruset mellan frön är stort.* Utdödstiden varierar minst fyrtio månader
  mellan körningar med samma mekanism. I `oppen6` är födslarna per frö sd
  omkring 13 kring ett medel omkring 28 på 400 tick (TODO.md 2, 0390).
  Över ett år med timtick gav sex frön av samma kod 22–119 födslar
  (`runs/p0417/ar-efter-s*.txt`).

---

## 24.1 Arvet

**I naturen.**

- *Diploida djur.* Däggdjur bär två uppsättningar kromosomer, en från varje
  förälder. Vid könscellsbildningen blandas föräldrarnas kromosomer, och
  överkorsning byter bitar inom dem. Gener nära varandra på samma kromosom
  följer därför ofta med varandra (koppling). Dominans gör att ett anlag
  kan döljas. [allmän kunskap — källa behövs]
- *Mutation och drift.* Mutation tillför variation, och genetisk drift tar
  bort den, snabbare ju mindre den effektiva populationen Ne är. För en
  neutral, additiv egenskap blir jämvikten mellan dem ungefär
  `V = 2·Ne·σ_m²`, där σ_m² är mutationsvariansen per generation (Lynch &
  Hill 1986). [allmän kunskap — källa behövs]
- *Flaskhalsar.* En population som går genom en flaskhals tappar variation,
  och egenskaper kan driva långt utan selektion. [allmän kunskap]
- *Art och kompatibilitet.* Arter skiljs åt genom att avkomman mellan dem
  blir färre eller sämre. Igenkänning och partnerval är ofta det första
  hindret. [allmän kunskap — källa behövs]

**I modellen.** *Byggt*, `genetics.py`, `phenotype.py`.

- *Genomet* är en vektor med 46 tal i logitrummet. Varje tal är ett
  **locus**, och `phenotype.derive_pheno` gör det till en egenskap genom
  att lägga en sigmoid över ett deklarerat spann. Exempel: vuxenmassa
  0,2–4 kg, kullstorlek 1–6, kost, vapen, sällskaplighet, synnivå,
  rörlighet, parningsfas och hjärnans två lagerbredder 8–40.
- *Samma vektor för växter och djur.* Flora och fauna har samma vektor,
  och varje loci läses av den ena eller den andra.
- *Nätvikterna* (kap. 22) är också arvsmassa.
- *Rekombination* (`genetics.recombine`). Varje locus väljs oberoende från
  en av föräldrarna (likformig överkorsning), och nätets vikter likaså, en
  och en. Varje unge i en kull får en egen dragning.
- *Mutation:*
  - de flesta loci muteras med sannolikheten 0,15 och ett normalsteg med
    sd 0,05;
  - kosten och vapnet, "livsformens" loci, muteras långsammare, med 0,02
    och 0,005;
  - nätets vikter muteras med 0,10 och 0,08;
  - locusen kläms vid ±4.
- *Hjärnans storlek ärvs, men inte kopplingarna.* Ger de nya talen andra
  lagerbredder än förälderns slumpas vikterna om.
- *Kompatibiliteten* (`genetic_compatibility`) är en gaussisk tärning över
  medelkvadratavståndet mellan föräldrarnas loci, med σ = 2. För två
  godtyckliga djur blir den omkring 0,9. Djuren väljer aldrig bort en
  partner.

**Förankring.** Mutationssteget är härlett ur mutation–drift-jämvikten
(kommentaren i `genetics.MutationConfig`):

- *Mätt i p91:* sd bland 264 avkommor var 0,0017 fenotypenheter. Vid
  `V = 2·Ne·σ_m²` motsvarar det Ne omkring fem, i ett bestånd på 20–50.
- *Kravet:* för att flytta en egenskap en halv fenotypenhet på 200
  generationer behövs σ_m 0,008–0,018.
- *Valet:* `σ·√p` = 0,019.
- *Klämman vid ±2 gjorde en vägg av representationen* (p182). Tre egenskaper
  "landade" exakt på klämman, och det gick inte att skilja från ett
  biologiskt optimum. Klämman höjdes till ±4.

**Friheter.**

- **Haploid och fri rekombination.** Varje locus ärvs för sig, utan
  koppling, dominans eller kromosomer.
- **Nätets vikter korsas en och en.** Det bryter samanpassade vikter; i
  neuroevolutionen kallas det problemet med konkurrerande konventioner.
  [allmän kunskap — källa behövs]
- **Bäraren ger nätet.** Har föräldrarna olika arkitektur ärvs vikterna
  från den som bär fostret (`recombine` kopierar `g1`, och `_spawn_child`
  skickar bäraren som `g1`). Det följer av koden och är inte en uttalad
  regel.
- **Kompatibiliteten räknas över alla loci, även osynliga.** Ett verkligt
  djur kan inte se en partners arvsmassa.
- **Grundarna dras likformigt över fenotyprummet**, med undantag:
  - kosten sätts som växtätare (0370);
  - `sociability` ges medel 0,8 i scenariot.

  Den stående variationen är alltså ett val i scenariot.

> **Formler för referens.**
> Fenotyp `x = x_min + (x_max − x_min) · sigmoid(locus)`.
> ★ Mutation–drift: `V ≈ 2·Ne·σ_m²`.
> Kompatibilitet `P = exp(−d²/(2σ²))`, med σ = 2.

---

## 24.2 Två kön

**I naturen.**

- *Fishers princip* (Fisher 1930). Om det föds färre hanar får varje hane
  fler avkommor, och föräldrar som får söner vinner. Kvoten dras mot 1:1,
  eller mot lika investering i könen. Det är frekvensberoende selektion,
  och den är svag nära jämvikten. [allmän kunskap — källa behövs]
- *Kromosomer avgör könet.* Hos däggdjur avgör könskromosomerna: hanen är
  heterogametisk (XY), och varje unge får sitt kön genom ett myntkast vid
  befruktningen. [allmän kunskap]
- *Två kön kostar.* Bara hälften av populationen bär avkomma ("den dubbla
  kostnaden för sex"), och partnern måste hittas. I glesa bestånd ger det
  en Allee-effekt: tillväxten faller när individerna blir för få för att
  hitta varandra. [allmän kunskap — källa behövs]

**I modellen.** *Byggt.*

- *Könet dras vid födseln* med ett myntkast, `_bearare` = slump < 0,5, för
  varje unge, grundare och invandrare (0239). Kvoten är 1:1 med binomialt
  brus. Den kan varken ärvas eller driva.
- *Parningen kräver olika roller* (0238). Bäraren blir dräktig. Partnern
  betalar 5 % av sitt energitak och kan para sig igen direkt.
- *Partnerkanalen* (0237). Ett parningsberett djur söker närmaste
  parningsberedda av andra könet. Parningen verkställs inom 3 celler, och
  kompatibiliteten är en tärning.
- *Säsongen.* Parningsgrinden öppnas kring årets temperaturtopp. Skärpan
  (`breed_sync`) och förskjutningen (`breed_phase`) är ärftliga, så
  synkroniseringen kommer ur världen och inte ur delad genetik.

**Förankring.**

- *Två kön kostar* (*Mätt*, torusvärlden): tre fjärdedelar av parningarna
  föll (0238). Fyra frön av fem dog ut.
- *Honorna svälter först i kraschen* (0239). Andelen bärare bland levande
  föll under 0,35, lägst 0,08, i månad 45–65. Dräktighet och laktation
  betalas ur en krympande föda, och det tar just det kön som begränsar
  antalet födslar.
- *Bärarandelen vid födseln* är 0,4866 av 6 548, −2,2 SD. Ingen mekanism
  har hittats, och den bevakas.

**Friheter.**

- **Könen heter "bärare" och "partner".** De skiljer sig bara i
  fortplantningen: samma kropp, samma vapen, ingen könsdimorfism och ingen
  strid om partner.
- **Fishers princip kan inte verka.** Kvoten är given (*Beslutat*, §12.1).

**Vägval.** Två regler föll innan myntkastet:

1. *"Den tyngre bär"* var en runaway. Att vara lättare än partnern slapp
   alltid dräktigheten, och vuxenmassan kollapsade mot golvet (0187).
2. *Ett ärftligt locus för benägenheten att bära* stängde runawayen, men
   locuset **drev som en släktmarkör genom flaskhalsarna**. Andelen bärare
   gick från 0 till 0,80 i samma frö, och Fishers jämvikt nåddes aldrig
   (*Falsifierat*, `runs/konskvot`).

Lärdomen hör ihop med 24.1: i en population med Ne omkring fem är drift
starkare än Fishers svaga frekvensberoende selektion.

---

## 24.3 Fortplantningen som kapital

**I naturen.**

- *Kapital eller inkomst.* Livshistorieteorin skiljer mellan
  *kapitalavelare*, som bekostar fortplantningen ur lagrade reserver, och
  *inkomstavelare*, som bekostar den med löpande intag (Jönsson 1997;
  Stephens m.fl. 2009). Små däggdjur är mest inkomstavelare, eftersom de
  kan lagra lite. [allmän kunskap — källa behövs]
- *Däggdjurets dyraste fas.* För en däggdjurshona är laktationen ofta
  dyrare än dräktigheten. [allmän kunskap — källa behövs]
- *Kullstorlek mot ungens storlek.* Avvägningen är klassisk (Smith &
  Fretwell 1974, `smith-1974`, formulerad för frön och avkomma i
  allmänhet).
- *Säsongsbundna födslar* är vanliga hos betare i tempererat klimat och
  lägger ungarna när växtligheten är som bäst. [allmän kunskap]
- *r- och K-livshistorier.* I glesa, växande bestånd gynnas snabb
  fortplantning, i täta bestånd konkurrensförmåga och större avkomma.
  [allmän kunskap — källa behövs]

**I modellen.** *Byggt*, `population.py`, kroppens energi i
`docs/metabolismen.md`.

- *Grinden* (`_ready_to_reproduce_slot`) är den enda hårda grinden. Den
  kräver att djuret:
  - lever och inte är dräktigt;
  - har avsvalningen bakom sig;
  - har mager massa minst `M_repro_min`, alltså 15–45 % av den ärftliga
    vuxenmassan;
  - har reservandelen `E_frac ≥ E_repro_min`;
  - är i parningssäsong.

  **Grinden läser kapital** (lagrad energi och kroppens storlek), inte
  inkomst och inte trängsel.
- *Mognaden är massa, inte ålder* (0181). En kropp som svultit som ung
  mognar sent.
- *Kullen* avrundas stokastiskt ur det ärftliga talet `litter` (1–6). Ett
  värde på 2,3 ger alltså tvåor sju gånger av tio, och axeln förblir
  kontinuerlig för selektionen.
- *Fostret* byggs i kroppen med en massberoende takt och bärs som massa.
  Födseln sker när fostret nått målet.
- *Avsvalningen* är dräktighet gånger två (laktationen är lika lång som
  dräktigheten), så en stor unge kostar både massa och tid.
- *Diande ungar* bärs av modern och står på hennes plats. De avvänjs vid
  25 % av vuxenmassan, med ett tak i tid.
- *Grundare och invandrare* sätts in utan avsvalning (0372).

**Förankring.**

- *Mödrarna är mätta även i kraschen* (*Mätt*, torusvärlden 0235). Median
  `E_frac` vid parningen var 0,95–0,99. I en scramble finns alltid någon
  som är mätt, och det är den som parar sig. Regleringen verkar genom att
  ungar föds och dör, inte genom att färre föds.
- *Livshistorien skenar under boomen.* I det värsta fröet krympte
  medianmassan femton gånger (0,37 → 0,02 kg), och föräldrar födde vid 1,8
  månaders ålder. Ingenting gör en liten kropp dyr nog i en trängd värld.
- *I den öppna regionen* (4 december, efter 0372) stänger grinden mest på
  säsongen (43–44 % av djurtickarna) och på massan (20–29 %). Närmaste
  redo partner står i median 268–412 m bort.

**Friheter.**

- **Laktationens längd är en multipel av dräktigheten**, `lactation_k` = 1,
  utan källa i grunddokumentet.
- **Partnerns kostnad, 5 % av energitaket,** är satt.
- **Säsongen läser temperaturtoppen** direkt ur världen, inte dagslängd
  eller födan.

**Vägval.** Den inkomstbaserade grinden är *Förslag* (§11.2). Grinden
skulle läsa nettointaget den senaste tiden mot vad dräktigheten kräver.
Risken är en strängare grind i svansen efter kraschen, där varje födsel
räknas.

---

## 24.4 Strid, rang och den som viker

**I naturen.**

- *Uthållighetskriget.* Maynard Smith 1974 beskrev det: två djur som
  tävlar om en resurs med kostnad i tid, där den som ger upp först
  förlorar. Hök–duva-spelet (Maynard Smith & Price 1973) förklarar varför
  de flesta strider är ritualiserade. [allmän kunskap — källa behövs]
- *Sekventiell bedömning.* Enquist & Leimar 1983 modellerade striden som
  ett statistiskt test av motståndarens styrka. Jämbördiga djur trappar
  upp och strider länge, olikvärdiga avgör fort. [allmän kunskap — källa
  behövs]
- *Rangordning.* Hackordningen beskrevs först hos höns (Schjelderup-Ebbe
  1922). Den gör konflikter billiga: de flesta avgörs genom att den lägre
  viker. En rangordning bygger antingen på individuell igenkänning eller
  på statussignaler som storlek, horn och färg. [allmän kunskap — källa
  behövs]
- *Vinnar- och förlorareffekten.* Den som nyss vunnit vinner oftare igen.
  [allmän kunskap]
- *Knuff eller vapen.* Hovdjur knuffas och skadas sällan, rovdjur bits och
  skadas ofta. [allmän kunskap; det står som förankring i
  `docs/design-regleringen.md` 5]

**I modellen.** *Byggt* 0240–0249.

- *Vapnet* är locuset `predation`, vapnets storlek och skärpa, och bärs som
  vävnad: vid fullt vapen 3 % av den magra massan.
  - Underhållet följer av Kleiber, så vapnet kostar utan en egen
    kostnadskonstant.
  - Skärande tänder maler inte: fiberjäsningen får faktorn
    `1 − predation`. Tänderna bär avvägningen mellan att slåss och att
    smälta gräs.
- *En skadefysik* (`phenotype.skada_per_anfall`) gäller predation, försvar
  och strid:
  - skadan är `D_max · (1 + 9·vapen)/10 · M_angripare / M_mottagare`;
  - arbetet i en stöt är proportionellt mot angriparens massa;
  - knuffen är grunden och vapnet en förstärkning upp till tio gånger.
- *Striden om betet* (`Population._strid_om_betet`). Två djur inom
  attackavståndet som båda betar i samma tick möts. Varje djur står ut
  till gränsen `θ`, som är det minsta av två värden:
  - betets värde i reparationsenergi;
  - den skada djuret har kvar till döden.

  **Ingen slåss till döden om en måltid.** Den som först når sin gräns
  förlorar. Striden varar `t = t_min²/t_max`, så olikvärdiga avgör nästan
  direkt. Båda tar skadan och betalar rusningens energi.
- *Rangen* (0247–0249):
  - Djuret minns vinst eller förlust mot varje motståndare per id. Den som
    förlorat viker utan strid.
  - Den underordnade utmanar om den bedömer att den nu skulle vinna, på det
    som syns: storlek, vapen och skada.
  - Vid ett första möte underordnar sig den som skulle förlora **även med
    full insats**. Det är fysiken som avgör var de stora skillnaderna
    börjar, inte en tröskel.
- *Förloraren lämnar fläcken* (0248). Den som förlorar eller viker får
  flyktens fart bort från vinnaren, och betar där den hamnar.

**Förankring och utfall** (*Mätt*, torusvärlden, `runs/p246`–`runs/p249`,
fem frön, 150 månader):

- *Storleken avgör.* Vinnaren är tyngst i 87–94 % av striderna och
  hungrigast i bara 43–49 %. Hungern avgör inte, trots att betets värde
  ingår i gränsen.
- *Efter 0249 avgörs 93–99 % av mötena utan strid*, och det är
  underordningen vid första mötet som bär det, inte minnet.
- *Tre fjärdedelar av mötena är första möten.* Populationen byts fort, och
  en rangordning byggd på bekantskap får aldrig fäste.
- *Den centrala lärdomen* (0248): **förloraren som lämnar fläcken betar
  lika mycket eller mer per kilo än vinnaren**, 1,03–1,33 gånger. Födan är
  inte knapp där och när djuren strider. Då kan contest inte fördela någon
  brist, hur striden än är utformad. Toppen, kraschen och utdöendet låg
  inom bruset genom hela serien.
- *Striden har formen av ett modellantagande.* Formen för stridens längd
  har den sekventiella bedömningens mönster (Enquist & Leimar) men är inte
  härledd ur den.

**Friheter.**

- **Konstanterna i skadefysiken är förankrade i beteendet**, inte uppmätta.
  - Förstärkningen 9 kommer ur att knuffar sällan skadar men bett ofta gör.
  - Normeringen säger att ett fullt beväpnat djur dödar ett jämstort i
    ett anfall.
  - Rusningen är tio gånger basalen i fem minuter (Weibel och Hoppeler,
    ingen fil i refs/).
- **Striden gäller bete, inte partner.** I naturen slåss oftast hanarna om
  honorna (*Förslag*, §11.9).
- **Vinnar- och förlorareffekten är inte byggd.** Den kräver en ny
  konstant.
- **Ritualiserade strider kodas inte** (*Beslutat*, §13). De ska uppstå om
  de lönar sig.
- **Stridens skala är dygnstickens.** Striden och rangen mättes vid
  14,6-timmarsticken och är inte ommätta vid timtick.

**Vägval.** Den första versionen var fel. Strid stod för 40–63 % av
dödsfallen, med medianåldern tre dygn. Diande ungar stred mot modern, och
en liten kropp med billig reparation stod ut till döden. Tre gränser
rättade det: inga diande i strid, gränsen kapad vid den kvarvarande
skadan, och en förkortad strid.

> **Formler för referens.**
> ★ Gränsen `θ = min(betets värde / reparationskostnad per skadeenhet,
> D_max − D)`; tiden till gränsen `t = θ / r`.
> Stridens längd `t = t_min · (t_min / t_max)`.
> Skadetakten `r = D_max · (1 + 9·vapen)/10 · M_motståndare / M_egen`.

---

## 24.5 Rovdjur och byte

**I naturen.**

- *Predation reglerar och formar.* Den klassiska bilden är Lotka–Volterras
  kopplade svängningar och Hollings funktionella svar (typ I–III) för hur
  rovdjurets intag beror på bytets täthet. [allmän kunskap — källa behövs]
- *Rovdjuren tar oftast de svaga.* Unga, gamla och sjuka tas oftast. Och
  bytet slår tillbaka: skador från bytet är en verklig kostnad för
  rovdjuret. [allmän kunskap — källa behövs]
- *Specialisering.* Övergången mellan växtätare och köttätare kräver
  anpassningar i tänder, tarm och beteende. [allmän kunskap]

**I modellen.** *Byggt* (`_step_predation`).

- *Vem anfaller.* Ett djur anfaller sin sensingträff inom 15 m om
  `predation · diet^1,5 ≥ 0,20`, alltså om vapnet och kosten tillsammans
  räcker.
- *Bytet* tar skadan ur skadefysiken och dör om den når `D_max`. Det slår
  tillbaka med samma fysik; en angripare som dör får orsaken "försvar".
- *Flykten* är nivå 1 i behovstrappan. Hotbedömningen läser motpartens
  arvsmassa (kap. 22, känt fel).

**Förankring** (*Mätt*, torusvärlden):

- Predationen dödade först efter 0242–0243: 4–15 % av dödsfallen, nästan
  bara ungar på 25–53 gram.
- Angriparen åt efter 72 % av dödandena men bara 8,7 % av bytet under de
  följande tio tickarna. Aptiten begränsas av reservens plats, samma regel
  som för betare.
- *Vapnet selekteras nedåt* i tre frön av fem (0241). Det är det första
  locus där selektion syns mot driften.

**Friheter.**

- **I dagens scenarier finns i praktiken inga rovdjur.** Grundarna är
  växtätare (`kost: vaxtatare`, 0370), och jakten vinner 0,0 % av besluten
  i ettårskörningarna (`runs/p0417`).
- **Predationen kan bara uppstå genom evolution** av kost och vapen, och
  de loci muteras långsamt.
- **Vapnet är ingen egen massa i bokföringen.** Bygget, kvävet och kadavret
  räknar det inte.
- **Kött ger en ren betare noll** ur kadavrets lättsmälta del, vilket är
  fel mot naturen (öppen rad, `docs/metabolismen.md`).

---

## 24.6 Boom och krasch

**I naturen.**

- *Två slags konkurrens.* Nicholson 1954 skilde mellan *scramble* och
  *contest*. [allmän kunskap — källa behövs]
  - I en scramble delar alla på det som finns. När det inte räcker lider
    alla, och populationen kan överskjuta och krascha.
  - I en contest tar vissa individer en hel andel och andra ingen. Det ger
    stabil reglering.
- *Ren scramble* ger i diskreta modeller lätt överkompensation och
  svängningar. [allmän kunskap — källa behövs]
- *Klassiska kollapser.* Renarna på S:t Matthew Island växte från 29 till
  omkring 6 000 och föll till 42 efter att laven betats ner (Klein 1968).
  [allmän kunskap — källa behövs; talen ur minnet, kontrolleras]
- *Täthetsberoende reglering* kan komma ur flera mekanismer:
  - interferens vid betet (Beddington–DeAngelis);
  - revir och utvandring;
  - inkomstbaserad fortplantning;
  - växternas refugier, alltså delar som inte kan betas;
  - predation.

  [allmän kunskap — källa behövs]
- *Allee-effekten.* Vid låg täthet kan tillväxten bli negativ, när partner
  inte hittas. [allmän kunskap]

**I modellen.**

- *Ingen bärförmåga som konstant* (*Beslutat*, §2). Ett tak, en logistisk
  term eller en dödlighet som stiger med `N/K` är förbjudna. Regleringen
  ska falla ut ur något djuren gör.
- *Förloppet* (*Mätt*, torusvärlden `f6-256`, 0235, `runs/reglering`):
  varje körning följer samma förlopp.
  - boomen kommer kring månad 20–45, med toppen 521–5 400 djur;
  - sedan en krasch och en svans på låg täthet;
  - svansen slutar oftast i utdöende.
- *Fyra hypoteser prövades* (0235):
  1. **Konkurrensen är scramble.** Hela fördelningen av vuxnas täckning
     sjunker i kraschen, och ingen grupp behåller tillgången.
  2. **Dräktighetens fördröjning förklarar inte kraschen.**
  3. **Ungdödligheten är täthetsberoende men slår till sent.**
  4. **Livshistorien skenar** (24.3).
- *Toppen över serien 0235–0249* föll med två kön, inte med striden. Alla
  fem frön dör ut i 0249, i månad 82–145.
- *Var och när födan är knapp* är **inte mätt** (*Förslag*, §11.1). Det är
  förutsättningen för all contest, och nästa steg i P5.

**I dag, i den öppna regionen med timtick** (`runs/p0417`, `oppen6`, sex
frön, ett år):

- beståndet går från 40 till 53–134;
- 22–119 födslar och 56–117 dödsfall;
- floran växer från 16 000 till 21 000 plantor under året.

`oppen6` är ett rökprov och inte en ekologisk värld (`docs/scenariers-anatomi.md`
3). Det finns ingen långkörning med fauna i den öppna regionen och timtick,
så om boomen och kraschen står kvar där är okänt.

**Förankring.** Inga mätpunkter för regleringen är uppfyllda utom att de
flesta möten löses utan strid (§14). Där målet är "nej":

- vuxnas täckning i kraschen;
- födslar per djur mot tätheten;
- mödrarnas reserv vid parning;
- förlorarens bete per kilo.

**Friheter och förbehåll.**

- **Floran var inte insvängd.** Den började omkring 30 % över sin jämvikt
  och svänger in på 200–300 månader. Alla femfröskörningar i serien låg i
  dess transient. En krasch som följer en global uttömning kan därför
  delvis vara världens insvängning (§1).
- **Faunans tak** (`max_antal`) kan bli det som mäts i stället för
  regleringen.
- **Utdödstiden är ett utfall att redovisa**, inte ett mått att styra på.
  Bruset är minst fyrtio månader.

**Vägval.**

- *Rangordning genom strid var den första hypotesen om contest.* Den
  byggdes och mättes (0240–0249). Mekaniken fungerar: vapnet kostar och
  selekteras, predationen dödar, rangen bildas. Men **den reglerar inte**,
  eftersom contest förutsätter en lokal brist som inte finns där djuren
  möts.
- *Förslagen i ordning* (§11, användaren avgör):
  1. mät var och när födan är knapp;
  2. inkomstbaserad fortplantning;
  3. interferens vid betet;
  4. revir;
  5. täthetsberoende utvandring;
  6. växternas refugier;
  7. rang utan bekantskap;
  8. arter och partnerval;
  9. strid om partner.

---

## 24.7 Invandringen över randen

**I naturen.**

- *Öppna populationer.* Ingen population är sluten. Djur vandrar in och ut,
  och flödet över en gräns beror på tätheten och rörligheten på båda
  sidor. [allmän kunskap]
- *Räddningseffekten.* Invandring kan rädda en liten population från
  utdöende (Brown & Kodric-Brown 1977). [allmän kunskap — källa behövs]
- *Källor och sänkor.* Ett område kan hållas befolkat av inflöde även om
  det självt har negativ tillväxt (Pulliam 1988). Metapopulationsteorin
  beskriver nätverk av sådana fläckar (Levins 1969). [allmän kunskap —
  källa behövs]
- *Ungdjuren vandrar.* Spridning sker ofta i grupp eller av unga djur.
  [allmän kunskap — källa behövs]
- *Flödet över en linje.* För slumpvis riktade rörelser i planet är flödet
  per längdenhet `ρ · v̄ / π`. Det är samma geometri som i den kinetiska
  gasteorin. [allmän kunskap]

**I modellen.** *Byggt* 0335, 0371 och 0390. Världen är ett utsnitt, en
sexhörning, ur ett landskap som fortsätter.

- *Utvandraren.* Ett djur som går ut över randen lämnar modellen och
  bokförs. Det dör inte, och kroppens kväve räknas som förlorat över
  randen.
- *Randbandet* (0371, `Population._step_invandring`) är en population
  utanför randen, med eget tillstånd:
  - ytan är `L · w`, där L är omkretsen och `w = √(4·D·τ)` sträckan djuren
    sprider sig på en månad, omkring 300 m;
  - tätheten är `ρ_ute`;
  - en utvandrare ökar tätheten och en invandrare minskar den, så randen
    är sluten;
  - bandets egna födslar och dödsfall står som en relaxation mot
    landskapets täthet, med tidskonstanten en månad;
  - landskapets täthet är ett tolvmånaders glidande medel av regionen och
    bandet.
- *Inflödet* är `J = ρ_ute · d̄ / π` per längdenhet och tick, där d̄ är
  medelförflyttningen. Antalet per tick är Poissonfördelat.
- *Invandraren* är en ny individ mallad på en slumpvis vald levande individ
  i regionen:
  - arvsmassan muteras som hos en avkomma;
  - kroppen kopieras;
  - könet dras på nytt;
  - kursen är cosinusfördelad kring randens inåtnormal.
- *Gruppen* (0390). Mallens flockkamrater följer med, var och en med
  sannolikheten lika med mallens affinitet till den. De känner varandra som
  förlagorna gjorde.

**Förankring** (*Mätt* 4 december, `runs/randen`, `runs/p0390`):

- *Randen är i lokal balans.* Med tätheten vid randlinjen stämmer formeln
  för utflödet.
- *Studsandet.* 15 % av invandrarna går ut inom en tick (tidigare 53 %) och
  76 % inom tio. Det är vad slumpvandrare som korsar en linje gör, och det
  räknas med i flödet.
- *Grupperna* är 1,1–1,4 djur i medel, högst 7. Födslarna ändrades inom
  bruset.
- *Vid timtick faller invandringen* med förflyttningen: den som sover går
  ingenstans (0398: invandrare 1 270 → 577 på ett år).

**Friheter.**

- **Omlandet är statistiskt likt regionen.** Invandrarna är kopior av
  regionens egna djur. En fattig region får därför för lite påfyllning, och
  en region som dör ut fylls bara på ur stickprov från det senaste året.
- **Tidskonstanterna är valda:** en månad för bandet och tolv månader för
  landskapet (användarens val).
- **`w` underskattar spridningen.** Den antar oberoende steg, och kursens
  persistens gör att djuren sprider sig längre.
- **Ingen vägg.** En hård rand, där djuren studsar, görs inte (*Beslutat*).

**Vägval.**

- *Torusen bort.* Torusen var ett provisorium: ett djur som gick ut i öster
  kom in i väster i samma population. Den ersattes av den öppna regionen
  (beslutat 3 december).
- *Spegeln räckte inte.* Den första invandringen speglade utvandrarna
  (0336). Den gav mest samma djur fram och tillbaka och ersattes av bandet.
- *Grundarna svalt.* Utan bandet svalt grundarna, eftersom hälften av dem
  var asätare i en värld utan kadaver. Det rättades genom grundarnas kost
  (0370), inte genom randen.

> **Formler för referens.**
> ★ Inflödet `J = ρ_ute · d̄ / π` per längdenhet och tick.
> Bandets bredd `w = √(4·D·τ)`, med `D = ⟨d²⟩/(4·dt)`.

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 24.1 | Genomet: 46 loci plus nätvikter; likformig överkorsning och mutation, flora och fauna i samma vektor | schema | `phenotype.py` (indexlistan), `genetics.py` | måste ritas |
| 24.2 | Boom och krasch: beståndet över 150 månader, fem frön | diagram | `runs/reglering/f6-256_s1..5.pop.jsonl` (`summary.pop`, `summary.t`); torusvärlden | går att göra |
| 24.3 | Toppen per frö genom serien 0235–0249 | diagram / tabell | tabellen i `docs/design-regleringen.md` 1 | finns (tal) |
| 24.4 | Vad som stänger parningsgrinden i den öppna regionen (avsvalning, säsong, massa, reserv) | diagram (staplar) | `docs/design-regleringen.md` 3 | finns (tal) |
| 24.5 | Uthållighetskriget: två djurs skada över tiden mot sina gränser θ | schema | `_strid_om_betet` | måste ritas |
| 24.6 | Den centrala lärdomen: förlorarens bete per kilo mot vinnarens, fem frön (1,03–1,33) | diagram | `docs/design-regleringen.md` 9; `runs/p248/prob` | finns (tal) |
| 24.7 | Möten efter 0249: viker ur minnet, underordnar sig, strider | diagram | `docs/design-regleringen.md` 8 | finns (tal) |
| 24.8 | Randbandet: regionen, bandets bredd w, flödet J = ρ·d̄/π, och invandrargruppen | schema | `docs/varldens-skala.md` 5.3 | måste ritas |
| 24.9 | Bruset: födslar och slutbestånd i sex frön av samma kod, ett år | diagram | `runs/p0417/ar-efter-s1..6.txt` | går att göra |

## Ännu inte i modellen

- Mätningen av var och när födan är lokalt knapp (§11.1), nästa steg.
- Inkomstbaserad fortplantning, interferens vid betet, revir,
  täthetsberoende utvandring, växternas refugier (§11.2–11.6).
- Rang utan bekantskap genom stabila grupper eller statussignaler;
  vinnar- och förlorareffekten (§11.7).
- Arter och partnerval på det som syns (§11.8); strid om partner (§11.9).
- Diploidi, koppling och dominans.
- Könsdimorfism.
- Omlandets egen biologi, så att invandrarna inte är kopior av regionens
  djur (`docs/varldens-skala.md` 6).
- En långkörning med fauna i den öppna regionen och timtick, alltså
  regleringens mätningar gjorda om i den världen som gäller.

## Källor i kapitlet

**Ur refs/:**

- `smith-1974`: avkommans storlek mot antal;
- `garland-1983`: dagsvandringen, använd för bandets bredd i resonemanget.

Nästan allt i "I naturen" för detta kapitel saknar fil i refs/.

**Saknas och behövs:**

- Fisher 1930;
- Maynard Smith & Price 1973 och Maynard Smith 1974;
- Enquist & Leimar 1983;
- Schjelderup-Ebbe 1922 eller en översikt om rangordning;
- Nicholson 1954, och Hassell 1975 om scramble och contest;
- Klein 1968 (S:t Matthew Island);
- Jönsson 1997 och Stephens m.fl. 2009 om kapital- och inkomstavel;
- Lynch & Hill 1986 om mutation–drift;
- Brown & Kodric-Brown 1977, Pulliam 1988 och Levins 1969 om invandring,
  källor och sänkor;
- Beddington 1975 och DeAngelis m.fl. 1975 om interferens;
- Holling 1959 om det funktionella svaret;
- Weibel och Hoppeler om maximal aerob effekt (rusningens tio gånger
  basalen).


---

# Kapitel 24 (populationen): källunderlag

*Källpass 6 december 2026. Kapitlet: `book/chapters/24-population.tex`
(435 rader, läget vid 0424). Underlag: `book/material/24-population.md`,
`docs/design-regleringen.md`, `docs/varldens-skala.md` (randbandet, 0371).
Arbetsfiler: `k24/` (`cr/` = Crossref-poster, `oa/` = OpenAlex-poster,
`pdf/` = hämtade pdf:er, `txt/` = textlager, `reftxt/` = textlager ur pdf:er
som redan låg i `refs/`, `dl/abstracts.txt` och `dl/pubmed-abs.txt` =
sammanfattningar ur Crossref/OpenAlex/PubMed (E-utilities),
`dl/lynch-2010.xml` = fulltext ur NCBI E-utilities, `hamtlogg.tsv` =
hämtförsök med http-kod).*

Läsnivåerna inom hakparentes efter varje påstående:
[läst i fulltext], [läst sammanfattningen], [bara bibliografiskt belagd],
[egen räkning], [andra hand], [ej verifierat mot källan].

**Om hämtningen.** Allt har gått med klientnamnet `kallpass/1.0
(bibliographic check)`. Spärrade värdar (403 med botkontroll hos Wiley,
Cell Press, Royal Society, PNAS, OUP, Europe PMC:s pdf-tjänst; JSTOR,
Elsevier, Science, Nature utom Heredity-arkivet är stängda) är noterade och
lämnade; listan står sist. Inga arkivkopior, speglar eller kurssidor har
använts — sökningen hittade kopior av Maynard Smith & Price 1973, Maynard
Smith 1974 och Courchamp m.fl. 1999 på kurssidor, och de är *inte* hämtade.
Lynch 2010 är läst som fulltext-XML ur NCBI E-utilities (författarmanus i
PMC) och har därför ingen sparad pdf; hänvisningarna är avsnitt, inte sidor.
Hutchinson & Waser 2007 är författarens egen förtryckskopia (med rättelser
tillagda 2008 och 2014), så hänvisningarna är ekvationsnummer, inte
tidskriftssidor. Fisher 1930 och Falconer 1960 är Internet Archives egna
skanningar (Toronto respektive Florida).

**Om posterna.** Avvikelser från Crossrefs råform i `kap24.bib`:
speakman-2008 har tryckåret 2008 (Crossref "issued" 2007 är nätpubliceringen;
tryckdatum 27 januari 2008 enligt Crossref "published-print" och PubMed);
hsu-2006 har tryckåret 2006 och sidorna 33–74 (Crossref har bara startsidan
och nätåret 2005; slutsidan ur OpenAlex och PubMed); klein-1968 har
slutsidan 367 ur referenslistan i Klein 1987 [läst i fulltext]; klein-1987
har 336–338 ur Arizonas arkivpost och pdf:en; krebs-2001 har 25–35 ur
pdf:ens sidhuvuden; miller-2005 har "Special Issue 16" ur pdf:ens sidfot
(Crossref saknar volym; OpenAlex anger 25(4)); deangelis-1975 står hos
Crossref som "A Model for *Tropic* Interaction" — posten har "Trophic",
vilket stöds av sammanfattningens ordalydelse ("one trophic level to
another") men inte är kontrollerat mot tidskriftssidan
[ej verifierat mot källan]; jonsson-1997 och beddington-1975 har bara
startsida, eftersom Crossref saknar slutsida och jag inte har sett den i
någon läst källa. Nicholson står hos Crossref som "Nicholson, AJ".

---

## 1. Arv (kapitlets r. 34–99)

### 1.1 Diploidi, överkorsning, koppling, dominans (r. 36–41)

Falconer 1960 är en lärobok i kvantitativ genetik och förutsätter den
mendelska grunden snarare än förklarar den; inledningen räknar upp
"dominance, epistasis, pleiotropy, linkage, and mutation" som egenskaper
vars följder ska tas med, och kapitel 1 behandlar kopplingens verkan på
jämvikten mellan loci (omkring s. 19–21; sidhuvudet 22 följer i textlagret) [läst i fulltext,
stickprov]. Någon lärobok som *förklarar* diploidi och överkorsning på
kapitlets nivå har jag inte läst; r. 36–41 är allmän kunskap och står kvar
utan egentlig källa. Falconer & Mackay 1996 (4:e uppl.) finns hos Internet
Archive bara som användaruppladdning och är inte hämtad.

### 1.2 Mutation mot drift, effektiv populationsstorlek (r. 43–54)

- **Effektiv populationsstorlek, definitionen.** Falconer 1960, s. 68–69:
  det effektiva antalet är "the number of individuals that would give rise
  to the sampling variance or the rate of inbreeding appropriate to the
  conditions under consideration, if they bred in the manner of the
  idealised population" [läst i fulltext]. Det stöder kapitlets formulering
  på r. 46–48.
- **Flaskhalsar.** Varierar antalet mellan generationer är det effektiva
  antalet det harmoniska medelvärdet (Falconer 1960, s. 70, efter Wright
  1939), så de små generationerna väger tyngst [läst i fulltext].
- **Hur mycket mindre än det räknade antalet?** Frankham 1995: 192
  publicerade skattningar av Ne/N från 102 arter; de fem viktigaste
  variablerna var, i ordning, svängningar i populationsstorlek, varians i
  familjestorlek, vilket N som använts, taxonomisk grupp och ojämn könskvot;
  "comprehensive estimates" (som tar med svängningar, familjevarians och
  könskvot) hade medelvärdet 0,10–0,11 (sammanfattningen, s. 95)
  [läst i fulltext]. Äldre uppfattning var högre: Falconer 1960 (s. 73)
  återger 70–95 % för människa, bananfluga och snäckan *Lymnaea* efter Crow
  & Morton 1955 [läst i fulltext]. Kapitlets "usually much smaller" (r. 46)
  stöds alltså av Frankham, inte av den äldre läroboken.
  Modellens eget tal (r. 74–76: Ne omkring fem i en population på 20–50
  djur, alltså 0,10–0,25) ligger i Frankhams storleksordning [egen räkning].
- **Lynch & Hill 1986.** Sammanfattningen: en allmän modell för den
  genetiska variansen inom populationer och för divergensen mellan dem under
  drift och mutation utan selektion; "Even after accounting for dominance
  and linkage, the equilibrium level of genetic variance is unlikely to be
  much less than 2NVm or to be more than 4NVm, where N is the effective
  population size and Vm is the new variance from mutation appearing each
  generation"; variansen mellan linjer växer till slut med 2Vm per
  generation oavsett populationsstorlek [läst sammanfattningen]. Kapitlets
  "roughly twice the effective population size times the variance that
  mutation adds per generation" (r. 48–51) stämmer med den undre gränsen;
  intervallet 2NVm–4NVm är det källan anger. "William Hill" stämmer med
  Crossref (William G. Hill).
- **Hur stor är Vm?** Lynch 1988: mutationsvariansen per generation delad
  med miljövariansen, Vm/VE, ligger mellan omkring 10⁻⁴ och 5 × 10⁻² över
  populationer, arter och egenskaper (bananfluga, *Tribolium*, möss,
  grödor); viabilitet hos bananfluga något under intervallet
  (sammanfattningen, s. 137) [läst i fulltext, sammanfattningen och
  inledningen]. Det ger en yttre måttstock för modellens mutationssteg.
- **Mutationstakten per bas.** Lynch 2010: människans könscellslinje har
  omkring 10⁻⁸ bassubstitutioner per plats och generation; somatiska celler
  i medeltal 1,02 × 10⁻⁹ per plats och celldelning (SE 0,27 × 10⁻⁹), 17
  gånger könscellslinjens tal per delning (avsnittet om somatiska
  mutationer) [läst i fulltext, författarmanus]. Modellens 0,15 per locus
  och generation (r. 69–70) är en annan storhet — ett locus i modellen är en
  hel egenskapsaxel, inte en bas — och jämförelsen bör göras i Vm, inte i
  takt per locus.
- **Ärftlighet i naturen.** Mousseau & Roff 1987: 1 120 skattningar av
  ärftlighet i snäv mening från vilda, utavlade djurpopulationer, 140
  källor, 75 arter (bananflugor undantagna); medelvärden: livshistoriedrag
  0,262 (n = 341), fysiologi 0,330 (n = 104), beteende 0,302 (n = 105),
  morfologi 0,461 (n = 570) (tabell 2, s. 186) [läst i fulltext]. Av
  skattningarna gäller 246 fåglar och däggdjur (s. 182).
- **Inavelsdepression.** Crnokrak & Roff 1999: 169 skattningar för 137
  egenskaper hos vilda arter mätta i fält (sju fågelarter, nio däggdjur,
  fyra växelvarma, 15 växter); medel δ (signifikanta, okorrigerade för F):
  0,509 ± 0,081 för jämnvarma, 0,201 ± 0,039 för växelvarma, 0,331 ± 0,038
  för växter; 90 av 169 skilda från noll (sammanfattningen, s. 260)
  [läst i fulltext, sammanfattningen]. Modellen har ingen inavelsdepression
  (haploid, ingen dominans) — en frihet kapitlet kunde nämna vid r. 85–86.

### 1.3 Konkurrerande konventioner (r. 86–89)

Stanley & Miikkulainen 2002 (`stanley-2002`, finns i book-extra.bib), avsnitt
2.2, s. 103: "Competing conventions means having more than one way to
express a solution to a weight optimization problem with a neural network.
When genomes representing the same solution do not have the same encoding,
crossover is likely to produce damaged offspring"; exemplet är tre dolda
noder som kan stå i 3! = 6 ordningar; källorna för begreppet är Montana &
Davis 1989 och Schaffer m.fl. 1992, och Radcliffe 1993 kallar det
permutationsproblemet [läst i fulltext]. Se avvikelse 1 nedan.

---

## 2. Två kön (r. 101–146)

- **Fisher 1930**, s. 141–143 (kap. VI, "Natural Selection and the
  sex-ratio"): Fisher börjar med att Darwin lämnade frågan åt framtiden och
  för sedan resonemanget i *föräldrautgift* och *reproduktivt värde*:
  "the total reproductive value of the males in this group is exactly equal
  to the total value of all the females, because each sex must supply half
  the ancestry of all future generations", och därför ställer sig könskvoten
  så "that the total parental expenditure incurred in respect of children of
  each sex, shall be equal" (s. 142) [läst i fulltext]. Kapitlets "or more
  precisely towards equal investment" (r. 106–107) är alltså Fishers egen
  formulering; versionen med sällsynta hanar som får fler avkommor är en
  senare parafras. Se avvikelse 2.
- Fisher tar människan som exempel: pojkar är fler vid födseln och färre
  vid slutet av föräldrarnas utgiftsperiod, på grund av högre dödlighet
  (s. 143) [läst i fulltext]. Det nyanserar "coin toss" på r. 109–110.
- **Könens kostnad.** Lehtonen m.fl. 2012: den "tvåfaldiga kostnaden" för
  kön citeras ofta; författarna frågar varifrån den kommer (hanar,
  genomutspädning eller båda), om den avviker från två och vilka andra
  kostnader kön har [läst sammanfattningen]. Kapitlets "Only half the
  population bears young" (r. 112) är hankostnaden i den formen.
- **Bateman 1948** (bananflugan *Drosophila melanogaster*, flerparnings-
  försök med dominanta markörer): hanarnas bidrag till nästa generation är
  mer variabelt än honornas; hanarnas fruktsamhet beror mer på antalet
  parningar; "undiscriminating eagerness in the males and a discriminating
  passivity in the females" (sammanfattningen, s. 366–367)
  [läst i fulltext]. Bär på friheten på r. 143–145 (inga strider om
  partner).
- **Allee-effekten i att hitta en partner.** Gascoigne m.fl. 2009
  (översikt): övertygande belägg för *demografiska* Allee-effekter genom
  partnersökning "is still limited", bland annat för att sällsynta
  populationer är svåra att räkna; anpassningar som gör sökandet effektivt
  vid låg täthet är mycket vanliga; arter som i stället undviker låg täthet
  genom att samlas är de där effekten väntas synas när människan tunnar ut
  dem (sammanfattningen, s. 355) [läst i fulltext]. Bland fallen i
  översiktens tabell: wapiti (*Cervus elaphus nelsoni*) i ett
  återinförselprogram, där andelen som fortplantade sig var högre åren
  efter utsättningen än utsättningsåret, och där tillvänjning kan väga
  tyngre än partnersökning (efter Larkin m.fl. 2002) [läst i fulltext;
  andra hand för originalet]. Se avvikelse 3.
- Courchamp m.fl. 1999: Allee-effekten är ett positivt samband mellan
  tillväxttakt och täthet vid låga antal, som ökar risken för utdöende
  [läst sammanfattningen; ingen post].

---

## 3. Fortplantning som kapital (r. 148–199)

- **Kapital- och inkomstavel.** Jönsson 1997: begreppen definieras "mainly
  from the temporal distribution of resource acquisition relative to
  resource use"; kapitalavlaren skaffar resurserna i förväg och lagrar dem,
  inkomstavlaren anpassar intaget under avelstiden utan att lita till
  förråd; i en fullt förutsägbar miljö utan begränsade resurser är
  inkomstavel bäst, eftersom förråden har energetiska och demografiska
  kostnader; vid oförutsägbar föda, tidsbrist och riskfyllt födosök har
  kapitalavel fördelar [läst sammanfattningen]. Stephens m.fl. 2009
  (`stephens-2009`, finns): tolkningarna av termerna har blivit många och
  saknar stadga; författarna vill ha ett enda mått på hur mycket en organism
  litar till kapital [läst sammanfattningen]. Williams m.fl. 2017 (ingen
  post): ryggradsdjur använder i verkligheten ett kontinuum från kapital
  till inkomst [läst sammanfattningen]. Se avvikelse 4.
- **Digivningen mot dräktigheten.** Clutton-Brock m.fl. 1989 (vilda
  kronhjortar, *Cervus elaphus*): kostnaderna för dräktigheten för moderns
  senare överlevnad och fortplantning "are slight compared to those of
  lactation" [läst sammanfattningen]. Speakman 2008 (små däggdjur): de
  direkta kostnaderna är ökade behov av energi, protein och kalcium under
  dräktigheten "but most particularly during lactation"; digivningen kräver
  att mag-tarmkanal, lever och bukspottkörtel växer [läst sammanfattningen].
  Douhard m.fl. 2016 (data från 24 arter, varav 13 tamdjur): moderns
  energiintag stiger under dräktigheten lite jämfört med under digivningen,
  "e.g., +45 % versus +270 %, respectively, in mice" (bakgrunden, s. 2,
  efter källa 21 där) [läst i fulltext; andra hand för mustalen]. Kapitlets
  "often dearer" (r. 154–155) är väl belagt.
- **Storlek mot antal.** `refs/smith-1974.pdf`, omläst: "(1) As the energy
  expended on individual offspring is increased, the number of offspring
  that parents can produce is decreased" (s. 499); modellen vilar på att
  energin för fortplantning är "limited to a set finite amount at any given
  time" (s. 499) [läst i fulltext]. Förnamnen Christopher C. Smith och
  Stephen D. Fretwell står på titelsidan. R. 156–158 stämmer.
- Millar 1977 (100 studier ur litteraturen; ingen post): avkommans storlek
  och tillväxttakt varierar som vuxenmassan upphöjd till 0,69–0,73 och inte
  med kullstorlek eller föda; kullstorlek och tid till avvänjning är "the
  adaptive variables of mammalian reproduction" [läst sammanfattningen].
- "Suckling is taken to last as long as pregnancy" (r. 174–176, friheten på
  r. 191): ingen källa hittad som ger kvoten digivningstid/dräktighetstid
  som regel; Millar 1977 har data men bara sammanfattningen är läst.

---

## 4. Strid, rang och undvikande (r. 201–279)

- **Maynard Smith & Price 1973**, Nature 246:15–18, och **Maynard Smith
  1974**, J. Theor. Biol. 47:209–221: posterna är belagda mot Crossref;
  ingen av dem har sammanfattning hos Crossref, OpenAlex eller PubMed, och
  förlagen är stängda [bara bibliografiskt belagda]. Allt kapitlet säger om
  innehållet på r. 203–208 är därför [ej verifierat mot källan]. Se
  avvikelse 5.
- **Enquist & Leimar 1983**, J. Theor. Biol. 102:387–410
  [bara bibliografiskt belagd]. Hsu m.fl. 2006 nämner "the sequential
  assessment model of contest behaviour" i sammanfattningen
  [läst sammanfattningen], men kopplar inte namnet till 1983 års artikel
  där. Att jämbördiga strider varar längst (r. 209–211) är
  [ej verifierat mot källan].
- **Hackordningen.** Strauss m.fl. 2022 (öppen översikt, inledningen till
  temanumret om hackordningens hundra år): Schjelderup-Ebbe började samla
  systematiska data om hönsens angrepp vid tio års ålder; han fann att
  vissa hönor var "despots", som kunde hacka alla andra; 1922 publicerade
  han arbetet som beskriver en "Hackliste", senare översatt till "pecking
  order" (s. 1–2) [läst i fulltext]. Arbetet citeras där i engelsk
  översättning från 1975 (Schleidt & Schleidt). Drews 1993 anger originalet
  som "Z. Psychol. 88: 226–252" [läst sammanfattningen; ingen post].
  "Norwegian zoologist" (r. 214) står inte i någon läst källa. Se
  avvikelse 6.
- **Vad rangen vilar på.** Strauss m.fl. 2022, s. 3: redan
  Schjelderup-Ebbe noterade att styrka spelar in men också sammanhang och
  slump; belagda prediktorer är kroppsstorlek (sjöelefanthanar),
  testosteron (fåglar), statusmärken ("status badges such as facial
  markings in paper wasps") och konventioner som ärvd rang efter modern
  (fläckig hyena, många gamla världens primater); och "Considerable
  evidence demonstrates the existence of winner- and loser-effects, where
  experiencing a win (loss) leads an individual to increase (decrease) its
  probability of winning (losing) a future encounter" — men det räcker
  sannolikt inte för att ge de linjära hierarkier man ser
  [läst i fulltext]. Hierarkier är genomgående mer transitiva än slumpen
  ger (s. 3). Tibbetts m.fl. 2022 (ingen post): hierarkier består för att
  individerna "save time, energy and reduce the risk of injury by
  recognizing and abiding by established dominance relationships"; signaler
  om rang är både individuella identitetssignaler och dominanssignaler
  [läst sammanfattningen]. Det bär r. 214–219.
- **Vinnareffekten.** Hsu m.fl. 2006: "prior winning experiences increase,
  and prior losing experiences decrease, the probability of winning in
  later contests"; förlusterfarenheter minskar viljan att gå in i en strid,
  vinsterfarenheter ökar viljan att trappa upp; erfarenheten betyder mindre
  i strider som går till fysisk kamp [läst sammanfattningen]. Bär r. 219–220
  och friheten på r. 274.
- Chase m.fl. 2002 (ciklider; ingen post): skillnader i egenskaper spelar
  in, men social växelverkan krävs för att en hög andel grupper ska få
  linjär hierarki [läst sammanfattningen].
- **"Hoofed animals shove and seldom hurt each other, while carnivores bite
  and often do"** (r. 220–221): inget belägg hittat. Se avvikelse 7.

---

## 5. Rovdjur och byte (r. 281–313)

- **Lotka och Volterra.** Nycklarna `lotka-1920`, `lotka-1925`,
  `volterra-1926` finns redan; ingen av dem är läst (står så i
  book-extra.bib). Inget nytt i detta pass.
- **Holling 1959.** Det finns två artiklar i Canadian Entomologist 1959:
  "The components of predation as revealed by a study of small-mammal
  predation of the European pine sawfly" (91:293–320; ingen post) och "Some
  characteristics of simple types of predation and parasitism" (91:385–398;
  `holling-1959b`). Den senares sammanfattning: i den förra studien visades
  predationens komponenter "in a predator-prey situation involving the
  predation of sawfly cocoons by small mammals. One of the basic
  components, termed the functional response, was a response of the
  consumption of prey by individual predators to changes of prey density"
  [läst sammanfattningen]. Kapitlets definition (r. 285–286) stämmer.
  Förnamnet "Crawford" står inte i posterna (C. S. Holling).
- **Vilka som tas.** Genovart m.fl. 2010: 506 trutar ("yellow-legged
  gull") skjutna på måfå jämförda med 122 fångade av
  falkenerarfåglar (pilgrimsfalk, tatarfalk, Harris hök) i ett
  avskjutningsprogram; rovfåglarna tog oftare ungfåglar, sjuka och fåglar i
  dålig muskelkondition — men också fåglar i ovanligt god muskelkondition
  (sammanfattningen och metoderna, s. 1–2) [läst i fulltext]. Temple 1987
  (ingen post): 447 anfall av en tränad rödstjärtad vråk på jordekorre,
  bomullssvanskanin och grå ekorre; beläggen för att rovdjur tar
  undermåliga individer är "scant, biased, and inconsistent", och graden
  beror på hur svårfångat bytet är [läst sammanfattningen]. Se avvikelse 8.
- **Bytet slår tillbaka.** Mukherjee & Heithaus 2013 (översikt): "Though
  rarely documented, it appears that in some systems predators are
  frequently injured while hunting and risk of injury can be an important
  foraging cost"; kostnaderna, som kan vara dödliga, är sällan studerade
  [läst sammanfattningen]. Kapitlets "a real cost of hunting" (r. 288–289)
  är något säkrare än källan.
- **Haren och lodjuret.** Krebs m.fl. 2001: Hudson's Bay Companys
  pälsstatistik gav den berömda lodjursserien (Elton & Nicholson 1942;
  s. 25);
  snöskoharens cykel är omkring tio år; hos radiomärkta harar i Yukon var
  den omedelbara dödsorsaken predation i 95 % av fallen (lodjur, prärievarg,
  duvhök, virginiauv), och få dog med tecken på undernäring (s. 29); cykeln
  "is not strictly a lynx–hare cycle, as many textbooks claim" (s. 30)
  [läst i fulltext]. Krebs m.fl. 1995 (ingen post; Yukon, 1 km²-ytor, åtta
  år): rovdjursstängsel fördubblade och tillskottsföda tredubblade
  hartätheten under topp och nedgång; båda tillsammans gav elva gånger
  [läst sammanfattningen]. Ett bra konkret fall till r. 283–285, och ett
  exempel på att föda och rovdjur tillsammans — tre trofinivåer — bär
  cykeln.
- **Bytets storlek.** Carbone m.fl. 1999 (rovdäggdjur, ordningen
  Carnivora; ingen post): övergång från små byten (mindre än halva
  rovdjurets massa) till stora (nära rovdjurets massa) vid 21,5–25 kg;
  intagstakten på ryggradslösa djur är omkring en tiondel av den på
  ryggradsdjur [läst sammanfattningen]. Modellens djur (0,2–4 kg) ligger
  långt under den gränsen, medan dess predation är djur mot djur av samma
  slag (r. 300–301: byten på 25–53 g).

---

## 6. Uppgång och krasch (r. 315–377)

### 6.1 Scramble och contest (r. 317–322)

Nicholson 1954, Aust. J. Zool. 2:9–65: sammanfattningen säger att
populationer är självstyrande system, att mekanismen "is almost always
intraspecific competition", och att balansen "is commonly a state of
oscillation about the level of the equilibrium density"
[läst sammanfattningen]. Orden *scramble* och *contest* står **inte** i
sammanfattningen; att distinktionen görs i artikeln är
[ej verifierat mot källan]. Hassell 1975 (J. Anim. Ecol. 44:283; ingen
post) har ingen sammanfattning hos Crossref/OpenAlex. Förnamnet
"Alexander", "Australian" och "entomologist" (r. 317) står inte i någon
läst källa (Crossref: "Nicholson, AJ").

### 6.2 S:t Matthew (r. 322–326) — se avvikelse 9

- Klein 1968, sammanfattningen: renar (*Rangifer tarandus*) "introduced to
  St. Matthew Island in 1944, increased from 29 animals at that time to
  6,000 in the summer of 1963 and underwent a crash die-off the following
  winter to less than 50 animals"; utsättningen var 24 honor och 5 hanar
  den 20 augusti 1944, av amerikanska kustbevakningen; 1957 var
  kroppsvikten 24–53 % (honor) och 46–61 % (hanar) över tamrenhjordars;
  1963 var tätheten 46,9 per kvadratmile, och medelvikterna hade fallit
  med 38 % (vuxna honor) och 43 % (vuxna hanar) sedan 1957; "Lichens had
  been completely eliminated as a significant component of the winter
  diet"; "In the late winter of 1963–64, in association with extreme snow
  accumulation, virtually the entire population of 6,000 reindeer died of
  starvation. With one known exception, all of the surviving reindeer (42
  in 1966) were females"; "Food supply, through its interaction with
  climatic factors, was the dominant population regulating mechanism"
  [läst sammanfattningen; Crossrefs/OpenAlex text, som är artikelns
  sammanfattning plus inledning].
- Klein 1987 (s. 336): 29 djur 1944, 6 000 sommaren 1963, kraschen
  vintern därpå; ön är 332 km², tätheten 4/km² 1957 (1 350 djur) och
  18/km² 1963; bara några honor och en infertil hane överlevde, och den
  sista överlevande tros ha dött 1982 (muntlig uppgift där); 22 år efter
  kraschen hade lavarna bara nått 10 % av den levande lavbiomassan på
  grannön Hall Island, som aldrig betats [läst i fulltext].
- Miller m.fl. 2005 (omprövning av Kleins data; s. 185): de 29 var
  årsgamla djur; 1 350 sommaren 1957, 6 000 sommaren 1963, "reduced by 99%
  to 42 by summer 1966"; hela dödligheten inträffade vintern 1963–64, "the
  largest single-year crash ever recorded in any *R. tarandus* population";
  tillväxttakten var i medeltal λ = 1,32 i 19 år; kalv/ko-kvoten var
  omkring 60 per 100 både 1957 och 1963 (Kleins rapporterade nedgång är
  enligt dem ett urvalsfel); författarna menar att vintervädret, inte
  lavbristen, var den avgörande orsaken: en nedgång av födobrist "would
  have followed a multi-year pattern—it would not have been a single-year
  event" [läst i fulltext]. De citerar Klein 1968, s. 354: "The winter of
  1963–64 on the islands of the Bering Sea was one of the most severe on
  record from the standpoint of the amount and duration of snow on the
  ground and extreme cold" [andra hand för citatet].
- Kleins fältrapport från 1958 (Alaska Game Commission, "Not for
  Publication"; ingen post, ligger i `k24/pdf/klein-1958.pdf`) har
  1957 års skattning 1 350 djur [läst, stickprov].

### 6.3 Andra irruptioner och täthetsberoendet (r. 326–330)

- Caughley 1970 (himalayatahr i Nya Zeeland; ingen post): en eruption är
  en ökning över minst två generationer följd av en tydlig nedgång;
  uppgången sätts i gång av en ändring i föda eller habitat och avslutas av
  överbetning; fruktsamheten varierade, men det som mest styrde
  tillväxttakten var dödligheten, främst under första levnadsåret; bästa
  korrelatet till tillväxttakten är fettreserverna
  [läst sammanfattningen].
- Gaillard m.fl. 2000 (stora växtätare; ingen post): vuxna honors
  överlevnad varierar lite mellan år (CV < 10 %), fruktsamheten hos honor i
  bästa ålder och årsungars överlevnad måttligt (CV < 20 %), ungars
  överlevnad och unga honors fruktsamhet starkt (CV > 30 %)
  [läst sammanfattningen]. Gaillard m.fl. 1998: samma mönster — "variable
  recruitment with constant adult survival" [läst sammanfattningen]. Det
  ger en naturlig motbild till modellens fynd på r. 178–181 (regleringen
  kom av att ungar föddes och dog, inte av färre födslar).
- Coulson m.fl. 2001 (soayfår på S:t Kilda; ingen post): eftersom ålders-
  och könsstrukturen svänger oberoende av populationsstorleken, och djur
  av olika ålder och kön svarar olika på täthet och väder, kan samma väder
  ge olika dynamik i lika stora populationer [läst sammanfattningen].
- **Interferens.** Beddington 1975: sökeffektiviteten faller med både
  bytestäthet (hanteringstid) och rovdjurstäthet (interferens)
  [läst sammanfattningen]. DeAngelis m.fl. 1975: en födofunktion som
  rymmer mättnad och "intraspecific consumer interference"; "mutual
  interference between consumers is a major stabilizing factor in a
  nonlinear system" [läst sammanfattningen]. Båda gäller rovdjur och
  parasitoider respektive trofisk överföring i allmänhet, inte betande
  däggdjur särskilt. Kapitlets uppräkning på r. 326–330 (revir och
  utvandring, fortplantning som läser födan, oåtkomliga växtdelar,
  rovdjur) har i övrigt ingen läst källa.
- Rosenzweig & MacArthur 1963 (ingen post): en annars instabil växelverkan
  kan stabiliseras av "an inviolable prey hiding place" — det närmaste
  belägget för "parts of plants that grazers cannot reach"
  [läst sammanfattningen; analogin är min].

---

## 7. Invandring över randen (r. 379–430)

- **Räddningseffekten.** Brown & Kodric-Brown 1977: "Demographic and
  genetic contributions from conspecific immigrants tend to reduce
  extinction rates of insular populations"; MacArthur–Wilson-modellen
  ändras för att ta med detta, "which we call the rescue effect";
  fältstudien gäller leddjur på isolerade plantor
  [läst sammanfattningen]. R. 381–383 stämmer; "James Brown and Astrid
  Kodric-Brown" stämmer med Crossref (James H. Brown).
- **Källa och sänka.** `pulliam-1988` (finns): överskott från produktiva
  källhabitat "may maintain populations in sink habitats, where local
  reproductive success fails to keep pace with local mortality"
  [läst sammanfattningen]. Crossref: H. Ronald Pulliam.
- **Levins 1969.** Bull. Entomol. Soc. Am. 15:237–240. Sammanfattningen
  handlar om skadedjursbekämpning i en heterogen miljö och nämner inte
  ordet metapopulation [läst sammanfattningen]. Se avvikelse 10.
- **Flödet över en linje.** Hutchinson & Waser 2007 (översikt över
  "ideal gas"-modeller för möten mellan djur), ekv. (32) i avsnitt V (om
  linjetaxering): väntat antal djur som korsar en sträcka *a* under tiden
  *t*, vid tätheten ρ och farten *v* och likformigt fördelade riktningar,
  är 2ρ*avt*/π [läst i fulltext, författarens förtryck]. Det räknar
  korsningar åt båda håll; åt ett håll (inflödet) blir det ρ*v*/π per
  längdenhet och tid [egen räkning: halvering], vilket är kapitlets och
  modellens uttryck (r. 387–390; `docs/varldens-skala.md`, 0371:
  `J = ρ_ute · d̄ / π`). Samma artikel ger medelfarten relativt en annan
  slumpvandrare med samma fart som 4*v*/π, ekv. (1), och hänvisar till
  Skellam 1958 och Yapp 1956 som de som förde in gasmodellen i ekologin.
  Jämförelsen med kinetisk gasteori (r. 389–390) står i artikelns
  inledning (Maxwell); det tredimensionella motstycket *nv̄*/4 är inte
  läst här.
- **Spridningsavstånd.** Sutherland m.fl. 2000 (77 fågelarter, 68
  däggdjursarter): hos däggdjur förutsäger kroppsmassa och föda både
  median och största spridningsavstånd från födelseplatsen; för växt- och
  allätande däggdjur är medianen 1,45 · *M*^0,54 km (*M* i kg; df = 18,
  r² = 0,74), för köttätande 3,45 · *M*^0,89 km (df = 10, r² = 0,88)
  (tabell 2); medianerna spänner från 0,03 km ("common vole
  (*Microtus agrestis*)" i källan) till 129,7 km (varg) [läst i fulltext]. För modellens
  grundardjur på omkring 0,4 kg ger växtätarformeln 0,88 km
  [egen räkning: 1,45 × 0,4^0,54]. Det är spridning under en livstid från
  födelseplatsen, inte en månads slumpvandring, så talet är en jämförelse
  med bandets 300 m (r. 397–398), inte en kontroll av det.
- Bowman m.fl. 2002 (däggdjur; ingen post): största spridningsavstånd är
  40 gånger hemområdets linjära mått (roten ur arean), medianen 7 gånger
  [läst sammanfattningen].
- `refs/garland-1983.pdf` (dagsvandringen, använd i materialet för bandets
  bredd): ekv. (1) DMD = 1,038 · *M*^0,25 km/dygn för alla däggdjur och
  ekv. (3) för andra däggdjur än rovdjur med koefficienten 0,875; exponenten
  i (3) är oläslig i textlagret [läst i fulltext, stickprov; exponenten ej
  verifierad]. Kapitlet hänvisar inte till Garland i löptexten.

---

## Nyckel, läsnivå, sparad pdf

| nyckel | läsnivå | sparad pdf (`refs/inkommande/`) |
|---|---|---|
| fisher-1930 | fulltext (s. 141–143 + titelsida) | fisher-1930.pdf |
| falconer-1960 | fulltext (stickprov: kap. 1, kap. 4) | falconer-1960.pdf |
| frankham-1995 | fulltext | frankham-1995.pdf |
| mousseau-1987 | fulltext | mousseau-1987.pdf |
| crnokrak-1999 | fulltext (sammanfattning, inledning) | crnokrak-1999.pdf |
| lynch-1988 | fulltext (sammanfattning, inledning) | lynch-1988.pdf |
| lynch-2010 | fulltext (XML, författarmanus) | — (`k24/dl/lynch-2010.xml`) |
| bateman-1948 | fulltext | bateman-1948.pdf |
| gascoigne-2009 | fulltext | gascoigne-2009.pdf |
| douhard-2016 | fulltext | douhard-2016.pdf |
| strauss-2022 | fulltext | strauss-2022.pdf |
| genovart-2010 | fulltext | genovart-2010.pdf |
| krebs-2001 | fulltext | krebs-2001.pdf |
| klein-1987 | fulltext | klein-1987.pdf |
| miller-2005 | fulltext | miller-2005.pdf |
| sutherland-2000 | fulltext | sutherland-2000.pdf |
| hutchinson-2007 | fulltext (författarens förtryck) | hutchinson-2007.pdf |
| lynch-1986 | sammanfattning | — |
| lehtonen-2012 | sammanfattning | — |
| jonsson-1997 | sammanfattning | — |
| cluttonbrock-1989 | sammanfattning | — |
| speakman-2008 | sammanfattning | — |
| hsu-2006 | sammanfattning | — |
| holling-1959b | sammanfattning | — |
| mukherjee-2013 | sammanfattning | — |
| nicholson-1954 | sammanfattning | — |
| klein-1968 | sammanfattning (med inledning) | — |
| brown-1977 | sammanfattning | — |
| levins-1969 | sammanfattning | — |
| beddington-1975 | sammanfattning | — |
| deangelis-1975 | sammanfattning | — |
| maynardsmith-1973 | post | — |
| maynardsmith-1974 | post | — |
| enquist-1983 | post | — |

Dessutom sparad: `stanley-2002.pdf` (nyckeln finns redan; omläst för
avsnitt 2.2).

---

## Kapitlets \note{...}

| rad | noten | läge |
|---|---|---|
| 40–41 | lärobok för diploidi, överkorsning, koppling, dominans | **öppen**: falconer-1960 förutsätter grunden; ingen läst lärobok förklarar den. Allmän kunskap |
| 51–52 | Lynch & Hill 1986 | **löst i sammanfattning**: lynch-1986; skriv 2NVm–4NVm eller "at least about twice" |
| 89 | competing conventions | **löst**: stanley-2002, avsnitt 2.2 — men begreppet betyder något snävare än texten säger (avvikelse 1) |
| 108–109 | Fisher 1930 | **löst**: fisher-1930, s. 141–143; "weak close to the balance point" står inte där (avvikelse 2) |
| 114–115 | könens kostnad, Allee | **löst**: lehtonen-2012 (sammanfattning), gascoigne-2009 (fulltext) — med förbehåll (avvikelse 3) |
| 153–154 | Jönsson 1997; Stephens 2009 | **delvis**: jonsson-1997 och stephens-2009 ger definitionerna; satsen om små däggdjur är obelagd (avvikelse 4) |
| 155 | digivningens kostnad | **löst**: cluttonbrock-1989, speakman-2008 (sammanfattningar), douhard-2016 (fulltext) |
| 208–209 | Maynard Smith & Price 1973; Maynard Smith 1974 | **bara poster**: innehållet oläst (avvikelse 5) |
| 212 | Enquist & Leimar 1983 | **bara post** |
| 218–219 | Schjelderup-Ebbe 1922 eller översikt | **löst**: strauss-2022 (fulltext); originalet har ingen Crossref-post |
| 286–287 | Lotka–Volterra; Holling 1959 | **delvis**: holling-1959b i sammanfattning; lotka/volterra-nycklarna finns men är olästa |
| 289 | urval av byten, skador på rovdjur | **löst med nyans**: genovart-2010 (fulltext), mukherjee-2013 (sammanfattning); "the old" obelagt (avvikelse 8) |
| 321–322 | Nicholson 1954; Hassell 1975 | **öppen i sak**: nicholson-1954 läst i sammanfattning, som inte nämner scramble/contest |
| 325–326 | Klein 1968; talen ur minnet | **löst, och texten ska ändras**: talen stämmer, förloppet inte (avvikelse 9) |
| 329–330 | täthetsberoende, Beddington–DeAngelis | **delvis**: beddington-1975, deangelis-1975 (sammanfattningar); övriga led obelagda |
| 386–387 | Brown & Kodric-Brown; Pulliam; Levins | **löst i sammanfattning** — utom Levins och ordet metapopulation (avvikelse 10) |
| 390–391 | flöde av slumpvandrare över en linje | **löst**: hutchinson-2007, ekv. (32), plus halvering |
| 416 | mätt med dygnstick | modellens egen not; inte en källfråga |

---

## Ställen där kapitlets text säger något källorna inte stöder

1. **R. 86–89, konkurrerande konventioner.** Texten säger att korsning
   vikt för vikt "breaks up sets of weights that worked together---the
   problem that neuroevolution calls competing conventions". Stanley &
   Miikkulainen 2002 (s. 103) definierar begreppet snävare: *samma lösning
   kan kodas på flera sätt* (de dolda noderna i olika ordning), så att två
   föräldrar med samma funktion men olika kodning ger skadad avkomma. Att
   samverkande vikter slits isär är en följd av det, men också ett bredare
   problem (epistas). Förslag: "…that worked together; when two parents
   have reached the same solution with their hidden units in a different
   order, the damage is what neuroevolution calls the problem of competing
   conventions".
2. **R. 103–109, Fisher.** (a) Fisher 1930 (s. 141–143) för inte
   resonemanget med sällsynta hanar utan med reproduktivt värde och
   föräldrautgift; kapitlets version är den moderna parafrasen. Det går bra
   att behålla, men "explained" bör inte läsas som referat. (b) "It is
   selection that depends on frequency, and it is weak close to the balance
   point" står inte hos Fisher; ingen läst källa bär satsen. (c) Titeln på
   Edwards 2000, "Carl Düsing (1884) on the regulation of the sex-ratio"
   (Theor. Popul. Biol. 58:255–257; ej läst), antyder att resonemanget är
   äldre än Fisher [bara bibliografiskt belagd] — värt en kontroll innan
   "In 1930 Ronald Fisher explained" står kvar som prioritetsuppgift.
   (d) "what amounts to a coin toss" (r. 110): Fisher själv påpekar på
   s. 143 att könskvoten hos människan är hanförskjuten vid födseln.
3. **R. 112–115, Allee-effekten.** Texten säger utan förbehåll att två kön
   "brings an Allee effect" i en gles population. Gascoigne m.fl. 2009
   skiljer komponenteffekten (individens parningsframgång) från den
   demografiska (tillväxttakten) och skriver att övertygande belägg för den
   senare genom partnersökning "is still limited", samt att anpassningar
   som tar bort effekten är mycket vanliga. Förslag: "that can bring".
4. **R. 152–154.** "Small mammals are mostly income breeders, because they
   can store little" står inte i sammanfattningarna hos Jönsson 1997 eller
   Stephens m.fl. 2009; Stephens m.fl. varnar tvärtom för att termerna
   används löst, och Williams m.fl. 2017 beskriver ett kontinuum. Satsen är
   obelagd i detta pass (Jönssons fulltext är oläst).
5. **R. 203–208.** Ordningen och tillskrivningarna är olästa. Ur minnet,
   och alltså [ej verifierat mot källan]: 1973 års artikel använder inte
   namnen hök och duva i den senare standardformen utan en uppsättning
   strategier med andra namn, och "hawk–dove game" som beteckning är
   senare. Texten "With George Price he had already shown with the
   hawk--dove game" bör kontrolleras för hand mot Nature 246:15–18 innan
   den står kvar. "John" och "George" står inte i Crossref-posterna (J.
   Maynard Smith; G. R. Price).
6. **R. 214–215.** "The Norwegian zoologist Thorleif Schjelderup-Ebbe
   described the pecking order of hens in 1922": året och förnamnet stöds
   av Strauss m.fl. 2022; "Norwegian" och "zoologist" står inte i någon
   läst källa. Sidorna för originalet anges olika (Drews 1993:
   Z. Psychol. 88:226–252); ingen Crossref-post finns.
7. **R. 220–221.** "hoofed animals shove and seldom hurt each other, while
   carnivores bite and often do" har inget belägg i detta pass, och jag
   tror att första ledet är för starkt: Clutton-Brock m.fl. 1979 ("The
   logical stag", kronhjort; Anim. Behav. 27:211–225) och Wilkinson & Shank
   1976 (myskoxe; Anim. Behav. 24:756–758, titeln: "Rutting-fight mortality
   among musk oxen on Banks Island") är belagda som poster men olästa
   (ingen sammanfattning, Elsevier stängt). Den senares titel säger i sig
   att brunststrider dödar myskoxar. Båda står på listan att hämta för
   hand; satsen bör strykas eller mjukas tills de är lästa.
8. **R. 287.** "Predators mostly take the young, the old and the sick":
   Genovart m.fl. 2010 stöder unga, sjuka och djur i dålig kondition (hos
   en fågelart, tagen av falkenerarfåglar) men fann också att fåglar i
   ovanligt god kondition togs oftare än väntat; Temple 1987 kallar
   beläggen "scant, biased, and inconsistent" och visar att graden beror
   på hur svårt bytet är att fånga. "The old" stöds inte av någon läst
   källa. Förslag: "often take" och stryk "the old" eller belägg det.
9. **R. 322–326, S:t Matthew.** Talen stämmer (29 djur 1944; 6 000
   sommaren 1963; 42 år 1966). Förloppet stämmer inte: texten säger att
   renarna "ate the lichen down and fell to forty-two within a few years".
   Klein 1968 (sammanfattningen): praktiskt taget hela populationen svalt
   ihjäl under *en* senvinter, 1963–64, "in association with extreme snow
   accumulation"; 42 är antalet som räknades 1966. Och Klein själv skriver
   att födan "through its interaction with climatic factors" var det som
   reglerade. Miller m.fl. 2005 går längre och menar att vintervädret, inte
   lavbristen, var avgörande, och att reproduktionen var hög ända fram
   till kraschen. "The textbook crash" är alltså just det läroböckerna
   förenklat. Förslag: "…grew to about six thousand by the summer of 1963.
   The lichen was by then grazed out, and in the hard winter that followed
   almost all of them starved; forty-two were counted in 1966, all but one
   of them females." (Att ingen fertil hane fanns kvar: Klein 1987, s. 336.)
   Detta rimmar för övrigt med kapitlets eget förbehåll på r. 362–364.
10. **R. 385–386.** "Richard Levins had already, in 1969, described
    networks of such patches as metapopulations": sammanfattningen av
    Levins 1969 nämner inte ordet, och artikeln handlar enligt den om
    biologisk bekämpning i en heterogen miljö. Ur minnet, [ej verifierat
    mot källan]: ordet "metapopulation" kom i en artikel av Levins året
    därpå. Förslag som inte kräver kontroll: "had already, in 1969, written
    down the model of such a network of patches, which came to be called a
    metapopulation". `hanski-1999` (finns) avgör saken. Förnamnet
    "Richard" står inte i Crossref-posten (R. Levins) men i den befintliga
    `levins-1966`.
11. **R. 317–322.** Att Nicholson 1954 gör distinktionen scramble/contest
    är obelagt på den lästa nivån (se 6.1), och "the population is held
    steady" under contest är en förenkling som ingen läst källa bär.
12. **R. 387–390.** "the number crossing a line per unit of its length is
    the density times the mean speed divided by π" gäller korsningar åt
    *ett* håll; åt båda håll är det 2ρ*v*/π (Hutchinson & Waser 2007,
    ekv. 32). Texten talar om inflödet längre ner, så det räcker med
    "crossing a line in one direction".
13. **R. 182–183 (modellens egen uppgift).** "the median body shrank
    fifteen times, from 0.37 to 0.02 kilograms": 0,37/0,02 = 18,5
    [egen räkning]. Grunddokumentet (`design-regleringen.md`, r. 60) har
    samma två uppgifter; antingen är 0,02 avrundat från omkring 0,025 eller
    så ska det stå "more than fifteen times".

---

## Påståenden jag inte lyckades belägga

- Diploidi, överkorsning, koppling och dominans på lärobokens nivå
  (r. 36–41).
- "It is selection that depends on frequency, and it is weak close to the
  balance point" (r. 107–108).
- "Small mammals are mostly income breeders, because they can store
  little" (r. 152–153).
- "Grazers of temperate climates commonly breed with the seasons, so that
  the young arrive when the vegetation is at its best" (r. 158–160): ingen
  källa sökt med framgång.
- Innehållet i Maynard Smith & Price 1973, Maynard Smith 1974 ("war of
  attrition") och Enquist & Leimar 1983 (r. 203–212): bara poster.
- "hoofed animals shove and seldom hurt each other, while carnivores bite
  and often do" (r. 220–221).
- "fights are over food, whereas in nature males more often fight over
  females" (r. 273–274): Bateman 1948 ger grunden (hanars framgång beror
  på antalet parningar) men inte jämförelsen.
- "the old" i r. 287.
- Lotka–Volterra-ekvationernas kopplade svängning (r. 283–285): nycklarna
  finns, verken är olästa.
- Scramble/contest hos Nicholson 1954 (r. 317–322).
- Uppräkningen av reglerande mekanismer på r. 326–330 utom interferens och
  rovdjur.
- Ordet "metapopulations" hos Levins 1969 (r. 385–386).
- Förnamn, yrken och nationaliteter i löptexten som inte står i någon läst
  källa eller post: "Australian entomologist Alexander" Nicholson (r. 317);
  "Norwegian zoologist" (r. 214); "Crawford" Holling (r. 285); "John"
  Maynard Smith och "George" Price (r. 204, 206); "Magnus Enquist and Olof
  Leimar" stämmer med Crossref; "Michael Lynch and William Hill" stämmer;
  "Ronald Fisher" stämmer med Internet Archives post (Fisher, Ronald
  Aylmer); "Christopher Smith and Stephen Fretwell" stämmer med pdf:en;
  "James Brown and Astrid Kodric-Brown" stämmer; "Ronald Pulliam" är i
  posten H. Ronald Pulliam; "Alfred Lotka and Vito Volterra" stämmer med
  de befintliga posterna; "Richard Levins" stämmer med `levins-1966` men
  inte med 1969 års post (R. Levins).
- Öppningsbildens text (r. 4: Darwins skiss ur Notebook B, 1837): inte
  kontrollerad i detta pass.

---

## Arbeten belagda mot Crossref utan post i kap24.bib

Lästa i sammanfattning och använda ovan: Courchamp, Clutton-Brock &
Grenfell 1999 (10.1016/s0169-5347(99)01683-3); Williams m.fl. 2017
(10.1098/rstb.2016.0250); Millar 1977 (10.1111/j.1558-5646.1977.tb01019.x);
Tibbetts, Pardo-Sanchez & Weise 2022 (10.1098/rstb.2020.0450); Chase m.fl.
2002 (10.1073/pnas.082104199); Drews 1993 (10.1163/156853993x00290); Temple
1987 (10.2307/1938472); Krebs m.fl. 1995 (10.1126/science.269.5227.1112);
Carbone m.fl. 1999 (10.1038/46266); Rosenzweig & MacArthur 1963
(10.1086/282272); Caughley 1970 (10.2307/1933599); Gaillard m.fl. 1998
(10.1016/s0169-5347(97)01237-8) och 2000
(10.1146/annurev.ecolsys.31.1.367); Coulson m.fl. 2001
(10.1126/science.292.5521.1528); Bowman m.fl. 2002
(10.1890/0012-9658(2002)083[2049:ddomip]2.0.co;2); Gittleman & Thompson
1988 (10.1093/icb/28.3.863); Stephens, Sutherland & Freckleton 1999
(10.2307/3547011); Charlesworth 2009 (10.1038/nrg2526).

Bara belagda som poster (ingen sammanfattning tillgänglig eller inte
använd): Holling 1959, "The components of predation…" (10.4039/ent91293-5;
sammanfattningen läst men ger inte definitionen); Hassell 1975
(10.2307/3863); Parker 1974 (10.1016/0022-5193(74)90111-8); Arnott & Elwood
2009 (10.1016/j.anbehav.2009.02.010); Clutton-Brock m.fl. 1979
(10.1016/0003-3472(79)90141-6); Wilkinson & Shank 1976
(10.1016/s0003-3472(76)80004-8); Edwards 2000 (10.1006/tpbi.2000.1482);
Hamilton 1967 (10.1126/science.156.3774.477); Hanski 1998 (10.1038/23876);
Keller & Waller 2002 (10.1016/s0169-5347(02)02489-8); Skellam 1958
(10.2307/2527881); Fowler 1987 (10.1007/978-1-4757-9909-5_10); Bonenfant
m.fl. 2009 (10.1016/s0065-2504(09)00405-x); Schaffer, Whitley & Eshelman
1992 (10.1109/cogann.1992.273950); Brännström & Sumpter 2005
(10.1098/rspb.2005.3185).

Utan Crossref-post: Schjelderup-Ebbe 1922 (Z. Psychol. 88; sidorna
226–252 enligt Drews 1993) — belagd bara genom Strauss m.fl. 2022 och
Drews 1993; Kleins fältrapport 1958.

---

## Fria för människa, hämtas för hand

Värden spärrade den automatiska klienten (403/botkontroll) eller lämnar
filen bara i webbläsare; ingen kringgång är gjord.

- Lynch & Hill 1986 — Wiley, fri ("bronze"):
  https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/j.1558-5646.1986.tb00561.x
- Lynch 2010 (förlagets pdf) — Cell Press, fri:
  https://www.cell.com/article/S0168952510001034/pdf
- Lehtonen m.fl. 2012 — Cell Press, fri:
  https://www.cell.com/article/S0169534711002916/pdf
- Speakman 2008 — PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC2606756/
- Chase m.fl. 2002 — PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC122842/
- Tibbetts m.fl. 2022 — PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC8743888/
- Williams m.fl. 2017 — PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC5647277/
- Brännström & Sumpter 2005 (scramble/contest härledda ur individregler)
  — PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC1559893/
- Keller & Waller 2002 — Zürichs arkiv (ZORA), posten nåddes men
  fillänken hittades inte automatiskt: https://doi.org/10.5167/uzh-53672
- Carbone m.fl. 1999 — Newcastles dataarkiv (svarade 202, botkontroll):
  https://doi.org/10.25405/ncl.34358715
- Gittleman & Thompson 1988 och Levins 1969 — OUP (403; troligen bakom
  betalvägg även för människa):
  https://doi.org/10.1093/icb/28.3.863 , https://doi.org/10.1093/besa/15.3.237
- Nicholson 1954 — CSIRO (pdf-adressen gav 404):
  https://doi.org/10.1071/zo9540009

Bakom betalvägg eller JSTOR (bibliotek): Klein 1968; Maynard Smith & Price
1973; Maynard Smith 1974; Enquist & Leimar 1983; Parker 1974; Jönsson 1997;
Holling 1959 (båda); Hassell 1975; Beddington 1975; DeAngelis m.fl. 1975;
Brown & Kodric-Brown 1977; Caughley 1970; Clutton-Brock m.fl. 1979 och
1989; Wilkinson & Shank 1976; Hsu m.fl. 2006; Mukherjee & Heithaus 2013;
Temple 1987; Edwards 2000; Skellam 1958. Sökningen visade kopior av
Maynard Smith & Price 1973, Maynard Smith 1974 och Courchamp m.fl. 1999 på
kurssidor och i en privat referenssamling; de är inte använda.
