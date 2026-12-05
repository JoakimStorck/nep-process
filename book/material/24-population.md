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
