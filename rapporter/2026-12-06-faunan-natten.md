# Faunans svält: natten 6 december

*Försöksrapport. nep-process, natten 5–6 december 2026, koden 0425–0429
(da5d509, 03c19e4, 5d83a28, 7e02e15). **Status: slutlig för mätningarna på ett år.**
Långkörningen (avsnitt 3.7) är avläst 6 december kl. 07 vid år 3,4–9,2,
och den går fortfarande (`runs/natt-150-0427`).*

---

## Sammanfattning

Nattens plan hade fyra steg:

1. baslinjen på tolv frön;
2. hungern ur tarmen, om en källa gav formen;
3. en långkörning på 150 år i `oppen6-256`;
4. värmens mål ur tidsbudgeten.

Källan för hungern ur tarmen fanns inte. I stället mättes vem som svälter
ihjäl, och mätningen pekade ut ett fel som inte stod i planen: budgeten
valde mål bortom sjöar. Fyra patchar committades:

| patch | vad | utfall, `oppen6`, ett år, frö 1–12 |
|---|---|---|
| 0426 | värmens mål ur budgeten: står kvar när färden inte lönar sig | svältdöden 680 → 493 |
| 0427 | budgetens mål kräver torr väg | medelbeståndet 61 → 79, svält per djurår 0,68 → 0,55 |
| 0428 | följarna prövar vägen | svält per djurår 0,55 → 0,47 (svagt, 1,4 standardfel) |
| 0429 | den torra vägen i en numbakärna | bitlik, 26,7 → 25,0 ms per tick |

Över natten har svältdöden per djurår sjunkit från 0,83 (0425) till
0,47 (0429), och medelbeståndet har stigit från 69 till 77.

Den svält som är kvar har tre källor, och ingen av dem är byggd:

- det hungriga djuret i ängen ser inte bortom sin egen cell;
- diande ungar blir föräldralösa;
- invandrarna klarar sig sämre än de födda.

Långkörningen visade att 150 år inte går på en natt. Beståndet i
`oppen6-256` växer till över 3 000 djur inom 3–8 år utan att krascha, och
då tar en tick 3–5 s. Ett simulerat år tar alltså 8–13 timmar.

---

## 1. Inledning

Efter 0424 (betet ur tuggan, Shipleys intagstakt) och 0425 (flocken följer
uppbrotten) var svälten den största dödsorsaken: 680 av 1 027 döda på tolv
frön och ett år. Den öppna punkten från 0425 var att hungern läser
reserven och inte intagets underskott. Flockande djur som får för lite bryter
därför inte upp. Planen var att låta tarmens fyllnad (0392) dämpa hungern,
men bara om en källa gav formen.

## 2. Metod

- **Scenario:** `oppen6` (3 997 celler, timtick), ett år (8 766 tick),
  frö 1–12 per version. Varje version körs i ett eget träd ur `git archive`
  av en namngiven commit.
- **Betets mått** (`runs/takter/betesmatt.py`, jämförs med
  `runs/takter/betesjamfor.py`): dödsorsaker, intag per djur och tick, tuggor
  under halva aptiten, kamrat inom 10 m, följare och uppbrott per tick. Svälten
  per djurår är svältdöda delat med djurår, där djurår är summan av levande
  djur per tick delat med 8 766.
- **Svältens sista vecka** (`runs/takter/svaltmatt.py`): per djur en ringbuffert
  på 168 tick. Vid svältdöd sammanfattas veckan, och samma sammanfattning
  görs för ett slumpvis levande djur vid samma tick. Frö 1–6.
- **Vägen till målet** (`runs/takter/malvag.py`): per tick där ett djur med
  hunger över 0,8 har ett mål att gå till mäts om det når målcellen, hur
  långt det går, om vatten djupare än kroppen ligger på linjen, och vad
  tuggan ger. Frö 6.
- **Sikten hos den som står kvar** (`runs/takter/sikt_vid_svalt.py`): per
  tick där ett djur med hunger över 0,8 och födosöks- eller svältanspråk
  står kvar mäts hur många celler utöver den egna det ser och når torrskodd,
  och den åtkomliga bladmassan per m² i den egna cellen, i den bästa sedda
  och i den bästa inom synvidden. Frö 6, koden vid 0427.
- **Vem som svälter** (`runs/takter/vemsvalter.py`): vid varje död sparas
  orsaken, åldern mot mognadsåldern, ursprunget (grundare, invandrare,
  född), massan mot målmassan och, för diande ungar, moderns läge. Frö 1–6,
  koden vid 0429.
- **Långkörningen:** `oppen6-256`, frö 1–4, 150 år begärda. Först koden vid
  0425 (`runs/natt-150`, 53fd97d), sedan 0427 (`runs/natt-150-0427`,
  03c19e4).

Alla patchar klarade rökprovet med invariantsviten. 0429 klarade dessutom
bitprovet mot 0428 i alla fyra körningarna.

## 3. Resultat

### 3.1 Baslinjen och 0425 omprövad

Baslinjens körningar av 0424 för frö 7–12 byggdes först ur en bokcommit som
redan innehöll 0425, och de gav därför samma utfall som 0425. De kördes om
ur de6ed5c.

| | 0424 | 0425 |
|---|---|---|
| svältdöd, summa (medel ± medelfel per frö) | 688 (57,3 ± 4,7) | 680 (56,7 ± 5,9) |
| svältdöd per djurår | 0,95 ± 0,07 | 0,83 ± 0,08 |
| medelbestånd | 61,8 ± 4,4 | 69,3 ± 4,1 |
| skada i strid | 290 | 328 |
| kamrat inom 10 m | 14,5 % | 17,5 % |

Slutsatsen i 0425 står sig på tolv frön. Grupperna står tätare, och svälten
i antal är oförändrad. Per djurår sjönk den något, inom bruset.

### 3.2 Vem svälter (koden vid 0425)

De 336 svältdödas sista vecka, frö 1–6, mot ett levande djur vid samma tick:

| | svältdöda | levande |
|---|---|---|
| hunger, veckans första och sista dygn | 0,90 → 0,99 | 0,53 → 0,53 |
| reservens fyllnad | 0,10 → 0,015 | 0,47 → 0,48 |
| intag, g per dygn | 21 | 33 |
| flocken vinner | 3 % | 7 % |
| födosök och svält vinner | 63 % | 35 % |
| intag genom aptit när de går mot ett mål, median | 0,0 | 0,59–0,69 |

Hungern hade alltså redan vunnit. De som svälter är inte flockande djur som
bryter upp för sent. De är hungriga djur som går mot ett mål och inte får
något.

### 3.3 Vattenfällan (0427)

Med `malvag.py` (frö 6, koden vid 0425) fanns 5 607 tick där ett hungrigt
djur hade ett mål att gå till:

- djuret nådde målcellen i 28 % av fallen och gick i median ingenting;
- vatten djupare än kroppen låg på linjen till målet i 72 % av fallen;
- där stod djuret still i 99,6 %, mot 2,6 % när linjen var fri.

Rörelsen stannar där vattnet blir djupare än kroppen (0219). Budgeten
räknade färden längs en rak linje och såg inte sjön. Djuret valde samma mål
bortom sjön tick efter tick och stod vid stranden på avbetad mark.

0427 tillåter som mål bara celler som djuret når torrskodd längs
siktlinjens kedja. Efter ändringen fanns 622 sådana tick i frö 6. Målcellen
nåddes i alla, och djuret fick i median hela aptiten.

### 3.4 Värmens mål (0426)

Termoregleringen och nedkylningen följde den lokala gradienten, som inom
synvidden skiljer tusendelar av en grad. Nu väljs den cell där vinsten i
värme under resten av ticken överstiger färdens kostnad mest. I `oppen6`
skiljer temperaturen 0,2 °C över hela världen, och vid 21 °C täcker
basalvärmen förlusten. Djuret stod därför kvar i alla 4 156 fall i frö 1
under en månad.

### 3.5 Utfallen på tolv frön

| | 0425 | 0426 | 0427 | 0428 |
|---|---|---|---|---|
| svältdöd, summa | 680 | 493 | 512 | 420 |
| svältdöd per djurår | 0,83 ± 0,08 | 0,68 ± 0,07 | 0,55 ± 0,04 | 0,47 ± 0,04 |
| medelbestånd | 69,3 ± 4,1 | 60,9 ± 3,6 | 78,7 ± 3,8 | 77,1 ± 5,2 |
| slutbestånd | 65,8 ± 4,7 | 59,1 ± 5,6 | 78,4 ± 6,1 | 78,6 ± 7,2 |
| skada i strid | 328 | 319 | 341 | 371 |
| intag per djur och tick, g | 1,35 | 1,50 | 1,40 | 1,48 |
| kamrat inom 10 m | 17,5 % | 19,8 % | 23,1 % | 20,9 % |

0429 är bitlik med 0428 och har samma utfall.

### 3.6 Den svält som är kvar

**Vem** (`vemsvalter.py`, frö 1–6, koden vid 0429). Av 407 döda svalt 211.

| | svältdöda | skadedöda | levande (månadsvis) |
|---|---|---|---|
| invandrare | 55 % | 43 % | 43 % |
| grundare | 24 % | 52 % | 18 % |
| födda i världen | 21 % | 5 % | 39 % |
| ålder mot mognadsåldern, median | 0,86 | 2,27 | 0,61 |
| under mognadsåldern | 56 % | 9 % | 66 % |
| massa mot målmassan, median | 0,31 | 0,87 | |

- **De födda som svälter är föräldralösa.** Av de 45 födda svältdöda
  diade alla fortfarande, och 42 av dem hade en död mor. De tre med
  levande mor stod inom mjölkradien, men moderns reserv låg under golvet
  för att mjölka (0,079 mot 0,10).
- **Invandrarna kommer in mätta.** Vid ankomsten har de full reserv och
  hunger 0 (frö 1–3, sex månader), men de svälter efter median 2,8 månader
  i världen. Varför är inte mätt.

**Vad djuren gör** (`svaltmatt.py`, frö 1–6, koden vid 0427, 252
svältdöda):

| | svältdöda | levande |
|---|---|---|
| hunger, veckans första och sista dygn | 0,975 → 0,986 | 0,42 → 0,43 |
| intag, g per dygn | 28 | 35 |
| intag genom aptit | 0,62 | 0,67 |
| andel vaken | 40 % | 50 % |
| står kvar med födosök eller svält | 65 % | 29 % |
| går mot ett mål | 0,6 % | 0,5 % |
| massa, kg, median | 0,63 | 0,85 |

Vattenfällan är borta: djuren som går får i median hela aptiten. De som
svälter står nu kvar och betar, men får för lite.

**Varför de står kvar** (`sikt_vid_svalt.py`, frö 6, 52 208 tick med ett
hungrigt djur som står kvar):

- I 64 % av fallen ser djuret ingen annan cell än sin egen, och i median
  ser och når det ingen. Det är ängen som skymmer sikten (0375).
- Den egna cellen har i median 28 g åtkomliga blad per m². Den bästa cellen
  inom synvidden, oavsett sikt, har 118.

Budgeten väljer bara bland celler djuret ser. Ett djur i hög vegetation ser
inget bättre och står kvar på en cell som betas ned.

### 3.7 Långkörningen

Beståndet i `oppen6-256` växer snabbt och svänger med årstiden.

Antal djur, avläst var sjätte månad (kl. 07). Körningarna på 0425
stoppades 01:52.

| månad | 12 | 24 | 36 | 48 | 54 | 60 | 66 | 72 | 78 | 84 | 90 | 96 | 102 | 108 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0425 frö 1 | 61 | 27 | 15 | 15 | 31 | 30 | 48 | 35 | 32 | 30 | 44 | 43 | 69 | 79 |
| 0425 frö 2 | 95 | 224 | 822 | | | | | | | | | | | |
| 0425 frö 3 | 79 | 63 | 84 | 98 | 261 | 248 | 809 | | | | | | | |
| 0425 frö 4 | 70 | 52 | 51 | 129 | 374 | 398 | | | | | | | | |
| 0427 frö 1 | 93 | 84 | 88 | 101 | 119 | 106 | 226 | 257 | 773 | 569 | 1 633 | 1 118 | 3 351 | 2 475 |
| 0427 frö 2 | 141 | 405 | 3 154 | | | | | | | | | | | |
| 0427 frö 3 | 119 | 172 | 254 | 406 | 825 | 907 | 2 311 | 3 240 | | | | | | |
| 0427 frö 4 | 81 | 101 | 130 | 195 | 400 | 372 | 690 | 643 | 1 291 | 1 225 | 3 254 | 3 287 | | |

- Beståndet växer ungefär tre gånger per år, med en dipp varje vinter.
  Ingen krasch syns ännu, och taket (`max_antal` 8 192) är inte nått.
- Med 0427 går boomen snabbare än med 0425. Det är väntat, eftersom färre
  svälter.
- Tiden per tick följer antalet djur: 0,04 s vid 100, omkring 0,5 s vid
  1 000 och 3–5 s vid 3 000. Vid 3 000 tar ett simulerat år 8–13 timmar.
- Körningarna på 0425 stoppades 01:52, så att processorn går till
  körningarna på 0427. Loggarna finns kvar i `runs/natt-150`.
- Om beståndet kraschar efter boomen, som i alla tidigare körningar (P5:
  "boom och krasch"), är ännu inte sett.
- Avläsningen kl. 02 underskattade beståndet. Skriptet läste `n_fauna=`
  som ett eget fält, och över 999 djur smälter fältet ihop med talet.

## 4. Diskussion

Nattens viktigaste fynd är att planen pekade åt fel håll. Den öppna punkten
från 0425 sade att de hungriga inte bryter upp från flocken. Mätningen
visade att de redan hade brutit upp och gick mot ett mål de inte kunde nå.
Felet var en saknad mekanism, inte en konstant: rörelsen visste om vattnet,
men budgeten gjorde det inte. Hungern ur tarmen hade inte hjälpt.

Svältens minskning över natten fördelar sig så här:

- 0426 sänkte svälten utan att det är förstått varför. De som står kvar går
  mindre och står där betet räknas. Medelbeståndet sjönk samtidigt, så en
  del av minskningen kan vara färre djur.
- 0427 höjde beståndet tydligt (61 → 79, omkring 3,4 standardfel), och
  svälten per djurår sjönk.
- 0428 är svag och kan vara brus.

Den svält som är kvar är av ett annat slag än den som fanns före natten.
Djuren gör nu det budgeten säger, men det budgeten ser är för lite:

- **Sikten.** Ett djur i hög äng ser inte nästa cell. En verklig
  betare i hög vegetation söker: den går en bit och tittar igen. Det finns
  ingen sådan sökrörelse i modellen. Budgeten har bara två svar, gå till
  något synligt eller stå. Spaningen från 0375 finns, men den hjälper
  tydligen inte de hungriga djuren.
- **De föräldralösa.** Att en diande unge dör när modern dör är biologiskt
  rimligt. Andelen är dock hög: 21 % av svältdöden. Varför mödrarna dör är
  inte mätt. Skadan i strid tar 45 % av alla döda och drabbar vuxna, och
  några av dem är mödrar.
- **Invandrarna.** De kommer in mätta och svälter efter ett par månader.
  Kanske kommer de in där det är avbetat, eller vid randen där deras grupp
  splittras. Det är inte mätt.

Långkörningen visar att P5:s gamla problem står kvar i den större världen.
Beståndet växer tills något annat tar slut. Svälten i `oppen6` är en fråga
om den enskilda individen, medan boomen i `oppen6-256` är en fråga om
reglering. Den här natten ändrade bara det förra.

**Förbehåll:**
- Alla mätningar på ett år är gjorda i `oppen6`, där temperaturen knappt
  varierar. Värmens mål är inte prövat där det spelar roll.
- `svaltmatt.py` jämför de döda med ett slumpvis levande djur, inte med ett
  djur av samma ålder och ursprung.
- `vemsvalter.py` räknar de levande en gång i månaden. Andelarna för de
  levande är därför viktade med tiden i världen, inte med antalet individer.

## 5. Åtgärder

**Förslag till nästa byggen** (ingen är beslutad):

1. **Sökrörelsen hos den hungriga som inte ser något** (`docs/synens-axlar.md`
   10b). När ingen sedd cell slår den egna och den egna ger under halva
   aptiten, går djuret en bit i en riktning och tittar igen. Det finns
   källor att söka i: area-restricted search och Lévy-sök hos betare. Mät
   först hur ofta det fallet inträffar per djur och dygn.
2. **Varför mödrarna dör.** Mät dödsorsaken hos mödrar med diande ungar,
   och om ungarna kunde ha betat själva vid den åldern (0,42 av
   mognadsåldern).
3. **Invandrarnas första månader.** Mät var de svälter (avstånd från randen,
   den egna cellens bladmassa) och om gruppen från 0390 håller ihop.
4. **Långkörningen.** 150 år i `oppen6-256` går inte med dagens reglering.
   Vid 3 000 djur tar ett år 8–13 timmar. Körningarna i
   `runs/natt-150-0427` går vidare tills de stoppas. Det de kan visa nu är
   om och när kraschen kommer. Boomen är P5:s egentliga problem
   (regleringen), inte en fråga om räknetid.

**Beslut som väntar på användaren** (står också i TODO.md 4):

- Om sökrörelsen ska byggas före vilan, som är den sista delen av
  tidsbudgeten (P5 punkt 3).
- Om långkörningen ska få gå vidare, stoppas eller köras med lägre
  `max_antal`.
- Hungern ur tarmen står som *Förslag* i `docs/metabolismen.md` 3 och
  byggs bara om en källa ger formen.
