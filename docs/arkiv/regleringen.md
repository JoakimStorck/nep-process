> **Arkiverat 25 september 2026.** Gällande: `docs/design-regleringen.md`. Historik, inte sanning.

# Mätning — populationens reglering

*September 2026. Mätprotokoll, inte designbeslut. Underlag `runs/reglering`:
`f6-256` med frö 1–5, 150 månader, HEAD 0235, prob
`runs/reglering/probe_reglering.py`.*

Systerdokument: `docs/sensingen-mot-rorelsen.md`, där boomen och kraschen
först syntes som något sensingen inte förklarar.

---

## Frågan

Alla körningar sedan baslinjen följer samma förlopp: en boom kring månad
20–45, en krasch och en svans på låg täthet som slutar i utdöende. Bättre
parning ger en större boom, men kraschen kvarstår.

I naturen är det undantaget. Sjöar fylls inte med fisk som sedan dör
samtidigt, och luften fylls inte med fåglar. Populationer regleras av
mekanismer som slår till **innan** resursen är slut och som **fördelar bristen
ojämnt**. Mätningen prövar vilka av dem modellen saknar.

## Hur det mättes

Proben hakar i passen med monkeypatch och ändrar inte banan: frö 1–3 är
bitidentiska med `runs/p235b` bortsett från tidtagningen. Den skriver rådata
per händelse till `probe_s*.jsonl`:

- **varje månad:** varje levande djurs intag delat med dess basalförbrukning
  över månaden (*täckning*), uppdelat på vuxna (minst sex månader) och unga;
- **vid parningen:** bärarens kondition (`E_total / E_cap`), reserv och den
  globala floran per djur;
- **vid födseln:** samma storheter igen, plus varje unges reserv och id.
  Ungens öde hämtas ur livsloggen.

## Vad mätningen visade

### 1. Konkurrensen är scramble, inte contest

Under kraschen förskjuts hela fördelningen av vuxnas täckning nedåt. Ingen
grupp behåller full tillgång medan en annan faller bort:

```
         topp (mån)   värsta månad efter   vuxna under     vuxnas täckning
                                           underhåll       p10 / p50 / p90
frö 1     707 (30)          47                50 %         0,69 / 1,05 / 1,79
frö 2   1 005 (19)          33                30 %         0,61 / 1,32 / 2,06
frö 3     521 (30)          51                38 %         0,51 / 1,19 / 1,89
frö 4     548 (30)          47                34 %         0,79 / 1,45 / 2,14
frö 5   5 400 (43)          63                42 %         0,67 / 1,05 / 1,55
```

Före boomen ligger medianen kring 1,8–2,0 och p10 oftast över 1,3. Det är Nicholsons
scramble: alla får en krympande andel, och när den understiger underhållet
gör den det för en stor del samtidigt.

**De vuxna drabbas hårdare än de unga som överlever.** Vid samma tillfälle
ligger 0–17 procent av de unga under underhåll. Unga djur som växer har hög
täckning i förhållande till sin lilla basal; den som inte klarar sig syns
inte, eftersom den dör före månadens slut (se förbehållen).

### 2. Dräktighetens fördröjning är för kort för att förklara kraschen

```
                         frö 1   frö 2   frö 3   frö 4   frö 5
dräktighet, mån, p50      1,04    0,86    0,84    0,76    0,90
bestånd födsel/parning    1,09    1,14    1,16    1,01    1,07
flora per djur, kvot      0,90    0,87    0,85    0,98    0,90
```

Mellan parning och födsel har floran per djur sjunkit med 2–15 procent i
median. Mödrarna är välnärda vid parningen (median `E_frac` 0,95–0,99) och
förblir det. Dräktigheten bär alltså inte goda tider in i dåliga i någon
större utsträckning.

### 3. Ungarnas överlevnad är täthetsberoende, men slår till för sent

```
                          frö 1   frö 2   frö 3   frö 4   frö 5
reserv vid födsel, p50     0,51    0,42    0,49    0,56    0,81
lever 1 månad              80 %    75 %    86 %    72 %    57 %
lever 3 månader            58 %    53 %    68 %    47 %    14 %
```

Överlevnaden faller med tätheten: frö 5, med 5 400 djur, behåller 14 procent
av ungarna till tre månaders ålder. Det är en verklig reglering, men den
verkar genom att ungar föds och dör, inte genom att färre föds.

### 4. Livshistorien skenar under boomen

Förälderns ålder vid födseln och kroppsmassans median:

```
                 0–12    12–24   24–36   36–48   48–60 mån
frö 1  ålder      3,7     5,8     6,2     7,4     5,9
frö 2  ålder      3,3     4,1     4,9     4,9     4,5
frö 5  ålder      3,0     3,4     2,6     1,9     1,8

frö 5  median_M  0,37 → 0,22 → 0,08 → 0,08 → 0,03 → 0,02 kg (var tolfte månad)
```

I frö 5 krymper kroppen femton gånger, föräldrarna föder vid 1,8 månaders
ålder och 95–99 procent av populationen är yngre än sex månader. Floran betas
ner från 289 000 till 30 000 kg. I frö 1 och 2 går massan ner under boomen och
upp igen efter kraschen.

Under en boom lönar sig snabbast möjliga reproduktion: den som mognar först
får flest barnbarn innan resursen är slut. Mognaden är massbaserad sedan
0181, så en liten `M_target` ger tidig mognad. Ingenting i modellen gör en
liten kropp tillräckligt dyr i en trängd värld för att hålla emot.

## Slutsatser

1. **Regleringen saknar contest.** Bristen fördelas lika, så den når en stor
   del av populationen på en gång. I naturen är det revir, rangordning och
   interferens som gör att vissa behåller tillgången och resten avstår eller
   vandrar ut.
2. **Reproduktionen reagerar inte på trängsel.** Mödrarna är välnärda vid
   parningen även i kraschen, eftersom de som fortfarande får mat är de som
   parar sig. Den villkorade fortplantningen finns, men den läser individens
   energi och inte tätheten, och i en scramble är det alltid någon som är mätt.
3. **Dräktighetens fördröjning är inte drivkraften.** En månad är för kort.
4. **Boomen driver sig själv genom livshistorien.** Selektionen gynnar snabb,
   liten och tidig under boomen, vilket förstärker översvängningen. Det är den
   dynamik som sades vara "inte reproducerbar" i M_target i baslinjen.

## Förbehåll

- Täckningen mäts bara på djur som lever vid månadens slut och har minst 25
  tick i månaden. De som svälter ihjäl under månaden saknas, så täckningen
  överskattas, mest för de unga.
- "Vuxen" är en åldersgräns på sex månader, inte mognad. I frö 5 reproducerar
  djur under sex månader.
- Täckningen jämför intaget med basalen, inte med hela förbrukningen
  (rörelse, termoreglering, tillväxt). Värdet 1 är alltså en undre gräns för
  balans.
- Alla fem fröna dör ut, vid månad 85, 82, 93, 84 och 103; statistiken efter
  kraschen vilar på få djur.
