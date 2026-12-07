# Perceptionen och rörelsen

*Reviderad 25 september 2026. **Det här dokumentet är den gällande sanningen
om hur faunan uppfattar världen och hur uppfattningen blir rörelse:**
sektorperceptet, artfrändekanalen, sinnesnivån, pingschemat, minnet, MLP:n,
behovstrappan, kursen, farten och flockningen. Där ett annat dokument säger
något annat gäller det här. Rörelsens energikostnad, bansträckan och
betesytan ägs av `docs/metabolismen.md`; parning, strid, rang och
predationens skada av `docs/design-regleringen.md`; vattnets djup och
strömmen av `docs/geologin-och-vattnet.md`; cellens storlek (10 m) och
ticklängden (ett dygn sedan 0250, före det 0,02 månader) av
`docs/varldens-skala.md`. Mätningar gjorda före 0250 avser den gamla ticken på
knappt 15 timmar.*

*Varje avsnitt bär sin status:*

- **Byggt** — koden som den är på HEAD (96f88f6), med fil och parameter.
- **Mätt** — uppmätt utfall, med körning och patch.
- **Beslutat** — låst inriktning.
- **Förslag** — ej beslutat; användaren avgör form och förankrade konstanter.
- **Falsifierat** — prövat och förkastat; ska inte prövas om i samma form.

*Ersätter: den tidigare versionen av det här dokumentet ("Designskiss — synens
axlar", juli–augusti 2026), `docs/arkiv/rorelsens-arkitektur.md` (augusti 2026) och
`docs/arkiv/sensingen-mot-rorelsen.md` (mätprotokoll, september 2026). Perception och
rörelse hölls tidigare isär med sektorformatet som gräns. Gränsen är nu kod,
och de öppna frågorna — steget mot synvidden, pingtakten mot mötets längd,
parningsradien mot steget — går rakt igenom båda, så de hålls i ett dokument.*

---

## 1. Kedjan i ett tick — *Byggt*

`Population.step()` kör faunan i fyra pass efter världen och floran:

```
_step_sense_system      sektorpercept + artfrändeuppslag för dem som pingar,
                        build_inputs (cacheväg för övriga)
_step_decision_system   MLP-forward per policygrupp, sedan Agent.plan_actions:
                        anspråk -> behovstrappan -> vägval
_step_move_system       striden om betet (kan skriva om planen),
                        _integrate_motion (kurs, fart, delsteg), betning
_step_interaction_system  predation och parning, på slutpositionerna
```

Sensingen körs bara för djur vars nedräkning `_sense_cd` nått noll; övriga
återanvänder förra pingens observationsvektor med kroppsstatus uppdaterad
(`_build_inputs_from_cache`).

---

## 2. Världskanalerna: sektorperceptet — *Byggt*

`Population._build_sector_percept` (sedan 0084). Varje cell inom radien
aggregeras till en av **sex sektorer**, en per hexgranne, i världsram med en
delad offsettabell; resultatet roteras till kroppsram med en fraktionell
cirkulär förskjutning. Egen cell hör inte till någon sektor och läses separat
som `B0`, `C0`. Cellvikten är `1/(1 + d)`.

| kanal | fält | mättnad |
|---|---|---|
| flora | `store.flora_cell_mass` (skottmassa, inte rötter) | `v/(v+K)`, `B_sense_K = 11` kg |
| kadaver + förna | `world.detritus + world.carcass` | `C_sense_K = 80` kg (0169) |
| temperatur | `world.temperature_of_cells` | ingen; gradienten styr |
| artfränder | per-cell-antal och summerad kursvektor, `bincount` över faunan | ingen |

Sensorbruset `noise_sigma` (0,045–0,06 efter sinnesnivå) läggs per sektor i
`RaySensors.sense_local`. Födoanspråkets bäring är sektorn med störst
`accB·(1−diet)^0,7 + accC·diet^0,7` (`styrning.foda_signal`).

### Mätt

- **0169:** `C_sense_K` var en halv gram mot 99 kg per landcell, så
  förnakanalen var mättad överallt och havet läste 0,60 mot landets 0,87.
  Efter rättelsen har kustdjuren toppigare profil än inlandsdjuren (toppandel
  0,238 mot 0,209, `liten6`).
- **1014:** bästa sektorns andel av födoperceptet är i median **0,176 mot
  jämnfördelningens 0,167** (64×64, 300 tick). Perceptet är nästan isotropt;
  trolig orsak är att synvidden är större än födofältets fläckar. Uppmätt
  före 0169 och inte omätt i `f6-256`.

---

## 3. Artfrändekanalen — *Byggt*

`Population._acquire_neighbours` (sedan 0085). Kandidater hämtas ur celler
inom `cells_within(r)` mot ett faunaeget cellindex, filtreras på avstånd, och
**en** individ väljs per djur, sorterad på:

1. ett parningsberett djur tar först närmaste **parningsberedda av den andra
   rollen** (0237);
2. den senast följda individen (`_follow_id`) går före andra med samma
   prioritet (0099: grannbyten 32,9 → 8,6 %);
3. därefter avstånd.

Synfältet är en cirkel, delad med sektorkanalerna (0101). Utfallet
`(N, bäring, avstånd/r, slot, id)` ligger i `_cached_agent_hit` och läses av
flocken, parningen, predationspasset och riskbedömningen.

**Riskbedömningen läser motpartens arvsmassa.** `_evaluate_local_agent_drives`
läser `detected.pheno.predation` och `.diet` för att avgöra hot, och
`attack_risk` läser `target.pheno.predation`. Det är det skarpaste
lokalitetsbrottet i perceptionen och det är orört sedan det påpekades i
augusti. Sedan 0242–0244 dödar predationen (30–196 dödsfall per frö och
150 månader), så felet är inte längre vilande.

---

## 4. Synvidden och sinnesnivån — *Byggt*

Locus `_T_SENSE` (17) → `sense_strength` → `_sense_level` ger fyra nivåer,
satta på individens `AgentParams` vid födseln (`_apply_sense_to_AP`):

```
nivå   n_rays   ray_len_front   noise_sigma   kostnad, andel av basalen (0232)
 0       12         7,0            0,060           0
 1       16         8,0            0,055           0,73 %
 2       24        10,0            0,050           2,60 %
 3       32        12,0            0,045           5,00 %
```

Kostnaden dras per tick ur basalen (`Body._sense_cost`), oberoende av hur ofta
djuret pingar. Den är **förankrad**: nervvävnad ~20× kroppens massspecifika
omsättning, nivå 3 ≈ en fjärdedels hjärna extra ≈ 0,25 % av massan → 5 %.
Nivåerna emellan skalar med strålar × räckvidd.

**Vad nivån faktiskt köper i dag** är mindre än tabellen säger:

- `n_rays` hade ingen läsare utanför den döda strålkoden och togs bort med
  den i 0479; kolumnen ovan är historik.
- Sektorperceptet och grannsökningen läser varje djurs **egen** synvidd
  sedan 0476. Före 0476 togs radien från det första sensande djuret i
  listan (`AP0`) och gällde alla, med den egna synvidden som tak under den,
  så att ett djur på nivå 3 ofta bara såg 7 celler. Grannskapet hämtas nu
  ut till den största radien, och cellerna bortom djurets egen får vikten
  noll; offsettabellen är bredden först, så aggregatet är detsamma som med
  djurets egen radie.
- **Mätt efter 0476** (`oppen6`, tre frön, 90 dygn, på samma tillstånd):
  nästan inget av det nivån köper syns. Av omkring 3 000 sedda artfränder
  låg 3 bortom det första djurets radie, och för de långsynta djuren byts
  sektorperceptets bästa fodersektor i 0,1–0,5 % av rundorna och bästa
  faunasektor i 0,8–6,5 %. Sikten genom bladen (0375) släcker de yttre
  ringarna, och djuren går antingen tätt eller långt isär.

Kostnadens härledning vilar alltså på en provtagning (strålar × räckvidd) som
inte längre är den som görs.

### Mätt

**0232, `f6-256` frö 1 till månad 36:** utan kostnad driver `sense_strength`
fritt (0,462 → 0,958 i en körning, 0,503 → 0,096 i en annan); med kostnaden
stabiliseras den på 0,377, alltså nivå 1, genom tre fjärdedelar av körningen.

---

### Sikten skyms — *Beslutat* inriktning 4 december, *Mätt*; dämpningen och spaningen *Byggt* (0375), kontaktropet *Byggt* (0376)

Användarens iakttagelse: synfältet (strålarna, synvidden) sattes när
världen var en öppen yta utan landskap. Nu finns terräng och växter, och
ett djur ska inte se över eller igenom hinder framför sig. Flockande djur
ska då hålla sig så nära varandra som landskapet kräver för att de ska se
varandra. I dag skymmer ingenting: varje cell inom synvidden (70–120 m)
ses, viktad med 1/(1 + avstånd).

**Förslag till mekanism.** En siktlinje i ögonhöjd dämpas i varje cell den
korsar med `exp(−k · LAD(z) · L)`, där `LAD(z)` är bladarean per m³ hos de
plantor som når över linjens höjd (bladen jämnt fördelade från marken till
plantans höjd) och `k` är ljusmodellens `light_extinction` (0,5): det som
fångar ljuset skymmer också sikten. Terrängen stänger linjen där marken
reser sig över den. Ögonhöjden är huvudets mitt i förlagans stående
hållning (`djurets_forlaga.hallning`): 0,13 m vid 0,3 kg, 0,21 m vid 1 kg,
0,26 m vid 2 kg.

*Mätt* (`runs/randen/sikt.py`, prob, `oppen6-256` frö 2 efter 0374, tick
1, 100 och 300):

```
                                        växter och terräng   bara terrängen
djurens ögonhöjd, median                0,19–0,28 m   (före 0380; höften ur Pontzer sänkte ögat)
plantornas höjd p10/p50/p90             0,24 / 0,54 / 1,25 m
plantor högre än ögat                   84–100 %
synlig andel av grannskapet, median     0,01                 0,23
siktvidd (transmission ≥ 0,5), p50      under 10 m           10 m (p90 50 m)
närmaste artfrände synlig (≥ 0,5)       5–49 %               85 %
```

**Djuren är blinda i ängen.** Nästan alla plantor är högre än djurens
ögon, och genom en äng på en halv meter med bladarealindex omkring två ser
ett djur på 0,2 m knappt en meter. Det är fysiskt riktigt för ett djur av
den storleken: små betare i högt gräs håller kontakten med hörsel och
lukt, reser sig för att spana, eller håller sig där betet är kort.
Terrängen skymmer också, men mindre; dess del är grövre än den verkliga
eftersom höjden är cellvis (10 m) och ett öga på 0,2 m skyms av en buckla
på 0,2 m.

*Mätt med spaning* (samma prob, `SPANING=1`, frö 2 tick 100): djuret som
reser sig på bakbenen har ögat på höftens höjd plus avståndet från höften
till huvudet i förlagan, 0,28 m vid 0,3 kg, 0,43 m vid 1 kg, 0,54 m vid
2 kg (median 0,40 m). Plantorna är då högre än ögat i 64 % av fallen (100 %
stående), den synliga andelen av grannskapet 0,05 (0,01), siktvidden p90
30 m (10 m), och närmaste artfrände syns i 56 % (49 %). Spaningen hjälper
alltså lite i den här ängen; det är kontaktropet som bär kontakten.

*Byggt i 0375.* Siktlinjens genomsläpp `τ` räknas per cell i grannskapet
längs en kedja av celler mot djuret (`Population._genomslapp`, ringen
innanför närmast den raka linjen): bladen dämpar med `exp(−k · LAD · L)`
i varje cell linjen korsar, och terrängen stänger linjen där marken
emellan står över lutningen till målet i ögonhöjd. `LAD` räknas ur
tillväxtpassets blad och höjd per planta, alltså samma krontak som ljuset
delas i, och står still mellan florapassen. Tre läsare: sektorperceptet
väger varje cell med `τ`, en artfrände syns med sannolikheten `τ` till
dess cell, och budgetens mål (0374) väljs bara bland celler som syns.
*Sedan 0384* avgörs synen av ett fast tal per siktlinje
(`population._siktlinjens_tal`): linjen är öppen när talet är under `τ`.
Talet står för den okända placeringen av bladen inom cellerna. Det beror
på linjens ändpunkter, ögats plats kvantiserad till `SIKT_KORR_M` = 1 m
(storleksordning: en plantas krona) och målet (den andra artfrändens öga
eller målcellen). Det är lika åt båda hållen. Ett djur som står still ser
alltså samma sak hur ofta det än tittar, och ett som rör sig ser nytt.
Före 0384 drogs ett nytt tal varje synrunda och, för budgetens mål,
varje tick.
Ögonhöjden är `phenotype.ogonhojd_m`; den som vid förra synrundan inte
såg någon artfrände spanar och ser från den högre höjden. **Spaningen
kostar ännu ingenting** — tiden ur budgeten är inte byggd. Kostnaden är
4 ms per tick av 150 i `oppen6-256` med omkring 65 djur.

*Mätt* (`oppen6-256` frö 1–4, 400 tick, 0374 → 0375): artfrände i sikte
vid besluten 24/61/54/49 → 6/22/25/13 %, födslarna 187 → 100,
medelbeståndet 220 → 156, par kvar inom 50 m efter tio tick 0,50 → 0,43,
förflyttningen 7–32 → 6–22 m per tick. `oppen6` frö 1: 40 → 31 djur och
15 födslar (39 och 81). Det är väntat: sikten ensam tar kontakten, och
kontaktropet ska ge den tillbaka.

**Beslutat 4 december (användaren):** dämpningen byggs tillsammans med
**spaning** (djuret reser sig och ser över växterna, och betalar med tid
ur budgeten) och en **kontaktkanal** (artfränderna hörs genom växterna).
**Beslutat 4 december (användaren): ropet följer flocksökandet.**
Benägenheten att ropa är inte ett eget drag utan samma `sociability` som
styr kohesionen: ett sällskapligt djur som inte ser någon ur sin flock
ropar med en styrka efter `soc_bias = 2·sociability − 1`, och ett
asocialt djur ropar inte. Ropets kostnad (energi, och rovdjur som hör det)
blir därmed sällskaplighetens pris. Ljudets fysik och hörseln är lika för
alla.

*Byggt i 0376* enligt formen nedan (`Population._kontaktrop`,
`phenotype.rop_niva_db`, `Agent._hort_anspravk`). Den som i synrundan inte
ser någon artfrände ropar med sannolikheten `soc_bias` (sedan 0383 en takt
i tid: `soc_bias` rop per dygn, `phenotype.ROP_TAKT_PER_DYGN`, och
sannolikheten `1 − exp(−takt · Δt)` över tiden sedan förra synrundan);
tolkningen av "styrka efter `soc_bias`" är alltså hur ofta, eftersom nivån enligt
källorna är densamma för alla. Lyssnaren tar det starkaste ropet över
tröskeln och minns platsen tills den ser en artfrände, når platsen (inom
en cell) eller hör ett nytt. Ropet blir ett flockanspråk med full vikt och
utan kurs, före flockens minne (0373). Ropet kostar ännu ingen energi, och
det finns inga rovdjur som hör det.

*Mätt* (`oppen6-256` frö 1–4, 400 tick, 0375 → 0376): 3 000–8 000 rop per
körning, varav 8–20 % hörs av någon; medelbeståndet 156 → 192,
flockanspråket vinner 21–22 → 23–30 % av besluten, artfrände i sikte
oförändrad (6–25 %), födslarna 100 → 98 och par kvar inom 50 m efter tio
tick 0,43 → 0,41. **Ropet når sällan fram:** 47 m mot ett medelavstånd
mellan djuren på flera hundra meter, och den som hör det byter ändå till
födosök eller värme vid nästa beslut. Sikten (0375) tog födslarna, och
ropet ger dem inte tillbaka.

**Form:**

- **Ropet:** ges i synrundan av den som inte ser någon ur sin flock, med
  källnivån `L0 = 85,7 dB SPL` på 1 m (Green m.fl. 2020,
  `refs/green-2020.pdf` avsnitt 3.1, en art). Nivån är densamma för alla
  storlekar: de starkaste ropen i luft ökar inte med massan (Jakobsen m.fl.
  2021, `refs/jakobsen-2021.pdf` figur 3B).
- **Hörseln:** `L(r) = L0 − 20·log10(r / 1 m) − A_mark(r)`, där
  överdämpningen nära marken `A_mark` läses ur Green m.fl. figur 2 (källa
  och mottagare 9 cm över marken, *avläst ur figur*): omkring 14 dB vid 5 m
  och 20 dB från 10 m, där den mättar. Ropet hörs om `L(r)` når
  hörseltröskeln 28,3 dB (avsnitt 3.2), alltså till omkring 50–70 m mot
  synens under 10 m i ängen. Buskar och träd påverkade dämpningen föga i
  Greens mätning; växtlighetens egen dämpning (Aylor 1972, i tät majs)
  läggs inte till förrän källan går att läsa. **Spaningen ändrar inte
  hörseln märkbart:** höjdeffekten i öppna fält är omkring +17 dB/100 m
  vid 0,15 m och +6 vid 1 m (Marten & Marler 1977, `refs/marten-1977.pdf`,
  avläst ur figur 4A), så ett djur som reser sig från 0,2 till 0,4 m
  vinner några dB per 100 m, 1–2 dB på ropets 50 m; ingen höjdterm byggs.
  **Tröskeln** 28,3 dB är Greens hjärnstamsmätning; beteendemässigt hör
  däggdjur bättre, med 10 dB omkring en standardavvikelse över den mediana
  bästa känsligheten (Heffner & Heffner 2007, `refs/heffner-2007.pdf`
  s. 20), så i fält sätter bakgrundsbruset gränsen (26,3 dB hos Green) och
  28 dB ligger nära det. Ropet ger riktning och ungefärligt avstånd.
- **Svaret går genom flockens minne (0373):** en kamrats rop skriver dess
  plats i `_flock_sett`; en främlings rop drar svagare, som kohesionen.
  Ett asocialt djur som hör ett rop går bort från det, som i
  flockanspråket.
- **Spaningen:** djuret som inte vet var flocken eller födan finns reser
  sig och ser över växterna, med ögonhöjden ur förlagan, och tiden tas ur
  budgeten.

**Ordning:** källorna för akustiken till `refs/`, sedan siktens dämpning
med spaning, sedan kontaktkanalen. Förbehåll: `sociability` är låst i
scenarierna (`docs/scenariers-anatomi.md` 2), så ropet kan inte
selekteras förrän den axeln släpps; det är ett eget beslut.

## 5. Pingschemat — *Byggt*

`Agent._update_sensing_schedule`, satt i 0102 och ändrat i 0235–0236:

```
parningsläge          ping varje tick                         (0236)
artfrände upptäckt    intervall 3..10, linjärt i avstånd/synvidd
föda nära (> 0,15)    intervall 3 dygn   (sense_alert_dygn)
ingenting             intervall 10 dygn  (sense_idle_dygn)
```

Räckvidden är i alla lägen djurets egen synvidd (utan `AP0`-taket sedan 0476).
Räckviddstaket `_sense_m_eff` — tre celler så fort föda fanns nära — är
borttaget i 0235.

**Pingtakten har ingen biologisk kostnad.** Sinnena betalas per tick (0232).
Takten är därmed en ren prestandaheuristik, och kodkommentaren "sensing kostar
energi, så avvägningen finns redan" är inaktuell. Beräkningskostnaden:
full ping ≈ 70 µs (sektorpercept 18, grannsökning 20, `build_inputs` 32),
cacheväg ≈ 5 µs (proben i `runs/p235`).

**Takten räknades i tick** fram till 0378 (nu dygn, `AgentParams.tick_av`)
och sattes när en tick var 14,6 timmar; sedan
0250 betyder intervallet 10 tio dygn. *Mätt 4 december* (koden vid 0376,
`oppen6-256` frö 1–4, 400 tick, `--sense-idle 1 --sense-alert 1` mot
förvalet): medelbeståndet 192 → 173, födslarna 98 → 113, artfrände i sikte
6/21/22/18 → 5/26/21/15 %, par kvar inom 50 m efter tio tick 0,41 → 0,41.
Skillnaderna ligger inom frönas spridning. **Pingtakten förklarar inte
utspridningen vid dygnstick** (*Falsifierat*): det som binder är steget
inom dygnet, 6–22 m blint mot en sikt under 10 m (`docs/varldens-skala.md`
2.3). Takten skrivs om i tid när djuren får sin egen takt.

### Mätt — sensingen mot rörelsen

Underlag: prober i `runs/p235` (`probe_sensing.py`, `probe_parning.py`;
`sens2_s1.log` är den giltiga), facitexperiment i `runs/sens-A` till
`runs/sens-D`, alla på 0234, `f6-256`, frö 1–3. Proberna ändrade inte banan.

**Före 0235** hade 71 % av pingarna intervall 3 och räckvidd 3 celler. Av alla
episoder där ett djur var inom ett annats synvidd fick 67 % en ping, men bara
24 % en ping som nådde målet. En episod varar i median 3 tick, 19–25 % en enda;
mediansteget var 2,8–3,0 celler. Sannolikheten att en episod får en ping vid
fast kadens `k` är `min(1, L/k)`, vilket över episodfördelningen ger
1,00 / 0,88 / 0,76 / 0,59 / 0,36 vid `k` = 1 / 2 / 3 / 5 / 10.

Facit, parningar per 1 000 redo-tick och µs per agenttick (frö 1, parallella
körningar — jämför inbördes):

```
                                        frö 1   frö 2   frö 3    µs
baslinje (0234)                           7,8    11,9     9,4   27,8
B  full räckvidd                         13,7    20,3    12,5   26,0
C  B + ping varje tick i parningsläge    12,1    17,9    17,8   29,9
D  C + partnerkanalen kräver annan roll  23,4    24,3    15,4   36,1
A  alla pingar varje tick                20,7    18,0    20,6   66,9
```

Slutsatser: dåvarande sensing kostade ungefär halva reproduktionen; taket stod
för en stor del och kostade ingenting att ta bort; låsning utan rätt målval
tillför inget; låsning på rätt mål nådde facit för en femtedel av facits
merkostnad (två frön av tre). D innehöll läckan i `_try_mating` (samma roll
kunde para sig), rättad i 0238.

Byggt ur mätningen, alla `f6-256`, 150 månader:

- **0235** (`runs/p235b`): "ser ingen alls" bland redo djur 53–57 % → 18–29 %;
  parningar per 1 000 redo-tick 7,8–11,9 → 11,8–14,9. Utdöendet oförändrat
  inom bruset.
- **0236** (`runs/p236`, fem frön): parningar per redo-tick stiger i fyra frön
  av fem (12,7 → 20,7 i frö 1). Populationsutfallet inom bruset.
- **0237:** partnerkanalen pekade på en komplementär partner i 7 % av
  redo-tickarna mot 36 % då en sådan fanns inom synhåll.

**Förbehåll.** Tre frön avgör inte populationens öde: B och 0235 är samma
mekanism och gav utdöende vid månad 124 respektive 85 i frö 1. Synvidderna
7/8/10/12 är tabellvärden, inte härledda. Att ett par passerar varandra
**inom** en tick är inte mätt här (se §12).

---

## 6. Minnet — *Byggt*

Tre minnen, med olika tidsskalor:

- **Grannminnet** (`social_memory_ticks = 12`, 0092). Senast sedda artfrände
  sparas som `[x, y, kurs, ålder]` och dödräknas framåt längs sin kurs;
  tilltron faller linjärt med åldern. Styr bara flocken, aldrig parning eller
  predation. Dödräkningen använder **observatörens** fart, inte grannens.
- **Flockens affinitet** (`flock_gain = 0,25`, `flock_decay = 0,90`, 0104).
  Per artfrände-id; stiger vid varje observation, avtar annars, tappas under
  0,05. Avklingningen sker i `_acquire_neighbours`, alltså **per ping och inte
  per tick** — tidsskalan beror på pingschemat. Samma affinitet viktar
  häckningsfasens synkronisering (`breed_pull`), som hör till fortplantningen.
- **MLP:ns rekurrenta tillstånd**, `h_dim = 8`, se §7.

Rangminnet (0247) ägs av `docs/design-regleringen.md`.

---

## 7. Beslutet, del 1: MLP:n — *Byggt*

`mlp.py`, `Population._step_decision_system`. Indata är 23 observationer plus
8 rekurrenta; två dolda lager vars bredder är ärftliga (`_T_HIDDEN_1`,
`_T_HIDDEN_2`); utdata 5 plus 8. Beräkningskostnaden skalar
`compute_cost` med antalet parametrar mot referensen 1 301.

Observationerna (`Agent._build_obs`): `B0`, `C0`, sektorernas medel och max för
flora och förna, hunger, trötthet, en glidande spårning av de åtta, bäringen
till bästa flora- och förnasektor som cos/sin, skadan `D`, samt bäring och
avstånd till den **närmaste artfränden** (fälten heter `pred_bearing`/`pred_dist`
men bär ingen hotinformation; bäringen går in som vinkel, inte cos/sin).
Temperatursektorerna och artfrändeaggregatet når inte nätverket.

Utdata (`_decode_action_outputs`): `turn`, `thrust`, `allow_move`,
`allow_eat`, `explore_drive`. **`turn` har ingen läsare** sedan arbitreringen
(parametern heter `turn_mlp  # oanvänd`). Nätverket styr alltså fart,
rörelse- och ätgrind och persistensregimen — men aldrig kursen.

---

## 8. Beslutet, del 2: behovstrappan — *Byggt*

`styrning.py`, `Agent._samla_anspravk`, `Agent._valj_anspravk` (patchen
"Arbitreringen", dc8c87b). Varje intryck lämnar ett anspråk
`(namn, nivå, styrka, bäring, thrust_min, explore_mult)`; vinnaren väljs på

```
score = λ^(6 − nivå) · styrka        λ = 2,  hysteres 1,25 på den sittande
```

| nivå | anspråk | styrka | bäring |
|---|---|---|---|
| 1 | flykt | `styrka_angrepp` ur motpartens `attack_score` och närhet | bort från hotet |
| 2 | svält | `_svalt_andel` | födosektorn |
| 3 | nedkylning | `Tb` mot `Tb_min` | temperaturgradienten |
| 4 | jakt | `styrka_angrepp` ur egen `attack_score` | mot bytet |
| 5 | parning | `parningsdrift · närhet(1,5 → 5 celler)` | mot partnern |
| 6 | födosök | hungern | födosektorn |
| 6 | termoreglering | `cold_aversion · köldstress` | temperaturgradienten |
| 6 | flock | `styrning.blanda` av tre regler, §11 | tyngdpunkt/kurs |

Nivåer skiljer nödläge från vardag, inte vardag från vardag. Svälten och
födosöket delar bäring, nedkylningen och termoregleringen likaså: nödläget
ändrar kraften (`thrust_min`), inte kursen. Vinner inget anspråk blir
kursändringen noll och persistensen avgör (§9). Utforskning är inget
anspråk.

**Vägvalet.** Vinnaren bestämmer målet; vägen väljs bland dess egen bäring
och de sex sektormitterna som `argmax styrka·cos(Δ) − 0,70·kostnad(b)`, där
kostnaden är värsta provet av sex ut till 6 celler mot vattendjup relativt
kroppens djup gånger `1 − buoyancy` (`_kostnad_vag`). Förra tickets val
(`_bunden_baring`) behålls om alternativet inte är 15 % av styrkan bättre.

**Efter valet** kan striden om betet skriva om planen: förloraren och den som
viker får kurs bort från vinnaren och `thrust ≥ 0,95` (0248, ägs av
`docs/design-regleringen.md`).

### Mätt

- **0233, baslinjen (dba6f9a):** flockanspråket har medianstyrka 0,781 och
  vinner 48 % av tickarna; parningsanspråket 0,032 och vinner 0,1 %.
- **Proben i `runs/p235`:** när en redo komplementär partner står inom
  parningsradien vinner parningen bara 5–9 % av tickarna; flocken 35–42 %,
  termoregleringen 28–39 %. Närheten är 0,57 vid 3 celler.
- **0177:** anspråkens medianstyrkor spände 0,044 till 0,955 på en deklarerad
  0–1-skala; flykt och jakt graderar knappt. De realiserade fördelningarna
  bestämmer vad λ gör, och λ = 2 är valt ur avsikten (ett maximalt socialt
  önskemål ska slå en svag hunger men aldrig en verklig flykt), inte
  kalibrerat. p153-fördelningarna var en överbetad världs.

---

## 9. Rörelsen: kurs och persistens — *Byggt*

`Agent._integrate_motion`, steg 2. **Kursen är beslutet**: vinnarens bäring
läggs på direkt, `d_steer = allow_move · turn · π`, utan relaxation och utan
vridtak. Till den läggs rotationsbrus som persistenstid:

```
σ = √(2·dt/τ)          τ = τ_lokal + (τ_färd − τ_lokal) · e
τ_lokal = 0,35 mån     τ_färd = 1,5 · 10^mobility mån  (1,5–15, _T_MOB)
```

Vid `τ_lokal` är bruset 0,34 rad per tick, vid 15 månader 0,05. `e` är MLP:ns
`explore_drive`, justerad i tre led:

- gånger `1 − hunger · föda_lokalt`: den som står på föda den vill ha söker
  lokalt;
- höjd till `1 − hunger` när djuret är parningsberett och inte ser någon
  (0126);
- sänkt när sällskapligheten är över 0,5 och artfränder syns i sektorerna:
  den som följer flocken irrar inte (0102).

Bruset skalar med `√dt`, så rotationsdiffusionen är tidsstegsinvariant.

### Mätt

- **5h** (augusti, samma frö, 8 000 tick): rakheten över livet 0,069 →
  0,175 med områdessökning, och vid halverat `dt` +11 % mot den gamla formens
  −26 %. **Mätt före** att kursen blev omedelbar och före 0219, så talet gäller
  inte dagens kod. Rakheten har inte mätts sedan.
- **0126:** söktillståndet för ensamma redo djur höjer rakheten 0,161 → 0,318
  och nettoförflyttningen 241 → 496 celler vid 8 djur i 96×96; vid 40 djur
  rör sig bara svansen (p90 0,398 → 0,469).

### Falsifierat

- **Kursen som relaxerande tillstånd** (d9dedba). Tidskonstanten blev 8,8 tick,
  fem och ett halvt dygn för att vända; djuret hann 4,6 celler medan det vred
  sig bort från vatten det sett, och `f6-256` dog ut på 2 400 tick. Svängtröghet
  är ett förlopp på sekunder och kan inte modelleras i ett tidssteg på femton
  timmar. `turn_gain`, `turn_rate_max`, `lat_accel_max` borttagna i 0220.
- **Utforskning som anspråk** med MLP:ns `y[0]` som bäring: vann 58 % av
  tickarna eftersom `explore_drive` har median 0,50 mot hungerns 0,21.
  Utforskning är persistens och fart, inte kurs.
- **Sektorns mitt som bäring** i vägvalet: kvantiserade riktningen till sex
  värden och blev sämre än ingen vägkostnad alls. Anspråkets egen bäring är
  därför alltid kandidat.

---

## 10. Farten och delstegen — *Byggt*

`Body.marschfart` (0219):

```
v = v_travel_ref · (M_mager_våt / 2 kg)^0,2      v_travel_ref = 1 200 celler/mån
fart = allow_move · thrust · trötthet · move_factor · v / motstånd
```

Vid 2 kg och full gas är det 24 celler per tick. `move_factor` bär avmagring
och skada (0229). Motståndet — vatten gånger `1 − buoyancy`, lutning uppför
och nedför — sänker farten och höjer transportkostnaden; kostnaden ägs av
`docs/metabolismen.md`. Scenariernas `fartskala` skalar `v_travel_ref` (0221).

**Delstegen.** Sträckan delas i `ceil(L/3)` delsteg, högst åtta, där 3 är
`kostnad_rackvidd/2`; djuret stannar där vattnet blir djupare än kroppen.
Kursen omprövas inte inom ticken. Strömmens förskjutning adderas till
tickens rörelse (5cba76b, 7024) och räknas inte in i `path_len`.

### Mätt

- **0219** (`runs/p219`, tre frön, 2 400 tick): faunan överlever i `f6-256`
  för första gången; utan delsteg hamnade djuren i vatten 53 % av tickarna,
  med 8 %.
- **0221** (`runs/p221`): halv marschfart halverar beståndet och tar två
  tredjedelar av rekryteringen; mediansteget 1,76 → 1,18 celler.
- Realiserat median­steg: 1,76 (0221), 2,06 med p90 10,6 (0234),
  2,8–3,0 (proben i `runs/p235`) celler per tick.

### Vad som händer under en tick — *Mätt*

`runs/rorelse-per-tick`, 25 september, HEAD `ca2faba`, `f6-256` frö 1–3,
150 månader, bitidentisk prob. Var femte tick sparas varje djurs position
före och efter rörelsepasset; diande ungar som bärs räknas inte.

**Djuret flyger inte.** Det realiserade steget är kort och håller sig
nästan alltid inom synvidden:

```
fas (mån)     djur    steg p50    p90    p99    stilla    steg > egen synvidd
0–20          68–75   2,1–2,8   4,8–5,3  6,5–7,0  25–34 %      0,2–0,8 %
20–60         67–120  2,7–3,8   4,6–6,2  6,0–8,0  15–28 %      0,4–3,4 %
60–150         5–15   1,8–3,8   4,4–6,1  5,6–7,6   9–38 %      0,3–0,6 %
```

Medianen motsvarar 20–40 meter på femton timmar och p99 ungefär 80 meter.
Tvåhundra meter per tick vid full gas nås praktiskt taget aldrig, eftersom
gaspådraget är lågt. Talet p90 10,6 från 0234 gäller inte längre; det är
redan överspelat av proben i `runs/p235` (median 2,8–3,0).

**Men djuret finns bara vid tickens ändpunkter.** Betet tas kring
slutpunkten; banan, som korsar 5–8 celler, lämnar inga spår. Möten, strid och
parning prövas mellan slutpunkter. Antas båda djuren gå sin sträcka rakt och
jämnt över ticken missar ändpunktsprovet:

```
                        parningsavståndet 3,0    attackavståndet 1,5
andel möten som missas        33–49 %                 39–64 %
```

Ungefär hälften av alla möten inom parningsavstånd, och mer än hälften inom
attackavstånd, sker mitt i ticken och syns aldrig för modellen.

**Födan på vägen.** Florans biomassa i betesfönstret längs banan mot
fönstret vid slutpunkten: under boomen passerar 28–31 % av stegen ett fönster
med minst dubbelt så mycket föda som där djuret stannar och betar (11–12 % i
början). Djuret går förbi bättre bete, eftersom kursen valdes vid tickens
start och aldrig omprövas.

**Den stora skillnaden är ändå den osynliga banan.** Betet räknar med
en bansträcka på 868 m per tick (`forage_path_rate`, 1,4 km/dygn) svept med
beteräckvidden, alltså en kapsel `2·r·L`. Mötena räknar med en punkt, `π·r²`.
Samma djur betar alltså som om det rör sig 868 m men möter andra som om det
står still vid slutpunkten. Med samma kapselgeometri för mötena vore den
svepta mötesytan vid r = 3 celler omkring 2·32 m·868 m ≈ 55 000 m², alltså
550 cellareor, mot punktens 28. *Räknat, inte mätt:* det skulle ge ungefär
tjugo gånger fler möten än i dag, i en fri gas utan hänsyn till att
betesbanan slingrar inom ett litet område. Förhållandet mellan de två
geometrierna, inte det exakta talet, är fyndet.

### Falsifierat

- **Kraftbalansen** `F_prop = c₁v + c₂v²` med `F_prop ∝ M^(2/3)`: gav
  `fart ∝ M^0,95` mot biologins M^0,17–0,24 och en skala fyrtio gånger under
  den bansträcka energimodellen betalade för. Explicit Euler mot draget var
  dessutom divergent under 2,2 kg. Borttagen i 0219–0220.

---

## 10b. Händelser längs banan — *Beslutat* inriktning, *Förslag* form

**Beslutat 25 september (användaren):** det som sker mellan ändpunkterna
räknas längs banan. Det är det enda sättet att fånga det som händer under
ticken; med kortare tick finns problemet kvar i mindre skala, oavsett
tidssteg. Olika tidssteg kan prövas efteråt för att fånga själva rörelsen
bättre. Ett adaptivt tidssteg är tänkbart men svårt, eftersom modellen har
många objekt som vart och ett utlöser händelser; det prövas inte nu.

**Så sker det i dag** (HEAD `ca2c598`):

```
pass                        position som läses         ordning
strid om betet              före rörelsen              alla par, girigt efter avstånd
rörelse och bete            egen slutpunkt             djur för djur; betar direkt efter eget steg
predation                   slutpunkter                efter att alla rört sig
parning                     slutpunkter                efter predationen
diande unge                 flyttas till moderns slutpunkt
```

**Förslag till form.** Tickens bana är sträckan `p₀ → p₁` med jämn fart,
parametriserad med `t ∈ [0, 1]`. Kursen väljs fortfarande en gång, vid
`t = 0` (beslut 4 i §14), och delstegen stoppar fortfarande vid vatten.

1. **Banan sparas.** Startpunkten skrivs till store:n före rörelsen; ägare är
   rörelsepasset. Fältet får sin läsare i samma patch som första händelsen.
2. **Möten ur närmaste avstånd.** För varje par är avståndet
   `|Δp₀ + t·Δd|`, minst vid `t* = clamp(−Δp₀·Δd / |Δd|², 0, 1)`. Paret möts om
   minimum ≤ r. Kandidaterna hittas med spatialindexet kring startpunkten med
   radien `r + steg_i + steg_j`. Kostnaden är samma klass som proben i
   `runs/rorelse-per-tick`.
3. **Händelserna avgörs i tidsordning.** Ett djur som dör vid `t*` möter
   ingen efter det. Ett djur som parar sig vid `t*` är upptaget resten av ticken.
   Ett djur som förlorar en strid lämnar fläcken (0248) och byter bana från
   `t*` — det enda stället där banan ändras inne i ticken. **Öppet:** om en
   bana som ändras ska omvärderas mot redan beräknade möten, eller om
   förloraren bara avslutar ticken där den står.
4. **Betet längs banan.** Den svepta ytan (`_svept_yta`, kapseln 2·r·L + πr²;
   utgick i 0424, se "Ätandet") läggs längs den riktade sträckan i stället för kring slutpunkten, och
   intaget fördelas på cellerna efter tiden i dem. **Öppet:** betesbanans 868 m
   slingrar inom ett område som är mycket mindre än sin längd, och den riktade
   sträckan är 20–40 m. Kapselns geometri för mötena — om mötesytan ska följa
   betesbanan eller den riktade sträckan — avgörs med mätning, eftersom
   skillnaden är en faktor tjugo (§10).
5. **Strid om betet** sker i dag före rörelsen, mellan djur som står nära
   varandra. Med betet längs banan kan striden i stället uppstå där två banor
   möts på samma bete. Det är en egen patch och kommer sist.

### Mötena för parningen efter timticken — *Mätt* (0485)

`runs/p12-python/motessond.py`, `oppen6`, frö 1–3, ett år (8 766 tick),
efter 0484. Proben prövade varje gång parningens avståndsgrind prövades
(`_try_mating`) om paret varit närmare än `mating_radius` (3 celler)
under ticken, räknat med linjär relativ rörelse från tickens start.

```
                                  frö 1   frö 2   frö 3
avståndsprov                       6 046   5 808   2 257
  inom radien vid tickens slut     5 984   5 679   2 233
  utanför                             62     129      24   (median 4,1–4,5 celler)
  varav inom radien under ticken       4       5       4
```

Med timticken passerar ett par varandra inom en tick i 13 av 14 111 prov,
alltså 0,09 %. Punkt 2 ovan fångar dem, men för parningen är vinsten
liten. Det som återstår av 10b:s motiv är betet längs banan (punkt 4) och
striden (punkt 5), som inte är mätta efter timticken.

### Bete och förflyttning i samma tick — *Mätt*

`runs/bete-och-fart`, `f6-256` frö 1, månad 5–60, 394 827 djurtick,
bitidentisk prob.

**Varje tick är en betestick.** `allow_eat > 0,2` i 100 % av djurtickarna.
Betet beror bara på den grinden (`_perform_feeding`), inte på farten, och den
svepta ytan räknas ur en fast bansträcka (`forage_path_rate`, 868 m per tick)
oavsett hur långt djuret förflyttar sig. Intaget *stiger* med förflyttningen:

```
riktad sträcka     m/min      andel tick   kg/tick   yta (cellareor)
0–0,5 celler       0–0,01       20 %        0,034       7,9
2–3                0,02–0,04    16 %        0,095       5,7
4–6                0,05–0,07    30 %        0,170       8,0
8–50               0,10–0,61     1 %        0,155      10,0
```

**Vad farterna betyder.** `v_travel_ref = 1 200` celler per månad är inte en
gångfart utan nettoförflyttningen över ett dygn av slingrande födosök,
0,4 km/dygn (kommentaren vid `AgentParams.v_travel_ref`). Betesbanan
motsvarar ungefär 1 m/min i snitt över ticken. Modellen föreställer sig alltså
redan ett djur som strövar och betar sakta hela ticken. Det som saknas:

1. **Förflyttning utan bete.** Ett verkligt djur som färdas går i
   storleksordningen en halv till en meter i sekunden och betar inte under
   tiden; det betar i några meter i minuten. I modellen finns bara betesläget.
2. **En tidsbudget.** Den tid ett djur lägger på att färdas kan inte läggas på
   att beta. I modellen kostar förflyttningen ingen betestid, och den som går
   längre får mer bete, eftersom den kommer till orörd mark utan att betala med
   tid.

### Tidsbudgeten — *Beslutat* princip, *Förslag* form

**Beslutat 25 september (användaren):** bete sker bara i strövfart. Djuret
rör sig makligt framåt medan det betar, i storleksordningen några meter i
minuten, och modellen ska ha samma beteende.

**Förslag.** Ticken delas i tid: vila, bete och förflyttning, där andelarna
är beslutet.

```
bete           fart v_bete (några m/min), bete längs banan, svept yta 2·r·v_bete·t_bete
förflyttning   fart v_färd (gångfart, ~0,5–1 m/s, allometrisk), inget bete
vila           ingen rörelse, basal ämnesomsättning
t_bete + t_färd + t_vila = tickens längd
```

Tickens bana blir en följd av delsträckor med olika fart, och händelserna
längs banan (ovan) räknas på dem. Nettoförflyttningen följer av budgeten i
stället för av `v_travel_ref`, och både `forage_path_rate` och
`v_travel_ref` ersätts av farter med enhet och källa. Kostnaden per meter
ägs av `docs/metabolismen.md` och räknas per delsträcka.

**Öppet:** koefficienterna i farterna nedan.

**Beslutat 25 september (användaren):**

1. **Behovstrappan sätter budgeten.** Nätverket tar över först vid
   ombyggnaden (§14.7).
2. **Vilan har två delar.** Återhämtning är en egen andel: ett djur som är
   trött måste vila. Tid som blir över kan också vilas — många djur vilar för
   att det är skönt, inte för att de måste.
3. **Tidsbudgeten byggs först**, före händelserna längs banan, så att den
   sätts när ticken överblicks och händelserna sedan identifieras på dess
   delsträckor.

**Håller budgeten, eller uppstår avvikelser? — *Förslag*.** Summan håller
alltid, eftersom den är tickens längd. Men planen och utfallet skiljer sig, och
skillnaden ska komma ur händelser, inte ur slump:

- ett möte vid `t*` — ett rovdjur, en rival, en partner — avbryter planen där;
- mättnad: djuret slutar beta när det ätit det `onskat_intag_kg` säger, och
  resten av betestiden blir vila;
- vatten stoppar förflyttningen (delstegen), och resten blir något annat;
- tröttheten tvingar fram vila.

**Andelarna är inte parametrar.** De följer av behovet i stället för att
väljas som tal:

```
förflyttning   t_färd = avstånd till målet för det vinnande anspråket / v_färd
               (flykt: bort från hotet; parning: till partnern; föda: till
               bättre bete, eller noll om betet här räcker)
återhämtning   t_vila,tvingad ur tröttheten som färden och betet byggt upp
bete           t_bete = tiden till mättnad, högst det som återstår
fri vila       det som blir över
```

Variationen mellan djur och tickar kommer då ur världen — hur långt bort
betet är, hur mätt djuret blir, vad det möter — och inte ur en dragning.
Tider som fördelningar vore brus utan mekanism, och en dragning ändrar
dessutom slumpströmmen. **Öppet:** ordningen inom ticken avgör var på banan
händelserna sker. Den naturliga ordningen är den behovet ger — färd till
betet, sedan bete, sedan vila — men om ordningen snedvrider mötena mäts det
med proben i `runs/rorelse-per-tick`, och först då prövas uppdelning i flera
bouts.

**När ticken inte räcker — *Förslag*** (användarens fråga 25 september: om
det blir tidsbrist inom en tick kanske aktiviteten måste föras över till nästa).

Det mesta förs över genom kroppens tillstånd, utan någon kö av oavslutade
aktiviteter:

- **Betet.** Hinner djuret inte beta klart slutar ticken med mindre intag;
  hungern, reserven och magens fyllnad bär underskottet, och nästa ticks
  budget ger betet mer tid. Ett djur på avbetad mark hinner aldrig ikapp,
  underskottet växer tills svälten vinner trappan och djuret flyttar. Det är
  den täthetsberoende regleringen, och den kräver ingen ny mekanism.
- **Vilan.** Återhämtning som inte hanns med blir kvarvarande trötthet. Det
  ger tröttheten dess form: den löses inom ticken, och bara resten bärs som
  tillstånd till nästa (nedan).
- **Förflyttningen till ett mål** som ligger längre bort än ticken hinner är
  det enda som behöver ett eget minne. Hysteresen håller i dag kvar det
  vinnande *anspråket* (`_sittande`), men inte målet; djuret måste minnas vart
  det var på väg, annars omprövas målet från början varje tick. Minnet får
  samma ägare som anspråket och en läsare i samma patch.

Ordningen inom ticken avgör vad som blir över. Med färd först, bete sedan och
vila sist är det vilan som kortas först och betet näst; färden till ett mål
längre bort än ticken tar hela ticken och fortsätter i nästa.

**Tröttheten — *Byggt*, *Mätt* och *Förslag*.**

*Byggt:* `Body.Fg` i [0, 1] byggs upp med `fatigue_effort · effort` och
återhämtas med `fatigue_recover · rest`, båda **per månad** (0,05 och 0,02),
där `effort = fart_n + 0,6 · aktivitet` och `rest = (1 − fart_n)(1 −
aktivitet)`. Läsare: farten, som sänks med `1 − 0,9 · Fg`, och nätverkets
insignal. Ungen föds med `Fg = 0,15`.

*Mätt* (`runs/trotthet`, `f6-256` frö 1, 60 månader): `Fg` ligger på
0,03–0,23 (p10–p90) och sänker farten med 5–13 %. Den driver sakta nedåt
från födelsevärdet; eftersom varje tick är en betestick är `rest` aldrig
stor. Tröttheten är i praktiken en långsam kvarleva, inte trötthet.

*Förslag:* trötthet i tickens skala.

- **Vad som tröttar.** Förflyttning i föredragen travfart ligger under den
  aeroba förmågan och kan hållas i timmar; den ger ingen tvingad vila av
  betydelse. Med målavstånden ovan tar färden under en minut per tick. Det
  som tröttar är det som går över den aeroba förmågan: flykten, rusningen i
  anfall och strid (0243), och färd som varar längre än uthålligheten.
- **Hur det löses.** Kvasistatiskt inom ticken: tröttheten som ticken bygger
  upp kräver en återhämtningstid, och den tiden är budgetens tvingade vila.
  Hinns den inte med bärs resten som `Fg` till nästa tick. Tidsskalan för
  återhämtning efter anaerobt arbete är minuter till en timme — konstanten
  behöver en källa.
- **Följd.** För ett djur som betar och strövar blir den tvingade vilan nära
  noll, och nästan all vila blir den fria vilan. Det är troligen riktigt:
  verkliga växtätare vilar mest för att smälta, idissla, hålla värmen och
  undgå rovdjur, inte för att de är trötta. Om matsmältningen ska kräva
  vila är en egen fråga.
- **Läsarna** blir budgetens tvingade vila och farten; nätverkets insignal
  står kvar.

### Målavstånden — *Mätt*

`runs/malavstand`, `f6-256` frö 1–3, månad 5–60, 43 000–79 000 djurtick per
frö, bitidentisk prob. Vinnare i behovstrappan, och avståndet till målet där
anspråket har ett:

```
anspråk          vinner      mål med avstånd        avstånd p50 (p10–p90)       hunger p50
flock            53–59 %     närmaste granne        2,9–4,2 celler (0–9)         0,01–0,04
termoreglering   20–21 %     — (gradient)                                         0,00–0,05
födosök          12–18 %     — (sektor)                                           0,47–0,64
nedkylning        7 %        — (gradient)                                         0,05–0,15
svält             1 %        — (sektor)                                           1,00
parning           0,1 %      partnern               3,2–3,3 celler (1,5–4,3)
jakt, flykt     < 0,05 %     bytet, hotet           0,6–1,8 celler
```

Tre saker följer:

1. **Hälften av tickarna har inget mål med avstånd.** Föda, svält och värme
   pekar ut en riktning — sektorn med mest föda eller den lokala
   temperaturgradienten — men inte hur långt. Ett avstånd måste härledas:
   för födan ur sektorperceptets fördelning (var i sektorn biomassan ligger),
   för värmen ur hur långt gradienten måste följas.
2. **De mål som har ett avstånd ligger nära**, 10–45 m. Med en gångfart på över
   en meter i sekunden (nedan) tar färden dit under en minut av tickens 876 (vid `dt = 0,02`; dygnet har
   1 440).
   Förflyttningen blir alltså en liten del av budgeten; bete och vila dominerar.
3. **Djuren är mätta för det mesta.** Medianhungern är 0,01–0,05 när flocken
   eller värmen vinner. Med budgeten blir resten av ticken vila för dem, vilket
   är vad verkliga djur gör.

### Målavståndet för föda och värme — *Mätt*

`runs/malavstand/probe_mal_foda_varme.py`, `f6-256` frö 1–3, månad 5–60,
bitidentisk prob. När föda, svält eller värme vinner tas cellerna inom
`ray_len_front` från djurets cell — samma grannskap som sektorperceptet, som
självt inte bär något avstånd: det är ett medelvärde per sektor med vikten
1/(1 + d).

```
föda (8 000–14 000 djurtick per frö)
egen cell, biomassa p50               0,01–0,02 kg   (75–84 % under 0,1 kg)
medel inom synvidden p50              0,11–0,26 kg
största cell inom synvidden p50       2,6–4,3 kg
förbättringsviktat avstånd p50        5,5–6,9 celler (p10–p90 5–10)

värme (12 000–21 000 djurtick per frö)
största höjning inom synvidden        p50 0,005–0,007 °C, p90 0,02, max 0,04 °C
```

**Födan.** Djuret som söker föda står på avbetad mark, och den bättre maten
ligger på 50–75 meters avstånd. Glest: medelcellen inom synvidden bär
1–3 g/m², mot landets 50. Med ätplatsmodellen vore intaget här nära noll —
samma slutsats som för betestiden: den lokala bristen finns, men den svepta
ytan döljer den i dag.

**Värmen är brus.** Temperaturskillnaden inom synvidden är några tusendelar av
en grad, eftersom höjdgradienten är 0,2 °C över hela världen (`docs/geologin-och-vattnet.md` §3).
Ändå vinner termoreglering och nedkylning tillsammans 27 % av tickarna, och
bäringen de ger är riktningen mot den varmaste cellen inom synvidden — i
praktiken slumpmässig. Anspråkens *styrka* följer av hur mycket djuret fryser,
men deras *riktning* bär ingen information i den här världen.

### Målet väljs av budgeten — *Förslag*

Tidsbudgeten ger ett mål utan en ny regel: djuret väljer den cell inom
synvidden där behovet täcks på kortast tid, färden medräknad.

```
föda    mål = argmin över cellerna c inom synvidden av
              d(c) / v_färd  +  behov / I(ρ_åtk(c))
        egen cell ger d = 0; blir den bäst stannar djuret och betar
värme   samma form med värmens värde: vinsten i termoreglering över den
        återstående ticken mot färdens tid och kostnad; vid tusendelar av en
        grad är vinsten noll och målet den egna cellen
```

Avståndet följer då av vad som finns inom synvidden, och värmeanspråken
slutar styra efter brus utan att någon regel stänger av dem. Uträkningen görs
över cellerna, inte sektorerna — omkring 170 celler per djur vid synvidd 7,
samma grannskap som sektorperceptet redan samlar. Det är dyrare än
sektoraggregatet men bara för djur där föda eller värme vinner, och kostnaden
mäts före bygget.

**Öppet:** om målet ska begränsas till den vinnande sektorn eller väljas fritt
inom synvidden; fritt är enklast och kan ge en annan riktning än anspråkets
bäring, vilket i så fall är budgetens korrigering av en grov sektor.

**Beslutat 25 september (användaren):** målet väljs **fritt inom
synvidden**, inte bara i den vinnande sektorn.

*Byggt för födan i 0374* (`Population._budget_mal`, läst av rörelsen i
`Agent`). När födosöket eller svälten vinner väljs målcellen som ovan, med
`behov` ur tarmen (`onskat_intag_kg`), Shipleys intagstakt och
`v_färd = 1,09 · M^0,222` m/s. Den egna cellen bäst: djuret står kvar och
betar där. Annars går det rakt till målcellen. Mätt djur står kvar.
Värmen, flocken och de andra anspråken rör sig som förut. Intaget
(svept yta, Hollings tak) byttes mot tuggan i 0424 ("Ätandet" nedan). *Mätt* (`oppen6-256`, frö 1–4, 400 tick, mot 0373):
förflyttningen per tick 7–32 m (37–45), medelbeståndet över tick 100–400
summerat 220 (166), födslar 187 (179), utvandrare 225–510 (519–711). Av
paren inom 50 m står 0,56 kvar efter tio tick i frö 2–4 (0,59): varje djur
väljer sin egen bästa cell inom synvidden, upp till 120 m bort.

**Vägen ska vara torr** (*Byggt* 0427, `Population._torr_vag`). En cell
kan bli mål, för födan och för värmen, bara om djuret når den utan att
vada djupare än sig självt. Vägen är siktlinjens kedja av celler
(`_sikt_kedja`): en cell nås när den själv och föräldern på ringen
innanför nås. Rörelsen har sedan 0219 stannat där vattnet blir djupare än
kroppen, men budgeten räknade färden längs en rak linje utan att se sjön.

*Mätt före* (`runs/takter/malvag.py`, frö 6, ett år, koden vid 0425):
- Av 5 607 tick där ett hungrigt djur (hungern över 0,8) hade ett mål att
  gå till låg vatten djupare än kroppen på linjen i 72 %.
- I de fallen stod djuret still i 99,6 %, mot 2,6 % när linjen var fri.
- Djuret nådde målcellen i 28 % av fallen, och fick i median 2 % av
  aptiten.
- Budgeten valde samma mål nästa tick. Djuret stod vid stranden och
  svalt.

*Efter*, samma frö: 622 sådana tick. Djuret når målcellen i alla, och
får i median hela aptiten.

*Mätt* (`oppen6`, ett år, frö 1–12, mot 0426):

| | 0426 | 0427 |
|---|---|---|
| medelbestånd (± medelfel) | 60,9 ± 3,6 | 78,7 ± 3,8 |
| slutbestånd | 59,1 ± 5,6 | 78,4 ± 6,1 |
| svältdöd, summa | 493 | 512 |
| svältdöd per djurår | 0,68 ± 0,07 | 0,55 ± 0,04 |
| skada i strid | 319 | 341 |

**Värmens mål** (*Byggt* 0426, `Population._budget_mal_varme`). När
termoregleringen eller nedkylningen vinner väljs målet fritt inom
synvidden. Målet är den cell där värmens vinst under resten av ticken
överstiger färdens kostnad mest:

```
G(c)      = min(P_gen, K · max(0, T_c − T_0)) · (dt − d(c) / v_färd)
P_gen     = max(0, K · (Tb_set − T_0) − P_basal)
E_färd(c) = cot(M) · M · d(c)
```

- `K` och `P_basal` är kroppens värmeledning och basalvärme, med samma
  uttryck som `Body.step`. De räknas på den våta massan; fostret och
  vapnet räknas inte med.
- Vinsten är den värme djuret slipper producera. Den är noll när
  basalvärmen redan täcker förlusten.
- Är ingen cell bättre än den egna står djuret kvar och betar där.
- Ett djur på 1 kg behöver omkring en grad på 50 m innan färden lönar sig.
  I `oppen6` skiljer temperaturen 0,2 °C över hela världen, och i
  frö 1 under en månad stod djuret kvar i alla 4 156 fall.

Före 0426 följde djuret den lokala gradienten, som här är brus
("Målavståndet för föda och värme").

*Mätt* (`oppen6`, ett år, frö 1–12, `betesmatt.py`, mot 0425):

| | 0425 | 0426 |
|---|---|---|
| svältdöd, summa (medel ± medelfel per frö) | 680 (56,7 ± 5,9) | 493 (41,1 ± 4,2) |
| skada i strid | 328 | 319 |
| slutbestånd, medel | 65,8 ± 4,7 | 59,1 ± 5,6 |
| intag per djur och tick, g | 1,35 | 1,50 |
| kamrat inom 10 m | 17,5 % | 19,8 % |

Svälten sjönk med 28 %. Varför djur som står kvar svälter mindre är inte
isolerat: de går mindre, och de står där betet räknas.

**Platsen i cellen** (*Byggt* 0418, användaren 5 december: djuren ska stå
där plantorna de betar står, och gå till en planta i cellen de går till,
inte till cellens mitt). Plantan har en plats i cellen sedan 0417
(`docs/vaxternas-livscykel.md` 2).
- **Målet är en planta.** Budgeten väljer målcellen som ovan, och djuret
  går till den planta i målcellen som har blad ovanför meristemrefugen och
  står närmast djuret. Förut gick det till cellens mitt.
- **Betet tar de närmaste plantorna först.** Tuggan delas som förut, men
  plantorna inom betesfönstret tas i avståndsordning från djuret i stället
  för i cellernas och slotarnas ordning (`bete_uttag_kernel`).
- **Det stående djuret står vid den sista plantan det betade.** Kursen
  vänds längs steget, och steget räknas in i bansträckan och
  nettoförflyttningen (`Agent._ga_till_betet`). Arbetet är redan betalt:
  rörelsekostnaden och betesytan läser födosökets bansträcka
  (`_bansträcka`). Uppmätt är steget 0,09 cellbredder i median och högst
  1,6, mot en betald bansträcka på 5,1 i median, och det har aldrig
  överskridit den.
- **Ett djur som har gått under ticken går inte till betet** (0423). Det
  betar de närmaste plantorna där rörelsen förde det och står kvar där. I
  0418 gick alla djur till betet, och närmaste plantan var ofta den djuret
  stod vid före steget. Efter en förflyttning drogs det tillbaka till exakt
  sin startpunkt i 69 % av fallen, utan kostnad. Det band djuren vid
  födan och dämpade flockens, sällskapets och värmens rörelse.

*Mätt* (`oppen6`, ett år, sex frön, `runs/takter/betesmatt.py`):

| | 0417 | 0418 | 0423 |
|---|---|---|---|
| svältdöd, summa | 394 | 142 | 273 |
| skada i strid | 142 | 190 | 189 |
| slutbestånd, medel | 81 | 87 | 80 |
| intag per djur och tick, g | 1,55 | 1,63 | 1,65 |
| rörelsens steg per djur och tick, cellbredder | 0,047 | 0,029 | 0,047 |
| tuggor i ett tomt betesfönster | 2,5 % | 0,04 % | 1,4 % |

Hälften av 0418:s minskning av svälten var bindningen vid plantan, som
0423 rättar. Det som står kvar, −31 %, kommer ur betesfönstret. Med 0417
stod djuret i cellens mitt, och i 2,5 % av tuggorna fanns inget ätbart
kvar i fönstret (0 g i varje sådan tugga). Det stående djuret flyttar nu
fönstret med födan.

### Tuggningen — *Beslutat* att den räknas, *Förslag* form

**Beslutat 25 september (användaren):** tuggningstiden räknas med. Formen är
Shipleys:

```
I = s / (t_bit + s / R_tugg)      t_bit = 0,015 min, R_tugg ∝ M^0,70
```

**Förankring.** Tackor på 61,9 kg på rörsvingel (PMC7366922, *Tall fescue
sward structure affects the grazing process of sheep*): högsta intagstakt
5,61 g torrsubstans/min vid tuggmassan 91,5 mg. Tiden per tugga blir 0,98 s,
alltså 0,0163 min — nästan exakt Shipleys `t_bit`. Löst för `R_tugg`:

```
R_tugg(62 kg) = s / (t_tugga − t_bit) = 91,5 mg / 0,0013 min ≈ 70 g/min
R_tugg(M)     = 70 · (M / 62)^0,70 g/min        2 kg: 6,3 g/min
```

Vid 2 kg och tuggor på 6–24 mg blir tuggningen 6–20 % av tiden per tugga.
**Förbehållet är stort:** `R_tugg` löses ur en liten skillnad mellan två tal,
och är tackornas bittid några procent längre än Shipleys medel blir
`R_tugg` flera gånger större. Kontrollen åt andra hållet håller däremot:
intagstakten 5,61 g/min skalad som M^0,71 ger 0,49 g/min vid 2 kg, och
ätplatsmodellen gav 0,50 g/min vid 200 g/m². Två oberoende vägar till samma
tal.

### Farterna — *Förslag*, med källor

**Förflyttning.** Heglund & Taylor 1988 (*J. Exp. Biol.* 138: 301–318),
treadmill på 16 arter från 30 g till 200 kg, ger för trav:

```
föredragen travfart          v = 1,09 · M^0,222   m/s   (2 kg: 1,27 m/s, 76 m/min)
övergång trav–galopp         v = 1,54 · M^0,216   m/s   (2 kg: 1,79 m/s)
```

Minsta, föredragna och högsta uthålliga fart skalar alla med ungefär M^0,2,
samma exponent som modellens `v_mass_exp = 0,2` — det är konstanten framför
som är fel med tre tiopotenser, eftersom `v_travel_ref` är ett dygnsmedel och
inte en fart. Förslaget är den föredragna travfarten som `v_färd`; gång är
långsammare men saknar en allometrisk ekvation i de källor som hittats.

**Bete.** Betesfarten bör inte vara en konstant. Djuret rör sig framåt i den
takt det betar av marken framför sig, så farten följer av intagstakten och
födans täthet:

```
v_bete = I / (ρ_B · b)
I      intagstakt, Imax ∝ M^0,71 (Shipley m.fl. 1994, Am. Nat. 143: 1055)
ρ_B    florans biomassa per ytenhet i cellen
b      betets bredd ur beteräckvidden
```

Glest bete ger snabbare strövfart, tätt bete långsammare — vilket betande
tackor visar: fler steg per minut när betet utarmas. Storleksordningen för ett
betande idisslare är 17–24 steg per minut, några meter i minuten (uppgift från
litteratursökningen; primärkällan inte verifierad). Abstraktet ger (hela artikeln är inte tillgänglig):

- tuggstorleken skalar som M^0,72 och bearbetningen i munnen som M^0,70;
- tiden att bita av ett tugg skalar **inte** med massan, i medel 0,015 min
  per tugg över arterna;
- Imax skalar som M^0,71, bekräftat mot 39 publicerade mätningar, och
  **sammanfaller med skalningen av det dagliga energibehovet**.

Koefficienten saknas. **Förslag till förankring:** eftersom intagstakten och
behovet skalar lika blir tiden ett djur behöver beta vid full takt för att
täcka dygnets behov nästan oberoende av storleken. Då kan Imax förankras i
modellens eget behov i stället för i ett tal ur en artikel vi inte kan läsa:

```
Imax(M) = dygnsbehov(M) / t_bete,typ
```

där `t_bete,typ` är den betestid per dygn som ett djur behöver vid rikligt
bete — en förankrad konstant med källa, i storleksordningen en tredjedel av
dygnet för betande däggdjur. Exponenten blir modellens M^0,75 mot Shipleys
M^0,71, en skillnad som vid 0,05–2 kg är under tio procent. *Ersatt samma dag av ätplatsmodellen nedan: betestiden räknas fram ur
behovet i stället för att förankras.*

### Betet som ätplatser — *Förslag*, användarens mekanism (25 september)

**Betestiden räknas fram ur hur mycket djuret måste äta för att bli mätt**,
inte ur en förankrad `t_bete,typ`. Förankringen ovan utgår.

**Så betar djuret.** Det äter det som är närmast först, och det är lättare att
ta ett steg framåt än att vända sig. Det tar alltså det som är direkt nåbart
framför sig, inom ungefär trettio graders vinkel, och kliver sedan fram.
Det är en ätplatsmodell (*feeding station*), samma idé som Spalinger & Hobbs
1992 (*Am. Nat.* 140: 325) bygger sina funktionella svar på.

```
ätplats         sektor framåt, vinkel θ ≈ 30°, radie r_n (huvudets räckvidd)
                A_plats = (θ/2) · r_n²
åtkomligt       ρ_åtk = den del av florans biomassa per yta som går att beta
                (samma avgränsning som betesrefugen i dag)
tugga           s = min(s_max, ρ_åtk · a_tugga)
                a_tugga = munnens bredd × tuggans räckvidd
tugga per plats n = ρ_åtk · A_plats / s
tid per plats   t_plats = n · (t_bit + s / R_tugg)       t_bit = 0,015 min (Shipley)
strövfart       v_bete = r_n / t_plats
betestid        t_bete = dygnsbehov / (s / (t_bit + s / R_tugg))
```

Två regimer faller ut utan att kodas. Vid **glest bete** begränsar födan
tuggan (`s = ρ_åtk · a_tugga`), antalet tuggor per plats blir oberoende av
tätheten, och strövfarten likaså; betestiden per dygn växer när betet glesnar.
Vid **tätt bete** begränsar munnen (`s = s_max`), djuret står längre på varje
plats och strövar långsammare. Det stämmer med tackorna som tar fler steg per
minut när betet utarmas.

**Länken som saknas.** Tuggans innehåll, betestiden och antalet tuggor är tre
okända mot en ekvation, dygnsbehovet. Geometrin ovan fyller länken i den glesa
regimen: tuggan är vad munnen når. Det kräver munnens bredd och huvudets
räckvidd, som är anatomi och skalar med kroppens längd, ungefär M^⅓; det
behöver en källa (framtändernas bredd hos betare, Illius & Gordon 1987,
*J. Anim. Ecol.* 56: 989, är kandidaten). I den täta regimen behövs `s_max`,
tuggans tak, som skalar som M^0,72 (Shipley) men saknar koefficient, och
tuggningstakten `R_tugg` ∝ M^0,70, likaså. Uppmätt tuggmassa för små
däggdjur har inte hittats i litteratursökningen.

**Munnen och räckvidden** är anatomi. Måtten, källorna och den svaga
förankringen av räckvidden står i `docs/djurens-anatomi.md` 2.

**Vad det ger vid 2 kg** (räknat, inte simulerat; florans massa är
torrsubstans, `docs/vaxternas-livscykel.md`):

```
b = 11 mm, r_n = 16 cm, tuggan = biomassan under munnen, b × b

                       ρ = 50 g/m² (modellen)   ρ = 200 g/m² (betesmark)
tugga                        6 mg                     24 mg
ätplats, θ = 30° totalt     68 cm², 56 tuggor, 50 s
intagstakt                   0,4 g/min                1,6 g/min
tid för 100 g                4 h                      1 h
strövfart                    0,19 m/min, oberoende av tätheten
```

Tuggan stämmer med Shipley: ett får på 60 kg tar i storleksordningen 100 mg,
och skalat som M^0,72 blir det 9 mg vid 2 kg. Två oberoende vägar ger samma
storleksordning.

### Räckvidden uppåt — *Förslag* (4 december)

Användaren (4 december): ett djur som når blad som kortare djur inte når
får en vinst, och då måste det finnas en kostnad. Plantorna har höjd i
meter sedan 0341–0344, men betet tar bladen oavsett höjd. Ett djur på 2 kg
betar i dag en meterhög planta ända upp i toppen. Florans sida, alltså var
bladen sitter och hur stor andel som nås, står i
`docs/vaxternas-livscykel.md` 10.1 steg 4.

**Det som saknas här är `z_r`, hur högt munnen når.** Det är anatomi
och står i `docs/djurens-anatomi.md` 3. Det saknar källa.

**Vad källorna säger om vinsten** (`refs/README.md` 13, alla lästa i
sammanfattningen):

- Cameron & du Toit 2007: i inhägnade träd skilde sig bladmassan per skott
  inte mellan höjderna, i öppna träd gjorde den det. Giraffen äter högt för
  att undvika de mindre betarna.
- Woolnough & du Toit 2001: högre upp i kronan sitter mer blad per skott,
  så de stora får större tuggor ovanför de små.
- du Toit 1990: i fält skiljer höjden bara giraffen från de mindre. Kudu,
  impala och steenbok överlappar, och våra djur på 0,2–4 kg liknar det
  överlappande fallet.

**Vinsten kräver att de korta äter underifrån.** Annars når den som står
högt bara samma blad som alla andra. Ätandet tar därför från de lägsta
kvarvarande bladen och uppåt, till `z_r`. Plantan behöver minnas hur högt
den är avbetad (10.1).

**Priset.** Räckvidden växer med massan, ungefär som M^0,35, och den vägen
är redan betald genom kroppens kostnader (`docs/metabolismen.md`). Den ger
storleken en vinst som saknas i dag, i en värld där massan driver mot
golvet (metabolismen 13). Att nå högre vid samma massa, med längre ben
eller hals, kostar något annat: se `docs/djurens-anatomi.md` 6.

**Beslutat 25 september (användaren):** andelen `f` av ätplatsens biomassa som
går att ta följer av betesrefugen, och **strövfarten är den som räkningen ger**
— den följer av rimligt underbyggda antaganden, och ingen regel för när djuret
kliver läggs till. Vinkeln sattes först till trettio grader åt vardera sidan
och sänktes sedan till **tio grader åt vardera sidan, ett uttryckligt
antagande** (användaren: "kanske är djuren lata"); inget realistiskt värde har
hittats.

**Vinkeln är ett ofarligt antagande.** Den avbetade ytan per tid är munnens yta
genom tiden per tugga, `b² / t_bit`, och beror inte på vinkeln. Vinkeln avgör
bara remsans form — smal och lång eller bred och kort — och därmed strövfarten:

```
kropp    ±10°          ±30°          avbetad yta per timme
0,5 kg   0,17 m/min    0,06 m/min    0,35 m²
1,2 kg   0,24 m/min    0,08 m/min    0,65 m²
2,0 kg   0,29 m/min    0,10 m/min    0,95 m²
```

Intaget påverkas alltså inte; det vinkeln ändrar är hur långt djuret hinner
ströva under betet, alltså var på banan det möter andra.

**Refugen finns redan** (`population.py`, `consume_food`): det ätbara i en
planta är `m − rot · (1 + flora_meristem_frac)`, med `flora_meristem_frac =
0,10`. Vid modellens rotandel omkring 0,63 blir `f ≈ 0,31`.

**Rättelse av ett räknefel samma dag.** Ett tidigare utkast påstod att
strövfarten blir `1/f` gånger högre med en andel `f`. Det gäller inte i den glesa
regimen: där är tuggan det som finns under munnen, `f · ρ · b²`, så `f` gör
tuggan mindre men ändrar inte antalet tuggor per ätplats, `A/b²`. `f` sänker
intagstakten, inte farten.

**Vad det ger** (räknat, inte simulerat; först med θ = 60° totalt, f = 0,31,
tuggan `b × b`; strövfarten med ±10° står ovan):

```
kropp    b        r_n      tuggor/plats   strövfart     intag vid 50 / 200 g/m²
0,5 kg   6,7 mm   10 cm       120         0,06 m/min      0,05 / 0,18 g/min
1,2 kg   9,2 mm   14 cm       114         0,08 m/min      0,09 / 0,35 g/min
2,0 kg   11 mm    16 cm       111         0,10 m/min      0,12 / 0,50 g/min
```

Tre saker följer:

1. **Tuggans yta `b²` skalar som M^0,72** — exakt Shipleys exponent för
   tuggans storlek. Munnens geometri och den uppmätta tuggan stämmer överens av
   sig själva.
2. **Strövfarten blir en tiondels meter i minuten** vid ±30° och knappt en
   tredjedels vid ±10°, oberoende av tätheten och av `f` — under de några
   meter i minuten som betande djur håller, eftersom djuret tar varje tugga
   inom räckhåll innan det kliver. Användaren har valt att använda den farten
   som den är.
3. **Betestiden blir en verklig begränsning.** Vid modellens täthet (50 g/m²)
   behöver ett djur på 2 kg omkring sju timmar för 50 g, alltså halva
   ticken; på avbetad mark räcker ticken inte. I dag döljs det av den svepta
   ytan på omkring 700 m² per tick. **Hypotes, inte mätt:** här finns den
   lokala bristen som 0248 inte hittade — födan var aldrig knapp där djuren
   stred, eftersom varje djur nådde sju cellers bete per tick.

**Öppet:**
- om tuggningstiden (`s / R_tugg`) tas med i första steget eller om bara
  bittiden räknas;
- hur ätplatserna läggs på tickens betesdelsträcka: modellen ser inte
  enskilda steg, så det är antalet platser och strövfarten som räknas, inte
  varje kliv.

Källor: [Heglund & Taylor 1988](https://journals.biologists.com/jeb/article/138/1/301/5532/Speed-Stride-Frequency-and-Energy-Cost-Per-Stride),
[Shipley m.fl. 1994](https://www.journals.uchicago.edu/doi/abs/10.1086/285648),
[Fortin 2006 om växtavstånd och intagstakt](https://esajournals.onlinelibrary.wiley.com/doi/10.1890/0012-9658(2006)87%5B1861:TAOPST%5D2.0.CO;2).

### Sömnen och återhämtningen — källor

**Beslutat 26 september (användaren):** djur sover; de betar inte alla
dygnets timmar. Sömnen blir en egen del av budgeten, före allt annat.

**Sömnen.** Anpassad här till msleep-datasetet (83 arter, sammanställt ur
Allison & Cicchetti 1976 och Savage & West 2007), de 32 växtätarna:

```
sömn = 9,47 · M^−0,159 timmar per dygn        r = −0,88, n = 32
       0,5 kg: 10,6 h    1,2 kg: 9,2 h    2 kg: 8,5 h
```

Siegel 2005 (*Nature* 437: 1264): växtätare sover minst av däggdjuren, och
det är bland växtätarna som sömnen minskar med kroppens storlek; mer föda
att hinna äta lämnar mindre tid att sova. Exempel ur datan: kanin 2,5 kg,
8,4 h; marsvin 0,7 kg, 9,4 h. **Förbehåll:** värdena är mestadels mätta i
fångenskap, och vilda djur kan sova mindre. Sedan 0250 är ticken ett dygn,
så sömnen är en andel av ticken direkt, 35 % vid 2 kg.

**Återhämtningen.** Den förhöjda syreförbrukningen efter hårt arbete har en
snabb fas och en långsam: hos råtta 0–1 h respektive 1–24 h, och hos öring
halveringstiderna 0,23 h och 2,1 h. Trötthet i tickens skala är den snabba
fasen: halveringstid i storleksordningen en kvart till en timme. Källan är
svagare än för sömnen — ingen allometrisk ekvation, och en av två arter är
en fisk.

Tidsbudgeten ändrar steg 3 i ordningen nedan: betet längs banan byggs som
betesdelsträckor i budgeten, inte som dagens kapsel utlagd längs den
riktade sträckan.

**Ordning, en ändring per commit:**

1. parning ur närmaste avstånd längs banan: den enklaste händelsen, med ett
   mått som redan finns (parningar per 1 000 redo-tick);
2. predationen längs banan;
3. tidsbudgeten: bete i strövfart och förflyttning utan bete, med betet
   längs betesdelsträckorna;
4. striden där banorna möts.

Var och en är en dynamikändring med fem frön mot föregående. Före steg 1
mäts kostnaden för mötessökningen i `f6-256` vid boomens täthet.

**Ny ordning efter beslutet 25 september:** tidsbudgeten först (med
tröttheten på ticknivå), sedan parning, predation och strid längs banans
delsträckor. Betet ligger redan på betesdelsträckorna när budgeten finns.

### Budgeten i skugga — *Mätt* (0252)

`runs/p252`, fem frön, 150 månader, bitidentisk. Med tuggan som biomassan
under munnen i en jämn matta (ρ · b²) kan faunan inte äta: den åtkomliga
biomassan i egen cell är 6–8 g/m² de första 20 månaderna och sedan nära noll,
tuggan under 0,5 mg, intagstakten 0,02–0,03 g/min, och betet ryms inte i den
vakna tiden i 89–100 % av djurtickarna, inte heller vid bästa målet. Aptiten
är dessutom för stor, 250–350 g per dygn för djur på omkring en kilo.

~~**Ätplatsmodellen måste räkna mot plantorna.**~~ *Återkallat 28 november,
se nästa avsnitt.* Slutsatsen i 0252 var att födan sitter i kompakta plantor,
så att munnen fyller varje tugga vid en planta (Shipleys koncentrerade föda).

### Plantgeometrin vid munnen — *Mätt* (28 november)

`runs/atplats-geometri/probe.py`, `f6-256` frö 1, tick 0, levande plantor med
massa (242 054 st). Ingen stegning.

```
per planta        massa p50 1,30 kg   åtkomlig 0,56 kg   bladarea 46 m² (p10–p90 22–85)
per bebodd cell   plantor p50 5       bladareaindex Λ 2,35 (p10 1,0, p90 3,5)
                  total 61 g/m²       åtkomlig 27 g/m² (p10–p90 12–41), massviktad 31
andel bebodda celler med Λ > 1        90 %
```

**Kronorna täcker cellen.** En planta bär i medel bladarea motsvarande halva
cellen, och i nio celler av tio överlappar kronorna. Florans egen ljusmodell
lägger dessutom bladarean över hela cellen (Beer–Lambert i Λ, avsnitt 3.6 i
`docs/vaxternas-livscykel.md`). Att läsa plantan som en kompakt tuva skulle ge
faunan en annan växt än floran räknar med. För att munnen ska fyllas vid en
planta (`s_max` ≈ 9 mg vid 2 kg) måste den åtkomliga massan ligga på minst
75 g/m² inom kronan. Med 0,56 kg åtkomligt ryms det på högst 7,5 m², ett
bladareaindex på omkring sex inom kronan, mot ljusmodellens spridning över
cellen. **Mattan är alltså rätt modell vid den här tätheten, räknad mot
cellens åtkomliga massa per yta.** Geometrin ägs av floran, och faunan läser
den.

**Felet i 0252 var aptiten och var djuren står, inte mattan.** Med aptiten
250–350 g per dygn och orört bete (31 g/m², tugga 2,3 mg vid 1 kg) skulle
betet ta 28–40 timmar. Med ett behov i storleksordningen 3–5 % av
kroppsvikten (nedan) tar det 3–6 timmar.

### Ätandet — *Byggt* 0424 utom vilan, *Förslag* (28 november)

Ätandet som helhet: hur stor tuggan blir, hur lång tid den tar, hur mycket
djuret vill ha och hur länge det betar. Allt räknas ur storheter med källa.
Ingen ny konstant läggs till utöver tarmens fyllnad (`docs/metabolismen.md`
§3). Det ersätter `consume_food`:s svepta kapsel och Hollings tak.

```
vaken tid      T_vaken = dygnet − sömn(M)               sömn = 9,47 · M^−0,159 h
tugga          s = min(s_max(M), ρ_åtk · b²)            b = 8,6 · M^0,36 mm
tid per tugga  t_t = t_bit + s / R_tugg                 t_bit = 0,015 min
                                                        R_tugg = 70 · (M/62)^0,70 g/min
intagstakt     I = s / t_t
behov          Q = aptiten ur tarmen (docs/metabolismen.md §3)
betestid       t_bete = min(T_vaken − t_färd, Q / I)
fri vila       det som blir över
```

`ρ_åtk` är cellens åtkomliga biomassa per m², alltså `store.flora_cell_mass`
genom cellarean. Det är samma storhet som refugen redan avgränsar.
Uttaget fördelas på plantorna i cellen som i dag.

**Regimerna faller ut.** Munnen fylls (`s = s_max`) först vid omkring
75 g/m² åtkomligt hos ett djur på 2 kg. Modellens orörda mark har 12–41, så
världen ligger i den glesa regimen, där intaget är proportionellt mot
tätheten. Det gör att `s_max`:s svaga förankring knappt spelar roll i dag. Den
täthetsberoende regleringen kommer ur att betestiden på avbetad mark blir
längre än den vakna tiden. Djuret måste då flytta, och målet väljs av
budgeten (ovan).

**Vad det ger vid 1 kg** (räknat, inte simulerat; b = 8,6 mm, R_tugg = 3,9
g/min, vaken 14,5 h):

```
                         ρ_åtk     tugga     intag     betestid för 30–50 g
orört, start             31 g/m²   2,3 mg    8,8 g/h   3,4–5,7 h
egen cell, p252 mån 0–20  7 g/m²   0,5 mg    2,0 g/h   15–25 h  -> ryms inte, flytt
```

**Tuggningen** är 4 % av tiden per tugga vid 2,3 mg. Formen kan därför tas
med som den beslutades utan att den bär utfallet.

**Uttömningen inom ticken** räknas inte i första steget. Ett djur som tar
40 g ur en cell med 2,7 kg åtkomligt sänker tätheten 1,5 %. Det är flera djur
i samma cell som tömmer den, och de betar i tur och ordning som i dag.
Approximationen gäller så länge behovet är litet mot cellens åtkomliga massa.

**Strövfarten** följer av ätplatsen (±10°, beslutat) som förut, men ytan
som betas av per tid är `b² / t_t` oavsett vinkel.

**Byggt i 0424** (`Agent._perform_feeding`,
`Population._consume_flora_from_store`):
- Uttaget av växtmassa under ticken är högst `I(M, ρ_åtk) · t_bete`.
- `ρ_åtk` är bladen ovanför meristemrefugen i den cell djuret står i, per
  m², läst färskt vid varje tugga. Det är samma täthet som budgeten väljer
  målet med.
- `M` är den magra våta massan.
- `t_bete` är ticken minus tiden att gå tickens sträcka i färdfart.
- Aptiten ur tarmen är oförändrad.
- `graze_take_frac`, `graze_handle_h`, `graze_reach_k` och `_svept_yta`
  utgick.
- `forage_path_rate` står kvar, eftersom rörelsearbetet läser den genom
  `_bansträcka`. Det är strövfartens plats, en egen ändring.
- Vilan, alltså att djuret slutar beta när behovet är täckt, och den fria
  tiden är inte byggda. Ticken är en timme, och aptiten är tickens.

*Mätt* (`oppen6`, ett år, sex frön, `runs/takter/betesmatt.py`, mot 0423):

| | 0423 | 0424 |
|---|---|---|
| svältdöd, summa | 273 | 343 |
| skada i strid | 189 | 153 |
| slutbestånd, medel | 80 | 66 |
| intag per djur och tick, g | 1,65 | 1,51 |
| tuggor där taket binder | 3,5 % | 28 % |
| tuggor under halva aptiten | 4,1 % | 20 % |

`ρ_åtk` i djurets cell vid tuggan är 30–40 g/m² i median och 1,6–14 g/m² i
den tionde percentilen.

Intaget följer nu tätheten där djuret står (frö 1, ett kvartal, intaget
genom aptiten, 0423 → 0424):

| anspråk och budget | 0423 | 0424 |
|---|---|---|
| står och betar (budgeten) | 0,98 | 0,78 |
| går till målet (budgeten) | 0,94 | 0,47 |
| flock | 0,82 | 0,21 |
| sällskap | 0,92 | 0,27 |
| värme | 0,96 | 0,24 |

- Med den svepta ytan fick ett djur nästan hela sin aptit var det än stod,
  också på avbetad mark.
- Nu betar djur som flockas, söker sällskap eller värme där gruppen står,
  och där är betet ofta uppätet.
- Hungern låter födosöket vinna, och budgeten flyttar djuret, som
  avsnittet ovan förutsåg. Det kostar svält.
- Att flocken flyttar till nytt bete som grupp finns inte i modellen. Det
  är en öppen fråga (`TODO.md`).

### Byggplan — *Förslag*, omritad 28 november

Den första byggplanen (godkänd 26 september) föll vid sin första mätning
(0252), och dess nummer 0253–0257 gick till städpatchar efter Ultrareview. Det
som gäller nu:

**Mätramen — Beslutat 28 november (användaren):** transienten accepteras.
Faunan sätts inte in vid florans jämvikt. Användaren frågade om en kort väntan
skulle låta floran "komma igång". Mätningen
(`runs/flora-start`, `f6-256-utan-fauna` med dygnstick, 36 månader) visar att
floran saknar en sådan fas. 23 % av de sådda plantorna svälter vid första
ticken. Därefter faller massan jämnt, 313 000 → 262 000 kg på 10 månader och
214 000 på 36, eftersom åldersdöden (80–180 per halvmånad) är större än
etableringen (10–70). Medianplantan krymper 1,30 → 0,83 kg. En väntan ger
faunan mindre föda i samma transient. **Förslag:** faunan sätts in vid start
som i dag, och då behöver ingen ny baslinje köras. Transienten rättas på
florans sida, med sådd mot lokal bärförmåga (`docs/vaxternas-livscykel.md`
§10).

Varje dynamikändring körs med fem frön i `f6-256`, 150 månader, mot
föregående patch. Instrumentpatcharna är bitidentiska. Baslinjen för 0258
var `runs/p250`.

0. ~~**0258 — uppehållstiden ur Müller m.fl. 2013.**~~ Klart: inom bruset,
   se KRONIKA.
1. ~~**0259 — instrument: aptiten ur tarmen i skuggan.**~~ Klart: tarmen binder
   alltid, aptiten 2,6–3,6 % av kroppen per dygn, och betet ryms vid målet. Se KRONIKA. Budgeten i skugga
   räknar behovet som tarmens genomflöde i stället för `onskat_intag_kg`.
   Mäts mot p252: andelen djurtick där betet ryms i den vakna tiden, i egen
   cell och vid bästa målet.
2. ~~**Aptiten ur tarmen**~~, byggd som 0263 efter bladen (0260–0262 i floran).
   Resten av planen numreras om från 0264. *Prövad och tillbakadragen 28 november: faunan
   svälter på en månad, eftersom födan (aD 0,24–0,38) är för dålig för en tarm av
   verklig storlek. Blockerad, liksom 0261–0262, tills urvalet har en mekanism;
   se KRONIKA.* Dynamik. Tarmens genomflöde blir taket på
   intaget och ersätter `eat_rate · dt` (F2). Betet är i övrigt oförändrat.
   Mäts: intag per kg kropp och dygn (mål 3–6 %), boom och krasch.
3. **0261 — aptitens energitäthet.** Dynamik. Reservens utrymme och
   förbrukningen räknas i sina egna tätheter i stället för `E_labile`
   (fälla 9).
4. **0262 — sömnen och betet ur tuggan.** Dynamik, enligt ätandet ovan.
   *Sömnen byggd i 0391–0393, betet ur tuggan i 0424; `forage_path_rate`
   står kvar för rörelsearbetet.*
   **Utgår:** `forage_path_rate`, `graze_take_frac`, `graze_handle_h`,
   `_svept_yta`. Mäts: andel tick där ticken inte räcker, florans biomassa,
   strid och förtur vid betet (förutsägelse: födan blir lokalt knapp, och 0248
   omprövas).
5. **0263 — målet och färden**, som förut: målet väljs fritt inom synvidden,
   `v_färd = 1,09 · M^0,222` m/s. **Utgår:** `v_travel_ref`,
   `v_ref_mass_kg`.
6. **0264 — målets minne.**
7. **0265 — tröttheten i tickens skala.**
8. **0266 och framåt — händelserna längs banan:** parning, predation och
   strid, var för sig.

**Instrumentpatchar emellan** får nummer i ordning när de behövs. Numren ovan
flyttas om en rättelse kommer emellan.

**Kvar att avgöra längs vägen:** tarmens fyllnad (`docs/metabolismen.md` §3),
räckviddens svaga förankring, och om matsmältningen ska kräva vila.


---

## 11. Flockningen — *Byggt*

`Agent._flock_anspravk`, ett anspråk på nivå 6 som blandar Reynolds tre regler
till en bäring (`styrning.blanda`). Avståndet är normerat mot synvidden;
`soc_bias = 2·sociability − 1`, tecknet vänder bäringen.

```
avstånd < en bållängd      separation     bort från närmaste, oavsett sociability
                                          (0381; före: REP_ZONE 0,35 av synvidden)
annars                     kohesion       mot artfrändefältets tyngdpunkt,
                                          vikt |soc_bias| · (d−0,35)/0,65
                           alignment      mot medlemsviktad medelkurs,
                                          vikt |soc_bias| · 4w(1−w)
```

Tyngdpunkten och alignmenten gäller bara för `sociability > 0,5`. Under 0,5
blir kohesionstermen i stället undvikande av den närmaste artfränden, med
samma avståndsvikt. Kohesionen läser det täta fältet — man dras mot
främlingar — medan alignmenten viktas med affiniteten — man följer sina egna.
Utan sektorfält faller alignmenten tillbaka på den närmastes kurs, sedd eller
ihågkommen.

### Mätt

- **0104:** lokal kursordning 0,494 mot en blandad kontroll 0,407 vid
  sällskaplighet 0,9 (kvot 1,21), ingen effekt vid 0,1.
- **0233**, samma scenario i tre versioner: klustringen mot slumpfördelning
  1,6× (p219), 2,0× (p224), 3,7× (baslinjen); andel med någon inom synhåll
  8,5× slumpens i baslinjen.

### Mätt 4 december, den öppna regionen

`oppen6-256` efter 0371, frö 1–2, 400 tick. Vinnare i behovstrappan:

```
                 frö 1     frö 2     varav med en artfrände i sikte
födosök          46,7 %    30,4 %    15 / 29 %
termoreglering   27,9      26,9      15 / 32
flock            14,0      33,2      89 / 97
nedkylning       10,6       8,9      27 / 45
```

En artfrände syns i 27 respektive 54 % av besluten, då i median 43–56 m
bort. Närmaste artfrände står i median 100–200 m bort, utom synvidden
(70–120 m). Ett möte inom 30 m varar en tick i median. I `f6-256` vann
flocken 53–59 %. Tre orsaker: flocken förlorar mot födosöket och värmen
även med en kamrat i sikte, och två djur som följer var sin bästa sektor
glider isär; den som tappat kontakten har inget minne av var flocken var;
invandrarna kommer ensamma (`docs/varldens-skala.md` 5.3).

### Flocken som ram och flockens minne — *Beslutat* 4 december

Användarens beslut: flockningen ska vara påtaglig, eftersom betande djur
sällan är solitärer utan håller ihop i par eller flockar.

- **(A) Socialt födosök.** När födosöket, svälten eller värmen vinner
  läser deras riktning flocken: kohesion och alignment mot de egna med
  vikt efter `sociability`, inom beteendet. Valet mellan anspråken är
  fortfarande hårt (beslut 5 i §14). Flykten går före som i dag.
- **(B) Flockens minne.** Affiniteten per kamrat-id kompletteras med var
  kamraten senast sågs och vart den gick. Den som inte ser någon av de sina
  söker sig dit, och minnet bleknar som affiniteten.

*(B) byggt i 0373* (`Agent._flock_minne`, `Population._acquire_neighbours`):
`_flock_sett` håller id → (x, y, kurs) där kamraten senast sågs, med samma
livslängd som affiniteten. Ser ett sällskapligt djur (`sociability > 0,5`)
ingen artfrände går det mot platsen för den kamrat det har starkast
affinitet till, med kohesionens vikt gånger affiniteten. Ligger platsen
inom synvidden utan att någon syns där stryks den, och nästa kamrat prövas.
Platsen räknas inte framåt längs kamratens kurs. *Mätt* (`oppen6-256`,
frö 1–4, mot 0372): av paren inom 50 m står 0,60 kvar efter tio tick (0,54);
flocken vinner 20–44 % av besluten, varav 13–21 % ur minnet; födslarna 179
(173) och medelbeståndet över tick 100–400 summerat 166 (163). Effekten är
liten och inom frönas spridning.

*(A) Falsifierat 4 december i den här formen* (bäringen för födosök,
svält, nedkylning och termoreglering blandad med flockens termer, behovets
styrka som vikt). Utan minnet, mot 0372: sammanhållningen oförändrad och
födslarna 173 → 116 (frö 1–4). Ovanpå minnet, mot 0373: par kvar inom
50 m efter tio tick 0,60 → 0,52 och födslarna 179 → 164. Ett djur som
väger in flocken medan det söker föda får sämre föda utan att hålla
ihop bättre. Det som håller en betande flock samman är att den står
stilla medan den betar (användaren 4 december), och det är tidsbudgeten
(§10b), inte en blandning av kurser.

**Förbehåll:** i `oppen6` finns inga rovdjur, så flocken lönar sig i
modellen nästan bara för parningen, och `sociability` är låst på 0,8 i
scenarierna. Mekanismerna avgör hur ett sällskapligt djur håller ihop med
de sina, inte hur sällskapliga djuren blir.

### Sällskapsbehovet — *Mätt* 4 december, inte infört

Användaren 4 december: djur utan flock, till exempel invandrarna, borde
dras till de flockar de möter. *Mätt* (`oppen6-256` frö 2–3, 300 tick, koden
vid 0379): bland beslut med en artfrände i sikte vinner flocken i 62–65 %
för djur utan kamrat (affinitet under 0,5) mot 79–83 % för djur med, och
när den förlorar har den styrkan 0,27–0,28 mot 0,42–0,52. Främlingar får
ingen alignment, och kohesionen är svag på nära håll.

Källorna stöder ett behov (`refs/README.md` 15). Sällskap beter sig som en
homeostas av samma slag som hunger: ett underskott mot det väntade driver
beteendet tillbaka (Matthews & Tye 2019, figur 1). Gnagare som isolerats
2–48 timmar ägnar mer tid åt socialt beteende (s. 6), och 24 timmars
isolering ändrar de dopaminneuroner som bär tillståndet (Matthews m.fl.
2016, figur 1). Hos får är isolering en starkare stressor än hantering.

*Prövat:* behovet följer underskottet `1 − affiniteten till den närmaste
synliga artfränden` med tidskonstanten ett dygn och lyfter kohesionens
avståndsvikt, `w + B·(1 − w)`. Patchen finns i
`patches/provat-sallskapsbehovet-2026-12-04.diff`. Utfall (krönikan, raden efter
0379):

```
oppen6-256, frö 1–4 summerat, 400 tick     0379   +behov   zon 0,05   zon 0,05 + behov
födslar                                     116     104      163        137
medelbestånd tick 100–400 (summa)           185     160      201        178
par kvar inom 50 m efter 10 tick (medel)   0,47    0,41     0,54       0,57
par inom 50 m i medel (summa)               103      80      112        102
oppen6 frö 1: födslar                        18      53       38         17
```

Behovet ger ingen förbättring, varken med dagens separationszon eller med
en krympt. Styrkan när flocken förlorar är oförändrad 0,29, eftersom
hälften av förlusterna sker **inne i separationszonen** (Nd < 0,35, frö 2),
där bara separationen verkar. Zonen är 0,35 av synvidden, alltså 25–42 m
vid synvidden 70–120 m, och har ingen källa. Krympt till 0,05 (3,5–6 m)
stiger födslarna 116 → 163 och sammanhållningen 0,47 → 0,54. Det är zonen
som binder, och behovet prövas om när den följer kroppen.

### Flockningen ur beteenden — *Beslutat* (4 december), steg a *Byggt* (0381)

Användaren 4 december: flockningens parametrar är fel satta, och boidsdelen
hör inte hemma i en modell som ska vara mer än boids. Flockbeteendet byggs om
från grunden som en beteendedriven algoritm.

**Varför.** Kärnan ovan är Reynolds tre krafter, viktade med andelar av
synvidden. Separationszonen är 0,35 av synvidden, 25–42 m för djur på
0,4 kg, och har ingen källa. Hälften av flockens förlorade beslut sker
innanför den, och den maskerade sällskapsbehovet (avsnittet ovan). Det vi
har byggt sedan dess bär inte på boids och står kvar: affiniteten i tid
(0379), flockens minne (0373), kontaktropet (0376), siktlinjen och
spaningen (0375), häckningsfasens synkronisering.

**Principen.** Flocken är ett utfall av två slags beslut som varje djur
fattar: vad det gör (beta, vila, förflytta sig) och vilka det håller sig
till. Inga krafter mot tyngdpunkter, ingen medelkurs och inga avstånd som
andelar av synvidden.

1. **Kontakten ur perceptionen.** Ett djur har kontakt med en kamrat när
   det ser den genom siktlinjen eller hör den. Kontaktavståndet blir så
   långt som landskapet tillåter: långt på öppen mark, nära i ängen
   (användaren 4 december, §4). Det finns ingen konstant för det. Den som
   tappat kontakten med alla kamrater söker dem, med minnet och ropet.

2. **Sällskapsbehovet riktat mot kamraterna.** Sällskap är ett
   homeostatiskt behov (Matthews & Tye 2019, figur 1). Underskottet räknas
   mot de kamrater djuret har kontakt med, viktat med affiniteten. En
   främling mättar lite, så det ensamma djuret dras till gruppen det möter,
   och affiniteten växer medan det stannar. Behovet konkurrerar i
   behovstrappan som hungern och kylan. Verkan finns inom ett dygn:
   gnagare som isolerats 2–48 timmar söker mer sällskap (s. 6). Den
   prövade patchen (`patches/provat-sallskapsbehovet-2026-12-04.diff`) räknade
   underskottet mot den närmaste och verkade genom kohesionen. Här är målet
   kamraterna, och verkan är ett eget anspråk.

3. **Individavståndet ur betet.** Får sprider ut sig medan de betar för att
   öka betesytan per individ, och packar ihop vid uppbrott och fara
   (Ginelli m.fl. 2015, sammanfattningen). Det minsta avståndet är alltså
   det där grannens bete minskar det egna intaget. Det följer av räckvidden,
   steget och hur mycket som växer där: tätt i frodig växtlighet, glest i
   mager. Som kontroll: mellan närmaste grannar hos betande får 1,7–8,6 m
   beroende på ras (Arnold & Dudzinski 1978, andrahandsuppgift), alltså en
   till sju kroppslängder. För modellens djur på 0,4 kg, med bålen omkring
   16 cm, motsvarar det 0,3–2 m. *Förbehåll:* betet räknas i dag per cell
   på 10 m, så ett avstånd under cellen kräver ätplatser inom cellen (§10b,
   *Betet som ätplatser*). Tills dess är separationen bara en
   kollisionsgräns i kroppens skala, en kroppslängd. Det är geometri och
   inte en kalibrerad konstant.

4. **Att göra som kamraterna gör.** Detta ersätter alignment.
   Synkroniseringen gäller aktiviteten, inte kursen.
   - Hos får ökar sannolikheten att bli aktiv med antalet aktiva och
     minskar med antalet inaktiva, och omvänt för att bli inaktiv
     (Gautrais m.fl. 2007, sammanfattningen).
   - När en bryter upp följer de andra med takten
     `μ(D, S) = α · D^β / S^γ`, där D är antalet som gått och S antalet som
     står kvar. Med α = 0,19 s⁻¹, β = 1,16 och γ = 0,6 (Pillot m.fl. 2011,
     ekvation 1 och figur 3G, får i grupper om 2–8). De som gått drar, och
     de som står kvar håller tillbaka.
   - I modellen byter djuret aktivitet i tidsbudgeten (§10b) med en takt som
     beror på vad kamraterna i kontakt gör. D och S viktas med affiniteten;
     det är vårt tillägg och inte källans.
   - Den som följer går mot den den följer, inte efter en medelkurs.
   - Takten är i sekunder, så inom en timtick är följandet i praktiken
     omedelbart. I händelsekalendern (`docs/varldens-skala.md` 2.3) blir ett
     uppbrott en händelse som kamraterna reagerar på.

5. **Vem som bryter upp.** I ett par som tjänar på att beta tillsammans
   synkroniseras beteendet, och en av dem blir ledare utan att ha några
   särskilda egenskaper; rollen följer de energiska reserverna (Rands m.fl.
   2003, återgivet i Rands m.fl. 2008). Hos slättzebror är de som leder
   hondjur med tillfälligt höga energibehov (Fischhoff m.fl. 2007, återgivet
   i Rands 2008). Majoritetsbeslut kostar gruppen mindre än att en individ
   bestämmer (Conradt & Roper 2003). I modellen kommer uppbrottet ur det
   egna behovet genom tidsbudgeten, så den hungrigaste eller den som fryser
   mest bryter upp först. Följandet i punkt 4 ger en majoritetsliknande
   dynamik av sig själv, eftersom de som står kvar håller tillbaka. Rangen
   kan väga in senare.

6. **Senare:** rovdjuren, packningen vid fara (Ginelli 2015) och den
   själviska flocken (Hamilton 1971).

**Det som tas bort**, när ersättningen är mätt (regeln i CLAUDE.md):
separationen, kohesionen och alignmenten i `_flock_anspravk`, `REP_ZONE`,
`avstandsvikt`, `alignment_vikt` och kohesionen mot tyngdpunkten i
sektorperceptet (`_soc_sectors`).

**Byggordning**, en patch i taget med mätning på fyra frön:

| steg | vad | när |
|---|---|---|
| a | separationen som kollisionsgräns, en bållängd — *byggt, 0381* | vid dygnstick |
| b | kontakten och sällskapsbehovet som anspråk, med kohesionen kvar så länge — *byggt, 0382* | vid dygnstick |
| c | aktiviteten synkroniseras och uppbrotten följs (4–5) — *uppbrotten byggda, 0425*; vilans och betets synkronisering inte | med timticken |
| d | individavståndet ur betet (3) | med ätplatserna |
| e | boidskrafterna bort | när a–c är mätta |

*Steg a mätt (0381)* (`oppen6-256` frö 1–4, 400 tick, mot 0380):
separationszonen är bålens längd (`phenotype.balens_langd_m`, 16 cm vid
0,4 kg) delad med synvidden. Par kvar inom 50 m efter tio tick 0,31 →
0,54, avståndet till en sedd artfrände i median 19–33 → 10–18 m,
artfrände i sikte 13 → 15 %, födslarna 85 → 87 och medelbeståndet
oförändrat. Kohesionens och alignmentens avståndsvikter räknas nu från
kollisionsgränsen; de tas bort i steg e.

*Steg b byggt (0382).* Kontakten är summan av affiniteten till dem djuret
såg i sin synrunda (`Population._acquire_neighbours`, `_sallskap`) och till
den det senast hörde ropa (`_hort` bär nu ropets id), högst ett.
Underskottet `1 − kontakten` drar behovet med tidskonstanten
`AgentParams.sallskapsbehov_tau_dygn` = 1 dygn (storleksordning, svag
källa). Anspråket `sällskap` (`Agent._sallskap_anspravk`, nivå vardag) har
styrkan `behovet · soc_bias` och siktar mot de sedda viktade med
affiniteten, annars mot den hörda, annars mot flockens minne; inom en
bållängd från målet tystnar det. *Mätt* (frö 1–4 mot 0381, tick 100–400
utom kontaktmåtten, `kontakt.py`):

```
oppen6-256, 400 tick                frö 1      frö 2      frö 3      frö 4
medelbestånd tick 100–400           21 → 21    59 → 71    48 → 50    38 → 55
födslar                              5 → 0     28 → 50    25 → 45    29 → 30
närmaste granne p50 (tick 100–300) 186 → 179   90 → 70    97 → 79   135 → 96 m
kamrat inom 10 m                   .03 → .01  .10 → .13  .09 → .09  .05 → .06
par inom 10 m varar, medel          25 → 3     20 → 16    14 → 11    10 → 14 tick
par kvar inom 50 m efter 10 tick   .56 → .20  .54 → .52  .48 → .40  .59 → .43

oppen6, 400 tick                    frö 1      frö 2      frö 3      frö 4
medelbestånd tick 100–400           31 → 12    41 → 65    25 → 47    27 → 28
födslar                             37 → 0     29 → 73     9 → 38     8 → 7
```

Summerat i `oppen6-256`: födslarna 87 → 125, medelbeståndet 166 → 196,
närmaste granne närmare i alla fyra frön; i `oppen6` födslarna 83 → 118 men
frö 1 dör ut (0 födslar, 4 djur kvar). Andelen med en kamrat inom 10 m
ändras knappt (7 → 7 %), och par inom 50 m håller ihop sämre (0,54 →
0,39). Behovet är nästan alltid fullt: median 1,0, över 0,5 i 80–93 % av
besluten, eftersom affiniteten sällan når högt när djuren ser varandra
under 10 m och tar ett steg på 6–22 m per dygn. Sällskapet vinner 10–21 %
av besluten. Kontakten är alltså behovets gräns vid dygnstick;
synkroniseringen och uppbrotten (steg c) behöver timticken.

*Steg c, uppbrotten, byggt (0425)* (`Population._folj_uppbrotten`, efter
budgetens mål och före rörelsen):
- **Uppbrottet.** Ett djur som budgeten skickar till en annan cell bryter
  upp, alltså ur det egna behovet (punkt 5).
- **Vem som kan följa.** Ett vaket, sällskapligt djur som inte själv bryter
  upp och vars vinnande anspråk är vardagens: födosök där det står,
  termoreglering, flock, sällskap eller inget.
- **Kontakten.** Kamraten står inom djurets synvidd och siktlinjen är
  öppen just nu, med samma prov som synrundan. Kamrater är de djuret har
  affinitet till; en främling följs inte.
- **Takten.** Pillots `μ = 0,19 · D^1,16 / S^0,6` per sekund, kontrollerad
  mot originalet (ekvation 1, figur 3G). D är summan av affiniteten till de
  kamrater djuret ser gå. S är ett plus affiniteten till dem det ser stå
  kvar. Sannolikheten att ha följt inom ticken är `1 − exp(−μ · 3600 s)`.
- **Kedjan.** Den som följer räknas som gången, så följandet sprider sig
  genom gruppen. Dragningen är ett fast tal per djur och tick (splitmix,
  utan populationens slumpström), så utfallet är kedjans fixpunkt.
- **Målet.** Följaren går mot kamraten med starkast affinitet bland dem
  den ser gå, till den ätbara planta i kamratens målcell som står närmast
  följaren.
- **Vägen** (0428). Bara en kamrat vars målcell följaren når torrskodd kan
  följas (`_torr_vag`, som budgetens mål i 0427). Når följaren ingen av
  målen står den kvar. Mätt (`oppen6`, ett år, frö 1–12, mot 0427):
  följare per tick 0,117 → 0,101, svältdöden per djurår 0,55 ± 0,04 →
  0,47 ± 0,04 (omkring 1,4 standardfel), medelbeståndet 79 → 77.

*Mätt* (`oppen6`, ett år, sex frön, `betesmatt.py`, mot 0424; närheten
var 24:e tick):

| | 0424 | 0425 |
|---|---|---|
| uppbrott per tick | 0,83 | 0,83 |
| följare per tick | — | 0,20 |
| närmaste artfrände, kvartiler, m | 4,1 / 18,6 / 45 | 1,0 / 15 / 40 |
| kamrat (affinitet ≥ 0,5) inom 10 m | 14 % | 18 % |
| artfrände inom 10 m | 38 % | 43 % |
| svältdöd, summa | 343 | 336 |
| slutbestånd, medel | 66 | 65 |
| intag per djur och tick, g | 1,51 | 1,42 |

Grupperna står tätare, men svälten är oförändrad. Djur under flock,
sällskap och värme får fortfarande 20–27 % av aptiten (frö 1, ett kvartal).
Det är inte uppbrotten som saknas. Den flockande som betar för lite bryter
inte upp:
- Bland flockande, sällskapssökande och värmesökande djur som fick under
  halva aptiten fanns ett födosöksanspråk i 97 % av fallen.
- Dess styrka var hungern, 0,24 i median, mot det vinnande anspråkets
  0,51 (frö 1, ett kvartal).
- Hungern (`Body.hunger`) läser reserven och kroppen, inte att tickens
  tugga blev för liten. Djuret stannar hos gruppen tills reserven tömts.

**Måttet ändras med algoritmen.** "Par inom 50 m" mäter avståndet i boids.
Det nya måttet är andelen djur med en kamrat i kontakt, fördelningen av
avståndet till närmaste kamrat, och hur länge kontakten varar.

**Källor** (`refs/README.md` 15): Pillot 2011 och Conradt & Roper 2003 finns
som pdf, Rands 2008 som fulltext. Ginelli 2015, Gautrais 2007, Rands 2003,
Arnold & Dudzinski 1978 och Hamilton 1971 är lästa bara genom
sammanfattningar eller andrahandsuppgifter. Talen i punkt 3 och 4 som inte
är märkta med figur eller ekvation ska kontrolleras mot originalet innan de
byggs in.

### Falsifierat

- **"Den höjda farten bröt flockningen"** (0233): flockningen är bäst uppmätt
  efter 0219, inte sämre.
- **Synellipsen** (excentricitet 0,7, 0092–0101): blind åt sidan, där en
  flockkamrat går. Ersatt av en cirkel; `ray_eccentricity` har ingen läsare.

---

## 12. Kända fel och glapp — *Mätt*

1. **Ticken är ett beslut, en rak linje och två ändpunkter.** Steget är
   kort (p99 6–8 celler, §10) och sällan längre än synvidden, så djuret
   flyger inte. Felet är att allt som sker under ticken — möten, bete,
   omprövning — samlas i ändpunkterna: hälften av mötena missas, var fjärde
   bana under boomen passerar dubbelt så bra bete, och betet räknar med en
   bana på 868 m medan mötena räknar med en punkt. Marschfartens tak 11–28
   celler per tick nås inte i praktiken. Öppen rad.
2. **Parningsradien är 3,0 celler, och ändpunktsprovet missar 33–49 % av
   mötena inom den** (§10). Ett par kan gå förbi varandra inom en tick; parningen prövas en gång per tick på
   slutpositionerna. 74–76 % av episoderna med en komplementär partner inom
   tre celler varar en tick. Öppen rad, "nästa", ägs gemensamt med
   `docs/design-regleringen.md`.
3. **`AP0`-radien** (§4). Rättad i 0476.
4. **Genomuppslaget** i hot- och bytesbedömningen (§3).
5. **Pingtakten är en heuristik utan kostnad**, och affinitetens avklingning
   (§6) ärver dess kadens.
6. **Döda fält och parametrar:** locus 9 (`_T_RISK_AV`) har ingen läsare;
   `ray_step` är bara avståndssteget i `_acquire_neighbours` och synviddens
   steg i schemat. Borttagna: fenotypens `risk_aversion` i 0480, `flee_radius`, `attack_energy_gain`,
   `store.sense_radius` och `store.sense_rate` i 0472; `n_rays`,
   `ray_eccentricity`, `RaySensors.sense`, `see_agent_first_hit` och
   strålbuffrarna i 0479. Kommentaren i `_integrate_motion` beskriver fortfarande
   farten som kraftbalans.

---

## 13. Synens axlar — *Förslag*

Juli–augusti-skissen står kvar som förslag; inget av det är byggt.

- **Fyra kontinuerliga axlar** i stället för fyra nivåer: räckvidd
  (`sense_radius`, celler läses via `cells_within(r)`, kostnaden ~3r² faller ur
  geometrin), frekvens (`sense_rate`, andel tick med ping), akuitet (hur mycket
  de sex sektorerna blandas: låg akuitet ger alla sektorer medelvärdet) och
  synfältets form (`sense_fov`, sektorernas vikt framåt mot jämnt). Brus
  härleds ur akuiteten. Netto +3 loci.
- **Kostnaden i tre delar:** struktur (bärs även oanvänd, ∝ r²·akuitet),
  underhåll, aktivering per ping (∝ lästa celler). Då får pingtakten en
  biologisk kostnad och upphör att vara heuristik (§12.5).
- **Observerbara kännetecken i artfrändekanalen** — storlek och fart per
  sektor ur per-cell-fält — så att hotbedömningen görs ur det som syns och
  genomuppslaget (§3) kan tas bort.
- **Sektorvärdena till MLP:n**, en patch där `OBS_DIM` ändras och inget annat.
- **Rörelsens tre lägen** — vila, genomsöka, förflytta — skilda av fart och
  persistens, med farten kopplad till läget.
- **Delad kadens:** faunans sensing och rörelse i understeg inom världens tick,
  som svar på §12.1 om farten ska upp mot det realistiska.

Axlarnas ordning bör sättas av vad rörelsen kan uttrycka; en strategi som
"sittande rovdjur" kräver persistens och jakt som fungerar först.

---

## 14. Låsta beslut — *Beslutat*

1. **Sikten är lokal.** Allee-tröskeln löses i rörelsen, inte med längre
   räckvidd. Aggregering inom radien, aldrig en global lista.
2. **Sensorn detekterar, organismen tolkar.** Genomuppslaget är blockerande
   och tas först; förväxling mellan flora, kadaver och artfrände är önskvärd
   men inte blockerande.
3. **Fast antal sektorer.** Nätverkets indimension får inte bero på
   genotypen, så att vikterna förblir ärftliga.
4. **Kursen är ett beslut per tick.** Ingen svängtröghet vid dygnsticket;
   rotationsbruset skalar med √dt.
5. **Hårt val mellan anspråk, blandning bara inom ett beteende.** Nivåerna
   skiljer nödläge från vardag. Detta ersätter augustibeslutet om viktade
   drifter som vektorsumma, som aldrig byggdes.
7. **Logiken förs över från behovstrappan till nätverket (25 september,
   användaren).** Trappan är en praktisk lösning från ett tidigare skede;
   MLP:n fanns före den. Riktningen är att beslut som i dag är heuristik i
   `styrning.py` flyttas till det ärftliga nätverket. Det är ett kommande
   steg och inte nästa. Formen — bäring, anspråkens styrkor eller något
   annat — är inte avgjord och avgörs efter händelserna längs banan (§10b).
8. **Händelser räknas längs banan** (25 september, användaren). Se §10b.
6. **Sinnena betalas som andel av basalen**, skalad som M^0,75.

## 15. Vad som inte görs

- **Längre synvidd för att djuren ska hitta varandra i glesa bestånd.** Bryter
  beslut 1.
- **Svängtröghet i nuvarande tidssteg.** Falsifierat, §9.
- **Utforskning som riktningsanspråk.** Falsifierat, §9.
- **Parningsanspråket utan närhetsfaktor** (försök 0234): anspråket vann oftare
  men parningarna föll 18 % och alla tre frön dog ut tidigare; flocken, inte
  jakten, levererar paren. **Uppvaktningsbromsen** (försök 0235): bromsen satt
  bakom en grind som öppnas i 5–9 % av mötena. Båda tillbakadragna.

## 16. Öppna beslut för användaren

- **MLP:ns form.** Inriktningen är beslutad (§14.7): logiken förs över från
  trappan till nätverket. Kvar är hur — bäring, anspråkens styrkor eller
  annat — och när.
- **Formen för händelser längs banan** (§10b): tidsordningen, förloraren som
  byter bana, och vilken geometri mötena ska ha.
- **λ och bottenordningen** mäts om när floran är lagad och predationen biter.

## 17. Mätpunkter

| mätpunkt | målvärde | status |
|---|---|---|
| rakhet över livet | > 0,069 och tillståndsberoende | 0,175 före omedelbar kurs; **ej mätt sedan** |
| rakhet vid halverat `dt` | oförändrad | ej mätt sedan 5h |
| redo djur som inte ser någon | minska | 18–29 % efter 0235 |
| parningar per 1 000 redo-tick | nära facit A (18–21) | 16–53 efter 0236, brett mellan frön |
| sensingens kostnad vid `sense_radius → 0` | noll, koden orörd | **nej**, nivå 0 ser 7 celler |
| `sense_strength` med och utan kostnad | stabiliserande mot fri drift | **ja**, 0,377 mot drift (0232) |
| sinnesnivåns radie används av individen | alltid | **nej**, `AP0` |
| beteendetraits utan läsare | 0 | **1**, locus 9 (fenotypens `risk_aversion` borttagen i 0480) |
| genomuppslag i perceptionen | 0 | **2**, `_evaluate_local_agent_drives`, `attack_risk` |
| flockens klustring mot slump | > 1 | 3,7× (0233) |
| steg per tick mot synvidd | < 1 | **ja**, p99 6–8 mot 7–12; 0,2–3,4 % över |
| möten som sker mitt i ticken | prövas | **nej**, 33–49 % vid r = 3 missas |
| mötesgeometri mot betesgeometri | samma | **nej**, punkt mot kapsel på 868 m |
| andel av styrningen ur MLP | följs | 0 — `turn` har ingen läsare |
