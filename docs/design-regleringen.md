# Populationens reglering — fortplantning, strid och rang

*Reviderad 25 september 2026. **Det här dokumentet är den gällande sanningen
om hur faunans antal regleras:** boom och krasch, konkurrensens form
(scramble mot contest), parningen och könen, dräktigheten sett som
populationens fråga, vapnet, predationen, striden om betet och rangordningen.
Där ett annat dokument säger något annat gäller det här. Kroppens fysiologi —
reserver, underhåll, fosterbygget, laktationens energi, skada och reparation —
ägs av `docs/metabolismen.md` och upprepas inte här.*

*Varje avsnitt bär sin status:*

- **Byggt** — koden som den är på HEAD, med fil, funktion och parameter.
- **Mätt** — uppmätt utfall, med patch och körning under `runs/`.
- **Beslutat** — låst inriktning.
- **Förslag** — inte beslutat; användaren avgör form och förankrade
  konstanter innan något byggs.
- **Falsifierat** — prövat och förkastat; prövas inte om.

*Ersätter: designskissen med samma filnamn (september 2026, reviderad 22
september) och mätprotokollet `docs/arkiv/regleringen.md` (arkiverat). Skissens
kandidatmekanism 1, rangordning genom strid, är byggd i serien 0240–0249 och
står här som den blev. Övriga kandidater står som förslag.*

---

## 1. Problemet: boom och krasch — *Mätt*

Varje körning sedan baslinjen följer samma förlopp: en boom kring månad
20–45, en krasch och en svans på låg täthet som oftast slutar i utdöende.
Mätningen på HEAD 0235 (`runs/reglering`, `f6-256`, frö 1–5, 150 månader,
prob `runs/reglering/probe_reglering.py`, bitidentisk med `runs/p235b`)
prövade fyra hypoteser:

```
         topp (mån)   värsta månad efter   vuxna under     vuxnas täckning
                                           underhåll       p10 / p50 / p90
frö 1     707 (30)          47                50 %         0,69 / 1,05 / 1,79
frö 2   1 005 (19)          33                30 %         0,61 / 1,32 / 2,06
frö 3     521 (30)          51                38 %         0,51 / 1,19 / 1,89
frö 4     548 (30)          47                34 %         0,79 / 1,45 / 2,14
frö 5   5 400 (43)          63                42 %         0,67 / 1,05 / 1,55
```

*Täckning* är ett djurs intag över månaden delat med dess basal; *vuxen* är
minst sex månader gammal.

1. **Konkurrensen är scramble.** Under kraschen förskjuts hela fördelningen
   av vuxnas täckning nedåt (före boomen: median 1,8–2,0, p10 oftast över
   1,3). Ingen grupp behåller tillgången.
2. **Dräktighetens fördröjning förklarar inte kraschen.** Dräktigheten är
   0,76–1,04 månader i median, och floran per djur sjunker bara 2–15 procent
   mellan parning och födsel.
3. **Ungarnas överlevnad är täthetsberoende men slår till sent.** 47–68
   procent lever tre månader i de glesa fröna, 14 procent i frö 5. Regleringen
   verkar genom att ungar föds och dör, inte genom att färre föds. Mödrarna har
   median `E_frac` 0,95–0,99 vid parningen även i kraschen: i en scramble är
   det alltid någon som är mätt, och det är den som parar sig.
4. **Livshistorien skenar under boomen.** I frö 5 krymper medianmassan
   femton gånger (0,37 → 0,02 kg på 60 månader), föräldrar föder vid 1,8
   månaders ålder, 95–99 procent av populationen är yngre än sex månader och
   floran betas ner till en tiondel. Ingenting gör en liten kropp dyr nog i en
   trängd värld.

**Förbehåll i mätningen.** Täckningen räknas bara på djur som lever vid
månadens slut, så den överskattas, mest för unga. Den jämför med basalen, inte
med hela förbrukningen; 1 är en undre gräns för balans. Sex månader är en
åldersgräns, inte mognad.

### Toppen över serien 0236–0249 — *Mätt*

Högsta antal levande djur, utläst ur `runs/<patch>/f6-256_s*.pop.jsonl`
(fem frön, 150 månader):

```
            frö 1   frö 2   frö 3   frö 4   frö 5
0235          726     997     522     557   5 933
0237        1 254     629     728   2 762     284
0238          711     403     414     582     212
0239          391     730     292     277     155
0245          365     772     189     168     146
0249          432     400     151     151     175
```

Toppen föll med två kön (0238–0239), inte med striden (0246–0249). Boomen och
kraschen står kvar på HEAD, och alla fem frön dör ut i 0249 (månad 135, 82,
89, 145, 142). **Bruset i utdödstid är minst fyrtio månader** mellan
körningar med samma mekanism, så utdödstiden är ett utfall att redovisa, inte
ett mått att styra på.

**Förbehåll om världen.** Floran börjar omkring 30 procent över sin jämvikt
och har inte svängt in förrän efter 200–300 månader
(`runs/flora-utan-fauna`, se `docs/vaxternas-livscykel.md`). Alla
fem-frö-körningar i serien har legat i florans transient. En krasch som följer
en global uttömning kan därför delvis vara världens insvängning.

## 2. Principer — *Beslutat*

- **Ingen bärförmåga som konstant.** Ett tak på antalet, en logistisk term
  eller en dödlighet som stiger med `N/K` är exakt den motkraft CLAUDE.md
  förbjuder. Regleringen ska falla ut ur något djuren gör.
- **Utfallet är inte målet.** Att populationen överlever är inte
  acceptanskriteriet; det är att mekanismen gör det den påstås göra, mätt i
  de storheter som avsnitt 1 och 10 anger. Överlevnaden redovisas som utfall.
- **En mekanism per patch, fem frön, 150 månader**, med probmätning som är
  bitidentisk mot körningen.
- **Varje ny storhet har en läsare.**

## 3. Fortplantningen — *Byggt*

Allt i `population.py` om inget annat anges.

**Grinden.** `_ready_to_reproduce_slot` är den enda hårda grinden: levande,
inte dräktig, avsvalningen `repro_cd` slut, mager massa minst
`max(M_min, M_repro_min)` (mognaden är massa sedan 0181, `M_repro_min =
M_repro_frac · M_target`), reservandel `E_frac ≥ E_repro_min` och
parningssäsong. Grinden läser **kapital** — lagrad energi och kroppens
storlek — inte inkomst och inte trängsel.

**Säsongen.** `_i_parningssasong`: von Mises-grind `exp(k·(cos Δ − 1)) ≥ 0,5`
mot årets temperaturtopp, med skärpan `breed_sync` och förskjutningen
`breed_phase` som ärftliga loci. Styrningen (`_mating_mode_slot`) och
grinden läser samma villkor, så ett djur söker inte partner när det inte kan
para sig. Fasen som grinden läser är den realiserade, `_breed_phase_real`:
den börjar i anlaget när djuret skapas och dras sedan mot kamraternas med
`breed_pull` vid varje synrunda (`_acquire_neighbours`). *Byggt* 0461;
före det stod fältet på förvalet −1,0 (≡ fasen 0) tills dragningen flyttade
det, så alla djur började i samma fas och anlaget verkade aldrig. Mätt
(`oppen6`, tolv frön, två år, `runs/p0461`): med anlaget föll födslarna
från 202 till 140 (−61 ± 30) och beståndet efter två år från 171 till 131
(−40 ± 22). Den fullständiga synkronin var alltså buggens, inte
dragningens.

**Parningsläget och partnern.** Ett djur i parningsläge pingar varje tick
(0236, `_update_sensing_schedule`). Partnerkanalen i `agent.py` räknar en
kandidat som villig bara om den är i parningsläge **och** har den andra
rollen (0237).

**Två kön, mendelskt.** Varje unge och grundare får `_bearare` genom ett
myntkast `rng.random() < 0,5` (0239, `_spawn_child` och grundarinsättningen).
Könet är inte ärftligt och kan inte driva. `_try_mating` avvisar par med
samma roll (0238), prövar sedan `genetic_compatibility` (`genetics.py`,
σ = `compat_sigma = 2,0`) som en tärning, och kräver avstånd inom
`mating_radius = 3,0` celler. Bäraren blir dräktig med en kull vars storlek
avrundas stokastiskt ur `pheno.litter` (`_kullstorlek`). Partnern betalar
5 procent av sitt energitak och får ingen avsvalning.

**Dräktighet och avsvalning.** Fostret byggs i `Body` med den massberoende
takten `gest_rate()` och bärs i `M_carry` (0231); födseln sker när `gest_M`
når målet (`_try_birth`). Avsvalningen är `dräktighet · (1 + lactation_k)`,
`lactation_k = 1,0` (`_avsvalning`), så en stor unge kostar både massa och
tid. Diande ungar bärs av modern och står på hennes position (0218,
`_step_move_system`); avvänjningen sker vid `WEAN_MASS_FRAC` av vuxenmassan.
Energiflödena i dräktighet och laktation: se `docs/metabolismen.md`.

### Mätt

```
                         frö 1   frö 2   frö 3   frö 4   frö 5
parningar per 1 000 redo-tick
  0235                    12,7    14,9    11,8    13,2    47,9
  0236                    20,7    18,7    16,4    52,8    26,5
  0237                    14,2    12,5    11,2    22,3     8,7
  0238                     4,1     4,2     3,8     2,8     5,8
```

- **0237 räddade svansen, inte boomen.** Fyra frön av fem levde vid månad
  150: efter kraschen hängde populationen kvar på 10–40 djur i flera år och
  växte igen. Rätt målval betyder mest när det finns få att välja mellan — en
  väg ur Allee-fällan, ingen reglering.
- **Två kön kostar tre fjärdedelar av parningarna** (0238), och fyra frön av
  fem dog åter ut.
- **Honorna svälter först i kraschen** (0239). Bärarandelen bland levande
  faller under 0,35 bara under månad 45–65 (lägst 0,08); bland döda är den
  densamma som vid födseln, 0,48–0,49. Dräktighet och laktation betalas ur en
  krympande föda. Det är en verklig moderskostnad, och den tar just det kön
  som begränsar antalet födslar.
- **Bärarandelen vid födseln är 0,4866 av 6 548** (0239), −2,2 SD, alla fem
  frön under 0,5. Ingen mekanism hittad; bevakas.
- **Mätt 4 december, den öppna regionen** (`oppen6-256` efter 0371, frö
  1–2, 400 tick, 3 och 13 födslar). Grinden stänger här:

  ```
                       frö 1    frö 2
  avsvalning           76,8 %   62,7 %
  utanför säsongen     12,3     21,4
  för liten             2,3      5,4
  för lite reserv       1,9      2,0
  dräktig               0,2      0,7
  redo                  6,7      7,8
  ```

  Närmaste redo partner av andra rollen står i median 981 respektive
  275 m bort (parningsradien 30 m), och i frö 1 fanns ingen alls under
  55 % av de redo tickarna. Ett möte inom 30 m varar en tick i median (p90
  tre). **Avsvalningen är insättningens:** grundare och invandrare får
  `repro_cd` dragen likformigt över en hel avsvalning (3,5–5,3 månader),
  båda rollerna, fast ingen unge följer med dem och den som inte bär aldrig
  får avsvalning av en parning.

**Beslutat 4 december (användaren):** grundare och invandrare sätts in
utan avsvalning. Det är punkt 1 i paketet om födslarna och flockningen
(TODO, P5). *Byggt i 0372* (`seed_fauna`, `_invandra`): `repro_cd = 0`
för båda rollerna; säsongsgrinden samordnar beredskapen. *Mätt*
(`oppen6-256`, frö 1–2, 400 tick): födslarna 3 → 18 och 13 → 86,
avsvalningen stänger 1–3 % av djurtickarna, och 17–25 % är redo. Nu
stänger säsongen (43–44 %) och massan (20–29 %, ungar och unga djur, median
0,42 av kravet). Närmaste redo partner står i median 268–412 m bort.

### Falsifierat

- **Närhetsfaktorn i parningsanspråket** var inte det bindande: att ta bort
  den gav färre parningar (0233).
- **Uppbromsning vid möte**: bromsen tog i under en tiondel av mötena, och
  utdöendet kom tidigare (0234).
- **Kön ur ett ärftligt locus** (`bearer_p`, 0187): kvoten drev som en
  släktmarkör genom flaskhalsarna och Fishers jämvikt nåddes aldrig. Utgick
  i 0239; index 43 är reserverat.

## 4. Vapnet — *Byggt*

`predation` läses som **vapnets storlek och skärpa**, i [0, 1]. Benägenheten
att anfalla faller ut ur vapnet, kosten och bedömningen.

- **Vapnet bärs** (0240). Vid fullt vapen bär kroppen `vapen_massandel =
  0,03` av sin magra massa som vapenvävnad (`AgentParams`, `agent.py`),
  lagd till `M_carry`; underhåll och värmeförlust följer av Kleiber och
  värmeledningen. *Förankrad* i käkmuskulaturen hos katt- och hunddjur (1–2
  procent) plus skalle, tänder och framben; osäker på en faktor två.
- **Skärande tänder maler inte** (0241). Fiberjäsningen i `_digest` får
  faktorn `1 − predation`; den lättsmälta delen och kadavret påverkas inte.
  Tändernas form och vapnets storlek är samma locus.

**Förenklat bort:** vapnet är ingen egen massa i bokföringen — bygget,
kvävet och kadavret räknar det inte, och rörelsekostnaden läser bara den
magra massan (öppen rad från 0215).

### Mätt

- 0240: vid `predation = 0,92` kostar vapnet omkring 2 procent av basalen,
  och det försvinner i driften. Locuset beter sig som en släktmarkör.
- 0241: **vapnet selekteras nedåt i tre frön av fem**, den första selektion
  på locuset som syns mot driften. Populationen blir fattigare under
  övergången (djurmånader −21 till −51 procent), eftersom grundarna ligger
  kring 0,5 och förlorar halva fiberns energi tills selektionen sänkt det.
- Efter 0242–0243 sjunker vapnet i bara ett frö av fem. Varför är inte mätt.

## 5. Skadan i ett anfall — *Byggt*

En gemensam funktion för predation, försvar och strid,
`phenotype.skada_per_anfall`:

    dD = D_max · (1 + k · vapen) / (1 + k) · M_angripare / M_mottagare

- **Arbetet i en stöt är ∝ angriparens massa** (muskelkraft ∝ M^(2/3) gånger
  slaglängd ∝ M^(1/3)); skadan är en andel av mottagarens vävnad (0242).
  Massorna är `M_lean_wet()`: varken foster eller reserv ingår.
- **Knuffen är grunden, vapnet en förstärkning** (0245). `k =
  VAPEN_FORSTARKNING = 9`, *förankrad* i beteendet: knuffkamper mellan
  hovdjur ger sällan skador, bett mellan rovdjur ofta. Ytförhållandet mellan
  panna och tandspets (100–1000) är bara en övre gräns.
- **Normeringen** är förankrad i beteendet: ett fullt beväpnat djur dödar ett
  jämstort i ett anfall; en knuff mellan jämstora gör en tiondel av det.
- **Anfallet kostar en rusning** (0243, `Agent.anfallets_energi_J`):
  `anfall_effektfaktor = 10` gånger basalen (maximal aerob effekt, Weibel och
  Hoppeler) i `anfall_minuter = 5` minuter, omräknat med `MINUTER_PER_MANAD`.

## 6. Predationen — *Byggt*

`_step_predation`: ett djur med `predation · diet^hunt_diet_exp ≥
predator_trait_min = 0,20` anfaller sin sensingträff inom `attack_range =
1,5` celler om `attack_score > attack_score_min`. Bytet tar skadan ovan; ett
byte som når `D_max` dör med orsaken `predation`. **Bytet slår tillbaka**
(0244): samma fysik åt andra hållet, även om bytet dör i anfallet; en
angripare som dör får orsaken `försvar`. Båda slår fullt under hela anfallet.

### Mätt

- **Predationen dödar för första gången** efter 0242–0243: 4–15 procent av
  dödsfallen, nästan bara ungar (medianbytet 0,2–1,3 månader, 25–53 gram).
  Anfallens summerade kostnad föll 100–500 gånger.
- 0244: en angripare av fem körningar dog av försvar; färre dödade i fyra
  frön av fem (trolig orsak: skadan sänker angriparens fart; inte mätt).
- Angriparen äter bara **8,7 procent** av sitt byte under de tio tick som
  följer (`runs/p244-matning`). Aptiten begränsas av reservens plats, samma
  regel som för betare. Öppen.

### Falsifierat

- **"Bytet föder inte angriparen"** (påstått i 0243). Angriparen åt efter 72
  procent av dödandena, fem gånger så mycket kadaver som en kontroll. Den
  oförändrade kadaverandelen berodde på att bytena är få och små: 75 kilo kött
  på 150 månader.

## 7. Striden om betet — *Byggt*

`Population._strid_om_betet`, anropad först i `_step_move_system`, före
rörelsen och betet.

**Vem som möts.** Två levande djur inom `attack_range` som båda betar den här
ticken (arbitreringen gav `födosök` eller `svält`). Diande ungar strider inte.
Paren söks med ett periodiskt KD-träd och paras girigt i stigande avstånd,
disjunkt: varje djur möter högst en motståndare, den närmaste.

**Uthållighetskriget.** Djur `i` tar skada i takten `r_i =
skada_per_anfall(vapen_j, M_j, M_i)` och står ut till gränsen

    θ_i = min( betets_varde_J / reparationskostnad_per_D ,  D_max − D_i )

Betets värde är det önskade intaget gånger assimilationsandelen och den
labila energitätheten (`Agent.betets_varde_J`); reparationens kostnad per
skadeenhet ägs av `Body.reparationskostnad_per_D` (se `docs/metabolismen.md`).
Ingen slåss till döden om en måltid. Den som först når sin gräns,
`t_i = θ_i / r_i`, förlorar. Striden varar

    t = t_min · (t_min / t_max)

så att olikvärdiga avgör nästan direkt och jämbördiga trappar upp. Formen är
ett **modellantagande** med den sekventiella bedömningens mönster (Enquist och
Leimar), inte en härledning. **Båda** tar skadan `r · t` och betalar
rusningens energi för samma tid. Den som når `D_max` dör med orsaken `strid`.

**Vinnaren betar först.** Förloraren flyttas direkt efter vinnaren i
ordningen. Djur som inte strider rör sig och betar i listans ordning, som är
ungefär äldst först; den dolda prioriteten är inte mätt.

### Mätt (0246, `runs/p246`, utan minne)

```
                              frö 1   frö 2   frö 3   frö 4   frö 5
deltaganden per 1 000 djurtick  4,1     6,4     2,1     4,9     4,5
vinnaren tyngst                 87 %    93 %    87 %    91 %    94 %
vinnaren hungrigast             45 %    46 %    47 %    43 %    49 %
förlorarens skada, p50 / p90  0,19/0,75 0,15/0,66 0,18/0,79 0,14/0,69 0,15/0,71
```

- **Storleken avgör nästan allt; hungern ingenting**, fast betets värde
  ingår i gränsen. Öppen.
- **Förturen ger nästan inget:** vinnare och förlorare betar lika mycket per
  kilo kropp.
- Den första versionen var fel: strid stod för 40–63 procent av dödsfallen,
  medianåldern tre dygn, eftersom diande ungar stred mot modern och en liten
  kropp med billig reparation stod ut till döden. De tre gränserna ovan
  (inga diande, gränsen kapad vid `D_max`, förkortad strid) rättade det,
  godkända av användaren.

## 8. Rangen: minne, utmaning och underordning — *Byggt*

**Minnet** (0247). Varje djur minns utfallet mot varje motståndare, `"vinst"`
eller `"förlust"`, keyat på id (`_rangminne`, `_minns`). Minnet avtar inte;
poster om döda rensas när det växer över 64, utan påverkan på utfallet. Har
paret mötts förut viker den som förlorade, utan skada.

**Utmaningen** (0247). Den underordnade utmanar om den bedömer att den nu
skulle vinna. Bedömningen bygger på det som syns — storlek, vapen, skada —
och antar att motståndaren värderar betet som den själv per kilo; motståndarens
hunger syns inte.

**Underordningen vid första mötet** (0249). Den som skulle förlora **även med
full insats**, alltså `(D_max − D_i) / r_i` kortare än motståndarens bedömda
gräns delad med `r_j`, tar inte strid och minns mötet som en förlust. Ser
båda sig underlägsna viker den med minst chans. Ingen ny konstant: fysiken
avgör var de stora skillnaderna börjar.

**Inte byggt:** vinnar- och förlorareffekten, som skulle kräva en ny
konstant.

### Mätt

```
                              frö 1   frö 2   frö 3   frö 4   frö 5
0247  möten                     639   2 416     448     625     436
      viker utan strid         27 %    29 %    25 %    28 %    23 %
      utmaningar (vände rangen) 13(3)  36(4)   11(3)   20(5)    3(1)
0249  möten                     737     886     240     218     216
      utan strid               98 %    99 %    93 %    98 %    94 %
        viker (minne)           117     172      32      31      47
        underordnar sig direkt  606     708     191     183     156
      strider                    14       6      17       4      13
      massförhållande, p50     1,09    1,10    1,09    1,14    1,09
      förlorarens skada, p50   0,43    0,78    0,27    0,15    0,30
```

- **Tre fjärdedelar av mötena är första möten** (0247). Populationen byts
  fort och djuren rör sig mellan flockar; en rangordning byggd på individuell
  bekantskap får aldrig fäste.
- **Efter 0249 avgörs 93–99 procent av mötena utan strid**, och det är
  underordningen, inte minnet, som bär det. De strider som återstår är
  jämbördiga och hårda: förloraren tar i median 15–78 procent av dödlig skada.
- Populationsutfallet ligger inom bruset i alla tre patchar.

## 9. Förloraren lämnar fläcken — *Byggt*

`_lamnar_flacken` (0248): både den som förlorar en strid och den som viker
eller underordnar sig får en plan med rubriken bort från vinnaren och
flyktens fart (`thrust` minst 0,95, flyktanspråkets minimum). Förloraren betar
där den hamnar, eftersom betet sker efter förflyttningen i samma tick. Det är
den minsta formen av täthetsberoende utvandring.

### Mätt — det viktigaste fyndet

```
                              frö 1   frö 2   frö 3   frö 4   frö 5
bete per kilo kropp,
  förlorare / vinnare          1,06    1,33    1,03    1,05    1,31
```

**Förloraren som lämnar fläcken betar lika mycket eller mer per kilo än
vinnaren.** Födan är inte knapp på den plats och i den stund djuren strider.
Då kan contest inte fördela någon brist, hur striden än är utformad.
Kraschen kommer ur något annat — sannolikt att floran uttöms globalt, eller
världens egen insvängning (avsnitt 1) — och var och när födan faktiskt är
knapp är inte mätt.

## 10. Vad serien 0240–0249 har visat — *Mätt*

1. **Mekaniken fungerar.** Vapnet kostar och selekteras, predationen dödar,
   striden avgörs av storlek, rangen bildas och nästan alla möten löses utan
   strid.
2. **Den reglerar inte.** Toppen, kraschen och utdöendet ligger inom bruset
   genom hela serien. Contest förutsätter en lokal brist, och den finns inte
   där djuren möts (0248).
3. **Skissens förutsägelser som inte slog in:** hungern avgör inte striden;
   förturen ger inget; rangen bärs av underordning vid första mötet, inte av
   minne; täckningens fördelning under trängsel är **inte** ommätt efter
   striden, så om bristen blivit skev är okänt.
4. **Liten kropp är fortfarande billig.** Storleken vinner striderna, men
   strider om en måltid som finns en bit bort kostar förloraren nästan inget.
   Skenandet i livshistorien är inte ommätt efter 0249.

## 11. Förslag — ej byggt

Ordningen nedan är ett förslag; användaren avgör.

### 11.1 Mät var och när födan är knapp — *Förslag, nästa*

Förutsättningen för all contest. Per cell och månad: beståndet mot
betestrycket, och var de svältande djuren står. Frågan är om kraschen är en
global uttömning (alla fläckar tömda samtidigt) eller en lokal (fläckar
tömda där djuren samlas, med orört bete kvar någon annanstans). Svaret avgör
om contest, utvandring eller inkomstbaserad fortplantning är rätt nästa
mekanism. Bör köras efter florans insvängning (`insatts_vid: jamvikt`) eller
med den som kontroll.

### 11.2 Inkomstbaserad fortplantning — *Förslag*

Grinden läser utöver kapitalet djurets **nettointag den senaste tiden** mot
vad dräktigheten kommer att kräva per månad (`gest_rate()` gånger energin per
kilo foster). Ett glidande medel blir nytt tillstånd; tidskonstanten ska
härledas, kandidaten är dräktighetens längd. Den angriper både att
fortplantningen inte läser trängseln och att honorna går in i dräktigheter de
inte kan bära. **Risk:** en strängare grind i svansen efter kraschen, där
varje födsel räknas (0237). Fortplantningen i den glesa fasen mäts för sig.

### 11.3 Interferens vid betet — *Förslag*

En term i betets söktid som växer med artfränderna i betesfönstret
(Beddington–DeAngelis), härledd ur möteshastigheten: täthet · fart ·
detektionsbredd · tid per möte. Symmetrisk, alltså fortfarande scramble, men
bromsar boomen innan floran är slut. Artfrändernas täthet finns i faunans
cellindex (`_acquire_neighbours`) men är inte tillgänglig för betet. Striden
är redan en form av interferens med tidskostnad noll; en mötestid vore den
som saknas.

### 11.4 Revir — *Förslag*

Kräver platstrohet, som rörelsen saknar. Föredras som utfall av strid, minne
och återvändande till fläckar där djuret vunnit, snarare än som byggd
mekanism. Rangminnet är i dag keyat på individ, inte på plats.

### 11.5 Täthetsberoende utvandring — *Förslag, delvis byggt*

0248 är den minsta formen: förloraren går bort. Kvar är att trängsel höjer
riktningspersistensen (`pheno_dir_tau`) och sänker flockningens kohesion;
flockningen drar i dag åt andra hållet. Värdet beror på 11.1 — utvandring
hjälper bara om det finns orört bete att vandra till.

### 11.6 Växternas refugier — *Förslag*

Rötterna är redan oätliga. Betet har sedan 0424 Shipleys intagstakt i
stället för ett typ II-svar: intaget är proportionellt mot den åtkomliga
tätheten i den glesa regimen och mättas vid munnens tak
(`docs/synens-axlar.md` 10, "Ätandet"). Ett typ III-svar eller oätliga delar
prövas efter 11.2, som verkar på djuren. Hör till floran
(`docs/vaxternas-livscykel.md`) om det byggs på växtsidan.

### 11.7 Rang utan individuell bekantskap — *Förslag*

Eftersom tre fjärdedelar av mötena är första möten: antingen stabila grupper
(flocken som relation, där samma individer möts igen) eller statussignaler.
0249 är redan en statussignal i den enklaste formen — bedömning på det som
syns — och bär 72–84 procent av mötena. Vinnar- och förlorareffekten kräver
en ny konstant och är inte motiverad förrän en rangordning har något att
fördela.

### 11.8 Arter och partnerval — *Förslag*

`genetic_compatibility` är en tärning över alla loci, även osynliga (≈ 0,9
för två godtyckliga djur vid σ = 2); djuren väljer aldrig bort en partner.
Förslag: partnerval på det som syns (storlek, vapen), så att vapnet blir en
"magisk egenskap" som både skiljer nischer och styr parningen, och samma
igenkänning styr vem som anfalls. Egen designskiss (`docs/design-arter.md`,
inte skriven) efter att regleringen fått fäste.

### 11.9 Strid om partner — *Förslag*

I naturen slåss oftast hanarna om honor, inte om bete. Striden om betet är
byggd först eftersom den var skissens hypotes om contest; strid om partner
är en senare fråga.

## 12. Låsta beslut — *Beslutat*

1. **Två givna kön, 1:1 genom myntkast.** Kön ur ärftliga loci prövas inte
   om (0187, 0239).
2. **Vapnet är vävnad, inte ett tal.** Dess kostnad faller ut ur fysiologin
   på massan; inga nya kostnadskonstanter.
3. **En skadefysik** för predation, försvar och strid:
   `phenotype.skada_per_anfall`.
4. **Ingen slåss till döden om en måltid:** gränsen kapas vid kvarvarande
   skada till `D_max`.
5. **Diande ungar strider inte.**
6. **Ingen bärförmåga som konstant** (avsnitt 2).

## 13. Vad som inte görs

- **En logistisk term, ett tak eller en `N/K`-dödlighet.** Förbjudet.
- **Ritualiserade strider som kod.** De ska uppstå om de lönar sig.
- **Särregler för honor i striden.** Skadan delas med `M_lean_wet()`, så
  fostret skyddar inte en dräktig hona; det följer av hur massan definieras,
  inte av en regel. Om det förstärker moderskostnaden i kraschen är inte
  mätt (bärarandelen i kraschen före och efter striden är inte jämförd).
- **Tändernas form och vapnets storlek som två loci; jäskammarens storlek
  som eget locus.** Tänderna bär avvägningen.
- **Kostens avvägning på den lättsmälta delen** rättas inte här. `_digest`
  låter `diet_eff` styra även den labila delen (`dig = 0,80 · diet_eff`),
  så en ren betare får noll ur kadavrets lättsmälta del; i naturen är kött
  lättsmält för alla och det är fibern som kräver anpassning. Öppen rad,
  hör till `docs/metabolismen.md`.

## 14. Mätpunkter

| mätpunkt | målvärde | status |
|---|---|---|
| vuxnas täckning i kraschen | skev eller tvådelad, inte förskjuten | **nej** (0235); inte ommätt efter 0249 |
| födslar per djur och månad mot tätheten | faller innan dödligheten stiger | **nej** (0235) |
| mödrarnas `E_frac` vid parning i kraschen | lägre än i boomen | **nej**, 0,95–0,99 (0235) |
| bärarandel bland levande i kraschen | nära 0,5 | **nej**, under 0,35 i månad 45–65, lägst 0,08 (0239) |
| bärarandel bland födda | 0,5 inom brus | 0,487, −2,2 SD (0239), bevakas |
| ungdödlighet mot vuxendödlighet i kraschen | unga förlorar mot vuxna | inte mätt efter striden |
| medianmassans bana under boomen | ingen kollaps | **nej**, 15× i frö 5 (0235); inte ommätt |
| förlorarens bete per kilo mot vinnarens | < 1 om contest verkar | **nej**, 1,03–1,33 (0248) |
| möten utan strid | de flesta | **ja**, 93–99 % (0249) |
| vinnaren hungrigast | > 50 % | **nej**, 43–49 % (0246) |
| samma par möts igen | vanligt | **nej**, en fjärdedel (0247) |
| var och när födan är lokalt knapp | känt | **inte mätt** (11.1) |
| topp och utdödstid | utfall, redovisas | topp 151–432, alla dör ut (0249) |
