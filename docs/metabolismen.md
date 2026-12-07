# Faunans kropp: metabolism, sammansättning och åldrande

*Reviderad 25 september 2026. **Det här dokumentet är den gällande sanningen
om djurets kropp:** vad den består av, vad den äter och smälter, vad den
kostar att driva, hur den lagrar, bygger, svälter, skadas, åldras och dör, och
hur allt det skalar med kroppsstorleken. Där ett annat dokument säger något
annat gäller det här.*

*Varje avsnitt bär sin status: **Byggt** (koden som den är, med fil och
parameter), **Mätt** (utfall med körning och patch), **Beslutat** (låst
inriktning), **Förslag** (ej beslutat; användaren avgör form och förankrade
konstanter), **Falsifierat** (prövat och förkastat — prövas inte om).*

*Ersätter: den tidigare versionen av det här dokumentet (juli 2026),
`docs/arkiv/sammansattning-och-vatten.md` (djurdelen; växtdelen — växtens vatten,
ligninet som växtegenskap — ägs av `docs/vaxternas-livscykel.md`),
`docs/arkiv/aldrandet.md`, `docs/arkiv/revision-faunans-balans.md` och
`docs/arkiv/revision-storleksskalningen.md`. De ligger i `docs/arkiv/`. Revisionernas
fynd står med status i avsnitt 14.*

*Gränser mot andra områden: strid, rang, parning, kullstorlek, avsvalning och
anfallets beslut ägs av `docs/design-regleringen.md`; rörelse och perception
av `docs/synens-axlar.md`; marken och näringens fysiska väg av
`docs/geologin-och-vattnet.md`; tidsenhet och cellstorlek av
`docs/varldens-skala.md`.*

---

## 1. Valutorna — *Byggt*

| storhet | status | var |
|---|---|---|
| **massa** | diagnostisk, aldrig invariant. Kol lämnar kroppen vid oxidation, askan lämnar modellen | — |
| **energi** | sluten per individ och tick (`Body.step`, sektion 8, ledger mot `E_store_total` = reserv + kvävepool) och per population över loggintervallet (0210) | `agent.py`, `population.py` |
| **näring = kväve** | global hård invariant, `check_nutrient_balance`, 1e-6 relativt | `invariants.py` |
| **vatten** | ingen valuta för djuren; vattenhalterna är fasta (avsnitt 2) | — |

Modellens enda näring **definieras som kväve** i djurens kemi: protein bär 16 %,
fett och kolhydrat inget. Fosfor och kväve delas inte (beslut 19 sep). I
världen beter sig näringen som en blandning; se `docs/geologin-och-vattnet.md`.

**Mätt:** populationens energirest 6e-15–9e-15 relativt (0210), ≤ 2e-12 efter
0216/0217; näringsinvarianten driver 5e-9–8e-9 över rökprovet (0216, 0217).

---

## 2. Kroppens sammansättning — *Byggt* (0215, 0216, 0222)

Tillstånden är **torrsubstans per komponent**; den våta massan härleds och
lagras inte. Konstanterna i `phenotype.py`:

```
tillstånd   kemi                         energi (metaboliserbar)   vatten / våt massa
M           mager vävnad: protein + aska 17,2 MJ/kg protein        M / 0,27   (LEAN_DM_FRAC; 73 % vatten)
M_fast      glykogen                     17,2 MJ/kg                M_fast · 4 (3 kg vatten per kg)
M_slow      lipid                        37,7 MJ/kg                M_slow / 0,85 (ADIPOSE_LIPID_FRAC)
N_pool      labilt protein, fria aa      17,2 MJ/kg                N_pool / 0,27 (bärs som vävnad, 0222)
gest_M      fostervävnad                 —                         gest_M / 0,20 (FETUS_DM_FRAC)
```

`M_wet() = M_lean_wet + M_reserve_wet + M_pool_wet`, utan foster. Genomets och
`AgentParams` massor (`M_target`, `child_M`, `M_birth_min`, `M_min`) är **våt
levande massa** och räknas om vid läsning.

**Djurens `s` är askandelen** i den magra torrsubstansen, intervallet
0,05–0,85 (`STRUCTURE_MIN/MAX`). Kvävet per kg mager torrsubstans är
`0,16 · (1 − s)`. Växtens `nutrient_content(s)` gäller inte djurvävnad. Hög
askandel sparar kväve och kostar energi vid svält (bara proteinet kan
kataboliseras) och tyngd.

**Förenklingar, uttalade i koden:**
- **Askan har ingen källa.** Mineraler är ingen valuta; vid tillväxt byggs
  askandelen utan material, vid katabolism lämnar den modellen.
- **Reservöverskott över taket oxideras**, eftersom en kvävefri reserv i
  förnan hade skapat kväve ur ingenting (0216).
- **Startdjurens askandel** kommer ur genominitieringen
  `STRUCTURE_INIT_FAUNA = (0,05, 0,45)` i enhetsrymden, alltså s ≈ 0,09–0,41.
  Beslutet 20 sep att sätta in dem vid 0,15–0,20 via scenariot är **inte
  byggt**.
- **Flytkraften** (`buoyancy_from_structure`) härleds ur `s` vid födseln och
  läser inte fettet. `DENSITY_STRUCT = 1,35` och `DENSITY_DEV_REF` kalibrerades
  mot en strukturmedian 0,567 från tiden då `s` var växtlik; med `s` som
  askandel är kalibreringen inaktuell.

**Mätt (0216, `liten6`):** fettandel 4–12 % av våt massa, glykogen några gram,
kvävepoolen tom hos ~30 % av djuren.

---

## 3. Födan och matsmältningen — *Byggt* (0197, 0217, 0241)

### Vad som är föda

Levande flora och **kadaver** (`world.carcass`). **Förnan är inte föda**
(0197): `detritus` är nedbrytningssubstrat. `consume_food` tar källorna i
ordning efter `assimilated_fraction(s, eff) · E_labile`, bästa först. Värdet
ignorerar fibern och läser florans strukturandel i **den egna cellen**, fast
betet tas ur grannskapet (öppet, F3).

### Sammansättningen och smältningen

Växtens torrsubstans delas i tre (`phenotype.py`, `Agent._digest`):

```
lignin     0,35 · s²                     passerar orört
fiber      s − lignin                    jäses: andel 1 − exp(−0,015/h · τ),
                                         17,5 MJ/kg − 20 % metan och värme
labilt     1 − s                         andel 0,80 · eff tas upp, 17,2 MJ/kg
τ          20 h · (M_våt / 2 kg)^0,25     uppehållstid, Jarman–Bell som mekanism
```

Jästa andelar: 11 % vid 100 g, 26 % vid 2 kg, 70 % vid 500 kg, mot uppmätta
15–25 % hos kanin och 50–60 % hos nöt. `FERM_RATE_PER_H = 0,015` är
**kalibrerad** mot de två; skissens 0,05–0,1/h byggdes inte.

- `eff` är kostpreferensens verkningsgrad: `herb_eff = (1−d)^0,7` för flora,
  `scav_eff = d^0,7` för kadaver. **Den styr också den lättsmälta delen**, så
  en ren betare får noll ur kadaver och en ren köttätare noll ur växtens socker
  och protein (öppen rad, se avsnitt 13).
- **Skärande tänder maler inte (0241):** fiberjäsningen gånger
  `1 − predation`. Kadaver jäses inte.
- **Kvävet följer materialet.** Assimilerat kväve = labil assimilerad massa ·
  `1/30`. Exkrementets strukturandel väljs så att kvävet stämmer; det som `s`
  inte kan uttrycka bokförs mot cellens fria näring.
- **Kadavrets labila del värderas med växtens 17,2 MJ/kg**, vilket underskattar
  fettet (öppet).

**Mätt (0217):** medianfloran (s = 0,567) ger 7,6 MJ per kg torrt mot tidigare
3,2 — 2,4×, varav fibern 22 %. Intag/basal steg 1,3 → 1,8, betestrycket föll
20–35 %.

### Hur mycket djuret äter

- **Tuggans tak** (0424, `docs/synens-axlar.md` 10, "Ätandet"): Shipleys
  intagstakt `I(M, ρ_åtk)` i den cell djuret står i, gånger betestiden, som är
  ticken minus tiden att gå tickens sträcka i färdfart. Ersatte betesytan
  `2rL + πr²` och Hollings typ II (`graze_take_frac`, `graze_handle_h`,
  0171–0176). Kadaver har ingen funktionell respons (öppet, F5).
- **Aptiten** (`Agent.onskat_intag_kg`): reservens återstående utrymme plus
  förra tickens förbrukning, delat med senast uppmätta assimilationsandel,
  kapat vid `eat_rate · dt` (0189). **Den räknar utrymme och förbrukning i
  `E_labile = 9,302 MJ/kg`**, fast assimilerad massa nu ger 14–17 MJ/kg — se
  avsnitt 12.
- **Hungern** (`Body.hunger`) ser bara energi: reservens fyllnad, massan mot
  kroppens egen topp, och full hunger vid underskott. Den ser inte kvävet.

**Hungern ur tarmen — *Förslag* 6 december, inte byggt.** Den öppna
punkten från 0425 var att hungern läser reserven och inte tarmens
fyllnad. Ett djur med full tarm och tom reserv är då lika hungrigt som ett
med tom tarm. Förslaget var att låta fyllnaden (0392) dämpa hungern.

- **Källäget är blandat.** Vommens fyllnad är en av flera signaler för att
  sluta äta hos idisslare, inte den enda (Freer & Campling 1963; Grovum
  1979; Allens översikt över leverns oxidation som mättnadssignal). Hos
  sorken förklaras måltidernas rytm inte av matsmältningen (Daan &
  Slopsema 1978). Det finns ingen källa för formen för en gnagare på ett
  kilo, och ingen av fulltexterna ligger i `refs/`.
- **Mätningen talar emot verkan.** De svältdöda var inte mätta djur som
  slutade äta. Deras sista vecka (0427, `runs/natt-svalt/`) hade hunger
  0,90–0,99, och födosök och svält vann 63 % av tiden. Det som saknades
  var föda inom räckhåll, inte vilja att äta.
- Byggs först om en källa ger formen och en mätning visar djur som svälter
  med full tarm.

**Mätt (0252):** aptiten är 250–350 g rå föda per dygn för djur på omkring en
kilo, alltså 25–35 % av kroppsvikten. Hos svältande djur når den taket
`eat_rate · dt` = 2,96 kg. Orsaken är att behovet räknar hela reservens lediga
utrymme som något som ska fyllas inom ticken: en stock behandlas som en takt
(F2, fälla 1). Dessutom räknas utrymmet i `E_labile` (fälla 9).

### Aptiten ur tarmen — *Beslutat* form (28 november), *Förslag* konstanter

**Beslutat (användaren):** taket på intaget är tarmens volym genom
uppehållstiden. Det är den klassiska matsmältningsbegränsningen. Tarmens
innehåll växer som M¹ (Parra 1978; samma antagande som Jarman–Bell och som
`retention_time_h` redan bygger på), och behovet växer som M^0,75. Därför
växer uppehållstiden som M^0,25.

```
genomflöde   Q_tarm = G(M) · dygnet / (τ(M) · (1 − aD/2))   kg torrsubstans per tick
             G = 0,028 · M^0,91 kg        tarmens torrsubstans (Müller m.fl. 2013)
             τ = uppehållstiden, se nedan
             aD = födans skenbara smältbarhet; den smälta delen ligger i
                  tarmen i halva uppehållstiden (Müller m.fl. 2013, ekv. 7)
energibehov  Q_E    = (förbrukning + reservens utrymme) / (assimilation · e)
aptit        Q = min(Q_tarm, Q_E)
```

Reservens utrymme får stå kvar som stock. Ett djur med tom reserv äter så
fort tarmen medger och fyller den över flera dygn. Det är hyperfagin efter
svält, och den behöver ingen påfyllnadskonstant. `Q_tarm ∝ M^0,75`, så taket
följer kroppen och `eat_rate` utgår som massfri konstant (F2, avsnitt 13).

**Inget nytt tillstånd i första steget.** Med `τ` ≈ 17–23 h vid 1 kg mot en tick
på 24 h kan genomflödet räknas kvasistatiskt. Magens fyllnad behöver bli ett
tillstånd först om ticken blir kortare än uppehållstiden.

**Magens fyllnad som tillstånd — *Förslag* 5 december.** Det behövs nu.
Med timtick och sömn (0391) faller intaget 34 %, eftersom taket per tick är
genomflödet gånger `dt` och djuret bara äter de vakna timmarna
(`docs/varldens-skala.md` 2.3).

```
fyllnad      F, kg torrsubstans i tarmen, 0 ≤ F ≤ G(M)
tömning      F ← F · exp(−dt / τ')     τ' = τ · (1 − aD/2), också under sömnen
intag        högst G − F efter tömningen, och högst energibehovet
```

Över ett dygn i jämvikt blir genomflödet `G / τ'` per tid, som i dag. Men
tarmen fylls under dagen och töms under natten, och morgonens intag fyller
upp det natten tömt. Två val:

- **(A) Fyllnaden som tak, smältningen kvar vid intaget.** *Rekommenderat
  som första steg.* Fyllnaden är bara ett tak på intaget, och födan
  assimileras när den äts, som i dag. Energin krediteras alltså i
  storleksordningen en halv uppehållstid för tidigt, vilket reserven
  jämnar ut. Ingen materia ligger i tarmen, så näringsbalansen och
  invarianterna är orörda.
- **(B) Smältningen när födan lämnar tarmen.** Tarmens innehåll med sin
  sammansättning blir en egen pool, och assimilationen sker i takt med
  tömningen, också under natten. Det är fysiologiskt riktigt men rör
  kroppens energibok, kvävet och invarianterna (tarmens innehåll är en ny
  pool).

*Vid dygnstick* är ticken längre än uppehållstiden, och genomflödet räknas
kvasistatiskt som i dag. Banan blir då bitlik, och tillståndet gäller bara
när `dt < τ'`.

*Intagstakten* (Shipley, `phenotype.intagstakt_kg_min`) tas inte med i
första steget. Den räknas bara i skuggan, där den gav för låga tal (0252),
och utan den fylls en tom tarm inom en timme.

**Beslutat 5 december (användaren): form A. *Byggt* i 0392, *Mätt*.**
- `Agent._tarm_F` är fyllnaden, och djuret äger den.
- `Agent.tarm_tom` tömmer tarmen i början av varje tick
  (`Population.step`, efter nattens läge och före allt som läser taket).
- `tarmtak_kg` ger `G − F`, och `_perform_feeding` fyller tarmen med det
  som äts.
- Allt gäller bara när ticken är kortare än ett dygn, så banan är bitlik
  vid dygnstick.

*Mätt med timtick och sömn* (`runs/p0392`, `oppen6` frö 1–8, 150 dygn,
mått från dygn 30):

```
                                   HEAD utan sömn   0391 sömn   0392 tarmen
assimilerat g per djur och dygn        33,1           21,7         26,2
assimilerat g per kg kropp (p50)       27,6           17,6         29,4
massa p50, kg                          1,20           1,23         0,89
födslar, summa                          509             39          436
medelbestånd, summa                     631            240          571
```

Vad som binder intaget (frö 1, dygn 30–90, `runs/p0392/binder.py`):

- tarmen 47 % av djurtimmarna;
- inget ätande 46 %, mest natten;
- energibehovet 6 %;
- betet 1 %.

Djuret fyller magen vid gryningen, 12 g första timmen, och äter sedan i
takt med genomflödet, 2 g per timme. Per kilo kropp är intaget återställt.
Att det är lägre per djur beror på att djuren är mindre, och varför de är
mindre är inte utrett.

**Konstanterna ur Müller m.fl. 2013 — *Förslag*.** Källa: *Comp. Biochem.
Physiol. A* 164: 129–140 (`refs/muller-2013.pdf`), 77 arter av
växtätande däggdjur i utfodringsförsök. Där mättes intag, smältbarhet och
uppehållstid för partiklar, och tarmens torrsubstans räknades ur dem. OLS,
`y = a · BM^b`, BM i kg:

```
                       alla (n = 77, tabell 3)      under 10 kg (n = 36, tabell 5)
intag DMI, kg/dygn     0,046 · M^0,763              0,045 · M^0,622
tarmens torrs. DMC, kg 0,029 · M^0,931              0,028 · M^0,909
uppehållstid MRT, h    22,3  · M^0,158              22,8  · M^0,297
smältbarhet aDDM, %    65,5  · M^−0,025             67,5  · M^0,020
```

Kurvaturen är tydlig (tabell 4): intaget skalar lägre hos små arter och
brantare hos stora, uppehållstiden tvärtom. Modellens djur väger 0,05–5 kg,
så kolumnen under 10 kg gäller.

**Tre följder:**

1. **Tarmens fyllnad bekräftas.** `G(1 kg) = 0,028` kg, samma som
   avläsningen ur Clauss m.fl. 2013 figur 6 (0,02–0,04,
   `refs/clauss-2013.pdf`). Exponenten är 0,91, inte 1,0.
2. **Formen saknade smältbarheten.** Müllers ekvation 7 är
   `DMC = DMI · MRT · (aID + 0,5 · aD)`: den smälta delen försvinner längs
   tarmen och tar i medel halva uppehållstiden i anspråk. Taket blir därför
   högre för lättsmält föda. Det ger strukturandelen en ny konsekvens på
   faunans sida, eftersom seg föda fyller tarmen längre. Kontroll vid 1 kg
   och `aD` = 0,675: 0,028 · 24 / (22,8 · 0,66) = 45 g per dygn, mot
   tabellens 45. Ekvationen och tabellen stämmer överens.
3. **Modellens uppehållstid är för kort och har fel ursprung.**
   `retention_time_h` = 20 h · (M/2)^0,25 ger 16,8 h vid 1 kg och 20 h vid
   2 kg. Müller under 10 kg ger 22,8 respektive 28,0 h. Exponenten 0,25
   ligger inom konfidensintervallet för små arter (0,22–0,37), men inte för
   hela materialet (0,12–0,19). Med modellens `τ` och Müllers `G` blir taket
   en tredjedel för högt.

**Byggt i 0258 (användarens beslut):** `retention_time_h` = 22,8 · M^0,297 h
ur Müller, tabell 5. Jäsningstakten är omkalibrerad mot samma mål som förut,
26 % jäst fiber vid 2 kg, alltså `FERM_RATE_PER_H` = 0,0107/h, och är
fortfarande en kalibrerad konstant.

**Byggt i 0263**, efter bladen (0261–0262): aptiten är 3,2–6 % av kroppen per
dygn, och tarmen binder i 57–99 % av djurtickarna. Se KRONIKA 0263.

**Mätt (försök 0260, tillbakadraget):** med tarmens tak som enda tak svälter
alla djur ihjäl inom en månad. Vid 0,92 kg och modellens smältbarhet
`aD` ≈ 0,30 ger tarmen 158 kJ per dygn, 0,57 BMR, mot förbränningens 358 kJ,
1,30 BMR. Vid `aD` = 0,65, vad små växtätare äter, blir det 432 kJ. Felet
ligger i födans kvalitet, inte i tarmen: djuren äter plantans medel, som är
ved (strukturandel 0,57–0,68). Urvalet av blad saknas. Se KRONIKA, försök 0260.

**Förbehåll:** intaget är mätt i fångenskap, ofta på pelleterad föda och vid
fri tillgång. Det är alltså intaget vid fri tillgång, vilket är vad taket
ska vara, men på bättre föda än i modellen.

---

## 4. Kvävet i kroppen — *Byggt* (0216, 0222)

```
assimilerat kväve  ->  N_pool (protein), så långt taket rymmer
överskott          ->  deamineras: energin till reserven, kvävet som urea till cellen
N_pool             ->  tillväxt och foster (protein), mjölk (0218)
endogen förlust    ->  Brody, ENDOGENOUS_N_PER_J = 4,8e-10 kg N/J basal (~2 mg N/kcal);
                       ur poolen, annars ur mager vävnad
katabolism         ->  proteinets kväve som urea; återvinns inte till poolen
```

**Tillväxt, foster och mjölk är kvävebegränsade** — Liebigs lag för djuren.
Reserven är kvävefri.

**Poolens tak är ärftligt (0222):** `_T_N_POOL`, 0,01–0,10 av `M`, från den
fria aminosyrapoolen ensam till fri pool plus labil proteindepå. Depån bärs
som vävnad i `M_wet`; vid taket är kroppen 10 % tyngre och basalen 7 % högre.

**Mätt:** före 0222 rymde poolen två tick och 58–80 % av intaget kväve
deaminerades samma tick (`runs/dod`). Efter 0222 nålas locus mot taket, median
0,093 av 0,10 redan i första fjärdedelen — bärkostnaden väger lätt, och taket är
en fysisk gräns. Locus är tills vidare en konstant förklädd till gen.

---

## 5. Kostnaderna — *Byggt*

Alla dräneringar betalas en gång per tick ur reserven (`Body.step`, 2–2D):

```
basal     dt · metabolism_scale · M_carry^0,75 · k_basal · (1 − 0,11 · (1 − u))
compute   dt · metabolism_scale · M_carry · compute_cost · activity
sensing   basal_full · andel(nivå): 0 / 0,73 / 2,60 / 5,00 %           (0232)
rörelse   Taylor, cot_k = 10,7 · M^−0,316 J/(kg·m), på den magra våta massan
termo     det som fattas efter den metaboliska värmen                (0212)
```

**`k_basal = 9,0e6` J per månad och kg^0,75** är Kleibers 3,4 W, omräknat.
Uppmätt 3,42 W·kg^−0,75 över 0,5–4 kg (revisionen).

**`M_carry`** är det kroppen bär: `M_wet()` (mager vävnad, reserv,
kvävedepå) + fostret (0231) + diande ungar (0218) + vapnet
(`vapen_massandel = 0,03 · predation · M_lean_wet`, 0240). Allt buret får
underhåll via Kleiber på summan; ingen egen kostnadskonstant. **Rörelsen,
kroppsdjupet, betesräckvidden och predationens massjämförelse läser bara den
magra massan** (öppet sedan 0215).

**Termoregleringen (0212).** `P_need = K·(Tb_set − Tenv)` med
`K = thermo_k · M_carry^⅔ · (1 − isolering)`; den metaboliska värmen (basal,
compute, sensing, rörelse) täcker först, och bara resten produceras särskilt.
Kroppstemperaturen integreras analytiskt. Isoleringen är späck:
`isolering_max · f/(f + isolering_halv)` med `f = M_slow / M_carry`. Vatten
multiplicerar `K` med `1 + water_heatloss_gain · submersion`. Överskottsvärme
avges fritt — modellen har inget övre regleringssvar. Byggarbetets värme ingår
inte.

**Mätt:** termo/basal 0,50–0,53 → 0,02–0,03 i `f6-256` (0212, `runs/p212`).
Sinnena landar på nivå 1 i tre frön av tre (baslinjen efter 0232).

**Kvar:** `K` är ~0,55 × Herreid & Kessels allometri, och `isolering_max`,
`isolering_halv` härleddes mot termokostnaden före 0212 och är inte
omprövade. `compute_cost` skalar med `M^1` och med aktiviteten, ~2–3 % av basal
(revisionen M8).

---

## 6. Reserven — *Byggt* (0189, 0193, 0213, 0216)

- **Taket** `E_cap = reserve_cap · M_lean_wet`, `reserve_cap` ärftlig
  0,5e6–1,1e7 J per kg **våt mager** massa, alltså 1,5–25 % kroppsfett.
- **Intaget fördelas i energi** efter `fast_frac` (0,50–0,95): den andelen
  till glykogen, resten till fett. Ett kilo glykogen väger nio gånger mer per
  lagrad joule, vått räknat — det är axelns kostnad.
- **Uttaget:** glykogen först, fett med tak. Taket är
  `mobil_max_x_basal = 2,0 × basal` per tick och **delas av alla strypta uttag
  i ticken** (`_slow_mobil_used`, 0213). Byggande och överföring tas ostrypt
  (`strypt=False`); tillväxtens och fostrets byggarbete anropar i dag med
  standardvärdet och **stryps alltså** (revisionen A6, öppet).
- **Överskottet** över taket oxideras i slutet av steget (`E_overflow`).

**Mätt:** med taket per anrop tog fyra anrop 7,7 × basal per tick (0213);
efter rättelsen exakt 2,0. Tio procent av dödsfallen sker med fett kvar,
eftersom taket binder vid hög dränering (öppen rad efter 0193).

---

## 7. Tillväxt och syntes — *Byggt* (0191, 0216)

Tillväxten är **diskretionär**: den körs efter underhållet och katabolismen
och får bara ta av det som återstår (3B). Grind på reservfyllnaden,
0 under `growth_R_min = 0,30` och full över `growth_R_full = 0,60`. Takten är
tillväxtkurvans derivata (`growth_rate`, samma kurva som `expected_mass`), mot
`M_target`, oberoende av ålder.

- **Materialet är protein ur kvävepoolen**, `(1 − s)` per byggt kilo; askan
  följer med utan källa.
- **Syntesarbetet** är `E_labile · (1/anabolism_eff − 1) = 3,99 MJ` per kg
  byggd torrsubstans, `anabolism_eff = 0,70` (0191). Härledningen antar att
  reserven är ren labil massa à 9,3 MJ/kg — **en premiss som föll i 0216**.
  Talet är i dag en konstant med inaktuell härledning. Verkliga
  inlagringskostnader (~24 MJ per kg protein, ~13 per kg lipid, ~1 per kg
  glykogen) är delpatch 1e och inte byggda (avsnitt 13).
- Samma `E_synt` används av fostret, reparationen och omsättningsflödet.

---

## 8. Svält, katabolism och kondition — *Byggt* (0180, 0193, 0194, 0214, 0230)

Räcker reserven inte kataboliseras mager vävnad ned till `M_min`
(0,01 kg våt). Proteinandelen oxideras med `catabolism_eff = 0,90` till
glykogen, kvävet går ut som urea, askan lämnar modellen. Skada
`k_cat_dmg · dM/M`, `k_cat_dmg = 0,05` — katabolism är nästan inte skada,
eftersom `dD_starve` redan mäter utfallet.

**Referensen för avmagring är kroppens egen topp** `_M_peak`, med avklingning
`M_peak_tau = 12` månader (p179, 0180):

- **dödströskel** `M ≤ M_waste_frac · M_peak`, `M_waste_frac = 0,65` (0194);
- **svältskada** `starve_damage_gain = 0,025/mån` gånger en ramp mellan
  `starve_mass_ok_frac = 0,85` och `starve_mass_crit_frac = 0,65`;
- **kondition** `weakness()` med samma ramp (0230), ägd av
  `styrning.massunderskott`. Den sänker farten (`v_weak_min = 0,25`) och
  reparationen (`rep_weak_min = 0,20`).

`_svalt_andel` är andelen av underhållet reserven inte räckte till;
underskottsflaggan tänds över `underskott_min = 0,01`.

**Kvar:** `dD_starve` kan inte döda på egen hand (40 månader vid full svält);
svälten dödar genom massan. `M_peak_tau` är längre än medianlivslängden.

---

## 9. Reproduktionens kroppsdel — *Byggt* (0214, 0218, 0224, 0231)

*Parning, kullstorlek, avsvalning, kön och säsong: `docs/design-regleringen.md`.*

- **Fostret byggs efter underhållet (0214)**, bara när underhållet är fullt
  betalt. Material är protein ur poolen; saknas det får modern katabolisera
  egen vävnad med vanlig skada, men bara strikt ovanför dödströskeln. En
  avstannad graviditet avbryts aldrig (ingen resorption, öppet).
- **Fosterbyggets takt** `gest_rate = 0,085 · (M_lean_wet/1,2 kg)^0,75`
  kg/mån (0224). Med fostermassa ∝ M blir dräktigheten ∝ M^0,25.
- **Fostret bärs (0231)** i `M_carry`; dess underhåll faller ut ur Kleiber på
  summan. Ingen `gestation_P_overhead` — den vore samma vävnad två gånger.
  `E_out_gest_overhead` står kvar som noll i ledgern.
- **Laktationen (0218):** mjölk efter kaninmjölk (40 % protein, 45 % fett,
  15 % laktos av torrsubstansen, 26,4 MJ/kg TS), `MILK_EFF = 0,65`, högst
  2 × moderns basal, aldrig under 10 % av hennes reservtak. Ungen bärs i
  `M_carry` och avvänjs vid 25 % av sin vuxenmassa, med 0,6 · `A_mature` som
  tidsspärr.
- **Födseln:** golvet `M_birth_min = 0,02 kg` betalas av bäraren ur
  kvävepoolen och reserven. Startreserven är `child_E_fast/slow` (0,05–0,40)
  av `E_cap_per_M = 1,4e6 · M_ungen` — **inte** av ungens ärvda `reserve_cap`
  (öppet). Därtill `repro_cost · E_cap()` (0,01–0,05 av moderns tak).
- **Döden:** kadavret är `M + reserv + foster + N_pool` torrt, med massviktad
  askandel; kväveöverskottet mot världens konstanter mineraliseras direkt i
  cellen (0216).

**Mätt:** ungarna växer 6–9 gånger medan de dias, men laktationen vände inte
rekryteringen (0218). Fostret som buren massa: full kull var 128 % av moderns
kropp, buren gratis före 0231.

---

## 10. Skada, omsättning och åldrande — *Byggt* (0225–0229)

### Två flöden

**Omsättningen ligger inom basalen.** Kleiber innehåller proteinomsättningen;
en egen post ovanpå vore dubbelbokföring.

```
Φ   = 0,11 · basal / (M · E_synt)                  kroppar per månad
u   = min(1, repair_capacity · e^(−0,15 · W))       utförd andel
out_basal ·= 1 − 0,11 · (1 − u)                     den som snålar betalar mindre
dA  = dt · Φ · (1 − u · (1 − 0,0031))                irreversibel skada
```

- `TURNOVER_SHARE_BMR = 0,11`: energiandelen (10–25 % av BMR) och uppmätt
  fraktionell syntestakt (2–3 %/dygn) skär varandra vid 10–12 %.
- `IRREPARABLE_FRAC = 0,0031` är **kalibrerad** mot maxlivslängd: `A = 0,5` vid
  150 månader för en tvåkilos växtätare.
- `Φ ∝ M^−0,25`, så **livslängden går som M^0,25 utan att någon exponent skrivs
  in** (0226 ersatte rättelse 3 i storleksrevisionen).
- `Φ` följer **basalen**, inklusive allt buret (reserv, foster, ungar, vapen),
  men **inte** rörelse, termo eller compute. Skissens påstående att "arbete
  åldrar" är inte byggt.
- `repair_capacity` är **dimensionslös**, andel av behövd omsättning,
  0,95–1,60 (0227). Golvet 0,95 är den snabbaste klocka som låter
  medianindividen mogna och bära en kull.

### Den akuta skadan `D`

```
dD_eff     dt · k_damage · susc · (1 + 1,2 · e_lack) · frail · effort · starve_stress
dD_met     dt · stress_per_drain · (dränering/basal) · starve_stress
dD_starve  avsnitt 8
dD_cold    dt · cold_damage_gain · nedkylningens styrka
dD_cat     avsnitt 8
anfall     phenotype.skada_per_anfall, se avsnitt 11
```

`k_damage = 0,06`; `susceptibility` 0,70–1,40, `stress_per_drain` 0,01–0,05,
`frailty_gain` 0–3 (tak 1,0) är ärftliga. **Reparationen** lagar
`D` med tak `R_max = repair_capacity · e^(−0,15 · W)` (samma locus som
omsättningen), driven av smärtan `P`, aldrig mer än som är trasigt (0196), och
kostar `M · E_synt / η` per enhet `D` med `η = e^(−0,1 · W)`.

**Slitaget** `W` tickar med `wear_a0 = 0,12` per månad plus `wear_aD = 0,002`
gånger skadetakten. `W` är biologisk ålder.

### Vad skadan gör

`funktionell_andel() = 1 − (D + A)/D_max` sänker **marschfarten och
bansträckan**, alltså betesytan (0229):

```
skada upp -> fart ned -> bansträcka ned -> betesyta ned -> svält
```

`move_factor() = avmagring · funktionell_andel()` gatar den riktade färden;
bansträckan läser bara `funktionell_andel()`, så att avmagringen inte räknas två
gånger.

**Döden:** `D_raw + A ≥ D_max = 1` (skada), `M ≤ 0,65 · M_peak` (svält), eller
stokastisk hazard `death_h_D · D/D_max` med `death_h_D = 0,01`;
`death_h_base = death_h_age = 0` — **ingen programmerad åldersdöd**.
Dödsorsakerna i `death_cause`: `damage`, `starvation`, `hazard`, predation och
försvar (regleringen), samt vakterna.

### Mätt

- **Före 0226** var systemet inflödessvultet: skadeinflödet 0,0013/mån mot
  reparationstak 0,10–1,50, `D` median 0,0000 i 150 månader, svält 3 188 av
  3 192 dödsfall (`runs/p224-lang`). Instrumentet i 0225 visade att taket band
  i 100 % och skadan själv i 95,5 %; energin band aldrig.
- **0226:** Φ = 0,945/mån, u = 0,990, skadedöd 0,2 → 17,7 %; `repair_capacity`
  0,863 → 1,281, ett inre optimum.
- **0229:** åldersspecifik dödsrisk stiger monotont efter ungdomsfasen,
  0,102 → 0,157 → 0,236 → 0,313 per månad (9–12 till 24–60 mån), mot platt i
  p224. **Gompertz-formen är ett utfall.** Skadedödens andel 4,7 %; åldrandet
  dödar genom svälten.
- **Baslinjen (efter 0232, tre frön, 150 mån):** `repair_capacity` 1,30–1,50
  i alla tre — optimumet är reproducerbart (också 1,21 i 0227 och 1,25 i
  0230).

---

## 11. Vapnet som vävnad — *Byggt* (0240, 0241)

`predation` är vapnets storlek och tändernas skärpa. Kroppens del:

- vapenvävnaden `0,03 · predation · M_lean_wet` bärs i `M_carry` (Kleiber och
  värmeledning). `vapen_massandel = 0,03` är **förankrad** i käkmuskulatur,
  skalle och tänder hos kattdjur och hunddjur, osäker på en faktor två;
- vapnet finns **inte** som massa i bokföringen: bygget, kvävet, kadavret och
  rörelsekostnaden räknar det inte;
- fiberjäsningen gånger `1 − predation` (avsnitt 3).

**Skadan i ett anfall** (`phenotype.skada_per_anfall`, 0242/0245) är
`D_max · (1 + 9·vapen)/10 · M_angripare/M_mottagare` och landar i mottagarens
`D`. Formen och dess förankring ägs av `docs/design-regleringen.md`, där den
läses (predation, försvar, strid om betet).

**Mätt (0241):** vapnet selekteras nedåt i tre frön av fem; före 0241 syntes
kostnaden (~2 % av basalen) inte mot driften (0240).

---

## 12. Tidsskalan, parameterklasserna och fällorna — *Beslutat*

**Tidsenheten är månader**; ticken är ett dygn sedan 0250 (`world.DYGN`), före
det 0,02 månader. Tidsenheten valdes så att
livstidsomsättningen hamnar i det biologiska intervallet 30–100; med
Kleibers M^−0,25 **väljer tidsenheten kroppsmasseskalan** — månader ger djur på
några kilo, dygn skulle ge milligram. `year_len = 12`.

**Fyra klasser vid enhetsbyte:**

- **A, fysikaliska takter** (`k_basal`, `eat_rate`, tillväxt, termo,
  hjärna): skalar, och delkostnaderna ställs mot den nya `k_basal`.
- **B, livshistorietakter med dimensionen 1/tid** (skada, hazard,
  utmattning): behåller sina tal, eftersom `D_max = 1` är en dimensionslös
  livstidsbudget. Ett tal med dimensionen 1/tid² är inte skalfritt.
- **C, dimensionslösa, per massa eller per energi**: rörs inte — men ett
  C-tal vars härledning innehåller ett A-tal måste räknas om (så föll
  `growth_E_per_kg` en faktor 399, 0191).
- **Stokastiska termer skalar med √dt.**

**Fällor som kostat tid och inte ska göras om:**

1. En stock är inte en takt (`E_cap_per_M` mot dräneringarna; `drain_rate`
   normeras mot basalen, inte mot reserven).
2. Snabb dynamik integreras analytiskt vid långa tick (kroppstemperaturen
   sköt till −180 °C med explicit Euler).
3. Diskretionära utgifter får inte ligga bland de obligatoriska (tillväxten
   före 0191, fostret före 0214).
4. Ett överskott måste ha någonstans att ta vägen (reservtaket är ärftligt).
5. Aptit mäts inte mot en kapacitet som krymper med underskottet.
6. Ett inflöde som repareras bort samma tick syns inte alls (`D` = 0 i 150
   månader före 0226).
7. En konstant kalibrerad vid en kroppsstorlek är massfri och gynnar det
   lilla djuret (avsnitt 13).
8. En absolut konstant förklädd till kondition är ett storleksmått (`M_crit`,
   0230).
9. **En konstant som referensen flyttat ifrån.** `E_labile = 9,302 MJ/kg` var
   våt kroppsvävnad och reservens täthet. Sedan 0216 är den ingetdera men
   läses fortfarande som omräkningstal: syntesarbetet (avsnitt 7),
   aptitens utrymme och förbrukning (`onskat_intag_kg`, `_kg_ut_forra`),
   betets värde och födovalet. Katabolismens behovsomräkning (`Body.step`
   sektion 3) begärde vävnad för 9,3 MJ/kg protein medan `_catabolize` ger
   17,2, så ~1,85 gånger för mycket bröts ned och överskottet lades i
   glykogenet. *Rättat i 0477:* behovet räknas med proteinets täthet. I
   `oppen6`, tre frön och ett år, minskade den katabolerade massan med 29 %
   och svältdöden med 16 % (81 → 68). `E_loss_catabolism` räknas med samma
   täthet sedan 0478 (före den var posten alltid noll).

---

## 13. Storleksskalningen — *Mätt*, delvis *Byggt*

Revisionen efter 0222 fann att **varje härledd term skalar rätt och varje
konstant kalibrerad vid en kroppsstorlek är massfri — och alla sådana gynnade
det lilla djuret.** Ingen term gynnade artificiellt det stora.

| term | modellen | biologin | status |
|---|---|---|---|
| basal | M^0,75 | Kleiber | rätt |
| värmeledning | M^⅔ | yta | rätt |
| transportkostnad | M^−0,316 | Taylor 1982 | rätt |
| marschfart | M^0,2 | M^0,17–0,24 | rätt (0219) |
| reservtak, kvävepool | M^1 | M^1 | rätt |
| uppehållstid | M^0,25 | Jarman–Bell | rätt |
| mjölktak, endogent kväve | M^0,75 | — | rätt |
| sinnenas kostnad | M^0,75 | Jerison | rätt (0232) |
| **födosökets bansträcka** | M^0,25 | Garland 1983 | **rättad 0223** |
| **fosterbyggets takt** | M^0,75 | — | **rättad 0224** |
| **åldrandets takt** | M^−0,25 | — | **följer ur Φ sedan 0226** |
| **mognadsåldern** | fritt locus 5–20 mån | M^0,25 | **öppen** (rättelse 4) |
| synvidden | ärftlig nivå, massfri | växer | öppen, hör till perceptionen |
| munkapaciteten | `eat_rate` massfri | M^0,71 (Shipley) | öppen, binder inte i dag |
| födelsegolvet | `M_birth_min` absolut | — | öppen |

Kvar av det mätta: **dvärgarna svalt inte** i p222 (svält 0,6 %, metabol
stress 81,7 % av skadeinflödet) — de når sitt program exakt, programmet var
litet.

**Mätt:** efter 0223 föll betet per kg djur 31,8 → 14,2 och överskjutningen
försvann (`runs/p223`); efter 0224 vände storleksglidningen, `M_target`
steg i stället för att falla (`runs/p224`). **Men `M_target` är inte
reproducerbar:** baslinjen gav 1,38 / 2,26 / 2,82 i tre frön, så varje
slutsats om jämviktsmassan ur ett enskilt 36-månadersfrö — 0224:s 3,01,
0230:s 1,57, 0231:s 2,97, 0232:s 2,10 — är obekräftad.

**Beslutat:** drivs massan mot golvet när alla termer skalar rätt är litenhet
svaret i den här världen och står som resultat, inte som något att rätta bort.
Ingen motkraft byggs.

---

## 14. Revisionernas fynd

*Revisionen av faunans balans, 19 sep (HEAD 8accae8, `runs/rev-fauna`). Fynden
som är rättade står med patch; de öppna står också som rader i KRONIKA.md eller i
avsnitt 15.*

| fynd | innehåll | status |
|---|---|---|
| M1 | termoregleringen räknade inte den metaboliska värmen | rättat 0212 |
| F1 | växtföda gav en tredjedel av sin energi | rättat 0217 |
| M3 | fettet hade våt vävnads energitäthet | rättat 0216 |
| M5/L1 | mobiliseringstaket per anrop | rättat 0213 |
| A6 | byggarbetet tas strypt; ingen kontroll att det betalades | kontrollen finns (bygget krymps till det betalda); strypningen **öppen** |
| L2 | dräktigheten före moderns underhåll | rättat 0214 |
| L3 | kullen läcker massa, reserv och kväve när store:n är full (`except RuntimeError: break` efter att gåvan betalats) | **öppen** |
| F3 | floran värderas ur den egna cellen men betas ur grannskapet | **öppen** |
| F4 | betningen skriver faunans `store.energy` och `store.mass` | **öppen**, latent |
| M4 | kroppstemperaturen startar på börvärdet och får ingen värme första ticken | **öppen** |
| F2 | intagstaket massfritt, `eat_rate · dt` = 1,8 kg per tick; aptiten blandar stock och takt | **öppen**; utrymmet begränsar sedan 0189 |
| L4/M7 | reproduktionen nästan gratis | rättat: laktation 0218, fostret bärs 0231 |
| L5 | dräktighetstakten absolut | rättat 0224 |
| L6 | nyfödda klarar sig själva med ~3 ticks reserv; utrustas mot `E_cap_per_M` | självförsörjningen rättad 0218; utrustningen **öppen** |
| L7 | kullen kan väga mer än modern (133 %) | **öppen**; kostar sedan 0231 |
| L8 | kostnader skalar med lagringskapaciteten | anfallet rättat 0243; `repro_cost · E_cap()` och parningens `0,05 · E_cap()` **öppna** |
| F5 | kadaver utan funktionell respons | **öppen** |
| M2 | sensingen gratis | rättat 0232 (sju tiopotenser, inte sex) |
| M6 | katabolismens förlust exkreterades | rättat 0216 (förlusten är värme, askan lämnar modellen) |
| M8 | hjärnkostnaden skalar med fart | **öppen**, 2–3 % av basal |
| I1 | poploggens energi var ögonblicksbilder | rättat 0210 |
| I2 | enhetsetiketter från sekundskalan (`k_basal # [W]`, `eat_rate # kg/s`, `gestation_growth_kg_per_s` m.fl.) | **öppen** |
| I3 | döda parametrar (`E_bio_J_per_kg`, `repro_cooldown_s`, `attack_energy_gain`, `birth_*`, `M_repro_soft`, `E_repro_soft`, `median_age_s`, `carcass_yield`, `E_rep_min`, `store.repro_capacity` för fauna) | **öppen**; matsmältningsformeln i den gamla referensen rättad (2be959e) |
| utgångsläget | startdjuren med 6 % reserv, 14 av 80 svälter inom en månad | **öppen** |

**Revisionens slutsats som står:** bokföringen var korrekt, storheterna var
det inte. Tre felaktiga storheter — termo, växtfödans energi, fettets täthet —
förklarade femfaldigt ätande; alla tre är rättade. Faunan bär sig sedan
0219–0224 i `f6-256` i ett frö av tre över 150 månader; utdöendet i de andra
två är parningsmisslyckande, inte svält (baslinjen; regleringens område).

**Storleksrevisionens rättelser:** 1 → 0223, 2 → 0224, 3 → utgick, ersatt av
0226, 4 **öppen**, 5 (synvidd, munkapacitet) **öppen**.

---

## 15. Serien sammansättning och vatten: det som inte byggts — *Förslag*

*Genomgången och beslutad i form 19–20 september; ingenting nedan är byggt.
Konstanterna är storleksordningar och avgörs vid byggandet.*

**1e. Verklig inlagringseffektivitet.** Protein k ≈ 0,5, fett k ≈ 0,75,
glykogen k ≈ 0,95 — ~24, ~13 respektive ~1 MJ per kg — i stället för dagens
`E_labile`-härledda 3,99 MJ/kg för all vävnad och gratis lagring i reserven.
Byggvärmen räknas i termoregleringen. Fostrets underhåll löstes annorlunda än
skissen föreslog (0231, avsnitt 9). Gör djuren dyrare; värmeökningen efter
måltid är 10–30 % av intaget i verkligheten. Ersätter `E_labile` i syntesen,
omsättningen och reparationen (fälla 9).

**4. Djurens vätskebalans.** Kroppsvattnet som tillstånd; in: dryck ur
vattenceller, födans vatten, metaboliskt vatten (1,07 kg per kg fett, 0,41 per
kg protein, 0,56 per kg kolhydrat); ut: avdunstning, urin som bär urean,
spillningens vatten. En förlust på 10–20 % av kroppsvattnet dödar.
Vattenbalansens invariant utvidgas till organismerna. Förutsätter växternas
vatten (steg 3, `docs/vaxternas-livscykel.md`) för födans vatten.

**5. Törsten som anspråk** bredvid hungern; djuren söker vatten.

**6. Avdunstningskylningen**, ~2,4 MJ per kg vatten: i värme blir kylningen en
vattenkostnad och ger termoregleringen det övre svar den saknar.

**Principen gäller:** varje nytt fält får en läsare i samma patchserie.
**Faunans livskraft mäts efter varje steg;** dör djuren ut med rätt fysik är
det en annan mekanism som saknas.

### Andra öppna mekanismer i kroppen

- **Hunger som ser kvävet.** 38 % av ungarnas tick är energirika men
  kvävefattiga (`runs/dod`).
- **Kostens avvägning på fiberjäsningen**, inte på den lättsmälta delen
  (avsnitt 3; se `docs/design-regleringen.md`).
- **Kadavrets fett och protein** som föda med sin egen kemi.
- **Resorption** av en avstannad graviditet.
- **Mognadsåldern kopplad till vuxenmassan** (`A_mature` som förskjutning kring
  `M_target^0,25`).
- **Flytkraften som tillstånd** ur fettets andel, och en vattennisch som gör
  späcket värt sin massa — vatten är i dag rent minus för djuren.
- **Reserven i rörelsen**, kroppsdjupet och predationens massjämförelse.
- **Startdjurens reserv och askandel.**

### Benens längd

Ett ärftligt drag för benens längd vid given massa ger nytta i
transportkostnaden (avsnitt 5) och kostar blodtryck, alltså hjärtats
andel av basalen. Förslaget och källorna står i `docs/djurens-anatomi.md`
6.

---

## 16. Låsta beslut — *Beslutat*

1. **Torrsubstansen bär kemin; den våta massan bär fysiken** och härleds.
   Kemin beror inte på hur törstig organismen är.
2. **Näringen är kväve** i djurens kemi; fosfor delas inte ut förrän en fråga
   kräver det (ben, kvävefixerare), eftersom det kostar en dubblerad
   invariant och en omkalibrering av 0202.
3. **En gemensam jäsningsform**; förmag och baktarm skiljs inte.
4. **Ligninets andel härleds ur `s`**; ingen ny axel.
5. **Buren massa är buren massa**: reserv, kvävedepå, foster, ungar och vapen
   får underhåll via Kleiber på summan, aldrig via en egen overheadkonstant.
6. **Omsättningen ligger inom basalen**; åldrandet är dess irreparabla rest,
   inte en kalenderklocka.
7. **Åldrandet dödar inte, det gör djuret sämre.** Ingen programmerad
   åldersdöd; `death_h_age = 0`.
8. **Avmagring mäts mot kroppens egen topp**, aldrig mot ett genetiskt löfte.
9. **Diskretionärt efter obligatoriskt:** underhåll, foster, egen tillväxt.
10. **Ingen motkraft mot storleksglidningen.** En massfri konstant låts följa
    kroppen; blir litenhet svaret står det som resultat.

## 17. Falsifierat

- **Svältskada mot `expected_mass(age)`** (p179): gjorde tillväxtkurvan till
  ett löfte; `A_mature` rusade mot golvet, `M_target` uppåt, tre frön av tre
  dog ut.
- **Åldrande som kalenderterm** `dD_age = k_age1 · ålder`: nollställdes av
  reparationen varje tick och var en andra klocka; borttagen 0226/0228.
- **`repair_E_per_D = 2,0e6 J` som konstant** (fittad, massfri): 41,5 % av
  basalen för minsta kvintilen mot 3,5 för största; 77 % av energin köpte
  ingenting (0196).
- **Bansträckan läser hela `move_factor()`** (första försöket i 0229):
  medianlivslängden föll till 1,03 månader, eftersom `weakness()` då var ett
  dolt storleksmått.
- **`gestation_P_overhead_per_kg`**: samma vävnad två gånger när fostret bärs
  (0231).
- **Förnan som föda** (0197): 81,8 % av intaget var förna som inte är mat.
- **Fettets mobilisering mot depån** i stället för mot ämnesomsättningen
  (0193): djur dog med fett kvar.

## 18. Vad som inte görs

- **Mikronäring och mineraler** som valuta; askan förblir utan källa.
- **Separata förmags- och baktarmsjäsare.**
- **En egen dödsväg för ålderdom.**
- **En regel som straffar att inte nå den programmerade storleken**
  (falsifierad, p179).

## 19. Mätpunkter

| mätpunkt | målvärde | status |
|---|---|---|
| energiledger per individ och tick | drift < 1e-12 relativt | håller |
| populationens energi | rest ~1e-14 | håller, 9e-15 (0210), ≤ 2e-12 (0217) |
| näringsinvarianten | < 1e-6 relativt | håller, 8e-9 |
| smältbar energi per kg torrt bete | ~10 MJ | 7,6 (0217) |
| intag per kg djur och dygn, torrt | 5–6 % för en betare på 2 kg | **omätt** efter 0217 |
| termo/basal vid 15 °C | nära 0 | 0,02–0,03 (0212) |
| fettandel av våt massa | 5–15 % för en liten icke-dvalare | 4–12 % (0216) |
| jäst fiberandel vid 2 kg | 15–25 % | 26 % (härlett, 0217) |
| kvävepoolens locus | inre optimum | **nej**, nålat vid 0,093 av 0,10 (0222) |
| dödsfall av skada/åldrande | skilt från noll, men underordnat svälten | 4,7 % (0229) |
| åldersspecifik dödsrisk | stigande efter ungdomsfasen | ja, 0,10 → 0,31 per mån (0229) |
| `repair_capacity` | inre optimum, reproducerbart | ja, 1,21–1,50 i sex körningar |
| `M_target` | reproducerbar mellan frön | **nej**, 1,38–2,82 (baslinjen) |
| massfria konstanter som borde skala | 0 | mognadsåldern, `eat_rate`, `M_birth_min` |
| `E_labile` som omräkningstal i kroppen | bara som bärare av strukturandelen | **åtta ställen** i `agent.py` (katabolismen rättad i 0477), varav ett (`_digest`) är bäraren |
| djurens vatten som storhet | vätskebalans med invariant | **ej byggt** |
| döda parametrar | 0 | **elva** (I3), oförändrade |
