> **Arkiverat 25 september 2026.** Gällande: `docs/synens-axlar.md`. Historik, inte sanning.

# Mätning — sensingen mot rörelsen

*September 2026. Underlag för patchserien efter 0234. Mätprotokoll, inte
designbeslut; designen ägs av `docs/synens-axlar.md`.*

Systerdokument: `docs/synens-axlar.md` äger perceptionens axlar och
kostnadsmodell, `docs/rorelsens-arkitektur.md` handlingen.

---

## Varför mätningen gjordes

Baslinjen (dba6f9a) visade att faunan dör ut genom parningsmisslyckande, och
0233–0234 att bara 0,88 procent av redo-tickarna har en behörig partner inom
parningsradien. Uppvaktningsbromsen, som skulle få paren att dröja kvar, tog
inte; se falsifieringen i `TODO.md`.

Frågan blev därför en annan: **ser djuren varandra alls?** Pingschemat sattes i
0102 (augusti), när djuren gick kortare steg. Sedan 0219 går de ungefär tre
cellbredder per tick mot en synvidd på 7–12.

## Hur det mättes

Två prober och fyra experiment, allt utanför trädet. Proberna hakar i passen
med monkeypatch och ändrar inte banan: populationerna blev identiska med
baslinjens (533, 635 och 343 djur vid månad 30).

- `runs/p235/probe_parning.py`: parningsflödet per redo-tick, med roll, träff,
  sittande anspråk, orakelavstånd till närmaste komplementära partner och
  episoder inom parningsradien.
- `runs/p235/probe_sensing.py`: synepisoder per ordnat par (observatör, mål)
  med målet inom observatörens synvidd `ray_len_front`, samt pingintervall,
  steglängd och tidtagning av sensingens delar. `sens2_s1.log` är den giltiga
  körningen; de tidigare `sens_s*.log` antog att parningsläget gav full
  räckvidd, vilket det inte gör.

Scenariot är `f6-256` med frö 1–3, ren HEAD 0234. Proberna kördes i 1 500 tick,
alltså till populationstoppen; experimenten i 7 500 tick, 150 månader.

## Vad proberna visade

### Pingschemat

`_update_sensing_schedule` har tre lägen:

```
artfrände nära   intervall alert..idle efter avstånd, räckvidd  j_det + 3
föda nära        intervall 3,                         räckvidd  3 celler
ingenting        intervall 10,                        räckvidd  full
```

Föda nära (`B0 > 0,15`) gäller nästan jämt i en frodig värld. **71 procent av
pingarna har intervallet 3**, och tomgångsläget med intervall 10 förekommer
knappt. Normaltillståndet är alltså en ping var tredje tick med **3 cellers
räckvidd för artfränder**, inte den synvidd på 7–12 som `ray_len_front` anger.

Räckviddstaket är en rest från strålmodellen, där det sparade strålmarsch.
Sedan 0085 hämtar `_acquire_neighbours` kandidater ut till `r_top` oavsett
tak och filtrerar efteråt. Taket sparar alltså ingen beräkning.

### Synepisoderna

Frö 1, 1 500 tick:

```
                         antal      ping   ping som når   målet blev
                                             målet          träffen
alla                   412 976      67 %       24 %           6 %
parbara par              3 164      65 %       28 %          20 %
par som når <= 3 celler 130 339     87 %       58 %          16 %
```

En episod är sammanhängande tick med målet inom observatörens synvidd.
Medianlängden är 3 tick, och 19–25 procent varar en enda tick. Mediansteget
är 2,8–3,0 celler.

**Den största förlusten är räckviddstaket, inte pingtakten:** två av tre
episoder får en ping, men bara en av fyra en ping som når målet.

Med fast kadens `k` och slumpfas är sannolikheten att en episod av längd `L`
får minst en ping `min(1, L/k)`. Över episodfördelningen ger det:

```
k       1      2      3      5     10
alla   1,00   0,88   0,76   0,59   0,36
```

### Parningsflödet

Tre frön, 1 500 tick:

- **Rollerna upprätthålls inte när parningen verkställs.** 52–64 procent av
  parningarna sker mellan djur med samma roll. `_try_mating` läser aldrig
  `_bearare`, och om två icke-bärare parar sig blir initiativtagaren dräktig.
  Kommentaren hänvisar till en `_find_best_mate` som inte längre finns.
- **Partnerkanalen väljer villiga oavsett roll.** I 36 procent av redo-tickarna
  finns en redo komplementär partner inom 12 celler, men träffen pekar på en
  sådan i bara 7 procent. I 8–12 procent pekar den på ett djur med samma roll,
  och i 38–51 procent på ett som inte klarar den hårda grinden.
- **Parningslägets tvång är död kod.** Grenen `if self._mating_mode: m_eff =
  m_full; self._sense_cd = 0` i `build_inputs` körs först efter cachevägen, och
  schemat skriver sedan över kadensen. `_acquire_neighbours` läser dessutom
  `_sense_m_eff` innan `build_inputs` körs, så inte ens räckvidden når fram.
- **Parningen förlorar arbitreringen inom parningsradien.** Se falsifieringen
  av uppvaktningsbromsen i `TODO.md`.

### Kostnaden

Sinnenas energikostnad dras per tick ur basalen (0232) och beror inte på hur
ofta djuret pingar. **Pingtakten har alltså ingen biologisk kostnad** och är i
dag en ren prestandaheuristik, trots motiveringen i 0102 att "sensing kostar
energi, så avvägningen finns redan". `docs/synens-axlar.md` föreslår en
aktiveringskostnad per ping; den finns inte.

Beräkningskostnaden, uppmätt med proben i tidtagningsläge:

```
full ping       ≈ 70 µs   (sektorpercept 18, grannsökning 20, build_inputs 32)
cacheväg        ≈  5 µs
```

## Facitexperimenten

Fyra varianter, var och en i en egen worktree på 0234. Diffarna ligger i
`runs/sens-A` till `runs/sens-D` som `experiment.diff`:

```
A   alla pingar varje tick, full räckvidd               facit
B   full räckvidd, pingtakten orörd
C   B + djur i parningsläge pingar varje tick           låsning
D   C + partnerkanalen kräver komplementär roll         låsning på rätt mål
```

Parningar per 1 000 redo-tick. Måttet är mindre känsligt för boomens storlek
än antalet födda:

```
              frö 1   frö 2   frö 3    µs per agenttick
baslinje        7,8    11,9     9,4         27,8
B              13,7    20,3    12,5         26,0
C              12,1    17,9    17,8         29,9
D              23,4    24,3    15,4         36,1
A              20,7    18,0    20,6         66,9
```

Populationen över 150 månader:

```
            topp                  födda                   utdöd (mån)
baslinje    520 /   662 /  401    2 337 /  3 705 / 1 418   105 / överlever (34) / 106
B           864 / 1 546 /  586    4 011 /  7 493 / 4 013   124 /  83 / 134
C           785 /   770 /  682    3 428 /  5 593 / 2 661   överlever (79) / 116 / 82
D         2 153 / 2 221 /  615   23 999 / 15 156 / 2 637   överlever (57) / 143 / 97
A         1 159 /   961 / 1 164   7 549 /  7 851 / 4 347   150 / överlever (6) / 120
```

Tidtagningen är gjord på frö 1 under 1 500 tick, med tre till sju körningar
parallellt på maskinen. Jämför µs per agenttick inbördes, inte mot `ms/tick` i
andra mätningar.

## Slutsatser

1. **Dagens sensing kostar ungefär halva reproduktionen.** Facit ger dubbelt så
   många parningar per redo-tick som baslinjen.
2. **Räckviddstaket står för en stor del, gratis.** B ligger mellan baslinjen
   och facit utan någon kostnad.
3. **Låsning utan rätt målval tillför inget.** C ligger på B:s nivå; det djur
   som pingar oftare upprepar bara felvalet.
4. **Låsning på rätt mål når facit till en femtedel av facits merkostnad.** D
   ligger över A i två frön av tre, för 8 µs per agenttick mot A:s 39.
5. **Utdöendet är inte löst.** Alla femton körningar följer samma förlopp: en
   boom kring månad 20–30, en krasch och en svans på låg täthet. Bättre parning
   ger en större boom och oftast en längre svans, men kraschen kvarstår. B frö
   2 boomade till 1 546 djur och dog ut redan vid månad 83. Kraschen är en egen
   ekologisk fråga.

## Förbehåll

- Tre frön per variant. Spridningen mellan frön är i flera fall större än
  skillnaden mellan varianter; slutsats 4 vilar på två frön av tre.
- D innehåller fortfarande läckan i `_try_mating`, så en del av dess parningar
  sker mellan djur med samma roll.
- Synvidderna 7/8/10/12 är tabellvärden i `_apply_sense_to_AP`, inte härledda.
  Mätningen säger ingenting om huruvida de är rätt, bara att taket under dem
  inte är det.
- Steglängden jämförs med synvidden men inte med parningsradien under ticken:
  att ett par kan passera varandra *inom* en tick är inte mätt här.
