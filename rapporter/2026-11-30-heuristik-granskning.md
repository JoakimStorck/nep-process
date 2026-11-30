# Var modellen vilar på heuristik: en granskning av klimatet, vattnet, näringen och floran

*30 november 2026. Granskning av koden vid 0280, med den ocommittade 0281
(kolförrådet) medräknad och märkt. Faunan ingår inte. Rapporten är underlag,
inte gällande sanning. Det som håller förs in i grunddokumenten och
åtgärderna i `TODO.md`.*

---

## Sammanfattning

Projektets första princip är mekanism före heuristik. Konstanter ska
härledas fysiskt eller hämtas ur en källa, och en kalibrerad konstant ska vara
märkt. Varje konstant, form och regel som styr klimatet, vattnet, näringen
och floran klassades:

- **A:** härledd ur fysik.
- **B:** empiriskt samband med källa.
- **C:** kalibrerad mot modellens eget beteende, eller omräknad från ett
  enhetslöst tal.
- **D:** heuristik, utan mekanism och utan källa.

Ungefär 180 poster gicks igenom.

**Klimatet och strålningen står på fast grund.** Astronomin, Penman–Monteith,
Ångström, solskenet, dygnsspannet, eftersläpningen, PAR-andelen,
nederbördens årssumma och regndagarna är A eller B. Detsamma gäller ljusets
väg in i floran (Monteith, k, bladytan per kg) och vattnets pris (WP*).

**Det som ligger mellan klimatet och floran är svagast:** vattnets väg genom
marken, kvävets kretslopp och plantans egen ämnesomsättning. Där finns de
flesta C- och D-posterna med stor verkan. Fyra mönster går igen:

1. **Saknade mekanismer har ersatts med kalibrerade proteser.** Det tydligaste
   exemplet är underhållsrespirationen, som saknas, och `ESTABLISH_CROWD` som
   står i dess ställe. Andra är humus och immobilisering, kvävets återtagning
   före förnafall, perkolation till grundvatten, snö och tjäle, och fenologi.
2. **Takter utan källa, ofta runda tal:**
   - 0,25 per månad för basflödet och för vattenuttaget;
   - 0,077 per månad för nedbrytningen;
   - 0,083 och 0,0083 per månad för förnafallet;
   - 0,6 för urlakningen och 0,01 för förlusten;
   - 0,20 för diffusionen;
   - 0,5 för sedimentet.
3. **Formler som ser fysikaliska ut men har fel skala eller fel härledning:**
   - nederbörden som "Clausius–Clapeyron", `2^(ΔT/10)`, ger en årstid som är
     dubbelt så stark som CRU:s;
   - orografin är normerad mot världens högsta punkt, så 53 m ger +60 %;
   - kvävehalten 1/30 är ett C:N-förhållande tillämpat på torrsubstansen;
   - diffusionen är tre till fyra tiopotenser för hög.
4. **Tal kalibrerade mot faunan eller mot äldre regler:**
   `flora_root_dieback` ("ger flest djur"), `uptake_rate_per_area`,
   `root_area_per_kg` och `B_K`.

Granskningen har också hittat tre ställen där dokumenten inte stämmer med
koden. De står i 3.5.

---

## 1. Introduktion

Arbetet med vattnet (0275–0280) visade gång på gång att utfallet bestämdes
av en konstant utan källa: `et_max`, `water_per_kg` och eftersläpningen. När
de byttes mot fysik och data flyttade floran sig med en faktor två eller
mer. Förrådet (0281) visade samma sak från andra hållet. En relativ form utan
egen takt gav ett utfall som beror på tidssteget.

Frågan här är var modellen fortfarande vilar på heuristik och anpassning där
den borde vila på fysikaliska modeller, och vilka av de ställena som betyder
mest.

## 2. Metod

- **Omfång:**
  - `klimat.py`;
  - `world.py` (alla världspass);
  - `hydro.py`;
  - `terrain.py` och `drainage.py`, där de sätter fysiska parametrar;
  - florans delar av `population.py`, `flora_growth.py`, `phenotype.py` och
    `genetics.py`;
  - scenariot `f6-256-utan-fauna-jamvikt`.
- **Genomgång:** två oberoende läsningar, en för världen och en för floran.
  Varje post fick fil och rad, värde, den grund kod och dokument anger,
  klass, en föreslagen ersättning för C och D och en uppskattad verkan. Klimatet
  lästes separat.
- **Stickprov:** de viktigaste påståendena kontrollerades i koden. Två mättes
  mot CRU:
  - nederbördens årstid, 4 817 rutor vid 46–50°N och k 0,45–0,65;
  - temperaturens fas (redan i 0280).
- **Källor:** ersättningar som pekar på en fil i `refs/` bygger på källor som
  finns där. Övriga namn är kandidater som ska kontrolleras och märks "källa
  ska letas fram". Inga sidhänvisningar har hittats på.

## 3. Resultat

### 3.1 Klimat och strålning: A och B

| post | klass | anmärkning |
|---|---|---|
| astronomi, Ra (FAO-56 ekv. 21–25) | A | — |
| Penman–Monteith (`klimat.et0_dygn`) | A med två nödlösningar | vinden 2 m/s och ångtrycket ur Tmin, båda FAO:s egna ersättningar. CRU `reh` finns lokalt, och `wnd` kan hämtas |
| solskenskvot, dygnsspann, eftersläpning | B (CRU) | — |
| Ångström 0,25/0,50 | B | FAO:s förval när lokal kalibrering saknas |
| årsmedel och amplitud (`_T_MEAN_*`, `_T_AMP_*`) | B, tunt | sjutton stationer. Kan anpassas om mot CRU `tmp` som eftersläpningen |
| temperaturen som en sinus | B (formen) | inget väder, inga skillnader mellan år |
| `T0`/`T1`, `_gate_from_T` | D, död | läses bara i diagnostiken. Floran har en egen grind |
| ET₀ vid havsnivå | D | obetydligt vid 53 m |

### 3.2 Nederbörd

| post | fil | klass | utfall och ersättning |
|---|---|---|---|
| årssumma 551 mm, 134 regndagar | world.py:266, 276 | B | CRU |
| **årstiden `2^(ΔT/10)`** | world.py:290, 1178 | **D** | Modellens blötaste månad har 5,4 gånger mer regn än den torraste (17 mm i januari, 90 mm i juli). CRU för läget ger 2,5 (p10–p90 1,8–4,3), med en topp i juni (70 mm) och ett minimum i mars (32 mm). Clausius–Clapeyron styr luftens vattenkapacitet, inte nederbördens årstid. **Ersättning:** månadsandelar ur CRU `pre` som funktion av (φ, k), med samma form som dygnsspannet. Datan finns lokalt |
| **orografin `1 + 0,6·z/z_max`** | world.py:293, 805 | **D** | Formen är skalfri, så 53 m relief ger +60 %. Det är världens största fuktgradient, och den kommer ur ett tal utan källa. **Ersättning:** en absolut gradient i mm per 100 m höjd; källa ska letas fram |
| regndagarna dras oberoende, med samma mängd | world.py:1189 | D | Markovkedja för förekomsten och en gammafördelning för mängden (vädergenerator av WGEN-typ, Richardson 1981; källa ska letas fram). Utan kraftiga regn blir det knappt någon mättnadsavrinning |

### 3.3 Markvatten, avdunstning och avrinning

| post | fil | klass | ersättning |
|---|---|---|---|
| TAW 150 mm, Kc_max 1,20, REW/TEW 9/19, sjöarnas Kc 1,05 | world.py | B | TEW och REW står i FAO:s tabell 19 under "loam", inte lerjord som kommentaren säger |
| TAW lika i hela världen | world.py:300 | D | TAW ur jorddjup och textur (geologin 7.2–7.3) |
| **basflödet 0,25/mån ur hela rotzonen** | world.py:311, hydro.py:166 | **D** | Dränerar omkring 1,2 mm/dygn också under fältkapaciteten. **Ersättning:** perkolation bara över fältkapaciteten (FAO-56 DP, `refs/allen-1998.pdf`), till ett grundvattenmagasin med en recessionskonstant (HBV-typ; källa ska letas fram) |
| **vattenuttaget 0,25/mån** | world.py:367 | **D** | Begränsar transpirationen till omkring 1,2 mm/dygn vid full mark, mot ET₀ på 4–5. **Ersättning:** FAO-56 Ks = (TAW − Dr)/((1 − p)·TAW), ekv. 84, med p ur tabell 22 (`refs/allen-1998.pdf`) |
| **transpirationen följer använt kol** | population.py:3196, flora_growth.py:579 | **D** | AquaCrop räknar `Tr = Ks · Kc_Tr · CC · ET₀` ur täckningen och därefter biomassan ur Tr (`refs/steduto-2012.pdf`). I dag transpirerar en näringsbunden planta inte, och modellen räknar baklänges |
| WP* för biomassan ovan jord betalas av hela plantan | world.py:356 | B, felanvänd | Med rotandel 0,65 blir priset per kg ovan jord omkring 2,9 gånger källans |
| den bara marken = 1 − levande bladfångst | hydro.py:147 | B/D | Förna och dött stående skuggar inte marken (FAO-56 kap. 7, om marktäckning) |
| `reinfiltration_max` 98 mm/mån | world.py:318 | C (omräknad) | Infiltrationskapacitet ur Ksat och textur; källa ska letas fram |
| fåror: `channel_k`, `channel_exp` | world.py:335–336 | C | Hydraulisk geometri (Leopold & Maddock) och Manning |
| snö, tjäle, interception, grundvatten | — | saknas | Snö som graddagsmodell (HBV-typ). CRU har frostdagar |

### 3.4 Kvävet: tillförsel, nedbrytning och förlust

| post | fil | klass | ersättning |
|---|---|---|---|
| **nedbrytningen 0,077/mån, konstant** | world.py:372 | **D** | `k = k_max · f(T) · f(W)` (CENTURY, Parton 1987; Lloyd–Taylor för T) |
| **ingen humus, allt frisatt kväve fritt** | world.py:1639 | **D** (saknas) | Pooler i flera steg och immobilisering ur C:N. Enligt Booth 2005 tas omkring tre fjärdedelar av bruttomineraliseringen tillbaka (`refs/booth-2005.pdf`), och Schmidt 2011 ger humusens omsättning (`refs/schmidt-2011.pdf`). Det här är P4 |
| strukturens nedbrytning 0,15 av den labilas | phenotype.py:945 | D | Ligninkontroll (Melillo 1982, Parton 1987) |
| **kvävehalten 1/30 och 1/500 kg per kg TS** | phenotype.py:955 | **D, felhärledd** | C:N 30 vid 45 % kol ger 1,5 % N, inte 3,3 %. **Ersättning:** Nmass ur Wright 2004 (`refs/`), med skilda halter för blad, rot och ved |
| **ingen återtagning före förnafall** | population.py:2889 | **D** (saknas) | Omkring 50–60 % av bladens kväve återtas (Aerts 1996, Vergutz 2012; kontrollera) |
| **sedimentet 0,5/mån, oberoende av vattnet** | world.py:442, hydro.py:376 | **C/D** | Det är den största kväveförlusten, 82 av 141 kg per år (geologin 7.9). Transporten bör drivas av avrinning och lutning (strömkraft eller RUSLE) och dämpas av täckningen |
| urlakningen 0,6, löst kväve en cell per tick | world.py:420, hydro.py:250 | D | Perkolation under rotzonen gånger koncentrationen, med sorption, längs routingen |
| förlusten 0,01 (denitrifikation) | world.py:388 | D | Denitrifikation och NH₃-avgång styrda av fukt och nitrat (DAYCENT-typ) |
| diffusionen 0,20 | world.py:543 | **D**, fel storlek | Motsvarar omkring 2e-6 m²/s, mot 1e-10–1e-9 i markvätska. Den kan tas bort i sidled vid 10 m celler |
| kväve ur vittring gånger bördighet | world.py:401 | C | Kväve vittrar inte. Vittringen hör till fosforn |
| fixeringen konstant 0,3 g/m²·år | world.py:504 | B (värdet) / D (formen) | Följer ET (Cleveland fig. 1) och stryps av tillgängligt kväve |

### 3.5 Floran

| post | fil | klass | ersättning |
|---|---|---|---|
| ε 2,4 g/MJ, k 0,5, SLA 20 m²/kg | world.py:488, 511, 525 | B | Kolandelen 45 % saknar källa. SLA hålls fast oberoende av `s` |
| **underhållsrespiration saknas, `ESTABLISH_CROWD` som protes** | — / phenotype.py:1328 | **D / C** | Respiration proportionell mot vävnadens kväve, med Q10 (Ryan 1991, Amthor 2000; kontrollera). Sedan avvecklas protesen, enligt CLAUDE.md |
| **livslängden `6·40^s` som konstant hazard** | phenotype.py:1225 | **D** | Den dominerar dödsfallen, och ingen planta når sin vuxenmassa. Dödlighet ur kolbalans och storlek; bladens livslängd mot LMA (Wright 2004). Kräver beslutet A8 om vad en modellplanta är |
| förnafallets takter 0,083 och 0,0083 per månad | phenotype.py:1218 | D | Bladens livslängd mot LMA (Wright 2004) och rötternas omsättning (Gill & Jackson 2000; kontrollera) |
| upptaget: takt 0,03 och SRA 6,7 | world.py:466, 529 | **C** | Michaelis–Menten per rotyta (Barber–Cushman; källa ska läggas in) |
| upptaget linjärt mot cellens hela pool | population.py:2985 | D | Som ovan |
| rotytan som markavtryck | population.py:2962 | D | Under full täckning kan ingen planta nå den fria delen av cellen |
| upptagets gaussiska grind, fri bredd | population.py:2933 | D | Q10 eller Arrhenius, och en avvägning där bredd kostar topp (10.6a) |
| `flora_root_dieback` 0,1 | population.py:281 | **C (mot faunan)** | Rötternas omsättning och en plastisk funktionell jämvikt (Brouwer 1963, `refs/`) |
| rotandelen fast och ärftlig | population.py:3180 | D (formen) | Plastisk enligt Brouwer och Bloom (`refs/`) |
| kol som inte byggs in går förlorat | HEAD | D | 0281:s förråd |
| **0281: `f(T)` som andel per tick, utan högsta takt** | flora_growth.py | **B-form, D-tillämpning** | Andelen gäller per tick, så takten beror på `dt`. Det är samma felklass som vattenuttaget hade före 0250. Ersättning: `f(T) · RGR · m · dt`, eller BASGRA:s sänkor (`refs/hoglind-2016.pdf`) |
| etableringen: `ESTABLISH_HALF`, trängselmåttet, förhandsdragningen | phenotype.py:1313, flora_growth.py:744, population.py:3660 | D / C | Konkurrensen räknas två gånger. Fröets förråd bör vara en rörlig reserv |
| frömassa 0,1 g–0,5 kg, evolverar till 0,16 kg | phenotype.py:1298 | D | Gräsmarkens frön väger milligram (Moles 2005; kontrollera) |
| spridningens `L = 0,6·M^(1/3)…` | phenotype.py:1349 | D | Spridningsavstånd mot höjd (Thomson 2011) eller WALD (Katul 2005) |
| höjden `skott·s` i kg, skuggan `h_ref = 1` | population.py:3050, 3058 | D | Niklas & Enquist 2001 och skiktad Beer–Lambert (beslutat i 10.3, P6) |
| 64 frön per tick som kolpoolens tak | population.py:241 | D | En beräkningsgräns som används som biologiskt tak |
| `B_K` 11 kg | world.py:87 | C | Satt för kvoten mellan konsumenter och primärproduktion |

### 3.6 Dokumenten mot koden

- `docs/geologin-och-vattnet.md` §3 (rad 101–104) säger att `rain_base` är
  0,32. §4 (rad 117–120) beskriver avdunstningen som `grind(T) · et_max ·
  s/kapacitet`. Avsnittet "Talen saknar fysisk enhet" (rad 145–165) beskriver
  läget före 0275.
- `docs/vaxternas-livscykel.md` 3.7 beskriver `water_per_kg = 0,12` och
  vattnet som en egen Liebig-term. Sedan 0270 och 0279 begränsar vattnet
  kolet, med priset ur ET₀.
- KRONIKA (omkring rad 2732) säger att tillväxtgrinden verkar, men
  `_gate_from_T` läses bara i diagnostiken.
- Kommentaren till `light_extinction` kallar Λ ett markarealindex. Sedan 0268
  är det ett bladarealindex.

## 4. Diskussion

**Var verkan är störst.** Floran är vattenbunden till 45–51 % och näringsbunden
till omkring hälften, och marken avdunstar 90 % av regnet. De poster som
avgör det är:

- **Vattnets väg** genom rotzonen: basflödet, uttaget och transpirationen.
  Alla tre är D, och källan till ersättningen, FAO-56 och AquaCrop, finns
  redan i `refs/`. Uttaget begränsar transpirationen till en fjärdedel av ET₀
  vid full mark. Basflödet dränerar lika mycket ur en halvfull mark som en
  mättad marks överskott skulle. Tillsammans förklarar de troligen en stor del
  av den låga transpirationen (21–33 mm av 530).
- **Nederbördens årstid och orografin.** Med CRU:s årstid kommer mindre regn
  på sommaren än i dag, och vintern blir blötare. Orografins skalfria +60 %
  skapar en fuktgradient som inte finns.
- **Kvävets kretslopp.** Det är i dag en förna med konstant nedbrytning, ett
  fritt förråd och en sedimentförlust som inte beror på vattnet. Halten per kg
  är för hög, och återtagningen saknas, så varje kg vävnad kostar för mycket
  kväve och tappar allt vid förnafall.
- **Plantans ämnesomsättning.** Respirationen saknas, döden är en klocka, och
  storleken binder aldrig. Det är skälet till att strategierna inte skiljer sig
  (P6) och till att `ESTABLISH_CROWD` behövs.

**Ordningen spelar roll.** Vattnets väg bör rättas före kvävet, eftersom
urlakningen och denitrifikationen följer vattnet. Kvävehalterna och
återtagningen bör rättas före respirationen, eftersom respirationen skalar
med vävnadens kväve. Respirationen kommer före etableringen, eftersom
protesen ska bort sist.

**0281.** Förrådet har källor för struktur, tak och temperaturkurva (BASGRA,
Gallagher, Peacock), men det tillämpas som en andel per tick, och då beror
utfallet på tidssteget. Den formen bryter mot projektets regel om skalklass,
samma fel som vattenuttaget per tick hade. Den bör inte committas som den är.
Utfallet (en vår- och vintersäsong men en topp i februari–april) bör föras in
i KRONIKA som en mätt och avvisad form, och patchen sparas i
`runs/p281/patch.diff`. Förrådet byggs om med en takt när plantans
ämnesomsättning har den, efter respirationen.

**Det som inte gicks igenom.** Faunan, spatialindex, loggarna,
startmodellen (P1) och terrängens generator i detalj. Terrängens spektrum
och relief är C (anpassade mot kusttal och sjöandel), men de påverkar floran
mest genom orografin, som tas upp ovan.

## 5. Slutsatser

1. Klimatet, strålningen, ljusets fångst och vattnets pris vilar på fysik och
   data.
2. Vattnets väg genom marken vilar på tre heuristiska takter (basflöde,
   uttag och transpiration bunden till kol), och ersättningarna finns i
   källor som redan ligger i `refs/`.
3. Nederbördens årstid och orografi är heuristik med stor verkan. Årstiden
   kan anpassas direkt mot CRU.
4. Kvävets kretslopp saknar klimatberoende nedbrytning, humus,
   immobilisering, återtagning och en vattendriven sedimenttransport.
   Halten per kg är felhärledd.
5. Plantans ämnesomsättning saknar respiration och en dödlighet ur
   kolbalansen. `ESTABLISH_CROWD` är protes för det.
6. 0281:s förråd har en tillämpning som beror på tidssteget. Det ska inte
   committas i den formen.

---

## Bilaga A. Föreslagen åtgärdslista

Ordningen följer diskussionen: vattnet först, sedan kvävet och sist plantans
ämnesomsättning. Varje punkt är en ändring med en kort mätning, en per
commit.

| | åtgärd | ersätter | källa | paket |
|---|---|---|---|---|
| H0 | rätta dokumenten mot koden (3.6) och ta bort de döda `T0`/`T1` | — | — | städ |
| H1 | nederbördens årstid ur CRU `pre` som funktion av (φ, k) | `2^(ΔT/10)` | CRU CL 2.0 (lokalt) | klimatet |
| H2 | orografin som absolut gradient i mm per 100 m | `1 + 0,6·z/z_max` | källa ska letas fram | klimatet |
| H3 | rotzonens uttag ur FAO-56 Ks och RAW | `water_extract_rate` | `refs/allen-1998.pdf` ekv. 84, tab. 22 | vattnet |
| H4 | perkolation bara över fältkapaciteten, till ett grundvattenmagasin | `baseflow_frac` ur rotzonen | FAO-56 DP; recessionen ur hydrologin, källa ska letas fram | vattnet |
| H5 | transpirationen ur bladtäckningen och ET₀, och biomassan ur WP* · Tr/ET₀ (AquaCrop) i stället för baklänges ur kolet; WP* på skottet | transpiration bunden till kol | `refs/steduto-2012.pdf` | vattnet / floran |
| H6 | ångtrycket ur CRU `reh` och vinden ur CRU `wnd`; årsmedel och amplitud om mot CRU `tmp` | nödlösningarna | CRU (lokalt) | klimatet |
| H7 | kvävehalten per kg ur Nmass (blad, rot, ved) | 1/30, 1/500 | `refs/wright-2004.pdf` | kvävet |
| H8 | kvävets återtagning före förnafall | ingen | Aerts 1996 / Vergutz 2012, ska hämtas | kvävet |
| H9 | nedbrytningen `k_max · f(T) · f(W)`, ligninkontroll och humus med immobilisering (= P4) | 0,077 konstant, ingen humus | Parton 1987 (ska hämtas), `refs/booth-2005.pdf`, `refs/schmidt-2011.pdf` | P4 |
| H10 | sedimentet drivet av avrinning och lutning, dämpat av täckning | 0,5/mån | RUSLE eller strömkraft, källa ska letas fram | kvävet |
| H11 | urlakning med perkolationen och längs routingen; denitrifikation; diffusionen bort i sidled | 0,6; 0,01; 0,20 | DAYCENT-typ, källa ska letas fram | kvävet |
| H12 | underhållsrespiration ∝ vävnadens N, med Q10 | saknas | Ryan 1991, Amthor 2000 (ska hämtas) | floran |
| H13 | förrådet med takt (0281 ombyggd): `f(T) · RGR · m · dt` eller sänkor enligt BASGRA | 0281:s andel per tick | `refs/hoglind-2016.pdf`, `refs/peacock-1975-*.pdf` | floran |
| H14 | dödligheten ur kolbalansen och storleken; förnafallet ur LMA | `6·40^s`, 0,083/0,0083 | `refs/wright-2004.pdf`; beslut A8 | floran |
| H15 | upptaget med Michaelis–Menten per rotyta och andningskostnad | 0,03, SRA 6,7, linjärt | Barber–Cushman, ska hämtas | floran |
| H16 | etableringen: fröets förråd som rörlig reserv, konkurrens bara i passet; avveckla `ESTABLISH_CROWD` | `ESTABLISH_HALF`, `ESTABLISH_CROWD` | Moles & Westoby 2004, ska hämtas | floran |
| H17 | `flora_root_dieback` ur rötternas omsättning; plastisk rotandel | 0,1 (mot faunan) | Gill & Jackson 2000 (ska hämtas), `refs/brouwer-1963.pdf` | floran |
| H18 | höjd och skugga (P6 steg 2) | `skott·s`, `h_ref` | Niklas & Enquist 2001, Monsi & Saeki | P6 |

Beslut som behövs innan H14 och H16: vad en modellplanta motsvarar (A8).

## Bilaga B. Underlag

- Läsningarna: fil och rad för varje post finns i tabellerna ovan, och
  numren gäller koden vid 0280.
- Nederbördens årstid ur CRU: `runs/hamtat-cru/grid_10min_pre.dat.gz`, rutor
  vid 46–50°N och k 0,45–0,65, månadsmedianer 39, 35, 32, 42, 58, 70, 59, 50,
  42, 33, 44 och 46 mm, januari till december.
- 0281: `runs/p281/` (patchen, två frön i 100 år och årstidsmätningen
  `arstid_s1.jsonl`).
