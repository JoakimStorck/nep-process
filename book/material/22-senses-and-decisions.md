# 22 Sinnen och beslut — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller (här främst `docs/synens-axlar.md`, för
tidssteget `docs/varldens-skala.md` 2.3).*

## Kapitlets bärande fråga

Hur blir det som ett djur ser och hör till en riktning och en fart, och
varför är det i dag en enkel prioritetsordning, behovstrappan, och inte det
ärftliga nervnätet som bestämmer vart djuret går? Läsaren ska också förstå
varför en halvmeterhög äng gör ett djur på en kilo nästan blint, och varför
ropet då blir det som håller ihop artfränderna.

**Ett förbehåll som gäller hela kapitlet.** Ticken är en timme sedan 0398.
Grunddokumentet `docs/synens-axlar.md` skrevs när ticken var ett dygn eller
14,6 timmar, och de flesta mätningarna där är gjorda då. Det står i
dokumentets huvud att ticken är ett dygn, och det är inte längre sant. Det
som här sägs om nuläget vid timtick kommer från ettårskörningarna
`runs/p0417/ar-efter-s1..s6.txt` (`oppen6`, sex frön, efter 0417).

---

## 22.1 Vad djuret ser

**I naturen.**

- *Synfältets form följer livsstilen.* Bytesdjur och betare har ögonen på
  sidan av huvudet och ser nästan runt sig. Kaninen har ett synfält nära
  360° med en smal kikarsektor framåt. Rovdjur har ögonen framåt och ett
  brett binokulärt fält för att bedöma avstånd. [allmän kunskap — källa
  behövs]
- *Små däggdjur ser grovt.* Synskärpan växer med ögats storlek. En gnagares
  syn är snarare bra på rörelse och ljuskontrast än på detaljer, och
  däggdjur som mest är aktiva i skymning har stavrika näthinnor. [allmän
  kunskap — källa behövs]
- *Hjärnan kostar.* Nervvävnad har mycket hög massspecifik omsättning, i
  storleksordningen tjugo gånger kroppens medel. Därför är det kostsamt att
  bära sinnen och en hjärna som tolkar dem. Det är en klassisk förklaring
  till att sinnesorgan försvinner hos grottdjur. [allmän kunskap — källa
  behövs; talet 20× står i `docs/synens-axlar.md` 4 utan källa]
- *Djur letar inte efter allt på en gång.* Ett djur som söker föda tar in
  en grov bild av omgivningen, som sektorer av "mer" och "mindre", och
  jämför. Det är snarare en gradient än en karta. [allmän kunskap — källa
  behövs]

**I modellen.**

- *Sektorperceptet* (`Population._build_sector_percept`, *Byggt*). Varje
  cell inom synvidden (10 m per cell) räknas till en av **sex sektorer**,
  en per hexgranne. Varje cell vägs med `1/(1 + avstånd)`. Djurets egen
  cell läses för sig. Fyra kanaler ingår:
  - flora (skottmassan, mättad mot 11 kg);
  - kadaver och förna (mättad mot 80 kg);
  - temperatur;
  - artfränder, som antal och summerad kurs per cell.

  Sedan roteras perceptet till kroppens ram. Sensorbrus på 0,045–0,06
  läggs per sektor.
- *Artfrändekanalen* (`Population._acquire_neighbours`, *Byggt*). Av alla
  artfränder inom synvidden väljs **en**:
  1. det parningsberedda djuret tar först närmaste parningsberedda av andra
     könet;
  2. annars går den djuret senast följde före;
  3. annars väljs den närmaste.

  Det valda djuret läses av flocken, parningen, predationen och
  riskbedömningen.
- *Synvidden och sinnesnivån* (*Byggt*). Locuset `sense_strength` (17)
  ger fyra nivåer:

  | nivå | synvidd | brus | kostnad, andel av basalen |
  |---|---|---|---|
  | 0 | 70 m | 0,060 | 0 |
  | 1 | 80 m | 0,055 | 0,73 % |
  | 2 | 100 m | 0,050 | 2,6 % |
  | 3 | 120 m | 0,045 | 5,0 % |

  Kostnaden dras ur basalen varje tick, oavsett hur ofta djuret tittar.
- *Pingschemat* (`Agent._update_sensing_schedule`, *Byggt*). Djuret
  tittar inte varje tick:
  - var tionde dygn om ingenting finns;
  - var tredje dygn med föda nära;
  - efter 3–10 dygn med en artfrände i sikte, beroende på avståndet;
  - varje tick i parningsläge.

  Mellan titten återanvänds den förra observationen med uppdaterad
  kroppsstatus. Det är en ren prestandaheuristik utan biologisk kostnad.

**Förankring.**

- Kostnaden för sinnena vilar på samma resonemang som i naturen:
  - nervvävnad omsätter ungefär 20 gånger kroppens medel;
  - nivå 3 motsvarar en fjärdedels hjärna extra, 0,25 % av massan;
  - det ger 5 % av basalen.

  Grunddokumentet kallar talet förankrat men anger ingen källa
  (`docs/synens-axlar.md` 4).
- *Mätt i 0232:* utan kostnad driver locuset fritt. Med kostnaden
  stabiliseras det på nivå 1. Det är ett av få fall där ett sinnesdrag
  syns för selektionen.

**Friheter.**

- **Sex sektorer** är en följd av hexgittret och har ingen biologisk
  förlaga. Antalet är låst för att nätets indimension inte får bero på
  genotypen (*Beslutat*, §14.3).
- **Synfältet är en cirkel.** En synellips, blind åt sidan, prövades och
  föll (0092–0101, *Falsifierat*). Flockkamraten går ofta precis vid sidan
  av djuret.
- **Synvidderna 7/8/10/12 celler är tabellvärden** och inte härledda.
- **Djuret ser bara ett djur åt gången** i artfrändekanalen.
- *Kända fel* (*Mätt*, öppna):
  - Sektorperceptets radie tas från det första djuret i listan (`AP0`) och
    gäller alla, så nivå 3 köper i praktiken mest mindre brus.
  - `n_rays` har ingen läsare.
  - Riskbedömningen läser motpartens arvsmassa (`pheno.predation`) direkt
    i stället för något som syns. Det är perceptionens skarpaste brott mot
    lokaliteten.

**Vägval.** Strålar (raycasting) var det ursprungliga sinnet. De ersattes
av sektoraggregat över celler (0084), som är billiga och tål att världen är
cellindelad. Namnen `n_rays` och `ray_len_front` lever kvar från strålarna.

> **Formler för referens.**
> Cellvikt `w = 1/(1 + d)`, d i celler.
> Mättnad per kanal `v/(v + K)`, med K = 11 kg för flora och 80 kg för förna.

---

## 22.2 Sikten skyms

**I naturen.**

- *Ljus och sikt dämpas på samma sätt.* En siktlinje genom växtlighet
  dämpas exponentiellt med den bladyta den passerar. Formen är densamma
  som Beer–Lamberts lag för ljuset i ett bestånd (Monsi & Saeki 1953,
  `monsi-1953`). Det som fångar ljuset skymmer också blicken.
- *Små djur i högt gräs ser nästan ingenting.* De håller kontakten med
  hörsel och lukt, reser sig för att spana, eller håller sig där
  vegetationen är kort. [allmän kunskap — källa behövs]
- *Spaning på bakbenen* är välkänt hos präriehundar, surikater och
  jordekorrar. Spaningen är ett vaksamhetsbeteende som kostar betestid, och
  grupplevande djur kan dela på vaksamheten. [allmän kunskap — källa
  behövs; "many eyes"-hypotesen saknar källa i refs/]
- *Terrängen skymmer också.* Ett öga på 0,2 m över marken ser inte över en
  svacka. [allmän kunskap]

**I modellen.** *Byggt i 0375, med fast siktlinje sedan 0384.*

- *Genomsläppet `τ`.* `τ` räknas per cell i grannskapet längs en kedja av
  celler mot djuret (`Population._genomslapp`).
  - Bladen dämpar med `exp(−k · LAD · L)` i varje cell linjen korsar.
  - `k` = 0,5 är ljusmodellens släckningskoefficient.
  - `LAD` är bladytan per m³ hos de plantor som når över linjens höjd,
    räknad ur tillväxtpassets blad och höjd.
  - Terrängen stänger linjen där marken reser sig över den.
- *Tre läsare av `τ`:*
  - sektorperceptet väger varje cell med `τ`;
  - en artfrände syns med sannolikheten `τ`;
  - budgetens mål för födan väljs bara bland celler som syns.
- *Ögonhöjden* (`phenotype.ogonhojd_m`) kommer ur förlagans stående
  hållning: 0,08 / 0,13 / 0,19 m vid 0,3 / 1 / 2 kg.
- *Spaningen.* Den som inte såg någon artfrände vid förra synrundan spanar
  och ser från huvudets höjd när djuret står rest på bakbenen: 0,20 /
  0,32 / 0,43 m. **Spaningen kostar ännu ingenting.**
- *Siktlinjens tal* (0384). Om en linje är öppen avgörs av ett fast tal per
  siktlinje, inte av en ny tärning varje gång (`_siktlinjens_tal`). Talet
  beror på ändpunkterna, med ögats plats kvantiserad till 1 m, och är lika
  åt båda hållen. Ett djur som står still ser alltså samma sak hur ofta
  det än tittar, och ett som rör sig ser nytt.

**Förankring.**

- *Mätt före bygget* (`runs/randen/sikt.py`, `oppen6-256`):
  - plantorna är högre än ögat i 84–100 % av fallen;
  - genom en äng på en halv meter med bladarealindex omkring två ser ett
    djur på 0,2 m knappt en meter;
  - siktvidden (τ ≥ 0,5) är under 10 m i median;
  - närmaste artfrände syns i 5–49 % av fallen, mot 85 % med bara terrängen.
- *Spaningen* lyfter den synliga andelen av grannskapet från 0,01 till 0,05
  och artfrändens synlighet från 49 till 56 %. Den hjälper alltså lite.
- *Utfallet efter 0375* (frö 1–4, 400 tick vid dygnstick):
  - artfrände i sikte vid besluten 24–61 → 6–25 %;
  - födslarna 187 → 100.

  Sikten tog kontakten.

**Friheter.**

- **Ögonhöjden kommer ur en ritad förlaga**, en konvention med beslutade mått
  (`docs/djurens-anatomi.md`), inte ur ett uppmätt djur.
- **Bladen fördelas jämnt** från marken till plantans höjd.
- **Terrängen är cellvis (10 m)**, så den skymmer grövre än i verkligheten.
  Ett öga på 0,2 m skyms av en buckla på 0,2 m.
- **Siktlinjens tal** står för den okända placeringen av bladen inom
  cellerna. Det är ett modellval och inte en mätning.
- **Ljuset saknas i synen.** Synen räknas utan ljusnivå, och förutsätter
  därmed dagsljus. Därför sover djuren på natten (kap. 23).

**Vägval.** Användaren påpekade att synfältet sattes när världen var en
platt yta utan landskap, och att flockdjur ska hålla sig så nära varandra
som landskapet kräver (4 december). Längre synvidd för att djuren ska hitta
varandra är uttryckligen förbjudet (§14.1, §15).

> **Formler för referens.**
> ★ Genomsläpp per cell `τ = exp(−k · LAD · L)`, med k = 0,5, LAD i m²/m³
> och L i m. Samma lag som ljuset i krontaket.

---

## 22.3 Ropet

**I naturen.**

- *Ljudet når dit synen inte når.* När synen är skymd bär ljudet kontakten.
  Ett rops *aktiva rymd* är det största avstånd där det uppfattas av en
  mottagare. Den beror på tre saker: ropets nivå, mottagarens hörsel och
  miljöns dämpning, bakgrundsbruset inräknat (Green m.fl. 2020, `green-2020`,
  inledningen, med hänvisning till Marten & Marler 1977).
- *Sfärisk spridning* ger −6 dB per avståndsfördubbling, alltså
  `20·log10(r)`. Nära marken tillkommer överdämpning från markeffekten och
  växtlighetens spridning.
  - Marten & Marler 1977 (`marten-1977`) mätte överdämpningen till i medel
    14,7 dB per 100 m i tempererade miljöer (tabell 1, s. 278).
  - Höjden spelar roll: i öppna fält omkring +17 dB/100 m vid 0,15 m men
    +6 vid 1 m (avläst ur figur 4A).
- *Gräshoppsmusen* (*Onychomys leucogaster*) är ett väldokumenterat fall
  (Green 2020):
  - ropet är 85,7 ± 2,0 dB SPL på 1 m och lika hos hanar och honor (3.1);
  - hörseltröskeln är 28,3 ± 9,1 dB vid 10 kHz, mätt i hjärnstammen (3.2);
  - 46,5 dB försvinner på de första 20 m (3.3);
  - på 50 m är signalen 26,6 dB, strax över bakgrundsbruset 26,3 dB;
  - den aktiva rymden blir omkring 50 m;
  - buskar och träd påverkade dämpningen föga för en mus som ropar 9 cm
    över marken.
- *Små djur ropar inte svagare.* De starkaste ropen i luft ökar inte med
  kroppens massa, och taket ligger omkring 120–125 dB på 1 m (Jakobsen
  m.fl. 2021, `jakobsen-2021`, figur 3B).
- *Däggdjur hör bättre i beteendeförsök än i hjärnstamsmätningar.* 10 dB
  ligger omkring en standardavvikelse över den mediana bästa känsligheten
  (Heffner & Heffner 2007, `heffner-2007`, s. 20). I fält sätter bruset
  gränsen.

**I modellen.** *Byggt i 0376, takten i tid i 0383.*

- *Vem ropar.* Den som i sin synrunda inte ser någon artfrände ropar med
  takten `soc_bias` rop per dygn, där `soc_bias = 2·sociability − 1`
  (`Population._kontaktrop`). Ett asocialt djur ropar inte. Benägenheten är
  alltså inget eget drag utan samma `sociability` som styr flocken
  (*Beslutat* 4 december).
- *Vem hör.* Nivån på avståndet r är `85,7 − 20·log10(r) − A(r)`
  (`phenotype.rop_niva_db`). A(r) är markens överdämpning: 0 / 14 / 20 /
  24 dB vid 1 / 5 / 10 / 20 m, därefter konstant. Ropet hörs om nivån når
  28,3 dB, vilket ger **47 m**.
- *Svaret.* Lyssnaren tar det starkaste ropet och minns platsen tills den
  ser en artfrände, når platsen eller hör ett nytt rop. Ropet blir ett
  anspråk mot platsen, utan kurs (`Agent._hort_anspravk`). Det sovande
  djuret ropar inte och svarar inte.
- *Ropet kostar ännu ingen energi*, och inga rovdjur hör det.

**Förankring.**

- Källnivån, tröskeln och dämpningskurvan kommer från Green 2020 (3.1,
  3.2, figur 2 *avläst*).
- Att nivån är oberoende av storleken kommer från Jakobsen 2021 (fig. 3B).
- **Ingen höjdterm byggs.** Ett djur som reser sig från 0,2 till 0,4 m
  vinner 1–2 dB på 50 m (Marten & Marler fig. 4A).
- Modellens 47 m ligger nära Greens omkring 50 m.
- *Mätt* (frö 1–4, 400 tick vid dygnstick):
  - 3 000–8 000 rop per körning, och 8–20 % hörs av någon;
  - medelbeståndet 156 → 192;
  - **födslarna oförändrade** (100 → 98).

  Ropet når sällan fram: 47 m mot ett medelavstånd mellan djuren på flera
  hundra meter. Sikten tog födslarna, och ropet gav dem inte tillbaka.

**Friheter.**

- **En art står för alla.** Gräshoppsmusens rop, i en buskstäpp i Arizona,
  gäller alla storlekar och hela landskapet.
- **Växtlighetens egen dämpning läggs inte till.** Aylor 1972 mätte den i
  tät majs, men källan finns inte i refs/.
- **Ropets takt saknar källa.** Den är 1 rop per dygn vid `soc_bias` = 1
  (`ROP_TAKT_PER_DYGN`), *kalibrerad* mot den tidigare regeln "sannolikheten
  `soc_bias` per synrunda". För får finns bara att isolerade djur bräker
  oftare.
- **Tolkningen av "styrka"** i beslutet "ropar med en styrka efter
  `soc_bias`" blev *hur ofta*, eftersom nivån enligt källorna är densamma
  för alla.
- **Ropet bär en identitet.** Lyssnaren vet vems rop den hör: en kamrats
  rop skriver i flockens minne. Det är rimligt för däggdjur med
  individuella rop, men det är antaget. [allmän kunskap — källa behövs]

> **Formler för referens.**
> ★ `L(r) = 85,7 − 20·log10(r / 1 m) − A_mark(r)` dB SPL. Ropet hörs där
> L ≥ 28,3 dB, alltså till omkring 47 m.
> Takten är `soc_bias · 1` rop per dygn, och sannolikheten att ha ropat
> sedan förra synrundan `1 − exp(−takt·Δt)`.

---

## 22.4 Minnet

**I naturen.**

- *Djur har flera sorters minne med olika tidsskalor.* Det finns
  vägintegration (dödräkning): djuret håller reda på var det är i
  förhållande till boet genom att summera sina egna rörelser. Det finns ett
  rumsminne av platser, med plats- och rutnätsceller i hippocampus och
  entorhinala barken. Och det finns ett socialt igenkänningsminne av
  individer. [allmän kunskap — källa behövs]
- *Sociala band har två tidsskalor.* Hos mjölkkor byts kontaktnätet till
  stor del ut från ett dygn till nästa och når en platå efter ungefär 10
  dygn (Marina m.fl. 2024a, `marina-2024a`, fig. 1, avläst). Band mellan kor
  som är födda samtidigt eller släkt består däremot i år (Marina m.fl.
  2024b, `marina-2024b`).
- *Mycket av närheten är platsval och inte relation.* Hälften av
  kontakterna består när ena kons datum slumpas om (Marina 2024a, s. 6).

**I modellen.** *Byggt.* Fyra minnen:

1. **Grannminnet.** Den senast sedda artfränden sparas som plats, kurs och
   ålder, och dödräknas framåt längs sin kurs. Minnet varar 12 dygn
   (`social_memory_dygn`), och tilltron faller linjärt med åldern. Det
   använder observatörens fart, inte grannens.
2. **Flockens affinitet**, per artfrände-id. Den växer mot 1 med
   tidskonstanten 7,6 dygn medan kamraten ses och avtar med 19 dygn när den
   inte ses (0379). Samma affinitet styr också häckningsfasens dragning.
3. **Flockens minne** (0373, `Agent._flock_minne`), alltså var kamraten
   senast sågs. Den som inte ser någon går mot platsen för den kamrat den
   har starkast affinitet till. Platsen stryks om den är inom synvidden
   utan att någon syns där.
4. **Nätets rekurrenta tillstånd**, 8 tal som bärs från tick till tick
   (22.5).

Rangminnet av vinst och förlust per motståndare hör till kap. 24.

**Förankring.**

- Affinitetens tidskonstanter är *kalibrerade* mot de tidigare talen per
  synrunda (`flock_gain` 0,25, `flock_decay` 0,90) vid den uppmätta
  synrundan, 2,0–2,2 dygn. Ingen studie skattar dem. De ligger mellan
  kornas två tidsskalor (refs/README.md 15).
- Flockens minne höjde sammanhållningen: av par inom 50 m stod 0,54 → 0,60
  kvar efter tio tick. Det är inom frönas spridning (*Mätt*, 0373).

**Friheter.**

- Minnet är perfekt och ögonblickligt. Det finns ingen inlärning och inget
  rumsminne av betesplatser: **djuret minns var kamraterna var, men inte var
  maten var.**
- Dödräkningen följer grannens senast sedda kurs med den egna farten.
- Platsen räknas inte framåt längs kamratens kurs: det är där den sågs,
  inte där den är.

---

## 22.5 Nätet och behovstrappan

**I naturen.**

- *Etologins klassiska bild av motivation.* Konkurrerande drifter tävlar
  om "den slutliga gemensamma vägen", rörelseapparaten. Ett beteende i
  taget får uttryckas. Nödlägen (flykt) går före vardagliga behov.
  Tinbergens hierarkiska instinktmodell och Lorenz hydrauliska modell hör
  till den traditionen. McFarland formaliserade senare valet som ett
  motivationstillstånd i ett rum av behov, med hysteres som håller kvar
  det pågående beteendet ("tidsdelning"). [allmän kunskap — källa behövs]
- *Ingenjörernas motsvarighet* är subsumptionsarkitekturen i robotiken
  (Brooks 1986): lager av beteenden där högre prioritet undertrycker lägre.
  [allmän kunskap — källa behövs]
- *Nervsystemet* är i verkligheten både ärftligt och format av erfarenhet.
  Kopplingarna byggs under individens liv. [allmän kunskap]

**I modellen.** Två lager, och bara det ena styr kursen.

*Nätet* (`mlp.py`, `Population._step_decision_system`, *Byggt*):

- **Indata:** 23 observationer plus 8 rekurrenta tal, som födan i egen cell
  och i sektorerna, hunger, trötthet, skada, och bäring och avstånd till
  närmaste artfrände.
- **Två dolda lager**, vars bredder (8–40) är ärftliga loci.
- **Fem utdata:** `turn`, `thrust`, `allow_move`, `allow_eat` och
  `explore_drive`.
- **Vikterna är arvsmassa** (kap. 24) och lärs inte under livet.
- **Hjärnan kostar** i proportion till antalet parametrar.

*`turn` har ingen läsare.* `_samla_anspravk` tar emot den som `turn_mlp`,
"oanvänd" enligt kommentaren. `_valj_anspravk` returnerar trappans vinnande
bäring, och den skriver över nätets `turn` (`agent.py`, `plan_actions`).
**Nätet styr alltså fart, rörelse- och ätgrind och persistens, men aldrig
kursen.** En nyans syns i koden men inte i grunddokumentet. Kursändringen
är `allow_move · turn · π` (`_integrate_motion`), så nätets `allow_move`
skalar hur långt djuret vrider sig mot trappans bäring. Nätet har därmed en
indirekt hand om kursen.

*Behovstrappan* (`styrning.py`, `Agent._samla_anspravk`, `_valj_anspravk`,
*Byggt*). Varje intryck lämnar ett anspråk: namn, nivå, styrka och bäring.
Vinnaren väljs på `score = 2^(6 − nivå) · styrka`, med påslaget 1,25 på den
som redan vann förra ticken.

| nivå | anspråk |
|---|---|
| 1 | flykt |
| 2 | svält |
| 3 | nedkylning |
| 4 | jakt |
| 5 | parning |
| 6 | vardagen: födosök, termoreglering, flock och sällskap |

- *Nivåerna skiljer nödläge från vardag.* Svälten och födosöket delar
  bäring. Det enda nödläget ändrar är kraften (`thrust_min`).
- *Vinner inget* avgör persistensen kursen (22.6).
- *Vägvalet.* Vinnaren bestämmer målet, men vägen väljs bland bäringen och
  sektormitterna. Varje kandidat räknas som styrka · cos(vinkelfelet) minus
  0,70 · vägkostnaden, där vägkostnaden är vattendjupet relativt kroppens
  djup. Strandföljning faller ut av sig själv.
- *Natten.* Ett vilande djur får bara väckas av flykt, svält och
  nedkylning (`NATTENS_VACKARE`, 0391, 0403).
- *Födan styrs av tidsbudgeten.* När födosöket eller svälten vinner tar
  budgetens mål över (0374, `Population._budget_mal`). Målet är den cell
  inom synvidden där färd plus bete tar kortast tid. Står djuret redan på
  den bästa cellen betar det stilla. Annars går det rakt dit, och då skrivs
  också kursen över. Enligt koden sätts sträckan då till avståndet till
  målet, oberoende av nätets gaspådrag (`agent.py`, avsnittet om
  tidsbudgetens mål i `_integrate_motion`).

**Förankring.**

- λ = 2 är *valt ur avsikten*, inte kalibrerat. Ett maximalt socialt
  önskemål ska slå en svag hunger men aldrig en verklig flykt (§8).
- *Mätt vid timtick* (`runs/p0417/ar-efter-s*.txt`, `oppen6`, sex frön,
  ett år). Andel av djurtickarna som respektive anspråk vinner:
  - födosök 27–35 %;
  - flock 7–15 %;
  - termoreglering 3–5 %;
  - sällskap 3–4 %;
  - svält 1–4 %;
  - parning och jakt 0,0 %.

  Resten är tickar utan vinnare, mest sömn och vila. Parningsanspråket har
  varit det svagaste i alla versioner sedan 0233.

**Friheter.**

- **Trappan är en praktisk lösning från ett tidigare skede.** Användaren har
  beslutat (25 september, §14.7) att logiken ska föras över till det ärftliga
  nätet, men formen och tidpunkten är öppna. I dag är trappans styrkor
  handsatta funktioner med namngivna mättnader (`styrning.py`). Vikterna
  (`W_FLYKT` …) står kvar sedan de ursprungliga reflexerna.
- **Nätet lär sig inget under livet.** Kopplingarna ärvs med mutation och
  rekombination, och det enda minnet är det rekurrenta tillståndet.
- **Hårt val mellan anspråk, blandning bara inom ett beteende** (*Beslutat*,
  §14.5). Medelvägen mellan två drifter är diket.
- **Termoregleringens riktning är brus.** Temperaturskillnaden inom
  synvidden är några tusendelar av en grad, så bäringen är i praktiken
  slumpmässig (*Mätt*, §10b). Anspråket vinner ändå några procent.

**Vägval.**

- *Elif-kedjan ersattes.* Tidigare styrde en kedja av villkor i ordning, där
  den första som avfyrade tog kursen. Ett anspråk kunde då försvinna bara
  för att ett annat råkade avfyra. Arbitreringen (dc8c87b) ersatte kedjan
  med anspråk som alla utvärderas varje tick.
- *Utforskning som anspråk föll* (*Falsifierat*, §9). Med nätets
  `explore_drive` vann utforskningen 58 % av tickarna, och ingen hade valt
  det. Utforskning är fart och persistens, inte riktning.

> **Formler för referens.**
> ★ `score = λ^(6 − nivå) · styrka`, med λ = 2 och påslaget 1,25 på den
> sittande vinnaren.
> Vägval: `argmax_b  styrka · cos(b − bäring) − 0,70 · kostnad(b)`.
> Budgetens mål: `argmin_c  d(c)/v_färd + behov / I(ρ(c))`, med
> `v_färd = 1,09 · M^0,222` m/s (Heglund & Taylor 1988, `heglund-1988`).

---

## 22.6 Rörelsen

**I naturen.**

- *Korrelerad slumpvandring.* Djurs sökrörelser beskrivs klassiskt som en
  korrelerad slumpvandring: varje steg liknar det förra i riktning, och
  korrelationen avtar med tiden. Kareiva & Shigesada 1983 och Turchin 1998
  är standardreferenserna. [allmän kunskap — källa behövs]
- *Områdesbegränsat sök.* Där födan är riklig svänger djuret tätt och
  stannar kvar. Där den saknas går det rakare och längre. [allmän kunskap —
  källa behövs]
- *Optimalt födosök* frågar när ett djur ska lämna en fläck. Svaret i
  marginalvärdessatsen (Charnov 1976) är när intaget där sjunker under
  medlet för hela landskapet. [allmän kunskap — källa behövs]
- *Intagstakten.* För betare skilde Spalinger & Hobbs 1992
  (`spalinger-1992`, sammanfattningen) mellan tre fall: spridda synliga
  plantor, spridda dolda och koncentrerad föda. De visade att söktid och
  hantering kan överlappa och att flera mekanismer ger ett mättande
  (typ II) svar.
- *Koncentrerad föda.* Intaget bestäms då av munnen (Shipley m.fl. 1994,
  `shipley-1994`, sammanfattningen):
  - tuggans storlek skalar som M^0,72;
  - tiden att bita av är oberoende av massan, 0,015 min per tugga;
  - bearbetningen skalar som M^0,70;
  - högsta intaget skalar därmed som M^0,71.
- *Hur långt djur går.* Däggdjurs dagliga förflyttning skalar som
  1,038 · M^0,25 km per dygn över 76 arter (Garland 1983, `garland-1983`,
  ekv. 1).
- *Farten.* Föredragen travfart är 1,09 · M^0,222 m/s (Heglund & Taylor
  1988, `heglund-1988`).

**I modellen.** *Byggt.*

- *Kursen är beslutet* (`Agent._integrate_motion`, §9). Vinnarens bäring
  läggs på direkt, utan svängtröghet.
- *Persistensen.* Till kursen läggs rotationsbrus med persistenstiden
  `τ = τ_lokal + (τ_färd − τ_lokal) · e`:
  - `τ_lokal` = 0,35 månader;
  - `τ_färd` = 1,5–15 månader ur det ärftliga locuset `mobility`;
  - `e` är nätets `explore_drive`, dämpad när djuret står på föda det vill
    ha, höjd när det är parningsberett och ensamt, och sänkt när det följer
    flocken.
- *Bruset per tick* skalar med √dt, så diffusionen är oberoende av
  tidssteget. Räknat för timticken:
  - 0,088 rad (5°) per timme vid `τ_lokal`;
  - 0,013 rad vid 15 månader.

  Kursen domineras alltså av besluten, och bruset spelar roll först när
  inget anspråk vinner.
- *Farten* är `v = 1 200 cellbredder/månad · (M/2 kg)^0,2` gånger
  gaspådrag, trötthet, svaghet och motstånd (vatten, lutning). Sträckan
  gås i högst åtta delsteg, och djuret stannar där vattnet blir djupare än
  kroppen (0219).
- *Ätandet* sker där djuret står efter förflyttningen, i samma tick.

**Förankring.**

- Fartens exponent 0,2 ligger i biologins 0,17–0,24 (§10). Färdfarten för
  budgetens mål är Heglund & Taylor.
- Intaget följer Shipleys skalning (`docs/metabolismen.md`).
- Rakheten över livet mättes senast i augusti (0,069 → 0,175) och har
  **inte mätts sedan** kursen blev omedelbar (§9, §17).

**Friheter.**

- **Persistenstiderna i månader är valda**, inte uppmätta. `τ_färd`
  1,5–15 månader är långt mot en timtick.
- **Ingen svängtröghet.** Den prövades som ett tillstånd med tidskonstant
  och föll (*Falsifierat*, §9). Vid fjortontimmarsticken tog det fem och
  ett halvt dygn att vända, djuret gick ut i vattnet, och `f6-256` dog ut.
  Svängtröghet är ett förlopp på sekunder.
- **Djuret finns bara i tickens ändpunkter.** Möten, parning och strid
  prövas mellan slutpunkter. Vid dygnstick missades 33–64 % av mötena
  (*Mätt*, §10, `runs/rorelse-per-tick`). Timticken minskar felet men
  tar inte bort det. Händelser längs banan är *Beslutat* men inte byggt
  (§10b).
- **Betets geometri och mötets geometri skiljer sig.** Betet räknas som en
  kapsel längs banan och mötet som en punkt (*Mätt*, öppen rad).
- **Rörelsens tre lägen** (vila, genomsöka, förflytta) är *Förslag* (§13).
  I dag skiljs de bara av persistensen och budgetens "stå kvar".

**Vägval.**

- *Kraftbalansen gav fel skalning.* Farten löstes tidigare ur
  `F = c₁v + c₂v²`, men den gav fart ∝ M^0,95 och var numeriskt divergent
  under 2,2 kg. Den ersattes av den biomekaniska allometrin (0219,
  *Falsifierat*).
- *Delstegen räddade djuren.* Utan dem hamnade djuren i vatten 53 % av
  tickarna. Med delsteg överlevde faunan för första gången i referensvärlden.

> **Formler för referens.**
> ★ Rotationsbrus `σ = √(2·dt/τ)`, en korrelerad slumpvandring med
> persistenstiden τ.
> Marschfart `v = v_ref · (M/2 kg)^0,2`.
> Dagsvandring i naturen `1,038 · M^0,25` km/dygn (Garland 1983).

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 22.1 | Kedjan i en tick: sinne → beslut → rörelse → möten | schema | `docs/synens-axlar.md` 1 | måste ritas |
| 22.2 | Sektorperceptet: sex sektorer kring djuret, cellvikten 1/(1+d), synvidden 70–120 m | schema | `Population._build_sector_percept` | måste ritas |
| 22.3 | Siktlinjen genom ängen: öga 0,13 m, plantor 0,5 m, genomsläppet mot avståndet, stående mot spanande | diagram | `runs/randen/sikt.py`, `phenotype.ogonhojd_m` | går att göra |
| 22.4 | Ropets nivå mot avståndet: sfärisk spridning, Greens markdämpning, tröskeln 28,3 dB; synens < 10 m och ropets 47 m inritade | diagram | `phenotype.rop_niva_db`; Green 2020 figur 2 | går att göra |
| 22.5 | Behovstrappan som trappa, med λ-potenserna 32/16/8/4/2/1 | schema | `styrning.py` | måste ritas |
| 22.6 | Vem vinner styrningen vid timtick: andel djurtickar per anspråk, sex frön | diagram (staplar) | `runs/p0417/ar-efter-s1..s6.txt`, raderna "vann" | går att göra |
| 22.7 | Budgetens mål: celler inom synvidden färgade efter färdtid plus betestid | bild / diagram | `Population._budget_mal`; kan köras ur en sparad tick | går att göra |
| 22.8 | Korrelerad slumpvandring vid τ_lokal och τ_färd, samma frö | diagram | `phenotype.direction_tau`; litet skript | går att göra |

## Ännu inte i modellen

- Händelser längs banan: möten, parning och predation mitt i ticken (§10b,
  *Beslutat*).
- Tidsbudgetens övriga delar: betet ur tuggan, vilan och värmens mål (P5:3).
- Spaningens kostnad i tid.
- Synens fyra axlar som kontinuerliga loci (räckvidd, frekvens, akuitet,
  synfält). Sinnenas kostnad i struktur, underhåll och aktivering, så att
  pingtakten får en biologisk kostnad (§13, *Förslag*).
- Kännetecken som syns i artfrändekanalen (storlek, fart), så att
  hotbedömningen inte läser arvsmassan (§13).
- Nätets roll i kursen (§14.7, *Beslutat* inriktning, form öppen).
- Lukt, och syn i mörker.
- Inlärning under livet och rumsminne av föda.

## Källor i kapitlet

**Ur refs/:**

- `green-2020`, `jakobsen-2021`, `marten-1977` och `heffner-2007`: ropet och
  hörseln;
- `monsi-1953`: dämpningens lag;
- `marina-2024a` och `marina-2024b`: de sociala bandens tidsskalor;
- `spalinger-1992` och `shipley-1994`: födosöket och intagstakten;
- `garland-1983`: dagsvandringen;
- `heglund-1988`: farten.

**Saknas och behövs**, inga filer:

- synfält och synskärpa hos däggdjur, översikt;
- nervvävnadens kostnad, källan till "20×";
- vaksamhet och spaning, med "many eyes";
- Aylor 1972, växtlighetens dämpning av ljud;
- Tinbergen 1951, McFarland 1977 eller motsvarande om beslut och
  motivation;
- Brooks 1986, subsumptionsarkitekturen;
- Kareiva & Shigesada 1983 och Turchin 1998, korrelerad slumpvandring;
- Charnov 1976, marginalvärdessatsen;
- O'Keefe och Moser om plats- och rutnätsceller, om rumsminnet ska nämnas.
