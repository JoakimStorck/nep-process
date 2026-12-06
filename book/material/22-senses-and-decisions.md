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


---

# Kapitel 22 (sinnen och beslut): källunderlag

*Källpass 6 december 2026. Kapitlet: `book/chapters/22-senses-and-decisions.tex`
(381 rader, läget vid 0424). Underlag: `book/material/22-senses-and-decisions.md`,
`docs/synens-axlar.md`. Arbetsfiler: `k22/` (cr = Crossref-poster och
biblioteksposter, oa = OpenAlex-poster, pdf = hämtade pdf:er, txt = textlager
ur dem (OCR för brooks-1986 och lima-1990, som är bildskanningar), reftxt =
textlager ur pdf:er som redan låg i `refs/`, `dl/abstracts.txt` =
sammanfattningarna ur Crossref/OpenAlex, `dl/PMC*.xml` = fulltext ur Europe
PMC:s REST-tjänst, `hamtlogg.tsv` = varje hämtförsök med http-kod).*

Läsnivåerna inom hakparentes efter varje påstående:
[läst i fulltext], [läst sammanfattningen], [bara bibliografiskt belagd],
[egen räkning], [andra hand], [ej verifierat mot källan].

**Om hämtningen.** Allt har gått med klientnamnet `kallpass/1.0
(bibliographic check)`, en begäran per adress. Spärrade värdar (403/429/
botkontroll) är noterade och lämnade; listan står sist. Inga arkivkopior,
speglar eller kurssidor har använts. Tre artiklar (banks-2015, moran-2015,
dorfman-2022) är lästa som fulltext-XML ur Europe PMC:s REST-tjänst
(`…/webservices/rest/PMCxxxx/fullTextXML`), eftersom pdf-värdarna spärrade;
de har alltså ingen sparad pdf. Tolman 1948 är läst i York-universitetets
transkription (Classics in the History of Psychology, html med originalets
sidbrytningar), också utan pdf. Brooks är läst i MIT-memot (A.I. Memo 864,
september 1985, från författarens egen sida), inte i tidskriftens sättning;
posten gäller tidskriftsartikeln. Olson m.fl. är läst i arXiv-versionen
(1408.1906v1), Aben m.fl. i författarversionen ur Antwerpens arkiv, Edwards
m.fl. i författarmanuset ur NERC:s arkiv; sidhänvisningar till dessa tre
ges därför inte som tidskriftssidor.

---

## 1. Synen

**Synfältet följer levnadssättet.** Walls (1942) sammanfattar äldre
mätningar: kaninernas optiska axlar ligger "nearly in a straight line", det
främre kikarfältet hos olika kaniner har uppmätts till 10 till 34 (grader;
gradtecknet har fallit bort i textlagret), och haren uppskattas ha
enögda fält på 190° som överlappar både framåt och bakåt (s. 296, efter
Lindsay Johnson) [läst i fulltext]. Däggdjurens hela synfält går "from 360
in some rodents through 250 in the dog, to 180° in a man" (s. 297) [läst i
fulltext]. Hästen: varje öga ser 215°, kikarfältet är 71°, och den kan inte
närmas obemärkt bakifrån av något större än dess eget huvud när huvudet
hålls uppe (s. 297) [läst i fulltext]. Kikarfältets bredd enligt Kahmann:
20° (eller mindre) till 40° hos gnagare, 60–80° hos hovdjur, 120° eller mer
hos katter och halvapor, högst 140° hos apor och människa; tamkatten 130°
kikarfält och 287° totalt (s. 297–298) [läst i fulltext]. Rovdjurens axlar
divergerar bara 4–9° hos kattdjuren (s. 296) [läst i fulltext]. Walls ställer
"the pursuers and the pursued" mot varandra (s. 296) [läst i fulltext].
(`walls-1942`; en äldre handbok, men talen är de som fortfarande citeras.)

Banks m.fl. (2015) ger den moderna, kvantitativa versionen: av 42 växtätande
bytesdjur på land har 36 horisontell pupill, och 26 av 27 bytesdjur har en
lateralitetsvinkel över 87° (ögonen pekar åt var sitt håll) (avsnittet
"Horizontally elongated pupils") [läst i fulltext]. Stora
lateralitetsvinklar ger breda enögda fält med liten kikaröverlappning och
minsta möjliga blinda zon; bytesdjurens strategi är att upptäcka rovdjur som
närmar sig längs marken och fly, och de måste samtidigt se tillräckligt
skarpt framåt för att springa i ojämn terräng (samma avsnitt) [läst i
fulltext]. Bakhållsjägare med framåtriktade ögon använder stereoseende för
att bedöma avståndet till bytet (avsnittet om vertikala pupiller) [läst i
fulltext]. Ögats storlek är ungefär proportionell mot roten ur ögonhöjden
(texten vid figur 3) [läst i fulltext]. (`banks-2015`.)

**Synskärpan och ögats storlek.** Veilleux & Kirk (2014): i ett urval av 91
däggdjursarter är ögats axiella längd och synskärpan signifikant positivt
korrelerade; därutöver hänger högre skärpa ihop med dagaktivitet och med
rovlevnad sedan ögonstorlek och släktskap kontrollerats [läst
sammanfattningen]. (`veilleux-2014`.) Kiltie (2000, *Functional Ecology*
14: 226–234): ögat växer långsammare än kroppen, skärpan snabbare än ögat,
så att skärpan blir ungefär proportionell mot kroppslängden [läst
sammanfattningen; ingen post]. Att "små däggdjur ser grovt" följer alltså
ur ögonstorleken, men källorna säger också att levnadssättet spelar in.
Något tal på en liten gnagares skärpa har jag inte läst [ej verifierat mot
källan].

**Sinnen kostar.** Mink m.fl. (1981): friska vuxna av de flesta
ryggradsdjur använder 2–8 % av basalomsättningen till centrala
nervsystemet, över 42 arter (3 fiskar, 3 groddjur, 2 kräldjur, 6 fåglar, 28
däggdjur); undantagen är mycket stora djur, tamdjur och primater [läst
sammanfattningen]. (`mink-1981`.) Moran m.fl. (2015) mätte det hos mexikansk
tetra: synens kostnad (ögon plus synloben) är 15 % av viloomsättningen hos
en ytlevande fisk på 1 g och sjunker till 5 % vid 8,5 g
(sammanfattningen och resultatavsnittet) [läst i fulltext]. Hjärnans
syreförbrukning var 1,603 mg O2 per timme och gram våtvikt, ögats 0,525
(tabell 1) [läst i fulltext]. För en ytfisk på 4 g är hjärnan 0,85 % av
kroppsvikten och står för 6,50 % av kroppens syrebehov (tabell 1) [läst i
fulltext], alltså 7,6 gånger kroppens medel per gram [egen räkning:
6,50/0,85]; ögonen 2,25 % av vikten och 5,56 % av syret, 2,5 gånger [egen
räkning]. Författarna kallar den dyra nervvävnaden "one hypothesis" för
grottdjurens synförlust och skriver att synsystemets andel hos ung ytfisk
(15 %) närmar sig människohjärnans (omkring 20–25 %) (diskussionen, med
hänvisning till Mink m.fl.) [läst i fulltext]. (`moran-2015`.) Niven &
Laughlin (2008) är översikten över sinnessystemens energikostnad och
avvägningen mot nyttan, med näthinnan hos kanin och fluga som mätta fall
[läst sammanfattningen]. (`niven-2008`.)

Talet "tjugo gånger kroppens medel" har jag inte hittat i något jag läst.
Det som går att räkna ur källorna ligger lägre: 2–8 % av omsättningen för
ett organ som hos de flesta däggdjur väger omkring en procent av kroppen
(den andelen har jag inte läst i någon källa [ej verifierat mot källan]),
och 7,6 gånger hos fisken ovan [egen räkning].

**Vad ett djur kan se på håll.** Zollner & Lima (1997, *Oikos* 80: 51–60)
mätte vitfotsmusens "perceptual range", avståndet på vilket den uppfattar
skog från öppen mark [bara bibliografiskt belagd; ingen post]. Den vore
rätt jämförelse för modellens 70–120 m och bör hämtas för hand.

## 2. Skymd sikt

**Synfältet som yta i landskapet.** Aben m.fl. (2018): en "viewshed" är
alla celler i en rasteryta som har fri siktlinje till en punkt; metoden är
flitigt använd i planering och arkeologi men sällan i ekologi, och av åtta
ekologiska studier tog bara två hänsyn till djurets synskärpa genom att
kapa synfältet vid ett tröskelavstånd (sammanfattningen och avsnittet "A
call for 'viewshed ecology'") [läst i fulltext]. Djurets val av plats är en
avvägning mellan att se och att vara dold (hänvisning till Camp m.fl. 2012)
[läst i fulltext; Camp själv andra hand]. (`aben-2018`.) Det är samma
storhet som modellens siktlinjer räknar; kapitlets modellstycke kan sägas
göra en viewshed per djur och timme.

**Rädslans landskap.** Laundré m.fl. (2010): rovdjursrisken ritas som
toppar och dalar över djurets område, och den kan mätas med
uppgivningstätheter (giving-up densities), vaksamhet och betesspår
(sammanfattningen) [läst i fulltext]. Hjorthonor i Yellowstone ökade sin
vaksamhet från 20 % till 47 % av tiden när vargen återinfördes (s. 5, med
hänvisning till Laundré m.fl. 2001) [läst i fulltext; ursprungsstudien
andra hand]. Pumor fällde svartsvanshjort längs skogskanter i 73 % av
fallen mot 6 % i öppen mark (s. 2, efter Laundré & Hernández 2003) [läst i
fulltext; andra hand]. Browns mått: fläckens avkastning när djuret ger upp
är summan av ämnesomsättningens, rovdjursriskens och de missade
tillfällenas kostnad, H = C + P + MOC (s. 2, efter Brown 1988) [läst i
fulltext; andra hand]. (`laundre-2010`.)

**Vaksamheten och de många ögonen.** Lima & Dill (1990): den vanliga
iakttagelsen är att individer i en födosökande grupp är vaksamma mindre av
tiden när gruppen är större, visat hos både däggdjur och fåglar (s. 625)
[läst i fulltext]. Förklaringen: vaksamheten tar av energiintaget, och fler
ögon som spanar låter var och en spana mindre utan att gruppens samlade
vaksamhet lider, förutsatt att alla larmas när någon upptäckt rovdjuret
(s. 626) [läst i fulltext]. Samma sida varnar för att detaljerna inte är
säkra. Grannar kan också skymma: stim och flockar betalar tätheten med
"obstructed vision" (s. 627) [läst i fulltext]. (`lima-1990`.) Elgar
(1989): Pulliams modell (1973) förutsäger att vaksamheten sjunker med
gruppstorleken; över femtio studier rapporterar sambandet, men de flesta
kontrollerar inte störande faktorer (födans täthet, avstånd till skydd,
sikten i miljön, gruppens sammansättning m.m.) och visar det därför inte
entydigt [läst sammanfattningen]. (`elgar-1989`; `pulliam-1973` [bara
bibliografiskt belagd].)

Olson m.fl. (2015) är den artificiella motsvarigheten och passar boken:
digitala bytesdjur som styrs av evolverade Markovnätverk, under simulerad
predation. Gemensam vaksamhet räcker för att selektera fram flockbete så
länge grupperingen inte har en direkt kostnad (konkurrens om föda), också
när utspädningseffekten kontrolleras; nära besläktade grupper som
fortplantar sig en enda gång utvecklar vaksamhet lättast
(sammanfattningen) [läst i fulltext, arXiv-versionen]. De två
förutsägelserna i "many eyes": individens vaksamhet sjunker med
gruppstorleken, och gruppen vinner betestid (inledningen) [läst i
fulltext]. (`olson-2015`.)

**Vaktposter.** Clutton-Brock m.fl. (1999): surikater turas om att vakta,
de vaktar från säkra platser, också ensamma djur vaktar, det finns inget
fast schema, och utfodring ökar vaktandet; vaktandet tolkas som individens
bästa val när magen är full och ingen annan vaktar [läst sammanfattningen].
(`cluttonbrock-1999`.)

## 3. Ropet

**Kontaktropet drivs av risken att tappa gruppen.** Fischer & Zinner
(2011, s. 1289) återger Cheney & Seyfarths babianstudie i Okavango: av
drygt 1 600 rop kom mer än 80 % från individer i gruppens bakre tredjedel,
92 % föll inom fem minuter från ett annat rop, och i uppspelningsförsök
svarade honorna i 7 av 36 försök, och då när de själva låg efter. Slutsatsen
är att "the immediate context and the risk of getting lost drives the
calling behavior, and not the intention to inform" [läst i fulltext;
ursprungsstudien andra hand]. Ropen var vanligare i skog än på öppen
flodslätt; olivbabianer i Uganda gruntade oftare i skog än i öppen mark,
medan en population i Nigeria inte gjorde det, så att "calling rates are
not simply determined by visibility" (s. 1289) [läst i fulltext].
(`fischer-2011`.) Det är nära modellens regel: den som inte ser någon ropar.

**Ljudets räckvidd.** Kontrollerat mot pdf:erna i `refs/`:
- Green m.fl. (2020): aktiv rymd bestäms av signalen, mottagarens sinnen och
  miljön, bakgrundsbruset inräknat (inledningen, s. 2); ropet 85,73 ± 1,98
  dB på 1 m, hanar 85,31 och honor 86,15, ingen skillnad (3.1);
  hörseltröskeln 28,33 ± 9,07 dB SPL vid 10 kHz, ur hjärnstamssvar (3.2);
  46,54 ± 1,53 dB av dämpningen inom de första 20 m; på 50 m 26,6 ± 1,1 dB
  mot bakgrundsbruset 26,3 ± 0,7 dB (3.3); 50 m är "a conservative
  estimate" (4) [läst i fulltext]. Dämpningen mättes med en syntetisk ton
  på 85 dB och mikrofon 9 cm över marken (2.5) [läst i fulltext].
  Diskussionen (s. 12): hjärnstamströsklar är typiskt 10–30 dB okänsligare
  än beteendetrösklar, Heffner & Heffner 1985 anger beteendetröskeln 9 dB
  för arten, så mössen "may be able to detect vocalizations at much further
  distances", men bakgrundsbruset (ca 26 dB) låg över beteendetrösklarna
  [läst i fulltext].
- Marten & Marler (1977): medelvärdet 14,7 dB/100 m är variansanalysens
  "grand mean" över alla platser, höjder och frekvenser (texten s. 277,
  tabell 1 s. 278: 14,66) [läst i fulltext]. Vid marknivå är dämpningen 9
  dB/100 m över medelvärdet (s. 279, figur 4A) [läst i fulltext]. Sfärisk
  spridning: "a quartering of energy … or halving of pressure with each
  doubling of distance" (s. 283) [läst i fulltext], alltså 6,0 dB [egen
  räkning: 20·log10 2].
- Jakobsen m.fl. (2021): de starkaste källnivåerna i luft ökar inte med
  kroppsmassan över nära fem tiopotenser (figur 3B) och når högst 125 dB re
  20 µPa på 1 m (figurtexten) [läst i fulltext].
- Heffner & Heffner (2007, s. 20): ett audiogram bestäms i beteendeförsök;
  hjärnstamssvar "often give estimates of hearing sensitivity that diverge
  from what an animal can actually hear"; 10 dB ligger ungefär en
  standardavvikelse över däggdjurens mediana bästa känslighet [läst i
  fulltext]. Att beteendetrösklarna är *lägre* står inte här utan hos
  Green (ovan).

Wiley & Richards (1978), Morton (1975), Seyfarth m.fl. (1980) och Kondo &
Watanabe (2009) är belagda mot Crossref men inte lästa [bara
bibliografiskt belagda; inga poster]. Kapitlet behöver dem inte för det
som står där nu.

## 4. Minnet

**Kartor i huvudet.** Tolman (1948): mot synen på hjärnan som en
telefonväxel mellan stimulus och respons ställer han fältteorin, där
intrycken arbetas om till "a tentative, cognitive-like map of the
environment" som anger vägar och samband och avgör responsen (s. 192);
kartorna kan vara smala remskartor eller breda och omfattande, och
skillnaden visar sig när miljön ändras (s. 193); i försöken med latent
inlärning hade råttorna lärt sig var maten och vattnet fanns utan
belöning (s. 196–197) [läst i fulltext, transkriptionen]. (`tolman-1948`.)

**Rumsminne och födosök hos stora växtätare.** Bailey m.fl. (1996, s. 392):
nötkreatur kom ihåg platser med mer och mindre föda i minst 24 timmar och
troligen mycket längre; de kunde i upp till 20 dygn minnas var 20 brickor
med gömd föda stod i ett rutnät av 64 (efter Laca 1995); i en åttaarmad
labyrint mindes de var de redan ätit efter upp till 8 timmar men inte efter
12. Sammanfattningen där: stora växtätare minns föda­platsernas läge och
relativa utbud (referensminne) i minst 20 dygn och vilka platser som nyss
tömts (arbetsminne) i minst 8 timmar [läst i fulltext; delstudierna andra
hand]. Referensminnet beskrivs som kartlikt (s. 392) [läst i fulltext].
(`bailey-1996`.) Merkle m.fl. (2014, s. 924): frigående bison i ett
landskap av ängar och skog mindes ängarnas läge och kvalitet och gick
selektivt till de lönsammare; de valde lönsamma ängar som de besökt
tidigare, starkare efter ett besök på en dålig äng [läst i fulltext;
talen ur sammanfattningen och resultaten, inga effektstorlekar återgivna
här]. (`merkle-2014`.) Fagan m.fl. (2013) är översikten över minne och
rörelse [läst sammanfattningen]. (`fagan-2013`.)

**Minnets förfall som modell.** Bracis m.fl. (2015): en rörelsemodell i
kontinuerligt rum och tid med två minnesströmmar: en långsam som drar
djuret mot bra områden och en snabb som stöter bort det från nyss betade,
med olika förfallstakt (φL < φS) (modellavsnittet, tabell 1–2) [läst i
fulltext]. Minnet förbättrar nästan alltid födosöket, mest där värdefulla
fläckar är glesa, sammanhängande och växer till fort (sammanfattningen)
[läst i fulltext]. (`bracis-2015`.) Det är en färdig form för det kapitlet
säger att modellen saknar ("not where the food was").

**Vägintegration.** Etienne & Jeffery (2004): många djur, människan
inräknad, kan återvända till utgångspunkten med enbart egenrörelsens
signaler; processen kallas vägintegration och kräver inga landmärken
[läst sammanfattningen]. (`etienne-2004`.)

**Sociala band.** Kontrollerat mot `refs/`:
- Marina m.fl. (2024a, s. 7): likheten i platsval är hög mellan dygn i följd
  och faller snabbt efter tio dygn, medan kontaktnäten varierar mer och når
  en platå efter 10 dygn [läst i fulltext]. Valideringen (3.3, s. 6): för
  de 200 kopar som hade flest kontakter halverades antalet kontakter när
  den ena kons datum kastades om [läst i fulltext].
- Marina m.fl. (2024b): positionsdata i två veckor från 149 kor; kor av
  samma laktationsnummer, kor födda inom sju dygn från varandra och nära
  släkt hade stadigare kontakter; korna var i medel omkring 4 år (2–9 år)
  [läst i fulltext]. Att banden *består i år* har studien inte mätt; den
  visar att födelsekamrater och släktingar har mer kontakt flera år efter
  födseln.

## 5. Beslutet

**Den gemensamma slutvägen.** McFarland & Sibly (1975): beteenderepertoaren
kan delas i klasser som inte kan förekomma samtidigt; varje "kandidat" har
en grad av konkurrenskraft som bestäms av läget i ett flerdimensionellt
"causal-factor space"; tävlan är en nödvändig följd av att djur inte kan
göra mer än en sak i taget och tänks ske i "the behavioural final common
path"; metoden prövades på hunger och törst hos duvor [läst
sammanfattningen]. (`mcfarland-1975`.) Uttrycket står alltså i titeln 1975.
Tinbergens hierarki (`tinbergen-1951`) och Lorenz hydrauliska modell är
inte lästa [bara bibliografiskt belagd, respektive ej verifierat mot
källan]; boken finns bara som utlåningsexemplar hos Internet Archive.

**Subsumptionsarkitekturen.** Brooks (memot 1985, avsnitt 2.1): roboten
byggs i "levels of competence": 0 undvik kontakt med föremål, 1 vandra
planlöst utan att stöta emot, 2 utforska genom att se platser på håll och
gå dit, och så vidare uppåt. Varje nivå byggs som ett lager ovanpå de
färdiga; det högre lagret får läsa det lägres data och "inject data into
the internal interfaces of level 0 suppressing the normal data flow", men
"the zeroth layer continues to run"; detta kallas "a subsumption
architecture" [läst i fulltext, OCR]. Systemet visas i artikeln styra "a
detailed simulation of the robot" (sammanfattningen) [läst i fulltext].
(`brooks-1986`.) Det lägsta lagret är alltså nödreflexen (undvik), och de
högre lagren är de mer sammansatta målen.

**Marginalvärdessatsen.** Bailey m.fl. (1996, s. 390) återger den så:
djuret bör gå till en ny fläck "when the marginal intake rate decreases
below the average intake rate", där medlet tas över habitatets fläckar
[läst i fulltext; Charnov själv andra hand]. (`charnov-1976` [bara
bibliografiskt belagd].)

**Föda mot risk.** Se Lima & Dill och Laundré m.fl. under 2. Mangel & Clark
(1986), McNamara & Houston (1986), Brown (1988), Sih (1980) och Pyke (1984)
är belagda mot Crossref men inte lästa och har inga poster; kapitlet nämner
dem inte.

## 6. Rörelsen

**Slumpvandringarna.** Codling m.fl. (2008): de mest använda
rörelsemodellerna bygger på utvidgningar av den enkla slumpvandringen;
översikten går igenom korrelerade och riktade (biased) slumpvandringar,
medelkvadratförflyttning och mått på slingrighet [läst sammanfattningen].
(`codling-2008`.) Kareiva & Shigesada (1983) heter "Analyzing insect
movement as a correlated random walk" och gäller alltså insekter
[bara bibliografiskt belagd]. (`kareiva-1983`; `turchin-1998` [bara
bibliografiskt belagd].)

**Områdesbegränsat sök.** Dorfman m.fl. (2022): ARS är växlingen mellan
riktad utforskning och koncentrerat sök som svar på att djuret stöter på
en resurs; i rummet betyder det att gå från rak till slingrande väg och
tillbaka (inledningen) [läst i fulltext]. Första beskrivningen är Laing
(1937) om en parasitstekel som saktade in och svängde oftare efter kontakt
med värden (avsnittet om ARS:s historia) [läst i fulltext; andra hand]. Mönstret är belagt
från protister till människor (inledningen) [läst i fulltext]. En
förutsättning är att målet inte kan uppfattas direkt: "All examples of ARS
involve targets with short detection ranges compared to the distance
between resource items" (avsnittet om förutsättningar) [läst i fulltext].
ARS kan ge steglängder som ytligt liknar Lévy-flykter (avsnittet om
modeller) [läst i fulltext]. (`dorfman-2022`.)

**Lévy-flykterna och kritiken.** Edwards m.fl. (2007): nya, högupplösta
data över vandringsalbatrossens flygningar ger "no evidence for Lévy flight
behaviour"; flygtiderna är gammafördelade; de mycket långa flygningarna i
de ursprungliga data var "spurious"; omräknade med likelihood och
Akaike-vikter visar inte heller de fyra ursprungliga datamängderna för
hjort och humlor några Lévy-flykter (inledande stycket) [läst i fulltext,
författarmanuset]. Bland författarna finns de som gjorde den ursprungliga
albatrosstudien (Viswanathan, Afanasyev, Buldyrev, Murphy, Stanley)
[läst i fulltext; jämfört med Crossref-posten för Viswanathan m.fl. 1996].
(`edwards-2007`.) Benhamou (2007): Lévy-liknande mönster kan uppstå ur en
blandning av vanliga slumpvandringar när djuret växlar mellan extensivt
och intensivt sök i fläckig miljö; mönstret ska inte förväxlas med
processen [läst sammanfattningen]. (`benhamou-2007`.) Kapitlet nämner inte
Lévy-flykter; detta är underlag om författaren vill ha en mening om dem.

**Intag och fart**, kontrollerat mot `refs/`: Shipley m.fl. (1994): tuggans
storlek skalar som M^0,72, avbitningstiden är oberoende av massan och i
medel 0,015 min per tugga, högsta intaget M^0,71 (sammanfattningen, ekv. 5,
figur 6) [läst i fulltext]. Spalinger & Hobbs (1992): tre fall (spridda
synliga, spridda dolda, koncentrerade synliga plantor); sök och hantering
kan överlappa i tid (sammanfattningen och avsnittet "Three prevalent
processes of foraging") [läst i fulltext].
Heglund & Taylor (1988, tabell 2, s. 305): föredragen travfart 1,09 ·
M^0,222; exponenterna för de fem "likvärdiga" farterna går från 0,176
(galopp) till 0,249 (lägsta travfart) [läst i fulltext].

---

## Nyckel, läsnivå, sparad pdf

| nyckel | läsnivå | sparad pdf (`refs/inkommande/`) |
|---|---|---|
| walls-1942 | fulltext (s. 296–298) | walls-1942.pdf (Internet Archives egen skanning, 41 MB) |
| banks-2015 | fulltext | ingen (läst som XML ur Europe PMC REST; pdf-värdarna spärrade) |
| moran-2015 | fulltext | ingen (läst som XML ur Europe PMC REST) |
| aben-2018 | fulltext (författarversion) | aben-2018.pdf |
| laundre-2010 | fulltext | laundre-2010.pdf |
| lima-1990 | fulltext (s. 625–627 närläst, OCR) | lima-1990.pdf (författarens sida) |
| olson-2015 | fulltext (arXiv v1) | olson-2015.pdf |
| fischer-2011 | fulltext | fischer-2011.pdf |
| tolman-1948 | fulltext (html-transkription) | ingen |
| merkle-2014 | fulltext | merkle-2014.pdf (CONICET:s arkiv) |
| bracis-2015 | fulltext | bracis-2015.pdf |
| bailey-1996 | fulltext (s. 390–392 närläst) | bailey-1996.pdf (University of Arizonas arkiv) |
| brooks-1986 | fulltext (memot 1985, OCR) | brooks-1986.pdf (A.I. Memo 864) |
| edwards-2007 | fulltext (författarmanus) | edwards-2007.pdf |
| dorfman-2022 | fulltext | ingen (läst som XML ur Europe PMC REST) |
| veilleux-2014 | sammanfattning | — |
| mink-1981 | sammanfattning | — |
| niven-2008 | sammanfattning | — |
| elgar-1989 | sammanfattning | — |
| cluttonbrock-1999 | sammanfattning | — |
| fagan-2013 | sammanfattning | — |
| etienne-2004 | sammanfattning | — |
| mcfarland-1975 | sammanfattning | — |
| codling-2008 | sammanfattning | — |
| benhamou-2007 | sammanfattning | — |
| charnov-1976 | post | — |
| kareiva-1983 | post | — |
| pulliam-1973 | post | — |
| tinbergen-1951 | post (bibliotekspost) | — |
| turchin-1998 | post (bibliotekspost) | — |

Elva pdf:er sparade. "Fulltext" för de långa verken betyder att jag läst de
angivna sidorna och sammanfattningen, inte hela verket: walls-1942 (814
sidor) bara s. 296–298; lima-1990 och bailey-1996 de närlästa sidorna plus
sökningar i resten.

## Kapitlets \note{...}

| rad | noten | läge |
|---|---|---|
| 34–35 | synfält och synskärpa hos däggdjur | **Går att stänga.** Synfälten: `walls-1942` s. 296–298 och `banks-2015`. Skärpan mot ögats storlek: `veilleux-2014` (sammanfattningen). |
| 37–38 | födosök efter gradient, inte karta | **Går inte att belägga; källorna säger emot.** Se punkt 1 nedan. |
| 44–45 | nervvävnadens kostnad, faktorn tjugo | **Delvis.** Kostnaden: `mink-1981`, `moran-2015`, `niven-2008`. Faktorn tjugo är inte belagd; se punkt 2. |
| 105–106 | vaksamhet, spaning, många ögon | **Går att stänga** för vaksamheten och gruppstorleken: `lima-1990` s. 625–626, `pulliam-1973`, med förbehållet i `elgar-1989`. Uppresningen på bakbenen hos de tre namngivna djuren är inte belagd; se punkt 6. |
| 205 | Aylor 1972 finns inte i refs/ | **Öppen.** Posten `aylor-1972` finns i references.bib; jag har inte försökt hämta filen (JASA, betalvägg). |
| 219–220 | vägintegration, rumsminne, igenkänning av individer | **Delvis.** Vägintegration: `etienne-2004`. Rumsminne: `tolman-1948`, `bailey-1996`, `merkle-2014`, `fagan-2013`. Igenkänning av individer: ingen källa läst (Kendrick m.fl. 2001 är bara belagd mot Crossref). |
| 254–255 | Tinbergen 1951, McFarland 1977 | **Delvis.** `mcfarland-1975` bär "final common path" och rummet av orsaksfaktorer. `tinbergen-1951` bara som post; Lorenz hydrauliska modell och McFarlands hysteres olästa. |
| 257 | Brooks 1986 | **Går att stänga, men meningen bör justeras.** `brooks-1986`; se punkt 12. |
| 305–306 | andelarna mätta vid 0417 | Modellens egen not, inte en källfråga. Jag har inte kört något. |
| 328–329 | Kareiva & Shigesada 1983, Turchin 1998 | **Poster finns** (`kareiva-1983`, `turchin-1998`), olästa; `codling-2008` (sammanfattningen) bär den korrelerade slumpvandringen. Se punkt 13. |
| 332 | Charnov 1976 | **Post finns** (`charnov-1976`), oläst; formuleringen stöds i andra hand av `bailey-1996` s. 390. Se punkt 14. |

## Ställen där kapitlets text säger något källorna inte stöder

1. **Rad 35–38**, "Nor does a foraging animal map its world. It takes in a
   rough impression … and follows the gradient." Källorna säger motsatsen
   om just betande däggdjur: nötkreatur minns födoplatsers läge och utbud i
   minst 20 dygn och nyss tömda platser i minst 8 timmar, och referensminnet
   beskrivs som kartlikt (`bailey-1996`, s. 392); bison minns ängars läge
   och kvalitet och väljer efter det (`merkle-2014`, s. 924); Tolmans
   råttor bygger "cognitive maps" (`tolman-1948`, s. 192–193). Meningen
   beskriver modellen, inte naturen, och den går emot kapitlets egen rad
   242–243, där avsaknaden av födominne står som en frihet. Ingen källa
   jag läst stöder gradienten som djurens sätt.
2. **Rad 40–42**, "of the order of twenty times the body's average". Inte
   belagt. `mink-1981` ger 2–8 % av basalomsättningen för hela centrala
   nervsystemet; `moran-2015` tabell 1 ger 7,6 gånger kroppens medel per
   gram för hjärnan hos en fisk på 4 g [egen räkning]. Modellens antagande
   på rad 70–71 (en kvarts hjärna vid tjugo gånger kroppens takt) vilar på
   samma obelagda tal.
3. **Rad 42–44**, "the classic explanation for why eyes are lost in cave
   animals". `moran-2015` kallar det "one hypothesis" och är den studie som
   först mätte kostnaden hos en grottfisk. "A leading hypothesis" vore
   täckt; "the classic explanation" är starkare än källan.
4. **Rad 31–33**, kaninen. Stöds (`walls-1942`, s. 296–297), med två
   tillägg ur samma sidor: haren har också ett bakre överlapp, och alla
   betare har inte ett smalt kikarfält (hästen 71°, hovdjur 60–80°).
   "Grazers and prey animals … see nearly all the way round" stämmer för
   hästen (215° per öga) men "only a narrow band in front" gäller kaninen.
5. **Rad 95–97**, "the law that Monsi and Saeki found … [eq. 1]". I
   översättningen som ligger i `refs/monsi-1953.pdf` (Annals of Botany 95:
   549–567, 2005) är den exponentiella lagen I = I0·e^(−KF) onumrerad; den
   införs "following the common form of the Beer–Lambert equation" och
   återkommer vid ekvation 3 (s. 557). Ekvation 1 (s. 556) är en annan
   formel (integralen över bladvinklarna). De fann alltså inte lagen utan
   tillämpade Beer–Lamberts form på bestånd; hänvisningen bör vara till
   s. 557 eller till sammanfattningens punkt 4.
6. **Rad 102–103**, "Prairie dogs, meerkats and ground squirrels rise on
   their hind legs to scan." Inte belagt i det jag läst. `cluttonbrock-1999`
   (sammanfattningen) säger att surikater vaktar från säkra platser, inte
   något om hållningen; präriehundar och jordekorrar har ingen läst källa
   (Hoogland 1979 citeras av Lima & Dill s. 625 för gruppstorlekseffekten).
7. **Rad 104–105**, "animals in groups can share it, so that each
   individual looks up less often". Stöds av `lima-1990` s. 625–626, men
   `elgar-1989` (sammanfattningen) säger att de flesta av de över femtio
   studierna inte visar sambandet entydigt. "Looks up less often" bör
   hellre vara "spends less time vigilant", som källan mäter.
8. **Rad 166**, "the best-measured case". Kapitlets eget omdöme; `green-2020`
   gör inget sådant anspråk.
9. **Rad 175–177**, "mammals hear somewhat better in behavioural tests than
   in brainstem recordings, so in the field it is the noise that sets the
   limit [heffner-2007, p. 20]". Heffner & Heffner säger på s. 20 bara att
   hjärnstamssvaren "diverge" från vad djuret hör. Riktningen och storleken
   (10–30 dB) och slutsatsen om bruset står i `green-2020`, diskussionen
   s. 12. Hänvisningen bör bytas till Green, eller delas.
10. **Rad 221–224**, "cows born at the same time or related keep their
    bonds for years [marina-2024b]". Studien följde korna i två veckor;
    den visar att födelsekamrater och släktingar har stadigare kontakt hos
    kor som i medel är fyra år, inte att banden följts i år. Rad 225–227:
    halveringen gäller de 200 kopar som hade flest kontakter (`marina-2024a`,
    3.3, s. 6), inte alla kontakter. Platån efter tio dygn står i klartext
    på s. 7, så "fig. 1" kan bytas mot sidan.
11. **Rad 248–254**. "Final common path" i beteendesammanhang är McFarland
    & Siblys titel från 1975, inte ett belagt uttryck hos seklets mitts
    etologer. Sammanfattningen stöder tävlan mellan oförenliga kandidater
    och rummet av orsaksfaktorer; "a hysteresis that keeps an ongoing
    behaviour going" och "emergencies take precedence over everyday needs"
    står inte där [ej verifierat mot källan]. Tinbergen och Lorenz är
    olästa.
12. **Rad 255–257**, "layered behaviours in which higher priorities
    suppress lower ones". Hos Brooks är lagren kompetensnivåer, inte
    prioriteter: lägst ligger att undvika kollision, högre upp vandring och
    utforskning; högre lager undertrycker lägre lagers utdata, men det
    lägsta fortsätter att gå. Ordningen är alltså omvänd mot behovstrappan,
    där nödläget ligger överst. Och 1985/86 styrde systemet en simulerad
    robot. Förslag i sak: "higher layers can suppress the output of lower
    ones".
13. **Rad 325–329**. "Animals searching for food rarely walk at random":
    den korrelerade slumpvandringen är en slumpvandring (`codling-2008`);
    det som avses är att stegen inte är oberoende. Kareiva & Shigesada 1983
    handlar enligt titeln om insekter. Förnamnet "Nanako" står inte i
    Crossref-posten (där "N."); jag har inte belagt det.
14. **Rad 330–332**, Charnov. Villkoret gäller den *marginella*
    intagstakten i fläcken mot medeltakten (`bailey-1996`, s. 390, andra
    hand); "the intake there" bör bli "the rate of intake there".
15. **Rad 350**, "inside biology's 0.17--0.24". Heglund & Taylors tabell 2
    (s. 305) ger 0,176–0,249 för de fem farterna, alltså 0,18–0,25
    avrundat. Kommer intervallet från en annan källa bör den anges.
16. **Rad 160–163**. Stöds; två preciseringar: 14,7 dB/100 m är medlet över
    platser, höjder och frekvenser i variansanalysen (s. 277–278), och
    sexdecibelsregeln står hos Marten & Marler som halverat tryck per
    fördubbling (s. 283). Endast Marler har förnamn i meningen.

## Påståenden jag inte lyckades belägga

- Rad 33–34: att små däggdjur "ser grovt" med ett tal på skärpan; och
  materialets tillägg om stavrika näthinnor, rörelsekänslighet och tapetum
  (jag sökte inte i Walls efter dem).
- Rad 40–42: faktorn tjugo (punkt 2).
- Rad 100–103: att små djur i högt gräs håller kontakt med hörsel och
  lukt, håller sig till kort växtlighet eller reser sig; uppresningen hos
  präriehundar, surikater och jordekorrar.
- Rad 218–220: socialt igenkänningsminne.
- Rad 251–254: Tinbergens hierarki, Lorenz hydrauliska modell, McFarlands
  hysteres.
- Rad 257–258: att nervsystemet är både ärvt och format av erfarenhet
  (ingen källa sökt).
- Rad 207–208: att däggdjur har individuella röster. Green m.fl. (s. 12)
  skriver tvärtom att gräshoppsmössens relativa sociala enkelhet minskar
  behovet av individuella signaturer [läst i fulltext]; det talar emot att
  just förlagan känns igen på rösten.

## Arbeten belagda mot Crossref utan post

Kiltie 2000 (10.1046/j.1365-2435.2000.00404.x; sammanfattningen läst) ·
Heesy 2004 (10.1002/ar.a.20116; sammanfattningen läst: orbitans konvergens
och kikarfältets överlapp är linjärt korrelerade över däggdjur) · Caves
m.fl. 2018 (10.1016/j.tree.2018.03.001) · Hughes 1971, kaninens synsystem
(10.1007/BF00142518) · Aiello & Wheeler 1995 (10.1086/204350) · Zollner &
Lima 1997 (10.2307/3546515) · Olsoy m.fl. 2015 (10.1093/biosci/biu189) ·
Camp m.fl. 2012 (10.1111/eth.12000) · Underwood 1982
(10.1163/156853982X00193) · Beauchamp 2008 (10.1093/beheco/arn096) ·
Hoogland 1979 (10.1016/0003-3472(79)90174-X) · Laundré m.fl. 2001
(10.1139/z01-094) · Kondo & Watanabe 2009
(10.1111/j.1468-5884.2009.00399.x) · Wiley & Richards 1978
(10.1007/BF00300047) · Morton 1975 (10.1086/282971) · Seyfarth m.fl. 1980
(10.1126/science.7433999) · Heffner & Heffner 2008, High-frequency hearing
(10.1016/B978-012370880-9.00004-9) · Bracis & Mueller 2017
(10.1098/rspb.2017.0449) · Janson 1998 (10.1006/anbe.1997.0688) · O'Keefe
& Dostrovsky 1971 (10.1016/0006-8993(71)90358-1) · Hafting m.fl. 2005
(10.1038/nature03721) · Clayton & Dickinson 1998 (10.1038/26216) ·
Mittelstaedt & Mittelstaedt 1980 (10.1007/BF00450672) · Kendrick m.fl. 2001
(10.1038/35102669) · Mueller & Fagan 2008
(10.1111/j.0030-1299.2008.16291.x) · McFarland 1977 (10.1038/269015a0) ·
McNamara & Houston 1986 (10.1086/284489) · Mangel & Clark 1986
(10.2307/1938669; titeln står i Crossref med stavfelet "Unifield") · Brown
1988 (10.1007/BF00395696) · Sih 1980 (10.1126/science.210.4473.1041) · Pyke
1984 (10.1146/annurev.es.15.110184.002515) · Maslow 1943
(10.1037/h0054346) · Viswanathan m.fl. 1996 (10.1038/381413a0) och 1999
(10.1038/44831) · Benhamou 2004 (10.1016/j.jtbi.2004.03.016) · Nathan m.fl.
2008 (10.1073/pnas.0800375105; sammanfattningen läst).

Inte belagda alls (ingen DOI, inte sökta i bibliotekspost): Land & Nilsson,
*Animal Eyes*; Stephens & Krebs 1986, *Foraging Theory*; Houston &
McNamara 1999; Ackley & Littman 1991; Lorenz 1950.

## Fria för människa, hämtas för hand

Värden spärrade den automatiska klienten (403 eller botkontroll); filen är
enligt OpenAlex eller förlaget fritt läsbar i webbläsare.

- banks-2015: https://doi.org/10.1126/sciadv.1500391 (också PMC4643806)
- moran-2015: https://doi.org/10.1126/sciadv.1500363 (PMC4643782)
- dorfman-2022: https://doi.org/10.1111/brv.12883 (PMC9796321)
- niven-2008: https://journals.biologists.com/jeb/article-pdf/211/11/1792/1262412/1792.pdf
- codling-2008: https://pmc.ncbi.nlm.nih.gov/articles/PMC2504494/
- Nathan m.fl. 2008: https://pmc.ncbi.nlm.nih.gov/articles/PMC2614714/
- Bracis & Mueller 2017: https://pmc.ncbi.nlm.nih.gov/articles/PMC5454266/
- Laundré m.fl. 2001: https://cdnsciencepub.com/doi/pdf/10.1139/z01-094
- Olsoy m.fl. 2015: https://scholarworks.boisestate.edu/cgi/viewcontent.cgi?article=1424&context=bio_facpubs
- charnov-1976: https://digitalrepository.unm.edu/cgi/viewcontent.cgi?article=1008&context=biol_fsp
- mink-1981: https://doi.org/10.25438/wes02.32736876 (Wesleyans arkiv)
- Hoogland 1979: https://hdl.handle.net/2027.42/23576 (Michigans arkiv)
- brooks-1986, memot: https://dspace.mit.edu/handle/1721.1/6432 (429 från
  MIT:s arkiv; samma memo hämtades från författarens sida)
- tolman-1948, transkriptionen: https://psychclassics.yorku.ca/Tolman/Maps/maps.htm

Inte fria: etienne-2004 (Genèves arkiv har filen men med begränsad
åtkomst); tinbergen-1951 (bara utlåning hos Internet Archive). Heffner &
Heffners förtryck av "High-frequency hearing" låg tidigare på Toledos
universitetssida men adressen leder nu till en startsida. Två adresser hos
Boston University (Viswanathan 1996, 1999) svarade inte alls.
