# Designskiss — populationens reglering

*September 2026, reviderad 22 september efter 0236–0239. Status: förslag,
inte beslut. Underlag `docs/regleringen.md`. Uppdateras eller markeras som
ersatt när något av det byggs.*

Systerdokument: `docs/regleringen.md` äger mätningen, det här dokumentet
förslagen.

---

## Varför det här dokumentet finns

Faunan boomar och kraschar i varje körning sedan baslinjen, och dör ut. I
naturen är det undantaget. Sjöar fylls inte med fisk som sedan dör samtidigt,
och luften fylls inte med fåglar. Mätningen på 0235 visade att modellen har en
reglering, men att den slår till för sent och fördelar bristen fel:

1. **Konkurrensen är ren scramble.** I kraschen ligger 30–50 procent av de
   vuxna under underhåll samtidigt. Ingen grupp behåller tillgången.
2. **Fortplantningen reagerar inte på trängsel.** Mödrarna är välnärda vid
   parningen även i kraschen, eftersom de som fortfarande får mat är de som
   parar sig.
3. **Livshistorien skenar under boomen.** Selektionen gynnar liten kropp och
   tidig mognad; i ett frö krymper medianmassan femton gånger.
4. **Dräktighetens fördröjning är inte orsaken.** En månad är för kort.

## Vad som har hänt sedan skissen skrevs

Fyra patchar har ändrat parningen och könen. Ingen av dem rör regleringen,
men de ändrar underlaget för den.

- **0236–0237: parningen fungerar mekaniskt.** Parningsläget låser på, och
  partnerkanalen söker den andra rollen. Med 0237 levde fyra frön av fem vid
  månad 150, men inte för att kraschen uteblev: de få djuren efter kraschen
  hittade varandra, hängde kvar på 10–40 djur i flera år och växte sedan igen
  till en ny boom. **Svansen efter kraschen är det som räddar populationen.**
- **0238–0239: två kön, 1:1 vid födseln.** Parning sker bara mellan bärare
  och icke-bärare, och könet dras genom ett myntkast. Parningarna per redo-tick
  föll till en fjärdedel, och fyra frön av fem dör åter ut.
- **Honorna svälter först i kraschen.** Andelen bärare bland levande faller
  till 0,17–0,34 under månad 45–65, medan den över hela körningen är densamma
  som vid födseln. Dräktighet och laktation betalas ur en krympande föda. Det
  är en verklig moderskostnad, och den gör kraschen dubbelt skadlig: den tar
  just det kön som begränsar hur många ungar som kan födas.
- **Tre frön räcker inte.** Samma mekanism gav utdöende vid månad 124 och 85
  i samma frö (0235). Bruset i utdödstid är minst fyrtio månader.

Slutsatsen står sig: parningen är nu rätt, men populationen saknar
reglering. Varje förbättring av parningen har gett en större boom, och
kraschen har kvarstått.

## Principer

Förslagen ska följa projektets grundprinciper, och här är de särskilt skarpa.

- **Ingen bärförmåga som konstant.** Ett tak på antalet djur, en logistisk
  term eller en dödlighet som stiger med `N/K` vore exakt den motkraft som
  CLAUDE.md förbjuder: den producerar utfallet i stället för att modellera en
  process. Regleringen ska falla ut ur något djuren *gör*.
- **Utfallet är inte målet.** Att populationen överlever i fem frön av fem är
  inte acceptanskriteriet. Kriteriet är att mekanismen gör det den påstås göra,
  mätt i de storheter som `docs/regleringen.md` redan mäter. Överlevnaden
  redovisas som utfall.
- **En mekanism per patch**, med minst fem frön och regleringsproben som
  instrument.
- **Varje ny storhet har en läsare.** Ingen skrivyta utan konsument.

## Vad som finns i dag

- **Födan delas i agentordning.** `_step_move_system` går igenom djuren en i
  taget, och varje djur rör sig och betar innan nästa står på tur. Där två
  djurs betesfönster överlappar tar det som kommer först i `self.agents` av
  beståndet, och det andra får resten. Nyfödda läggs sist i listan, så
  ordningen är ungefär äldst först. Det är en dold och godtycklig prioritet,
  och den är inte mätt. Den kan vara en svag contest av fel skäl, och den
  ändras så fort en orelaterad patch ändrar listans ordning.
- **Betet är söktidsbegränsat** (`graze_take_frac`, `graze_handle_h`). Det tar
  från floran i ett fönster med radie `graze_reach_cells = 1` runt djuret och
  över den yta djuret hinner svepa under ticken. Betet läser florans täthet,
  inte artfrändernas. Andra djur påverkar intaget bara genom att beståndet
  redan är uppätet.
- **Fortplantningsgrinden läser kapital.** `_ready_to_reproduce_slot` kräver
  mognadsmassa (`M_repro_min`), `E_frac ≥ E_repro_min` och säsong. Det är
  lagrad energi och kroppens storlek, inte inkomst.
- **Flockningen drar djuren samman** och verkar därmed mot utspridning under
  trängsel.

## Kandidatmekanismer

Sex mekanismer som reglerar verkliga populationer, ordnade efter hur väl de
träffar mätningens fynd och hur mycket modell de kräver.

### 1. Rangordning vid betet — contest

**Biologin.** När två djur betar samma fläck vinner det dominanta, oftast det
större eller det i bättre kondition. Den underlägsna får resterna eller flyttar.
Det är Nicholsons contest, och den är skälet till att bristen i naturen drabbar
några hårt i stället för alla lite.

**I modellen.** Eftersom djuren redan betar i tur och ordning är ordningen
själva prioriteten. Rangordningen behöver alltså inte byggas som ett nytt
betespass per cell: det räcker att **loopen i `_step_move_system` sorteras
efter dominans** i stället för efter listans ordning. Dominansen läses ur tal
som redan finns, kroppens massa, möjligen viktad med kondition. Den
underlägsna får det som återstår, och eftersom betet är söktidsbegränsat blir
förlusten graderad och inte binär.

**Vad den skulle göra.**
- Bristen koncentreras till de underlägsna. Täckningens fördelning ska bli
  skev eller tvådelad under trängsel, inte bara förskjuten.
- **En liten kropp blir dyr i en trängd värld.** Det är den kostnad som
  saknas för att hålla emot livshistoriens skenande (fynd 3), och den uppstår
  bara när det är trångt, vilket är just när den behövs.
- De unga är de underlägsna, så ungdödligheten stiger med tätheten medan de
  vuxna behåller tillgången. Det är det mönster som regleringen i naturen
  oftast har.

**Kostnad.** En sortering per tick, `O(n log n)`.

**Att kontrollera före bygget.** Samma loop flyttar också djuren, så
sorteringen ändrar även i vilken ordning de rör sig. Det är ofarligt om
rörelsen inte läser andra djurs positioner från samma tick, men det ska
verifieras. Slumptalen dras dessutom i ny ordning, så banan ändras även där
ingen betar samma fläck.

**Risk.** Om dominansen är ren massa blir storleksselektionen enkelriktad
uppåt. Den balanseras i dag av att en stor kropp kostar mer i underhåll och
mognar senare, men det måste mätas.

### 2. Inkomstbaserad fortplantning

**Biologin.** Många djur fortplantar sig på inkomst snarare än kapital: det
avgörande är om den aktuella födotillgången räcker till att bära en
dräktighet, inte hur mycket som ligger lagrat. En mätt hona i en betad värld
avstår, eftersom intaget per dag inte längre räcker till både underhåll och
foster.

**I modellen.** Grinden läser, utöver dagens villkor, djurets **nettointag den
senaste tiden** mot vad dräktigheten kommer att kräva per månad. Intaget finns
per tick i `last_flux`; dräktighetens behov kan räknas ur fostrets tillväxt,
`Body.gest_rate()`, gånger energin per kilo foster. Ett glidande medel över
intaget blir ett nytt tillstånd, och dess tidskonstant måste härledas, inte
kalibreras. En kandidat är dräktighetens egen längd.

**Vad den skulle göra.**
- I en scramble faller *alla* djurs inkomst när floran betas ner, även hos dem
  som fortfarande har full reserv. Fortplantningen stryps då innan
  dödligheten stiger, vilket är ordningen i naturen.
- **Honorna skulle inte gå in i en dräktighet de inte kan bära.** Det angriper
  moderskostnaden i kraschen direkt: i dag svälter bärarna först, därför att
  de påbörjat dräktigheter som betalas ur en krympande föda.

**Kostnad.** Mycket liten. Ett glidande medel per djur och en jämförelse i
grinden.

**Risk.** Grinden blir strängare överallt, också i glesa populationer. 0237
visade att det är svansen efter kraschen som räddar populationen, och där är
varje födsel avgörande. En inkomstgrind som stryper fortplantningen i svansen
kan göra utfallet sämre, även om den dämpar boomen. Fortplantningen i den
glesa fasen ska därför mätas för sig.

### 3. Interferens vid betet

**Biologin.** Djur som betar tätt stör varandra. Tid går åt till möten,
vaksamhet och aggression, och intaget per djur faller med tätheten innan
resursen är slut. Det är Beddington–DeAngelis funktionella svar.

**I modellen.** En term i betets söktid som växer med antalet artfränder i
betesfönstret. Mötestiden kan härledas ur möteshastigheten: täthet gånger
fart gånger detektionsbredd gånger tid per möte.

**Vad den skulle göra.** Intaget faller med tätheten även där floran är
riklig, så boomens tillväxt bromsas tidigare. Men den är symmetrisk, alltså
fortfarande scramble. Den kompletterar mekanism 1, men ersätter den inte.

**Kostnad.** Liten, men inte gratis. Betet räknar i dag bara florans täthet.
Artfrändernas täthet finns i faunans cellindex, som `_acquire_neighbours`
bygger, men den måste göras tillgänglig för betet.

### 4. Revir

**Biologin.** Individer försvarar ett område. Antalet revir begränsar antalet
som fortplantar sig, och resten blir vandrare med låg reproduktion. Det är
den starkaste regleringen i naturen, men den kräver minne av ett hemområde,
försvar och kostnad för försvar.

**I modellen.** Stort. Rörelsen har i dag ingen platstrohet. Mekanism 1 kan
ge revir som utfall om djuren också återvänder till fläckar där de vunnit.
Det är ett skäl att bygga 1 först.

### 5. Täthetsberoende utvandring

**Biologin.** Trängda individer, oftast unga och underlägsna, lämnar och
söker tomma områden. Det sprider betet och räddar lokala populationer ur
utdöende.

**I modellen.** Trängsel skulle höja riktningspersistensen (`pheno_dir_tau`)
och sänka flockningens kohesion. Flockningen verkar i dag åt andra hållet.
Den blir naturligare efter mekanism 1: den underlägsna som förlorar ett bete
har ett skäl att flytta.

### 6. Växternas refugier

**Biologin.** När växterna blir glesa blir betet ineffektivt innan de är slut
(typ III-svar), och växter har delar som inte kan betas.

**I modellen.** Rötterna är redan oätliga. Söktidsbegränsningen ger ett typ
II-svar. Floran i frö 5 betades ner till en tiondel, så en refug kan behövas,
men den bör prövas efter 1 och 2, som verkar på djuren.

## Förslag till ordning

0. **Gör om regleringsmätningen på dagens HEAD.** Mätningen gjordes på 0235,
   före två kön och innan partnerkanalen blev rätt. Proben finns
   (`runs/reglering/probe_reglering.py`) och ändrar inte banan, så det är en
   körning och ingen patch. Den ger referensen som stegen nedan mäts mot.
1. **Mät dagens dolda prioritet.** Hur mycket betyder agentordningen för vem
   som äter? En instrumentpatch, bitidentisk.
2. **Rangordning vid betet** (mekanism 1). Adresserar scramble och
   livshistoriens skenande på en gång.
3. **Inkomstbaserad fortplantning** (mekanism 2). Adresserar att
   fortplantningen inte läser trängsel, och moderskostnaden i kraschen.
4. Därefter efter utfallet: interferens, utvandring, refug.

Varje steg mäts med regleringsproben och könskvotsproben i minst fem frön och
redovisas mot referensen från steg 0:

- täckningens fördelning under trängsel: skev eller tvådelad i stället för
  förskjuten;
- födslar per djur och månad mot tätheten: ska falla före dödligheten stiger;
- ungdödlighet mot vuxendödlighet under kraschen;
- andelen bärare bland levande i kraschen, som mått på moderskostnaden;
- fortplantningen i den glesa fasen efter kraschen;
- medianmassans bana under boomen;
- boomens amplitud och utdödstiden, som utfall.

## Öppna frågor

- **Dominans av vad?** Massa ensam, massa och kondition, eller en ärftlig
  aggressivitet med en kostnad? Det sista ger en ny axel och en ny avvägning,
  men också ett nytt locus.
- **Hur lång är inkomstens minne?** Tidskonstanten avgör hur snabbt
  fortplantningen svarar. Dräktighetens längd är en kandidat som redan är
  härledd.
- **Ska revir vara ett mål?** Om mekanism 1 och platstrohet ger revir som
  utfall är det bättre än att bygga dem. Om inte blir revir ett eget steg.
- **Kön och rangordning.** Räknar dominansen med fostrets massa får en
  dräktig hona företräde; räknar den bara kroppens egen massa får hon det
  inte, fast det är hon som bär kostnaden. Valet avgör alltså om
  moderskostnaden i kraschen dämpas eller förstärks. Det ska vara ett utfall
  av hur dominansen definieras och inte en särregel för honor. Mät andelen bärare bland
  levande i kraschen före och efter mekanism 1.
