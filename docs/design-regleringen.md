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

### 1. Rangordning genom strid — contest

**Biologin.** När två djur betar samma fläck vinner det dominanta, och den
underlägsna får resterna eller flyttar. Det är Nicholsons contest, och den är
skälet till att bristen i naturen drabbar några hårt i stället för alla lite.

**Hur djuren vet vem som är dominant.** Rangordningen uppstår ur möten och
bärs av minne:

- **Bedömning före striden** (Parker 1974; Enquist och Leimar 1983). Djuren
  bedömer varandras förmåga att hålla en resurs genom signaler som är dyra att
  fejka: storlek, rop, uppvisning. Går signalerna inte att skilja trappas
  mötet upp stegvis, och den som först inser att den är svagare drar sig
  tillbaka.
- **Minne av enskilda motståndare.** Höns avgör rangen i ett fåtal
  hackstrider (Schjelderup-Ebbe 1922); därefter viker förloraren utan strid.
- **Vinnar- och förlorareffekter.** Den som vunnit vinner oftare nästa gång.
  Det räcker för att ge linjära rangordningar ur små skillnader.

En rangordning är därför **stabilare än styrkeskillnaderna under den**, och de
flesta konflikter löses utan strid. Det är det som gör contest till reglering
och inte bara till omfördelning.

**Vad ett vapen är.** Rovdjur skadar inte mer för att de är starkare, utan
för att de koncentrerar kraften: skada uppstår när trycket överstiger
vävnadens hållfasthet, och tänder och klor lägger kraften på en liten yta.
Betarnas vapen, horn och hovar, är trubbiga och ofta formade för ritualiserad
knuffkamp.

**Vad ett vapen kostar.** Tänderna är både vapen och verktyg: skärande
rovtänder kan inte mala växter, och utan malning når tarmens mikrober inte
cellulosan. Därtill ska vapnet byggas (protein och mineraler), drivas (stora
käkmuskler med ämnesomsättning även i vila) och bäras (massa som kostar vid
förflyttning), och det skadas vid användning: rovdjur bryter tänder, och bytet
slår tillbaka. I en beväpnad population blir dessutom varje strid mellan
artfränder farligare.

#### Förenklingen

Förståelsen ovan används för att välja förenklingar som behåller rätt
riktning. Det mesta av kostnaden faller ut av sig själv om vapnet är
**vävnad** och inte ett abstrakt tal, eftersom modellen redan räknar
fysiologin på massan.

1. **Ett locus, vapnet `w`.** `predation` omdefinieras från "benägenhet att
   anfalla" till vapnets storlek och skärpa, i [0, 1]. Benägenheten att
   använda det faller ut ur hunger, kost och bedömning.
2. **Vapnet är kroppsmassa.** Det utgör andelen `w · f_vapen` av den magra
   kroppen. Byggkostnaden följer tillväxtens energi och kväve,
   underhållet följer basalen ∝ M^0,75 och bärandet följer förflyttningens
   kostnad per kilo. Ingen ny kostnadskonstant behövs utöver `f_vapen`,
   vapnets massandel vid `w = 1`, som förankras i käkmuskulaturens och
   tändernas andel av kroppen hos rovdjur.
3. **Vapnet skär i stället för att mala.** Jäsningen av fiber sänks med
   `(1 − w)`: ett djur med fullt skärande tänder jäser ingenting, ett med
   trubbiga maler fullt. Det är den enda kopplingen till kosten, och den går
   genom tänderna.
4. **Alla djur kan skada.** En stöts energi följer muskelkraften ∝ M^(2/3),
   gånger vapnets verkan; skadan hos mottagaren är den energin delad med
   mottagarens massa, eftersom `D` är en andel av vävnaden. En skala delas med
   predationen och förankras i befintlig `attack_damage_per_s`.
5. **Striden är ömsesidig och avgörs inom ticken.** En tick är ungefär 14
   timmar och en strid tar minuter. Varje djur fortsätter tills den skada det
   tagit når dess gräns för att ge upp, och gränsen växer med vad fläcken är
   värd för det, hungern, och krymper med vad skadan kostar, reparationen mot
   reserven. Den som når gränsen först förlorar, och **båda** får den skada
   som hann uppstå. Uthållighetskriget har en sluten lösning.
6. **Vinnaren betar först.** Förloraren får det som återstår av fläcken. Djuren
   betar redan i tur och ordning i `_step_move_system`, så utfallet ändrar bara
   ordningen mellan dem som möts.
7. **Minnet ger rangordningen.** Varje djur minns utfallet mot varje
   motståndare, keyat på id som flockens `_flock` redan är. Den som minns en
   förlust viker utan strid. En vinnar- respektive förlorareffekt höjer eller
   sänker gränsen för att ge upp.
8. **Den underordnade utmanar när den ser en chans.** Den bedömer motståndaren
   på det som syns, storlek och skada, och utmanar om den skulle vinna
   uthållighetskriget nu.

**Vad som förenklas bort, och varför det är rimligt.**
- *Tändernas form och vapnets storlek som två loci.* Hos rovdjur utvecklas de
  tillsammans; ett locus bär båda.
- *Jäskammarens storlek som eget locus.* Den verkliga avvägningen för att
  kunna beta är en stor, dyr tarm. Här ligger den i tänderna (punkt 3) och i
  den uppehållstid som redan följer kroppsstorleken. Se den kända bristen
  nedan.
- *Mineralkostnad och slitage på vapnet.* Skadan i striden bär den del av
  användningens kostnad som betyder något för regleringen.
- *Ritualiserade strider.* De ska uppstå om de lönar sig, inte kodas.

**Känd brist vid sidan av.** `_digest` låter kosten styra smältningen av även
den lättsmälta delen: `dig = 0,80 · diet_eff`. En ren betare får då noll ur
kadavrets lättsmälta del och en ren köttätare noll ur växtens socker och
protein. I naturen är kött lättsmält för alla; det som kräver anpassning är
fibern. Avvägningen ligger alltså på fel komponent. Det är en egen rättelse
och blandas inte in här.

**Vad den skulle göra.**
- Bristen koncentreras till de underlägsna. Täckningens fördelning ska bli
  skev eller tvådelad under trängsel, inte bara förskjuten.
- **En liten kropp blir dyr i en trängd värld.** Den förlorar strider. Det är
  den kostnad som saknas för att hålla emot livshistoriens skenande (fynd 3),
  och den uppstår bara när det är trångt.
- De unga förlorar mot de vuxna, så ungdödligheten stiger med tätheten medan
  de vuxna behåller tillgången.
- Striderna bör bli färre när rangordningen väl finns.

**Att kontrollera före bygget.** Rörelsen läser inga andra djurs positioner
från samma tick (kontrollerat 22 september), så att ändra ordningen i
`_step_move_system` påverkar bara betet och i vilken ordning slumptalen dras.
Hur ofta betesfönster överlappar är däremot inte mätt, och det avgör hur stor
effekten kan bli.

**Risk.** Storleken ger ett övertag i striden, men den kostar i underhåll,
mognadstid och vapnets massa. Om övertaget väger tyngre blir
storleksselektionen enkelriktad uppåt. Det måste mätas.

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

1. **Vapnet (mekanism 1, punkt 1–3).** `predation` blir vapen med
   massandel och tandavvägning, och predationens skada går över till den
   gemensamma skadefysiken. Ingen strid mellan artfränder ännu.
2. **Striden (punkt 4–6).** Alla djur kan skada, striden är ömsesidig och
   vinnaren betar först. Inget minne: varje möte blir en strid.
3. **Rangordningen (punkt 7–8).** Minne, vinnar- och förlorareffekt,
   utmaning.
4. **Inkomstbaserad fortplantning** (mekanism 2).
5. Därefter efter utfallet: interferens, utvandring, refug. Tarmens
   avvägning (den kända bristen ovan) tas som egen rättelse.

Varje steg mäts med regleringsproben och könskvotsproben i minst fem frön mot
föregående steg:

- täckningens fördelning under trängsel: skev eller tvådelad i stället för
  förskjuten;
- födslar per djur och månad mot tätheten: ska falla före dödligheten stiger;
- ungdödlighet mot vuxendödlighet under kraschen;
- andelen bärare bland levande i kraschen, som mått på moderskostnaden;
- fortplantningen i den glesa fasen efter kraschen;
- medianmassans bana under boomen;
- boomens amplitud och utdödstiden, som utfall.

## Öppna frågor

- **Hur stor är `f_vapen`?** Vapnets massandel vid fullt vapen. Den förankras
  i hur stor del av kroppen käkmuskler och tänder utgör hos rovdjur, och
  markeras som förankrad, inte härledd.
- **Hur lång är inkomstens minne?** Tidskonstanten avgör hur snabbt
  fortplantningen svarar. Dräktighetens längd är en kandidat som redan är
  härledd.
- **Ska revir vara ett mål?** Om striden, minnet och platstrohet ger revir som
  utfall är det bättre än att bygga dem. Om inte blir revir ett eget steg.
- **Kön och rangordning.** Skadan delas med mottagarens massa. Räknas fostret
  in skyddar det en dräktig hona; räknas det inte gör det inte, fast det är
  hon som bär kostnaden. Valet avgör om moderskostnaden i kraschen dämpas
  eller förstärks, och det ska följa av hur skadan definieras, inte av en
  särregel för honor. I naturen slåss dessutom oftast hanarna om honor, inte
  om bete; striden om partner är en senare fråga. Mät andelen bärare bland
  levande i kraschen före och efter striden.
