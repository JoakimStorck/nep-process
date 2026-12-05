# 19 Plantans liv och död — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

*Huvudkällor i repot: `docs/vaxternas-livscykel.md` 1, 3.1–3.2, 3.8, 4, 6,
7.2–7.5, 8, 10.5–10.7, 10.9, 10.12, 11–12 (§2, §7 och §13 ligger efter
koden: livslängden `6·40^s` är ersatt av röterisken sedan 0295); KRONIKA
0291, 0294, 0295, 0361, 0385, 0416–0417; rapporterna
`rapporter/2026-11-30-floran-500-ar.md` och
`rapporter/2026-11-30-heuristik-granskning.md`; koden `phenotype.py` (rad
1255–1310, 1525–1660), `population.py` (`_tillvaxt_flora_numpy`,
`_dispersal_system_flora`, `_landningsplats`, `_rot_klimat`,
`_forna_och_staende_dod`), `flora_growth.py`.*

## Kapitlets bärande fråga

Vad som avgör hur fort en växt växer, hur många och hur stora frön den
sätter, var avkomman hamnar och hur den till sist dör, och om olika sätt att
leva kan uppstå ur det. Läsaren ska förstå att modellen inte har några arter
och inga livsformer i koden, bara ärftliga tal och kostnader, och att den
stora frågan, om gräs, buske och träd kan uppstå av sig själva, ännu är
obesvarad.

---

## 19.1 Tillväxten och minimilagen

**I naturen.** Minimilagen förknippas med Justus von Liebig (och Carl
Sprengel före honom) och jordbruksgödslingen på 1800-talet: skörden begränsas
av den näring som är knappast i förhållande till behovet, inte av summan
[allmän kunskap — källa behövs]. Bilden är tunnan med bräder av olika längd.
Ekofysiologin har nyanserat den: Bloom, Chapin och Mooney (1985) visade att en
växt som fördelar sin tillväxt ekonomiskt blir *lika begränsad av alla
resurser*, så att ett tillskott av vilken som helst ger lite (`bloom-1985`,
förutsägelse 3, s. 368). I ett verkligt bestånd skiftar det som binder med
årstiden: i fuktig tempererad gräsmark ligger produktionens topp sent på
våren och försommaren och avtar under sommaren (`wingler-2016`, s. 2, efter
Hurtado-Uria 2013).

**Temperaturen** verkar på tillväxten på ett annat sätt än på fotosyntesen.
I kyla hämmas celldelningen och cellsträckningen, växten blir
sink-begränsad, och fotosyntatet lagras (`wingler-2016`, s. 2). Peacock mätte
bladförlängningen hos engelskt rajgräs i fält: den följer
dygnsmedeltemperaturen exponentiellt utan någon tröskel, med högsta takt
32,2 mm per dygn (`peacock-1975-I`, s. 107, 111, tabell 3). Temperaturen verkar
vid stamspetsen, som hos gräs sitter vid markytan (`peacock-1975-II`). Vid
samma temperatur växer bladen 20–100 % fortare på våren än på hösten, av en
inre orsak kopplad till blomningen (`peacock-1975-III`, s. 688), och inom
varje fas är sambandet linjärt, brantare efter blomanläggningen
(`peacock-1976`, tabell 1 s. 229). På våren styr markens temperatur på 5–10 cm
djup (`wingler-2016`, tabell 1 s. 4).

**I modellen.** *Byggt.*

- **Tillväxten är Liebigs minimum** av tre tal: vad som återstår till
  vuxenmassan, vad reserven av kväve räcker till, och kolförrådet efter det
  som går till fröna (`docs/vaxternas-livscykel.md` 3.8; tillväxtpasset):
  `dm = min(vuxenmassa − m, reserv / n(s), förråd − kol_till_frön)`.
- Bakom de tre ligger egna minimum: kolet är redan det mindre av ljus och
  vatten (kapitel 17.4), kvävet det minsta av rötternas förmåga, tillgången
  och behovet (kapitel 18.1).
- **Temperaturen** verkar på tre ställen, inget av dem på inbyggnaden:
  bruttoproduktionen (MOD17:s f(TMIN), gemensam), andningen (Q₁₀) och
  näringsupptaget (en ärftlig gaussisk grind kring `T_opt` med bredden
  `T_bredd`).
- **Förnafallet** är underhållets flöde: plantan fäller
  `0,083 · (1 − s) + 0,0083 · s` av sin massa per månad, så att en labil planta
  omsätts på ett år och en vedartad på tio. Skottets del står kvar som stående
  döda (19.4). Kväve återtas ur bladen innan de fälls (62,1 %, 0291).

*Mätt:* vad som binder har skiftat genom versionerna, och det är så modellens
minimilag syns:

| version | vattenbundna | ljusbundna | övrigt |
|---|---|---|---|
| 500-årsförsöket (0272) | 0,93 | 0,016, bara kring vintersolståndet | vuxenmassan binder aldrig |
| 0279 | 0,33–0,41 | 0,17–0,19 | sommaren binds av upptaget, vintern av ljuset |
| 0293 (MOD17) | 0,26 | 0,52 | |
| 0295 (röterisken) | 0,11 | 0,48 | |

Årstiden efter 0279 (10.6a, en körning): på sommaren band näringsupptaget
trots 12,7 g fritt kväve per m², på vintern ljuset, och produktionen blev jämn
över året. Med MOD17 (0293) och förrådet (0385) fick produktionen en vårtopp,
men vintern bygger fortfarande när kvävet räcker (kapitel 17.5).

**Förankring.** Formen `min(…)` är Liebig som räkneregel; den är inte
förankrad i en källa i refs/. Förnafallets takter saknar källa (granskningen:
D; ersättning bladens livslängd ur LMA, `wright-2004`, och rötternas omsättning
ur `gill-2000`). Kväveåtertagningen: `vergutz-2012`, s. 211 (globalt medel
62,1 % över 948 observationer; gräs 74,6 %). Peacocks kurva och Winglers
sink-begränsning: *Förslag* 10.7.

**Friheter.**

- **Ingen sink-begränsning i kylan:** kroppen byggs lika fort vid 2 °C som
  vid 17 °C om kol och kväve finns. Peacocks kurva, `f(T)` = 0,03 vid 0 °C,
  0,33 vid 10 och 1 vid 17 °C, ligger klar som förslag (10.7).
- **Den ärftliga temperaturgrinden på upptaget saknar källa,** och bredden
  kostar inget, så den glider mot taket 18 °C (optimum 12,3 °C, bredd 13,8 °C
  vid 0279; 10.6a).
- **Vuxenmassan binder aldrig:** ingen planta når den, så egenskapen
  uttrycks inte och kan inte selekteras (7.4; rapporten 3.4: median 0,52 kg
  mot 26 kg, 23 % mogna).
- **Förnafallet följer inte årstiden:** bladen dör i jämn takt; torka och kyla
  borde påskynda det (öppen punkt efter 0361).
- **Tillväxten saknar en högsta takt** (RGRmax): en planta växer så fort
  resurserna medger.

**Vägval.** Principen "inkomst skild från allokering" (§1 punkt 1) bär
kapitlet: vad plantan tjänar bestäms av rotarea, bladarea och den lokala
tillgången, inte av vad den vill bygga. Ett tidigare upptag fördelat efter
tillväxtunderskottet gav inkomst åt den som deklarerade hög vuxenmassa och är
falsifierat (§8).

> **Formler för referens.**
> - ★ Liebig i modellen: `dm = min(vuxenmassa − m, reserv / n(s), förråd − kol_till_frön)`.
> - Förnafall per månad: `0,083 · (1 − s) + 0,0083 · s`.
> - Upptagets grind: `exp(−½ · ((T − T_opt)/T_bredd)²)`.
> - Peacocks form (förslag): `f(T) = (α + β·e^(k·T)) / 32,2`, klämd till [0, 1],
>   α −2,16, β 3,19, k 0,14 (luft 5 cm, `peacock-1975-I` tab. 3).

---

## 19.2 Fröet: storlek mot antal

**I naturen.** En förälder med en given budget för fortplantning kan göra
många små eller få stora avkommor. Smith och Fretwell visade 1974 att det
finns en **optimal fröstorlek** om avkommans överlevnad stiger med
investeringen men mättas: föräldern maximerar antalet gånger överlevnaden,
och optimum ligger där en linje från origo tangerar
överlevnadskurvan (`smith-1974`, s. 499–501, fig. 1–2). Kurvan måste börja en
bit från noll, eftersom en avkomma åtminstone måste bära en full uppsättning
gener, och vara tillräckligt böjd (s. 500). Optimum beror på miljön men inte
på hur stor budgeten är: en rikare förälder gör fler frön, inte större.

Westoby gör fröets massa till den tredje axeln i LHS-schemat: den är inversen
av antalet frön per satsad enhet och uttrycker "the capacity to colonize
growth opportunities at a distance" (`westoby-1998`, sammanfattningen). Stora
frön ger groddplantor som klarar skugga, torka och konkurrens bättre, små
frön når fler platser [allmän kunskap — källa behövs; Moles & Westoby 2004,
som granskningen föreslår, finns inte i refs/]. Frömassan spänner över mer än
tio tiopotenser mellan arter, och gräsmarkens örter och gräs har frön på
milligram [allmän kunskap — källa behövs; Moles m.fl. 2005 saknas].

**I modellen.** *Byggt* (`docs/vaxternas-livscykel.md` 4, 6;
`phenotype.establish_p`, `_dispersal_system_flora`).

- **Fröets massa är ett ärftligt drag,** log-likformigt mellan 0,1 g och 0,5
  kg (`_T_SEED_MASS`).
- **Fröet har en egen sammansättning,** s = 0,15, oavsett moderns.
- **Budgeten** kommer ur två pooler: kväve (`repro_alloc` av upptaget) och
  kol (samma andel av kolförrådet), med taket 64 frön per pass.
- **Tre grindar** måste alla passeras: kvävepoolen räcker till ett frö,
  kolpoolen räcker till ett frö, och plantan väger minst tre gånger sitt frö
  och sin mognadsandel av vuxenmassan.
- **Antalet** är det minsta av 64, kvävepoolen delad med fröets kvävekostnad
  och kolpoolen delad med fröets massa.
- **Etableringen** är en Hillfunktion med exponent 2 på fröets förråd (fröets
  massa minus apparaten, 19.3): `p = förråd² / (förråd² + h²)`. Med
  exponenten 2 har fitness `p/m` ett inre optimum exakt vid `h`; en vanlig
  mättande funktion har inget, och då vinner alltid det minsta fröet
  (`phenotype.py`-kommentaren).
- **h växer med trängseln i målcellen,** `h = 0,05 kg · e^(2·trängsel)`, så
  stora frön vinner där det är trångt och små där det är öppet.

*Mätt:*

- Frömassan har ett inre optimum (Smith–Fretwell bekräftat sedan 0056) och
  följer trängseln: 0,007 kg vid start, 0,157 kg efter 500 månader i median
  (7.5), 0,21–0,25 kg i 500-årsförsöket (rapporten 3.2).
- Fröregnet möter i median trängseln ~2,3, där h ≈ 5 kg i stället för 0,05
  (0198; äldre mätning).

**Förankring.** Formen: `smith-1974` (Hillexponenten 2 är modellens sätt att
ge kurvan Smith & Fretwells böjning, inte ett tal ur källan). Axeln:
`westoby-1998`. **`ESTABLISH_HALF` = 0,05 kg och `ESTABLISH_CROWD` = 2,0 är
kalibrerade, inte härledda:** 2,0 ger "fri etablering på öppen mark, omkring
hälften vid halvt sluten och några procent vid sluten" (`phenotype.py`).

**Friheter.**

- **Fröna är tio tusen gånger för tunga.** Ett frö på 0,16–0,25 kg är en
  rotknöl eller ett skott, inte ett gräsfrö (granskningen 3.5: D). Det hänger
  ihop med A8: om modellplantan är en klon kan dess "frö" läsas som en
  ramet som lossnat; det är en tolkning, inte ett beslut.
- **`ESTABLISH_CROWD` är en protes** för saknad underhållsrespiration
  (CLAUDE.md; §9). Respirationen finns sedan 0293–0294, men protesen
  avvecklas sist, efter respirationen, en ändring per körning, och inget
  annat steg (till exempel rötterna som skivor, 10.12) får ta bort den på
  vägen. Granskningen påpekar att konkurrensen därmed räknas två gånger, i
  etableringen och i passet (H16).
- **Trängseln är inte upptagets anspråk:** etableringen räknar
  `Σ min(1, m / B_K)`, definitionen från före 0063, medan anspråket är
  rotarean (§12, motsägelse i koden).
- **64 frön per pass** är en beräkningsgräns som används som biologiskt tak
  (granskningen: D).
- **Fröet är förrådet, inget annat:** ingen frövila, inget skal, ingen
  kemi.

**Vägval.** Fröet var tio procent av moderns vuxenmassa, vilket gav ett träd
på 44 kg ett frö på 4,4 kg och gjorde storleksaxeln skalfri, så att den bara
kunde falla (`_dispersal_system_flora`-docstringen). Fröet fick en egen
strukturandel i 0062, eftersom moderns struktur gav vedartade mödrar 4,5
gångers rabatt på varje frö. En linjär trängselterm var uppmätt verkningslös
(0059): vid ΣA = 1,44 etablerade sig ett frö på 0,15 kg med 60 %. Skalfria
grindar (70 % eller 20 % av vuxenmassan) gav en steril flora och låste 944 kg
näring i pooler (w1, 0059). Alla tre är *Falsifierade* (§8).

> **Formler för referens.**
> - ★ Etableringen: `p = förråd² / (förråd² + h²)`, `h = 0,05 · e^(2·trängsel)`;
>   föräldrens vinst per satsad enhet ∝ `p / m`, med optimum vid `förråd = h`.
> - Antalet frön: `min(64, kvävepool / (m_frö · n(0,15)), kolpool / m_frö)`.
> - Grinden för storleken: `m ≥ max(3 · m_frö, mognadsandel · vuxenmassa)`.

---

## 19.3 Spridning och etablering

**I naturen.** De flesta frön faller nära modern, men en liten andel förs
långt, så att spridningskärnan, fördelningen av avstånd, har en tung svans
[allmän kunskap — källa behövs; Thomson m.fl. 2011 och Katul m.fl. 2005,
som granskningen nämner, saknas i refs/]. Höjden vid frigöringen och fröets
vingar eller pappus avgör hur långt vinden bär. Att stora frön faller nära är
ett syndrom som selektionen byggt, inte en fysisk nödvändighet (resonemanget
i `phenotype.py` vid `DISPERSAL_SCALE`). Etableringen avgörs av var fröet
landar: på bar mark, i en lucka, eller i skuggan och rotzonen hos etablerade
plantor [allmän kunskap — källa behövs]. Westoby knyter frömassan till
förmågan att kolonisera på avstånd och höjden till hur mycket som hinns med
mellan störningarna (`westoby-1998`, sammanfattningen).

**I modellen.** *Byggt* (§4; 0208, 0416–0417).

- **Avståndet** dras i kontinuerligt rum kring moderns plats: en skala
  `L = 0,6 · vuxenmassa^(1/3) · apparat^(1/3) / m_frö^(1/6)` i cellbredder,
  gånger `E^(1/0,7)` med E exponentialfördelad, och en likformig riktning.
  Frigöringshöjden kommer ur vuxenmassan, inte ur skottets höjd.
- **Apparaten** (vinge, pappus) är en ärftlig andel 0–0,5 av fröet som ökar
  avståndet men minskar förrådet.
- **Fröet står där det landade** (0417): landningspunkten blir plantans
  plats i cellen. Landar det utanför den öppna regionen speglas cellen in.
- **Etableringen** dras innan en plats i storen tas: ett frö som inte
  etablerar sig blir förna i målcellen ("fröregn föder marken"). Det finns
  ingen fröbank.
- **Avkomman är asexuell:** moderns drag muteras (σ 0,05, sannolikhet 0,10
  per locus, klämma ±2,5 i logitrymden).
- **En planta utan förälder** (sådden, starten ur jämviktsmodellen) står
  likformigt i cellens sexhörning, ur sitt id (0416).

*Mätt:*

- Avståndet från mor till barn är 1,0 cellbredd (10 m) i median, 5,2 vid p90
  och 14 vid p99; 45 % av barnen hamnar i moderns vattenkvintil, mot 20 % av
  slumpen (10.5, `runs/selektion`).
- **0417:** på startbeståndet i `oppen6` är spridningsskalan 2,1 cellbredder
  i median. Från cellens mitt föll 32,9 % av fröna i moderns egen cell, från
  plantans plats 27,5 %; färre frön möter därför moderns trängsel, och
  plantorna blev 1,8 % fler i alla sex frön på ett år, med oförändrad massa.
- 83 % av plantorna överlever ett år, och 11 % får minst en rekryt (10.5).

**Förankring.** Kärnans form och skalan 0,6 saknar källa (granskningen 3.5:
D). Etableringens Hillform: `smith-1974` (19.2).

**Friheter.**

- **Etableringen läser inte platsen.** Fröet har en plats sedan 0417, men
  trängseln räknas för hela målcellen. Etableringen där fröet landar, i eller
  utanför en annan plantas rotskiva, är *Förslag* (10.12).
- **Apparaten blir kropp:** förrådet är `m_frö · (1 − apparat)`, men
  groddplantan startar med fröets hela massa (§12, motsägelse).
- **Mutationsklämman ±2,5** är hårdkodad i spridningen, medan faunans höjdes
  till 4,0 i 0185 (§12). Den sätter rotandelens tak vid 0,907, som inte nåtts
  (rapporten 3.2).
- **Frön gror i havet och i sjöar:** 0,76 % av plantorna stod i havsceller
  efter 300 dygn (0320), och i sjöar svälter de av torka i stället för att
  kvävas (10.10). Saltet och syret saknas.
- **Ingen fröbank, ingen dvala, ingen könlig förökning** (`sexual_mode`
  har bara kostnad hos floran, §12).

**Vägval.** Spridningen drog tidigare en landningspunkt men behöll bara
cellen, så alla frön spreds från cellernas mittpunkter. Att låta fröet stå
där det landade (0417) var användarens "nivå 1" på vägen mot att djuren står
vid plantorna de betar (0418), och det första steget mot att rötterna kan bli
skivor kring stjälken (10.12). Den tidigare BFS-sökningen över en skiva med
två radier ersattes av en kärna i kontinuerligt rum i 0208.

> **Formler för referens.**
> - ★ Spridningen: `d = L · E^(1/0,7)`, `E ~ Exp(1)`,
>   `L = 0,6 · vuxenmassa^(1/3) · apparat^(1/3) / m_frö^(1/6)` cellbredder.
> - Förrådet: `förråd = m_frö · (1 − apparat)`.

---

## 19.4 Svält och röta

**I naturen.** Har växter en biologisk klocka för åldrandet? Jones m.fl.
(2014) jämförde dödlighet och fruktsamhet mot ålder hos 46 arter, däribland
tolv kärlväxter: arter med **obestämd tillväxt** (växter, reptiler, koraller)
har ungefär konstant eller något sjunkande dödlighet med åldern
(`jones-2014`, manus s. 6). Organen har däremot program: blad åldras och
fälls, och deras livslängd följer bladens massa per yta (`wright-2004`).

Varför lever då en björk kort och en ek länge? Loehle (1988) gick igenom 159
nordamerikanska trädarter (`loehle-1988`, s. 209 och bilaga 1):

- lång livslängd kräver investering i försvar, tjock bark, försvarskemi och
  rötresistent kärnved, och försvaret kostar tillväxt;
- snabb tillväxt kan ersätta försvaret men ger snabb nedgång vid mognaden;
- hos lövträd följer livslängden vedens energiinnehåll (försvarsämnena),
  hos barrträd vedens rötresistens;
- tillväxttakt och livslängd är negativt korrelerade, och tidig mognad går
  med kort liv.

Björken är pionjären: snabb, tidigt fröproducerande, med ved som lätt angrips
av röta. Eken har garvämnen i en mycket rötresistent kärnved (10.9). Di
Filippo m.fl. (2015) fann i årsringsserier att lövträdens högsta ålder i
tempererad gammelskog är 300–400 år, att långsamt växande träd lever längst,
att **storleken snarare än åldern** begränsar livslängden, och att de äldsta
träden levt mest i underordnad ställning; kärnrötan ökar med åldern
(`difilippo-2015`, s. 1–2). Lines m.fl. (2010) analyserade över 430 000 träd i
östra USA: dödligheten är **U-formad** mot stamdiametern för alla 21 arter,
hög för de små och stigande igen för de största; vid 20 cm diameter är den
årliga dödligheten 0,5 % i median, med spannet 0,05–4 % (`lines-2010`,
sammanfattningen, tabell 1 s. 7). Tät ved ger lägre dödlighet (`chave-2009`,
fig. 5b).

Den andra vägen till döden är **svält**: en växt som inte bär sin andning
förbrukar sina förråd och sin vävnad. Groddplantor dör i skugga när
fotosyntesen inte täcker andningen; blad under kompensationspunkten fälls
(`monsi-1953`, s. 564).

**I modellen.** *Byggt* (0294, 0295, 0361; `_tillvaxt_flora_numpy`,
`phenotype.flora_lifespan`, `_rot_klimat`).

- **Röterisken** är en konstant risk per tid utan åldrande (Jones), som
  skalas med **vävnadens nedbrytbarhet**, samma som förnans: lignin och
  försvarsämnen som bromsar nedbrytarna i förnan bromsar dem i den levande
  plantan (Loehle). Nivån är 0,5 % per år för vedartad vävnad (s = 0,85),
  Lines median; det ger 1,7 % per år för ren labil vävnad. Livslängden vid
  10 °C blir 58–200 år.
- **Klimatet** skalar risken som förnans nedbrytning (0292): Lloyd & Taylors
  temperaturkurva (0,30 vid 0 °C, 1 vid 10, 2,30 vid 20; `lloyd-1994`
  ekv. 11) och en fuktfunktion `4W(1 − W)` under halva vattenkapaciteten
  (`sierra-2015` tabell 2). Rötan går fortare i varmt och fuktigt.
- **Svälten:** när andningen överstiger fotosyntesen dras underskottet ur
  kolförrådet och sedan ur vävnaden, proportionellt i alla fack (0294,
  0385). Plantan dör när massan faller under `max(10⁻⁴ · B_K, ½ · m_frö)`.
  En planta som inte växer snabbare än sitt förnafall och sin andning krymper
  dit; groddplantornas risk är emergent, inte påslagen (3.2).
- **Vid död** går kroppen och de stående döda till förnan, reserven och
  reproduktionspoolen tillbaka till cellen som löst kväve innan grannarna
  gör anspråk, och kolförrådet förloras som kol.
- **De stående döda** (0361): skottets del av förnafallet står kvar på
  plantan som vissna blad och strån och faller till förnan med 0,1 per månad.

*Mätt* (`runs/p0295`, `f6-256`, två frön, 100 år, år 90–100, mot 0294):

| | 0294 (klockan) | 0295 (röta) |
|---|---|---|
| döda per post av ålder / röta | 1 320 | 52 |
| döda per post av svält | 167 | 378 |
| etablerade per post | 236 | 75 |
| produktion, g/m²·år | 176–181 | 231–233 |
| stående massa, g/m² | 295–313 | 448–451 |
| bladarealindex | 1,03 | 1,83–1,86 |
| strukturandel | 0,64–0,66 | 0,54 |
| mogna plantor | 26 % | 34 % |

- **Döden flyttade från klockan till svälten och skuggan,** som avsett.
  Floran blev tätare, och transpirationen tog över från markavdunstningen.
- **Strukturandelen sjönk,** eftersom kort liv inte längre kostar: struktur
  lönar sig nu bara genom rötskyddet och det billiga kvävet.
- **De stående döda** planar ut på 28 % av det stående skottet i median och
  toppar i slutet av den torra årstiden (månad 6–7); utan fauna är den levande
  floran oförändrad till sista siffran (`runs/c1/dod_prov.py`, 0361).

**Förankring.** Formen utan åldrande: `jones-2014`. Försvaret som
rötresistens: `loehle-1988`. Nivån: `lines-2010` tabell 1. Klimatet:
`lloyd-1994`, `sierra-2015`. Svälten: MOD17:s respiration (`running-2015`).

**Friheter.**

- **Lines mäter träd,** och nivån används för all vävnad; en ört med labil
  vävnad får en förväntad livslängd på 58 år vid 10 °C.
- **Storleksberoendet saknas:** U-kurvans stigande ände, att stora träd dör
  oftare (och Di Filippos storlek före ålder), har ingen källa för lutningen
  och finns inte med.
- **Röta och skada är samma risk;** stormfällning, brand, torka, frost och
  patogener finns inte som egna orsaker.
- **De stående dödas fall, 0,1 per månad, är en konvention** utan källa;
  de skuggar inte, äts inte och väger inte i anspråket, och vissnandet följer
  inte årstiden.
- **Ingen monokarpi:** ingen planta dör av att sätta allt på en fröskörd;
  skillnaden mellan ettåriga och fleråriga kan därför inte uppstå
  (*Förslag*, steg 3 i 10.9; Thomas 2013 behövs först).

**Vägval.** Livslängden var `6 · 40^s` månader, 7 månader vid s = 0,05 och
138 vid 0,85, utan källa, och den dominerade dödsfallen så att ingen planta
nådde sin vuxenmassa (granskningen H14). Användaren frågade 2 december om det
finns en genetisk klocka och varför björkar dör unga av röta medan tallar och
ekar lever länge; svaret i källorna (ingen klocka, försvaret mot röta) blev
0295, sedan svälten fanns i 0294. Principen att livslängden härleds ur
strukturandelen och inte är ett eget locus (§1 punkt 4) står kvar: ett fritt
livslängdslocus skulle låta selektionen välja långt liv utan att betala i
långsam tillväxt.

> **Formler för referens.**
> - ★ Röterisken per år: `0,005 · nedbrytbarhet(s) / nedbrytbarhet(0,85) · f(T) · f(W)`,
>   `nedbrytbarhet(s) = 1,00 · (1 − s) + 0,15 · s`.
> - Svältgolvet: `m ≤ max(10⁻⁴ · B_K, 0,5 · m_frö)`.
> - Stående döda: fall `0,1 · dt` per månad av poolen.

---

## 19.5 Strategier som uppstår

**I naturen.** Växter ordnas i strategier efter vad de satsar på. Grimes
CSR-triangel har konkurrenter, stresståliga och ruderater i hörnen; Westoby
föreslog i stället tre mätbara axlar, **bladens yta per massa, höjden vid
mognad och fröets massa**, så att varje art kan placeras utan att mäta dess
ämnesomsättning (`westoby-1998`, sammanfattningen). SLA motsvarar CSR:s axel
mellan snabb och långsam, och höjd och frömassa två skilda sätt att hantera
störning. Längs bladaxeln ligger Wrights spektrum från snabb till långsam
avkastning (`wright-2004`). Längs livslängden Loehles avvägning mellan
tillväxt och försvar (`loehle-1988`). Höjden är ett spel där samexistens
kräver en kostnad som accelererar med höjden (`falster-2003`).

Samexistens kräver i allmänhet att olika strategier vinner på olika platser
eller tider, i en skala större än spridningen, eller att det sällsynta får en
fördel (frekvensberoende) [allmän kunskap — källa behövs; formuleringen står
i `docs/vaxternas-livscykel.md` 10.5]. Selektionens styrka på en egenskap
mäts med Lande och Arnolds selektionsgradienter: relativ fitness regresserad
på standardiserade egenskaper [allmän kunskap — Lande & Arnold 1983 saknas i
refs/].

**I modellen.** *Byggt:* inga arter och inga livsformer (§11: "Ettårig och
flerårig, ört och träd, faller ut ur allokeringen och strukturandelen").
Floran har elva ärftliga drag (§6), av vilka de som verkar är:

| drag | intervall | drar upp / drar ned |
|---|---|---|
| skottets höjd h (och därmed s) | 1 cm–10 m | ljus i skikt, långt liv, billigt kväve / mindre blad och rot per kg |
| rotandel ρ | 0,02–0,98 | kväve, vatten / ljus |
| fröets massa | 0,1 g–0,5 kg | etablering / antal |
| apparatandel | 0–0,5 | avstånd / förråd |
| repro_alloc | 0–0,9 | frön nu / tillväxt |
| mognadsandel, vuxenmassa | 0,01–0,5; 0,25–4 · B_K | verkar inte (uttrycks inte) |
| uptake_capacity | 0,25–1 | upptag / ingen kostnad |
| T_opt, T_bredd | −5–35 °C; 4–18 °C | årstiden / bredden kostar inget |

Strukturandelen är sedan 0344 en axel från snabb till långsam i Wrights och
Loehles mening, men i en enda dimension: lågt h ger bladrik, kväverik,
snabbt omsatt och rötkänslig vävnad, högt h seg, kvävefattig, långsamt
omsatt och rötresistent.

*Mätt:*

- **Den första splittrande selektionen** uppstod i 0270: strukturandelen
  väljs nedåt där vattnet binder (β −0,076, snabb och billig vävnad) och uppåt
  där näringen binder (+0,047, seg och långlivad) (10.6, `runs/selektion`).
  Rotandelen blev positivt vald överallt, starkast genom rekryteringen i de
  blötaste cellerna.
- **Men egenskaperna delar sig inte** i fördelningen: η² högst 0,006 per
  egenskap mellan vattenkvintilerna (10.5, `runs/gradient`). Mätpunkterna
  "tvåtoppighet i vuxenmassa eller struktur" och "egenskaper skiljer mellan
  platser" står på **nej** (§13).
- **Floran har ett tillstånd, inte två:** 500-årsförsöket falsifierade
  slutsatsen i 0272 att jämvikten beror på historien; starterna konvergerar
  inom 1 % i produktion (rapporten, slutsats 1). Strukturandelen ligger still
  efter år 300 men på olika nivåer i olika körningar (0,60–0,65), vilket tyder
  på svag selektion och drift.
- **Höjden** (0344) har efter 50 år inte delat sig: 15 % av plantorna står
  under 0,3 m, men fördelningen är nästan startens och strukturandelen stiger
  fortfarande (kapitel 18.2). Kriteriet "falsifierat om höjden samlas i en
  enda strategi trots den accelererande kostnaden" (10.11b) är inte prövat än.

*Varför floran blir en enda strategi* (10.5, mätt och tolkat):

- miljön varierar i fel skala: näringens fläckar är en till två celler,
  mindre än fröspridningen, och mineraliseringen ur förnan är fjorton gånger
  vittringen, så varje cell göds av sitt eget bestånd (7.3);
- markvattnet varierar i landskapets skala men har stort brus i cellskala,
  mycket av det växternas egen uttorkning (korrelationen mellan moderns och
  barnets markvatten 0,24);
- avvägningarna slår inte om, och vuxenmassan är död;
- beståndet sluter sig inte, så skuggans nisch inte finns.

**Förankring.** Axlarna: `westoby-1998`, `wright-2004`, `loehle-1988`,
`falster-2003`, `givnish-1982`. Kandidaterna för att dela floran (10.5,
*Förslag*): bladekonomin (`wright-2004`), kronan och höjden (`monsi-1953`),
symbiotisk fixering (`cleveland-1999`; kolkostnaden fattas), bete och
störning, och klonal tillväxt.

**Friheter.**

- **SLA är fast,** så Westobys första axel finns inte; bara höjd och frö.
- **Allt är asexuellt;** ingen rekombination, inga arter, ingen
  artbildning hos floran.
- **Drag med en enda konsekvens** är reglage, inte anpassningar (§1 punkt
  5): `uptake_capacity` och temperaturbredden har ingen kostnad och glider.
- **Mognadsandelen och vuxenmassan** står i praktiken stilla, eftersom de
  aldrig uttrycks.
- **Livsformerna i bilden** (strån, stjälkar, buskar) är bildens avläsning av
  höjd och styvhet, inte modellens klasser.

**Vägval.** Floran har flera gånger lästs som jämvikt under en transient, två
gånger med fel tecken, och därför gäller metoden "ingenting bedöms före
mättnad" (§9): floran ställer in sig på 75–140 år, och milstolpar utvärderas på
omkring 150 år med minst tre frön. Att ljuset skulle göra struktur dyrt och
storlek lönsamt (0061–0066), och att mognadströskeln skulle bromsa strukturen
(0066), är *Falsifierat* (§8).

> **Formler för referens.**
> - Selektionsgradienten: β ur `w_rel = α + Σ β_j · z_j + γ · log m`, z
>   standardiserade egenskaper, w överlevnad plus antal rekryter (10.5).
> - Fenotypen ur genomet: `fenotyp = lerp(min, max, sigmoid(x))`, x klämt
>   till ±2,5, alltså `u ∈ [0,076, 0,924]`.

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 19.1 | Liebigs tunna bredvid modellens tre tal (vuxenmassa, kväve, kol) och kolets egna minimum (ljus, vatten) | schema | 19.1, kapitel 17 | måste ritas |
| 19.2 | Vad som binder floran genom versionerna (vatten / ljus / näring) | diagram | tabellen i 19.1; `runs/p500/flora_500.png` (panel 6), KRONIKA 0279, 0293, 0295 | går att göra |
| 19.3 | Vad som binder per månad över året, och produktionen, mot Winglers form | diagram | tabellen i 10.6a (`runs/tgrind` finns inte längre; tal i dokumentet) | går att göra ur tabellen |
| 19.4 | Peacocks kurva f(T) och modellens saknade broms (förslaget 10.7) | diagram | `peacock-1975-I` tab. 3; tabellen i 10.7 | går att göra |
| 19.5 | Smith–Fretwells tangent: etableringen p mot förrådet för trängsel 0, 1, 2 och fitness p/m med optimum vid h | diagram | `phenotype.establish_p` | går att göra |
| 19.6 | Frömassans väg: 7 g → 157 g → 210–250 g, mot gräsfrön på milligram (logaritmisk axel) | diagram | 7.5, rapporten 3.2 | går att göra |
| 19.7 | Spridningskärnan: avståndsfördelningen `L · E^(1/0,7)` för några mödrar, och andelen i egen cell från mitten (32,9 %) mot från platsen (27,5 %) | diagram | `phenotype.dispersal_scale`; KRONIKA 0417 | går att göra |
| 19.8 | Plantorna på sina platser i sexhörningarna, ovanifrån | bild | `runs/bild3d/p0416/ovanifran.png` | finns |
| 19.9 | Dödsorsakerna före och efter 0295: ålder/röta mot svält, och etablerade | diagram | tabellen i 19.4; `runs/p0295/world_s*.jsonl` | går att göra |
| 19.10 | Röterisk och förväntad livslängd mot strukturandel och temperatur, med Lines median och spann | diagram | `phenotype.flora_lifespan`, `world._nedbrytningens_klimat`; `lines-2010` tab. 1 | går att göra |
| 19.11 | Lines U-kurva (dödlighet mot stamdiameter) som modellen saknar den stigande änden av | diagram | `lines-2010` fig. (avbildning kräver tillstånd) | måste ritas |
| 19.12 | De stående döda: årsgång i andel av skottet; bild av bruna strån | diagram + bild | `runs/c1/dod_prov.py`, `runs/c1/arstid3.py`; `runs/bild3d/dod-nara.png`, `dod-hog.png` | finns / går att göra |
| 19.13 | Westobys LHS-kub med modellens population som moln (höjd och frömassa varierar, SLA är ett plan) | diagram | `runs/p344/ny_s*.npz` (drag per planta) | går att göra |
| 19.14 | Den splittrande selektionen: β för strukturandel per vattenkvintil, från −0,076 till +0,047 | diagram | tabellen i 10.6; `runs/selektion/analys.py` | går att göra |
| 19.15 | Egenskaperna längs vattengradienten (rotandel, struktur, frömassa per kvintil), nästan platta | diagram | tabellen i 10.5; `runs/gradient/analys.py` | går att göra |

## Ännu inte i modellen

- **Tillväxtens temperatur** (Peacock, sink-begränsning; *Förslag*, 10.7) och
  förrådets golv.
- **Fröbank** med förlusttakt (*Förslag*, §10), frövila.
- **Etableringen där fröet landar** och rötterna som skivor (*Förslag*,
  10.12); därefter avvecklingen av `ESTABLISH_CROWD` (*Beslutat* som ordning:
  sist, en ändring per körning).
- **Storleksberoende dödlighet** (U-kurvans stigande ände), monokarpi
  (*Förslag*, 10.9 steg 3).
- **Vissnandet efter årstiden** (torka och kyla påskyndar), de döda som
  skugga och föda.
- **Syre i dränkta rötter, salt i havet** (*Förslag*, 10.10).
- **Bladekonomin, symbiotisk fixering, klonal tillväxt, bete som störning**
  som vägar till flera strategier (*Förslag*, 10.5, P6).
- **Könlig förökning hos floran.**
- **Ålder i `store.age`** för floran (A10), så att generationstiden går att
  läsa.

## Källor i kapitlet

- I refs/: `bloom-1985`, `wingler-2016`, `peacock-1975-I`, `peacock-1975-II`,
  `peacock-1975-III`, `peacock-1976`, `hoglind-2016`, `vergutz-2012`,
  `gill-2000`, `wright-2004`, `smith-1974`, `westoby-1998`, `jones-2014`,
  `loehle-1988` (inskannad; text via OCR i `runs/refs-text/`),
  `difilippo-2015`, `lines-2010`, `chave-2009`, `monsi-1953`,
  `running-2015`, `lloyd-1994`, `sierra-2015`, `falster-2003`,
  `givnish-1982`, `cleveland-1999`.
- Saknas och behövs: en källa för Liebigs minimilag (historiken), Grime om
  CSR (citeras bara via `westoby-1998`), Moles m.fl. 2005 om frömassa, Moles &
  Westoby 2004 om groddplantans överlevnad, Thomson m.fl. 2011 eller Katul
  m.fl. 2005 om spridningskärnor, Lande & Arnold 1983, Thomas 2013 om
  monokarpi, Iwasa m.fl. 1985, en källa för stående dött i gräsmark, och en
  källa för plantor per m² i tempererad gräsmark (A9).

---

*Motsägelser mellan grunddokumentet och koden, funna under sammanställningen
(för slutrapporten, inte för boken):*

- `docs/vaxternas-livscykel.md` §2 anger livslängden `6 · 40^s` månader; sedan
  0295 är `flora_lifespan` röteriskens invers (58–200 år vid 10 °C).
- §11 säger "Livslängd över 240 månader … finns inte"; röterisken ger
  700–2 400 månader.
- §3.2 skriver hasarden `dt / flora_lifespan` utan klimatfaktorn
  `_rot_klimat` som koden har.
- §7 (nuläget) och §13 (mätpunkterna) gäller tiden före 0266, med bland annat
  "plantorna dör av ålder" och "näringen binder 63 %".
- Docstringen i `_dispersal_system_flora` säger att halvmättnaden växer med
  "målcellens anspråkade area", men trängseln är `Σ min(1, m / B_K)` (§12).
